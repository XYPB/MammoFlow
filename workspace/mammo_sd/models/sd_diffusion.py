# Diffusers imports
import os
import torch
from copy import deepcopy
import numpy as np
from tqdm import tqdm
from PIL import Image
import torch.nn.functional as F
import pytorch_lightning as pl
from diffusers import (
    UNet2DConditionModel,
    AutoencoderKL,
    DDPMScheduler,
    DDIMScheduler,
)
from wandb import Image as WandBImage
from transformers import CLIPTextModel, CLIPTokenizer, AutoModel, BertTokenizer
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
from torchvision import transforms
from models.losses import PerceptualLoss
from models.biomedclip_bert import BiomedCLIPTokenizerWrapper, BiomedCLIPTextEncoder
from models.utils import update_ema, images_to_video, background_masking


# ---------------------------------------------------------
# Lightning Module for Diffusion Model Training with Fresh UNet
# ---------------------------------------------------------
class StableDiffusionModel(pl.LightningModule):
    def __init__(
        self,
        pretrained_model_name="stable-diffusion-v1-5/stable-diffusion-v1-5",
        learning_rate=1e-4,
        args=None,
        model_size="small",  # Options: "small", "medium", "tiny"
    ):
        super().__init__()
        self.save_hyperparameters()
        self.args = args
        # Store sample images for image-to-image generation visualization
        self.sample_training_images = None
        self.sample_training_prompts = None
        self.sample_training_masks = None
        # Store sample images from validation set
        self.sample_validation_images = None
        self.sample_validation_prompts = None
        self.sample_validation_masks = None
        # EMA settings
        self.use_ema = args.use_ema if hasattr(args, "use_ema") else False
        self.ema_decay = args.ema_decay if hasattr(args, "ema_decay") else 0.9999

        # Perceptual loss weight and module
        self.perceptual_loss_weight = args.perceptual_loss_weight
        self.perceptual_loss = None
        if self.perceptual_loss_weight > 0:
            self.perceptual_loss = PerceptualLoss(
                model_type=args.percep_loss_model, requires_grad=False
            )
            print(
                f"Initialized perceptual loss with weight: {self.perceptual_loss_weight}"
            )

        # ------------------------
        # Initialize a smaller UNet and load pretrained VAE and text encoder
        # ------------------------
        # First get the config from the pretrained model
        unet_config = UNet2DConditionModel.load_config(
            pretrained_model_name,
            subfolder="unet",
            torch_dtype=self.args.dtype,
        )

        # Save the original in_channels and out_channels to maintain compatibility with VAE
        original_in_channels = unet_config.get("in_channels", 4)  # Default is 4 for SD
        original_out_channels = unet_config.get(
            "out_channels", 4
        )  # Default is 4 for SD

        # Modify the UNet configuration to make it smaller
        if model_size == "small":
            # Reduce dimensions by approximately 50% while preserving in/out channels
            unet_config["block_out_channels"] = [
                128,
                256,
                512,
                512,
            ]  # Originally [320, 640, 1280, 1280]
            unet_config["cross_attention_dim"] = 768  # Originally 768
            unet_config["attention_head_dim"] = 8  # Originally 8
            print(
                f"Creating a smaller UNet with dimensions: {unet_config['block_out_channels']}"
            )
        elif model_size == "tiny":
            # Reduce dimensions by approximately 75% while preserving in/out channels
            unet_config["block_out_channels"] = [64, 128, 256, 256]  # Much smaller
            unet_config["cross_attention_dim"] = 768
            unet_config["attention_head_dim"] = 4
            # Reduce transformer blocks
            for i in range(len(unet_config.get("transformer_layers_per_block", []))):
                if unet_config["transformer_layers_per_block"][i] > 1:
                    unet_config["transformer_layers_per_block"][i] = 1
            print(
                f"Creating a tiny UNet with dimensions: {unet_config['block_out_channels']}"
            )
        elif model_size == "medium":
            # Reduce dimensions by approximately 25% while preserving in/out channels
            unet_config["block_out_channels"] = [256, 512, 1024, 1024]
            print(
                f"Creating a medium-sized UNet with dimensions: {unet_config['block_out_channels']}"
            )
        elif model_size == "large":
            # Use the original configuration
            unet_config["block_out_channels"] = [320, 640, 1280, 1280]
            unet_config["cross_attention_dim"] = 768
            unet_config["attention_head_dim"] = 8
            print(
                f"Creating a large UNet with dimensions: {unet_config['block_out_channels']}"
            )
        else:
            raise ValueError(
                f"Unsupported model size: {model_size}. Choose from 'small', 'medium', 'tiny', or 'large'."
            )
            
        if self.args.mask_conditioning:
            original_in_channels += 1

        # Ensure we're maintaining the correct in_channels and out_channels for VAE compatibility
        unet_config["in_channels"] = original_in_channels
        unet_config["out_channels"] = original_out_channels

        print(
            f"Maintaining VAE compatibility: in_channels={original_in_channels}, out_channels={original_out_channels}"
        )

        # Initialize the UNet with the reduced configuration
        self.unet = UNet2DConditionModel(**unet_config)

        # Initialize EMA model if enabled
        self.ema_unet = None
        if self.use_ema:
            self.ema_unet = deepcopy(self.unet).to(self.unet.device)

        # Apply weight initialization to ensure truly random starting point
        def _init_weights(module):
            if isinstance(
                module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)
            ):
                torch.nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        # Apply the initialization function to all UNet parameters
        self.unet.apply(_init_weights)

        print(
            f"UNet initialized with random weights and {model_size} size configuration"
        )

        # Enable gradient checkpointing if requested
        if (
            hasattr(self.args, "gradient_checkpointing")
            and self.args.gradient_checkpointing
        ):
            self.unet.enable_gradient_checkpointing()
            print("Gradient checkpointing enabled for UNet")

        # Calculate and print approximate model size
        unet_params = sum(p.numel() for p in self.unet.parameters())
        print(
            f"UNet parameter count: {unet_params:,} ({unet_params/(1000*1000):.2f}M parameters)"
        )

        # Load the VAE (for encoding images into latents) from pretrained model
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_name,
            subfolder="vae",
            torch_dtype=self.args.dtype,
        )

        # Load the text encoder and tokenizer (for conditioning on prompts)
        if self.args.bioclinical_bert:
            self.text_encoder = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT", torch_dtype=self.args.dtype)
            self.tokenizer = BertTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
            self.tokenizer.model_max_length = 77
        elif self.args.biomed_clip:
            self.text_encoder = BiomedCLIPTextEncoder()
            self.tokenizer = BiomedCLIPTokenizerWrapper()
        else:
            self.text_encoder = CLIPTextModel.from_pretrained(
                pretrained_model_name,
                subfolder="text_encoder",
                torch_dtype=self.args.dtype,
            )
            self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_name, subfolder="tokenizer")

        # Load the appropriate noise scheduler (DDPM or DDIM) based on scheduler_type
        if hasattr(args, "scheduler_type") and args.scheduler_type == "ddim":
            print("Using DDIM scheduler")
            self.noise_scheduler = DDIMScheduler.from_pretrained(
                pretrained_model_name, subfolder="scheduler"
            )
        else:
            print("Using DDPM scheduler")
            self.noise_scheduler = DDPMScheduler.from_pretrained(
                pretrained_model_name, subfolder="scheduler"
            )

        # -------------------------------
        # Freeze VAE and Text Encoder
        # -------------------------------
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)

        self.learning_rate = learning_rate

    def forward(self, latents, timesteps, encoder_hidden_states):
        # Predict the noise residual from the noisy latents using the UNet
        model_output = self.unet(latents, timesteps, encoder_hidden_states).sample
        return model_output

    def training_step(self, batch, batch_idx):
        # Get image and prompt from the batch.
        images = batch["image"]  # expected shape: (B, 3, H, W) normalized to [-1, 1]
        prompts = batch["prompt"]
        mask = batch.get("mask", None)  # Optional mask for conditioning

        # Store a few sample images from the first batch for image-to-image generation examples
        if self.sample_training_images is None and batch_idx == 0:
            # Store up to 4 sample images from the first batch
            num_samples = min(4, images.size(0))
            self.sample_training_images = images[:num_samples].clone().detach()
            self.sample_training_prompts = prompts[:num_samples]
            self.sample_training_masks = mask[:num_samples] if mask is not None else None
            print(
                f"Stored {num_samples} sample images for image-to-image generation visualization"
            )
            print(f"Sample training prompts: {self.sample_training_prompts}")

        # Tokenize and encode the prompts.
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        # Move token tensors to the same device.
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state

        # Encode images to latent space using the VAE.
        latents = self.vae.encode(images).latent_dist.sample()
        # Scale latents (the scaling factor 0.18215 is standard in SD training).
        latents = latents * 0.18215

        batch_size = latents.shape[0]
        # Sample random timesteps for each latent.
        timesteps = torch.randint(
            1,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.device,
        ).long()

        # Sample noise and add it to the latents according to the noise scheduler.
        noise = torch.randn_like(latents)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        if self.args.save_latents:
            # Save latents as image for debugging
            latents_im = latents / 0.18215
            latents_im = (latents_im + 1) / 2
            latents_im = latents_im.clamp(0, 1)
            latents_im = latents_im.permute(0, 2, 3, 1).cpu().numpy()
            latents_im = (latents_im * 255).astype("uint8")
            latents_im = Image.fromarray(latents_im[0])
            latents_im.save(f"tmp/latents_im_{batch_idx}_{timesteps[0].item()}.png")
            latents_im_noise = noisy_latents / 0.18215
            latents_im_noise = (latents_im_noise + 1) / 2
            latents_im_noise = latents_im_noise.clamp(0, 1)
            latents_im_noise = latents_im_noise.permute(0, 2, 3, 1).cpu().numpy()
            latents_im_noise = (latents_im_noise * 255).astype("uint8")
            latents_im_noise = Image.fromarray(latents_im_noise[0])
            latents_im_noise.save(f"tmp/latents_im_{batch_idx}_{timesteps[0].item()}_noise.png")
        
        if self.args.mask_conditioning and mask is not None:
            # mask is of shape (B, 1, H, W)
            # resize mask to the latents size
            mask = F.interpolate(
                mask.float(),
                size=(latents.shape[2], latents.shape[3]),
                mode="nearest",
            )
            # binarize the mask
            mask = (mask > 0).to(noisy_latents.dtype)
            if self.args.save_mask:
                # Save mask as image for debugging
                mask_im = mask.permute(0, 2, 3, 1).cpu().numpy()
                mask_im = (mask_im * 255).astype("uint8")
                mask_im = Image.fromarray(mask_im[0].squeeze())
                mask_im.save(f"tmp/mask_resized_{batch_idx}.png")
            # concatenate the mask to the latents
            noisy_latents = torch.cat([noisy_latents, mask], dim=1)

        # Predict the noise residual with the UNet.
        noise_pred = self(noisy_latents, timesteps, encoder_hidden_states)
        
        if self.args.save_latents:
            # Save predicted noise as image for debugging
            noise_pred_im = noise_pred / 0.18215
            noise_pred_im = (noise_pred_im + 1) / 2
            noise_pred_im = noise_pred_im.clamp(0, 1)
            noise_pred_im = noise_pred_im.permute(0, 2, 3, 1).cpu().numpy()
            noise_pred_im = (noise_pred_im * 255).astype("uint8")
            noise_pred_im = Image.fromarray(noise_pred_im[0])
            noise_pred_im.save(f"tmp/latents_im_{batch_idx}_{timesteps[0].item()}_noise_pred.png")

        # Compute mean squared error loss between the predicted noise and the true noise.
        if hasattr(self.args, "loss_type") and self.args.loss_type == "l1":
            mse_loss = F.l1_loss(noise_pred, noise)
        else:
            mse_loss = F.mse_loss(noise_pred, noise)
        
        # Initialize total loss with MSE loss
        loss = mse_loss
        
        if hasattr(self.args, "l1_loss_weight") and self.args.l1_loss_weight > 0:
            # Compute L1 loss if specified
            l1_loss = F.l1_loss(noise_pred, noise)
            loss += self.args.l1_loss_weight * l1_loss
            self.log("train_l1_loss", l1_loss, prog_bar=True, on_epoch=True)

        # Apply perceptual loss if enabled (weight > 0)
        perceptual_loss_val = torch.tensor(0.0, device=self.device)
        if self.perceptual_loss_weight > 0 and self.perceptual_loss is not None:
            # Generate denoised images for perceptual loss
            # Create a safer alternative to using step directly
            noisy_latents = noisy_latents[:, :-1, :, :]  if self.args.mask_conditioning else noisy_latents
            pred_latents = self._denoise_latents_for_perceptual_loss(
                noise_pred, noisy_latents, timesteps
            )
            scaled_pred_latents = pred_latents / 0.18215

            # Decode to pixel space for both original and predicted images
            with torch.no_grad():
                # Use VAE to decode original latents to pixel space
                original_decoded = self.vae.decode(latents / 0.18215).sample

            # Decode the predicted latents to pixel space
            pred_decoded = self.vae.decode(scaled_pred_latents).sample

            # Apply perceptual loss between decoded images
            perceptual_loss_val = self.perceptual_loss(pred_decoded, original_decoded)

            # Add weighted perceptual loss to total loss
            loss = loss + self.perceptual_loss_weight * perceptual_loss_val

            # Log the perceptual loss component
            self.log(
                "train_perceptual_loss",
                perceptual_loss_val,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )

        # Log the MSE loss component
        self.log("train_mse_loss", mse_loss, prog_bar=True, on_step=True, on_epoch=True)

        # Log the total loss
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)

        return loss

    # Add EMA update at the right time (after optimizer step)
    def optimizer_step(self, *args, **kwargs):
        # Call parent class optimizer_step
        super().optimizer_step(*args, **kwargs)

        # After optimizer step, update EMA model
        if self.use_ema and self.ema_unet is not None:
            with torch.no_grad():
                update_ema(self.ema_unet, self.unet, self.ema_decay)

    def _denoise_latents_for_perceptual_loss(
        self, noise_pred, noisy_latents, timesteps
    ):
        """
        Helper function to safely denoise latents for perceptual loss calculation.
        Processes each latent with its corresponding timestep.

        Args:
            noise_pred: The predicted noise from the UNet
            noisy_latents: The noisy latents to denoise
            timesteps: The corresponding timesteps for each latent

        Returns:
            Tensor of denoised latents
        """
        batch_size = noisy_latents.shape[0]
        pred_latents = []

        # Set up scheduler timesteps for consistency - not needed for individual item processing
        # but helps avoid some potential issues
        self.noise_scheduler.set_timesteps(
            self.noise_scheduler.config.num_train_timesteps
        )

        for i in range(batch_size):
            # Extract single sample elements
            single_noise_pred = noise_pred[i : i + 1]
            single_noisy_latent = noisy_latents[i : i + 1]
            # Use integer timestep for the scheduler step function
            t = timesteps[i].item()

            # Apply denoising step
            single_pred_latent = self.noise_scheduler.step(
                single_noise_pred, t, single_noisy_latent
            ).prev_sample

            pred_latents.append(single_pred_latent)

        # Combine individual predictions back into a batch
        pred_latents = torch.cat(pred_latents, dim=0)
        return pred_latents

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            # Get image and prompt from the batch
            images = batch["image"]
            prompts = batch["prompt"]
            mask = batch.get("mask", None)  # Optional mask for conditioning

            # Store a few sample images from the first validation batch for image-to-image generation
            if self.sample_validation_images is None and batch_idx == 0:
                # Store up to 4 sample images from the first batch
                num_samples = min(4, images.size(0))
                self.sample_validation_images = images[:num_samples].clone().detach()
                self.sample_validation_prompts = prompts[:num_samples]
                self.sample_validation_masks = mask[:num_samples] if mask is not None else None
                print(
                    f"Stored {num_samples} sample validation images for image-to-image generation visualization"
                )

            # Tokenize and encode the prompts
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state

            # Encode images to latent space
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * 0.18215

            batch_size = latents.shape[0]
            # Sample random timesteps
            timesteps = torch.randint(
                1,
                self.noise_scheduler.config.num_train_timesteps,
                (batch_size,),
                device=self.device,
            ).long()

            # Add noise to latents
            noise = torch.randn_like(latents)
            noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
            if self.args.mask_conditioning and mask is not None:
                # mask is of shape (B, 1, H, W)
                # resize mask to the latents size
                mask = F.interpolate(
                    mask.float(),
                    size=(latents.shape[2], latents.shape[3]),
                    mode="nearest",
                )
                # binarize the mask
                mask = (mask > 0).to(noisy_latents.dtype)
                # concatenate the mask to the latents
                noisy_latents = torch.cat([noisy_latents, mask], dim=1)

            # Predict noise, use EMA model if available for validation
            if self.use_ema and self.ema_unet is not None:
                noise_pred = self.ema_unet(
                    noisy_latents, timesteps, encoder_hidden_states
                ).sample
            else:
                noise_pred = self(noisy_latents, timesteps, encoder_hidden_states)

            # Compute MSE loss
            if hasattr(self.args, "loss_type") and self.args.loss_type == "l1":
                mse_loss = F.l1_loss(noise_pred, noise)
            else:
                mse_loss = F.mse_loss(noise_pred, noise)

            # Initialize total loss with MSE loss
            loss = mse_loss
            
            if hasattr(self.args, "l1_loss_weight") and self.args.l1_loss_weight > 0:
                # Compute L1 loss if specified
                l1_loss = F.l1_loss(noise_pred, noise)
                loss += self.args.l1_loss_weight * l1_loss
                self.log("train_l1_loss", l1_loss, prog_bar=True, on_epoch=True)

            # Apply perceptual loss if enabled (weight > 0)
            perceptual_loss_val = torch.tensor(0.0, device=self.device)
            if self.perceptual_loss_weight > 0 and self.perceptual_loss is not None:
                # Generate denoised images for perceptual loss
                # Create a safer alternative to using step directly
                noisy_latents = noisy_latents[:, :-1, :, :]  if self.args.mask_conditioning else noisy_latents
                pred_latents = self._denoise_latents_for_perceptual_loss(
                    noise_pred, noisy_latents, timesteps
                )
                scaled_pred_latents = pred_latents / 0.18215

                # Decode to pixel space for both original and predicted images
                # Use VAE to decode original latents to pixel space
                original_decoded = self.vae.decode(latents / 0.18215).sample

                # Decode the predicted latents to pixel space
                pred_decoded = self.vae.decode(scaled_pred_latents).sample

                # Apply perceptual loss between decoded images
                perceptual_loss_val = self.perceptual_loss(
                    pred_decoded, original_decoded
                )

                # Add weighted perceptual loss to total loss
                loss = loss + self.perceptual_loss_weight * perceptual_loss_val

                # Log the perceptual loss component
                self.log(
                    "val_perceptual_loss",
                    perceptual_loss_val,
                    prog_bar=True,
                    on_epoch=True,
                    sync_dist=True,
                )

            # Log the MSE loss component
            self.log(
                "val_mse_loss", mse_loss, prog_bar=True, on_epoch=True, sync_dist=True
            )

            # Log validation loss
            self.log("val_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

            return loss

    def configure_optimizers(self):
        # Configure optimizer for the UNet
        optimizer = torch.optim.AdamW(self.unet.parameters(), lr=self.learning_rate)
        if hasattr(self.args, "lr_scheduler") and self.args.lr_scheduler == "cosine":
            lr_scheduler = CosineAnnealingWarmupRestarts(
                optimizer,
                first_cycle_steps=self.args.max_steps,
                cycle_mult=1.0,
                max_lr=self.learning_rate,
                min_lr=self.args.min_lr,
                warmup_steps=self.args.warm_up,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif hasattr(self.args, "lr_scheduler") and self.args.lr_scheduler == "linear":
            lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                total_iters=self.args.max_steps,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif (
            hasattr(self.args, "lr_scheduler")
            and self.args.lr_scheduler == "cosine_with_restarts"
        ):
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer,
                T_0=self.args.max_steps,
                T_mult=1.0,
                eta_min=self.args.min_lr,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        else:
            return {"optimizer": optimizer}

    # ----------------------------------------
    # Sampling method for text-to-image inference
    # ----------------------------------------
    def sample_image(
        self,
        prompt,
        num_inference_steps=500,
        height=512,
        width=512,
        guidance_scale=7.5,  # guidance_scale is provided for future extension (e.g. classifier-free guidance)
        input_image=None,  # Optional input image for image-to-image generation
        noise_strength=0.8,  # Controls amount of noise to add to input image latent (0.0 to 1.0)
        mask=None, # Optional mask for conditioning
        index=0,  # Index for selecting specific image from batch
        log_dir="tmp",  # Directory for saving generated images
    ):
        # Use EMA UNet for sampling if available, otherwise use regular UNet
        sampling_unet = (
            self.ema_unet if (self.use_ema and self.ema_unet is not None) else self.unet
        )

        sampling_unet.eval()
        self.vae.eval()
        self.text_encoder.eval()

        with torch.no_grad():
            # Tokenize prompt and get text encoder hidden states.
            text_inputs = self.tokenizer(
                prompt,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state

            # Prepare latents - either from input image or random
            latent_channel = self.unet.config.in_channels
            latent_channel -= 1 if self.args.mask_conditioning else 0
            latent_shape = (1, latent_channel, height // 8, width // 8)

            if input_image is not None:
                # Process input image if provided
                if isinstance(input_image, Image.Image):
                    # If PIL image, convert to tensor
                    input_image = transforms.ToTensor()(input_image).unsqueeze(0)
                    # Scale to [-1, 1]
                    input_image = 2.0 * input_image - 1.0

                # Make sure the image is on the correct device and in the right format
                input_image = input_image.to(device=self.device, dtype=self.args.dtype)[
                    None
                ]

                # Resize if needed
                if input_image.shape[-1] != height or input_image.shape[-2] != width:
                    input_image = F.interpolate(
                        input_image,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )

                # Encode the image to latent space
                latents = self.vae.encode(input_image).latent_dist.sample()
                latents = latents * 0.18215

                # Apply noise to the latents based on noise_strength
                if noise_strength > 0:
                    # Sample random noise
                    noise = torch.randn_like(latents)

                    # Add noise to the latents based on the noise strength
                    # When noise_strength is 1.0, it's fully random; when 0.0, it's the original image
                    if noise_strength < 1.0:
                        latents = (
                            latents * (1 - noise_strength) + noise * noise_strength
                        )
                    else:
                        latents = noise
            else:
                # No input image, use random latents
                latents = torch.randn(
                    latent_shape, device=self.device, dtype=self.args.dtype
                )

            # Optionally scale by the scheduler's init_noise_sigma if available.
            if hasattr(self.noise_scheduler, "init_noise_sigma"):
                # Only apply this to fully random latents or if noise_strength is 1.0
                if input_image is None or noise_strength >= 1.0:
                    latents = latents * self.noise_scheduler.init_noise_sigma
            
            step_latents = [latents.clone().detach()]

            # Set timesteps for the scheduler.
            self.noise_scheduler.set_timesteps(num_inference_steps)

            raw_mask = mask.clone().detach().cpu().numpy().squeeze() if mask is not None else None
            if self.args.mask_conditioning:
                if mask is not None:
                    if mask.ndim == 3:
                        # mask is of shape (1, H, W)
                        mask = mask.unsqueeze(0)
                    # mask is of shape (B, 1, H, W)
                    # resize mask to the latents size
                    mask = F.interpolate(
                        mask.float(),
                        size=(latents.shape[2], latents.shape[3]),
                        mode="nearest",
                    )
                    # binarize the mask
                    mask = (mask > 0).to(latents.dtype).to(latents.device)
                    # concatenate the mask to the latents
                else:
                    mask = torch.ones(
                        latents.shape[0], 1, latents.shape[2], latents.shape[3]
                    ).to(latents.device)
                mask = mask.to(latents.device)
                latents = torch.cat([latents, mask], dim=1)
            
            # Denoising loop.
            target_dtype = sampling_unet.conv_in.weight.dtype
            latents = latents.to(target_dtype)
            encoder_hidden_states = encoder_hidden_states.to(target_dtype)
            
            
            
            for t in self.noise_scheduler.timesteps:
                # In a full implementation you might incorporate classifier-free guidance here.
                if t.ndim == 0:
                    t = t.expand(latents.shape[0]).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=target_dtype):
                    noise_pred = sampling_unet(latents, t, encoder_hidden_states).sample
                unmasked_latents = latents[:, :-1, :, :] if self.args.mask_conditioning else latents
                latents = self.noise_scheduler.step(noise_pred, int(t[0].item()), unmasked_latents).prev_sample
                step_latents.append(latents.clone().detach())
                latents = torch.cat([latents, mask], dim=1) if self.args.mask_conditioning else latents

            # Decode the final latent into an image.
            # Scale latents back before decoding.
            if self.args.log_all_steps:
                # Save denoised image as a gif at each step for debugging
                image_list = []
                for i, step_latent in enumerate(step_latents):
                    step_latent_im = step_latent.to(self.vae.dtype) / 0.18215
                    step_latent_im = self.vae.decode(step_latent_im).sample
                    step_latent_im = (step_latent_im / 2 + 0.5).clamp(0, 1)
                    step_latent_im = step_latent_im.float().permute(0, 2, 3, 1).cpu().numpy()[0]
                    if self.args.scale_to_0_1:
                        step_latent_im = (step_latent_im - step_latent_im.min()) / (step_latent_im.max() - step_latent_im.min())
                    step_latent_im = (step_latent_im * 255).astype("uint8")
                    step_latent_im = Image.fromarray(step_latent_im)
                    # step_latent_im.save(f"tmp/stepwise/latents_step_{i}.png")
                    image_list.append(step_latent_im)
                # Save as mp4
                os.makedirs(f"{log_dir}/stepwise_{self.args.scheduler_type}/", exist_ok=True)
                output_path = f"{log_dir}/stepwise_{self.args.scheduler_type}/latents_{index}_step_{num_inference_steps}.mp4"
                images_to_video(image_list, output_path, fps=len(image_list) // 2)
                # Save the last image as a separate file
                last_image = np.array(image_list[-1])
                if raw_mask is not None and self.args.mask_postprocess:
                    last_image = background_masking(last_image, raw_mask)
                last_image = Image.fromarray(last_image).convert("L")
                last_image.save(
                    f"{log_dir}/stepwise_{self.args.scheduler_type}/latents_{index}_step_{num_inference_steps}_last.png"
                )
            latents = latents.to(self.vae.dtype)
            latents = latents[:, :-1, :, :] if self.args.mask_conditioning else latents
            latents = latents / 0.18215
            decoded = self.vae.decode(latents).sample
            # Convert image tensor from [-1, 1] to [0, 1]
            image = (decoded / 2 + 0.5).clamp(0, 1)
            # Rearrange to (H, W, C) and convert to numpy.
            image = image.float().cpu().permute(0, 2, 3, 1).numpy()[0]
            # scale to 0~1
            if self.args.scale_to_0_1:
                image = (image - image.min()) / (image.max() - image.min())
            image = (image * 255).astype("uint8")
            if raw_mask is not None and self.args.mask_postprocess:
                image = background_masking(image, raw_mask)
            return image

    def on_train_epoch_end(self):
        """Sample and log images at the end of each training epoch."""
        if not self.logger:
            return

        # Set to eval mode for inference
        self.eval()

        # Sample prompts for generating diverse images (text-to-image)
        t2i_prompts = self.sample_training_prompts[:4]
        # Ensure we have enough prompts
        if len(t2i_prompts) < 4:
            t2i_prompts += ["A X-ray mammography"] * (4 - len(t2i_prompts))

        # Generate text-to-image samples
        t2i_images = []
        with torch.no_grad():
            for idx, prompt in enumerate(t2i_prompts):
                # Use smaller images and fewer steps for speed
                
                mask = None
                if self.args.mask_conditioning and self.sample_training_masks is not None:
                    mask = self.sample_training_masks[idx].unsqueeze(0)
                
                generated_image = self.sample_image(
                    prompt=prompt, 
                    num_inference_steps=self.args.num_inference_steps, 
                    height=self.args.image_size, 
                    width=self.args.image_size, 
                    mask=mask,
                    index=idx,
                )

                # Convert to PIL Image for logging
                if generated_image.max() < 1.0:
                    generated_image = (generated_image * 255).astype("uint8")
                pil_image = Image.fromarray(generated_image).convert("L")
                t2i_images.append(pil_image)

        # Create dictionary for text-to-image samples
        t2i_image_dict = {
            f"t2i_sample_{i}": WandBImage(img, caption=f"T2I: {cap}")
            for i, (img, cap) in enumerate(zip(t2i_images, t2i_prompts))
        }

        # Generate image-to-image samples if we have stored training images
        i2i_image_dict = {}
        if self.sample_training_images is not None:
            i2i_images = []
            orig_images = []
            i2i_captions = []

            # Define different noise strengths to showcase image-to-image generation with varying fidelity
            noise_strengths = [0.99, 0.95, 0.9, 0.8]

            for idx, (input_img, prompt) in enumerate(
                zip(self.sample_training_images, self.sample_training_prompts)
            ):
                if idx >= len(noise_strengths):
                    break

                # First, convert the input image to a format suitable for visualization
                orig_img = (input_img.detach().float().cpu() / 2 + 0.5).clamp(0, 1)
                orig_img = orig_img.permute(1, 2, 0).numpy()
                orig_pil = Image.fromarray((orig_img * 255).astype("uint8")).convert(
                    "L"
                )
                orig_images.append(orig_pil)

                # Generate image-to-image with the corresponding noise strength
                noise_strength = noise_strengths[idx]
                i2i_caption = f"I2I (noise={noise_strength}): {prompt}"
                i2i_captions.append(i2i_caption)
                
                mask = None
                if self.args.mask_conditioning and self.sample_training_masks is not None:
                    mask = self.sample_training_masks[idx].unsqueeze(0)

                # Generate the image-to-image sample
                i2i_generated = self.sample_image(
                    prompt=prompt,
                    num_inference_steps=self.args.num_inference_steps,
                    height=self.args.image_size,
                    width=self.args.image_size,
                    input_image=input_img,
                    noise_strength=noise_strength,
                    mask=mask,
                    index=idx+len(t2i_prompts),
                )

                # Convert to PIL Image for logging
                if i2i_generated.max() < 1.0:
                    i2i_generated = (i2i_generated * 255).astype("uint8")
                i2i_pil = Image.fromarray(i2i_generated).convert("L")
                i2i_images.append(i2i_pil)

            # Create dictionary for original images and image-to-image samples
            for i, (orig, gen, cap) in enumerate(
                zip(orig_images, i2i_images, i2i_captions)
            ):
                i2i_image_dict[f"orig_img_{i}"] = WandBImage(
                    orig, caption=f"Original: {self.sample_training_prompts[i]}"
                )
                i2i_image_dict[f"i2i_sample_{i}"] = WandBImage(gen, caption=cap)

        # Combine all images for logging
        all_images_dict = {**t2i_image_dict, **i2i_image_dict}

        # Log all images using WandB
        self.logger.experiment.log(all_images_dict)

        num_t2i = len(t2i_images)
        num_i2i = len(i2i_image_dict) // 2  # Each I2I has original + generated
        print(
            f"Generated {num_t2i} text-to-image and {num_i2i} image-to-image samples at epoch {self.current_epoch}"
        )

        # Return to training mode
        self.train()
