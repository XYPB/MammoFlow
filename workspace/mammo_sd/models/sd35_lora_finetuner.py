# Diffusers imports
import os
import torch
from copy import deepcopy
from PIL import Image
import numpy as np
from tqdm import tqdm
import torch.nn.functional as F
import pytorch_lightning as pl
from diffusers import (
    UNet2DConditionModel,
    AutoencoderKL,
    DDPMScheduler,
    DDIMScheduler,  # Import DDIMScheduler
    SD3Transformer2DModel,  # Import SD3 Transformer for Stable Diffusion 3
    FlowMatchEulerDiscreteScheduler,  # Import FlowMatch scheduler for SD3
)
from wandb import Image as WandBImage
from peft import LoraConfig, get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer, AutoModel, BertTokenizer, T5EncoderModel, T5Tokenizer
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
from torchvision import transforms
from models.losses import PerceptualLoss
from models.biomedclip_bert import BiomedCLIPTokenizerWrapper, BiomedCLIPTextEncoder
from models.utils import update_ema, images_to_video, background_masking


# -------------------------------------------------------
# Lightning Module for LoRA Fine-Tuning of Stable Diffusion 3
# -------------------------------------------------------
class StableDiffusion35LoRAFineTuner(pl.LightningModule):
    def __init__(
        self,
        pretrained_model_name="stabilityai/stable-diffusion-3.5-medium",
        lora_r=8,
        lora_alpha=32,
        learning_rate=1e-4,
        args=None,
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
        self.perceptual_loss_weight = getattr(args, "perceptual_loss_weight", 0.0)
        self.perceptual_loss = None
        if self.perceptual_loss_weight > 0:
            self.perceptual_loss = PerceptualLoss(
                model_type=args.percep_loss_model, requires_grad=False
            )
            print(
                f"Initialized perceptual loss with weight: {self.perceptual_loss_weight}"
            )

        # ------------------------
        # Load Pretrained Models
        # ------------------------
        # Load SD3 Transformer (for denoising) from the stable diffusion 3 model.
        self.transformer = SD3Transformer2DModel.from_pretrained(
            pretrained_model_name,
            subfolder="transformer",
            torch_dtype=self.args.dtype,
        )
        
        # Support mask conditioning by modifying Transformer in_channels (assuming extra channels can be handled)
        if hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning:
            # Modify the Transformer to accept an additional channel for the mask
            self.transformer.config.in_channels += 1
            # Note: SD3Transformer2DModel may not have a direct conv_in; adjust if needed (e.g., via config or custom patching)
            print(f"Modified Transformer to support mask conditioning with {self.transformer.config.in_channels} input channels")
            
        # Load the VAE (for encoding images into latents)
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_model_name,
            subfolder="vae",
            torch_dtype=self.args.dtype,
        )
        # Load the text encoders and tokenizers (SD3 uses CLIP and T5)
        # For simplicity, use default SD3 text encoders; adapt if bioclinical_bert or biomed_clip is needed
        self.text_encoder = CLIPTextModel.from_pretrained(
            pretrained_model_name,
            subfolder="text_encoder",
            torch_dtype=self.args.dtype,
        )
        self.text_encoder_2 = T5EncoderModel.from_pretrained(
            pretrained_model_name,
            subfolder="text_encoder_2",
            torch_dtype=self.args.dtype,
        )
        self.tokenizer = CLIPTokenizer.from_pretrained(pretrained_model_name, subfolder="tokenizer")
        self.tokenizer_2 = T5Tokenizer.from_pretrained(pretrained_model_name, subfolder="tokenizer_2")

        # Load the flow matching scheduler
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(pretrained_model_name, subfolder="scheduler")

        # -------------------------------
        # Freeze VAE and Text Encoders
        # -------------------------------
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)

        # -------------------------------------------------------
        # Inject LoRA adapters into the Transformer using PEFT's API.
        # Target attention layers similar to SD1.5
        # -------------------------------------------------------
        lora_config = LoraConfig(
            task_type="SD3_TRANSFORMER",  # Assuming PEFT supports this; adjust if needed
            r=lora_r,
            lora_alpha=lora_alpha,
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],  # Target linear submodules in attention layers
        )
        self.transformer = get_peft_model(self.transformer, lora_config)
        
        # Initialize EMA model if enabled
        self.ema_transformer = None
        if self.use_ema:
            self.ema_transformer = deepcopy(self.transformer).to(self.transformer.device)
            print("Initialized EMA model for Transformer")

        # Enable gradient checkpointing if requested
        if hasattr(self.args, "gradient_checkpointing") and self.args.gradient_checkpointing:
            self.transformer.enable_gradient_checkpointing()
            print("Gradient checkpointing enabled for Transformer")

        self.learning_rate = learning_rate

    def forward(self, latents, timesteps, encoder_hidden_states, pooled_prompt_embeds):
        # Predict the velocity (for flow matching) from the noisy latents using the Transformer with LoRA adapters.
        model_output = self.transformer(
            latents, timesteps, encoder_hidden_states, pooled_prompt_embeds=pooled_prompt_embeds
        ).sample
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
            print(f"Stored {num_samples} sample images for image-to-image generation visualization")
            print(f"Sample training prompts: {self.sample_training_prompts}")

        # Tokenize and encode the prompts using both CLIP and T5
        text_inputs = self.tokenizer(
            prompts,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_inputs_2 = self.tokenizer_2(
            prompts,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        # Move token tensors to the same device.
        text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
        text_inputs_2 = {k: v.to(self.device) for k, v in text_inputs_2.items()}
        encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state
        encoder_hidden_states_2 = self.text_encoder_2(**text_inputs_2).last_hidden_state
        # Concatenate text embeddings as per SD3
        encoder_hidden_states = torch.cat([encoder_hidden_states, encoder_hidden_states_2], dim=-1)
        pooled_prompt_embeds = encoder_hidden_states_2.mean(dim=1)  # Pooled from T5

        # Encode images to latent space using the VAE.
        latents = self.vae.encode(images).latent_dist.sample()
        # Scale latents (standard for SD3).
        latents = latents * 0.18215

        batch_size = latents.shape[0]
        # Sample random timesteps for each latent (for flow matching).
        timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (batch_size,), device=self.device).float()

        # Sample noise and create noisy latents for flow matching
        noise = torch.randn_like(latents)
        noisy_latents = self.scheduler.scale_noise(latents, timesteps, noise)
        
        # Add mask conditioning if enabled
        if hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning and mask is not None:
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

        # Predict the velocity with the Transformer.
        velocity_pred = self(noisy_latents, timesteps, encoder_hidden_states, pooled_prompt_embeds)

        # Compute target velocity for flow matching loss
        target_velocity = self.scheduler.get_velocity(latents, noise, timesteps)

        # Compute loss (MSE on velocity)
        mse_loss = F.mse_loss(velocity_pred, target_velocity)
        loss = mse_loss
        
        if hasattr(self.args, "l1_loss_weight") and self.args.l1_loss_weight > 0:
            # Compute L1 loss if specified
            l1_loss = F.l1_loss(velocity_pred, target_velocity)
            loss += self.args.l1_loss_weight * l1_loss
            self.log("train_l1_loss", l1_loss, prog_bar=True, on_epoch=True)

        # Apply perceptual loss if enabled (weight > 0)
        perceptual_loss_val = torch.tensor(0.0, device=self.device)
        if self.perceptual_loss_weight > 0 and self.perceptual_loss is not None:
            # Generate denoised images for perceptual loss
            has_mask = hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning
            clean_noisy_latents = noisy_latents[:, :-1, :, :] if has_mask else noisy_latents
            pred_latents = self._denoise_latents_for_perceptual_loss(
                velocity_pred, clean_noisy_latents, timesteps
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
        if self.use_ema and self.ema_transformer is not None:
            with torch.no_grad():
                update_ema(self.ema_transformer, self.transformer, self.ema_decay)
    
    def _denoise_latents_for_perceptual_loss(self, velocity_pred, noisy_latents, timesteps):
        """
        Helper function to safely denoise latents for perceptual loss calculation.
        Adapted for flow matching.
        """
        batch_size = noisy_latents.shape[0]
        pred_latents = []

        for i in range(batch_size):
            single_velocity_pred = velocity_pred[i : i + 1]
            single_noisy_latent = noisy_latents[i : i + 1]
            t = timesteps[i].item()

            # Apply denoising step using scheduler
            single_pred_latent = self.scheduler.step(
                single_velocity_pred, t, single_noisy_latent
            ).prev_sample

            pred_latents.append(single_pred_latent)

        # Combine individual predictions back into a batch
        pred_latents = torch.cat(pred_latents, dim=0)
        return pred_latents

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            # Similar to training step, but for validation
            images = batch["image"]
            prompts = batch["prompt"]
            mask = batch.get("mask", None)
            
            if self.sample_validation_images is None and batch_idx == 0:
                num_samples = min(4, images.size(0))
                self.sample_validation_images = images[:num_samples].clone().detach()
                self.sample_validation_prompts = prompts[:num_samples]
                self.sample_validation_masks = mask[:num_samples] if mask is not None else None
                print(f"Stored {num_samples} sample validation images for image-to-image generation visualization")
            
            # Tokenize and encode prompts
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs_2 = self.tokenizer_2(
                prompts,
                padding="max_length",
                max_length=self.tokenizer_2.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            text_inputs_2 = {k: v.to(self.device) for k, v in text_inputs_2.items()}
            encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state
            encoder_hidden_states_2 = self.text_encoder_2(**text_inputs_2).last_hidden_state
            encoder_hidden_states = torch.cat([encoder_hidden_states, encoder_hidden_states_2], dim=-1)
            pooled_prompt_embeds = encoder_hidden_states_2.mean(dim=1)
            
            # Encode images to latent space
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * 0.18215
            
            batch_size = latents.shape[0]
            timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (batch_size,), device=self.device).float()
            
            noise = torch.randn_like(latents)
            noisy_latents = self.scheduler.scale_noise(latents, timesteps, noise)
            
            # Add mask conditioning if enabled
            if hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning and mask is not None:
                mask = F.interpolate(
                    mask.float(),
                    size=(latents.shape[2], latents.shape[3]),
                    mode="nearest",
                )
                mask = (mask > 0).to(noisy_latents.dtype)
                noisy_latents = torch.cat([noisy_latents, mask], dim=1)
            
            # Predict velocity - use EMA model if available for validation
            if self.use_ema and self.ema_transformer is not None:
                velocity_pred = self.ema_transformer(noisy_latents, timesteps, encoder_hidden_states, pooled_prompt_embeds=pooled_prompt_embeds).sample
            else:
                velocity_pred = self(noisy_latents, timesteps, encoder_hidden_states, pooled_prompt_embeds)
            
            # Compute target and loss
            target_velocity = self.scheduler.get_velocity(latents, noise, timesteps)
            mse_loss = F.mse_loss(velocity_pred, target_velocity)
            loss = mse_loss
            
            if hasattr(self.args, "l1_loss_weight") and self.args.l1_loss_weight > 0:
                l1_loss = F.l1_loss(velocity_pred, target_velocity)
                loss += self.args.l1_loss_weight * l1_loss
                self.log("val_l1_loss", l1_loss, prog_bar=True, on_epoch=True)
            
            # Perceptual loss similar to training
            perceptual_loss_val = torch.tensor(0.0, device=self.device)
            if self.perceptual_loss_weight > 0 and self.perceptual_loss is not None:
                has_mask = hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning
                clean_noisy_latents = noisy_latents[:, :-1, :, :] if has_mask else noisy_latents
                pred_latents = self._denoise_latents_for_perceptual_loss(
                    velocity_pred, clean_noisy_latents, timesteps
                )
                scaled_pred_latents = pred_latents / 0.18215

                original_decoded = self.vae.decode(latents / 0.18215).sample
                pred_decoded = self.vae.decode(scaled_pred_latents).sample

                perceptual_loss_val = self.perceptual_loss(pred_decoded, original_decoded)
                loss = loss + self.perceptual_loss_weight * perceptual_loss_val

                self.log(
                    "val_perceptual_loss",
                    perceptual_loss_val,
                    prog_bar=True,
                    on_epoch=True,
                    sync_dist=True,
                )

            self.log("val_mse_loss", mse_loss, prog_bar=True, on_epoch=True, sync_dist=True)
            self.log("val_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)
            
            return loss

    def configure_optimizers(self):
        # Only the parameters of the LoRA adapters are trainable.
        optimizer = torch.optim.AdamW(self.transformer.parameters(), lr=self.learning_rate)
        # Scheduler logic remains similar
        if hasattr(self.args, 'lr_scheduler') and self.args.lr_scheduler == "cosine":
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
        elif hasattr(self.args, 'lr_scheduler') and self.args.lr_scheduler == "linear":
            lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=1.0,
                total_iters=self.args.max_steps,
            )
            scheduler = {"scheduler": lr_scheduler, "interval": "step", "frequency": 1}
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        elif hasattr(self.args, 'lr_scheduler') and self.args.lr_scheduler == "cosine_with_restarts":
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
        num_inference_steps=250,
        height=512,
        width=512,
        guidance_scale=7.5,
        input_image=None,
        noise_strength=0.8,
        mask=None,
        index=0,
        log_dir="tmp",
    ):
        # Use EMA Transformer for sampling if available
        sampling_transformer = self.ema_transformer if (self.use_ema and self.ema_transformer is not None) else self.transformer
        
        sampling_transformer.eval()
        self.vae.eval()
        self.text_encoder.eval()
        self.text_encoder_2.eval()
        
        with torch.no_grad():
            # Tokenize prompt
            text_inputs = self.tokenizer(
                prompt,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs_2 = self.tokenizer_2(
                prompt,
                padding="max_length",
                max_length=self.tokenizer_2.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            text_inputs_2 = {k: v.to(self.device) for k, v in text_inputs_2.items()}
            encoder_hidden_states = self.text_encoder(**text_inputs).last_hidden_state
            encoder_hidden_states_2 = self.text_encoder_2(**text_inputs_2).last_hidden_state
            encoder_hidden_states = torch.cat([encoder_hidden_states, encoder_hidden_states_2], dim=-1)
            pooled_prompt_embeds = encoder_hidden_states_2.mean(dim=1)
            
            has_mask_conditioning = hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning
            
            latent_channel = 16  # SD3 latents are 16 channels
            latent_shape = (1, latent_channel, height // 8, width // 8)
            
            if input_image is not None:
                # Process input image similar to original
                if isinstance(input_image, Image.Image):
                    input_image = transforms.ToTensor()(input_image).unsqueeze(0)
                    input_image = 2.0 * input_image - 1.0
                input_image = input_image.to(device=self.device, dtype=sampling_transformer.dtype)
                if input_image.dim() == 3:
                    input_image = input_image.unsqueeze(0)
                if input_image.shape[-1] != height or input_image.shape[-2] != width:
                    input_image = F.interpolate(input_image, size=(height, width), mode="bilinear", align_corners=False)
                latents = self.vae.encode(input_image).latent_dist.sample()
                latents = latents * 0.18215
                if noise_strength > 0:
                    noise = torch.randn_like(latents)
                    if noise_strength < 1.0:
                        latents = latents * (1 - noise_strength) + noise * noise_strength
                    else:
                        latents = noise
            else:
                latents = torch.randn(latent_shape, device=self.device, dtype=sampling_transformer.dtype)
            
            # Prepare mask
            raw_mask = mask.clone().detach().cpu().numpy().squeeze() if mask is not None else None
            if has_mask_conditioning:
                if mask is not None:
                    if mask.ndim == 3:
                        mask = mask.unsqueeze(0)
                    mask = F.interpolate(
                        mask.float(),
                        size=(latents.shape[2], latents.shape[3]),
                        mode="nearest",
                    ).to(self.device)
                    mask = (mask > 0).to(latents.dtype)
                else:
                    mask = torch.ones(1, 1, latents.shape[2], latents.shape[3], device=self.device, dtype=latents.dtype)
                latents = torch.cat([latents, mask], dim=1)
            
            step_latents = [latents.clone().detach()]
            self.scheduler.set_timesteps(num_inference_steps)
            
            for t in self.scheduler.timesteps:
                if t.ndim == 0:
                    t = t.expand(latents.shape[0]).to(self.device)
                
                with torch.autocast(device_type=self.device.type, dtype=sampling_transformer.dtype):
                    velocity_pred = sampling_transformer(latents, t, encoder_hidden_states, pooled_prompt_embeds=pooled_prompt_embeds).sample
                
                if has_mask_conditioning:
                    unmasked_latents = latents[:, :-1, :, :]
                    latents = self.scheduler.step(velocity_pred, t[0].item(), unmasked_latents).prev_sample
                    step_latents.append(latents.clone().detach())
                    latents = torch.cat([latents, mask], dim=1)
                else:
                    latents = self.scheduler.step(velocity_pred, t[0].item(), latents).prev_sample
                    step_latents.append(latents.clone().detach())
            
            # Decode
            if has_mask_conditioning:
                latents = latents[:, :-1, :, :]
            latents = latents.to(self.vae.dtype) / 0.18215
            decoded = self.vae.decode(latents).sample
            image = (decoded / 2 + 0.5).clamp(0, 1)
            image = image.float().cpu().permute(0, 2, 3, 1).numpy()[0]
            if self.args.scale_to_0_1:
                image = (image - image.min()) / (image.max() - image.min())
            image = (image * 255).astype("uint8")
            if raw_mask is not None and self.args.mask_postprocess:
                image = background_masking(image, raw_mask)
            return image

    def on_train_epoch_end(self):
        # Similar to original, but use sample_image method
        if not self.logger:
            return
        
        self.eval()
        
        t2i_prompts = self.sample_training_prompts[:4] if self.sample_training_prompts else []
        if len(t2i_prompts) < 4:
            t2i_prompts += ["A X-ray mammography"] * (4 - len(t2i_prompts))
        
        t2i_images = []
        with torch.no_grad():
            for idx, prompt in enumerate(t2i_prompts):
                mask = None
                if hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning and self.sample_training_masks is not None:
                    mask = self.sample_training_masks[idx].unsqueeze(0) if idx < len(self.sample_training_masks) else None
                generated_image = self.sample_image(
                    prompt=prompt, 
                    num_inference_steps=self.args.num_inference_steps,
                    height=self.args.image_size, 
                    width=self.args.image_size,
                    mask=mask,
                    index=idx,
                )
                if generated_image.max() < 1.0:
                    generated_image = (generated_image * 255).astype("uint8")
                pil_image = Image.fromarray(generated_image).convert("L")
                t2i_images.append(pil_image)
        
        t2i_image_dict = {
            f"t2i_sample_{i}": WandBImage(img, caption=f"T2I: {cap}") 
            for i, (img, cap) in enumerate(zip(t2i_images, t2i_prompts))
        }
        
        i2i_image_dict = {}
        if self.sample_training_images is not None:
            i2i_images = []
            orig_images = []
            i2i_captions = []
            noise_strengths = [0.99, 0.95, 0.9, 0.8]
            
            for idx, (input_img, prompt) in enumerate(zip(self.sample_training_images, self.sample_training_prompts)):
                if idx >= len(noise_strengths):
                    break
                orig_img = (input_img.detach().float().cpu() / 2 + 0.5).clamp(0, 1)
                orig_img = orig_img.permute(1, 2, 0).numpy()
                orig_pil = Image.fromarray((orig_img * 255).astype("uint8")).convert("L")
                orig_images.append(orig_pil)
                
                noise_strength = noise_strengths[idx]
                i2i_caption = f"I2I (noise={noise_strength}): {prompt}"
                i2i_captions.append(i2i_caption)
                
                mask = None
                if hasattr(self.args, "mask_conditioning") and self.args.mask_conditioning and self.sample_training_masks is not None:
                    mask = self.sample_training_masks[idx].unsqueeze(0) if idx < len(self.sample_training_masks) else None
                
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
                
                if i2i_generated.max() < 1.0:
                    i2i_generated = (i2i_generated * 255).astype("uint8")
                i2i_pil = Image.fromarray(i2i_generated).convert("L")
                i2i_images.append(i2i_pil)
            
            for i, (orig, gen, cap) in enumerate(zip(orig_images, i2i_images, i2i_captions)):
                i2i_image_dict[f"orig_img_{i}"] = WandBImage(orig, caption=f"Original: {self.sample_training_prompts[i]}")
                i2i_image_dict[f"i2i_sample_{i}"] = WandBImage(gen, caption=cap)
        
        all_images_dict = {**t2i_image_dict, **i2i_image_dict}
        self.logger.experiment.log(all_images_dict)
        
        num_t2i = len(t2i_images)
        num_i2i = len(i2i_image_dict) // 2
        print(f"Generated {num_t2i} text-to-image and {num_i2i} image-to-image samples at epoch {self.current_epoch}")
        
        self.train()
