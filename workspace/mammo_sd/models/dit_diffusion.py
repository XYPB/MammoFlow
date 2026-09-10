# Diffusers imports
import torch
from copy import deepcopy
import torch.nn as nn
from PIL import Image
import torch.nn.functional as F
import pytorch_lightning as pl
from diffusers import (
    DDPMScheduler,
    AutoencoderKL,
)
from wandb import Image as WandBImage
from transformers import CLIPTextModel, CLIPTokenizer
from cosine_annealing_warmup import CosineAnnealingWarmupRestarts
from torchvision import transforms

from models.dit import DiT_models
from models.losses import PerceptualLoss
from models.utils import update_ema


# Custom DiT class to support text conditioning
class DiTWithTextCondition(torch.nn.Module):
    def __init__(self, base_dit, text_embed_dim=768):
        super().__init__()
        self.base_dit = base_dit
        self.hidden_size = self.base_dit.blocks[0].attn.qkv.in_features
        
        # Replace the y_embedder label conditioning with text conditioning
        # Create a projection layer from text embedding dimension to DiT condition dimension
        self.text_projection = torch.nn.Linear(text_embed_dim, self.hidden_size)
        
        self.base_dit.y_embedder = nn.Identity()  # Disable class label conditioning
        
        # Initialize with small weights to prevent training instability
        torch.nn.init.normal_(self.text_projection.weight, std=0.02)
        torch.nn.init.zeros_(self.text_projection.bias)
    
    def forward(self, x, t, text_embeds):
        """
        Forward pass with text embeddings instead of class labels
        x: (N, C, H, W) tensor of spatial inputs (latent representations of images)
        t: (N,) tensor of diffusion timesteps
        text_embeds: (N, text_embed_dim) tensor of text embeddings from CLIP
        """
        # Patch embed the input
        x = self.base_dit.x_embedder(x) + self.base_dit.pos_embed  
        
        # Time embedding
        t = self.base_dit.t_embedder(t)  
        
        # Project text embedding to the right dimension
        if self.text_projection.weight.dtype != text_embeds.dtype:
            self.text_projection = self.text_projection.to(text_embeds.dtype)
        y = self.text_projection(text_embeds)  
        
        # Combine time and text embeddings for conditioning
        c = t + y  
        
        # Pass through transformer blocks
        for block in self.base_dit.blocks:
            x = block(x, c)  
            
        # Final layer
        x = self.base_dit.final_layer(x, c)  
        
        # Unpatchify to get the output image
        x = self.base_dit.unpatchify(x)  
        
        return x
        
    def unpatchify(self, x):
        """Delegate to base model"""
        return self.base_dit.unpatchify(x)



# ---------------------------------------------------------
# Lightning Module for DiT Diffusion Model Training 
# ---------------------------------------------------------
class DiTDiffusionModel(pl.LightningModule):
    def __init__(
        self,
        pretrained_vae_name="stable-diffusion-v1-5/stable-diffusion-v1-5",
        dit_model_type="DiT-S/4",  # Options: "DiT-S/2", "DiT-B/4", "DiT-L/2", etc.
        learning_rate=1e-4,
        args=None,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.args = args
        # Store sample images for visualization
        self.sample_training_images = None
        self.sample_training_labels = None
        self.sample_training_prompts = None
        # Store sample images from validation set
        self.sample_validation_images = None
        self.sample_validation_labels = None
        self.sample_validation_prompts = None
        # EMA settings
        self.use_ema = args.use_ema if hasattr(args, "use_ema") else False
        self.ema_decay = args.ema_decay if hasattr(args, "ema_decay") else 0.9999

        # Flag to use language conditioning instead of class labels
        self.use_language_conditioning = False
        if hasattr(self.args, "dit_lang_cond") and self.args.dit_lang_cond:
            self.use_language_conditioning = True
            print("Initializing DiT with language conditioning enabled")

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
        # Initialize VAE for encoding/decoding images
        # ------------------------
        self.vae = AutoencoderKL.from_pretrained(
            pretrained_vae_name,
            subfolder="vae",
            torch_dtype=self.args.dtype,
        )
        
        # Get information about the latent dimensions
        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)
        latent_channels = self.vae.config.latent_channels  # typically 4 for SD VAE

        # ------------------------
        # Initialize CLIP text encoder if using language conditioning
        # ------------------------
        self.text_encoder = None
        self.tokenizer = None
        if self.use_language_conditioning:
            self.text_encoder = CLIPTextModel.from_pretrained(
                pretrained_vae_name,
                subfolder="text_encoder",
                torch_dtype=self.args.dtype,
            )
            self.tokenizer = CLIPTokenizer.from_pretrained(
                pretrained_vae_name, subfolder="tokenizer"
            )
            # Freeze text encoder weights
            self.text_encoder.requires_grad_(False)
            print("Loaded CLIP text encoder and tokenizer for language conditioning")

        # ------------------------
        # Initialize DiT model
        # ------------------------
        # Select the DiT model based on provided type
        if dit_model_type not in DiT_models:
            raise ValueError(
                f"Unknown DiT model type: {dit_model_type}. Available models: {list(DiT_models.keys())}"
            )
        
        # Initialize DiT model
        model_fn = DiT_models[dit_model_type]
        
        # For class conditioning, we need to determine the number of classes from the dataset
        if args.pred_density:
            num_classes = 4
        elif args.pred_mass or args.pred_calc:
            num_classes = 2
        elif args.vindr:
            num_classes = 5
        elif args.screen_only:
            num_classes = 3
        else:
            num_classes = 7
            
        print(f"Initializing DiT model with {num_classes} classes for conditioning")
        
        # Create the base DiT model with the right input/output dimensions
        base_dit = model_fn(
            input_size=args.image_size // self.vae_scale_factor,
            in_channels=latent_channels,
            num_classes=num_classes,
            learn_sigma=False,  # Not to predict noise and variance for now
        )

        # Apply weight initialization to ensure truly random starting point
        def _init_weights(module):
            if isinstance(
                module, (torch.nn.Linear, torch.nn.Conv2d, torch.nn.ConvTranspose2d)
            ):
                torch.nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)

        # Apply the initialization function
        base_dit.apply(_init_weights)

        # If language conditioning is enabled, wrap the base DiT with our text conditioning model
        if self.use_language_conditioning:
            text_embed_dim = self.text_encoder.config.hidden_size  # CLIP text hidden size
            self.model = DiTWithTextCondition(base_dit, text_embed_dim=text_embed_dim)
            print(f"Applied text conditioning wrapper to DiT model (text dim: {text_embed_dim})")
        else:
            self.model = base_dit
            
        print(f"DiT model initialized with configuration: {dit_model_type}")

        # Initialize EMA model if enabled
        self.ema_model = None
        if self.use_ema:
            # Create an EMA copy of the model
            self.ema_model = deepcopy(self.model).to(self.device)

        # Enable gradient checkpointing if requested
        if (
            hasattr(self.args, "gradient_checkpointing")
            and self.args.gradient_checkpointing
        ):
            if self.use_language_conditioning:
                self.model.base_dit.blocks.apply(lambda module: setattr(module, 'checkpoint', True))
            else:
                self.model.blocks.apply(lambda module: setattr(module, 'checkpoint', True))
                
            print("Gradient checkpointing enabled for DiT model")

        # Calculate and print approximate model size
        model_params = sum(p.numel() for p in self.model.parameters())
        print(
            f"DiT model parameter count: {model_params:,} ({model_params/(1000*1000):.2f}M parameters)"
        )

        # Freeze VAE
        self.vae.requires_grad_(False)

        # Load the noise scheduler
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            pretrained_vae_name, subfolder="scheduler"
        )

        self.learning_rate = learning_rate

    def forward(self, latents, timesteps, conditioning):
        """
        Forward pass where conditioning can be either class indices or text embeddings
        depending on the model configuration.
        """
        # Predict the noise residual with the DiT model
        model_pred = self.model(latents, timesteps, conditioning)
        return model_pred

    def training_step(self, batch, batch_idx):
        # Get images from the batch
        images = batch["image"]  # Expected shape: (B, 3, H, W) normalized to [-1, 1]
        
        # Handle conditioning based on whether we're using language or class labels
        if self.use_language_conditioning:
            # Get prompts and encode them with CLIP
            prompts = batch["prompt"]
            
            # Store prompts for visualization
            if self.sample_training_images is None and batch_idx == 0:
                # Store up to 4 samples
                num_samples = min(4, images.size(0))
                self.sample_training_images = images[:num_samples].clone().detach()
                self.sample_training_prompts = prompts[:num_samples]
                print(f"Stored {num_samples} sample images and prompts for visualization")
                print(f"Sample prompts: {self.sample_training_prompts}")
                
            # Tokenize and encode the prompts
            text_inputs = self.tokenizer(
                prompts,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
            with torch.no_grad():
                conditioning = self.text_encoder(**text_inputs).last_hidden_state[:, -1, :]  # Use the [EOT] token embedding
        else:
            # For class conditioning, use class labels (one-hot encoded)
            class_labels = batch["label"]
            
            # Convert one-hot to class indices if needed by the model
            if len(class_labels.shape) > 1 and class_labels.shape[1] > 1:
                # Convert one-hot to indices
                conditioning = torch.argmax(class_labels, dim=1)
            else:
                conditioning = class_labels

            # Store sample images from the first batch for visualization
            if self.sample_training_images is None and batch_idx == 0:
                # Store up to 4 samples
                num_samples = min(4, images.size(0))
                self.sample_training_images = images[:num_samples].clone().detach()
                self.sample_training_labels = class_labels[:num_samples]
                print(f"Stored {num_samples} sample images for visualization")

        # Encode images to latent space using the VAE
        with torch.no_grad():
            latents = self.vae.encode(images).latent_dist.sample()
            latents = latents * 0.18215  # SD VAE scaling factor

        batch_size = latents.shape[0]
        
        # Sample random timesteps for diffusion process
        timesteps = torch.randint(
            1,
            self.noise_scheduler.config.num_train_timesteps,
            (batch_size,),
            device=self.device,
        ).long()

        # Sample noise and add it to the latents according to the noise scheduler
        noise = torch.randn_like(latents)
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # Predict the noise using the DiT model
        noise_pred = self(noisy_latents, timesteps, conditioning)

        # Compute MSE loss between the predicted and true noise
        if hasattr(self.args, "loss_type") and self.args.loss_type == "l1":
            mse_loss = F.l1_loss(noise_pred, noise)
        else:
            mse_loss = F.mse_loss(noise_pred, noise)

        # Start with MSE loss as our total loss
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
            pred_latents = self._denoise_latents_for_perceptual_loss(
                noise_pred, noisy_latents, timesteps
            )
            scaled_pred_latents = pred_latents / 0.18215

            # Decode to pixel space for both original and predicted images
            with torch.no_grad():
                # Use VAE to decode original latents
                original_decoded = self.vae.decode(latents / 0.18215).sample

            # Decode the predicted latents to pixel space
            pred_decoded = self.vae.decode(scaled_pred_latents).sample

            # Apply perceptual loss between decoded images
            perceptual_loss_val = self.perceptual_loss(pred_decoded, original_decoded)

            # Add weighted perceptual loss to total loss
            loss = loss + self.perceptual_loss_weight * perceptual_loss_val

            # Log perceptual loss
            self.log(
                "train_perceptual_loss",
                perceptual_loss_val,
                prog_bar=True,
                on_step=True,
                on_epoch=True,
            )

        # Log losses
        self.log("train_mse_loss", mse_loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)

        return loss
        
    # Add EMA update at the right time (after optimizer step)
    def optimizer_step(self, *args, **kwargs):
        # Call parent class optimizer_step
        super().optimizer_step(*args, **kwargs)
        
        # After optimizer step, update EMA model
        if self.use_ema and self.ema_model is not None:
            with torch.no_grad():
                update_ema(self.ema_model, self.model, self.ema_decay)

    def _denoise_latents_for_perceptual_loss(
        self, noise_pred, noisy_latents, timesteps
    ):
        """
        Helper function to safely denoise latents for perceptual loss calculation.
        Processes each latent with its corresponding timestep.

        Args:
            noise_pred: The predicted noise from the DiT model
            noisy_latents: The noisy latents to denoise
            timesteps: The corresponding timesteps for each latent

        Returns:
            Tensor of denoised latents
        """
        batch_size = noisy_latents.shape[0]
        pred_latents = []

        # Set up scheduler timesteps
        self.noise_scheduler.set_timesteps(
            self.noise_scheduler.config.num_train_timesteps
        )

        for i in range(batch_size):
            # Extract single sample elements
            single_noise_pred = noise_pred[i : i + 1]
            single_noisy_latent = noisy_latents[i : i + 1]
            t = timesteps[i].item()

            # Apply denoising step
            single_pred_latent = self.noise_scheduler.step(
                single_noise_pred, t, single_noisy_latent
            ).prev_sample

            pred_latents.append(single_pred_latent)

        # Combine individual predictions
        pred_latents = torch.cat(pred_latents, dim=0)
        return pred_latents

    def validation_step(self, batch, batch_idx):
        with torch.no_grad():
            # Get images
            images = batch["image"]
            
            # Handle conditioning based on whether we're using language or class labels
            if self.use_language_conditioning:
                # Get prompts and encode them with CLIP
                prompts = batch["prompt"]
                
                # Store prompts for visualization
                if self.sample_validation_images is None and batch_idx == 0:
                    # Store up to 4 samples
                    num_samples = min(4, images.size(0))
                    self.sample_validation_images = images[:num_samples].clone().detach()
                    self.sample_validation_prompts = prompts[:num_samples]
                    print(f"Stored {num_samples} validation images and prompts for visualization")
                    
                # Tokenize and encode the prompts
                text_inputs = self.tokenizer(
                    prompts,
                    padding="max_length",
                    max_length=self.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
                )
                text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                conditioning = self.text_encoder(**text_inputs).last_hidden_state[:, -1, :]  # Use the [EOT] token embedding
            else:
                # For class conditioning, use class labels
                class_labels = batch["label"]
                
                # Convert one-hot to class indices if needed
                if len(class_labels.shape) > 1 and class_labels.shape[1] > 1:
                    conditioning = torch.argmax(class_labels, dim=1)
                else:
                    conditioning = class_labels

                # Store sample images from validation set
                if self.sample_validation_images is None and batch_idx == 0:
                    num_samples = min(4, images.size(0))
                    self.sample_validation_images = images[:num_samples].clone().detach()
                    self.sample_validation_labels = class_labels[:num_samples]
                    print(f"Stored {num_samples} validation images for visualization")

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

            # Predict noise, use EMA model if available for validation
            if self.use_ema and self.ema_model is not None:
                noise_pred = self.ema_model(noisy_latents, timesteps, conditioning)
            else:
                noise_pred = self(noisy_latents, timesteps, conditioning)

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

            # Apply perceptual loss if enabled
            perceptual_loss_val = torch.tensor(0.0, device=self.device)
            if self.perceptual_loss_weight > 0 and self.perceptual_loss is not None:
                # Generate denoised images for perceptual loss
                pred_latents = self._denoise_latents_for_perceptual_loss(
                    noise_pred, noisy_latents, timesteps
                )
                scaled_pred_latents = pred_latents / 0.18215

                # Decode to pixel space for original and predicted images
                original_decoded = self.vae.decode(latents / 0.18215).sample
                pred_decoded = self.vae.decode(scaled_pred_latents).sample

                # Apply perceptual loss
                perceptual_loss_val = self.perceptual_loss(
                    pred_decoded, original_decoded
                )

                # Add weighted perceptual loss to total loss
                loss = loss + self.perceptual_loss_weight * perceptual_loss_val

                # Log perceptual loss
                self.log(
                    "val_perceptual_loss",
                    perceptual_loss_val,
                    prog_bar=True,
                    on_epoch=True,
                    sync_dist=True,
                )

            # Log losses
            self.log(
                "val_mse_loss", mse_loss, prog_bar=True, on_epoch=True, sync_dist=True
            )
            self.log("val_loss", loss, prog_bar=True, on_epoch=True, sync_dist=True)

            return loss

    def configure_optimizers(self):
        # Configure optimizer for the DiT model
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        
        # Configure learning rate scheduler based on args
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
    # Sampling method for conditional generation
    # ----------------------------------------
    def sample_image(
        self,
        conditioning,  # Can be class_index (int) or prompt (str)
        num_inference_steps=100,
        height=512,
        width=512, 
        input_image=None,  # Optional input image for image-to-image generation
        noise_strength=0.8,  # Controls amount of noise to add to input image latent (0.0 to 1.0)
    ):
        # Use EMA model for sampling if available, otherwise use regular model
        sampling_model = self.ema_model if (self.use_ema and self.ema_model is not None) else self.model
        
        self.vae.eval()
        if self.text_encoder is not None:
            self.text_encoder.eval()
        
        with torch.no_grad():
            # Process conditioning based on model type
            if self.use_language_conditioning:
                # Process prompt through CLIP text encoder
                if isinstance(conditioning, str):
                    prompt = conditioning
                    # Tokenize and encode the prompt
                    text_inputs = self.tokenizer(
                        prompt,
                        padding="max_length",
                        max_length=self.tokenizer.model_max_length,
                        truncation=True,
                        return_tensors="pt",
                    )
                    text_inputs = {k: v.to(self.device) for k, v in text_inputs.items()}
                    text_embeddings = self.text_encoder(**text_inputs).last_hidden_state[:, -1, :]  # Use [EOT] token
                else:
                    # Assume conditioning is already text embeddings
                    text_embeddings = conditioning.to(self.device)
                
                model_conditioning = text_embeddings
            else:
                # Process class index for class conditioning
                if isinstance(conditioning, int):
                    class_indices = torch.tensor([conditioning], device=self.device)
                else:
                    class_indices = conditioning.to(self.device)
                
                model_conditioning = class_indices
            
            # Prepare latents - either from input image or random noise
            latent_height = height // self.vae_scale_factor
            latent_width = width // self.vae_scale_factor
            latent_shape = (1, self.vae.config.latent_channels, latent_height, latent_width)

            if input_image is not None:
                # Process input image if provided
                if isinstance(input_image, Image.Image):
                    # Convert PIL image to tensor
                    input_image = transforms.ToTensor()(input_image).unsqueeze(0)
                    # Scale to [-1, 1]
                    input_image = 2.0 * input_image - 1.0

                # Move image to device
                input_image = input_image.to(device=self.device, dtype=self.args.dtype)

                # Resize if needed
                if input_image.shape[-1] != height or input_image.shape[-2] != width:
                    input_image = F.interpolate(
                        input_image,
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )

                # Encode to latent
                if input_image.ndim == 3:
                    input_image = input_image.unsqueeze(0)
                latents = self.vae.encode(input_image).latent_dist.sample()
                latents = latents * 0.18215

                # Apply noise to latents based on noise_strength
                if noise_strength > 0:
                    noise = torch.randn_like(latents)
                    if noise_strength < 1.0:
                        latents = latents * (1 - noise_strength) + noise * noise_strength
                    else:
                        latents = noise
            else:
                # Use random latents
                latents = torch.randn(
                    latent_shape, device=self.device, dtype=self.args.dtype
                )

                # Scale by noise scheduler's init_noise_sigma if available
                if hasattr(self.noise_scheduler, "init_noise_sigma"):
                    latents = latents * self.noise_scheduler.init_noise_sigma

            # Set timesteps for denoising
            self.noise_scheduler.set_timesteps(num_inference_steps)

            # Denoising loop
            if self.use_language_conditioning:
                target_dtype = sampling_model.base_dit.x_embedder.proj.weight.dtype
            else:
                target_dtype = sampling_model.x_embedder.proj.weight.dtype
            latents = latents.to(target_dtype)
            for t in self.noise_scheduler.timesteps:
                # Predict noise using the sampling model (could be EMA or regular)
                # add batch dim to t if needed
                if t.ndim == 0:
                    t = t.expand(latents.shape[0]).to(self.device)
                noise_pred = sampling_model(latents, t, model_conditioning)
                latents = self.noise_scheduler.step(noise_pred, int(t[0].item()), latents).prev_sample
            
            latents = latents.to(self.vae.dtype)
            # Decode the final latent to an image
            latents = latents / 0.18215
            decoded = self.vae.decode(latents).sample
            
            # Convert image from [-1, 1] to [0, 1]
            image = (decoded / 2 + 0.5).clamp(0, 1)
            
            # Convert to numpy array
            image = image.float().cpu().permute(0, 2, 3, 1).numpy()[0]
            
            return image

    def on_train_epoch_end(self):
        """Generate and log sample images at the end of each training epoch"""
        if not self.logger:
            return

        # Set to eval mode for inference
        self.eval()
        
        # Different visualization based on whether we're using language or class conditioning
        if self.use_language_conditioning:
            # Sample prompts for generating text-conditioned images
            t2i_prompts = self.sample_training_prompts[:4]  # Use the first 4 prompts for visualization
            # Ensure we have enough prompts
            if len(t2i_prompts) < 4:
                t2i_prompts += ["A X-ray mammography"] * (4 - len(t2i_prompts))
            
            # Generate text-to-image samples
            t2i_images = []
            with torch.no_grad():
                for prompt in t2i_prompts:
                    # Use fewer steps to speed up epoch end visualization
                    generated_image = self.sample_image(
                        conditioning=prompt, 
                        num_inference_steps=900, 
                        height=self.args.image_size, 
                        width=self.args.image_size
                    )

                    # Convert to PIL Image for logging
                    pil_image = Image.fromarray(
                        (generated_image * 255).astype("uint8")
                    ).convert("L")  # Convert to grayscale
                    t2i_images.append(pil_image)

            # Create dictionary of text-conditioned samples
            t2i_image_dict = {
                f"t2i_sample_{i}": WandBImage(img, caption=f"Prompt: {cap}")
                for i, (img, cap) in enumerate(zip(t2i_images, t2i_prompts))
            }
            
            # Generate image-to-image samples if we have training samples
            i2i_image_dict = {}
            if self.sample_training_images is not None and self.sample_training_prompts is not None:
                i2i_images = []
                orig_images = []
                i2i_captions = []

                # Use a consistent noise strength
                noise_strengths = [0.9, 0.9, 0.9, 0.9]

                for idx, (input_img, prompt) in enumerate(zip(self.sample_training_images, self.sample_training_prompts)):
                    if idx >= len(noise_strengths):
                        break

                    # Convert input image for visualization
                    orig_img = (input_img.detach().float().cpu() / 2 + 0.5).clamp(0, 1)
                    orig_img = orig_img.permute(1, 2, 0).numpy()
                    orig_pil = Image.fromarray((orig_img * 255).astype("uint8")).convert("L")
                    orig_images.append(orig_pil)

                    # Generate image-to-image with the corresponding noise strength
                    noise_strength = noise_strengths[idx]
                    i2i_caption = f"I2I (noise={noise_strength}): {prompt}"
                    i2i_captions.append(i2i_caption)

                    # Generate the image-to-image sample
                    i2i_generated = self.sample_image(
                        conditioning=prompt,
                        num_inference_steps=900,
                        height=self.args.image_size,
                        width=self.args.image_size,
                        input_image=input_img,
                        noise_strength=noise_strength,
                    )

                    # Convert to PIL Image
                    i2i_pil = Image.fromarray(
                        (i2i_generated * 255).astype("uint8")
                    ).convert("L")
                    i2i_images.append(i2i_pil)

                # Create dictionary for original and image-to-image samples
                for i, (orig, gen, cap) in enumerate(
                    zip(orig_images, i2i_images, i2i_captions)
                ):
                    i2i_image_dict[f"orig_img_{i}"] = WandBImage(
                        orig, caption=f"Original: {self.sample_training_prompts[i]}"
                    )
                    i2i_image_dict[f"i2i_sample_{i}"] = WandBImage(gen, caption=cap)
        else:
            # Using class conditioning mode - generate class-to-image samples
            class_indices = [0, 1, 2, 3, 4]  # Assuming 5 classes (0-4)
            class_names = ["BIRADS 1", "BIRADS 2", "BIRADS 3", "BIRADS 4", "BIRADS 5"]
            
            # Generate class-to-image samples
            c2i_images = []
            with torch.no_grad():
                for class_idx in class_indices:
                    # Use fewer steps to speed up epoch end visualization
                    generated_image = self.sample_image(
                        conditioning=class_idx, 
                        num_inference_steps=900, 
                        height=self.args.image_size, 
                        width=self.args.image_size
                    )

                    # Convert to PIL Image for logging
                    pil_image = Image.fromarray(
                        (generated_image * 255).astype("uint8")
                    ).convert("L")  # Convert to grayscale
                    c2i_images.append(pil_image)

            # Create dictionary of class-to-image samples
            t2i_image_dict = {
                f"c2i_sample_{i}": WandBImage(img, caption=f"Class: {cap}")
                for i, (img, cap) in enumerate(zip(c2i_images, class_names))
            }

            # Generate image-to-image samples if we have training samples
            i2i_image_dict = {}
            if self.sample_training_images is not None:
                i2i_images = []
                orig_images = []
                i2i_captions = []

                # Use a consistent noise strength
                noise_strengths = [0.9, 0.9, 0.9, 0.9]

                for idx, input_img in enumerate(self.sample_training_images):
                    if idx >= len(noise_strengths):
                        break

                    # Get class label for this sample (convert from one-hot if needed)
                    if len(self.sample_training_labels[idx].shape) > 0 and self.sample_training_labels[idx].shape[0] > 1:
                        class_idx = torch.argmax(self.sample_training_labels[idx])
                    else:
                        class_idx = self.sample_training_labels[idx]

                    # Convert input image for visualization
                    orig_img = (input_img.detach().float().cpu() / 2 + 0.5).clamp(0, 1)
                    orig_img = orig_img.permute(1, 2, 0).numpy()
                    orig_pil = Image.fromarray((orig_img * 255).astype("uint8")).convert("L")
                    orig_images.append(orig_pil)

                    # Generate image-to-image with the corresponding noise strength
                    noise_strength = noise_strengths[idx]
                    i2i_caption = f"I2I (class={class_idx.item()}, noise={noise_strength})"
                    i2i_captions.append(i2i_caption)

                    # Generate the image-to-image sample
                    i2i_generated = self.sample_image(
                        conditioning=class_idx,
                        num_inference_steps=900,
                        height=self.args.image_size,
                        width=self.args.image_size,
                        input_image=input_img,
                        noise_strength=noise_strength,
                    )

                    # Convert to PIL Image
                    i2i_pil = Image.fromarray(
                        (i2i_generated * 255).astype("uint8")
                    ).convert("L")
                    i2i_images.append(i2i_pil)

                # Create dictionary for original and image-to-image samples
                for i, (orig, gen, cap) in enumerate(
                    zip(orig_images, i2i_images, i2i_captions)
                ):
                    class_idx = torch.argmax(self.sample_training_labels[i]).item() if len(self.sample_training_labels[i].shape) > 0 else self.sample_training_labels[i].item()
                    i2i_image_dict[f"orig_img_{i}"] = WandBImage(
                        orig, caption=f"Original: Class {class_idx}"
                    )
                    i2i_image_dict[f"i2i_sample_{i}"] = WandBImage(gen, caption=cap)

        # Combine all images for logging
        all_images_dict = {**t2i_image_dict, **i2i_image_dict}

        # Log all images using WandB
        self.logger.experiment.log(all_images_dict)

        # Log count of generated images
        num_t2i = len(t2i_image_dict)
        num_i2i = len(i2i_image_dict) // 2  # Each I2I has original + generated
        print(
            f"Generated {num_t2i} conditional samples and {num_i2i} image-to-image samples at epoch {self.current_epoch}"
        )

        # Return to training mode
        self.train()