#!/usr/bin/env python
# coding=utf-8
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
Stable Diffusion 3.5 Text-to-Image LoRA Fine-tuning Script

A comprehensive implementation for fine-tuning Stable Diffusion 3.5 models using LoRA adapters.
Supports both transformer and text encoder LoRA training with advanced features like:
- Mixed precision training (FP16/BF16)
- Gradient checkpointing for memory efficiency
- Custom weighting schemes for timestep sampling
- Distributed training support
- Comprehensive validation and logging
"""

import argparse
import os
import random
import math
import copy
import itertools
import shutil
from contextlib import nullcontext
import gc
import re

import numpy as np
import torch
from torch.utils.data import DataLoader

import transformers
from transformers import (
    CLIPTokenizer,
    PretrainedConfig,
    T5TokenizerFast,
)

import diffusers
from diffusers import (
    AutoencoderKL,
    SD3Transformer2DModel,
    StableDiffusion3Pipeline,
)
from diffusers.optimization import get_scheduler
from diffusers.training_utils import (
    cast_training_params,
    compute_density_for_timestep_sampling,
    compute_loss_weighting_for_sd3,
    free_memory,
)
from diffusers.utils.torch_utils import is_compiled_module
from diffusers.image_processor import VaeImageProcessor

from accelerate import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    ProjectConfiguration,
    set_seed,
)

import datasets
from datasets import load_dataset
from dataset.transforms import OtsuCut, RemoveTextLabel, ContrastEnhance
from dataset.embed import EmbedDiffusionDataset
from dataset.vindr import VinDr
from dataset.rsna_mammo import RSNAMammo
from dataset.csaw import CSAW
from dataset.concat_dataset import ConcatDataset

from peft import LoraConfig, set_peft_model_state_dict
from peft.utils import get_peft_model_state_dict

from PIL import Image
from PIL.ImageOps import exif_transpose
from torchvision import transforms
from tqdm.auto import tqdm

# Optional dependencies
try:
    import wandb

    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False


def parse_args():
    """Parse command line arguments for SD3.5 LoRA training configuration."""
    parser = argparse.ArgumentParser(
        description="Stable Diffusion 3.5 LoRA Fine-tuning"
    )

    # ═══════════════════════════════════════════════════════════
    # Model and Dataset Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--pretrained_model_name_or_path",
        type=str,
        required=True,
        help="Path to pretrained SD3.5 model or HuggingFace Hub identifier",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Specific model revision to use (branch name, tag, or commit hash)",
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Model weight variant (e.g., 'fp16')",
    )

    parser.add_argument(
        "--dataset_name",
        type=str,
        default=None,
        help="HuggingFace Dataset name for training data",
    )
    parser.add_argument(
        "--train_data_dir",
        type=str,
        default=None,
        help="Local directory containing metadata.jsonl and images folder",
    )
    parser.add_argument(
        "--image_column",
        type=str,
        default="image",
        help="Column name for image paths in the dataset",
    )
    parser.add_argument(
        "--caption_column",
        type=str,
        default="caption",
        help="Column name for captions in the dataset",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=None,
        help="Directory to cache HuggingFace models and datasets",
    )
    parser.add_argument(
        "--short_caption",
        action="store_true",
        help="Whether to use a short caption format.",
    )
    parser.add_argument(
        "--ablate_caption",
        default=None,
        type=str,
        help="Caption contents to include in ablation.",
    )
    parser.add_argument(
        "--otsu_cut",
        action="store_true",
        help="Whether to use Otsu's method to cut the breast region.",
    )
    parser.add_argument(
        "--contrast_enhance",
        action="store_true",
        help="Whether to apply contrast enhancement to images.",
    )
    parser.add_argument(
        "--health_only",
        action="store_true",
        help="Whether to use only healthy images for training.",
    )
    parser.add_argument(
        "--cancer_only",
        action="store_true",
        help="Whether to use only cancerous images for training.",
    )

    # ═══════════════════════════════════════════════════════════
    # Output Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/sd3-lora",
        help="Directory to save model checkpoints and LoRA weights",
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help="TensorBoard logging directory (relative to output_dir)",
    )

    # ═══════════════════════════════════════════════════════════
    # Training Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help="Training image resolution (images will be resized to this size)",
    )
    parser.add_argument(
        "--center_crop",
        action="store_true",
        help="Use center crop instead of random crop for image preprocessing",
    )
    parser.add_argument(
        "--random_flip",
        action="store_true",
        help="Apply random horizontal flip augmentation during training",
    )
    parser.add_argument(
        "--no_normalize",
        action="store_true",
        help="Normalize images to [0, 1] range.",
    )
    parser.add_argument(
        "--train_batch_size",
        type=int,
        default=4,
        help="Training batch size per device",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=1,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Maximum number of training steps (overrides num_train_epochs if set)",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps before optimizer update",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate for transformer LoRA parameters",
    )
    parser.add_argument(
        "--text_encoder_lr",
        type=float,
        default=5e-6,
        help="Learning rate for text encoder LoRA parameters",
    )
    parser.add_argument(
        "--scale_lr",
        action="store_true",
        default=False,
        help="Scale learning rate by number of GPUs, gradient accumulation steps, and batch size",
    )
    parser.add_argument(
        "--full_finetune",
        action="store_true",
        help="Finetune the whole transformer module and update all its parameters.",
    )
    parser.add_argument(
        "--strict_prompt",
        action="store_true",
        help="Use strict prompt filtering for training data.",
    )
    parser.add_argument(
        "--sampled_strict_prompt",
        action="store_true",
        help="Use subsampled strict prompt filtering for training data.",
    )
    parser.add_argument(
        "--sampled_10pct_strict_prompt",
        action="store_true",
        help="Use subsampled strict prompt filtering for training data.",
    )

    # ═══════════════════════════════════════════════════════════
    # LoRA Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--rank",
        type=int,
        default=4,
        help="LoRA rank (dimensionality of adapter matrices)",
    )
    parser.add_argument(
        "--alpha",
        type=int,
        default=None,
        help="The alpha parameter for LoRA.",
    )
    parser.add_argument(
        "--lora_layers",
        type=str,
        default=None,
        help="Comma-separated list of layer names (e.g., 'attn.to_q','ff.net.0.proj') to apply LoRA to within selected blocks. If --lora_blocks is not set, these apply to standard transformer attention modules.",
    )
    parser.add_argument(
        "--lora_blocks",
        type=str,
        default=None,
        help="Comma-separated list of transformer block indices (e.g., '0,1,5') to apply LoRA to. If specified, --lora_layers will be prefixed with 'transformer_blocks.{idx}.'. If None, default LoRA targets are used.",
    )

    # ═══════════════════════════════════════════════════════════
    # Validation Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--validation_prompt",
        type=str,
        default=None,
        help="Prompt for generating validation images during training",
    )
    parser.add_argument(
        "--num_validation_images",
        type=int,
        default=4,
        help="Number of validation images to generate",
    )
    parser.add_argument(
        "--validation_epochs",
        type=int,
        default=1,
        help="Run validation every N epochs",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=20,
        help="Number of inference steps for validation generation",
    )

    # ═══════════════════════════════════════════════════════════
    # Advanced Training Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["no", "fp16", "bf16"],
        help="Mixed precision training mode",
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="constant",
        help="Learning rate scheduler type",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=500,
        help="Number of learning rate warmup steps",
    )
    parser.add_argument(
        "--lr_num_cycles",
        type=int,
        default=1,
        help="Number of learning rate cycles for cosine_with_restarts scheduler",
    )
    parser.add_argument(
        "--lr_power",
        type=float,
        default=1.0,
        help="Power factor for polynomial scheduler",
    )

    # ═══════════════════════════════════════════════════════════
    # Optimizer Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        help="Optimizer type: 'adamw' or 'prodigy'",
    )
    parser.add_argument(
        "--use_8bit_adam",
        action="store_true",
        help="Use 8-bit AdamW optimizer (requires bitsandbytes)",
    )
    parser.add_argument(
        "--adam_beta1",
        type=float,
        default=0.9,
        help="Adam/Prodigy optimizer beta1 parameter",
    )
    parser.add_argument(
        "--adam_beta2",
        type=float,
        default=0.999,
        help="Adam/Prodigy optimizer beta2 parameter",
    )
    parser.add_argument(
        "--prodigy_beta3",
        type=float,
        default=None,
        help="Prodigy optimizer beta3 parameter",
    )
    parser.add_argument(
        "--prodigy_decouple",
        type=bool,
        default=True,
        help="Use decoupled weight decay in Prodigy optimizer",
    )
    parser.add_argument(
        "--adam_weight_decay",
        type=float,
        default=1e-4,
        help="Weight decay for transformer parameters",
    )
    parser.add_argument(
        "--adam_weight_decay_text_encoder",
        type=float,
        default=1e-3,
        help="Weight decay for text encoder parameters",
    )
    parser.add_argument(
        "--adam_epsilon",
        type=float,
        default=1e-8,
        help="Epsilon value for Adam/Prodigy optimizers",
    )
    parser.add_argument(
        "--prodigy_use_bias_correction",
        type=bool,
        default=True,
        help="Enable bias correction in Prodigy optimizer",
    )
    parser.add_argument(
        "--prodigy_safeguard_warmup",
        type=bool,
        default=True,
        help="Enable safeguard warmup in Prodigy optimizer",
    )
    parser.add_argument(
        "--max_grad_norm",
        default=1.0,
        type=float,
        help="Maximum gradient norm for clipping",
    )

    # ═══════════════════════════════════════════════════════════
    # System and Logging Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducible training",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Maximum number of training samples (for debugging)",
    )
    parser.add_argument(
        "--checkpoints_total_limit",
        type=int,
        default=1,
        help="Maximum number of checkpoints to keep",
    )
    parser.add_argument(
        "--checkpointing_steps",
        type=int,
        default=500,
        help="Save checkpoint every N steps",
    )
    parser.add_argument(
        "--resume_from_checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint for resuming training, or 'latest' for most recent",
    )
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to reduce memory usage",
    )
    parser.add_argument(
        "--train_text_encoder",
        action="store_true",
        help="Whether to train text encoder LoRA adapters",
    )
    parser.add_argument(
        "--dataloader_num_workers",
        type=int,
        default=0,
        help="Number of DataLoader worker processes",
    )
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Local rank for distributed training",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help="Logging platform: 'tensorboard', 'wandb', etc.",
    )

    # ═══════════════════════════════════════════════════════════
    # Advanced Diffusion Configuration
    # ═══════════════════════════════════════════════════════════
    parser.add_argument(
        "--max_sequence_length",
        type=int,
        default=256,
        help="Maximum sequence length for text encoder input",
    )
    parser.add_argument(
        "--weighting_scheme",
        type=str,
        default="logit_normal",
        choices=["sigma_sqrt", "logit_normal", "mode", "cosmap"],
        help="Timestep sampling weighting scheme",
    )
    parser.add_argument(
        "--logit_mean",
        type=float,
        default=0.0,
        help="Mean for logit_normal weighting scheme",
    )
    parser.add_argument(
        "--logit_std",
        type=float,
        default=1.0,
        help="Standard deviation for logit_normal weighting scheme",
    )
    parser.add_argument(
        "--mode_scale",
        type=float,
        default=1.29,
        help="Scale factor for mode weighting scheme",
    )
    parser.add_argument(
        "--precondition_outputs",
        type=int,
        default=1,
        help="Enable output preconditioning (1=enabled, 0=disabled)",
    )
    parser.add_argument(
        "--reconstruct_full_image",
        action="store_true",
        help="Reconstruct the decoded image from the predicted latent before loss computation.",
    )

    # Parse and validate arguments
    args = parser.parse_args()

    # Validation checks
    if args.dataset_name is None and args.train_data_dir is None:
        raise ValueError("Must specify either --dataset_name or --train_data_dir")
    # if args.dataset_name is not None and args.train_data_dir is not None:
    #     raise ValueError("Cannot specify both --dataset_name and --train_data_dir")

    # Handle distributed training environment variables
    env_local_rank = int(os.environ.get("LOCAL_RANK", -1))
    if env_local_rank != -1 and env_local_rank != args.local_rank:
        args.local_rank = env_local_rank

    return args


def extract_info_from_caption(caption):
    pattern = re.compile(
        r"""^This\s+is\s+a\s+high-resolution\s+2D\s+full-field\s+screening\s+
            (?P<view>.+?)\s+view\s+mammogram\s+of\s+the\s+
            (?P<laterality>.+?)\s+breast\s+with\s+
            (?P<cancer>.+?)(?:\.)?$""",
        re.IGNORECASE | re.VERBOSE,
    )
    m = pattern.search(caption)
    if m:
        view = m.group("view").strip().lower()
        laterality = m.group("laterality").strip().lower()
        cancer = m.group("cancer").strip().lower()
        return view, laterality, cancer
    else:
        return "unknown", "unknown", "unknown"


def import_model_class(
    pretrained_model_name_or_path: str, revision: str, subfolder="text_encoder"
):
    """Import the appropriate text encoder class based on model configuration."""
    config = PretrainedConfig.from_pretrained(
        pretrained_model_name_or_path, subfolder=subfolder, revision=revision
    )
    model_class_name = config.architectures[0]
    if model_class_name == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection

        return CLIPTextModelWithProjection
    elif model_class_name == "T5EncoderModel":
        from transformers import T5EncoderModel

        return T5EncoderModel
    else:
        raise ValueError(f"Unsupported model class: {model_class_name}")


def tokenize_prompt(tokenizer, prompt_list, max_length, device):
    """Tokenize a list of prompts and move to specified device."""
    text_inputs = tokenizer(
        prompt_list,
        padding="max_length",
        max_length=max_length,
        truncation=True,
        return_tensors="pt",
    )
    return text_inputs.input_ids.to(device)


def _encode_prompt_with_clip(
    text_encoder,
    tokenizer,
    prompt_list,
    device,
    weight_dtype,
    text_input_ids=None,
    num_images_per_prompt=1,
):
    """Encode prompts using CLIP text encoder."""
    batch_size = len(prompt_list)
    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt_list,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)
    elif text_input_ids is None:
        raise ValueError("Either tokenizer or text_input_ids must be provided")
    else:
        text_input_ids = text_input_ids.to(device)

    # Forward pass through CLIP encoder
    outputs = text_encoder(text_input_ids, output_hidden_states=True)
    pooled = outputs[0]  # Pooled output
    last_hidden = outputs.hidden_states[-2]  # Second-to-last hidden state
    prompt_embeds = last_hidden.to(dtype=weight_dtype, device=device)

    # Repeat embeddings for multiple images per prompt
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds, pooled.to(device)


def _encode_prompt_with_t5(
    text_encoder,
    tokenizer,
    prompt_list,
    max_sequence_length,
    num_images_per_prompt,
    device,
    weight_dtype,
    text_input_ids=None,
):
    """Encode prompts using T5 text encoder."""
    batch_size = len(prompt_list)
    if tokenizer is not None:
        text_inputs = tokenizer(
            prompt_list,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(device)
    elif text_input_ids is None:
        raise ValueError("Either tokenizer or text_input_ids must be provided")
    else:
        text_input_ids = text_input_ids.to(device)

    # Forward pass through T5 encoder
    prompt_embeds = text_encoder(text_input_ids)[0]
    prompt_embeds = prompt_embeds.to(dtype=weight_dtype, device=device)

    # Repeat embeddings for multiple images per prompt
    _, seq_len, _ = prompt_embeds.shape
    prompt_embeds = prompt_embeds.repeat(1, num_images_per_prompt, 1)
    prompt_embeds = prompt_embeds.view(batch_size * num_images_per_prompt, seq_len, -1)

    return prompt_embeds


def encode_prompt(
    text_encoders,
    tokenizers,
    prompt_list,
    max_sequence_length,
    device,
    weight_dtype,
    num_images_per_prompt=1,
    text_input_ids_list=None,
):
    """
    Encode prompts using all three text encoders (CLIP1, CLIP2, T5) for SD3.5.

    This function implements the multi-encoder text conditioning approach used in
    Stable Diffusion 3.5, which combines two CLIP encoders and one T5 encoder
    to create rich text representations.

    Args:
        text_encoders: List of [clip_encoder_1, clip_encoder_2, t5_encoder]
        tokenizers: List of [clip_tokenizer_1, clip_tokenizer_2, t5_tokenizer]
        prompt_list: List of text prompts to encode
        max_sequence_length: Maximum sequence length for T5 encoder
        device: Target device for computations
        num_images_per_prompt: Number of images to generate per prompt
        text_input_ids_list: Pre-tokenized input IDs (optional)

    Returns:
        Tuple of:
            - prompt_embeds: Concatenated text embeddings from all encoders
            - pooled_embeds: Pooled embeddings from CLIP encoders
    """
    # Process CLIP encoders (first two)
    clip_tokenizers, clip_encoders = tokenizers[:2], text_encoders[:2]
    clip_embeds_list, pooled_list = [], []

    for i, (tok, enc) in enumerate(zip(clip_tokenizers, clip_encoders)):
        if tok is not None:
            # Use tokenizer to create token IDs
            token_ids = tokenize_prompt(tok, prompt_list, 77, device)
        else:
            # Use pre-tokenized IDs
            token_ids = (
                text_input_ids_list[i].to(device)
                if text_input_ids_list and text_input_ids_list[i] is not None
                else None
            )
            if token_ids is None:
                raise ValueError(
                    f"No tokenizer or token IDs provided for CLIP encoder {i+1}"
                )

        # Encode with CLIP
        embeds, pooled = _encode_prompt_with_clip(
            text_encoder=enc,
            tokenizer=None,  # Already tokenized
            prompt_list=prompt_list,
            device=device,
            weight_dtype=weight_dtype,
            text_input_ids=token_ids,
            num_images_per_prompt=num_images_per_prompt,
        )
        clip_embeds_list.append(embeds)
        pooled_list.append(pooled)

    # Concatenate CLIP embeddings
    clip_embeds = torch.cat(clip_embeds_list, dim=-1)
    pooled_embeds = torch.cat(pooled_list, dim=-1)

    # Process T5 encoder (third encoder)
    if tokenizers[2] is not None:
        # Use tokenizer to create token IDs
        t5_token_ids = tokenize_prompt(
            tokenizers[2], prompt_list, max_sequence_length, device
        )
    else:
        # Use pre-tokenized IDs
        t5_token_ids = (
            text_input_ids_list[2].to(device)
            if text_input_ids_list and text_input_ids_list[2] is not None
            else None
        )
        if t5_token_ids is None:
            raise ValueError("No tokenizer or token IDs provided for T5 encoder")

    # Encode with T5
    t5_embeds = _encode_prompt_with_t5(
        text_encoder=text_encoders[2],
        tokenizer=None,  # Already tokenized
        prompt_list=prompt_list,
        max_sequence_length=max_sequence_length,
        num_images_per_prompt=num_images_per_prompt,
        device=device,
        weight_dtype=weight_dtype,
        text_input_ids=t5_token_ids,
    )

    # Pad CLIP embeddings to match T5 dimensionality and concatenate
    t5_dim = t5_embeds.shape[-1]
    clip_embeds = torch.nn.functional.pad(
        clip_embeds,
        (0, t5_dim - clip_embeds.shape[-1]),
    )
    prompt_embeds = torch.cat([clip_embeds, t5_embeds], dim=-2)

    return prompt_embeds, pooled_embeds


def main(args):
    """
    Main training function for Stable Diffusion 3.5 LoRA fine-tuning.

    Handles the complete training pipeline including:
    - Model loading and LoRA adapter setup
    - Dataset preparation and preprocessing
    - Training loop with validation
    - Checkpoint saving and resuming
    """
    # ═══════════════════════════════════════════════════════════
    # Accelerator and Environment Setup
    # ═══════════════════════════════════════════════════════════
    logging_dir = os.path.join(args.output_dir, args.logging_dir)
    accelerator_project_config = ProjectConfiguration(
        project_dir=args.output_dir, logging_dir=logging_dir
    )
    # for compatibility with gradient checkpointing
    find_unused_params = args.train_text_encoder and args.gradient_checkpointing
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=find_unused_params
    )
    # for compatibility with gradient checkpointing
    ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=False)

    accelerator = Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.mixed_precision,
        log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[ddp_kwargs],
    )

    # Validate mixed precision compatibility
    if torch.backends.mps.is_available() and args.mixed_precision == "bf16":
        raise ValueError("MPS backend does not support bf16 mixed precision")

    # Setup logging
    logger = get_logger(__name__)
    if accelerator.is_local_main_process:
        datasets.utils.logging.set_verbosity_warning()
        transformers.utils.logging.set_verbosity_warning()
        diffusers.utils.logging.set_verbosity_info()
    else:
        datasets.utils.logging.set_verbosity_error()
        transformers.utils.logging.set_verbosity_error()
        diffusers.utils.logging.set_verbosity_error()

    # Set random seed for reproducibility
    if args.seed is not None:
        set_seed(args.seed)

    # Create output directory
    if accelerator.is_main_process and args.output_dir is not None:
        os.makedirs(args.output_dir, exist_ok=True)

    # ═══════════════════════════════════════════════════════════
    # Tokenizer Loading
    # ═══════════════════════════════════════════════════════════
    tokenizer_one = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer",
        revision=args.revision,
    )
    tokenizer_two = CLIPTokenizer.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer_2",
        revision=args.revision,
    )
    tokenizer_three = T5TokenizerFast.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="tokenizer_3",
        revision=args.revision,
    )

    # ═══════════════════════════════════════════════════════════
    # Text Encoder Class Detection
    # ═══════════════════════════════════════════════════════════
    text_encoder_cls_one = import_model_class(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder"
    )
    text_encoder_cls_two = import_model_class(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_2"
    )
    text_encoder_cls_three = import_model_class(
        args.pretrained_model_name_or_path, args.revision, subfolder="text_encoder_3"
    )

    # ═══════════════════════════════════════════════════════════
    # Model Loading (Scheduler, Encoders, VAE, Transformer)
    # ═══════════════════════════════════════════════════════════
    torch.backends.cuda.enable_flash_sdp = True
    noise_scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(
        args.pretrained_model_name_or_path, subfolder="scheduler"
    )
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    # Load text encoders
    text_encoder_one = text_encoder_cls_one.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder",
        revision=args.revision,
        variant=args.variant,
    )
    text_encoder_two = text_encoder_cls_two.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder_2",
        revision=args.revision,
        variant=args.variant,
    )
    text_encoder_three = text_encoder_cls_three.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="text_encoder_3",
        revision=args.revision,
        variant=args.variant,
    )

    # Load VAE and Transformer
    vae = AutoencoderKL.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="vae",
        revision=args.revision,
        variant=args.variant,
    )
    transformer = SD3Transformer2DModel.from_pretrained(
        args.pretrained_model_name_or_path,
        subfolder="transformer",
        revision=args.revision,
        variant=args.variant,
    )

    # Freeze / unfreeze base model parameters
    if args.full_finetune:
        # Finetune *all* transformer parameters (no LoRA).
        transformer.requires_grad_(True)
    else:
        # Only LoRA parameters will be trainable.
        transformer.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder_one.requires_grad_(False)
    text_encoder_two.requires_grad_(False)
    text_encoder_three.requires_grad_(False)

    # Determine weight dtype based on mixed precision
    weight_dtype = torch.float32
    if accelerator.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif accelerator.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    # Additional MPS compatibility check
    if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
        raise ValueError("MPS backend does not support bfloat16 mixed precision")

    # Move models to appropriate device and dtype
    vae.to(accelerator.device, dtype=torch.float32)  # VAE should stay in float32
    transformer.to(accelerator.device, dtype=weight_dtype)
    text_encoder_one.to(accelerator.device, dtype=weight_dtype)
    text_encoder_two.to(accelerator.device, dtype=weight_dtype)
    text_encoder_three.to(accelerator.device, dtype=weight_dtype)

    # Enable gradient checkpointing for memory efficiency
    if args.gradient_checkpointing:
        transformer.enable_gradient_checkpointing()
        if args.train_text_encoder:
            text_encoder_one.gradient_checkpointing_enable()
            text_encoder_two.gradient_checkpointing_enable()

    # ═════════ LoRA Adapter Configuration and Addition ═════════
    if not args.full_finetune:
        # Configure target modules for LoRA adaptation
        # This determines which transformer layers will have LoRA adapters applied
        if args.lora_layers is not None:
            target_modules = [layer.strip() for layer in args.lora_layers.split(",")]
            logger.info(f"Using custom LoRA layers: {target_modules}")
        else:
            # Default SD3.5 transformer attention modules
            # These are the key attention projection layers in the transformer
            target_modules = [
                "attn.add_k_proj",  # Additional key projection for joint attention
                "attn.add_q_proj",  # Additional query projection for joint attention
                "attn.add_v_proj",  # Additional value projection for joint attention
                "attn.to_add_out",  # Additional output projection
                "attn.to_k",  # Standard key projection
                "attn.to_out.0",  # Standard output projection
                "attn.to_q",  # Standard query projection
                "attn.to_v",  # Standard value projection
            ]
            logger.info(
                f"Using default SD3.5 LoRA target modules: {len(target_modules)} modules"
            )

        # Apply LoRA to specific transformer blocks if specified
        # This allows for fine-grained control over which layers are adapted
        if args.lora_blocks is not None:
            blocks = [int(b.strip()) for b in args.lora_blocks.split(",")]
            target_modules = [
                f"transformer_blocks.{b}.{m}" for b in blocks for m in target_modules
            ]
            logger.info(f"Applying LoRA to specific blocks: {blocks}")

        # Create and add LoRA adapter to transformer
        # LoRA rank determines the expressiveness vs efficiency trade-off
        if args.alpha is None:
            args.alpha = args.rank

        transformer_lora_config = LoraConfig(
            r=args.rank,  # LoRA rank (bottleneck dimension)
            lora_alpha=args.alpha,  # Scaling factor (typically equal to rank)
            init_lora_weights="gaussian",  # Initialize with Gaussian distribution
            target_modules=target_modules,  # Which modules to apply LoRA to
        )
        transformer.add_adapter(transformer_lora_config)
        logger.info(f"Added LoRA adapter to transformer with rank {args.rank}")
    # When full_finetune=True we skip adding any LoRA to the transformer.

    # Add LoRA adapters to text encoders if training them
    # Text encoder LoRA helps with better text understanding and prompt following
    if args.train_text_encoder:
        # Standard attention projection layers for CLIP text encoders
        text_lora_config = LoraConfig(
            r=args.rank,
            lora_alpha=args.alpha,
            init_lora_weights="gaussian",
            target_modules=["q_proj", "k_proj", "v_proj", "out_proj"],
        )
        text_encoder_one.add_adapter(text_lora_config)
        text_encoder_two.add_adapter(text_lora_config)
        logger.info("Added LoRA adapters to text encoders")
    else:
        logger.info("Text encoders will remain frozen (no LoRA adaptation)")

    # ═══════════════════════════════════════════════════════════
    # Optimizer Setup and Learning Rate Scaling
    # ═══════════════════════════════════════════════════════════
    # Scale learning rate if requested
    if args.scale_lr:
        args.learning_rate = (
            args.learning_rate
            * args.gradient_accumulation_steps
            * args.train_batch_size
            * accelerator.num_processes
        )

    # Cast training parameters to FP32 for mixed precision training stability
    if args.mixed_precision == "fp16":
        models_for_casting = [transformer]
        if args.train_text_encoder:
            models_for_casting.extend([text_encoder_one, text_encoder_two])
        cast_training_params(models_for_casting, dtype=torch.float32)

    # Collect trainable parameters
    if args.full_finetune:
        # All transformer params are trainable.
        transformer_params = list(
            filter(lambda p: p.requires_grad, transformer.parameters())
        )
    else:
        # Only LoRA params are trainable.
        transformer_lora_parameters = list(
            filter(lambda p: p.requires_grad, transformer.parameters())
        )

    if args.train_text_encoder:
        text_lora_parameters_one = list(
            filter(lambda p: p.requires_grad, text_encoder_one.parameters())
        )
        text_lora_parameters_two = list(
            filter(lambda p: p.requires_grad, text_encoder_two.parameters())
        )

    # Setup parameter groups with different learning rates
    if args.full_finetune:
        params_to_optimize = [{"params": transformer_params, "lr": args.learning_rate}]
    else:
        params_to_optimize = [
            {"params": transformer_lora_parameters, "lr": args.learning_rate}
        ]

    if args.train_text_encoder:
        text_lora_params_one = list(
            filter(lambda p: p.requires_grad, text_encoder_one.parameters())
        )
        text_lora_params_two = list(
            filter(lambda p: p.requires_grad, text_encoder_two.parameters())
        )
        params_to_optimize.extend(
            [
                {
                    "params": text_lora_params_one,
                    "weight_decay": args.adam_weight_decay_text_encoder,
                    "lr": args.text_encoder_lr or args.learning_rate,
                },
                {
                    "params": text_lora_params_two,
                    "weight_decay": args.adam_weight_decay_text_encoder,
                    "lr": args.text_encoder_lr or args.learning_rate,
                },
            ]
        )

    # Create optimizer
    optimizer_name = args.optimizer.lower() if hasattr(args, "optimizer") else "adamw"
    if optimizer_name not in ["adamw", "prodigy"]:
        logger.warning(f"Unsupported optimizer: {optimizer_name}, using AdamW")
        optimizer_name = "adamw"

    if args.use_8bit_adam and optimizer_name != "adamw":
        logger.warning("8-bit Adam is only supported with AdamW optimizer")

    if optimizer_name == "adamw":
        if args.use_8bit_adam:
            try:
                import bitsandbytes as bnb
            except ImportError:
                raise ImportError(
                    "bitsandbytes required for 8-bit Adam: pip install bitsandbytes"
                )
            optimizer_class = bnb.optim.AdamW8bit
        else:
            optimizer_class = torch.optim.AdamW
        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
        )
    else:  # Prodigy optimizer
        try:
            import prodigyopt
        except ImportError:
            raise ImportError(
                "prodigyopt required for Prodigy optimizer: pip install prodigyopt"
            )
        if args.learning_rate <= 0.1:
            logger.warning(
                "Prodigy typically works better with learning rates around 1.0"
            )
        # Adjust text encoder learning rates for Prodigy
        if args.train_text_encoder and args.text_encoder_lr:
            params_to_optimize[1]["lr"] = args.learning_rate
            params_to_optimize[2]["lr"] = args.learning_rate
        optimizer_class = prodigyopt.Prodigy
        optimizer = optimizer_class(
            params_to_optimize,
            betas=(args.adam_beta1, args.adam_beta2),
            beta3=args.prodigy_beta3,
            weight_decay=args.adam_weight_decay,
            eps=args.adam_epsilon,
            decouple=args.prodigy_decouple,
            use_bias_correction=args.prodigy_use_bias_correction,
            safeguard_warmup=args.prodigy_safeguard_warmup,
        )

    # ═══════════════════════════════════════════════════════════
    # Dataset Loading and Preprocessing
    # ═══════════════════════════════════════════════════════════

    # Deal with multiple dataset info formats
    data_info = args.dataset_name.split(":") if args.dataset_name is not None else []
    dataset_list = []

    for data_name in data_info:
        if data_name in ["embed", "vindr-mammo", "rsna-mammo", "csaw"]:
            from types import SimpleNamespace

            dataset_args = {
                "pred_density": False,
                "pred_mass": True,
                "pred_calc": False,
                "screen_only": True,
                "data_pct": 1.0,
                "aug_text": False,
                "heavy_aug": False,
                "structural_cap": True,
                "save_mask": False,
                "health_only": args.health_only,
                "cancer_only": args.cancer_only,
            }

            dataset_args = SimpleNamespace(**dataset_args)
            if data_name == "embed":
                transform = transforms.Compose(
                    [
                        # RemoveTextLabel(),
                        transforms.RandomApply(
                            [ContrastEnhance()], p=1 if args.contrast_enhance else 0
                        ),
                        transforms.Resize(
                            (args.resolution, args.resolution)
                        ),  # Adjust based on model requirements
                        transforms.ToTensor(),
                        transforms.RandomApply(
                            [
                                transforms.Normalize(
                                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                                )
                            ],
                            p=1 if not args.no_normalize else 0,
                        ),
                    ]
                )
                train_dataset = EmbedDiffusionDataset(
                    dataset_args, split="train", transform=transform
                )
            elif data_name == "vindr-mammo":
                transform = transforms.Compose(
                    [
                        transforms.RandomApply(
                            [ContrastEnhance()], p=1 if args.contrast_enhance else 0
                        ),
                        transforms.Resize(
                            (args.resolution, args.resolution)
                        ),  # Adjust based on model requirements
                        transforms.ToTensor(),
                        transforms.RandomApply(
                            [
                                transforms.Normalize(
                                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                                )
                            ],
                            p=1 if not args.no_normalize else 0,
                        ),
                    ]
                )
                train_dataset = VinDr(
                    dataset_args,
                    split="train",
                    transform=transform,
                    short_caption=args.short_caption,
                )
            elif data_name == "rsna-mammo":
                transform = transforms.Compose(
                    [
                        transforms.RandomApply(
                            [ContrastEnhance()], p=1 if args.contrast_enhance else 0
                        ),
                        transforms.Resize(
                            (args.resolution, args.resolution)
                        ),  # Adjust based on model requirements
                        transforms.ToTensor(),
                        transforms.RandomApply(
                            [
                                transforms.Normalize(
                                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                                )
                            ],
                            p=1 if not args.no_normalize else 0,
                        ),
                    ]
                )
                train_dataset = RSNAMammo(
                    dataset_args,
                    split="train",
                    transform=transform,
                    short_caption=args.short_caption,
                )
            elif data_name == "csaw":
                transform = transforms.Compose(
                    [
                        transforms.RandomApply(
                            [ContrastEnhance()], p=1 if args.contrast_enhance else 0
                        ),
                        transforms.Resize(
                            (args.resolution, args.resolution)
                        ),  # Adjust based on model requirements
                        transforms.ToTensor(),
                        transforms.RandomApply(
                            [
                                transforms.Normalize(
                                    mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)
                                )
                            ],
                            p=1 if not args.no_normalize else 0,
                        ),
                    ]
                )
                train_dataset = CSAW(
                    dataset_args,
                    split="train",
                    transform=transform,
                    short_caption=args.short_caption,
                )
        else:
            dataset = load_dataset(data_name, cache_dir=args.cache_dir)
        dataset_list.append(train_dataset)

    if args.train_data_dir is not None:
        if args.strict_prompt:
            data_files = {
                "train": os.path.join(args.train_data_dir, "metadata_visible.jsonl")
            }
        elif args.sampled_strict_prompt:
            data_files = {
                "train": os.path.join(
                    args.train_data_dir, "metadata_visible_resampled.jsonl"
                )
            }
        elif args.sampled_10pct_strict_prompt:
            data_files = {
                "train": os.path.join(
                    args.train_data_dir, "metadata_visible_resampled_10pct.jsonl"
                )
            }
        else:
            data_files = {"train": os.path.join(args.train_data_dir, "metadata.jsonl")}
        dataset = load_dataset("json", data_files=data_files, cache_dir=args.cache_dir)

        train_dataset = dataset["train"]
        column_names = train_dataset.column_names

        # Determine image and caption column names
        image_column = (
            args.image_column if args.image_column in column_names else column_names[0]
        )
        caption_column = (
            args.caption_column
            if args.caption_column in column_names
            else column_names[1]
        )

        # Define image preprocessing transforms
        train_transforms = transforms.Compose(
            [
                transforms.RandomApply(
                    OtsuCut(False, True), p=1 if args.otsu_cut else 0
                ),
                transforms.RandomApply(
                    [ContrastEnhance()], p=1 if args.contrast_enhance else 0
                ),
                transforms.Resize(
                    args.resolution, interpolation=transforms.InterpolationMode.BILINEAR
                ),
                (
                    transforms.CenterCrop(args.resolution)
                    if args.center_crop
                    else transforms.RandomCrop(args.resolution)
                ),
                (
                    transforms.RandomHorizontalFlip()
                    if args.random_flip
                    else transforms.Lambda(lambda x: x)
                ),
                transforms.ToTensor(),
                # transforms.Normalize([0.5], [0.5]),  # Normalize to [-1, 1]
                transforms.RandomApply(
                    [transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))],
                    p=1 if not args.no_normalize else 0,
                ),
            ]
        )

        def preprocess_train(examples):
            """
            Preprocess training examples with image loading and text extraction.

            This function handles both local image paths and PIL Image objects,
            applies EXIF orientation correction, and prepares the data for training.

            Args:
                examples: Batch of examples from the dataset

            Returns:
                Dictionary with processed pixel_values and prompts
            """
            images = []
            masks = []
            for img_path in examples[image_column]:
                if isinstance(img_path, str):
                    # Load image from local filesystem
                    full_path = os.path.join(args.train_data_dir, img_path)
                    img = Image.open(full_path).convert("RGB")
                else:
                    # Handle PIL Image objects directly
                    img = img_path.convert("RGB")

                # Apply EXIF orientation correction to prevent rotated images
                img = exif_transpose(img)
                images.append(img)
                # Get foreground mask based on image
                img_rescale = np.array(copy.deepcopy(img))
                img_rescale = (img_rescale - img_rescale.min()) / (
                    img_rescale.max() - img_rescale.min()
                )
                img_rescale = img_rescale.clip(0, 1)
                foreground_mask = (img_rescale).mean(0) > img_rescale.min() + 4e-2
                foreground_mask = Image.fromarray(
                    (foreground_mask.astype(np.uint8)) * 255
                ).convert("RGB")
                masks.append(foreground_mask)

            # Apply preprocessing transforms (resize, crop, normalize)
            examples["pixel_values"] = [train_transforms(img) for img in images]
            examples["masks"] = [train_transforms(mask) for mask in masks]
            captions = []
            for caption in examples[caption_column]:
                if args.short_caption:
                    # extract info from the caption
                    view, laterality, cancer = extract_info_from_caption(caption)
                    # short_caption = (
                    #     f"a {view} view x-ray of {laterality} breast with {cancer}"
                    # )
                    if cancer == "no cancer":
                        short_caption = f"This is a healthy {laterality} breast {view} view mammogram."
                    else:
                        short_caption = f"This is a {laterality} breast {view} view mammogram with malignant cancer."
                    captions.append(short_caption)
                elif args.ablate_caption is not None:
                    view, laterality, cancer = extract_info_from_caption(caption)
                    cur_caption = "a "
                    if "view" in args.ablate_caption:
                        cur_caption += f"{view} view "
                    if "laterality" in args.ablate_caption:
                        cur_caption += f"{laterality} side "
                    cur_caption += "breast mammogram "
                    if "cancer" in args.ablate_caption:
                        cur_caption += f"with {cancer}"
                    cur_caption = cur_caption.strip()
                    captions.append(cur_caption.lower().strip())
                else:
                    captions.append(caption.lower().strip())
            examples["prompts"] = captions
            return examples

        # Limit dataset size for debugging if requested
        if args.max_train_samples is not None:
            train_dataset = train_dataset.shuffle(seed=args.seed).select(
                range(args.max_train_samples)
            )

        # Apply preprocessing transforms
        train_dataset = train_dataset.with_transform(preprocess_train)
        dataset_list.append(train_dataset)

    if len(dataset_list) == 1:
        train_dataset = dataset_list[0]
    else:
        print(f"Combining {len(dataset_list)} datasets for training")
        train_dataset = ConcatDataset(dataset_list)

    def collate_fn(examples):
        """
        Collate function for DataLoader to batch examples efficiently.

        This function stacks image tensors and collects prompts into batches
        for efficient processing during training.

        Args:
            examples: List of preprocessed examples

        Returns:
            Dictionary with batched pixel_values and prompts
        """
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
        prompts = [example["prompts"] for example in examples]
        result = {
            "pixel_values": pixel_values,
            "prompts": prompts,
        }
        filenames = [example.get("image_path", None) for example in examples]
        if filenames[0] is not None:
            result["filenames"] = filenames
        return result

    # Create DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.dataloader_num_workers,
    )

    print(f"Number of training images: {len(train_dataset)}")
    print(f"Number of training steps per epoch: {len(train_dataloader)}")

    # Get random prompt list
    if args.validation_prompt is None:
        idx_list = random.choices(
            range(len(train_dataset)), k=args.num_validation_images
        )
        prompt_list = [train_dataset.__getitem__(idx)["prompts"] for idx in idx_list]
        args.validation_prompt = prompt_list
    print("Using validation prompt:", args.validation_prompt[:4])

    # ═══════════════════════════════════════════════════════════
    # Training Schedule Setup
    # ═══════════════════════════════════════════════════════════
    # Calculate training steps
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if args.max_train_steps is None:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # Create learning rate scheduler
    lr_scheduler = get_scheduler(
        args.lr_scheduler,
        optimizer=optimizer,
        num_warmup_steps=args.lr_warmup_steps * accelerator.num_processes,
        num_training_steps=args.max_train_steps * accelerator.num_processes,
        num_cycles=args.lr_num_cycles,
        power=args.lr_power,
    )

    # ═══════════════════════════════════════════════════════════
    # Accelerator Preparation
    # ═══════════════════════════════════════════════════════════
    # Prepare everything with accelerator for distributed training
    if args.train_text_encoder:
        (
            transformer,
            text_encoder_one,
            text_encoder_two,
            optimizer,
            train_dataloader,
            lr_scheduler,
        ) = accelerator.prepare(
            transformer,
            text_encoder_one,
            text_encoder_two,
            optimizer,
            train_dataloader,
            lr_scheduler,
        )
        # Also prepare text_encoder_three for device placement
        text_encoder_three = accelerator.prepare(text_encoder_three)
    else:
        (
            transformer,
            optimizer,
            train_dataloader,
            lr_scheduler,
            text_encoder_one,
            text_encoder_two,
            text_encoder_three,
        ) = accelerator.prepare(
            transformer,
            optimizer,
            train_dataloader,
            lr_scheduler,
            text_encoder_one,
            text_encoder_two,
            text_encoder_three,
        )

    # Recalculate training steps after DataLoader preparation
    num_update_steps_per_epoch = math.ceil(
        len(train_dataloader) / args.gradient_accumulation_steps
    )
    if overrode_max_train_steps:
        args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    args.num_train_epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)

    # Initialize trackers for logging
    if accelerator.is_main_process:
        tracker_name = "sd3.5-lora"
        accelerator.init_trackers(tracker_name, config=vars(args))

    # Initialize the image processor
    image_processor = VaeImageProcessor(vae_scale_factor=vae.config.scaling_factor)

    # ═══════════════════════════════════════════════════════════
    # Training Loop
    # ═══════════════════════════════════════════════════════════
    total_batch_size = (
        args.train_batch_size
        * accelerator.num_processes
        * args.gradient_accumulation_steps
    )

    logger.info("***** Running training *****")
    logger.info(f"  Num examples = {len(train_dataset)}")
    logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
    logger.info(f"  Num Epochs = {args.num_train_epochs}")
    logger.info(f"  Instantaneous batch size per device = {args.train_batch_size}")
    logger.info(
        f"  Total train batch size (w. parallel, accumulation) = {total_batch_size}"
    )
    logger.info(f"  Gradient Accumulation steps = {args.gradient_accumulation_steps}")
    logger.info(f"  Total optimization steps = {args.max_train_steps}")

    global_step = 0
    first_epoch = 0

    # Handle checkpoint resuming
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint != "latest":
            path = os.path.basename(args.resume_from_checkpoint)
        else:
            # Find latest checkpoint
            checkpoints = [
                d for d in os.listdir(args.output_dir) if d.startswith("checkpoint")
            ]
            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
            path = checkpoints[-1] if checkpoints else None

        if path is None:
            accelerator.print(
                f"Checkpoint '{args.resume_from_checkpoint}' not found. Starting new training."
            )
            args.resume_from_checkpoint = None
            initial_global_step = 0
        else:
            accelerator.print(f"Resuming training from checkpoint {path}")
            # Load state with a CPU map_location to avoid OOM on GPU during loading
            accelerator.load_state(
                os.path.join(args.output_dir, path), map_location="cpu"
            )
            # After loading to CPU, move all models back to the correct accelerator device
            # This ensures they are on the GPU for training continuation.
            models_to_move = [
                transformer,
                text_encoder_one,
                text_encoder_two,
                text_encoder_three,
                vae,
                optimizer,
            ]
            for model in models_to_move:
                if hasattr(model, "to"):
                    model.to(accelerator.device)
            free_memory()
            global_step = int(path.split("-")[1])
            initial_global_step = global_step
            first_epoch = global_step // num_update_steps_per_epoch
    else:
        initial_global_step = 0

    # Create progress bar
    progress_bar = tqdm(
        range(initial_global_step, args.max_train_steps),
        desc="Training Steps",
        disable=not accelerator.is_local_main_process,
    )

    def get_sigmas(timesteps, n_dim=4, dtype=torch.float32):
        """Extract sigma values for given timesteps from noise scheduler."""
        sigmas = noise_scheduler_copy.sigmas.to(device=accelerator.device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(accelerator.device)
        timesteps = timesteps.to(accelerator.device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]
        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def log_validation(pipeline, epoch, is_final=False):
        """
        Run validation with LoRA-applied models from memory.

        This function generates validation images using the current LoRA-adapted models
        without reloading them from disk, which saves memory and time.

        Args:
            pipeline: StableDiffusion3Pipeline with LoRA adapters applied
            epoch: Current training epoch
            is_final: Whether this is the final validation run

        Returns:
            List of generated PIL images
        """

        # Clear GPU memory cache before validation
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()

        # Use current LoRA-adapted models from memory
        # Apply memory optimization techniques for validation
        pipeline = pipeline.to(accelerator.device)
        pipeline.enable_model_cpu_offload()
        pipeline.enable_attention_slicing()

        # Enable VAE tiling for memory efficiency if available
        if hasattr(pipeline.vae, "enable_tiling"):
            pipeline.vae.enable_tiling()

        pipeline.set_progress_bar_config(disable=True)

        images = []
        if isinstance(args.validation_prompt, str):
            validation_prompts = [args.validation_prompt] * args.num_validation_images
        else:
            validation_prompts = args.validation_prompt

        # Generate images one by one to save memory
        for i in tqdm(range(args.num_validation_images)):
            try:
                with torch.no_grad():
                    # Generate validation image with standard settings
                    output = pipeline(
                        prompt=validation_prompts[i],
                        num_inference_steps=args.num_inference_steps,
                        height=args.resolution,
                        width=args.resolution,
                        guidance_scale=7.0,
                    )
                    images.append(output.images[0].convert("L").convert("RGB"))

                    # Clear cache after each generation to prevent OOM
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            except Exception as e:
                logger.warning(f"Validation image {i+1} generation failed: {e}")
                break

        # Save validation images and log to trackers
        if images and accelerator.is_main_process:
            validation_save_dir = os.path.join(args.output_dir, "validation_images")
            os.makedirs(validation_save_dir, exist_ok=True)

            # Save individual validation images
            for i, img in enumerate(images):
                filename = f"epoch_{epoch}_validation_{i}.png"
                img.save(os.path.join(validation_save_dir, filename))

            logger.info(f"Saved {len(images)} validation images with LoRA applied")

            # Log validation images to experiment trackers
            for tracker in accelerator.trackers:
                if tracker.name == "wandb" and images:
                    print("Logging validation images to Weights & Biases")
                    tracker.log(
                        {
                            f"validation_epoch_{epoch}": [
                                wandb.Image(img, caption=f"LoRA validation {i}")
                                for i, img in enumerate(images)
                            ]
                        }
                    )

        return images

    # Main training loop
    for epoch in range(first_epoch, args.num_train_epochs):
        transformer.train()
        if args.train_text_encoder:
            text_encoder_one.train()
            text_encoder_two.train()
            # Enable embedding gradients for text encoders
            accelerator.unwrap_model(
                text_encoder_one
            ).text_model.embeddings.requires_grad_(True)
            accelerator.unwrap_model(
                text_encoder_two
            ).text_model.embeddings.requires_grad_(True)

        for step, batch in enumerate(train_dataloader):
            # Determine which models to accumulate gradients for
            models_to_accumulate = [transformer]
            if args.train_text_encoder:
                models_to_accumulate.extend([text_encoder_one, text_encoder_two])

            with accelerator.accumulate(models_to_accumulate):
                prompts = batch["prompts"]

                # Encode prompts using text encoders
                if not args.train_text_encoder:
                    # Use frozen text encoders directly
                    prompt_embeds, pooled_embeds = encode_prompt(
                        [text_encoder_one, text_encoder_two, text_encoder_three],
                        [tokenizer_one, tokenizer_two, tokenizer_three],
                        prompts,
                        args.max_sequence_length,
                        accelerator.device,
                        weight_dtype=weight_dtype,
                    )
                else:
                    # Tokenize prompts when training text encoders
                    tokens_one = tokenize_prompt(
                        tokenizer_one,
                        prompts,
                        77,  # CLIP max length
                        accelerator.device,
                    )
                    tokens_two = tokenize_prompt(
                        tokenizer_two,
                        prompts,
                        77,  # CLIP max length
                        accelerator.device,
                    )
                    tokens_three = tokenize_prompt(
                        tokenizer_three,
                        prompts,
                        args.max_sequence_length,
                        accelerator.device,
                    )

                    prompt_embeds, pooled_embeds = encode_prompt(
                        [text_encoder_one, text_encoder_two, text_encoder_three],
                        [None, None, None],
                        prompts,
                        args.max_sequence_length,
                        accelerator.device,
                        weight_dtype=weight_dtype,
                        text_input_ids_list=[tokens_one, tokens_two, tokens_three],
                    )

                # Encode images to latent space
                pixel_values = batch["pixel_values"].to(dtype=vae.dtype)
                latents = vae.encode(pixel_values).latent_dist.sample()
                latents = (
                    latents - vae.config.shift_factor
                ) * vae.config.scaling_factor
                latents = latents.to(dtype=weight_dtype)

                # Sample noise and timesteps
                noise = torch.randn_like(latents)
                batch_size = latents.shape[0]

                # Compute timestep sampling density
                u = compute_density_for_timestep_sampling(
                    weighting_scheme=args.weighting_scheme,
                    batch_size=batch_size,
                    logit_mean=args.logit_mean,
                    logit_std=args.logit_std,
                    mode_scale=args.mode_scale,
                )
                indices = (u * noise_scheduler_copy.config.num_train_timesteps).long()
                timesteps = noise_scheduler_copy.timesteps[indices].to(
                    device=latents.device
                )

                # Add noise to latents
                sigmas = get_sigmas(timesteps, n_dim=latents.ndim, dtype=latents.dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise

                # Forward pass through transformer
                model_pred_raw = transformer(  # model_pred -> model_pred_raw
                    hidden_states=noisy_latents,
                    timestep=timesteps,
                    encoder_hidden_states=prompt_embeds,
                    pooled_projections=pooled_embeds,
                    return_dict=False,
                )[0]

                # Apply output preconditioning if enabled (SD3 paper section 3.4.2)
                # This transforms the model's output to be an estimate of x_0 (clean latents)
                # Reference: https://arxiv.org/abs/2403.03206
                if args.precondition_outputs:
                    # Apply preconditioning transformation as described in SD3 paper
                    # x_prediction = model_output * (-sigma_t) + x_t
                    model_pred = model_pred_raw * (-sigmas) + noisy_latents
                    target = latents  # Target is the clean latents
                    if accelerator.is_main_process and global_step % 100 == 0:
                        logger.info(
                            "Using preconditioned target: clean latents, model output transformed"
                        )
                else:
                    # Standard prediction without preconditioning
                    # For SD3.5, the model typically predicts clean latents directly
                    model_pred = model_pred_raw
                    target = latents  # Default to predicting clean latents
                    if accelerator.is_main_process and global_step % 100 == 0:
                        logger.info(
                            "Using non-preconditioned target: clean latents (direct prediction)"
                        )

                if args.reconstruct_full_image:
                    reconstruct_latents = (
                        model_pred / vae.config.scaling_factor + vae.config.shift_factor
                    )
                    reconstructed_images = vae.decode(reconstruct_latents).sample
                    # print("Reconstructed images shape:", reconstructed_images.shape)
                    # print("Value Range:" , reconstructed_images.min(), reconstructed_images.max())
                    reconstructed_images_pil = image_processor.postprocess(
                        reconstructed_images.detach().cpu(), output_type="pil"
                    )
                    original_images_pil = image_processor.postprocess(
                        pixel_values.detach().cpu(), output_type="pil"
                    )
                    # # Need to retain the gradient for loss computation
                    # reconstructed_tensor = image_processor.denormalize(reconstructed_images) # 0~1, (B, C, H, W)
                    # # try manual convert to ensure correct range
                    # reconstructed_numpy = reconstructed_tensor.detach().cpu().numpy().mean(axis=1)
                    # reconstructed_images_pil = [Image.fromarray((img * 255).astype(np.uint8)) for img in reconstructed_numpy]
                    # Save side-by-side comparison
                    comparison_save_dir = os.path.join(
                        args.output_dir, "reconstructions"
                    )
                    os.makedirs(comparison_save_dir, exist_ok=True)
                    for i in range(len(reconstructed_images_pil)):
                        comparison_image = Image.new(
                            "RGB",
                            (
                                reconstructed_images_pil[i].width * 2,
                                reconstructed_images_pil[i].height,
                            ),
                        )
                        comparison_image.paste(
                            original_images_pil[i], (0, 0)
                        )  # Original on left
                        comparison_image.paste(
                            reconstructed_images_pil[i],
                            (reconstructed_images_pil[i].width, 0),
                        )  # Reconstructed on right
                        comparison_image.save(
                            os.path.join(
                                comparison_save_dir,
                                f"epoch_{epoch}_step_{global_step}_image_{i}.png",
                            )
                        )

                # Compute loss weighting
                weighting = compute_loss_weighting_for_sd3(
                    weighting_scheme=args.weighting_scheme, sigmas=sigmas
                )

                # Compute loss
                loss = torch.mean(
                    (
                        weighting.float() * (model_pred.float() - target.float()) ** 2
                    ).reshape(target.shape[0], -1),
                    1,
                )
                loss = loss.mean()

                # Backward pass
                accelerator.backward(loss)

                # Gradient clipping and optimizer step
                if accelerator.sync_gradients:
                    if args.full_finetune:
                        params_to_clip = transformer_params
                    else:
                        params_to_clip = (
                            itertools.chain(
                                transformer_lora_parameters,
                                text_lora_parameters_one,
                                text_lora_parameters_two,
                            )
                            if args.train_text_encoder
                            else transformer_lora_parameters
                        )
                    accelerator.clip_grad_norm_(params_to_clip, args.max_grad_norm)

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            # Update progress and logging
            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1

                # Log memory usage periodically
                if global_step % 100 == 0:
                    if torch.cuda.is_available():
                        for i in range(torch.cuda.device_count()):
                            allocated_memory = torch.cuda.memory_allocated(i) / (
                                1024**3
                            )
                            reserved_memory = torch.cuda.memory_reserved(i) / (1024**3)
                            accelerator.log(
                                {
                                    f"gpu_{i}_memory_allocated_gb": allocated_memory,
                                    f"gpu_{i}_memory_reserved_gb": reserved_memory,
                                },
                                step=global_step,
                            )

                # Save checkpoint periodically
                if (
                    accelerator.is_main_process
                    or accelerator.distributed_type == DistributedType.DEEPSPEED
                ) and global_step % args.checkpointing_steps == 0:
                    # Clean up old checkpoints if limit is set
                    if args.checkpoints_total_limit is not None:
                        checkpoints = [
                            d
                            for d in os.listdir(args.output_dir)
                            if d.startswith("checkpoint")
                        ]
                        checkpoints = sorted(
                            checkpoints, key=lambda x: int(x.split("-")[1])
                        )
                        if len(checkpoints) >= args.checkpoints_total_limit:
                            num_to_remove = (
                                len(checkpoints) - args.checkpoints_total_limit + 1
                            )
                            for checkpoint_to_remove in checkpoints[:num_to_remove]:
                                shutil.rmtree(
                                    os.path.join(args.output_dir, checkpoint_to_remove)
                                )

                    # Save new checkpoint
                    save_path = os.path.join(
                        args.output_dir, f"checkpoint-{global_step}"
                    )
                    accelerator.save_state(save_path)
                    logger.info(f"Saved checkpoint to {save_path}")

            # Update progress bar with current metrics
            progress_bar.set_postfix(
                {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
            )
            accelerator.log(
                {"loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]},
                step=global_step,
            )

            # Break if max steps reached
            if global_step >= args.max_train_steps:
                break

        # Run validation at the end of each epoch
        if (
            accelerator.is_main_process
            and args.validation_prompt is not None
            and epoch % args.validation_epochs == 0
        ):
            # ═════════ BEGIN VALIDATION ═════════
            logger.info("Running validation...")

            pipeline = StableDiffusion3Pipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                revision=args.revision,
                variant=args.variant,
                torch_dtype=weight_dtype,
                # To save VRAM, load components onto CPU first.
                low_cpu_mem_usage=True,
            )
            pipeline.scheduler = noise_scheduler

            if not args.full_finetune:
                pipeline.transformer.add_adapter(transformer_lora_config)
                if args.train_text_encoder:
                    pipeline.text_encoder.add_adapter(text_lora_config)
                    pipeline.text_encoder_2.add_adapter(text_lora_config)

                transformer_lora_state_dict = get_peft_model_state_dict(
                    accelerator.unwrap_model(transformer)
                )

                if args.train_text_encoder:
                    text_encoder_lora_state_dict = get_peft_model_state_dict(
                        accelerator.unwrap_model(text_encoder_one)
                    )
                    text_encoder_2_lora_state_dict = get_peft_model_state_dict(
                        accelerator.unwrap_model(text_encoder_two)
                    )

                set_peft_model_state_dict(
                    pipeline.transformer, transformer_lora_state_dict
                )
                if args.train_text_encoder:
                    set_peft_model_state_dict(
                        pipeline.text_encoder, text_encoder_lora_state_dict
                    )
                    set_peft_model_state_dict(
                        pipeline.text_encoder_2, text_encoder_2_lora_state_dict
                    )

                _ = log_validation(pipeline, epoch, is_final=False)

                del pipeline, transformer_lora_state_dict
                if args.train_text_encoder:
                    del text_encoder_lora_state_dict, text_encoder_2_lora_state_dict
                free_memory()
                logger.info("Finished validation.")
                # ═════════ END VALIDATION ═════════
            else:
                # Full finetune: directly load full transformer weights into pipeline.
                pipeline.transformer.load_state_dict(
                    accelerator.unwrap_model(transformer).state_dict()
                )

                _ = log_validation(pipeline, epoch, is_final=False)

                del pipeline
                free_memory()
                logger.info("Finished validation.")
                # ═════════ END VALIDATION ═════════

    # ═══════════════════════════════════════════════════════════
    # Final model saving and validation
    # ═══════════════════════════════════════════════════════════
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        logger.info("Moving models to CPU for saving...")

        transformer_unwrapped = (
            accelerator.unwrap_model(transformer).to("cpu").to(torch.float32)
        )

        if args.full_finetune:
            # Save the *full* transformer weights.
            transformer_unwrapped.save_pretrained(
                os.path.join(args.output_dir, "transformer")
            )
            # For compatibility, also save as plain state dict.
            torch.save(
                transformer_unwrapped.state_dict(),
                os.path.join(args.output_dir, "transformer_full_finetune.pt"),
            )
            transformer_lora_layers = None
        else:
            # LoRA-only saving (existing behavior).
            transformer_lora_layers = get_peft_model_state_dict(transformer_unwrapped)

        if args.train_text_encoder:
            text_encoder_one_unwrapped = (
                accelerator.unwrap_model(text_encoder_one).to("cpu").to(torch.float32)
            )
            text_encoder_two_unwrapped = (
                accelerator.unwrap_model(text_encoder_two).to("cpu").to(torch.float32)
            )

            text_encoder_lora_layers = get_peft_model_state_dict(
                text_encoder_one_unwrapped
            )
            text_encoder_2_lora_layers = get_peft_model_state_dict(
                text_encoder_two_unwrapped
            )
        else:
            text_encoder_lora_layers = None
            text_encoder_2_lora_layers = None

        if not args.full_finetune:
            # Only call save_lora_weights in LoRA mode.
            StableDiffusion3Pipeline.save_lora_weights(
                save_directory=args.output_dir,
                transformer_lora_layers=transformer_lora_layers,
                text_encoder_lora_layers=text_encoder_lora_layers,
                text_encoder_2_lora_layers=text_encoder_2_lora_layers,
            )

        # Run final validation if specified
        print("Running final validation and saving images...")
        if args.validation_prompt is not None and args.num_validation_images > 0:
            pipeline = StableDiffusion3Pipeline.from_pretrained(
                args.pretrained_model_name_or_path,
                revision=args.revision,
                variant=args.variant,
                torch_dtype=weight_dtype,
            )
            pipeline.scheduler = noise_scheduler

            if args.full_finetune:
                # Load fully finetuned transformer weights.
                pipeline.transformer.load_state_dict(transformer_unwrapped.state_dict())
            else:
                pipeline.load_lora_weights(args.output_dir)

            images = log_validation(pipeline, epoch, is_final=True)

            validation_save_dir = os.path.join(args.output_dir, "validation_images")
            os.makedirs(validation_save_dir, exist_ok=True)
            if isinstance(args.validation_prompt, str):
                validation_prompts = [
                    args.validation_prompt
                ] * args.num_validation_images
            else:
                validation_prompts = args.validation_prompt
            for i, img in enumerate(images):
                # prompt_str = validation_prompts[i][:20].replace(" ", "_")
                img.save(os.path.join(validation_save_dir, f"_{i}.png"))

    accelerator.end_training()


if __name__ == "__main__":
    args = parse_args()
    main(args)
