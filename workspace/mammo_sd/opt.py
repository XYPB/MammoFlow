import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finetune SD on high-resolution mammography"
    )

    # Dataset parameters
    parser.add_argument(
        "--embed",
        action="store_true",
        help="Use Embed dataset",
    )
    parser.add_argument(
        "--vindr",
        action="store_true",
        help="Use VinDr dataset",
    )
    parser.add_argument(
        "--image_size",
        type=int,
        default=512,
        help="Input image resolution (default: 512)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Batch size (reduce if OOM occurs) (default: 2)",
    )
    parser.add_argument(
        "--screen_only",
        action="store_true",
        help="Enable screening only image training",
    )
    parser.add_argument(
        "--align_orientation", action="store_true", help="Align image orientation"
    )
    parser.add_argument(
        "--aug_text", action="store_true", help="augment text with back translation"
    )
    parser.add_argument(
        "--heavy_aug",
        action="store_true",
        help="heavy augment text with back translation",
    )
    parser.add_argument(
        "--data_pct",
        type=float,
        default=1.0,
        help="Percentage of data to use (default: 1.0)",
    )
    parser.add_argument(
        "--structural_cap",
        action="store_true",
        help="Enable structural captions",
    )
    parser.add_argument(
        "--pred_density", action="store_true", help="Enable density prediction"
    )
    parser.add_argument(
        "--pred_mass", action="store_true", help="Enable mass prediction"
    )
    parser.add_argument(
        "--pred_calc", action="store_true", help="Enable calcification prediction"
    )
    parser.add_argument(
        "--percep_loss_model",
        type=str,
        default="vgg19",
        help="Model for perceptual loss (default: vgg19)",
    )
    parser.add_argument(
        "--no_norm",
        action="store_true",
        help="Disable normalization",
    )

    # Model architecture
    parser.add_argument(
        "--lora_r",
        type=int,
        default=8,
        help="lora rank (default: 8)",
    )
    parser.add_argument(
        "--lora_alpha",
        type=int,
        default=32,
        help="lora alpha (default: 32)",
    )
    parser.add_argument(
        "--model_size",
        type=str,
        default="small",
        choices=["small", "tiny", "medium", "large"],
        help="Model size (default: small)",
    )
    parser.add_argument(
        "--mask_conditioning",
        action="store_true",
        help="Enable mask conditioning",
    )
    parser.add_argument(
        "--bioclinical_bert",
        action="store_true",
        help="Enable BioClinicalBERT for text conditioning",
    )
    parser.add_argument(
        "--biomed_clip",
        action="store_true",
        help="Enable BiomedCLIP for text conditioning",
    )

    # DiT model parameters
    parser.add_argument(
        "--dit",
        action="store_true",
        help="Use DiT model",
    )
    parser.add_argument(
        "--dit_model_type",
        type=str,
        default="DiT-S/4",
        choices=[
            "DiT-S/2",
            "DiT-S/4",
            "DiT-S/8",
            "DiT-B/2",
            "DiT-B/4",
            "DiT-B/8",
            "DiT-L/2",
            "DiT-L/4",
            "DiT-L/8",
            "DiT-XL/2",
            "DiT-XL/4",
            "DiT-XL/8",
        ],
        help="DiT model type (default: DiT-S/4)",
    )
    parser.add_argument(
        "--dit_lang_cond",
        action="store_true",
        help="Enable language conditioning for DiT model (using CLIP text encoder)",
    )

    # Training parameters
    parser.add_argument(
        "--exp_name",
        type=str,
        default=None,
        help="Experiment name (default: sd-finetune)",
    )
    parser.add_argument(
        "--lr", type=float, default=1e-4, help="Learning rate (default: 1e-4)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs (default: 5)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=1000,
        help="Maximum number of training steps (default: 1000)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=8,
        help="Number of data loader workers (default: 8)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed (default: 42)"
    )
    parser.add_argument(
        "--lr_scheduler",
        type=str,
        default="",
        choices=["", "linear", "cosine", "cosine_with_restarts"],
        help="Learning rate scheduler (default: cosine)",
    )
    parser.add_argument(
        "--warm_up",
        type=int,
        default=1,
        help="Number of warm-up epochs (default: 1)",
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-6,
        help="Minimum learning rate (default: 1e-6)",
    )
    parser.add_argument(
        "--perceptual_loss_weight",
        type=float,
        default=0.0,
        help="Weight for perceptual loss (default: 0.0)",
    )
    parser.add_argument(
        "--scheduler_type",
        type=str,
        default="ddpm",
        choices=["ddpm", "ddim"],
        help="Type of noise scheduler to use (default: ddpm)",
    )

    # Inference parameters
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Enable evaluation mode",
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=100,
        help="Number of inference steps (default: 100)",
    )
    parser.add_argument(
        "--num_sampling",
        type=int,
        default=20,
        help="Number of sampling steps (default: 20)",
    )
    parser.add_argument(
        "--mask_postprocess",
        action="store_true",
        help="Post-process mask",
    )
    parser.add_argument(
        "--scale_to_0_1",
        action="store_true",
        help="Scale images to [0, 1] range",
    )

    # Hardware/performance
    parser.add_argument(
        "--precision",
        type=str,
        default="16-mixed",
        choices=["32-true", "16-mixed", "bf16-mixed", "bf16-true"],
        help="Floating point precision (default: 16-mixed)",
    )
    parser.add_argument(
        "--grad_accum",
        type=int,
        default=4,
        help="Gradient accumulation steps (default: 4)",
    )
    parser.add_argument(
        "--no_aug",
        action="store_true",
        help="Disable data augmentation",
    )
    parser.add_argument(
        "--loss_type",
        type=str,
        default="l2",
        choices=["l1", "l2"],
        help="Loss function type (default: l2)",
    )
    parser.add_argument(
        "--l1_loss_weight",
        type=float,
        default=0.0,
        help="Weight for extra L1 loss (default: 0.0)",
    )

    # Checkpointing/resume
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint to resume training",
    )
    parser.add_argument(
        "--load_pretrained",
        type=str,
        default=None,
        help="Path to pretrained model to load (default: None)",
    )

    # Distributed training
    parser.add_argument(
        "--accelerator",
        type=str,
        default="auto",
        help="Hardware accelerator (default: auto)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="deepspeed_stage_2",
        help="DDP strategy (default: auto)",
    )
    parser.add_argument(
        "--devices", type=int, default=1, help="Number of devices to use (default: 1)"
    )

    # Experimental features
    parser.add_argument(
        "--use_ema", action="store_true", help="Enable Exponential Moving Average"
    )
    parser.add_argument(
        "--ema_decay",
        type=float,
        default=0.999,
        help="Decay factor for EMA model updates (default: 0.9999)",
    )
    parser.add_argument("--dev", action="store_true", help="Enable dev fast run")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="Enable gradient checkpointing to save memory",
    )

    parser.add_argument(
        "--save_latents",
        action="store_true",
        help="Save latents instead of images",
    )
    parser.add_argument(
        "--save_mask",
        action="store_true",
        help="Save mask instead of images",
    )
    parser.add_argument(
        "--log_all_steps",
        action="store_true",
        help="Log all steps",
    )

    args = parser.parse_args()

    return args
