import os
from PIL import Image
import datetime
import dateutil.tz as tz
from tqdm import tqdm
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms

import pytorch_lightning as pl

from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
)
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import seed_everything
from models.sd_diffusion import StableDiffusionModel
from models.dit_diffusion import DiTDiffusionModel
from models.losses import psnr, ssim, FrechetInceptionDistance
from dataset.embed import EmbedDiffusionDataset
from dataset.vindr import VinDr
from dataset.transforms import OtsuCut, RemoveTextLabel
from opt import parse_args

torch.autograd.set_detect_anomaly(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -------------------------------
# Main entry: training and sampling
# -------------------------------
if __name__ == "__main__":
    # Path to your dataset folder containing images and their captions (.txt files).
    args = parse_args()
    if "bf16" in args.precision:
        args.dtype = torch.bfloat16
    else:
        args.dtype = torch.float16

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")

    # Add model size argument or set default
    if not hasattr(args, "model_size"):
        args.model_size = "small"  # Use small model by default

    norm_prob = 0 if args.no_norm else 1
    if args.no_aug:
        transform = transforms.Compose(
            [
                RemoveTextLabel(),
                transforms.Resize(
                    (args.image_size, args.image_size)
                ),  # Adjust based on model requirements
                transforms.ToTensor(),
                transforms.RandomApply(
                    [transforms.Normalize(mean=[0.5], std=[0.5])], p=norm_prob
                ),  # Normalize to [-1, 1]
            ]
        )
        test_transform = transforms.Compose(
            [
                RemoveTextLabel(),
                transforms.Resize(
                    (args.image_size, args.image_size)
                ),  # Adjust based on model requirements
                transforms.ToTensor(),
                transforms.RandomApply(
                    [transforms.Normalize(mean=[0.5], std=[0.5])], p=norm_prob
                ),  # Normalize to [-1, 1]
            ]
        )
    else:
        transform = transforms.Compose(
            [
                OtsuCut(False, True),
                transforms.Resize(
                    (args.image_size, args.image_size)
                ),  # Adjust based on model requirements
                transforms.RandomAffine(
                    degrees=5,
                    translate=(0, 0),  # Small translations
                    scale=(0.95, 1.05),  # Zoom
                ),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=5)], p=0.2),
                transforms.ToTensor(),
                transforms.RandomApply(
                    [transforms.Normalize(mean=[0.5], std=[0.5])], p=norm_prob
                ),  # Normalize to [-1, 1]
            ]
        )
        test_transform = transforms.Compose(
            [
                OtsuCut(False, True),
                transforms.Resize(
                    (args.image_size, args.image_size)
                ),  # Adjust based on model requirements
                transforms.ToTensor(),
                transforms.RandomApply(
                    [transforms.Normalize(mean=[0.5], std=[0.5])], p=norm_prob
                ),  # Normalize to [-1, 1]
            ]
        )

    # Create dataset and dataloader.
    if args.embed:
        dataset = EmbedDiffusionDataset(args, split="train", transform=transform)
        test_dataset = EmbedDiffusionDataset(
            args, split="test", transform=test_transform
        )
    elif args.vindr:
        dataset = VinDr(args, split="train", transform=transform)
        test_dataset = VinDr(args, split="test", transform=test_transform)
    else:
        raise ValueError("Please specify the dataset type: --embed or --vindr")
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    # Initialize our Lightning module with the StableDiffusionModel (from scratch)
    args.max_steps = args.epochs * len(dataloader) // (args.grad_accum * args.devices)
    args.warm_up = args.warm_up * len(dataloader) // (args.grad_accum * args.devices)

    # Print EMA info if enabled
    if args.use_ema:
        print(f"### EMA enabled with decay: {args.ema_decay}")

    if args.dit:
        model = DiTDiffusionModel(
            pretrained_vae_name="stable-diffusion-v1-5/stable-diffusion-v1-5",
            dit_model_type=args.dit_model_type,  # Use DiT-B/2, DiT-B/4, 'DiT-B/8'
            learning_rate=args.lr,
            args=args,
        )
    else:
        model = StableDiffusionModel(
            pretrained_model_name="stable-diffusion-v1-5/stable-diffusion-v1-5",
            model_size=args.model_size,  # Use "small", "tiny", "medium", or "large"
            learning_rate=args.lr,
            args=args,
        )
    # Load the model from a checkpoint if specified.
    if args.load_pretrained:
        # Load the pre-trained model from a checkpoint.
        print(f"### Load pre-trained model from {args.load_pretrained}")
        ckpt = torch.load(args.load_pretrained, map_location="cpu")
        missing, unexpected = model.load_state_dict(ckpt)

    # Set local logger directory for saving samples and checkpoints.
    if args.eval and args.load_pretrained:
        folder_name = args.load_pretrained.split("/")[-2]
        logger_dir = os.path.join(
            BASE_DIR, f"./logs/ckpts/SD1.5_FromScratch/{folder_name}"
        )
        ckpt_dir = logger_dir
        extension = folder_name
        print(f"### Save samples to {logger_dir}")
        assert os.path.exists(
            logger_dir
        ), f"Logger directory {logger_dir} does not exist."
    else:
        now = datetime.datetime.now(tz.tzlocal())
        extension = (
            now.strftime("%Y_%m_%d_%H_%M_%S") + f"_SD1.5_From_Scratch_{args.model_size}"
        )
        if args.exp_name:
            extension += f"_{args.exp_name}"
        if args.use_ema:
            extension += "_EMA"
        ckpt_dir = os.path.join(BASE_DIR, f"logs/ckpts/SD1.5_FromScratch/{extension}")
        logger_dir = os.path.join(
            BASE_DIR, f"./logs/ckpts/SD1.5_FromScratch/{extension}"
        )
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(logger_dir, exist_ok=True)

    if not args.eval:
        dataset_name = "Embed" if args.embed else "VinDr"
        wandb_logger = WandbLogger(
            project=f"{dataset_name}_SD_FromScratch",
            save_dir=logger_dir,
            name=extension,
        )
        # Create a PyTorch Lightning Trainer.
        trainer = pl.Trainer(
            max_epochs=args.epochs,
            devices=args.devices,
            accelerator=args.accelerator,
            strategy=args.strategy,
            precision=args.precision,  # Mixed precision training
            accumulate_grad_batches=args.grad_accum,
            fast_dev_run=args.dev,
            logger=wandb_logger,
            callbacks=[
                ModelCheckpoint(
                    dirpath=ckpt_dir, monitor="train_loss", save_top_k=2, save_last=True
                ),
                LearningRateMonitor(logging_interval="step"),
            ],
        )
        if args.resume_from:
            trainer.fit(
                model,
                dataloader,
                val_dataloaders=test_dataloader,
                ckpt_path=args.resume_from,
            )
        else:
            trainer.fit(model, dataloader, val_dataloaders=test_dataloader)

    # -------------------------------
    # After training, sample an image.
    # -------------------------------
    # Set the model to evaluation mode.
    model = model.to("cuda")
    model.eval()
    if args.num_sampling > 0:
        # Sample multiple images
        print(f"### Sampling {args.num_sampling} images...")
        output_dir = os.path.join(logger_dir, "samples")
        os.makedirs(output_dir, exist_ok=True)
        print(f"### Save samples to {output_dir}")
        for i in tqdm(range(args.num_sampling)):
            data = test_dataset.__getitem__(i)
            if args.dit and not args.dit_lang_cond:
                condition = int(data["label"])
            else:
                condition = data["prompt"]
            mask = data["mask"]
            generated_image = model.sample_image(
                condition,
                num_inference_steps=args.num_inference_steps,
                height=args.image_size,
                width=args.image_size,
                mask=mask,
                index=i,
                log_dir=output_dir,
            )
            output_path = f"{output_dir}/sample_output_{i}.png"
            desciption_path = f"{output_dir}/sample_output_{i}.txt"
            with open(desciption_path, "w") as f:
                f.write(condition)
            if generated_image.max() < 1.0:
                # If the generated image is in the range [0, 1], convert to uint8
                generated_image = (generated_image * 255).clamp(0, 255).to(torch.uint8)
            Image.fromarray(generated_image).convert("L").save(output_path)
