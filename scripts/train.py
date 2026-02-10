#!/usr/bin/env python3
"""
Train a model with LoRA adaptation.

Demonstrates the complete LoRA integration workflow:
  1. Build model with LoRA-enhanced layers
  2. Freeze non-LoRA parameters
  3. Train (only LoRA parameters are updated)
  4. Save compact LoRA-only checkpoint

Usage:
    python scripts/train.py
    python scripts/train.py --config config/default.yaml
    python scripts/train.py --config config/default.yaml --epochs 5 --lr 1e-4
"""

import argparse
import logging
import sys
from pathlib import Path

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from examples.simple_transformer import build_model
from examples.synthetic_data import build_dataloaders
from src.training import LoRATrainer
from src.utils import count_parameters, load_config, mark_only_lora_as_trainable

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML config file")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument("--lora-r", type=int, default=None, help="Override LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=None, help="Override LoRA alpha")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, cuda:0, etc.)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load and apply config overrides
    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.lr is not None:
        config["training"]["learning_rate"] = args.lr
    if args.lora_r is not None:
        config["lora"]["r"] = args.lora_r
    if args.lora_alpha is not None:
        config["lora"]["alpha"] = args.lora_alpha
    if args.batch_size is not None:
        config["training"]["batch_size"] = args.batch_size
    if args.seed is not None:
        config["training"]["seed"] = args.seed

    # Set seed
    seed = config["training"]["seed"]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Device
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Step 1-2: Build model with LoRA layers
    logger.info("Building model with LoRA (r=%d, alpha=%d)...", config["lora"]["r"], config["lora"]["alpha"])
    model = build_model(config)

    total_before = sum(p.numel() for p in model.parameters())
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Before freezing: %s trainable / %s total", f"{trainable_before:,}", f"{total_before:,}")

    # Step 3: Freeze non-LoRA parameters
    bias_mode = config["lora"].get("bias", "none")
    logger.info("Freezing non-LoRA parameters (bias mode: %s)...", bias_mode)
    mark_only_lora_as_trainable(model, bias=bias_mode)

    trainable, total = count_parameters(model)
    logger.info(
        "After freezing: %s trainable / %s total (%.2f%%)",
        f"{trainable:,}", f"{total:,}", 100.0 * trainable / total,
    )

    # Build data
    logger.info("Building synthetic data loaders...")
    train_loader, eval_loader = build_dataloaders(config)
    logger.info("Train batches: %d | Eval batches: %d", len(train_loader), len(eval_loader))

    # Step 4: Train
    trainer = LoRATrainer(
        model=model,
        train_loader=train_loader,
        eval_loader=eval_loader,
        config=config,
        device=device,
    )
    metrics = trainer.train()

    # Step 5: Save (already done inside trainer, log final location)
    logger.info("Training complete. Final metrics: %s", metrics)
    logger.info("Checkpoints saved to: %s", config["checkpoint"]["save_dir"])


if __name__ == "__main__":
    main()
