#!/usr/bin/env python3
"""
Evaluate a LoRA checkpoint.

Loads a base model, applies a saved LoRA checkpoint, merges weights via
model.eval(), and evaluates on the synthetic evaluation set.

Usage:
    python scripts/evaluate.py --checkpoint checkpoints/checkpoint_best.pt
    python scripts/evaluate.py --checkpoint checkpoints/checkpoint_final.pt --config config/default.yaml
"""

import argparse
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from examples.simple_transformer import build_model
from examples.synthetic_data import build_dataloaders
from src.utils import load_config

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
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to LoRA checkpoint file")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML config file")
    parser.add_argument("--device", type=str, default=None, help="Device (cpu, cuda, etc.)")
    return parser.parse_args()


@torch.no_grad()
def evaluate(model: nn.Module, eval_loader, device: torch.device) -> dict:
    """Run evaluation and return metrics."""
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    num_batches = 0

    for batch in eval_loader:
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        logits = model(input_ids)

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        total_loss += loss.item()
        num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    perplexity = math.exp(min(avg_loss, 20))
    return {"eval_loss": avg_loss, "perplexity": perplexity}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    # Build model with LoRA layers
    logger.info("Building model...")
    model = build_model(config)

    # Step 6: Load LoRA checkpoint (strict=False since checkpoint only has LoRA params)
    logger.info("Loading LoRA checkpoint from %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # Switch to eval mode — this merges LoRA weights into base weights
    model.to(device)
    model.eval()
    logger.info("Weights merged via model.eval() — zero additional inference latency")

    # Evaluate
    _, eval_loader = build_dataloaders(config)
    metrics = evaluate(model, eval_loader, device)

    logger.info("Evaluation results:")
    logger.info("  Loss:       %.4f", metrics["eval_loss"])
    logger.info("  Perplexity: %.2f", metrics["perplexity"])


if __name__ == "__main__":
    main()
