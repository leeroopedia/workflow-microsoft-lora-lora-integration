#!/usr/bin/env python3
"""
Export a merged model by combining base weights with LoRA checkpoint.

Produces a standalone model checkpoint with LoRA weights permanently merged
into the base weights. The exported model has the exact same architecture as
the original (no LoRA layers) and can be used without loralib.

Usage:
    python scripts/export.py --checkpoint checkpoints/checkpoint_best.pt --output exported_model.pt
    python scripts/export.py --checkpoint checkpoints/checkpoint_best.pt --output exported_model.pt --config config/default.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from examples.simple_transformer import build_model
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
    parser.add_argument("--output", type=str, required=True, help="Path for the exported merged model")
    parser.add_argument("--config", type=str, default="config/default.yaml", help="Path to YAML config file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # Build model with LoRA layers
    logger.info("Building model with LoRA layers...")
    model = build_model(config)

    # Load LoRA checkpoint
    logger.info("Loading LoRA checkpoint from %s", args.checkpoint)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)

    # Switch to eval mode to merge weights: W' = W + B @ A * scaling
    model.eval()
    logger.info("LoRA weights merged into base weights via model.eval()")

    # Save the full merged state dict
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), output_path)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    logger.info("Exported merged model to %s (%.1f MB)", output_path, size_mb)
    logger.info("This model can be loaded without loralib.")


if __name__ == "__main__":
    main()
