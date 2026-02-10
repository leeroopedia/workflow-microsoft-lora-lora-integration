"""
Configuration loading utility.

Loads YAML configuration files and provides defaults for missing values.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "lora": {
        "r": 8,
        "alpha": 16,
        "dropout": 0.05,
        "bias": "none",
        "target_modules": ["linear"],
    },
    "model": {
        "name": "simple_transformer",
        "hidden_dim": 256,
        "num_layers": 4,
        "num_heads": 8,
        "vocab_size": 10000,
        "max_seq_length": 128,
        "dropout": 0.1,
    },
    "training": {
        "epochs": 3,
        "batch_size": 16,
        "learning_rate": 3e-4,
        "weight_decay": 0.01,
        "warmup_steps": 100,
        "max_grad_norm": 1.0,
        "optimizer": "adamw",
        "scheduler": "cosine",
        "log_interval": 50,
        "save_interval": 500,
        "eval_interval": 250,
        "seed": 42,
    },
    "data": {
        "train_samples": 5000,
        "eval_samples": 500,
        "seq_length": 64,
    },
    "checkpoint": {
        "save_dir": "./checkpoints",
        "save_lora_only": True,
        "resume_from": None,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge override into base, preferring override values."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load configuration from a YAML file, merged with defaults.

    Args:
        config_path: Path to a YAML configuration file. If None, returns
            the default configuration.

    Returns:
        Merged configuration dictionary.
    """
    config = DEFAULT_CONFIG.copy()
    if config_path is not None:
        config_path = Path(config_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        logger.info("Loading config from %s", config_path)
        with open(config_path, "r") as f:
            user_config = yaml.safe_load(f) or {}
        config = _deep_merge(config, user_config)
    return config
