"""
Synthetic data generator for LoRA training demonstration.

Generates random token sequences so the training loop can run end-to-end
without requiring real datasets. This is useful for verifying that the
LoRA integration is correctly wired up.
"""

from typing import Any, Dict

import torch
from torch.utils.data import DataLoader, Dataset


class SyntheticLMDataset(Dataset):
    """Dataset of random token sequences for language model training.

    Each sample contains an ``input_ids`` tensor and a ``labels`` tensor
    (identical to input_ids, for next-token prediction).

    Args:
        num_samples: Number of samples in the dataset.
        seq_length: Length of each token sequence.
        vocab_size: Size of the vocabulary (tokens are sampled uniformly).
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        num_samples: int = 5000,
        seq_length: int = 64,
        vocab_size: int = 10000,
        seed: int = 42,
    ):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.data = torch.randint(0, vocab_size, (num_samples, seq_length), generator=generator)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        tokens = self.data[idx]
        return {"input_ids": tokens, "labels": tokens}


def build_dataloaders(config: Dict[str, Any]) -> tuple:
    """Build train and eval DataLoaders from configuration.

    Args:
        config: Full configuration dictionary.

    Returns:
        Tuple of (train_loader, eval_loader).
    """
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    train_dataset = SyntheticLMDataset(
        num_samples=data_cfg["train_samples"],
        seq_length=data_cfg["seq_length"],
        vocab_size=model_cfg["vocab_size"],
        seed=train_cfg["seed"],
    )
    eval_dataset = SyntheticLMDataset(
        num_samples=data_cfg["eval_samples"],
        seq_length=data_cfg["seq_length"],
        vocab_size=model_cfg["vocab_size"],
        seed=train_cfg["seed"] + 1,
    )

    train_loader = DataLoader(train_dataset, batch_size=train_cfg["batch_size"], shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=train_cfg["batch_size"], shuffle=False)
    return train_loader, eval_loader
