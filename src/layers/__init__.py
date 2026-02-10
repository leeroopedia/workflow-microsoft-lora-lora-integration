"""
LoRA layer implementations.

Drop-in replacements for standard PyTorch layers that inject trainable
low-rank decomposition matrices alongside the frozen pretrained weights.

Based on: https://github.com/microsoft/LoRA
Paper: https://arxiv.org/abs/2106.09685
"""

from .lora import LoRALayer, Linear, Embedding, MergedLinear, Conv2d, Conv1d, Conv3d

__all__ = [
    "LoRALayer",
    "Linear",
    "Embedding",
    "MergedLinear",
    "Conv2d",
    "Conv1d",
    "Conv3d",
]
