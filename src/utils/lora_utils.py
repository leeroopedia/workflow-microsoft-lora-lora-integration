"""
LoRA utility functions for parameter management.

Provides:
- mark_only_lora_as_trainable: Freeze all non-LoRA parameters in a model.
- lora_state_dict: Extract only LoRA parameters from a model's state dict.
- count_parameters: Report trainable vs total parameter counts.

Copyright (c) Microsoft Corporation. All rights reserved.
Licensed under the MIT License (MIT). See LICENSE in the repo root for license information.
"""

import logging
from typing import Dict, Tuple

import torch
import torch.nn as nn

from ..layers.lora import LoRALayer

logger = logging.getLogger(__name__)


def mark_only_lora_as_trainable(model: nn.Module, bias: str = "none") -> None:
    """Freeze all parameters except LoRA matrices (and optionally biases).

    After calling this function, only parameters whose names contain ``lora_``
    will have ``requires_grad=True``. The ``bias`` argument controls whether
    bias vectors are also kept trainable.

    Args:
        model: PyTorch model containing LoRA layers.
        bias: Bias training strategy.
            - ``"none"``: No biases are trained.
            - ``"all"``: All bias parameters in the model are trained.
            - ``"lora_only"``: Only biases in LoRA-adapted layers are trained.

    Raises:
        ValueError: If ``bias`` is not one of the supported values.
    """
    for n, p in model.named_parameters():
        if "lora_" not in n:
            p.requires_grad = False
    if bias == "none":
        return
    elif bias == "all":
        for n, p in model.named_parameters():
            if "bias" in n:
                p.requires_grad = True
    elif bias == "lora_only":
        for m in model.modules():
            if isinstance(m, LoRALayer) and hasattr(m, "bias") and m.bias is not None:
                m.bias.requires_grad = True
    else:
        raise ValueError(f"Unsupported bias mode: {bias!r}. Choose from 'none', 'all', 'lora_only'.")


def lora_state_dict(model: nn.Module, bias: str = "none") -> Dict[str, torch.Tensor]:
    """Extract only LoRA-related parameters from the model state dict.

    This produces a compact checkpoint containing only the trained LoRA
    matrices, which is orders of magnitude smaller than a full checkpoint.

    Args:
        model: PyTorch model containing LoRA layers.
        bias: Which bias parameters to include (must match the mode used
            during ``mark_only_lora_as_trainable``).
            - ``"none"``: Only ``lora_`` parameters.
            - ``"all"``: ``lora_`` parameters + all biases.
            - ``"lora_only"``: ``lora_`` parameters + biases from LoRA layers.

    Returns:
        Dictionary mapping parameter names to tensors for the LoRA subset.

    Raises:
        ValueError: If ``bias`` is not one of the supported values.
    """
    my_state_dict = model.state_dict()
    if bias == "none":
        return {k: my_state_dict[k] for k in my_state_dict if "lora_" in k}
    elif bias == "all":
        return {k: my_state_dict[k] for k in my_state_dict if "lora_" in k or "bias" in k}
    elif bias == "lora_only":
        to_return = {}
        for k in my_state_dict:
            if "lora_" in k:
                to_return[k] = my_state_dict[k]
                bias_name = k.split("lora_")[0] + "bias"
                if bias_name in my_state_dict:
                    to_return[bias_name] = my_state_dict[bias_name]
        return to_return
    else:
        raise ValueError(f"Unsupported bias mode: {bias!r}. Choose from 'none', 'all', 'lora_only'.")


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Count trainable and total parameters in a model.

    Args:
        model: PyTorch model.

    Returns:
        Tuple of (trainable_params, total_params).
    """
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
