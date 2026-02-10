"""
Tests for LoRA layer implementations.

Verifies:
- LoRA layers produce correct output shapes
- Weight merging in eval mode is mathematically correct
- Freezing utility correctly sets requires_grad
- LoRA state dict extraction works
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn

from src.layers import Linear, Embedding, MergedLinear, Conv2d
from src.utils.lora_utils import mark_only_lora_as_trainable, lora_state_dict, count_parameters


def test_linear_output_shape():
    layer = Linear(64, 128, r=4, lora_alpha=8)
    x = torch.randn(2, 10, 64)
    out = layer(x)
    assert out.shape == (2, 10, 128), f"Expected (2, 10, 128), got {out.shape}"


def test_linear_merge_unmerge():
    """Verify that merging and unmerging produces identical outputs."""
    layer = Linear(32, 64, r=4, lora_alpha=8)
    x = torch.randn(1, 5, 32)

    # Forward in train mode (unmerged)
    layer.train()
    out_train = layer(x).detach()

    # Forward in eval mode (merged)
    layer.eval()
    out_eval = layer(x).detach()

    # Results should be numerically identical
    assert torch.allclose(out_train, out_eval, atol=1e-5), "Merged and unmerged outputs differ"


def test_linear_no_lora():
    """With r=0, layer should behave as standard nn.Linear."""
    layer = Linear(32, 64, r=0)
    ref_layer = nn.Linear(32, 64)
    ref_layer.weight.data = layer.weight.data.clone()
    ref_layer.bias.data = layer.bias.data.clone()

    x = torch.randn(1, 5, 32)
    assert torch.allclose(layer(x), ref_layer(x), atol=1e-6)


def test_embedding_output_shape():
    layer = Embedding(1000, 64, r=4, lora_alpha=8)
    x = torch.randint(0, 1000, (2, 10))
    out = layer(x)
    assert out.shape == (2, 10, 64)


def test_merged_linear_output_shape():
    layer = MergedLinear(64, 192, r=4, lora_alpha=8, enable_lora=[True, False, True])
    x = torch.randn(2, 10, 64)
    out = layer(x)
    assert out.shape == (2, 10, 192)


def test_conv2d_output_shape():
    layer = Conv2d(3, 16, kernel_size=3, r=4, lora_alpha=8, padding=1)
    x = torch.randn(2, 3, 32, 32)
    out = layer(x)
    assert out.shape == (2, 16, 32, 32)


def test_freeze_parameters():
    """Test that mark_only_lora_as_trainable correctly freezes non-LoRA params."""
    model = nn.Sequential(
        Linear(32, 64, r=4, lora_alpha=8),
        nn.ReLU(),
        nn.Linear(64, 10),
    )
    mark_only_lora_as_trainable(model, bias="none")

    for name, param in model.named_parameters():
        if "lora_" in name:
            assert param.requires_grad, f"{name} should be trainable"
        else:
            assert not param.requires_grad, f"{name} should be frozen"


def test_lora_state_dict():
    """Test that lora_state_dict only contains LoRA parameters."""
    model = nn.Sequential(
        Linear(32, 64, r=4, lora_alpha=8),
        nn.Linear(64, 10),
    )
    state = lora_state_dict(model, bias="none")
    for key in state:
        assert "lora_" in key, f"Non-LoRA key found: {key}"
    assert len(state) > 0, "No LoRA parameters found"


def test_count_parameters():
    model = nn.Sequential(
        Linear(32, 64, r=4, lora_alpha=8),
        nn.Linear(64, 10),
    )
    mark_only_lora_as_trainable(model, bias="none")
    trainable, total = count_parameters(model)
    assert trainable < total, "Trainable params should be less than total after freezing"
    assert trainable > 0, "Should have some trainable params (LoRA)"


if __name__ == "__main__":
    test_linear_output_shape()
    test_linear_merge_unmerge()
    test_linear_no_lora()
    test_embedding_output_shape()
    test_merged_linear_output_shape()
    test_conv2d_output_shape()
    test_freeze_parameters()
    test_lora_state_dict()
    test_count_parameters()
    print("All tests passed!")
