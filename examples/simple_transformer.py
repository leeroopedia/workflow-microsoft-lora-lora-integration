"""
Simple Transformer model demonstrating LoRA integration.

This module provides a minimal Transformer language model that shows how to
replace standard nn.Linear layers with LoRA-enhanced equivalents. It serves
as a concrete example of Step 2 (Replace Target Layers) from the LoRA
integration workflow.

The model is intentionally small so it can run on a CPU for demonstration
purposes.
"""

import math
from typing import Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers import Linear as LoRALinear


class TransformerBlock(nn.Module):
    """Single Transformer block with LoRA-adapted attention projections."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        lora_r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        # Attention projections — replace Q and V with LoRA layers
        # K projection is left as standard nn.Linear (no LoRA)
        self.q_proj = LoRALinear(hidden_dim, hidden_dim, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = LoRALinear(hidden_dim, hidden_dim, r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        # Feed-forward network
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        self.ln1 = nn.LayerNorm(hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape

        # Self-attention with LoRA in Q and V
        residual = x
        x = self.ln1(x)
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = residual + self.dropout(self.out_proj(out))

        # Feed-forward
        residual = x
        x = self.ln2(x)
        x = residual + self.dropout(self.ff(x))
        return x


class SimpleTransformerLM(nn.Module):
    """Minimal Transformer language model with LoRA-adapted attention.

    This model demonstrates the standard LoRA integration pattern:
    - Q and V projections are replaced with LoRA-enhanced Linear layers
    - K projection and FFN layers remain standard nn.Linear
    - When lora_r=0, all layers behave as standard nn.Linear (LoRA disabled)

    Args:
        vocab_size: Size of the vocabulary.
        hidden_dim: Model hidden dimension.
        num_layers: Number of Transformer blocks.
        num_heads: Number of attention heads.
        max_seq_length: Maximum sequence length.
        dropout: Dropout probability.
        lora_r: LoRA rank (0 to disable).
        lora_alpha: LoRA scaling factor.
        lora_dropout: Dropout on the LoRA path.
    """

    def __init__(
        self,
        vocab_size: int = 10000,
        hidden_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 8,
        max_seq_length: int = 128,
        dropout: float = 0.1,
        lora_r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
    ):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, hidden_dim)
        self.pos_emb = nn.Embedding(max_seq_length, hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=lora_dropout,
            )
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, vocab_size, bias=False)

        # Weight tying
        self.head.weight = self.token_emb.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass returning logits over the vocabulary.

        Args:
            input_ids: Token IDs of shape (batch_size, seq_length).

        Returns:
            Logits of shape (batch_size, seq_length, vocab_size).
        """
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.token_emb(input_ids) + self.pos_emb(positions))

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)
        return logits


def build_model(config: Dict[str, Any]) -> SimpleTransformerLM:
    """Build a SimpleTransformerLM from a configuration dictionary.

    Args:
        config: Full configuration (must have 'model' and 'lora' sections).

    Returns:
        Initialized model instance.
    """
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    return SimpleTransformerLM(
        vocab_size=model_cfg["vocab_size"],
        hidden_dim=model_cfg["hidden_dim"],
        num_layers=model_cfg["num_layers"],
        num_heads=model_cfg["num_heads"],
        max_seq_length=model_cfg["max_seq_length"],
        dropout=model_cfg["dropout"],
        lora_r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg.get("dropout", 0.0),
    )
