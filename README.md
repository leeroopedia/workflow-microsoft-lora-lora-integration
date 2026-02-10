# LoRA Integration Workflow

> End-to-end workflow for integrating Low-Rank Adaptation (LoRA) into any PyTorch model, reducing trainable parameters by orders of magnitude while preserving model quality.

## Overview

### What is this?

This repository implements the standard 6-step process for adding LoRA to a pretrained PyTorch model. LoRA works by injecting small, trainable low-rank matrices alongside frozen pretrained weights. Instead of updating millions of parameters during fine-tuning, only the compact LoRA matrices are trained — then merged back into the original weights for deployment with zero inference overhead.

### Why use this?

Fine-tuning large models is expensive: it requires storing a full copy of all parameters per task, consumes significant GPU memory, and risks catastrophic forgetting. LoRA solves these problems by reducing trainable parameters to less than 1% of the original model. A GPT-2 Medium LoRA checkpoint is ~1.5 MB compared to ~1.5 GB for the full model. Multiple task-specific adapters can share a single base model.

### When to use this?

Use this workflow when you need to:
- Adapt a pretrained model to a downstream task with limited GPU memory
- Serve multiple task-specific models from a single base checkpoint
- Fine-tune while minimizing risk of catastrophic forgetting
- Rapidly iterate on task-specific adaptations

**Example use cases:**
- Fine-tuning a language model for domain-specific text generation
- Adapting a pretrained classifier to a new label set
- Training task-specific adapters for multi-task serving

---

## Quick Start

### Prerequisites

- Python 3.8+
- PyTorch >= 1.9.0

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-microsoft-lora-lora-integration.git
cd workflow-microsoft-lora-lora-integration
pip install -r requirements.txt
```

### Basic Usage

```bash
# Train with default config (uses synthetic data so it runs anywhere)
python scripts/train.py

# Train with custom settings
python scripts/train.py --config config/default.yaml --epochs 5 --lora-r 16

# Evaluate a checkpoint
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_best.pt

# Export a merged model (no LoRA layers, zero inference overhead)
python scripts/export.py --checkpoint checkpoints/checkpoint_best.pt --output exported_model.pt
```

---

## Project Structure

```
workflow-microsoft-lora-lora-integration/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── layers/                    # LoRA layer implementations
│   │   ├── __init__.py
│   │   └── lora.py                # Linear, Embedding, MergedLinear, Conv2d, etc.
│   ├── training/                  # Training loop
│   │   ├── __init__.py
│   │   └── trainer.py             # LoRATrainer with checkpoint management
│   └── utils/                     # Utility functions
│       ├── __init__.py
│       ├── lora_utils.py          # Parameter freezing, state dict extraction
│       └── config.py              # YAML config loading with defaults
├── scripts/                       # Entry points
│   ├── train.py                   # Full training workflow
│   ├── evaluate.py                # Load checkpoint and evaluate
│   └── export.py                  # Merge LoRA weights and export
├── examples/                      # Example model and data
│   ├── __init__.py
│   ├── simple_transformer.py      # Minimal Transformer with LoRA in Q/V projections
│   └── synthetic_data.py          # Synthetic data generator for demonstration
└── tests/
    ├── __init__.py
    └── test_lora_layers.py        # Unit tests for LoRA layers and utilities
```

**Why this structure?** This follows standard ML training workflow conventions: `src/` contains reusable library code organized by responsibility (layers, training, utils), `scripts/` provides CLI entry points for each workflow phase, `examples/` provides a concrete model and data so the workflow runs out of the box, and `config/` externalizes hyperparameters.

---

## The 6-Step LoRA Integration Workflow

### Step 1: Install

```bash
pip install -r requirements.txt
```

The LoRA layer implementations are included directly in `src/layers/` — no external `loralib` dependency needed.

### Step 2: Replace Target Layers

Swap standard PyTorch layers with LoRA equivalents. Typically you target attention projections (Q, V):

```python
from src.layers import Linear as LoRALinear

# Before: self.q_proj = nn.Linear(hidden_dim, hidden_dim)
# After:
self.q_proj = LoRALinear(hidden_dim, hidden_dim, r=8, lora_alpha=16)
```

See `examples/simple_transformer.py` for a complete example with Q and V projections adapted.

### Step 3: Freeze Non-LoRA Parameters

```python
from src.utils import mark_only_lora_as_trainable

mark_only_lora_as_trainable(model, bias="none")
# Now only lora_A and lora_B matrices are trainable (~0.5% of total params)
```

### Step 4: Train

Run the standard PyTorch training loop — only LoRA parameters receive gradients:

```bash
python scripts/train.py --config config/default.yaml
```

### Step 5: Save LoRA Checkpoint

The trainer automatically saves compact LoRA-only checkpoints:

```python
from src.utils import lora_state_dict

state = lora_state_dict(model, bias="none")
torch.save({"model_state_dict": state}, "lora_checkpoint.pt")
# Result: ~KB instead of ~GB
```

### Step 6: Load and Merge for Inference

```python
# Load base model + LoRA checkpoint
model.load_state_dict(lora_checkpoint, strict=False)

# Merge weights: W' = W + B @ A * scaling
model.eval()  # Triggers automatic merging — zero inference overhead
```

```bash
python scripts/evaluate.py --checkpoint checkpoints/checkpoint_best.pt
python scripts/export.py --checkpoint checkpoints/checkpoint_best.pt --output merged.pt
```

---

## Configuration

All hyperparameters are controlled via `config/default.yaml`. CLI arguments override config values.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `lora.r` | LoRA rank — higher means more capacity but more parameters | `8` |
| `lora.alpha` | Scaling factor. Effective scale = alpha / r | `16` |
| `lora.dropout` | Dropout on input before the LoRA path | `0.05` |
| `lora.bias` | Bias training: `"none"`, `"all"`, or `"lora_only"` | `"none"` |
| `training.learning_rate` | Learning rate (may need to be higher than full fine-tuning) | `3e-4` |
| `training.epochs` | Number of training epochs | `3` |
| `training.batch_size` | Batch size per device | `16` |
| `checkpoint.save_lora_only` | Save only LoRA params (compact checkpoint) | `true` |

---

## Available LoRA Layers

| Layer | Replaces | Key Feature |
|-------|----------|-------------|
| `Linear` | `nn.Linear` | Standard LoRA with optional `fan_in_fan_out` for transposed weights |
| `Embedding` | `nn.Embedding` | LoRA on embedding lookup tables |
| `MergedLinear` | `nn.Linear` | Selective LoRA on sub-projections (e.g., Q+V but not K in combined QKV) |
| `Conv1d` | `nn.Conv1d` | LoRA on 1D convolutions |
| `Conv2d` | `nn.Conv2d` | LoRA on 2D convolutions |
| `Conv3d` | `nn.Conv3d` | LoRA on 3D convolutions |

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
# Or without pytest:
python tests/test_lora_layers.py
```

---

## References

- **Paper:** [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) (Hu et al., 2021)
- **Original Repository:** [microsoft/LoRA](https://github.com/microsoft/LoRA)
- **loralib on PyPI:** [loralib](https://pypi.org/project/loralib/)

---

## License

MIT License — see [LICENSE](LICENSE) for details.
