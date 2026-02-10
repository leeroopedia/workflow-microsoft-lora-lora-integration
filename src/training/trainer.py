"""
LoRA training loop implementation.

Provides a self-contained trainer that handles:
- Optimizer and scheduler creation
- Training and evaluation loops
- LoRA-only checkpoint saving and loading
- Logging and metric tracking
"""

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.lora_utils import count_parameters, lora_state_dict

logger = logging.getLogger(__name__)


class LoRATrainer:
    """Trainer for models with LoRA-adapted layers.

    Runs a standard PyTorch training loop but saves only the LoRA parameters
    at checkpoint time, producing compact checkpoint files.

    Args:
        model: PyTorch model with LoRA layers (parameters already frozen).
        train_loader: DataLoader for training data.
        eval_loader: DataLoader for evaluation data.
        config: Training configuration dictionary (see config/default.yaml).
        device: Device to train on.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        eval_loader: Optional[DataLoader],
        config: Dict[str, Any],
        device: torch.device,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.eval_loader = eval_loader
        self.config = config
        self.device = device

        train_cfg = config["training"]
        self.optimizer = self._build_optimizer(train_cfg)
        self.scheduler = self._build_scheduler(train_cfg)
        self.criterion = nn.CrossEntropyLoss()

        self.save_dir = Path(config["checkpoint"]["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_lora_only = config["checkpoint"].get("save_lora_only", True)
        self.bias_mode = config["lora"].get("bias", "none")

        trainable, total = count_parameters(self.model)
        logger.info(
            "Parameter summary: %s trainable / %s total (%.2f%%)",
            f"{trainable:,}", f"{total:,}", 100.0 * trainable / total if total > 0 else 0,
        )

    def _build_optimizer(self, train_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
        params = [p for p in self.model.parameters() if p.requires_grad]
        opt_name = train_cfg.get("optimizer", "adamw").lower()
        lr = train_cfg["learning_rate"]
        wd = train_cfg.get("weight_decay", 0.01)
        if opt_name == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        elif opt_name == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=wd)
        else:
            raise ValueError(f"Unknown optimizer: {opt_name}")

    def _build_scheduler(self, train_cfg: Dict[str, Any]):
        sched_name = train_cfg.get("scheduler", "cosine").lower()
        warmup = train_cfg.get("warmup_steps", 0)
        total_steps = train_cfg["epochs"] * len(self.train_loader)

        if sched_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=total_steps)
        elif sched_name == "linear":
            return torch.optim.lr_scheduler.LinearLR(
                self.optimizer, start_factor=1.0, end_factor=0.0, total_iters=total_steps,
            )
        elif sched_name == "constant":
            return torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0, total_iters=total_steps)
        else:
            raise ValueError(f"Unknown scheduler: {sched_name}")

    def train(self) -> Dict[str, float]:
        """Run the full training loop.

        Returns:
            Dictionary with final training metrics.
        """
        train_cfg = self.config["training"]
        epochs = train_cfg["epochs"]
        log_interval = train_cfg.get("log_interval", 50)
        save_interval = train_cfg.get("save_interval", 500)
        eval_interval = train_cfg.get("eval_interval", 250)
        max_grad_norm = train_cfg.get("max_grad_norm", 1.0)

        global_step = 0
        best_eval_loss = float("inf")

        for epoch in range(1, epochs + 1):
            self.model.train()
            epoch_loss = 0.0
            num_batches = 0

            for batch_idx, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.device)
                labels = batch["labels"].to(self.device)

                self.optimizer.zero_grad()
                logits = self.model(input_ids)

                # Shift for next-token prediction
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                loss = self.criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

                loss.backward()
                if max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()

                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1

                if global_step % log_interval == 0:
                    avg_loss = epoch_loss / num_batches
                    lr = self.optimizer.param_groups[0]["lr"]
                    logger.info(
                        "Epoch %d | Step %d | Loss %.4f | LR %.2e",
                        epoch, global_step, avg_loss, lr,
                    )

                if eval_interval > 0 and global_step % eval_interval == 0 and self.eval_loader is not None:
                    eval_loss = self.evaluate()
                    if eval_loss < best_eval_loss:
                        best_eval_loss = eval_loss
                        self.save_checkpoint("best")
                    self.model.train()

                if save_interval > 0 and global_step % save_interval == 0:
                    self.save_checkpoint(f"step_{global_step}")

            avg_epoch_loss = epoch_loss / max(num_batches, 1)
            logger.info("Epoch %d complete | Avg loss: %.4f", epoch, avg_epoch_loss)

        self.save_checkpoint("final")
        logger.info("Training complete. Best eval loss: %.4f", best_eval_loss)
        return {"train_loss": avg_epoch_loss, "best_eval_loss": best_eval_loss}

    @torch.no_grad()
    def evaluate(self) -> float:
        """Evaluate the model on the eval dataset.

        Returns:
            Average evaluation loss.
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in self.eval_loader:
            input_ids = batch["input_ids"].to(self.device)
            labels = batch["labels"].to(self.device)
            logits = self.model(input_ids)

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = self.criterion(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        logger.info("Evaluation | Loss: %.4f | Perplexity: %.2f", avg_loss, math.exp(min(avg_loss, 20)))
        return avg_loss

    def save_checkpoint(self, name: str) -> Path:
        """Save a checkpoint (LoRA-only or full).

        Args:
            name: Checkpoint identifier (e.g., "best", "step_500", "final").

        Returns:
            Path to the saved checkpoint file.
        """
        ckpt_path = self.save_dir / f"checkpoint_{name}.pt"
        if self.save_lora_only:
            state = lora_state_dict(self.model, bias=self.bias_mode)
            logger.info("Saving LoRA-only checkpoint (%d params) to %s", len(state), ckpt_path)
        else:
            state = self.model.state_dict()
            logger.info("Saving full checkpoint to %s", ckpt_path)
        torch.save({"model_state_dict": state, "name": name}, ckpt_path)
        return ckpt_path

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        """Load a LoRA checkpoint into the model.

        Args:
            ckpt_path: Path to the checkpoint file.
        """
        ckpt_path = Path(ckpt_path)
        logger.info("Loading checkpoint from %s", ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=False)
        logger.info("Checkpoint loaded (strict=False, LoRA params merged)")
