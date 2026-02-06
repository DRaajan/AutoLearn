"""
Training System for the AutoLearn Brain.

Three training modes:
1. BootstrapTrainer - Initial training on synthetic data
2. IncrementalTrainer - Online learning from each task execution
3. EWCRegularizer - Elastic Weight Consolidation to prevent catastrophic forgetting
"""

import copy
import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .config import BrainConfig
from .model import AutoLearnBrain
from .tokenizer import BPETokenizer
from .utils import get_device, get_dtype, save_checkpoint

logger = logging.getLogger(__name__)


@dataclass
class TrainingExample:
    """A single training example: source tokens + target tokens + metadata."""
    src_tokens: List[int]
    tgt_tokens: List[int]
    task_type_id: int
    reward: float = 1.0  # +1.0 for success, -0.5 for failure


class TrainingDataset(Dataset):
    """PyTorch Dataset for training examples."""

    def __init__(
        self, examples: List[TrainingExample], max_seq_len: int, pad_id: int
    ):
        self.examples = examples
        self.max_seq_len = max_seq_len
        self.pad_id = pad_id

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        # Truncate and pad source
        src = ex.src_tokens[: self.max_seq_len]
        src_padded = src + [self.pad_id] * (self.max_seq_len - len(src))

        # Truncate and pad target
        tgt = ex.tgt_tokens[: self.max_seq_len]
        tgt_padded = tgt + [self.pad_id] * (self.max_seq_len - len(tgt))

        return {
            "src": torch.tensor(src_padded, dtype=torch.long),
            "tgt": torch.tensor(tgt_padded, dtype=torch.long),
            "task_type_id": torch.tensor(ex.task_type_id, dtype=torch.long),
            "reward": torch.tensor(ex.reward, dtype=torch.float32),
            "src_len": torch.tensor(len(src), dtype=torch.long),
            "tgt_len": torch.tensor(len(tgt), dtype=torch.long),
        }


class EWCRegularizer:
    """
    Elastic Weight Consolidation.

    Computes Fisher information diagonal after initial training,
    then penalizes changes to important parameters during incremental learning.
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.fisher: Dict[str, torch.Tensor] = {}
        self.anchors: Dict[str, torch.Tensor] = {}
        self._computed = False

    def compute_fisher(
        self,
        model: AutoLearnBrain,
        dataloader: DataLoader,
        device: torch.device,
        n_samples: int = None,
    ):
        """
        Compute diagonal Fisher information matrix.

        Call this after bootstrap training to establish the importance
        of each parameter.
        """
        if n_samples is None:
            n_samples = self.config.ewc_fisher_samples

        model.eval()

        # Initialize Fisher accumulators
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.fisher[name] = torch.zeros_like(param)
                self.anchors[name] = param.clone().detach()

        count = 0
        for batch in dataloader:
            if count >= n_samples:
                break

            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            task_type_id = batch["task_type_id"].to(device)

            output = model(src, tgt[:, :-1], task_type_id)
            logits = output["logits"]

            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                tgt[:, 1:].reshape(-1),
                ignore_index=0,
            )
            loss.backward()

            for name, param in model.named_parameters():
                if param.requires_grad and param.grad is not None:
                    self.fisher[name] += param.grad.data ** 2

            model.zero_grad()
            count += src.size(0)

        # Average
        for name in self.fisher:
            self.fisher[name] /= max(count, 1)

        self._computed = True
        logger.info(f"Fisher information computed from {count} samples")

    def penalty(self, model: AutoLearnBrain) -> torch.Tensor:
        """
        Compute EWC penalty term.

        Returns scalar tensor to add to the loss.
        """
        if not self._computed:
            return torch.tensor(0.0)

        loss = torch.tensor(0.0, device=next(model.parameters()).device)
        for name, param in model.named_parameters():
            if name in self.fisher:
                fisher = self.fisher[name].to(param.device)
                anchor = self.anchors[name].to(param.device)
                loss += (fisher * (param - anchor) ** 2).sum()

        return self.config.ewc_lambda * loss

    def update_anchors(self, model: AutoLearnBrain):
        """Update anchor points after a consolidation cycle."""
        for name, param in model.named_parameters():
            if name in self.anchors:
                self.anchors[name] = param.clone().detach()


class BootstrapTrainer:
    """
    Initial training on synthetic data.

    Trains the model from scratch on generated (task, plan) pairs
    so it can produce coherent structured output.
    """

    def __init__(self, config: BrainConfig):
        self.config = config

    def train(
        self,
        model: AutoLearnBrain,
        examples: List[TrainingExample],
        tokenizer: BPETokenizer,
        device: torch.device = None,
    ) -> Dict[str, float]:
        """
        Run bootstrap training.

        Args:
            model: The brain model to train
            examples: List of TrainingExample
            tokenizer: Tokenizer for pad_token_id
            device: Compute device

        Returns:
            Training metrics dict
        """
        if device is None:
            device = get_device(self.config)

        model = model.to(device)
        model.train()

        dataset = TrainingDataset(
            examples,
            max_seq_len=self.config.max_seq_len,
            pad_id=tokenizer.pad_token_id,
        )
        dataloader = DataLoader(
            dataset,
            batch_size=self.config.bootstrap_batch_size,
            shuffle=True,
            drop_last=False,
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.config.bootstrap_lr,
            weight_decay=self.config.bootstrap_weight_decay,
        )

        total_steps = len(dataloader) * self.config.bootstrap_epochs
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=self.config.bootstrap_lr,
            total_steps=max(total_steps, 1),
            pct_start=self.config.bootstrap_warmup_pct,
        )

        logger.info(
            f"Bootstrap training: {len(examples)} examples, "
            f"{self.config.bootstrap_epochs} epochs, "
            f"{total_steps} total steps"
        )

        metrics = {
            "total_loss": 0.0,
            "total_steps": 0,
            "epoch_losses": [],
        }

        for epoch in range(self.config.bootstrap_epochs):
            epoch_loss = 0.0
            epoch_steps = 0

            for batch in dataloader:
                src = batch["src"].to(device)
                tgt = batch["tgt"].to(device)
                task_type_id = batch["task_type_id"].to(device)

                # Teacher forcing: input is tgt[:-1], target is tgt[1:]
                output = model(src, tgt[:, :-1], task_type_id)
                logits = output["logits"]
                task_type_logits = output["task_type_logits"]

                # Main loss: next-token prediction
                main_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt[:, 1:].reshape(-1),
                    ignore_index=tokenizer.pad_token_id,
                )

                # Auxiliary loss: task type classification
                task_type_loss = F.cross_entropy(
                    task_type_logits, task_type_id
                )

                loss = main_loss + 0.1 * task_type_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), self.config.bootstrap_grad_clip
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                epoch_steps += 1

            avg_loss = epoch_loss / max(epoch_steps, 1)
            metrics["epoch_losses"].append(avg_loss)
            metrics["total_loss"] += epoch_loss
            metrics["total_steps"] += epoch_steps

            logger.info(
                f"Epoch {epoch + 1}/{self.config.bootstrap_epochs}: "
                f"avg_loss={avg_loss:.4f}"
            )

        # Save checkpoint
        save_checkpoint(
            model,
            optimizer,
            self.config,
            epoch=self.config.bootstrap_epochs,
            step=metrics["total_steps"],
            metadata={"training_type": "bootstrap", "metrics": metrics},
        )

        model.eval()
        return metrics


class IncrementalTrainer:
    """
    Online learning from each task execution.

    After every task, performs a few gradient steps on the replay buffer.
    Uses reward-weighted loss and EWC regularization.
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.replay_buffer: Deque[TrainingExample] = deque(
            maxlen=config.replay_buffer_size
        )
        self.ewc = EWCRegularizer(config)
        self.task_count = 0
        self._optimizer = None

    def get_optimizer(self, model: AutoLearnBrain) -> torch.optim.Optimizer:
        """Get or create the incremental optimizer."""
        if self._optimizer is None:
            self._optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=self.config.incremental_lr,
                weight_decay=0.01,
            )
        return self._optimizer

    def add_experience(self, example: TrainingExample):
        """Add a training example to the replay buffer."""
        self.replay_buffer.append(example)

    def learn_from_task(
        self,
        model: AutoLearnBrain,
        src_tokens: List[int],
        tgt_tokens: List[int],
        task_type_id: int,
        reward: float,
        device: torch.device = None,
    ) -> float:
        """
        Perform incremental learning from a single task execution.

        Args:
            model: The brain model
            src_tokens: Source token IDs
            tgt_tokens: Target token IDs
            task_type_id: Task type ID
            reward: Reward signal (+1 success, -0.5 failure)
            device: Compute device

        Returns:
            Average loss for this update
        """
        if device is None:
            device = get_device(self.config)

        # Add to replay buffer
        example = TrainingExample(
            src_tokens=src_tokens,
            tgt_tokens=tgt_tokens,
            task_type_id=task_type_id,
            reward=reward,
        )
        self.add_experience(example)

        # Need at least a few examples before training
        if len(self.replay_buffer) < 2:
            return 0.0

        model.train()
        optimizer = self.get_optimizer(model)

        # Sample mini-batch from replay buffer
        batch_size = min(
            self.config.replay_batch_size, len(self.replay_buffer)
        )
        batch_examples = random.sample(list(self.replay_buffer), batch_size)

        total_loss = 0.0

        for _ in range(self.config.incremental_steps_per_task):
            step_loss = torch.tensor(0.0, device=device)

            for ex in batch_examples:
                # Prepare tensors
                src = torch.tensor(
                    ex.src_tokens[: self.config.max_seq_len],
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                tgt = torch.tensor(
                    ex.tgt_tokens[: self.config.max_seq_len],
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
                tt = torch.tensor(
                    ex.task_type_id, dtype=torch.long, device=device
                ).unsqueeze(0)

                output = model(src, tgt[:, :-1], tt)
                logits = output["logits"]

                ce_loss = F.cross_entropy(
                    logits.squeeze(0),
                    tgt[:, 1:].squeeze(0),
                    ignore_index=0,
                )

                # Reward weighting:
                # Positive reward -> normal gradient (learn to repeat success)
                # Negative reward -> reversed gradient (learn to avoid failure)
                weighted_loss = ce_loss * ex.reward
                step_loss = step_loss + weighted_loss

            step_loss = step_loss / len(batch_examples)

            # Add EWC penalty
            ewc_penalty = self.ewc.penalty(model)
            step_loss = step_loss + ewc_penalty

            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), self.config.incremental_grad_clip
            )
            optimizer.step()
            optimizer.zero_grad()

            total_loss += step_loss.item()

        model.eval()

        self.task_count += 1

        # Periodically recompute EWC Fisher matrix
        if (
            self.task_count % self.config.ewc_recompute_interval == 0
            and len(self.replay_buffer) >= 20
        ):
            self._recompute_ewc(model, device)

        # Periodically save checkpoint
        if self.task_count % 50 == 0:
            save_checkpoint(
                model,
                optimizer,
                self.config,
                step=self.task_count,
                metadata={
                    "training_type": "incremental",
                    "task_count": self.task_count,
                    "replay_buffer_size": len(self.replay_buffer),
                },
            )

        avg_loss = total_loss / max(self.config.incremental_steps_per_task, 1)
        return avg_loss

    def initialize_ewc(
        self,
        model: AutoLearnBrain,
        examples: List[TrainingExample],
        tokenizer: BPETokenizer,
        device: torch.device = None,
    ):
        """
        Initialize EWC from bootstrap training data.

        Call this right after bootstrap training completes.
        """
        if device is None:
            device = get_device(self.config)

        dataset = TrainingDataset(
            examples,
            max_seq_len=self.config.max_seq_len,
            pad_id=tokenizer.pad_token_id,
        )
        dataloader = DataLoader(
            dataset, batch_size=self.config.bootstrap_batch_size, shuffle=True
        )

        self.ewc.compute_fisher(model, dataloader, device)
        logger.info("EWC initialized from bootstrap data")

    def _recompute_ewc(
        self, model: AutoLearnBrain, device: torch.device
    ):
        """Recompute EWC using recent replay buffer data."""
        if len(self.replay_buffer) < 20:
            return

        examples = list(self.replay_buffer)[-200:]
        dataset = TrainingDataset(
            examples, max_seq_len=self.config.max_seq_len, pad_id=0
        )
        dataloader = DataLoader(
            dataset, batch_size=self.config.replay_batch_size, shuffle=True
        )

        self.ewc.compute_fisher(model, dataloader, device)
        self.ewc.update_anchors(model)
        logger.info(
            f"EWC recomputed at task {self.task_count} "
            f"({len(examples)} samples)"
        )

    @property
    def buffer_size(self) -> int:
        return len(self.replay_buffer)
