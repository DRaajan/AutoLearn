"""
Brain Utilities - Device management, checkpointing, and helpers.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn as nn

from .config import BrainConfig

logger = logging.getLogger(__name__)


def get_device(config: BrainConfig = None) -> torch.device:
    """Get the best available compute device."""
    prefer_mps = config.prefer_mps if config else True
    if prefer_mps and torch.backends.mps.is_available():
        logger.info("Using MPS (Apple Silicon) device")
        return torch.device("mps")
    if torch.cuda.is_available():
        logger.info("Using CUDA device")
        return torch.device("cuda")
    logger.info("Using CPU device")
    return torch.device("cpu")


def get_dtype(config: BrainConfig = None) -> torch.dtype:
    """Get the model dtype based on config."""
    if config and config.use_float16:
        return torch.float16
    return torch.float32


def safe_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move tensor to device with CPU fallback for unsupported ops."""
    try:
        return tensor.to(device)
    except RuntimeError:
        logger.warning(f"Failed to move tensor to {device}, falling back to CPU")
        return tensor.to("cpu")


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    config: BrainConfig,
    epoch: int = 0,
    step: int = 0,
    metadata: Optional[Dict[str, Any]] = None,
    path: Optional[Path] = None,
):
    """Save a model checkpoint."""
    if path is None:
        path = config.checkpoint_dir / f"checkpoint_e{epoch}_s{step}.pt"

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "d_ff": config.d_ff,
            "n_encoder_layers": config.n_encoder_layers,
            "n_decoder_layers": config.n_decoder_layers,
            "max_seq_len": config.max_seq_len,
            "dropout": config.dropout,
            "n_task_types": config.n_task_types,
        },
        "epoch": epoch,
        "step": step,
        "timestamp": time.time(),
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()

    if metadata is not None:
        checkpoint["metadata"] = metadata

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    logger.info(f"Checkpoint saved to {path}")

    # Also save as 'latest'
    latest_path = config.checkpoint_dir / "latest.pt"
    torch.save(checkpoint, latest_path)


def load_checkpoint(
    model: nn.Module,
    config: BrainConfig,
    optimizer: Optional[torch.optim.Optimizer] = None,
    path: Optional[Path] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a model checkpoint."""
    if path is None:
        path = config.checkpoint_dir / "latest.pt"

    if not path.exists():
        raise FileNotFoundError(f"No checkpoint at {path}")

    if device is None:
        device = get_device(config)

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    logger.info(
        f"Checkpoint loaded from {path} (epoch={checkpoint.get('epoch', 0)}, "
        f"step={checkpoint.get('step', 0)})"
    )
    return checkpoint


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model: nn.Module) -> float:
    """Estimate model size in MB."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 * 1024)
