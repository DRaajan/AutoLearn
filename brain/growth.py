"""
Model Growth System for the AutoLearn Brain.

Monitors performance and grows the model when plateau is detected:
1. Add layers (identity-initialized via zero FFN)
2. Widen d_model (preserve existing weights)
3. Add expert modules (domain-specific)
"""

import copy
import logging
from collections import deque
from typing import Deque, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from .config import BrainConfig
from .model import AutoLearnBrain
from .attention import EncoderBlock, DecoderBlock, FeedForward
from .utils import save_checkpoint

logger = logging.getLogger(__name__)


class GrowthMonitor:
    """
    Monitors model performance and determines when growth is needed.

    Tracks loss values and success rates over a sliding window.
    Triggers growth when both metrics plateau.
    """

    def __init__(self, config: BrainConfig):
        self.config = config
        self.recent_losses: Deque[float] = deque(
            maxlen=config.growth_window_size
        )
        self.recent_rewards: Deque[float] = deque(
            maxlen=config.growth_window_size
        )
        self.growth_count: int = 0
        self.total_tasks: int = 0

    def record(self, loss: float, reward: float):
        """Record a training step's loss and reward."""
        self.recent_losses.append(loss)
        self.recent_rewards.append(reward)
        self.total_tasks += 1

    def should_grow(self) -> bool:
        """
        Determine if the model should grow.

        Conditions:
        1. Enough data in the window (full window)
        2. Loss is stagnant (< 5% improvement between first/second half)
        3. Success rate is stagnant (< 2% improvement)
        4. Growth hasn't happened too recently
        """
        window = self.config.growth_window_size

        if len(self.recent_losses) < window:
            return False

        # Minimum tasks between growth events
        min_tasks_between_growth = window * 2
        if self.total_tasks < (self.growth_count + 1) * min_tasks_between_growth:
            return False

        losses = list(self.recent_losses)
        rewards = list(self.recent_rewards)

        half = window // 2

        # Check loss plateau
        early_loss = np.mean(losses[:half])
        late_loss = np.mean(losses[half:])
        loss_improvement = (early_loss - late_loss) / (abs(early_loss) + 1e-8)
        loss_stagnant = loss_improvement < self.config.growth_loss_threshold

        # Check success rate plateau
        early_success = np.mean([1 if r > 0 else 0 for r in rewards[:half]])
        late_success = np.mean([1 if r > 0 else 0 for r in rewards[half:]])
        success_improvement = late_success - early_success
        success_stagnant = success_improvement < self.config.growth_success_threshold

        if loss_stagnant and success_stagnant:
            logger.info(
                f"Growth triggered: loss_improvement={loss_improvement:.3f}, "
                f"success_improvement={success_improvement:.3f}, "
                f"total_tasks={self.total_tasks}"
            )
            return True

        return False

    def record_growth(self):
        """Record that a growth event occurred."""
        self.growth_count += 1
        # Clear windows to start fresh measurement
        self.recent_losses.clear()
        self.recent_rewards.clear()


class ExpertModule(nn.Module):
    """
    Domain-specific expert module.

    A small MLP that is only activated for specific task types.
    Initialized to near-zero so adding it doesn't change model behavior.
    """

    def __init__(
        self, d_model: int, d_expert: int = 128, task_type_id: int = None
    ):
        super().__init__()
        self.task_type_id = task_type_id
        self.gate = nn.Linear(d_model, 1)
        self.expert = nn.Sequential(
            nn.Linear(d_model, d_expert),
            nn.GELU(),
            nn.Linear(d_expert, d_model),
        )
        # Initialize to near-zero so it acts as identity initially
        nn.init.zeros_(self.expert[-1].weight)
        nn.init.zeros_(self.expert[-1].bias)

    def forward(
        self, x: torch.Tensor, task_type_id: int = None
    ) -> torch.Tensor:
        """
        Apply expert if task type matches or no restriction set.

        Args:
            x: (batch, seq_len, d_model)
            task_type_id: current task type
        """
        if (
            self.task_type_id is not None
            and task_type_id is not None
            and task_type_id != self.task_type_id
        ):
            return x

        gate_value = torch.sigmoid(self.gate(x))
        expert_out = self.expert(x)
        return x + gate_value * expert_out


def grow_add_layers(
    brain: AutoLearnBrain,
    n_encoder: int = 1,
    n_decoder: int = 1,
) -> AutoLearnBrain:
    """
    Add new layers to the model.

    New layers are initialized so their FFN produces zero output,
    making the new layer act as identity (via residual connection).
    This preserves existing model behavior.

    Args:
        brain: The model to grow
        n_encoder: Number of encoder layers to add
        n_decoder: Number of decoder layers to add

    Returns:
        The modified model (same object)
    """
    config = brain.config
    device = next(brain.parameters()).device

    for _ in range(n_encoder):
        new_layer = EncoderBlock(
            config.d_model, config.n_heads, config.d_ff, config.dropout
        )
        # Zero-init FFN output layer for identity behavior
        _zero_init_ffn(new_layer)
        new_layer = new_layer.to(device)
        brain.encoder_layers.append(new_layer)
        config.n_encoder_layers += 1

    for _ in range(n_decoder):
        new_layer = DecoderBlock(
            config.d_model, config.n_heads, config.d_ff, config.dropout
        )
        _zero_init_ffn(new_layer)
        new_layer = new_layer.to(device)
        brain.decoder_layers.append(new_layer)
        config.n_decoder_layers += 1

    new_params = sum(p.numel() for p in brain.parameters())
    logger.info(
        f"Layers added: {config.n_encoder_layers}E/{config.n_decoder_layers}D, "
        f"total params: {new_params:,}"
    )

    return brain


def grow_widen(
    brain: AutoLearnBrain,
    new_d_model: int,
) -> AutoLearnBrain:
    """
    Widen the model by increasing d_model.

    Preserves existing weights by copying them into the top-left
    corner of the new, larger weight matrices.

    Args:
        brain: The model to grow
        new_d_model: New d_model value (must be > current)

    Returns:
        The modified model (same object, with rebuilt layers)
    """
    old_d = brain.config.d_model
    if new_d_model <= old_d:
        raise ValueError(f"new_d_model ({new_d_model}) must be > current ({old_d})")

    delta = new_d_model - old_d
    device = next(brain.parameters()).device

    logger.info(f"Widening model: d_model {old_d} -> {new_d_model}")

    # Update config
    brain.config.d_model = new_d_model
    brain.config.d_ff = new_d_model * 4
    brain.config.n_heads = max(
        1, new_d_model // (old_d // brain.config.n_heads)
    )

    # Helper to expand a linear layer
    def expand_linear(layer: nn.Linear, new_in: int, new_out: int) -> nn.Linear:
        old_weight = layer.weight.data
        old_in = old_weight.shape[1]
        old_out = old_weight.shape[0]

        new_layer = nn.Linear(new_in, new_out, bias=layer.bias is not None)

        # Copy old weights
        with torch.no_grad():
            nn.init.xavier_normal_(new_layer.weight)
            new_layer.weight.data *= 0.01  # Scale down new parts
            new_layer.weight.data[:old_out, :old_in] = old_weight

            if layer.bias is not None and new_layer.bias is not None:
                new_layer.bias.data[:old_out] = layer.bias.data

        return new_layer.to(device)

    # Expand embeddings
    old_token_emb = brain.token_emb.weight.data
    brain.token_emb = nn.Embedding(brain.config.vocab_size, new_d_model).to(device)
    with torch.no_grad():
        brain.token_emb.weight.data[:, :old_d] = old_token_emb

    old_pos_emb = brain.pos_emb.weight.data
    brain.pos_emb = nn.Embedding(brain.config.max_seq_len, new_d_model).to(device)
    with torch.no_grad():
        brain.pos_emb.weight.data[:, :old_d] = old_pos_emb

    old_tt_emb = brain.task_type_emb.weight.data
    brain.task_type_emb = nn.Embedding(brain.config.n_task_types, new_d_model).to(device)
    with torch.no_grad():
        brain.task_type_emb.weight.data[:, :old_d] = old_tt_emb

    # Expand all attention and FFN layers
    new_d_ff = new_d_model * 4

    for layer in brain.encoder_layers:
        _expand_encoder_block(layer, old_d, new_d_model, new_d_ff, device, expand_linear)

    for layer in brain.decoder_layers:
        _expand_decoder_block(layer, old_d, new_d_model, new_d_ff, device, expand_linear)

    # Expand norms
    brain.encoder_norm = _expand_layer_norm(brain.encoder_norm, old_d, new_d_model, device)
    brain.decoder_norm = _expand_layer_norm(brain.decoder_norm, old_d, new_d_model, device)

    # Rebuild output projection (weight-tied with token embedding)
    brain.output_proj = nn.Linear(new_d_model, brain.config.vocab_size, bias=False).to(device)
    brain.output_proj.weight = brain.token_emb.weight

    # Expand memory interface
    brain.memory_query_proj = expand_linear(
        brain.memory_query_proj, new_d_model, new_d_model
    )
    brain.memory_value_proj = expand_linear(
        brain.memory_value_proj, new_d_model, new_d_model
    )

    # Rebuild task classifier
    brain.task_classifier = brain.task_classifier.__class__(
        new_d_model, brain.config.n_task_types
    ).to(device)

    new_params = sum(p.numel() for p in brain.parameters())
    logger.info(
        f"Model widened: d_model={new_d_model}, d_ff={new_d_ff}, "
        f"n_heads={brain.config.n_heads}, params={new_params:,}"
    )

    return brain


def add_expert(
    brain: AutoLearnBrain,
    task_type_id: int,
    d_expert: int = 128,
) -> ExpertModule:
    """
    Add a domain-specific expert module to the model.

    The expert is attached to the last encoder layer's output.
    """
    device = next(brain.parameters()).device

    expert = ExpertModule(
        brain.config.d_model, d_expert, task_type_id
    ).to(device)

    # Store experts as a module list attribute
    if not hasattr(brain, "experts"):
        brain.experts = nn.ModuleList()
    brain.experts.append(expert)

    logger.info(
        f"Expert added for task_type={task_type_id}, "
        f"d_expert={d_expert}"
    )

    return expert


def apply_growth(
    brain: AutoLearnBrain,
    growth_monitor: GrowthMonitor,
    config: BrainConfig,
) -> bool:
    """
    Apply appropriate growth based on current stage.

    Returns True if growth was applied.
    """
    if not growth_monitor.should_grow():
        return False

    stage = growth_monitor.growth_count

    if stage == 0:
        # Stage 1: Add 2+2 layers
        logger.info("Growth Stage 1: Adding 2 encoder + 2 decoder layers")
        grow_add_layers(brain, n_encoder=2, n_decoder=2)
    elif stage == 1:
        # Stage 2: Widen d_model
        new_d = int(brain.config.d_model * 1.5)
        new_d = (new_d // brain.config.n_heads) * brain.config.n_heads  # Ensure divisible
        logger.info(f"Growth Stage 2: Widening d_model to {new_d}")
        grow_widen(brain, new_d)
    elif stage == 2:
        # Stage 3: Add 2+2 more layers
        logger.info("Growth Stage 3: Adding 2 more encoder + 2 decoder layers")
        grow_add_layers(brain, n_encoder=2, n_decoder=2)
    else:
        # Stage 4+: Add domain-specific experts
        # Identify weakest task type
        task_type_id = stage - 3  # Cycle through task types
        task_type_id = task_type_id % config.n_task_types
        logger.info(f"Growth Stage {stage + 1}: Adding expert for task_type={task_type_id}")
        add_expert(brain, task_type_id)

    growth_monitor.record_growth()

    # Save checkpoint after growth
    save_checkpoint(
        brain,
        None,
        config,
        metadata={
            "growth_stage": stage + 1,
            "growth_type": _get_growth_type(stage),
        },
    )

    return True


def _get_growth_type(stage: int) -> str:
    if stage == 0:
        return "add_layers"
    elif stage == 1:
        return "widen"
    elif stage == 2:
        return "add_layers"
    else:
        return "add_expert"


def _zero_init_ffn(block):
    """Zero-initialize the FFN output weights in a block."""
    if hasattr(block, "ffn"):
        ffn = block.ffn
        if hasattr(ffn, "net"):
            # FeedForward module
            last_linear = ffn.net[-2]  # Linear before last dropout
            if isinstance(last_linear, nn.Linear):
                nn.init.zeros_(last_linear.weight)
                if last_linear.bias is not None:
                    nn.init.zeros_(last_linear.bias)


def _expand_attention(attn, old_d, new_d, device, expand_fn):
    """Expand all projections in a MultiHeadAttention module."""
    attn.d_model = new_d
    attn.d_head = new_d // attn.n_heads if new_d % attn.n_heads == 0 else attn.d_head
    attn.scale = attn.d_head ** -0.5

    attn.W_q = expand_fn(attn.W_q, new_d, new_d)
    attn.W_k = expand_fn(attn.W_k, new_d, new_d)
    attn.W_v = expand_fn(attn.W_v, new_d, new_d)
    attn.W_o = expand_fn(attn.W_o, new_d, new_d)


def _expand_encoder_block(block, old_d, new_d, new_d_ff, device, expand_fn):
    """Expand an encoder block to new dimensions."""
    block.norm1 = _expand_layer_norm(block.norm1, old_d, new_d, device)
    _expand_attention(block.self_attn, old_d, new_d, device, expand_fn)
    block.norm2 = _expand_layer_norm(block.norm2, old_d, new_d, device)

    # Expand FFN
    block.ffn = FeedForward(new_d, new_d_ff, block.ffn.net[2].p if hasattr(block.ffn.net[2], 'p') else 0.1).to(device)


def _expand_decoder_block(block, old_d, new_d, new_d_ff, device, expand_fn):
    """Expand a decoder block to new dimensions."""
    block.norm1 = _expand_layer_norm(block.norm1, old_d, new_d, device)
    _expand_attention(block.self_attn, old_d, new_d, device, expand_fn)
    block.norm2 = _expand_layer_norm(block.norm2, old_d, new_d, device)
    _expand_attention(block.cross_attn, old_d, new_d, device, expand_fn)
    block.norm3 = _expand_layer_norm(block.norm3, old_d, new_d, device)

    block.ffn = FeedForward(new_d, new_d_ff, block.ffn.net[2].p if hasattr(block.ffn.net[2], 'p') else 0.1).to(device)


def _expand_layer_norm(norm, old_d, new_d, device):
    """Expand a LayerNorm to new dimensions."""
    new_norm = nn.LayerNorm(new_d).to(device)
    with torch.no_grad():
        new_norm.weight.data[:old_d] = norm.weight.data
        new_norm.bias.data[:old_d] = norm.bias.data
    return new_norm
