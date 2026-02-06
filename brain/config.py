"""
Brain Configuration - All hyperparameters for the AutoLearn neural brain.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class BrainConfig:
    """Central configuration for the neural brain."""

    # Model architecture
    vocab_size: int = 8192
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 1024
    n_encoder_layers: int = 4
    n_decoder_layers: int = 4
    max_seq_len: int = 512
    dropout: float = 0.1
    n_task_types: int = 16

    # Tokenizer
    min_bpe_frequency: int = 2
    n_special_tokens: int = 32
    n_nl_tokens: int = 2016
    n_code_tokens: int = 3072
    n_shared_tokens: int = 2048
    n_reserved_tokens: int = 1024

    # Memory
    episodic_memory_capacity: int = 100000
    episodic_retrieval_k: int = 5
    semantic_memory_ema_lr: float = 0.1
    semantic_retrieval_k: int = 3

    # Training - Bootstrap
    bootstrap_lr: float = 3e-4
    bootstrap_epochs: int = 10
    bootstrap_batch_size: int = 16
    bootstrap_weight_decay: float = 0.01
    bootstrap_warmup_pct: float = 0.1
    bootstrap_grad_clip: float = 1.0

    # Training - Incremental
    incremental_lr: float = 1e-5
    incremental_grad_clip: float = 0.5
    incremental_steps_per_task: int = 2
    replay_buffer_size: int = 1000
    replay_batch_size: int = 4

    # Training - EWC
    ewc_lambda: float = 100.0
    ewc_fisher_samples: int = 200
    ewc_recompute_interval: int = 100

    # Inference
    inference_temperature: float = 0.8
    inference_top_p: float = 0.9
    inference_max_len: int = 256

    # Growth
    growth_window_size: int = 50
    growth_loss_threshold: float = 0.05
    growth_success_threshold: float = 0.02
    growth_adaptation_steps: int = 50
    growth_adaptation_lr: float = 5e-5

    # Paths
    checkpoint_dir: Path = field(
        default_factory=lambda: Path.home() / "ai_workspace" / "checkpoints"
    )
    memory_dir: Path = field(
        default_factory=lambda: Path.home() / "ai_workspace" / "memory"
    )
    tokenizer_path: Path = field(
        default_factory=lambda: Path.home() / "ai_workspace" / "tokenizer.json"
    )
    seed_corpus_path: Optional[Path] = None

    # Device
    prefer_mps: bool = True
    use_float16: bool = False  # MPS float16 can be unstable; default to float32

    def __post_init__(self):
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.memory_dir.mkdir(parents=True, exist_ok=True)


# Special token definitions
SPECIAL_TOKENS = {
    "[PAD]": 0,
    "[UNK]": 1,
    "[BOS]": 2,
    "[EOS]": 3,
    "[TASK]": 4,
    "[/TASK]": 5,
    "[CONTEXT]": 6,
    "[PLAN]": 7,
    "[/PLAN]": 8,
    "[INTENT]": 9,
    "[/INTENT]": 10,
    "[LANG]": 11,
    "[/LANG]": 12,
    "[STEPS]": 13,
    "[/STEPS]": 14,
    "[STEP]": 15,
    "[/STEP]": 16,
    "[CODE]": 17,
    "[/CODE]": 18,
    "[MEMORY]": 19,
    "[/MEMORY]": 20,
    "[SEP]": 21,
    "[T:FILE_OP]": 22,
    "[T:SYS_CMD]": 23,
    "[T:PROGRAM]": 24,
    "[T:DATA]": 25,
    "[T:HARDWARE]": 26,
    "[T:SELF_MOD]": 27,
    "[T:LEARN]": 28,
    "[T:COMM]": 29,
    "[T:SEARCH]": 30,
    "[T:INSTALL]": 31,
}

# Reverse mapping
SPECIAL_TOKENS_REVERSE = {v: k for k, v in SPECIAL_TOKENS.items()}

# Task type to special token mapping
TASK_TYPE_TOKENS = {
    "file_operation": "[T:FILE_OP]",
    "system_command": "[T:SYS_CMD]",
    "programming": "[T:PROGRAM]",
    "data_analysis": "[T:DATA]",
    "hardware_interaction": "[T:HARDWARE]",
    "self_modification": "[T:SELF_MOD]",
    "learning": "[T:LEARN]",
    "communication": "[T:COMM]",
    "search": "[T:SEARCH]",
    "install": "[T:INSTALL]",
}
