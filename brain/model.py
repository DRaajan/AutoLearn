"""
AutoLearn Brain - Custom Encoder-Decoder Transformer.

The core neural network that serves as the system's intelligence.
Processes task descriptions and generates structured action plans.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BrainConfig
from .attention import EncoderBlock, DecoderBlock

logger = logging.getLogger(__name__)


class TaskClassifier(nn.Module):
    """
    Lightweight task type classifier.
    Reuses encoder embeddings to classify the task type.
    """

    def __init__(self, d_model: int, n_task_types: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, n_task_types),
        )

    def forward(self, encoder_output: torch.Tensor) -> torch.Tensor:
        """
        Args:
            encoder_output: (batch, seq_len, d_model)
        Returns:
            logits: (batch, n_task_types)
        """
        # Mean pool over sequence length
        pooled = encoder_output.mean(dim=1)
        return self.head(pooled)


class AutoLearnBrain(nn.Module):
    """
    The AutoLearn neural brain - a custom encoder-decoder transformer.

    Architecture:
    - Token embeddings + learned positional embeddings + task-type embeddings
    - N encoder layers (self-attention + FFN)
    - N decoder layers (causal self-attention + cross-attention + FFN)
    - Output projection (weight-tied with token embedding)
    - Task classifier head
    - Memory interface projections

    The encoder processes task descriptions (with retrieved memory context).
    The decoder generates structured action plans autoregressively.
    """

    def __init__(self, config: BrainConfig):
        super().__init__()
        self.config = config

        # --- Embeddings ---
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.max_seq_len, config.d_model)
        self.task_type_emb = nn.Embedding(config.n_task_types, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)

        # --- Encoder ---
        self.encoder_layers = nn.ModuleList(
            [
                EncoderBlock(
                    config.d_model, config.n_heads, config.d_ff, config.dropout
                )
                for _ in range(config.n_encoder_layers)
            ]
        )
        self.encoder_norm = nn.LayerNorm(config.d_model)

        # --- Decoder ---
        self.decoder_layers = nn.ModuleList(
            [
                DecoderBlock(
                    config.d_model, config.n_heads, config.d_ff, config.dropout
                )
                for _ in range(config.n_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(config.d_model)

        # --- Output ---
        self.output_proj = nn.Linear(config.d_model, config.vocab_size, bias=False)
        # Weight tying: share token embedding weights with output projection
        self.output_proj.weight = self.token_emb.weight

        # --- Task Classifier ---
        self.task_classifier = TaskClassifier(config.d_model, config.n_task_types)

        # --- Memory Interface ---
        # Projects encoder output for memory storage/retrieval
        self.memory_query_proj = nn.Linear(config.d_model, config.d_model)
        self.memory_value_proj = nn.Linear(config.d_model, config.d_model)

        # Initialize weights
        self._init_weights()

        param_count = sum(p.numel() for p in self.parameters())
        logger.info(
            f"AutoLearnBrain initialized: {param_count:,} parameters, "
            f"{config.n_encoder_layers}E/{config.n_decoder_layers}D, "
            f"d_model={config.d_model}, n_heads={config.n_heads}"
        )

    def _init_weights(self):
        """Initialize weights using Xavier normal for linear layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def encode(
        self,
        src_tokens: torch.Tensor,
        task_type_id: torch.Tensor = None,
        memory_context: torch.Tensor = None,
        src_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Encode input sequence.

        Args:
            src_tokens: (batch, src_len) - token IDs
            task_type_id: (batch,) - task type IDs (optional)
            memory_context: (batch, mem_len, d_model) - soft memory tokens (optional)
            src_mask: attention mask (optional)

        Returns:
            encoder_output: (batch, total_len, d_model)
        """
        B, T = src_tokens.shape
        device = src_tokens.device

        # Token + positional embeddings
        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        x = self.token_emb(src_tokens) + self.pos_emb(positions)

        # Add task-type embedding to first token position
        if task_type_id is not None:
            x[:, 0, :] = x[:, 0, :] + self.task_type_emb(task_type_id)

        x = self.emb_dropout(x)

        # Prepend memory context if provided
        if memory_context is not None:
            x = torch.cat([memory_context, x], dim=1)

        # Pass through encoder layers
        for layer in self.encoder_layers:
            x = layer(x, mask=src_mask)

        return self.encoder_norm(x)

    def decode(
        self,
        tgt_tokens: torch.Tensor,
        encoder_out: torch.Tensor,
        causal_mask: torch.Tensor = None,
        cross_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Decode output sequence.

        Args:
            tgt_tokens: (batch, tgt_len) - target token IDs
            encoder_out: (batch, src_len, d_model) - encoder output
            causal_mask: (1, 1, tgt_len, tgt_len) - causal attention mask
            cross_mask: attention mask for cross-attention (optional)

        Returns:
            logits: (batch, tgt_len, vocab_size)
        """
        B, T = tgt_tokens.shape
        device = tgt_tokens.device

        positions = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
        x = self.token_emb(tgt_tokens) + self.pos_emb(positions)
        x = self.emb_dropout(x)

        # Auto-generate causal mask if not provided
        if causal_mask is None:
            causal_mask = self._make_causal_mask(T, device)

        # Pass through decoder layers
        for layer in self.decoder_layers:
            x = layer(x, encoder_out, self_mask=causal_mask, cross_mask=cross_mask)

        x = self.decoder_norm(x)
        logits = self.output_proj(x)
        return logits

    def forward(
        self,
        src_tokens: torch.Tensor,
        tgt_tokens: torch.Tensor,
        task_type_id: torch.Tensor = None,
        memory_context: torch.Tensor = None,
    ) -> dict:
        """
        Full forward pass: encode + decode.

        Args:
            src_tokens: (batch, src_len) - input token IDs
            tgt_tokens: (batch, tgt_len) - target token IDs (teacher forcing)
            task_type_id: (batch,) - task type IDs
            memory_context: (batch, mem_len, d_model) - soft memory

        Returns:
            dict with 'logits', 'task_type_logits', 'encoder_out'
        """
        encoder_out = self.encode(
            src_tokens, task_type_id, memory_context
        )

        causal_mask = self._make_causal_mask(tgt_tokens.shape[1], tgt_tokens.device)
        logits = self.decode(tgt_tokens, encoder_out, causal_mask)

        # Task type classification
        task_type_logits = self.task_classifier(encoder_out)

        return {
            "logits": logits,
            "task_type_logits": task_type_logits,
            "encoder_out": encoder_out,
        }

    def get_task_vector(self, encoder_out: torch.Tensor) -> torch.Tensor:
        """
        Extract a task vector from encoder output for memory storage.

        Args:
            encoder_out: (batch, seq_len, d_model)

        Returns:
            task_vector: (batch, d_model)
        """
        # Mean pool and project
        pooled = encoder_out.mean(dim=1)
        return self.memory_query_proj(pooled)

    @staticmethod
    def _make_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Create causal attention mask.
        Returns: (1, 1, seq_len, seq_len) - True where attention is allowed.
        """
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )
        return (~mask).unsqueeze(0).unsqueeze(0)

    def get_config_dict(self) -> dict:
        """Return config as serializable dict."""
        return {
            "vocab_size": self.config.vocab_size,
            "d_model": self.config.d_model,
            "n_heads": self.config.n_heads,
            "d_ff": self.config.d_ff,
            "n_encoder_layers": self.config.n_encoder_layers,
            "n_decoder_layers": self.config.n_decoder_layers,
            "max_seq_len": self.config.max_seq_len,
            "dropout": self.config.dropout,
            "n_task_types": self.config.n_task_types,
        }
