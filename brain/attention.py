"""
Custom Multi-Head Attention and Transformer blocks.

Built from scratch with separate K, Q, V projections,
scaled dot-product attention, pre-norm architecture.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention with explicit Key, Query, Value projections.

    Implements scaled dot-product attention:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_head)) * V
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        # Separate linear projections for Q, K, V
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        # Output projection
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> tuple:
        """
        Args:
            query: (batch, seq_q, d_model)
            key:   (batch, seq_k, d_model)
            value: (batch, seq_k, d_model)
            mask:  (1, 1, seq_q, seq_k) or broadcastable - True means attend, False means mask

        Returns:
            output: (batch, seq_q, d_model)
            attn_weights: (batch, n_heads, seq_q, seq_k)
        """
        B, T_q, _ = query.shape
        T_k = key.shape[1]

        # Project and reshape: (B, T, d_model) -> (B, n_heads, T, d_head)
        Q = self.W_q(query).view(B, T_q, self.n_heads, self.d_head).transpose(1, 2)
        K = self.W_k(key).view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)
        V = self.W_v(value).view(B, T_k, self.n_heads, self.d_head).transpose(1, 2)

        # Scaled dot-product attention
        # (B, n_heads, T_q, d_head) @ (B, n_heads, d_head, T_k) -> (B, n_heads, T_q, T_k)
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale

        if mask is not None:
            attn_scores = attn_scores.masked_fill(~mask, float("-inf"))

        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # (B, n_heads, T_q, T_k) @ (B, n_heads, T_k, d_head) -> (B, n_heads, T_q, d_head)
        context = torch.matmul(attn_weights, V)

        # Reshape back: (B, n_heads, T_q, d_head) -> (B, T_q, d_model)
        context = context.transpose(1, 2).contiguous().view(B, T_q, self.d_model)

        output = self.resid_dropout(self.W_o(context))
        return output, attn_weights


class FeedForward(nn.Module):
    """Position-wise Feed-Forward Network with GELU activation."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderBlock(nn.Module):
    """
    Transformer Encoder Block with Pre-Norm architecture.

    Pre-norm: LayerNorm is applied before attention/FFN (not after).
    This is more stable for training small models.
    """

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor = None
    ) -> torch.Tensor:
        # Pre-norm self-attention with residual
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, mask)
        x = x + attn_out

        # Pre-norm FFN with residual
        x = x + self.ffn(self.norm2(x))
        return x


class DecoderBlock(nn.Module):
    """
    Transformer Decoder Block with Pre-Norm architecture.

    Contains:
    1. Causal self-attention (attends only to past tokens)
    2. Cross-attention to encoder output
    3. Feed-forward network
    """

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1
    ):
        super().__init__()
        # Causal self-attention
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)

        # Cross-attention to encoder
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)

        # Feed-forward
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model, d_ff, dropout)

    def forward(
        self,
        x: torch.Tensor,
        encoder_out: torch.Tensor,
        self_mask: torch.Tensor = None,
        cross_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        # 1. Causal self-attention
        h = self.norm1(x)
        attn_out, _ = self.self_attn(h, h, h, self_mask)
        x = x + attn_out

        # 2. Cross-attention to encoder output
        h = self.norm2(x)
        cross_out, _ = self.cross_attn(h, encoder_out, encoder_out, cross_mask)
        x = x + cross_out

        # 3. Feed-forward
        x = x + self.ffn(self.norm3(x))
        return x
