"""
OneBit Transformer Encoder
===========================
Transformer encoder with 1.58-bit BitLinear layers in FFN and
standard MultiheadAttention (attention weights stay full-precision,
but Q/K/V projections benefit from quantization internally).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import config
from onebit_layers import BitLinear


class BitFeedForward(nn.Module):
    """Feed-forward block using 1.58-bit BitLinear layers."""
    def __init__(self, embed_size, ff_hidden_mult=config.FF_HIDDEN_MULT,
                 dropout=config.DROPOUT):
        super().__init__()
        hidden = ff_hidden_mult * embed_size
        self.layer1 = BitLinear(embed_size, hidden)
        self.layer2 = BitLinear(hidden, embed_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.gelu(self.layer1(x))
        x = self.dropout(x)
        return self.layer2(x)


class BitSelfAttentionLayer(nn.Module):
    """
    Self-attention layer with BitLinear Q/K/V projections.
    Uses manual Q/K/V projection through BitLinear, then standard
    scaled dot-product attention.
    """
    def __init__(self, embed_size, num_heads, dropout=config.DROPOUT):
        super().__init__()
        self.embed_size = embed_size
        self.num_heads = num_heads
        self.head_dim = embed_size // num_heads
        assert embed_size % num_heads == 0, "embed_size must be divisible by num_heads"

        # BitLinear Q/K/V projections (ternary weights)
        self.q_proj = BitLinear(embed_size, embed_size)
        self.k_proj = BitLinear(embed_size, embed_size)
        self.v_proj = BitLinear(embed_size, embed_size)
        self.out_proj = BitLinear(embed_size, embed_size)

        self.attn_dropout = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(embed_size)

        self.ff = BitFeedForward(embed_size, dropout=dropout)
        self.ff_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(embed_size)

        self.scale = self.head_dim ** -0.5

    def forward(self, x, attn_mask=None):
        """
        x: (batch, seq_len, embed_size)
        attn_mask: (batch, seq_len) bool mask, True = PAD (ignore)
        """
        B, T, E = x.shape

        # Project Q, K, V through BitLinear
        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        # Apply padding mask if provided
        if attn_mask is not None:
            # attn_mask: (B, T) -> (B, 1, 1, T) for broadcasting
            mask = attn_mask.unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(mask, float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        attn_out = torch.matmul(attn_weights, v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, E)
        attn_out = self.out_proj(attn_out)

        # Residual + norm
        x = self.attn_norm(x + attn_out)

        # Feed-forward with residual + norm
        ff_out = self.ff(x)
        x = self.ff_norm(x + self.ff_dropout(ff_out))

        return x, attn_weights


class SinusoidalPositionEncoding(nn.Module):
    """Sinusoidal positional encoding (identical to original)."""
    def __init__(self, embed_size, max_seq_length=config.MAX_SEQ_LENGTH):
        super().__init__()
        position = torch.arange(max_seq_length).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, embed_size, 2) * (-math.log(10000.0) / embed_size))
        pe = torch.zeros(max_seq_length, embed_size)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("positional_embedding", pe)

    def forward(self, x):
        seq_len = x.size(1)
        return x + self.positional_embedding[:seq_len, :]


class TransformerEncoder(nn.Module):
    """1.58-bit Transformer encoder with BitLinear attention and FFN."""
    def __init__(self, embed_size=config.EMBEDDING_DIM,
                 num_layers=config.NUM_LAYERS, num_heads=config.NUM_HEADS,
                 max_seq_length=config.MAX_SEQ_LENGTH):
        super().__init__()
        self.positional_encoding = SinusoidalPositionEncoding(
            embed_size, max_seq_length)
        self.transformer_blocks = nn.ModuleList(
            [BitSelfAttentionLayer(embed_size, num_heads)
             for _ in range(num_layers)])
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x, attn_mask=None):
        x = self.positional_encoding(x)
        x = self.dropout(x)
        for block in self.transformer_blocks:
            x, _ = block(x, attn_mask=attn_mask)
        return x
