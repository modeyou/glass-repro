"""Lightweight HSTU with pointwise SiLU attention and multiplicative updates."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.baselines.sasrec import _IDRecommender


class HSTUBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_kv: int, dropout: float):
        super().__init__()
        inner = num_heads * d_kv
        self.num_heads = num_heads
        self.d_kv = d_kv
        self.norm = nn.LayerNorm(d_model)
        self.uvqk_proj = nn.Linear(d_model, 4 * inner)
        self.dropout = nn.Dropout(dropout)
        self.av_norm = nn.LayerNorm(inner)
        self.o_proj = nn.Linear(inner, d_model)

    def forward(self, hidden: Tensor, history_mask: Tensor) -> Tensor:
        def heads(x: Tensor) -> Tensor:
            return x.unflatten(-1, (self.num_heads, self.d_kv)).transpose(1, 2)

        u, v, q, k = F.silu(self.uvqk_proj(self.norm(hidden))).chunk(4, dim=-1)
        scores = heads(q) @ heads(k).transpose(-2, -1) / math.sqrt(self.d_kv)
        length = hidden.size(1)
        causal = torch.ones(
            length, length, dtype=torch.bool, device=hidden.device
        ).tril()
        valid = history_mask.bool()
        allowed = causal & valid[:, None, None, :]
        count = valid.sum(-1).clamp_min(1)[:, None, None, None]
        attn = F.silu(scores).masked_fill(~allowed, 0) / count
        av = (self.dropout(attn) @ heads(v)).transpose(1, 2).flatten(2)
        return hidden + self.o_proj(self.av_norm(av) * u)


class HSTU(_IDRecommender):
    def __init__(
        self,
        num_items: int,
        d_model: int = 96,
        num_heads: int = 8,
        d_kv: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 200,
    ):
        super().__init__(num_items, d_model, max_seq_len, dropout)
        self.blocks.extend(
            HSTUBlock(d_model, num_heads, d_kv, dropout) for _ in range(num_layers)
        )
