"""Causal self-attention and shared ID-based full-catalog scoring."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class _IDRecommender(nn.Module):
    def __init__(self, num_items: int, d_model: int, max_seq_len: int, dropout: float):
        super().__init__()
        self.item_emb = nn.Embedding(num_items + 1, d_model, padding_idx=0)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        nn.init.normal_(self.item_emb.weight[1:], std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self,
        history_items: Tensor,
        history_mask: Tensor,
        target_item_idx: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        positions = torch.arange(history_items.size(1), device=history_items.device)
        valid = history_mask.bool()
        hidden = self.item_emb(history_items) + self.pos_emb(positions)
        hidden = self.dropout(hidden * valid.unsqueeze(-1))
        for block in self.blocks:
            hidden = block(hidden, valid)
        logits = F.linear(self.norm(hidden[:, -1]), self.item_emb.weight[1:])
        loss = (
            F.cross_entropy(logits, target_item_idx)
            if target_item_idx is not None
            else None
        )
        return {"loss": loss, "logits": logits}

    @torch.no_grad()
    def recommend_topk(
        self, history_items: Tensor, history_mask: Tensor, k: int = 20
    ) -> Tensor:
        self.eval()
        logits = self(history_items, history_mask)["logits"]
        return logits.topk(min(k, logits.size(1)), dim=1).indices


class _CausalBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.layer = nn.TransformerEncoderLayer(
            d_model, num_heads, 4 * d_model, dropout, batch_first=True, norm_first=True
        )

    def forward(self, hidden: Tensor, valid: Tensor) -> Tensor:
        length = hidden.size(1)
        # A padded query may attend to itself to avoid an all-masked softmax.
        # Valid queries can only see valid keys at or before their position.
        blocked = torch.ones(
            length, length, device=hidden.device, dtype=torch.bool
        ).triu(1)
        blocked = blocked | ~valid[:, None, :]
        blocked.diagonal(dim1=1, dim2=2).fill_(False)
        mask = blocked.repeat_interleave(self.layer.self_attn.num_heads, dim=0)
        return self.layer(hidden, src_mask=mask)


class SASRec(_IDRecommender):
    def __init__(
        self,
        num_items: int,
        d_model: int = 96,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        max_seq_len: int = 50,
    ):
        super().__init__(num_items, d_model, max_seq_len, dropout)
        self.blocks.extend(
            _CausalBlock(d_model, num_heads, dropout) for _ in range(num_layers)
        )
