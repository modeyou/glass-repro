"""Pre-norm T5 blocks with separate history and retrieval attention."""

import math

import torch
from torch import Tensor, nn


class T5LayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        values = x.float()
        scale = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.eps)
        return (values * scale * self.weight.float()).to(x.dtype)


class T5RelativePositionBias(nn.Module):
    def __init__(
        self,
        num_heads: int,
        bidirectional: bool = True,
        max_distance: int = 128,
        num_buckets: int = 32,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.max_distance = max_distance
        self.num_buckets = num_buckets
        self.embedding = nn.Embedding(num_buckets, num_heads)

    def forward(self, query_length: int, key_length: int, device) -> Tensor:
        query = torch.arange(query_length, device=device)[:, None]
        relative = torch.arange(key_length, device=device)[None, :] - query
        buckets = self.num_buckets
        if self.bidirectional:
            buckets //= 2
            offset = (relative > 0).long() * buckets
            distance = relative.abs()
        else:
            offset = 0
            distance = (-relative).clamp_min(0)

        exact = buckets // 2
        log_distance = torch.log(distance.clamp_min(exact).float() / exact)
        large = (
            exact
            + (
                log_distance / math.log(self.max_distance / exact) * (buckets - exact)
            ).long()
        )
        indices = offset + torch.where(
            distance < exact, distance, large.clamp_max(buckets - 1)
        )
        return self.embedding(indices).permute(2, 0, 1).unsqueeze(0)


class T5Attention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_kv: int,
        dropout_rate: float = 0.1,
        has_relative_bias: bool = False,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.d_kv = d_kv
        self.inner_dim = num_heads * d_kv
        self.q = nn.Linear(d_model, self.inner_dim, bias=False)
        self.k = nn.Linear(d_model, self.inner_dim, bias=False)
        self.v = nn.Linear(d_model, self.inner_dim, bias=False)
        self.o = nn.Linear(self.inner_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout_rate)
        self.relative_bias = (
            T5RelativePositionBias(num_heads, bidirectional)
            if has_relative_bias
            else None
        )

    def _split_heads(self, x: Tensor) -> Tensor:
        return x.unflatten(-1, (self.num_heads, self.d_kv)).transpose(1, 2)

    def forward(
        self,
        hidden_states: Tensor,
        kv_states: Tensor | None = None,
        key_mask: Tensor | None = None,
        position_bias: Tensor | None = None,
        causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        source = hidden_states if kv_states is None else kv_states
        q = self._split_heads(self.q(hidden_states))
        k = self._split_heads(self.k(source))
        v = self._split_heads(self.v(source))
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_kv)
        batch, _, nq, nk = scores.shape
        if position_bias is None and self.relative_bias is not None:
            position_bias = self.relative_bias(nq, nk, scores.device)
        if position_bias is not None:
            scores = scores + position_bias.to(scores.dtype)

        if key_mask is None:
            key_mask = torch.ones(batch, nk, dtype=torch.bool, device=scores.device)
        valid = key_mask.bool()[:, None, None, :].expand(batch, 1, nq, nk)
        if causal:
            valid = (
                valid
                & torch.ones(nq, nk, dtype=torch.bool, device=scores.device).tril()
            )
        # A finite sentinel keeps softmax defined even for completely empty buckets.
        has_valid = valid.any(dim=-1, keepdim=True)
        scores = scores.masked_fill(~valid, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(v.dtype) * has_valid
        context = torch.matmul(self.dropout(weights), v).transpose(1, 2).flatten(2)
        return self.o(context), position_bias


class DualAwareT5Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_kv: int,
        d_ff: int,
        dropout_rate: float = 0.1,
        is_decoder: bool = False,
        has_relative_bias: bool = False,
        use_shs: bool = True,
        gate_input: str = "paper",
        gate_mode: str = "adaptive",
        shs_init_seed: int | None = None,
    ):
        super().__init__()
        if gate_input not in ("paper", "author") or gate_mode not in (
            "adaptive",
            "fixed_0.5",
        ):
            raise ValueError("Invalid gate_input or gate_mode")
        self.is_decoder = is_decoder
        self.use_shs = use_shs
        self.gate_input = gate_input
        self.gate_mode = gate_mode
        args = (d_model, num_heads, d_kv, dropout_rate)

        def init_shs():
            self.cross_attn_sim = T5Attention(*args)
            if gate_mode == "adaptive":
                self.gate = nn.Linear(2 * d_model, d_model)

        self.layer_norm1 = T5LayerNorm(d_model)
        self.self_attn = T5Attention(
            *args, has_relative_bias, bidirectional=not is_decoder
        )
        self.dropout1 = nn.Dropout(dropout_rate)
        if is_decoder:
            self.layer_norm2 = T5LayerNorm(d_model)
            self.cross_attn_hist = T5Attention(*args)
            if use_shs and shs_init_seed is None:
                init_shs()  # Preserve the legacy draw order before the FFN.
            self.dropout2 = nn.Dropout(dropout_rate)
        self.layer_norm3 = T5LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=False),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_ff, d_model, bias=False),
        )
        self.dropout3 = nn.Dropout(dropout_rate)
        if is_decoder and use_shs and shs_init_seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(shs_init_seed)
                init_shs()

    def forward(
        self,
        hidden_states: Tensor,
        self_mask: Tensor | None = None,
        position_bias: Tensor | None = None,
        encoder_hidden_states: Tensor | None = None,
        encoder_mask: Tensor | None = None,
        encoder_hidden_states_sim: Tensor | None = None,
        encoder_mask_sim: Tensor | None = None,
        mask_step0: bool = True,
        fusion_stats: list[dict] | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        out, position_bias = self.self_attn(
            self.layer_norm1(hidden_states),
            key_mask=self_mask,
            position_bias=position_bias,
            causal=self.is_decoder,
        )
        hidden_states = hidden_states + self.dropout1(out)
        per_sample_gate = None
        if self.is_decoder and encoder_hidden_states is not None:
            normed = self.layer_norm2(hidden_states)
            hist, _ = self.cross_attn_hist(normed, encoder_hidden_states, encoder_mask)
            fused = hist
            if self.use_shs and encoder_hidden_states_sim is not None:
                sim, _ = self.cross_attn_sim(
                    normed, encoder_hidden_states_sim, encoder_mask_sim
                )
                batch, length, _ = hidden_states.shape
                # Teacher-forced retrieval depends on sid1. Hide both paths at BOS.
                step_mask = hidden_states.new_ones(1, length, 1)
                if mask_step0:
                    step_mask[:, 0, :] = 0
                if encoder_mask_sim is not None:
                    has_sim = (
                        encoder_mask_sim.bool()
                        .any(-1)
                        .to(hidden_states.dtype)[:, None, None]
                    )
                else:
                    has_sim = hidden_states.new_ones(batch, 1, 1)
                active_mask = step_mask * has_sim
                masked_sim = sim * active_mask
                if self.gate_mode == "fixed_0.5":
                    gate = torch.full_like(hist, 0.5)
                else:
                    first = hist if self.gate_input == "paper" else normed
                    gate = self.gate(torch.cat([first, masked_sim], dim=-1)).sigmoid()
                final_gate = gate * active_mask
                if fusion_stats is not None:
                    for step in range(1, length):
                        active = active_mask[:, step, 0] > 0
                        h, m, g = (
                            x.detach()[active, step].float()
                            for x in (hist, masked_sim, final_gate)
                        )
                        delta = g * (m - h)
                        # Sum per-user channel moments, including empty batches.
                        fusion_stats.append(
                            {
                                "step": step,
                                "active_count": len(g),
                                "gate_sum": g.mean(-1).sum(dtype=torch.float64),
                                "gate_sq_sum": g.square()
                                .mean(-1)
                                .sum(dtype=torch.float64),
                                "rms_hist_sq_sum": h.square()
                                .mean(-1)
                                .sum(dtype=torch.float64),
                                "rms_sim_sq_sum": m.square()
                                .mean(-1)
                                .sum(dtype=torch.float64),
                                "rms_delta_sq_sum": delta.square()
                                .mean(-1)
                                .sum(dtype=torch.float64),
                                "cos_sum": nn.functional.cosine_similarity(h, m).sum(
                                    dtype=torch.float64
                                ),
                            }
                        )
                fused = (1 - final_gate) * hist + final_gate * masked_sim
                per_sample_gate = (
                    final_gate[:, 1:].mean(dim=(1, 2))
                    if length > 1
                    else hidden_states.new_zeros(batch)
                )
            hidden_states = hidden_states + self.dropout2(fused)
        hidden_states = hidden_states + self.dropout3(
            self.ffn(self.layer_norm3(hidden_states))
        )
        return hidden_states, position_bias, per_sample_gate
