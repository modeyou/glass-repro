"""GLASS with independent SID-Tier and semantic history search ablations."""

import hashlib
import math
from contextlib import contextmanager

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.t5_blocks import DualAwareT5Block, T5LayerNorm
from src.tokenizer.vocab import SIDVocab


def _group_seed(base_seed: int, name: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


@contextmanager
def _fork_init(base_seed: int | None, name: str):
    if base_seed is None:
        yield
        return
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(_group_seed(base_seed, name))
        yield


class GLASS(nn.Module):
    def __init__(self, vocab: SIDVocab, cfg: dict):
        super().__init__()
        if vocab.depth != 3:
            raise ValueError("GLASS requires three SID layers")
        self.vocab = vocab
        model = cfg["model"]
        features = cfg.get("features", {})
        d_model = model.get("d_model", 96)
        self.d_model = d_model
        self.scale_logits = bool(model.get("scale_logits", True))
        self.layer_wise_ce = bool(model.get("layer_wise_ce", True))
        dropout = model.get("dropout", 0.1)
        self.use_sidtier = model.get("use_sidtier", True)
        self.use_shs = model.get("use_shs", True)
        self.shs_encoder_mode = model.get("shs_encoder_mode", "flat")
        self.shs_grad_mode = model.get("shs_grad_mode", "detach")
        self.shs_use_recency_pos = model.get("shs_use_recency_pos", False)
        self.shs_use_gap = model.get("shs_use_gap", False)
        self.shs_max_retrieval_len = features.get("max_retrieval_len", 30)
        self.shs_num_layers = model.get("shs_num_layers", 0)
        self.shs_bucket_dropout = model.get("shs_bucket_dropout", 0.0)
        if self.shs_encoder_mode not in ("flat", "item"):
            raise ValueError("shs_encoder_mode must be flat or item")
        if self.shs_grad_mode not in ("detach", "end_to_end", "residual_embed"):
            raise ValueError("Invalid shs_grad_mode")
        if type(self.shs_num_layers) is not int or self.shs_num_layers < 0:
            raise ValueError("shs_num_layers must be a nonnegative integer")
        if self.shs_encoder_mode != "item" and (
            self.shs_use_gap or self.shs_num_layers
        ):
            raise ValueError(
                "shs_use_gap and shs_num_layers require shs_encoder_mode=item"
            )
        if not 0 <= self.shs_bucket_dropout < 1:
            raise ValueError("shs_bucket_dropout must be in [0, 1)")
        self.sidtier_pos = model.get("sidtier_pos", "tail")
        if self.sidtier_pos not in ("head", "tail"):
            raise ValueError("sidtier_pos must be head or tail")

        self.aligned_init = model.get("aligned_init", False)
        base_seed = None
        if self.aligned_init:
            base_seed = int(
                model.get("init_seed", cfg.get("train", {}).get("seed", 2025))
            )
        self.short_encoder_mode = model.get("short_encoder_mode", "flat")
        if self.short_encoder_mode not in ("flat", "item"):
            raise ValueError("short_encoder_mode must be flat or item")
        self.sidtier_c0_bias = model.get("sidtier_c0_bias", False)
        self.sidtier_c0_bias_dim = model.get("sidtier_c0_bias_dim", 32)
        if type(self.sidtier_c0_bias_dim) is not int or self.sidtier_c0_bias_dim <= 0:
            raise ValueError("sidtier_c0_bias_dim must be a positive integer")
        if self.sidtier_c0_bias and not self.use_sidtier:
            raise ValueError("sidtier_c0_bias requires use_sidtier=True")

        with _fork_init(base_seed, "shared"):
            self.shared = nn.Embedding(
                vocab.vocab_size, d_model, padding_idx=vocab.pad_id
            )
            self.lm_head = nn.Linear(d_model, vocab.vocab_size, bias=False)
            self.lm_head.weight = self.shared.weight
        if self.short_encoder_mode == "item":
            with _fork_init(base_seed, "short_item_encoder"):
                self.short_item_proj = nn.Linear(3 * d_model, d_model)
                self.short_item_norm = T5LayerNorm(d_model)
        if self.use_shs:
            with _fork_init(base_seed, "shs_encoder"):
                if self.shs_grad_mode == "residual_embed":
                    self.sim_residual_emb = nn.Embedding(
                        vocab.vocab_size, d_model, padding_idx=vocab.pad_id
                    )
                    nn.init.zeros_(self.sim_residual_emb.weight)
                if self.shs_encoder_mode == "flat":
                    self.sim_projector = nn.Linear(d_model, d_model)
                else:
                    self.sim_item_proj = nn.Linear(3 * d_model, d_model)
                    self.sim_item_norm = T5LayerNorm(d_model)
                    if self.shs_use_recency_pos:
                        self.sim_recency_emb = nn.Embedding(
                            self.shs_max_retrieval_len, d_model
                        )
                    if self.shs_use_gap:
                        self.sim_gap_emb = nn.Embedding(17, d_model, padding_idx=0)
                    self.shs_blocks = nn.ModuleList(
                        DualAwareT5Block(
                            d_model,
                            model.get("shs_num_heads", 4),
                            model.get("shs_d_kv", 24),
                            model.get("shs_d_ff", 256),
                            dropout,
                            is_decoder=False,
                            has_relative_bias=False,
                            use_shs=False,
                        )
                        for _ in range(self.shs_num_layers)
                    )
                    if self.shs_blocks:
                        self.shs_dropout = nn.Dropout(dropout)
                        self.shs_norm = T5LayerNorm(d_model)
        if self.use_sidtier:
            bins = features.get("sidtier_bins", [-1, -0.1, 0, 0.1, 1])
            tier_dim = model.get("sidtier_dim") or vocab.codebook_sizes[0] * (
                len(bins) - 1
            )
            width = model.get("sidtier_hidden_dim") or d_model
            with _fork_init(base_seed, "sidtier_mlp"):
                self.sidtier_mlp = nn.Sequential(
                    nn.Linear(tier_dim, width),
                    nn.LayerNorm(width)
                    if model.get("sidtier_layernorm", False)
                    else nn.Identity(),
                    nn.ReLU(),
                    nn.Dropout(model.get("sidtier_dropout", dropout)),
                    nn.Linear(width, d_model),
                )
                self.sidtier_mlp.register_load_state_dict_pre_hook(
                    self._upgrade_tier_keys
                )

            if self.sidtier_c0_bias:
                k0 = vocab.codebook_sizes[0]
                if tier_dim <= 0 or tier_dim % k0:
                    raise ValueError(
                        "sidtier_dim must be a positive multiple of the root codebook size"
                    )
                self.sidtier_num_bins = n_bins = tier_dim // k0
                self.register_buffer(
                    "sidtier_train_mean", torch.zeros(k0, n_bins, dtype=torch.float32)
                )
                dim = self.sidtier_c0_bias_dim
                with _fork_init(base_seed, "sidtier_c0_bias"):
                    self.sidtier_c0_mlp = nn.Sequential(
                        nn.Linear(n_bins, dim), nn.ReLU(), nn.Linear(dim, dim)
                    )
                    nn.init.zeros_(self.sidtier_c0_mlp[-1].weight)
                    nn.init.zeros_(self.sidtier_c0_mlp[-1].bias)
                    self.sidtier_c0_query = nn.Linear(d_model, dim, bias=False)
                    self.sidtier_c0_gate = nn.Linear(d_model, 1)

        def blocks(count: int, decoder: bool) -> nn.ModuleList:
            layers = nn.ModuleList()
            for i in range(count):
                group = f"{'decoder' if decoder else 'encoder'}_block_{i}"
                with _fork_init(base_seed, group):
                    block = DualAwareT5Block(
                        d_model,
                        model.get("num_heads", 8),
                        model.get("d_kv", 32),
                        model.get("d_ff", 1024),
                        dropout,
                        is_decoder=decoder,
                        has_relative_bias=(i == 0),
                        use_shs=self.use_shs,
                        gate_input=model.get("gate_input", "paper"),
                        gate_mode=model.get("gate_mode", "adaptive"),
                        shs_init_seed=_group_seed(base_seed, group + "_shs")
                        if decoder and self.use_shs and base_seed is not None
                        else None,
                    )
                layers.append(block)
            return layers

        self.encoder_blocks = blocks(model.get("num_encoder_layers", 4), False)
        self.encoder_norm = T5LayerNorm(d_model)
        self.encoder_dropout = nn.Dropout(dropout)
        self.decoder_blocks = blocks(model.get("num_decoder_layers", 4), True)
        self.decoder_norm = T5LayerNorm(d_model)
        self.decoder_dropout = nn.Dropout(dropout)

    @staticmethod
    def _upgrade_tier_keys(module, state_dict, prefix, *args):
        # v1 placed the output projection before the optional norm slot was added.
        for param in ("weight", "bias"):
            old, new = f"{prefix}3.{param}", f"{prefix}4.{param}"
            if old in state_dict and new not in state_dict:
                state_dict[new] = state_dict.pop(old)

    @property
    def n_parameters(self) -> dict[str, int]:
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
        }

    def _embed_sim(self, sim_tokens: Tensor) -> Tensor:
        if self.shs_grad_mode == "end_to_end":
            return self.shared(sim_tokens)
        with torch.no_grad():
            sim_emb = self.shared(sim_tokens)
        if self.shs_grad_mode == "residual_embed":
            sim_emb = sim_emb + self.sim_residual_emb(sim_tokens)
        return sim_emb

    def encode_sim(self, sim_tokens: Tensor) -> Tensor:
        return self.sim_projector(self._embed_sim(sim_tokens))

    def encode_sim_with_mask(
        self,
        sim_tokens: Tensor,
        sim_mask: Tensor | None = None,
        sim_gaps: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        mask = (
            sim_mask.bool()
            if sim_mask is not None
            else sim_tokens.ne(self.vocab.pad_id)
        )
        if self.shs_encoder_mode == "flat":
            return self.encode_sim(sim_tokens), mask

        if (
            sim_tokens.ndim != 2
            or sim_tokens.size(1) % 3
            or mask.shape != sim_tokens.shape
        ):
            raise ValueError("Expected SHS tokens and mask of shape (N, 3 * L)")
        triplets = sim_tokens.unflatten(1, (-1, 3))
        tok_mask = mask.unflatten(1, (-1, 3))
        item_mask = tok_mask.all(-1)
        if not torch.equal(item_mask, tok_mask.any(-1)):
            raise ValueError("Each SHS triplet must be entirely valid or entirely PAD")
        flat_triplets = self._embed_sim(triplets).flatten(2)
        hidden = self.sim_item_norm(self.sim_item_proj(flat_triplets))
        if self.shs_use_recency_pos:
            length = item_mask.size(1)
            if length > self.shs_max_retrieval_len:
                raise ValueError("SHS sequence exceeds features.max_retrieval_len")
            rev_pos = torch.arange(length - 1, -1, -1, device=sim_tokens.device)
            hidden = hidden + self.sim_recency_emb(rev_pos).unsqueeze(0)
        if self.shs_use_gap:
            if sim_gaps is None or sim_gaps.shape != item_mask.shape:
                raise ValueError("Expected sim_gaps of shape (N, L) for item SHS")
            hidden = hidden + self.sim_gap_emb(sim_gaps.long())
        valid = item_mask.unsqueeze(-1)
        hidden = hidden * valid
        if self.shs_blocks:
            hidden = self.shs_dropout(hidden)
            for block in self.shs_blocks:
                hidden, _, _ = block(hidden, self_mask=item_mask)
            hidden = self.shs_norm(hidden) * valid
        return hidden, item_mask

    def _shift_right(self, labels: Tensor) -> Tensor:
        bos = labels.new_full((len(labels), 1), self.vocab.bos_id)
        shifted = torch.cat([bos, labels[:, :-1]], dim=1)
        return shifted.masked_fill(shifted == -100, self.vocab.pad_id)

    def forward_encoder(
        self,
        history_tokens: Tensor,
        history_mask: Tensor,
        sidtier: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        mask = history_mask.bool()
        if self.short_encoder_mode == "item":
            if (
                history_tokens.ndim != 2
                or history_tokens.size(1) % 3
                or mask.shape != history_tokens.shape
            ):
                raise ValueError("Expected history tokens and mask of shape (N, 3 * L)")
            triplets = history_tokens.unflatten(1, (-1, 3))
            tok_mask = mask.unflatten(1, (-1, 3))
            mask = tok_mask.all(-1)
            if not torch.equal(mask, tok_mask.any(-1)):
                raise ValueError(
                    "Each history triplet must be entirely valid or entirely PAD"
                )
            flat_triplets = self.shared(triplets).flatten(2)
            hidden = self.short_item_norm(
                self.short_item_proj(flat_triplets)
            ) * mask.unsqueeze(-1)
        else:
            hidden = self.shared(history_tokens)
        if self.use_sidtier:
            if sidtier is None:
                raise ValueError("sidtier is required when use_sidtier=True")
            tier = self.sidtier_mlp(sidtier.to(hidden.dtype)).unsqueeze(1)
            tier_mask = mask.new_ones(len(mask), 1)
            if self.sidtier_pos == "tail":
                hidden = torch.cat([hidden, tier], dim=1)
                mask = torch.cat([mask, tier_mask], dim=1)
            else:
                hidden = torch.cat([tier, hidden], dim=1)
                mask = torch.cat([tier_mask, mask], dim=1)

        hidden = self.encoder_dropout(hidden)
        bias = None
        for block in self.encoder_blocks:
            hidden, bias, _ = block(hidden, self_mask=mask, position_bias=bias)
        return self.encoder_norm(hidden), mask

    @torch.no_grad()
    def set_sidtier_train_mean(self, train_sidtier: np.ndarray | Tensor) -> None:
        if not self.sidtier_c0_bias:
            raise ValueError("Training mean requires sidtier_c0_bias=True")
        if (
            train_sidtier.ndim != 2
            or len(train_sidtier) == 0
            or train_sidtier.shape[1] != self.sidtier_train_mean.numel()
        ):
            raise ValueError("Expected nonempty train_sidtier of shape (N, K0 * bins)")
        if isinstance(train_sidtier, Tensor):
            mean = train_sidtier.mean(0, dtype=torch.float64)
        else:
            mean = torch.from_numpy(train_sidtier.mean(axis=0, dtype=np.float64))
        self.sidtier_train_mean.copy_(mean.float().view_as(self.sidtier_train_mean))

    def compute_sidtier_c0_bias(
        self, bos_norm: Tensor, sidtier: Tensor
    ) -> tuple[Tensor, Tensor]:
        k0 = self.vocab.codebook_sizes[0]
        if sidtier.shape != (len(bos_norm), k0 * self.sidtier_num_bins):
            raise ValueError("Expected sidtier of shape (B, K0 * bins)")
        centered = (
            sidtier.float().reshape(-1, k0, self.sidtier_num_bins)
            - self.sidtier_train_mean.float()
        )
        u = self.sidtier_c0_mlp(centered.to(bos_norm.dtype))
        q = self.sidtier_c0_query(bos_norm)
        with torch.autocast(bos_norm.device.type, enabled=False):
            raw = torch.einsum("bd,bkd->bk", q.float(), u.float()) / math.sqrt(
                self.sidtier_c0_bias_dim
            )
        gate = torch.sigmoid(self.sidtier_c0_gate(bos_norm).float())
        return gate * (raw - raw.mean(dim=-1, keepdim=True)), gate

    def forward_decoder(
        self,
        decoder_input_ids: Tensor,
        enc_hidden: Tensor,
        enc_mask_bool: Tensor,
        sim_hidden: Tensor | None = None,
        sim_mask_bool: Tensor | None = None,
        mask_step0: bool = True,
        sidtier: Tensor | None = None,
        fusion_stats: list[dict] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        hidden = self.decoder_dropout(self.shared(decoder_input_ids))
        mask = decoder_input_ids.ne(self.vocab.pad_id)
        bias = None
        gates = []
        for layer, block in enumerate(self.decoder_blocks):
            layer_stats = [] if fusion_stats is not None else None
            hidden, bias, gate = block(
                hidden,
                self_mask=mask,
                position_bias=bias,
                encoder_hidden_states=enc_hidden,
                encoder_mask=enc_mask_bool,
                encoder_hidden_states_sim=sim_hidden,
                encoder_mask_sim=sim_mask_bool,
                mask_step0=mask_step0,
                fusion_stats=layer_stats,
            )
            if fusion_stats is not None:
                fusion_stats.extend(dict(stat, layer=layer) for stat in layer_stats)
            if gate is not None:
                gates.append(gate)
        logits = self._project_logits(hidden, sidtier)
        per_sample = torch.stack(gates).mean(dim=0) if gates else None
        avg_gate = per_sample.mean() if per_sample is not None else logits.new_zeros(())
        return logits, avg_gate, per_sample

    def _project_logits(self, hidden: Tensor, sidtier: Tensor | None = None) -> Tensor:
        normed = self.decoder_norm(hidden)
        scaled = normed * (self.d_model**-0.5) if self.scale_logits else normed
        logits = self.lm_head(scaled)
        if not self.sidtier_c0_bias:
            return logits
        if sidtier is None:
            if hidden.size(1) == 1:
                raise ValueError(
                    "sidtier is required for step-0 decoding when sidtier_c0_bias=True"
                )
            # Subsequent beam depths only consume the last position.
            return logits
        delta, gate = self.compute_sidtier_c0_bias(normed[:, 0], sidtier)
        self._last_c0_bias = (delta.detach(), gate.detach())
        start, end = self.vocab.layer_token_range(0)
        step0 = logits[:, 0].clone()
        step0[:, start:end] = logits[:, 0, start:end] + delta.to(logits.dtype)
        return torch.cat([step0[:, None], logits[:, 1:]], dim=1)

    def _compute_loss(self, logits: Tensor, labels: Tensor) -> Tensor:
        if not self.layer_wise_ce:
            return F.cross_entropy(
                logits.flatten(0, 1), labels.flatten(), ignore_index=-100
            )

        losses = []
        valid = labels.ne(-100)
        for depth in range(self.vocab.depth):
            start, end = self.vocab.layer_token_range(depth)
            shifted = torch.where(valid[:, depth], labels[:, depth] - start, -100)
            losses.append(
                F.cross_entropy(
                    logits[:, depth, start:end],
                    shifted,
                    ignore_index=-100,
                    reduction="sum",
                )
            )
        # Keep empty depths out of the mean without a host sync or a 0/0 gradient.
        counts = valid.sum(0)
        means = torch.stack(losses) / counts.clamp_min(1)
        return means.sum() / counts.gt(0).sum().clamp_min(1)

    def forward(
        self,
        history_tokens: Tensor,
        history_mask: Tensor,
        sim_tokens: Tensor | None = None,
        sim_mask: Tensor | None = None,
        sidtier: Tensor | None = None,
        labels: Tensor | None = None,
        sim_gaps: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        if labels is None:
            raise ValueError("Teacher forcing requires labels")
        encoded, mask = self.forward_encoder(history_tokens, history_mask, sidtier)
        sim_hidden = sim_mask_bool = None
        if self.use_shs and sim_tokens is not None:
            sim_hidden, sim_mask_bool = self.encode_sim_with_mask(
                sim_tokens, sim_mask, sim_gaps
            )
            if self.training and self.shs_bucket_dropout > 0:
                keep = torch.rand(len(sim_mask_bool), 1, device=sim_mask_bool.device)
                keep = keep >= self.shs_bucket_dropout
                sim_mask_bool = sim_mask_bool & keep
                sim_hidden = sim_hidden * keep.unsqueeze(-1)
        logits, avg_gate, per_sample_gate = self.forward_decoder(
            self._shift_right(labels),
            encoded,
            mask,
            sim_hidden,
            sim_mask_bool,
            mask_step0=True,
            **({"sidtier": sidtier} if self.use_sidtier else {}),
        )
        loss = self._compute_loss(logits, labels)
        output = {
            "loss": loss,
            "logits": logits,
            "avg_gate": avg_gate,
            "per_sample_gate": per_sample_gate,
        }
        if self.sidtier_c0_bias:
            delta, gate = self._last_c0_bias
            output.update(
                c0_bias_rms=delta.square().mean().sqrt(), c0_bias_gate=gate.mean()
            )
        return output
