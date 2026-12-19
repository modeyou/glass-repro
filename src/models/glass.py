"""GLASS with independent SID-Tier and semantic history search ablations."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.models.t5_blocks import DualAwareT5Block, T5LayerNorm
from src.tokenizer.vocab import SIDVocab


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
        self.sidtier_pos = model.get("sidtier_pos", "tail")
        if self.sidtier_pos not in ("head", "tail"):
            raise ValueError("sidtier_pos must be head or tail")

        self.shared = nn.Embedding(vocab.vocab_size, d_model, padding_idx=vocab.pad_id)
        self.lm_head = nn.Linear(d_model, vocab.vocab_size, bias=False)
        self.lm_head.weight = self.shared.weight
        if self.use_shs:
            self.sim_projector = nn.Linear(d_model, d_model)
        if self.use_sidtier:
            bins = features.get("sidtier_bins", [-1, -0.1, 0, 0.1, 1])
            tier_dim = model.get("sidtier_dim") or vocab.codebook_sizes[0] * (
                len(bins) - 1
            )
            width = model.get("sidtier_hidden_dim") or d_model
            self.sidtier_mlp = nn.Sequential(
                nn.Linear(tier_dim, width),
                nn.LayerNorm(width)
                if model.get("sidtier_layernorm", False)
                else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(model.get("sidtier_dropout", dropout)),
                nn.Linear(width, d_model),
            )
            self.sidtier_mlp.register_load_state_dict_pre_hook(self._upgrade_tier_keys)

        def blocks(count: int, decoder: bool) -> nn.ModuleList:
            return nn.ModuleList(
                DualAwareT5Block(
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
                )
                for i in range(count)
            )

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

    def encode_sim(self, sim_tokens: Tensor) -> Tensor:
        with torch.no_grad():
            sim_emb = self.shared(sim_tokens)
        return self.sim_projector(sim_emb)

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

    def forward_decoder(
        self,
        decoder_input_ids: Tensor,
        enc_hidden: Tensor,
        enc_mask_bool: Tensor,
        sim_hidden: Tensor | None = None,
        sim_mask_bool: Tensor | None = None,
        mask_step0: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        hidden = self.decoder_dropout(self.shared(decoder_input_ids))
        mask = decoder_input_ids.ne(self.vocab.pad_id)
        bias = None
        gates = []
        for block in self.decoder_blocks:
            hidden, bias, gate = block(
                hidden,
                self_mask=mask,
                position_bias=bias,
                encoder_hidden_states=enc_hidden,
                encoder_mask=enc_mask_bool,
                encoder_hidden_states_sim=sim_hidden,
                encoder_mask_sim=sim_mask_bool,
                mask_step0=mask_step0,
            )
            if gate is not None:
                gates.append(gate)
        logits = self._project_logits(hidden)
        per_sample = torch.stack(gates).mean(dim=0) if gates else None
        avg_gate = per_sample.mean() if per_sample is not None else logits.new_zeros(())
        return logits, avg_gate, per_sample

    def _project_logits(self, hidden: Tensor) -> Tensor:
        normed = self.decoder_norm(hidden)
        if self.scale_logits:
            normed = normed * (self.d_model**-0.5)
        return self.lm_head(normed)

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
    ) -> dict[str, Tensor | None]:
        if labels is None:
            raise ValueError("Teacher forcing requires labels")
        encoded, mask = self.forward_encoder(history_tokens, history_mask, sidtier)
        sim_hidden = sim_mask_bool = None
        if self.use_shs and sim_tokens is not None:
            sim_hidden = self.encode_sim(sim_tokens)
            sim_mask_bool = (
                sim_mask.bool()
                if sim_mask is not None
                else sim_tokens.ne(self.vocab.pad_id)
            )
        logits, avg_gate, per_sample_gate = self.forward_decoder(
            self._shift_right(labels),
            encoded,
            mask,
            sim_hidden,
            sim_mask_bool,
            mask_step0=True,
        )
        loss = self._compute_loss(logits, labels)
        return {
            "loss": loss,
            "logits": logits,
            "avg_gate": avg_gate,
            "per_sample_gate": per_sample_gate,
        }
