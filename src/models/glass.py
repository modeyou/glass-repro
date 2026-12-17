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
            self.sidtier_mlp = nn.Sequential(
                nn.Linear(tier_dim, d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(d_model, d_model),
            )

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
        logits = self.lm_head(self.decoder_norm(hidden))
        per_sample = torch.stack(gates).mean(dim=0) if gates else None
        avg_gate = per_sample.mean() if per_sample is not None else logits.new_zeros(())
        return logits, avg_gate, per_sample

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
        loss = F.cross_entropy(
            logits.flatten(0, 1), labels.flatten(), ignore_index=-100
        )
        return {
            "loss": loss,
            "logits": logits,
            "avg_gate": avg_gate,
            "per_sample_gate": per_sample_gate,
        }
