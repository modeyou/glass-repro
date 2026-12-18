"""DualGR with one input-level interest router and one cross-attention per layer."""

import torch
from torch import Tensor, nn

from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab


def _pool(hidden: Tensor, mask: Tensor) -> Tensor:
    weights = mask.unsqueeze(-1)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


class DualGR(GLASS):
    def __init__(self, vocab: SIDVocab, cfg: dict):
        # Build only the shared T5 backbone. Stage 4's beam search still needs
        # to gather and reorder the long-term buckets after choosing sid1.
        model = dict(cfg["model"], use_sidtier=False, use_shs=False)
        super().__init__(vocab, {**cfg, "model": model})
        self.use_shs = True
        self.router = nn.Linear(2 * self.shared.embedding_dim, 1)

    def encode_sim(self, sim_tokens: Tensor) -> Tensor:
        return self.shared(sim_tokens)

    def forward_decoder(
        self,
        decoder_input_ids: Tensor,
        enc_hidden: Tensor,
        enc_mask_bool: Tensor,
        sim_hidden: Tensor | None = None,
        sim_mask_bool: Tensor | None = None,
        mask_step0: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        short = _pool(enc_hidden, enc_mask_bool)
        context = short
        gate = None
        if sim_hidden is not None:
            long = _pool(sim_hidden, sim_mask_bool)
            gate = self.router(torch.cat([short, long], dim=-1)).sigmoid()
            gate = gate * sim_mask_bool.any(dim=1, keepdim=True)
            context = short + gate * (long - short)

        # BOS must see exactly the same short context as the first beam step,
        # even when teacher forcing supplies a bucket keyed by the true sid1.
        inputs = self.shared(decoder_input_ids)
        routed = context[:, None].expand_as(inputs)
        if mask_step0:
            routed = torch.cat([short[:, None], routed[:, 1:]], dim=1)
        hidden = self.decoder_dropout(inputs + routed)
        mask = decoder_input_ids.ne(self.vocab.pad_id)
        bias = None
        for block in self.decoder_blocks:
            hidden, bias, _ = block(
                hidden,
                self_mask=mask,
                position_bias=bias,
                encoder_hidden_states=enc_hidden,
                encoder_mask=enc_mask_bool,
            )
        logits = self.lm_head(self.decoder_norm(hidden))
        if gate is None:
            return logits, logits.new_zeros(()), None
        return logits, gate.mean(), gate.squeeze(-1)

    def forward(
        self,
        history_tokens: Tensor,
        history_mask: Tensor,
        sim_tokens: Tensor | None = None,
        sim_mask: Tensor | None = None,
        labels: Tensor | None = None,
    ) -> dict[str, Tensor | None]:
        return super().forward(
            history_tokens, history_mask, sim_tokens, sim_mask, labels=labels
        )

    def generate(
        self,
        history_tokens: Tensor,
        history_mask: Tensor,
        all_sim_tokens: Tensor,
        all_sim_mask: Tensor,
        beam_size: int = 20,
        constraint_mode: str = "trie",
        trie: SIDTrie | None = None,
    ) -> dict:
        return beam_search_generate(
            self,
            history_tokens,
            history_mask,
            all_sim_tokens,
            all_sim_mask,
            beam_size=beam_size,
            constraint_mode=constraint_mode,
            trie=trie,
        )
