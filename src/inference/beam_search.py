"""Three decoding steps with retrieval selected by each beam's first token."""

import torch
from torch import Tensor
from torch.nn import functional as F

from src.inference.trie import SIDTrie, build_constraint_mask
from src.models.glass import GLASS


def _log_probs(logits: Tensor, allowed: Tensor) -> Tensor:
    scores = logits.float().masked_fill(~allowed, -torch.inf)
    # Softmax needs finite input on dead rows. Keep them out of the next top-k.
    scores = scores.masked_fill(~allowed.any(dim=1, keepdim=True), 0)
    return F.log_softmax(scores, dim=1).masked_fill(~allowed, -torch.inf)


def _topk(scores: Tensor, width: int) -> tuple[Tensor, Tensor]:
    if width > scores.size(1):
        scores = F.pad(scores, (0, width - scores.size(1)), value=-torch.inf)
    values, indices = scores.topk(width, dim=1)
    # Sparse catalogs may have fewer than K live prefixes. Use a legal placeholder
    # for indexing, retaining its -inf score so it cannot crowd out descendants.
    indices = torch.where(values.isneginf(), indices[:, :1], indices)
    return values, indices


def _select_shs(
    bucket: Tensor, tokens: Tensor, mask: Tensor | None, gaps: Tensor | None
) -> tuple[Tensor, Tensor | None, Tensor | None]:
    """Select token and item features using the same beam-to-root mapping."""
    index = bucket.unsqueeze(-1).expand(-1, -1, tokens.size(-1))
    selected = tokens.gather(1, index)
    raw_mask = mask.gather(1, index).bool() if mask is not None else None
    selected_gaps = None
    if gaps is not None:
        if gaps.shape != (*tokens.shape[:2], tokens.size(-1) // 3):
            raise ValueError("Expected all_sim_gaps of shape (batch, buckets, L)")
        gap_index = bucket.unsqueeze(-1).expand(-1, -1, gaps.size(-1))
        selected_gaps = gaps.gather(1, gap_index).flatten(0, 1)
    return selected, raw_mask, selected_gaps


@torch.no_grad()
def beam_search_generate(
    model: GLASS,
    history_tokens: Tensor,
    history_mask: Tensor,
    all_sim_tokens: Tensor | None,
    all_sim_mask: Tensor | None,
    sidtier: Tensor | None = None,
    beam_size: int = 20,
    constraint_mode: str = "trie",
    trie: SIDTrie | None = None,
    return_diagnostics: bool = False,
    all_sim_gaps: Tensor | None = None,
) -> dict:
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    model.eval()
    vocab = model.vocab
    batch, width, device = len(history_tokens), beam_size, history_tokens.device
    encoded, mask = model.forward_encoder(history_tokens, history_mask, sidtier=sidtier)
    ids = torch.full((batch, 1), vocab.bos_id, dtype=torch.long, device=device)
    logits, _, _ = model.forward_decoder(
        ids,
        encoded,
        mask,
        sim_hidden=None,
        sim_mask_bool=None,
        **({"sidtier": sidtier} if model.use_sidtier else {}),
    )
    allowed = build_constraint_mask(vocab, constraint_mode, 0, batch, device, trie=trie)
    scores, first = _topk(_log_probs(logits[:, -1], allowed), width)
    prefixes, gates = {}, {}
    if return_diagnostics:
        prefixes[0] = first.unsqueeze(-1)

    sim_hidden = sim_mask = lengths = None
    if model.use_shs and all_sim_tokens is not None:
        buckets = all_sim_tokens.size(1)
        if buckets != vocab.codebook_sizes[0]:
            raise ValueError("SHS bucket count differs from the first codebook size")
        bucket = (first - vocab.offsets[0]).clamp(0, buckets - 1)
        selected, raw_mask, selected_gaps = _select_shs(
            bucket, all_sim_tokens, all_sim_mask, all_sim_gaps
        )
        sim_hidden, sim_mask = model.encode_sim_with_mask(
            selected.flatten(0, 1),
            raw_mask.flatten(0, 1) if raw_mask is not None else None,
            selected_gaps,
        )
        lengths = sim_mask.sum(dim=-1)
        if model.shs_encoder_mode == "flat":
            lengths = lengths // 3

    encoded = encoded.repeat_interleave(width, dim=0)
    mask = mask.repeat_interleave(width, dim=0)
    ids = torch.cat([ids.repeat_interleave(width, dim=0), first.reshape(-1, 1)], dim=1)
    offsets = torch.arange(batch, device=device)[:, None] * width
    for depth in (1, 2):
        logits, _, gate = model.forward_decoder(
            ids,
            encoded,
            mask,
            sim_hidden,
            sim_mask,
            mask_step0=True,
        )
        allowed = build_constraint_mask(
            vocab,
            constraint_mode,
            depth,
            len(ids),
            device,
            prefixes=ids[:, 1:],
            trie=trie,
        )
        candidates = scores.reshape(-1, 1) + _log_probs(logits[:, -1], allowed)
        scores, indices = _topk(candidates.view(batch, -1), width)
        parent = (offsets + indices // vocab.vocab_size).flatten()
        token = indices % vocab.vocab_size
        ids = torch.cat([ids[parent], token.reshape(-1, 1)], dim=1)
        encoded, mask = encoded[parent], mask[parent]
        if sim_hidden is not None:
            sim_hidden, sim_mask, lengths = (
                sim_hidden[parent],
                sim_mask[parent],
                lengths[parent],
            )
        if return_diagnostics:
            prefixes[depth] = ids[:, 1:].reshape(batch, width, depth + 1)
            if gate is not None:
                gates[depth] = gate[parent].view(batch, width)

    result = {"preds": ids[:, 1:].reshape(batch, width, 3), "scores": scores}
    if return_diagnostics:
        result.update(
            step_prefixes=prefixes,
            step_gates=gates,
            ret_lengths=lengths.view(batch, width) if lengths is not None else None,
        )
    return result
