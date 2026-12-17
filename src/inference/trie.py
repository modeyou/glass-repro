"""Legal next tokens for compact three-layer SID prefixes."""

import numpy as np
import torch
from torch import Tensor

from src.tokenizer.vocab import SIDVocab


class SIDTrie:
    def __init__(self, item_to_sid_tok: np.ndarray, vocab: SIDVocab):
        if vocab.depth != 3 or item_to_sid_tok.ndim != 2 or len(item_to_sid_tok) == 0:
            raise ValueError("Expected a non-empty catalog of three-layer SIDs")
        vocab.decode_tokens(item_to_sid_tok)
        self.vocab = vocab
        self.root_mask = torch.zeros(vocab.vocab_size, dtype=torch.bool)
        self.l1_masks = torch.zeros(
            vocab.codebook_sizes[0], vocab.vocab_size, dtype=torch.bool
        )
        self.l2_allowed: dict[tuple[int, int], list[int]] = {}
        self.valid_triplets = set(map(tuple, item_to_sid_tok.tolist()))
        for t0, t1, t2 in sorted(self.valid_triplets):
            self.root_mask[t0] = True
            self.l1_masks[t0 - vocab.offsets[0], t1] = True
            self.l2_allowed.setdefault((t0, t1), []).append(t2)

    def allowed_mask(
        self,
        prefixes: Tensor | None,
        depth: int,
        device: torch.device,
    ) -> Tensor:
        if depth == 0:
            return self.root_mask.to(device).unsqueeze(0)
        if depth not in (1, 2) or prefixes is None or prefixes.shape[1:] != (depth,):
            raise ValueError("Expected one prefix per beam matching depth 1 or 2")
        if depth == 1:
            idx = (
                prefixes[:, 0].to(device=device, dtype=torch.long)
                - self.vocab.offsets[0]
            )
            size = len(self.l1_masks)
            valid = (idx >= 0) & (idx < size)
            return self.l1_masks.to(device)[idx.clamp(0, size - 1)] & valid[:, None]

        rows, tokens = [], []
        for i, prefix in enumerate(prefixes.tolist()):
            allowed = self.l2_allowed.get(tuple(prefix), ())
            rows.extend([i] * len(allowed))
            tokens.extend(allowed)
        mask = torch.zeros(
            len(prefixes), self.vocab.vocab_size, dtype=torch.bool, device=device
        )
        mask[rows, tokens] = True
        return mask


def build_constraint_mask(
    vocab: SIDVocab,
    constraint_mode: str,
    depth: int,
    batch_n: int,
    device: torch.device,
    prefixes: Tensor | None = None,
    trie: SIDTrie | None = None,
) -> Tensor:
    start, end = vocab.layer_token_range(depth)
    if constraint_mode == "trie":
        if trie is None:
            raise ValueError("trie is required for trie constraints")
        mask = trie.allowed_mask(prefixes, depth, device)
    elif constraint_mode == "layer":
        mask = torch.zeros(vocab.vocab_size, dtype=torch.bool, device=device)
        mask[start:end] = True
    elif constraint_mode == "none":
        mask = torch.ones(vocab.vocab_size, dtype=torch.bool, device=device)
        mask[[vocab.pad_id, vocab.bos_id]] = False
    else:
        raise ValueError(f"Unknown constraint mode: {constraint_mode}")
    return mask.expand(batch_n, -1)
