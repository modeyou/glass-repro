"""Compact layer-specific token IDs and frozen SID diagnostics."""

from itertools import accumulate
from pathlib import Path

import numpy as np

from src.utils.io import load_json, save_json


class SIDVocab:
    """Reserve zero for padding and place BOS after every codebook."""

    pad_id = 0

    def __init__(self, codebook_sizes: list[int]) -> None:
        if not codebook_sizes or any(
            isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k <= 0
            for k in codebook_sizes
        ):
            raise ValueError("codebook_sizes must contain positive integers")
        self.codebook_sizes = [int(k) for k in codebook_sizes]
        self.depth = len(self.codebook_sizes)
        self.offsets = list(accumulate(self.codebook_sizes[:-1], initial=1))
        self.bos_id = 1 + sum(self.codebook_sizes)
        self.vocab_size = self.bos_id + 1
        if self.bos_id - 1 > np.iinfo(np.int16).max:
            raise ValueError("SID tokens exceed int16 range")

    def layer_token_range(self, depth: int) -> tuple[int, int]:
        if not 0 <= depth < self.depth:
            raise ValueError(f"Invalid SID depth: {depth}")
        start = self.offsets[depth]
        return start, start + self.codebook_sizes[depth]

    def _validate(self, values: np.ndarray, *, tokens: bool) -> None:
        if values.shape[-1:] != (self.depth,) or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"Expected integer SIDs with final dimension {self.depth}")
        for d, size in enumerate(self.codebook_sizes):
            start = self.offsets[d] if tokens else 0
            column = values[..., d]
            if np.any(column < start) or np.any(column >= start + size):
                raise ValueError(f"Layer {d} IDs must be in [{start}, {start + size})")

    def encode_raw(self, raw_codes: np.ndarray) -> np.ndarray:
        raw_codes = np.asarray(raw_codes)
        self._validate(raw_codes, tokens=False)
        return raw_codes.astype(np.int16) + np.asarray(self.offsets, dtype=np.int16)

    def decode_tokens(self, tokens: np.ndarray) -> np.ndarray:
        tokens = np.asarray(tokens)
        self._validate(tokens, tokens=True)
        return tokens.astype(np.int16) - np.asarray(self.offsets, dtype=np.int16)

    def to_dict(self) -> dict:
        return {
            "codebook_sizes": self.codebook_sizes.copy(),
            "offsets": self.offsets.copy(),
            "pad_id": self.pad_id,
            "bos_id": self.bos_id,
            "vocab_size": self.vocab_size,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SIDVocab":
        vocab = cls(d["codebook_sizes"])
        for key, expected in vocab.to_dict().items():
            if key in d and d[key] != expected:
                raise ValueError(f"Inconsistent vocabulary field: {key}")
        return vocab

    def save(self, path: str | Path) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> "SIDVocab":
        return cls.from_dict(load_json(path))


def compute_collision_report(
    raw_codes: np.ndarray, codebook_sizes: list[int], recon_mse: float | None = None
) -> dict:
    """Report excess items per SID and bucket sizes, including unused codes."""
    vocab = SIDVocab(codebook_sizes)
    raw_codes = np.asarray(raw_codes)
    if raw_codes.ndim != 2:
        raise ValueError("Expected a matrix of raw SIDs")
    vocab._validate(raw_codes, tokens=False)
    _, counts = np.unique(raw_codes, axis=0, return_counts=True)
    num_items = len(raw_codes)
    collisions = num_items - len(counts)
    utilization = []
    for d, size in enumerate(vocab.codebook_sizes):
        used = len(np.unique(raw_codes[:, d]))
        utilization.append({"layer": d, "used": used, "total": size, "rate": used / size})
    buckets = np.bincount(raw_codes[:, 0].astype(np.int64), minlength=vocab.codebook_sizes[0])
    return {
        "num_items": num_items,
        "unique_sids": len(counts),
        "collision_count": collisions,
        "collision_rate": collisions / num_items if num_items else 0.0,
        "max_collision_depth": int(counts.max(initial=0)),
        "layer_utilization": utilization,
        "layer0_bucket_stats": {
            "min": int(buckets.min()),
            "max": int(buckets.max()),
            "mean": float(buckets.mean()),
            "median": float(np.median(buckets)),
            "empty_buckets": int(np.count_nonzero(buckets == 0)),
        },
        "recon_mse": float(recon_mse) if recon_mse is not None else None,
    }


def build_sid_to_items(
    tok_codes: np.ndarray, train_item_counts: np.ndarray | None = None
) -> dict[str, list[int]]:
    """Expand each token SID by descending training popularity, then item index."""
    tok_codes = np.asarray(tok_codes)
    if (
        tok_codes.ndim != 2
        or not tok_codes.shape[1]
        or not np.issubdtype(tok_codes.dtype, np.integer)
        or np.any(tok_codes <= 0)
    ):
        raise ValueError("Expected a matrix of positive integer SID tokens")
    mapping: dict[str, list[int]] = {}
    for idx, row in enumerate(tok_codes.tolist()):
        mapping.setdefault("-".join(map(str, row)), []).append(idx)
    if train_item_counts is not None:
        counts = np.asarray(train_item_counts)
        if (
            counts.shape != (len(tok_codes),)
            or not np.isfinite(counts).all()
            or np.any(counts < 0)
        ):
            raise ValueError("Expected one nonnegative training count per item")
        popularity = counts.tolist()
        for items in mapping.values():
            items.sort(key=lambda idx: (-popularity[idx], idx))
    return mapping
