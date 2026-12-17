"""Cosine similarity histograms over strictly prefix-based long histories."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.data.kuairec import UserSequenceStore
from src.features import iter_user_prefixes
from src.tokenizer.embedder import l2_normalize


def compute_layer0_prototypes(
    item_emb: np.ndarray, item_c0: np.ndarray, num_k0: int
) -> np.ndarray:
    if item_emb.ndim != 2 or not len(item_emb) or item_c0.shape != (len(item_emb),):
        raise ValueError("Expected nonempty item embeddings and one layer-0 code per item")
    if num_k0 <= 0 or np.any((item_c0 < 0) | (item_c0 >= num_k0)):
        raise ValueError("Layer-0 code outside the codebook")
    counts = np.bincount(item_c0, minlength=num_k0)
    means = np.zeros((num_k0, item_emb.shape[1]), dtype=np.float32)
    np.add.at(means, item_c0, item_emb)
    occupied = counts > 0
    means[occupied] /= counts[occupied, None]
    means[~occupied] = item_emb.mean(axis=0)
    return l2_normalize(means)


def compute_sidtier_for_splits(
    store: UserSequenceStore,
    samples_by_split: dict[str, pd.DataFrame],
    item_emb: np.ndarray,
    prototypes: np.ndarray,
    short_seq_len: int = 50,
    bins: Sequence[float] = (-1.0, -0.1, 0.0, 0.1, 1.0),
) -> dict[str, np.ndarray]:
    edges = np.asarray(bins)
    num_bins = len(edges) - 1
    if (
        edges.ndim != 1
        or not 1 <= num_bins <= 256
        or not np.all(edges[1:] > edges[:-1])
        or edges[0] > -1
        or edges[-1] < 1
    ):
        raise ValueError("Expected 1 to 256 increasing bins covering [-1, 1]")
    cos_sim = np.clip(l2_normalize(item_emb) @ l2_normalize(prototypes).T, -1.0, 1.0)
    # Interior edges belong to the next bin. Both outer endpoints are inclusive.
    item_bin_idx = np.searchsorted(edges[1:-1], cos_sim, side="right").astype(np.uint8)
    num_k0 = len(prototypes)
    width = num_k0 * num_bins
    result = {
        split: np.zeros((len(frame), width), dtype=np.float32)
        for split, frame in samples_by_split.items()
    }
    # Offset each prototype's bins so one bincount handles the entire new interval.
    offsets = np.arange(num_k0) * num_bins
    for seq, snapshots in iter_user_prefixes(
        store, samples_by_split, short_seq_len, len(item_emb)
    ):
        counts = np.zeros((num_k0, num_bins), dtype=np.int64)
        start = 0
        for end, split, row in snapshots:
            if end > start:
                indices = item_bin_idx[seq[start:end]] + offsets
                counts += np.bincount(indices.ravel(), minlength=width).reshape(counts.shape)
                start = end
            if end:
                result[split][row] = counts.ravel() / end
    return result
