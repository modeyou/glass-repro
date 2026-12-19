"""Cosine similarity histograms over strictly prefix-based long histories."""

from collections.abc import Sequence

import numpy as np
import pandas as pd

from src.data.kuairec import UserSequenceStore
from src.features import iter_user_prefixes
from src.tokenizer.embedder import l2_normalize

SIDTIER_MODES = ("fixed", "centered_fixed", "quantile")


def stage3_dirname(sizes: list[int], use_sn: bool, sidtier_mode: str = "fixed") -> str:
    if sidtier_mode not in SIDTIER_MODES:
        raise ValueError(f"Unknown sidtier_mode: {sidtier_mode}")
    suffix = "_".join(map(str, sizes))
    name = f"stage3_{suffix}_sn{int(use_sn)}"
    return name if sidtier_mode == "fixed" else f"{name}_{sidtier_mode}"


def sidtier_bin_occupancy(tiers: np.ndarray, num_bins: int) -> list[float]:
    """Average bin mass across nonempty histories and prototypes."""
    mass = tiers.reshape(-1, num_bins).sum(axis=0, dtype=np.float64)
    return (mass / mass.sum() if mass.sum() else mass).tolist()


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
    sidtier_mode: str = "fixed",
    item_c0: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    if sidtier_mode not in SIDTIER_MODES:
        raise ValueError(f"Unknown sidtier_mode: {sidtier_mode}")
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
    if sidtier_mode == "centered_fixed":
        if item_c0 is None:
            raise ValueError("centered_fixed requires item_c0 for the frozen assignments")
        unit = l2_normalize(item_emb - item_emb.mean(axis=0, keepdims=True))
        prototypes = compute_layer0_prototypes(unit, item_c0, len(prototypes))
    else:
        unit = l2_normalize(item_emb)
    cos_sim = np.clip(unit @ l2_normalize(prototypes).T, -1.0, 1.0)
    interior = edges[1:-1]
    if sidtier_mode == "quantile":
        interior = np.quantile(cos_sim, np.arange(1, num_bins) / num_bins)
        # Preserve the requested width even when multiple quantiles coincide.
        for i in range(1, len(interior)):
            if interior[i] <= interior[i - 1]:
                interior[i] = np.nextafter(interior[i - 1], np.inf)
    # Interior edges belong to the next bin. Both outer endpoints are inclusive.
    item_bin_idx = np.searchsorted(interior, cos_sim, side="right").astype(np.uint8)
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
