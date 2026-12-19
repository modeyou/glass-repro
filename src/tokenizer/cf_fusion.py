"""Collaborative item vectors from events strictly before the first train target."""

import math

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from src.data.kuairec import UserSequenceStore
from src.tokenizer.embedder import l2_normalize


def compute_strict_prefix_cutoffs(
    store: UserSequenceStore, train_samples: pd.DataFrame
) -> np.ndarray:
    cutoffs = np.zeros(store.num_users, dtype=np.int64)
    if train_samples.empty:
        return cutoffs
    users = train_samples["user_idx"].to_numpy()
    positions = train_samples["target_pos"].to_numpy()
    if users.dtype.kind not in "iu" or np.any((users < 0) | (users >= store.num_users)):
        raise ValueError("Invalid user_idx")
    lengths = np.diff(store.offsets)
    if positions.dtype.kind not in "iu" or np.any(
        (positions < 1) | (positions >= lengths[users])
    ):
        raise ValueError("Invalid target_pos")
    cutoffs[users] = lengths[users]
    np.minimum.at(cutoffs, users, positions)
    assert np.all(cutoffs[users] <= positions)
    return cutoffs


def build_strict_prefix_cf_matrix(
    store: UserSequenceStore, cutoffs: np.ndarray, num_items: int
) -> tuple[sparse.csr_matrix, np.ndarray]:
    cutoffs = np.asarray(cutoffs)
    if (
        num_items < 1
        or cutoffs.shape != (store.num_users,)
        or cutoffs.dtype.kind not in "iu"
        or np.any((cutoffs < 0) | ((cutoffs > 0) & (cutoffs >= np.diff(store.offsets))))
    ):
        raise ValueError("Invalid catalog size or prefix cutoffs")
    indptr = np.zeros(store.num_users + 1, dtype=np.int64)
    rows = []
    for u in np.flatnonzero(cutoffs):
        start = store.offsets[u]
        row = np.unique(store.items[start : start + int(cutoffs[u])])
        rows.append(row)
        indptr[u + 1] = len(row)
    indices = np.concatenate(rows) if rows else np.empty(0, dtype=np.int32)
    if np.any((indices < 0) | (indices >= num_items)):
        raise ValueError("Prefix item outside the catalog")
    df = np.bincount(indices, minlength=num_items)
    idf = np.log((1.0 + len(rows)) / (1.0 + df))
    # Keep structural zeros for ubiquitous items so active users remain countable.
    matrix = sparse.csr_matrix(
        (idf[indices].astype(np.float32), indices, indptr.cumsum()),
        shape=(store.num_users, num_items),
    )
    if rows:
        normalize(matrix, norm="l2", axis=1, copy=False)
    return matrix, df


def fit_truncated_svd_item_vectors(
    cf_matrix: sparse.csr_matrix, df: np.ndarray, cf_dim: int = 64, seed: int = 2025
) -> tuple[np.ndarray, dict]:
    n_items = cf_matrix.shape[1]
    if cf_dim < 1 or df.shape != (n_items,) or not n_items:
        raise ValueError("Expected positive cf_dim and one document frequency per item")
    raw = np.zeros((n_items, cf_dim), dtype=np.float32)
    variance = 0.0
    if np.any(cf_matrix.data):
        # Small fixtures may have fewer available singular directions than cf_dim.
        svd = TruncatedSVD(n_components=min(cf_dim, n_items), random_state=seed)
        svd.fit(cf_matrix)
        scales = np.sqrt(np.maximum(svd.singular_values_, 0.0))
        raw[:, : len(scales)] = svd.components_.T * scales[None, :]
        variance = float(svd.explained_variance_ratio_.sum())
    raw[df == 0] = 0
    return l2_normalize(raw), {
        "cf_dim": cf_dim,
        "cf_coverage_rate": float((df > 0).mean()),
        "num_covered_items": int((df > 0).sum()),
        "num_active_users": int(np.count_nonzero(np.diff(cf_matrix.indptr))),
        "nnz": int(cf_matrix.nnz),
        "explained_variance_ratio_sum": variance,
    }


def build_v3_embedding_variants(
    item_emb: np.ndarray, cf_vectors: np.ndarray, cf_weight: float = 0.5
) -> tuple[np.ndarray, np.ndarray]:
    if (
        not 0 <= cf_weight <= 1
        or item_emb.ndim != 2
        or cf_vectors.ndim != 2
        or len(item_emb) != len(cf_vectors)
    ):
        raise ValueError("Expected aligned embedding matrices and cf_weight in [0, 1]")
    mean = item_emb.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)
    text = l2_normalize(item_emb.astype(np.float32) - mean)
    cf = cf_vectors.astype(np.float32)
    control = np.concatenate([text, np.zeros_like(cf)], axis=1)
    fusion = np.concatenate(
        [math.sqrt(1 - cf_weight) * text, math.sqrt(cf_weight) * cf], axis=1
    )
    return l2_normalize(control), l2_normalize(fusion)
