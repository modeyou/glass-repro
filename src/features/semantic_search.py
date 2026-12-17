"""Semantic history search with optional sparse-bucket neighbor augmentation."""

import numpy as np
import pandas as pd

from src.data.kuairec import UserSequenceStore
from src.features import iter_user_prefixes
from src.tokenizer.embedder import l2_normalize


def compute_code_sim_and_neighbors(
    vectors: np.ndarray, top_k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    if top_k < 0 or vectors.ndim != 2 or not 0 < len(vectors) <= np.iinfo(np.int16).max + 1:
        raise ValueError("Expected nonnegative top_k and a nonempty int16-indexable codebook")
    normalized = l2_normalize(vectors)
    sim = np.clip(normalized @ normalized.T, -1.0, 1.0)
    np.fill_diagonal(sim, -np.inf)
    k = min(top_k, len(vectors) - 1)
    # Stable order breaks cosine ties by ascending code ID.
    neighbors = np.argsort(-sim, axis=1, kind="stable")[:, :k]
    return sim, neighbors.astype(np.int16)


def build_shs_features(
    store: UserSequenceStore,
    samples_by_split: dict[str, pd.DataFrame],
    item_to_sid_raw: np.ndarray,
    item_to_sid_tok: np.ndarray,
    neighbor_table: np.ndarray,
    num_k0: int,
    short_seq_len: int = 50,
    max_retrieval_len: int = 30,
    use_sn: bool = False,
    sn_threshold: int = 10,
) -> tuple[dict[str, np.ndarray], dict]:
    if num_k0 < 1 or max_retrieval_len < 1 or sn_threshold < 0:
        raise ValueError("Invalid codebook size, retrieval length or SN threshold")
    num_items = len(item_to_sid_raw)
    if item_to_sid_raw.shape != item_to_sid_tok.shape or item_to_sid_raw.shape != (
        num_items,
        3,
    ):
        raise ValueError("Expected matching (num_items, 3) raw and token SIDs")
    item_c0 = item_to_sid_raw[:, 0]
    if np.any((item_c0 < 0) | (item_c0 >= num_k0)):
        raise ValueError("Layer-0 code outside the codebook")
    if use_sn and (
        neighbor_table.ndim != 2
        or len(neighbor_table) != num_k0
        or np.any((neighbor_table < 0) | (neighbor_table >= num_k0))
    ):
        raise ValueError("Invalid layer-0 neighbor table")

    width = 3 * max_retrieval_len
    result = {
        split: np.zeros(
            (len(frame), width) if split == "train" else (len(frame), num_k0, width),
            dtype=np.int16,
        )
        for split, frame in samples_by_split.items()
    }
    target_codes = np.empty(0, dtype=item_c0.dtype)
    if "train" in samples_by_split and len(samples_by_split["train"]):
        targets = samples_by_split["train"]["target_item_idx"].to_numpy()
        if np.any((targets < 0) | (targets >= num_items)):
            raise ValueError("Training target_item_idx outside the item catalog")
        target_codes = item_c0[targets]

    def _retrieve_bucket(
        bucket_events: list[list[tuple[int, int]]], c0: int
    ) -> tuple[list[tuple[int, int]], bool]:
        base = bucket_events[c0]
        triggered = use_sn and len(base) < sn_threshold
        if not triggered:
            return base[-max_retrieval_len:], False
        # Augmentation must not change any later query's underlying event history.
        merged = base.copy()
        for neighbor in neighbor_table[c0]:
            merged.extend(bucket_events[neighbor])
            if len(merged) >= sn_threshold:
                break
        merged.sort()
        return merged[-max_retrieval_len:], True

    totals = {
        group: {"queries": 0, "length": 0, "empty": 0, "triggers": 0}
        for group in ("train", "eval")
    }
    for seq, snapshots in iter_user_prefixes(store, samples_by_split, short_seq_len, num_items):
        buckets = [[] for _ in range(num_k0)]
        start = 0
        for end, split, row in snapshots:
            for pos in range(start, end):
                item = seq[pos]
                buckets[item_c0[item]].append((pos, item))
            start = end
            train = split == "train"
            stats = totals["train" if train else "eval"]
            codes = (target_codes[row],) if train else range(num_k0)
            for code in codes:
                events, triggered = _retrieve_bucket(buckets, code)
                stats["queries"] += 1
                stats["length"] += len(events)
                stats["empty"] += not events
                stats["triggers"] += triggered
                if events:
                    dest = result[split][row] if train else result[split][row, code]
                    items = [item for _, item in events]
                    dest[-3 * len(items) :] = item_to_sid_tok[items].ravel()

    report = {}
    for group, stats in totals.items():
        denominator = max(1, stats["queries"])
        report[f"{group}_avg_ret_len"] = stats["length"] / denominator
        report[f"{group}_empty_rate"] = stats["empty"] / denominator
        report[f"{group}_sn_trigger_rate"] = stats["triggers"] / denominator
    return result, report
