"""Single-target ranking at the SID and item levels."""

import math
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

EXPANSION_STRATEGIES = ("bucket_all", "round_robin", "joint_posterior")


def load_train_item_counts(stage1_dir: Path, num_items: int) -> np.ndarray:
    frame = pd.read_parquet(
        stage1_dir / "train_samples.parquet", columns=["target_item_idx"]
    )
    targets = frame["target_item_idx"].to_numpy()
    if targets.dtype.kind not in "iu" or np.any((targets < 0) | (targets >= num_items)):
        raise ValueError("Training target outside the embedding matrix")
    return np.bincount(targets.astype(np.int64), minlength=num_items)


def _per_sample(hits: np.ndarray, level: str, topk_list) -> dict[str, np.ndarray]:
    if hits.ndim != 2 or 0 in hits.shape:
        raise ValueError("Ranking metrics require a nonempty batch and prediction list")
    # Only the first hit contributes, even if a prediction is repeated.
    ranks = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    metrics = {}
    for k in topk_list:
        found = ranks <= k
        metrics[f"{level}_Recall@{k}"] = found.astype(np.float64)
        metrics[f"{level}_NDCG@{k}"] = found / np.log2(ranks + 1)
    return metrics


def compute_sid_metrics(
    preds: np.ndarray,
    targets: np.ndarray,
    topk_list=(1, 3, 5, 10, 20),
    valid_sids: set[tuple[int, int, int]] | None = None,
) -> dict:
    if preds.ndim != 3 or preds.shape[2] != 3 or targets.shape != (len(preds), 3):
        raise ValueError("Expected SID predictions (N, K, 3) and targets (N, 3)")
    match = preds == targets[:, None, :]
    arrays = _per_sample(match.all(axis=2), "sid", topk_list)
    metrics = {k: float(v.mean()) for k, v in arrays.items()}
    p1, p12, p123 = match[:, 0].cumprod(axis=1).mean(axis=0).tolist()
    metrics.update(
        P_1=p1,
        P_1_2=p12,
        P_1_2_3=p123,
        P_2_given_1=p12 / p1 if p1 else 0.0,
        P_3_given_12=p123 / p12 if p12 else 0.0,
    )
    if valid_sids is not None:
        triplets = preds.reshape(-1, 3)
        invalid = sum(tuple(row) not in valid_sids for row in triplets.tolist())
        metrics["invalid_sid_rate"] = invalid / len(triplets)
    return metrics


def _key(sid):
    return "-".join(map(str, sid))


def _bucket_order(buckets, round_robin):
    seen = set()
    if not round_robin:
        for bucket in buckets:
            for item in bucket:
                if item not in seen:
                    seen.add(item)
                    yield item
        return
    depth = 0
    while True:
        before = len(seen)
        for bucket in buckets:
            if depth < len(bucket) and bucket[depth] not in seen:
                seen.add(bucket[depth])
                yield bucket[depth]
        if len(seen) == before:
            return
        depth += 1


def expand_sids_to_items(
    preds: np.ndarray,
    sid_to_items: dict[str, list[int]],
    max_k: int = 20,
    strategy: str = "bucket_all",
    beam_scores: np.ndarray | None = None,
    item_counts: np.ndarray | None = None,
) -> np.ndarray:
    """Expand finite beams, retaining the first occurrence of each ranked item."""
    if strategy not in EXPANSION_STRATEGIES or max_k < 1:
        raise ValueError("Invalid expansion strategy or max_k")
    if beam_scores is not None and beam_scores.shape != preds.shape[:2]:
        raise ValueError("Expected beam_scores of shape (N, K)")
    if strategy == "joint_posterior":
        if beam_scores is None or item_counts is None:
            raise ValueError("joint_posterior requires beam_scores and item_counts")
        counts = np.asarray(item_counts)
        if (
            counts.ndim != 1
            or counts.dtype.kind not in "iuf"
            or not np.isfinite(counts).all()
            or (counts < 0).any()
        ):
            raise ValueError("Expected finite nonnegative item_counts")
        counts = counts.tolist()
        priors = {}
    items = np.full((len(preds), max_k), -1, dtype=np.int64)
    for i, beams in enumerate(preds.tolist()):
        live = {}
        for rank, sid in enumerate(beams):
            score = float(beam_scores[i, rank]) if beam_scores is not None else 0.0
            if math.isfinite(score):
                key = _key(sid)
                if key not in live or score > live[key][0]:
                    live[key] = (score, rank)
        if strategy == "joint_posterior":
            best = {}
            for key, (score, rank) in live.items():
                if key not in priors:
                    bucket = sid_to_items.get(key, ())
                    if any(j < 0 or j >= len(counts) for j in bucket):
                        raise ValueError("SID bucket outside item_counts")
                    denom = float(sum(counts[j] for j in bucket) + len(bucket))
                    priors[key] = [
                        (item, math.log((float(counts[item]) + 1.0) / denom))
                        for item in bucket
                    ]
                for pos, (item, prior) in enumerate(priors[key]):
                    candidate = (-(score + prior), rank, pos, item)
                    if item not in best or candidate < best[item]:
                        best[item] = candidate
            ranked = sorted(best, key=best.get)[:max_k]
        else:
            buckets = [sid_to_items[key] for key in live if key in sid_to_items]
            ranked = list(
                islice(_bucket_order(buckets, strategy == "round_robin"), max_k)
            )
        items[i, : len(ranked)] = ranked
    return items


def per_user_item_metrics(
    pred_items: np.ndarray,
    target_items: np.ndarray,
    topk_list=(5, 10, 20),
) -> dict[str, np.ndarray]:
    if pred_items.ndim != 2 or target_items.shape != (len(pred_items),):
        raise ValueError("Expected item predictions (N, K) and targets (N,)")
    hits = (pred_items != -1) & (pred_items == target_items[:, None])
    return _per_sample(hits, "item", topk_list)


def compute_item_metrics(
    pred_items: np.ndarray, target_items: np.ndarray, topk_list=(1, 3, 5, 10, 20)
) -> dict:
    arrays = per_user_item_metrics(pred_items, target_items, topk_list)
    return {key: float(values.mean()) for key, values in arrays.items()}


def paired_bootstrap_ci(
    values_a: np.ndarray, values_b: np.ndarray, n_boot: int = 2000, seed: int = 2025
) -> dict[str, float]:
    """Percentile interval, bootstrap standard error and two-sided sign-tail p."""
    a, b = (np.asarray(x, dtype=np.float64) for x in (values_a, values_b))
    if a.ndim != 1 or a.shape != b.shape or not len(a) or n_boot < 2:
        raise ValueError("Expected paired nonempty vectors and at least two resamples")
    delta = a - b
    if not np.isfinite(delta).all():
        raise ValueError("Non-finite paired differences")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    # Bound scratch memory for full validation/test cohorts.
    for start in range(0, n_boot, 64):
        chunk = means[start : start + 64]
        indices = rng.integers(len(a), size=(len(chunk), len(a)))
        chunk[:] = delta[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return {
        "n": len(a),
        "mean_a": float(a.mean()),
        "mean_b": float(b.mean()),
        "diff": float(delta.mean()),
        "se_diff": float(means.std(ddof=1)),
        "ci_low": float(low),
        "ci_high": float(high),
        "p_value_two_sided": min(1.0, float(p)),
    }


def analyze_expansion_loss(
    preds: np.ndarray,
    pred_items: np.ndarray,
    target_sids: np.ndarray,
    target_items: np.ndarray,
    sid_to_items: dict[str, list[int]],
    max_k: int = 20,
) -> dict[str, float]:
    """Account separately for gains from posterior reranking beyond SID rank k."""
    if max_k < 1 or not len(preds) or not preds.shape[1]:
        raise ValueError("Expected positive max_k and nonempty predictions")
    top = preds[:, :max_k]
    ranked = pred_items[:, :max_k]
    sid_hit = (top == target_sids[:, None]).all(2).any(1)
    item_hit = (ranked == target_items[:, None]).any(1)
    lost = sid_hit & ~item_hit
    within = distinct = total_size = 0
    for i, beams in enumerate(preds.tolist()):
        selected = set(ranked[i].tolist()) - {-1}
        keys = list(map(_key, beams))
        total_size += sum(len(sid_to_items.get(key, ())) for key in keys[:max_k])
        distinct += sum(
            not selected.isdisjoint(sid_to_items.get(key, ())) for key in set(keys)
        )
        if lost[i]:
            within += not selected.isdisjoint(
                sid_to_items.get(_key(target_sids[i]), ())
            )
    n, total = len(preds), int(lost.sum())
    return {
        "sid_hits": int(sid_hit.sum()),
        "item_hits": int(item_hit.sum()),
        "lost_total": total,
        "lost_within_bucket": within,
        "lost_crowded_out": total - within,
        "gained_outside_top_k": int((item_hit & ~sid_hit).sum()),
        "sid_recall_at_k": float(sid_hit.mean()),
        "item_recall_at_k": float(item_hit.mean()),
        "recall_loss": float(sid_hit.mean() - item_hit.mean()),
        "avg_predicted_bucket_size": total_size / (n * top.shape[1]),
        "avg_distinct_sids_in_top_k": distinct / n,
    }
