"""Single-target ranking at the SID and item levels."""

import numpy as np


def _ranking(hits: np.ndarray, level: str, topk_list) -> dict[str, float]:
    if hits.ndim != 2 or 0 in hits.shape:
        raise ValueError("Ranking metrics require a nonempty batch and prediction list")
    # Only the first hit contributes, even if a prediction is repeated.
    ranks = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, np.inf)
    metrics = {}
    for k in topk_list:
        found = ranks <= k
        metrics[f"{level}_Recall@{k}"] = float(found.mean())
        metrics[f"{level}_NDCG@{k}"] = float((found / np.log2(ranks + 1)).mean())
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
    metrics = _ranking(match.all(axis=2), "sid", topk_list)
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


def expand_sids_to_items(
    preds: np.ndarray,
    sid_to_items: dict[str, list[int]],
    max_k: int = 20,
) -> np.ndarray:
    """Preserve beam order and Stage 2's within-SID training popularity order."""
    items = np.full((len(preds), max_k), -1, dtype=np.int64)
    for i, beams in enumerate(preds.tolist()):
        seen = set()
        for sid in beams:
            if len(seen) == max_k:
                break
            for item in sid_to_items.get("-".join(map(str, sid)), ()):
                if item not in seen:
                    items[i, len(seen)] = item
                    seen.add(item)
                    if len(seen) == max_k:
                        break
    return items


def compute_item_metrics(
    pred_items: np.ndarray,
    target_items: np.ndarray,
    topk_list=(1, 3, 5, 10, 20),
) -> dict:
    if pred_items.ndim != 2 or target_items.shape != (len(pred_items),):
        raise ValueError("Expected item predictions (N, K) and targets (N,)")
    hits = (pred_items != -1) & (pred_items == target_items[:, None])
    return _ranking(hits, "item", topk_list)
