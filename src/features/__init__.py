"""Shared prefix boundaries for offline long-term history features."""

from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import pandas as pd

from src.data.kuairec import UserSequenceStore


def iter_user_prefixes(
    store: UserSequenceStore,
    samples_by_split: dict[str, pd.DataFrame],
    short_seq_len: int,
    num_items: int,
) -> Iterator[tuple[np.ndarray, list[tuple[int, str, int]]]]:
    """Yield only usable history and sorted (exclusive end, split, row) snapshots."""
    if short_seq_len < 0:
        raise ValueError("short_seq_len must be nonnegative")
    requests = defaultdict(list)
    for split, frame in samples_by_split.items():
        if not len(frame):
            continue
        # The on-disk features align with row positions, not pandas index labels.
        for row, (user, pos) in enumerate(zip(frame["user_idx"], frame["target_pos"])):
            requests[user].append((pos, split, row))

    for user, targets in requests.items():
        seq = store.get_full_seq(user)
        targets.sort()
        if targets[0][0] <= 0 or targets[-1][0] >= len(seq):
            raise ValueError(f"Invalid target_pos for user_idx {user}")
        snapshots = [(max(0, pos - short_seq_len), split, row) for pos, split, row in targets]
        prefix = seq[: snapshots[-1][0]]
        if np.any((prefix < 0) | (prefix >= num_items)):
            raise ValueError(f"History item out of bounds for user_idx {user}")
        yield prefix, snapshots
