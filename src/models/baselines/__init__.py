"""Baselines sharing Stage 1 targets and zero-based catalog indices."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import Dataset

from src.data.kuairec import UserSequenceStore
from src.models.baselines.dualgr import DualGR
from src.models.baselines.hstu import HSTU
from src.models.baselines.sasrec import SASRec

__all__ = ["HSTU", "DualGR", "IDSeqDataset", "SASRec"]


class IDSeqDataset(Dataset):
    def __init__(self, stage1_dir: str | Path, split: str, max_seq_len: int = 50):
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if max_seq_len < 1:
            raise ValueError("max_seq_len must be positive")
        root = Path(stage1_dir)
        self.max_seq_len = max_seq_len
        self.store = UserSequenceStore.load(root / "user_sequences.npz")
        self.num_items = len(
            pd.read_parquet(root / "item_meta.parquet", columns=["item_idx"])
        )
        columns = ["user_idx", "target_pos", "target_item_idx"]
        frame = pd.read_parquet(root / f"{split}_samples.parquet", columns=columns)
        self.samples = frame[columns].to_numpy(dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        user, pos, target = self.samples[idx]
        _, short = self.store.get_history(user, pos, self.max_seq_len)
        history = np.zeros(self.max_seq_len, dtype=np.int64)
        if len(short):
            history[-len(short) :] = short + 1
        items = torch.from_numpy(history)
        return {
            "history_items": items,
            "history_mask": items.ne(0).long(),
            "target_item_idx": torch.tensor(target, dtype=torch.long),
        }
