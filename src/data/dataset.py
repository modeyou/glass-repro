"""Join Stage 1 targets, frozen item IDs and row-aligned long-term features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from src.data.kuairec import UserSequenceStore


class GlassDataset(Dataset):
    def __init__(
        self,
        stage1_dir: str | Path,
        stage2_dir: str | Path,
        stage3_dir: str | Path,
        split: str,
        short_seq_len: int = 50,
        use_mmap: bool = True,
    ) -> None:
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if short_seq_len < 0:
            raise ValueError("short_seq_len must be nonnegative")
        self.short_seq_len = short_seq_len
        self.store = UserSequenceStore.load(Path(stage1_dir) / "user_sequences.npz")
        columns = ["user_idx", "target_pos", "target_item_idx"]
        frame = pd.read_parquet(Path(stage1_dir) / f"{split}_samples.parquet", columns=columns)
        self.samples = frame[columns].to_numpy(dtype=np.int64)
        mode = "r" if use_mmap else None
        self.item_to_sid_tok = np.load(Path(stage2_dir) / "item_to_sid_tok.npy", mmap_mode=mode)
        self.sidtier = np.load(Path(stage3_dir) / f"{split}_sidtier.npy", mmap_mode=mode)
        filename = "train_sim_tokens.npy" if split == "train" else f"{split}_all_sim_tokens.npy"
        self.sim_tokens = np.load(Path(stage3_dir) / filename, mmap_mode=mode)
        if (
            self.item_to_sid_tok.shape[1:] != (3,)
            or self.sidtier.ndim != 2
            or self.sim_tokens.ndim != (2 if split == "train" else 3)
            or self.sim_tokens.shape[-1] % 3
            or len(self.sidtier) != len(self)
            or len(self.sim_tokens) != len(self)
        ):
            raise ValueError(f"Inconsistent SID or feature shapes for {split}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        user, pos, target = self.samples[idx]
        _, short = self.store.get_history(user, pos, self.short_seq_len)
        history = np.zeros((self.short_seq_len, 3), dtype=np.int64)
        history[self.short_seq_len - len(short) :] = self.item_to_sid_tok[short]
        history_tokens = torch.from_numpy(history.ravel())
        # Copy only the requested rows out of the read-only mappings.
        sim_tokens = torch.tensor(self.sim_tokens[idx], dtype=torch.long)
        return {
            "history_tokens": history_tokens,
            "history_mask": history_tokens.ne(0).long(),
            "sidtier": torch.tensor(self.sidtier[idx], dtype=torch.float32),
            "sim_tokens": sim_tokens,
            "sim_mask": sim_tokens.ne(0).long(),
            "target_tokens": torch.tensor(self.item_to_sid_tok[target], dtype=torch.long),
            "target_item_idx": torch.tensor(target, dtype=torch.long),
        }


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
