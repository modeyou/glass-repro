"""Join Stage 1 targets, frozen item IDs and row-aligned long-term features."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, default_collate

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
        preload: bool = True,
        include_sidtier: bool = True,
        include_sim: bool = True,
        include_sim_gaps: bool = False,
    ) -> None:
        if include_sim_gaps and not include_sim:
            raise ValueError("include_sim_gaps requires include_sim=True")
        if split not in ("train", "val", "test"):
            raise ValueError(f"Unknown split: {split}")
        if short_seq_len < 0:
            raise ValueError("short_seq_len must be nonnegative")
        self.short_seq_len = short_seq_len
        self.store = UserSequenceStore.load(Path(stage1_dir) / "user_sequences.npz")
        columns = ["user_idx", "target_pos", "target_item_idx"]
        frame = pd.read_parquet(
            Path(stage1_dir) / f"{split}_samples.parquet", columns=columns
        )
        self.samples = frame[columns].to_numpy(dtype=np.int64)
        mode = "r" if use_mmap else None
        self.item_to_sid_tok = np.load(
            Path(stage2_dir) / "item_to_sid_tok.npy", mmap_mode=mode
        )
        self.sidtier = (
            np.load(Path(stage3_dir) / f"{split}_sidtier.npy", mmap_mode=mode)
            if include_sidtier
            else None
        )
        prefix = "train_sim" if split == "train" else f"{split}_all_sim"
        self.sim_tokens = (
            np.load(Path(stage3_dir) / f"{prefix}_tokens.npy", mmap_mode=mode)
            if include_sim
            else None
        )
        if (
            self.item_to_sid_tok.shape[1:] != (3,)
            or (
                include_sidtier
                and (self.sidtier.ndim != 2 or len(self.sidtier) != len(self))
            )
            or (
                include_sim
                and (
                    self.sim_tokens.ndim != (2 if split == "train" else 3)
                    or self.sim_tokens.shape[-1] % 3
                    or len(self.sim_tokens) != len(self)
                )
            )
        ):
            raise ValueError(f"Inconsistent SID or feature shapes for {split}")
        self.sim_gaps = None
        self.gap_key = "sim_gaps" if split == "train" else "all_sim_gaps"
        if include_sim_gaps:
            gaps = np.load(Path(stage3_dir) / f"{prefix}_gaps.npy", mmap_mode=mode)
            shape = (*self.sim_tokens.shape[:-1], self.sim_tokens.shape[-1] // 3)
            if gaps.shape != shape or gaps.dtype.kind not in "iu":
                raise ValueError(f"Expected integer SHS gaps of shape {shape} for {split}")
            triplets = self.sim_tokens.reshape(*shape, 3)
            if np.any((gaps < 0) | (gaps > 16)) or np.any(
                (triplets != 0) != (gaps[..., None] != 0)
            ):
                raise ValueError(f"Invalid or misaligned SHS gaps for {split}")
            self.sim_gaps = gaps
        self._ram = self._preload() if preload else None

    def _preload(self) -> dict[str, Tensor]:
        users, positions, targets = self.samples.T
        if np.any((users < 0) | (users >= self.store.num_users)):
            raise ValueError("Invalid user_idx")
        starts = self.store.offsets[users]
        lengths = self.store.offsets[users + 1] - starts
        if np.any((positions <= 0) | (positions >= lengths)):
            raise ValueError("Invalid target_pos")
        if np.any((targets < 0) | (targets >= len(self.item_to_sid_tok))):
            raise ValueError("Invalid target_item_idx")

        # Index the CSR histories in one pass, padding before each user's start.
        relative = positions[:, None] + np.arange(-self.short_seq_len, 0)
        items = self.store.items[starts[:, None] + relative.clip(min=0)]
        history = self.item_to_sid_tok[items]
        history[relative < 0] = 0
        rows = {
            "history_tokens": history.reshape(len(self), self.short_seq_len * 3),
            "target_tokens": self.item_to_sid_tok[targets],
            "target_item_idx": targets,
        }
        if self.sidtier is not None:
            rows["sidtier"] = self.sidtier
        if self.sim_tokens is not None:
            rows["sim_tokens"] = self.sim_tokens
        if self.sim_gaps is not None:
            rows[self.gap_key] = self.sim_gaps
        dtypes = {"target_item_idx": np.int64, "sidtier": np.float32, self.gap_key: np.uint8}
        return {
            key: torch.from_numpy(
                np.array(value, dtype=dtypes.get(key, np.int16), order="C", copy=True)
            )
            for key, value in rows.items()
        }

    def __len__(self) -> int:
        return len(self.samples)

    def _format(self, rows: dict[str, Tensor]) -> dict[str, Tensor]:
        rows["target_tokens"] = rows["target_tokens"].long()
        if self.gap_key in rows:
            rows[self.gap_key] = rows[self.gap_key].long()
        for name in ("history", "sim"):
            key = f"{name}_tokens"
            if key in rows:
                rows[key] = rows[key].long()
                rows[f"{name}_mask"] = rows[key].ne(0).long()
        return rows

    def __getitems__(self, indices: list[int]) -> dict[str, Tensor]:
        if self._ram is None:
            return default_collate([self[i] for i in indices])
        index = torch.as_tensor(indices, dtype=torch.long)
        return self._format(
            {key: value.index_select(0, index) for key, value in self._ram.items()}
        )

    def __getitem__(self, idx: int) -> dict[str, Tensor]:
        if self._ram is not None:
            return self._format({key: value[idx] for key, value in self._ram.items()})
        user, pos, target = self.samples[idx]
        _, short = self.store.get_history(user, pos, self.short_seq_len)
        history = np.zeros((self.short_seq_len, 3), dtype=np.int64)
        history[self.short_seq_len - len(short) :] = self.item_to_sid_tok[short]
        rows = {
            "history_tokens": torch.from_numpy(history.ravel()),
            "target_tokens": torch.tensor(
                self.item_to_sid_tok[target], dtype=torch.long
            ),
            "target_item_idx": torch.tensor(target, dtype=torch.long),
        }
        if self.sidtier is not None:
            rows["sidtier"] = torch.tensor(self.sidtier[idx], dtype=torch.float32)
        if self.sim_tokens is not None:
            rows["sim_tokens"] = torch.tensor(self.sim_tokens[idx], dtype=torch.long)
        if self.sim_gaps is not None:
            rows[self.gap_key] = torch.tensor(self.sim_gaps[idx], dtype=torch.long)
        return self._format(rows)


def _identity_collate(batch):
    return batch


def build_dataloader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 0,
    pin_memory: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        collate_fn=_identity_collate if isinstance(dataset, GlassDataset) else None,
    )
