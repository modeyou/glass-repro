"""Prepare KuaiRec event sequences and strictly prefix-based prediction targets."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir, save_json

logger = logging.getLogger(__name__)
THRESHOLDS = (60, 100, 200, 300, 400, 500, 600, 700)
CATEGORY_FIELDS = (
    "first_level_category_name",
    "second_level_category_name",
    "third_level_category_name",
)
TAG_FIELDS = ("topic_tag", "video_tag_name")


def resolve_kuairec_file(raw_dir: str | Path, filename: str) -> Path | None:
    root = Path(raw_dir)
    for folder in (".", "data", "KuaiRec 2.0/data", "KuaiRec/data"):
        path = root / folder / filename
        if path.is_file():
            return path
    return next((p for p in sorted(root.rglob(filename)) if p.is_file()), None)


def safe_read_csv(
    path: str | Path, usecols: list[str] | None = None, **kwargs: Any
) -> pd.DataFrame:
    """Project available fields, retrying both header and data on malformed CSV."""
    options = {"encoding": "utf-8", "engine": "c", **kwargs}

    def read() -> pd.DataFrame:
        header = pd.read_csv(path, **{**options, "nrows": 0}).columns
        columns = None if usecols is None else [c for c in usecols if c in header]
        return pd.read_csv(path, usecols=columns, **options)

    try:
        return read()
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.warning("%s: %s. Retrying with Python parser, skipping bad lines.", path, exc)
        options.update(
            engine="python", on_bad_lines="skip", encoding="utf-8", encoding_errors="replace"
        )
        return read()


def build_item_text(row: dict | pd.Series) -> str:
    def clean(key: str) -> str:
        value = row.get(key)
        if pd.api.types.is_scalar(value) and pd.isna(value):
            return ""
        text = " ".join(str(value).split())
        return "" if text.lower() in ("unknown", "nan") else text

    sections = (
        ("类目", " - ".join(filter(None, map(clean, CATEGORY_FIELDS)))),
        ("标签", " ".join(filter(None, map(clean, TAG_FIELDS)))),
        ("类目ID", clean("feat")),
        ("封面", clean("manual_cover_text")),
        ("文案", clean("caption")),
    )
    return "；".join(f"{label}：{text}" for label, text in sections if text) or "未知类别短视频"


@dataclass
class UserSequenceStore:
    offsets: np.ndarray
    items: np.ndarray
    raw_user_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.offsets = np.asarray(self.offsets, dtype=np.int64)
        self.items = np.asarray(self.items, dtype=np.int32)
        if (
            self.offsets.ndim != 1
            or not self.offsets.size
            or self.offsets[0] != 0
            or self.items.ndim != 1
            or self.offsets[-1] != self.items.size
            or np.any(self.offsets[1:] < self.offsets[:-1])
        ):
            raise ValueError("Invalid CSR sequence offsets or items")
        if self.raw_user_ids is not None:
            self.raw_user_ids = np.asarray(self.raw_user_ids, dtype=np.int64)
            if self.raw_user_ids.shape != (self.num_users,):
                raise ValueError("Expected one raw_user_id per sequence")

    @classmethod
    def from_sequences(
        cls,
        sequences: list[np.ndarray | list[int]],
        raw_user_ids: np.ndarray | list[int] | None = None,
    ) -> "UserSequenceStore":
        offsets = np.zeros(len(sequences) + 1, dtype=np.int64)
        np.cumsum([len(seq) for seq in sequences], out=offsets[1:])
        arrays = [np.asarray(seq, dtype=np.int32) for seq in sequences]
        items = np.concatenate(arrays) if arrays else np.empty(0, dtype=np.int32)
        return cls(offsets, items, raw_user_ids)

    def save(self, path: str | Path) -> None:
        arrays = {"offsets": self.offsets, "items": self.items}
        if self.raw_user_ids is not None:
            arrays["raw_user_ids"] = self.raw_user_ids
        with Path(path).open("wb") as stream:
            np.savez_compressed(stream, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "UserSequenceStore":
        with np.load(path, allow_pickle=False) as data:
            return cls(data["offsets"], data["items"], data.get("raw_user_ids"))

    @property
    def num_users(self) -> int:
        return len(self.offsets) - 1

    def get_full_seq(self, user_idx: int) -> np.ndarray:
        if not 0 <= user_idx < self.num_users:
            raise ValueError(f"Invalid user_idx: {user_idx}")
        return self.items[self.offsets[user_idx] : self.offsets[user_idx + 1]]

    def get_history(
        self, user_idx: int, target_pos: int, short_seq_len: int = 50
    ) -> tuple[np.ndarray, np.ndarray]:
        seq = self.get_full_seq(user_idx)
        if not 0 < target_pos < len(seq):
            raise ValueError(f"Invalid target_pos: {target_pos} for sequence length {len(seq)}")
        if short_seq_len < 0:
            raise ValueError("short_seq_len must be nonnegative")
        long_end = max(0, target_pos - short_seq_len)
        return seq[:long_end], seq[long_end:target_pos]


def _read_items(raw_dir: Path, video_ids: pd.Series) -> pd.DataFrame:
    universe = pd.Index(video_ids.dropna().unique(), dtype="int64")
    tables = []
    for filename, fields in (
        ("item_categories.csv", ["feat"]),
        (
            "kuairec_caption_category.csv",
            [*CATEGORY_FIELDS, *TAG_FIELDS, "manual_cover_text", "caption"],
        ),
    ):
        path = resolve_kuairec_file(raw_dir, filename)
        if path is None:
            continue
        table = safe_read_csv(path, ["video_id", *fields], dtype={"video_id": "string"})
        if "video_id" not in table:
            raise ValueError(f"{path} is missing video_id")
        # Unquoted newlines in the published captions produce orphan text rows
        # that both CSV engines accept as records. Never join them as video IDs.
        ids = table["video_id"].str.strip()
        valid = ids.str.fullmatch(r"[+-]?[0-9]+", na=False)
        if not valid.all():
            logger.warning("%s: ignoring %d rows without integer video_id", path, (~valid).sum())
        table = table.loc[valid].copy()
        table["video_id"] = ids[valid].astype("int64")
        table = table.drop_duplicates("video_id").set_index("video_id")
        if filename == "item_categories.csv":
            universe = universe.union(table.index)
        tables.append(table)

    items = pd.DataFrame(index=universe.sort_values())
    for table in tables:
        items = items.join(table)
    items["raw_item_id"] = items.index.astype("int64")
    items["item_idx"] = np.arange(len(items), dtype=np.int32)
    items["item_text"] = [build_item_text(row) for row in items.to_dict("records")]
    return items[["item_idx", "raw_item_id", "item_text"]].reset_index(drop=True)


def _read_events(raw_dir: Path, data: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    path = resolve_kuairec_file(raw_dir, "big_matrix.csv")
    if path is None:
        raise FileNotFoundError(f"Required big_matrix.csv not found under {raw_dir}")
    columns = ["user_id", "video_id", "timestamp", "watch_ratio"]
    events = safe_read_csv(
        path,
        columns,
        dtype={
            "user_id": "int64",
            "video_id": "Int64",
            "timestamp": "float64",
            "watch_ratio": "float64",
        },
    )
    missing = set(columns).difference(events.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")

    # Even videos with no positive interactions belong to the retrieval corpus.
    items = _read_items(raw_dir, events["video_id"])
    keep = (
        (events["watch_ratio"] > data["watch_ratio_threshold"])
        & events["timestamp"].notna()
        & events["video_id"].notna()
    )
    events = events.loc[keep, ["user_id", "timestamp", "video_id"]].copy()
    index = pd.Index(items["raw_item_id"])
    events["item_idx"] = index.get_indexer(events.pop("video_id").astype("int64")).astype("int32")
    events = events.sort_values(["user_id", "timestamp"], kind="mergesort", ignore_index=True)
    if data["dedup_consecutive"]:
        repeated = events.groupby("user_id", sort=False)["item_idx"].shift() == events["item_idx"]
        events = events.loc[~repeated]
    return items, events


def _diagnostics(lengths: pd.Series) -> dict:
    diagnostics = {}
    logger.info("Min length | Users | Avg history length")
    for threshold in THRESHOLDS:
        selected = lengths[lengths >= threshold]
        average = float(selected.mean() - 1) if len(selected) else 0.0
        diagnostics[str(threshold)] = {"num_users": len(selected), "avg_hist_len": average}
        logger.info("%10d | %5d | %.2f", threshold, len(selected), average)
    return diagnostics


def _samples(store: UserSequenceStore, distances: np.ndarray) -> pd.DataFrame:
    """Distances count backwards from the exclusive sequence end."""
    users = np.repeat(np.arange(store.num_users, dtype=np.int32), len(distances))
    positions = (np.diff(store.offsets)[:, None] - distances).ravel()
    return pd.DataFrame(
        {
            "sample_id": np.arange(len(users), dtype=np.int64),
            "user_idx": users,
            "raw_user_id": store.raw_user_ids[users],
            "target_pos": positions.astype(np.int32),
            "target_item_idx": store.items[store.offsets[users] + positions],
        }
    )


def prepare_kuairec(
    raw_dir: str | Path, output_dir: str | Path, cfg: dict, probe_only: bool = False
) -> dict:
    data = cfg["data"]
    for key in (
        "short_seq_len",
        "min_long_seq_len",
        "min_user_seq_len",
        "num_train_samples_per_user",
        "train_stride",
    ):
        minimum = 0 if key in ("min_long_seq_len", "min_user_seq_len") else 1
        if type(data[key]) is not int or data[key] < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    num_train = data["num_train_samples_per_user"]
    stride = data["train_stride"]
    span_needed = data["short_seq_len"] + data["min_long_seq_len"] + (num_train - 1) * stride + 3
    effective_min_len = max(data["min_user_seq_len"], span_needed)

    items, events = _read_events(Path(raw_dir), data)
    groups = events.groupby("user_id", sort=True)["item_idx"]
    lengths = groups.size()
    diagnostics = _diagnostics(lengths)
    if probe_only:
        return diagnostics

    retained = lengths[lengths >= effective_min_len]
    if retained.empty:
        raise ValueError(f"No users have at least {effective_min_len} valid events")
    sequences = [seq.to_numpy() for uid, seq in groups if uid in retained.index]
    store = UserSequenceStore.from_sequences(sequences, retained.index.to_numpy())
    stage = ensure_dir(Path(output_dir) / "stage1")
    items.to_parquet(stage / "item_meta.parquet", index=False)
    store.save(stage / "user_sequences.npz")
    stats = {
        "num_users": store.num_users,
        "num_items": len(items),
        "avg_historical_seq_len": float(retained.mean() - 1),
        "min_seq_len": int(retained.min()),
        "max_seq_len": int(retained.max()),
        "effective_min_len": effective_min_len,
        "threshold_diagnostics": diagnostics,
        "config_data": data,
    }
    for split, distances in (
        ("train", 3 + stride * np.arange(num_train - 1, -1, -1)),
        ("val", np.array([2])),
        ("test", np.array([1])),
    ):
        samples = _samples(store, distances)
        samples.to_parquet(stage / f"{split}_samples.parquet", index=False)
        stats[f"num_{split}"] = len(samples)
    save_json(stats, stage / "stats.json")
    return stats
