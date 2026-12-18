"""Offline CPU checks for Stage 1 artifacts and strict event-prefix histories."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest

from src.data.kuairec import (
    UserSequenceStore,
    build_item_text,
    prepare_kuairec,
    resolve_kuairec_file,
    safe_read_csv,
)
from src.utils.io import load_config, load_json

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/kuairec.yaml"
CLI = ROOT / "scripts/01_prepare_data.py"
COLUMNS = ["user_id", "video_id", "timestamp", "watch_ratio"]
SAMPLE_SCHEMA = {
    "sample_id": "int64",
    "user_idx": "int32",
    "raw_user_id": "int64",
    "target_pos": "int32",
    "target_item_idx": "int32",
}


@pytest.fixture
def work_dir() -> Iterator[Path]:
    # Keep each test independent of shared pytest temp directories on Windows.
    with TemporaryDirectory(prefix="glass-") as directory:
        yield Path(directory)


@pytest.fixture
def raw(work_dir: Path) -> Path:
    root = work_dir / "raw"
    folder = root / "KuaiRec 2.0" / "data"
    folder.mkdir(parents=True)
    rows = []
    for uid, length in [(42, 70), (3, 64), (10, 65)]:
        # Reverse chronology, including a tie whose input order must survive.
        rows.extend((uid, 1000 * uid + i, i if i != 1 else 0, 1.1) for i in reversed(range(length)))
        rows.extend([(uid, 7, 4, 1.0), (uid, 8, 5, 0.4), (uid, 9, None, 2.0), (uid, None, 6, 2.0)])
    events = pd.DataFrame(rows, columns=COLUMNS).astype({"video_id": "Int64"})
    events.to_csv(folder / "big_matrix.csv", index=False, encoding="utf-8")
    (folder / "item_categories.csv").write_text(
        'video_id,feat\n10000,"[1, 2]"\n10000,[3]\n99,[8]\n', encoding="utf-8"
    )
    # The real caption file also contains unquoted line breaks with no valid ID.
    (root / "kuairec_caption_category.csv").write_text(
        "video_id,first_level_category_name,topic_tag,manual_cover_text,caption\n"
        '10000,萌宠,猫咪, UNKNOWN ,"  你好, ""世界""\n 视频 "\n'
        "10000,重复,,,忽略\n42000,音乐,,,片段\n！” caption fragment,结束\n"
        "999999,仅文案,,,忽略\n",
        encoding="utf-8",
    )
    return root


def test_kuairec_end_to_end_and_zero_leakage(raw: Path, work_dir: Path) -> None:
    cfg = load_config(CONFIG, cli_overrides={"data": {"min_user_seq_len": 65}})
    data = cfg["data"]
    stats = prepare_kuairec(raw, work_dir, cfg)
    stage = work_dir / "stage1"
    assert {p.name for p in stage.iterdir()} == {
        "item_meta.parquet",
        "user_sequences.npz",
        "train_samples.parquet",
        "val_samples.parquet",
        "test_samples.parquet",
        "stats.json",
    }
    assert stats == load_json(stage / "stats.json")
    assert stats["config_data"] == data
    assert stats["num_users"] == 2
    assert (stats["num_train"], stats["num_val"], stats["num_test"]) == (16, 2, 2)
    assert (stats["min_seq_len"], stats["max_seq_len"], stats["effective_min_len"]) == (65, 70, 65)
    assert stats["avg_historical_seq_len"] == 66.5
    assert stats["threshold_diagnostics"]["60"] == {
        "num_users": 3,
        "avg_hist_len": pytest.approx(196 / 3),
    }

    items = pd.read_parquet(stage / "item_meta.parquet")
    assert list(items) == ["item_idx", "raw_item_id", "item_text"]
    assert items.item_idx.dtype == np.int32 and items.raw_item_id.dtype == np.int64
    assert items.item_text.map(type).eq(str).all()
    assert stats["num_items"] == len(items) == 70 + 64 + 65 + 4
    np.testing.assert_array_equal(items.item_idx, np.arange(len(items)))
    assert items.raw_item_id.tolist() == [
        7,
        8,
        9,
        99,
        *range(3000, 3064),
        *range(10000, 10065),
        *range(42000, 42070),
    ]
    text = items.set_index("raw_item_id").item_text
    assert text[10000] == '类目：萌宠；标签：猫咪；类目ID：[1, 2]；文案：你好, "世界" 视频'
    assert text[99] == "类目ID：[8]"
    assert text[7] == "未知类别短视频"

    store = UserSequenceStore.load(stage / "user_sequences.npz")
    assert store.num_users == 2
    assert store.offsets.dtype == store.raw_user_ids.dtype == np.int64
    assert store.items.dtype == np.int32
    np.testing.assert_array_equal(store.offsets, [0, 65, 135])
    np.testing.assert_array_equal(store.raw_user_ids, [10, 42])
    splits = {}
    for split in ("train", "val", "test"):
        frame = pd.read_parquet(stage / f"{split}_samples.parquet")
        assert list(frame) == list(SAMPLE_SCHEMA)
        assert frame.dtypes.astype(str).to_dict() == SAMPLE_SCHEMA
        assert frame.sample_id.tolist() == list(range(len(frame)))
        assert set(frame.user_idx) == {0, 1}
        splits[split] = frame
        for sample in frame.itertuples():
            full = store.get_full_seq(sample.user_idx)
            assert sample.raw_user_id == store.raw_user_ids[sample.user_idx]
            long, short = store.get_history(
                sample.user_idx, sample.target_pos, data["short_seq_len"]
            )
            assert len(short) == data["short_seq_len"]
            assert len(long) >= data["min_long_seq_len"]
            np.testing.assert_array_equal(np.concatenate([long, short]), full[: sample.target_pos])
            assert full[sample.target_pos] == sample.target_item_idx

    for user_idx, (uid, n) in enumerate([(10, 65), (42, 70)]):
        seq = store.get_full_seq(user_idx)
        expected = 1000 * uid + np.array([1, 0, *range(2, n)])
        np.testing.assert_array_equal(items.raw_item_id.to_numpy()[seq], expected)
        positions = {
            key: frame.loc[frame.user_idx == user_idx, "target_pos"].tolist()
            for key, frame in splits.items()
        }
        assert positions == {"train": list(range(n - 10, n - 2)), "val": [n - 2], "test": [n - 1]}
        assert max(positions["train"]) < positions["val"][0] < positions["test"][0]


def test_user_sequence_store_bounds(work_dir: Path) -> None:
    store = UserSequenceStore.from_sequences([[1, 2, 3], [], [4, 5]])
    path = work_dir / "store.npz"
    store.save(path)
    store = UserSequenceStore.load(path)
    assert store.raw_user_ids is None
    for user in (-1, store.num_users):
        with pytest.raises(ValueError, match="user_idx"):
            store.get_history(user, 1)
    for pos in (0, -1, 3):
        with pytest.raises(ValueError, match="target_pos"):
            store.get_history(0, pos)
    with pytest.raises(ValueError, match="short_seq_len"):
        store.get_history(0, 1, -1)
    long, short = store.get_history(0, 2)
    assert not long.size and short.tolist() == [1, 2]
    assert store.get_full_seq(1).size == 0
    assert store.get_full_seq(2).tolist() == [4, 5]


def test_cli_01_prepare_data(raw: Path, work_dir: Path) -> None:
    output = work_dir / "new artifacts"
    command = [
        sys.executable,
        "-X",
        "utf8",
        str(CLI),
        "--raw-dir",
        str(raw),
        "--artifact-dir",
        str(output),
        "--min-user-seq-len",
        "60",
        "--train-stride",
        "2",
    ]
    result = subprocess.run(
        command, cwd=work_dir, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    assert "train/val/test = 8/1/1" in result.stdout
    stage = output / "stage1"
    stats = load_json(stage / "stats.json")
    assert stats["effective_min_len"] == 68
    assert stats["config_data"]["min_user_seq_len"] == 60
    assert stats["num_users"] == 1
    train = pd.read_parquet(stage / "train_samples.parquet")
    assert train.target_pos.tolist() == list(range(53, 68, 2))


def test_probe_only(raw: Path, work_dir: Path) -> None:
    output = work_dir / "absent"
    diagnostics = prepare_kuairec(raw, output, load_config(CONFIG), probe_only=True)
    assert not output.exists()
    assert list(diagnostics) == ["60", "100", "200", "300", "400", "500", "600", "700"]
    assert diagnostics["60"]["num_users"] == 3
    assert diagnostics["100"] == {"num_users": 0, "avg_hist_len": 0.0}

    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(CLI),
            "--config",
            str(CONFIG),
            "--raw-dir",
            str(raw),
            "--artifact-dir",
            str(output),
            "--probe-only",
        ],
        check=True,
        capture_output=True,
        encoding="utf-8",
    )
    assert "Avg history length" in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("dedup", [True, False])
def test_stride_boundary_and_repeats(work_dir: Path, dedup: bool) -> None:
    rows = [
        (uid, item, i, 2) for uid in (1, 2) for i, item in enumerate([1, 1, 2, 1, 3, 4, 5, 6, 1])
    ]
    pd.DataFrame(rows, columns=COLUMNS).to_csv(
        work_dir / "big_matrix.csv", index=False, encoding="utf-8"
    )
    cfg = load_config(
        CONFIG,
        cli_overrides={
            "data": {
                "dedup_consecutive": dedup,
                "short_seq_len": 2,
                "min_long_seq_len": 1,
                "num_train_samples_per_user": 2,
                "min_user_seq_len": 1,
                "train_stride": 2,
            }
        },
    )
    stats = prepare_kuairec(work_dir, work_dir, cfg)
    assert stats["effective_min_len"] == 8
    stage = work_dir / "stage1"
    store = UserSequenceStore.load(stage / "user_sequences.npz")
    train = pd.read_parquet(stage / "train_samples.parquet")
    for user in (0, 1):
        expected = [0, 1, 0, 2, 3, 4, 5, 0]
        if not dedup:
            expected.insert(0, 0)
        assert store.get_full_seq(user).tolist() == expected
        assert train[train.user_idx == user].target_pos.tolist() == ([3, 5] if dedup else [4, 6])


def test_csv_fallback_and_text(work_dir: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = work_dir / "items.csv"
    path.write_text('video_id,caption\n1,ok\n2,"unterminated', encoding="utf-8")
    frame = safe_read_csv(path, ["video_id", "caption", "missing"])
    assert frame.to_dict("records") == [{"video_id": 1, "caption": "ok"}]
    assert "Retrying" in caplog.text
    path.write_bytes(b"video_id,caption\n3,bad\xff\n")
    assert safe_read_csv(path).caption.tolist() == ["bad\ufffd"]
    assert (
        build_item_text({"caption": np.nan, "topic_tag": "nan", "feat": None}) == "未知类别短视频"
    )
    row = pd.Series(
        {
            "first_level_category_name": "宠物",
            "second_level_category_name": " UNKNOWN ",
            "third_level_category_name": "猫",
            "topic_tag": "小猫",
            "video_tag_name": "英短",
            "feat": "[8]",
            "manual_cover_text": " 封面 ",
            "caption": "早\t 安",
        }
    )
    assert (
        build_item_text(row)
        == "类目：宠物 - 猫；标签：小猫 英短；类目ID：[8]；封面：封面；文案：早 安"
    )


def test_required_input_and_stride(work_dir: Path) -> None:
    cfg = load_config(CONFIG)
    with pytest.raises(FileNotFoundError, match="big_matrix.csv"):
        prepare_kuairec(work_dir, work_dir, cfg)
    nested = work_dir / "other" / "big_matrix.csv"
    nested.parent.mkdir()
    nested.write_text("user_id,video_id\n1,2\n", encoding="utf-8")
    assert resolve_kuairec_file(work_dir, nested.name) == nested
    with pytest.raises(ValueError, match="timestamp"):
        prepare_kuairec(work_dir, work_dir, cfg)
    cfg["data"]["train_stride"] = 0
    with pytest.raises(ValueError, match="train_stride"):
        prepare_kuairec(work_dir, work_dir, cfg)


def test_colab_notebook_valid_json() -> None:
    path = ROOT / "notebooks/run_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] >= 4
    assert len(notebook["cells"]) >= 5
    for cell in notebook["cells"]:
        assert cell["cell_type"] in ("code", "markdown")
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), str(path), "exec")
