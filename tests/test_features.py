"""Stage 3 prefix boundaries, semantic retrieval and on-disk dataset contracts."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.dataset import GlassDataset, build_dataloader
from src.data.kuairec import UserSequenceStore
from src.features.semantic_search import (
    build_shs_features,
    compute_code_sim_and_neighbors,
)
from src.features.sid_tier import compute_layer0_prototypes, compute_sidtier_for_splits
from src.tokenizer.vocab import SIDVocab
from src.utils.io import load_config, load_json

ROOT = Path(__file__).resolve().parents[1]
SIZES = [3, 10, 2]
# The middle code uniquely identifies an event in a history of items 0..9.
RAW = np.array(
    [[c, i, i % 2] for i, c in enumerate([1, 0, 1, 1, 2, 0, 1, 0, 2, 0])], dtype=np.int16
)
TOK = SIDVocab(SIZES).encode_raw(RAW)


def samples(store: UserSequenceStore, *rows: tuple[int, int]) -> pd.DataFrame:
    return pd.DataFrame(
        [(u, pos, store.get_full_seq(u)[pos]) for u, pos in rows],
        columns=["user_idx", "target_pos", "target_item_idx"],
    )


def test_prototypes_and_empty_bucket() -> None:
    emb = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    prototypes = compute_layer0_prototypes(emb, np.array([0, 0, 2]), 3)
    assert prototypes.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(prototypes, axis=1), 1, atol=1e-6)
    root = np.sqrt(0.5)
    np.testing.assert_allclose(prototypes, [[root, root], [0, 1], [-1, 0]], atol=1e-6)


def test_incremental_sidtier_matches_prefix_histograms() -> None:
    store = UserSequenceStore.from_sequences([np.arange(10), [3, 2, 2, 0, 4, 1, 1, 5, 7, 8]])
    splits = {
        "test": samples(store, (0, 9), (1, 9)),
        "train": samples(store, (1, 7), (0, 5), (1, 1), (0, 3), (1, 5)),
        "val": samples(store, (1, 8), (0, 8)),
    }
    splits["train"].index = [21, 17, 35, 2, 4]
    # Include exact endpoints, orthogonal pairs and weak positive/negative scores.
    emb = np.array(
        [[1, 0], [-1, 0], [0, 1], [1, 20], [-1, 20], [2, 1], [0, -2], [3, 4], [-2, 1], [1, 3]],
        dtype=np.float32,
    )
    prototypes = np.array([[3, 0], [0, 4], [-2, 1]], dtype=np.float32)
    bins = [-1.0, -0.1, 0.0, 0.1, 1.0]
    result = compute_sidtier_for_splits(store, splits, emb, prototypes, 2, bins)
    unit = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    for split, frame in splits.items():
        assert result[split].shape == (len(frame), 12)
        assert result[split].dtype == np.float32
        for i, row in enumerate(frame.itertuples()):
            prefix = store.get_full_seq(row.user_idx)[: max(0, row.target_pos - 2)]
            actual = result[split][i].reshape(3, 4)
            if not len(prefix):
                assert not actual.any()
                continue
            for k, proto in enumerate(prototypes):
                scores = unit[prefix] @ (proto / np.linalg.norm(proto))
                counts, _ = np.histogram(np.clip(scores, -1, 1), bins=bins)
                np.testing.assert_allclose(actual[k], counts / len(prefix), atol=1e-6)
            np.testing.assert_allclose(actual.sum(axis=1), 1, atol=1e-6)

    store.get_full_seq(0)[3:] = 1
    changed = compute_sidtier_for_splits(
        store, {"train": samples(store, (0, 5))}, emb, prototypes, 2, bins
    )
    np.testing.assert_array_equal(changed["train"][0], result["train"][1])


def test_cosine_neighbor_priority_and_exclusion() -> None:
    vectors = np.array([[5, 0], [3, 4], [-1, 0]], dtype=np.float32)
    sim, neighbors = compute_code_sim_and_neighbors(vectors, top_k=10)
    assert sim.dtype == np.float32 and neighbors.dtype == np.int16
    np.testing.assert_allclose(
        sim, [[-np.inf, 0.6, -1], [0.6, -np.inf, -0.6], [-1, -0.6, -np.inf]]
    )
    np.testing.assert_array_equal(neighbors, [[1, 2], [0, 2], [1, 0]])
    assert compute_code_sim_and_neighbors(vectors[:1])[1].shape == (1, 0)


@pytest.mark.parametrize("use_sn", [False, True])
def test_shs_prefix_priority_threshold_and_truncation(use_sn: bool) -> None:
    store = UserSequenceStore.from_sequences([np.arange(10)])
    splits = {
        "train": samples(store, (0, 7), (0, 1)),
        "val": samples(store, (0, 7)),
        "test": samples(store, (0, 1)),
    }
    neighbors = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int16)
    result, stats = build_shs_features(
        store,
        splits,
        RAW,
        TOK,
        neighbors,
        num_k0=3,
        short_seq_len=2,
        max_retrieval_len=3,
        use_sn=use_sn,
        sn_threshold=3,
    )
    # Only events 0..4 are eligible. Bucket 1 is exactly at the threshold.
    # Bucket 0 reaches it with neighbor 1 alone, so event 4 must stay out.
    expected = np.zeros((3, 3, 3), dtype=np.int16)
    expected[1] = TOK[[0, 2, 3]]
    if use_sn:
        expected[0] = TOK[[1, 2, 3]]
        expected[2] = TOK[[2, 3, 4]]
    else:
        expected[0, -1] = TOK[1]
        expected[2, -1] = TOK[4]
    assert all(tokens.dtype == np.int16 for tokens in result.values())
    np.testing.assert_array_equal(result["val"], expected.reshape(1, 3, 9))
    np.testing.assert_array_equal(result["test"], np.zeros((1, 3, 9)))
    np.testing.assert_array_equal(result["train"], [expected[0].ravel(), np.zeros(9)])
    assert stats == pytest.approx(
        {
            "train_avg_ret_len": 1.5 if use_sn else 0.5,
            "train_empty_rate": 0.5,
            "train_sn_trigger_rate": float(use_sn),
            "eval_avg_ret_len": 1.5 if use_sn else 5 / 6,
            "eval_empty_rate": 0.5,
            "eval_sn_trigger_rate": 5 / 6 if use_sn else 0.0,
        }
    )


@pytest.fixture(scope="module")
def artifacts() -> Iterator[Path]:
    with TemporaryDirectory(prefix="glass features ") as folder:
        root = Path(folder)
        stage1, stage2, shared = root / "stage1", root / "stage2_3_10_2", root / "stage2_emb"
        for path in (stage1, stage2, shared):
            path.mkdir()
        store = UserSequenceStore.from_sequences([np.arange(10), np.arange(9, -1, -1)])
        store.save(stage1 / "user_sequences.npz")
        for split, positions in {"train": (1, 7), "val": (8, 8), "test": (9, 9)}.items():
            frame = samples(store, (0, positions[0]), (1, positions[1]))
            frame.to_parquet(stage1 / f"{split}_samples.parquet", index=False)
        vectors = np.array([[1, 0], [0.6, 0.8], [-1, 0]], dtype=np.float32)
        np.save(shared / "item_emb.npy", vectors[RAW[:, 0]])
        np.save(stage2 / "item_to_sid_raw.npy", RAW)
        np.save(stage2 / "item_to_sid_tok.npy", TOK)
        cfg = load_config(ROOT / "configs/kuairec.yaml")
        cfg["data"]["short_seq_len"] = 2
        config = root / "config.yaml"
        config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-X",
                "utf8",
                str(ROOT / "scripts/04_build_features.py"),
                "--config",
                str(config),
                "--artifact-dir",
                str(root),
                "--codebook-sizes",
                *map(str, SIZES),
                "--use-sn",
                "--sn-threshold",
                "2",
                "--sn-top-k",
                "1",
                "--max-retrieval-len",
                "3",
            ],
            cwd=root,
            check=True,
        )
        yield root


def test_cli_04_build_features(artifacts: Path) -> None:
    output = artifacts / "stage3_3_10_2_sn1"
    schema = {
        "prototypes": ((3, 2), np.float32),
        "code_sim_matrix": ((3, 3), np.float32),
        "neighbor_table": ((3, 1), np.int16),
        "train_sim_tokens": ((2, 9), np.int16),
        "val_all_sim_tokens": ((2, 3, 9), np.int16),
        "test_all_sim_tokens": ((2, 3, 9), np.int16),
        "train_sim_gaps": ((2, 3), np.uint8),
        "val_all_sim_gaps": ((2, 3, 3), np.uint8),
        "test_all_sim_gaps": ((2, 3, 3), np.uint8),
        **{f"{split}_sidtier": ((2, 12), np.float32) for split in ("train", "val", "test")},
    }
    assert {p.name for p in output.iterdir()} == {f"{name}.npy" for name in schema} | {
        "feature_stats.json"
    }
    for name, (shape, dtype) in schema.items():
        array = np.load(output / f"{name}.npy")
        assert array.shape == shape and array.dtype == dtype
    np.testing.assert_array_equal(np.load(output / "neighbor_table.npy"), [[1], [0], [1]])
    # User 1 has items 9,8,7,6,5 in the prefix. Target 2 takes bucket 1 plus 0.
    train = np.load(output / "train_sim_tokens.npy")
    assert not train[0].any()
    np.testing.assert_array_equal(train[1], TOK[[7, 6, 5]].ravel())
    stats = load_json(output / "feature_stats.json")
    assert stats["train_sn_trigger_rate"] == 1
    assert stats["train_avg_ret_len"] == 1.5


def test_cli_no_sn_override_and_codebook_neighbors(artifacts: Path) -> None:
    cfg = load_config(artifacts / "config.yaml")
    cfg["dataset"]["artifact_dir"] = str(artifacts)
    cfg["tokenizer"]["codebook_sizes"] = SIZES
    cfg["features"].update(use_sn=True, sn_source="codebook", sn_top_k=1)
    config = artifacts / "codebook.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    torch.save(
        {"rq.vq.0.embedding.weight": torch.tensor([[1.0, 0], [-1, 0], [0.6, 0.8]])},
        artifacts / "stage2_3_10_2/rqvae_best.pth",
    )
    subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8",
            str(ROOT / "scripts/04_build_features.py"),
            "--config",
            str(config),
            "--no-sn",
        ],
        cwd=artifacts,
        check=True,
    )
    output = artifacts / "stage3_3_10_2_sn0"
    np.testing.assert_array_equal(np.load(output / "neighbor_table.npy"), [[2], [2], [0]])
    assert load_json(output / "feature_stats.json")["train_sn_trigger_rate"] == 0
    train = np.load(output / "train_sim_tokens.npy")
    assert not train[1, :-3].any()
    np.testing.assert_array_equal(train[1, -3:], TOK[6])


@pytest.mark.parametrize("split", ["train", "val", "test"])
@pytest.mark.parametrize("use_mmap", [True, False])
def test_dataset_batches(artifacts: Path, split: str, use_mmap: bool) -> None:
    stage1, stage3 = artifacts / "stage1", artifacts / "stage3_3_10_2_sn1"
    dataset = GlassDataset(
        stage1, artifacts / "stage2_3_10_2", stage3, split, short_seq_len=2, use_mmap=use_mmap
    )
    assert len(dataset) == 2
    for table in (dataset.item_to_sid_tok, dataset.sidtier, dataset.sim_tokens):
        assert isinstance(table, np.memmap) == use_mmap
        if use_mmap:
            assert table.mode == "r"
    batch = next(iter(build_dataloader(dataset, batch_size=2, shuffle=False)))
    sim_shape = (2, 9) if split == "train" else (2, 3, 9)
    shapes = {
        "history_tokens": (2, 6),
        "history_mask": (2, 6),
        "sidtier": (2, 12),
        "sim_tokens": sim_shape,
        "sim_mask": sim_shape,
        "target_tokens": (2, 3),
        "target_item_idx": (2,),
    }
    assert batch.keys() == shapes.keys()
    for key, shape in shapes.items():
        assert batch[key].shape == shape
        assert batch[key].dtype == (torch.float32 if key == "sidtier" else torch.int64)
    for prefix in ("history", "sim"):
        expected = batch[f"{prefix}_tokens"].ne(0).long()
        assert torch.equal(batch[f"{prefix}_mask"], expected)
    frame = pd.read_parquet(stage1 / f"{split}_samples.parquet")
    np.testing.assert_array_equal(batch["target_item_idx"], frame.target_item_idx)
    np.testing.assert_array_equal(batch["target_tokens"], TOK[frame.target_item_idx.to_numpy()])
    for i, row in enumerate(frame.itertuples()):
        seq = np.arange(10) if i == 0 else np.arange(9, -1, -1)
        short = TOK[seq[max(0, row.target_pos - 2) : row.target_pos]].ravel()
        np.testing.assert_array_equal(
            batch["history_tokens"][i], np.pad(short, (6 - len(short), 0))
        )
    sim_name = "train_sim_tokens" if split == "train" else f"{split}_all_sim_tokens"
    np.testing.assert_array_equal(batch["sim_tokens"], np.load(stage3 / f"{sim_name}.npy"))
    np.testing.assert_array_equal(batch["sidtier"], np.load(stage3 / f"{split}_sidtier.npy"))
