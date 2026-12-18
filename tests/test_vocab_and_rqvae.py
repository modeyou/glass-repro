"""Offline CPU tests for embedding, quantization and frozen Stage 2 artifacts."""

import json
import runpy
import sys
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.nn import functional as F

from src.tokenizer.embedder import extract_text_embeddings, l2_normalize
from src.tokenizer.rqvae import RQVAE, MLPLayers, VectorQuantizer, sinkhorn_algorithm
from src.tokenizer.vocab import SIDVocab, build_sid_to_items, compute_collision_report
from src.utils.io import load_config, load_json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def work_dir() -> Iterator[Path]:
    with TemporaryDirectory(prefix="glass stage2 ") as directory:
        yield Path(directory)


@pytest.mark.parametrize("sizes", [[64, 128, 128], [128, 128, 128]])
def test_vocab_roundtrip_and_reserved_ids(sizes: list[int], work_dir: Path) -> None:
    vocab = SIDVocab(sizes)
    assert vocab.depth == 3 and vocab.pad_id == 0
    assert vocab.bos_id == sum(sizes) + 1
    assert vocab.vocab_size == vocab.bos_id + 1
    raw = np.array([[[0, 0, 0], np.array(sizes) - 1], [[2, 3, 4], [1, 0, 1]]])
    tokens = vocab.encode_raw(raw)
    assert tokens.dtype == np.int16
    assert tokens[0, 0].tolist() == [1, 1 + sizes[0], 1 + sum(sizes[:2])]
    for d in range(3):
        start, end = vocab.layer_token_range(d)
        assert start == tokens[0, 0, d]
        assert end == tokens[0, 1, d] + 1 <= vocab.bos_id
        invalid = raw.copy()
        invalid[1, 1, d] = sizes[d]
        with pytest.raises(ValueError):
            vocab.encode_raw(invalid)
    with pytest.raises(ValueError):
        vocab.encode_raw(np.array([-1, 0, 0]))
    for invalid in ([0, 0, 0], [1, 2, 3], [1, sizes[0] + 1, vocab.bos_id]):
        with pytest.raises(ValueError):
            vocab.decode_tokens(np.array(invalid))
    path = work_dir / "vocab.json"
    vocab.save(path)
    loaded = SIDVocab.load(path)
    assert loaded.to_dict() == vocab.to_dict() == load_json(path)
    np.testing.assert_array_equal(loaded.decode_tokens(tokens), raw)


def test_collisions_and_popularity() -> None:
    raw = np.array([[0, 0, 0], [2, 1, 0], [0, 0, 0], [0, 0, 0]])
    sizes = [3, 2, 2]
    tokens = SIDVocab(sizes).encode_raw(raw)
    assert compute_collision_report(raw, sizes, 0.02) == {
        "num_items": 4,
        "unique_sids": 2,
        "collision_count": 2,
        "collision_rate": 0.5,
        "max_collision_depth": 3,
        "layer_utilization": [
            {"layer": 0, "used": 2, "total": 3, "rate": 2 / 3},
            {"layer": 1, "used": 2, "total": 2, "rate": 1.0},
            {"layer": 2, "used": 1, "total": 2, "rate": 0.5},
        ],
        "layer0_bucket_stats": {
            "min": 0,
            "max": 3,
            "mean": 4 / 3,
            "median": 1.0,
            "empty_buckets": 1,
        },
        "recon_mse": 0.02,
    }
    assert build_sid_to_items(tokens) == {"1-4-6": [0, 2, 3], "3-5-6": [1]}
    counts = np.array([0, 1, 3, 3], dtype=np.uint32)
    assert build_sid_to_items(tokens, counts)["1-4-6"] == [2, 3, 0]
    with pytest.raises(ValueError):
        build_sid_to_items(tokens, counts[:-1])


def test_embeddings_and_cli_02(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Encoder:
        def __init__(self, model_name: str, device: str) -> None:
            assert (model_name, device) == ("mock", "cpu")

        def encode(self, texts: list[str], batch_size: int) -> np.ndarray:
            assert texts == ["文案", "标签", "封面"] and batch_size == 2
            return np.array([[3.0, 4.0], [0.0, 0.0], [0.0, -5.0]])

    expected = [[0.6, 0.8], [0, 0], [0, -1]]
    texts = ["文案", "标签", "封面"]
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    emb = extract_text_embeddings(texts, encoder=Encoder("mock", "cpu"), batch_size=2)
    np.testing.assert_allclose(emb, expected)
    assert emb.dtype == np.float32
    stage = work_dir / "stage1"
    stage.mkdir()
    pd.DataFrame({"item_idx": [2, 1, 0], "item_text": texts[::-1]}).to_parquet(
        stage / "item_meta.parquet", index=False
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=Encoder)
    )
    script = ROOT / "scripts/02_extract_embeddings.py"
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--artifact-dir",
            str(work_dir),
            "--model-name",
            "mock",
            "--batch-size",
            "2",
            "--device",
            "cpu",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    output = work_dir / "stage2_emb"
    assert load_json(output / "emb_meta.json") == {
        "num_items": 3,
        "dim": 2,
        "model_name": "mock",
    }
    np.testing.assert_allclose(np.load(output / "item_emb.npy"), expected)


def test_sinkhorn_balancing_and_stability() -> None:
    distances = torch.tensor([[0.0, 1.0], [0.1, 0.5], [0.1, 0.2], [0.2, 0.0]])
    q = sinkhorn_algorithm(distances, 0.2, 50)
    torch.testing.assert_close(q.sum(0), torch.full((2,), 2.0))
    torch.testing.assert_close(q.sum(1), torch.ones(4))
    assert q[0, 0] > q[0, 1] and q[-1, 0] < q[-1, 1]
    extreme = sinkhorn_algorithm(distances * 1e8, 0.003, 5)
    assert torch.isfinite(extreme).all()
    torch.testing.assert_close(extreme.sum(1), torch.ones(4))
    with pytest.raises(ValueError):
        sinkhorn_algorithm(torch.tensor([[float("inf")]]), 0.1, 2)


def test_quantizer_straight_through_and_inference() -> None:
    layer = VectorQuantizer(2, 1, kmeans_init=False, sk_epsilon=0.5)
    with torch.no_grad():
        layer.embedding.weight.copy_(torch.tensor([[0.0], [1.0]]))
    x = torch.tensor([[0.0], [0.1], [0.3], [0.4]], requires_grad=True)
    _, _, balanced = layer(x, use_sk=True)
    assert balanced.tolist() == [0, 0, 1, 1]
    quantized, loss, nearest = layer(x, use_sk=False)
    assert nearest.tolist() == [0] * 4
    torch.testing.assert_close(loss, 1.25 * x.square().mean())
    quantized.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))
    layer.eval()
    assert torch.equal(layer(x)[2], nearest)


@pytest.mark.parametrize("size", [3, 11])
def test_kmeans_seed_and_single_initialization(size: int) -> None:
    x = torch.arange(16, dtype=torch.float32).reshape(8, 2)
    weights = []
    for _ in range(2):
        torch.manual_seed(7)
        layer = VectorQuantizer(size, 2, kmeans_iters=4)
        layer(x)
        centers = layer.embedding.weight.detach().clone()
        assert centers.shape == (size, 2) and torch.isfinite(centers).all()
        layer(x + 100)
        torch.testing.assert_close(layer.embedding.weight, centers)
        weights.append(centers)
    torch.testing.assert_close(*weights)


def test_rqvae_backward_unequal_kmeans() -> None:
    torch.manual_seed(19)
    x = F.normalize(torch.randn(12, 8))
    sizes = [3, 6, 15]
    model = RQVAE(8, sizes, layers=[12], e_dim=4, kmeans_iters=3, sk_iters=5)
    torch.testing.assert_close(model.encoder(torch.zeros_like(x)), torch.zeros(12, 4))
    recon, quant_loss, indices = model(x, use_sk=True)
    assert recon.shape == x.shape and indices.shape == (len(x), 3)
    assert ((indices >= 0) & (indices < torch.tensor(sizes))).all()
    books = model.rq.get_codebooks()
    assert isinstance(books, list) and [tuple(b.shape) for b in books] == [
        (k, 4) for k in sizes
    ]
    total, mse = model.compute_loss(recon, quant_loss, x)
    torch.testing.assert_close(mse, F.mse_loss(recon, x))
    torch.testing.assert_close(total, mse + quant_loss)
    total.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    model.eval()
    expected = model.get_indices(x, use_sk=False)
    assert torch.equal(expected, model(x, use_sk=False)[2])
    assert torch.equal(expected.flip(0), model.get_indices(x.flip(0)))
    mlp = MLPLayers([8, 5, 3], dropout=0.5, bn=True)
    assert isinstance(mlp[-1], torch.nn.Linear)
    assert mlp(x).shape == (12, 3)


def test_cli_03_frozen_checkpoint(work_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = load_config(ROOT / "configs/kuairec.yaml")
    cfg["tokenizer"].update(
        mlp_layers=[12], e_dim=4, batch_size=8, eval_step=2, kmeans_iters=3, sk_iters=5
    )
    config = work_dir / "config.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    emb = l2_normalize(np.random.default_rng(42).normal(size=(20, 8)))
    emb[1:3] = emb[0]
    (work_dir / "stage2_emb").mkdir()
    np.save(work_dir / "stage2_emb/item_emb.npy", emb)
    (work_dir / "stage1").mkdir()
    targets = [2, 1, 2, 5, 6]
    pd.DataFrame({"target_item_idx": targets}).to_parquet(
        work_dir / "stage1/train_samples.parquet"
    )
    sizes = [3, 4, 4]
    script = ROOT / "scripts/03_train_rqvae.py"
    monkeypatch.chdir(work_dir)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(config),
            "--artifact-dir",
            str(work_dir),
            "--codebook-sizes",
            *map(str, sizes),
            "--epochs",
            "3",
            "--device",
            "cpu",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    output = work_dir / "stage2_3_4_4"
    assert {p.name for p in output.iterdir()} == {
        "rqvae_best.pth",
        "item_to_sid_raw.npy",
        "item_to_sid_tok.npy",
        "vocab.json",
        "sid_to_items.json",
        "rqvae_report.json",
        "rqvae_history.jsonl",
    }
    model = RQVAE(8, sizes, layers=[12], e_dim=4)
    model.load_state_dict(torch.load(output / "rqvae_best.pth", weights_only=True))
    model.eval()
    x = torch.from_numpy(emb)
    with torch.no_grad():
        recon, _, indices = model(x, use_sk=False)
    raw = np.load(output / "item_to_sid_raw.npy")
    tokens = np.load(output / "item_to_sid_tok.npy")
    assert tokens.dtype == raw.dtype == np.int16 and raw.shape == (20, 3)
    np.testing.assert_array_equal(raw, indices.numpy())
    np.testing.assert_array_equal(tokens, SIDVocab.load(output / "vocab.json").encode_raw(raw))
    mapping = load_json(output / "sid_to_items.json")
    assert mapping == build_sid_to_items(tokens, np.bincount(targets, minlength=len(emb)))
    group = mapping["-".join(map(str, tokens[0]))]
    assert group.index(2) < group.index(1) < group.index(0)
    report = load_json(output / "rqvae_report.json")
    mse = F.mse_loss(recon, x).item()
    expected = compute_collision_report(raw, sizes, mse)
    assert {k: report[k] for k in expected} == expected
    history = [
        json.loads(line)
        for line in (output / "rqvae_history.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in history] == [2, 3]
    best = min(history, key=lambda row: (row["collision_rate"], row["recon_mse"]))
    assert report["best_epoch"] == best["epoch"]
    assert best["recon_mse"] == mse
    assert report["device"] == report["gpu_name"] == "cpu"
    assert len(report["epoch_durations_sec"]) == 3
    assert sum(report["epoch_durations_sec"]) <= report["train_sec"]
    assert history[0]["elapsed_sec"] <= history[1]["elapsed_sec"] <= report["train_sec"]
    start = datetime.fromisoformat(report["started_at"])
    for row in history:
        timestamp = datetime.fromisoformat(row["timestamp"])
        assert start <= timestamp and timestamp.tzinfo == UTC
        assert 0 < row["epoch_sec"] <= row["elapsed_sec"]
        assert row["epoch_sec"] == report["epoch_durations_sec"][row["epoch"] - 1]
    assert 0 < mse < 1
