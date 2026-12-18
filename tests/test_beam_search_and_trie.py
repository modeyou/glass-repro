"""Beam ancestry, catalog constraints, dual metrics and the Stage 4 entrypoint."""

import json
import runpy
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.kuairec import UserSequenceStore
from src.eval.metrics import (
    compute_item_metrics,
    compute_sid_metrics,
    expand_sids_to_items,
)
from src.eval.trainer import GlassTrainer
from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie, build_constraint_mask
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
VOCAB = SIDVocab([3, 3, 2])
CATALOG = np.array(
    [[1, 4, 7], [1, 5, 8], [2, 6, 7], [2, 6, 8], [1, 4, 7]], dtype=np.int16
)
SMALL = {
    "d_model": 8,
    "num_heads": 2,
    "d_kv": 4,
    "d_ff": 16,
    "num_encoder_layers": 1,
    "num_decoder_layers": 1,
}


def test_dynamic_retrieval_follows_pruned_and_duplicated_parents(monkeypatch):
    model = GLASS(VOCAB, {"model": dict(SMALL, use_sidtier=False)})
    history = torch.tensor([[1, 4, 7], [2, 6, 8]])
    buckets = torch.tensor(
        [
            [[1, 4, 7, 0, 0, 0], [2, 6, 7, 2, 6, 8], [0] * 6],
            [[1, 5, 8, 1, 4, 7], [2, 6, 8, 0, 0, 0], [0] * 6],
        ]
    )
    calls = []
    with torch.no_grad():
        expected = model.encode_sim(buckets[:, :2].flatten(0, 1))

    def decoder(
        ids, encoded, mask, sim_hidden=None, sim_mask_bool=None, mask_step0=True
    ):
        depth = ids.size(1) - 1
        calls.append(depth)
        assert not model.training and not torch.is_grad_enabled()
        logits = torch.zeros(*ids.shape, VOCAB.vocab_size)
        if depth == 0:
            assert sim_hidden is None and sim_mask_bool is None
            assert ids.eq(VOCAB.bos_id).all()
            logits[:, -1, 1:3] = torch.tensor([15.0, 5.0])
            return logits, None, None
        assert mask_step0
        parents = [0, 1, 2, 3] if depth == 1 else [0, 0, 2, 2]
        assert torch.equal(sim_hidden, expected[parents])
        assert torch.equal(sim_mask_bool, buckets[:, :2].flatten(0, 1)[parents].ne(0))
        if depth == 1:
            assert ids[:, 1].tolist() == [1, 2, 1, 2]
            logits[:, -1, 4:6] = torch.tensor([8.0, 7.0])
        else:
            assert ids[:, 1:].tolist() == [[1, 4], [1, 5]] * 2
            logits[:, -1, 7] = 9
        return logits, None, torch.arange(len(ids)).float() / 4

    monkeypatch.setattr(model, "forward_decoder", decoder)
    result = beam_search_generate(
        model,
        history,
        history.ne(0),
        buckets,
        buckets.ne(0),
        beam_size=2,
        constraint_mode="layer",
        return_diagnostics=True,
    )
    assert calls == [0, 1, 2]
    assert result["preds"].tolist() == [[[1, 4, 7], [1, 5, 7]]] * 2
    assert result["scores"].shape == (2, 2)
    assert result["ret_lengths"].tolist() == [[1, 1], [2, 2]]
    assert result["step_gates"][1].tolist() == [[0, 0], [0.5, 0.5]]
    assert result["step_gates"][2].tolist() == [[0, 0.25], [0.5, 0.75]]
    for depth in range(3):
        assert result["step_prefixes"][depth].shape == (2, 2, depth + 1)


@pytest.mark.parametrize("mode", ["trie", "layer", "none"])
def test_three_tokens_and_constraints(mode):
    model = GLASS(VOCAB, {"model": dict(SMALL, use_sidtier=False, use_shs=False)})
    trie = SIDTrie(CATALOG, VOCAB)
    history = torch.tensor(CATALOG[:2], dtype=torch.long)
    result = beam_search_generate(
        model,
        history,
        history.ne(0),
        None,
        None,
        beam_size=4,
        constraint_mode=mode,
        trie=trie,
    )
    preds = result["preds"].numpy()
    assert preds.shape == (2, 4, 3)
    assert torch.isfinite(result["scores"]).all()
    assert (result["scores"].diff(dim=1) <= 0).all()
    assert not np.isin(preds, [VOCAB.pad_id, VOCAB.bos_id]).any()
    if mode == "trie":
        metrics = compute_sid_metrics(
            preds, CATALOG[:2], valid_sids=trie.valid_triplets
        )
        assert metrics["invalid_sid_rate"] == 0
        assert all(set(map(tuple, row)) == trie.valid_triplets for row in preds)
    if mode == "layer":
        for depth in range(3):
            start, end = VOCAB.layer_token_range(depth)
            assert ((preds[:, :, depth] >= start) & (preds[:, :, depth] < end)).all()


def test_sparse_catalog_and_dead_prefixes():
    trie = SIDTrie(CATALOG[:1], VOCAB)
    device = torch.device("cpu")
    assert not trie.allowed_mask(torch.tensor([[0], [2]]), 1, device).any()
    assert not trie.allowed_mask(torch.tensor([[1, 6]]), 2, device).any()
    with pytest.raises(ValueError, match="trie"):
        build_constraint_mask(VOCAB, "trie", 0, 1, device)
    model = GLASS(VOCAB, {"model": dict(SMALL, use_sidtier=False, use_shs=False)})
    history = torch.tensor([[1, 4, 7]])
    result = beam_search_generate(model, history, history.ne(0), None, None, trie=trie)
    assert result["preds"].tolist() == [[[1, 4, 7]] * 20]
    assert result["scores"][0, 0] == 0
    assert result["scores"][0, 1:].isneginf().all()


def test_dual_metrics_first_hit_and_collision_order():
    a, b, c, d = CATALOG[:4].tolist()
    invalid = [1, 4, 8]
    preds = np.array([[a, a, c], [a, b, c], [c, a, d], [a, invalid, b]])
    targets = np.array([a, b, d, c])
    valid = set(map(tuple, CATALOG))
    sid = compute_sid_metrics(preds, targets, (1, 2, 3), valid)
    discount = 1 / np.log2(3)
    assert sid == pytest.approx(
        {
            "sid_Recall@1": 1 / 4,
            "sid_Recall@2": 2 / 4,
            "sid_Recall@3": 3 / 4,
            "sid_NDCG@1": 1 / 4,
            "sid_NDCG@2": (1 + discount) / 4,
            "sid_NDCG@3": (1.5 + discount) / 4,
            "P_1": 3 / 4,
            "P_1_2": 2 / 4,
            "P_1_2_3": 1 / 4,
            "P_2_given_1": 2 / 3,
            "P_3_given_12": 1 / 2,
            "invalid_sid_rate": 1 / 12,
        }
    )
    misses = compute_sid_metrics(preds[3:], targets[3:])
    assert misses["P_2_given_1"] == misses["P_3_given_12"] == 0
    mapping = build_sid_to_items(CATALOG, np.array([2, 1, 0, 0, 9]))
    ranked = expand_sids_to_items(preds, mapping, max_k=4)
    assert ranked.dtype == np.int64
    assert ranked.tolist() == [[4, 0, 2, -1], [4, 0, 1, 2], [2, 4, 0, 3], [4, 0, 1, -1]]
    items = compute_item_metrics(ranked, np.array([0, 1, 3, 2]), (1, 2, 3, 4))
    assert items == pytest.approx(
        {
            "item_Recall@1": 0,
            "item_Recall@2": 1 / 4,
            "item_Recall@3": 2 / 4,
            "item_Recall@4": 3 / 4,
            "item_NDCG@1": 0,
            "item_NDCG@2": discount / 4,
            "item_NDCG@3": (discount + 0.5) / 4,
            "item_NDCG@4": (discount + 0.5 + 1 / np.log2(5)) / 4,
        }
    )
    assert compute_item_metrics(ranked[:1], np.array([-1]))["item_Recall@20"] == 0


@pytest.fixture
def run_dir():
    with TemporaryDirectory(prefix="glass training ") as folder:
        yield Path(folder)


def test_trainer_early_stop_and_checkpoint_tiebreak(run_dir, monkeypatch):
    cfg = {
        "model": SMALL,
        "train": {"epochs": 12, "eval_every": 2, "early_stop_patience": 4},
    }
    model = GLASS(VOCAB, cfg)
    trainer = GlassTrainer(model, cfg, SIDTrie(CATALOG, VOCAB), {}, run_dir, "cpu")
    scores = iter([(0.5, 0.1), (0.5, 0.2), (0.4, 0.9), (0.5, 0.2)])
    test_loader = object()

    def train_epoch(loader):
        with torch.no_grad():
            model.encoder_norm.weight.add_(1)
        return {}

    def evaluate(loader):
        if loader is test_loader:
            assert model.encoder_norm.weight.eq(5).all()
            return {"item_NDCG@20": 0.75}
        item, sid = next(scores)
        return {"item_NDCG@20": item, "sid_NDCG@20": sid}

    monkeypatch.setattr(trainer, "train_epoch", train_epoch)
    monkeypatch.setattr(trainer, "evaluate", evaluate)
    trainer.fit(None, None, test_loader)
    assert len((run_dir / "train_history.jsonl").read_text().splitlines()) == 8
    meta = load_json(run_dir / "train_meta.json")
    assert meta["early_stopped"] is True
    assert meta["epochs_requested"] == 12 and meta["epochs_run"] == 8
    assert meta["best_epoch"] == 4 and meta["best_val_item_ndcg20"] == 0.5


def test_cli_two_cpu_epochs(run_dir, monkeypatch):
    stage1, stage2, stage3 = (
        run_dir / s for s in ("stage1", "stage2_3_3_2", "stage3_3_3_2_sn1")
    )
    for stage in (stage1, stage2, stage3):
        stage.mkdir()
    sequences = [np.arange(5), np.arange(4, -1, -1)]
    UserSequenceStore.from_sequences(sequences).save(stage1 / "user_sequences.npz")
    VOCAB.save(stage2 / "vocab.json")
    np.save(stage2 / "item_to_sid_tok.npy", CATALOG)
    save_json(build_sid_to_items(CATALOG), stage2 / "sid_to_items.json")
    for pos, split in enumerate(("train", "val", "test"), start=2):
        targets = [seq[pos] for seq in sequences]
        pd.DataFrame(
            {"user_idx": [0, 1], "target_pos": pos, "target_item_idx": targets}
        ).to_parquet(
            stage1 / f"{split}_samples.parquet",
            index=False,
        )
        np.save(
            stage3 / f"{split}_sidtier.npy", np.full((2, 12), 1 / 12, dtype=np.float32)
        )
        buckets = np.zeros((2, 3, 3), dtype=np.int16)
        for i, seq in enumerate(sequences):
            for sid in CATALOG[seq[: pos - 1]]:
                buckets[i, sid[0] - 1] = sid
        if split == "train":
            np.save(
                stage3 / "train_sim_tokens.npy",
                buckets[np.arange(2), CATALOG[targets, 0] - 1],
            )
        else:
            np.save(stage3 / f"{split}_all_sim_tokens.npy", buckets)

    override = run_dir / "tiny.yaml"
    override.write_text(
        yaml.safe_dump(
            {
                "data": {"short_seq_len": 1},
                "tokenizer": {"codebook_sizes": VOCAB.codebook_sizes},
                "model": SMALL,
                "features": {"use_sn": True},
                "train": {"beam_size": 3, "eval_every": 3, "eval_batch_size": 1},
            }
        ),
        encoding="utf-8",
    )
    save_dir = run_dir / "run"
    script = ROOT / "scripts/05_train_glass.py"
    monkeypatch.chdir(run_dir)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script),
            "--config",
            str(ROOT / "configs/kuairec.yaml"),
            "--override",
            str(override),
            "--artifact-dir",
            str(run_dir),
            "--save-dir",
            str(save_dir),
            "--epochs",
            "2",
            "--batch-size",
            "2",
            "--device",
            "cpu",
            "--seed",
            "42",
            "--num-workers",
            "0",
            "--constraint-mode",
            "trie",
        ],
    )
    runpy.run_path(str(script), run_name="__main__")
    cfg = load_config(save_dir / "config_resolved.yaml")
    assert cfg["train"]["seed"] == 42 and cfg["train"]["batch_size"] == 2
    assert cfg["train"]["epochs"] == 2 and cfg["features"]["use_sn"]
    assert cfg["train"]["num_workers"] == 0
    state = torch.load(
        save_dir / "best_model.pth", map_location="cpu", weights_only=True
    )
    model = GLASS(VOCAB, cfg)
    model.load_state_dict(state)
    history = [
        json.loads(line)
        for line in (save_dir / "train_history.jsonl").read_text().splitlines()
    ]
    assert [row["epoch"] for row in history] == [1, 2]
    assert "val" not in history[0]
    assert history[0]["val_sec"] is None and history[1]["val_sec"] > 0
    meta = load_json(save_dir / "train_meta.json")
    assert meta["epochs_requested"] == meta["epochs_run"] == meta["best_epoch"] == 2
    assert meta["early_stopped"] is False
    assert meta["best_val_item_ndcg20"] == history[1]["val"]["item_NDCG@20"]
    assert meta["amp_dtype"] == "float32" and meta["device"] == meta["gpu_name"] == "cpu"
    assert meta["num_params_total"] == sum(p.numel() for p in model.parameters())
    assert meta["num_params_trainable"] == sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    assert history[0]["elapsed_sec"] < history[1]["elapsed_sec"] <= meta["total_train_sec"]
    assert meta["test_eval_sec"] > 0
    assert meta["total_train_sec"] + meta["test_eval_sec"] <= meta["total_sec"]
    start = datetime.fromisoformat(meta["started_at"])
    end = datetime.fromisoformat(meta["finished_at"])
    assert start.tzinfo == end.tzinfo == UTC
    for row in history:
        timestamp = datetime.fromisoformat(row["timestamp"])
        assert start <= timestamp <= end and timestamp.tzinfo == UTC
        assert 0 < row["epoch_sec"] <= row["elapsed_sec"]
        assert all(
            np.isfinite(row[key])
            for key in ("train_loss", "acc_0", "acc_1", "acc_2", "avg_gate")
        )
    for metrics in (history[1]["val"], load_json(save_dir / "test_metrics.json")):
        assert metrics["invalid_sid_rate"] == 0
        assert {"item_NDCG@20", "sid_NDCG@20"} <= metrics.keys()
        assert all(isinstance(v, float) and np.isfinite(v) for v in metrics.values())
        assert metrics.keys().isdisjoint(meta)
