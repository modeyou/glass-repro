"""Stage 5 regression tests on a tiny, offline catalog."""

import json
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.kuairec import UserSequenceStore
from src.eval.diagnostics import (
    compute_crp,
    compute_gate_vs_length,
    save_diagnostic_plots,
)
from src.inference.trie import SIDTrie
from src.models.baselines import HSTU, DualGR, IDSeqDataset, SASRec
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
VOCAB = SIDVocab([3, 3, 3])
CATALOG = np.array(
    [[1, 4, 7], [2, 5, 8], [3, 6, 9], [1, 4, 8], [2, 5, 7]], dtype=np.int16
)
MODEL = {
    "d_model": 8,
    "num_heads": 2,
    "d_kv": 4,
    "d_ff": 16,
    "dropout": 0.0,
    "num_encoder_layers": 1,
    "num_decoder_layers": 2,
}


@pytest.fixture(scope="module", autouse=True)
def small_batches():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_compute_crp_exact_values():
    targets = np.tile([1, 4, 7], (4, 1))
    steps = {
        0: np.array([[1, 1, 3], [2, 3, 1], [2, 1, 3], [2, 3, 4]])[:, :, None],
        1: np.array(
            [
                [[1, 5], [1, 4], [3, 6]],
                [[2, 5], [3, 6], [1, 4]],
                [[2, 4], [1, 6], [3, 4]],
                [[2, 4], [3, 6], [4, 5]],
            ]
        ),
        2: np.array(
            [
                [[1, 4, 7], [1, 4, 7], [1, 5, 8]],
                [[1, 4, 9], [2, 5, 8], [3, 6, 9]],
                [[2, 4, 7], [1, 6, 7], [3, 4, 7]],
                [[2, 4, 7], [3, 6, 7], [4, 5, 7]],
            ]
        ),
    }
    assert compute_crp(steps, targets) == pytest.approx(
        {
            "CRP_1": 2,
            "eligible_1": 4,
            "survived_1": 3,
            "survival_rate_1": 0.75,
            "CRP_1_penalized": 2.5,
            "CRP_2": 2.5,
            "eligible_2": 3,
            "survived_2": 2,
            "survival_rate_2": 2 / 3,
            "CRP_2_penalized": 3,
            "CRP_3": 1,
            "eligible_3": 2,
            "survived_3": 1,
            "survival_rate_3": 0.5,
            "CRP_3_penalized": 2.5,
            "delta_12": 0.5,
            "delta_23": -1.5,
        }
    )
    misses = compute_crp(steps, targets + 10)
    assert misses["CRP_1"] is misses["CRP_2_penalized"] is misses["delta_12"] is None
    assert misses["CRP_1_penalized"] == 4 and misses["eligible_2"] == 0
    assert misses["survival_rate_3"] == 0


def test_gate_vs_length_and_plots():
    gates = np.array([[0.1, 0.2, 0.4], [0.7, 0.9, np.nan]])
    lens = np.array([[0, 1, 1], [5, 30, 30]])
    gate = compute_gate_vs_length(gates, lens)
    rows = gate["per_length"]
    assert len(rows) == 31 and rows[0]["mean_gate"] == 0.1
    assert rows[1] == pytest.approx(
        {"length": 1, "count": 2, "mean_gate": 0.3, "std_gate": 0.1}
    )
    assert rows[2]["count"] == 0 and rows[30]["mean_gate"] == 0.9
    assert [b["count"] for b in gate["bins"]] == [1, 3, 0, 0, 0, 0, 1]
    assert gate["bins"][1]["mean_gate"] == pytest.approx(1.3 / 3)
    assert gate["pearson_r"] > 0
    assert compute_gate_vs_length(np.ones(6), lens)["pearson_r"] == 0
    crp = compute_crp({d: CATALOG[:, None, : d + 1] for d in range(3)}, CATALOG)
    with TemporaryDirectory(prefix="glass plots ") as folder:
        paths = save_diagnostic_plots({"crp": crp, "gate_vs_length": gate}, folder)
        assert {Path(p).name for p in paths} == {
            "crp_progression.png",
            "gate_vs_length.png",
        }
        assert all(Path(p).read_bytes().startswith(b"\x89PNG") for p in paths)


@pytest.mark.parametrize("model_cls", [SASRec, HSTU])
def test_sasrec_and_hstu_forward_and_topk(model_cls):
    torch.manual_seed(23)
    model = model_cls(num_items=7, d_model=8, num_heads=2, max_seq_len=4, dropout=0)
    history = torch.tensor([[0, 0, 1, 2], [7, 2, 3, 6], [0, 0, 0, 0]])
    mask = history.ne(0).long()
    targets = torch.tensor([0, 6, 2])
    result = model(history, mask, targets)
    assert result["logits"].shape == (3, 7)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    assert model.item_emb.weight.grad[0].count_nonzero() == 0
    top = model.recommend_topk(history, mask, k=4)
    assert top.shape == (3, 4) and top.min() >= 0 and top.max() < 7
    assert torch.equal(top, result["logits"].topk(4).indices)


def test_dualgr_forward_no_step0_leakage_and_generate():
    torch.manual_seed(31)
    model = DualGR(VOCAB, {"model": MODEL})
    history = torch.tensor(CATALOG[:2], dtype=torch.long)
    sim = torch.tensor(CATALOG[2:4], dtype=torch.long)
    mask = history.ne(0)
    result = model(history, mask, sim, sim.ne(0), labels=history)
    assert torch.isfinite(result["loss"])
    result["loss"].backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()
    )
    changed = model(history, mask, sim.flip(0), sim.ne(0), labels=history)
    assert torch.equal(result["logits"][:, 0], changed["logits"][:, 0])
    assert not torch.equal(result["logits"][:, 1:], changed["logits"][:, 1:])
    trie = SIDTrie(CATALOG, VOCAB)
    buckets = torch.zeros(2, 3, 3, dtype=torch.long)
    buckets[:, 0] = history[0]
    buckets[:, 1] = history[1]
    decoded = model.generate(
        history, mask, buckets, buckets.ne(0), beam_size=4, trie=trie
    )
    assert decoded["preds"].shape == (2, 4, 3)
    assert decoded["scores"].shape == (2, 4) and torch.isfinite(decoded["scores"]).all()
    assert all(
        tuple(sid) in trie.valid_triplets
        for sid in decoded["preds"].reshape(-1, 3).tolist()
    )


@pytest.fixture
def artifacts(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path.copy())
    with TemporaryDirectory(prefix="glass stage5 ") as folder:
        root = Path(folder)
        s1, s2, s3 = (
            root / name for name in ("stage1", "stage2_3_3_3", "stage3_3_3_3_sn1")
        )
        for stage in (s1, s2, s3):
            stage.mkdir()
        seqs = np.array([[0, 1, 3, 2, 4], [1, 2, 4, 3, 0]])
        UserSequenceStore.from_sequences(list(seqs)).save(s1 / "user_sequences.npz")
        pd.DataFrame({"item_idx": range(len(CATALOG))}).to_parquet(
            s1 / "item_meta.parquet"
        )
        VOCAB.save(s2 / "vocab.json")
        np.save(s2 / "item_to_sid_tok.npy", CATALOG)
        save_json(build_sid_to_items(CATALOG), s2 / "sid_to_items.json")
        for pos, split in enumerate(("train", "val", "test"), 2):
            targets = seqs[:, pos]
            pd.DataFrame(
                {
                    "user_idx": [0, 1],
                    "target_pos": pos,
                    "target_item_idx": targets,
                }
            ).to_parquet(s1 / f"{split}_samples.parquet")
            np.save(
                s3 / f"{split}_sidtier.npy", np.full((2, 12), 1 / 12, dtype=np.float32)
            )
            buckets = np.zeros((2, 3, 3), dtype=np.int16)
            for i, seq in enumerate(seqs):
                for sid in CATALOG[seq[: pos - 1]]:
                    buckets[i, sid[0] - 1] = sid
            if split == "train":
                np.save(
                    s3 / "train_sim_tokens.npy",
                    buckets[np.arange(2), CATALOG[targets, 0] - 1],
                )
            else:
                np.save(s3 / f"{split}_all_sim_tokens.npy", buckets)
        cfg = load_config(ROOT / "configs/kuairec.yaml")
        cfg["data"]["short_seq_len"] = 1
        cfg["tokenizer"]["codebook_sizes"] = VOCAB.codebook_sizes
        cfg["features"]["use_sn"] = True
        cfg["model"].update(MODEL)
        cfg["train"].update(beam_size=4, eval_batch_size=2, eval_every=2)
        (root / "tiny.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        yield root


def run_cli(monkeypatch, name, *args):
    script = str(ROOT / "scripts" / f"{name}.py")
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    runpy.run_path(script, run_name="__main__")


def train(monkeypatch, root, name):
    out = root / "runs" / name
    args = [
        "--config",
        root / "tiny.yaml",
        "--artifact-dir",
        root,
        "--save-dir",
        out,
        "--epochs",
        1,
        "--batch-size",
        2,
        "--device",
        "cpu",
    ]
    if name == "glass":
        run_cli(monkeypatch, "05_train_glass", *args)
    else:
        if name != "dualgr":
            args.extend(["--seq-len", 4])
        run_cli(monkeypatch, "06_train_baseline", "--model", name, *args)
    return out


def test_id_dataset_empty_history(artifacts, monkeypatch):
    dataset = IDSeqDataset(artifacts / "stage1", "train", 4)
    empty = np.array([], dtype=np.int64)
    monkeypatch.setattr(UserSequenceStore, "get_history", lambda *args: (empty, empty))
    sample = dataset[0]
    assert sample["history_items"].tolist() == [0] * 4
    assert sample["history_mask"].tolist() == [0] * 4
    assert sample["target_item_idx"].item() == 3


def test_cli_06_train_baseline_all_models(artifacts, monkeypatch):
    padded = IDSeqDataset(artifacts / "stage1", "train", 4)[0]
    assert padded["history_items"].tolist() == [0, 0, 1, 2]
    assert padded["history_mask"].tolist() == [0, 0, 1, 1]
    assert padded["target_item_idx"].item() == 3
    assert IDSeqDataset(artifacts / "stage1", "test", 2)[0][
        "history_items"
    ].tolist() == [4, 3]
    for name in ("sasrec", "hstu", "dualgr"):
        out = train(monkeypatch, artifacts, name)
        assert (out / "best_model.pth").stat().st_size
        cfg = load_config(out / "config_resolved.yaml")
        assert cfg["baseline"] == name
        assert cfg["train"]["num_workers"] == 0
        history = json.loads((out / "train_history.jsonl").read_text())
        assert np.isfinite(history["train_loss"]) and "item_NDCG@20" in history["val"]
        meta = load_json(out / "train_meta.json")
        assert meta["started_at"] <= history["timestamp"] <= meta["finished_at"]
        assert 0 < history["epoch_sec"] + history["val_sec"] <= history["elapsed_sec"]
        assert history["elapsed_sec"] <= meta["total_train_sec"]
        assert 0 < meta["test_eval_sec"] <= meta["total_sec"] - meta["total_train_sec"]
        assert meta["epochs_requested"] == meta["epochs_run"] == meta["best_epoch"] == 1
        assert meta["best_val_item_ndcg20"] == history["val"]["item_NDCG@20"]
        assert meta["early_stopped"] is False and meta["amp_dtype"] == "float32"
        assert meta["device"] == meta["gpu_name"] == "cpu"
        assert 0 < meta["num_params_trainable"] <= meta["num_params_total"]
        metrics = load_json(out / "test_metrics.json")
        assert metrics.keys().isdisjoint(meta)
        assert 0 <= metrics["item_NDCG@20"] <= 1
        if name == "dualgr":
            assert metrics["invalid_sid_rate"] == 0
        else:
            assert cfg["model"]["max_seq_len"] == 4 and "sid_NDCG@20" not in metrics


def test_cli_07_evaluate_diagnose_and_summarize(artifacts, monkeypatch):
    run = train(monkeypatch, artifacts, "glass")
    cli = "07_evaluate_and_diagnose"
    for mode in ("trie", "layer", "none"):
        output = artifacts / mode
        args = [
            "--checkpoint",
            run / "best_model.pth",
            "--out-dir",
            output,
            "--constraint-mode",
            mode,
            "--device",
            "cpu",
        ]
        if mode == "trie":
            args.append("--benchmark-latency")
        else:
            args.extend(["--split", "val", "--beam-size", 6])
        run_cli(monkeypatch, cli, *args)
        report = load_json(output / "diagnostics.json")
        assert report["constraint_mode"] == mode
        assert report["crp"]["eligible_1"] == 2
        assert (
            sum(row["count"] for row in report["gate_vs_length"]["bins"])
            == 2 * report["beam_size"]
        )
        for name in ("crp_progression.png", "gate_vs_length.png"):
            assert (output / name).stat().st_size > 0
        if mode == "trie":
            assert report["metrics"] == load_json(run / "test_metrics.json")
            latency = report["latency"]
            assert latency["batches_timed"] == 1 and latency["samples_timed"] == 2
            assert latency["avg_batch_ms"] == pytest.approx(
                2 * latency["per_sample_ms"]
            )
            assert latency["throughput_samples_per_sec"] > 0
        else:
            assert report["split"] == "val" and report["beam_size"] == 6
            assert report["metrics"]["invalid_sid_rate"] > 0
    save_json({"item_NDCG@20": 0.25}, run.parent / "a_id/test_metrics.json")
    summary = artifacts / "summary"
    run_cli(monkeypatch, cli, "--summarize-runs", run.parent, "--out-dir", summary)
    table = pd.read_csv(summary / "summary.csv")
    assert table.run.tolist() == ["a_id", "glass"]
    assert pd.isna(table.loc[0, "sid_NDCG@20"]) and table.loc[0, "item_NDCG@20"] == 0.25
    assert table.loc[0, ["best_epoch", "total_sec"]].isna().all()
    meta = load_json(run / "train_meta.json")
    assert table.loc[1, "best_epoch"] == meta["best_epoch"]
    assert table.loc[1, "total_sec"] == round(meta["total_sec"], 1)
    raw = pd.read_csv(summary / "summary.csv", dtype=str)
    assert raw.loc[0, "item_NDCG@20"] == "0.250000"
    assert raw.loc[1, "best_epoch"] == "1"
    assert raw.loc[1, "total_sec"] == f"{meta['total_sec']:.1f}"
    md = (summary / "summary.md").read_text()
    assert "| best_epoch | total_sec |" in md and "0.250000" in md
    assert f"| 1 | {meta['total_sec']:.1f} |" in md
    assert "item_NDCG@20" in md and "a_id" in md and "glass" in md and "nan" not in md


def test_combined_diagnostics_without_retrieval(artifacts, monkeypatch):
    config = artifacts / "tiny.yaml"
    cfg = load_config(config, ROOT / "configs/experiments/tiger_vanilla.yaml")
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run = train(monkeypatch, artifacts, "glass")
    output = artifacts / "combined"
    run_cli(
        monkeypatch,
        "07_evaluate_and_diagnose",
        "--checkpoint",
        run / "best_model.pth",
        "--summarize-runs",
        run.parent,
        "--out-dir",
        output,
        "--device",
        "cpu",
    )
    assert "gate_vs_length" not in load_json(output / "diagnostics.json")
    assert not (output / "gate_vs_length.png").exists()
    assert (output / "crp_progression.png").stat().st_size > 0
    assert pd.read_csv(output / "summary.csv").run.tolist() == ["glass"]
