"""Frozen SID decoding, complete-catalog ranking and Phase 0 reports."""

import math
import runpy
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from src.data.kuairec import UserSequenceStore
from src.eval.metrics import compute_sid_metrics
from src.inference.beam_search import _log_probs, beam_search_generate
from src.inference.trie import SIDTrie
from src.inference.v4_probe import (
    exact_full_catalog_rank,
    scored_layer_log_probs,
    staged_beam_search_generate,
    summarize_step2_breakdown,
)
from src.models.baselines import SASRec
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
VOCAB = SIDVocab([6, 5, 3])
CATALOG = np.array(
    [
        [a, b, c]
        for a in (1, 2, 4, 5, 6)
        for b in range(7, 12)
        for c in range(12, 13 + (a + b) % 3)
    ]
    + [[1, 7, 12], [1, 7, 12]],
    dtype=np.int16,
)
TRIE = SIDTrie(CATALOG, VOCAB)
COUNTS = np.arange(len(CATALOG)) % 11
BUCKETS = build_sid_to_items(CATALOG, COUNTS)
SMALL = {
    "d_model": 8,
    "num_heads": 2,
    "d_kv": 4,
    "d_ff": 16,
    "num_encoder_layers": 1,
    "num_decoder_layers": 1,
    "dropout": 0.0,
    "scale_logits": True,
}


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def inputs(glass=True):
    torch.manual_seed(13)
    cfg = {"model": dict(SMALL, use_shs=glass, use_sidtier=glass)}
    model = GLASS(VOCAB, cfg).eval()
    history = torch.tensor(CATALOG[:6].reshape(3, -1), dtype=torch.long)
    sim = torch.zeros((3, 6, 6), dtype=torch.long)
    for i in range(3):
        for a in (1, 2, 4, 5, 6):
            sim[i, a - 1, :3] = torch.tensor(CATALOG[CATALOG[:, 0] == a][i])
    sim[1, 1] = 0
    return {
        "model": model,
        "history_tokens": history,
        "history_mask": history.ne(0),
        "all_sim_tokens": sim if glass else None,
        "all_sim_mask": sim.ne(0) if glass else None,
        "sidtier": torch.rand(3, 24) if glass else None,
        "trie": TRIE,
    }


TARGETS = torch.tensor([[1, 7, 12], [2, 7, 12], [6, 10, 12]])


@pytest.mark.parametrize("glass", [False, True])
def test_uniform_beams_match_existing_decoder(glass):
    args = inputs(glass)
    expected = beam_search_generate(**args, beam_size=5, return_diagnostics=True)
    result = staged_beam_search_generate(
        **args, beam_widths=(5, 5, 5), target_sids=TARGETS, decoder_chunk_size=3
    )
    assert torch.equal(result["preds"], expected["preds"])
    torch.testing.assert_close(result["scores"], expected["scores"], rtol=0, atol=1e-5)
    for i, name in enumerate(("root_hit", "step2_kept", "step3_kept")):
        match = expected["step_prefixes"][i] == TARGETS[:, None, : i + 1]
        assert torch.equal(result["probe"][name], match.all(2).any(1))


@pytest.mark.parametrize("widths", [(6, 3, 4), (4, 7, 3), (6, 6, 4), (25, 32, 60)])
@pytest.mark.parametrize("alpha", [1.0, 0.0])
def test_variable_width_ancestry_and_padding(widths, alpha):
    result = staged_beam_search_generate(
        **inputs(),
        beam_widths=widths,
        trie_alphas=(alpha, alpha),
        target_sids=TARGETS,
        decoder_chunk_size=3,
    )
    assert result["scores"].shape == (3, widths[-1])
    pred = result["preds"].numpy()
    assert pred.shape == (3, widths[-1], 3)
    assert (
        compute_sid_metrics(pred, TARGETS.numpy(), valid_sids=TRIE.valid_triplets)[
            "invalid_sid_rate"
        ]
        == 0
    )
    if widths[-1] == 60:
        assert result["scores"][:, len(TRIE.valid_triplets) :].isneginf().all()
        assert result["probe"]["margin_to_k2"].isfinite().all()


def test_layer_mass_and_dead_rows():
    logits = torch.randn(3, VOCAB.vocab_size, dtype=torch.float16)
    allowed = TRIE.allowed_mask(torch.tensor([[1, 7], [3, 8], [2, 9]]), 2, "cpu")
    standard, log_m = scored_layer_log_probs(logits, allowed, VOCAB, 2)
    torch.testing.assert_close(standard, _log_probs(logits, allowed), atol=1e-5, rtol=0)
    assert log_m[1] == 0 and log_m.dtype == standard.dtype == torch.float32
    for alpha in (0.0, 0.5):
        scores, _ = scored_layer_log_probs(logits, allowed, VOCAB, 2, alpha)
        assert scores[~allowed].isneginf().all()
        expected = standard + (1 - alpha) * log_m[:, None]
        torch.testing.assert_close(
            scores[allowed], expected[allowed], atol=1e-5, rtol=0
        )


@torch.no_grad()
def brute_force(args):
    """Teacher-force every catalog path, normalizing over its siblings directly."""
    model = args["model"]
    enc, mask = model.forward_encoder(
        args["history_tokens"], args["history_mask"], args["sidtier"]
    )
    ranked = [[] for _ in enc]
    for sid in sorted(TRIE.valid_triplets):
        ids = torch.tensor([[VOCAB.bos_id, *sid[:2]]]).expand(len(enc), -1)
        hidden = sim_mask = None
        if model.use_shs:
            hidden = model.encode_sim(args["all_sim_tokens"][:, sid[0] - 1])
            sim_mask = args["all_sim_mask"][:, sid[0] - 1]
        logits = model.forward_decoder(ids, enc, mask, hidden, sim_mask)[0]
        score = torch.zeros(len(enc))
        for d, token in enumerate(sid):
            siblings = sorted({s[d] for s in TRIE.valid_triplets if s[:d] == sid[:d]})
            score += logits[:, d, siblings].log_softmax(1)[:, siblings.index(token)]
        items = np.flatnonzero((CATALOG == sid).all(1))
        weights = COUNTS[items] + 1
        for item, weight in zip(items, weights, strict=True):
            for u, value in enumerate(score.tolist()):
                ranked[u].append(
                    (-(value + math.log(weight / weights.sum())), -value, item)
                )
    return [sorted(row) for row in ranked]


@pytest.mark.parametrize("glass", [False, True])
@pytest.mark.parametrize("k", [3, 20, len(CATALOG)])
def test_exact_matches_full_catalog(glass, k):
    args = inputs(glass)
    expected = brute_force(args)
    result = exact_full_catalog_rank(
        **args,
        sid_to_items=BUCKETS,
        item_counts=COUNTS,
        max_k=k,
        expand_chunk_per_user=2,
        decoder_chunk_size=3,
    )
    np.testing.assert_array_equal(
        result["pred_items"], [[j for _, _, j in row[:k]] for row in expected]
    )
    np.testing.assert_allclose(
        result["pred_item_scores"],
        [[-s for s, _, _ in row[:k]] for row in expected],
        atol=1e-5,
        rtol=0,
    )
    assert result["total_legal_prefixes"] == 25
    if k == 3:
        assert (result["prefixes_expanded"] < 25).all()
    if k == len(CATALOG):
        assert (result["prefixes_expanded"] == 25).all()


def test_bound_equality_expands_ties_before_item_id_tiebreak():
    args = inputs(False)
    for param in args["model"].parameters():
        param.detach().zero_()
    catalog = np.array([[6, 7, 12], [4, 7, 12], [1, 7, 12]])
    args["trie"] = SIDTrie(catalog, VOCAB)
    result = exact_full_catalog_rank(
        **args,
        sid_to_items=build_sid_to_items(catalog),
        item_counts=np.zeros(3),
        max_k=1,
        expand_chunk_per_user=1,
    )
    assert (result["prefixes_expanded"] == 3).all()
    assert (result["pred_items"] == 0).all()


def test_step2_strict_ranks_ties_and_missing_root():
    args = inputs()
    for param in args["model"].parameters():
        param.detach().zero_()
    probe = staged_beam_search_generate(
        **args, target_sids=TARGETS, beam_widths=(6, 3, 4)
    )["probe"]
    # Five live roots with five equally likely children each, plus a dead pad.
    for key, value in {
        "root_rank": 1,
        "r_local": 1,
        "local_ties": 4,
        "n_cross": 0,
        "cross_ties": 20,
        "true_c1_legal_count": 5,
        "margin_to_k2": 0,
    }.items():
        assert (probe[key] == value).all()
    assert probe["single_branch_c2"].tolist() == [False, True, False]
    narrow = staged_beam_search_generate(
        **args, target_sids=TARGETS, beam_widths=(1, 3, 4)
    )["probe"]
    missed = ~narrow["root_hit"]
    assert missed.any() and not narrow["step2_kept"][missed].any()
    assert (narrow["r_local"][missed] == -1).all()
    assert narrow["margin_to_k2"][missed].isnan().all()
    assert narrow["true_c1_log_M"][missed].isnan().all()
    assert narrow["true_c0_ret_len"].tolist() == [1, 0, 1]


def test_offline_masks_and_true_lengths():
    args = inputs()
    results = {
        mode: staged_beam_search_generate(
            **args, shs_mode=mode, target_sids=TARGETS, beam_widths=(5, 7, 5)
        )
        for mode in ("on", "off", "true_only", "wrong_only")
    }
    for row in results.values():
        for key in ("c0_nll", "root_rank"):
            assert torch.equal(row["probe"][key], results["on"]["probe"][key])
        assert row["probe"]["true_c0_ret_len"].tolist() == [1, 0, 1]
    match = torch.arange(1, 7)[None, :] == TARGETS[:, :1]
    for mode, keep in (("true_only", match), ("wrong_only", ~match)):
        masked = args | {"all_sim_mask": args["all_sim_mask"] & keep[:, :, None]}
        expected = staged_beam_search_generate(**masked, beam_widths=(5, 7, 5))
        for key in ("scores", "preds"):
            assert torch.equal(expected[key], results[mode][key])
    args["all_sim_tokens"].zero_()
    args["all_sim_mask"] = None
    zeros = staged_beam_search_generate(**args, beam_widths=(5, 7, 5))
    for key in ("scores", "preds"):
        assert torch.equal(zeros[key], results["off"][key])
    with pytest.raises(ValueError, match="target_sids"):
        staged_beam_search_generate(**args, shs_mode="true_only")


def test_mutually_exclusive_eliminations():
    probe = {
        "root_hit": [0, 1, 1, 1, 1, 1],
        "r_local": [-1, 4, 2, 1, 1, 1],
        "n_cross": [-1, 0, 1, 0, 0, 0],
        "margin_to_k2": [np.nan, -2, 0, 1, 2, 3],
        "step2_kept": [0, 0, 0, 1, 1, 1],
        "step3_kept": [0, 0, 0, 0, 1, 1],
        "true_c0_empty_shs": [1, 0, 1, 1, 0, 0],
        "single_branch_c2": [1, 0, 0, 1, 0, 0],
    }
    pred = np.full((6, 21), -1)
    pred[4, 20] = pred[5, 0] = 1
    stats = summarize_step2_breakdown(probe, pred, np.ones(6), 3)
    names = (
        "root_miss",
        "local_miss",
        "cross_parent_miss",
        "step3_miss",
        "expansion_miss",
        "hit",
    )
    assert [stats[key] for key in names] == [1] * 6
    assert sum(stats[key] for key in names) == stats["n"] == 6
    assert stats["tie_boundary_count"] == 1
    assert stats["local_rank_at_1"] == 0.6 and stats["local_mrr"] == 0.75
    assert stats["mean_margin_to_k2_missed"] == -1
    assert stats["step2_survival_empty_shs"] == 0.5
    assert stats["step3_survival_single_branch"] == 0
    assert stats["step3_survival_multi_branch"] == 1


@pytest.fixture
def work_dir():
    with TemporaryDirectory(prefix="glass v4 ") as directory:
        yield Path(directory)


def test_phase0_cli_on_val_only(work_dir, monkeypatch):
    stage1 = work_dir / "stage1"
    stage2 = work_dir / "stage2_6_5_3"
    stage3 = work_dir / "stage3_6_5_3_sn0"
    for folder in (stage1, stage2, stage3):
        folder.mkdir()
    seqs = np.array([[1, 2, 4, 3], [3, 6, 8, 1], [4, 5, 7, 9]])
    UserSequenceStore.from_sequences(list(seqs)).save(stage1 / "user_sequences.npz")
    pd.DataFrame({"item_idx": range(len(CATALOG))}).to_parquet(
        stage1 / "item_meta.parquet"
    )
    for split, pos in (("train", 2), ("val", 3)):
        pd.DataFrame(
            {"user_idx": range(3), "target_pos": pos, "target_item_idx": seqs[:, pos]}
        ).to_parquet(stage1 / f"{split}_samples.parquet")
    VOCAB.save(stage2 / "vocab.json")
    np.save(stage2 / "item_to_sid_tok.npy", CATALOG)
    save_json(BUCKETS, stage2 / "sid_to_items.json")
    args = inputs()
    np.save(stage3 / "val_all_sim_tokens.npy", args["all_sim_tokens"].numpy())
    np.save(stage3 / "val_sidtier.npy", args["sidtier"].numpy())
    np.save(stage3 / "train_sidtier.npy", np.full((5, 24), 0.2, dtype=np.float32))

    def save(name, params, model):
        folder = work_dir / name
        folder.mkdir()
        cfg = {
            "dataset": {"artifact_dir": "unused"},
            "tokenizer": VOCAB.to_dict(),
            "model": params,
            "data": {"short_seq_len": 2},
            "train": {},
        }
        (folder / "config_resolved.yaml").write_text(yaml.safe_dump(cfg))
        torch.save(model.state_dict(), folder / "best_model.pth")
        return folder

    script = ROOT / "scripts/11_v4_architecture_probe.py"
    out = work_dir / "reports"
    cmd = [
        str(script),
        "--device",
        "cpu",
        "--batch-size",
        "2",
        "--decoder-chunk-size",
        "3",
        "--out-dir",
        str(out),
    ]
    for name, enabled in (("glass", True), ("tiger", False)):
        params = dict(SMALL, use_sidtier=enabled, use_shs=enabled)
        folder = save(name, params, inputs(enabled)["model"])
        cmd.extend(["--spec", f"{name}|{work_dir}|{folder}"])
    params = {
        "num_items": len(CATALOG),
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 1,
        "max_seq_len": 2,
    }
    sas = save("sas", params, SASRec(**params))
    cmd.extend(
        [
            "--sasrec-dir",
            str(sas),
            "--sasrec-stage1-dir",
            str(stage1),
            "--compare",
            "glass:tiger",
            "--compare",
            "glass:sasrec",
        ]
    )
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(sys, "argv", cmd)
    runpy.run_path(str(script), run_name="__main__")
    report = load_json(out / "v4_phase0_probe_report.json")
    assert report["split"] == "val" and report["n"] == 3
    glass = report["runs"]["glass"]
    assert len(glass["search_curve"]) == 8
    baseline = glass["search_curve"]["20,20,20"]
    assert baseline["item_Recall@20"] == baseline["joint_posterior"]["item_Recall@20"]
    assert "bucket_all" in baseline
    cf = glass["counterfactuals"]
    assert len(cf["trie"]) == 5 and len(cf["shs"]) == 2
    assert len(cf["shs"]["64,64,40"]["paired_bootstrap"]) == 3
    assert cf["sidtier"]["mean_tier_source"] == "train_sidtier.npy"
    assert len(cf["sidtier"]["modes"]) == 4
    tier_ci = cf["sidtier"]["paired_bootstrap"]["mean_tier:original"]
    for key in ("c0_nll", "mean_root_rank", "root_hit_rate"):
        assert tier_ci[key]["mean_b"] == baseline[key]
    assert set(report["runs"]["tiger"]["counterfactuals"]) == {"trie"}
    for comparisons in report["paired_bootstrap"].values():
        assert set(comparisons) == {"20,20,20", "64,64,40", "exact_bnb"}
        for metrics in comparisons.values():
            assert len(metrics) == 6 and all(ci["n"] == 3 for ci in metrics.values())
    curve = pd.read_csv(out / "v4_phase0_search_curve.csv")
    assert len(curve) == 17 and curve["item_Recall@20"].between(0, 1).all()
    breakdown = pd.read_csv(out / "v4_phase0_step2_breakdown.csv")
    assert len(breakdown) == 14 and (breakdown["n"] == 3).all()
    md = (out / "v4_phase0_summary.md").read_text(encoding="utf-8")
    for text in (
        "Search Curve",
        "Step-2 Breakdown",
        "Trie",
        "SHS",
        "SID-Tier",
        "Cross-Model CIs",
    ):
        assert f"## {text}" in md

    cmd.extend(["--skip-counterfactuals", "--skip-exact", "--beam-grid", "20,20,20"])
    runpy.run_path(str(script), run_name="__main__")
    report = load_json(out / "v4_phase0_probe_report.json")
    assert set(report["paired_bootstrap"]["glass:tiger"]) == {"20,20,20"}
    assert "counterfactuals" not in report["runs"]["glass"]


def test_cell11_fresh_cache_resume_and_force(work_dir):
    drive = work_dir / "drive"
    cache = work_dir / "cache"
    source = drive / "artifacts/kuairec"
    b2 = drive / "artifacts_v3/b2_cf_text"
    for root in (source, b2):
        for directory, names in {
            "stage1": [
                "user_sequences.npz",
                "item_meta.parquet",
                "val_samples.parquet",
                "train_samples.parquet",
                "test_samples.parquet",
            ],
            "stage2_64_128_128": [
                "vocab.json",
                "item_to_sid_tok.npy",
                "sid_to_items.json",
            ],
            "stage3_64_128_128_sn0_centered_fixed": [
                "val_sidtier.npy",
                "val_all_sim_tokens.npy",
                "test_sidtier.npy",
                "train_sidtier.npy",
            ],
        }.items():
            folder = root / directory
            folder.mkdir(parents=True)
            for name in names:
                (folder / name).write_text(name)
    calls = []

    def run(script, *args):
        calls.append(script)
        assert script == "11_v4_architecture_probe"
        assert args.count("--spec") == 5 and args.count("--compare") == 6
        assert args[args.index("--split") + 1] == "val"
        assert args[args.index("--sasrec-dir") + 1] == drive / "runs/sasrec"
        output = args[args.index("--out-dir") + 1]
        assert output == drive / "runs_v4/phase0_probe"
        output.mkdir(parents=True, exist_ok=True)
        for name in (
            "probe_report.json",
            "search_curve.csv",
            "step2_breakdown.csv",
            "summary.md",
        ):
            (output / f"v4_phase0_{name}").write_text("done")

    cell = load_json(ROOT / "notebooks/run_colab.ipynb")["cells"][10]
    assert cell["id"] == "step-11"
    program = work_dir / "step11.py"
    program.write_text("".join(cell["source"]), encoding="utf-8")
    env = {
        "DRIVE_ROOT": drive,
        "CACHE": cache,
        "ARTIFACTS": source,
        "RUNS": drive / "runs",
        "FORCE_RERUN": False,
        "run": run,
        "shutil": shutil,
    }
    runpy.run_path(str(program), init_globals=env)
    assert not list(cache.rglob("test_*"))
    for root in (cache / "v3_source", cache / "v3/b2_cf_text"):
        assert (root / "stage1/val_samples.parquet").is_file()
        assert (
            root / "stage3_64_128_128_sn0_centered_fixed/train_sidtier.npy"
        ).is_file()
    runpy.run_path(str(program), init_globals=env)
    assert len(calls) == 1
    env["FORCE_RERUN"] = True
    runpy.run_path(str(program), init_globals=env)
    assert len(calls) == 2
