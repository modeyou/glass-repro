"""Prefix isolation, expansion accounting and CPU integration of the v3 launchers."""

import hashlib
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
from src.eval import diagnostics
from src.eval.metrics import (
    EXPANSION_STRATEGIES,
    analyze_expansion_loss,
    compute_item_metrics,
    expand_sids_to_items,
    paired_bootstrap_ci,
    per_user_item_metrics,
)
from src.models.baselines import SASRec
from src.models.glass import GLASS
from src.tokenizer.cf_fusion import (
    build_strict_prefix_cf_matrix,
    build_v3_embedding_variants,
    compute_strict_prefix_cutoffs,
    fit_truncated_svd_item_vectors,
)
from src.tokenizer.embedder import l2_normalize
from src.tokenizer.rqvae import train_and_freeze_rqvae
from src.tokenizer.vocab import SIDVocab
from src.utils.io import load_config, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
A, B, C = [1, 2, 3], [2, 3, 4], [3, 4, 5]
BUCKETS = {"1-2-3": [3, 1, 5], "2-3-4": [2], "3-4-5": [4]}
SEQS = np.array(
    [
        [0, 1, 0, 2, 3, 4, 5, 6],
        [0, 2, 3, 2, 1, 0, 4, 7],
        [1, 3, 1, 2, 0, 6, 7, 4],
        [3, 4, 4, 0, 5, 6, 7, 2],
    ]
)
EMB = l2_normalize(np.random.default_rng(14).normal(size=(8, 6)))


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def work_dir():
    with TemporaryDirectory(prefix="glass v3 ") as directory:
        yield Path(directory)


@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("bucket_all", [3, 1, 5, 2, -1]),
        ("round_robin", [3, 2, 1, 5, -1]),
        ("joint_posterior", [2, 1, 3, 5, -1]),
    ],
)
def test_expansion_order_dead_beams_and_duplicates(strategy, expected):
    beams = np.array([[A, C, B, A]])
    scores = np.array([[-3, -np.inf, -0.2, -0.1]])
    counts = np.array([0, 3, 0, 1, 0, 0])
    assert expand_sids_to_items(
        beams, BUCKETS, 5, strategy, scores, counts
    ).tolist() == [expected]
    assert expand_sids_to_items(beams, BUCKETS, 5).tolist() == [[3, 1, 5, 4, 2]]
    top = expand_sids_to_items(beams, BUCKETS, 2, strategy, scores, counts)
    assert (2 in top) == (strategy != "bucket_all")


def test_posterior_best_beam_rank_bucket_position_and_shared_items():
    buckets = {"1-2-3": [5, 1], "2-3-4": [1, 3], "3-4-5": [4, 0]}
    beams = np.array([[A, B, A, C], [A, B, A, C]])
    scores = np.array([[-5, -1, -1, -1], [-1, -1, -1, np.nan]])
    ranked = expand_sids_to_items(
        beams, buckets, 6, "joint_posterior", scores, np.zeros(6)
    )
    assert ranked.tolist() == [[1, 3, 5, 4, 0, -1], [5, 1, 3, -1, -1, -1]]
    duplicate = {"1-2-3": [1, 1, 4], "2-3-4": [1]}
    assert expand_sids_to_items(beams[:1], duplicate, 3, "round_robin").tolist() == [
        [1, -1, -1]
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"strategy": "unknown"},
        {"max_k": 0},
        {"strategy": "joint_posterior"},
        {"strategy": "joint_posterior", "beam_scores": np.zeros((1, 1))},
        {
            "strategy": "joint_posterior",
            "beam_scores": np.zeros((1, 1)),
            "item_counts": np.array([-1]),
        },
        {"beam_scores": np.zeros((1, 2))},
    ],
)
def test_invalid_expansion(kwargs):
    with pytest.raises(ValueError):
        expand_sids_to_items(np.array([[A]]), BUCKETS, **kwargs)


def test_item_metrics_bootstrap_and_loss():
    preds = np.array([[A, B], [A, B], [A, B], [A, B]])
    targets = np.array([B, A, A, C])
    items = np.array([2, 5, 1, 4])
    ranked = expand_sids_to_items(preds, BUCKETS, 2)
    loss = analyze_expansion_loss(preds, ranked, targets, items, BUCKETS, 2)
    assert loss == {
        "sid_hits": 3,
        "item_hits": 1,
        "lost_total": 2,
        "lost_crowded_out": 1,
        "lost_within_bucket": 1,
        "sid_recall_at_k": 0.75,
        "item_recall_at_k": 0.25,
        "recall_loss": 0.5,
        "avg_predicted_bucket_size": 2,
        "avg_distinct_sids_in_top_k": 1,
        "gained_outside_top_k": 0,
    }
    gained = analyze_expansion_loss(
        np.array([[A, B, C]]),
        np.array([[4, 2]]),
        np.array([C]),
        np.array([4]),
        BUCKETS,
        2,
    )
    assert gained["gained_outside_top_k"] == 1 and gained["lost_total"] == 0
    metrics = compute_item_metrics(ranked, items)
    arrays = per_user_item_metrics(ranked, items)
    for key, values in arrays.items():
        assert values.dtype == np.float64 and values.shape == (4,)
        assert values.mean() == metrics[key]
    x = arrays["item_Recall@20"]
    y = arrays["item_NDCG@20"]
    assert y.tolist() == [0, 0, 1 / np.log2(3), 0]
    result = paired_bootstrap_ci(x, y)
    assert result == paired_bootstrap_ci(x, y)
    assert result["diff"] == pytest.approx((x - y).mean())
    assert (
        result["se_diff"] > 0
        and result["ci_low"] <= result["diff"] <= result["ci_high"]
    )
    zero = paired_bootstrap_ci(x, x)
    assert zero["p_value_two_sided"] == 1
    assert zero["ci_low"] == zero["ci_high"] == zero["se_diff"] == zero["diff"] == 0


def test_preregistered_selection_and_pairing():
    select = runpy.run_path(str(ROOT / "scripts/09_eval_v3_expansion.py"))[
        "select_strategy"
    ]

    def result(r, n):
        return {
            "paired_bootstrap": {
                "item_Recall@20": {"diff": r},
                "item_NDCG@20": {"diff": n},
            },
            "item_metrics": {"item_Recall@20": r, "item_NDCG@20": n},
        }

    def choose(a, b):
        return select({"round_robin": result(*a), "joint_posterior": result(*b)})

    assert choose((0.004, 0.001), (-0.001, 0.1)) == "bucket_all"
    assert choose((0.005, 0), (0.01, -0.01)) == "round_robin"
    assert choose((0.005, 0), (0, 0.002)) == "joint_posterior"
    assert choose((0.005, 0.002), (0.01, 0.002)) == "joint_posterior"
    align = runpy.run_path(str(ROOT / "scripts/10_v3_final_eval.py"))["align_users"]
    samples = np.array([[0, 2, 3], [1, 3, 3]])
    _, arrays = align(samples[::-1], samples, {"x": {"r": np.array([1, 0])}})
    assert arrays["x"]["r"].tolist() == [0, 1]
    for col in range(3):
        other = samples.copy()
        other[1, col] += 1
        with pytest.raises(ValueError, match="differs"):
            align(other, samples, {})


def frame(sequences, positions):
    users = np.arange(len(positions))
    return pd.DataFrame(
        {
            "user_idx": users,
            "target_pos": positions,
            "target_item_idx": sequences[users, positions],
        }
    )


def tiny_config():
    cfg = load_config(ROOT / "configs/kuairec.yaml")
    cfg["model"].update(
        d_model=8,
        d_ff=16,
        d_kv=4,
        num_heads=2,
        dropout=0.0,
        num_encoder_layers=1,
        num_decoder_layers=1,
    )
    cfg["tokenizer"].update(
        epochs=2,
        eval_step=1,
        mlp_layers=[8],
        e_dim=4,
        kmeans_iters=2,
        sk_iters=2,
        sk_epsilons=[0.0] * 3,
    )
    cfg["features"]["max_retrieval_len"] = 2
    cfg["data"]["short_seq_len"] = 2
    cfg["train"].update(epochs=1, eval_batch_size=4, batch_size=8, device="cpu")
    return cfg


def test_prefix_weights_and_validation():
    store = UserSequenceStore.from_sequences([[0, 0, 1, 3], [1, 2, 4], [3, 2], [4, 1]])
    samples = pd.DataFrame({"user_idx": [1, 2, 0, 1], "target_pos": [2, 1, 3, 1]})
    cuts = compute_strict_prefix_cutoffs(store, samples)
    assert cuts.dtype == np.int64 and cuts.tolist() == [3, 1, 1, 0]
    matrix, df = build_strict_prefix_cf_matrix(store, cuts, 5)
    assert df.tolist() == [1, 2, 0, 1, 0]
    row = np.log([4 / 2, 4 / 3])
    expected = np.zeros((4, 5))
    expected[0, :2] = row / np.linalg.norm(row)
    expected[1, 1] = expected[2, 3] = 1
    np.testing.assert_allclose(matrix.toarray(), expected, atol=1e-7)
    for column, value in [
        ("user_idx", -1),
        ("user_idx", 4),
        ("target_pos", 0),
        ("target_pos", 4),
        ("target_pos", 1.5),
    ]:
        with pytest.raises(ValueError, match=column):
            compute_strict_prefix_cutoffs(store, samples.assign(**{column: value}))
    with pytest.raises(ValueError):
        build_v3_embedding_variants(EMB, EMB, 1.1)
    with pytest.raises(ValueError):
        build_v3_embedding_variants(EMB, EMB[:-1])


def test_all_tail_events_bitwise_invisible_to_cf_fusion_and_frozen_sids(work_dir):
    first = np.array([3, 4, 2, 3])

    def build(sequences, folder):
        store = UserSequenceStore.from_sequences(list(sequences))
        train = pd.concat([frame(sequences, [5] * 4), frame(sequences, first)])
        cuts = compute_strict_prefix_cutoffs(store, train)
        np.testing.assert_array_equal(cuts, first)
        matrix, df = build_strict_prefix_cf_matrix(store, cuts, len(EMB))
        cf, stats = fit_truncated_svd_item_vectors(matrix, df, 3)
        assert stats["num_active_users"] == 4 and stats["num_covered_items"] == 5
        assert stats["nnz"] == matrix.nnz and np.any(cf)
        assert not cf[df == 0].any()
        b1, b2 = build_v3_embedding_variants(EMB, cf)
        assert b1.shape == b2.shape == (8, 9) and not b1[:, 6:].any()
        assert np.any(b2[:, 6:])
        np.testing.assert_allclose(b1[df == 0], b2[df == 0], atol=1e-7)
        np.testing.assert_allclose(np.linalg.norm(b2[df == 0], axis=1), 1, atol=1e-7)
        arrays = [matrix.indptr, matrix.indices, matrix.data, df, cf, b1, b2]
        cfg = tiny_config()
        cfg["tokenizer"]["codebook_sizes"] = [3, 3, 2]
        for name, emb in (("b1", b1), ("b2", b2)):
            counts = np.bincount(train.target_item_idx, minlength=len(EMB))
            train_and_freeze_rqvae(emb, folder / name, cfg, counts)
            for suffix in ("raw", "tok"):
                arrays.append(np.load(folder / name / f"item_to_sid_{suffix}.npy"))
        return arrays

    changed = SEQS.copy()
    tail = np.arange(SEQS.shape[1]) >= first[:, None]
    changed[tail] = (changed[tail] + 3) % len(EMB)
    assert np.array_equal(changed != SEQS, tail) and tail[:, -2:].all()
    before, after = build(SEQS, work_dir / "a"), build(changed, work_dir / "b")
    for left, right in zip(before, after, strict=True):
        assert left.dtype == right.dtype and left.shape == right.shape
        assert left.tobytes() == right.tobytes()


def cli(monkeypatch, script, *args):
    path = ROOT / "scripts" / f"{script}.py"
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", [str(path), *map(str, args)])
        patch.setattr(sys, "path", sys.path.copy())
        runpy.run_path(str(path), run_name="__main__")


@pytest.fixture
def source(work_dir):
    root = work_dir / "artifacts"
    stage = root / "stage1"
    stage.mkdir(parents=True)
    UserSequenceStore.from_sequences(list(SEQS)).save(stage / "user_sequences.npz")
    pd.DataFrame({"item_idx": range(len(EMB))}).to_parquet(stage / "item_meta.parquet")
    for split, pos in (("train", 4), ("val", 6), ("test", 7)):
        frame(SEQS, [pos] * 4).to_parquet(stage / f"{split}_samples.parquet")
    save_json({"num_users": 4, "num_items": 8, "num_train": 4}, stage / "stats.json")
    (root / "stage2_emb").mkdir()
    np.save(root / "stage2_emb/item_emb.npy", EMB)
    cfg = tiny_config()
    cfg["dataset"]["artifact_dir"] = str(root)
    config = work_dir / "tiny.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return root, config


def save_model(folder, cfg, model, legacy=False):
    folder.mkdir(parents=True)
    state = model.state_dict()
    if legacy:
        state = {
            k.replace("sidtier_mlp.4.", "sidtier_mlp.3."): v for k, v in state.items()
        }
    torch.save(state, folder / "best_model.pth")
    (folder / "config_resolved.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")


def test_stage_a_legacy_checkpoint_and_test_is_reporting_only(
    source, work_dir, monkeypatch
):
    root, config = source
    cfg = load_config(config)
    cli(monkeypatch, "03_train_rqvae", "--config", config)
    cli(monkeypatch, "04_build_features", "--config", config)
    vocab = SIDVocab(cfg["tokenizer"]["codebook_sizes"])
    cfg["model"].update(scale_logits=False, layer_wise_ce=False)
    model = GLASS(vocab, cfg)
    legacy, modern = work_dir / "v1", work_dir / "v2"
    save_model(modern, cfg, model)
    cfg["model"].pop("scale_logits")
    cfg["model"].pop("layer_wise_ce")
    save_model(legacy, cfg, model, legacy=True)
    cli(
        monkeypatch,
        "09_eval_v3_expansion",
        "--run",
        f"v1={legacy}",
        "--run",
        f"v2={modern}",
        "--artifact-dir",
        root,
        "--split",
        "test",
        "--beam-sizes",
        20,
        "--out-dir",
        work_dir,
        "--device",
        "cpu",
    )
    report = load_json(work_dir / "stageA_expansion_report.json")
    assert report["selected_strategy"] is None
    assert report["runs"]["v1"] == report["runs"]["v2"]


def test_cpu_v3_cli_joint_posterior(source, work_dir, monkeypatch):
    src, config = source
    out = work_dir / "v3"
    cli(
        monkeypatch,
        "02b_build_v3_embeddings",
        "--source-artifact-dir",
        src,
        "--out-root",
        out,
        "--cf-dim",
        3,
    )
    meta = load_json(out / "v3_embeddings_meta.json")
    assert (
        meta["cutoffs_sha256"]
        == hashlib.sha256(np.full(4, 4, dtype="<i8").tobytes()).hexdigest()
    )
    for name in ("user_sequences.npz", "train_samples.parquet"):
        assert (
            meta[Path(name).stem + "_sha256"]
            == hashlib.sha256((src / "stage1" / name).read_bytes()).hexdigest()
        )
    for variant in ("b1_centered_text", "b2_cf_text"):
        root = out / variant
        assert (root / "stage1/test_samples.parquet").is_file()
        assert load_json(root / "stage2_emb/emb_meta.json")["variant"] == variant
        emb = np.load(root / "stage2_emb/item_emb.npy")
        assert emb.shape == (8, 9) and emb.dtype == np.float32
    root = out / "b2_cf_text"
    # No test targets or features exist at these paths during selection.
    (root / "stage1/test_samples.parquet").rename(work_dir / "heldout.parquet")
    base = ("--config", config, "--artifact-dir", root)
    cli(
        monkeypatch,
        "03_train_rqvae",
        *base,
        "--epochs",
        2,
        "--eval-step",
        2,
        "--seed",
        92,
    )
    stage2 = root / "stage2_64_128_128"
    assert len((stage2 / "rqvae_history.jsonl").read_text().splitlines()) == 1
    rq = load_json(stage2 / "rqvae_report.json")
    cli(
        monkeypatch,
        "04_build_features",
        *base,
        "--sidtier-mode",
        "centered_fixed",
        "--no-sn",
        "--splits",
        "train",
        "val",
    )
    cli(
        monkeypatch,
        "08_diagnose_v1_bottlenecks",
        *base,
        "--val-only",
        "--sidtier-mode",
        "centered_fixed",
        "--device",
        "cpu",
    )
    codes = load_json(root / "v1_bottleneck_report.json")["codebook_check"]
    assert "collision_rate_test" not in codes
    assert rq["max_bucket_size"] == max(
        map(len, load_json(stage2 / "sid_to_items.json").values())
    )
    assert rq["ambiguous_item_fraction"] == codes["ambiguous_item_fraction_catalog"]
    assert rq["layer_effective_ratios"] == pytest.approx(
        [r["effective_ratio"] for r in codes["layers"]]
    )
    run = work_dir / "glass"
    cli(
        monkeypatch,
        "05_train_glass",
        *base,
        "--skip-test",
        "--save-dir",
        run,
        "--expansion-strategy",
        "joint_posterior",
        "--epochs",
        1,
        "--device",
        "cpu",
        "--override",
        ROOT / "configs/experiments/v3_glass_centered_tier.yaml",
    )
    train_meta = load_json(run / "train_meta.json")
    assert train_meta["skipped_test"] and train_meta["test_eval_sec"] == 0
    assert not (run / "test_metrics.json").exists()
    val = load_json(run / "val_metrics.json")
    cfg = load_config(run / "config_resolved.yaml")
    assert cfg["train"]["expansion_strategy"] == "joint_posterior"
    calls = []
    generate = diagnostics.beam_search_generate

    def counted(*args, **kwargs):
        calls.append(kwargs["beam_size"])
        return generate(*args, **kwargs)

    monkeypatch.setattr(diagnostics, "beam_search_generate", counted)
    cli(
        monkeypatch,
        "09_eval_v3_expansion",
        "--run",
        f"glass={run}",
        "--out-dir",
        out,
        "--device",
        "cpu",
    )
    assert calls == [20, 40]
    report = load_json(out / "stageA_expansion_report.json")
    assert report["selected_strategy"] in EXPANSION_STRATEGIES
    assert (out / "stageA_expansion_summary.md").is_file()
    beams = report["runs"]["glass"]
    assert (
        beams["20"]["joint_posterior"]["item_metrics"]["item_NDCG@20"]
        == val["item_NDCG@20"]
    )
    for width in ("20", "40"):
        assert set(beams[width]) == set(EXPANSION_STRATEGIES)
        for row in beams[width].values():
            loss = row["expansion_loss"]
            assert (
                loss["lost_total"]
                == loss["lost_crowded_out"] + loss["lost_within_bucket"]
            )
            assert row["paired_bootstrap"]["item_Recall@20"]["n"] == 4
    params = {
        "num_items": 8,
        "d_model": 8,
        "max_seq_len": 2,
        "num_heads": 2,
        "num_layers": 1,
    }
    sas = work_dir / "sasrec"
    save_model(sas, {**cfg, "model": params}, SASRec(**params))
    cli(
        monkeypatch,
        "10_v3_final_eval",
        "--spec",
        f"glass|{root}|{run}",
        "--split",
        "val",
        "--expansion-strategy",
        "joint_posterior",
        "--sasrec-dir",
        sas,
        "--sasrec-stage1-dir",
        src / "stage1",
        "--compare",
        "glass:sasrec",
        "--diagnose-run",
        "glass",
        "--out-dir",
        out,
        "--device",
        "cpu",
    )
    assert calls == [20, 40, 20]
    final = load_json(out / "v3_final_report.json")
    assert final["split"] == "val"
    assert len(pd.read_csv(out / "v3_final_summary.csv")) == 4
    assert (out / "v3_final_summary.md").is_file()
    assert "bucket_purity" in final["diagnostics"]
    assert "CRP_3_penalized" in final["diagnostics"]["crp"]
    assert "per_length" in final["diagnostics"]["gate_vs_length"]
    for name in ("crp_progression", "gate_vs_length", "expansion_loss"):
        assert (
            (out / "diagnostics_glass" / f"{name}.png")
            .read_bytes()
            .startswith(b"\x89PNG")
        )
    ci = final["paired_bootstrap"]["glass:sasrec"]
    assert set(ci) == {"bucket_all", "joint_posterior"}
    for strategy, metrics in ci.items():
        assert len(metrics) == 6
        for key, interval in metrics.items():
            assert interval["n"] == 4
            assert (
                interval["mean_a"]
                == final["runs"]["glass"]["strategies"][strategy]["item_metrics"][key]
            )
            assert (
                interval["mean_b"]
                == final["runs"]["sasrec"]["strategies"][strategy]["item_metrics"][key]
            )


def test_cell10_cpu_end_to_end_and_resume(source, work_dir, monkeypatch):
    src, config = source
    cfg = load_config(config)
    cli(monkeypatch, "03_train_rqvae", "--config", config)
    cli(monkeypatch, "04_build_features", "--config", config)
    vocab = SIDVocab(cfg["tokenizer"]["codebook_sizes"])
    for name in ("v2_glass_full_centered_tier", "v2_tiger_both"):
        settings = load_config(config, ROOT / f"configs/experiments/{name}.yaml")
        save_model(work_dir / "runs_v2" / name, settings, GLASS(vocab, settings))
    params = {
        "num_items": 8,
        "d_model": 8,
        "max_seq_len": 2,
        "num_heads": 2,
        "num_layers": 1,
    }
    save_model(work_dir / "runs/sasrec", {**cfg, "model": params}, SASRec(**params))
    cell = load_json(ROOT / "notebooks/run_colab.ipynb")["cells"][-1]
    assert cell["id"] == "step-10"
    program = work_dir / "step10.py"
    program.write_text("".join(cell["source"]), encoding="utf-8")
    calls = []
    parquet = pd.read_parquet

    def guard(path, *args, **kwargs):
        if Path(path).name == "test_samples.parquet":
            assert (work_dir / "runs_v3/e_seed2026/val_metrics.json").is_file()
            assert calls[-1] in ("04_build_features", "10_v3_final_eval")
        return parquet(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", guard)

    def run(script, *args, log_name=None):
        calls.append(script)
        if script.startswith(("03_", "04_", "05_", "08_")):
            args = (*args, "--config", config)
        if script.startswith(("03_", "05_")):
            args = (*args, "--epochs", 1)
        cli(monkeypatch, script, *args)

    env = {
        "CACHE": work_dir / "cache",
        "DRIVE_ROOT": work_dir,
        "ARTIFACTS": src,
        "RUNS": work_dir / "runs",
        "run": run,
        "revision": "cpu-test",
        "shutil": shutil,
        "FORCE_RERUN": False,
        "display": lambda table: None,
    }
    runpy.run_path(str(program), init_globals=env)
    assert calls.count("10_v3_final_eval") == 1 and calls.count("05_train_glass") == 4
    assert calls.count("09_eval_v3_expansion") == 1
    final = load_json(work_dir / "runs_v3/final/v3_final_report.json")
    assert final["split"] == "test" and len(final["runs"]) == 7
    assert len(final["paired_bootstrap"]) == 4
    assert (
        load_config(work_dir / "runs_v3/e_seed2026/config_resolved.yaml")["train"][
            "seed"
        ]
        == 2026
    )
    assert not list((work_dir / "runs_v3").glob("*/test_metrics.json"))
    assert (
        work_dir / "artifacts_v3/b1_centered_text/stage1/test_samples.parquet"
    ).is_file()
    calls.clear()
    runpy.run_path(str(program), init_globals=env)
    assert calls == []
    env["CACHE"] = work_dir / "fresh_cache"
    runpy.run_path(str(program), init_globals=env)
    assert calls == []
    assert (env["CACHE"] / "v3/v3_embeddings_meta.json").is_file()
    assert not list(env["CACHE"].rglob("test_samples.parquet"))
