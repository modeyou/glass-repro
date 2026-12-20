"""Phase 2 controls, supervised scoring, paired search and val-only Colab workflow."""

import hashlib
import json
import math
import runpy
import shutil
import sys
from importlib import import_module

import numpy as np
import pytest
import test_v4_phase1_shs as phase1
import torch
import yaml
from test_v4_phase1_shs import (
    BASE,
    EXPS,
    HIST,
    LABELS,
    NOTEBOOK,
    RAW,
    REFS,
    ROOT,
    SIM,
    SMALL,
    STAGE3,
    TOK,
    VOCAB,
)

from src.data.dataset import build_dataloader
from src.eval.metrics import paired_bootstrap_ci
from src.eval.trainer import GlassTrainer
from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie
from src.inference.v4_probe import (
    collect_teacher_forced_fusion_diagnostics,
    exact_full_catalog_rank,
    staged_beam_search_generate,
)
from src.models.baselines import SASRec
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json

# Reuse the same frozen two-user catalog and CPU fixtures as the Phase 1 workflow.
drive, frozen, one_thread = phase1.drive, phase1.frozen, phase1.one_thread

NAMES = (
    "v4_p2_0_tiger_flat",
    "v4_p2_1_glass_flat",
    "v4_p2_2_glass_tier_bias",
    "v4_p2_3_tiger_item_short",
    "v4_p2_4_glass_item_short",
    "v4_p2_5_glass_item_shs",
)
BASE_BEAM, WIDE = "20,20,20", "64,48,40"
TIERS = torch.tensor(
    [[0.0, 0.1, 0.8, 0.1, 0.4, 0.0, 0.1, 0.5], [0.2, 0.2, 0.1, 0.5, 0.8, 0.2, 0.0, 0.0]]
)
TRIE = SIDTrie(TOK, VOCAB)
COUNTS = np.arange(len(TOK))
MAPPING = build_sid_to_items(TOK, COUNTS)


def config(i):
    return load_config(BASE, EXPS / f"{NAMES[i]}.yaml")


def small(i, **options):
    cfg = config(i)
    cfg["model"].update(SMALL | options)
    return GLASS(VOCAB, cfg).eval()


def test_protocol_and_bitwise_alignment():
    base = load_config(BASE)
    train = {
        "seed": 2025,
        "epochs": 60,
        "eval_every": 2,
        "early_stop_patience": 60,
        "batch_size": 256,
        "eval_batch_size": 32,
        "decoder_chunk_size": 1024,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "amp": True,
        "expansion_strategy": "joint_posterior",
        "val_beam_widths": [64, 48, 40],
        "val_secondary_beam_widths": [20, 20, 20],
        "deterministic_loader": True,
    }
    assert base["tokenizer"]["codebook_sizes"] == [64, 128, 128]
    assert base["data"]["short_seq_len"] == 50
    vocab = SIDVocab([64, 128, 128])
    states = []
    for i in range(6):
        glass = i not in (0, 3)
        model = {
            "use_sidtier": glass,
            "use_shs": glass,
            "scale_logits": True,
            "layer_wise_ce": True,
            "aligned_init": True,
            "short_encoder_mode": "item" if i in (3, 4) else "flat",
        }
        features = {"use_sn": False}
        if glass:
            features.update(sidtier_mode="centered_fixed")
            model.update(
                sidtier_hidden_dim=256,
                sidtier_dropout=0.3,
                sidtier_layernorm=True,
                sidtier_c0_bias=i == 2,
                shs_encoder_mode="item" if i == 5 else "flat",
                shs_bucket_dropout=0.0,
            )
        if i == 2:
            model.update(sidtier_c0_bias_dim=32)
        if i == 5:
            model.update(shs_use_recency_pos=True, shs_use_gap=False, shs_num_layers=1)
        cfg = config(i)
        assert cfg == base | {
            "train": base["train"] | train,
            "model": base["model"] | model,
            "features": base["features"] | features,
        }
        torch.manual_seed(i)
        before = torch.random.get_rng_state()
        network = GLASS(vocab, cfg)
        assert torch.equal(before, torch.random.get_rng_state())
        assert network.shared.weight is network.lm_head.weight
        states.append(network.state_dict())
    for state in states:
        for key, tensor in states[0].items():
            assert torch.equal(state[key], tensor), key
    for i in (2, 4, 5):
        for key, tensor in states[1].items():
            if i == 5 and key.startswith("sim_projector."):
                continue
            assert torch.equal(states[i][key], tensor), key
    assert not torch.equal(small(0).shared.weight, small(0, init_seed=7).shared.weight)


def test_epoch_order_independent_of_other_draws():
    def epochs(draws):
        loader = build_dataloader(
            torch.arange(47), 7, True, generator=torch.Generator().manual_seed(2025)
        )
        batches = []
        for _ in range(3):
            torch.rand(draws)
            batches.append([b.tolist() for b in loader])
        return batches

    order = epochs(1)
    assert order == epochs(999) and order[0] != order[1]


@pytest.mark.parametrize(
    "options",
    [
        {"short_encoder_mode": "bad"},
        {"sidtier_c0_bias_dim": False},
        {"sidtier_c0_bias_dim": -1},
        {"sidtier_c0_bias_dim": 1.5},
        {"sidtier_dim": 7},
        {"use_sidtier": False},
    ],
)
def test_invalid_model(options):
    with pytest.raises(ValueError):
        small(2, **options)


def test_tier_bias_training_and_roundtrip(drive):
    control, model = small(1), small(2)
    with pytest.raises(ValueError):
        control.set_sidtier_train_mean(TIERS)
    for bad in (TIERS[:0], TIERS[0], TIERS[:, :-1]):
        with pytest.raises(ValueError):
            model.set_sidtier_train_mean(bad)
    with pytest.raises(ValueError, match="sidtier"):
        model.compute_sidtier_c0_bias(torch.zeros(2, 12), TIERS[:1])
    for source in (TIERS, TIERS.numpy()):
        model.set_sidtier_train_mean(source)
        assert torch.equal(
            model.sidtier_train_mean, TIERS.double().mean(0).float().reshape(2, 4)
        )
    args = {
        "history_tokens": HIST,
        "history_mask": HIST.ne(0),
        "sim_tokens": SIM,
        "sidtier": TIERS,
        "labels": LABELS,
    }
    initial = model(**args)
    assert initial["c0_bias_rms"] == 0 and 0 < initial["c0_bias_gate"] < 1
    assert torch.equal(initial["logits"], control(**args)["logits"])
    assert not model.sidtier_c0_mlp[-1].weight.count_nonzero()
    assert not model.sidtier_c0_mlp[-1].bias.count_nonzero()
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for step in range(2):
        opt.zero_grad()
        out = model(**args)
        out["loss"].backward()
        for name, param in model.named_parameters():
            if not name.startswith("sidtier_c0_"):
                continue
            assert param.grad is not None and torch.isfinite(param.grad).all()
            # A constant final offset cancels identically under root centering.
            if step and name != "sidtier_c0_mlp.2.bias":
                assert param.grad.abs().sum() > 0, name
        opt.step()
    assert out["c0_bias_rms"] > 0
    path = drive / "bias.pth"
    torch.save(model.state_dict(), path)
    restored = small(2)
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert torch.equal(restored.sidtier_train_mean, model.sidtier_train_mean)
    assert torch.equal(restored(**args)["logits"], model(**args)["logits"])
    encoded, mask = model.forward_encoder(HIST, HIST.ne(0), TIERS)
    ids = model._shift_right(LABELS)
    with pytest.raises(ValueError, match="step-0"):
        model.forward_decoder(ids[:, :1], encoded, mask)
    raw = model.forward_decoder(ids, encoded, mask)[0]
    biased = model.forward_decoder(ids, encoded, mask, sidtier=TIERS)[0]
    diff = biased - raw
    assert diff[:, 0, 1:3].abs().sum() > 0
    torch.testing.assert_close(diff[:, 0].sum(1), torch.zeros(2))
    assert not diff[:, 1:].any() and not diff[:, 0, [0, 3, 4, 5, 6, 7]].any()


@pytest.mark.parametrize("i,position", [(3, "tail"), (4, "tail"), (4, "head")])
def test_short_encoder_padding_and_gradients(i, position):
    model = small(i, sidtier_pos=position)
    hist = torch.zeros((2, 150), dtype=torch.long)
    hist[:, -3:] = HIST
    hist[1] = 0
    tier = TIERS if model.use_sidtier else None
    hidden, mask = model.forward_encoder(hist, hist.ne(0), tier)
    expected = hist.unflatten(1, (50, 3)).ne(0).all(-1)
    if tier is not None:
        expected = torch.nn.functional.pad(
            expected, (1, 0) if position == "head" else (0, 1), value=True
        )
    assert torch.equal(mask, expected) and torch.isfinite(hidden).all()
    hidden[mask].sum().backward()
    assert (
        model.shared.weight.grad.abs().sum() > 0
        and model.short_item_proj.weight.grad.abs().sum() > 0
    )
    assert not model.shared.weight.grad[0].any()
    for bad in (hist[0], hist[:, :-1]):
        with pytest.raises(ValueError, match="history"):
            model.forward_encoder(bad, bad.ne(0), tier)
    with pytest.raises(ValueError, match="history"):
        model.forward_encoder(hist, hist[:, :3].ne(0), tier)
    hist[0, -2] = 0
    with pytest.raises(ValueError, match="triplet"):
        model.forward_encoder(hist, hist.ne(0), tier)


def search_inputs(model):
    tokens = SIM.repeat(2, 1, 1) if model.use_shs else None
    return {
        "model": model,
        "history_tokens": HIST,
        "history_mask": HIST.ne(0),
        "trie": TRIE,
        "sidtier": TIERS if model.use_sidtier else None,
        "all_sim_tokens": tokens,
        "all_sim_mask": tokens.ne(0) if tokens is not None else None,
    }


@torch.no_grad()
@pytest.mark.parametrize("i", [2, 3, 4])
def test_all_decoders_against_teacher_forced_catalog(i):
    model = small(i)
    if i == 2:
        model.set_sidtier_train_mean(TIERS)
        model.sidtier_c0_mlp[-1].weight.normal_()
    args = search_inputs(model)
    beam = beam_search_generate(**args, beam_size=8)
    staged = staged_beam_search_generate(
        **args, beam_widths=(8, 8, 8), decoder_chunk_size=3, target_sids=LABELS
    )
    assert torch.equal(beam["preds"], staged["preds"])
    torch.testing.assert_close(beam["scores"], staged["scores"])
    exact = exact_full_catalog_rank(
        **args,
        sid_to_items=MAPPING,
        item_counts=COUNTS,
        max_k=len(TOK),
        expand_chunk_per_user=1,
        decoder_chunk_size=3,
    )
    item_scores = []
    for item, sid in enumerate(TOK.tolist()):
        labels = torch.tensor([sid]).expand(2, -1)
        logits = model(
            HIST,
            HIST.ne(0),
            sim_tokens=args["all_sim_tokens"][:, sid[0] - 1] if model.use_shs else None,
            sidtier=args["sidtier"],
            labels=labels,
        )["logits"]
        score = torch.zeros(2)
        for depth, token in enumerate(sid):
            start, end = VOCAB.layer_token_range(depth)
            score += logits[:, depth, start:end].log_softmax(-1)[:, token - start]
        same = (beam["preds"] == labels[:, None]).all(-1)
        torch.testing.assert_close(beam["scores"][same], score)
        bucket = (TOK == sid).all(1)
        item_scores.append(
            score + math.log((COUNTS[item] + 1) / (COUNTS[bucket] + 1).sum())
        )
    values, indices = torch.stack(item_scores, 1).sort(descending=True)
    np.testing.assert_array_equal(exact["pred_items"], indices)
    np.testing.assert_allclose(exact["pred_item_scores"], values, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    "settings",
    [
        {"val_beam_widths": None},
        {"val_beam_widths": 2},
        {"val_beam_widths": [1, True, 3]},
        {"val_secondary_beam_widths": [1, 2]},
        {"val_secondary_beam_widths": [1, 2, 0]},
        {"decoder_chunk_size": 0},
    ],
)
def test_invalid_widths(drive, settings):
    cfg = config(2)
    cfg["train"].update(settings)
    with pytest.raises(ValueError):
        GlassTrainer(small(2), cfg, TRIE, MAPPING, drive, "cpu", COUNTS)


@pytest.mark.parametrize("skip", [True, False])
def test_independent_checkpoint_selection(drive, monkeypatch, skip):
    cfg = config(2)
    cfg["train"].update(epochs=4, eval_every=1)
    trainer = GlassTrainer(small(2), cfg, TRIE, MAPPING, drive, "cpu", COUNTS)
    epoch = iter(range(1, 5))

    def train(loader):
        trainer.model.sidtier_train_mean.fill_(next(epoch))
        return {}

    calls = []

    def evaluate(loader, beam_widths, expansion_strategy=None):
        current = int(trainer.model.sidtier_train_mean[0, 0])
        calls.append((loader, beam_widths, current))
        wide = beam_widths == (64, 48, 40)
        ndcg, recall = (
            [(0.5, 0.2), (0.5, 0.4), (0.5, 0.4), (0.4, 0.8)]
            if wide
            else [(0.5, 0.1), (0.4, 0.8), (0.5, 0.6), (0.5, 0.6)]
        )[current - 1]
        return {
            "item_NDCG@20": ndcg,
            "item_Recall@20": recall,
            "sid_NDCG@20": 1 / current,
        }

    monkeypatch.setattr(trainer, "train_epoch", train)
    monkeypatch.setattr(trainer, "evaluate_staged", evaluate)
    trainer.fit("train", "val", "test", skip_test=skip)
    for filename, expected in (("best_model.pth", 2), ("best_narrow.pth", 3)):
        state = torch.load(drive / filename, weights_only=True)
        assert state["sidtier_train_mean"].eq(expected).all()
    split = "val" if skip else "test"
    assert calls == [
        (s, width, e)
        for s, e in [("val", i) for i in range(1, 5)] + [(split, 2)]
        for width in ((64, 48, 40), (20, 20, 20))
    ]
    meta = load_json(drive / "train_meta.json")
    assert (meta["best_epoch"], meta["best_narrow_epoch"]) == (2, 3)
    assert (
        meta["best_val_item_recall20"] == 0.4
        and meta["best_narrow_val_item_recall20"] == 0.6
    )
    assert meta["best_narrow_val_item_ndcg20"] == 0.5
    assert load_json(drive / f"{split}_narrow_metrics.json")["item_NDCG@20"] == 0.4


def test_stepwise_retrieval(monkeypatch):
    model = small(5)
    args = search_inputs(model)
    seen = []
    decoder = model.forward_decoder

    def record(ids, enc, mask, sim_hidden=None, sim_mask_bool=None, **kwargs):
        if ids.shape[1] > 1:
            seen.append(bool(sim_mask_bool.any()))
        return decoder(ids, enc, mask, sim_hidden, sim_mask_bool, **kwargs)

    monkeypatch.setattr(model, "forward_decoder", record)
    for scope, expected in (
        ("both", [False, False]),
        ("c1_only", [False, True]),
        ("c2_only", [True, False]),
    ):
        seen.clear()
        staged_beam_search_generate(**args, shs_mode="off", shs_step_scope=scope)
        assert seen == expected
    with pytest.raises(ValueError, match="shs_step_scope"):
        staged_beam_search_generate(**args, shs_step_scope="c0")


def test_fusion_exact_active_statistics_and_batching():
    assert collect_teacher_forced_fusion_diagnostics(small(0), [], "cpu", None) == {}
    model = small(2, gate_mode="fixed_0.5", shs_encoder_mode="item", shs_use_gap=True)
    model.sidtier_c0_mlp[-1].weight.detach().normal_()
    ids = torch.tensor([0, 1, 0, 1, 0])
    sim = SIM.repeat(len(ids), 1, 1)
    sim[0, 0] = 0
    sim[3, 1] = 0
    batch = {
        "history_tokens": HIST[ids],
        "history_mask": HIST[ids].ne(0),
        "sidtier": TIERS[ids],
        "sim_tokens": sim,
        "sim_mask": sim.ne(0),
        "target_tokens": LABELS[ids],
        "all_sim_gaps": sim[:, :, ::3].ne(0).long(),
    }

    def diagnostics(*slices):
        return collect_teacher_forced_fusion_diagnostics(
            model, [{k: v[s] for k, v in batch.items()} for s in slices], "cpu", None
        )

    full = diagnostics(slice(None))
    delta, gate = model._last_c0_bias
    assert full["c0_bias_max_abs"] == float(delta.abs().max()) > 0
    assert full["c0_bias_rms"] == pytest.approx(float(delta.square().mean().sqrt()))
    assert full["c0_bias_gate_mean"] == pytest.approx(float(gate.mean()))
    parts = diagnostics(slice(0, 1), slice(1, 3), slice(3, None))
    assert set(full["per_layer"]) == {"0", "1"}
    for step in ("c1", "c2"):
        row = full["layer_average"][step]
        assert row == pytest.approx(parts["layer_average"][step], abs=1e-6)
        assert (
            row["active_count"] == 3
            and row["gate_mean"] == 0.5
            and row["gate_std"] == 0
        )
        assert row["rms_delta"] > 0 and -1 <= row["cos_hist_sim"] <= 1
        for layer in full["per_layer"]:
            assert full["per_layer"][layer][step] == pytest.approx(
                parts["per_layer"][layer][step], abs=1e-6
            )
    batch["sim_mask"].zero_()
    empty = diagnostics(slice(None))
    assert empty["layer_average"]["c2"]["active_count"] == 0
    json.dumps(empty, allow_nan=False)


def test_interaction_uses_aligned_user_differences(drive, monkeypatch):
    probe = import_module("scripts.11_v4_architecture_probe")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--spec",
            "a|x|a",
            "--spec",
            "b|x|b",
            "--compare",
            "a:b",
            "--out-dir",
            str(drive),
            "--beam-grid",
            BASE_BEAM,
            "--wide-beam",
            WIDE,
        ],
    )
    data = {"a": ([1, 0, 1, 0], [0, 1, 1, 1]), "b": ([0, 1, 0, 0], [0, 0, 0, 1])}
    report = {}

    def evaluate(name, root, folder, args):
        assert args.beam_grid == [(20, 20, 20), (64, 48, 40)]
        idx = np.arange(4) if name == "a" else np.array([2, 1, 3, 0])
        samples = np.column_stack([idx, idx + 1, idx + 2])
        return (
            samples,
            {},
            {
                key: {"item_Recall@20": np.array(values)[idx]}
                for key, values in zip((BASE_BEAM, WIDE), data[name], strict=True)
            },
        )

    monkeypatch.setattr(probe, "evaluate_run", evaluate)
    monkeypatch.setattr(
        probe, "write_outputs", lambda result, out: report.update(result)
    )
    probe.main()
    interaction = report["search_interaction_bootstrap"]["a:b"][
        f"{WIDE}_minus_{BASE_BEAM}"
    ]
    assert interaction["item_Recall@20"] == paired_bootstrap_ci(
        np.array([-1, 1, 0, 1]), np.array([0, -1, 0, 1])
    )


def test_cell13_end_to_end_cpu_val_only(drive, frozen, monkeypatch):
    raw = NOTEBOOK.read_bytes()
    prefix = raw.split(b',\n  {\n   "cell_type": "code",\n   "id": "step-13"', 1)[0]
    assert (
        hashlib.sha256(prefix).hexdigest()
        == "8da7fc746658b504965a74c55530fd0222000d6590ea97c22a0b200ea135d005"
    )
    cell = json.loads(raw)["cells"][12]
    assert cell["id"] == "step-13"
    program = drive / "step13.py"
    program.write_text("".join(cell["source"]), encoding="utf-8")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    cfg = load_config(BASE)
    cfg["data"]["short_seq_len"] = 2
    cfg["features"]["max_retrieval_len"] = 3
    cfg["model"].update(SMALL)
    config_file = drive / "small.yaml"
    config_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def save(folder, settings, model):
        folder.mkdir(parents=True)
        (folder / "config_resolved.yaml").write_text(
            yaml.safe_dump(settings), encoding="utf-8"
        )
        torch.save(model.state_dict(), folder / "best_model.pth")

    for name in REFS:
        settings = load_config(config_file, EXPS / f"{name}.yaml")
        save(
            drive / "runs_v2" / name,
            settings,
            GLASS(SIDVocab([64, 128, 128]), settings),
        )
    params = {
        "num_items": len(RAW),
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 1,
        "max_seq_len": 2,
    }
    save(drive / "runs/sasrec", cfg | {"model": params}, SASRec(**params))
    calls = []
    output = drive / "runs_v4/phase2"
    cache = drive / "cache"
    before = {p: p.stat().st_mtime_ns for p in frozen.rglob("*") if p.is_file()}
    original_copy = shutil.copy2

    def copy(source, dest):
        assert not source.name.startswith("test_") and dest.suffix == ".part"
        return original_copy(source, dest)

    monkeypatch.setattr(shutil, "copy2", copy)
    p0, p1, p2, p3, p4, p5 = NAMES
    sid_pairs = {
        f"{a}:{b}"
        for a, b in (
            (p1, REFS[0]),
            (p0, REFS[1]),
            (p1, p0),
            (p2, p1),
            (p3, p0),
            (p4, p1),
            (p4, p3),
            (p5, p1),
        )
    }
    all_pairs = sid_pairs | {f"{name}:sasrec" for name in NAMES}
    probe_cmd = []

    def run(script, *args):
        calls.append(script)
        cmd = [str(ROOT / f"scripts/{script}.py"), *map(str, args)]
        assert "test" not in args
        if script == "04_build_features":
            pos = args.index("--splits")
            assert args[pos + 1 : pos + 3] == ("train", "val") and "--no-sn" in args
            assert args[args.index("--sidtier-mode") + 1] == "centered_fixed"
            cmd.extend(["--config", str(config_file)])
        elif script == "05_train_glass":
            assert "--skip-test" in args and args[args.index("--seed") + 1] == 2025
            assert args[args.index("--num-workers") + 1] == 0
            assert args[args.index("--expansion-strategy") + 1] == "joint_posterior"
            cmd.extend(
                ["--config", str(config_file), "--device", "cpu", "--epochs", "1"]
            )
        else:
            assert script == "11_v4_architecture_probe"
            assert args.count("--spec") == 8 and args.count("--compare") == 14
            assert {
                args[i + 1] for i, key in enumerate(args) if key == "--compare"
            } == all_pairs
            assert args[args.index("--split") + 1] == "val"
            assert args[args.index("--wide-beam") + 1] == WIDE
            j = args.index("--beam-grid")
            assert args[j + 1 : j + 3] == (BASE_BEAM, WIDE)
            assert "--skip-exact" not in args and "--skip-counterfactuals" not in args
            cmd.extend(["--device", "cpu"])
            probe_cmd.extend(cmd)
        monkeypatch.setattr(sys, "argv", cmd)
        runpy.run_path(cmd[0], run_name="__main__")

    env = {
        "DRIVE_ROOT": drive,
        "CACHE": cache,
        "ARTIFACTS": frozen,
        "RUNS": drive / "runs",
        "run": run,
        "shutil": shutil,
        "FORCE_RERUN": False,
    }
    state = runpy.run_path(str(program), init_globals=env)
    expected = [
        "04_build_features",
        *(["05_train_glass"] * 6),
        "11_v4_architecture_probe",
    ]
    assert calls == expected and tuple(state["P2_NAMES"]) == NAMES
    assert not list(cache.rglob("test_*")) and not list(output.rglob("test_*"))
    saved = drive / "artifacts_v4/text_source" / STAGE3
    assert (saved / ".complete").is_file()
    report = load_json(output / "probe/v4_phase0_probe_report.json")
    assert report["split"] == "val" and report["wide_beam"] == WIDE
    assert set(report["runs"]) == {*NAMES, *REFS, "sasrec"}
    assert set(report["paired_bootstrap"]) == all_pairs
    assert set(report["search_interaction_bootstrap"]) == sid_pairs
    for pair in sid_pairs:
        ci = report["search_interaction_bootstrap"][pair][f"{WIDE}_minus_{BASE_BEAM}"]
        assert len(ci) == 6 and all(row["n"] == 2 for row in ci.values())
    for name in NAMES:
        folder = output / name
        meta = load_json(folder / "train_meta.json")
        assert (
            meta["skipped_test"]
            and meta["best_epoch"] == meta["best_narrow_epoch"] == 1
        )
        assert (
            meta["val_beam_widths"] == [64, 48, 40]
            and meta["val_secondary_beam_widths"] == [20] * 3
        )
        assert (folder / "best_narrow.pth").is_file()
        record = json.loads(
            (folder / "train_history.jsonl").read_text(encoding="utf-8")
        )
        for field in ("val", "val_narrow"):
            assert {
                "c0_nll",
                "mean_root_rank",
                "root_hit_rate",
                "sid_NDCG@20",
                "item_Recall@20",
            } <= record[field].keys()
            assert record[field] == load_json(folder / f"{field}_metrics.json")
        result = report["runs"][name]
        assert set(result["search_curve"]) == {BASE_BEAM, WIDE, "exact_bnb"}
        assert result["search_curve"]["exact_bnb"]["mean_prefixes_expanded"] > 0
        if name in (p0, p3):
            assert "fusion_diagnostics" not in result
            continue
        cf = result["counterfactuals"]
        assert cf["sidtier_wide"]["search"] == WIDE
        for key, width in (("sidtier", BASE_BEAM), ("sidtier_wide", WIDE)):
            assert cf[key]["mean_tier_source"] == "train_sidtier.npy"
            assert set(cf[key]["modes"]) == {
                "original",
                "shuffled_user",
                "mean_tier",
                "permuted_buckets",
            }
            assert cf[key]["modes"]["original"] == result["search_curve"][width]
            assert len(cf[key]["paired_bootstrap"]) == 3
        diagnostics = result["fusion_diagnostics"]
        assert set(diagnostics["layer_average"]) == {"c1", "c2"}
        if name == p2:
            assert record["c0_bias_rms"] == 0 and 0 < record["c0_bias_gate"] < 1
            assert 0 < diagnostics["c0_bias_gate_mean"] < 1
            mean = (
                np.load(saved / "train_sidtier.npy")
                .mean(0, dtype=np.float64)
                .reshape(64, -1)
            )
            checkpoint = torch.load(folder / "best_model.pth", weights_only=True)
            np.testing.assert_array_equal(
                checkpoint["sidtier_train_mean"], mean.astype(np.float32)
            )

    summary = (output / "probe/v4_phase0_summary.md").read_text(encoding="utf-8")
    for section in (
        "SID-Tier Intervention (Wide)",
        "Search Interaction CIs",
        "Fusion & C0-Bias Diagnostics",
    ):
        assert f"## {section}" in summary

    # Exercise the opt-in CLI separately with an explicit wide beam outside the grid.
    extra = drive / "stepwise"
    spec = f"{p1}|{state['V4_TEXT']}|{output / p1}"
    args = [
        probe_cmd[0],
        "--spec",
        spec,
        "--wide-beam",
        WIDE,
        "--beam-grid",
        BASE_BEAM,
        "--include-stepwise-shs",
        "--out-dir",
        str(extra),
        "--device",
        "cpu",
    ]
    monkeypatch.setattr(sys, "argv", args)
    runpy.run_path(args[0], run_name="__main__")
    result = load_json(extra / "v4_phase0_probe_report.json")["runs"][p1]
    assert WIDE in result["search_curve"]
    stepwise = result["counterfactuals"]["shs_stepwise"]
    assert set(stepwise) == {"c1_only", "c2_only"}
    for row in stepwise.values():
        assert row["modes"]["on"] == result["search_curve"][WIDE]
        assert len(row["paired_bootstrap"]) == 3

    calls.clear()
    env["CACHE"] = drive / "fresh_cache"
    restored = runpy.run_path(str(program), init_globals=env)
    assert not calls
    for filename in (*state["p2_features"], *state["p2_gaps"]):
        assert (restored["V4_TEXT"] / STAGE3 / filename).read_bytes() == (
            saved / filename
        ).read_bytes()
    env["run"] = lambda script, *args: calls.append(script)
    (output / p4 / "train_meta.json").unlink()
    runpy.run_path(str(program), init_globals=env)
    assert calls == ["05_train_glass", "11_v4_architecture_probe"]
    calls.clear()
    env["FORCE_RERUN"] = True
    runpy.run_path(str(program), init_globals=env)
    assert calls == expected and not list(drive.rglob("*.part"))
    assert before == {p: p.stat().st_mtime_ns for p in frozen.rglob("*") if p.is_file()}
