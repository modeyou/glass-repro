"""GLASS v4 Phase 1 on frozen text SIDs, including the val-only Colab workflow."""

import hashlib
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

from src.data.dataset import GlassDataset, build_dataloader
from src.data.kuairec import UserSequenceStore
from src.features.semantic_search import build_shs_features
from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie
from src.inference.v4_probe import (
    _retrieval,
    exact_full_catalog_rank,
    staged_beam_search_generate,
)
from src.models.baselines import SASRec
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/kuairec.yaml"
EXPS = ROOT / "configs/experiments"
NOTEBOOK = ROOT / "notebooks/run_colab.ipynb"
STAGE3 = "stage3_64_128_128_sn0_centered_fixed"
REFS = ("v2_glass_full_centered_tier", "v2_tiger_both")
VARIANTS = {
    "v4_p1_shs_drop": ("flat", False, 0.2),
    "v4_p1_item_shs": ("item", False, 0.0),
    "v4_p1_item_shs_gap": ("item", True, 0.0),
    "v4_p1_item_shs_gap_drop": ("item", True, 0.2),
}
SMALL = {
    "d_model": 12,
    "num_heads": 2,
    "d_kv": 4,
    "d_ff": 24,
    "num_encoder_layers": 1,
    "num_decoder_layers": 2,
    "dropout": 0.0,
}
VOCAB = SIDVocab([2, 2, 2])
RAW = np.array(
    [[i, j, k] for i in range(2) for j in range(2) for k in range(2)] + [[0, 0, 0]],
    dtype=np.int16,
)
TOK = VOCAB.encode_raw(RAW)
SIM = torch.tensor([[1, 3, 5, 1, 4, 6], [2, 4, 5, 2, 3, 6]])
HIST = torch.tensor([[2, 3, 5], [1, 4, 6]])
LABELS = torch.tensor([[1, 3, 6], [2, 4, 6]])
GAPS = torch.tensor([[5, 2], [4, 3]])


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def model_for(mode="item", **options):
    torch.manual_seed(23)
    params = dict(
        SMALL,
        use_sidtier=False,
        shs_encoder_mode=mode,
        shs_use_recency_pos=mode == "item",
        shs_num_layers=int(mode == "item"),
    )
    return GLASS(
        VOCAB, {"model": params | options, "features": {"max_retrieval_len": 2}}
    )


def predict(model, sim=SIM, **kwargs):
    return model(HIST, HIST.ne(0), sim_tokens=sim, labels=LABELS, **kwargs)


@pytest.mark.parametrize("mode", ["flat", "item"])
def test_item_order_and_c2_binding(mode):
    model = model_for(mode).eval()
    original = predict(model)["logits"][:, 1:]
    for indices in ([3, 4, 5, 0, 1, 2], [0, 1, 5, 3, 4, 2]):
        changed = predict(model, SIM[:, indices])["logits"][:, 1:]
        delta = (original - changed).abs().max()
        if mode == "item":
            assert delta > 1e-4
        else:
            assert delta <= 1e-6


def test_bos_isolation_and_empty_backward():
    model = model_for(shs_use_gap=True, shs_bucket_dropout=0.5).eval()
    original = predict(model, sim_gaps=GAPS)["logits"]
    for sim, gaps in ((SIM.flip(0), GAPS), (SIM, GAPS + 1)):
        changed = predict(model, sim, sim_gaps=gaps)["logits"]
        assert torch.equal(original[:, 0], changed[:, 0])
        assert (original[:, 1:] - changed[:, 1:]).abs().max() > 1e-4
    model.train()
    empty, zeros = torch.zeros_like(SIM), torch.zeros_like(GAPS)
    hidden, mask = model.encode_sim_with_mask(empty, sim_gaps=zeros)
    assert not mask.any() and not hidden.count_nonzero()
    out = predict(model, empty, sim_gaps=zeros)
    assert out["avg_gate"] == 0 and not out["per_sample_gate"].any()
    assert out["logits"].isfinite().all()
    out["loss"].backward()
    assert all(
        p.grad is not None and p.grad.isfinite().all() for p in model.parameters()
    )


@pytest.mark.parametrize("mode", ["flat", "item"])
def test_whole_bucket_dropout_per_sample_and_eval(mode):
    model = model_for(mode, shs_bucket_dropout=0.5).eval()
    full = predict(model)
    fallback = predict(model, sim_mask=torch.zeros_like(SIM))
    assert (full["per_sample_gate"] > 0).all() and fallback["avg_gate"] == 0
    model.train()
    # With all other dropout disabled this seed drops only the first bucket.
    torch.manual_seed(0)
    mixed = predict(model)
    assert mixed["per_sample_gate"][0] == 0 and mixed["per_sample_gate"][1] > 0
    assert torch.equal(mixed["logits"][0], fallback["logits"][0])
    assert torch.equal(mixed["logits"][1], full["logits"][1])
    model.shs_bucket_dropout = 0.999999
    torch.manual_seed(0)
    dropped = predict(model)
    assert dropped["avg_gate"] == 0
    assert torch.equal(dropped["logits"], fallback["logits"])
    assert torch.equal(predict(model.eval())["logits"], full["logits"])


@pytest.mark.parametrize("mode", ["detach", "end_to_end", "residual_embed"])
def test_gradient_paths_and_reverse_recency(mode):
    model = model_for(shs_grad_mode=mode, shs_num_layers=0)
    sim = SIM.clone()
    sim[0, :3] = 0
    hidden, mask = model.encode_sim_with_mask(sim)
    assert mask.tolist() == [[False, True], [True, True]]
    projected = model.sim_item_norm(
        model.sim_item_proj(model.shared(sim).reshape(2, 2, -1))
    )
    torch.testing.assert_close(
        hidden, (projected + model.sim_recency_emb.weight.flip(0)) * mask[..., None]
    )
    hidden.sum().backward()
    assert model.sim_item_proj.weight.grad.abs().sum() > 0
    if mode == "end_to_end":
        assert model.shared.weight.grad.abs().sum() > 0
    else:
        assert model.shared.weight.grad is None
    if mode == "residual_embed":
        weight = model.sim_residual_emb.weight
        assert not weight.count_nonzero() and not weight.grad[0].count_nonzero()
        assert weight.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "options",
    [
        {"shs_encoder_mode": "bad"},
        {"shs_grad_mode": "bad"},
        {"shs_num_layers": -1},
        {"shs_use_gap": True},
        {"shs_num_layers": 1},
        {"shs_bucket_dropout": 1.0},
        {"shs_bucket_dropout": -0.1},
    ],
)
def test_invalid_config(options):
    with pytest.raises(ValueError, match="shs_"):
        model_for("flat", **options)


def test_invalid_item_inputs():
    model = model_for(shs_use_gap=True)
    for tokens in (SIM[0], SIM[:, :-1], SIM.repeat(1, 2)):
        with pytest.raises(ValueError):
            model.encode_sim_with_mask(tokens, sim_gaps=GAPS)
    with pytest.raises(ValueError, match="triplet"):
        model.encode_sim_with_mask(SIM, SIM.ne(3), GAPS)
    for gaps in (None, GAPS[:, :1]):
        with pytest.raises(ValueError, match="sim_gaps"):
            model.encode_sim_with_mask(SIM, sim_gaps=gaps)


def test_gap_buckets_prefix_only_alignment_and_cap():
    target = 65538
    seq = np.full(target + 3, 4, dtype=np.int32)
    seq[[0, target - 16, target - 7, target - 3]] = [0, 1, 2, 3]
    frame = pd.DataFrame(
        {"user_idx": [0], "target_pos": [target], "target_item_idx": [0]}
    )

    def build():
        return build_shs_features(
            UserSequenceStore.from_sequences([seq]),
            {"train": frame, "val": frame},
            RAW,
            TOK,
            np.empty((2, 0)),
            2,
            short_seq_len=2,
            max_retrieval_len=5,
            return_gaps=True,
        )

    tokens, stats, gaps = build()
    seq[target:] = [1, 2, 3]
    after, new_stats, new_gaps = build()
    assert stats == new_stats
    assert gaps["train"].shape == (1, 5) and gaps["val"].shape == (1, 2, 5)
    for split in gaps:
        assert gaps[split].dtype == np.uint8
        np.testing.assert_array_equal(tokens[split], after[split])
        np.testing.assert_array_equal(gaps[split], new_gaps[split])
        valid = (tokens[split].reshape(*gaps[split].shape, 3) != 0).all(-1)
        np.testing.assert_array_equal(valid, gaps[split] != 0)
        assert (gaps[split][valid] <= 16).all()
    np.testing.assert_array_equal(gaps["train"], gaps["val"][:, 0])
    for code in range(2):
        pos = np.flatnonzero(RAW[seq[: target - 2], 0] == code)[-5:]
        expected = [min(15, math.floor(math.log2(target - p))) + 1 for p in pos]
        np.testing.assert_array_equal(
            gaps["val"][0, code], [0] * (5 - len(pos)) + expected
        )
        np.testing.assert_array_equal(
            tokens["val"][0, code, -3 * len(pos) :], TOK[seq[pos]].ravel()
        )


@torch.no_grad()
def test_beams_exact_enumeration_and_counterfactuals():
    model = model_for(shs_use_gap=True, shs_bucket_dropout=0.5).eval()
    tokens = SIM.repeat(2, 1, 1)
    tokens[0, 1, :3] = 0
    tokens[1, 0] = 0
    gaps = torch.tensor([[[5, 2], [0, 4]], [[0, 0], [6, 3]]])
    trie = SIDTrie(TOK, VOCAB)
    args = {
        "model": model,
        "history_tokens": HIST,
        "history_mask": HIST.ne(0),
        "trie": trie,
        "all_sim_tokens": tokens,
        "all_sim_mask": None,
        "all_sim_gaps": gaps,
    }
    beam = beam_search_generate(**args, beam_size=8, return_diagnostics=True)
    staged = staged_beam_search_generate(
        **args, beam_widths=(8, 8, 8), target_sids=LABELS, decoder_chunk_size=3
    )
    assert torch.equal(beam["preds"], staged["preds"])
    torch.testing.assert_close(beam["scores"], staged["scores"])
    lengths = gaps.ne(0).sum(2).gather(1, beam["preds"][:, :, 0] - 1)
    assert torch.equal(lengths, beam["ret_lengths"])
    assert staged["probe"]["true_c0_ret_len"].tolist() == [2, 2]

    first = torch.tensor([[2, 1], [1, 2]])
    for mode in ("off", "true_only", "wrong_only"):
        keep = {
            "off": torch.zeros_like(first, dtype=torch.bool),
            "true_only": first == LABELS[:, :1],
            "wrong_only": first != LABELS[:, :1],
        }[mode]
        hidden, mask = _retrieval(model, first, tokens, None, mode, LABELS, gaps)
        assert not hidden[~keep.flatten()].count_nonzero()
        assert not mask[~keep.flatten()].any()
        actual = staged_beam_search_generate(**args, shs_mode=mode, target_sids=LABELS)
        active = torch.zeros_like(keep).scatter(1, first - 1, keep)
        masked = args | {"all_sim_mask": tokens.ne(0) & active[..., None]}
        expected = staged_beam_search_generate(**masked)
        torch.testing.assert_close(actual["scores"], expected["scores"])
        assert torch.equal(actual["preds"], expected["preds"])

    counts = np.arange(len(TOK))
    exact = exact_full_catalog_rank(
        **args,
        sid_to_items=build_sid_to_items(TOK, counts),
        item_counts=counts,
        max_k=len(TOK),
        expand_chunk_per_user=1,
        decoder_chunk_size=2,
    )
    # Full Cartesian catalog: all siblings at each depth are legal. Teacher-force each
    # path independently, including the smoothed item prior for a colliding SID.
    scores = []
    for item, (root, b, c) in enumerate(TOK.tolist()):
        labels = torch.tensor([[root, b, c]]).expand(len(HIST), -1)
        logits = model(
            HIST,
            HIST.ne(0),
            tokens[:, root - 1],
            labels=labels,
            sim_gaps=gaps[:, root - 1],
        )["logits"]
        path = torch.zeros(len(HIST))
        for d, token in enumerate((root, b, c)):
            start, end = VOCAB.layer_token_range(d)
            path += logits[:, d, start:end].log_softmax(-1)[:, token - start]
        matching = (beam["preds"] == labels[:, None]).all(-1)
        torch.testing.assert_close(beam["scores"][matching], path)
        same = (TOK == TOK[item]).all(-1)
        scores.append(path + math.log((counts[item] + 1) / (counts[same] + 1).sum()))
    values, indices = torch.stack(scores, 1).sort(descending=True)
    np.testing.assert_array_equal(exact["pred_items"], indices.numpy())
    np.testing.assert_allclose(
        exact["pred_item_scores"], values.numpy(), atol=1e-5, rtol=0
    )


def test_legacy_checkpoint_keys_and_controlled_configs():
    base = load_config(BASE, EXPS / "v3_glass_centered_tier.yaml")
    vocab = SIDVocab(base["tokenizer"]["codebook_sizes"])
    assert vocab.codebook_sizes == [64, 128, 128] and not base["features"]["use_sn"]
    assert base["model"]["d_model"] == 96
    assert base["train"]["epochs"] == 46 and base["train"]["lr"] == 1e-4
    assert base["train"]["weight_decay"] == 0.01
    flat = GLASS(vocab, load_config(BASE, EXPS / "v4_p1_shs_drop.yaml"))
    for name in (REFS[0], "v3_glass_centered_tier"):
        state = GLASS(vocab, load_config(BASE, EXPS / f"{name}.yaml")).state_dict()
        # Sorted legacy state_dict keys from 58b96e2, independent of the new defaults.
        digest = hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest()
        assert (
            digest == "ee7a354c9566894ce850dc7ef17ae1d00b5771f9fab6897b99e7f021e500acfe"
        )
        flat.load_state_dict(state, strict=True)
    for name, (mode, use_gap, drop) in VARIANTS.items():
        cfg = load_config(BASE, EXPS / f"{name}.yaml")
        expected = {"shs_encoder_mode": mode, "shs_bucket_dropout": drop}
        if mode == "item":
            expected.update(
                shs_use_recency_pos=True, shs_use_gap=use_gap, shs_num_layers=1
            )
        assert cfg == base | {"model": base["model"] | expected}


@pytest.fixture
def drive():
    with TemporaryDirectory(prefix="glass p1 ") as folder:
        yield Path(folder)


@pytest.fixture
def frozen(drive):
    source = drive / "artifacts/kuairec"
    stage1, stage2 = source / "stage1", source / "stage2_64_128_128"
    for folder in (stage1, stage2, source / "stage2_emb"):
        folder.mkdir(parents=True)
    seqs = np.array([[0, 4, 1, 2, 3, 0, 2], [6, 7, 4, 3, 5, 6, 1]])
    UserSequenceStore.from_sequences(list(seqs)).save(stage1 / "user_sequences.npz")
    pd.DataFrame({"item_idx": range(len(RAW))}).to_parquet(stage1 / "item_meta.parquet")
    for split, pos in (("train", 5), ("val", 6)):
        pd.DataFrame(
            {"user_idx": [0, 1], "target_pos": pos, "target_item_idx": seqs[:, pos]}
        ).to_parquet(stage1 / f"{split}_samples.parquet")
    (stage1 / "test_samples.parquet").write_bytes(b"must not be copied")
    vocab = SIDVocab([64, 128, 128])
    vocab.save(stage2 / "vocab.json")
    tokens = vocab.encode_raw(RAW)
    np.save(stage2 / "item_to_sid_raw.npy", RAW)
    np.save(stage2 / "item_to_sid_tok.npy", tokens)
    np.save(source / "stage2_emb/item_emb.npy", np.eye(len(RAW), dtype=np.float32))
    save_json(
        build_sid_to_items(tokens, np.ones(len(RAW), dtype=int)),
        stage2 / "sid_to_items.json",
    )
    return source


@pytest.mark.parametrize("split", ["train", "val"])
def test_dataset_gap_loading_validation_and_opt_in(frozen, split):
    prefix, key = (
        ("train_sim", "sim_gaps")
        if split == "train"
        else ("val_all_sim", "all_sim_gaps")
    )
    folder = frozen / STAGE3
    folder.mkdir()
    args = (frozen / "stage1", frozen / "stage2_64_128_128", folder, split)
    opts = {"short_seq_len": 2, "include_sidtier": False}
    tokens = SIM.numpy() if split == "train" else SIM.repeat(2, 1, 1).numpy()
    np.save(folder / f"{prefix}_tokens.npy", tokens)
    assert key not in GlassDataset(*args, **opts)[0]
    with pytest.raises(ValueError, match="requires"):
        GlassDataset(*args, **opts, include_sim=False, include_sim_gaps=True)
    path = folder / f"{prefix}_gaps.npy"
    gaps = np.ones((*tokens.shape[:-1], 2), dtype=np.uint8)
    np.save(path, gaps)
    for preload in (False, True):
        dataset = GlassDataset(
            *args, **opts, preload=preload, use_mmap=False, include_sim_gaps=True
        )
        batch = next(iter(build_dataloader(dataset, 2, False)))
        assert batch[key].dtype == torch.long
        np.testing.assert_array_equal(batch[key], gaps)
        assert torch.equal(batch[key][1], dataset[1][key])
    for invalid in (gaps[..., :1], gaps * 0, gaps * 17):
        np.save(path, invalid)
        with pytest.raises(ValueError, match="SHS gaps"):
            GlassDataset(*args, **opts, include_sim_gaps=True)


def test_cell12_val_only_cpu_resume_and_force(drive, frozen, monkeypatch):
    cells = load_json(NOTEBOOK)["cells"]
    assert len(cells) >= 12 and cells[11]["id"] == "step-12"
    # Pin the original bytes through Cell 11's closing brace at 58b96e2.
    prefix = NOTEBOOK.read_bytes().split(b',\n  {\n   "cell_type": "code",\n   "id": "step-12"', 1)[0]
    assert (
        hashlib.sha256(prefix).hexdigest()
        == "af91e6f4659df24d6cb5b1295e777db2ff9ab5c733243635857050a0b2331ff3"
    )
    program = drive / "step12.py"
    program.write_text("".join(cells[11]["source"]), encoding="utf-8")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    cfg = load_config(BASE)
    cfg["data"]["short_seq_len"] = 2
    cfg["features"]["max_retrieval_len"] = 3
    cfg["model"].update(SMALL)
    config = drive / "small.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    def save(folder, settings, model):
        folder.mkdir(parents=True)
        (folder / "config_resolved.yaml").write_text(
            yaml.safe_dump(settings), encoding="utf-8"
        )
        torch.save(model.state_dict(), folder / "best_model.pth")

    for name in REFS:
        settings = load_config(config, EXPS / f"{name}.yaml")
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
    output = drive / "runs_v4/phase1"
    cache = drive / "cache"
    source_files = {f: f.read_bytes() for f in frozen.rglob("*") if f.is_file()}

    def run(script, *args):
        calls.append(script)
        cmd = [str(ROOT / f"scripts/{script}.py"), *map(str, args)]
        if script == "04_build_features":
            assert "--no-sn" in args and "test" not in args
            cmd.extend(["--config", str(config)])
        elif script == "05_train_glass":
            assert "--skip-test" in args and args[args.index("--seed") + 1] == 2025
            assert args[args.index("--num-workers") + 1] == 0
            assert args[args.index("--expansion-strategy") + 1] == "joint_posterior"
            cmd.extend(["--config", str(config), "--epochs", "1", "--device", "cpu"])
        else:
            assert script == "11_v4_architecture_probe"
            assert args.count("--spec") == 6 and args.count("--compare") == 12
            assert "--skip-exact" in args and "--skip-counterfactuals" not in args
            cmd.extend(["--device", "cpu"])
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
    runpy.run_path(str(program), init_globals=env)
    expected = [
        "04_build_features",
        *(["05_train_glass"] * 4),
        "11_v4_architecture_probe",
    ]
    assert calls == expected
    assert not list(cache.rglob("test_*")) and not list(output.rglob("test_*"))
    assert not list(drive.rglob("*.part"))
    saved = drive / "artifacts_v4/text_source" / STAGE3
    assert (saved / ".complete").is_file()
    report = load_json(output / "probe/v4_phase0_probe_report.json")
    assert report["split"] == "val" and set(report["runs"]) == {
        *VARIANTS,
        *REFS,
        "sasrec",
    }
    widths = {"20,20,20", "64,48,40"}
    for name in VARIANTS:
        assert load_json(output / name / "train_meta.json")["skipped_test"]
        result = report["runs"][name]
        assert set(result["search_curve"]) == set(result["step2_breakdown"]) == widths
        shs = result["counterfactuals"]["shs"]
        assert set(shs) == widths
        for row in shs.values():
            assert set(row["modes"]) == {"on", "off", "true_only", "wrong_only"}
        for ref in (*REFS, "sasrec"):
            assert set(report["paired_bootstrap"][f"{name}:{ref}"]) == widths

    env["CACHE"] = drive / "fresh_cache"
    calls.clear()
    resumed = runpy.run_path(str(program), init_globals=env)
    assert not calls
    for name in ("train_sim_gaps.npy", "val_all_sim_gaps.npy"):
        assert (resumed["V4_TEXT"] / STAGE3 / name).read_bytes() == (
            saved / name
        ).read_bytes()
    env.update(FORCE_RERUN=True, run=lambda script, *args: calls.append(script))
    runpy.run_path(str(program), init_globals=env)
    assert calls == expected
    assert source_files == {f: f.read_bytes() for f in frozen.rglob("*") if f.is_file()}
