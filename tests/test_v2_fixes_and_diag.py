"""CPU proofs for the v2 ablations, fast paths and frozen v1 diagnostics."""

import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from torch.nn import functional as F

from src.data.dataset import GlassDataset, build_dataloader
from src.data.kuairec import UserSequenceStore
from src.eval.diagnostics import load_sid_datasets
from src.eval.trainer import GlassTrainer
from src.features.sid_tier import (
    compute_layer0_prototypes,
    compute_sidtier_for_splits,
    stage3_dirname,
)
from src.inference.trie import SIDTrie
from src.models.baselines import DualGR, SASRec
from src.models.glass import GLASS
from src.tokenizer.embedder import l2_normalize
from src.tokenizer.vocab import SIDVocab, build_sid_to_items
from src.utils.io import load_config, load_json, save_json

ROOT = Path(__file__).resolve().parents[1]
VOCAB = SIDVocab([3, 3, 2])
RAW = np.array([[0, 0, 0], [0, 0, 0], [1, 1, 1], [1, 1, 0], [2, 0, 1]], dtype=np.int16)
TOK = VOCAB.encode_raw(RAW)
SMALL = {
    "d_model": 12,
    "num_heads": 2,
    "d_kv": 4,
    "d_ff": 24,
    "num_encoder_layers": 1,
    "num_decoder_layers": 2,
    "dropout": 0.0,
}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def work_dir():
    with TemporaryDirectory(prefix="glass v2 ") as directory:
        yield Path(directory)


@pytest.mark.parametrize("cls", [GLASS, DualGR])
def test_init_scaling_loss_and_gradient(cls):
    torch.manual_seed(47)
    vocab = SIDVocab([64, 128, 128])
    options = dict(SMALL, d_model=96, use_sidtier=False)
    model = cls(vocab, {"model": options})
    labels = torch.stack(
        [torch.randint(*vocab.layer_token_range(d), (32,)) for d in range(3)], 1
    )
    history = labels.roll(1, 0).repeat(1, 3)
    args = (history, history.ne(0), history, history.ne(0))
    scaled = model(*args, labels=labels)
    uniform = np.log(vocab.codebook_sizes).mean()
    assert abs(scaled["loss"].item() - uniform) < 1.0
    assert scaled["loss"] < 10
    scaled["loss"].backward()
    norm = torch.stack([p.grad.norm() for p in model.parameters()]).norm()
    assert 0 < norm < 15
    raw = cls(vocab, {"model": dict(options, scale_logits=False, layer_wise_ce=False)})
    raw.load_state_dict(model.state_dict())
    unscaled = raw(*args, labels=labels)
    assert unscaled["loss"] > 40
    torch.testing.assert_close(unscaled["logits"] / np.sqrt(96), scaled["logits"])
    torch.testing.assert_close(
        unscaled["loss"],
        F.cross_entropy(unscaled["logits"].flatten(0, 1), labels.flatten()),
    )


def test_legal_ce_ignores_empty_depths_and_padded_labels():
    model = GLASS(VOCAB, {"model": SMALL})
    logits = torch.randn(5, 3, VOCAB.vocab_size, requires_grad=True)
    labels = torch.tensor(TOK, dtype=torch.long)
    labels[:2, 0] = -100
    labels[:, 1] = -100
    manual = (
        F.cross_entropy(logits[2:, 0, 1:4], labels[2:, 0] - 1)
        + F.cross_entropy(logits[:, 2, 7:9], labels[:, 2] - 7)
    ) / 2
    loss = model._compute_loss(logits, labels)
    torch.testing.assert_close(loss, manual, rtol=0, atol=1e-6)
    loss.backward()
    assert not logits.grad[:, 1].any() and not logits.grad[:2, 0].any()
    assert model._compute_loss(logits, torch.full_like(labels, -100)) == 0


@pytest.mark.parametrize("legal", [False, True])
def test_train_accuracy_uses_loss_support(work_dir, monkeypatch, legal):
    cfg = {
        "model": dict(SMALL, use_shs=False, use_sidtier=False, layer_wise_ce=legal),
        "train": {},
    }
    model = GLASS(VOCAB, cfg)
    trainer = GlassTrainer(model, cfg, SIDTrie(TOK, VOCAB), {}, work_dir, "cpu")
    labels = torch.tensor(TOK, dtype=torch.long)
    logits = torch.zeros(len(labels), 3, VOCAB.vocab_size)
    logits.scatter_(2, labels.unsqueeze(-1), 1)
    logits[:, :, VOCAB.bos_id] = 2

    def forward(**kwargs):
        return {
            "logits": logits,
            "loss": model.shared.weight.sum(),
            "avg_gate": torch.tensor(0.0),
        }

    monkeypatch.setattr(model, "forward", forward)
    stats = trainer.train_epoch(
        [
            {
                "history_tokens": labels,
                "history_mask": labels.ne(0),
                "target_tokens": labels,
            }
        ]
    )
    assert [stats[f"acc_{i}"] for i in range(3)] == [float(legal)] * 3


@pytest.mark.parametrize("mode", ["adaptive", "fixed_0.5"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_empty_retrieval_is_exact_history(mode, dtype):
    model = GLASS(VOCAB, {"model": dict(SMALL, gate_mode=mode)}).to(dtype).eval()
    ids = torch.tensor(TOK, dtype=torch.long)
    inputs = {
        "history_tokens": ids,
        "history_mask": ids.ne(0),
        "labels": ids,
        "sidtier": torch.rand(len(ids), 12),
    }
    reference = model(**inputs, sim_tokens=None)
    mask = torch.zeros_like(ids)
    empty = model(**inputs, sim_tokens=ids, sim_mask=mask)
    torch.testing.assert_close(empty["logits"], reference["logits"], atol=1e-5, rtol=0)
    assert empty["avg_gate"] == 0 and not empty["per_sample_gate"].any()
    mask[1:] = 1
    mixed = model(**inputs, sim_tokens=ids, sim_mask=mask)
    assert torch.equal(mixed["logits"][0], reference["logits"][0])
    assert mixed["per_sample_gate"][0] == 0 and mixed["per_sample_gate"][1:].min() > 0


def test_anisotropic_tiers():
    rng = np.random.default_rng(9)
    emb = l2_normalize(rng.normal(size=(256, 32)) + 10)
    assert (emb @ emb.T).min() > 0.8
    c0 = np.arange(len(emb)) % 8
    prototypes = compute_layer0_prototypes(emb, c0, 8)
    store = UserSequenceStore.from_sequences(
        [rng.permutation(len(emb)) for _ in range(32)]
    )
    samples = {"train": pd.DataFrame({"user_idx": np.arange(32), "target_pos": 65})}
    for mode in ("fixed", "centered_fixed", "quantile"):
        tiers = compute_sidtier_for_splits(
            store, samples, emb, prototypes, 1, sidtier_mode=mode, item_c0=c0
        )["train"]
        mass = tiers.reshape(-1, 4).mean(0)
        if mode == "fixed":
            assert mass[3] > 0.95
        else:
            assert (mass > 0.05).sum() >= 3 and tiers.std(0).mean() > 0.01
            if mode == "quantile":
                np.testing.assert_allclose(mass, 0.25, atol=0.025)


def run_cli(monkeypatch, name, *args):
    script = str(ROOT / "scripts" / f"{name}.py")
    monkeypatch.setattr(sys, "argv", [script, *map(str, args)])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(script, run_name="__main__")


@pytest.fixture
def catalog(work_dir, monkeypatch):
    root = work_dir
    stage1, stage2 = root / "stage1", root / "stage2_3_3_2"
    for folder in (stage1, stage2, root / "stage2_emb"):
        folder.mkdir()
    seqs = np.array([[0, 3, 1, 4, 0, 3], [1, 3, 2, 0, 1, 4], [4, 2, 0, 1, 2, 0]])
    UserSequenceStore.from_sequences(list(seqs)).save(stage1 / "user_sequences.npz")
    pd.DataFrame({"item_idx": range(len(TOK))}).to_parquet(stage1 / "item_meta.parquet")
    for split, pos in (("train", [1, 3, 3]), ("val", [4] * 3), ("test", [5] * 3)):
        pd.DataFrame(
            {
                "user_idx": range(3),
                "target_pos": pos,
                "target_item_idx": seqs[np.arange(3), pos],
            }
        ).to_parquet(stage1 / f"{split}_samples.parquet")
    VOCAB.save(stage2 / "vocab.json")
    save_json(build_sid_to_items(TOK), stage2 / "sid_to_items.json")
    np.save(stage2 / "item_to_sid_raw.npy", RAW)
    np.save(stage2 / "item_to_sid_tok.npy", TOK)
    np.save(root / "stage2_emb/item_emb.npy", np.eye(len(TOK), dtype=np.float32))
    cfg = load_config(ROOT / "configs/kuairec.yaml")
    cfg["dataset"]["artifact_dir"] = str(root)
    cfg["tokenizer"]["codebook_sizes"] = VOCAB.codebook_sizes
    cfg["data"]["short_seq_len"] = 2
    cfg["features"].update(max_retrieval_len=2)
    cfg["train"]["eval_batch_size"] = 2
    cfg["model"].update(SMALL)
    config = root / "tiny.yaml"
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    run_cli(monkeypatch, "04_build_features", "--config", config)
    return root, cfg


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_preloaded_batches(catalog, split):
    root, _ = catalog
    args = (root / "stage1", root / "stage2_3_3_2", root / "stage3_3_3_2_sn0", split, 2)
    fast = GlassDataset(*args)
    lazy = GlassDataset(*args, preload=False)
    for name, tensor in fast._ram.items():
        assert tensor.is_contiguous()
        if name.endswith("_tokens"):
            assert tensor.dtype == torch.int16
    loaders = [build_dataloader(ds, 2, False) for ds in (fast, lazy)]
    for actual, expected in [
        *zip(*loaders),
        (fast[0], lazy[0]),
        (fast.__getitems__([2, 0, 2]), lazy.__getitems__([2, 0, 2])),
    ]:
        assert actual.keys() == expected.keys()
        for name in actual:
            assert actual[name].dtype == expected[name].dtype
            assert torch.equal(actual[name], expected[name])
    minimal = GlassDataset(*args, include_sidtier=False, include_sim=False)
    assert set(minimal[0]) == {
        "history_tokens",
        "history_mask",
        "target_tokens",
        "target_item_idx",
    }


@pytest.mark.parametrize("mode", ["centered_fixed", "quantile"])
def test_separate_stage3_modes(catalog, monkeypatch, mode):
    root, cfg = catalog
    original = root / "stage3_3_3_2_sn0"
    before = {p.name: p.read_bytes() for p in original.iterdir()}
    run_cli(
        monkeypatch,
        "04_build_features",
        "--config",
        root / "tiny.yaml",
        "--sidtier-mode",
        mode,
    )
    assert before == {p.name: p.read_bytes() for p in original.iterdir()}
    folder = root / stage3_dirname(VOCAB.codebook_sizes, False, mode)
    assert folder.name == original.name + "_" + mode
    stats = load_json(folder / "feature_stats.json")
    assert stats["sidtier_mode"] == mode
    assert sum(stats["sidtier_bin_occupancy"]) == pytest.approx(1)
    cfg["features"]["sidtier_mode"] = mode
    datasets, _, _ = load_sid_datasets(cfg, ["train"])
    assert Path(datasets["train"].sidtier.filename).parent == folder


def test_vectorized_trie_all_prefixes():
    trie = SIDTrie(TOK, VOCAB)
    ids = torch.arange(-1, VOCAB.vocab_size + 1)
    prefixes = torch.cartesian_prod(ids, ids)
    expected = torch.tensor(
        [
            [(a, b, t) in trie.valid_triplets for t in range(VOCAB.vocab_size)]
            for a, b in prefixes.tolist()
        ]
    )
    assert torch.equal(trie.allowed_mask(prefixes, 2, prefixes.device), expected)
    assert trie._device_cache[prefixes.device][2] is trie.l2_table
    assert trie.l2_table.dtype == torch.bool and trie.l2_table.shape == (3, 3, 2)


def test_frozen_diagnostic_cli(catalog, monkeypatch):
    root, cfg = catalog
    sas = root / "runs/sasrec/best_model.pth"
    glass = root / "runs/glass_full/best_model.pth"
    for path in (sas, glass):
        path.parent.mkdir(parents=True)
    params = {
        "num_items": len(TOK),
        "d_model": 8,
        "num_heads": 2,
        "num_layers": 1,
        "max_seq_len": 4,
    }
    model = SASRec(**params)
    # A uniform catalog makes c0=0 and c0=1 tied. Give item 4 the highest
    # individual logit but let the combined mass of items 0 and 1 win.
    with torch.no_grad():
        model.norm.weight.zero_()
        model.norm.bias.fill_(1)
        model.item_emb.weight[1:].zero_()
        model.item_emb.weight[1:3, 0] = 1
        model.item_emb.weight[5, 0] = 1.5
    torch.save(model.state_dict(), sas)
    sas.with_name("config_resolved.yaml").write_text(
        yaml.safe_dump({**cfg, "model": params})
    )
    cfg["model"].pop("scale_logits")
    cfg["model"].pop("layer_wise_ce")
    old = GLASS(VOCAB, cfg).state_dict()
    torch.save(
        {k.replace("sidtier_mlp.4.", "sidtier_mlp.3."): v for k, v in old.items()},
        glass,
    )
    glass.with_name("config_resolved.yaml").write_text(yaml.safe_dump(cfg))
    run_cli(
        monkeypatch,
        "08_diagnose_v1_bottlenecks",
        "--config",
        root / "tiny.yaml",
        "--artifact-dir",
        root,
        "--sasrec-ckpt",
        sas,
        "--glass-ckpt",
        glass,
        "--device",
        "cpu",
        "--max-val-samples",
        2,
    )
    report = load_json(root / "v1_bottleneck_report.json")
    tier = report["sidtier_check"]
    assert len(tier["cosine_quantiles"]) == 7 and len(tier["bin_occupancy"]) == 4
    assert 0 <= tier["low_std_fraction"] <= 1 and tier["effective_rank"] > 0
    codes = report["codebook_check"]
    assert codes["single_branch_ratio_catalog"] == pytest.approx(3 / 5)
    assert codes["single_branch_ratio_val"] == pytest.approx(2 / 3)
    assert codes["collision_rate_catalog"] == pytest.approx(1 / 5)
    assert codes["collision_rate_val"] == pytest.approx(2 / 3)
    assert codes["collision_rate_test"] == pytest.approx(1 / 3)
    assert report["sasrec_projection_check"] == pytest.approx(
        {"c0_R@1": 2 / 3, "c0_R@20": 1, "c01_R@20": 1, "item_R@20": 1}
    )
    checks = report["glass_intervention_check"]
    assert (
        checks["num_samples"] == 2
        and not checks["scale_logits"]
        and not checks["layer_wise_ce"]
    )
    for name in ("original", "shuffled_tier", "mean_tier", "empty_shs"):
        assert all(np.isfinite(checks[name][f"nll_{i}"]) for i in range(3))
    assert checks["original"]["nll_0"] == checks["empty_shs"]["nll_0"]
