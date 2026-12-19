"""Measure frozen v1 SID-Tier, codebook, SASRec projection and GLASS bottlenecks."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import GlassDataset, build_dataloader
from src.features.sid_tier import SIDTIER_MODES, sidtier_bin_occupancy, stage3_dirname
from src.models.baselines import IDSeqDataset, SASRec
from src.models.glass import GLASS
from src.tokenizer.embedder import l2_normalize
from src.tokenizer.vocab import SIDVocab
from src.utils.io import load_config, save_json


def entropy(counts):
    positive = counts[counts > 0]
    p = positive / positive.sum()
    return float(-p @ np.log(p))


def sidtier_check(emb, prototypes, tiers):
    cosines = np.clip(l2_normalize(emb) @ l2_normalize(prototypes).T, -1, 1)
    percentiles = [1, 10, 25, 50, 75, 90, 99]
    if not len(tiers) or tiers.shape[1:] != (4 * len(prototypes),):
        raise ValueError("Expected nonempty four-bin v1 SID-Tier features")
    centered = tiers.astype(np.float64)
    centered -= centered.mean(axis=0)
    # The small Gram matrix has the squared singular values of the centered data.
    gram = centered.T @ centered / len(tiers)
    variance = np.linalg.eigvalsh(gram).clip(min=0)
    total = variance.sum()
    return {
        "cosine_quantiles": dict(
            zip(
                [f"p{q:02}" for q in percentiles],
                np.percentile(cosines, percentiles).tolist(),
            )
        ),
        "bin_occupancy": sidtier_bin_occupancy(tiers, 4),
        "low_std_fraction": float((np.sqrt(gram.diagonal()) < 1e-3).mean()),
        "effective_rank": float(np.exp(entropy(variance))) if total else 0.0,
        "top5_variance_ratio": float(variance[-5:].sum() / total) if total else 0.0,
    }


def codebook_check(raw, sizes, targets):
    layers = []
    for d, size in enumerate(sizes):
        h = entropy(np.bincount(raw[:, d], minlength=size))
        layers.append(
            {"layer": d, "K": size, "H": h, "effective_ratio": float(np.exp(h) / size)}
        )

    # Count distinct continuations, not items sharing the same full SID.
    unique, inverse, counts = np.unique(
        raw, axis=0, return_inverse=True, return_counts=True
    )
    collision = counts[inverse.reshape(-1)] > 1
    branches = np.zeros(sizes[:2], dtype=np.int64)
    np.add.at(branches, (unique[:, 0], unique[:, 1]), 1)
    single = branches[raw[:, 0], raw[:, 1]] == 1
    return {
        "layers": layers,
        "single_branch_ratio_catalog": float(single.mean()),
        "single_branch_ratio_val": float(single[targets["val"]].mean()),
        # Match Stage 2's excess-item rate, and separately measure SID ambiguity.
        "collision_rate_catalog": (len(raw) - len(unique)) / len(raw),
        "ambiguous_item_fraction_catalog": float(collision.mean()),
        **{
            f"collision_rate_{split}": float(collision[idx].mean())
            for split, idx in targets.items()
        },
    }


def checkpoint_config(path, base):
    resolved = path.with_name("config_resolved.yaml")
    if resolved.is_file():
        return load_config(resolved)
    print(f"Missing {resolved}, using base configuration for {path}", file=sys.stderr)
    return base


@torch.inference_mode()
def sasrec_projection_check(path, cfg, stage1, raw, sizes, device):
    options = cfg["model"]
    length = options.get("max_seq_len", cfg["data"]["short_seq_len"])
    dataset = IDSeqDataset(stage1, "val", length)
    if dataset.num_items != len(raw) or options.get("num_items", len(raw)) != len(raw):
        raise ValueError("SASRec and SID catalogs differ in size")
    model = SASRec(
        len(raw),
        max_seq_len=length,
        d_model=options.get("d_model", 96),
        num_heads=options.get("num_heads", 8),
        num_layers=options.get("num_layers", 2),
        dropout=options.get("dropout", 0.1),
    )
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.to(device).eval()
    codes = torch.as_tensor(raw, dtype=torch.long, device=device)
    k0, k1, _ = sizes
    c0 = codes[:, 0]
    c01 = c0 * k1 + codes[:, 1]
    hits = torch.zeros(4, dtype=torch.long, device=device)

    def project(probs, groups, width):
        scores = probs.new_zeros(len(probs), width)
        return scores.scatter_add_(1, groups.expand_as(probs), probs)

    def recall(scores, truth, k):
        predicted = scores.topk(min(k, scores.size(1)), dim=1).indices
        return predicted.eq(truth[:, None]).any(1).sum()

    for batch in build_dataloader(
        dataset, cfg["train"].get("eval_batch_size", 128), False
    ):
        targets = batch["target_item_idx"].to(device)
        logits = model(
            batch["history_items"].to(device), batch["history_mask"].to(device)
        )["logits"]
        probs = logits.softmax(-1)

        first = project(probs, c0, k0)
        pairs = project(probs, c01, k0 * k1)
        hits += torch.stack(
            [
                recall(first, c0[targets], 1),
                recall(first, c0[targets], 20),
                recall(pairs, c01[targets], 20),
                recall(logits, targets, 20),
            ]
        )
    keys = ("c0_R@1", "c0_R@20", "c01_R@20", "item_R@20")
    return dict(zip(keys, (hits.double() / len(dataset)).tolist()))


@torch.inference_mode()
def glass_intervention_check(path, cfg, root, stage2, vocab, limit, device):
    if cfg["tokenizer"]["codebook_sizes"] != vocab.codebook_sizes:
        raise ValueError("GLASS checkpoint requires a different SID table")
    features = cfg.get("features", {})
    stage3 = root / stage3_dirname(
        vocab.codebook_sizes,
        features.get("use_sn", False),
        features.get("sidtier_mode", "fixed"),
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    options = cfg["model"].copy()
    # Legacy checkpoints predate both switches and the extra MLP slot.
    if "sidtier_mlp.3.weight" in state:
        options.update(scale_logits=False, layer_wise_ce=False)
    model = GLASS(vocab, {**cfg, "model": options})
    if not model.use_sidtier or not model.use_shs:
        raise ValueError(
            "Interventions require a full GLASS checkpoint with Tier and SHS"
        )
    model.load_state_dict(state)
    model.to(device).eval()
    dataset = GlassDataset(
        root / "stage1", stage2, stage3, "val", cfg["data"]["short_seq_len"]
    )
    n = min(len(dataset), limit)
    train = cfg["train"]
    rng = np.random.default_rng(train.get("seed", 2025))
    rows = rng.permutation(len(dataset))[:n]
    tiers = torch.tensor(dataset.sidtier[rows], dtype=torch.float32, device=device)
    shuffled = tiers[torch.as_tensor(rng.permutation(n), device=device)]
    mean = np.load(stage3 / "train_sidtier.npy", mmap_mode="r").mean(
        0, dtype=np.float64
    )
    mean_tier = torch.tensor(mean, dtype=torch.float32, device=device).expand_as(tiers)
    conditions = {
        "original": tiers,
        "shuffled_tier": shuffled,
        "mean_tier": mean_tier,
        "empty_shs": tiers,
    }
    totals = {name: torch.zeros(vocab.depth, device=device) for name in conditions}
    batch_size = train.get("eval_batch_size", 128)
    for start in range(0, n, batch_size):
        part = slice(start, start + batch_size)
        batch = dataset.__getitems__(rows[part].tolist())
        labels = batch["target_tokens"]
        # Validation stores every bucket. Teacher forcing uses the true first code.
        bucket = labels[:, 0] - vocab.offsets[0]
        sim = batch["sim_tokens"][torch.arange(len(labels)), bucket].to(device)
        labels = labels.to(device)
        history = batch["history_tokens"].to(device)
        mask = batch["history_mask"].to(device)
        for name, tier in conditions.items():
            logits = model(
                history,
                mask,
                sidtier=tier[part],
                labels=labels,
                sim_tokens=None if name == "empty_shs" else sim,
            )["logits"]
            for d in range(vocab.depth):
                lo, hi = (
                    vocab.layer_token_range(d)
                    if model.layer_wise_ce
                    else (0, vocab.vocab_size)
                )
                totals[name][d] += F.cross_entropy(
                    logits[:, d, lo:hi], labels[:, d] - lo, reduction="sum"
                )
    return {
        "num_samples": n,
        "scale_logits": model.scale_logits,
        "layer_wise_ce": model.layer_wise_ce,
        **{
            name: {f"nll_{d}": value for d, value in enumerate((total / n).tolist())}
            for name, total in totals.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--sidtier-mode", choices=SIDTIER_MODES, default="fixed")
    parser.add_argument("--val-only", action="store_true")
    parser.add_argument("--sasrec-ckpt", type=Path)
    parser.add_argument("--glass-ckpt", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-val-samples", type=int, default=512)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    if args.max_val_samples < 1:
        parser.error("--max-val-samples must be positive")
    cfg = load_config(args.config)
    root = args.artifact_dir or Path(cfg["dataset"]["artifact_dir"])
    device = torch.device(args.device)
    sizes = cfg["tokenizer"]["codebook_sizes"]
    stage1 = root / "stage1"
    stage2 = root / ("stage2_" + "_".join(map(str, sizes)))
    stage3 = root / stage3_dirname(
        sizes, cfg["features"].get("use_sn", False), args.sidtier_mode
    )
    vocab = SIDVocab(sizes)
    raw = np.load(stage2 / "item_to_sid_raw.npy")
    tokens = np.load(stage2 / "item_to_sid_tok.npy")
    emb = np.load(root / "stage2_emb/item_emb.npy")
    prototypes = np.load(stage3 / "prototypes.npy")
    if (
        raw.shape != (len(emb), 3)
        or len(prototypes) != sizes[0]
        or not np.array_equal(vocab.encode_raw(raw), tokens)
    ):
        raise ValueError("Inconsistent embedding, prototype or SID tables")
    targets = {}
    for split in ("val",) if args.val_only else ("val", "test"):
        frame = pd.read_parquet(
            stage1 / f"{split}_samples.parquet", columns=["target_item_idx"]
        )
        idx = frame.target_item_idx.to_numpy(dtype=np.int64)
        if not len(idx) or np.any((idx < 0) | (idx >= len(raw))):
            raise ValueError(f"Missing or invalid {split} targets")
        targets[split] = idx
    report = {
        "sidtier_check": sidtier_check(
            emb, prototypes, np.load(stage3 / "train_sidtier.npy")
        ),
        "codebook_check": codebook_check(raw, sizes, targets),
    }
    for path in (args.sasrec_ckpt, args.glass_ckpt):
        if path and not path.is_file():
            print(f"Skipping missing checkpoint: {path}", file=sys.stderr)
    if args.sasrec_ckpt and args.sasrec_ckpt.is_file():
        report["sasrec_projection_check"] = sasrec_projection_check(
            args.sasrec_ckpt,
            checkpoint_config(args.sasrec_ckpt, cfg),
            stage1,
            raw,
            sizes,
            device,
        )
    if args.glass_ckpt and args.glass_ckpt.is_file():
        report["glass_intervention_check"] = glass_intervention_check(
            args.glass_ckpt,
            checkpoint_config(args.glass_ckpt, cfg),
            root,
            stage2,
            vocab,
            args.max_val_samples,
            device,
        )
    output = args.out or root / "v1_bottleneck_report.json"
    save_json(report, output)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
