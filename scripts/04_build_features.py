"""Build per-split SID-Tier histograms, SHS buckets and optional semantic neighbors."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kuairec import UserSequenceStore
from src.features.semantic_search import (
    build_shs_features,
    compute_code_sim_and_neighbors,
)
from src.features.sid_tier import (
    SIDTIER_MODES,
    compute_layer0_prototypes,
    compute_sidtier_for_splits,
    sidtier_bin_occupancy,
    stage3_dirname,
)
from src.tokenizer.vocab import SIDVocab
from src.utils.io import ensure_dir, load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--codebook-sizes", nargs="+", type=int)
    sn = parser.add_mutually_exclusive_group()
    sn.add_argument("--use-sn", action="store_true", default=None)
    sn.add_argument("--no-sn", dest="use_sn", action="store_false")
    parser.add_argument("--sn-threshold", type=int)
    parser.add_argument("--sn-top-k", type=int)
    parser.add_argument("--max-retrieval-len", type=int)
    parser.add_argument("--sidtier-mode", choices=SIDTIER_MODES)
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test"),
    )
    args = parser.parse_args()
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key in ("use_sn", "sn_threshold", "sn_top_k", "max_retrieval_len", "sidtier_mode")
        and value is not None
    }
    cfg = load_config(args.config, cli_overrides={"features": overrides})
    root = args.artifact_dir or Path(cfg["dataset"]["artifact_dir"])
    sizes = args.codebook_sizes or cfg["tokenizer"]["codebook_sizes"]
    if len(sizes) != 3:
        parser.error("Expected three codebook sizes")
    k0 = sizes[0]
    suffix = "_".join(map(str, sizes))
    stage1, stage2 = root / "stage1", root / f"stage2_{suffix}"
    options = cfg["features"]
    use_sn = options.get("use_sn", False)
    mode = options.get("sidtier_mode", "fixed")
    short_len = cfg["data"]["short_seq_len"]
    store = UserSequenceStore.load(stage1 / "user_sequences.npz")
    samples = {
        split: pd.read_parquet(stage1 / f"{split}_samples.parquet")
        for split in args.splits
    }
    emb = np.load(root / "stage2_emb/item_emb.npy")
    raw = np.load(stage2 / "item_to_sid_raw.npy")
    tokens = np.load(stage2 / "item_to_sid_tok.npy")
    if raw.shape != (len(emb), 3) or not np.array_equal(
        SIDVocab(sizes).encode_raw(raw), tokens
    ):
        raise ValueError("Stage 2 embeddings and raw/token SID tables do not match")
    prototypes = compute_layer0_prototypes(emb, raw[:, 0], k0)
    source = options.get("sn_source", "prototypes")
    if source == "codebook":
        import torch

        state = torch.load(stage2 / "rqvae_best.pth", map_location="cpu", weights_only=True)
        vectors = state["rq.vq.0.embedding.weight"].numpy()
    elif source == "prototypes":
        vectors = prototypes
    else:
        raise ValueError("features.sn_source must be prototypes or codebook")
    sim, neighbors = compute_code_sim_and_neighbors(vectors, options.get("sn_top_k", 3))
    tiers = compute_sidtier_for_splits(
        store, samples, emb, prototypes, short_len, options["sidtier_bins"],
        sidtier_mode=mode, item_c0=raw[:, 0],
    )
    buckets, stats, gaps = build_shs_features(
        store,
        samples,
        raw,
        tokens,
        neighbors,
        k0,
        short_len,
        max_retrieval_len=options.get("max_retrieval_len", 30),
        use_sn=use_sn,
        sn_threshold=options.get("sn_threshold", 10),
        return_gaps=True,
    )
    stats["sidtier_mode"] = mode
    if "train" in tiers:
        stats["sidtier_bin_occupancy"] = sidtier_bin_occupancy(
            tiers["train"], len(options["sidtier_bins"]) - 1
        )
    output = ensure_dir(root / stage3_dirname(sizes, use_sn, mode))
    np.save(output / "prototypes.npy", prototypes)
    np.save(output / "code_sim_matrix.npy", sim)
    np.save(output / "neighbor_table.npy", neighbors)
    for split in samples:
        np.save(output / f"{split}_sidtier.npy", tiers[split])
        prefix = "train_sim" if split == "train" else f"{split}_all_sim"
        np.save(output / f"{prefix}_tokens.npy", buckets[split])
        np.save(output / f"{prefix}_gaps.npy", gaps[split])
    stats_file = "feature_stats.json" if "train" in tiers else "eval_feature_stats.json"
    save_json(stats, output / stats_file)
    print(f"Stage 3 features saved to {output}")


if __name__ == "__main__":
    main()
