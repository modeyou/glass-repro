"""Build dimension-matched centered-text and strict-prefix CF artifacts."""

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kuairec import UserSequenceStore
from src.tokenizer.cf_fusion import (
    build_strict_prefix_cf_matrix,
    build_v3_embedding_variants,
    compute_strict_prefix_cutoffs,
    fit_truncated_svd_item_vectors,
)
from src.utils.io import ensure_dir, load_json, save_json


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-artifact-dir", type=Path, required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    parser.add_argument("--cf-dim", type=int, default=64)
    parser.add_argument("--cf-weight", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument(
        "--defer-test",
        action="store_true",
        help="Leave copying the held-out split to Stage E",
    )
    args = parser.parse_args()
    stage1 = args.source_artifact_dir / "stage1"
    seq_path, train_path = (
        stage1 / "user_sequences.npz",
        stage1 / "train_samples.parquet",
    )
    store = UserSequenceStore.load(seq_path)
    train = pd.read_parquet(
        train_path, columns=["user_idx", "target_pos", "target_item_idx"]
    )
    stats = load_json(stage1 / "stats.json")
    emb = np.load(args.source_artifact_dir / "stage2_emb/item_emb.npy")
    if (
        emb.ndim != 2
        or not emb.size
        or not np.isfinite(emb).all()
        or stats["num_items"] != len(emb)
        or stats["num_users"] != store.num_users
        or stats.get("num_train", len(train)) != len(train)
        or train.empty
    ):
        raise ValueError("Inconsistent Stage 1 statistics or item embeddings")
    cutoffs = compute_strict_prefix_cutoffs(store, train)
    targets = train.target_item_idx.to_numpy()
    if targets.dtype.kind not in "iu" or np.any((targets < 0) | (targets >= len(emb))):
        raise ValueError("Invalid training item indices")
    indices = store.offsets[train.user_idx.to_numpy()] + train.target_pos.to_numpy()
    if not np.array_equal(store.items[indices], targets):
        raise ValueError("Stage 1 target indices disagree with the sequence store")
    matrix, df = build_strict_prefix_cf_matrix(store, cutoffs, len(emb))
    cf, info = fit_truncated_svd_item_vectors(matrix, df, args.cf_dim, args.seed)
    b1, b2 = build_v3_embedding_variants(emb, cf, args.cf_weight)
    meta = {
        **info,
        "seed": args.seed,
        "cf_weight": args.cf_weight,
        "num_items": len(emb),
        "text_dim": emb.shape[1],
        "embedding_dim": b1.shape[1],
        "user_sequences_sha256": sha256(seq_path),
        "train_samples_sha256": sha256(train_path),
        "cutoffs_sha256": hashlib.sha256(cutoffs.astype("<i8").tobytes()).hexdigest(),
        "prefix_events": int(cutoffs.sum()),
    }
    variants = {"b1_centered_text": b1, "b2_cf_text": b2}
    for name, vectors in variants.items():
        root = args.out_root / name
        shutil.copytree(
            stage1,
            root / "stage1",
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("test_samples.parquet")
            if args.defer_test
            else None,
        )
        output = ensure_dir(root / "stage2_emb")
        np.save(output / "item_emb.npy", vectors)
        save_json({**meta, "variant": name}, output / "emb_meta.json")
    save_json(
        {**meta, "variants": list(variants)}, args.out_root / "v3_embeddings_meta.json"
    )
    print(
        f"Built {b1.shape} variants in {args.out_root}, CF coverage {info['cf_coverage_rate']:.2%}"
    )


if __name__ == "__main__":
    main()
