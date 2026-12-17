"""Train the residual quantizer and freeze the best model's semantic IDs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer.rqvae import train_and_freeze_rqvae
from src.utils.io import load_config, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--codebook-sizes", nargs="+", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()
    overrides = {
        key: value
        for key, value in vars(args).items()
        if key in ("codebook_sizes", "epochs") and value is not None
    }
    cfg = load_config(args.config, cli_overrides={"tokenizer": overrides})
    root = args.artifact_dir or Path(cfg["dataset"]["artifact_dir"])
    sizes = cfg["tokenizer"]["codebook_sizes"]
    output = root / ("stage2_" + "_".join(map(str, sizes)))
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    items = np.load(root / "stage2_emb/item_emb.npy")
    samples = pd.read_parquet(
        root / "stage1/train_samples.parquet", columns=["target_item_idx"]
    )
    targets = samples["target_item_idx"].to_numpy()
    if np.any((targets < 0) | (targets >= len(items))):
        raise ValueError("Training target outside the embedding matrix")
    counts = np.bincount(targets, minlength=len(items))
    setup_logger("src.tokenizer.rqvae")
    report = train_and_freeze_rqvae(items, output, cfg, counts, device)
    print(f"Frozen {report['unique_sids']} unique SIDs for {len(items)} items in {output}")


if __name__ == "__main__":
    main()
