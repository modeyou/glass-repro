"""Encode Stage 1 item text into shared, normalized semantic embeddings."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.tokenizer.embedder import extract_embeddings_from_stage1
from src.utils.io import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--model-name", dest="embedding_model")
    parser.add_argument("--batch-size", dest="embedding_batch_size", type=int)
    parser.add_argument("--device")
    args = parser.parse_args()

    overrides = {
        key: value
        for key, value in vars(args).items()
        if key in ("embedding_model", "embedding_batch_size") and value is not None
    }
    cfg = load_config(args.config, cli_overrides={"tokenizer": overrides})
    root = args.artifact_dir or Path(cfg["dataset"]["artifact_dir"])
    path = extract_embeddings_from_stage1(root, cfg, device=args.device)
    print(f"Item embeddings: {path}")


if __name__ == "__main__":
    main()
