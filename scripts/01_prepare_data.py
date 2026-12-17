"""Prepare KuaiRec Stage 1 artifacts or inspect sequence length thresholds."""

import argparse
import sys
from pathlib import Path

# Support direct execution without installing the repository as a package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.kuairec import prepare_kuairec
from src.utils.io import load_config, setup_logger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--min-user-seq-len", type=int)
    parser.add_argument("--train-stride", type=int)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()

    overrides = {
        key: value
        for key, value in vars(args).items()
        if key in ("min_user_seq_len", "train_stride") and value is not None
    }
    cfg = load_config(args.config, cli_overrides={"data": overrides})
    raw = args.raw_dir or Path(cfg["dataset"]["raw_dir"])
    output = args.artifact_dir or Path(cfg["dataset"]["artifact_dir"])
    setup_logger("src.data.kuairec")
    stats = prepare_kuairec(raw, output, cfg, probe_only=args.probe_only)
    if args.probe_only:
        print("Probe complete. No artifacts written.")
        return
    print(
        f"Stage 1: {stats['num_users']} users, {stats['num_items']} items, "
        f"train/val/test = {stats['num_train']}/{stats['num_val']}/{stats['num_test']}\n"
        f"Average history = {stats['avg_historical_seq_len']:.2f}, "
        f"minimum required length = {stats['effective_min_len']}\n"
        f"Artifacts: {output / 'stage1'}"
    )


if __name__ == "__main__":
    main()
