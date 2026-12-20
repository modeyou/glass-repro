"""Train a GLASS variant on frozen Stage 1-3 artifacts."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.eval.diagnostics import load_sid_datasets
from src.eval.metrics import EXPANSION_STRATEGIES, load_train_item_counts
from src.eval.trainer import GlassTrainer, resolve_num_workers
from src.models.glass import GLASS
from src.utils.io import load_config, set_seed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--override", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--expansion-strategy", choices=EXPANSION_STRATEGIES)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--constraint-mode", choices=("none", "layer", "trie"))
    args = parser.parse_args()

    train_overrides = {
        key: value
        for key, value in vars(args).items()
        if key
        in (
            "epochs",
            "batch_size",
            "device",
            "seed",
            "constraint_mode",
            "expansion_strategy",
        )
        and value is not None
    }
    overrides = {"train": train_overrides}
    if args.artifact_dir is not None:
        overrides["dataset"] = {"artifact_dir": str(args.artifact_dir)}
    cfg = load_config(args.config, args.override, overrides)
    train = cfg["train"]
    device = torch.device(
        train.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    train["device"] = str(device)
    train["num_workers"] = resolve_num_workers(args.num_workers, device)
    seed = train.get("seed", 2025)
    set_seed(seed)

    if len(cfg["tokenizer"]["codebook_sizes"]) != 3:
        parser.error("Expected three codebook sizes")
    splits = ("train", "val") if args.skip_test else ("train", "val", "test")
    datasets, trie, mapping = load_sid_datasets(cfg, splits)
    counts = load_train_item_counts(
        Path(cfg["dataset"]["artifact_dir"]) / "stage1",
        len(datasets["train"].item_to_sid_tok),
    )
    loaders = {}
    for split, dataset in datasets.items():
        training = split == "train"
        batch_size = (
            train["batch_size"] if training else train.get("eval_batch_size", 128)
        )
        loaders[split] = build_dataloader(
            dataset,
            batch_size,
            shuffle=training,
            num_workers=train["num_workers"],
            pin_memory=device.type == "cuda",
            generator=torch.Generator().manual_seed(seed)
            if training and train.get("deterministic_loader", False)
            else None,
        )
    name = args.override.stem if args.override else "glass_full"
    save_dir = args.save_dir or Path(train.get("save_dir", ROOT / "runs" / name))
    train["save_dir"] = str(save_dir)
    model = GLASS(trie.vocab, cfg)
    if model.sidtier_c0_bias:
        model.set_sidtier_train_mean(datasets["train"].sidtier)
    trainer = GlassTrainer(model, cfg, trie, mapping, save_dir, device, counts)
    trainer.fit(
        loaders["train"], loaders["val"], loaders.get("test"), skip_test=args.skip_test
    )
    print(f"Stage 4 results saved to {save_dir}")


if __name__ == "__main__":
    main()
