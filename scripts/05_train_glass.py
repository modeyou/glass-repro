"""Train a GLASS variant on frozen Stage 1-3 artifacts."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import GlassDataset, build_dataloader
from src.eval.trainer import GlassTrainer, resolve_num_workers
from src.inference.trie import SIDTrie
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab
from src.utils.io import load_config, load_json, set_seed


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
    parser.add_argument("--constraint-mode", choices=("none", "layer", "trie"))
    args = parser.parse_args()

    train_overrides = {
        key: value
        for key, value in vars(args).items()
        if key in ("epochs", "batch_size", "device", "seed", "constraint_mode")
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
    set_seed(train.get("seed", 2025))

    root = Path(cfg["dataset"]["artifact_dir"])
    sizes = cfg["tokenizer"]["codebook_sizes"]
    if len(sizes) != 3:
        parser.error("Expected three codebook sizes")
    suffix = "_".join(map(str, sizes))
    use_sn = cfg.get("features", {}).get("use_sn", False)
    stage1, stage2 = root / "stage1", root / f"stage2_{suffix}"
    stage3 = root / f"stage3_{suffix}_sn{int(use_sn)}"
    vocab = SIDVocab.load(stage2 / "vocab.json")
    if vocab.codebook_sizes != sizes:
        raise ValueError("Stage 2 vocabulary differs from configured codebook sizes")
    mapping = load_json(stage2 / "sid_to_items.json")
    loaders = {}
    for split in ("train", "val", "test"):
        dataset = GlassDataset(
            stage1, stage2, stage3, split, cfg["data"]["short_seq_len"]
        )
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
        )
    trie = SIDTrie(loaders["train"].dataset.item_to_sid_tok, vocab)
    name = args.override.stem if args.override else "glass_full"
    save_dir = args.save_dir or Path(train.get("save_dir", ROOT / "runs" / name))
    train["save_dir"] = str(save_dir)
    trainer = GlassTrainer(GLASS(vocab, cfg), cfg, trie, mapping, save_dir, device)
    trainer.fit(loaders["train"], loaders["val"], loaders["test"])
    print(f"Stage 4 results saved to {save_dir}")


if __name__ == "__main__":
    main()
