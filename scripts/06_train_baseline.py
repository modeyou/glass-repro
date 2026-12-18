"""Train SASRec, HSTU or DualGR on the frozen KuaiRec splits."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.eval.diagnostics import amp_dtype, load_sid_datasets
from src.eval.metrics import compute_item_metrics
from src.eval.trainer import GlassTrainer
from src.models.baselines import HSTU, DualGR, IDSeqDataset, SASRec
from src.utils.io import ensure_dir, load_config, save_json, set_seed


@torch.inference_mode()
def evaluate_items(model, loader, device, dtype):
    model.eval()
    preds, targets = [], []
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        for batch in loader:
            topk = model.recommend_topk(
                batch["history_items"].to(device),
                batch["history_mask"].to(device),
                k=20,
            )
            preds.append(topk.cpu().numpy())
            targets.append(batch["target_item_idx"].numpy())
    if not targets:
        raise ValueError("Empty evaluation split")
    return compute_item_metrics(np.concatenate(preds), np.concatenate(targets))


def fit_id_model(model, loaders, cfg, output, device):
    """Use item-only validation for ID models, which require no semantic codes."""
    train = cfg["train"]
    epochs = train.get("epochs", 200)
    interval = train.get("eval_every", 2)
    patience = train.get("early_stop_patience", 50)
    if min(epochs, interval, patience) < 1:
        raise ValueError("epochs, eval_every and early_stop_patience must be positive")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train.get("lr", 1e-4),
        weight_decay=train.get("weight_decay", 0.01),
    )
    dtype = amp_dtype(device, train.get("amp", True))
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    checkpoint = output / "best_model.pth"
    best, best_epoch = -1.0, 0
    with (output / "train_history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            model.train()
            total = torch.zeros((), device=device)
            count = 0
            for batch in loaders["train"]:
                inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device.type, dtype=dtype, enabled=dtype is not None
                ):
                    loss = model(**inputs)["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=not scaler.is_enabled()
                )
                scaler.step(optimizer)
                scaler.update()
                size = len(batch["target_item_idx"])
                total += loss.detach() * size
                count += size
            if not count or not torch.isfinite(total):
                raise FloatingPointError("Missing or non-finite training loss")
            record = {"epoch": epoch, "train_loss": total.item() / count}
            validate = epoch % interval == 0 or epoch == epochs
            if validate:
                val = evaluate_items(model, loaders["val"], device, dtype)
                record["val"] = val
                if val["item_NDCG@20"] > best:
                    best, best_epoch = val["item_NDCG@20"], epoch
                    torch.save(model.state_dict(), checkpoint)
            line = json.dumps(record, allow_nan=False)
            print(line, file=history, flush=True)
            print(line, flush=True)
            if validate and epoch - best_epoch >= patience:
                break
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    metrics = evaluate_items(model, loaders["test"], device, dtype)
    save_json(metrics, output / "test_metrics.json")
    with (output / "config_resolved.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("sasrec", "hstu", "dualgr"), required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/kuairec.yaml")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seq-len", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--constraint-mode", choices=("none", "layer", "trie"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg["baseline"] = args.model
    if args.artifact_dir is not None:
        cfg["dataset"]["artifact_dir"] = str(args.artifact_dir)
    train = cfg["train"]
    for key in ("epochs", "batch_size", "seed", "device", "constraint_mode"):
        value = getattr(args, key)
        if value is not None:
            train[key] = value
    device = torch.device(
        train.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    output = ensure_dir(
        args.save_dir or train.get("save_dir", ROOT / "runs" / args.model)
    )
    train.update(device=str(device), save_dir=str(output))
    set_seed(train.get("seed", 2025))

    splits = ("train", "val", "test")
    options = cfg["model"]
    if args.model == "dualgr":
        if args.seq_len is not None and args.seq_len != cfg["data"]["short_seq_len"]:
            parser.error("DualGR history length must match the frozen Stage 3 split")
        options.update(use_sidtier=False, use_shs=True)
        datasets, trie, mapping = load_sid_datasets(cfg, splits)
        model = DualGR(trie.vocab, cfg)
    else:
        stage1 = Path(cfg["dataset"]["artifact_dir"]) / "stage1"
        length = args.seq_len
        if length is None:
            length = options.get(
                "max_seq_len",
                200 if args.model == "hstu" else cfg["data"]["short_seq_len"],
            )
        datasets = {split: IDSeqDataset(stage1, split, length) for split in splits}
        params = {
            "num_items": datasets["train"].num_items,
            "max_seq_len": length,
            "d_model": options.get("d_model", 96),
            "num_heads": options.get("num_heads", 8),
            "num_layers": options.get("num_layers", 2),
            "dropout": options.get("dropout", 0.1),
        }
        if args.model == "hstu":
            params["d_kv"] = options.get("d_kv", 32)
            model = HSTU(**params)
        else:
            model = SASRec(**params)
        cfg["model"] = params

    loaders = {
        split: build_dataloader(
            dataset,
            train["batch_size"]
            if split == "train"
            else train.get("eval_batch_size", 128),
            shuffle=split == "train",
            pin_memory=device.type == "cuda",
        )
        for split, dataset in datasets.items()
    }
    if args.model == "dualgr":
        trainer = GlassTrainer(model, cfg, trie, mapping, output, device)
        trainer.fit(loaders["train"], loaders["val"], loaders["test"])
    else:
        fit_id_model(model, loaders, cfg, output, device)
    print(f"{args.model} results saved to {output}")


if __name__ == "__main__":
    main()
