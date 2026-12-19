"""AMP training, validation-based checkpoint selection and held-out evaluation."""

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.eval.metrics import (
    compute_item_metrics,
    compute_sid_metrics,
    expand_sids_to_items,
)
from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie
from src.models.glass import GLASS
from src.utils.io import ensure_dir, save_json


class GlassTrainer:
    def __init__(
        self,
        model: GLASS,
        cfg: dict,
        trie: SIDTrie,
        sid_to_items: dict[str, list[int]],
        save_dir: str | Path,
        device: str | torch.device,
    ):
        self.cfg = cfg
        self.train_cfg = cfg["train"]
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.trie = trie
        self.sid_to_items = sid_to_items
        self.save_dir = ensure_dir(save_dir)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=self.train_cfg.get("lr", 1e-4),
            weight_decay=self.train_cfg.get("weight_decay", 0.01),
        )
        self.amp = self.device.type == "cuda" and self.train_cfg.get("amp", True)
        self.amp_dtype = torch.float16
        if self.amp:
            with torch.cuda.device(self.device):
                if torch.cuda.is_bf16_supported(including_emulation=False):
                    self.amp_dtype = torch.bfloat16
        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp and self.amp_dtype == torch.float16,
        )

    def _inputs(self, batch: dict) -> dict:
        keys = ["history_tokens", "history_mask"]
        if self.model.use_sidtier:
            keys.append("sidtier")
        if self.model.use_shs:
            keys.extend(["sim_tokens", "sim_mask"])
        return {key: batch[key].to(self.device, non_blocking=True) for key in keys}

    def train_epoch(self, loader: DataLoader) -> dict:
        self.model.train()
        totals = torch.zeros(5, device=self.device)
        valid_counts = torch.zeros(3, device=self.device)
        count = 0
        for batch in loader:
            labels = batch["target_tokens"].to(self.device, non_blocking=True)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp
            ):
                output = self.model(**self._inputs(batch), labels=labels)
                loss = output["loss"]
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0,
                error_if_nonfinite=not self.scaler.is_enabled(),
            )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            count += len(labels)
            totals[0] += loss.detach() * len(labels)
            logits = output["logits"].detach()
            if self.model.layer_wise_ce:
                predictions = []
                for depth in range(self.model.vocab.depth):
                    start, end = self.model.vocab.layer_token_range(depth)
                    predictions.append(logits[:, depth, start:end].argmax(-1) + start)
                predicted = torch.stack(predictions, dim=1)
            else:
                predicted = logits.argmax(-1)
            valid_counts += labels.ne(-100).sum(0)
            totals[1:4] += predicted.eq(labels).sum(0)
            totals[4] += output["avg_gate"].detach() * len(labels)
        if not count:
            raise ValueError("Empty training split")
        if not torch.isfinite(totals).all():
            raise FloatingPointError("Non-finite training statistics")
        names = ("train_loss", "acc_0", "acc_1", "acc_2", "avg_gate")
        totals[1:4] /= valid_counts.clamp_min(1)
        totals[0] /= count
        totals[4] /= count
        return dict(zip(names, totals.tolist()))

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        predictions, targets, items = [], [], []
        for batch in loader:
            inputs = self._inputs(batch)
            with torch.autocast(
                self.device.type, dtype=self.amp_dtype, enabled=self.amp
            ):
                result = beam_search_generate(
                    self.model,
                    history_tokens=inputs["history_tokens"],
                    history_mask=inputs["history_mask"],
                    all_sim_tokens=inputs.get("sim_tokens"),
                    all_sim_mask=inputs.get("sim_mask"),
                    sidtier=inputs.get("sidtier"),
                    beam_size=self.train_cfg.get("beam_size", 20),
                    constraint_mode=self.train_cfg.get("constraint_mode", "trie"),
                    trie=self.trie,
                )
            if not torch.isfinite(result["scores"][:, 0]).all():
                raise FloatingPointError("No finite beam for at least one sample")
            predictions.append(result["preds"].cpu().numpy())
            targets.append(batch["target_tokens"].numpy())
            items.append(batch["target_item_idx"].numpy())
        if not predictions:
            raise ValueError("Empty evaluation split")
        preds = np.concatenate(predictions)
        metrics = compute_sid_metrics(
            preds,
            np.concatenate(targets),
            valid_sids=self.trie.valid_triplets,
        )
        ranked = expand_sids_to_items(preds, self.sid_to_items)
        metrics.update(compute_item_metrics(ranked, np.concatenate(items)))
        return metrics

    def fit(
        self, train_loader: DataLoader, val_loader: DataLoader, test_loader: DataLoader
    ) -> dict:
        return fit_model(
            self.model,
            self.cfg,
            self.save_dir,
            self.device,
            self.amp_dtype if self.amp else None,
            self.train_epoch,
            self.evaluate,
            train_loader,
            val_loader,
            test_loader,
        )


def resolve_num_workers(requested: int | None, device: torch.device) -> int:
    if requested is None:
        return 2 if device.type == "cuda" and os.name != "nt" else 0
    if requested < 0:
        raise ValueError("--num-workers must be nonnegative")
    return requested


def fit_model(
    model,
    cfg,
    save_dir,
    device,
    dtype,
    train_epoch,
    evaluate,
    train_loader,
    val_loader,
    test_loader,
) -> dict:
    """Share checkpoint selection, timing and output formats across model families."""
    fit_start = time.perf_counter()
    started_at = datetime.now(UTC).isoformat()
    train = cfg["train"]
    epochs = train.get("epochs", 200)
    interval = train.get("eval_every", 2)
    patience = train.get("early_stop_patience", 25)
    if min(epochs, interval, patience) < 1:
        raise ValueError("epochs, eval_every and early_stop_patience must be positive")
    checkpoint = save_dir / "best_model.pth"
    best_score = None
    best_epoch = 0
    with (save_dir / "train_history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            start = time.perf_counter()
            record = {"epoch": epoch, **train_epoch(train_loader)}
            record["epoch_sec"] = time.perf_counter() - start
            record["val_sec"] = None
            validate = epoch % interval == 0 or epoch == epochs
            if validate:
                start = time.perf_counter()
                val = evaluate(val_loader)
                record["val_sec"] = time.perf_counter() - start
                record["val"] = val
                # Only SID models have a secondary score to break item NDCG ties.
                score = (val["item_NDCG@20"], val.get("sid_NDCG@20", 0.0))
                if best_score is None or score > best_score:
                    best_score, best_epoch = score, epoch
                    torch.save(model.state_dict(), checkpoint)
            record["timestamp"] = datetime.now(UTC).isoformat()
            record["elapsed_sec"] = time.perf_counter() - fit_start
            line = json.dumps(record, allow_nan=False)
            print(line, file=history, flush=True)
            print(line, flush=True)
            if validate and epoch - best_epoch >= patience:
                break

    total_train_sec = time.perf_counter() - fit_start
    model.load_state_dict(
        torch.load(checkpoint, map_location=device, weights_only=True)
    )
    test_start = time.perf_counter()
    metrics = evaluate(test_loader)
    test_eval_sec = time.perf_counter() - test_start
    meta = {
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
        "total_train_sec": total_train_sec,
        "test_eval_sec": test_eval_sec,
        "total_sec": time.perf_counter() - fit_start,
        "epochs_requested": epochs,
        "epochs_run": epoch,
        "best_epoch": best_epoch,
        "best_val_item_ndcg20": float(best_score[0]),
        "early_stopped": epoch < epochs,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "cpu",
        "amp_dtype": str(dtype) if dtype is not None else "float32",
        "num_params_total": sum(p.numel() for p in model.parameters()),
        "num_params_trainable": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    }
    with (save_dir / "config_resolved.yaml").open("w", encoding="utf-8") as stream:
        yaml.safe_dump(cfg, stream, sort_keys=False, allow_unicode=True)
    save_json(meta, save_dir / "train_meta.json")
    # The launcher treats test_metrics.json as the completion artifact.
    save_json(metrics, save_dir / "test_metrics.json")
    return metrics
