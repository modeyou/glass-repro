"""Beam survival, retrieval gates, inference timing and run comparisons."""

import time
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import GlassDataset, build_dataloader
from src.eval.metrics import (
    analyze_expansion_loss,
    compute_item_metrics,
    compute_sid_metrics,
    expand_sids_to_items,
    load_train_item_counts,
    per_user_item_metrics,
)
from src.features.sid_tier import stage3_dirname
from src.inference.beam_search import beam_search_generate
from src.inference.trie import SIDTrie
from src.models.baselines import DualGR
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab
from src.utils.io import ensure_dir, load_config, load_json


def load_sid_datasets(cfg, splits):
    """Resolve the same codebooks and SN variant for training and diagnostics."""
    root = Path(cfg["dataset"]["artifact_dir"])
    sizes = cfg["tokenizer"]["codebook_sizes"]
    suffix = "_".join(map(str, sizes))
    features = cfg.get("features", {})
    model = cfg.get("model", {})
    stage2 = root / f"stage2_{suffix}"
    stage3 = root / stage3_dirname(
        sizes, features.get("use_sn", False), features.get("sidtier_mode", "fixed")
    )
    vocab = SIDVocab.load(stage2 / "vocab.json")
    if vocab.codebook_sizes != sizes:
        raise ValueError("Stage 2 vocabulary differs from configured codebook sizes")
    datasets = {
        split: GlassDataset(
            root / "stage1", stage2, stage3, split, cfg["data"]["short_seq_len"],
            include_sidtier=model.get("use_sidtier", True),
            include_sim=model.get("use_shs", True),
            include_sim_gaps=bool(model.get("use_shs", True) and model.get("shs_use_gap", False)),
        )
        for split in splits
    }
    trie = SIDTrie(datasets[splits[0]].item_to_sid_tok, vocab)
    return datasets, trie, load_json(stage2 / "sid_to_items.json")


def compute_crp(step_prefixes: dict[int, np.ndarray], targets: np.ndarray) -> dict:
    """Condition on the preceding beam, using the first match for repeated prefixes."""
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("Expected targets of shape (N, 3)")
    n, width = len(targets), step_prefixes[0].shape[1]
    eligible = np.ones(n, dtype=bool)
    result = {}
    for d in (1, 2, 3):
        prefixes = step_prefixes[d - 1]
        if not width or prefixes.shape != (n, width, d):
            raise ValueError(f"Invalid beam shape at depth {d}: {prefixes.shape}")
        matches = (prefixes == targets[:, None, :d]).all(axis=2)
        present = matches.any(axis=1)
        ranks = matches.argmax(axis=1) + 1
        hits = eligible & present
        count, survived = int(eligible.sum()), int(hits.sum())
        result[f"eligible_{d}"] = count
        result[f"survived_{d}"] = survived
        result[f"survival_rate_{d}"] = survived / max(1, count)
        result[f"CRP_{d}"] = float(ranks[hits].mean()) if survived else None
        penalized = np.where(present, ranks, width + 1)
        result[f"CRP_{d}_penalized"] = (
            float(penalized[eligible].mean()) if count else None
        )
        eligible = present
    for d in (1, 2):
        a, b = result[f"CRP_{d}"], result[f"CRP_{d + 1}"]
        result[f"delta_{d}{d + 1}"] = b - a if a is not None and b is not None else None
    return result


def compute_gate_vs_length(
    gate_values: np.ndarray, ret_lengths: np.ndarray, max_len: int = 30
) -> dict:
    gates = np.asarray(gate_values, dtype=np.float64).ravel()
    lengths = np.asarray(ret_lengths).ravel()
    if gates.size != lengths.size or max_len < 0:
        raise ValueError("Expected paired gates and lengths and nonnegative max_len")
    keep = np.isfinite(gates)
    gates, lengths = gates[keep], lengths[keep]
    if not (
        (lengths >= 0) & (lengths <= max_len) & (lengths == np.floor(lengths))
    ).all():
        raise ValueError("Retrieval lengths must be integers in [0, max_len]")

    def stats(values):
        return {
            "count": int(values.size),
            "mean_gate": float(values.mean()) if values.size else None,
            "std_gate": float(values.std()) if values.size else None,
        }

    per_length = [
        {"length": i, **stats(gates[lengths == i])} for i in range(max_len + 1)
    ]
    bins = []
    for low in [0, *range(1, max_len + 1, 5)]:
        high = min(low + 4, max_len) if low else 0
        values = gates[(lengths >= low) & (lengths <= high)]
        bins.append({"min_len": low, "max_len": high, **stats(values)})
    r = 0.0
    if gates.size and np.ptp(gates) and np.ptp(lengths):
        r = float(np.corrcoef(lengths, gates)[0, 1])
    return {"per_length": per_length, "bins": bins, "pearson_r": r}


def beam_inputs(model, batch, device) -> dict:
    """Transfer only the features enabled for this checkpoint."""
    inputs = {
        "history_tokens": batch["history_tokens"],
        "history_mask": batch["history_mask"],
        "all_sim_tokens": batch["sim_tokens"] if model.use_shs else None,
        "all_sim_mask": batch["sim_mask"] if model.use_shs else None,
        "sidtier": batch["sidtier"] if model.use_sidtier else None,
    }
    if model.use_shs and model.shs_use_gap:
        inputs["all_sim_gaps"] = batch["all_sim_gaps"]
    return {
        k: v.to(device, non_blocking=True) if v is not None else None
        for k, v in inputs.items()
    }


def amp_dtype(device: torch.device, amp: bool) -> torch.dtype | None:
    if device.type != "cuda" or not amp:
        return None
    with torch.cuda.device(device):
        if torch.cuda.is_bf16_supported(including_emulation=False):
            return torch.bfloat16
    return torch.float16


@torch.inference_mode()
def collect_beams(model, loader, trie, cfg, device, width, diagnose=False):
    """One generation pass, including optional diagnostics on the same beams."""
    train = cfg["train"]
    dtype = amp_dtype(device, train.get("amp", True))
    preds, scores, targets, items = [], [], [], []
    steps = {d: [] for d in range(3)}
    gates, lengths = [], []
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        for batch in loader:
            result = beam_search_generate(
                model,
                **beam_inputs(model, batch, device),
                trie=trie,
                beam_size=width,
                constraint_mode=train.get("constraint_mode", "trie"),
                return_diagnostics=diagnose,
            )
            live = torch.isfinite(result["scores"])
            if not live[:, 0].all():
                raise FloatingPointError("No finite beam for at least one sample")
            preds.append(result["preds"].cpu().numpy())
            scores.append(result["scores"].cpu().numpy())
            targets.append(batch["target_tokens"].numpy())
            items.append(batch["target_item_idx"].numpy())
            if diagnose:
                for d, prefixes in result["step_prefixes"].items():
                    steps[d].append(prefixes.cpu().numpy())
                if model.use_shs:
                    gates.append(result["step_gates"][2][live].float().cpu().numpy())
                    lengths.append(result["ret_lengths"][live].cpu().numpy())
    if not preds:
        raise ValueError("Empty evaluation split")
    truth = np.concatenate(targets)
    diagnostics = {}
    if diagnose:
        diagnostics["crp"] = compute_crp(
            {d: np.concatenate(v) for d, v in steps.items()}, truth
        )
        if gates:
            diagnostics["gate_vs_length"] = compute_gate_vs_length(
                np.concatenate(gates),
                np.concatenate(lengths),
                cfg.get("features", {}).get("max_retrieval_len", 30),
            )
    return (
        np.concatenate(preds),
        np.concatenate(scores),
        truth,
        np.concatenate(items),
        diagnostics,
    )


def evaluate_sid_run(
    run_dir, artifact_dir, split, device, strategies, widths=None, diagnose=False
):
    """Reuse a frozen model and its row order across all expansion policies."""
    cfg = load_config(run_dir / "config_resolved.yaml")
    if artifact_dir is not None:
        cfg["dataset"]["artifact_dir"] = str(artifact_dir)
    root = Path(cfg["dataset"]["artifact_dir"])
    datasets, trie, mapping = load_sid_datasets(cfg, [split])
    dataset = datasets[split]
    counts = load_train_item_counts(root / "stage1", len(dataset.item_to_sid_tok))
    state = torch.load(
        run_dir / "best_model.pth", map_location="cpu", weights_only=True
    )
    # v1 had unscaled logits and no LayerNorm slot. GLASS upgrades the keys.
    if "sidtier_mlp.3.weight" in state or "scale_logits" not in cfg["model"]:
        cfg["model"].update(scale_logits=False, layer_wise_ce=False)
    cls = DualGR if cfg.get("baseline") == "dualgr" else GLASS
    model = cls(trie.vocab, cfg)
    model.load_state_dict(state)
    model.to(device).eval()
    train = cfg["train"]
    loader = build_dataloader(
        dataset,
        train.get("eval_batch_size", 128),
        False,
        pin_memory=device.type == "cuda",
    )
    reports, per_user = {}, {}
    for width in widths or [train.get("beam_size", 20)]:
        preds, scores, targets, items, diagnostics = collect_beams(
            model,
            loader,
            trie,
            cfg,
            device,
            width,
            diagnose,
        )
        sid = compute_sid_metrics(preds, targets, valid_sids=trie.valid_triplets)
        reports[width], per_user[width] = {}, {}
        for strategy in strategies:
            ranked = expand_sids_to_items(preds, mapping, 20, strategy, scores, counts)
            reports[width][strategy] = {
                "sid_metrics": sid,
                "item_metrics": compute_item_metrics(ranked, items),
                "expansion_loss": analyze_expansion_loss(
                    preds, ranked, targets, items, mapping
                ),
            }
            per_user[width][strategy] = per_user_item_metrics(ranked, items)
        if diagnose:
            diagnostics["beam_size"] = width
            diagnostics["expansion_loss"] = {
                s: row["expansion_loss"] for s, row in reports[width].items()
            }
            diagnostics["bucket_purity"] = bucket_purity(
                mapping, counts, items, targets
            )
    return dataset.samples, reports, per_user, diagnostics


def bucket_purity(mapping, counts, items, targets):
    """Training-majority mass per SID and held-out accuracy of the bucket head."""
    majority = sum(
        max((int(counts[j]) for j in bucket), default=0) for bucket in mapping.values()
    )
    sizes, heads = [], []
    for item, sid in zip(items, targets):
        bucket = mapping["-".join(map(str, sid))]
        if item not in bucket:
            raise ValueError("Target item missing from its SID bucket")
        sizes.append(len(bucket))
        heads.append(item == bucket[0])
    ambiguous = np.asarray(sizes) > 1
    return {
        "train_majority_mass": float(majority / counts.sum()) if counts.sum() else None,
        "target_singleton_fraction": float((~ambiguous).mean()),
        "target_head_accuracy": float(np.mean(heads)),
        "ambiguous_head_accuracy": float(np.asarray(heads)[ambiguous].mean())
        if ambiguous.any()
        else None,
    }


def write_metric_summary(rows, path, title):
    """Write portable Markdown without pandas' optional tabulate dependency."""
    columns = list(rows[0])
    lines = [
        f"# {title}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        values = [
            f"{v:.6f}" if isinstance(v, float) else str(v).replace("|", r"\|")
            for v in row.values()
        ]
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@torch.inference_mode()
def benchmark_inference_latency(
    model,
    loader,
    trie,
    constraint_mode="trie",
    beam_size=20,
    max_batches=10,
    warmup_batches=2,
    device="cpu",
    amp=False,
) -> dict:
    """Time generation only, excluding loading, host transfers and warm-up."""
    if max_batches < 1 or warmup_batches < 0:
        raise ValueError("Expected max_batches > 0 and warmup_batches >= 0")
    device = torch.device(device)
    model.eval()
    batches = samples = 0
    elapsed = 0.0
    dtype = amp_dtype(device, amp)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        # Restart even a one-batch validation loader after warming up.
        for timed, limit in ((False, warmup_batches), (True, max_batches)):
            for batch in islice(loader, limit):
                inputs = beam_inputs(model, batch, device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                start = time.perf_counter()
                beam_search_generate(
                    model,
                    **inputs,
                    trie=trie,
                    constraint_mode=constraint_mode,
                    beam_size=beam_size,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if timed:
                    elapsed += time.perf_counter() - start
                    batches += 1
                    samples += len(inputs["history_tokens"])
    if not samples:
        raise ValueError("No evaluation samples to benchmark")
    return {
        "batches_timed": batches,
        "samples_timed": samples,
        "avg_batch_ms": 1000 * elapsed / batches,
        "per_sample_ms": 1000 * elapsed / samples,
        "throughput_samples_per_sec": samples / elapsed,
    }


def save_diagnostic_plots(diagnostics: dict, output_dir: str | Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output = ensure_dir(output_dir)
    paths = []

    def save(fig, filename):
        path = output / filename
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        paths.append(str(path))

    crp = diagnostics["crp"]
    depths = [1, 2, 3]
    ranks = np.array([crp[f"CRP_{d}"] for d in depths], dtype=float)
    survival = [100 * crp[f"survival_rate_{d}"] for d in depths]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(depths, ranks, width=0.5, color="#3676a7", label="Mean rank")
    ax.set(xticks=depths, xlabel="SID depth", ylabel="Rank of surviving prefix")
    if "expansion_loss" in diagnostics:
        ax.plot(
            depths,
            [crp[f"CRP_{d}_penalized"] for d in depths],
            "s--",
            color="#584499",
            label="Penalized rank",
        )
        ax.set_ylabel("Conditional rank")
    ax.bar_label(bars, labels=[f"{r:.2f}" if np.isfinite(r) else "" for r in ranks])
    if np.isfinite(ranks).any():
        ax.margins(y=0.25)
    else:
        ax.set_yticks([])
        ax.text(0.5, 0.5, "No surviving prefixes", transform=ax.transAxes, ha="center")
    right = ax.twinx()
    right.plot(depths, survival, "o-", color="#c45124", label="Survival")
    right.set(ylim=(-3, 110), ylabel="Conditional survival (%)")
    fig.legend(
        loc="upper center",
        ncol=3 if "expansion_loss" in diagnostics else 2,
        frameon=False,
    )
    fig.subplots_adjust(top=0.85)
    save(fig, "crp_progression.png")

    if "expansion_loss" in diagnostics:
        losses = diagnostics["expansion_loss"]
        labels = list(losses)
        crowded = [losses[s]["lost_crowded_out"] for s in labels]
        within = [losses[s]["lost_within_bucket"] for s in labels]
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(labels, crowded, color="#3676a7", label="Crowded out")
        ax.bar(labels, within, bottom=crowded, color="#c45124", label="Within bucket")
        ax.set_ylabel("Lost SID hits at 20")
        ax.legend(frameon=False)
        save(fig, "expansion_loss.png")

    gate = diagnostics.get("gate_vs_length")
    if gate:
        rows = [row for row in gate["per_length"] if row["count"]]
        x = [row["length"] for row in rows]
        mean = np.array([row["mean_gate"] for row in rows])
        std = np.array([row["std_gate"] for row in rows])
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.fill_between(
            x, mean - std, mean + std, alpha=0.18, color="#087f75", label="±1 SD"
        )
        ax.plot(x, mean, "o-", ms=4, color="#087f75", label="Mean gate")
        ax.set(xlabel="Retrieved items", ylabel="Gate value")
        ax.grid(axis="y", alpha=0.2)
        ax.legend(frameon=False)
        save(fig, "gate_vs_length.png")
    return paths


def summarize_runs(
    runs_dir: str | Path, output_dir: str | Path | None = None
) -> pd.DataFrame:
    keys = [
        "item_Recall@5",
        "item_Recall@10",
        "item_Recall@20",
        "item_NDCG@5",
        "item_NDCG@10",
        "item_NDCG@20",
        "sid_Recall@10",
        "sid_NDCG@20",
        "P_1",
        "P_2_given_1",
        "invalid_sid_rate",
    ]
    rows = []
    for path in sorted(
        Path(runs_dir).glob("*/test_metrics.json"), key=lambda p: p.parent.name
    ):
        metrics = load_json(path)
        row = {"run": path.parent.name, **{k: metrics[k] for k in keys if k in metrics}}
        meta_path = path.with_name("train_meta.json")
        if meta_path.is_file():
            meta = load_json(meta_path)
            row.update(best_epoch=meta["best_epoch"], total_sec=meta["total_sec"])
        rows.append(row)
    keys.extend(["best_epoch", "total_sec"])
    columns = ["run", *(k for k in keys if any(k in row for row in rows))]
    frame = pd.DataFrame(rows, columns=columns)
    if "best_epoch" in frame:
        frame["best_epoch"] = frame["best_epoch"].astype("Int64")
    if output_dir is not None:
        output = ensure_dir(output_dir)
        formatted = frame.copy()
        formats = {"best_epoch": "{:d}", "total_sec": "{:.1f}"}
        for key in columns[1:]:
            fmt = formats.get(key, "{:.6f}")
            formatted[key] = ["" if pd.isna(v) else fmt.format(v) for v in frame[key]]
        formatted.to_csv(output / "summary.csv", index=False)
        # Avoid requiring the optional tabulate package in the Colab environment.
        lines = [columns, ["---"] + ["---:"] * (len(columns) - 1)]
        for name, *values in formatted.itertuples(index=False, name=None):
            lines.append([name.replace("|", r"\|"), *values])
        markdown = "".join("| " + " | ".join(row) + " |\n" for row in lines)
        (output / "summary.md").write_text(markdown, encoding="utf-8")
    return frame
