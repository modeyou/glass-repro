"""Stage E: evaluate frozen SID models and SASRec on aligned held-out users."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.eval.diagnostics import (
    amp_dtype,
    evaluate_sid_run,
    save_diagnostic_plots,
    write_metric_summary,
)
from src.eval.metrics import (
    EXPANSION_STRATEGIES,
    compute_item_metrics,
    paired_bootstrap_ci,
    per_user_item_metrics,
)
from src.models.baselines import IDSeqDataset, SASRec
from src.utils.io import ensure_dir, load_config, save_json


@torch.inference_mode()
def evaluate_sasrec(run, stage1, split, device):
    cfg = load_config(run / "config_resolved.yaml")
    if stage1 is None:
        stage1 = Path(cfg["dataset"]["artifact_dir"]) / "stage1"
    options = cfg["model"]
    length = options.get("max_seq_len", cfg["data"]["short_seq_len"])
    dataset = IDSeqDataset(stage1, split, length)
    if options.get("num_items", dataset.num_items) != dataset.num_items:
        raise ValueError("SASRec and Stage 1 catalog sizes differ")
    params = {
        k: options[k]
        for k in ("d_model", "num_heads", "num_layers", "dropout")
        if k in options
    }
    model = SASRec(dataset.num_items, max_seq_len=length, **params)
    model.load_state_dict(
        torch.load(run / "best_model.pth", map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    train = cfg["train"]
    loader = build_dataloader(dataset, train.get("eval_batch_size", 128), False)
    dtype = amp_dtype(device, train.get("amp", True))
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        ranked = np.concatenate(
            [
                model.recommend_topk(
                    batch["history_items"].to(device),
                    batch["history_mask"].to(device),
                    k=20,
                )
                .cpu()
                .numpy()
                for batch in loader
            ]
        )
    items = dataset.samples[:, 2]
    return (
        dataset.samples,
        compute_item_metrics(ranked, items),
        per_user_item_metrics(ranked, items),
    )


def align_users(samples, reference, values):
    """Pair by user, verifying the position and item even for reordered files."""
    order = np.argsort(samples[:, 0])
    ordered = samples[order]
    if np.any(np.diff(ordered[:, 0]) == 0):
        raise ValueError("Paired evaluation requires one target per user")
    if reference is not None and not np.array_equal(reference, ordered):
        raise ValueError("User, target position or target item differs between runs")
    return ordered, {
        s: {key: v[order] for key, v in metrics.items()}
        for s, metrics in values.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec", action="append", required=True, metavar="NAME|ARTIFACT_DIR|RUN_DIR"
    )
    parser.add_argument("--sasrec-dir", type=Path)
    parser.add_argument("--sasrec-stage1-dir", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--expansion-strategy", choices=EXPANSION_STRATEGIES, default="bucket_all"
    )
    parser.add_argument("--compare", action="append", default=[], metavar="CAND:REF")
    parser.add_argument("--diagnose-run")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    specs = {}
    for spec in args.spec:
        parts = spec.split("|")
        if (
            len(parts) != 3
            or not all(parts)
            or parts[0] in specs
            or Path(parts[0]).name != parts[0]
        ):
            parser.error("Expected unique --spec NAME|ARTIFACT_DIR|RUN_DIR")
        name, root, run = parts
        specs[name] = Path(root), Path(run)
    if args.diagnose_run and args.diagnose_run not in specs:
        parser.error("--diagnose-run must name a SID model")
    if args.sasrec_dir and "sasrec" in specs:
        parser.error("sasrec is reserved for the ID baseline")
    names = set(specs) | ({"sasrec"} if args.sasrec_dir else set())
    for pair in args.compare:
        if pair.count(":") != 1 or not set(pair.split(":")) <= names:
            parser.error(f"Invalid --compare {pair}")
    strategies = list(dict.fromkeys(["bucket_all", args.expansion_strategy]))
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    output = ensure_dir(args.out_dir)
    reference = None
    runs, per_user, comparisons = {}, {}, {}
    report = {
        "split": args.split,
        "expansion_strategy": args.expansion_strategy,
        "runs": runs,
        "paired_bootstrap": comparisons,
    }
    for name, (root, run) in specs.items():
        samples, beams, arrays, diagnostics = evaluate_sid_run(
            run,
            root,
            args.split,
            device,
            strategies,
            diagnose=name == args.diagnose_run,
        )
        width, results = next(iter(beams.items()))
        reference, per_user[name] = align_users(samples, reference, arrays[width])
        runs[name] = {"beam_size": width, "strategies": results}
        if diagnostics:
            directory = ensure_dir(output / f"diagnostics_{name}")
            diagnostics.update(run=name, split=args.split)
            save_diagnostic_plots(diagnostics, directory)
            save_json(diagnostics, directory / "diagnostics.json")
            report["diagnostics"] = diagnostics
    if args.sasrec_dir:
        samples, metrics, arrays = evaluate_sasrec(
            args.sasrec_dir, args.sasrec_stage1_dir, args.split, device
        )
        _, per_user["sasrec"] = align_users(
            samples, reference, {s: arrays for s in strategies}
        )
        runs["sasrec"] = {
            "strategies": {s: {"item_metrics": metrics} for s in strategies}
        }

    for pair in args.compare:
        cand, ref = pair.split(":")
        comparisons[pair] = {
            s: {
                key: paired_bootstrap_ci(values, per_user[ref][s][key])
                for key, values in per_user[cand][s].items()
            }
            for s in strategies
        }
    rows = []
    for name, run in runs.items():
        for strategy, result in run["strategies"].items():
            loss = result.get("expansion_loss", {})
            rows.append(
                {
                    "run": name,
                    "strategy": strategy,
                    **{
                        key: result["item_metrics"][key]
                        for key in per_user[name][strategy]
                    },
                    "sid_Recall@20": loss.get("sid_recall_at_k", ""),
                    "lost_crowded_out": loss.get("lost_crowded_out", ""),
                    "lost_within_bucket": loss.get("lost_within_bucket", ""),
                }
            )
    pd.DataFrame(rows).to_csv(output / "v3_final_summary.csv", index=False)
    write_metric_summary(
        rows,
        output / "v3_final_summary.md",
        f"v3 · {args.split} · {len(reference)} users",
    )
    save_json(report, output / "v3_final_report.json")
    print(f"Evaluated {len(runs)} models on {len(reference)} paired users in {output}")


if __name__ == "__main__":
    main()
