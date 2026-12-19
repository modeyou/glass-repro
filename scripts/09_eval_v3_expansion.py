"""Stage A: compare expansions on the same beams and select on validation only."""

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.diagnostics import evaluate_sid_run, write_metric_summary
from src.eval.metrics import EXPANSION_STRATEGIES, paired_bootstrap_ci
from src.utils.io import ensure_dir, save_json


def select_strategy(results):
    eligible = []
    for name in ("round_robin", "joint_posterior"):
        ci = results[name]["paired_bootstrap"]
        r, n = ci["item_Recall@20"]["diff"], ci["item_NDCG@20"]["diff"]
        if (r >= 0.005 and n >= 0) or (n >= 0.002 and r >= 0):
            eligible.append(name)

    def score(name):
        metrics = results[name]["item_metrics"]
        return metrics["item_NDCG@20"], metrics["item_Recall@20"]

    return max(eligible, key=score, default="bucket_all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR")
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--beam-sizes", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--primary-run")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    runs = {}
    for spec in args.run:
        name, _, folder = spec.partition("=")
        if not name or not folder or name in runs:
            parser.error("Expected unique --run NAME=RUN_DIR")
        runs[name] = Path(folder)
    primary = args.primary_run or next(iter(runs))
    if primary not in runs or min(args.beam_sizes) < 1:
        parser.error("Expected a known --primary-run and positive beam sizes")
    widths = list(dict.fromkeys([20, *args.beam_sizes]))
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    results, rows = {}, []
    for name, folder in runs.items():
        _, beams, values, _ = evaluate_sid_run(
            folder, args.artifact_dir, args.split, device, EXPANSION_STRATEGIES, widths
        )
        results[name] = beams
        baseline = values[20]["bucket_all"]
        for width, strategies in beams.items():
            for strategy, result in strategies.items():
                metrics = result["item_metrics"]
                ci = result["paired_bootstrap"] = {
                    key: paired_bootstrap_ci(
                        values[width][strategy][key], baseline[key]
                    )
                    for key in ("item_Recall@20", "item_NDCG@20")
                }
                loss = result["expansion_loss"]
                rows.append(
                    {
                        "run": name,
                        "beam": width,
                        "strategy": strategy,
                        "SID R@20": loss["sid_recall_at_k"],
                        "R@20": metrics["item_Recall@20"],
                        "N@20": metrics["item_NDCG@20"],
                        "ΔR": ci["item_Recall@20"]["diff"],
                        "ΔN": ci["item_NDCG@20"]["diff"],
                        "crowded": loss["lost_crowded_out"],
                        "within": loss["lost_within_bucket"],
                        "gained": loss["gained_outside_top_k"],
                    }
                )
    selected = select_strategy(results[primary][20]) if args.split == "val" else None
    report = {
        "split": args.split,
        "selected_strategy": selected,
        "selection_basis": {
            "primary_run": primary,
            "beam_size": 20,
            "baseline": "bucket_all",
            "rule": "Validation only: (ΔR >= .005 and ΔN >= 0) or (ΔN >= .002 and ΔR >= 0), then max (N@20, R@20)",
        },
        "runs": results,
    }
    output = ensure_dir(args.out_dir)
    title = f"Stage A · {args.split} · {primary} · {selected or 'evaluation only'}"
    write_metric_summary(rows, output / "stageA_expansion_summary.md", title)
    save_json(report, output / "stageA_expansion_report.json")
    print(title)


if __name__ == "__main__":
    main()
