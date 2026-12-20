"""Phase 0: compare frozen SID search, exact ranking and offline interventions."""

import argparse
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.eval.diagnostics import amp_dtype, beam_inputs, load_sid_datasets
from src.eval.metrics import (
    compute_item_metrics,
    compute_sid_metrics,
    expand_sids_to_items,
    load_train_item_counts,
    paired_bootstrap_ci,
    per_user_item_metrics,
)
from src.inference.v4_probe import (
    collect_teacher_forced_fusion_diagnostics,
    exact_full_catalog_rank,
    staged_beam_search_generate,
    summarize_step2_breakdown,
)
from src.models.glass import GLASS
from src.utils.io import ensure_dir, load_config, save_json

v3 = import_module("scripts.10_v3_final_eval")
BASE = (20, 20, 20)
WIDE = (64, 64, 40)
GRID = [
    BASE,
    (64, 20, 20),
    (20, 64, 20),
    (64, 64, 20),
    (64, 48, 40),
    WIDE,
    (64, 96, 40),
]
EXACT = "exact_bnb"
R20, N20 = "item_Recall@20", "item_NDCG@20"


def label(widths):
    return ",".join(map(str, widths))


def widths_arg(value):
    widths = tuple(map(int, value.split(",")))
    if len(widths) != 3 or min(widths) < 1:
        raise argparse.ArgumentTypeError("Expected three positive widths K1,K2,K3")
    return widths


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spec", action="append", required=True, metavar="NAME|ARTIFACT_DIR|RUN_DIR"
    )
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--sasrec-dir", type=Path)
    parser.add_argument("--sasrec-stage1-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--decoder-chunk-size", type=int, default=1024)
    parser.add_argument("--beam-grid", nargs="+", type=widths_arg, default=GRID)
    parser.add_argument("--wide-beam", type=widths_arg)
    parser.add_argument("--include-stepwise-shs", action="store_true")
    parser.add_argument("--skip-exact", action="store_true")
    parser.add_argument("--skip-counterfactuals", action="store_true")
    parser.add_argument("--compare", action="append", default=[], metavar="CAND:REF")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.wide_beam is None:
        alternatives = list(dict.fromkeys(w for w in args.beam_grid if w != BASE))
        args.wide_beam = alternatives[0] if len(alternatives) == 1 else WIDE
    elif args.wide_beam not in args.beam_grid:
        args.beam_grid = [*args.beam_grid, args.wide_beam]
    if min(args.batch_size, args.decoder_chunk_size) < 1:
        parser.error("Batch and chunk sizes must be positive")
    specs = {}
    for spec in args.spec:
        parts = spec.split("|")
        if (
            len(parts) != 3
            or not all(parts)
            or parts[0] in specs
            or Path(parts[0]).name != parts[0]
            or parts[0] == "sasrec"
        ):
            parser.error(
                "Expected unique --spec NAME|ARTIFACT_DIR|RUN_DIR (sasrec is reserved)"
            )
        name, root, run = parts
        specs[name] = Path(root), Path(run)
    names = set(specs) | ({"sasrec"} if args.sasrec_dir else set())
    for pair in args.compare:
        if pair.count(":") != 1 or not set(pair.split(":")) <= names:
            parser.error(f"Invalid --compare {pair}")
    args.device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    return args, specs


def paired(candidate, reference):
    return {key: paired_bootstrap_ci(v, reference[key]) for key, v in candidate.items()}


@dataclass
class Ranking:
    summary: dict
    metrics: dict[str, np.ndarray]
    prefix_hit: np.ndarray
    breakdown: dict | None = None
    step0: dict[str, np.ndarray] | None = None


class FrozenRun:
    def __init__(self, root, run, args):
        cfg = load_config(run / "config_resolved.yaml")
        cfg["dataset"]["artifact_dir"] = str(root)
        datasets, self.trie, self.mapping = load_sid_datasets(cfg, [args.split])
        self.dataset = datasets[args.split]
        self.items = self.dataset.samples[:, 2]
        self.targets = self.dataset.item_to_sid_tok[self.items]
        self.counts = load_train_item_counts(
            root / "stage1", len(self.dataset.item_to_sid_tok)
        )
        self.model = GLASS(self.trie.vocab, cfg)
        self.model.load_state_dict(
            torch.load(run / "best_model.pth", map_location="cpu", weights_only=True)
        )
        self.device = args.device
        self.model.to(self.device).eval()
        self.dtype = amp_dtype(self.device, cfg["train"].get("amp", True))
        self.loader = build_dataloader(
            self.dataset, args.batch_size, False, pin_memory=self.device.type == "cuda"
        )
        self.chunk = args.decoder_chunk_size

    @torch.inference_mode()
    def evaluate(
        self,
        widths=BASE,
        *,
        alphas=(1.0, 1.0),
        mode="on",
        tier=None,
        exact=False,
        shs_step_scope="both",
    ):
        device = self.device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        data = defaultdict(list)
        offset = 0
        with torch.autocast(
            device.type, dtype=self.dtype, enabled=self.dtype is not None
        ):
            for batch in self.loader:
                inputs = beam_inputs(self.model, batch, device)
                n = len(batch["target_tokens"])
                if tier is not None:
                    inputs["sidtier"] = tier[offset : offset + n].to(device)
                offset += n
                if exact:
                    result = exact_full_catalog_rank(
                        self.model,
                        **inputs,
                        trie=self.trie,
                        sid_to_items=self.mapping,
                        item_counts=self.counts,
                        decoder_chunk_size=self.chunk,
                    )
                    data["items"].append(result["pred_items"])
                    data["expanded"].append(result["prefixes_expanded"])
                    continue
                result = staged_beam_search_generate(
                    self.model,
                    **inputs,
                    beam_widths=widths,
                    trie=self.trie,
                    trie_alphas=alphas,
                    shs_mode=mode,
                    shs_step_scope=shs_step_scope,
                    target_sids=batch["target_tokens"].to(device),
                    decoder_chunk_size=self.chunk,
                )
                for key in ("preds", "scores"):
                    data[key].append(result[key].cpu().numpy())
                for key, values in result["probe"].items():
                    data[key].append(values.cpu().numpy())
        if not offset:
            raise ValueError("Empty evaluation split")
        arrays = {key: np.concatenate(values) for key, values in data.items()}
        if exact:
            ranked = arrays["items"]
        else:
            preds, scores = arrays.pop("preds"), arrays.pop("scores")
            if not np.isfinite(scores[:, 0]).all():
                raise FloatingPointError("No live beam for at least one user")
            ranked = expand_sids_to_items(
                preds, self.mapping, 20, "joint_posterior", scores, self.counts
            )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        metrics = per_user_item_metrics(ranked, self.items)
        summary = {
            **{key: float(v.mean()) for key, v in metrics.items()},
            "wall_seconds": elapsed,
            "ms_per_sample": 1000 * elapsed / offset,
            "peak_cuda_mb": torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None,
        }
        # Comparable even for exact ranking, which never prunes a Step-2 beam.
        predicted = self.dataset.item_to_sid_tok[ranked.clip(min=0), :2]
        prefix_hit = (
            (ranked >= 0) & (predicted == self.targets[:, None, :2]).all(2)
        ).any(1)
        if exact:
            summary.update(
                total_legal_prefixes=result["total_legal_prefixes"],
                mean_prefixes_expanded=float(arrays["expanded"].mean()),
                p95_prefixes_expanded=float(np.percentile(arrays["expanded"], 95)),
            )
            return Ranking(summary, metrics, prefix_hit)
        sid = compute_sid_metrics(preds, self.targets, (20,), self.trie.valid_triplets)
        step0 = {
            "c0_nll": arrays["c0_nll"],
            "mean_root_rank": arrays["root_rank"],
            "root_hit_rate": arrays["root_hit"],
        }
        summary.update(
            {key: float(v.mean(dtype=np.float64)) for key, v in step0.items()}
        )
        summary["invalid_sid_rate"] = sid["invalid_sid_rate"]
        if widths[-1] >= 20:
            summary["sid_Recall@20"] = sid["sid_Recall@20"]
        if widths == BASE and tier is None and mode == "on" and alphas == (1.0, 1.0):
            bucket = expand_sids_to_items(preds, self.mapping, 20, "bucket_all", scores)
            summary["bucket_all"] = compute_item_metrics(bucket, self.items)
            summary["joint_posterior"] = compute_item_metrics(ranked, self.items)
        breakdown = summarize_step2_breakdown(arrays, ranked, self.items, widths[1])
        return Ranking(summary, metrics, prefix_hit, breakdown, step0)

    def tier_variants(self):
        tiers = self.dataset.sidtier
        path = Path(tiers.filename).with_name("train_sidtier.npy")
        source = np.load(path, mmap_mode="r") if path.is_file() else tiers
        if not len(source) or source.shape[1:] != tiers.shape[1:]:
            raise ValueError(f"Inconsistent SID-Tier mean source: {source.filename}")
        mean = source.mean(axis=0, dtype=np.float64).astype(np.float32)
        n, buckets = len(tiers), self.trie.vocab.codebook_sizes[0]
        users = np.random.default_rng(2025).permutation(n)
        indices = np.broadcast_to(np.arange(buckets), (n, buckets))
        perm = np.random.default_rng(2025).permuted(indices, axis=1)
        shuffled = tiers.reshape(n, buckets, -1)[np.arange(n)[:, None], perm]
        return Path(source.filename).name, {
            "shuffled_user": torch.from_numpy(tiers[users]),
            "mean_tier": torch.from_numpy(mean).expand(n, -1),
            "permuted_buckets": torch.from_numpy(shuffled.reshape(tiers.shape)),
        }


def counterfactuals(run, base, wide, wide_widths, include_stepwise_shs=False):
    trie = {"1.0,1.0": base.summary}
    for alpha in ((0.0, 1.0), (1.0, 0.0), (0.0, 0.0), (0.5, 0.5)):
        trie[label(alpha)] = run.evaluate(alphas=alpha).summary
    results = {"trie": trie}
    if run.model.use_shs:

        def shs_modes(widths, original, scope="both"):
            modes = {"on": original or run.evaluate(widths)}
            for mode in ("off", "true_only", "wrong_only"):
                modes[mode] = run.evaluate(widths, mode=mode, shs_step_scope=scope)
            comparisons = {}
            for cand, ref in (
                ("true_only", "off"),
                ("on", "true_only"),
                ("wrong_only", "off"),
            ):
                comparisons[f"{cand}:{ref}"] = paired(
                    modes[cand].metrics, modes[ref].metrics
                )
            return {
                "modes": {key: v.summary for key, v in modes.items()},
                "paired_bootstrap": comparisons,
            }

        results["shs"] = {
            label(BASE): shs_modes(BASE, base),
            label(wide_widths): shs_modes(wide_widths, wide),
        }
        if include_stepwise_shs:
            results["shs_stepwise"] = {
                scope: shs_modes(wide_widths, wide, scope)
                for scope in ("c1_only", "c2_only")
            }
    if run.model.use_sidtier:
        source, variants = run.tier_variants()

        def tier_modes(widths, original):
            rows = {"original": original.summary}
            comparisons = {}
            for name, tiers in variants.items():
                variant = run.evaluate(widths, tier=tiers)
                rows[name] = variant.summary
                comparisons[f"{name}:original"] = paired(
                    variant.metrics | variant.step0, original.metrics | original.step0
                )
            return {
                "mean_tier_source": source,
                "seed": 2025,
                "modes": rows,
                "paired_bootstrap": comparisons,
            }

        results["sidtier"] = tier_modes(BASE, base)
        if wide is not None:
            results["sidtier_wide"] = {
                "search": label(wide_widths),
                **tier_modes(wide_widths, wide),
            }
    return results


def evaluate_run(name, root, folder, args):
    run = FrozenRun(root, folder, args)
    curve, breakdown, comparisons = {}, {}, {}
    rankings = {}
    wide = args.wide_beam
    # The baseline is also needed for custom grids and the paired comparisons.
    for widths in dict.fromkeys([BASE, *args.beam_grid]):
        key = label(widths)
        print(f"{name} · beam {key}", flush=True)
        result = run.evaluate(widths)
        curve[key], breakdown[key] = result.summary, result.breakdown
        if widths in (BASE, wide):
            rankings[key] = result
    if not args.skip_exact:
        print(f"{name} · {EXACT}", flush=True)
        rankings[EXACT] = run.evaluate(exact=True)
        curve[EXACT] = rankings[EXACT].summary
    base = rankings[label(BASE)]
    for key, result in rankings.items():
        if result is base:
            continue
        comparisons[key] = {
            "paired_bootstrap": paired(result.metrics, base.metrics),
            "prefix_recovered": int((result.prefix_hit & ~base.prefix_hit).sum()),
            "prefix_displaced": int((~result.prefix_hit & base.prefix_hit).sum()),
        }
    report = {
        "search_curve": curve,
        "step2_breakdown": breakdown,
        "vs_20_20_20": comparisons,
    }
    diagnostics = collect_teacher_forced_fusion_diagnostics(
        run.model, run.loader, run.device, run.dtype
    )
    if diagnostics:
        report["fusion_diagnostics"] = diagnostics
    if not args.skip_counterfactuals:
        print(f"{name} · counterfactuals", flush=True)
        report["counterfactuals"] = counterfactuals(
            run, base, rankings.get(label(wide)), wide, args.include_stepwise_shs
        )
    return run.dataset.samples, report, {key: r.metrics for key, r in rankings.items()}


def flat_row(run, search, values):
    return {
        "run": run,
        "search": search,
        **{k: v for k, v in values.items() if not isinstance(v, dict)},
    }


def interval(ci):
    return f"{ci['diff']:+.5f} [{ci['ci_low']:+.5f}, {ci['ci_high']:+.5f}]"


def write_outputs(report, output):
    curve, breakdown, trie, shs, tiers, within, cross = [], [], [], [], [], [], []
    wide_tiers, interactions, fusion = [], [], []
    for name, run in report["runs"].items():
        if name == "sasrec":
            curve.append(flat_row(name, "full_catalog", run["item_metrics"]))
            continue
        for key, row in run["search_curve"].items():
            curve.append(flat_row(name, key, row))
        for key, row in run["step2_breakdown"].items():
            breakdown.append(flat_row(name, key, row))
        for key, row in run["vs_20_20_20"].items():
            ci = row["paired_bootstrap"]
            within.append(
                [
                    name,
                    key,
                    interval(ci[R20]),
                    interval(ci[N20]),
                    row["prefix_recovered"],
                    row["prefix_displaced"],
                ]
            )
        cf = run.get("counterfactuals", {})
        for alpha, row in cf.get("trie", {}).items():
            trie.append([name, alpha, row[R20], row[N20], row["invalid_sid_rate"]])
        for key, result in cf.get("shs", {}).items():
            for mode, row in result["modes"].items():
                ref = {"true_only": "off", "on": "true_only", "wrong_only": "off"}.get(
                    mode
                )
                ci = result["paired_bootstrap"].get(f"{mode}:{ref}")
                shs.append(
                    [
                        name,
                        key,
                        mode,
                        row[R20],
                        row[N20],
                        ref,
                        interval(ci[N20]) if ci else None,
                    ]
                )
        for key, rows in (("sidtier", tiers), ("sidtier_wide", wide_tiers)):
            tier = cf.get(key, {})
            for mode, row in tier.get("modes", {}).items():
                ci = tier["paired_bootstrap"].get(f"{mode}:original")
                rows.append(
                    [
                        name,
                        tier.get("search", label(BASE)),
                        mode,
                        row["c0_nll"],
                        row["mean_root_rank"],
                        row["root_hit_rate"],
                        row[R20],
                        row[N20],
                        interval(ci[N20]) if ci else None,
                    ]
                )
        diagnostics = run.get("fusion_diagnostics", {})
        if "c0_bias_rms" in diagnostics:
            fusion.append(
                [
                    name,
                    "c0",
                    report["n"],
                    diagnostics["c0_bias_gate_mean"],
                    None,
                    None,
                    None,
                    diagnostics["c0_bias_rms"],
                    None,
                    diagnostics["c0_bias_max_abs"],
                ]
            )
        for step, stats in diagnostics.get("layer_average", {}).items():
            fusion.append(
                [
                    name,
                    step,
                    stats["active_count"],
                    stats["gate_mean"],
                    stats["gate_std"],
                    stats["rms_hist"],
                    stats["rms_sim"],
                    stats["rms_delta"],
                    stats["cos_hist_sim"],
                    None,
                ]
            )
    for pair, comparisons in report["paired_bootstrap"].items():
        for key, ci in comparisons.items():
            cross.append([pair, key, interval(ci[R20]), interval(ci[N20])])
    for pair, comparisons in report["search_interaction_bootstrap"].items():
        for ci in comparisons.values():
            interactions.append(
                [pair, report["wide_beam"], interval(ci[R20]), interval(ci[N20])]
            )

    pd.DataFrame(curve).to_csv(output / "v4_phase0_search_curve.csv", index=False)
    pd.DataFrame(breakdown).to_csv(
        output / "v4_phase0_step2_breakdown.csv", index=False
    )
    lines = [
        f"# GLASS v4 Phase 0 · {report['split']} · {report['n']} users",
        "",
        (
            "R / N = item Recall / NDCG @20. SID runs use joint_posterior. "
            "Intervals are paired 95% bootstrap CIs. Full cutoffs and bucket_all checks are in JSON."
        ),
    ]

    def fmt(value):
        if value is None:
            return "—"
        return (
            f"{value:.5f}"
            if isinstance(value, float)
            else str(value).replace("|", r"\|")
        )

    def table(title, header, rows):
        if not rows:
            return
        lines.extend(["", f"## {title}", ""])
        for row in [header, ["---"] * len(header), *rows]:
            lines.append("| " + " | ".join(map(fmt, row)) + " |")

    def columns(rows, keys):
        return [[row.get(key) for key in keys] for row in rows]

    table(
        "Search Curve + Exact BnB",
        ["Run", "Search", "R", "N", "SID R@20", "ms/user", "Prefixes mean", "p95"],
        columns(
            curve,
            [
                "run",
                "search",
                R20,
                N20,
                "sid_Recall@20",
                "ms_per_sample",
                "mean_prefixes_expanded",
                "p95_prefixes_expanded",
            ],
        ),
    )
    table(
        "Search vs 20,20,20",
        ["Run", "Search", "ΔR", "ΔN", "Prefix recovered", "Displaced"],
        within,
    )
    if within:
        lines.extend(["", report["prefix_definition"]])
    stages = [
        "root_miss",
        "local_miss",
        "cross_parent_miss",
        "step3_miss",
        "expansion_miss",
        "hit",
    ]
    table(
        "Step-2 Breakdown",
        ["Run", "Search", *stages, "Local MRR", "Ties"],
        columns(
            breakdown, ["run", "search", *stages, "local_mrr", "tie_boundary_count"]
        ),
    )
    table("Trie Counterfactual", ["Run", "α1,α2", "R", "N", "Invalid"], trie)
    table(
        "SHS Counterfactual · offline only",
        ["Run", "Search", "Mode", "R", "N", "Reference", "ΔN"],
        shs,
    )
    tier_header = [
        "Run",
        "Search",
        "Tier",
        "c0 NLL",
        "Mean rank",
        "Root hit",
        "R",
        "N",
        "ΔN vs original",
    ]
    table("SID-Tier Intervention", tier_header, tiers)
    table("SID-Tier Intervention (Wide)", tier_header, wide_tiers)
    table("Cross-Model CIs", ["Candidate:reference", "Search", "ΔR", "ΔN"], cross)
    table(
        "Search Interaction CIs (Wide − 20,20,20)",
        ["Candidate:reference", "Wide", "ΔΔR", "ΔΔN"],
        interactions,
    )
    table(
        "Fusion & C0-Bias Diagnostics",
        [
            "Run",
            "Step",
            "Users",
            "Gate",
            "Gate SD",
            "Hist RMS",
            "Sim RMS",
            "Δ RMS",
            "Cosine",
            "Max abs bias",
        ],
        fusion,
    )
    (output / "v4_phase0_summary.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    save_json(report, output / "v4_phase0_probe_report.json")


def main():
    args, specs = parse_args()
    reference = None
    runs, per_user, comparisons = {}, {}, {}
    for name, (root, folder) in specs.items():
        samples, runs[name], values = evaluate_run(name, root, folder, args)
        reference, per_user[name] = v3.align_users(samples, reference, values)
    if args.sasrec_dir:
        samples, metrics, values = v3.evaluate_sasrec(
            args.sasrec_dir, args.sasrec_stage1_dir, args.split, args.device
        )
        runs["sasrec"] = {"item_metrics": metrics}
        searches = next(iter(per_user.values()))
        _, per_user["sasrec"] = v3.align_users(
            samples, reference, {key: values for key in searches}
        )
    interactions = {}
    base, wide = label(BASE), label(args.wide_beam)
    for pair in args.compare:
        cand, ref = pair.split(":")
        comparisons[pair] = {
            key: paired(values, per_user[ref][key])
            for key, values in per_user[cand].items()
        }
        if "sasrec" not in (cand, ref) and {base, wide} <= comparisons[pair].keys():
            a, b = per_user[cand], per_user[ref]
            interactions[pair] = {
                f"{wide}_minus_{base}": {
                    key: paired_bootstrap_ci(
                        a[wide][key] - a[base][key], b[wide][key] - b[base][key]
                    )
                    for key in a[base]
                }
            }
    report = {
        "split": args.split,
        "n": len(reference),
        "expansion_strategy": "joint_posterior",
        "device": str(args.device),
        "batch_size": args.batch_size,
        "decoder_chunk_size": args.decoder_chunk_size,
        "prefix_definition": "Recovered / displaced counts track the target (c0, c1) prefix "
        "entering / leaving the final top 20 items relative to beam 20,20,20.",
        "runs": runs,
        "paired_bootstrap": comparisons,
        "wide_beam": wide,
        "search_interaction_bootstrap": interactions,
    }
    write_outputs(report, ensure_dir(args.out_dir))
    print(
        f"Evaluated {len(runs)} frozen models on {len(reference)} paired users in {args.out_dir}"
    )


if __name__ == "__main__":
    main()
