"""Diagnose a generative checkpoint and/or compare held-out metrics across runs."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.eval.diagnostics import (
    amp_dtype,
    beam_inputs,
    benchmark_inference_latency,
    compute_crp,
    compute_gate_vs_length,
    load_sid_datasets,
    save_diagnostic_plots,
    summarize_runs,
)
from src.eval.metrics import (
    compute_item_metrics,
    compute_sid_metrics,
    expand_sids_to_items,
)
from src.inference.beam_search import beam_search_generate
from src.models.glass import GLASS
from src.utils.io import load_config, save_json


@torch.inference_mode()
def diagnose(args, output):
    resolved = args.checkpoint.with_name("config_resolved.yaml")
    config = args.config or (
        resolved if resolved.is_file() else ROOT / "configs/kuairec.yaml"
    )
    cfg = load_config(config, args.override)
    if args.artifact_dir is not None:
        cfg["dataset"]["artifact_dir"] = str(args.artifact_dir)
    train = cfg["train"]
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    mode = args.constraint_mode or train.get("constraint_mode", "trie")
    width = args.beam_size if args.beam_size is not None else train.get("beam_size", 20)
    amp = train.get("amp", True)

    datasets, trie, mapping = load_sid_datasets(cfg, [args.split])
    loader = build_dataloader(
        datasets[args.split],
        train.get("eval_batch_size", 128),
        shuffle=False,
        pin_memory=device.type == "cuda",
    )
    if cfg.get("baseline") == "dualgr":
        from src.models.baselines import DualGR

        model = DualGR(trie.vocab, cfg)
    else:
        model = GLASS(trie.vocab, cfg)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    )
    model.to(device).eval()
    prefixes = {d: [] for d in range(3)}
    targets, items, gates, lengths = [], [], [], []
    dtype = amp_dtype(device, amp)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        for batch in loader:
            result = beam_search_generate(
                model,
                **beam_inputs(model, batch, device),
                beam_size=width,
                constraint_mode=mode,
                trie=trie,
                return_diagnostics=True,
            )
            live = torch.isfinite(result["scores"])
            if not live[:, 0].all():
                raise FloatingPointError("No finite beam for at least one sample")
            for d, beams in result["step_prefixes"].items():
                prefixes[d].append(beams.cpu().numpy())
            targets.append(batch["target_tokens"].numpy())
            items.append(batch["target_item_idx"].numpy())
            if model.use_shs:
                # The final decoder call averages both post-BOS positions. Only
                # these gates have the same ancestry as the returned lengths.
                gates.append(result["step_gates"][2][live].float().cpu().numpy())
                lengths.append(result["ret_lengths"][live].cpu().numpy())

    if not targets:
        raise ValueError("Empty evaluation split")
    steps = {d: np.concatenate(rows) for d, rows in prefixes.items()}
    targets = np.concatenate(targets)
    metrics = compute_sid_metrics(steps[2], targets, valid_sids=trie.valid_triplets)
    ranked = expand_sids_to_items(steps[2], mapping)
    metrics.update(compute_item_metrics(ranked, np.concatenate(items)))
    report = {
        "split": args.split,
        "constraint_mode": mode,
        "beam_size": width,
        "metrics": metrics,
        "crp": compute_crp(steps, targets),
    }
    if gates:
        report["gate_vs_length"] = compute_gate_vs_length(
            np.concatenate(gates),
            np.concatenate(lengths),
            cfg.get("features", {}).get("max_retrieval_len", 30),
        )
    if args.benchmark_latency:
        report["latency"] = benchmark_inference_latency(
            model,
            loader,
            trie,
            constraint_mode=mode,
            beam_size=width,
            device=device,
            amp=amp,
        )
    save_json(report, output / "diagnostics.json")
    save_diagnostic_plots(report, output)
    print(
        f"{args.split} ({mode}) item_NDCG@20={metrics['item_NDCG@20']:.6f} -> {output}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--override", type=Path)
    parser.add_argument("--artifact-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--constraint-mode", choices=("none", "layer", "trie"))
    parser.add_argument("--beam-size", type=int)
    parser.add_argument("--device")
    parser.add_argument("--benchmark-latency", action="store_true")
    parser.add_argument("--summarize-runs", type=Path)
    args = parser.parse_args()
    if not (args.checkpoint or args.summarize_runs):
        parser.error("Provide --checkpoint and/or --summarize-runs")
    if args.checkpoint:
        diagnose(args, args.out_dir or args.checkpoint.parent)
    if args.summarize_runs:
        output = args.out_dir or args.summarize_runs
        summarize_runs(args.summarize_runs, output)
        print((output / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
