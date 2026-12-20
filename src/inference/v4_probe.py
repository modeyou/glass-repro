"""Frozen three-layer SID decoding and offline attribution probes."""

import math
from collections import Counter, defaultdict

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from src.inference.beam_search import _log_probs, _select_shs, _topk
from src.inference.trie import SIDTrie
from src.models.glass import GLASS
from src.tokenizer.vocab import SIDVocab


def scored_layer_log_probs(
    logits: Tensor, allowed: Tensor, vocab: SIDVocab, depth: int, alpha: float = 1.0
) -> tuple[Tensor, Tensor]:
    """Interpolate legal-mass normalization without admitting illegal tokens."""
    start, end = vocab.layer_token_range(depth)
    log_q = F.log_softmax(logits[:, start:end].float(), dim=-1)
    legal = allowed[:, start:end]
    log_m = torch.logsumexp(log_q.masked_fill(~legal, -torch.inf), dim=-1)
    log_m = log_m.masked_fill(~legal.any(dim=-1), 0.0)
    if alpha == 1.0:
        # Algebraically log_q - log_m. Preserve the original rounding at top-k ties.
        return _log_probs(logits, allowed), log_m
    layer = log_q - alpha * log_m[:, None]
    scores = log_q.new_full(logits.shape, -torch.inf)
    scores[:, start:end] = layer.masked_fill(~legal, -torch.inf)
    return scores, log_m


def _chunked_forward_decoder(
    model: GLASS,
    ids: Tensor,
    encoded: Tensor,
    mask: Tensor,
    sim_hidden: Tensor | None,
    sim_mask: Tensor | None,
    users: Tensor,
    roots: Tensor,
    decoder_chunk_size: int = 1024,
) -> Tensor:
    """Gather encoder and root-specific retrieval memory only for the current chunk."""
    if decoder_chunk_size < 1:
        raise ValueError("decoder_chunk_size must be positive")
    outputs = []
    for start in range(0, len(ids), decoder_chunk_size):
        chunk = slice(start, start + decoder_chunk_size)
        u, r = users[chunk], roots[chunk]
        logits, _, _ = model.forward_decoder(
            ids[chunk],
            encoded[u],
            mask[u],
            sim_hidden[r] if sim_hidden is not None else None,
            sim_mask[r] if sim_mask is not None else None,
            mask_step0=True,
        )
        outputs.append(logits[:, -1])
    return torch.cat(outputs)


def _start(
    model: GLASS,
    history_tokens: Tensor,
    history_mask: Tensor,
    sidtier: Tensor | None,
    trie: SIDTrie,
) -> tuple[Tensor, Tensor, Tensor]:
    model.eval()
    encoded, mask = model.forward_encoder(history_tokens, history_mask, sidtier=sidtier)
    bos = history_tokens.new_full((len(history_tokens), 1), model.vocab.bos_id)
    logits, _, _ = model.forward_decoder(
        bos,
        encoded,
        mask,
        sim_hidden=None,
        sim_mask_bool=None,
        sidtier=sidtier,
    )
    allowed = trie.allowed_mask(None, 0, bos.device)
    return encoded, mask, _log_probs(logits[:, -1], allowed)


def _retrieval(
    model: GLASS,
    first: Tensor,
    tokens: Tensor | None,
    mask: Tensor | None,
    mode: str = "on",
    targets: Tensor | None = None,
    all_sim_gaps: Tensor | None = None,
) -> tuple[Tensor | None, Tensor | None]:
    if not model.use_shs or tokens is None:
        return None, None
    if tokens.size(1) != model.vocab.codebook_sizes[0]:
        raise ValueError("SHS bucket count differs from the first codebook size")
    bucket = first - model.vocab.offsets[0]
    selected, legal, selected_gaps = _select_shs(bucket, tokens, mask, all_sim_gaps)
    if legal is None:
        legal = selected.ne(model.vocab.pad_id)
    if mode == "off":
        legal.zero_()
    elif mode in ("true_only", "wrong_only"):
        match = first == targets[:, :1]
        legal &= (match if mode == "true_only" else ~match).unsqueeze(-1)
    hidden, sim_mask = model.encode_sim_with_mask(
        selected.flatten(0, 1), legal.flatten(0, 1), selected_gaps
    )
    if mode != "on":
        # A flat projection can have nonzero bias even when the bucket is disabled.
        hidden = hidden * sim_mask.any(-1)[:, None, None]
    return hidden, sim_mask


def _step2_probe(
    trie: SIDTrie,
    targets: Tensor,
    step0_lp: Tensor,
    first: Tensor,
    candidates: Tensor,
    allowed: Tensor,
    log_m: Tensor,
    scores: Tensor,
    prefixes: Tensor,
    sim_tokens: Tensor | None,
    sim_mask: Tensor | None,
) -> dict[str, Tensor]:
    batch, width = first.shape
    rows = torch.arange(batch, device=first.device)
    true_root = first == targets[:, :1]
    root_hit = true_root.any(1)
    # _topk may repeat the best root as a dead placeholder. The first is live.
    parent = true_root.long().argmax(1)
    local = candidates[rows, parent]
    truth = local[rows, targets[:, 1]]
    higher = (candidates > truth[:, None, None]).sum(2)
    equal = (candidates == truth[:, None, None]).sum(2)
    above, ties = higher[rows, parent], equal[rows, parent]
    last = scores.isfinite().sum(1) - 1
    margin = truth - scores[rows, last]
    c0_lp = step0_lp[rows, targets[:, 0]]
    lengths = torch.full_like(parent, -1)
    if sim_tokens is not None:
        bucket = targets[:, 0] - trie.vocab.offsets[0]
        actual = (
            sim_tokens[rows, bucket].ne(trie.vocab.pad_id)
            if sim_mask is None
            else sim_mask[rows, bucket].bool()
        )
        lengths = actual.sum(1) // 3
    children = trie.allowed_mask(targets[:, :2], 2, targets.device)
    return {
        "c0_nll": -c0_lp,
        "root_rank": 1 + (step0_lp > c0_lp[:, None]).sum(1),
        "root_hit": root_hit,
        "true_c0_ret_len": lengths,
        "true_c0_empty_shs": lengths == 0,
        "r_local": (above + 1).masked_fill(~root_hit, -1),
        "local_ties": (ties - 1).masked_fill(~root_hit, -1),
        "n_cross": (higher.sum(1) - above).masked_fill(~root_hit, -1),
        "cross_ties": (equal.sum(1) - ties).masked_fill(~root_hit, -1),
        "margin_to_k2": margin.masked_fill(~root_hit, torch.nan),
        "true_c1_legal_count": allowed.sum(1)
        .view(batch, width)[rows, parent]
        .masked_fill(~root_hit, -1),
        "true_c1_log_M": log_m.view(batch, width)[rows, parent].masked_fill(
            ~root_hit, torch.nan
        ),
        "step2_kept": (prefixes == targets[:, None, :2]).all(2).any(1),
        "single_branch_c2": children.sum(1) == 1,
    }


@torch.no_grad()
def staged_beam_search_generate(
    model: GLASS,
    history_tokens: Tensor,
    history_mask: Tensor,
    all_sim_tokens: Tensor | None,
    all_sim_mask: Tensor | None,
    sidtier: Tensor | None = None,
    beam_widths: tuple[int, int, int] = (20, 20, 20),
    trie: SIDTrie | None = None,
    trie_alphas: tuple[float, float] = (1.0, 1.0),
    shs_mode: str = "on",
    target_sids: Tensor | None = None,
    decoder_chunk_size: int = 1024,
    all_sim_gaps: Tensor | None = None,
    shs_step_scope: str = "both",
) -> dict:
    if len(beam_widths) != 3 or any(type(k) is not int or k < 1 for k in beam_widths):
        raise ValueError("beam_widths must contain three positive integers")
    if trie is None:
        raise ValueError("trie is required")
    if shs_mode not in ("on", "off", "true_only", "wrong_only"):
        raise ValueError("Invalid shs_mode")
    if shs_step_scope not in ("both", "c1_only", "c2_only"):
        raise ValueError("Invalid shs_step_scope")
    if shs_mode in ("true_only", "wrong_only") and target_sids is None:
        raise ValueError("Path-specific SHS requires target_sids")
    if len(trie_alphas) != 2 or not all(map(math.isfinite, trie_alphas)):
        raise ValueError("Expected two finite trie_alphas")
    batch, device, vocab = len(history_tokens), history_tokens.device, model.vocab
    encoded, mask, step0_lp = _start(model, history_tokens, history_mask, sidtier, trie)
    scores, first = _topk(step0_lp, beam_widths[0])
    intervention = _retrieval(
        model, first, all_sim_tokens, all_sim_mask, shs_mode, target_sids, all_sim_gaps
    )
    original = intervention
    if shs_step_scope != "both" and shs_mode != "on":
        original = _retrieval(
            model, first, all_sim_tokens, all_sim_mask, all_sim_gaps=all_sim_gaps
        )
    roots = torch.arange(first.numel(), device=device)
    ids = torch.stack([torch.full_like(first, vocab.bos_id), first], dim=-1).flatten(
        0, 1
    )
    rows = torch.arange(batch, device=device)[:, None]
    result = {}
    for depth in (1, 2):
        sim, sim_mask = (
            intervention if shs_step_scope in ("both", f"c{depth}_only") else original
        )
        width = scores.size(1)
        users = rows.expand(-1, width).reshape(-1)
        logits = _chunked_forward_decoder(
            model, ids, encoded, mask, sim, sim_mask, users, roots, decoder_chunk_size
        )
        allowed = trie.allowed_mask(ids[:, 1:], depth, device)
        layer, log_m = scored_layer_log_probs(
            logits, allowed, vocab, depth, trie_alphas[depth - 1]
        )
        candidates = scores[:, :, None] + layer.view(batch, width, -1)
        scores, indices = _topk(candidates.flatten(1), beam_widths[depth])
        parent = (rows * width + indices // vocab.vocab_size).flatten()
        token = (indices % vocab.vocab_size).reshape(-1, 1)
        ids = torch.cat([ids[parent], token], dim=1)
        roots = roots[parent]
        prefixes = ids[:, 1:].reshape(batch, beam_widths[depth], depth + 1)
        if depth == 1 and target_sids is not None:
            result["probe"] = _step2_probe(
                trie,
                target_sids,
                step0_lp,
                first,
                candidates,
                allowed,
                log_m,
                scores,
                prefixes,
                all_sim_tokens,
                all_sim_mask,
            )
    result.update(preds=prefixes, scores=scores)
    if target_sids is not None:
        result["probe"]["step3_kept"] = (prefixes == target_sids[:, None]).all(2).any(1)
    return result


def _fusion_summary(stats):
    n = stats["active_count"]
    if not n:
        return {
            "active_count": 0,
            "gate_mean": None,
            "gate_std": None,
            "rms_hist": None,
            "rms_sim": None,
            "rms_delta": None,
            "cos_hist_sim": None,
        }
    mean = float(stats["gate_sum"]) / n
    variance = float(stats["gate_sq_sum"]) / n - mean**2
    return {
        "active_count": n,
        "gate_mean": mean,
        "gate_std": math.sqrt(max(variance, 0.0)),
        **{
            f"rms_{key}": math.sqrt(float(stats[f"rms_{key}_sq_sum"]) / n)
            for key in ("hist", "sim", "delta")
        },
        "cos_hist_sim": float(stats["cos_sum"]) / n,
    }


@torch.inference_mode()
def collect_teacher_forced_fusion_diagnostics(model, loader, device, dtype) -> dict:
    """Measure retrieval residuals on true paths and root corrections on all users."""
    if not (model.use_shs or model.sidtier_c0_bias):
        return {}
    model.eval()
    device = torch.device(device)
    totals = defaultdict(Counter)
    count = 0
    bias_sq = gate_sum = 0.0
    max_abs = torch.zeros((), device=device)
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        for batch in loader:
            labels = batch["target_tokens"]
            count += len(labels)
            tier = batch["sidtier"].to(device) if model.use_sidtier else None
            encoded, mask = model.forward_encoder(
                batch["history_tokens"].to(device),
                batch["history_mask"].to(device),
                tier,
            )
            sim = sim_mask = None
            if model.use_shs:
                # Select the true root before transfer, without materializing all beams.
                rows = torch.arange(len(labels), device=labels.device)
                buckets = labels[:, 0] - model.vocab.offsets[0]
                gaps = (
                    batch["all_sim_gaps"][rows, buckets].to(device)
                    if model.shs_use_gap
                    else None
                )
                sim, sim_mask = model.encode_sim_with_mask(
                    batch["sim_tokens"][rows, buckets].to(device),
                    batch["sim_mask"][rows, buckets].to(device),
                    gaps,
                )
            stats = []
            model.forward_decoder(
                model._shift_right(labels.to(device)),
                encoded,
                mask,
                sim,
                sim_mask,
                sidtier=tier,
                fusion_stats=stats,
            )
            for row in stats:
                key = row.pop("layer"), row.pop("step")
                totals[key].update(row)
            if model.sidtier_c0_bias:
                delta, gate = model._last_c0_bias
                bias_sq += delta.square().sum(dtype=torch.float64)
                gate_sum += gate.sum(dtype=torch.float64)
                max_abs = torch.maximum(max_abs, delta.abs().max())
    if not count:
        raise ValueError("Empty evaluation split")
    result = {}
    if totals:
        layers = defaultdict(dict)
        pooled = defaultdict(Counter)
        for (layer, step), sums in totals.items():
            layers[str(layer)][f"c{step}"] = _fusion_summary(sums)
            pooled[f"c{step}"].update(sums)
        average = {step: _fusion_summary(sums) for step, sums in pooled.items()}
        # Each layer observes the same active users. Report users, not user-layer pairs.
        for row in average.values():
            row["active_count"] //= len(layers)
        result.update(per_layer=dict(layers), layer_average=average)
    if model.sidtier_c0_bias:
        result.update(
            c0_bias_rms=math.sqrt(
                float(bias_sq) / (count * model.vocab.codebook_sizes[0])
            ),
            c0_bias_max_abs=float(max_abs),
            c0_bias_gate_mean=float(gate_sum) / count,
        )
    return result


def _item_priors(
    trie: SIDTrie, sid_to_items: dict[str, list[int]], item_counts: np.ndarray
) -> dict[tuple[int, int, int], list[tuple[int, float]]]:
    counts = np.asarray(item_counts)
    if (
        counts.ndim != 1
        or counts.dtype.kind not in "iuf"
        or not np.isfinite(counts).all()
        or (counts < 0).any()
    ):
        raise ValueError("Expected finite nonnegative item_counts")
    counts = counts.tolist()
    priors = {}
    for sid in trie.valid_triplets:
        bucket = sid_to_items.get("-".join(map(str, sid)))
        if not bucket or any(j < 0 or j >= len(counts) for j in bucket):
            raise ValueError(f"Missing or invalid item bucket for SID {sid}")
        denom = float(sum(counts[j] for j in bucket) + len(bucket))
        priors[sid] = [(j, math.log((float(counts[j]) + 1.0) / denom)) for j in bucket]
    return priors


@torch.no_grad()
def exact_full_catalog_rank(
    model: GLASS,
    history_tokens: Tensor,
    history_mask: Tensor,
    all_sim_tokens: Tensor | None,
    all_sim_mask: Tensor | None,
    sidtier: Tensor | None = None,
    trie: SIDTrie | None = None,
    sid_to_items: dict[str, list[int]] | None = None,
    item_counts: np.ndarray | None = None,
    max_k: int = 20,
    expand_chunk_per_user: int = 64,
    decoder_chunk_size: int = 1024,
    all_sim_gaps: Tensor | None = None,
) -> dict:
    """Rank distinct items exactly. Both remaining log factors are nonpositive."""
    if trie is None or sid_to_items is None or item_counts is None:
        raise ValueError("trie, sid_to_items and item_counts are required")
    if max_k < 1 or expand_chunk_per_user < 1:
        raise ValueError("max_k and expand_chunk_per_user must be positive")
    priors = _item_priors(trie, sid_to_items, item_counts)
    batch, device = len(history_tokens), history_tokens.device
    encoded, mask, step0_lp = _start(model, history_tokens, history_mask, sidtier, trie)
    legal_roots = trie.root_mask.nonzero().flatten().to(device)
    width = len(legal_roots)
    first = legal_roots.expand(batch, -1)
    sim, sim_mask = _retrieval(
        model, first, all_sim_tokens, all_sim_mask, all_sim_gaps=all_sim_gaps
    )
    roots = torch.arange(batch * width, device=device)
    bos = model.vocab.bos_id
    ids = torch.stack([torch.full_like(roots, bos), first.flatten()], dim=1)
    logits = _chunked_forward_decoder(
        model,
        ids,
        encoded,
        mask,
        sim,
        sim_mask,
        roots // width,
        roots,
        decoder_chunk_size,
    )
    lp = _log_probs(logits, trie.allowed_mask(ids[:, 1:], 1, device))
    prefixes = list(trie.l2_allowed)
    pairs = torch.tensor(prefixes, device=device)
    slots = torch.searchsorted(legal_roots, pairs[:, 0].contiguous())
    upper = step0_lp[:, pairs[:, 0]] + lp.view(batch, width, -1)[:, slots, pairs[:, 1]]
    upper = upper.cpu().numpy()
    if not np.isfinite(upper).all():
        raise FloatingPointError("Non-finite legal prefix score")
    order = np.argsort(-upper, axis=1)
    cursor = np.zeros(batch, dtype=np.int64)
    bounds = np.full(batch, -np.inf)
    # Negative item and SID scores give ascending lexicographic tie-breaking.
    best: list[dict[int, tuple[float, float, int]]] = [{} for _ in range(batch)]
    while True:
        owners, selected = [], []
        for u in range(batch):
            start = cursor[u]
            for p in order[u, start : start + expand_chunk_per_user]:
                if float(upper[u, p]) < bounds[u] - 1e-6:
                    break
                owners.append(u)
                selected.append(p)
                cursor[u] += 1
        if not owners:
            break
        users = torch.tensor(owners, device=device)
        idx = torch.as_tensor(np.asarray(selected), device=device)
        chosen = pairs[idx]
        ids = torch.cat([torch.full_like(users[:, None], bos), chosen], dim=1)
        logits = _chunked_forward_decoder(
            model,
            ids,
            encoded,
            mask,
            sim,
            sim_mask,
            users,
            users * width + slots[idx],
            decoder_chunk_size,
        )
        child_lp = _log_probs(logits, trie.allowed_mask(chosen, 2, device))
        # Transfer one batch, never synchronize the GPU per prefix or item.
        children = child_lp.cpu().numpy()
        for u, p, row in zip(owners, selected, children, strict=True):
            prefix = prefixes[p]
            for token in trie.l2_allowed[prefix]:
                sid_score = float(upper[u, p] + row[token])
                if not math.isfinite(sid_score):
                    raise FloatingPointError("Non-finite legal SID score")
                for item, prior in priors[(*prefix, token)]:
                    entry = (-(sid_score + prior), -sid_score, item)
                    if item not in best[u] or entry < best[u][item]:
                        best[u][item] = entry
        for u in set(owners):
            # Discarded items cannot improve the bound unless seen again with a
            # better score, in which case they are reconsidered on that visit.
            top = sorted(best[u].values())[:max_k]
            best[u] = {entry[2]: entry for entry in top}
            if len(top) == max_k:
                bounds[u] = -top[-1][0]

    items = np.full((batch, max_k), -1, dtype=np.int64)
    scores = np.full((batch, max_k), -np.inf, dtype=np.float32)
    for u, ranked in enumerate(best):
        for i, (negative, _, item) in enumerate(ranked.values()):
            items[u, i], scores[u, i] = item, -negative
    return {
        "pred_items": items,
        "pred_item_scores": scores,
        "prefixes_expanded": cursor,
        "total_legal_prefixes": len(prefixes),
    }


def summarize_step2_breakdown(
    probe: dict[str, np.ndarray | Tensor],
    pred_items: np.ndarray,
    target_items: np.ndarray,
    k2: int,
) -> dict:
    """Count the first elimination stage and condition survival on reaching it."""
    p = {
        key: value.cpu().numpy() if isinstance(value, Tensor) else np.asarray(value)
        for key, value in probe.items()
    }
    n = len(target_items)
    if not n or k2 < 1 or any(x.shape != (n,) for x in p.values()):
        raise ValueError("Expected paired nonempty probe vectors and positive k2")
    root, kept, final = (
        p[k].astype(bool) for k in ("root_hit", "step2_kept", "step3_kept")
    )
    rank, margin = p["r_local"], p["margin_to_k2"]
    hit = (pred_items[:, :20] == target_items[:, None]).any(1)
    early = ~hit & ~final & ~kept
    cross = early & root & (rank <= k2)
    categories = {
        "root_miss": early & ~root,
        "local_miss": early & root & (rank > k2),
        "cross_parent_miss": cross,
        "step3_miss": ~hit & ~final & kept,
        "expansion_miss": ~hit & final,
        "hit": hit,
    }
    if not np.all(np.stack(list(categories.values())).sum(0) == 1):
        raise ValueError("Elimination categories do not partition the samples")

    def mean(values: np.ndarray, where: np.ndarray) -> float | None:
        return float(values[where].mean()) if where.any() else None

    single = p["single_branch_c2"].astype(bool)
    empty = p["true_c0_empty_shs"].astype(bool)
    # A checkpoint without retrieval has no observed SHS lengths.
    observed = p.get("true_c0_ret_len", np.zeros(n)) >= 0
    return {
        "n": n,
        **{key: int(mask.sum()) for key, mask in categories.items()},
        **{f"local_rank_at_{k}": mean(rank <= k, root) for k in (1, 5, 10, 20)},
        "local_mrr": float((1 / rank[root]).mean()) if root.any() else None,
        "mean_margin_to_k2_kept": mean(margin, root & kept),
        "mean_margin_to_k2_missed": mean(margin, root & ~kept),
        "true_c0_empty_shs_rate_all": mean(empty, observed),
        "true_c0_empty_shs_rate_root_hit": mean(empty, observed & root),
        "step2_survival_empty_shs": mean(kept, observed & root & empty),
        "step2_survival_nonempty_shs": mean(kept, observed & root & ~empty),
        "single_branch_c2_fraction": float(single.mean()),
        "step3_survival_single_branch": mean(final, kept & single),
        "step3_survival_multi_branch": mean(final, kept & ~single),
        "tie_boundary_count": int((cross & (rank + p["n_cross"] <= k2)).sum()),
    }
