"""Residual vector quantization and offline SID generation."""

import json
import logging
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from src.tokenizer.vocab import SIDVocab, build_sid_to_items, compute_collision_report
from src.utils.io import ensure_dir, save_json, set_seed

logger = logging.getLogger(__name__)


class MLPLayers(nn.Sequential):
    def __init__(self, layers: Sequence[int], dropout: float = 0.0, bn: bool = False) -> None:
        modules = []
        for i, (in_dim, out_dim) in enumerate(pairwise(layers)):
            # Keep biases from dominating the small coordinates of unit-length
            # embeddings before the first batch initializes the codebooks.
            linear = nn.Linear(in_dim, out_dim)
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            modules.append(linear)
            if i < len(layers) - 2:
                if bn:
                    modules.append(nn.BatchNorm1d(out_dim))
                modules.append(nn.ReLU())
                if dropout:
                    modules.append(nn.Dropout(dropout))
        super().__init__(*modules)


@torch.no_grad()
def sinkhorn_algorithm(distances: Tensor, epsilon: float, n_iters: int) -> Tensor:
    """Balance code usage across the batch, returning one distribution per item."""
    if epsilon <= 0 or n_iters < 1 or not math.isfinite(epsilon):
        raise ValueError("Sinkhorn requires positive epsilon and iteration count")
    if not torch.isfinite(distances).all():
        raise ValueError("Non-finite distances in Sinkhorn")
    log_q = -distances.double() / epsilon
    for _ in range(n_iters):
        # Equal column masses followed by unit row masses. The common
        # column scaling factor cancels in the row normalization.
        log_q -= torch.logsumexp(log_q, dim=0, keepdim=True)
        log_q -= torch.logsumexp(log_q, dim=1, keepdim=True)
    return log_q.exp().to(distances.dtype)


def _distances(x: Tensor, centers: Tensor) -> Tensor:
    squared = x.square().sum(1, keepdim=True) + centers.square().sum(1)
    return torch.addmm(squared, x, centers.T, alpha=-2).clamp_min_(0)


@torch.no_grad()
def _kmeans(x: Tensor, k: int, iterations: int) -> Tensor:
    generator = torch.Generator(device=x.device).manual_seed(torch.initial_seed())
    indices = torch.randperm(len(x), device=x.device, generator=generator)
    if k > len(x):
        extra = torch.randint(len(x), (k - len(x),), device=x.device, generator=generator)
        indices = torch.cat((indices, extra))
    centers = x[indices[:k]]
    for _ in range(iterations):
        labels = _distances(x, centers).argmin(1)
        sums = torch.zeros_like(centers).index_add_(0, labels, x)
        counts = x.new_zeros(k).index_add_(0, labels, x.new_ones(len(x)))[:, None]
        # Retain the sampled center if no item is assigned to it.
        centers = torch.where(counts > 0, sums / counts.clamp_min(1), centers)
    return centers


class VectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e: int,
        e_dim: int,
        beta: float = 0.25,
        kmeans_init: bool = True,
        kmeans_iters: int = 100,
        sk_epsilon: float = 0.0,
        sk_iters: int = 50,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(n_e, e_dim)
        nn.init.uniform_(self.embedding.weight, -1 / n_e, 1 / n_e)
        self.register_buffer("initialized", torch.tensor(not kmeans_init))
        self.kmeans_iters = kmeans_iters
        self.beta = beta
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

    def forward(self, x: Tensor, use_sk: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        flat = x.reshape(-1, self.embedding.embedding_dim)
        with torch.no_grad():
            if self.training and not self.initialized:
                centers = _kmeans(flat, self.embedding.num_embeddings, self.kmeans_iters)
                self.embedding.weight.copy_(centers)
                self.initialized.fill_(True)
            distances = _distances(flat, self.embedding.weight)
            if self.training and use_sk and self.sk_epsilon > 0:
                low, high = torch.aminmax(distances)
                # Map the current distance range to [-1, 1] for a scale-independent epsilon.
                scaled = 2 * (distances - low) / (high - low).clamp_min(1e-12) - 1
                indices = sinkhorn_algorithm(scaled, self.sk_epsilon, self.sk_iters).argmax(1)
            else:
                indices = distances.argmin(1)
        indices = indices.view(x.shape[:-1])
        x_q = self.embedding(indices)
        loss = F.mse_loss(x_q, x.detach()) + self.beta * F.mse_loss(x_q.detach(), x)
        return x + (x_q - x).detach(), loss, indices


class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        n_e_list: Sequence[int],
        e_dim: int,
        sk_epsilons: Sequence[float],
        beta: float = 0.25,
        kmeans_init: bool = True,
        kmeans_iters: int = 100,
        sk_iters: int = 50,
    ) -> None:
        super().__init__()
        if not n_e_list or len(n_e_list) != len(sk_epsilons):
            raise ValueError("Expected one Sinkhorn epsilon per codebook")
        self.vq = nn.ModuleList(
            VectorQuantizer(k, e_dim, beta, kmeans_init, kmeans_iters, eps, sk_iters)
            for k, eps in zip(n_e_list, sk_epsilons)
        )

    def get_codebooks(self) -> list[Tensor]:
        return [layer.embedding.weight for layer in self.vq]

    def forward(self, x: Tensor, use_sk: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        residual = x
        losses, codes = [], []
        for layer in self.vq:
            quantized, loss, code = layer(residual, use_sk)
            # Each commitment term sees the encoder gradient, without
            # backpropagating into earlier codebooks.
            residual = residual - quantized.detach()
            losses.append(loss)
            codes.append(code)
        # Apply straight-through once for the sum of all selected vectors.
        return x - residual.detach(), torch.stack(losses).sum(), torch.stack(codes, dim=-1)


class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_emb_list: Sequence[int],
        e_dim: int = 32,
        layers: Sequence[int] = (512, 256, 128, 64),
        dropout_prob: float = 0.0,
        bn: bool = False,
        quant_loss_weight: float = 1.0,
        beta: float = 0.25,
        kmeans_init: bool = True,
        kmeans_iters: int = 100,
        sk_epsilons: Sequence[float] = (0.0, 0.0, 0.003),
        sk_iters: int = 50,
    ) -> None:
        super().__init__()
        dims = [in_dim, *layers, e_dim]
        self.encoder = MLPLayers(dims, dropout_prob, bn)
        self.decoder = MLPLayers(dims[::-1], dropout_prob, bn)
        self.rq = ResidualVectorQuantizer(
            num_emb_list, e_dim, sk_epsilons, beta, kmeans_init, kmeans_iters, sk_iters
        )
        self.quant_loss_weight = quant_loss_weight

    def forward(self, x: Tensor, use_sk: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        z, loss, indices = self.rq(self.encoder(x), use_sk)
        return self.decoder(z), loss, indices

    @torch.no_grad()
    def get_indices(self, x: Tensor, use_sk: bool = False) -> Tensor:
        return self.rq(self.encoder(x), use_sk)[2]

    def compute_loss(
        self, recon: Tensor, quant_loss: Tensor, x: Tensor
    ) -> tuple[Tensor, Tensor]:
        recon_loss = F.mse_loss(recon, x)
        return recon_loss + self.quant_loss_weight * quant_loss, recon_loss


@torch.no_grad()
def _evaluate(model: RQVAE, items: Tensor, sizes: list[int]) -> tuple[np.ndarray, dict]:
    model.eval()
    recon, _, indices = model(items, use_sk=False)
    mse = F.mse_loss(recon, items).item()
    if not math.isfinite(mse):
        raise FloatingPointError("Non-finite reconstruction error during RQ-VAE evaluation")
    raw = indices.cpu().numpy().astype(np.int16)
    report = compute_collision_report(raw, sizes, mse)
    _, counts = np.unique(raw, axis=0, return_counts=True)
    ratios = []
    for depth, size in enumerate(sizes):
        p = np.bincount(raw[:, depth], minlength=size) / len(raw)
        p = p[p > 0]
        ratios.append(math.exp(float(-p @ np.log(p))) / size)
    report.update(
        ambiguous_item_fraction=float(counts[counts > 1].sum() / len(raw)),
        max_bucket_size=report["max_collision_depth"],
        layer_effective_ratios=ratios,
    )
    return raw, report


def train_and_freeze_rqvae(
    item_emb: np.ndarray,
    output_dir: Path,
    cfg: dict,
    train_item_counts: np.ndarray | None = None,
    device: str = "cpu",
) -> dict:
    t0 = time.perf_counter()
    started_at = datetime.now(UTC).isoformat()
    options = cfg["tokenizer"]
    sizes = options["codebook_sizes"]
    vocab = SIDVocab(sizes)
    if vocab.depth != 3:
        raise ValueError("Stage 2 requires exactly three codebooks")
    if item_emb.ndim != 2 or not item_emb.size or not np.isfinite(item_emb).all():
        raise ValueError("Expected a nonempty finite item embedding matrix")
    epochs = options.get("epochs", 300)
    eval_step = options.get("eval_step", 10)
    batch_size = options.get("batch_size", 1024)
    if min(epochs, eval_step, batch_size) < 1:
        raise ValueError("epochs, eval_step and batch_size must be positive")
    set_seed(cfg.get("train", {}).get("seed", 2025))
    items = torch.as_tensor(item_emb, dtype=torch.float32, device=device)
    model_kwargs = {
        key: options[key]
        for key in (
            "e_dim",
            "dropout_prob",
            "bn",
            "quant_loss_weight",
            "beta",
            "kmeans_init",
            "kmeans_iters",
            "sk_epsilons",
            "sk_iters",
        )
        if key in options
    }
    if "mlp_layers" in options:
        model_kwargs["layers"] = options["mlp_layers"]
    model = RQVAE(items.shape[1], sizes, **model_kwargs).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=options.get("lr", 1e-3),
        weight_decay=options.get("weight_decay", 0.01),
    )
    batches = math.ceil(len(items) / batch_size)
    if options.get("bn") and len(items) // batches < 2:
        raise ValueError("BatchNorm requires at least two items per batch")
    steps = epochs * batches
    warmup = options.get("warmup_steps", max(1, steps // 20))
    if not 0 <= warmup <= steps:
        raise ValueError("warmup_steps must be between zero and the total training steps")

    def cosine_schedule(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_schedule)
    checkpoint = ensure_dir(output_dir) / "rqvae_best.pth"
    best = (math.inf, math.inf)
    best_epoch = 0
    epoch_durations = []
    with (output_dir / "rqvae_history.jsonl").open("w", encoding="utf-8") as history:
        for epoch in range(1, epochs + 1):
            epoch_start = time.perf_counter()
            model.train()
            order = torch.randperm(len(items), device=device)
            for indices in order.tensor_split(batches):
                x = items[indices]
                optimizer.zero_grad(set_to_none=True)
                recon, quant_loss, _ = model(x, use_sk=True)
                loss, _ = model.compute_loss(recon, quant_loss, x)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite RQ-VAE loss at epoch {epoch}")
                loss.backward()
                optimizer.step()
                schedule.step()
            if items.is_cuda:
                torch.cuda.synchronize(items.device)
            epoch_durations.append(time.perf_counter() - epoch_start)
            if epoch % eval_step == 0 or epoch == epochs:
                _, report = _evaluate(model, items, sizes)
                record = {
                    "epoch": epoch,
                    "collision_rate": report["collision_rate"],
                    "recon_mse": report["recon_mse"],
                    "epoch_sec": epoch_durations[-1],
                    "elapsed_sec": time.perf_counter() - t0,
                    "timestamp": datetime.now(UTC).isoformat(),
                }
                print(json.dumps(record, allow_nan=False), file=history, flush=True)
                score = (report["collision_rate"], report["recon_mse"])
                logger.info("Epoch %d: collision %.4f, recon MSE %.6f", epoch, *score)
                if score < best:
                    best, best_epoch = score, epoch
                    torch.save(model.state_dict(), checkpoint)

    train_sec = time.perf_counter() - t0
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    raw, report = _evaluate(model, items, sizes)
    tokens = vocab.encode_raw(raw)
    mapping = build_sid_to_items(tokens, train_item_counts)
    np.save(output_dir / "item_to_sid_raw.npy", raw)
    np.save(output_dir / "item_to_sid_tok.npy", tokens)
    save_json(mapping, output_dir / "sid_to_items.json")
    vocab.save(output_dir / "vocab.json")
    report.update(
        started_at=started_at,
        train_sec=train_sec,
        epoch_durations_sec=epoch_durations,
        device=str(device),
        gpu_name=torch.cuda.get_device_name(device) if items.is_cuda else "cpu",
        best_epoch=best_epoch,
    )
    save_json(report, output_dir / "rqvae_report.json")
    return report
