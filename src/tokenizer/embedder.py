"""Extract reusable, item-indexed semantic embeddings from Stage 1 text."""

from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from src.utils.io import ensure_dir, save_json

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


class TextEncoder(Protocol):
    def encode(self, texts: list[str], *, batch_size: int) -> np.ndarray: ...


def l2_normalize(emb: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize along the embedding dimension, preserving zero rows."""
    emb = np.asarray(emb, dtype=np.float32)
    if eps <= 0 or not np.isfinite(eps) or not np.isfinite(emb).all():
        raise ValueError("Expected finite embeddings and a positive finite epsilon")
    norms = np.linalg.norm(emb, axis=-1, keepdims=True)
    return emb / np.maximum(norms, eps)


def extract_text_embeddings(
    texts: list[str],
    model_name: str = DEFAULT_MODEL,
    batch_size: int = 256,
    device: str | None = None,
    encoder: TextEncoder | None = None,
) -> np.ndarray:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not texts or not all(isinstance(text, str) for text in texts):
        raise ValueError("Expected a nonempty list of text strings")
    if encoder is None:
        from sentence_transformers import SentenceTransformer

        encoder = SentenceTransformer(model_name, device=device)
    emb = np.asarray(encoder.encode(texts, batch_size=batch_size))
    if emb.ndim != 2 or emb.shape[0] != len(texts) or not emb.shape[1]:
        raise ValueError(f"Expected one embedding per text, got shape {emb.shape}")
    return l2_normalize(emb)


def extract_embeddings_from_stage1(
    artifact_dir: Path,
    cfg: dict,
    device: str | None = None,
    encoder: TextEncoder | None = None,
) -> Path:
    """Write shared Stage 2 embeddings and return the path to item_emb.npy."""
    root = Path(artifact_dir)
    items = pd.read_parquet(
        root / "stage1/item_meta.parquet", columns=["item_idx", "item_text"]
    ).sort_values("item_idx")
    if not np.array_equal(items["item_idx"].to_numpy(), np.arange(len(items))):
        raise ValueError("Stage 1 item_idx must be contiguous and start at zero")
    tokenizer = cfg["tokenizer"]
    model_name = tokenizer.get("embedding_model", DEFAULT_MODEL)
    emb = extract_text_embeddings(
        items["item_text"].tolist(),
        model_name=model_name,
        batch_size=tokenizer.get("embedding_batch_size", 256),
        device=device,
        encoder=encoder,
    )
    output = ensure_dir(root / "stage2_emb")
    path = output / "item_emb.npy"
    np.save(path, emb)
    save_json(
        {"num_items": len(items), "dim": emb.shape[1], "model_name": model_name},
        output / "emb_meta.json",
    )
    return path
