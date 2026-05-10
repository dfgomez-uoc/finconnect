"""Embedding providers for FinConnect.

The module separates provider-specific logic from the embedding pipeline so we
can start with a lightweight debug provider and later switch to a real model
without rewriting storage, metadata, or retrieval contracts.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Protocol
import math

import numpy as np


class EmbeddingProvider(Protocol):
    """Minimal protocol implemented by all embedding providers."""

    name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of texts and return a 2D float matrix."""


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return vector / norm


@dataclass
class DebugHashEmbeddingProvider:
    """Deterministic hash-based provider for wiring tests only.

    This is intentionally not a semantic embedding model. It exists so the
    pipeline can be executed and validated end-to-end in environments where no
    real embedding backend is available yet.
    """

    dimension: int = 64
    name: str = "debug-hash"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = [self._embed_one(text) for text in texts]
        return np.vstack(rows).astype(np.float32)

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        tokens = text.lower().split()
        if not tokens:
            return vector

        for token in tokens:
            digest = sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimension
            signed_weight = -1.0 if digest[4] % 2 else 1.0
            vector[bucket] += signed_weight * (1.0 + math.log1p(len(token)))

        return _l2_normalize(vector)


@dataclass
class FastEmbedProvider:
    """Local embedding provider backed by `fastembed`.

    The import is delayed so the project can remain usable before the optional
    dependency is installed.
    """

    model_name: str = "BAAI/bge-small-en-v1.5"
    name: str = "fastembed"

    def __post_init__(self) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on optional dependency
            raise RuntimeError(
                "fastembed is not installed. Install it before using the real embedding provider."
            ) from exc

        self._model = TextEmbedding(model_name=self.model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vectors = list(self._model.embed(texts))
        return np.asarray(vectors, dtype=np.float32)


def build_provider(
    name: str,
    dimension: int = 64,
    model_name: str | None = None,
) -> EmbeddingProvider:
    """Instantiate an embedding provider by name.

    `model_name` is only consumed by the `fastembed` provider; it allows callers
    to swap the underlying Hugging Face model (for instance `bge-small` vs
    `bge-large`) without altering the rest of the pipeline.
    """

    if name == "debug-hash":
        return DebugHashEmbeddingProvider(dimension=dimension)
    if name == "fastembed":
        if model_name:
            return FastEmbedProvider(model_name=model_name)
        return FastEmbedProvider()
    raise ValueError(f"Unsupported embedding provider: {name}")

