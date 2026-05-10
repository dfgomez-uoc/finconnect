"""Embedding-based candidate linker (hybrid linker Stage 2.5).

Given the pre-computed graph entity embeddings (``data/grafo/embeddings/
entities.{npy,csv}``), this provider returns top-k semantically similar
graph nodes for an article body. It is restricted to conceptual node
families (industry/material/regulation/technology) so company linking
stays handled by NER + dictionary; the resulting synthetic candidates are
then routed through the same graph-coherence stage as everything else.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Protocol

import numpy as np
import pandas as pd


CONCEPTUAL_FAMILIES = ("industry", "material", "regulation", "technology")


@dataclass(frozen=True)
class EmbeddingCandidate:
    """A graph node proposed by the embedding linker for one article."""

    node_id: str
    label: str
    node_family: str
    cosine_similarity: float


class _EmbedderLike(Protocol):
    name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - protocol
        ...


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class EmbeddingLinker:
    """Stage 2.5 provider: embed article text, return top-k graph nodes.

    The catalog (``entity_catalog`` from
    :func:`finconnect.linking.entity_linker.build_entity_catalog`) is used
    only to recover ``node_family`` per node, so the provider can filter
    candidates to the conceptual families. The encoder must produce
    vectors aligned with the matrix at ``vectors_path`` (same model that
    built ``entities.npy``).
    """

    name = "embedding-linker"

    def __init__(
        self,
        embedder: _EmbedderLike,
        *,
        vectors: np.ndarray,
        metadata: pd.DataFrame,
        node_family_by_id: Mapping[str, str],
        threshold: float = 0.55,
        top_k: int = 20,
        allowed_families: Iterable[str] = CONCEPTUAL_FAMILIES,
    ) -> None:
        if vectors.ndim != 2 or vectors.shape[0] != len(metadata):
            raise ValueError(
                "Embedding matrix and metadata must be row-aligned 2D arrays."
            )
        self._embedder = embedder
        self._vectors = _l2_normalize_rows(vectors.astype(np.float32))
        self._metadata = metadata.reset_index(drop=True)
        self._node_family_by_id = dict(node_family_by_id)
        self._threshold = float(threshold)
        self._top_k = int(top_k)
        self._allowed_families = set(allowed_families)

        # Pre-compute per-row family/label arrays for fast filtering.
        self._row_family = np.array(
            [
                self._node_family_by_id.get(str(node_id), "unknown")
                for node_id in self._metadata["node_id"].tolist()
            ],
            dtype=object,
        )
        self._row_allowed = np.array(
            [family in self._allowed_families for family in self._row_family],
            dtype=bool,
        )

    @classmethod
    def from_paths(
        cls,
        *,
        embedder: _EmbedderLike,
        vectors_path: Path | str,
        metadata_path: Path | str,
        node_family_by_id: Mapping[str, str],
        threshold: float = 0.55,
        top_k: int = 20,
        allowed_families: Iterable[str] = CONCEPTUAL_FAMILIES,
    ) -> "EmbeddingLinker":
        vectors = np.load(Path(vectors_path))
        metadata = pd.read_csv(Path(metadata_path))
        return cls(
            embedder=embedder,
            vectors=vectors,
            metadata=metadata,
            node_family_by_id=node_family_by_id,
            threshold=threshold,
            top_k=top_k,
            allowed_families=allowed_families,
        )

    def candidates(self, text: str) -> list[EmbeddingCandidate]:
        """Return up to top_k conceptual candidates above threshold."""

        if not text or not text.strip():
            return []
        if not self._row_allowed.any():
            return []

        query = self._embedder.embed_texts([text])
        query = _l2_normalize_rows(np.asarray(query, dtype=np.float32))
        if query.shape[0] != 1:
            return []
        similarities = self._vectors @ query[0]

        # Restrict to allowed families before ranking.
        masked = np.where(self._row_allowed, similarities, -np.inf)
        if not np.isfinite(masked).any():
            return []

        k = min(self._top_k, int(self._row_allowed.sum()))
        if k <= 0:
            return []
        top_idx = np.argpartition(-masked, k - 1)[:k]
        top_idx = top_idx[np.argsort(-masked[top_idx])]

        results: list[EmbeddingCandidate] = []
        for idx in top_idx:
            score = float(similarities[idx])
            if score < self._threshold:
                continue
            row = self._metadata.iloc[int(idx)]
            node_id = str(row["node_id"])
            label = str(row.get("label") or row.get("text") or node_id)
            family = self._row_family[idx]
            results.append(
                EmbeddingCandidate(
                    node_id=node_id,
                    label=label,
                    node_family=str(family),
                    cosine_similarity=score,
                )
            )
        return results


def build_node_family_by_id(catalog: pd.DataFrame) -> dict[str, str]:
    """Helper: collapse the alias catalog to one family per node_id."""

    if catalog.empty:
        return {}
    if "node_family" not in catalog.columns:
        return {}
    deduped = catalog.drop_duplicates(subset=["node_id"])
    return {
        str(row.node_id): str(row.node_family)
        for row in deduped.itertuples(index=False)
    }
