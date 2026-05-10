"""Local vector retrieval baseline for FinConnect."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

from finconnect.embeddings.providers import EmbeddingProvider


@dataclass(frozen=True)
class VectorIndex:
    """In-memory view of the embedding matrix and its aligned metadata."""

    vectors: np.ndarray
    metadata: pd.DataFrame
    manifest: dict[str, object]


def load_corpus_projection(
    corpus_path: Path,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Load a compact article projection to enrich retrieval results.

    The vector index metadata is intentionally lightweight. For human review we
    often also want corpus fields such as title, summary, and url. This helper
    loads only the requested columns so search results can be joined back to the
    normalized corpus through `article_id`.
    """

    selected_columns = columns or ["article_id", "title", "summary", "url", "url_canonica"]
    projection = pd.read_csv(corpus_path, usecols=selected_columns)
    if "article_id" not in projection.columns:
        raise ValueError("Corpus projection must include 'article_id'.")
    return projection


def load_vector_index(
    vectors_path: Path,
    metadata_path: Path,
    manifest_path: Path,
) -> VectorIndex:
    """Load vector, metadata, and manifest artifacts from disk."""

    vectors = np.load(vectors_path)
    metadata = pd.read_csv(metadata_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if len(metadata) != len(vectors):
        raise ValueError("Embedding metadata and vector matrix are misaligned.")

    return VectorIndex(vectors=vectors, metadata=metadata, manifest=manifest)


def cosine_similarity_search(
    query_vector: np.ndarray,
    matrix: np.ndarray,
    top_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return top-k cosine matches for a normalized query vector."""

    scores = matrix @ query_vector
    # Stable mergesort keeps ties in original row order so two runs on the
    # same vector matrix produce identical rankings.
    top_indices = np.argsort(-scores, kind="mergesort")[:top_k]
    return top_indices, scores[top_indices]


def search_index(
    query_text: str,
    index: VectorIndex,
    provider: EmbeddingProvider,
    top_k: int = 5,
) -> pd.DataFrame:
    """Embed a query and return the top-k matching articles."""

    query_matrix = provider.embed_texts([query_text])
    if query_matrix.shape[0] != 1:
        raise ValueError("Provider returned an unexpected query embedding shape.")

    query_vector = query_matrix[0]
    top_indices, top_scores = cosine_similarity_search(query_vector, index.vectors, top_k=top_k)

    results = index.metadata.iloc[top_indices].copy().reset_index(drop=True)
    results.insert(0, "rank", range(1, len(results) + 1))
    results.insert(1, "score", top_scores)
    return results


def search_index_chunked(
    query_text: str,
    index: VectorIndex,
    provider: EmbeddingProvider,
    top_k: int = 5,
) -> pd.DataFrame:
    """Embed the query, score every chunk, and aggregate to article level.

    The index is assumed to hold one vector per chunk with `article_id` and
    `chunk_id` columns in its metadata. The returned frame has one row per
    article, the best-matching chunk's score, and its text preserved under
    `text_for_embedding` so enrichment and downstream reranking keep working.
    """

    if "article_id" not in index.metadata.columns:
        raise ValueError("Chunked vector index requires an 'article_id' column.")

    query_matrix = provider.embed_texts([query_text])
    if query_matrix.shape[0] != 1:
        raise ValueError("Provider returned an unexpected query embedding shape.")

    query_vector = query_matrix[0]
    scores = index.vectors @ query_vector

    chunk_frame = index.metadata.copy()
    chunk_frame["score"] = scores

    best_chunk_index = chunk_frame.groupby("article_id")["score"].idxmax()
    aggregated = chunk_frame.loc[best_chunk_index].copy()
    aggregated = aggregated.sort_values(
        by=["score", "article_id"],
        ascending=[False, True],
        kind="mergesort",
    ).head(top_k)
    aggregated = aggregated.reset_index(drop=True)
    aggregated.insert(0, "rank", range(1, len(aggregated) + 1))

    score_column = aggregated.pop("score")
    aggregated.insert(1, "score", score_column)
    return aggregated


def enrich_results_with_corpus(
    results: pd.DataFrame,
    corpus_projection: pd.DataFrame,
) -> pd.DataFrame:
    """Attach human-friendly corpus fields to vector search results.

    Some storage backends (notably Neo4j) carry projection-equivalent fields
    (title, summary, …) on the search-result frame already, which collides
    with the corpus projection during the merge and yields ``title_x`` /
    ``title_y`` instead of a single ``title`` column. We drop the colliding
    non-key columns from the search side before merging so the corpus
    projection is the authoritative source of human-readable fields.
    """

    overlap = [
        column
        for column in corpus_projection.columns
        if column != "article_id" and column in results.columns
    ]
    search_side = results.drop(columns=overlap) if overlap else results
    enriched = search_side.merge(
        corpus_projection, on="article_id", how="left", validate="many_to_one"
    )

    preferred_order = [
        "rank",
        "score",
        "article_id",
        "title",
        "summary",
        "url",
        "url_canonica",
        "source_type",
        "source",
        "published_at",
        "language",
        "row_id",
        "text_for_embedding",
        "embedding_provider",
        "embedding_dimension",
    ]
    ordered_columns = [column for column in preferred_order if column in enriched.columns]
    trailing_columns = [column for column in enriched.columns if column not in ordered_columns]
    return enriched[ordered_columns + trailing_columns]
