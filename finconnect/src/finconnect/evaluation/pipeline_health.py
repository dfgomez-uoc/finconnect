"""Health checks for FinConnect pipeline artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


REQUIRED_CORPUS_COLUMNS = {
    "article_id",
    "source_type",
    "title",
    "url",
    "published_at",
    "language",
    "text_for_embedding",
}
REQUIRED_NODE_COLUMNS = {"node_id", "label", "node_type", "is_seed"}
REQUIRED_EDGE_COLUMNS = {"source_id", "property_id", "property_label", "target_id"}
REQUIRED_LINK_COLUMNS = {"article_id", "node_id", "entity_label", "confidence"}
REQUIRED_METADATA_COLUMNS = {"article_id", "embedding_provider", "embedding_dimension"}


@dataclass(frozen=True)
class PipelineHealthResult:
    """Structured outcome of a FinConnect artifact validation run."""

    status: str
    errors: list[str]
    warnings: list[str]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "errors": self.errors,
            "warnings": self.warnings,
            "summary": self.summary,
        }


def run_pipeline_health_check(
    *,
    corpus_path: Path,
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
    vectors_path: Path,
    metadata_path: Path,
    manifest_path: Path,
    queries_path: Path,
    check_provider_import: bool = True,
) -> PipelineHealthResult:
    """Validate that the current pipeline artifacts are internally consistent."""

    errors: list[str] = []
    warnings: list[str] = []
    paths = {
        "corpus": corpus_path,
        "nodes": nodes_path,
        "edges": edges_path,
        "article_entities": article_entities_path,
        "vectors": vectors_path,
        "metadata": metadata_path,
        "manifest": manifest_path,
        "queries": queries_path,
    }
    _validate_paths(paths, errors)
    if errors:
        return PipelineHealthResult(
            status="failed",
            errors=errors,
            warnings=warnings,
            summary={"paths": {key: str(value) for key, value in paths.items()}},
        )

    corpus = pd.read_csv(corpus_path)
    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)
    article_entities = pd.read_csv(article_entities_path)
    metadata = pd.read_csv(metadata_path)
    vectors = np.load(vectors_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    queries = json.loads(queries_path.read_text(encoding="utf-8"))

    _require_columns(corpus, REQUIRED_CORPUS_COLUMNS, "corpus", errors)
    _require_columns(nodes, REQUIRED_NODE_COLUMNS, "nodes", errors)
    _require_columns(edges, REQUIRED_EDGE_COLUMNS, "edges", errors)
    _require_columns(article_entities, REQUIRED_LINK_COLUMNS, "article_entities", errors)
    _require_columns(metadata, REQUIRED_METADATA_COLUMNS, "metadata", errors)
    if errors:
        return _result(errors, warnings, paths)

    _validate_corpus(corpus, errors)
    _validate_graph(nodes, edges, errors)
    _validate_article_entities(article_entities, corpus, nodes, errors, warnings)
    _validate_embeddings(vectors, metadata, corpus, manifest, errors, warnings)
    _validate_queries(queries, nodes, errors)
    if check_provider_import:
        _validate_provider_import(manifest, metadata, errors)

    summary = {
        "corpus_rows": int(len(corpus)),
        "unique_articles": int(corpus["article_id"].nunique()),
        "graph_nodes": int(len(nodes)),
        "graph_edges": int(len(edges)),
        "article_entity_links": int(len(article_entities)),
        "linked_articles": int(article_entities["article_id"].nunique()),
        "linked_nodes": int(article_entities["node_id"].nunique()),
        "embedding_rows": int(len(metadata)),
        "embedding_dimensions": _embedding_dimensions(metadata, vectors),
        "queries": int(len(queries)),
        "provider": _provider_name(manifest, metadata),
        "paths": {key: str(value) for key, value in paths.items()},
    }
    return PipelineHealthResult(
        status="ok" if not errors else "failed",
        errors=errors,
        warnings=warnings,
        summary=summary,
    )


def _validate_paths(paths: dict[str, Path], errors: list[str]) -> None:
    for name, path in paths.items():
        if not path.exists():
            errors.append(f"{name} path does not exist: {path}")


def _require_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
    table_name: str,
    errors: list[str],
) -> None:
    missing = sorted(required_columns - set(dataframe.columns))
    if missing:
        errors.append(f"{table_name} is missing required columns: {missing}")


def _validate_corpus(corpus: pd.DataFrame, errors: list[str]) -> None:
    duplicate_count = len(corpus) - corpus["article_id"].nunique()
    if duplicate_count:
        errors.append(f"corpus has duplicate article_id rows: {duplicate_count}")
    empty_embedding_text = corpus["text_for_embedding"].fillna("").str.strip().eq("").sum()
    if empty_embedding_text:
        errors.append(f"corpus has rows with empty text_for_embedding: {int(empty_embedding_text)}")


def _validate_graph(nodes: pd.DataFrame, edges: pd.DataFrame, errors: list[str]) -> None:
    node_ids = set(nodes["node_id"].astype(str))
    missing_sources = sorted(set(edges["source_id"].astype(str)) - node_ids)
    missing_targets = sorted(set(edges["target_id"].astype(str)) - node_ids)
    if missing_sources:
        errors.append(f"edges reference missing source nodes: {missing_sources[:10]}")
    if missing_targets:
        errors.append(f"edges reference missing target nodes: {missing_targets[:10]}")


def _validate_article_entities(
    article_entities: pd.DataFrame,
    corpus: pd.DataFrame,
    nodes: pd.DataFrame,
    errors: list[str],
    warnings: list[str],
) -> None:
    article_ids = set(corpus["article_id"].astype(str))
    node_ids = set(nodes["node_id"].astype(str))
    missing_articles = sorted(set(article_entities["article_id"].astype(str)) - article_ids)
    missing_nodes = sorted(set(article_entities["node_id"].astype(str)) - node_ids)
    if missing_articles:
        errors.append(f"article_entities reference missing articles: {missing_articles[:10]}")
    if missing_nodes:
        errors.append(f"article_entities reference missing nodes: {missing_nodes[:10]}")
    if article_entities.empty:
        warnings.append("article_entities is empty; GraphRAG will not retrieve linked articles.")


def _validate_embeddings(
    vectors: np.ndarray,
    metadata: pd.DataFrame,
    corpus: pd.DataFrame,
    manifest: dict[str, Any],
    errors: list[str],
    warnings: list[str],
) -> None:
    if vectors.ndim != 2:
        errors.append(f"vectors must be a 2D matrix, got shape {vectors.shape}")
        return
    if len(metadata) != len(vectors):
        errors.append(
            f"embedding metadata and vector matrix are misaligned: "
            f"{len(metadata)} metadata rows vs {len(vectors)} vectors"
        )
    metadata_ids = set(metadata["article_id"].astype(str))
    corpus_ids = set(corpus["article_id"].astype(str))
    missing_from_corpus = sorted(metadata_ids - corpus_ids)
    if missing_from_corpus:
        errors.append(f"embedding metadata references missing articles: {missing_from_corpus[:10]}")
    missing_embeddings = sorted(corpus_ids - metadata_ids)
    if missing_embeddings:
        warnings.append(f"corpus articles without embeddings: {len(missing_embeddings)}")

    manifest_rows = manifest.get("rows_embedded") or manifest.get("rows")
    if manifest_rows is not None and int(manifest_rows) != len(metadata):
        errors.append(
            f"manifest row count does not match metadata: {manifest_rows} vs {len(metadata)}"
        )
    metadata_dimensions = metadata["embedding_dimension"].dropna().astype(int).unique().tolist()
    if len(metadata_dimensions) == 1 and int(metadata_dimensions[0]) != int(vectors.shape[1]):
        errors.append(
            f"metadata embedding dimension does not match vector matrix: "
            f"{metadata_dimensions[0]} vs {vectors.shape[1]}"
        )


def _validate_queries(queries: list[dict[str, Any]], nodes: pd.DataFrame, errors: list[str]) -> None:
    from finconnect.retrieval.graphrag_search import normalize_lookup_text

    node_ids = set(nodes["node_id"].astype(str))
    label_norms = {normalize_lookup_text(label) for label in nodes["label"].astype(str)}
    unresolved: dict[str, list[str]] = {}
    for query in queries:
        query_id = str(query.get("consulta_id", "(missing consulta_id)"))
        qids = [str(qid) for qid in query.get("qids_empresas", [])]
        missing = [
            qid for qid in qids
            if qid not in node_ids and normalize_lookup_text(qid) not in label_norms
        ]
        if missing:
            unresolved[query_id] = missing
    if unresolved:
        errors.append(f"queries contain unresolved QIDs: {unresolved}")


def _validate_provider_import(
    manifest: dict[str, Any],
    metadata: pd.DataFrame,
    errors: list[str],
) -> None:
    provider = _provider_name(manifest, metadata)
    supported = {"debug-hash", "fastembed"}
    if provider not in supported:
        errors.append(f"unsupported embedding provider in artifacts: {provider}")
        return
    if provider == "fastembed" and importlib.util.find_spec("fastembed") is None:
        errors.append("fastembed provider is required by artifacts but is not importable.")


def _embedding_dimensions(metadata: pd.DataFrame, vectors: np.ndarray) -> dict[str, int]:
    metadata_dimensions = metadata["embedding_dimension"].dropna().astype(int).unique().tolist()
    return {
        "vector_matrix": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "metadata_unique": int(metadata_dimensions[0]) if len(metadata_dimensions) == 1 else 0,
    }


def _provider_name(manifest: dict[str, Any], metadata: pd.DataFrame) -> str:
    provider = manifest.get("provider_name") or manifest.get("provider")
    if provider:
        return str(provider)
    if "embedding_provider" in metadata and not metadata.empty:
        return str(metadata["embedding_provider"].iloc[0])
    return "unknown"


def _result(
    errors: list[str],
    warnings: list[str],
    paths: dict[str, Path],
) -> PipelineHealthResult:
    return PipelineHealthResult(
        status="failed",
        errors=errors,
        warnings=warnings,
        summary={"paths": {key: str(value) for key, value in paths.items()}},
    )
