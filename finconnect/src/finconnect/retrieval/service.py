"""Reusable retrieval services for CLIs and future local UI.

The current codebase already exposes solid retrieval primitives. This module
adds a thin service layer that centralizes artifact loading and composes the
vector baseline with GraphRAG behind stable Python APIs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd

from finconnect.embeddings.providers import EmbeddingProvider, build_provider
from finconnect.retrieval.cross_encoder_reranker import CrossEncoderReranker
from finconnect.retrieval.graphrag_search import (
    DEFAULT_RELATION_POLICY,
    GraphSearchBackend,
    normalize_thematic_terms,
    load_csv_graph_backend,
    search_graph as run_graph_search,
)
from finconnect.retrieval.graphrag_qa_search import (
    DEFAULT_QA_CONFIG,
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
    build_article_embedding_index,
    load_graph_embedding_index,
    search_graph_qa,
)
from finconnect.retrieval.relation_policy import RelationPolicy
from finconnect.retrieval.vector_search import (
    VectorIndex,
    enrich_results_with_corpus,
    load_vector_index,
    search_index as run_vector_search,
)


VECTOR_CORPUS_COLUMNS = ["article_id", "title", "summary", "url", "url_canonica"]
GRAPH_CORPUS_COLUMNS = [
    "article_id",
    "title",
    "summary",
    "url",
    "source_type",
    "source",
    "published_at",
    "language",
]
SERVICE_CORPUS_COLUMNS = list(dict.fromkeys(VECTOR_CORPUS_COLUMNS + GRAPH_CORPUS_COLUMNS))
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class VectorRetrievalService:
    """Small service wrapper for the vector baseline."""

    provider: EmbeddingProvider
    index: VectorIndex
    corpus_projection: pd.DataFrame

    def search(
        self,
        query_text: str,
        top_k: int = 5,
        portfolio_labels: list[str] | None = None,
        portfolio_aliases: list[str] | None = None,
    ) -> pd.DataFrame:
        effective_query_text = build_portfolio_aware_query_text(
            query_text,
            portfolio_labels or [],
            portfolio_aliases=portfolio_aliases or [],
        )
        results = run_vector_search(
            query_text=effective_query_text,
            index=self.index,
            provider=self.provider,
            top_k=top_k,
        )
        return enrich_results_with_corpus(results, self.corpus_projection)


@dataclass(frozen=True)
class GraphSearchResult:
    """Structured GraphRAG response suitable for scripts and UI."""

    seed_nodes: pd.DataFrame
    expanded_nodes: pd.DataFrame
    results: pd.DataFrame


@dataclass(frozen=True)
class GraphRetrievalService:
    """Thin service wrapper around the current GraphRAG backend."""

    backend: GraphSearchBackend
    corpus: pd.DataFrame

    def search(
        self,
        portfolio_items: list[str],
        max_hops: int = 1,
        top_k: int = 10,
        allowed_property_ids: set[str] | None = None,
        include_seed_nodes: bool = True,
        relation_weights: dict[str, float] | None = None,
        bidirectional_property_ids: set[str] | None = None,
        relation_policy: RelationPolicy | None = DEFAULT_RELATION_POLICY,
        query_text: str | None = None,
        thematic_terms: list[str] | None = None,
    ) -> GraphSearchResult:
        effective_thematic_terms = thematic_terms
        if effective_thematic_terms is None and query_text:
            effective_thematic_terms = normalize_thematic_terms(TOKEN_PATTERN.findall(query_text))
        seed_nodes, expanded_nodes, results = run_graph_search(
            portfolio_items=portfolio_items,
            artifacts=self.backend,
            corpus=self.corpus,
            max_hops=max_hops,
            top_k=top_k,
            allowed_property_ids=allowed_property_ids,
            include_seed_nodes=include_seed_nodes,
            relation_weights=relation_weights,
            bidirectional_property_ids=bidirectional_property_ids,
            relation_policy=relation_policy,
            thematic_terms=effective_thematic_terms,
        )
        return GraphSearchResult(
            seed_nodes=seed_nodes,
            expanded_nodes=expanded_nodes,
            results=results,
        )


@dataclass(frozen=True)
class RetrievalComparisonResult:
    """Combined response used by comparison flows."""

    query_text: str
    vector_query_text: str
    portfolio_items: list[str]
    vector_results: pd.DataFrame
    graph: GraphSearchResult


@dataclass(frozen=True)
class RetrievalComparisonService:
    """Compose vector and graph retrieval behind one local API."""

    vector_service: VectorRetrievalService
    graph_service: GraphRetrievalService

    def search(
        self,
        *,
        query_text: str,
        portfolio_items: list[str],
        vector_top_k: int = 5,
        graph_top_k: int = 10,
        max_hops: int = 1,
        allowed_property_ids: set[str] | None = None,
        include_seed_nodes: bool = True,
        relation_weights: dict[str, float] | None = None,
        bidirectional_property_ids: set[str] | None = None,
        relation_policy: RelationPolicy | None = DEFAULT_RELATION_POLICY,
        portfolio_aliases: list[str] | None = None,
        thematic_terms: list[str] | None = None,
    ) -> RetrievalComparisonResult:
        seed_nodes = self.graph_service.backend.resolve_seed_nodes(portfolio_items)
        if "label" in seed_nodes.columns:
            portfolio_labels = [str(value) for value in seed_nodes["label"].tolist()]
        else:
            portfolio_labels = []
        vector_query_text = build_portfolio_aware_query_text(
            query_text,
            portfolio_labels,
            portfolio_aliases=portfolio_aliases or [],
        )
        vector_results = self.vector_service.search(
            query_text=query_text,
            top_k=vector_top_k,
            portfolio_labels=portfolio_labels,
            portfolio_aliases=portfolio_aliases,
        )
        graph_result = self.graph_service.search(
            portfolio_items=portfolio_items,
            max_hops=max_hops,
            top_k=graph_top_k,
            allowed_property_ids=allowed_property_ids,
            include_seed_nodes=include_seed_nodes,
            relation_weights=relation_weights,
            bidirectional_property_ids=bidirectional_property_ids,
            relation_policy=relation_policy,
            query_text=query_text,
            thematic_terms=thematic_terms,
        )
        return RetrievalComparisonResult(
            query_text=query_text,
            vector_query_text=vector_query_text,
            portfolio_items=portfolio_items,
            vector_results=vector_results,
            graph=graph_result,
        )


def load_local_vector_service(
    *,
    vectors_path: Path,
    metadata_path: Path,
    manifest_path: Path,
    corpus_path: Path,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
) -> VectorRetrievalService:
    """Load vector artifacts from local FinConnect files."""

    provider = build_provider(provider_name, dimension=debug_dimension)
    index = load_vector_index(
        vectors_path=vectors_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
    )
    corpus = _load_search_corpus(corpus_path)
    return VectorRetrievalService(
        provider=provider,
        index=index,
        corpus_projection=_select_columns(corpus, VECTOR_CORPUS_COLUMNS),
    )


@dataclass(frozen=True)
class GraphQARetrievalService:
    """Thin service wrapper around the query-aware GraphRAG retriever."""

    artifacts: GraphRAGQAArtifacts
    provider: EmbeddingProvider
    corpus: pd.DataFrame
    config: GraphRAGQAConfig = DEFAULT_QA_CONFIG

    def search(
        self,
        *,
        portfolio_items: list[str],
        query_text: str,
        relation_policy: RelationPolicy = DEFAULT_RELATION_POLICY,
        bidirectional_property_ids: set[str] | None = None,
        top_k: int = 10,
        config: GraphRAGQAConfig | None = None,
    ) -> dict[str, object]:
        return search_graph_qa(
            portfolio_items=portfolio_items,
            query_text=query_text,
            artifacts=self.artifacts,
            provider=self.provider,
            corpus=self.corpus,
            relation_policy=relation_policy,
            bidirectional_property_ids=bidirectional_property_ids,
            config=config or self.config,
            top_k=top_k,
        )


def load_local_graph_qa_service(
    *,
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
    relation_vectors_path: Path,
    relation_metadata_path: Path,
    entity_vectors_path: Path,
    entity_metadata_path: Path,
    article_vectors_path: Path,
    article_metadata_path: Path,
    article_manifest_path: Path,
    corpus_path: Path,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
    config: GraphRAGQAConfig = DEFAULT_QA_CONFIG,
) -> GraphQARetrievalService:
    """Load all artifacts needed for graphrag_qa from local files."""

    backend = load_csv_graph_backend(
        nodes_path=nodes_path,
        edges_path=edges_path,
        article_entities_path=article_entities_path,
    )
    relation_index = load_graph_embedding_index(
        relation_vectors_path,
        relation_metadata_path,
        key_column="relation_id",
    )
    entity_index = load_graph_embedding_index(
        entity_vectors_path,
        entity_metadata_path,
        key_column="node_id",
    )
    article_vector_index = load_vector_index(
        vectors_path=article_vectors_path,
        metadata_path=article_metadata_path,
        manifest_path=article_manifest_path,
    )
    article_index = build_article_embedding_index(
        vectors=article_vector_index.vectors,
        metadata=article_vector_index.metadata,
    )
    artifacts = GraphRAGQAArtifacts(
        graph=backend,
        relation_index=relation_index,
        entity_index=entity_index,
        article_index=article_index,
    )
    provider = build_provider(provider_name, dimension=debug_dimension)
    corpus = _load_search_corpus(corpus_path)
    return GraphQARetrievalService(
        artifacts=artifacts,
        provider=provider,
        corpus=_select_columns(corpus, GRAPH_CORPUS_COLUMNS),
        config=config,
    )


def load_local_graph_service(
    *,
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
    corpus_path: Path,
) -> GraphRetrievalService:
    """Load the current CSV-backed GraphRAG service from local artifacts."""

    backend = load_csv_graph_backend(
        nodes_path=nodes_path,
        edges_path=edges_path,
        article_entities_path=article_entities_path,
    )
    corpus = _load_search_corpus(corpus_path)
    return GraphRetrievalService(
        backend=backend,
        corpus=_select_columns(corpus, GRAPH_CORPUS_COLUMNS),
    )


def load_local_comparison_service(
    *,
    vectors_path: Path,
    metadata_path: Path,
    manifest_path: Path,
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
    corpus_path: Path,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
) -> RetrievalComparisonService:
    """Load a side-by-side vector and graph retrieval service."""

    provider = build_provider(provider_name, dimension=debug_dimension)
    index = load_vector_index(
        vectors_path=vectors_path,
        metadata_path=metadata_path,
        manifest_path=manifest_path,
    )
    backend = load_csv_graph_backend(
        nodes_path=nodes_path,
        edges_path=edges_path,
        article_entities_path=article_entities_path,
    )
    corpus = _load_search_corpus(corpus_path)
    vector_service = VectorRetrievalService(
        provider=provider,
        index=index,
        corpus_projection=_select_columns(corpus, VECTOR_CORPUS_COLUMNS),
    )
    graph_service = GraphRetrievalService(
        backend=backend,
        corpus=_select_columns(corpus, GRAPH_CORPUS_COLUMNS),
    )
    return RetrievalComparisonService(
        vector_service=vector_service,
        graph_service=graph_service,
    )


def rerank_results(
    reranker: CrossEncoderReranker,
    query_text: str,
    results: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """Apply a cross-encoder reranker to a candidate DataFrame.

    Kept as a free function rather than a method on RetrievalComparisonService
    because callers (eg. the retrieval report) rerank several system pools
    independently and share a single loaded model instance.
    """

    if results.empty or top_k <= 0:
        return results.head(top_k).copy() if top_k > 0 else results.iloc[0:0].copy()
    return reranker.rerank(query_text=query_text, candidates=results, top_k=top_k)


def _load_search_corpus(corpus_path: Path) -> pd.DataFrame:
    return pd.read_csv(corpus_path, usecols=SERVICE_CORPUS_COLUMNS)


def _select_columns(dataframe: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    return dataframe[[column for column in columns if column in dataframe.columns]].copy()


def build_portfolio_aware_query_text(
    query_text: str,
    portfolio_labels: list[str],
    portfolio_aliases: list[str] | None = None,
) -> str:
    """Combine the intent query with portfolio labels and versioned aliases."""

    base_text = str(query_text).strip()
    portfolio_aliases = portfolio_aliases or []
    if not portfolio_labels and not portfolio_aliases:
        return base_text

    normalized_base = _normalize_query_fragment(base_text)
    parts = [base_text] if base_text else []
    seen = {normalized_base} if normalized_base else set()

    for label in list(portfolio_labels) + list(portfolio_aliases):
        normalized_label = _normalize_query_fragment(label)
        if not normalized_label:
            continue
        if normalized_label in seen:
            continue
        if _contains_normalized_phrase(normalized_base, normalized_label):
            seen.add(normalized_label)
            continue
        parts.append(str(label).strip())
        seen.add(normalized_label)

    return " ".join(part for part in parts if part).strip()


def _normalize_query_fragment(value: str) -> str:
    return " ".join(TOKEN_PATTERN.findall(str(value).lower()))


def _contains_normalized_phrase(text: str, phrase: str) -> bool:
    if not text or not phrase:
        return False
    return re.search(rf"(?<!\S){re.escape(phrase)}(?!\S)", text) is not None
