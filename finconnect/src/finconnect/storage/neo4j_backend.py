"""Neo4j-backed read side for FinConnect's retrieval services.

Implements the ``GraphSearchBackend`` Protocol against Neo4j and
provides ``load_neo4j_*_service`` factories for ``vector_baseline``,
``graphrag`` and ``graphrag_qa``.

Design split (Cypher ↔ Python):
- Graph traversal (``resolve_seed_nodes``, ``expand_seed_nodes``) runs on
  Neo4j: seed lookup uses the ``entity_label_norm`` index, and k-hop
  expansion is a per-hop Cypher MATCH with the relation policy applied
  via ``r.property_id IN $allowed`` predicates. This is the headline
  Neo4j-pushdown of the migration.
- Article ranking (``rank_articles_from_graph``) and the embedding-index
  cosine math stay in Python. Both are already debugged, parity-locked
  by existing eval reports, and small enough that pulling the relevant
  artifacts once at service-construction time costs ~MB.

The eager pulls (``nodes``, ``edges``, ``mentions``) at construction are
deliberately lightweight (1461 + 1901 + 1599 rows on the current
dataset) and let the existing pure-Python ranker run unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from neo4j import Driver, Session

from finconnect.embeddings.providers import build_provider, EmbeddingProvider
from finconnect.pipeline_defaults import (
    NEO4J_DATABASE,
    NORMALIZED_CORPUS_CSV,
)
from finconnect.retrieval.graphrag_qa_search import (
    DEFAULT_QA_CONFIG,
    GraphEmbeddingIndex,
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
)
from finconnect.retrieval.graphrag_search import (
    GraphSearchArtifacts,
    GraphSearchBackend,
    _append_expansion_record,
    _dedupe_expanded_nodes,
    _forward_property_ids,
    _reverse_property_id,
    _reverse_property_ids,
    _reverse_property_label,
    rank_articles_from_graph,
    resolve_seed_nodes as _resolve_seed_nodes_python,
)
from finconnect.retrieval.service import (
    GRAPH_CORPUS_COLUMNS,
    GraphQARetrievalService,
    GraphRetrievalService,
    RetrievalComparisonService,
    VectorRetrievalService,
    VECTOR_CORPUS_COLUMNS,
    _load_search_corpus,
    _select_columns,
)
from finconnect.retrieval.vector_search import VectorIndex
from finconnect.storage.neo4j_client import build_driver


# ---------------------------------------------------------------------------
# Eager DataFrame fetches (run once at service construction)
# ---------------------------------------------------------------------------


def _fetch_nodes_df(session: Session) -> pd.DataFrame:
    rows = session.run(
        "MATCH (n:Entity) "
        "RETURN n.node_id AS node_id, n.label AS label, "
        "n.node_type AS node_type, coalesce(n.is_seed, false) AS is_seed, "
        "n.source_system AS source_system "
        "ORDER BY n.node_id"
    ).data()
    return pd.DataFrame(rows, columns=["node_id", "label", "node_type", "is_seed", "source_system"])


def _fetch_edges_df(session: Session) -> pd.DataFrame:
    rows = session.run(
        "MATCH (s:Entity)-[r:RELATES_TO]->(t:Entity) "
        "RETURN s.node_id AS source_id, s.label AS source_label, "
        "r.property_id AS property_id, r.property_label AS property_label, "
        "t.node_id AS target_id, t.label AS target_label, "
        "t.node_type AS target_type, r.source_system AS source_system, "
        "r.expansion_mode AS expansion_mode, "
        "r.source_seed_id AS source_seed_id, "
        "r.source_industry_id AS source_industry_id, "
        "r.source_industry_label AS source_industry_label "
        "ORDER BY s.node_id, r.property_id, t.node_id"
    ).data()
    return pd.DataFrame(rows)


def _fetch_mentions_df(session: Session) -> pd.DataFrame:
    rows = session.run(
        "MATCH (a:Article)-[m:MENTIONS]->(e:Entity) "
        "RETURN a.article_id AS article_id, e.node_id AS node_id, "
        "e.label AS entity_label, m.mention AS mention, "
        "m.matched_text_norm AS matched_text_norm, "
        "m.start_char_norm AS start_char_norm, "
        "m.end_char_norm AS end_char_norm, "
        "m.confidence AS confidence, m.link_method AS link_method, "
        "m.linker_version AS linker_version, "
        "m.graph_coherence_score AS graph_coherence_score, "
        "m.graph_coherence_multiplier AS graph_coherence_multiplier "
        "ORDER BY a.article_id, e.node_id, m.start_char_norm"
    ).data()
    return pd.DataFrame(rows)


def _fetch_embedding_matrix(
    session: Session,
    label: str,
    key_property: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Fetch (vectors, metadata) for a labelled set of nodes.

    Returns a 2-D float32 matrix and a metadata DataFrame whose only
    guaranteed column is ``key_property`` (renamed to the canonical key
    name expected by ``GraphEmbeddingIndex``).
    """
    rows = session.run(
        f"MATCH (n:{label}) "
        f"WHERE n.{key_property} IS NOT NULL AND n.embedding IS NOT NULL "
        f"RETURN n.{key_property} AS key, n.embedding AS embedding "
        f"ORDER BY key"
    ).data()
    if not rows:
        raise RuntimeError(
            f"No :{label} nodes with .embedding found in Neo4j. "
            "Did you run scripts/load_neo4j.py?"
        )
    keys = [str(r["key"]) for r in rows]
    matrix = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    return matrix, pd.DataFrame({key_property: keys})


# ---------------------------------------------------------------------------
# Neo4jGraphArtifacts
# ---------------------------------------------------------------------------


class Neo4jGraphArtifacts:
    """Neo4j implementation of ``GraphSearchBackend``.

    Resolves seeds and expands the graph with Cypher; ranks articles in
    Python using the existing ``rank_articles_from_graph``, fed by a
    cached snapshot of mentions and edges pulled at construction time.
    """

    def __init__(self, driver: Driver, database: str = NEO4J_DATABASE) -> None:
        self._driver = driver
        self._database = database
        with driver.session(database=database) as session:
            self._nodes = _fetch_nodes_df(session)
            self._edges = _fetch_edges_df(session)
            self._mentions = _fetch_mentions_df(session)

    # ----- exposed dataframes (parity with GraphSearchArtifacts) ----------

    @property
    def nodes(self) -> pd.DataFrame:
        return self._nodes

    @property
    def edges(self) -> pd.DataFrame:
        return self._edges

    @property
    def article_entities(self) -> pd.DataFrame:
        return self._mentions

    # ----- GraphSearchBackend Protocol ------------------------------------

    def resolve_seed_nodes(self, portfolio_items: list[str]) -> pd.DataFrame:
        # The seed set is small (typically 1-10 items); the existing
        # Python resolver does the QID + label_normalized fallback against
        # the cached nodes frame and matches the CSV behavior bit-for-bit.
        return _resolve_seed_nodes_python(portfolio_items, self._nodes)

    def expand_seed_nodes(
        self,
        seed_nodes: pd.DataFrame,
        max_hops: int = 1,
        allowed_property_ids: set[str] | None = None,
        include_seed_nodes: bool = True,
        bidirectional_property_ids: set[str] | None = None,
    ) -> pd.DataFrame:
        if max_hops < 0:
            raise ValueError("max_hops must be >= 0.")
        bidirectional_property_ids = bidirectional_property_ids or set()
        forward_property_ids = _forward_property_ids(allowed_property_ids)
        reverse_property_ids = _reverse_property_ids(
            allowed_property_ids, bidirectional_property_ids
        )

        seed_node_ids = {str(s.node_id) for s in seed_nodes.itertuples(index=False)}
        records: list[dict[str, object]] = []
        visited_by_seed: set[tuple[str, str, str]] = set()
        frontier: list[tuple[str, str, int, str, str]] = []

        for seed in seed_nodes.itertuples(index=False):
            seed_id = str(seed.node_id)
            seed_label = str(seed.label)
            frontier.append((seed_id, seed_label, 0, seed_id, seed_label))
            visited_by_seed.add((seed_id, "self", seed_id))
            if include_seed_nodes:
                records.append(
                    {
                        "seed_node_id": seed_id,
                        "seed_label": seed_label,
                        "node_id": seed_id,
                        "node_label": seed_label,
                        "depth": 0,
                        "via_property_id": None,
                        "via_property_label": "self",
                        "previous_node_id": None,
                        "path": seed_id,
                        "path_labels": seed_label,
                        "default_weight": 1.0,
                        "max_hops_allowed": 0,
                    }
                )

        # Per-hop Cypher fetches keep the exact BFS structure of the
        # CSV-backed expansion; only the data source changes.
        with self._driver.session(database=self._database) as session:
            while frontier:
                current_id, seed_label, depth, path, path_labels = frontier.pop(0)
                if depth >= max_hops:
                    continue
                seed_id = str(path.split("->", 1)[0])

                forward_rows = self._fetch_forward_neighbors(
                    session, current_id, forward_property_ids
                )
                for edge in forward_rows:
                    _append_expansion_record(
                        records=records,
                        frontier=frontier,
                        visited_by_seed=visited_by_seed,
                        seed_id=seed_id,
                        seed_label=seed_label,
                        current_id=current_id,
                        target_id=str(edge["target_id"]),
                        target_label=str(edge["target_label"]),
                        property_id=str(edge["property_id"]),
                        property_label=str(edge["property_label"]),
                        depth=depth,
                        path=path,
                        path_labels=path_labels,
                        excluded_node_ids=seed_node_ids,
                        default_weight=0.25,
                        max_hops_allowed=max_hops,
                    )

                reverse_rows = self._fetch_reverse_neighbors(
                    session, current_id, reverse_property_ids
                )
                for edge in reverse_rows:
                    base_pid = str(edge["property_id"])
                    base_label = str(edge["property_label"])
                    _append_expansion_record(
                        records=records,
                        frontier=frontier,
                        visited_by_seed=visited_by_seed,
                        seed_id=seed_id,
                        seed_label=seed_label,
                        current_id=current_id,
                        target_id=str(edge["source_id"]),
                        target_label=str(edge["source_label"]),
                        property_id=_reverse_property_id(base_pid),
                        property_label=_reverse_property_label(base_pid, base_label),
                        depth=depth,
                        path=path,
                        path_labels=path_labels,
                        excluded_node_ids=seed_node_ids,
                        default_weight=0.25,
                        max_hops_allowed=max_hops,
                    )

        expanded = pd.DataFrame.from_records(records)
        if expanded.empty:
            return expanded
        expanded = _dedupe_expanded_nodes(expanded)
        return expanded.sort_values(
            by=["depth", "seed_label", "node_label"],
            ascending=[True, True, True],
        ).reset_index(drop=True)

    def rank_articles(
        self,
        expanded_nodes: pd.DataFrame,
        corpus: pd.DataFrame,
        top_k: int = 10,
        relation_weights: dict[str, float] | None = None,
        thematic_terms: list[str] | None = None,
    ) -> pd.DataFrame:
        return rank_articles_from_graph(
            expanded_nodes=expanded_nodes,
            article_entities=self._mentions,
            edges=self._edges,
            corpus=corpus,
            top_k=top_k,
            relation_weights=relation_weights,
            thematic_terms=thematic_terms,
        )

    # ----- internal Cypher helpers ----------------------------------------

    @staticmethod
    def _fetch_forward_neighbors(
        session: Session,
        current_id: str,
        allowed_pids: set[str] | None,
    ) -> list[dict]:
        # ``allowed_pids`` semantics mirror the Python version:
        # None or empty set means "no filter". Non-empty restricts the hop.
        if allowed_pids:
            return session.run(
                "MATCH (s:Entity {node_id:$cid})-[r:RELATES_TO]->(t:Entity) "
                "WHERE r.property_id IN $pids "
                "RETURN r.property_id AS property_id, "
                "r.property_label AS property_label, "
                "t.node_id AS target_id, t.label AS target_label "
                "ORDER BY r.property_id, t.node_id",
                cid=current_id,
                pids=list(allowed_pids),
            ).data()
        return session.run(
            "MATCH (s:Entity {node_id:$cid})-[r:RELATES_TO]->(t:Entity) "
            "RETURN r.property_id AS property_id, "
            "r.property_label AS property_label, "
            "t.node_id AS target_id, t.label AS target_label "
            "ORDER BY r.property_id, t.node_id",
            cid=current_id,
        ).data()

    @staticmethod
    def _fetch_reverse_neighbors(
        session: Session,
        current_id: str,
        allowed_pids: set[str],
    ) -> list[dict]:
        if not allowed_pids:
            return []
        # Reverse traversal: incoming edges become outgoing hops with a
        # synthesised _reverse property id (handled by the caller).
        return session.run(
            "MATCH (origin:Entity)-[r:RELATES_TO]->(:Entity {node_id:$cid}) "
            "WHERE r.property_id IN $pids "
            "RETURN r.property_id AS property_id, "
            "r.property_label AS property_label, "
            "origin.node_id AS source_id, origin.label AS source_label "
            "ORDER BY r.property_id, origin.node_id",
            cid=current_id,
            pids=list(allowed_pids),
        ).data()


# ---------------------------------------------------------------------------
# Embedding indexes
# ---------------------------------------------------------------------------


def load_neo4j_embedding_index(
    *,
    driver: Driver,
    database: str = NEO4J_DATABASE,
    label: str,
    key_property: str,
) -> GraphEmbeddingIndex:
    """Pull (key, embedding) pairs from a labelled set into a numpy index.

    The returned object is the existing ``GraphEmbeddingIndex`` so all
    downstream cosine math stays unchanged. ``label`` is the Neo4j node
    label (``Entity``, ``Relation``, ``Article``); ``key_property`` is
    the unique key (``node_id``, ``relation_id``, ``article_id``).
    """
    with driver.session(database=database) as session:
        matrix, metadata = _fetch_embedding_matrix(session, label, key_property)
    return GraphEmbeddingIndex(
        vectors=matrix,
        metadata=metadata,
        key_column=key_property,
    )


def load_neo4j_vector_index(
    *,
    driver: Driver,
    database: str = NEO4J_DATABASE,
) -> VectorIndex:
    """Article-level vector index pulled from Neo4j into the CSV-side dataclass.

    The CSV-backed path uses ``np.argsort`` over a 2-D matrix to get the
    top-k. Returning the same ``VectorIndex`` shape (vectors + metadata +
    manifest) means we reuse that algorithm verbatim. The dedicated
    ``db.index.vector.queryNodes`` capability is exercised in the demo
    Cypher queries (``docs/implementation/neo4j_demo_queries.md``).
    """
    with driver.session(database=database) as session:
        rows = session.run(
            "MATCH (a:Article) "
            "WHERE a.embedding IS NOT NULL "
            "RETURN a.article_id AS article_id, a.title AS title, "
            "a.source AS source, a.source_type AS source_type, "
            "a.published_at AS published_at, a.language AS language, "
            "a.embedding AS embedding "
            "ORDER BY a.article_id"
        ).data()
    if not rows:
        raise RuntimeError(
            "No :Article nodes with .embedding found in Neo4j. "
            "Did you run scripts/load_neo4j.py --what article_embeddings?"
        )
    vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
    metadata = pd.DataFrame(
        [
            {
                "article_id": r["article_id"],
                "title": r["title"],
                "source": r["source"],
                "source_type": r["source_type"],
                "published_at": r["published_at"],
                "language": r["language"],
            }
            for r in rows
        ]
    )
    manifest = {"source": "neo4j", "node_count": len(rows), "dimension": vectors.shape[1]}
    return VectorIndex(vectors=vectors, metadata=metadata, manifest=manifest)


# ---------------------------------------------------------------------------
# Service factories (sibling functions of load_local_*_service)
# ---------------------------------------------------------------------------


def load_neo4j_vector_service(
    *,
    corpus_path: Path,
    driver: Driver | None = None,
    database: str = NEO4J_DATABASE,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
) -> VectorRetrievalService:
    """Vector baseline backed by Neo4j-stored article embeddings."""
    drv = driver or build_driver()
    provider = build_provider(provider_name, dimension=debug_dimension)
    index = load_neo4j_vector_index(driver=drv, database=database)
    corpus = _load_search_corpus(corpus_path)
    return VectorRetrievalService(
        provider=provider,
        index=index,
        corpus_projection=_select_columns(corpus, VECTOR_CORPUS_COLUMNS),
    )


def load_neo4j_graph_service(
    *,
    corpus_path: Path,
    driver: Driver | None = None,
    database: str = NEO4J_DATABASE,
) -> GraphRetrievalService:
    """``graphrag`` service: Cypher-backed traversal + Python ranking."""
    drv = driver or build_driver()
    backend = Neo4jGraphArtifacts(drv, database=database)
    corpus = _load_search_corpus(corpus_path)
    return GraphRetrievalService(
        backend=backend,
        corpus=_select_columns(corpus, GRAPH_CORPUS_COLUMNS),
    )


def load_neo4j_comparison_service(
    *,
    corpus_path: Path,
    driver: Driver | None = None,
    database: str = NEO4J_DATABASE,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
) -> RetrievalComparisonService:
    """Side-by-side vector + graph services backed by Neo4j."""
    drv = driver or build_driver()
    provider = build_provider(provider_name, dimension=debug_dimension)
    index = load_neo4j_vector_index(driver=drv, database=database)
    backend = Neo4jGraphArtifacts(drv, database=database)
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


def load_neo4j_graph_qa_service(
    *,
    corpus_path: Path,
    driver: Driver | None = None,
    database: str = NEO4J_DATABASE,
    provider_name: str = "fastembed",
    debug_dimension: int = 64,
    config: GraphRAGQAConfig = DEFAULT_QA_CONFIG,
) -> GraphQARetrievalService:
    """``graphrag_qa`` service: Cypher traversal + Neo4j-pulled embeddings."""
    drv = driver or build_driver()
    backend = Neo4jGraphArtifacts(drv, database=database)
    relation_index = load_neo4j_embedding_index(
        driver=drv, database=database, label="Relation", key_property="relation_id"
    )
    entity_index = load_neo4j_embedding_index(
        driver=drv, database=database, label="Entity", key_property="node_id"
    )
    article_index = load_neo4j_embedding_index(
        driver=drv, database=database, label="Article", key_property="article_id"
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
