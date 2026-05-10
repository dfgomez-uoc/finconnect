"""Parity tests for the Neo4j read-side backend (Phase 2 acceptance).

For each retriever covered by the migration (`vector_baseline`,
`graphrag`, `graphrag_qa`) we run all queries from ``consultas.json``
through both the CSV-backed and the Neo4j-backed services and assert
the top-10 ``article_id`` rankings are identical.

The whole module is skipped when Neo4j is unreachable so the rest of
``pytest finconnect/tests`` stays green on machines without Docker.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pytest

from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    EVAL_QUERIES_JSON,
    GRAPH_EDGES_CSV,
    GRAPH_ENTITY_EMBEDDINGS_CSV,
    GRAPH_ENTITY_EMBEDDINGS_NPY,
    GRAPH_NODES_CSV,
    GRAPH_RELATION_EMBEDDINGS_CSV,
    GRAPH_RELATION_EMBEDDINGS_NPY,
    GRAPH_RELATION_POLICY_JSON,
    GRAPHRAG_QA_CONFIG_JSON,
    NORMALIZED_CORPUS_CSV,
)
from finconnect.retrieval.graphrag_qa_search import (
    DEFAULT_QA_CONFIG,
    GraphRAGQAConfig,
    search_graph_qa,
)
from finconnect.retrieval.graphrag_search import search_graph
from finconnect.retrieval.relation_policy import load_relation_policy
from finconnect.retrieval.service import (
    build_portfolio_aware_query_text,
    load_local_graph_qa_service,
    load_local_graph_service,
    load_local_vector_service,
)
from finconnect.retrieval.vector_search import (
    enrich_results_with_corpus,
    search_index,
)


TOP_K = 10
MAX_HOPS = 2


# ---------------------------------------------------------------------------
# Module-level skip when Neo4j is not reachable
# ---------------------------------------------------------------------------


def _try_build_driver():
    """Build a Neo4j driver and verify it answers; return None on failure."""
    try:
        from finconnect.storage.neo4j_client import build_driver
    except Exception:
        return None
    try:
        driver = build_driver()
        with driver.session(database="neo4j") as session:
            session.run("RETURN 1").consume()
        return driver
    except Exception:
        return None


_DRIVER = _try_build_driver()
if _DRIVER is None:
    pytest.skip(
        "Neo4j is not reachable on bolt://localhost:7687 — skipping parity tests.",
        allow_module_level=True,
    )


# ---------------------------------------------------------------------------
# Fixtures (session-scoped: load services once, reuse across all queries)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def queries() -> list[dict]:
    return json.loads(Path(EVAL_QUERIES_JSON).read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def relation_policy():
    return load_relation_policy(Path(GRAPH_RELATION_POLICY_JSON))


@pytest.fixture(scope="module")
def qa_config() -> GraphRAGQAConfig:
    payload = json.loads(Path(GRAPHRAG_QA_CONFIG_JSON).read_text(encoding="utf-8"))
    return GraphRAGQAConfig(
        n_edge=int(payload.get("n_edge", DEFAULT_QA_CONFIG.n_edge)),
        k_hop=int(payload.get("k_hop", DEFAULT_QA_CONFIG.k_hop)),
        alpha=float(payload.get("alpha", DEFAULT_QA_CONFIG.alpha)),
        beta=float(payload.get("beta", DEFAULT_QA_CONFIG.beta)),
        gamma=float(payload.get("gamma", DEFAULT_QA_CONFIG.gamma)),
        structural_decay=float(
            payload.get("structural_decay", DEFAULT_QA_CONFIG.structural_decay)
        ),
        aggregation=str(payload.get("aggregation", DEFAULT_QA_CONFIG.aggregation)),
        entity_score_normalization=str(
            payload.get(
                "entity_score_normalization",
                DEFAULT_QA_CONFIG.entity_score_normalization,
            )
        ),
    )


# ---- CSV-backed services --------------------------------------------------


@pytest.fixture(scope="module")
def csv_vector_service():
    return load_local_vector_service(
        vectors_path=Path(EMBEDDINGS_FASTEMBED_NPY),
        metadata_path=Path(EMBEDDINGS_FASTEMBED_METADATA_CSV),
        manifest_path=Path(EMBEDDINGS_FASTEMBED_MANIFEST_JSON),
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
    )


@pytest.fixture(scope="module")
def csv_graph_service():
    return load_local_graph_service(
        nodes_path=Path(GRAPH_NODES_CSV),
        edges_path=Path(GRAPH_EDGES_CSV),
        article_entities_path=Path(ARTICLE_ENTITIES_CSV),
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
    )


@pytest.fixture(scope="module")
def csv_qa_service(qa_config):
    return load_local_graph_qa_service(
        nodes_path=Path(GRAPH_NODES_CSV),
        edges_path=Path(GRAPH_EDGES_CSV),
        article_entities_path=Path(ARTICLE_ENTITIES_CSV),
        relation_vectors_path=Path(GRAPH_RELATION_EMBEDDINGS_NPY),
        relation_metadata_path=Path(GRAPH_RELATION_EMBEDDINGS_CSV),
        entity_vectors_path=Path(GRAPH_ENTITY_EMBEDDINGS_NPY),
        entity_metadata_path=Path(GRAPH_ENTITY_EMBEDDINGS_CSV),
        article_vectors_path=Path(EMBEDDINGS_FASTEMBED_NPY),
        article_metadata_path=Path(EMBEDDINGS_FASTEMBED_METADATA_CSV),
        article_manifest_path=Path(EMBEDDINGS_FASTEMBED_MANIFEST_JSON),
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
        config=qa_config,
    )


# ---- Neo4j-backed services -------------------------------------------------


@pytest.fixture(scope="module")
def neo4j_vector_service():
    from finconnect.storage.neo4j_backend import load_neo4j_vector_service

    return load_neo4j_vector_service(
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
        driver=_DRIVER,
    )


@pytest.fixture(scope="module")
def neo4j_graph_service():
    from finconnect.storage.neo4j_backend import load_neo4j_graph_service

    return load_neo4j_graph_service(
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
        driver=_DRIVER,
    )


@pytest.fixture(scope="module")
def neo4j_qa_service(qa_config):
    from finconnect.storage.neo4j_backend import load_neo4j_graph_qa_service

    return load_neo4j_graph_qa_service(
        corpus_path=Path(NORMALIZED_CORPUS_CSV),
        driver=_DRIVER,
        config=qa_config,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _top_ids(df, k: int = TOP_K) -> list[str]:
    if df is None or len(df) == 0:
        return []
    return [str(x) for x in df["article_id"].head(k).tolist()]


def _portfolio_query_text(query: dict, csv_graph_service) -> str:
    """Resolve seed labels through the CSV backend and assemble the
    portfolio-aware query text used for the vector baseline."""
    seeds = csv_graph_service.backend.resolve_seed_nodes(query["qids_empresas"])
    labels = seeds["label"].tolist() if not seeds.empty else []
    return build_portfolio_aware_query_text(
        query["query_text"], labels, portfolio_aliases=[]
    )


def _format_mismatch(
    retriever: str, query_id: str, csv_ids: list[str], neo_ids: list[str]
) -> str:
    return (
        f"\n[{retriever}] {query_id}\n"
        f"  CSV   top-{TOP_K}: {csv_ids}\n"
        f"  Neo4j top-{TOP_K}: {neo_ids}"
    )


# ---------------------------------------------------------------------------
# Parity tests (one per retriever, iterate the 60 queries inside)
# ---------------------------------------------------------------------------


def test_vector_baseline_parity(
    queries, csv_vector_service, neo4j_vector_service, csv_graph_service
):
    mismatches: list[str] = []
    for query in queries:
        vec_text = _portfolio_query_text(query, csv_graph_service)
        csv_df = csv_vector_service.search(vec_text, top_k=TOP_K)
        neo_df = neo4j_vector_service.search(vec_text, top_k=TOP_K)
        csv_ids = _top_ids(csv_df)
        neo_ids = _top_ids(neo_df)
        if csv_ids != neo_ids:
            mismatches.append(
                _format_mismatch(
                    "vector_baseline", query["consulta_id"], csv_ids, neo_ids
                )
            )
    assert not mismatches, (
        f"{len(mismatches)} / {len(queries)} queries mismatched:" + "".join(mismatches)
    )


def test_graphrag_parity(
    queries, csv_graph_service, neo4j_graph_service, relation_policy
):
    bidirectional = relation_policy.bidirectional_relation_ids()
    mismatches: list[str] = []
    for query in queries:
        kwargs = dict(
            portfolio_items=query["qids_empresas"],
            corpus=csv_graph_service.corpus,
            max_hops=MAX_HOPS,
            top_k=TOP_K,
            include_seed_nodes=True,
            bidirectional_property_ids=bidirectional,
            relation_policy=relation_policy,
            thematic_terms=query.get("query_terms"),
        )
        try:
            _, _, csv_df = search_graph(artifacts=csv_graph_service.backend, **kwargs)
        except ValueError:
            csv_df = None
        try:
            _, _, neo_df = search_graph(
                artifacts=neo4j_graph_service.backend,
                **{**kwargs, "corpus": neo4j_graph_service.corpus},
            )
        except ValueError:
            neo_df = None
        csv_ids = _top_ids(csv_df)
        neo_ids = _top_ids(neo_df)
        if csv_ids != neo_ids:
            mismatches.append(
                _format_mismatch("graphrag", query["consulta_id"], csv_ids, neo_ids)
            )
    assert not mismatches, (
        f"{len(mismatches)} / {len(queries)} queries mismatched:" + "".join(mismatches)
    )


def test_graphrag_qa_parity(
    queries, csv_qa_service, neo4j_qa_service, relation_policy
):
    bidirectional = relation_policy.bidirectional_relation_ids()
    mismatches: list[str] = []
    for query in queries:
        try:
            csv_response = csv_qa_service.search(
                portfolio_items=query["qids_empresas"],
                query_text=query["query_text"],
                relation_policy=relation_policy,
                bidirectional_property_ids=bidirectional,
                top_k=TOP_K,
            )
        except ValueError:
            csv_response = {"results": None}
        try:
            neo_response = neo4j_qa_service.search(
                portfolio_items=query["qids_empresas"],
                query_text=query["query_text"],
                relation_policy=relation_policy,
                bidirectional_property_ids=bidirectional,
                top_k=TOP_K,
            )
        except ValueError:
            neo_response = {"results": None}
        csv_ids = _top_ids(csv_response.get("results"))
        neo_ids = _top_ids(neo_response.get("results"))
        if csv_ids != neo_ids:
            mismatches.append(
                _format_mismatch(
                    "graphrag_qa", query["consulta_id"], csv_ids, neo_ids
                )
            )
    assert not mismatches, (
        f"{len(mismatches)} / {len(queries)} queries mismatched:" + "".join(mismatches)
    )
