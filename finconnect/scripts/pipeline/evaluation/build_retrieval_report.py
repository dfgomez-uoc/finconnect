#!/usr/bin/env python3
"""Build a comparative retrieval report for FinConnect.

The report runs the same evaluation queries through:

- vector baseline
- GraphRAG CSV
- GraphRAG CSV indirect-only

If relevance judgments are provided, it also computes Precision@k, Recall@k,
nDCG@k, and MRR@k.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
import re

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.providers import build_provider
from finconnect.evaluation.retrieval_report import (
    aggregate_by_subset,
    build_qid_mention_counts,
    build_report_payload,
    compute_metrics,
    dataframe_records,
    load_evaluation_queries,
    load_relevance_judgments,
    load_subset_config,
    write_report_files,
)
from finconnect.linking.entity_linker import (
    load_alias_definitions_layered,
    normalize_match_text,
)
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    BM25_INDEX_MANIFEST,
    BM25_INDEX_PATH,
    DEFAULT_EMBEDDING_MODEL_LARGE,
    EMBEDDINGS_CHUNKED_MANIFEST_JSON,
    EMBEDDINGS_CHUNKED_METADATA_CSV,
    EMBEDDINGS_CHUNKED_NPY,
    EMBEDDINGS_FASTEMBED_LARGE_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_LARGE_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_LARGE_NPY,
    EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    ENTITY_ALIASES_EXECUTIVES_JSON,
    ENTITY_ALIASES_JSON,
    EVAL_JUDGMENTS_JSON,
    EVAL_QUERIES_JSON,
    EVAL_RETRIEVAL_REPORT_JSON,
    EVAL_RETRIEVAL_REPORT_MD,
    GRAPH_ENTITY_EMBEDDINGS_CSV,
    GRAPH_ENTITY_EMBEDDINGS_NPY,
    GRAPH_RELATION_EMBEDDINGS_CSV,
    GRAPH_RELATION_EMBEDDINGS_NPY,
    GRAPH_RELATION_POLICY_JSON,
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
    GRAPHRAG_QA_CONFIG_JSON,
    NORMALIZED_CORPUS_CSV,
)
from finconnect.retrieval.graphrag_search import (
    DEFAULT_RELATION_POLICY,
    load_graph_search_artifacts,
    resolve_seed_nodes,
    search_graph,
)
from finconnect.retrieval.graphrag_qa_search import (
    DEFAULT_QA_CONFIG,
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
    build_article_embedding_index,
    load_graph_embedding_index,
    search_graph_qa,
)
from finconnect.retrieval.relation_policy import RelationPolicy, load_relation_policy
from finconnect.retrieval.cross_encoder_reranker import (
    DEFAULT_MODEL_NAME as DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
)
from finconnect.retrieval.fusion import (
    fuse_rrf_channels,
    fuse_rrf_vector_graph,
)
from finconnect.retrieval.lexical_search import (
    build_bm25_index,
    load_bm25_index,
    search_bm25,
)
from finconnect.retrieval.service import build_portfolio_aware_query_text, rerank_results
from finconnect.retrieval.vector_search import (
    enrich_results_with_corpus,
    load_corpus_projection,
    load_vector_index,
    search_index,
    search_index_chunked,
)


RESULT_COLUMNS = [
    "rank",
    "score",
    "article_id",
    "title",
    "summary",
    "url",
    "source_type",
    "source",
    "published_at",
    "language",
    "min_depth",
    "matched_nodes",
    "matched_mentions",
    "seed_evidence",
    "evidence",
    "relation_evidence",
    "matched_thematic_terms",
    "thematic_term_count",
    "thematic_term_total",
    "thematic_term_coverage",
    "thematic_multiplier",
    "explainability_paths",
    "graphrag_qa_paths",
    "vector_rank",
    "graphrag_rank",
    "retrieval_sources",
]

RRF_K = 60
TEXT_TERM_BOUNDARY = re.compile(r"\s+")
GENERIC_AUDIT_QUERY_TERMS = {
    "demand",
    "device",
    "guidance",
    "peer",
    "pricing",
    "restriction",
}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a comparative report for vector baseline vs GraphRAG CSV (canonical current pipeline)."
    )
    parser.add_argument(
        "--queries",
        default=EVAL_QUERIES_JSON,
        help="Evaluation queries JSON.",
    )
    parser.add_argument(
        "--judgments",
        default=EVAL_JUDGMENTS_JSON,
        help="Optional relevance judgments JSON.",
    )
    parser.add_argument(
        "--corpus",
        default=NORMALIZED_CORPUS_CSV,
        help="Normalized corpus CSV.",
    )
    parser.add_argument(
        "--nodes",
        default=GRAPH_NODES_CSV,
        help="Graph nodes CSV.",
    )
    parser.add_argument(
        "--edges",
        default=GRAPH_EDGES_CSV,
        help="Graph edges CSV.",
    )
    parser.add_argument(
        "--article-entities",
        default=ARTICLE_ENTITIES_CSV,
        help="Article-entity links CSV.",
    )
    parser.add_argument(
        "--vectors",
        default=EMBEDDINGS_FASTEMBED_NPY,
        help="Embedding matrix path.",
    )
    parser.add_argument(
        "--metadata",
        default=EMBEDDINGS_FASTEMBED_METADATA_CSV,
        help="Embedding metadata CSV.",
    )
    parser.add_argument(
        "--manifest",
        default=EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
        help="Embedding manifest JSON.",
    )
    parser.add_argument(
        "--provider",
        default="fastembed",
        choices=["debug-hash", "fastembed"],
        help="Embedding provider for vector baseline queries.",
    )
    parser.add_argument(
        "--debug-dimension",
        type=int,
        default=64,
        help="Vector size for debug-hash provider.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results per system and k for metrics.",
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=3,
        help="Graph expansion depth.",
    )
    parser.add_argument(
        "--bidirectional-relations",
        nargs="*",
        default=None,
        help="Optional override for relations that may also be traversed in reverse.",
    )
    parser.add_argument(
        "--relation-policy-config",
        default=GRAPH_RELATION_POLICY_JSON,
        help="Versioned graph relation policy JSON.",
    )
    parser.add_argument(
        "--hybrid-depth",
        type=int,
        default=30,
        help="Depth used to collect vector and graph candidates before RRF fusion.",
    )
    parser.add_argument(
        "--hybrid-rrf-k",
        type=int,
        default=RRF_K,
        help="RRF smoothing constant for hybrid fusion.",
    )
    parser.add_argument(
        "--rerank-graph-boost",
        type=float,
        default=0.4,
        help="Structural boost applied to vector candidates that match the graph neighbourhood (hybrid_rerank_c and hybrid_graph_first_a).",
    )
    parser.add_argument(
        "--audit-size",
        type=int,
        default=5,
        help="Number of lexical false-negative audit candidates per query.",
    )
    parser.add_argument(
        "--aliases-config",
        default=ENTITY_ALIASES_JSON,
        help="Manual alias config used for lexical audit expansion.",
    )
    parser.add_argument(
        "--aliases-executives-config",
        default=ENTITY_ALIASES_EXECUTIVES_JSON,
        help=(
            "Optional secondary alias layer with CEO aliases registered "
            "under each company QID. Skipped if the file does not exist."
        ),
    )
    parser.add_argument(
        "--metric-thresholds",
        nargs="*",
        type=int,
        default=[2, 1],
        help="Relevance thresholds to compute for each system. The first threshold is used as the headline metric.",
    )
    parser.add_argument(
        "--graph-ablation-relations",
        nargs="*",
        default=None,
        help="Optional relation ids to ablate individually. Defaults to all relations in the policy.",
    )
    parser.add_argument(
        "--enable-reranker",
        action="store_true",
        help="Enable cross-encoder reranker on vector, graph and hybrid_rrf_dense pools.",
    )
    parser.add_argument(
        "--reranker-model",
        default=DEFAULT_RERANKER_MODEL,
        help="Hugging Face model id for the cross-encoder reranker.",
    )
    parser.add_argument(
        "--rerank-pool-size",
        type=int,
        default=50,
        help="Number of candidates fed to the reranker per system and query.",
    )
    parser.add_argument(
        "--include-bm25",
        dest="include_bm25",
        action="store_true",
        default=True,
        help="Include the BM25 lexical channel (bm25_baseline + hybrid_rrf).",
    )
    parser.add_argument(
        "--no-bm25",
        dest="include_bm25",
        action="store_false",
        help="Disable the BM25 lexical channel.",
    )
    parser.add_argument(
        "--bm25-index",
        default=BM25_INDEX_PATH,
        help="Pickle path for the prebuilt BM25 index. If missing, the index is rebuilt in-memory from --corpus.",
    )
    parser.add_argument(
        "--bm25-manifest",
        default=BM25_INDEX_MANIFEST,
        help="Manifest path for the BM25 index.",
    )
    parser.add_argument(
        "--use-large-embeddings",
        dest="use_large_embeddings",
        action="store_true",
        help=(
            "Also evaluate the large-embedding variant "
            "(vector_baseline_large, hybrid_rrf_dense_large). Requires embeddings "
            "prebuilt with --embedding-model BAAI/bge-large-en-v1.5."
        ),
    )
    parser.add_argument(
        "--large-vectors",
        default=EMBEDDINGS_FASTEMBED_LARGE_NPY,
        help="Large-embedding matrix path.",
    )
    parser.add_argument(
        "--large-metadata",
        default=EMBEDDINGS_FASTEMBED_LARGE_METADATA_CSV,
        help="Large-embedding metadata CSV.",
    )
    parser.add_argument(
        "--large-manifest",
        default=EMBEDDINGS_FASTEMBED_LARGE_MANIFEST_JSON,
        help="Large-embedding manifest JSON.",
    )
    parser.add_argument(
        "--large-model-name",
        default=DEFAULT_EMBEDDING_MODEL_LARGE,
        help="Hugging Face model id for the large fastembed variant.",
    )
    parser.add_argument(
        "--use-chunked-embeddings",
        dest="use_chunked_embeddings",
        action="store_true",
        help="Also evaluate chunk-level vector systems (vector_baseline_chunked, hybrid_rrf_dense_chunked).",
    )
    parser.add_argument(
        "--chunked-vectors",
        default=EMBEDDINGS_CHUNKED_NPY,
        help="Chunk-level embedding matrix path.",
    )
    parser.add_argument(
        "--chunked-metadata",
        default=EMBEDDINGS_CHUNKED_METADATA_CSV,
        help="Chunk-level embedding metadata CSV.",
    )
    parser.add_argument(
        "--chunked-manifest",
        default=EMBEDDINGS_CHUNKED_MANIFEST_JSON,
        help="Chunk-level embedding manifest JSON.",
    )
    parser.add_argument(
        "--enable-graphrag-qa",
        dest="enable_graphrag_qa",
        action="store_true",
        default=True,
        help="Run the query-aware GraphRAG retriever (graphrag_qa).",
    )
    parser.add_argument(
        "--no-graphrag-qa",
        dest="enable_graphrag_qa",
        action="store_false",
        help="Disable graphrag_qa even when artifacts are present.",
    )
    parser.add_argument(
        "--graphrag-qa-config",
        default=GRAPHRAG_QA_CONFIG_JSON,
        help="JSON file with the locked graphrag_qa hyperparameters.",
    )
    parser.add_argument(
        "--graph-relation-vectors",
        default=GRAPH_RELATION_EMBEDDINGS_NPY,
        help="Relation embedding matrix.",
    )
    parser.add_argument(
        "--graph-relation-metadata",
        default=GRAPH_RELATION_EMBEDDINGS_CSV,
        help="Relation embedding metadata CSV.",
    )
    parser.add_argument(
        "--graph-entity-vectors",
        default=GRAPH_ENTITY_EMBEDDINGS_NPY,
        help="Entity embedding matrix.",
    )
    parser.add_argument(
        "--graph-entity-metadata",
        default=GRAPH_ENTITY_EMBEDDINGS_CSV,
        help="Entity embedding metadata CSV.",
    )
    parser.add_argument(
        "--output-json",
        default=EVAL_RETRIEVAL_REPORT_JSON,
        help="Output JSON report.",
    )
    parser.add_argument(
        "--output-md",
        default=EVAL_RETRIEVAL_REPORT_MD,
        help="Output Markdown report.",
    )
    parser.add_argument(
        "--storage",
        choices=["csv", "neo4j"],
        default="neo4j",
        help=(
            "Where to read graph + embedding artifacts from. 'neo4j' (default, "
            "post-Phase-4) reads them from the running Neo4j instance. 'csv' "
            "reads the canonical files under data/ and is kept as the offline "
            "fallback. Out-of-scope ablations (large, chunked) always read "
            "from CSV."
        ),
    )
    parser.add_argument(
        "--subsets-config",
        default=None,
        help=(
            "Optional JSON config that defines subset views (by_profile, "
            "by_kind, by_domain, by_hub_density). When provided, the report "
            "includes a `subset_summary` section in JSON and a `## Subset summary` "
            "section in Markdown."
        ),
    )
    parser.add_argument(
        "--corpus-composition",
        default="data/conjunto_evaluacion/corpus_composition.json",
        help=(
            "Path to corpus_composition.json. Used to compute hub-density "
            "buckets (max mention_count per seed QID). Required when "
            "`--subsets-config` declares a `computed:hub_density` view."
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    nodes = pd.read_csv(Path(args.nodes))
    edges = pd.read_csv(Path(args.edges))
    article_entities = pd.read_csv(Path(args.article_entities))
    corpus = pd.read_csv(Path(args.corpus))
    queries = load_evaluation_queries(Path(args.queries), nodes)
    judgments = load_relevance_judgments(Path(args.judgments) if args.judgments else None)
    alias_definitions = load_alias_definitions_layered(
        [Path(args.aliases_config), Path(args.aliases_executives_config)]
    )
    manual_aliases = _flatten_alias_texts(alias_definitions)
    relation_policy = (
        load_relation_policy(Path(args.relation_policy_config))
        if args.relation_policy_config
        else DEFAULT_RELATION_POLICY
    )
    bidirectional_relations = (
        set(args.bidirectional_relations)
        if args.bidirectional_relations is not None
        else relation_policy.bidirectional_relation_ids()
    )
    metric_thresholds = list(dict.fromkeys(args.metric_thresholds))
    headline_threshold = metric_thresholds[0]

    provider = build_provider(args.provider, dimension=args.debug_dimension)
    if args.storage == "neo4j":
        from finconnect.storage.neo4j_backend import (
            Neo4jGraphArtifacts,
            load_neo4j_vector_index,
        )
        from finconnect.storage.neo4j_client import build_driver

        neo4j_driver = build_driver()
        vector_index = load_neo4j_vector_index(driver=neo4j_driver)
        graph_artifacts = Neo4jGraphArtifacts(neo4j_driver)
    else:
        neo4j_driver = None
        vector_index = load_vector_index(
            vectors_path=Path(args.vectors),
            metadata_path=Path(args.metadata),
            manifest_path=Path(args.manifest),
        )
        graph_artifacts = load_graph_search_artifacts(
            nodes_path=Path(args.nodes),
            edges_path=Path(args.edges),
            article_entities_path=Path(args.article_entities),
        )
    corpus_projection = load_corpus_projection(Path(args.corpus))

    hybrid_depth = max(args.top_k, args.hybrid_depth)
    rerank_pool_size = max(args.top_k, args.rerank_pool_size) if args.enable_reranker else 0
    effective_depth = max(hybrid_depth, rerank_pool_size)

    reranker = (
        CrossEncoderReranker(model_name=args.reranker_model)
        if args.enable_reranker
        else None
    )

    large_provider = None
    large_index = None
    if args.use_large_embeddings:
        large_vectors = Path(args.large_vectors)
        large_metadata = Path(args.large_metadata)
        large_manifest = Path(args.large_manifest)
        if not (large_vectors.exists() and large_metadata.exists() and large_manifest.exists()):
            raise SystemExit(
                "Large embeddings not found. Build them with "
                "`build_article_embeddings.py --provider fastembed "
                "--embedding-model BAAI/bge-large-en-v1.5 "
                "--dataset-name article_embeddings_fastembed_large` before "
                "enabling --use-large-embeddings."
            )
        large_index = load_vector_index(
            vectors_path=large_vectors,
            metadata_path=large_metadata,
            manifest_path=large_manifest,
        )
        large_provider = build_provider(
            args.provider,
            dimension=args.debug_dimension,
            model_name=args.large_model_name,
        )

    chunked_index = None
    if args.use_chunked_embeddings:
        chunked_vectors = Path(args.chunked_vectors)
        chunked_metadata = Path(args.chunked_metadata)
        chunked_manifest = Path(args.chunked_manifest)
        if chunked_vectors.exists() and chunked_metadata.exists() and chunked_manifest.exists():
            chunked_index = load_vector_index(
                vectors_path=chunked_vectors,
                metadata_path=chunked_metadata,
                manifest_path=chunked_manifest,
            )
        else:
            raise SystemExit(
                "Chunked embeddings not found. Build them with "
                "`build_article_embeddings.py --chunking` before enabling "
                "--use-chunked-embeddings."
            )

    bm25_index = None
    if args.include_bm25:
        bm25_pickle = Path(args.bm25_index)
        if bm25_pickle.exists():
            bm25_index = load_bm25_index(bm25_pickle)
        else:
            bm25_index = build_bm25_index(corpus)

    qa_artifacts = None
    qa_config = DEFAULT_QA_CONFIG
    if args.enable_graphrag_qa:
        qa_artifacts, qa_config = _load_qa_artifacts(
            args, vector_index, neo4j_driver=neo4j_driver
        )

    query_reports = []
    for query in queries:
        query_judgments = judgments.get(query.query_id, {})
        seed_nodes = _safe_resolve_seed_nodes(query.qids, nodes)
        resolved_labels = seed_nodes["label"].tolist() if not seed_nodes.empty else []
        unresolved_qids = [qid for qid in query.qids if qid not in set(seed_nodes["node_id"])]
        portfolio_aliases = _portfolio_alias_terms(query.qids, manual_aliases)
        vector_query_text = build_portfolio_aware_query_text(
            query.query_text,
            resolved_labels,
            portfolio_aliases=portfolio_aliases,
        )

        vector_results = search_index(
            query_text=vector_query_text,
            index=vector_index,
            provider=provider,
            top_k=effective_depth,
        )
        vector_results = enrich_results_with_corpus(vector_results, corpus_projection)

        graph_results = _safe_search_graph(
            portfolio_items=query.qids,
            graph_artifacts=graph_artifacts,
            corpus=corpus,
            max_hops=args.max_hops,
            top_k=effective_depth,
            include_seed_nodes=True,
            bidirectional_property_ids=bidirectional_relations,
            relation_policy=relation_policy,
            query_terms=query.query_terms,
        )
        if large_index is not None and large_provider is not None:
            large_raw = search_index(
                query_text=vector_query_text,
                index=large_index,
                provider=large_provider,
                top_k=effective_depth,
            )
            large_results = enrich_results_with_corpus(large_raw, corpus_projection)
            large_top_results = _truncate_results(large_results, args.top_k)
            hybrid_large_results = _build_hybrid_rrf_results(
                vector_results=large_results,
                graph_results=graph_results["results"],
                top_k=args.top_k,
                rrf_k=args.hybrid_rrf_k,
            )
        else:
            large_results = pd.DataFrame()
            large_top_results = pd.DataFrame()
            hybrid_large_results = None
        if chunked_index is not None:
            chunked_raw = search_index_chunked(
                query_text=vector_query_text,
                index=chunked_index,
                provider=provider,
                top_k=effective_depth,
            )
            chunked_results = enrich_results_with_corpus(chunked_raw, corpus_projection)
            chunked_top_results = _truncate_results(chunked_results, args.top_k)
            hybrid_chunked_results = _build_hybrid_rrf_results(
                vector_results=chunked_results,
                graph_results=graph_results["results"],
                top_k=args.top_k,
                rrf_k=args.hybrid_rrf_k,
            )
        else:
            chunked_results = pd.DataFrame()
            chunked_top_results = pd.DataFrame()
            hybrid_chunked_results = None
        vector_top_results = _truncate_results(vector_results, args.top_k)
        graph_top_results = _truncate_results(graph_results["results"], args.top_k)
        hybrid_results = _build_hybrid_rrf_results(
            vector_results=vector_results,
            graph_results=graph_results["results"],
            top_k=args.top_k,
            rrf_k=args.hybrid_rrf_k,
        )
        if bm25_index is not None:
            bm25_ranked = search_bm25(
                query_text=query.query_text,
                index=bm25_index,
                top_k=effective_depth,
            )
            bm25_results = enrich_results_with_corpus(bm25_ranked, corpus_projection)
            bm25_top_results = _truncate_results(bm25_results, args.top_k)
            hybrid_rrf_multi_results = _build_hybrid_rrf_multi_results(
                channels={
                    "vector_baseline": vector_results,
                    "graphrag": graph_results["results"],
                    "bm25_baseline": bm25_results,
                },
                top_k=args.top_k,
                rrf_k=args.hybrid_rrf_k,
            )
        else:
            bm25_results = pd.DataFrame()
            bm25_top_results = pd.DataFrame()
            hybrid_rrf_multi_results = None
        if qa_artifacts is not None:
            qa_response = _safe_search_graph_qa(
                portfolio_items=query.qids,
                query_text=query.query_text,
                artifacts=qa_artifacts,
                provider=provider,
                corpus=corpus,
                relation_policy=relation_policy,
                bidirectional_property_ids=bidirectional_relations,
                config=qa_config,
                top_k=effective_depth,
            )
            qa_top_results = _truncate_results(qa_response["results"], args.top_k)
            if reranker is not None:
                qa_reranked = rerank_results(
                    reranker,
                    query.query_text,
                    _truncate_results(qa_response["results"], rerank_pool_size),
                    args.top_k,
                )
            else:
                qa_reranked = pd.DataFrame()
        else:
            qa_response = None
            qa_top_results = pd.DataFrame()
            qa_reranked = pd.DataFrame()
        if reranker is not None:
            hybrid_pool = _build_hybrid_rrf_results(
                vector_results=vector_results,
                graph_results=graph_results["results"],
                top_k=rerank_pool_size,
                rrf_k=args.hybrid_rrf_k,
            )
            rerank_query_text = query.query_text
            vector_reranked = rerank_results(
                reranker,
                rerank_query_text,
                _truncate_results(vector_results, rerank_pool_size),
                args.top_k,
            )
            graph_reranked = rerank_results(
                reranker,
                rerank_query_text,
                _truncate_results(graph_results["results"], rerank_pool_size),
                args.top_k,
            )
            hybrid_reranked = rerank_results(
                reranker,
                rerank_query_text,
                hybrid_pool["results"],
                args.top_k,
            )
        else:
            vector_reranked = pd.DataFrame()
            graph_reranked = pd.DataFrame()
            hybrid_reranked = pd.DataFrame()
        rerank_c_results = _build_rerank_c_results(
            vector_results=vector_results,
            graph_results=graph_results["results"],
            top_k=args.top_k,
            graph_boost=args.rerank_graph_boost,
        )
        graph_first_a_results = _build_graph_first_backfill_results(
            vector_results=vector_results,
            graph_results=graph_results["results"],
            top_k=args.top_k,
            structural_bonus=args.rerank_graph_boost,
        )
        excluded_article_ids = (
            _article_id_set(vector_top_results)
            | _article_id_set(graph_top_results)
            | _article_id_set(hybrid_results["results"])
            | _article_id_set(rerank_c_results["results"])
            | _article_id_set(graph_first_a_results["results"])
        )
        false_negative_audit = _build_false_negative_audit(
            query_terms=query.query_terms,
            qids=query.qids,
            resolved_labels=resolved_labels,
            corpus=corpus,
            excluded_article_ids=excluded_article_ids,
            manual_aliases=manual_aliases,
            audit_size=args.audit_size,
        )

        systems_payload = {
                    "vector_baseline": _system_payload(
                        vector_top_results,
                        query_judgments,
                        args.top_k,
                        thresholds=metric_thresholds,
                        headline_threshold=headline_threshold,
                    ),
                    "graphrag": _system_payload(
                        graph_top_results,
                        query_judgments,
                        args.top_k,
                        graph_results["diagnostics"],
                        thresholds=metric_thresholds,
                        headline_threshold=headline_threshold,
                    ),
                    "hybrid_rrf_dense": _system_payload(
                        hybrid_results["results"],
                        query_judgments,
                        args.top_k,
                        hybrid_results["diagnostics"],
                        thresholds=metric_thresholds,
                        headline_threshold=headline_threshold,
                    ),
        }
        if large_index is not None and large_provider is not None:
            large_diagnostics = {
                "status": "ok",
                "model": args.large_model_name,
                "dimension": int(large_index.vectors.shape[1])
                if getattr(large_index, "vectors", None) is not None
                and large_index.vectors.ndim == 2
                else None,
                "vectors": int(len(large_index.metadata))
                if getattr(large_index, "metadata", None) is not None
                else 0,
            }
            systems_payload["vector_baseline_large"] = _system_payload(
                large_top_results,
                query_judgments,
                args.top_k,
                large_diagnostics,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            systems_payload["hybrid_rrf_dense_large"] = _system_payload(
                hybrid_large_results["results"],
                query_judgments,
                args.top_k,
                hybrid_large_results["diagnostics"],
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
        if chunked_index is not None:
            chunked_diagnostics = {
                "status": "ok",
                "chunk_rows": int(len(chunked_index.metadata)),
                "unique_articles": int(chunked_index.metadata["article_id"].nunique()),
            }
            systems_payload["vector_baseline_chunked"] = _system_payload(
                chunked_top_results,
                query_judgments,
                args.top_k,
                chunked_diagnostics,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            systems_payload["hybrid_rrf_dense_chunked"] = _system_payload(
                hybrid_chunked_results["results"],
                query_judgments,
                args.top_k,
                hybrid_chunked_results["diagnostics"],
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
        if bm25_index is not None:
            systems_payload["bm25_baseline"] = _system_payload(
                bm25_top_results,
                query_judgments,
                args.top_k,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            systems_payload["hybrid_rrf"] = _system_payload(
                hybrid_rrf_multi_results["results"],
                query_judgments,
                args.top_k,
                hybrid_rrf_multi_results["diagnostics"],
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
        if qa_response is not None:
            systems_payload["graphrag_qa"] = _system_payload(
                qa_top_results,
                query_judgments,
                args.top_k,
                qa_response["diagnostics"],
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            if reranker is not None:
                systems_payload["graphrag_qa_reranked"] = _system_payload(
                    qa_reranked,
                    query_judgments,
                    args.top_k,
                    {
                        "status": "ok",
                        "model": args.reranker_model,
                        "pool_size": rerank_pool_size,
                        "qa_config": qa_config.to_dict(),
                    },
                    thresholds=metric_thresholds,
                    headline_threshold=headline_threshold,
                )
        if reranker is not None:
            rerank_diagnostics = {
                "status": "ok",
                "model": args.reranker_model,
                "pool_size": rerank_pool_size,
            }
            systems_payload["vector_baseline_reranked"] = _system_payload(
                vector_reranked,
                query_judgments,
                args.top_k,
                rerank_diagnostics,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            systems_payload["graphrag_reranked"] = _system_payload(
                graph_reranked,
                query_judgments,
                args.top_k,
                rerank_diagnostics,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
            systems_payload["hybrid_rrf_dense_reranked"] = _system_payload(
                hybrid_reranked,
                query_judgments,
                args.top_k,
                rerank_diagnostics,
                thresholds=metric_thresholds,
                headline_threshold=headline_threshold,
            )
        query_reports.append(
            {
                "query_id": query.query_id,
                "name": query.name,
                "qids": query.qids,
                "query_terms": query.query_terms,
                "query_text": query.query_text,
                "vector_query_text": vector_query_text,
                "resolved_labels": resolved_labels,
                "unresolved_qids": unresolved_qids,
                "systems": {
                    **systems_payload,
                    "hybrid_rerank_c": _system_payload(
                        rerank_c_results["results"],
                        query_judgments,
                        args.top_k,
                        rerank_c_results["diagnostics"],
                        thresholds=metric_thresholds,
                        headline_threshold=headline_threshold,
                    ),
                    "hybrid_graph_first_a": _system_payload(
                        graph_first_a_results["results"],
                        query_judgments,
                        args.top_k,
                        graph_first_a_results["diagnostics"],
                        thresholds=metric_thresholds,
                        headline_threshold=headline_threshold,
                    ),
                },
                "false_negative_audit": dataframe_records(
                    false_negative_audit,
                    [
                        "rank",
                        "article_id",
                        "title",
                        "summary",
                        "url",
                        "source_type",
                        "source",
                        "published_at",
                        "language",
                        "lexical_score",
                        "matched_entity_terms",
                        "matched_query_terms",
                        "matched_terms",
                    ],
                ),
                "false_negative_audit_summary": _audit_summary(
                    false_negative_audit,
                    query_judgments,
                ),
                "top_k_overlap": _top_k_overlap(
                    vector_top_results,
                    graph_top_results,
                    hybrid_results["results"],
                    rerank_c_results["results"],
                ),
            }
        )

    payload = build_report_payload(
        queries=queries,
        query_reports=query_reports,
        corpus=corpus,
        graph_nodes=nodes,
        graph_edges=edges,
        article_entities=article_entities,
        config={
            "top_k": args.top_k,
            "max_hops": args.max_hops,
            "provider": provider.name,
            "graph_policy": relation_policy.policy_id,
            "graph_policy_relations": sorted(relation_policy.relations),
            "bidirectional_relations": sorted(bidirectional_relations),
            "hybrid_depth": hybrid_depth,
            "hybrid_rrf_k": args.hybrid_rrf_k,
            "audit_size": args.audit_size,
            "metric_thresholds": metric_thresholds,
            "reranker": {
                "enabled": bool(args.enable_reranker),
                "model": args.reranker_model if args.enable_reranker else None,
                "pool_size": rerank_pool_size if args.enable_reranker else 0,
            },
            "bm25": {
                "enabled": bool(args.include_bm25),
                "index_path": args.bm25_index if args.include_bm25 else None,
                "manifest_path": args.bm25_manifest if args.include_bm25 else None,
            },
            "large_embeddings": {
                "enabled": bool(args.use_large_embeddings),
                "model": args.large_model_name if args.use_large_embeddings else None,
                "vectors": args.large_vectors if args.use_large_embeddings else None,
                "metadata": args.large_metadata if args.use_large_embeddings else None,
                "manifest": args.large_manifest if args.use_large_embeddings else None,
            },
            "chunked_embeddings": {
                "enabled": bool(args.use_chunked_embeddings),
                "vectors": args.chunked_vectors if args.use_chunked_embeddings else None,
                "metadata": args.chunked_metadata if args.use_chunked_embeddings else None,
                "manifest": args.chunked_manifest if args.use_chunked_embeddings else None,
            },
            "graphrag_qa": {
                "enabled": bool(args.enable_graphrag_qa),
                "config": qa_config.to_dict() if qa_artifacts is not None else None,
                "config_path": args.graphrag_qa_config if qa_artifacts is not None else None,
                "relation_vectors": args.graph_relation_vectors if qa_artifacts is not None else None,
                "entity_vectors": args.graph_entity_vectors if qa_artifacts is not None else None,
            },
            "paths": {
                "queries": args.queries,
                "judgments": args.judgments,
                "corpus": args.corpus,
                "nodes": args.nodes,
                "edges": args.edges,
                "article_entities": args.article_entities,
                "vectors": args.vectors,
                "metadata": args.metadata,
                "manifest": args.manifest,
                "aliases_config": args.aliases_config,
                "relation_policy_config": args.relation_policy_config,
            },
            "snapshot": _build_snapshot_manifest(args),
        },
        judgments=judgments,
        extra_sections=_build_extra_sections(
            args=args,
            queries=queries,
            query_reports=query_reports,
            judgments=judgments,
            graph_artifacts=graph_artifacts,
            corpus=corpus,
            relation_policy=relation_policy,
            bidirectional_relations=bidirectional_relations,
            headline_threshold=headline_threshold,
        ),
    )
    write_report_files(payload, Path(args.output_json), Path(args.output_md))
    print(
        json.dumps(
            {
                "queries": len(queries),
                "output_json": args.output_json,
                "output_md": args.output_md,
            },
            indent=2,
        )
    )
    return 0


def _build_extra_sections(
    *,
    args: argparse.Namespace,
    queries: list,
    query_reports: list[dict[str, object]],
    judgments: dict[str, dict[str, int]],
    graph_artifacts: object,
    corpus: pd.DataFrame,
    relation_policy: RelationPolicy,
    bidirectional_relations: set[str],
    headline_threshold: int,
) -> dict[str, object]:
    extra: dict[str, object] = {
        "graph_relation_ablation": _compute_graph_relation_ablation(
            queries=queries,
            judgments=judgments,
            graph_artifacts=graph_artifacts,
            corpus=corpus,
            top_k=args.top_k,
            max_hops=args.max_hops,
            relation_policy=relation_policy,
            bidirectional_property_ids=bidirectional_relations,
            threshold=headline_threshold,
            relation_ids=args.graph_ablation_relations,
        ),
    }

    if args.subsets_config:
        subset_config = load_subset_config(Path(args.subsets_config))
        needs_hub_density = any(
            view.get("field") == "computed:hub_density"
            for view in subset_config.get("views", [])
        )
        qid_mention_counts: dict[str, int] = {}
        if needs_hub_density:
            composition_path = Path(args.corpus_composition)
            if not composition_path.exists():
                raise SystemExit(
                    f"corpus_composition.json not found at {composition_path}; "
                    "required for the by_hub_density subset view."
                )
            qid_mention_counts = build_qid_mention_counts(composition_path)

        raw_queries = json.loads(Path(args.queries).read_text(encoding="utf-8"))
        extra["subset_summary"] = aggregate_by_subset(
            query_reports=query_reports,
            raw_queries=raw_queries,
            subset_config=subset_config,
            qid_mention_counts=qid_mention_counts,
        )

    return extra


SNAPSHOT_INPUTS = (
    "queries",
    "judgments",
    "corpus",
    "nodes",
    "edges",
    "article_entities",
    "vectors",
    "metadata",
    "manifest",
    "aliases_config",
    "relation_policy_config",
    "bm25_index",
    "bm25_manifest",
    "chunked_vectors",
    "chunked_metadata",
    "chunked_manifest",
    "large_vectors",
    "large_metadata",
    "large_manifest",
    "graph_relation_vectors",
    "graph_relation_metadata",
    "graph_entity_vectors",
    "graph_entity_metadata",
    "graphrag_qa_config",
)


def _hash_file(path: Path) -> str | None:
    if not path or not Path(path).exists():
        return None
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _build_snapshot_manifest(args: argparse.Namespace) -> dict[str, object]:
    """Record SHA-256 of every input artefact so the report is byte-traceable."""

    per_input: dict[str, dict[str, object]] = {}
    combined = hashlib.sha256()
    for name in SNAPSHOT_INPUTS:
        value = getattr(args, name, None)
        if value is None:
            continue
        digest = _hash_file(Path(value))
        per_input[name] = {"path": str(value), "sha256": digest}
        if digest:
            combined.update(f"{name}:{digest}\n".encode("utf-8"))
    return {
        "inputs": per_input,
        "combined_sha256": combined.hexdigest(),
    }


def _load_qa_artifacts(
    args: argparse.Namespace,
    article_vector_index,
    neo4j_driver=None,
) -> tuple[GraphRAGQAArtifacts, GraphRAGQAConfig]:
    """Load relation/entity/article embeddings and the locked qa config."""

    if args.storage == "neo4j":
        from finconnect.storage.neo4j_backend import (
            Neo4jGraphArtifacts,
            load_neo4j_embedding_index,
        )

        relation_index = load_neo4j_embedding_index(
            driver=neo4j_driver, label="Relation", key_property="relation_id"
        )
        entity_index = load_neo4j_embedding_index(
            driver=neo4j_driver, label="Entity", key_property="node_id"
        )
        article_index = build_article_embedding_index(
            vectors=article_vector_index.vectors,
            metadata=article_vector_index.metadata,
        )
        qa_artifacts = GraphRAGQAArtifacts(
            graph=Neo4jGraphArtifacts(neo4j_driver),
            relation_index=relation_index,
            entity_index=entity_index,
            article_index=article_index,
        )
    else:
        relation_vectors_path = Path(args.graph_relation_vectors)
        entity_vectors_path = Path(args.graph_entity_vectors)
        if not (relation_vectors_path.exists() and entity_vectors_path.exists()):
            raise SystemExit(
                "Graph embeddings missing. Build them with "
                "`python finconnect/scripts/pipeline/embeddings/build_graph_embeddings.py` before "
                "enabling --enable-graphrag-qa, or pass --no-graphrag-qa."
            )

        relation_index = load_graph_embedding_index(
            relation_vectors_path,
            Path(args.graph_relation_metadata),
            key_column="relation_id",
        )
        entity_index = load_graph_embedding_index(
            entity_vectors_path,
            Path(args.graph_entity_metadata),
            key_column="node_id",
        )
        article_index = build_article_embedding_index(
            vectors=article_vector_index.vectors,
            metadata=article_vector_index.metadata,
        )
        qa_artifacts = GraphRAGQAArtifacts(
            graph=load_graph_search_artifacts(
                nodes_path=Path(args.nodes),
                edges_path=Path(args.edges),
                article_entities_path=Path(args.article_entities),
            ),
            relation_index=relation_index,
            entity_index=entity_index,
            article_index=article_index,
        )

    config_path = Path(args.graphrag_qa_config) if args.graphrag_qa_config else None
    if config_path and config_path.exists():
        payload = json.loads(config_path.read_text(encoding="utf-8"))
        qa_config = GraphRAGQAConfig(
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
    else:
        qa_config = DEFAULT_QA_CONFIG
    return qa_artifacts, qa_config


def _safe_search_graph_qa(
    *,
    portfolio_items: list[str],
    query_text: str,
    artifacts: GraphRAGQAArtifacts,
    provider,
    corpus: pd.DataFrame,
    relation_policy: RelationPolicy,
    bidirectional_property_ids: set[str],
    config: GraphRAGQAConfig,
    top_k: int,
) -> dict[str, object]:
    try:
        return search_graph_qa(
            portfolio_items=portfolio_items,
            query_text=query_text,
            artifacts=artifacts,
            provider=provider,
            corpus=corpus,
            relation_policy=relation_policy,
            bidirectional_property_ids=bidirectional_property_ids,
            config=config,
            top_k=top_k,
        )
    except ValueError as exc:
        return {
            "seed_nodes": pd.DataFrame(),
            "expanded_nodes": pd.DataFrame(),
            "results": pd.DataFrame(),
            "diagnostics": {
                "status": "error",
                "reason": str(exc),
                "config": config.to_dict(),
                "policy_id": relation_policy.policy_id,
            },
        }


def _safe_resolve_seed_nodes(qids: list[str], nodes: pd.DataFrame) -> pd.DataFrame:
    try:
        return resolve_seed_nodes(qids, nodes)
    except ValueError:
        return pd.DataFrame(columns=nodes.columns)


def _safe_search_graph(
    *,
    portfolio_items: list[str],
    graph_artifacts,
    corpus: pd.DataFrame,
    max_hops: int,
    top_k: int,
    include_seed_nodes: bool,
    bidirectional_property_ids: set[str],
    relation_policy: RelationPolicy | None,
    query_terms: list[str] | None = None,
) -> dict[str, object]:
    try:
        _, expanded_nodes, results = search_graph(
            portfolio_items=portfolio_items,
            artifacts=graph_artifacts,
            corpus=corpus,
            max_hops=max_hops,
            top_k=top_k,
            include_seed_nodes=include_seed_nodes,
            bidirectional_property_ids=bidirectional_property_ids,
            relation_policy=relation_policy,
            thematic_terms=query_terms,
        )
        return {
            "results": results,
            "diagnostics": _graph_diagnostics(
                results=results,
                expanded_nodes=expanded_nodes,
                max_hops=max_hops,
                include_seed_nodes=include_seed_nodes,
                bidirectional_property_ids=bidirectional_property_ids,
            ),
        }
    except ValueError as exc:
        return {
            "results": pd.DataFrame(),
            "diagnostics": {
                "status": "error",
                "reason": str(exc),
                "expanded_nodes": 0,
                "result_count": 0,
                "direct_result_count": 0,
                "indirect_result_count": 0,
                "max_hops": max_hops,
                "include_seed_nodes": include_seed_nodes,
                "bidirectional_relations": sorted(bidirectional_property_ids),
            },
        }


def _system_payload(
    results: pd.DataFrame,
    query_judgments: dict[str, int],
    top_k: int,
    diagnostics: dict[str, object] | None = None,
    *,
    thresholds: list[int],
    headline_threshold: int,
) -> dict[str, object]:
    article_ids = results["article_id"].tolist() if "article_id" in results else []
    metrics_by_threshold = {
        f"threshold_{threshold}": compute_metrics(
            article_ids,
            query_judgments,
            top_k,
            relevant_threshold=threshold,
        )
        for threshold in thresholds
    }
    payload = {
        "metrics": metrics_by_threshold[f"threshold_{headline_threshold}"],
        "metrics_by_threshold": metrics_by_threshold,
        "results": dataframe_records(results, RESULT_COLUMNS),
    }
    if diagnostics is not None:
        payload["diagnostics"] = diagnostics
    return payload


def _top_k_overlap(
    vector_results: pd.DataFrame,
    graph_results: pd.DataFrame,
    hybrid_results: pd.DataFrame,
    rerank_c_results: pd.DataFrame | None = None,
) -> dict[str, object]:
    vector_ids = _article_id_set(vector_results)
    graph_ids = _article_id_set(graph_results)
    hybrid_ids = _article_id_set(hybrid_results)
    rerank_c_ids = _article_id_set(rerank_c_results) if rerank_c_results is not None else set()
    overlap = {
        "vector_vs_graphrag": len(vector_ids & graph_ids),
        "vector_vs_hybrid_rrf_dense": len(vector_ids & hybrid_ids),
        "graphrag_vs_hybrid_rrf_dense": len(graph_ids & hybrid_ids),
    }
    if rerank_c_results is not None:
        overlap.update(
            {
                "vector_vs_hybrid_rerank_c": len(vector_ids & rerank_c_ids),
                "graphrag_vs_hybrid_rerank_c": len(graph_ids & rerank_c_ids),
                "hybrid_rrf_dense_vs_hybrid_rerank_c": len(hybrid_ids & rerank_c_ids),
            }
        )
    return overlap


def _article_id_set(results: pd.DataFrame) -> set[str]:
    if results.empty or "article_id" not in results:
        return set()
    return set(results["article_id"].astype(str).tolist())


def _graph_diagnostics(
    *,
    results: pd.DataFrame,
    expanded_nodes: pd.DataFrame,
    max_hops: int,
    include_seed_nodes: bool,
    bidirectional_property_ids: set[str],
) -> dict[str, object]:
    if results.empty or "min_depth" not in results:
        direct_result_count = 0
        indirect_result_count = 0
    else:
        direct_result_count = int((results["min_depth"].astype(int) == 0).sum())
        indirect_result_count = int((results["min_depth"].astype(int) > 0).sum())

    if expanded_nodes.empty or "via_property_id" not in expanded_nodes:
        expanded_by_relation: dict[str, int] = {}
    else:
        expanded_by_relation = {
            str(key): int(value)
            for key, value in expanded_nodes["via_property_id"].fillna("self").value_counts().items()
        }

    return {
        "status": "ok",
        "expanded_nodes": int(len(expanded_nodes)),
        "expanded_by_relation": expanded_by_relation,
        "result_count": int(len(results)),
        "direct_result_count": direct_result_count,
        "indirect_result_count": indirect_result_count,
        "max_hops": max_hops,
        "include_seed_nodes": include_seed_nodes,
        "bidirectional_relations": sorted(bidirectional_property_ids),
    }


def _truncate_results(results: pd.DataFrame, limit: int) -> pd.DataFrame:
    if results.empty:
        return results
    truncated = results.head(limit).copy().reset_index(drop=True)
    if "rank" in truncated.columns:
        truncated["rank"] = range(1, len(truncated) + 1)
    return truncated


def _build_hybrid_rrf_results(
    *,
    vector_results: pd.DataFrame,
    graph_results: pd.DataFrame,
    top_k: int,
    rrf_k: int,
) -> dict[str, object]:
    return fuse_rrf_vector_graph(
        vector_results=vector_results,
        graph_results=graph_results,
        top_k=top_k,
        rrf_k=rrf_k,
    )


def _build_hybrid_rrf_multi_results(
    *,
    channels: dict[str, pd.DataFrame],
    top_k: int,
    rrf_k: int,
) -> dict[str, object]:
    return fuse_rrf_channels(channels=channels, top_k=top_k, rrf_k=rrf_k)


def _build_rerank_c_results(
    *,
    vector_results: pd.DataFrame,
    graph_results: pd.DataFrame,
    top_k: int,
    graph_boost: float,
) -> dict[str, object]:
    """Vector recall + graph rerank (§6.C of the mejoras plan).

    Vector retrieves a wide candidate pool. Each candidate that also appears in
    the graph expansion gets its score multiplied by (1 + graph_boost); items
    without graph evidence stay in the pool but are pushed down.
    """

    if vector_results.empty:
        return _empty_hybrid_result(
            strategy="rerank_c",
            graph_boost=graph_boost,
            vector_candidates=0,
            graph_candidates=int(len(graph_results)),
        )

    graph_ids = _article_id_set(graph_results)
    graph_rank_by_id: dict[str, int] = {}
    graph_depth_by_id: dict[str, int] = {}
    if not graph_results.empty and "article_id" in graph_results.columns:
        for record in graph_results.to_dict(orient="records"):
            article_id = str(record["article_id"])
            graph_rank_by_id[article_id] = int(record.get("rank", 9_999))
            depth = record.get("min_depth")
            if depth is not None:
                try:
                    graph_depth_by_id[article_id] = int(depth)
                except (TypeError, ValueError):
                    pass

    records: list[dict[str, object]] = []
    for record in vector_results.to_dict(orient="records"):
        article_id = str(record["article_id"])
        base_score = float(record.get("score", 0.0))
        has_graph = article_id in graph_ids
        multiplier = 1.0 + graph_boost if has_graph else 1.0
        adjusted = base_score * multiplier
        retrieval_sources = ["vector_baseline"]
        if has_graph:
            retrieval_sources.append("graphrag")
        records.append(
            {
                **record,
                "vector_score": base_score,
                "graph_boost_applied": multiplier,
                "score": adjusted,
                "vector_rank": int(record.get("rank", 9_999)),
                "graphrag_rank": graph_rank_by_id.get(article_id),
                "min_depth": graph_depth_by_id.get(article_id),
                "retrieval_sources": "; ".join(retrieval_sources),
            }
        )

    fused = pd.DataFrame.from_records(records)
    fused = fused.sort_values(
        by=["score", "vector_rank", "article_id"],
        ascending=[False, True, True],
        kind="mergesort",
    ).head(top_k).reset_index(drop=True)
    fused["rank"] = range(1, len(fused) + 1)

    shared_candidates = int(fused["retrieval_sources"].str.contains("graphrag").sum())
    return {
        "results": fused,
        "diagnostics": {
            "status": "ok",
            "strategy": "rerank_c",
            "graph_boost": graph_boost,
            "fused_candidates": int(len(records)),
            "shared_candidates": shared_candidates,
            "vector_candidates": int(len(vector_results)),
            "graphrag_candidates": int(len(graph_results)),
        },
    }


def _build_graph_first_backfill_results(
    *,
    vector_results: pd.DataFrame,
    graph_results: pd.DataFrame,
    top_k: int,
    structural_bonus: float,
) -> dict[str, object]:
    """Graph-first with vector backfill (§6.A of the mejoras plan).

    Take the graph results first (ranked). If fewer than top_k items exist, fill
    the remaining slots with vector candidates not already present. Items
    already ranked by the graph retain their score plus a small structural
    bonus so they keep their lead over vector-only items.
    """

    records: list[dict[str, object]] = []
    seen_ids: set[str] = set()

    if not graph_results.empty:
        max_graph_score = float(graph_results["score"].astype(float).max()) if "score" in graph_results.columns else 1.0
        max_graph_score = max(max_graph_score, 1e-6)
        for record in graph_results.to_dict(orient="records"):
            article_id = str(record["article_id"])
            if article_id in seen_ids:
                continue
            seen_ids.add(article_id)
            score = float(record.get("score", 0.0)) + structural_bonus * max_graph_score
            records.append(
                {
                    **record,
                    "score": score,
                    "retrieval_sources": "graphrag",
                    "graphrag_rank": int(record.get("rank", 9_999)),
                    "vector_rank": None,
                }
            )

    backfill_needed = max(0, top_k - len(records))
    if backfill_needed and not vector_results.empty:
        for record in vector_results.to_dict(orient="records"):
            article_id = str(record["article_id"])
            if article_id in seen_ids:
                continue
            seen_ids.add(article_id)
            records.append(
                {
                    **record,
                    "score": float(record.get("score", 0.0)),
                    "retrieval_sources": "vector_baseline",
                    "vector_rank": int(record.get("rank", 9_999)),
                    "graphrag_rank": None,
                }
            )
            if len(records) - (len(records) - backfill_needed) >= backfill_needed:
                pass  # continue to preserve ordering
            if sum(1 for r in records if r.get("retrieval_sources") == "vector_baseline") >= backfill_needed:
                break

    if not records:
        return _empty_hybrid_result(
            strategy="graph_first_a",
            graph_boost=structural_bonus,
            vector_candidates=int(len(vector_results)),
            graph_candidates=int(len(graph_results)),
        )

    fused = pd.DataFrame.from_records(records)
    fused = fused.sort_values(
        by=["score", "article_id"],
        ascending=[False, True],
        kind="mergesort",
    ).head(top_k).reset_index(drop=True)
    fused["rank"] = range(1, len(fused) + 1)

    shared_candidates = int((fused["retrieval_sources"] == "graphrag").sum())
    return {
        "results": fused,
        "diagnostics": {
            "status": "ok",
            "strategy": "graph_first_a",
            "structural_bonus": structural_bonus,
            "graph_candidates_used": shared_candidates,
            "vector_backfill_used": int(len(fused) - shared_candidates),
            "vector_candidates": int(len(vector_results)),
            "graphrag_candidates": int(len(graph_results)),
        },
    }


def _empty_hybrid_result(**diagnostics) -> dict[str, object]:
    return {
        "results": pd.DataFrame(),
        "diagnostics": {"status": "ok", **diagnostics},
    }


def _build_false_negative_audit(
    *,
    query_terms: list[str],
    qids: list[str],
    resolved_labels: list[str],
    corpus: pd.DataFrame,
    excluded_article_ids: set[str],
    manual_aliases: dict[str, list[str]],
    audit_size: int,
) -> pd.DataFrame:
    entity_terms = _audit_entity_terms(qids, resolved_labels, manual_aliases)
    thematic_query_terms = _audit_query_terms(query_terms)
    if not entity_terms or not thematic_query_terms:
        return pd.DataFrame()

    candidates: list[dict[str, object]] = []
    for row in corpus.itertuples(index=False):
        article_id = str(row.article_id)
        if article_id in excluded_article_ids:
            continue
        text_norm = normalize_match_text(getattr(row, "text_for_embedding", "") or getattr(row, "title", ""))
        matched_entity_terms = [term for term in entity_terms if _contains_term(text_norm, term)]
        matched_query_terms = [term for term in thematic_query_terms if _contains_term(text_norm, term)]
        if not matched_entity_terms or not matched_query_terms:
            continue
        matched_terms = _unique_in_order(matched_entity_terms + matched_query_terms)
        candidates.append(
            {
                "article_id": article_id,
                "title": getattr(row, "title", None),
                "summary": getattr(row, "summary", None),
                "url": getattr(row, "url", None),
                "source_type": getattr(row, "source_type", None),
                "source": getattr(row, "source", None),
                "published_at": getattr(row, "published_at", None),
                "language": getattr(row, "language", None),
                "lexical_score": len(matched_terms),
                "matched_entity_terms": matched_entity_terms,
                "matched_query_terms": matched_query_terms,
                "matched_terms": matched_terms,
            }
        )

    if not candidates:
        return pd.DataFrame()

    audit = pd.DataFrame.from_records(candidates)
    audit = audit.sort_values(
        by=["lexical_score", "published_at", "article_id"],
        ascending=[False, False, True],
    ).head(audit_size)
    audit = audit.reset_index(drop=True)
    audit.insert(0, "rank", range(1, len(audit) + 1))
    return audit


def _audit_summary(audit_results: pd.DataFrame, query_judgments: dict[str, int]) -> dict[str, object]:
    if audit_results.empty:
        return {
            "audit_candidates": 0,
            "audit_judged": 0,
            "audit_relevant": 0,
            "status": "empty",
        }

    article_ids = audit_results["article_id"].astype(str).tolist()
    audit_judged = sum(article_id in query_judgments for article_id in article_ids)
    audit_relevant = sum(query_judgments.get(article_id, 0) >= 2 for article_id in article_ids)
    return {
        "audit_candidates": len(article_ids),
        "audit_judged": audit_judged,
        "audit_relevant": audit_relevant,
        "status": "computed" if query_judgments else "not_computed",
    }


def _lexical_terms(
    qids: list[str],
    resolved_labels: list[str],
    manual_aliases: dict[str, list[str]],
) -> list[str]:
    terms = [normalize_match_text(term) for term in resolved_labels]
    for qid in qids:
        for alias in manual_aliases.get(qid, []):
            terms.append(normalize_match_text(alias))
    return _unique_in_order([term for term in terms if term])


def _audit_entity_terms(
    qids: list[str],
    resolved_labels: list[str],
    manual_aliases: dict[str, list[str]],
) -> list[str]:
    return _lexical_terms(qids, resolved_labels, manual_aliases)


def _audit_query_terms(query_terms: list[str]) -> list[str]:
    normalized_terms = [normalize_match_text(term) for term in query_terms]
    return _unique_in_order(
        [
            term
            for term in normalized_terms
            if term and term not in GENERIC_AUDIT_QUERY_TERMS
        ]
    )


def _contains_term(text_norm: str, term: str) -> bool:
    if not text_norm or not term:
        return False
    normalized_text = f" {TEXT_TERM_BOUNDARY.sub(' ', text_norm.strip())} "
    normalized_term = f" {TEXT_TERM_BOUNDARY.sub(' ', term.strip())} "
    return normalized_term in normalized_text


def _unique_in_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def _flatten_alias_texts(alias_definitions: dict[str, list[dict[str, object]]]) -> dict[str, list[str]]:
    flattened: dict[str, list[str]] = {}
    for node_id, items in alias_definitions.items():
        flattened[str(node_id)] = [
            str(item.get("text")).strip()
            for item in items
            if str(item.get("text") or "").strip()
        ]
    return flattened


def _portfolio_alias_terms(
    qids: list[str],
    manual_aliases: dict[str, list[str]],
) -> list[str]:
    aliases: list[str] = []
    for qid in qids:
        aliases.extend(manual_aliases.get(str(qid), []))
    return _unique_in_order([normalize_match_text(alias) for alias in aliases if alias])


def _compute_graph_relation_ablation(
    *,
    queries,
    judgments: dict[str, dict[str, int]],
    graph_artifacts,
    corpus: pd.DataFrame,
    top_k: int,
    max_hops: int,
    relation_policy: RelationPolicy,
    bidirectional_property_ids: set[str],
    threshold: int,
    relation_ids: list[str] | None,
) -> dict[str, object]:
    if not judgments:
        return {
            "status": "not_computed",
            "reason": "no_relevance_judgments",
        }

    selected_relations = relation_ids or sorted(relation_policy.relations)
    base_allowed_relations = relation_policy.enabled_relation_ids()
    records: list[dict[str, object]] = []
    for relation_id in selected_relations:
        if relation_id not in relation_policy.relations:
            continue

        relation_only_scores = _relation_variant_scores(
            queries=queries,
            judgments=judgments,
            graph_artifacts=graph_artifacts,
            corpus=corpus,
            top_k=top_k,
            max_hops=max_hops,
            allowed_property_ids={relation_id},
            bidirectional_property_ids=bidirectional_property_ids,
            threshold=threshold,
            relation_policy=relation_policy,
        )
        without_relation_scores = None
        if relation_id in base_allowed_relations:
            without_relation_scores = _relation_variant_scores(
                queries=queries,
                judgments=judgments,
                graph_artifacts=graph_artifacts,
                corpus=corpus,
                top_k=top_k,
                max_hops=max_hops,
                allowed_property_ids=base_allowed_relations - {relation_id},
                bidirectional_property_ids=bidirectional_property_ids,
                threshold=threshold,
                relation_policy=relation_policy,
            )

        records.append(
            {
                "relation_id": relation_id,
                "enabled_in_base": relation_id in base_allowed_relations,
                "relation_only_mean_ndcg": relation_only_scores["mean_ndcg_at_k"],
                "relation_only_queries": relation_only_scores["queries"],
                "without_relation_mean_ndcg": (
                    without_relation_scores["mean_ndcg_at_k"] if without_relation_scores else None
                ),
                "without_relation_queries": (
                    without_relation_scores["queries"] if without_relation_scores else 0
                ),
            }
        )

    return {
        "status": "computed",
        "threshold": threshold,
        "relations": records,
    }


def _relation_variant_scores(
    *,
    queries,
    judgments: dict[str, dict[str, int]],
    graph_artifacts,
    corpus: pd.DataFrame,
    top_k: int,
    max_hops: int,
    allowed_property_ids: set[str],
    bidirectional_property_ids: set[str],
    threshold: int,
    relation_policy: RelationPolicy,
) -> dict[str, object]:
    ndcgs: list[float] = []
    computed_queries = 0
    relation_weights = {
        relation_id: rule.default_weight
        for relation_id, rule in relation_policy.relations.items()
        if relation_id in allowed_property_ids
    }
    for query in queries:
        query_judgments = judgments.get(query.query_id, {})
        if not query_judgments:
            continue
        _, _, results = search_graph(
            portfolio_items=query.qids,
            artifacts=graph_artifacts,
            corpus=corpus,
            max_hops=max_hops,
            top_k=top_k,
            include_seed_nodes=False,
            allowed_property_ids=allowed_property_ids,
            relation_weights=relation_weights,
            bidirectional_property_ids=bidirectional_property_ids,
            relation_policy=relation_policy,
            thematic_terms=query.query_terms,
        )
        metrics = compute_metrics(
            results["article_id"].tolist() if "article_id" in results else [],
            query_judgments,
            top_k,
            relevant_threshold=threshold,
        )
        if metrics.get("status") != "computed":
            continue
        ndcgs.append(float(metrics["ndcg_at_k"]))
        computed_queries += 1

    mean_ndcg = float(sum(ndcgs) / len(ndcgs)) if ndcgs else 0.0
    return {
        "queries": computed_queries,
        "mean_ndcg_at_k": mean_ndcg,
    }


if __name__ == "__main__":
    raise SystemExit(main())
