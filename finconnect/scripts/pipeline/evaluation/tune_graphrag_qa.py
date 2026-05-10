#!/usr/bin/env python3
"""Grid-search hyperparameters for the query-aware GraphRAG retriever.

Tunes ``graphrag_qa`` strictly on the semi benchmark and freezes the winning
configuration to ``finconnect/configs/graphrag_qa_config.json``. The grid is
deliberately small (18 configurations) per the implementation plan; tuning on
non-semi is forbidden.

For each configuration the script computes mean nDCG@10 at relevance
threshold 2 against the existing semi judgments. Pool bias depresses absolute
numbers, but the **relative** ranking of configurations is what determines the
winner; a separate re-pooling step (Workstream B) addresses the absolute level.
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.providers import build_provider
from finconnect.evaluation.retrieval_report import (
    compute_metrics,
    load_evaluation_queries,
    load_relevance_judgments,
)
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    EVAL_JUDGMENTS_JSON,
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
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
    build_article_embedding_index,
    load_graph_embedding_index,
    search_graph_qa,
)
from finconnect.retrieval.graphrag_search import load_csv_graph_backend
from finconnect.retrieval.relation_policy import load_relation_policy
from finconnect.retrieval.vector_search import load_vector_index


# Session 04 (hub-bias normalization) narrows the structural grid to the
# winners of the previous tune (n_edge=3, k_hop=2) plus the locked-v1 weights
# and the heavier-gamma alternative that came second. The new axis is
# ``entity_score_normalization``: the goal of this sweep is to compare the
# three normalization modes head-to-head with everything else fixed.
N_EDGE_GRID = [3]
WEIGHT_GRID = [
    (0.4, 0.1, 0.5),  # currently locked (graphrag-qa-locked-v1)
    (0.2, 0.2, 0.6),  # heavier-gamma alternative
]
K_HOP_GRID = [2]
ENTITY_SCORE_NORMALIZATION_GRID = ["none", "sqrt_degree", "log_idf"]
DEFAULT_HEADLINE_THRESHOLD = 2
DEFAULT_TOP_K = 10


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grid-search graphrag_qa hyperparameters on the semi benchmark.",
    )
    parser.add_argument("--queries", default=EVAL_QUERIES_JSON)
    parser.add_argument("--judgments", default=EVAL_JUDGMENTS_JSON)
    parser.add_argument("--corpus", default=NORMALIZED_CORPUS_CSV)
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV)
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV)
    parser.add_argument("--article-entities", default=ARTICLE_ENTITIES_CSV)
    parser.add_argument("--vectors", default=EMBEDDINGS_FASTEMBED_NPY)
    parser.add_argument("--metadata", default=EMBEDDINGS_FASTEMBED_METADATA_CSV)
    parser.add_argument("--manifest", default=EMBEDDINGS_FASTEMBED_MANIFEST_JSON)
    parser.add_argument("--relation-vectors", default=GRAPH_RELATION_EMBEDDINGS_NPY)
    parser.add_argument("--relation-metadata", default=GRAPH_RELATION_EMBEDDINGS_CSV)
    parser.add_argument("--entity-vectors", default=GRAPH_ENTITY_EMBEDDINGS_NPY)
    parser.add_argument("--entity-metadata", default=GRAPH_ENTITY_EMBEDDINGS_CSV)
    parser.add_argument("--relation-policy-config", default=GRAPH_RELATION_POLICY_JSON)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--threshold", type=int, default=DEFAULT_HEADLINE_THRESHOLD)
    parser.add_argument(
        "--output-config",
        default=GRAPHRAG_QA_CONFIG_JSON,
        help="Where the locked configuration is written.",
    )
    parser.add_argument(
        "--output-grid",
        default="data/conjunto_evaluacion/reportes/graphrag_qa_grid.json",
        help="Detailed grid results for the manuscript audit trail.",
    )
    parser.add_argument(
        "--no-write-config",
        action="store_true",
        help=(
            "Skip overwriting the locked qa config. Useful for grid sweeps "
            "(e.g. the hub-bias normalization sweep in session 04) where the "
            "decision to bump the locked policy is taken manually after the "
            "report is read, not automatically by argmax."
        ),
    )
    parser.add_argument(
        "--storage",
        choices=["csv", "neo4j"],
        default="neo4j",
        help=(
            "Where to read graph + embedding artifacts from. 'neo4j' (default) "
            "reads them from the running Neo4j instance. 'csv' falls back to "
            "the canonical files under data/."
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    nodes = pd.read_csv(Path(args.nodes))
    corpus = pd.read_csv(
        Path(args.corpus),
        usecols=[
            "article_id",
            "title",
            "summary",
            "url",
            "source_type",
            "source",
            "published_at",
            "language",
        ],
    )
    queries = load_evaluation_queries(Path(args.queries), nodes)
    judgments = load_relevance_judgments(Path(args.judgments))
    if not judgments:
        raise SystemExit("Tuning requires relevance judgments.")
    relation_policy = load_relation_policy(Path(args.relation_policy_config))

    if args.storage == "neo4j":
        from finconnect.storage.neo4j_backend import (
            Neo4jGraphArtifacts,
            load_neo4j_embedding_index,
            load_neo4j_vector_index,
        )
        from finconnect.storage.neo4j_client import build_driver

        driver = build_driver()
        graph = Neo4jGraphArtifacts(driver)
        relation_index = load_neo4j_embedding_index(
            driver=driver, label="Relation", key_property="relation_id"
        )
        entity_index = load_neo4j_embedding_index(
            driver=driver, label="Entity", key_property="node_id"
        )
        article_vector_index = load_neo4j_vector_index(driver=driver)
    else:
        graph = load_csv_graph_backend(
            nodes_path=Path(args.nodes),
            edges_path=Path(args.edges),
            article_entities_path=Path(args.article_entities),
        )
        relation_index = load_graph_embedding_index(
            Path(args.relation_vectors),
            Path(args.relation_metadata),
            key_column="relation_id",
        )
        entity_index = load_graph_embedding_index(
            Path(args.entity_vectors),
            Path(args.entity_metadata),
            key_column="node_id",
        )
        article_vector_index = load_vector_index(
            vectors_path=Path(args.vectors),
            metadata_path=Path(args.metadata),
            manifest_path=Path(args.manifest),
        )
    article_index = build_article_embedding_index(
        vectors=article_vector_index.vectors,
        metadata=article_vector_index.metadata,
    )
    artifacts = GraphRAGQAArtifacts(
        graph=graph,
        relation_index=relation_index,
        entity_index=entity_index,
        article_index=article_index,
    )
    provider = build_provider("fastembed")
    bidirectional = relation_policy.bidirectional_relation_ids()

    grid_results: list[dict[str, object]] = []
    for n_edge, weights, k_hop, normalization in product(
        N_EDGE_GRID, WEIGHT_GRID, K_HOP_GRID, ENTITY_SCORE_NORMALIZATION_GRID
    ):
        alpha, beta, gamma = weights
        config = GraphRAGQAConfig(
            n_edge=n_edge,
            k_hop=k_hop,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            entity_score_normalization=normalization,
        )
        ndcgs: list[float] = []
        recalls: list[float] = []
        unjudged_totals = 0
        computed = 0
        for query in queries:
            query_judgments = judgments.get(query.query_id, {})
            if not query_judgments:
                continue
            response = search_graph_qa(
                portfolio_items=query.qids,
                query_text=query.query_text,
                artifacts=artifacts,
                provider=provider,
                corpus=corpus,
                relation_policy=relation_policy,
                bidirectional_property_ids=bidirectional,
                config=config,
                top_k=args.top_k,
            )
            article_ids = (
                response["results"]["article_id"].tolist()
                if "article_id" in response["results"]
                else []
            )
            metrics = compute_metrics(
                article_ids,
                query_judgments,
                args.top_k,
                relevant_threshold=args.threshold,
            )
            if metrics.get("status") != "computed":
                continue
            ndcgs.append(float(metrics["ndcg_at_k"]))
            recalls.append(float(metrics["recall_at_k"]))
            unjudged_totals += int(metrics.get("unjudged_at_k", 0))
            computed += 1
        if not ndcgs:
            continue
        mean_ndcg = sum(ndcgs) / len(ndcgs)
        mean_recall = sum(recalls) / len(recalls)
        grid_results.append(
            {
                "config": config.to_dict(),
                "mean_ndcg_at_k": mean_ndcg,
                "mean_recall_at_k": mean_recall,
                "unjudged_at_k_total": unjudged_totals,
                "mean_unjudged_at_k": float(unjudged_totals) / float(computed)
                if computed
                else 0.0,
                "computed_queries": computed,
            }
        )
        print(
            f"  n_edge={n_edge} k_hop={k_hop} a={alpha} b={beta} g={gamma} "
            f"norm={normalization}  "
            f"nDCG@{args.top_k}={mean_ndcg:.4f} Recall@{args.top_k}={mean_recall:.4f} "
            f"unjudged@{args.top_k}={unjudged_totals} (n={computed})",
            flush=True,
        )

    if not grid_results:
        raise SystemExit("Grid search produced no results.")

    grid_results.sort(key=lambda row: float(row["mean_ndcg_at_k"]), reverse=True)
    best = grid_results[0]
    locked_config = {**best["config"], "policy_id": "graphrag-qa-locked-v1"}

    output_grid_path = Path(args.output_grid)
    output_grid_path.parent.mkdir(parents=True, exist_ok=True)
    output_grid_path.write_text(
        json.dumps(
            {
                "threshold": args.threshold,
                "top_k": args.top_k,
                "queries_total": len(queries),
                "grid": grid_results,
                "best": best,
            },
            indent=2,
        )
    )

    print("\n=== best ===")
    print(json.dumps(best, indent=2))
    print(f"Grid results  -> {output_grid_path}")

    if args.no_write_config:
        print("Locked config not written (--no-write-config).")
        return 0

    output_config_path = Path(args.output_config)
    output_config_path.parent.mkdir(parents=True, exist_ok=True)
    output_config_path.write_text(json.dumps(locked_config, indent=2))
    print(f"Locked config -> {output_config_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
