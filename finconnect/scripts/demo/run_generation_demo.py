#!/usr/bin/env python3
"""Generate the manuscript's qualitative synthesis examples (Workstream C).

For each of the five non-semi query archetypes documented in the
implementation plan, run every enabled retriever (``graphrag_qa``,
``vector_baseline``, ``bm25_baseline``) to obtain the top-k retrieved
articles, hand them to the locked Haiku synthesis prompt, and persist the
synthesis text plus the (seed → relation → entity → article) path table
(non-empty only for graphrag_qa).

Output: ``data/conjunto_evaluacion/generation_demo.json``.

Output schema (per example)::

    {
        "consulta_id": ..., "name": ..., "qids": [...],
        "query_text": ..., "top_k": ...,
        "runs": [
            {"retriever_name": "graphrag_qa",     "retrieved": [...], "synthesis": {...}},
            {"retriever_name": "vector_baseline", "retrieved": [...], "synthesis": {...}},
            {"retriever_name": "bm25_baseline",   "retrieved": [...], "synthesis": {...}},
        ],
    }

The earlier flat shape (top-level ``retrieved``/``synthesis``) is gone;
consumers should iterate ``runs``. ``synthesize_for_query`` is fully
retriever-agnostic, so the demo doubles as evidence that the generation
layer is reusable across the textual-RAG and GraphRAG pipelines (the
GraphRAG-only demo was an editorial choice, not an architectural limit).

The synthesis layer is **not** evaluated; this script exists to demonstrate
end-to-end pipeline composition for the manuscript's qualitative section.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.providers import build_provider
from finconnect.evaluation.retrieval_report import load_evaluation_queries
from finconnect.llm.clients import DEFAULT_MODELS, SUPPORTED_PROVIDERS
from finconnect.llm.news_summarizer import synthesize_for_query
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    BM25_INDEX_PATH,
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
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
    build_article_embedding_index,
    load_graph_embedding_index,
    search_graph_qa,
)
from finconnect.retrieval.graphrag_search import load_csv_graph_backend
from finconnect.retrieval.lexical_search import (
    build_bm25_index,
    load_bm25_index,
    search_bm25,
)
from finconnect.retrieval.relation_policy import load_relation_policy
from finconnect.retrieval.vector_search import (
    VectorIndex,
    enrich_results_with_corpus,
    load_vector_index,
    search_index,
)


DEFAULT_OUTPUT = "data/conjunto_evaluacion/generation_demo.json"
DEFAULT_QUERY_IDS = [
    # One per query archetype, mapped to existing non-semi consulta_ids.
    "nonsemi_apple_tariff_china_supply",        # supply-chain / tariffs
    "nonsemi_iran_oil_majors_supply",           # geopolitics / regulatory
    "nonsemi_hyperscaler_capex_gpu",            # competitor / capex theme
    "nonsemi_microsoft_q_earnings_bm25_control",  # earnings (direct competitor)
    "nonsemi_openai_microsoft_partnership",     # partnership / supplier-customer
]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", default=EVAL_QUERIES_JSON)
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
    parser.add_argument("--qa-config", default=GRAPHRAG_QA_CONFIG_JSON)
    parser.add_argument("--relation-policy-config", default=GRAPH_RELATION_POLICY_JSON)
    parser.add_argument("--bm25-index", default=BM25_INDEX_PATH,
                        help="Pickled BM25 index. Built on the fly from the "
                        "normalized corpus if the file is missing.")
    parser.add_argument("--query-ids", nargs="*", default=None,
                        help="Override the consulta_ids included in the demo. "
                        "Defaults to the first 5 non-semi queries.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--retrievers",
        nargs="+",
        default=["graphrag_qa", "vector_baseline", "bm25_baseline"],
        choices=["graphrag_qa", "vector_baseline", "bm25_baseline"],
        help="Retrievers to run per query (each contributes one entry to runs[]).",
    )
    parser.add_argument(
        "--llm-provider",
        default="anthropic",
        choices=list(SUPPORTED_PROVIDERS),
        help="LLM provider used to generate the synthesis text.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Override the provider's default model. "
            f"Defaults: {DEFAULT_MODELS}."
        ),
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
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
    if args.query_ids:
        wanted = set(args.query_ids)
        selected = [q for q in queries if q.query_id in wanted]
    else:
        selected = queries[:5]

    if not selected:
        raise SystemExit("No queries matched the requested query-ids.")

    relation_policy = load_relation_policy(Path(args.relation_policy_config))
    qa_config = _load_qa_config(Path(args.qa_config))

    requested = list(dict.fromkeys(args.retrievers))
    provider = build_provider("fastembed")

    article_vector_index = load_vector_index(
        vectors_path=Path(args.vectors),
        metadata_path=Path(args.metadata),
        manifest_path=Path(args.manifest),
    )

    artifacts = (
        _build_artifacts(args, article_vector_index)
        if "graphrag_qa" in requested
        else None
    )
    bidirectional = (
        relation_policy.bidirectional_relation_ids() if artifacts is not None else set()
    )
    bm25_index = _load_or_build_bm25(args, corpus) if "bm25_baseline" in requested else None

    examples: list[dict[str, object]] = []
    for query in selected:
        runs: list[dict[str, object]] = []
        for retriever_name in requested:
            retrieved_docs = _retrieve(
                retriever_name=retriever_name,
                query=query,
                top_k=args.top_k,
                corpus=corpus,
                provider=provider,
                vector_index=article_vector_index,
                bm25_index=bm25_index,
                qa_artifacts=artifacts,
                qa_config=qa_config,
                relation_policy=relation_policy,
                bidirectional=bidirectional,
            )
            synthesis = synthesize_for_query(
                query=query.query_text,
                retrieved_docs=retrieved_docs,
                retriever_name=retriever_name,
                provider=args.llm_provider,
                model=args.model,
            )
            runs.append(
                {
                    "retriever_name": retriever_name,
                    "retrieved": [
                        {
                            "rank": int(doc.get("rank", 0)),
                            "article_id": str(doc.get("article_id", "")),
                            "title": doc.get("title"),
                            "summary": doc.get("summary"),
                            "url": doc.get("url"),
                            "score": float(doc.get("score", 0.0)),
                        }
                        for doc in retrieved_docs
                    ],
                    "synthesis": synthesis.to_dict(),
                }
            )
        examples.append(
            {
                "consulta_id": query.query_id,
                "name": query.name,
                "qids": query.qids,
                "query_text": query.query_text,
                "top_k": args.top_k,
                "runs": runs,
            }
        )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(examples, indent=2))
    resolved_model = args.model or DEFAULT_MODELS[args.llm_provider]
    print(
        json.dumps(
            {
                "examples": len(examples),
                "provider": args.llm_provider,
                "model": resolved_model,
                "output": str(output_path),
            },
            indent=2,
        )
    )
    return 0


def _build_artifacts(
    args: argparse.Namespace, article_vector_index: VectorIndex
) -> GraphRAGQAArtifacts:
    backend = load_csv_graph_backend(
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
    article_index = build_article_embedding_index(
        vectors=article_vector_index.vectors,
        metadata=article_vector_index.metadata,
    )
    return GraphRAGQAArtifacts(
        graph=backend,
        relation_index=relation_index,
        entity_index=entity_index,
        article_index=article_index,
    )


def _load_or_build_bm25(args: argparse.Namespace, corpus: pd.DataFrame):
    index_path = Path(args.bm25_index)
    if index_path.exists():
        return load_bm25_index(index_path)
    bm25_corpus = pd.read_csv(
        Path(args.corpus), usecols=["article_id", "text_for_embedding"]
    )
    return build_bm25_index(bm25_corpus)


def _retrieve(
    *,
    retriever_name: str,
    query,
    top_k: int,
    corpus: pd.DataFrame,
    provider,
    vector_index: VectorIndex,
    bm25_index,
    qa_artifacts: GraphRAGQAArtifacts | None,
    qa_config: GraphRAGQAConfig,
    relation_policy,
    bidirectional,
) -> list[dict[str, object]]:
    if retriever_name == "graphrag_qa":
        if qa_artifacts is None:
            raise SystemExit("graphrag_qa requested but artifacts were not loaded.")
        response = search_graph_qa(
            portfolio_items=query.qids,
            query_text=query.query_text,
            artifacts=qa_artifacts,
            provider=provider,
            corpus=corpus,
            relation_policy=relation_policy,
            bidirectional_property_ids=bidirectional,
            config=qa_config,
            top_k=top_k,
        )
        results_df = response["results"]
        return results_df.to_dict(orient="records") if not results_df.empty else []

    if retriever_name == "vector_baseline":
        results = search_index(
            query_text=query.query_text,
            index=vector_index,
            provider=provider,
            top_k=top_k,
        )
        enriched = enrich_results_with_corpus(results, corpus)
        return enriched.to_dict(orient="records") if not enriched.empty else []

    if retriever_name == "bm25_baseline":
        if bm25_index is None:
            raise SystemExit("bm25_baseline requested but BM25 index is unavailable.")
        ranked = search_bm25(
            query_text=query.query_text,
            index=bm25_index,
            top_k=top_k,
        )
        enriched = enrich_results_with_corpus(ranked, corpus)
        return enriched.to_dict(orient="records") if not enriched.empty else []

    raise ValueError(f"Unknown retriever: {retriever_name}")


def _load_qa_config(path: Path) -> GraphRAGQAConfig:
    if not path.exists():
        raise SystemExit(
            f"qa config not found at {path}. Run tune_graphrag_qa.py first."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return GraphRAGQAConfig(
        n_edge=int(payload.get("n_edge", 5)),
        k_hop=int(payload.get("k_hop", 2)),
        alpha=float(payload.get("alpha", 0.5)),
        beta=float(payload.get("beta", 0.2)),
        gamma=float(payload.get("gamma", 0.3)),
        structural_decay=float(payload.get("structural_decay", 0.5)),
        aggregation=str(payload.get("aggregation", "logsumexp")),
        entity_score_normalization=str(
            payload.get("entity_score_normalization", "none")
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
