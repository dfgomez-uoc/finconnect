#!/usr/bin/env python3
"""Run the FinConnect local review UI.

The app is intentionally lightweight and local-first. It serves a single page
for trying saved or manual queries, comparing vector baseline vs GraphRAG, and
inspecting the graph expansion used by GraphRAG.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from wsgiref.simple_server import make_server


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.ui.local_review_app import LocalReviewUIConfig, create_local_review_app
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    ENTITY_ALIASES_JSON,
    EVAL_QUERIES_JSON,
    GRAPH_EDGES_CSV,
    GRAPH_ENTITY_EMBEDDINGS_CSV,
    GRAPH_ENTITY_EMBEDDINGS_NPY,
    GRAPH_NODES_CSV,
    GRAPH_RELATION_EMBEDDINGS_CSV,
    GRAPH_RELATION_EMBEDDINGS_NPY,
    GRAPHRAG_QA_CONFIG_JSON,
    NORMALIZED_CORPUS_CSV,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the local FinConnect review UI for baseline vs GraphRAG (canonical current pipeline)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind address for the local server.")
    parser.add_argument("--port", type=int, default=8765, help="Port for the local server.")
    parser.add_argument(
        "--queries",
        default=EVAL_QUERIES_JSON,
        help="Saved queries JSON.",
    )
    parser.add_argument(
        "--vectors",
        default=EMBEDDINGS_FASTEMBED_NPY,
        help="Vector matrix path.",
    )
    parser.add_argument(
        "--metadata",
        default=EMBEDDINGS_FASTEMBED_METADATA_CSV,
        help="Vector metadata CSV.",
    )
    parser.add_argument(
        "--manifest",
        default=EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
        help="Embedding manifest JSON.",
    )
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV, help="Graph nodes CSV.")
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV, help="Graph edges CSV.")
    parser.add_argument(
        "--article-entities",
        default=ARTICLE_ENTITIES_CSV,
        help="Article-entity CSV.",
    )
    parser.add_argument(
        "--corpus",
        default=NORMALIZED_CORPUS_CSV,
        help="Normalized corpus CSV.",
    )
    parser.add_argument(
        "--aliases-config",
        default=ENTITY_ALIASES_JSON,
        help="Optional manual alias config used to infer portfolio QIDs from names.",
    )
    parser.add_argument(
        "--provider",
        default="fastembed",
        choices=["debug-hash", "fastembed"],
        help="Embedding provider for vector queries.",
    )
    parser.add_argument(
        "--debug-dimension",
        type=int,
        default=64,
        help="Vector size for the debug-hash provider.",
    )
    parser.add_argument(
        "--vector-top-k",
        type=int,
        default=5,
        help="Default top-k for the vector baseline form field.",
    )
    parser.add_argument(
        "--graph-top-k",
        type=int,
        default=10,
        help="Default top-k for the GraphRAG form field.",
    )
    parser.add_argument(
        "--max-hops",
        type=int,
        default=3,
        help="Default max hops for the GraphRAG form field.",
    )
    parser.add_argument(
        "--news-summarizer",
        default="off",
        choices=["off", "anthropic", "google"],
        help=(
            "Per-query news summariser shown in the UI. 'off' disables it; "
            "'anthropic' / 'google' enable it through the matching provider "
            "(require ANTHROPIC_API_KEY or GOOGLE_API_KEY)."
        ),
    )
    parser.add_argument(
        "--llm-provider",
        default="anthropic",
        choices=["anthropic", "google"],
        help=(
            "LLM provider used by the UI's qualitative synthesis demo "
            "(separate from --news-summarizer). Defaults to Anthropic."
        ),
    )
    parser.add_argument(
        "--relation-vectors",
        default=GRAPH_RELATION_EMBEDDINGS_NPY,
        help="Relation embeddings .npy for graphrag_qa.",
    )
    parser.add_argument(
        "--relation-metadata",
        default=GRAPH_RELATION_EMBEDDINGS_CSV,
        help="Relation embeddings metadata CSV for graphrag_qa.",
    )
    parser.add_argument(
        "--entity-vectors",
        default=GRAPH_ENTITY_EMBEDDINGS_NPY,
        help="Entity embeddings .npy for graphrag_qa.",
    )
    parser.add_argument(
        "--entity-metadata",
        default=GRAPH_ENTITY_EMBEDDINGS_CSV,
        help="Entity embeddings metadata CSV for graphrag_qa.",
    )
    parser.add_argument(
        "--qa-config",
        default=GRAPHRAG_QA_CONFIG_JSON,
        help="Locked graphrag_qa hyperparameters JSON.",
    )
    parser.add_argument(
        "--no-graphrag-qa",
        dest="enable_graphrag_qa",
        action="store_false",
        default=True,
        help="Disable the query-aware retriever in the UI (falls back to structural graphrag).",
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

    config = LocalReviewUIConfig(
        queries_path=Path(args.queries),
        vectors_path=Path(args.vectors),
        metadata_path=Path(args.metadata),
        manifest_path=Path(args.manifest),
        nodes_path=Path(args.nodes),
        edges_path=Path(args.edges),
        article_entities_path=Path(args.article_entities),
        corpus_path=Path(args.corpus),
        aliases_path=Path(args.aliases_config),
        provider_name=args.provider,
        debug_dimension=args.debug_dimension,
        default_vector_top_k=args.vector_top_k,
        default_graph_top_k=args.graph_top_k,
        default_max_hops=args.max_hops,
        news_summarizer_name=args.news_summarizer,
        llm_provider=args.llm_provider,
        relation_vectors_path=Path(args.relation_vectors) if args.enable_graphrag_qa else None,
        relation_metadata_path=Path(args.relation_metadata) if args.enable_graphrag_qa else None,
        entity_vectors_path=Path(args.entity_vectors) if args.enable_graphrag_qa else None,
        entity_metadata_path=Path(args.entity_metadata) if args.enable_graphrag_qa else None,
        qa_config_path=Path(args.qa_config) if args.enable_graphrag_qa else None,
        storage=args.storage,
    )
    app = create_local_review_app(config)

    with make_server(args.host, args.port, app) as server:
        print(f"Local review UI listening on http://{args.host}:{args.port}")
        print("Press Ctrl+C to stop the server.")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nServer stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
