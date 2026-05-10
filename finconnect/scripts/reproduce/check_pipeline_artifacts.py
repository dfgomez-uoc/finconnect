#!/usr/bin/env python3
"""Validate FinConnect pipeline artifacts before evaluation or migration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.pipeline_health import run_pipeline_health_check
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    EVAL_QUERIES_JSON,
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
    NORMALIZED_CORPUS_CSV,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run schema and consistency checks over the FinConnect canonical current pipeline."
    )
    parser.add_argument(
        "--corpus",
        default=NORMALIZED_CORPUS_CSV,
        help="Normalized corpus CSV for the canonical current pipeline.",
    )
    parser.add_argument(
        "--nodes",
        default=GRAPH_NODES_CSV,
        help="Graph nodes CSV for the canonical current pipeline.",
    )
    parser.add_argument(
        "--edges",
        default=GRAPH_EDGES_CSV,
        help="Graph edges CSV for the canonical current pipeline.",
    )
    parser.add_argument(
        "--article-entities",
        default=ARTICLE_ENTITIES_CSV,
        help="Article-entity links CSV for the canonical current pipeline.",
    )
    parser.add_argument(
        "--vectors",
        default=EMBEDDINGS_FASTEMBED_NPY,
        help="Embedding matrix path for the canonical current pipeline.",
    )
    parser.add_argument(
        "--metadata",
        default=EMBEDDINGS_FASTEMBED_METADATA_CSV,
        help="Embedding metadata CSV for the canonical current pipeline.",
    )
    parser.add_argument(
        "--manifest",
        default=EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
        help="Embedding manifest JSON for the canonical current pipeline.",
    )
    parser.add_argument(
        "--queries",
        default=EVAL_QUERIES_JSON,
        help="Evaluation queries JSON for the canonical current pipeline.",
    )
    parser.add_argument(
        "--skip-provider-import-check",
        action="store_true",
        help="Skip checking whether the embedding provider package is importable.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    result = run_pipeline_health_check(
        corpus_path=Path(args.corpus),
        nodes_path=Path(args.nodes),
        edges_path=Path(args.edges),
        article_entities_path=Path(args.article_entities),
        vectors_path=Path(args.vectors),
        metadata_path=Path(args.metadata),
        manifest_path=Path(args.manifest),
        queries_path=Path(args.queries),
        check_provider_import=not args.skip_provider_import_check,
    )
    print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    return 0 if result.status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
