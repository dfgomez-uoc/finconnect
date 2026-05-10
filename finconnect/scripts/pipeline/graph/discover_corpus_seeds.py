#!/usr/bin/env python3
"""Discover NER-derived corpus seeds and resolve them to Wikidata QIDs.

Step 0 of the graph build pipeline: scan the normalized corpus, surface
capitalized entity candidates, resolve them against Wikidata, and write
``wikidata_resolution.csv`` plus diagnostic reports under the seeds dir.
The output is consumed by ``build_corpus_graph.py``.

Examples:
    python3 finconnect/scripts/pipeline/graph/discover_corpus_seeds.py
    python3 finconnect/scripts/pipeline/graph/discover_corpus_seeds.py --top-n 75 --use-wikidata-search
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.corpus_first import (  # noqa: E402
    build_seed_config,
    discover_corpus_entities,
    resolve_candidates_to_wikidata,
    summarize_graph_expansion,
    write_corpus_first_outputs,
)
from finconnect.graph.wikidata import PROPERTY_CATALOG  # noqa: E402
from finconnect.pipeline_defaults import (  # noqa: E402
    ARTICLE_ENTITIES_CSV,
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
    NORMALIZED_CORPUS_CSV,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build corpus-first entity discovery, Wikidata resolution, and expansion reports (experimental helper)."
    )
    parser.add_argument("--corpus", default=NORMALIZED_CORPUS_CSV)
    parser.add_argument("--article-entities", default=ARTICLE_ENTITIES_CSV)
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV)
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV)
    parser.add_argument("--output-dir", default="data/grafo/seeds")
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument(
        "--use-wikidata-search",
        action="store_true",
        help="Call the live Wikidata search API for candidates without local QID hints.",
    )
    parser.add_argument("--wikidata-search-limit", type=int, default=5)
    parser.add_argument(
        "--property-ids",
        nargs="*",
        default=None,
        help="Wikidata direct property IDs to include in the generated seed config.",
    )
    parser.add_argument(
        "--expansion-mode",
        choices=["seed-neighborhood", "industry-peers"],
        default="seed-neighborhood",
    )
    parser.add_argument("--industry-peer-limit", type=int, default=200)
    parser.add_argument("--industry-min-seed-count", type=int, default=1)
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    corpus = pd.read_csv(Path(args.corpus))
    article_entities = _read_optional_csv(Path(args.article_entities))
    nodes = _read_optional_csv(Path(args.nodes))
    edges = _read_optional_csv(Path(args.edges))

    candidates = discover_corpus_entities(
        corpus,
        article_entities=article_entities,
        top_n=args.top_n,
    )
    resolutions = resolve_candidates_to_wikidata(
        candidates,
        nodes=nodes,
        use_wikidata_search=args.use_wikidata_search,
        search_limit=args.wikidata_search_limit,
    )
    seed_config = build_seed_config(
        resolutions,
        property_ids=args.property_ids or list(PROPERTY_CATALOG.keys()),
        expansion_mode=args.expansion_mode,
        industry_peer_limit=args.industry_peer_limit,
        industry_min_seed_count=args.industry_min_seed_count,
    )
    expansion_report = summarize_graph_expansion(
        nodes if nodes is not None else pd.DataFrame(columns=["node_id"]),
        edges if edges is not None else pd.DataFrame(columns=["source_id", "target_id", "property_id"]),
        seed_qids=seed_config["seed_qids"],
    )
    expansion_report["mode"] = "existing_graph_coverage"
    expansion_report["note"] = (
        "This summarizes coverage of resolved corpus-first seeds in the existing graph. "
        "Use the generated wikidata_seed_config.json with build_wikidata_subgraph.py "
        "to materialize a fresh Wikidata expansion."
    )

    outputs = write_corpus_first_outputs(
        output_dir=Path(args.output_dir),
        candidates=candidates,
        resolutions=resolutions,
        expansion_report=expansion_report,
        seed_config=seed_config,
    )

    summary = {
        "corpus_rows": int(len(corpus)),
        "candidates": int(len(candidates)),
        "resolved_status_counts": (
            resolutions["resolution_status"].value_counts().to_dict() if not resolutions.empty else {}
        ),
        "seed_qids": int(len(seed_config["seed_qids"])),
        "outputs": outputs,
        "fresh_expansion_command": (
            "python3 finconnect/scripts/pipeline/graph/build_wikidata_subgraph.py "
            f"--config {outputs['seed_config']} "
            f"--output-dir {Path(args.output_dir) / 'wikidata_subgraph'} "
            f"--raw-output {Path(args.output_dir) / 'raw' / 'wikidata_subgraph_raw.csv'}"
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _read_optional_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


if __name__ == "__main__":
    raise SystemExit(main())
