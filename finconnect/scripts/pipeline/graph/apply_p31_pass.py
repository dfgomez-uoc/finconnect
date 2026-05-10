#!/usr/bin/env python3
"""Apply the Wave-D second-pass P31 resolution to an existing nodes.csv.

The first SPARQL extraction (`build_wikidata_subgraph.py`) only populates
`wdt:P31` for source nodes (`?empresa`); discovered neighbors that appear
only as `?valor` end up without a P31 statement and therefore default to
`node_family=unknown`. This script closes that gap on an already-built
graph by:

1. reading `nodes.csv`,
2. selecting entity rows whose `node_family` is empty or "unknown",
3. fetching `wdt:P31` in batched `VALUES` queries,
4. resolving each P31 target to a family via the project-wide P279* cache
   (`data/grafo/cache/p31_family_resolution.json`),
5. writing `nodes.csv` back in place with the updated `node_family` column.

The script defaults to the canonical artifact paths (`data/grafo/nodes.csv`
and the canonical cache) so it can be run against the production graph
without going through the full pipeline rebuild.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd  # noqa: E402

from finconnect.graph.wikidata import (  # noqa: E402
    DEFAULT_P31_FAMILY_CACHE_PATH,
    INTER_QUERY_PAUSE_SECONDS,
    apply_p31_pass,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--nodes",
        default=str(REPO_ROOT / "data" / "grafo" / "nodes.csv"),
        help="Path to nodes.csv to update in place.",
    )
    parser.add_argument(
        "--cache",
        default=str(DEFAULT_P31_FAMILY_CACHE_PATH),
        help="Path to the P31->family JSON cache.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="QIDs per SPARQL VALUES clause (default: 50).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=INTER_QUERY_PAUSE_SECONDS,
        help="Seconds to wait between batched P31 fetches and per-target P279* lookups.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the pass but do not overwrite nodes.csv (prints stats only).",
    )
    return parser


def _summarize_family(nodes: pd.DataFrame) -> Counter[str]:
    if "node_family" not in nodes.columns:
        return Counter()
    return Counter(nodes["node_family"].astype(str).fillna("").tolist())


def main() -> int:
    args = build_argument_parser().parse_args()
    nodes_path = Path(args.nodes)
    if not nodes_path.exists():
        print(f"[p31-pass] nodes.csv not found at {nodes_path}", flush=True)
        return 1

    nodes = pd.read_csv(nodes_path)
    before = _summarize_family(nodes)
    print(
        f"[p31-pass] before: {len(nodes)} rows, "
        f"node_family counts = {dict(before.most_common())}",
        flush=True,
    )

    updated, stats = apply_p31_pass(
        nodes,
        batch_size=args.batch_size,
        cache_path=Path(args.cache),
        pause_seconds=args.pause,
    )

    after = _summarize_family(updated)
    print(
        f"[p31-pass] candidates={stats['candidates']}, "
        f"p31_returned={stats['p31_returned']}, "
        f"resolved={stats['resolved']}, "
        f"still_unknown={stats['still_unknown']}",
        flush=True,
    )
    print(
        f"[p31-pass] after: node_family counts = {dict(after.most_common())}",
        flush=True,
    )

    if args.dry_run:
        print("[p31-pass] --dry-run set; nodes.csv not written.", flush=True)
        return 0

    updated.to_csv(nodes_path, index=False)
    print(f"[p31-pass] wrote updated nodes.csv -> {nodes_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
