#!/usr/bin/env python3
"""Export a blind annotation queue to a review-friendly CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.pool import build_blind_review_rows


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a blind annotation queue to a human review CSV (annotation helper)."
    )
    parser.add_argument(
        "--blind-queue",
        required=True,
        help="Blind annotation queue JSON (produced by build_evaluation_pool.py).",
    )
    parser.add_argument(
        "--queries",
        default="data/conjunto_evaluacion/consultas.json",
        help="Query definitions JSON used to expand portfolio context in the review CSV.",
    )
    parser.add_argument(
        "--nodes",
        default="data/grafo/nodes.csv",
        help="Graph nodes CSV used to resolve QID labels.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Review CSV output path.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    blind_queue_path = Path(args.blind_queue)
    queries_path = Path(args.queries)
    nodes_path = Path(args.nodes)
    output_path = Path(args.output)

    blind_queue = json.loads(blind_queue_path.read_text(encoding="utf-8"))
    query_definitions = json.loads(queries_path.read_text(encoding="utf-8"))
    nodes = pd.read_csv(nodes_path, usecols=["node_id", "label"])
    node_labels = dict(zip(nodes["node_id"], nodes["label"], strict=False))

    rows = build_blind_review_rows(
        blind_queue=blind_queue,
        query_definitions=query_definitions,
        node_labels=node_labels,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(output_path, rows)

    print(
        json.dumps(
            {
                "blind_queue": str(blind_queue_path),
                "queries": str(queries_path),
                "nodes": str(nodes_path),
                "output": str(output_path),
                "rows": len(rows),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    raise SystemExit(main())
