#!/usr/bin/env python3
"""Build an entity-linking evaluation report."""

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

from finconnect.evaluation.linker_report import (
    compute_linking_metrics,
    load_linking_gold_annotations,
    render_linking_report,
)
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EVAL_LINKING_GOLD_JSON,
    EVAL_LINKING_REPORT_JSON,
    EVAL_LINKING_REPORT_MD,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a standalone entity-linking evaluation report (canonical current pipeline).",
    )
    parser.add_argument(
        "--article-entities",
        default=ARTICLE_ENTITIES_CSV,
        help="Predicted article-entity links CSV.",
    )
    parser.add_argument(
        "--gold",
        default=EVAL_LINKING_GOLD_JSON,
        help="Gold article-node linking annotations JSON.",
    )
    parser.add_argument(
        "--output-json",
        default=EVAL_LINKING_REPORT_JSON,
        help="Output JSON report.",
    )
    parser.add_argument(
        "--output-md",
        default=EVAL_LINKING_REPORT_MD,
        help="Output Markdown report.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    predictions = pd.read_csv(Path(args.article_entities))
    gold_entries = load_linking_gold_annotations(Path(args.gold))
    metrics = compute_linking_metrics(predictions, gold_entries)

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    output_md.write_text(render_linking_report(metrics), encoding="utf-8")

    print(
        json.dumps(
            {
                "output_json": args.output_json,
                "output_md": args.output_md,
                "gold_links": metrics["gold_links"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
