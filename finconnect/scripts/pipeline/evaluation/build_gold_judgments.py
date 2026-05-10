#!/usr/bin/env python3
"""Build approved gold judgments JSON from a reviewed blind-queue CSV."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.gold_judgments import convert_review_csv_to_gold_judgments


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert a reviewed annotation CSV into approved gold judgments JSON (annotation helper)."
    )
    parser.add_argument(
        "--review-csv",
        required=True,
        help="Reviewed blind-queue CSV with approved human judgments.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Gold judgments JSON output path.",
    )
    parser.add_argument(
        "--default-annotation-version",
        default="gold",
        help="Fallback annotation version if the CSV contains blanks.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    summary = convert_review_csv_to_gold_judgments(
        Path(args.review_csv),
        Path(args.output),
        default_annotation_version=args.default_annotation_version,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
