#!/usr/bin/env python3
"""Merge normalized source datasets into a single corpus table.

What it does:
- loads normalized datasets produced per source
- merges them under the same schema
- deduplicates again by canonical URL
- writes the unified normalized corpus

Example:
    python3 finconnect/scripts/pipeline/corpus/build_normalized_corpus.py \
      data/noticias/procesadas/normalized_rss.csv \
      data/noticias/procesadas/normalized_guardian.csv \
      --dataset-name noticias_normalizadas
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.io import write_normalized_outputs
from finconnect.corpus.normalization import deduplicate_records


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build a unified normalized corpus from source-normalized datasets (experimental helper)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Normalized CSV or JSONL datasets to merge.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/procesadas",
        help="Directory where the merged dataset will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        default="noticias_normalizadas_v1",
        help="Base name for the generated merged dataset files.",
    )
    parser.add_argument(
        "--min-published-at",
        default=None,
        help="Optional inclusive lower bound for published_at, e.g. 2026-04-01T00:00:00Z.",
    )
    parser.add_argument(
        "--max-published-at",
        default=None,
        help="Optional inclusive upper bound for published_at, e.g. 2026-04-13T23:59:59Z.",
    )
    return parser


def load_records(path: Path) -> list[dict[str, object]]:
    """Load normalized rows from CSV or JSONL."""

    suffix = path.suffix.lower()
    if suffix == ".csv":
        dataframe = pd.read_csv(path)
    elif suffix == ".jsonl":
        dataframe = pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported input format: {path}")

    return dataframe.where(pd.notnull(dataframe), None).to_dict(orient="records")


def filter_records_by_published_at(
    records: list[dict[str, object]],
    min_published_at: str | None,
    max_published_at: str | None,
) -> list[dict[str, object]]:
    """Filter records by ISO-8601 UTC published_at bounds."""

    if min_published_at is None and max_published_at is None:
        return records

    filtered: list[dict[str, object]] = []
    for record in records:
        published_at = record.get("published_at")
        if not isinstance(published_at, str):
            continue
        if min_published_at is not None and published_at < min_published_at:
            continue
        if max_published_at is not None and published_at > max_published_at:
            continue
        filtered.append(record)
    return filtered


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_paths = [Path(value) for value in args.inputs]
    for path in input_paths:
        if not path.exists():
            raise FileNotFoundError(f"Input dataset does not exist: {path}")

    merged_records: list[dict[str, object]] = []
    for path in input_paths:
        merged_records.extend(load_records(path))

    filtered_records = filter_records_by_published_at(
        records=merged_records,
        min_published_at=args.min_published_at,
        max_published_at=args.max_published_at,
    )
    deduplicated = deduplicate_records(filtered_records)
    outputs = write_normalized_outputs(
        records=deduplicated,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
    )

    summary = {
        "input_files": [str(path) for path in input_paths],
        "records_before_dedup": len(merged_records),
        "records_after_date_filter": len(filtered_records),
        "records_after_dedup": len(deduplicated),
        "date_filter_removed": len(merged_records) - len(filtered_records),
        "duplicates_removed": len(filtered_records) - len(deduplicated),
        "min_published_at": args.min_published_at,
        "max_published_at": args.max_published_at,
        "outputs": outputs,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
