#!/usr/bin/env python3
"""Normalize RSS XML feeds into the FinConnect corpus schema.

What it does:
- loads one or more RSS XML files
- maps them into the common FinConnect article schema
- deduplicates by canonical URL
- writes normalized RSS outputs

Example:
    python3 finconnect/scripts/pipeline/corpus/normalize_rss_corpus.py \
      data/sources/decision_rss \
      data/sources/market_watch \
      --dataset-name noticias_normalizadas_rss_v1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.io import write_normalized_outputs
from finconnect.corpus.rss import deduplicate_records, normalize_rss_file


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize RSS feeds into the FinConnect corpus schema (experimental helper)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="RSS XML files or directories containing RSS XML files.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/procesadas",
        help="Directory where normalized datasets will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        default="noticias_normalizadas_rss_v1",
        help="Base name for the generated dataset files.",
    )
    parser.add_argument(
        "--ingestion-version",
        default="corpus-v1",
        help="Version label stored in each normalized row.",
    )
    parser.add_argument(
        "--retrieved-at",
        default=None,
        help="Optional fixed ISO-8601 UTC timestamp for reproducible runs.",
    )
    return parser


def resolve_input_files(inputs: list[str]) -> list[Path]:
    """Expand input paths into a sorted list of XML files."""

    xml_files: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input)
        if path.is_dir():
            xml_files.extend(sorted(path.rglob("*.xml")))
        elif path.is_file():
            xml_files.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    return sorted(set(xml_files))


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_files = resolve_input_files(args.inputs)
    if not input_files:
        parser.error("No XML files found in the provided inputs.")

    all_records: list[dict[str, object]] = []
    for xml_file in input_files:
        all_records.extend(
            normalize_rss_file(
                xml_path=xml_file,
                ingestion_version=args.ingestion_version,
                retrieved_at=args.retrieved_at,
            )
        )

    deduplicated = deduplicate_records(all_records)
    outputs = write_normalized_outputs(
        records=deduplicated,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
    )

    summary = {
        "input_files": [str(path) for path in input_files],
        "records_before_dedup": len(all_records),
        "records_after_dedup": len(deduplicated),
        "duplicates_removed": len(all_records) - len(deduplicated),
        "outputs": outputs,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
