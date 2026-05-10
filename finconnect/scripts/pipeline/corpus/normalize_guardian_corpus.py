#!/usr/bin/env python3
"""Normalize Guardian JSON exports into the FinConnect corpus schema."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.guardian import normalize_guardian_file
from finconnect.corpus.io import write_normalized_outputs
from finconnect.corpus.normalization import deduplicate_records


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Normalize Guardian JSON exports into the FinConnect corpus schema (experimental helper)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Guardian JSON files or directories containing Guardian JSON exports.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/procesadas",
        help="Directory where normalized datasets will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        default="noticias_normalizadas_guardian_v1",
        help="Base name for the generated dataset files.",
    )
    parser.add_argument(
        "--ingestion-version",
        default="corpus-guardian-v1",
        help="Version label stored in each normalized row.",
    )
    parser.add_argument(
        "--retrieved-at",
        default=None,
        help="Optional fixed ISO-8601 UTC timestamp for reproducible runs.",
    )
    return parser


def resolve_input_files(inputs: list[str]) -> list[Path]:
    """Expand input paths into a sorted list of JSON files."""

    json_files: list[Path] = []
    for raw_input in inputs:
        path = Path(raw_input)
        if path.is_dir():
            json_files.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            json_files.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {path}")
    return sorted(set(json_files))


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_files = resolve_input_files(args.inputs)
    if not input_files:
        parser.error("No JSON files found in the provided inputs.")

    all_records: list[dict[str, object]] = []
    for json_file in input_files:
        all_records.extend(
            normalize_guardian_file(
                json_path=json_file,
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
