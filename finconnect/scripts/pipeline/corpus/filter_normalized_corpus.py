#!/usr/bin/env python3
"""Filter a normalized FinConnect corpus with a declarative JSON config."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.filtering import filter_normalized_records, load_filter_config, load_normalized_records
from finconnect.corpus.io import write_normalized_outputs


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Filter a normalized corpus with a declarative JSON config (experimental helper)."
    )
    parser.add_argument(
        "input_dataset",
        help="Normalized corpus dataset in CSV or JSONL format.",
    )
    parser.add_argument(
        "--config",
        required=True,
        help="JSON filter config path.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/procesadas",
        help="Directory where the filtered dataset will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        default="noticias_normalizadas_filtradas_v1",
        help="Base name for the generated filtered dataset files.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_path = Path(args.input_dataset)
    config_path = Path(args.config)
    records = load_normalized_records(input_path)
    config = load_filter_config(config_path)
    filtered_records, summary = filter_normalized_records(records, config)
    outputs = write_normalized_outputs(
        records=filtered_records,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
    )
    print(
        json.dumps(
            {
                "input_dataset": str(input_path),
                "config": str(config_path),
                **summary,
                "outputs": outputs,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
