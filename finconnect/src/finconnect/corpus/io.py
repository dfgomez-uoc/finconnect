"""I/O helpers for writing normalized corpus datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_normalized_outputs(
    records: list[dict[str, object]],
    output_dir: Path,
    dataset_name: str,
) -> dict[str, str]:
    """Write normalized records in always-available and optional formats.

    JSONL and CSV are always written because they do not require optional
    parquet engines. Parquet is attempted opportunistically so the same code
    works in richer environments without modification.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame.from_records(records)

    jsonl_path = output_dir / f"{dataset_name}.jsonl"
    csv_path = output_dir / f"{dataset_name}.csv"
    parquet_path = output_dir / f"{dataset_name}.parquet"

    dataframe.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
    dataframe.to_csv(csv_path, index=False)

    written_paths = {
        "jsonl": str(jsonl_path),
        "csv": str(csv_path),
    }

    try:
        dataframe.to_parquet(parquet_path, index=False)
    except (ImportError, ModuleNotFoundError, ValueError):
        written_paths["parquet"] = "skipped: missing parquet engine (install pyarrow or fastparquet)"
    else:
        written_paths["parquet"] = str(parquet_path)

    return written_paths

