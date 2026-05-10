"""Utilities for validated conversion of reviewed blind-queue CSV files."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


REQUIRED_REVIEW_COLUMNS = (
    "consulta_id",
    "article_id",
    "annotation_version",
    "review_status",
    "relevancia",
    "justificacion",
)
GOLD_JUDGMENT_FIELDS = (
    "consulta_id",
    "article_id",
    "relevancia",
    "annotation_version",
    "review_status",
    "justificacion",
)
VALID_RELEVANCE_VALUES = {0, 1, 2, 3}


def read_review_csv(path: Path) -> list[dict[str, str]]:
    """Read a reviewed annotation CSV as normalized string rows."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        missing_columns = [column for column in REQUIRED_REVIEW_COLUMNS if column not in fieldnames]
        if missing_columns:
            raise ValueError(
                f"Review CSV is missing required columns: {', '.join(missing_columns)}."
            )

        rows: list[dict[str, str]] = []
        for row_number, raw_row in enumerate(reader, start=2):
            if None in raw_row:
                raise ValueError(
                    f"Malformed CSV row {row_number}: unexpected extra columns detected."
                )
            normalized_row = {
                str(key): _normalize_cell(value)
                for key, value in raw_row.items()
                if key is not None
            }
            if not any(normalized_row.values()):
                raise ValueError(f"Malformed CSV row {row_number}: blank row detected.")
            rows.append(normalized_row)

    return rows


def build_gold_judgments(
    review_rows: list[dict[str, str]],
    *,
    default_annotation_version: str = "gold-v4",
) -> list[dict[str, Any]]:
    """Validate reviewed rows and convert them into approved gold judgments."""

    judgments: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str]] = set()

    for row_index, row in enumerate(review_rows, start=1):
        csv_row_number = row_index + 1
        normalized_row = {key: _normalize_cell(value) for key, value in row.items()}
        missing_fields = [
            column for column in REQUIRED_REVIEW_COLUMNS if not normalized_row.get(column)
        ]
        if missing_fields:
            raise ValueError(
                f"Malformed CSV row {csv_row_number}: missing required values for "
                f"{', '.join(missing_fields)}."
            )

        query_id = normalized_row["consulta_id"]
        article_id = normalized_row["article_id"]
        pair = (query_id, article_id)
        if pair in seen_pairs:
            raise ValueError(
                "Duplicate judgment detected for "
                f"consulta_id={query_id!r}, article_id={article_id!r} at row {csv_row_number}."
            )
        seen_pairs.add(pair)

        review_status = normalized_row["review_status"]
        if review_status != "approved":
            raise ValueError(
                f"Row {csv_row_number} has review_status={review_status!r}; expected 'approved'."
            )

        annotation_version = (
            normalized_row.get("annotation_version") or default_annotation_version
        )
        if annotation_version.lower().startswith("bootstrap"):
            raise ValueError(
                f"Row {csv_row_number} uses annotation_version={annotation_version!r}; "
                "bootstrap judgments are not valid gold judgments."
            )

        relevance_text = normalized_row["relevancia"]
        try:
            relevance = int(relevance_text)
        except ValueError as exc:
            raise ValueError(
                f"Row {csv_row_number} has non-integer relevancia={relevance_text!r}."
            ) from exc
        if relevance not in VALID_RELEVANCE_VALUES:
            raise ValueError(
                f"Row {csv_row_number} has invalid relevancia={relevance}; expected 0-3."
            )

        judgment = {
            "consulta_id": query_id,
            "article_id": article_id,
            "relevancia": relevance,
            "annotation_version": annotation_version,
            "review_status": review_status,
            "justificacion": normalized_row["justificacion"],
        }
        judgments.append(judgment)

    return judgments


def write_gold_judgments(path: Path, judgments: list[dict[str, Any]]) -> None:
    """Persist validated gold judgments as UTF-8 JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(judgments, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def summarize_gold_judgments(judgments: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a compact summary suitable for CLI output."""

    relevance_distribution = Counter(str(item["relevancia"]) for item in judgments)
    annotation_versions = Counter(str(item["annotation_version"]) for item in judgments)
    review_statuses = Counter(str(item["review_status"]) for item in judgments)

    return {
        "rows": len(judgments),
        "field_order": list(GOLD_JUDGMENT_FIELDS),
        "relevance_distribution": dict(sorted(relevance_distribution.items())),
        "annotation_versions": dict(sorted(annotation_versions.items())),
        "review_statuses": dict(sorted(review_statuses.items())),
    }


def convert_review_csv_to_gold_judgments(
    review_csv_path: Path,
    output_path: Path,
    *,
    default_annotation_version: str = "gold-v4",
) -> dict[str, Any]:
    """Validate a review CSV, write the gold judgments JSON, and return a summary."""

    review_rows = read_review_csv(review_csv_path)
    judgments = build_gold_judgments(
        review_rows,
        default_annotation_version=default_annotation_version,
    )
    write_gold_judgments(output_path, judgments)
    summary = summarize_gold_judgments(judgments)
    return {
        "review_csv": str(review_csv_path),
        "output": str(output_path),
        **summary,
    }


def _normalize_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip()
