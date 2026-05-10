"""Filtering helpers for normalized FinConnect corpora."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import json

import pandas as pd


DEFAULT_TEXT_FIELDS = ["title", "summary", "body", "text_for_embedding"]


def load_normalized_records(path: Path) -> list[dict[str, object]]:
    """Load normalized corpus rows from CSV or JSONL."""

    suffix = path.suffix.lower()
    if suffix == ".csv":
        dataframe = pd.read_csv(path)
    elif suffix == ".jsonl":
        dataframe = pd.read_json(path, lines=True)
    else:
        raise ValueError(f"Unsupported normalized dataset format: {path}")
    return dataframe.where(pd.notnull(dataframe), None).to_dict(orient="records")


def load_filter_config(path: Path) -> dict[str, Any]:
    """Load a JSON filter config."""

    return json.loads(path.read_text(encoding="utf-8"))


def filter_normalized_records(
    records: list[dict[str, object]],
    config: dict[str, Any],
) -> tuple[list[dict[str, object]], dict[str, Any]]:
    """Filter normalized corpus rows according to a declarative config."""

    text_fields = [str(field) for field in config.get("text_fields", DEFAULT_TEXT_FIELDS)]
    require_any_terms = _normalize_strings(config.get("require_any_terms", []))
    allow_sources = set(_normalize_strings(config.get("allow_sources", [])))
    allow_domains = set(_normalize_strings(config.get("allow_domains", [])))
    allow_languages = set(_normalize_strings(config.get("allow_languages", [])))

    kept_records: list[dict[str, object]] = []
    removed_by_source = 0
    removed_by_domain = 0
    removed_by_language = 0
    removed_by_terms = 0

    for record in records:
        if allow_sources and _lower_text(record.get("source")) not in allow_sources:
            removed_by_source += 1
            continue
        if allow_domains and _lower_text(record.get("domain")) not in allow_domains:
            removed_by_domain += 1
            continue
        if allow_languages and _lower_text(record.get("language")) not in allow_languages:
            removed_by_language += 1
            continue
        if require_any_terms and not _record_matches_any_term(
            record=record,
            text_fields=text_fields,
            required_terms=require_any_terms,
        ):
            removed_by_terms += 1
            continue
        kept_records.append(record)

    summary = {
        "records_input": len(records),
        "records_kept": len(kept_records),
        "records_removed": len(records) - len(kept_records),
        "removed_by_source": removed_by_source,
        "removed_by_domain": removed_by_domain,
        "removed_by_language": removed_by_language,
        "removed_by_terms": removed_by_terms,
        "text_fields": text_fields,
        "require_any_terms": require_any_terms,
        "allow_sources": sorted(allow_sources),
        "allow_domains": sorted(allow_domains),
        "allow_languages": sorted(allow_languages),
    }
    return kept_records, summary


def _record_matches_any_term(
    *,
    record: dict[str, object],
    text_fields: list[str],
    required_terms: list[str],
) -> bool:
    haystack = " ".join(_lower_text(record.get(field)) for field in text_fields)
    return any(term in haystack for term in required_terms)


def _normalize_strings(values: list[object]) -> list[str]:
    return [str(value).strip().lower() for value in values if str(value).strip()]


def _lower_text(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().lower()
