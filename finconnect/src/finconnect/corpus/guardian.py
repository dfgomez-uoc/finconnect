"""The Guardian-specific ingestion and normalization for the FinConnect corpus."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .normalization import (
    NormalizedRecord,
    build_article_id,
    canonicalize_url,
    clean_text,
    compose_text_for_embedding,
    extract_domain,
    normalize_language,
    utc_now_iso,
)


HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
SOURCE_NAME = "The Guardian"


def _strip_html(value: str | None) -> str | None:
    """Remove lightweight HTML markup returned by Guardian fields."""

    if value is None:
        return None
    return HTML_TAG_PATTERN.sub(" ", value)


def _load_results(json_path: Path) -> list[dict[str, object]]:
    """Load the `response.results` array from a Guardian search payload."""

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    response = payload.get("response")
    if response is None:
        return []
    if not isinstance(response, dict):
        raise ValueError(f"Guardian payload does not contain a valid 'response' object: {json_path}")
    results = response.get("results")
    if results is None:
        return []
    if not isinstance(results, list):
        raise ValueError(
            f"Guardian payload does not contain a valid 'response.results' list: {json_path}"
        )
    return results


def normalize_guardian_file(
    json_path: Path,
    ingestion_version: str,
    retrieved_at: str | None = None,
) -> list[dict[str, object]]:
    """Normalize one Guardian search export into FinConnect corpus rows."""

    captured_at = retrieved_at or utc_now_iso()
    records: list[dict[str, object]] = []

    for article in _load_results(json_path):
        raw_url = article.get("webUrl")
        raw_title = article.get("webTitle")
        raw_publication_date = article.get("webPublicationDate")

        if (
            not isinstance(raw_url, str)
            or not isinstance(raw_title, str)
            or not isinstance(raw_publication_date, str)
        ):
            continue

        fields = article.get("fields")
        if not isinstance(fields, dict):
            fields = {}

        title = clean_text(raw_title) or raw_title.strip()
        summary = clean_text(
            _strip_html(fields.get("trailText")) or _strip_html(fields.get("standfirst"))
        )
        body = clean_text(fields.get("bodyText"))
        byline = clean_text(fields.get("byline"))
        canonical_url = canonicalize_url(raw_url)
        language = normalize_language(fields.get("lang"))
        if language is None:
            # Guardian search content is English-first in our intended setup.
            language = "en"

        record = NormalizedRecord(
            article_id=build_article_id("guardian", SOURCE_NAME, canonical_url),
            source_type="guardian",
            source=SOURCE_NAME,
            title=title,
            summary=summary,
            url=raw_url.strip(),
            url_canonica=canonical_url,
            domain=extract_domain(canonical_url),
            published_at=raw_publication_date.strip(),
            retrieved_at=captured_at,
            language=language,
            raw_source_id=clean_text(article.get("id")),
            body=body,
            authors=[byline] if byline else None,
            ingestion_version=ingestion_version,
            text_for_embedding=compose_text_for_embedding(title, summary),
            raw_payload_path=str(json_path),
        )
        records.append(record.as_dict())

    return records
