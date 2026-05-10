"""Shared normalization helpers for the FinConnect corpus pipeline.

These helpers deliberately avoid any source-specific logic so they can be
reused later by RSS or additional sources without rewriting the core
data contract.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from html import unescape
import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse


TRACKING_QUERY_PARAMS = {
    "cmp",
    "mod",
    "partnerid",
    "ref",
    "source",
}

LANGUAGE_NORMALIZATION_MAP = {
    "english": "en",
    "en": "en",
    "en-us": "en",
    "en-gb": "en",
    "korean": "ko",
    "ko": "ko",
    "turkish": "tr",
    "tr": "tr",
}

TITLE_DEDUP_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def normalize_whitespace(value: str) -> str:
    """Collapse repeated whitespace without changing the underlying content."""

    return re.sub(r"\s+", " ", value).strip()


def normalize_title_for_dedup(title: str | None) -> str:
    """Normalize titles so syndicated copies collapse into one cluster."""

    if not title:
        return ""
    return " ".join(TITLE_DEDUP_TOKEN_PATTERN.findall(str(title).lower()))


def clean_text(value: str | None) -> str | None:
    """Decode HTML entities and normalize whitespace.

    The function returns ``None`` when the input is missing or becomes empty
    after cleaning. That keeps the downstream schema explicit about missing
    information instead of hiding it behind empty strings.
    """

    if value is None:
        return None

    cleaned = normalize_whitespace(unescape(value))
    return cleaned or None


def normalize_language(language: str | None) -> str | None:
    """Normalize source language labels into short codes when possible."""

    if language is None:
        return None

    normalized = normalize_whitespace(language).lower()
    return LANGUAGE_NORMALIZATION_MAP.get(normalized)


def parse_rss_datetime(value: str) -> str:
    """Convert RSS pubDate strings into UTC ISO-8601 strings."""

    parsed = parsedate_to_datetime(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    else:
        parsed = parsed.astimezone(UTC)
    return parsed.isoformat().replace("+00:00", "Z")


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""

    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _is_tracking_param(name: str) -> bool:
    lowered = name.lower()
    return lowered.startswith("utm_") or lowered in TRACKING_QUERY_PARAMS


def canonicalize_url(url: str) -> str:
    """Apply the project's conservative URL canonicalization policy."""

    parsed = urlparse(url)

    filtered_query = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if not _is_tracking_param(key)
    ]

    normalized_path = parsed.path.rstrip("/")
    if not normalized_path:
        normalized_path = "/"

    canonical = parsed._replace(
        scheme=parsed.scheme.lower(),
        netloc=parsed.netloc.lower(),
        path=normalized_path,
        query=urlencode(filtered_query, doseq=True),
        fragment="",
    )
    return urlunparse(canonical)


def build_article_id(source_type: str, source: str, canonical_url: str) -> str:
    """Build a deterministic article identifier from the canonical tuple."""

    payload = f"{source_type}|{source}|{canonical_url}".encode("utf-8")
    return f"sha256:{sha256(payload).hexdigest()}"


def compose_text_for_embedding(title: str, summary: str | None) -> str:
    """Materialize the exact text used later by the embedding pipeline."""

    if summary:
        return f"{title}\n\n{summary}"
    return title


def extract_domain(url: str) -> str | None:
    """Return the domain from a URL, or ``None`` if it cannot be parsed."""

    domain = urlparse(url).netloc.lower()
    return domain or None


def _completeness_score(record: dict[str, object]) -> tuple[int, int]:
    """Rank candidate duplicates by information richness."""

    summary = record.get("summary") or ""
    text_for_embedding = str(record.get("text_for_embedding") or "")
    return (1 if summary else 0, len(text_for_embedding))


def _deduplicate_by_key(records: list[dict[str, object]], key_fn) -> list[dict[str, object]]:
    deduplicated: dict[str, dict[str, object]] = {}
    for record in records:
        key = key_fn(record)
        if not key:
            key = str(record.get("article_id") or id(record))
        existing = deduplicated.get(key)
        if existing is None or _completeness_score(record) > _completeness_score(existing):
            deduplicated[key] = record
    return list(deduplicated.values())


def deduplicate_records(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Collapse duplicates by canonical URL first and syndicated title second."""

    by_url = _deduplicate_by_key(records, lambda record: str(record["url_canonica"]))
    return _deduplicate_by_key(
        by_url,
        lambda record: normalize_title_for_dedup(record.get("title")),
    )


@dataclass(frozen=True)
class NormalizedRecord:
    """A typed representation of the normalized article schema."""

    article_id: str
    source_type: str
    source: str
    title: str
    summary: str | None
    url: str
    url_canonica: str
    domain: str | None
    published_at: str
    retrieved_at: str
    language: str | None
    raw_source_id: str | None
    body: str | None
    authors: list[str] | None
    ingestion_version: str
    text_for_embedding: str
    raw_payload_path: str | None

    def as_dict(self) -> dict[str, object]:
        """Return a plain dictionary ready for pandas/DataFrame ingestion."""

        return {
            "article_id": self.article_id,
            "source_type": self.source_type,
            "source": self.source,
            "title": self.title,
            "summary": self.summary,
            "url": self.url,
            "url_canonica": self.url_canonica,
            "domain": self.domain,
            "published_at": self.published_at,
            "retrieved_at": self.retrieved_at,
            "language": self.language,
            "raw_source_id": self.raw_source_id,
            "body": self.body,
            "authors": self.authors,
            "ingestion_version": self.ingestion_version,
            "text_for_embedding": self.text_for_embedding,
            "raw_payload_path": self.raw_payload_path,
        }
