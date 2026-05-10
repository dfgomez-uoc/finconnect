"""RSS-specific ingestion and normalization for the FinConnect corpus."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET
from urllib.parse import urlparse

from .normalization import (
    NormalizedRecord,
    build_article_id,
    canonicalize_url,
    clean_text,
    compose_text_for_embedding,
    deduplicate_records,
    extract_domain,
    normalize_language,
    parse_rss_datetime,
    utc_now_iso,
)


SOURCE_NAME_BY_DOMAIN = {
    "cnbc.com": "CNBC",
    "www.cnbc.com": "CNBC",
    "marketwatch.com": "MarketWatch",
    "www.marketwatch.com": "MarketWatch",
    "ft.com": "Financial Times",
    "www.ft.com": "Financial Times",
    "nasdaq.com": "Nasdaq",
    "www.nasdaq.com": "Nasdaq",
    "bbc.co.uk": "BBC",
    "www.bbc.co.uk": "BBC",
    "bbc.com": "BBC",
    "www.bbc.com": "BBC",
    "theguardian.com": "The Guardian",
    "www.theguardian.com": "The Guardian",
}


def local_name(tag: str) -> str:
    """Return the XML local name, ignoring namespaces when present."""

    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def child_text(element: ET.Element, child_name: str) -> str | None:
    """Extract the first child value matching the given local tag name."""

    for child in element:
        if local_name(child.tag) == child_name:
            return child.text
    return None


def infer_source_name(channel_link: str | None, item_url: str) -> str:
    """Infer a stable source label from the feed or item URL."""

    candidate_domains = [
        urlparse(channel_link).netloc.lower() if channel_link else "",
        urlparse(item_url).netloc.lower(),
    ]
    for domain in candidate_domains:
        if domain in SOURCE_NAME_BY_DOMAIN:
            return SOURCE_NAME_BY_DOMAIN[domain]
    return extract_domain(item_url) or "unknown"


def normalize_rss_file(
    xml_path: Path,
    ingestion_version: str,
    retrieved_at: str | None = None,
) -> list[dict[str, object]]:
    """Normalize one RSS XML file into FinConnect corpus rows."""

    root = ET.parse(xml_path).getroot()
    channel = root.find("channel")
    if channel is None:
        raise ValueError(f"RSS channel not found in {xml_path}")

    channel_language = normalize_language(child_text(channel, "language"))
    channel_link = child_text(channel, "link")
    captured_at = retrieved_at or utc_now_iso()

    records: list[dict[str, object]] = []
    for item in channel.findall("item"):
        raw_url = child_text(item, "link")
        raw_title = child_text(item, "title")
        raw_pub_date = child_text(item, "pubDate")

        if not raw_url or not raw_title or not raw_pub_date:
            # We skip incomplete RSS items because the normalized contract
            # requires these fields. The caller can count losses if needed.
            continue

        title = clean_text(raw_title)
        summary = clean_text(child_text(item, "description"))
        published_at = parse_rss_datetime(raw_pub_date)
        canonical_url = canonicalize_url(raw_url)
        source = infer_source_name(channel_link, raw_url)
        raw_source_id = clean_text(child_text(item, "guid")) or clean_text(
            child_text(item, "id")
        )

        record = NormalizedRecord(
            article_id=build_article_id("rss", source, canonical_url),
            source_type="rss",
            source=source,
            title=title or raw_title.strip(),
            summary=summary,
            url=raw_url.strip(),
            url_canonica=canonical_url,
            domain=extract_domain(canonical_url),
            published_at=published_at,
            retrieved_at=captured_at,
            language=channel_language,
            raw_source_id=raw_source_id,
            body=None,
            authors=None,
            ingestion_version=ingestion_version,
            text_for_embedding=compose_text_for_embedding(
                title or raw_title.strip(), summary
            ),
            raw_payload_path=str(xml_path),
        )
        records.append(record.as_dict())

    return records
