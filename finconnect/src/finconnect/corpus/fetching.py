"""Fetch helpers for reproducible corpus refresh runs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
import re
from xml.etree import ElementTree as ET


DEFAULT_USER_AGENT = "FinConnect-TFM/0.1 (+corpus-refresh; contact: local-research)"
GUARDIAN_SEARCH_ENDPOINT = "https://content.guardianapis.com/search"


@dataclass(frozen=True)
class FetchResult:
    """Result of a raw HTTP fetch."""

    url: str
    content: bytes
    content_type: str | None
    status: int | None


def slugify(value: str) -> str:
    """Return a stable filesystem-safe slug."""

    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower())
    return normalized.strip("_") or "source"


def load_json_config(path: Path) -> dict[str, object]:
    """Load a JSON configuration file."""

    return json.loads(path.read_text(encoding="utf-8"))


def fetch_url(url: str, timeout_seconds: float, user_agent: str = DEFAULT_USER_AGENT) -> FetchResult:
    """Fetch a URL using stdlib networking so the pipeline has no new dependency."""

    request = Request(url, headers={"User-Agent": user_agent})
    with urlopen(request, timeout=timeout_seconds) as response:
        content_type = response.headers.get("Content-Type")
        status = getattr(response, "status", None)
        return FetchResult(
            url=response.geturl(),
            content=response.read(),
            content_type=content_type,
            status=status,
        )


def count_rss_items(xml_content: bytes) -> int | None:
    """Count RSS/Atom entries when the payload can be parsed."""

    try:
        root = ET.fromstring(xml_content)
    except ET.ParseError:
        return None

    rss_items = root.findall(".//item")
    if rss_items:
        return len(rss_items)

    atom_entries = [
        element
        for element in root.iter()
        if element.tag.endswith("entry")
    ]
    return len(atom_entries) if atom_entries else 0


def build_guardian_search_url(query_config: dict[str, object], *, api_key: str) -> str:
    """Build a Guardian Open Platform search URL from a versioned config."""

    params: dict[str, object] = {
        "api-key": api_key,
        "order-by": query_config.get("order-by", "newest"),
        "page-size": query_config.get("page-size", 50),
        "show-fields": query_config.get("show-fields", "trailText,bodyText,byline"),
    }

    if query_config.get("query"):
        params["q"] = query_config["query"]

    for optional_key in (
        "section",
        "from-date",
        "to-date",
        "page",
        "type",
        "pillar",
        "show-tags",
        "show-elements",
        "use-date",
        "lang",
    ):
        value = query_config.get(optional_key)
        if value is not None:
            params[optional_key] = value

    endpoint = str(query_config.get("endpoint", GUARDIAN_SEARCH_ENDPOINT))
    return f"{endpoint}?{urlencode(params)}"


def count_guardian_results(json_content: bytes) -> int | None:
    """Count results in a Guardian JSON response when possible."""

    try:
        payload = json.loads(json_content.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None

    response = payload.get("response")
    if not isinstance(response, dict):
        return None
    results = response.get("results")
    return len(results) if isinstance(results, list) else None
