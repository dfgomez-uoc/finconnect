"""JSONL append-only cache shared by every LLM-backed component.

Stores one ``{"key": ..., "value": ...}`` JSON object per line so new
entries can be appended without rewriting the file. ``key`` is a content
hash supplied by the caller; ``value`` is any JSON-serialisable dict.

Both the news summariser and the LLM disambiguator use this — keeping the
implementation in one place avoids the drift the two ad-hoc copies had.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
from typing import Any


class JsonlCache:
    """Append-only JSONL cache with lazy single-file load."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._loaded = False
        self._entries: dict[str, Any] = {}

    def get(self, key: str) -> Any | None:
        self._ensure_loaded()
        return self._entries.get(key)

    def set(self, key: str, value: Any) -> None:
        self._ensure_loaded()
        self._entries[key] = value
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"key": key, "value": value}) + "\n")

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        if self._path.exists():
            with self._path.open(encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry["value"]
        self._loaded = True


def hash_key(payload: dict[str, Any]) -> str:
    """Stable SHA-256 hash of a JSON-serialisable payload, used as cache key."""
    return sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
