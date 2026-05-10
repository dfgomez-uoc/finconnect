#!/usr/bin/env python3
"""Fetch configured Guardian search queries into dated raw snapshots."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
import json
import os
from pathlib import Path
import sys
import time
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.fetching import (
    build_guardian_search_url,
    count_guardian_results,
    fetch_url,
    load_json_config,
    slugify,
)


def fetch_guardian_query_paginated(
    *,
    query_config: dict,
    api_key: str,
    timeout_seconds: float,
    max_pages: int,
    sleep_between_pages: float,
) -> tuple[bytes, dict]:
    """Fetch all pages for a Guardian query and merge into a single payload.

    Returns (merged_json_bytes, metadata) where metadata has total,
    pages_fetched, page_size, results_count.
    """

    page = 1
    merged_results: list = []
    total = None
    pages = None
    page_size = query_config.get("page-size", 50)

    while page <= max_pages:
        page_config = dict(query_config)
        page_config["page"] = page
        url = build_guardian_search_url(page_config, api_key=api_key)
        result = fetch_url(url=url, timeout_seconds=timeout_seconds)
        payload = json.loads(result.content.decode("utf-8"))
        response = payload.get("response", {})
        if response.get("status") != "ok":
            raise RuntimeError(
                f"Guardian returned non-ok status: {response.get('status')}"
            )
        if total is None:
            total = response.get("total", 0)
            pages = response.get("pages", 1)
        merged_results.extend(response.get("results", []))
        if page >= (pages or 1):
            break
        page += 1
        if sleep_between_pages > 0:
            time.sleep(sleep_between_pages)

    pages_fetched = min(page, max_pages)
    merged_payload = {
        "response": {
            "status": "ok",
            "total": total,
            "pages": pages,
            "pageSize": page_size,
            "currentPage": 1,
            "pages_fetched": pages_fetched,
            "results": merged_results,
        }
    }
    return (
        json.dumps(merged_payload, ensure_ascii=False).encode("utf-8"),
        {
            "total": total,
            "pages": pages,
            "pages_fetched": pages_fetched,
            "page_size": page_size,
            "results_count": len(merged_results),
        },
    )


def redact_api_key(url: str) -> str:
    """Redact the Guardian API key from manifest-safe URLs."""

    parsed = urlparse(url)
    query = []
    for key, value in parse_qsl(parsed.query, keep_blank_values=True):
        if key == "api-key":
            query.append((key, "[redacted]"))
        else:
            query.append((key, value))
    return urlunparse(parsed._replace(query=urlencode(query, doseq=True)))


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch configured Guardian Open Platform search queries as JSON (experimental helper)."
    )
    parser.add_argument(
        "--config",
        default="finconnect/configs/guardian_queries.json",
        help="JSON config with Guardian search query definitions.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/raw/guardian",
        help="Base directory where dated Guardian snapshots will be written.",
    )
    parser.add_argument(
        "--run-date",
        default=date.today().isoformat(),
        help="Date folder for this run, in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=30.0,
        help="HTTP timeout per Guardian request.",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Fetch queries marked active=false in the config.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort on first failed query instead of recording the error in the manifest.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=1.0,
        help="Delay between Guardian requests.",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Reuse existing output JSON files instead of refetching them.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="Guardian Open Platform API key. Overrides --api-key-env.",
    )
    parser.add_argument(
        "--api-key-env",
        default="GUARDIAN_API_KEY",
        help="Environment variable that stores the Guardian API key.",
    )
    parser.add_argument(
        "--max-pages-per-query",
        type=int,
        default=10,
        help="Maximum number of Guardian pages to fetch per query.",
    )
    parser.add_argument(
        "--page-sleep-seconds",
        type=float,
        default=0.5,
        help="Delay between page requests within a single query.",
    )
    return parser


def resolve_api_key(args: argparse.Namespace) -> str:
    """Resolve the API key from CLI or environment."""

    if args.api_key:
        return str(args.api_key)
    api_key = os.environ.get(str(args.api_key_env))
    if api_key:
        return api_key
    raise SystemExit(
        f"Missing Guardian API key. Pass --api-key or set {args.api_key_env} in the environment."
    )


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    api_key = resolve_api_key(args)
    config_path = Path(args.config)
    config = load_json_config(config_path)
    queries = config.get("queries", [])
    if not isinstance(queries, list) or not queries:
        parser.error("Config must contain a non-empty 'queries' list.")

    run_output_dir = Path(args.output_dir) / args.run_date
    run_output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    entries: list[dict[str, object]] = []
    for query_index, query_config in enumerate(queries):
        if not isinstance(query_config, dict):
            continue
        if query_config.get("active", True) is False and not args.include_inactive:
            continue

        if query_index > 0 and args.sleep_seconds > 0:
            time.sleep(args.sleep_seconds)

        query_id = str(query_config.get("id") or "guardian_query")
        url = build_guardian_search_url(query_config, api_key=api_key)
        output_path = run_output_dir / f"{slugify(query_id)}.json"
        entry: dict[str, object] = {
            "id": query_id,
            "description": query_config.get("description"),
            "theme": query_config.get("theme"),
            "query": query_config.get("query"),
            "url": redact_api_key(url),
            "retrieved_at": retrieved_at,
            "output_path": str(output_path),
        }

        if args.skip_existing and output_path.exists():
            content = output_path.read_bytes()
            entry.update(
                {
                    "status": "ok",
                    "final_url": redact_api_key(url),
                    "http_status": "skipped_existing",
                    "content_type": "application/json",
                    "bytes": len(content),
                    "result_count": count_guardian_results(content),
                }
            )
            entries.append(entry)
            continue

        try:
            content, page_meta = fetch_guardian_query_paginated(
                query_config=query_config,
                api_key=api_key,
                timeout_seconds=args.timeout_seconds,
                max_pages=args.max_pages_per_query,
                sleep_between_pages=args.page_sleep_seconds,
            )
            output_path.write_bytes(content)
            entry.update(
                {
                    "status": "ok",
                    "final_url": redact_api_key(url),
                    "http_status": 200,
                    "content_type": "application/json",
                    "bytes": len(content),
                    "result_count": page_meta["results_count"],
                    "guardian_total": page_meta["total"],
                    "guardian_pages": page_meta["pages"],
                    "pages_fetched": page_meta["pages_fetched"],
                }
            )
        except Exception as exc:  # pragma: no cover - exercised in live fetches
            entry.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
            if args.fail_fast:
                raise

        entries.append(entry)

    manifest = {
        "config_path": str(config_path),
        "config_version": config.get("version"),
        "run_date": args.run_date,
        "retrieved_at": retrieved_at,
        "output_dir": str(run_output_dir),
        "query_count": len(entries),
        "ok_count": sum(1 for entry in entries if entry.get("status") == "ok"),
        "error_count": sum(1 for entry in entries if entry.get("status") == "error"),
        "entries": entries,
    }
    manifest_path = run_output_dir / "manifest_guardian.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
