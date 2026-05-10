#!/usr/bin/env python3
"""Fetch configured RSS feeds into dated raw snapshots."""

from __future__ import annotations

import argparse
from datetime import UTC, date, datetime
import json
from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.fetching import count_rss_items, fetch_url, load_json_config, slugify


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fetch configured RSS feeds as raw XML snapshots (experimental helper).")
    parser.add_argument(
        "--config",
        default="finconnect/configs/rss_sources.json",
        help="JSON config with RSS source definitions. Defaults to the latest versioned RSS source snapshot.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/raw/rss",
        help="Base directory where dated RSS snapshots will be written.",
    )
    parser.add_argument(
        "--run-date",
        default=date.today().isoformat(),
        help="Date folder for this run, in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=20.0,
        help="HTTP timeout per feed.",
    )
    parser.add_argument(
        "--include-inactive",
        action="store_true",
        help="Fetch sources marked active=false in the config.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort on first failed feed instead of recording the error in the manifest.",
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_json_config(config_path)
    sources = config.get("sources", [])
    if not isinstance(sources, list) or not sources:
        parser.error("Config must contain a non-empty 'sources' list.")

    run_output_dir = Path(args.output_dir) / args.run_date
    run_output_dir.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")

    entries: list[dict[str, object]] = []
    for source in sources:
        if not isinstance(source, dict):
            continue
        if source.get("active", True) is False and not args.include_inactive:
            continue

        source_id = str(source.get("id") or source.get("name") or "rss_source")
        slug = slugify(source_id)
        url = str(source["url"])
        output_path = run_output_dir / f"{slug}.xml"
        entry: dict[str, object] = {
            "id": source_id,
            "name": source.get("name"),
            "publisher": source.get("publisher"),
            "url": url,
            "theme": source.get("theme"),
            "retrieved_at": retrieved_at,
            "output_path": str(output_path),
        }

        try:
            result = fetch_url(url=url, timeout_seconds=args.timeout_seconds)
            output_path.write_bytes(result.content)
            entry.update(
                {
                    "status": "ok",
                    "final_url": result.url,
                    "http_status": result.status,
                    "content_type": result.content_type,
                    "bytes": len(result.content),
                    "item_count": count_rss_items(result.content),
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
        "source_count": len(entries),
        "ok_count": sum(1 for entry in entries if entry.get("status") == "ok"),
        "error_count": sum(1 for entry in entries if entry.get("status") == "error"),
        "entries": entries,
    }
    manifest_path = run_output_dir / "manifest_rss.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0 if manifest["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
