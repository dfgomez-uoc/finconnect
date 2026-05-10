#!/usr/bin/env python3
"""Bootstrap the P31 -> node_family cache via SPARQL.

For every distinct `instance of` (P31) target QID present in the existing
`data/grafo/nodes.csv` (column `instance_of`) and `data/grafo/edges.csv`
(P31 edges), run a `wdt:P279*` lookup against WDQS and persist the resolved
family into `data/grafo/cache/p31_family_resolution.json`.

The script is idempotent and incremental:
- entries already present in the cache are skipped unless `--force`,
- progress is flushed to disk every `--batch` resolutions so a transient WDQS
  503 does not lose what has been resolved so far,
- failed QIDs are reported at the end and can be retried by re-running.

Exit codes:
- 0 if all resolved or partial-with-progress (some succeeded);
- 1 only on fatal errors (cache file unwritable, no QIDs to resolve, etc.).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import pandas as pd  # noqa: E402

from finconnect.graph.wikidata import (  # noqa: E402
    DEFAULT_P31_FAMILY_CACHE_PATH,
    INTER_QUERY_PAUSE_SECONDS,
    _load_p31_family_cache,
    _resolve_family_from_supers,
    _save_p31_family_cache,
    fetch_p279_superclasses,
)


def _collect_p31_targets(nodes_path: Path, edges_path: Path) -> set[str]:
    """Return the union of P31 target QIDs found in the graph artifacts."""

    targets: set[str] = set()

    if edges_path.exists():
        edges = pd.read_csv(edges_path)
        if "property_id" in edges.columns and "target_id" in edges.columns:
            mask = edges["property_id"].astype(str) == "P31"
            for value in edges.loc[mask, "target_id"].astype(str).unique():
                if value.startswith("Q"):
                    targets.add(value)

    if nodes_path.exists():
        nodes = pd.read_csv(nodes_path)
        if "instance_of" in nodes.columns:
            for raw in nodes["instance_of"].dropna().astype(str):
                # `instance_of` is occasionally pipe-separated.
                for token in raw.split("|"):
                    token = token.strip()
                    if token.startswith("Q"):
                        targets.add(token)

    return targets


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve every distinct P31 target QID in the FinConnect graph to a "
            "node_family via SPARQL P279* and persist it to the cache file."
        )
    )
    parser.add_argument(
        "--nodes",
        default=str(REPO_ROOT / "data" / "grafo" / "nodes.csv"),
        help="Path to nodes.csv. Used to harvest P31 targets when the file has an `instance_of` column.",
    )
    parser.add_argument(
        "--edges",
        default=str(REPO_ROOT / "data" / "grafo" / "edges.csv"),
        help="Path to edges.csv. P31 edges contribute target QIDs to resolve.",
    )
    parser.add_argument(
        "--cache",
        default=str(DEFAULT_P31_FAMILY_CACHE_PATH),
        help="Path to the JSON cache file to write into.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=25,
        help="Flush the cache to disk every N resolutions.",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=INTER_QUERY_PAUSE_SECONDS,
        help="Seconds to wait between SPARQL calls (WDQS fair-use throttle).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-resolve QIDs that already have an entry in the cache.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of QIDs resolved in this run (debug).",
    )
    return parser


def main() -> int:
    import time

    args = build_argument_parser().parse_args()
    nodes_path = Path(args.nodes)
    edges_path = Path(args.edges)
    cache_path = Path(args.cache)

    targets = sorted(_collect_p31_targets(nodes_path, edges_path))
    if not targets:
        print(
            f"[bootstrap] no P31 targets found in {nodes_path} or {edges_path}; nothing to do.",
            flush=True,
        )
        return 1

    cache = _load_p31_family_cache(cache_path)
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        # Touch the cache early to surface filesystem permission issues.
        _save_p31_family_cache(cache_path, cache)
    except OSError as exc:
        print(f"[bootstrap] cache file {cache_path} is not writable: {exc}", flush=True)
        return 1

    pending = [
        qid for qid in targets
        if args.force or qid not in cache
    ]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(
        f"[bootstrap] {len(targets)} unique P31 targets, "
        f"{len(cache)} already cached, {len(pending)} to resolve.",
        flush=True,
    )

    resolved = 0
    failed: list[str] = []
    since_flush = 0

    for index, qid in enumerate(pending, start=1):
        try:
            supers = fetch_p279_superclasses(qid)
        except Exception as exc:  # noqa: BLE001 - log and continue
            print(f"[bootstrap] {index}/{len(pending)} {qid}: FAILED ({exc})", flush=True)
            failed.append(qid)
            if args.pause > 0:
                time.sleep(args.pause)
            continue

        family = _resolve_family_from_supers(supers)
        cache[qid] = family
        resolved += 1
        since_flush += 1
        print(
            f"[bootstrap] {index}/{len(pending)} {qid} -> {family}",
            flush=True,
        )

        if since_flush >= args.batch:
            try:
                _save_p31_family_cache(cache_path, cache)
                since_flush = 0
            except OSError as exc:
                print(f"[bootstrap] flush failed: {exc}", flush=True)
                return 1

        if args.pause > 0:
            time.sleep(args.pause)

    # Final flush.
    try:
        _save_p31_family_cache(cache_path, cache)
    except OSError as exc:
        print(f"[bootstrap] final flush failed: {exc}", flush=True)
        return 1

    histogram = Counter(cache.values())
    print(
        f"[bootstrap] resolved {resolved} / {len(pending)}, "
        f"failed {len(failed)} (retry by re-running)",
        flush=True,
    )
    print(f"[bootstrap] cache size: {len(cache)} entries at {cache_path}", flush=True)
    print("[bootstrap] family histogram:", flush=True)
    for family, count in histogram.most_common():
        print(f"  {family:<12} {count}", flush=True)
    if failed:
        preview = ", ".join(failed[:10])
        suffix = "" if len(failed) <= 10 else f" (+{len(failed) - 10} more)"
        print(f"[bootstrap] failed QIDs: {preview}{suffix}", flush=True)

    # Partial progress is acceptable; only return non-zero on truly fatal errors,
    # which were handled above with early returns.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
