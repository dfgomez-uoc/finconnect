#!/usr/bin/env python3
"""Build the FinConnect Wikidata subgraph.

What it does:
- executes the Wikidata SPARQL query or loads a previous raw CSV export
- converts the flat query result into `nodes.csv` and `edges.csv`
- stores the raw query rows for reproducibility

Examples:
    python3 finconnect/scripts/pipeline/graph/build_wikidata_subgraph.py

    python3 finconnect/scripts/pipeline/graph/build_wikidata_subgraph.py \
      --input-csv data/grafo/raw/wikidata_subgraph_raw.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.wikidata import (
    PROPERTY_CATALOG,
    attach_aliases_to_nodes,
    build_wikidata_sparql_query,
    fetch_wikidata_aliases,
    fetch_wikidata_csv,
    load_wikidata_csv,
    normalize_wikidata_rows,
    write_graph_artifacts,
    write_raw_wikidata_rows,
)


# ----------------------------------------------------------------------------
# Chunked / resumable SPARQL execution against WDQS
# ----------------------------------------------------------------------------
#
# Background. The unchunked code path issues a single SPARQL query whose
# `VALUES ?empresa { ... }` clause holds every seed at once. With ~120
# seeds and ~11 properties this triggers ~1300 lookups in one query. WDQS
# tolerates that for small graphs, but on large unions the query starts to
# return partially: it succeeds with HTTP 200 and a CSV body that silently
# omits some seeds' rows. We only noticed because 16 of 122 seeds were
# absent from the resulting nodes.csv after a clean run.
#
# Mitigation. When `--chunk-size N` is set, seeds are split into batches
# of N, each batch issued as its own SPARQL query, and rows accumulated
# into the raw CSV. After every successful chunk a checkpoint records
# which seeds were processed and the partial raw path. If a chunk hits
# 429/5xx/timeout, the script flushes the checkpoint and exits with code
# 2; if `--max-chunks K` is reached before the queue is drained, it exits
# with code 3. Re-running with the same config resumes from the
# checkpoint so we can spread the work across IP changes / cooldowns.
#
# Detection covers more than rate limit. The original failure mode was
# zero-rows-when-expected, not 429. Each chunk records which seeds came
# back empty and retries them once before accepting them as truly empty.
# Persistent zero-row seeds are logged but do not abort the chunk.

CHECKPOINT_DIR = REPO_ROOT / "data" / "grafo" / "cache"
CHECKPOINT_FILE = CHECKPOINT_DIR / "build_wikidata_subgraph_progress.json"

EXIT_RATE_LIMITED = 2
EXIT_MAX_CHUNKS_REACHED = 3


def _config_signature(
    seed_qids: list[str], property_ids: list[str], expansion_mode: str
) -> str:
    payload = json.dumps(
        {
            "seed_qids": sorted(seed_qids),
            "property_ids": list(property_ids),
            "expansion_mode": expansion_mode,
        },
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _load_checkpoint(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _is_rate_limit_error(exc: BaseException) -> bool:
    """True for HTTP 429/5xx/timeout errors that warrant a graceful exit."""

    if isinstance(exc, HTTPError):
        return exc.code in (429, 500, 502, 503, 504)
    if isinstance(exc, URLError):
        # Includes connection refused, DNS, timeouts. Treat as rate-limit-ish.
        return True
    if isinstance(exc, TimeoutError):
        return True
    return False


def _run_chunk(
    seeds: list[str],
    *,
    property_ids: list[str],
    expansion_mode: str,
    industry_peer_limit: int,
    industry_min_seed_count: int,
    timeout: int,
    zero_row_retries: int = 1,
) -> tuple[list[dict[str, str]], dict]:
    """Run one SPARQL chunk and return rows plus a status dict.

    status["status"] is one of: "ok", "rate_limited", "error".
    For "ok" the dict also reports per-chunk counts of seeds with rows
    and seeds that came back empty (`zero_rows_seeds`). Seeds that come
    back empty trigger one transparent retry of the same chunk before
    being accepted.
    """

    query = build_wikidata_sparql_query(
        seed_qids=seeds,
        property_ids=property_ids,
        expansion_mode=expansion_mode,
        industry_peer_limit=industry_peer_limit,
        industry_min_seed_count=industry_min_seed_count,
    )

    last_rows: list[dict[str, str]] = []
    last_zero: list[str] = []
    for attempt in range(1, zero_row_retries + 2):
        try:
            rows = fetch_wikidata_csv(query, timeout=timeout)
        except Exception as exc:  # noqa: BLE001 - want explicit branching
            if _is_rate_limit_error(exc):
                return [], {
                    "status": "rate_limited",
                    "error": f"{type(exc).__name__}: {exc}",
                    "attempt": attempt,
                }
            return [], {
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "attempt": attempt,
            }

        empresas_in_rows: set[str] = set()
        for row in rows:
            empresa_iri = row.get("empresa") or ""
            qid = empresa_iri.rsplit("/", 1)[-1]
            if qid.startswith("Q"):
                empresas_in_rows.add(qid)
        zero_rows_seeds = [q for q in seeds if q not in empresas_in_rows]
        last_rows = rows
        last_zero = zero_rows_seeds
        if not zero_rows_seeds or attempt > zero_row_retries:
            break
        # Some seeds came back empty — retry once before accepting.
        time.sleep(2 * attempt)

    return last_rows, {
        "status": "ok",
        "rows": len(last_rows),
        "seeds_with_rows": len(seeds) - len(last_zero),
        "seeds_zero_rows": len(last_zero),
        "zero_rows_seeds": last_zero,
    }


def _split_into_chunks(seeds: list[str], chunk_size: int) -> list[list[str]]:
    if chunk_size <= 0:
        return [list(seeds)]
    return [seeds[i : i + chunk_size] for i in range(0, len(seeds), chunk_size)]


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build the FinConnect Wikidata subgraph into nodes.csv and edges.csv (experimental helper)."
    )
    parser.add_argument(
        "--input-csv",
        default=None,
        help="Optional pre-exported SPARQL CSV file. If omitted, the script queries WDQS.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/grafo",
        help="Directory where graph artifacts will be written.",
    )
    parser.add_argument(
        "--raw-output",
        default="data/grafo/raw/wikidata_subgraph_raw.csv",
        help="Where to store the raw SPARQL CSV rows.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON config with seed_qids, property_ids, expansion_mode, and industry_peer_limit.",
    )
    parser.add_argument(
        "--seed-qids",
        nargs="*",
        default=None,
        help="Seed Wikidata QIDs. Overrides config seed_qids when provided.",
    )
    parser.add_argument(
        "--property-ids",
        nargs="*",
        default=None,
        help="Wikidata direct property IDs to extract. Overrides config property_ids when provided.",
    )
    parser.add_argument(
        "--expansion-mode",
        choices=["seed-neighborhood", "industry-peers"],
        default=None,
        help="Graph extraction strategy. Overrides config expansion_mode when provided.",
    )
    parser.add_argument(
        "--industry-peer-limit",
        type=int,
        default=None,
        help="Maximum number of industry-peer companies to add in industry-peers mode.",
    )
    parser.add_argument(
        "--industry-min-seed-count",
        type=int,
        default=None,
        help="Only expand industries attached to at least this many seed companies.",
    )
    parser.add_argument(
        "--skip-aliases",
        action="store_true",
        help="Skip the skos:altLabel fetch; nodes.csv keeps wikidata_aliases empty.",
    )
    parser.add_argument(
        "--alias-batch-size",
        type=int,
        default=50,
        help="Batch size for the per-QID skos:altLabel SPARQL fetch.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help=(
            "Number of seeds per SPARQL chunk. When unset, falls back to the "
            "legacy single-query path (all seeds in one VALUES clause). Set to "
            "a small integer (e.g. 15) to spread the work across multiple "
            "chunks and respect WDQS limits."
        ),
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=None,
        help=(
            "Hard cap on the number of chunks processed in this invocation. "
            "Use --max-chunks 1 with --chunk-size 15 to process one batch per "
            "execution and resume between manual IP changes. Ignored when "
            "--chunk-size is unset."
        ),
    )
    parser.add_argument(
        "--per-chunk-pause-seconds",
        type=float,
        default=2.0,
        help=(
            "Sleep between consecutive chunk SPARQL queries. Defaults to 2s "
            "to stay polite with WDQS."
        ),
    )
    parser.add_argument(
        "--chunk-timeout-seconds",
        type=int,
        default=60,
        help=(
            "HTTP read timeout per SPARQL chunk. Defaults to 60s. Raise for "
            "industry-peers mode where the UNION + sub-SELECT with LIMIT "
            "tends to push queries past the default WDQS server timeout."
        ),
    )
    parser.add_argument(
        "--no-resume",
        dest="resume",
        action="store_false",
        default=True,
        help=(
            "Do not load progress from the checkpoint; start from scratch. "
            "By default the script resumes from the checkpoint when its "
            "config signature (sorted seeds + properties + expansion mode) "
            "matches the current run."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        default=str(CHECKPOINT_FILE),
        help=(
            "Where the chunk-progress JSON is persisted. Default: "
            f"{CHECKPOINT_FILE.relative_to(REPO_ROOT)}."
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    config = _load_config(Path(args.config)) if args.config else {}
    seed_qids = args.seed_qids or config.get("seed_qids")
    if not seed_qids:
        raise SystemExit(
            "seed_qids is required; pass --seed-qids or set seed_qids in the config "
            "JSON. No fallback list is provided to enforce corpus-first construction."
        )
    property_ids = args.property_ids or config.get("property_ids") or list(PROPERTY_CATALOG.keys())
    expansion_mode = args.expansion_mode or config.get("expansion_mode") or "seed-neighborhood"
    industry_peer_limit = (
        args.industry_peer_limit
        if args.industry_peer_limit is not None
        else int(config.get("industry_peer_limit", 200))
    )
    industry_min_seed_count = (
        args.industry_min_seed_count
        if args.industry_min_seed_count is not None
        else int(config.get("industry_min_seed_count", 1))
    )

    use_chunks = args.chunk_size is not None and args.chunk_size > 0
    raw_path = args.raw_output

    if args.input_csv:
        # Legacy: pre-exported CSV path. Chunking is irrelevant here.
        rows = load_wikidata_csv(Path(args.input_csv))
        raw_path = args.input_csv
        chunk_summary: dict | None = None
    elif not use_chunks:
        # Legacy single-query path (preserved for backward compatibility).
        query = build_wikidata_sparql_query(
            seed_qids=seed_qids,
            property_ids=property_ids,
            expansion_mode=expansion_mode,
            industry_peer_limit=industry_peer_limit,
            industry_min_seed_count=industry_min_seed_count,
        )
        rows = fetch_wikidata_csv(query)
        raw_path = write_raw_wikidata_rows(rows, Path(args.raw_output))
        chunk_summary = None
    else:
        # New chunked / resumable path.
        ckpt_path = Path(args.checkpoint_path)
        signature = _config_signature(seed_qids, property_ids, expansion_mode)

        rows = []
        processed: set[str] = set()
        zero_row_seeds_log: list[str] = []
        if args.resume:
            ckpt = _load_checkpoint(ckpt_path)
            if ckpt and ckpt.get("config_signature") == signature:
                processed = set(ckpt.get("seeds_processed", []))
                zero_row_seeds_log = list(ckpt.get("zero_rows_seeds", []))
                partial_raw = Path(ckpt.get("partial_raw_path") or args.raw_output)
                if partial_raw.exists():
                    rows = load_wikidata_csv(partial_raw)
                print(
                    f"[chunked] Resuming from checkpoint: "
                    f"{len(processed)}/{len(seed_qids)} seeds done, "
                    f"{len(rows)} raw rows loaded.",
                    flush=True,
                )
            elif ckpt:
                print(
                    "[chunked] Existing checkpoint has a different config "
                    "signature; starting fresh.",
                    flush=True,
                )

        remaining = [q for q in seed_qids if q not in processed]
        chunks = _split_into_chunks(remaining, args.chunk_size)
        print(
            f"[chunked] Plan: {len(remaining)} remaining seeds in "
            f"{len(chunks)} chunk(s) of size <= {args.chunk_size}; "
            f"max-chunks-this-run={args.max_chunks if args.max_chunks else 'unlimited'}.",
            flush=True,
        )

        chunks_done = 0
        for idx, chunk in enumerate(chunks, start=1):
            if args.max_chunks is not None and chunks_done >= args.max_chunks:
                break
            print(
                f"[chunked] Chunk {idx}/{len(chunks)}: {len(chunk)} seeds "
                f"({chunk[0]}…{chunk[-1] if len(chunk)>1 else chunk[0]})",
                flush=True,
            )
            chunk_rows, status = _run_chunk(
                chunk,
                property_ids=property_ids,
                expansion_mode=expansion_mode,
                industry_peer_limit=industry_peer_limit,
                industry_min_seed_count=industry_min_seed_count,
                timeout=args.chunk_timeout_seconds,
            )

            def _persist(status_label: str) -> None:
                write_raw_wikidata_rows(rows, Path(args.raw_output))
                _save_checkpoint(
                    ckpt_path,
                    {
                        "config_signature": signature,
                        "seeds_total": len(seed_qids),
                        "seeds_processed": sorted(processed),
                        "seeds_remaining": [
                            q for q in seed_qids if q not in processed
                        ],
                        "zero_rows_seeds": zero_row_seeds_log,
                        "partial_raw_path": str(args.raw_output),
                        "last_chunk_at": datetime.now(timezone.utc).isoformat(),
                        "last_chunk_status": status_label,
                    },
                )

            if status["status"] == "rate_limited":
                _persist("rate_limited")
                print(
                    "[chunked] Rate-limited or transient network error: "
                    f"{status.get('error')}",
                    flush=True,
                )
                print(
                    f"[chunked] Progress: {len(processed)}/{len(seed_qids)} "
                    f"seeds done. Re-run with the same args after IP change "
                    f"or cooldown to resume.",
                    flush=True,
                )
                return EXIT_RATE_LIMITED

            if status["status"] == "error":
                # Non-rate-limit error (parse error, etc). Mark chunk seeds
                # as processed-with-failure so we don't loop forever, and
                # continue with remaining chunks.
                print(
                    f"[chunked] Chunk error (non-transient): {status.get('error')}. "
                    f"Marking {len(chunk)} seeds as failed and continuing.",
                    flush=True,
                )
                processed.update(chunk)
                _persist("error")
                continue

            # status == "ok"
            rows.extend(chunk_rows)
            processed.update(chunk)
            zero_seeds = status.get("zero_rows_seeds") or []
            if zero_seeds:
                print(
                    f"[chunked]  WARN {len(zero_seeds)}/{len(chunk)} seeds "
                    f"returned zero rows after retry: "
                    f"{zero_seeds[:5]}{'…' if len(zero_seeds) > 5 else ''}",
                    flush=True,
                )
                zero_row_seeds_log.extend(
                    z for z in zero_seeds if z not in zero_row_seeds_log
                )
            print(
                f"[chunked]  ok: rows={status['rows']} "
                f"seeds_with_rows={status['seeds_with_rows']} "
                f"seeds_zero={status['seeds_zero_rows']} "
                f"running_total_rows={len(rows)}",
                flush=True,
            )
            chunks_done += 1
            _persist("ok")
            if chunks_done < len(chunks) and (
                args.max_chunks is None or chunks_done < args.max_chunks
            ):
                time.sleep(args.per_chunk_pause_seconds)

        all_done = len(processed) >= len(seed_qids)
        if not all_done:
            remaining_count = len(seed_qids) - len(processed)
            print(
                f"[chunked] Max chunks reached. {remaining_count} seeds "
                f"remaining. Re-run to continue.",
                flush=True,
            )
            return EXIT_MAX_CHUNKS_REACHED

        # All seeds processed: clear checkpoint, persist final raw, fall
        # through to normalization + alias fetch + write artifacts below.
        write_raw_wikidata_rows(rows, Path(args.raw_output))
        if ckpt_path.exists():
            ckpt_path.unlink()
        chunk_summary = {
            "chunks_planned": len(chunks),
            "chunks_done_this_run": chunks_done,
            "zero_rows_seeds_total": len(zero_row_seeds_log),
            "zero_rows_seeds_sample": zero_row_seeds_log[:20],
        }
        raw_path = args.raw_output

    # Common path: rows is populated (legacy or chunked). Normalize and write.
    artifacts = normalize_wikidata_rows(rows, seed_qids=seed_qids)

    aliases_fetched = 0
    if not args.skip_aliases:
        entity_qids = artifacts.nodes.loc[
            artifacts.nodes["node_type"] == "entity", "node_id"
        ].astype(str).tolist()
        aliases = fetch_wikidata_aliases(entity_qids, batch_size=args.alias_batch_size)
        nodes_with_aliases = attach_aliases_to_nodes(artifacts.nodes, aliases)
        artifacts = artifacts.__class__(nodes=nodes_with_aliases, edges=artifacts.edges)
        aliases_fetched = sum(1 for v in aliases.values() if v)

    outputs = write_graph_artifacts(artifacts, Path(args.output_dir))

    summary = {
        "seed_qids": seed_qids,
        "property_ids": property_ids,
        "property_labels": {pid: PROPERTY_CATALOG.get(pid, pid) for pid in property_ids},
        "expansion_mode": expansion_mode,
        "industry_peer_limit": industry_peer_limit,
        "industry_min_seed_count": industry_min_seed_count,
        "raw_rows": len(rows),
        "nodes": len(artifacts.nodes),
        "edges": len(artifacts.edges),
        "nodes_with_aliases": aliases_fetched,
        "raw_data": str(raw_path),
        "outputs": outputs,
    }
    if chunk_summary is not None:
        summary["chunked"] = chunk_summary
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _load_config(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    raise SystemExit(main())
