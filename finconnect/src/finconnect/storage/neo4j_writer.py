"""Atomic CSV/NPY writer + Neo4j loader + manifest update.

This is the helper Phase 3 wires into every ``build_*.py``: each build
script computes its artifact in memory, then calls ``commit_and_load``
which (a) writes the CSV/NPY atomically, (b) runs the Neo4j loader, and
(c) updates ``data/grafo/neo4j_load_manifest.json``. If the Neo4j load
fails, the canonical CSV/NPY is still on disk — the run is resumable.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

from neo4j import Session
from neo4j.exceptions import AuthError, ServiceUnavailable

from finconnect.pipeline_defaults import NEO4J_LOAD_MANIFEST_JSON
from finconnect.storage.neo4j_client import build_driver, neo4j_session


REQUIRED_CONSTRAINT_NAME = "entity_id"
SCHEMA_BOOTSTRAP_HINT = (
    "Run: python finconnect/scripts/init_neo4j_schema.py"
)


def _verify_schema_initialized(session: Session) -> None:
    """Raise a clear error if the bootstrap schema is missing.

    Avoids the cryptic constraint-violation surface when ``load_neo4j.py``
    is run before ``init_neo4j_schema.py``.
    """
    record = session.run(
        "SHOW CONSTRAINTS YIELD name "
        "WHERE name = $name "
        "RETURN count(*) AS c",
        name=REQUIRED_CONSTRAINT_NAME,
    ).single()
    if record is None or record["c"] == 0:
        raise RuntimeError(
            f"Neo4j schema not initialized: required constraint "
            f"'{REQUIRED_CONSTRAINT_NAME}' is missing. "
            f"{SCHEMA_BOOTSTRAP_HINT}"
        )


WriterFn = Callable[[Path], None]
LoaderFn = Callable[[Session], int]


# ---------------------------------------------------------------------------
# Atomic file writes
# ---------------------------------------------------------------------------


def atomic_write(path: Path | str, writer: WriterFn) -> Path:
    """Run ``writer(tmp_path)`` then atomically rename onto ``path``.

    Crash-safe: if ``writer`` raises, the original file (if any) is
    unchanged and the .tmp is deleted. On success, the rename is atomic
    on POSIX so readers never see a half-written file.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        writer(tmp)
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return target


def sha256_file(path: Path | str) -> str:
    """Return the hex SHA-256 of a file's bytes (streamed in 1 MiB chunks)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _read_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"entries": {}, "schema_version": 1}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    def _writer(tmp: Path) -> None:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    atomic_write(path, _writer)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _server_version(session: Session) -> str:
    record = session.run(
        "CALL dbms.components() YIELD name, versions, edition "
        "RETURN name, versions[0] AS version, edition LIMIT 1"
    ).single()
    if record is None:
        return "unknown"
    return f"{record['name']} {record['version']} ({record['edition']})"


def update_manifest_entry(
    key: str,
    *,
    rows_loaded: int,
    csv_path: Path | str | None,
    npy_path: Path | str | None,
    neo4j_server_version: str,
    extra: dict[str, Any] | None = None,
    manifest_path: Path | str = NEO4J_LOAD_MANIFEST_JSON,
) -> dict[str, Any]:
    """Set/refresh one entry in ``neo4j_load_manifest.json`` and persist it."""
    manifest_file = Path(manifest_path)
    manifest = _read_manifest(manifest_file)
    entries: dict[str, Any] = manifest.setdefault("entries", {})

    entry: dict[str, Any] = {
        "rows_loaded": rows_loaded,
        "csv_path": str(csv_path) if csv_path else None,
        "csv_sha256": sha256_file(csv_path) if csv_path else None,
        "npy_path": str(npy_path) if npy_path else None,
        "npy_sha256": sha256_file(npy_path) if npy_path else None,
        "neo4j_server_version": neo4j_server_version,
        "loaded_at_utc": _now_iso(),
    }
    if extra:
        entry.update(extra)
    entries[key] = entry
    manifest["updated_at_utc"] = _now_iso()
    _write_manifest(manifest_file, manifest)
    return entry


# ---------------------------------------------------------------------------
# commit_and_load
# ---------------------------------------------------------------------------


@contextmanager
def _session_scope(session: Optional[Session]) -> Iterator[Session]:
    """Yield a session: caller-provided when given, otherwise managed here."""
    if session is not None:
        yield session
        return
    with neo4j_session() as managed:
        yield managed


def commit_and_load(
    *,
    manifest_key: str,
    neo4j_loader: LoaderFn,
    csv_writer: WriterFn | None = None,
    csv_path: Path | str | None = None,
    npy_writer: WriterFn | None = None,
    npy_path: Path | str | None = None,
    session: Session | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write CSV/NPY atomically, then run the Neo4j loader, then manifest.

    Each ``build_*.py`` (Phase 3) provides ``csv_writer`` / ``npy_writer``
    as small lambdas that know how to serialize the artifact to a path:
    e.g. ``csv_writer=lambda p: df.to_csv(p, index=False)``.

    On Neo4j-loader failure, the artifact is already on disk so the run is
    resumable; the manifest is only updated after a successful load.
    """
    if csv_writer is not None and csv_path is None:
        raise ValueError("csv_writer was provided without csv_path.")
    if npy_writer is not None and npy_path is None:
        raise ValueError("npy_writer was provided without npy_path.")

    if csv_writer is not None:
        atomic_write(csv_path, csv_writer)
    if npy_writer is not None:
        atomic_write(npy_path, npy_writer)

    with _session_scope(session) as live:
        _verify_schema_initialized(live)
        rows = neo4j_loader(live)
        version = _server_version(live)

    return update_manifest_entry(
        manifest_key,
        rows_loaded=rows,
        csv_path=csv_path,
        npy_path=npy_path,
        neo4j_server_version=version,
        extra=extra,
    )


# ---------------------------------------------------------------------------
# run_neo4j_load — used by build_* scripts after they finish writing CSV/NPY
# ---------------------------------------------------------------------------


_FALLBACK_PATH_BY_KEY: dict[str, tuple[str | None, str | None]] = {}


def _resolve_load_plan() -> list[tuple[str, callable, str | None, str | None]]:
    """Lazy import of the orchestrator's LOAD_PLAN so we don't pull in
    pandas at module import time when a caller only wants atomic_write."""
    # The plan lives in the script module; importing it here keeps a
    # single source of truth for loader order and source paths.
    from finconnect.scripts.reproduce.load_neo4j import LOAD_PLAN, COUNT_QUERIES

    return LOAD_PLAN, COUNT_QUERIES


def run_neo4j_load(
    keys: Sequence[str] | None = None,
    *,
    on_unreachable: str = "warn",
    quiet: bool = False,
) -> dict[str, Any]:
    """Load a subset of artifacts into Neo4j and refresh the manifest.

    ``keys`` is an ordered list of manifest keys (entities, relations,
    relates_to_edges, articles, chunks, mentions). If ``None``, all keys
    are loaded in dependency order.

    On connection failure the behaviour is governed by ``on_unreachable``:
    ``"warn"`` (default) prints a single-line notice and returns
    ``{"status": "skipped"}``; ``"error"`` re-raises. This makes
    ``--load-neo4j`` a safe default for build_* scripts without forcing
    every developer to keep Docker running.
    """
    load_plan, count_queries = _resolve_load_plan()
    plan_by_key = {k: (fn, csv, npy) for k, fn, csv, npy in load_plan}
    requested = list(keys) if keys is not None else [k for k, *_ in load_plan]

    unknown = [k for k in requested if k not in plan_by_key]
    if unknown:
        raise ValueError(
            f"Unknown loader keys: {unknown}. Valid: {list(plan_by_key)}"
        )
    ordered = [k for k, *_ in load_plan if k in requested]

    try:
        driver = build_driver()
        with driver.session() as probe:
            probe.run("RETURN 1").consume()
    except AuthError as exc:
        # Auth failure is never transient: a misconfigured NEO4J_PASSWORD
        # would otherwise produce a silent skip and a corrupt parity test.
        raise RuntimeError(
            f"Neo4j authentication failed ({exc.__class__.__name__}): {exc}. "
            "Check NEO4J_PASSWORD in .env matches the running container."
        ) from exc
    except ServiceUnavailable as exc:
        message = f"Neo4j unreachable, skipping load ({exc.__class__.__name__})"
        if on_unreachable == "error":
            raise
        if not quiet:
            print(f"  [neo4j] {message}")
        return {"status": "skipped", "reason": str(exc), "keys": ordered}

    loaded: dict[str, dict[str, Any]] = {}
    try:
        with driver.session() as session:
            _verify_schema_initialized(session)
            version = _server_version(session)
            for key in ordered:
                loader_fn, csv_path, npy_path = plan_by_key[key]
                rows = loader_fn(session)
                neo4j_count = session.run(count_queries[key]).single()["c"]
                update_manifest_entry(
                    key,
                    rows_loaded=rows,
                    csv_path=csv_path,
                    npy_path=npy_path,
                    neo4j_server_version=version,
                    extra={"neo4j_count": neo4j_count},
                )
                loaded[key] = {"rows_loaded": rows, "neo4j_count": neo4j_count}
                if not quiet:
                    suffix = (
                        ""
                        if rows == neo4j_count
                        else f" (Neo4j has {neo4j_count} after MERGE dedup)"
                    )
                    print(f"  [neo4j] {key}: {rows} rows{suffix}")
    finally:
        driver.close()

    return {"status": "ok", "loaded": loaded, "neo4j_server_version": version}
