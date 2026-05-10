"""Thin wrapper around the official `neo4j` driver.

Reads connection settings from `pipeline_defaults` and the `NEO4J_PASSWORD`
environment variable (typically loaded from `.env`). Exposes a context
manager that yields a session bound to the configured database.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from neo4j import Driver, GraphDatabase, Session

from finconnect.pipeline_defaults import (
    NEO4J_DATABASE,
    NEO4J_URI,
    NEO4J_USER,
)


def _load_dotenv_into_environ(env_path: Path) -> None:
    """Minimal .env loader. Only sets keys not already in os.environ."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_password() -> str:
    """Return NEO4J_PASSWORD from env, loading repo-root .env if needed."""
    if "NEO4J_PASSWORD" not in os.environ:
        # Walk up from this file to find a repo-root .env. The package lives
        # at finconnect/src/finconnect/storage/, so the repo root is 4 up.
        candidate = Path(__file__).resolve().parents[4] / ".env"
        _load_dotenv_into_environ(candidate)
    password = os.environ.get("NEO4J_PASSWORD")
    if not password:
        raise RuntimeError(
            "NEO4J_PASSWORD is not set. Add it to .env at the repo root "
            "or export it in your shell."
        )
    return password


def build_driver() -> Driver:
    """Build a Neo4j driver using configured URI/user and env password."""
    return GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, get_password()))


@contextmanager
def neo4j_session(database: str = NEO4J_DATABASE) -> Iterator[Session]:
    """Context manager yielding a Neo4j session bound to `database`."""
    driver = build_driver()
    try:
        with driver.session(database=database) as session:
            yield session
    finally:
        driver.close()
