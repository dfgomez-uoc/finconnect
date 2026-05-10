"""Fill Neo4j from the canonical CSV and NPY artefacts under ``data/``.

Used on a fresh clone after ``make neo4j-up`` and
``init_neo4j_schema.py``. The build pipeline scripts also call the
same loaders inline, so this orchestrator is only needed for the
bootstrap and for targeted slice rebuilds.

Usage::

    python finconnect/scripts/reproduce/load_neo4j.py --what all
    python finconnect/scripts/reproduce/load_neo4j.py --what graph mentions
    python finconnect/scripts/reproduce/load_neo4j.py --what article_embeddings

The ``--what`` aliases cover both per-loader granularity (graph,
mentions, article_embeddings, chunk_embeddings, entity_embeddings,
relation_embeddings) and friendlier groupings (``all``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, Sequence

from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    EMBEDDINGS_CHUNKED_METADATA_CSV,
    EMBEDDINGS_CHUNKED_NPY,
    EMBEDDINGS_FASTEMBED_METADATA_CSV,
    EMBEDDINGS_FASTEMBED_NPY,
    GRAPH_EDGES_CSV,
    GRAPH_ENTITY_EMBEDDINGS_CSV,
    GRAPH_ENTITY_EMBEDDINGS_NPY,
    GRAPH_NODES_CSV,
    GRAPH_RELATION_EMBEDDINGS_CSV,
    GRAPH_RELATION_EMBEDDINGS_NPY,
    NORMALIZED_CORPUS_CSV,
)
from finconnect.storage import neo4j_loader
from finconnect.storage.neo4j_client import neo4j_session
from finconnect.storage.neo4j_writer import update_manifest_entry, _server_version


# Post-load count queries: Cypher that returns the actual Neo4j-side node
# or edge count for this loader's domain. Used for the manifest's
# ``neo4j_count`` field, which can differ from CSV input rows when MERGE
# collapses provenance duplicates (e.g. RELATES_TO edges share a logical
# (source, target, property_id) triple across many seed/industry rows).
COUNT_QUERIES: dict[str, str] = {
    "entities":         "MATCH (n:Entity) RETURN count(n) AS c",
    "relations":        "MATCH (r:Relation) RETURN count(r) AS c",
    "relates_to_edges": "MATCH ()-[r:RELATES_TO]->() RETURN count(r) AS c",
    "articles":         "MATCH (a:Article) RETURN count(a) AS c",
    "chunks":           "MATCH (c:Chunk) RETURN count(c) AS c",
    "mentions":         "MATCH ()-[r:MENTIONS]->() RETURN count(r) AS c",
}


# (manifest_key, loader_fn, csv_path, npy_path)
LOAD_PLAN: list[tuple[str, callable, str | None, str | None]] = [
    ("entities",         neo4j_loader.load_entities,         GRAPH_NODES_CSV,                    GRAPH_ENTITY_EMBEDDINGS_NPY),
    ("relations",        neo4j_loader.load_relations,        GRAPH_RELATION_EMBEDDINGS_CSV,      GRAPH_RELATION_EMBEDDINGS_NPY),
    ("relates_to_edges", neo4j_loader.load_relates_to_edges, GRAPH_EDGES_CSV,                    None),
    ("articles",         neo4j_loader.load_articles,         NORMALIZED_CORPUS_CSV,              EMBEDDINGS_FASTEMBED_NPY),
    ("chunks",           neo4j_loader.load_chunks,           EMBEDDINGS_CHUNKED_METADATA_CSV,    EMBEDDINGS_CHUNKED_NPY),
    ("mentions",         neo4j_loader.load_mentions,         ARTICLE_ENTITIES_CSV,               None),
]


# Friendlier groupings mirroring the plan's --what argument.
GROUPS: dict[str, list[str]] = {
    "all":                 [k for k, *_ in LOAD_PLAN],
    "graph":               ["entities", "relations", "relates_to_edges"],
    "mentions":            ["mentions"],
    "article_embeddings":  ["articles"],
    "chunk_embeddings":    ["chunks"],
    "entity_embeddings":   ["entities"],
    "relation_embeddings": ["relations"],
}


def expand_what(values: Sequence[str]) -> list[str]:
    """Resolve --what tokens (groups or individual loader keys) to keys."""
    individual = {k for k, *_ in LOAD_PLAN}
    resolved: list[str] = []
    for token in values:
        if token in GROUPS:
            for k in GROUPS[token]:
                if k not in resolved:
                    resolved.append(k)
        elif token in individual:
            if token not in resolved:
                resolved.append(token)
        else:
            raise SystemExit(
                f"Unknown --what value: {token!r}. "
                f"Valid: {sorted(GROUPS.keys() | individual)}"
            )
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument(
        "--what",
        nargs="+",
        default=["all"],
        help=(
            "What to load. Pass groups (all, graph, mentions, "
            "article_embeddings, chunk_embeddings, entity_embeddings, "
            "relation_embeddings) or individual loader keys "
            "(entities, relations, relates_to_edges, articles, chunks, "
            "mentions). Multiple values allowed."
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    keys = expand_what(args.what)
    plan_by_key = {k: (fn, csv, npy) for k, fn, csv, npy in LOAD_PLAN}

    # Order matters even for partial selections. Walk LOAD_PLAN order and
    # filter to the requested keys so we never run mentions before articles.
    ordered = [k for k, *_ in LOAD_PLAN if k in keys]

    print(f"Loading into Neo4j: {', '.join(ordered)}")
    with neo4j_session() as session:
        version = _server_version(session)
        print(f"Server: {version}\n")
        for key in ordered:
            loader_fn, csv_path, npy_path = plan_by_key[key]
            print(f"-> {key} ...", end=" ", flush=True)
            rows = loader_fn(session)
            neo4j_count = session.run(COUNT_QUERIES[key]).single()["c"]
            update_manifest_entry(
                key,
                rows_loaded=rows,
                csv_path=csv_path,
                npy_path=npy_path,
                neo4j_server_version=version,
                extra={"neo4j_count": neo4j_count},
            )
            extra = (
                "" if rows == neo4j_count
                else f" (Neo4j has {neo4j_count} after MERGE dedup)"
            )
            print(f"{rows} rows{extra}")

    print("\nVerifying counts in Neo4j:")
    with neo4j_session() as session:
        rows = session.run(
            """
            CALL {
              MATCH (n:Entity)            RETURN 'Entity'         AS k, count(n) AS c
              UNION ALL
              MATCH (r:Relation)          RETURN 'Relation'       AS k, count(r) AS c
              UNION ALL
              MATCH ()-[r:RELATES_TO]->() RETURN 'RELATES_TO'     AS k, count(r) AS c
              UNION ALL
              MATCH (a:Article)           RETURN 'Article'        AS k, count(a) AS c
              UNION ALL
              MATCH (c:Chunk)             RETURN 'Chunk'          AS k, count(c) AS c
              UNION ALL
              MATCH ()-[r:CHUNK_OF]->()   RETURN 'CHUNK_OF'       AS k, count(r) AS c
              UNION ALL
              MATCH ()-[r:MENTIONS]->()   RETURN 'MENTIONS'       AS k, count(r) AS c
            }
            RETURN k, c ORDER BY k
            """
        ).data()
    for r in rows:
        print(f"  {r['k']:<12} {r['c']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
