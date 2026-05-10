"""Bootstrap the Neo4j schema for FinConnect.

Creates the entity, article, chunk, and relation constraints, plus the
four 384-dim cosine vector indexes consumed by the retrievers. Every
statement uses `IF NOT EXISTS` so re-running is safe.

Usage::

    python finconnect/scripts/reproduce/init_neo4j_schema.py

Requires `NEO4J_PASSWORD` in `.env` (or the environment) and a running
Neo4j instance reachable at `pipeline_defaults.NEO4J_URI`.
"""

from __future__ import annotations

import sys
from typing import List, Tuple

from finconnect.storage.neo4j_client import neo4j_session


CONSTRAINTS: List[Tuple[str, str]] = [
    (
        "entity_id",
        "CREATE CONSTRAINT entity_id IF NOT EXISTS "
        "FOR (n:Entity) REQUIRE n.node_id IS UNIQUE",
    ),
    (
        "article_id",
        "CREATE CONSTRAINT article_id IF NOT EXISTS "
        "FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
    ),
    (
        "chunk_id",
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS "
        "FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    ),
    (
        "relation_id",
        "CREATE CONSTRAINT relation_id IF NOT EXISTS "
        "FOR (r:Relation) REQUIRE r.relation_id IS UNIQUE",
    ),
]

INDEXES: List[Tuple[str, str]] = [
    (
        "entity_label_norm",
        "CREATE INDEX entity_label_norm IF NOT EXISTS "
        "FOR (n:Entity) ON (n.label_normalized)",
    ),
    (
        "entity_is_seed",
        "CREATE INDEX entity_is_seed IF NOT EXISTS "
        "FOR (n:Entity) ON (n.is_seed)",
    ),
    (
        "rel_property_id",
        "CREATE INDEX rel_property_id IF NOT EXISTS "
        "FOR ()-[r:RELATES_TO]-() ON (r.property_id)",
    ),
]

VECTOR_INDEXES: List[Tuple[str, str]] = [
    (
        "article_embedding",
        "CREATE VECTOR INDEX article_embedding IF NOT EXISTS "
        "FOR (a:Article) ON (a.embedding) "
        "OPTIONS { indexConfig: { "
        "`vector.dimensions`: 384, "
        "`vector.similarity_function`: 'cosine' } }",
    ),
    (
        "entity_embedding",
        "CREATE VECTOR INDEX entity_embedding IF NOT EXISTS "
        "FOR (n:Entity) ON (n.embedding) "
        "OPTIONS { indexConfig: { "
        "`vector.dimensions`: 384, "
        "`vector.similarity_function`: 'cosine' } }",
    ),
    (
        "relation_embedding",
        "CREATE VECTOR INDEX relation_embedding IF NOT EXISTS "
        "FOR (r:Relation) ON (r.embedding) "
        "OPTIONS { indexConfig: { "
        "`vector.dimensions`: 384, "
        "`vector.similarity_function`: 'cosine' } }",
    ),
    (
        "chunk_embedding",
        "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS "
        "FOR (c:Chunk) ON (c.embedding) "
        "OPTIONS { indexConfig: { "
        "`vector.dimensions`: 384, "
        "`vector.similarity_function`: 'cosine' } }",
    ),
]


def _apply(session, name: str, statement: str) -> None:
    session.run(statement).consume()
    print(f"  ok  {name}")


def main() -> int:
    expected_names = {n for n, _ in CONSTRAINTS + INDEXES + VECTOR_INDEXES}

    with neo4j_session() as session:
        print("Applying constraints:")
        for name, stmt in CONSTRAINTS:
            _apply(session, name, stmt)

        print("Applying indexes:")
        for name, stmt in INDEXES:
            _apply(session, name, stmt)

        print("Applying vector indexes:")
        for name, stmt in VECTOR_INDEXES:
            _apply(session, name, stmt)

        print("\nVerifying SHOW INDEXES:")
        records = session.run(
            "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, "
            "properties, state "
            "RETURN name, type, entityType, labelsOrTypes, properties, state "
            "ORDER BY name"
        ).data()

    actual_names = {r["name"] for r in records}
    missing = expected_names - actual_names
    extra = actual_names - expected_names

    for r in records:
        marker = "*" if r["name"] in expected_names else " "
        print(
            f"  {marker} {r['name']:<22} type={r['type']:<10} "
            f"state={r['state']:<8} "
            f"on={r.get('labelsOrTypes')}/{r.get('properties')}"
        )

    print(
        f"\nExpected {len(expected_names)} entries, "
        f"found {len(actual_names & expected_names)} matching."
    )
    if missing:
        print(f"MISSING: {sorted(missing)}", file=sys.stderr)
        return 1
    if extra:
        # Extra system-managed indexes are fine; just inform.
        print(f"(also present, not managed by this script: {sorted(extra)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
