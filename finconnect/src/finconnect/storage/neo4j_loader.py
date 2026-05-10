"""Idempotent Neo4j loaders for FinConnect's canonical CSV/NPY artifacts.

Each ``load_*`` function reads its source files (paths from
``pipeline_defaults``), normalizes the rows, and streams them into Neo4j
through batched ``UNWIND $batch ... MERGE`` Cypher. ``MERGE`` on the
primary key + ``SET`` on properties means re-running is safe.

Returns the number of rows ingested so callers (the orchestrator and the
``commit_and_load`` helper) can log it and write the manifest.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
from neo4j import Session

from finconnect.linking.entity_linker import normalize_match_text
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


DEFAULT_BATCH_SIZE = 500


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _clean_value(value: object) -> object:
    """Coerce pandas/numpy NaN-like sentinels to native ``None``.

    Neo4j MERGE/SET on a property set to NaN raises; ``None`` is the right
    Cypher representation for absent values.
    """
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, np.floating) and np.isnan(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _records_from_df(df: pd.DataFrame, columns: Sequence[str]) -> List[dict]:
    """Project ``df`` to ``columns`` and return list-of-dict with NaN→None."""
    subset = df[list(columns)]
    return [
        {col: _clean_value(row[col]) for col in columns}
        for row in subset.to_dict(orient="records")
    ]


def _run_unwind(
    session: Session,
    cypher: str,
    rows: Sequence[dict],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> int:
    """Run ``cypher`` over ``rows`` in batches via UNWIND. Returns row count."""
    total = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start : start + batch_size]
        session.run(cypher, batch=batch).consume()
        total += len(batch)
    return total


def _vector_to_list(vec: np.ndarray) -> List[float]:
    return [float(x) for x in vec.tolist()]


def _read_npy(path: str | Path) -> np.ndarray:
    arr = np.load(path)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2-D embedding matrix at {path}, got shape {arr.shape}"
        )
    return arr


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_entities(session: Session) -> int:
    """Load :Entity nodes from nodes.csv joined with entities.{csv,npy}.

    Properties set: node_id, label, label_normalized, node_type, is_seed,
    source_system, embedding, embedding_text. ``label_normalized`` is
    computed via the linker's canonical ``normalize_match_text`` so it
    stays consistent with how article-entity matches are normalized.
    """
    nodes_df = pd.read_csv(GRAPH_NODES_CSV)
    emb_meta_df = pd.read_csv(GRAPH_ENTITY_EMBEDDINGS_CSV)
    emb_matrix = _read_npy(GRAPH_ENTITY_EMBEDDINGS_NPY)
    if len(emb_meta_df) != emb_matrix.shape[0]:
        raise ValueError(
            f"Entity embedding metadata rows ({len(emb_meta_df)}) do not "
            f"match matrix rows ({emb_matrix.shape[0]})."
        )

    embedding_by_id: dict[str, List[float]] = {}
    text_by_id: dict[str, str] = {}
    for idx, row in emb_meta_df.iterrows():
        node_id = str(row["node_id"])
        embedding_by_id[node_id] = _vector_to_list(emb_matrix[idx])
        text_by_id[node_id] = str(row["text"]) if row.get("text") is not None else ""

    rows: List[dict] = []
    for record in nodes_df.to_dict(orient="records"):
        node_id = str(record["node_id"])
        label = str(record["label"])
        rows.append(
            {
                "node_id": node_id,
                "label": label,
                "label_normalized": normalize_match_text(label),
                "node_type": _clean_value(record.get("node_type")),
                "is_seed": bool(record.get("is_seed")),
                "source_system": _clean_value(record.get("source_system")),
                "embedding": embedding_by_id.get(node_id),
                "embedding_text": text_by_id.get(node_id, ""),
            }
        )

    cypher = """
    UNWIND $batch AS row
    MERGE (n:Entity {node_id: row.node_id})
    SET n.label = row.label,
        n.label_normalized = row.label_normalized,
        n.node_type = row.node_type,
        n.is_seed = row.is_seed,
        n.source_system = row.source_system,
        n.embedding_text = row.embedding_text,
        n.embedding = row.embedding
    """
    return _run_unwind(session, cypher, rows)


def load_relations(session: Session) -> int:
    """Load :Relation reified-relation-type nodes from relations.{csv,npy}.

    The ``relations.csv`` ``text`` column doubles as ``embedding_text`` and
    ``property_label`` (it is the human-readable name fed to the encoder).
    """
    meta_df = pd.read_csv(GRAPH_RELATION_EMBEDDINGS_CSV)
    matrix = _read_npy(GRAPH_RELATION_EMBEDDINGS_NPY)
    if len(meta_df) != matrix.shape[0]:
        raise ValueError(
            f"Relation embedding metadata rows ({len(meta_df)}) do not "
            f"match matrix rows ({matrix.shape[0]})."
        )

    rows: List[dict] = []
    for idx, record in enumerate(meta_df.to_dict(orient="records")):
        text = str(record.get("text") or "")
        rows.append(
            {
                "relation_id": str(record["relation_id"]),
                "property_id": str(record["property_id"]),
                "property_label": text,
                "embedding_text": text,
                "direction": str(record["direction"]),
                "embedding": _vector_to_list(matrix[idx]),
            }
        )

    cypher = """
    UNWIND $batch AS row
    MERGE (r:Relation {relation_id: row.relation_id})
    SET r.property_id = row.property_id,
        r.property_label = row.property_label,
        r.embedding_text = row.embedding_text,
        r.direction = row.direction,
        r.embedding = row.embedding
    """
    return _run_unwind(session, cypher, rows)


def load_relates_to_edges(session: Session) -> int:
    """Load (:Entity)-[:RELATES_TO]->(:Entity) edges from edges.csv.

    Edges are MERGEd on the (source, property_id, target) triple so a
    re-run does not duplicate. Only properties listed in plan §2 are set.
    """
    edges_df = pd.read_csv(GRAPH_EDGES_CSV)

    columns = [
        "source_id",
        "target_id",
        "property_id",
        "property_label",
        "expansion_mode",
        "source_seed_id",
        "source_industry_id",
        "source_industry_label",
        "source_system",
    ]
    rows = _records_from_df(edges_df, columns)

    cypher = """
    UNWIND $batch AS row
    MATCH (s:Entity {node_id: row.source_id})
    MATCH (t:Entity {node_id: row.target_id})
    MERGE (s)-[r:RELATES_TO {property_id: row.property_id}]->(t)
    SET r.property_label = row.property_label,
        r.expansion_mode = row.expansion_mode,
        r.source_seed_id = row.source_seed_id,
        r.source_industry_id = row.source_industry_id,
        r.source_industry_label = row.source_industry_label,
        r.source_system = row.source_system
    """
    return _run_unwind(session, cypher, rows)


def load_articles(session: Session) -> int:
    """Load :Article nodes (light metadata + 384-dim full-article embedding).

    Full body / summary stays in CSV, never enters Neo4j (plan §1).
    Articles missing an embedding still get loaded (embedding=None) so
    the graph side remains complete; vector_baseline only ranks articles
    that have a vector.
    """
    corpus_df = pd.read_csv(NORMALIZED_CORPUS_CSV)
    emb_meta_df = pd.read_csv(EMBEDDINGS_FASTEMBED_METADATA_CSV)
    emb_matrix = _read_npy(EMBEDDINGS_FASTEMBED_NPY)
    if len(emb_meta_df) != emb_matrix.shape[0]:
        raise ValueError(
            f"Article embedding metadata rows ({len(emb_meta_df)}) do not "
            f"match matrix rows ({emb_matrix.shape[0]})."
        )

    embedding_by_id: dict[str, List[float]] = {}
    for idx, row in emb_meta_df.iterrows():
        embedding_by_id[str(row["article_id"])] = _vector_to_list(emb_matrix[idx])

    rows: List[dict] = []
    for record in corpus_df.to_dict(orient="records"):
        article_id = str(record["article_id"])
        rows.append(
            {
                "article_id": article_id,
                "title": _clean_value(record.get("title")),
                "source": _clean_value(record.get("source")),
                "source_type": _clean_value(record.get("source_type")),
                "published_at": _clean_value(record.get("published_at")),
                "language": _clean_value(record.get("language")),
                "embedding": embedding_by_id.get(article_id),
            }
        )

    # Note: published_at is stored as the ISO string (driver converts to
    # neo4j.time types if we wrap it; for now string keeps the loader simple
    # and avoids tz-parse edge cases. Retrievers compare/sort lexicographically.
    cypher = """
    UNWIND $batch AS row
    MERGE (a:Article {article_id: row.article_id})
    SET a.title = row.title,
        a.source = row.source,
        a.source_type = row.source_type,
        a.published_at = row.published_at,
        a.language = row.language,
        a.embedding = row.embedding
    """
    return _run_unwind(session, cypher, rows)


def load_chunks(session: Session) -> int:
    """Load :Chunk nodes + (:Chunk)-[:CHUNK_OF]->(:Article) edges.

    The metadata's ``chunk_id`` is per-article (0,1,...). To satisfy the
    UNIQUE constraint on :Chunk(chunk_id) we synthesize a globally unique
    id ``<article_id>::<chunk_index>``. ``chunk_index`` is preserved as a
    separate property so callers can recover the local index.
    """
    meta_df = pd.read_csv(EMBEDDINGS_CHUNKED_METADATA_CSV)
    matrix = _read_npy(EMBEDDINGS_CHUNKED_NPY)
    if len(meta_df) != matrix.shape[0]:
        raise ValueError(
            f"Chunk embedding metadata rows ({len(meta_df)}) do not "
            f"match matrix rows ({matrix.shape[0]})."
        )

    rows: List[dict] = []
    for idx, record in enumerate(meta_df.to_dict(orient="records")):
        article_id = str(record["article_id"])
        chunk_index = int(record["chunk_id"])
        rows.append(
            {
                "chunk_id": f"{article_id}::{chunk_index}",
                "article_id": article_id,
                "chunk_index": chunk_index,
                "embedding": _vector_to_list(matrix[idx]),
            }
        )

    cypher = """
    UNWIND $batch AS row
    MERGE (c:Chunk {chunk_id: row.chunk_id})
    SET c.article_id = row.article_id,
        c.chunk_index = row.chunk_index,
        c.embedding = row.embedding
    WITH c, row
    MATCH (a:Article {article_id: row.article_id})
    MERGE (c)-[:CHUNK_OF]->(a)
    """
    return _run_unwind(session, cypher, rows)


def load_mentions(session: Session) -> int:
    """Load (:Article)-[:MENTIONS]->(:Entity) edges from article_entities.csv.

    Plan §2 fixes the property set: confidence, mention, matched_text_norm,
    char offsets, link_method, linker_version, graph_coherence_*. Linker
    bookkeeping fields (qid, candidate_count, disambiguation_reason, ...)
    stay in the CSV and are not propagated to Neo4j.
    """
    df = pd.read_csv(ARTICLE_ENTITIES_CSV)

    columns = [
        "article_id",
        "node_id",
        "confidence",
        "mention",
        "matched_text_norm",
        "start_char_norm",
        "end_char_norm",
        "link_method",
        "linker_version",
        "graph_coherence_score",
        "graph_coherence_multiplier",
    ]
    rows = _records_from_df(df, columns)

    # Identity is (article, entity, link_method, position). matched_text_norm
    # is descriptive metadata (null for embedding-linked rows by design) and
    # cannot live in the MERGE key — Neo4j rejects null relationship keys.
    # link_method is in the key so the same (article, entity) discovered by
    # the textual linker and by the embedding linker remain distinct edges.
    # coalesce(-1) keeps the key safe against future null positions.
    cypher = """
    UNWIND $batch AS row
    MATCH (a:Article {article_id: row.article_id})
    MATCH (e:Entity {node_id: row.node_id})
    MERGE (a)-[m:MENTIONS {
        link_method: row.link_method,
        start_char_norm: coalesce(row.start_char_norm, -1),
        end_char_norm:   coalesce(row.end_char_norm,   -1)
    }]->(e)
    SET m.mention                    = row.mention,
        m.matched_text_norm          = row.matched_text_norm,
        m.confidence                 = row.confidence,
        m.linker_version             = row.linker_version,
        m.graph_coherence_score      = row.graph_coherence_score,
        m.graph_coherence_multiplier = row.graph_coherence_multiplier
    """
    return _run_unwind(session, cypher, rows)


# Public registry the orchestrator iterates over. Order matters: nodes
# before edges, articles before chunks/mentions.
LOADERS: dict[str, callable] = {
    "entities": load_entities,
    "relations": load_relations,
    "relates_to_edges": load_relates_to_edges,
    "articles": load_articles,
    "chunks": load_chunks,
    "mentions": load_mentions,
}
