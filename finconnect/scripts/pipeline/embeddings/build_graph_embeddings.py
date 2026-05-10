#!/usr/bin/env python3
"""Pre-compute relation and entity embeddings for the query-aware GraphRAG retriever.

Encodes relation labels (with reverse variants) and entity labels with the same
fastembed encoder used for articles, then persists L2-normalised float32
matrices alongside aligned metadata. Outputs:

- ``data/grafo/embeddings/relations.{npy,csv}``
- ``data/grafo/embeddings/entities.{npy,csv}``

The ``.npy`` matrix is row-aligned with the ``.csv`` metadata; vectors are
loaded with :func:`finconnect.retrieval.graphrag_qa_search.load_graph_embedding_index`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.providers import build_provider
from finconnect.pipeline_defaults import (
    DEFAULT_EMBEDDING_MODEL,
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
)
from finconnect.retrieval.graphrag_search import REVERSE_PROPERTY_SUFFIX


GRAPH_EMBEDDINGS_DIR = REPO_ROOT / "data" / "grafo" / "embeddings"
RELATIONS_NPY = GRAPH_EMBEDDINGS_DIR / "relations.npy"
RELATIONS_CSV = GRAPH_EMBEDDINGS_DIR / "relations.csv"
ENTITIES_NPY = GRAPH_EMBEDDINGS_DIR / "entities.npy"
ENTITIES_CSV = GRAPH_EMBEDDINGS_DIR / "entities.csv"

REVERSE_LABEL_OVERRIDES = {
    "P452": "industry peer",
}


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-compute relation and entity embeddings for graphrag_qa.",
    )
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV, help="Graph nodes CSV.")
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV, help="Graph edges CSV.")
    parser.add_argument(
        "--provider",
        default="fastembed",
        choices=["fastembed", "debug-hash"],
        help="Embedding provider.",
    )
    parser.add_argument(
        "--model-name",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Hugging Face model id for the fastembed provider.",
    )
    parser.add_argument(
        "--debug-dimension",
        type=int,
        default=64,
        help="Vector size for the debug-hash provider.",
    )
    parser.add_argument(
        "--relations-vectors",
        default=str(RELATIONS_NPY),
        help="Output .npy matrix for relation embeddings.",
    )
    parser.add_argument(
        "--relations-metadata",
        default=str(RELATIONS_CSV),
        help="Output .csv metadata for relation embeddings.",
    )
    parser.add_argument(
        "--entities-vectors",
        default=str(ENTITIES_NPY),
        help="Output .npy matrix for entity embeddings.",
    )
    parser.add_argument(
        "--entities-metadata",
        default=str(ENTITIES_CSV),
        help="Output .csv metadata for entity embeddings.",
    )
    parser.add_argument(
        "--load-neo4j",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After writing the relation and entity embedding artifacts, "
            "refresh :Relation and :Entity in Neo4j (re-MERGE on PK + SET "
            "embedding). Skips with a warning if Neo4j is unreachable."
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    edges = pd.read_csv(Path(args.edges))
    nodes = pd.read_csv(Path(args.nodes))

    provider = build_provider(
        args.provider,
        dimension=args.debug_dimension,
        model_name=args.model_name,
    )

    relations_df = _build_relations_table(edges)
    relation_vectors = _embed(provider, relations_df["text"].tolist())

    entities_df = _build_entities_table(nodes)
    entity_vectors = _embed(provider, entities_df["text"].tolist())

    _write_index(relations_df, relation_vectors, Path(args.relations_vectors), Path(args.relations_metadata))
    _write_index(entities_df, entity_vectors, Path(args.entities_vectors), Path(args.entities_metadata))

    print(
        {
            "relations": len(relations_df),
            "entities": len(entities_df),
            "relations_vectors": args.relations_vectors,
            "entities_vectors": args.entities_vectors,
            "dimension": int(relation_vectors.shape[1]) if relation_vectors.size else 0,
            "model": getattr(provider, "model_name", provider.name),
        }
    )

    if args.load_neo4j:
        from finconnect.storage.neo4j_writer import run_neo4j_load

        # Refreshing :Entity also re-MERGEs label/is_seed/source_system from
        # nodes.csv, which is harmless and keeps both fronts in sync if the
        # graph CSV was regenerated upstream.
        print("[graph-emb] Loading entities + relations into Neo4j")
        run_neo4j_load(["entities", "relations"], on_unreachable="warn")
    return 0


def _build_relations_table(edges: pd.DataFrame) -> pd.DataFrame:
    pairs = (
        edges[["property_id", "property_label"]]
        .dropna(subset=["property_id"])
        .drop_duplicates()
        .reset_index(drop=True)
    )
    forward = pairs.assign(
        relation_id=pairs["property_id"].astype(str),
        text=pairs["property_label"].astype(str),
        direction="forward",
    )
    reverse = pairs.assign(
        relation_id=pairs["property_id"].astype(str) + REVERSE_PROPERTY_SUFFIX,
        text=pairs.apply(_reverse_label_text, axis=1),
        direction="reverse",
    )
    table = pd.concat([forward, reverse], ignore_index=True)
    table = table[["relation_id", "property_id", "text", "direction"]]
    return table.reset_index(drop=True)


def _reverse_label_text(row: pd.Series) -> str:
    property_id = str(row["property_id"])
    label = str(row["property_label"])
    if property_id in REVERSE_LABEL_OVERRIDES:
        return REVERSE_LABEL_OVERRIDES[property_id]
    return f"{label} (reverse)"


def _build_entities_table(nodes: pd.DataFrame) -> pd.DataFrame:
    columns = [c for c in ("node_id", "label", "node_type") if c in nodes.columns]
    table = nodes[columns].dropna(subset=["node_id", "label"]).drop_duplicates(subset=["node_id"])
    table = table.reset_index(drop=True)
    table["text"] = table["label"].astype(str)
    return table


def _embed(provider, texts: list[str]) -> np.ndarray:
    vectors = provider.embed_texts(texts)
    return _l2_normalize_rows(np.asarray(vectors, dtype=np.float32))


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


def _write_index(
    metadata: pd.DataFrame,
    vectors: np.ndarray,
    vectors_path: Path,
    metadata_path: Path,
) -> None:
    if len(metadata) != vectors.shape[0]:
        raise ValueError("Metadata and vector matrix are misaligned.")
    vectors_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(vectors_path, vectors.astype(np.float32))
    metadata.to_csv(metadata_path, index=False)


if __name__ == "__main__":
    raise SystemExit(main())
