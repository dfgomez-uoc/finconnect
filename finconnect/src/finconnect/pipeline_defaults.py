"""Canonical artifact defaults for the FinConnect pipeline.

All paths are unversioned. Historical versioned snapshots live under
`data/legacy/` for reference only; production code must never import those
paths directly.
"""

from __future__ import annotations


NORMALIZED_CORPUS_CSV = "data/noticias/procesadas/noticias_normalizadas.csv"
NORMALIZED_CORPUS_JSONL = "data/noticias/procesadas/noticias_normalizadas.jsonl"

GRAPH_DIR = "data/grafo"
GRAPH_NODES_CSV = "data/grafo/nodes.csv"
GRAPH_EDGES_CSV = "data/grafo/edges.csv"
GRAPH_VISUALIZATION_HTML = "data/grafo/visualizaciones/subgrafo_causal.html"

ENTITY_ALIASES_JSON = "finconnect/configs/entity_aliases.json"
ENTITY_ALIASES_EXECUTIVES_JSON = "finconnect/configs/entity_aliases_executives.json"
GRAPH_RELATION_POLICY_JSON = "finconnect/configs/graph_relation_policy.json"

ENTITY_CATALOG_CSV = "data/noticias/procesadas/entity_catalog.csv"
ARTICLE_ENTITIES_DATASET = "article_entities"
ARTICLE_ENTITIES_CSV = "data/noticias/procesadas/article_entities.csv"
ARTICLE_ENTITIES_JSONL = "data/noticias/procesadas/article_entities.jsonl"
ARTICLE_ENTITIES_MANIFEST_JSON = "data/noticias/procesadas/article_entities_manifest.json"

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_EMBEDDING_MODEL_LARGE = "BAAI/bge-large-en-v1.5"

EMBEDDINGS_FASTEMBED_NPY = "data/noticias/embeddings/article_embeddings_fastembed.npy"
EMBEDDINGS_FASTEMBED_METADATA_CSV = "data/noticias/embeddings/article_embeddings_fastembed_metadata.csv"
EMBEDDINGS_FASTEMBED_MANIFEST_JSON = "data/noticias/embeddings/article_embeddings_fastembed_manifest.json"

EMBEDDINGS_FASTEMBED_LARGE_NPY = "data/noticias/embeddings/article_embeddings_fastembed_large.npy"
EMBEDDINGS_FASTEMBED_LARGE_METADATA_CSV = "data/noticias/embeddings/article_embeddings_fastembed_large_metadata.csv"
EMBEDDINGS_FASTEMBED_LARGE_MANIFEST_JSON = "data/noticias/embeddings/article_embeddings_fastembed_large_manifest.json"

EMBEDDINGS_CHUNKED_NPY = "data/noticias/embeddings/article_chunk_embeddings.npy"
EMBEDDINGS_CHUNKED_METADATA_CSV = "data/noticias/embeddings/article_chunk_embeddings_metadata.csv"
EMBEDDINGS_CHUNKED_MANIFEST_JSON = "data/noticias/embeddings/article_chunk_embeddings_manifest.json"

BM25_INDEX_PATH = "data/noticias/lexical/bm25_index.pkl"
BM25_INDEX_MANIFEST = "data/noticias/lexical/bm25_index_manifest.json"

EVAL_QUERIES_JSON = "data/conjunto_evaluacion/consultas.json"
EVAL_JUDGMENTS_JSON = "data/conjunto_evaluacion/judgments.json"
EVAL_LINKING_GOLD_JSON = "data/conjunto_evaluacion/linking_gold.json"
EVAL_LINKING_REPORT_JSON = "data/conjunto_evaluacion/reportes/linking_report.json"
EVAL_LINKING_REPORT_MD = "data/conjunto_evaluacion/reportes/linking_report.md"
EVAL_RETRIEVAL_REPORT_JSON = "data/conjunto_evaluacion/reportes/retrieval_report.json"
EVAL_RETRIEVAL_REPORT_MD = "data/conjunto_evaluacion/reportes/retrieval_report.md"

GRAPH_RELATION_EMBEDDINGS_NPY = "data/grafo/embeddings/relations.npy"
GRAPH_RELATION_EMBEDDINGS_CSV = "data/grafo/embeddings/relations.csv"
GRAPH_ENTITY_EMBEDDINGS_NPY = "data/grafo/embeddings/entities.npy"
GRAPH_ENTITY_EMBEDDINGS_CSV = "data/grafo/embeddings/entities.csv"
GRAPHRAG_QA_CONFIG_JSON = "finconnect/configs/graphrag_qa_config.json"

# Neo4j storage backend (Docker Compose, see docker-compose.yml).
# Community edition supports a single user database, so the default DB
# name `neo4j` is used. NEO4J_PASSWORD lives in .env, never in repo.
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_DATABASE = "neo4j"
NEO4J_LOAD_MANIFEST_JSON = "data/grafo/neo4j_load_manifest.json"
