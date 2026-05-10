# pipeline/embeddings

Builds the dense and lexical retrieval indexes.

## Reads

The normalised corpus and the graph from the previous stages.

## Writes

| Artefact | Path | Shape |
|---|---|---|
| Article embeddings | `data/noticias/embeddings/article_embeddings_fastembed.npy` | 3,815 by 384 |
| Article embeddings (1024-dim ablation) | `data/noticias/embeddings/article_embeddings_fastembed_large.npy` | 3,815 by 1024 |
| Article chunk embeddings | `data/noticias/embeddings/article_chunk_embeddings.npy` | per-chunk by 384 |
| Entity embeddings | `data/grafo/embeddings/entities.npy` | 3,108 by 384 |
| Relation embeddings | `data/grafo/embeddings/relations.npy` | 22 by 384 |
| BM25 index | `data/noticias/lexical/bm25_index.pkl` | 3,815 docs |

Each artefact ships its own manifest with the model identifier, the
tokeniser, and a content hash so drift is detectable.

## Order

1. `build_article_embeddings.py` runs `fastembed` with
   `BAAI/bge-small-en-v1.5` over `title + summary`. Pass
   `--provider fastembed --dataset-name article_embeddings_fastembed`
   to write the canonical files.
2. `build_graph_embeddings.py` produces the entity and relation
   embeddings using the same provider and dimension.
3. `build_bm25_index.py` builds the lexical index over the same
   3,815 articles.

## External dependencies

The fastembed provider runs locally and downloads the model on
first use. None of the three scripts require an API key.
