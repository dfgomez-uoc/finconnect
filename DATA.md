# Data

The package ships every artefact required to reproduce the headline
evaluation report from a clean checkout. This document lists each
artefact with its role, scale, and regeneration path. The detailed
field-level schemas live next to the data:
`data/grafo/schema.md`,
`data/noticias/README.md`,
`data/conjunto_evaluacion/criterio_relevancia.md`.

## Sources and window

The corpus contains 3,815 English news articles drawn from two
families of sources:

- **The Guardian**: 3,595 articles retrieved through the official
  Guardian Content API across six thematic queries with full
  pagination (page size 200). Definitions live in
  `finconnect/configs/guardian_queries.json`.
- **Tier-A RSS feeds**: 220 articles from 11 curated feeds. The
  feed list is in `finconnect/configs/rss_sources.json`.

GDELT was evaluated and excluded after a source-quality review. The
remaining sources are the only two consumed by the canonical
pipeline.

All articles are in English; a language filter is applied during
normalisation. The package does not redistribute raw HTML; the raw
layer is regenerated on demand by the fetch scripts.

## Canonical artefacts

The following files are the operational source of truth. They are
versioned in the package; running the build pipeline overwrites them
in place.

| Artefact                                                                | Role                                              |
| ----------------------------------------------------------------------- | ------------------------------------------------- |
| `data/noticias/procesadas/noticias_normalizadas.csv` (and `.jsonl`)     | Normalised corpus, 3,815 rows                     |
| `data/noticias/procesadas/article_entities.csv` (and `.jsonl`)          | 18,536 article-entity mention links               |
| `data/noticias/procesadas/article_entities_manifest.json`               | Hashes and counts for the link extraction run     |
| `data/noticias/procesadas/entity_catalog.csv`                           | Catalog of linked entities with display metadata  |
| `data/noticias/embeddings/article_embeddings_fastembed.npy`             | 3,815 × 384 article embeddings (`bge-small-en`)   |
| `data/noticias/embeddings/article_embeddings_fastembed_metadata.csv`    | Article-id index aligned with the matrix          |
| `data/noticias/embeddings/article_embeddings_fastembed_manifest.json`   | Provider, model, dimension, hash                  |
| `data/noticias/lexical/bm25_index.pkl`                                  | BM25 index over the same 3,815 articles           |
| `data/noticias/lexical/bm25_index_manifest.json`                        | Tokeniser, IDF policy, hash                       |
| `data/grafo/nodes.csv`                                                  | 3,108 entity nodes                                |
| `data/grafo/edges.csv`                                                  | 11,220 directed edges                             |
| `data/grafo/embeddings/entities.npy` + `.csv`                           | 3,108 × 384 entity embeddings                     |
| `data/grafo/embeddings/relations.npy` + `.csv`                          | 22 × 384 relation embeddings                      |
| `data/grafo/seeds/wikidata_resolution.csv`                              | Resolved Wikidata QIDs used as discovery seeds    |
| `data/grafo/seeds/thematic_seeds.csv`                                   | Twelve thematic seed clusters                     |
| `data/grafo/seeds/seed_config.json`                                     | Seed-discovery configuration snapshot             |
| `data/conjunto_evaluacion/consultas.json`                               | 60-query benchmark                                |
| `data/conjunto_evaluacion/judgments.json`                               | 1,969 relevance judgments                         |
| `data/conjunto_evaluacion/corpus_composition.json` (and `.md`)          | Per-query candidate pool composition              |
| `data/conjunto_evaluacion/reportes/retrieval_report.json` (and `.md`)   | Headline evaluation report (canonical reference)  |
| `data/conjunto_evaluacion/reportes/reconciliation_report.json` (`.md`)  | Judgment reconciliation log                       |

The corpus, graph, embeddings, BM25 index, and Neo4j store form a
single coherent rebuild target: a corpus refresh invalidates all
four downstream artefacts and they must be regenerated together.
The runbook enforces this dependency.

## Historical references

Three artefacts are shipped as fixed historical references and are
not used in the live retrieval path:

- `data/conjunto_evaluacion/judgments_pre_v3_merge.json`: 332
  judgments retained after the v2 to v3 reconciliation, kept as
  the pre-merge baseline against which the current
  `judgments.json` was built.
- `data/grafo/nodes_pre_exclusion.csv` (3,148 nodes) and
  `data/grafo/edges_pre_exclusion.csv` (11,533 edges): the graph
  state before the sub-tier-1 node-exclusion policy was applied.
  `finconnect/configs/node_exclusion_policy.json` documents the
  39 excluded entries.

These files exist for traceability. They should not be referenced
when computing or quoting headline metrics.

## Schema highlights

### Corpus

`noticias_normalizadas.csv` columns (see `data/noticias/README.md`
for the full description): `article_id`, `source_type`, `source`,
`title`, `summary`, `url`, `url_canonica`, `domain`, `published_at`,
`retrieved_at`, `language`, `text_for_embedding`. The text used for
embedding and entity linking is `title` concatenated with `summary`;
the body is not consumed by either pipeline.

### Graph

Nodes carry a Wikidata `qid`, a `tier` label that drives the
sub-tier-1 exclusion policy, and a `discovery_method` field. Edges
carry a Wikidata property identifier (`property_id`) and a provenance
record. The relation policy
(`finconnect/configs/graph_relation_policy.json`) lists the ten
properties that contribute to retrieval, with three bidirectional
aliases (`foundry_supplier_of`, `located_in`, `technology_supplier_of`).
`data/grafo/schema.md` is the authoritative description.

### Benchmark

Each query in `consultas.json` carries a `consulta_id`, a `query_text`
seen by retrievers, a `query_terms` field used by lexical baselines,
the expected entity QIDs (`qids_empresas`), a `category`, a `kind`
(`simple`, `indirect`, `multihop`), an expected `profile`, and a
`domain`. The 60 queries break down as 14 simple, 41 indirect, and
5 multihop. The expected-profile distribution is `graph` 28,
`mixed` 14, `bm25` 11, `vector` 6, `hybrid` 1.

`judgments.json` aggregates 1,969 relevance entries with three labels
(`gold`, `gold-v2`, `gold-v3`). Coverage is complete: every retriever
has `unjudged_at_10_total = 0` against this judgment set. The judging
methodology is described in
`data/conjunto_evaluacion/criterio_relevancia.md`.

## Regeneration

The full pipeline can be re-run from the corpus down to the report.
Each command writes new versions of its targets in place; the
manifests record the resulting hashes.

```bash
python3 finconnect/scripts/pipeline/corpus/build_normalized_corpus.py
python3 finconnect/scripts/pipeline/embeddings/build_article_embeddings.py
python3 finconnect/scripts/pipeline/embeddings/build_bm25_index.py
python3 finconnect/scripts/pipeline/graph/build_corpus_graph.py
python3 finconnect/scripts/pipeline/embeddings/build_graph_embeddings.py
python3 finconnect/scripts/pipeline/linking/build_article_entities_hybrid.py
python3 finconnect/scripts/reproduce/load_neo4j.py --what all
python3 finconnect/scripts/reproduce/run_evaluation.py
```

A corpus shrink invalidates four downstream artefacts at once
(article embeddings, BM25 index, graph element embeddings, Neo4j
runtime store). The pipeline scripts must be re-run together; the
Neo4j volume needs a clean wipe (`docker compose down -v`) because
the loader uses MERGE and never deletes.

## What is not included

The package ships only the canonical layer. The following are not
distributed:

- Raw HTML and feed payloads (`data/noticias/raw/`), regenerated by
  the fetch scripts.
- Intermediate normalisation outputs
  (`data/noticias/procesadas/normalized_*`,
  `data/noticias/procesadas/noticias_normalizadas_filtered.*`).
- Pre-exclusion `article_entities` and audit traces
  (`data/audit/`, `data/grafo/audit/`, `data/grafo/cache/`,
  `data/grafo/raw/`, `data/grafo/seeds/_chunks/`).
- Historical graph snapshots (`data/grafo/snapshots/`) and graph
  visualisations (`data/grafo/visualizaciones/`).
- LLM caches (`data/cache/`) and superseded benchmark versions
  (`consultas_v1.json`, `judgments_v1.json`, `judgments_v2_*`,
  `judgments_v3_*`, `judgments_session06_*`, `pool_*`).
- The `data/legacy/` tree.

These are reproducible by re-running the pipeline against the
sources of record.
