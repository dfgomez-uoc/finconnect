# Architecture

FinConnect is organised as a sequence of build pipelines that
produce static artefacts under `data/`, plus a read side that
consumes those artefacts directly or through a Neo4j mirror.

```
News sources ─► Normalised corpus ─► Article embeddings + BM25 index
                       │
                       ├─► Hybrid linker ─► article_entities.csv ─┐
                       │                                          │
                       └─► Wikidata seed discovery ─► Subgraph ─► Knowledge graph
                                                                  │
                                Static CSV + NPY artefacts ◄──────┘
                                            │
                                            ▼
                                      Neo4j mirror
                                            │
                                            ▼
                                      Retrieval service ─► 8 retrievers
                                            │
                                            ▼
                                Evaluation harness ─► retrieval_report
```

The library lives under `finconnect/src/finconnect/` with one package
per layer. The CLI entry points live under `finconnect/scripts/` and
are grouped by intention into `reproduce/`, `demo/`, `pipeline/` and
`release/` subdirectories. The pipeline subdirectory is itself split
into the five stages described below.

## Build pipeline

The build pipeline runs in five stages. The scripts for each stage
live under `finconnect/scripts/pipeline/<stage>/` and each stage has
its own README with the full input, output, and command list.

| Stage | Scripts (execution order) | Canonical output |
|---|---|---|
| Corpus | `fetch_guardian_search`, `fetch_rss_sources`, `normalize_guardian_corpus`, `normalize_rss_corpus`, `build_normalized_corpus`, `filter_normalized_corpus` | `data/noticias/procesadas/noticias_normalizadas.{csv,jsonl}` |
| Graph | `discover_corpus_seeds`, `discover_thematic_seeds`, `bootstrap_p31_cache`, `build_corpus_graph` (orchestrator), `apply_p31_pass`, `apply_node_exclusion_policy` | `data/grafo/{nodes,edges}.csv` |
| Linking | `build_article_entities_hybrid` | `data/noticias/procesadas/article_entities.{csv,jsonl}` |
| Embeddings | `build_article_embeddings`, `build_graph_embeddings`, `build_bm25_index` | `data/noticias/embeddings/`, `data/grafo/embeddings/`, `data/noticias/lexical/` |
| Evaluation | `build_evaluation_pool`, `judge_pool_with_llm`, `build_gold_judgments`, `build_linker_evaluation_report`, `build_retrieval_report` | `data/conjunto_evaluacion/judgments.json`, `data/conjunto_evaluacion/reportes/` |

The bundled `data/` artefacts are the canonical outputs of this
pipeline. The pipeline scripts are kept in the package as evidence
of how the data was built. Re-running them requires Guardian and
Wikidata access plus a remote LLM provider for the judging step.

To reproduce the headline numbers without re-running the build, use
the four scripts under `finconnect/scripts/reproduce/`. They consume
the bundled artefacts directly and only need a local Neo4j instance.

## Corpus

`finconnect/src/finconnect/corpus/` and the CLI `build_normalized_corpus.py`
fetch articles from The Guardian Content API and from a registry of
Tier-A RSS feeds, normalise them into a unified schema, deduplicate
by canonical URL, and emit `noticias_normalizadas.{csv,jsonl}`. The
field `text_for_embedding` is composed as `title + "\n\n" + summary`;
the body is preserved when present but is not consumed downstream.

The article embeddings (`fastembed`, `BAAI/bge-small-en-v1.5`, 384
dimensions) and the BM25 index are derived from this single corpus.
Both indexes ship their own manifests with the model identifier, the
tokeniser, and a content hash so drift is detectable.

## Graph

The knowledge graph is built corpus-first. There are no hard-coded
QIDs in the topology. The orchestrator is
`finconnect/scripts/pipeline/graph/build_corpus_graph.py`; it chains:

1. **Corpus-driven NER + heuristic discovery** of candidate entities.
2. **Thematic SPARQL discovery** by industry, resolved through
   `wbsearchentities`
   (`finconnect/scripts/pipeline/graph/discover_thematic_seeds.py`).
3. **Backward-compatible seeds** required by the benchmark fixture:
   `Q201787 ASML`, `Q42830 Huawei`, `Q502991 SK Hynix`,
   `Q738867 SMIC`, `Q20718 Samsung Electronics`.
4. **Wikidata expansion** in `seed-neighborhood` mode along the
   policy properties (`P31, P159, P249, P414, P452, P1128, P127,
   P355, P169, P749, P1830`).
5. **Hybrid linker re-link** against the extended graph
   (`build_article_entities_hybrid.py --bypass-domain-filters`).

Two policies prune the graph for retrieval:

- `finconnect/configs/graph_relation_policy.json`
  (`policy_id: graph-relation-policy`) selects the ten properties
  that contribute to traversal and declares three bidirectional
  aliases.
- `finconnect/configs/node_exclusion_policy.json` (39 entries)
  removes hub and noise nodes such as news aggregators and generic
  Google products.

The graph spans twelve thematic clusters and contains 3,108 nodes
and 11,220 edges after exclusion. Pre-exclusion snapshots
(3,148 / 11,533) are shipped as historical references in
`data/grafo/`.

The relation embeddings (22 × 384) use the same `fastembed` provider
as the article embeddings, ensuring all dense scores share a single
model and dimension.

## Linker

`finconnect/src/finconnect/linking/` implements a hybrid linker:

- `entity_linker.py` runs string-match candidates against an alias
  dictionary (`finconnect/configs/entity_aliases.json`,
  `entity_aliases_executives.json`).
- `hybrid_linker.py` adds embedding-based candidate generation and an
  optional LLM disambiguation step
  (`finconnect/src/finconnect/linking/providers/`). The LLM
  disambiguator is invoked through the unified client factory under
  `finconnect/src/finconnect/llm/clients/` and supports Anthropic
  Claude and Google Gemini.

The linker writes `article_entities.csv` with 18,536 mention links
covering 3,482 articles and 585 entities.

## Retrievers

`finconnect/src/finconnect/retrieval/` exposes eight retrievers
through a single `RetrievalService` (`service.py`). The package
ships them all enabled by default.

| Retriever              | Family               | Notes                                                                          |
| ---------------------- | -------------------- | ------------------------------------------------------------------------------ |
| `vector_baseline`      | Dense                | `bge-small-en` over `title + summary`                                          |
| `bm25_baseline`        | Lexical              | `rank_bm25`, default IDF                                                       |
| `graphrag`             | Structural traversal | Article-entity links + relation policy                                         |
| `graphrag_qa`          | Query-aware          | `policy_id: graphrag-qa-locked-v2`, `entity_score_normalization = sqrt_degree` |
| `hybrid_rrf_dense`     | Hybrid               | Reciprocal rank fusion of `vector` + `graphrag`                                |
| `hybrid_rrf`           | Hybrid (canonical)   | RRF of `vector` + `graphrag` + `bm25`                                          |
| `hybrid_graph_first_a` | Hybrid               | Graph candidates re-scored by dense similarity                                 |
| `hybrid_rerank_c`      | Hybrid               | Hybrid pool re-scored by a cross-encoder (`reranker` extra)                    |

Retriever ablations (`vector_baseline_large`, `vector_baseline_chunked`,
`vector_baseline_reranked` and the matching `hybrid_rrf_dense_*`) are
implemented in code. They are disabled by default in the harness
configuration; they can be enabled from the CLI of
`build_retrieval_report.py`.

`graphrag_qa` is locked to a single configuration in
`finconnect/configs/graphrag_qa_config.json`
(`n_edge=3`, `k_hop=2`, weights tuned heavier-γ). The same config is
used in CSV and Neo4j paths so the two stores return identical
denominators.

## Storage

The system maintains two synchronised stores:

- **CSV / NPY artefacts under `data/`** are the canonical, diffable
  source of truth. Every read-side script accepts `--storage csv` to
  use them directly without Docker.
- **Neo4j 5.20-community + APOC** is the runtime store. It mirrors
  the canonical artefacts and adds 384-dim vector indexes for
  articles, entities, and relations.

`finconnect/src/finconnect/storage/` and the CLIs
`init_neo4j_schema.py` and `load_neo4j.py` manage the Neo4j side.
The build scripts trigger an automatic Neo4j load on every run; the
flag `--no-load-neo4j` disables it, and the loader warns and
continues if the database is unreachable. After the multi-sector
corpus the loader was extended to accept `link_method = embedding`
rows where `matched_text_norm` is null, which restored CSV ↔ Neo4j
parity.

A single pre-existing parity drift remains
(`test_neo4j_backend_parity::test_graphrag_parity`, 1 query of 60)
on the unnormalised `graphrag` ranker. It is documented in
`EVALUATION.md` and does not affect any of the eight retrievers
listed above when `entity_score_normalization = sqrt_degree` is in
use.

## Evaluation

`finconnect/src/finconnect/evaluation/` materialises the metrics
(precision, recall, nDCG, MRR, all at k = 10 with mean and median),
the comparative summary, and the pairwise tests.
`finconnect/scripts/pipeline/evaluation/build_retrieval_report.py` writes the JSON +
Markdown report under
`data/conjunto_evaluacion/reportes/retrieval_report.{json,md}`.
`finconnect/scripts/reproduce/run_evaluation.py` is the single command that
re-runs the linker and the retrieval report from a frozen harness
config and prints a SHA-256 snapshot hash over every input.

## Generation layer

`finconnect/src/finconnect/llm/` implements a shared cache and a
`NewsSummarizer` that consumes retrieval output. The CLI
`finconnect/scripts/demo/run_generation_demo.py` produces a
portfolio-aware synthesis on top of any retriever's top-k. It is
optional and requires a remote LLM provider (Anthropic Claude or
Google Gemini); see `EVALUATION.md` for the invocation.

## User interface

`finconnect/src/finconnect/ui/` hosts a side-by-side review UI
served by `finconnect/scripts/demo/run_local_review_ui.py`. It surfaces
the top-k from any two retrievers along with judgment metadata, and
supports the live-defence demo flow. Vendor assets
(`vis-network`, `tom-select`) are bundled under `lib/` and served
under `/vendor/`.

## Configuration index

| File                                                  | Role                                                            |
| ----------------------------------------------------- | --------------------------------------------------------------- |
| `finconnect/configs/corpus_filter.json`               | Source / language filters for normalisation                     |
| `finconnect/configs/guardian_queries.json`            | Guardian Content API query definitions                          |
| `finconnect/configs/rss_sources.json`                 | Tier-A RSS feed registry                                        |
| `finconnect/configs/entity_aliases.json`              | Alias dictionary for the linker                                 |
| `finconnect/configs/entity_aliases_executives.json`   | Executive alias overlay                                         |
| `finconnect/configs/graph_relation_policy.json`       | Wikidata properties used in retrieval (`policy_id`)             |
| `finconnect/configs/node_exclusion_policy.json`       | Hub / noise nodes pruned from the graph                         |
| `finconnect/configs/graphrag_qa_config.json`          | Locked `graphrag_qa` configuration                              |
| `finconnect/configs/report_subsets.json`              | Per-profile / per-kind / per-domain subset definitions          |
| `data/conjunto_evaluacion/harness_config.json`        | Frozen evaluation harness consumed by `run_evaluation.py`       |

Each policy carries a `policy_id` field that is recorded in the
report alongside the snapshot hash. A change to any policy bumps the
identifier and the comparison becomes explicit.
