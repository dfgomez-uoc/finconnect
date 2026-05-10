# FinConnect

FinConnect is an evaluation framework that compares vector retrieval-augmented
generation (RAG) against GraphRAG variants on a portfolio-aware financial-news
retrieval task. The system is built on a corpus of 3,815 English news articles
from The Guardian and Tier-A RSS sources, linked against a 3,108-node Wikidata
knowledge graph that is corpus-validated and seeded from the corpus itself.

The package contains:

- A reproducible news corpus and a derived knowledge graph.
- Eight retrievers: two baselines (vector, BM25), one structural GraphRAG,
  one query-aware GraphRAG, and four hybrid variants.
- A 60-query benchmark with 1,969 relevance judgments.
- A Neo4j storage layer that mirrors the canonical CSV/NPY artefacts.
- A defence-time interactive review UI and a Cypher query catalogue.

## Layout

```
finconnect/        Library, scripts, configs, tests
data/              Corpus, graph, embeddings, evaluation set
docs/              Cypher demo query catalogue
lib/               Front-end vendor assets (vis-network, tom-select)
docker-compose.yml Neo4j 5.20-community + APOC
Makefile           Neo4j helper targets (neo4j-up/down/shell/logs/status)
pyproject.toml     Python package metadata and optional extras
.env.example       Template for credentials (Anthropic, Google, Neo4j)
INSTALL.md         Installation and bootstrap
DATA.md            Canonical and historical artefacts
ARCHITECTURE.md    Components and configuration
EVALUATION.md      Benchmark, metrics, headline numbers, reproduction
LICENSE            Academic-use license
MANIFEST.txt       SHA-256 + size of every file in this package
```

## Quickstart

```bash
python3 -m pip install -e ".[fastembed]"
cp .env.example .env                         # set NEO4J_PASSWORD (≥ 8 chars, ≠ "neo4j")
make neo4j-up
python3 finconnect/scripts/reproduce/init_neo4j_schema.py
python3 finconnect/scripts/reproduce/load_neo4j.py --what all
python3 -m pytest finconnect/tests -q
python3 finconnect/scripts/reproduce/run_evaluation.py
```

`run_evaluation.py` reproduces the headline benchmark numbers from a clean
checkout. It loads `data/conjunto_evaluacion/harness_config.json`, runs the
linking and retrieval reports in order, and prints a SHA-256 snapshot hash
covering every input artefact.

## Headline numbers

The shipped retrieval report (`data/conjunto_evaluacion/reportes/retrieval_report.{json,md}`,
generated 2026-04-30) ranks eight retrievers by mean nDCG@10 over the 60-query
benchmark:

| retriever              | nDCG@10 | R@10  | P@10  | MRR   |
| ---------------------- | ------: | ----: | ----: | ----: |
| `hybrid_rrf`           |   0.576 | 0.448 | 0.247 | 0.559 |
| `hybrid_graph_first_a` |   0.529 | 0.406 | 0.227 | 0.529 |
| `hybrid_rrf_dense`     |   0.521 | 0.397 | 0.225 | 0.533 |
| `graphrag`             |   0.516 | 0.408 | 0.227 | 0.529 |
| `hybrid_rerank_c`      |   0.500 | 0.386 | 0.217 | 0.507 |
| `vector_baseline`      |   0.498 | 0.382 | 0.215 | 0.494 |
| `graphrag_qa`          |   0.480 | 0.343 | 0.202 | 0.511 |
| `bm25_baseline`        |   0.401 | 0.273 | 0.158 | 0.359 |

Every retriever has `unjudged_at_10_total = 0`, so the metrics are computed
over fully-pooled judgments.

The shipped retrieval report carries the snapshot identifier
`combined_sha256 = ecd85a9e5768388d4e5df31d1c8d2d04542bd8880c56c01a2697683b1f0cd3c7`,
derived from every input artefact (queries, judgments, embeddings, graph,
retriever configurations, relation policy). A clean reproduction with
`run_evaluation.py` should emit the same identifier and the same eight
nDCG@10 values to four decimal places. To print the shipped value without
re-running the evaluation:

```bash
python3 -c "import json; print(json.load(open('data/conjunto_evaluacion/reportes/retrieval_report.json'))['config']['snapshot']['combined_sha256'])"
```

See `EVALUATION.md` for benchmark composition, metric definitions, the
reproduction command, and known limitations.

## Where to start

- New to the system → `INSTALL.md`, then `ARCHITECTURE.md`.
- Reproducing the metrics → `EVALUATION.md`.
- Inspecting the data → `DATA.md` and `data/*/README.md`.
- Live defence demos → `docs/neo4j_demo_queries.md` and
  `finconnect/scripts/demo/run_local_review_ui.py`.

The package is licensed for academic use; see `LICENSE`.
