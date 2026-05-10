# pipeline/evaluation

Builds the relevance judgments and the canonical retrieval report.

## Reads

The 60-query benchmark in `data/conjunto_evaluacion/consultas.json`,
the corpus, the article links, the embeddings, the graph, and the
BM25 index.

## Writes

| Artefact | Path |
|---|---|
| Pool of candidate (query, article) pairs | `data/conjunto_evaluacion/pool_*.json` |
| Relevance judgments | `data/conjunto_evaluacion/judgments.json` |
| Reconciliation log | `data/conjunto_evaluacion/reportes/reconciliation_report.{json,md}` |
| Linker report | `data/conjunto_evaluacion/reportes/linking_report.{json,md}` |
| Retrieval report | `data/conjunto_evaluacion/reportes/retrieval_report.{json,md}` |
| Corpus composition reference | `data/conjunto_evaluacion/corpus_composition.{json,md}` |

The shipped `judgments.json` covers every retriever's top-10
(`unjudged_at_10_total = 0`).

## Scripts

`build_evaluation_pool.py` collects (query, article) pairs from any
retriever's top-k that are missing from the judgment set.

`judge_pool_with_llm.py` annotates the pool with an LLM judge
(Anthropic Claude or Google Gemini), with cache and checkpoint so
re-runs only retry failures.

`build_gold_judgments.py` converts a manually reviewed CSV back into
the canonical `judgments.json` format.

`export_blind_review_csv.py` writes a blind queue CSV for human
annotation.

`reconcile_orphan_judgments.py` rescues judgments orphaned by a
corpus shrink, by URL or `(title, source)` match.

`tune_graphrag_qa.py` runs a grid search over the `graphrag_qa`
hyperparameters and writes the locked configuration.

`build_retrieval_report.py` runs the full retriever zoo against the
benchmark and writes the canonical report.

`build_linker_evaluation_report.py` evaluates the linker against
`linking_gold.json`.

`analyze_corpus_composition.py` writes the per-query candidate pool
composition reference (`corpus_composition.{json,md}`).

## External dependencies

`ANTHROPIC_API_KEY` or `GOOGLE_API_KEY` for `judge_pool_with_llm.py`.
The retrieval report and the linker report are offline.
