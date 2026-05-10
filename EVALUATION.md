# Evaluation

The benchmark, the metrics, the comparative summary, and the
reproduction command are described below. The shipped retrieval
report
(`data/conjunto_evaluacion/reportes/retrieval_report.{json,md}`,
generated 2026-04-30) is the single canonical reference; every
number quoted here is taken directly from it.

## Benchmark composition

- **Queries**: 60, in `data/conjunto_evaluacion/consultas.json`.
  Each carries a `consulta_id`, `query_text`, `query_terms`,
  expected QIDs, and metadata.
- **Distribution by `kind`**: 14 simple, 41 indirect, 5 multihop.
- **Distribution by expected `profile`**: graph 28, mixed 14,
  bm25 11, vector 6, hybrid 1.
- **Judgments**: 1,969 entries in
  `data/conjunto_evaluacion/judgments.json`, with three labels
  (`gold`, `gold-v2`, `gold-v3`). The reconciliation log in
  `data/conjunto_evaluacion/reportes/reconciliation_report.{json,md}`
  documents how the v2 judgments were preserved or reassigned during
  the v3 corpus rebuild.
- **Coverage**: every retriever has `unjudged_at_10_total = 0`
  against the shipped judgment set. Metrics are therefore computed
  on a fully-pooled basis.

The annotation guide is
`data/conjunto_evaluacion/criterio_relevancia.md`. The judgment-usage
contract is `data/conjunto_evaluacion/judgments_usage.md`.

## Metrics

For every retriever, the harness computes precision, recall, nDCG,
and reciprocal rank at k = 10, with both mean and median over the
60 queries. The primary metric is **mean nDCG@10**. Recall@10 and
P@10 are reported alongside as secondary signals; MRR is reported
as a single-rank position summary.

The metric implementations live in
`finconnect/src/finconnect/evaluation/`. They consume the judgments
as integer relevance labels with two thresholds (`metric_thresholds:
[2, 1]`) so binary and graded views are both available in the
JSON report.

## Headline results

Mean over the 60 queries, k = 10. Snapshot generated 2026-04-30.

| Retriever              | nDCG@10 | R@10  | P@10  | MRR   |
| ---------------------- | ------: | ----: | ----: | ----: |
| `hybrid_rrf`           |   0.576 | 0.448 | 0.247 | 0.559 |
| `hybrid_graph_first_a` |   0.529 | 0.406 | 0.227 | 0.529 |
| `hybrid_rrf_dense`     |   0.521 | 0.397 | 0.225 | 0.533 |
| `graphrag`             |   0.516 | 0.408 | 0.227 | 0.529 |
| `hybrid_rerank_c`      |   0.500 | 0.386 | 0.217 | 0.507 |
| `vector_baseline`      |   0.498 | 0.382 | 0.215 | 0.494 |
| `graphrag_qa`          |   0.480 | 0.343 | 0.202 | 0.511 |
| `bm25_baseline`        |   0.401 | 0.273 | 0.158 | 0.359 |

The pairwise comparisons and per-system standard errors live in
`comparative_summary.pairwise` of the JSON report.

The canonical hybrid (`hybrid_rrf`) leads on all four metrics. Among
single-family retrievers, the structural traversal (`graphrag`)
slightly outperforms the dense baseline; the lexical baseline
(`bm25_baseline`) is the lower bound, which is consistent with the
v3 corpus being lexically cleaner than the multi-source v2
predecessor.

## Reproduction

From a clean install (`INSTALL.md`):

```bash
make neo4j-up
python3 finconnect/scripts/reproduce/init_neo4j_schema.py
python3 finconnect/scripts/reproduce/load_neo4j.py --what all
python3 finconnect/scripts/reproduce/run_evaluation.py
```

`run_evaluation.py`:

1. Loads the frozen harness configuration from
   `data/conjunto_evaluacion/harness_config.json`.
2. Runs the linker report
   (`finconnect/scripts/pipeline/evaluation/build_linker_evaluation_report.py`).
3. Runs the retrieval report
   (`finconnect/scripts/pipeline/evaluation/build_retrieval_report.py`).
4. Prints a SHA-256 snapshot hash computed over every input artefact
   (corpus, embeddings, graph, judgments, configs).

A clean run against the shipped data reproduces the table above.
The CSV path can be exercised independently with
`build_retrieval_report.py --storage csv`; both storage backends
return identical aggregate metrics for all eight retrievers under
the locked `graphrag_qa` configuration.

The shipped report can also be inspected directly without rerunning
the harness: open `data/conjunto_evaluacion/reportes/retrieval_report.md`
for a Markdown view, or load the JSON for programmatic access.

## Tests

The evaluation harness is covered by the test suite under
`finconnect/tests/`:

- `test_retrieval_report.py` exercises the report builder end-to-end
  on a small fixture.
- `test_retrieval_service.py`, `test_graphrag_search.py`,
  `test_graphrag_qa_search.py`, `test_vector_search.py`,
  `test_lexical_search.py`, and `test_cross_encoder_reranker.py`
  cover individual retrievers.
- `test_neo4j_backend_parity.py` enforces CSV ↔ Neo4j parity for the
  retrievers that ship enabled.

```bash
python3 -m pytest finconnect/tests -q
```

Expected outcome with a healthy Neo4j: 130 passing, 6 skipped,
1 known pre-existing failure
(`test_neo4j_backend_parity.py::test_graphrag_parity`). Without
Neo4j running, the two parity tests skip cleanly and there are no
failures. See "Known limitations" below.

## Optional synthesis demo

`finconnect/scripts/demo/run_generation_demo.py` produces a
portfolio-aware synthesis on top of any retriever's top-k. It calls
a remote LLM provider (Anthropic Claude or Google Gemini), so it is
not part of the standard reproduction flow.

```bash
# requires GOOGLE_API_KEY or ANTHROPIC_API_KEY in .env
python3 finconnect/scripts/demo/run_generation_demo.py --help
```

The demo is informational. None of the headline metrics depend on
it.

## Known limitations

- **`test_graphrag_parity` pre-existing failure.** A single query of
  60 shows a CSV ↔ Neo4j drift on the unnormalised `graphrag`
  ranker. None of the eight ranked retrievers in this report use
  that path; `graphrag_qa` and the hybrids consume the
  `sqrt_degree`-normalised score under
  `policy_id: graphrag-qa-locked-v2`, where parity is verified.
- **Per-subset breakdown not regenerated for v3.** The
  `comparative_summary.subset_summary` view (per profile, per kind,
  per domain, per hub-density bucket) was last regenerated against
  the v2 multi-sector corpus. The v3 report quotes only the
  aggregate. The subset views are described in
  `finconnect/configs/report_subsets.json` and can be regenerated
  with `build_retrieval_report.py --subsets`.
- **Annotation provider change between v2 and v3.** The v3
  re-judging used `gemini-2.5-flash` under
  `llm-judge-multisector-v1-gemini`, whereas v2 used Claude. Prompt
  and rubric were unchanged. The defensible signal inside this
  report is the **rank order** of retrievers; the absolute movement
  versus pre-v3 numbers in the literature is contaminated by the
  judge change.
- **Embedding text scope.** `compose_text_for_embedding` consumes
  `title + summary` only; the article body is preserved during
  normalisation but is not used for embedding similarity nor for
  entity linking. A body-aware variant is parked as future work.
