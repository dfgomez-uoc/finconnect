# Judgment files: usage and lineage

Transparency log for the canonical `judgments.json`.

## 2026-04-30: v3 corpus rebuild and re-judging

The corpus was rebuilt from a Guardian + Tier-A RSS source mix
(GDELT removed) and reduced from 4,021 to 3,815 articles. Most prior
judgments referenced GDELT articles that no longer exist.

Reconciliation:

- 332 judgments kept after rescuing 17 by URL or `(title, source)`
  match against the v3 corpus. Stored as the pre-merge baseline at
  `judgments_pre_v3_merge.json`.
- 2,405 judgments dropped because their articles were physically
  removed from the corpus.
- 1,637 new judgments produced by an LLM-as-judge pass with
  `gemini-2.5-flash` over a fresh pool, annotated as `gold-v3`
  under the same prompt and rubric as the previous run.

Final: 1,969 judgments. Coverage 100% (every retriever's top-10
fully judged). The reconciliation log is at
`reportes/reconciliation_report.{json,md}`.

## 2026-04-25: graphrag_qa pool extension (historical, pre-v3)

Pool extension over the v2 multi-sector corpus that produced the
332 judgments later carried forward to v3.

- Semi: 1,630 to 1,876 (+246 added).
- Non-semi: 487 to 494 (+7 added).
- Annotator: `claude-haiku-4-5-20251001` (LLM-as-judge), human
  review pass on `discrepancy_log_qa.md`.
