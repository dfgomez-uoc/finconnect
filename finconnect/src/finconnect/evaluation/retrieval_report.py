"""Retrieval report helpers for comparing FinConnect retrievers."""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from finconnect.corpus.normalization import normalize_title_for_dedup


SYSTEM_DISPLAY_ORDER = [
    "vector_baseline",
    "vector_baseline_large",
    "vector_baseline_chunked",
    "vector_baseline_reranked",
    "bm25_baseline",
    "graphrag",
    "graphrag_reranked",
    "hybrid_rrf_dense",
    "hybrid_rrf_dense_large",
    "hybrid_rrf_dense_chunked",
    "hybrid_rrf_dense_reranked",
    "hybrid_rrf",
]
COMPARATIVE_METRIC_KEYS = [
    "precision_at_k",
    "recall_at_k",
    "ndcg_at_k",
    "mrr_at_k",
]
MIN_RELEVANT_JUDGMENT_COVERAGE = 0.5
MIN_QUERY_RELEVANT_COVERAGE = 0.5


@dataclass(frozen=True)
class EvaluationQuery:
    """Portfolio-style query used by the retrieval benchmark."""

    query_id: str
    name: str
    qids: list[str]
    query_terms: list[str]
    query_text: str
    raw_query_text: str
    portfolio_context: list[str]


def load_evaluation_queries(path: Path, nodes: pd.DataFrame) -> list[EvaluationQuery]:
    """Load query definitions and keep the thematic query separate from portfolio context."""

    raw_queries = json.loads(path.read_text(encoding="utf-8"))
    node_labels = dict(zip(nodes["node_id"], nodes["label"], strict=False))
    queries: list[EvaluationQuery] = []

    for item in raw_queries:
        qids = [str(qid) for qid in item.get("qids_empresas", [])]
        query_terms = [str(term).strip() for term in item.get("query_terms", []) if str(term).strip()]
        resolved_labels = [str(node_labels[qid]) for qid in qids if qid in node_labels]
        raw_query_text = str(item.get("query_text") or item["nombre"])
        query_parts = _unique_in_order([raw_query_text] + query_terms)
        queries.append(
            EvaluationQuery(
                query_id=str(item["consulta_id"]),
                name=str(item["nombre"]),
                qids=qids,
                query_terms=query_terms,
                query_text=" ".join(query_parts),
                raw_query_text=raw_query_text,
                portfolio_context=resolved_labels,
            )
        )

    return queries


def load_relevance_judgments(path: Path | None) -> dict[str, dict[str, int]]:
    """Load optional relevance judgments.

    Supported JSON shape:
    [
      {"consulta_id": "...", "article_id": "...", "relevancia": 2}
    ]

    `noticia_id` is also accepted as an alias for `article_id`, matching the
    first annotation guideline in `data/conjunto_evaluacion/criterio_relevancia.md`.
    """

    if path is None or not path.exists():
        return {}

    raw_items = json.loads(path.read_text(encoding="utf-8"))
    judgments: dict[str, dict[str, int]] = {}
    for item in raw_items:
        annotation_version = str(item.get("annotation_version") or "")
        review_status = str(item.get("review_status") or "")
        if annotation_version.lower().startswith("bootstrap"):
            raise ValueError(
                "Bootstrap judgments cannot be used for comparative metrics; provide approved human judgments."
            )
        if review_status != "approved":
            raise ValueError(
                "Comparative metrics require review_status='approved' for every judgment."
            )
        query_id = str(item["consulta_id"])
        article_id = str(item.get("article_id") or item["noticia_id"])
        judgments.setdefault(query_id, {})[article_id] = int(item["relevancia"])
    return judgments


def compute_metrics(
    ranked_article_ids: list[str],
    judgments: dict[str, int],
    k: int,
    relevant_threshold: int = 2,
) -> dict[str, Any]:
    """Compute retrieval metrics for a ranked list and relevance judgments."""

    if not judgments:
        return {
            "status": "not_computed",
            "reason": "no_relevance_judgments",
        }

    top_ids = ranked_article_ids[:k]
    relevant_ids = {
        article_id
        for article_id, relevance in judgments.items()
        if relevance >= relevant_threshold
    }
    relevant_retrieved = [article_id for article_id in top_ids if article_id in relevant_ids]

    return {
        "status": "computed",
        "k": k,
        "relevant_threshold": relevant_threshold,
        "judged_documents": len(judgments),
        "relevant_documents": len(relevant_ids),
        "precision_at_k": _precision_at_k(relevant_retrieved, k),
        "recall_at_k": _recall_at_k(relevant_retrieved, relevant_ids),
        "ndcg_at_k": _ndcg_at_k(top_ids, judgments, k),
        "mrr_at_k": _mrr_at_k(top_ids, relevant_ids),
        "unjudged_at_k": sum(1 for article_id in top_ids if article_id not in judgments),
    }


def build_report_payload(
    *,
    queries: list[EvaluationQuery],
    query_reports: list[dict[str, Any]],
    corpus: pd.DataFrame,
    graph_nodes: pd.DataFrame,
    graph_edges: pd.DataFrame,
    article_entities: pd.DataFrame,
    config: dict[str, Any],
    judgments: dict[str, dict[str, int]] | None = None,
    extra_sections: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the final JSON-serializable report payload."""

    judgment_coverage = summarize_judgment_coverage(
        queries=queries,
        judgments=judgments or {},
        corpus=corpus,
    )
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "dataset_summary": {
            "queries": len(queries),
            "query_balance": _query_balance_summary(queries),
            "corpus_rows": int(len(corpus)),
            "corpus_source_type_counts": _value_counts(corpus, "source_type"),
            "corpus_language_counts": _value_counts(corpus, "language"),
            "title_duplicate_stats": _title_duplicate_stats(corpus),
            "graph_nodes": int(len(graph_nodes)),
            "graph_edges": int(len(graph_edges)),
            "article_entity_links": int(len(article_entities)),
            "linked_articles": int(article_entities["article_id"].nunique())
            if "article_id" in article_entities
            else 0,
            "linked_nodes": int(article_entities["node_id"].nunique())
            if "node_id" in article_entities
            else 0,
            "judgment_coverage": judgment_coverage,
        },
        "comparative_summary": _comparative_summary(
            query_reports,
            judgment_coverage=judgment_coverage,
        ),
        "queries": query_reports,
    }
    for key, value in (extra_sections or {}).items():
        payload[key] = value
    return payload


def dataframe_records(dataframe: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """Convert selected dataframe columns to JSON records."""

    if dataframe.empty:
        return []

    selected_columns = [column for column in columns if column in dataframe.columns]
    normalized = dataframe[selected_columns].copy()
    normalized = normalized.where(normalized.notna(), None)
    return normalized.to_dict(orient="records")


def write_report_files(payload: dict[str, Any], output_json: Path, output_markdown: Path) -> None:
    """Write JSON and Markdown report files."""

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    output_markdown.write_text(render_markdown_report(payload), encoding="utf-8")


def render_markdown_report(payload: dict[str, Any]) -> str:
    """Render a compact human-readable report."""

    lines = [
        "# FinConnect retrieval report",
        "",
        f"Generated at: `{payload['generated_at']}`",
        "",
        "## Dataset summary",
        "",
    ]
    dataset = payload["dataset_summary"]
    for key, value in dataset.items():
        lines.append(f"- `{key}`: {value}")

    comparative = payload.get("comparative_summary", {})
    if comparative:
        lines.extend(["", "## Comparative summary", ""])
        lines.append(f"- Status: `{comparative.get('status')}`")
        if comparative.get("reason"):
            lines.append(f"- Reason: `{comparative['reason']}`")
        for system_name in comparative.get("system_order", []):
            system_summary = comparative.get("systems", {}).get(system_name)
            if system_summary:
                lines.append(f"- `{system_name}`: `{system_summary}`")
        for pairwise_key in comparative.get("pairwise_order", []):
            pairwise = comparative.get("pairwise", {}).get(pairwise_key, {})
            ndcg_summary = pairwise.get("metrics", {}).get("ndcg_at_k")
            if ndcg_summary:
                label = f"{pairwise.get('challenger')} vs {pairwise.get('baseline')}"
                lines.append(f"- `{label}` nDCG: `{ndcg_summary}`")

    subset_summary = payload.get("subset_summary")
    if subset_summary:
        lines.extend(_render_subset_summary_lines(subset_summary))

    lines.extend(["", "## Query results", ""])
    for query in payload["queries"]:
        lines.extend(
            [
                f"### {query['query_id']} - {query['name']}",
                "",
                f"- Query text: `{query['query_text']}`",
                f"- Portfolio context: `{', '.join(query.get('resolved_labels', []))}`",
                f"- Vector query text: `{query.get('vector_query_text', '')}`",
                f"- Query terms: `{', '.join(query.get('query_terms', []))}`",
                f"- QIDs: `{', '.join(query['qids'])}`",
                f"- Resolved: `{', '.join(query['resolved_labels'])}`",
                f"- Unresolved: `{', '.join(query['unresolved_qids'])}`",
                "",
            ]
        )
        system_order = [
            "vector_baseline",
            "vector_baseline_large",
            "vector_baseline_chunked",
            "vector_baseline_reranked",
            "bm25_baseline",
            "graphrag",
            "graphrag_reranked",
            "hybrid_rrf_dense",
            "hybrid_rrf_dense_large",
            "hybrid_rrf_dense_chunked",
            "hybrid_rrf_dense_reranked",
            "hybrid_rrf",
            "hybrid_rerank_c",
            "hybrid_graph_first_a",
        ]
        for system_name in system_order:
            if system_name not in query["systems"]:
                continue
            system = query["systems"][system_name]
            lines.append(f"#### {system_name}")
            lines.append("")
            lines.append(f"- Metrics: `{system['metrics']}`")
            if "metrics_by_threshold" in system:
                lines.append(f"- Metrics by threshold: `{system['metrics_by_threshold']}`")
            if "diagnostics" in system:
                lines.append(f"- Diagnostics: `{system['diagnostics']}`")
            lines.append("")
            for result in system["results"]:
                title = result.get("title") or "(no title)"
                article_id = result.get("article_id")
                score = result.get("score")
                evidence = result.get("relation_evidence") or result.get("evidence") or ""
                provenance = result.get("retrieval_sources")
                provenance_label = f" [{provenance}]" if provenance else ""
                lines.append(
                    f"- {result.get('rank')}. `{score}`{provenance_label} {title} (`{article_id}`) {evidence}"
                )
                seed_evidence = result.get("seed_evidence")
                if seed_evidence:
                    lines.append(f"  Seeds: `{seed_evidence}`")
                explainability_paths = result.get("explainability_paths") or []
                if explainability_paths:
                    path_summary = " | ".join(
                        f"{item.get('path')} ({item.get('score')})" for item in explainability_paths
                    )
                    lines.append(f"  Paths: `{path_summary}`")
            lines.append("")

        if query.get("false_negative_audit"):
            lines.append("#### false_negative_audit")
            lines.append("")
            if "false_negative_audit_summary" in query:
                lines.append(f"- Summary: `{query['false_negative_audit_summary']}`")
            lines.append("")
            for result in query["false_negative_audit"]:
                title = result.get("title") or "(no title)"
                article_id = result.get("article_id")
                score = result.get("lexical_score")
                matched_terms = ", ".join(result.get("matched_terms", []))
                lines.append(f"- {result.get('rank')}. `{score}` {title} (`{article_id}`) {matched_terms}")
            lines.append("")

        lines.append(f"- Top-k overlap: `{query['top_k_overlap']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _precision_at_k(relevant_retrieved: list[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(relevant_retrieved) / k


def _recall_at_k(relevant_retrieved: list[str], relevant_ids: set[str]) -> float:
    if not relevant_ids:
        return 0.0
    return len(relevant_retrieved) / len(relevant_ids)


def _ndcg_at_k(top_ids: list[str], judgments: dict[str, int], k: int) -> float:
    gains = [judgments.get(article_id, 0) for article_id in top_ids[:k]]
    dcg = _dcg(gains)
    ideal_gains = sorted(judgments.values(), reverse=True)[:k]
    ideal_dcg = _dcg(ideal_gains)
    if ideal_dcg == 0.0:
        return 0.0
    return dcg / ideal_dcg


def _dcg(gains: list[int]) -> float:
    return sum((2**gain - 1) / math.log2(rank + 2) for rank, gain in enumerate(gains))


def _mrr_at_k(top_ids: list[str], relevant_ids: set[str]) -> float:
    for index, article_id in enumerate(top_ids, start=1):
        if article_id in relevant_ids:
            return 1.0 / index
    return 0.0


def _value_counts(dataframe: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in dataframe:
        return {}
    counts = dataframe[column].value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def summarize_judgment_coverage(
    *,
    queries: list[EvaluationQuery],
    judgments: dict[str, dict[str, int]],
    corpus: pd.DataFrame,
    relevant_threshold: int = 2,
) -> dict[str, Any]:
    """Summarize how much of the judged relevance set is present in the corpus."""

    if not judgments:
        return {
            "status": "not_computed",
            "reason": "no_relevance_judgments",
        }

    corpus_ids = (
        {str(article_id) for article_id in corpus["article_id"].dropna().tolist()}
        if "article_id" in corpus
        else set()
    )
    approved_judgments_total = 0
    approved_judgments_present = 0
    relevant_judgments_total = 0
    relevant_judgments_present = 0
    queries_with_judgments = 0
    queries_with_relevant_judgments = 0
    queries_with_any_relevant_present = 0
    queries_with_full_relevant_coverage = 0
    per_query: list[dict[str, Any]] = []

    for query in queries:
        query_judgments = judgments.get(query.query_id, {})
        judged_total = len(query_judgments)
        judged_present = sum(article_id in corpus_ids for article_id in query_judgments)
        relevant_ids = [
            article_id
            for article_id, relevance in query_judgments.items()
            if int(relevance) >= relevant_threshold
        ]
        relevant_present = sum(article_id in corpus_ids for article_id in relevant_ids)

        approved_judgments_total += judged_total
        approved_judgments_present += judged_present
        relevant_judgments_total += len(relevant_ids)
        relevant_judgments_present += relevant_present

        if judged_total:
            queries_with_judgments += 1
        if relevant_ids:
            queries_with_relevant_judgments += 1
            if relevant_present > 0:
                queries_with_any_relevant_present += 1
            if relevant_present == len(relevant_ids):
                queries_with_full_relevant_coverage += 1

        per_query.append(
            {
                "query_id": query.query_id,
                "judged_documents_total": judged_total,
                "judged_documents_present_in_corpus": judged_present,
                "relevant_documents_total": len(relevant_ids),
                "relevant_documents_present_in_corpus": relevant_present,
            }
        )

    approved_coverage = (
        approved_judgments_present / approved_judgments_total if approved_judgments_total else None
    )
    relevant_coverage = (
        relevant_judgments_present / relevant_judgments_total if relevant_judgments_total else None
    )
    query_relevant_coverage = (
        queries_with_any_relevant_present / queries_with_relevant_judgments
        if queries_with_relevant_judgments
        else None
    )

    return {
        "status": "computed",
        "relevant_threshold": relevant_threshold,
        "approved_judgments_total": approved_judgments_total,
        "approved_judgments_present_in_corpus": approved_judgments_present,
        "approved_judgment_coverage": approved_coverage,
        "relevant_judgments_total": relevant_judgments_total,
        "relevant_judgments_present_in_corpus": relevant_judgments_present,
        "relevant_judgment_coverage": relevant_coverage,
        "queries_with_judgments": queries_with_judgments,
        "queries_with_relevant_judgments": queries_with_relevant_judgments,
        "queries_with_any_relevant_present": queries_with_any_relevant_present,
        "queries_with_full_relevant_coverage": queries_with_full_relevant_coverage,
        "query_relevant_coverage": query_relevant_coverage,
        "minimum_relevant_judgment_coverage": MIN_RELEVANT_JUDGMENT_COVERAGE,
        "minimum_query_relevant_coverage": MIN_QUERY_RELEVANT_COVERAGE,
        "per_query": per_query,
    }


def _comparative_summary(
    query_reports: list[dict[str, Any]],
    *,
    judgment_coverage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    system_order = _ordered_system_names(query_reports)
    if not system_order:
        return {
            "status": "empty",
            "reason": "no_system_results",
            "system_order": [],
            "systems": {},
            "pairwise_order": [],
            "pairwise": {},
        }

    systems_summary: dict[str, dict[str, Any]] = {}
    any_computed = False
    for system_name in system_order:
        computed_queries = 0
        metric_values: dict[str, list[float]] = {metric: [] for metric in COMPARATIVE_METRIC_KEYS}
        unjudged_values: list[int] = []
        for query in query_reports:
            metrics = query.get("systems", {}).get(system_name, {}).get("metrics", {})
            if metrics.get("status") != "computed":
                continue
            computed_queries += 1
            any_computed = True
            for metric_name in COMPARATIVE_METRIC_KEYS:
                if metric_name in metrics:
                    metric_values[metric_name].append(float(metrics[metric_name]))
            if "unjudged_at_k" in metrics:
                unjudged_values.append(int(metrics["unjudged_at_k"]))

        system_summary: dict[str, Any] = {
            "computed_queries": computed_queries,
        }
        if computed_queries == 0:
            system_summary["status"] = "not_computed"
            system_summary["reason"] = "no_relevance_judgments"
        else:
            system_summary["status"] = "computed"
            for metric_name, values in metric_values.items():
                if values:
                    system_summary[f"mean_{metric_name}"] = sum(values) / len(values)
                    system_summary[f"median_{metric_name}"] = _median(values)
            if unjudged_values:
                system_summary["unjudged_at_k_total"] = int(sum(unjudged_values))
                system_summary["mean_unjudged_at_k"] = float(sum(unjudged_values)) / float(
                    len(unjudged_values)
                )
        systems_summary[system_name] = system_summary

    pairwise_summary: dict[str, dict[str, Any]] = {}
    pairwise_order: list[str] = []
    for baseline_name, challenger_name in combinations(system_order, 2):
        pairwise_key = f"{challenger_name}_vs_{baseline_name}"
        pairwise_order.append(pairwise_key)
        pairwise_summary[pairwise_key] = {
            "baseline": baseline_name,
            "challenger": challenger_name,
            "metrics": {
                metric_name: _pairwise_metric_summary(
                    query_reports=query_reports,
                    challenger_name=challenger_name,
                    baseline_name=baseline_name,
                    metric_name=metric_name,
                )
                for metric_name in COMPARATIVE_METRIC_KEYS
            },
        }

    if not any_computed:
        return {
            "status": "not_computed",
            "reason": "no_relevance_judgments",
            "system_order": system_order,
            "systems": systems_summary,
            "pairwise_order": pairwise_order,
            "pairwise": pairwise_summary,
        }

    if not _coverage_allows_comparison(judgment_coverage):
        return {
            "status": "not_comparable",
            "reason": "insufficient_relevant_judgment_coverage",
            "system_order": system_order,
            "systems": systems_summary,
            "pairwise_order": pairwise_order,
            "pairwise": pairwise_summary,
            "judgment_coverage": judgment_coverage,
        }

    return {
        "status": "computed",
        "system_order": system_order,
        "systems": systems_summary,
        "pairwise_order": pairwise_order,
        "pairwise": pairwise_summary,
    }


def _coverage_allows_comparison(judgment_coverage: dict[str, Any] | None) -> bool:
    if not judgment_coverage or judgment_coverage.get("status") != "computed":
        return True

    relevant_coverage = judgment_coverage.get("relevant_judgment_coverage")
    query_relevant_coverage = judgment_coverage.get("query_relevant_coverage")
    if relevant_coverage is None or query_relevant_coverage is None:
        return True

    return (
        float(relevant_coverage) >= MIN_RELEVANT_JUDGMENT_COVERAGE
        and float(query_relevant_coverage) >= MIN_QUERY_RELEVANT_COVERAGE
    )


def _ordered_system_names(query_reports: list[dict[str, Any]]) -> list[str]:
    seen = {
        system_name
        for query in query_reports
        for system_name in query.get("systems", {})
    }
    preferred = [system_name for system_name in SYSTEM_DISPLAY_ORDER if system_name in seen]
    return preferred + sorted(seen - set(preferred))


def _pairwise_metric_summary(
    *,
    query_reports: list[dict[str, Any]],
    challenger_name: str,
    baseline_name: str,
    metric_name: str,
) -> dict[str, Any]:
    deltas: list[float] = []
    paired_query_ids: list[str] = []
    for query in query_reports:
        systems = query.get("systems", {})
        challenger_metrics = systems.get(challenger_name, {}).get("metrics", {})
        baseline_metrics = systems.get(baseline_name, {}).get("metrics", {})
        if challenger_metrics.get("status") != "computed" or baseline_metrics.get("status") != "computed":
            continue
        if metric_name not in challenger_metrics or metric_name not in baseline_metrics:
            continue
        deltas.append(float(challenger_metrics[metric_name]) - float(baseline_metrics[metric_name]))
        paired_query_ids.append(str(query.get("query_id")))

    if not deltas:
        return {
            "status": "not_computed",
            "reason": "no_paired_metrics",
            "paired_queries": 0,
            "effective_pairs": 0,
        }

    tolerance = 1e-12
    wins = sum(delta > tolerance for delta in deltas)
    losses = sum(delta < -tolerance for delta in deltas)
    ties = len(deltas) - wins - losses
    effective_deltas = [delta for delta in deltas if abs(delta) > tolerance]
    return {
        "status": "computed",
        "paired_queries": len(deltas),
        "effective_pairs": len(effective_deltas),
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "mean_delta": sum(deltas) / len(deltas),
        "median_delta": _median(deltas),
        "wilcoxon_p_value": _wilcoxon_signed_rank_p_value(deltas),
        "paired_query_ids": paired_query_ids,
    }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[midpoint]
    return (ordered[midpoint - 1] + ordered[midpoint]) / 2.0


def _wilcoxon_signed_rank_p_value(differences: list[float]) -> float | None:
    non_zero_differences = [float(delta) for delta in differences if abs(delta) > 1e-12]
    if not non_zero_differences:
        return None

    ranks = _average_ranks([abs(delta) for delta in non_zero_differences])
    positive_rank_sum = sum(
        rank
        for delta, rank in zip(non_zero_differences, ranks, strict=False)
        if delta > 0
    )
    total_rank_sum = sum(ranks)
    observed_w = min(positive_rank_sum, total_rank_sum - positive_rank_sum)

    scaled_ranks = [int(round(rank * 2)) for rank in ranks]
    total_scaled_rank_sum = sum(scaled_ranks)
    observed_w_scaled = int(round(observed_w * 2))

    rank_distribution: dict[int, int] = {0: 1}
    for rank in scaled_ranks:
        next_distribution: dict[int, int] = {}
        for subtotal, count in rank_distribution.items():
            next_distribution[subtotal] = next_distribution.get(subtotal, 0) + count
            with_rank = subtotal + rank
            next_distribution[with_rank] = next_distribution.get(with_rank, 0) + count
        rank_distribution = next_distribution

    extreme_outcomes = sum(
        count
        for subtotal, count in rank_distribution.items()
        if min(subtotal, total_scaled_rank_sum - subtotal) <= observed_w_scaled
    )
    total_outcomes = 2 ** len(scaled_ranks)
    return extreme_outcomes / total_outcomes


def _average_ranks(values: list[float]) -> list[float]:
    normalized_values = [round(float(value), 12) for value in values]
    indexed = sorted(enumerate(normalized_values), key=lambda item: item[1])
    ranks = [0.0] * len(normalized_values)

    current_rank = 1
    index = 0
    while index < len(indexed):
        end_index = index
        while end_index < len(indexed) and indexed[end_index][1] == indexed[index][1]:
            end_index += 1

        tie_length = end_index - index
        average_rank = (current_rank + (current_rank + tie_length - 1)) / 2.0
        for tie_index in range(index, end_index):
            original_index = indexed[tie_index][0]
            ranks[original_index] = average_rank

        current_rank += tie_length
        index = end_index

    return ranks


def _query_balance_summary(queries: list[EvaluationQuery]) -> dict[str, Any]:
    entity_frequency = Counter(qid for query in queries for qid in query.qids)
    queries_without_nvidia = sum("Q182477" not in query.qids for query in queries)
    max_entity_frequency = max(entity_frequency.values(), default=0)
    return {
        "unique_entities": len(entity_frequency),
        "entity_frequency": dict(sorted(entity_frequency.items())),
        "max_entity_frequency": max_entity_frequency,
        "queries_without_nvidia": queries_without_nvidia,
        "no_entity_above_three": max_entity_frequency <= 3,
        "at_least_three_without_nvidia": queries_without_nvidia >= 3,
    }


def _title_duplicate_stats(corpus: pd.DataFrame) -> dict[str, int]:
    if "title" not in corpus:
        return {
            "duplicate_clusters": 0,
            "rows_in_duplicate_clusters": 0,
        }

    title_norm = corpus["title"].map(lambda value: normalize_title_for_dedup(value)).fillna("")
    duplicate_counts = title_norm[title_norm != ""].value_counts()
    duplicate_clusters = duplicate_counts[duplicate_counts > 1]
    return {
        "duplicate_clusters": int(len(duplicate_clusters)),
        "rows_in_duplicate_clusters": int(duplicate_counts[duplicate_counts > 1].sum()),
    }


def _unique_in_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def load_subset_config(path: Path) -> dict[str, Any]:
    """Load the subset views configuration JSON."""

    return json.loads(path.read_text(encoding="utf-8"))


def build_qid_mention_counts(corpus_composition_path: Path) -> dict[str, int]:
    """Build a `qid -> max mention_count across sectors` map from corpus_composition.json."""

    raw = json.loads(corpus_composition_path.read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    for sector_data in raw.get("sectors", {}).values():
        for entity in sector_data.get("top_entities", []):
            qid = str(entity.get("qid"))
            mention_count = int(entity.get("mention_count") or 0)
            if qid not in counts or mention_count > counts[qid]:
                counts[qid] = mention_count
    return counts


def aggregate_by_subset(
    *,
    query_reports: list[dict[str, Any]],
    raw_queries: list[dict[str, Any]],
    subset_config: dict[str, Any],
    qid_mention_counts: dict[str, int],
) -> dict[str, Any]:
    """Aggregate retriever metrics per subset bucket defined in `subset_config`."""

    raw_by_id = {str(item["consulta_id"]): item for item in raw_queries}
    system_order = _ordered_system_names(query_reports)

    views_payload: list[dict[str, Any]] = []
    for view in subset_config.get("views", []):
        bucket_payload: list[dict[str, Any]] = []
        for bucket in view.get("buckets", []):
            label = str(bucket["label"])
            queries_in_bucket: list[dict[str, Any]] = []
            for query in query_reports:
                query_id = str(query.get("query_id"))
                raw_query = raw_by_id.get(query_id)
                if raw_query is None:
                    continue
                assigned = _bucket_label_for_query(view, raw_query, qid_mention_counts)
                if assigned == label:
                    queries_in_bucket.append(query)

            bucket_payload.append(
                {
                    "label": label,
                    "n_queries": len(queries_in_bucket),
                    "query_ids": [str(query.get("query_id")) for query in queries_in_bucket],
                    "systems": _subset_systems_summary(queries_in_bucket, system_order),
                }
            )

        views_payload.append(
            {
                "name": view["name"],
                "field": view["field"],
                "narrative": view.get("narrative", ""),
                "buckets": bucket_payload,
            }
        )

    return {
        "version": subset_config.get("version", "subset-views-v1"),
        "system_order": system_order,
        "views": views_payload,
    }


def _bucket_label_for_query(
    view: dict[str, Any],
    raw_query: dict[str, Any],
    qid_mention_counts: dict[str, int],
) -> str | None:
    field = str(view.get("field"))
    if field == "computed:hub_density":
        seeds = [str(qid) for qid in raw_query.get("qids_empresas", [])]
        max_seed_mentions = max(
            (qid_mention_counts.get(qid, 0) for qid in seeds), default=0
        )
        for bucket in view.get("buckets", []):
            rule = bucket.get("rule")
            if rule and _evaluate_threshold_rule(
                str(rule), max_seed_mentions, "max_seed_mentions"
            ):
                return str(bucket["label"])
        return None

    value = raw_query.get(field)
    for bucket in view.get("buckets", []):
        if value in bucket.get("values", []):
            return str(bucket["label"])
    return None


def _subset_systems_summary(
    queries_in_bucket: list[dict[str, Any]],
    system_order: list[str],
) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for system_name in system_order:
        metric_values: dict[str, list[float]] = {
            metric: [] for metric in COMPARATIVE_METRIC_KEYS
        }
        computed_queries = 0
        for query in queries_in_bucket:
            metrics = (
                query.get("systems", {}).get(system_name, {}).get("metrics", {})
            )
            if metrics.get("status") != "computed":
                continue
            computed_queries += 1
            for metric_name in COMPARATIVE_METRIC_KEYS:
                if metric_name in metrics:
                    metric_values[metric_name].append(float(metrics[metric_name]))

        system_summary: dict[str, Any] = {"computed_queries": computed_queries}
        if computed_queries == 0:
            system_summary["status"] = "not_computed"
            system_summary["reason"] = "no_computed_metrics_in_bucket"
        else:
            system_summary["status"] = "computed"
            for metric_name, values in metric_values.items():
                if values:
                    system_summary[f"mean_{metric_name}"] = sum(values) / len(values)
                    system_summary[f"median_{metric_name}"] = _median(values)
        summary[system_name] = system_summary
    return summary


def _render_subset_summary_lines(subset_summary: dict[str, Any]) -> list[str]:
    lines: list[str] = ["", "## Subset summary", ""]
    version = subset_summary.get("version")
    if version:
        lines.append(f"- Version: `{version}`")
    lines.append(
        "- Metrics columns are means across queries in the bucket; `n` is the count of queries with computed metrics for that retriever."
    )

    system_order = list(subset_summary.get("system_order", []))
    for view in subset_summary.get("views", []):
        lines.extend(["", f"### View: {view.get('name')}", ""])
        narrative = view.get("narrative")
        if narrative:
            lines.extend([f"> {narrative}", ""])
        for bucket in view.get("buckets", []):
            n_queries = int(bucket.get("n_queries", 0))
            lines.extend([f"#### bucket: {bucket.get('label')} (n={n_queries})", ""])
            if n_queries == 0:
                lines.extend(["_No queries in bucket._", ""])
                continue
            lines.append(
                "| retriever | n | nDCG@10 | Recall@10 | MRR@10 | Precision@10 |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            systems = bucket.get("systems", {})
            for system_name in system_order:
                summary = systems.get(system_name)
                if not summary or summary.get("status") != "computed":
                    continue
                lines.append(
                    "| `{name}` | {cq} | {ndcg} | {recall} | {mrr} | {precision} |".format(
                        name=system_name,
                        cq=summary.get("computed_queries", 0),
                        ndcg=_format_subset_metric(summary.get("mean_ndcg_at_k")),
                        recall=_format_subset_metric(summary.get("mean_recall_at_k")),
                        mrr=_format_subset_metric(summary.get("mean_mrr_at_k")),
                        precision=_format_subset_metric(
                            summary.get("mean_precision_at_k")
                        ),
                    )
                )
            lines.append("")
    return lines


def _format_subset_metric(value: Any) -> str:
    if value is None:
        return "—"
    return f"{float(value):.3f}"


def _evaluate_threshold_rule(rule: str, value: float, variable: str) -> bool:
    """Evaluate a numeric comparison rule like ``50 <= max_seed_mentions < 200``."""

    tree = ast.parse(rule, mode="eval")
    expression = tree.body
    if not isinstance(expression, ast.Compare):
        raise ValueError(f"Subset rule must be a comparison expression: {rule!r}")

    operands = [expression.left, *expression.comparators]
    resolved = [_resolve_rule_operand(node, value, variable) for node in operands]
    for op_node, lhs, rhs in zip(
        expression.ops, resolved[:-1], resolved[1:], strict=True
    ):
        if not _apply_rule_op(op_node, lhs, rhs):
            return False
    return True


def _resolve_rule_operand(node: ast.AST, value: float, variable: str) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id == variable:
        return float(value)
    raise ValueError(f"Unsupported operand in subset rule: {ast.dump(node)}")


def _apply_rule_op(op: ast.cmpop, lhs: float, rhs: float) -> bool:
    if isinstance(op, ast.Lt):
        return lhs < rhs
    if isinstance(op, ast.LtE):
        return lhs <= rhs
    if isinstance(op, ast.Gt):
        return lhs > rhs
    if isinstance(op, ast.GtE):
        return lhs >= rhs
    if isinstance(op, ast.Eq):
        return lhs == rhs
    raise ValueError(f"Unsupported comparison in subset rule: {type(op).__name__}")
