"""Build evaluation pools and bootstrap judgments from retrieval reports."""

from __future__ import annotations

from copy import deepcopy
from typing import Any


def build_candidate_pool(
    report_payload: dict[str, Any],
    *,
    include_false_negative_audit: bool = False,
) -> list[dict[str, Any]]:
    """Create a deduplicated per-query candidate pool from report top-k results."""

    pool: list[dict[str, Any]] = []
    for query in report_payload.get("queries", []):
        candidates: dict[str, dict[str, Any]] = {}
        for system_name, system_payload in query.get("systems", {}).items():
            for result in system_payload.get("results", []):
                article_id = str(result["article_id"])
                candidate = candidates.setdefault(
                    article_id,
                    {
                        "consulta_id": query["query_id"],
                        "consulta_nombre": query["name"],
                        "article_id": article_id,
                        "title": result.get("title"),
                        "summary": result.get("summary"),
                        "url": result.get("url"),
                        "source_type": result.get("source_type"),
                        "source": result.get("source"),
                        "published_at": result.get("published_at"),
                        "language": result.get("language"),
                        "selection_sources": [],
                        "systems": {},
                    },
                )
                if system_name not in candidate["selection_sources"]:
                    candidate["selection_sources"].append(system_name)
                candidate["systems"][system_name] = {
                    "rank": result.get("rank"),
                    "score": result.get("score"),
                    "min_depth": result.get("min_depth"),
                    "matched_nodes": result.get("matched_nodes"),
                    "evidence": result.get("evidence"),
                    "relation_evidence": result.get("relation_evidence"),
                    "seed_evidence": result.get("seed_evidence"),
                }

        if include_false_negative_audit:
            for audit_item in query.get("false_negative_audit", []):
                article_id = str(audit_item["article_id"])
                candidate = candidates.setdefault(
                    article_id,
                    {
                        "consulta_id": query["query_id"],
                        "consulta_nombre": query["name"],
                        "article_id": article_id,
                        "title": audit_item.get("title"),
                        "summary": audit_item.get("summary"),
                        "url": audit_item.get("url"),
                        "source_type": audit_item.get("source_type"),
                        "source": audit_item.get("source"),
                        "published_at": audit_item.get("published_at"),
                        "language": audit_item.get("language"),
                        "selection_sources": [],
                        "systems": {},
                    },
                )
                if "false_negative_audit" not in candidate["selection_sources"]:
                    candidate["selection_sources"].append("false_negative_audit")
                candidate["false_negative_audit"] = {
                    "rank": audit_item.get("rank"),
                    "lexical_score": audit_item.get("lexical_score"),
                    "matched_terms": audit_item.get("matched_terms", []),
                }
        pool.extend(candidates.values())

    return sorted(
        pool,
        key=lambda item: (
            item["consulta_id"],
            _best_rank(item["systems"]),
            _audit_rank(item),
            item["article_id"],
        ),
    )


def build_blind_annotation_queue(
    pool: list[dict[str, Any]],
    *,
    annotation_version: str = "gold-v4",
) -> list[dict[str, Any]]:
    """Strip system provenance so the annotation queue stays blind."""

    queue: list[dict[str, Any]] = []
    for item in pool:
        queue.append(
            {
                "queue_id": f"{item['consulta_id']}::{item['article_id']}",
                "consulta_id": item["consulta_id"],
                "consulta_nombre": item["consulta_nombre"],
                "article_id": item["article_id"],
                "title": item.get("title"),
                "summary": item.get("summary"),
                "url": item.get("url"),
                "source_type": item.get("source_type"),
                "source": item.get("source"),
                "published_at": item.get("published_at"),
                "language": item.get("language"),
                "annotation_version": annotation_version,
                "review_status": "pending_review",
                "relevancia": None,
                "justificacion": None,
            }
        )
    return queue


def build_blind_review_rows(
    blind_queue: list[dict[str, Any]],
    query_definitions: list[dict[str, Any]],
    node_labels: dict[str, str],
) -> list[dict[str, Any]]:
    """Expand a blind queue into review-friendly rows for CSV export."""

    query_lookup = _build_query_lookup(query_definitions, node_labels)
    rows: list[dict[str, Any]] = []

    for position, item in enumerate(blind_queue, start=1):
        query_payload = query_lookup.get(str(item["consulta_id"]), {})
        rows.append(
            {
                "review_position": position,
                "queue_id": item["queue_id"],
                "consulta_id": item["consulta_id"],
                "consulta_nombre": item["consulta_nombre"],
                "portfolio_qids": _join_values(query_payload.get("qids", [])),
                "portfolio_labels": _join_values(query_payload.get("labels", [])),
                "query_terms": _join_values(query_payload.get("query_terms", [])),
                "query_text": query_payload.get("query_text", item["consulta_nombre"]),
                "article_id": item["article_id"],
                "title": item.get("title"),
                "summary": item.get("summary"),
                "url": item.get("url"),
                "source": item.get("source"),
                "source_type": item.get("source_type"),
                "published_at": item.get("published_at"),
                "language": item.get("language"),
                "annotation_version": item.get("annotation_version"),
                "review_status": item.get("review_status"),
                "relevancia": item.get("relevancia"),
                "justificacion": item.get("justificacion"),
            }
        )

    return rows


def extract_false_negative_audit(report_payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten false-negative audit candidates from the retrieval report."""

    records: list[dict[str, Any]] = []
    for query in report_payload.get("queries", []):
        for item in query.get("false_negative_audit", []):
            record = deepcopy(item)
            record["consulta_id"] = query["query_id"]
            record["consulta_nombre"] = query["name"]
            records.append(record)
    return sorted(
        records,
        key=lambda item: (
            item["consulta_id"],
            int(item.get("rank") or 999999),
            item["article_id"],
        ),
    )


def build_bootstrap_judgments(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Assign deterministic, revisable relevance labels to a candidate pool."""

    judgments: list[dict[str, Any]] = []
    for item in pool:
        relevance, reason = _bootstrap_relevance(item)
        judgments.append(
            {
                "consulta_id": item["consulta_id"],
                "article_id": item["article_id"],
                "relevancia": relevance,
                "annotation_version": "bootstrap-v3",
                "review_status": "needs_human_review",
                "justificacion": reason,
            }
        )
    return judgments


def _bootstrap_relevance(item: dict[str, Any]) -> tuple[int, str]:
    systems = item.get("systems", {})
    appears_in_vector = "vector_baseline" in systems
    appears_in_graph = "graphrag" in systems

    graph_payload = systems.get("graphrag", {})
    matched_nodes = int(graph_payload.get("matched_nodes") or 0)
    min_depth = graph_payload.get("min_depth")

    if appears_in_vector and appears_in_graph:
        return 3, "Bootstrap: recuperado por baseline vectorial y GraphRAG."
    if appears_in_graph and min_depth == 0 and matched_nodes >= 2:
        return 3, "Bootstrap: GraphRAG recupera menciones directas a multiples entidades de la consulta."
    if appears_in_graph:
        return 2, "Bootstrap: recuperado por evidencia de grafo directa o relacional."
    if appears_in_vector:
        return 1, "Bootstrap: recuperado solo por similitud vectorial; relevancia pendiente de revision."
    return 0, "Bootstrap: candidato sin evidencia fuerte en los sistemas comparados."


def _best_rank(systems: dict[str, dict[str, Any]]) -> int:
    ranks = [int(payload["rank"]) for payload in systems.values() if payload.get("rank") is not None]
    return min(ranks) if ranks else 999999


def _audit_rank(item: dict[str, Any]) -> int:
    audit_payload = item.get("false_negative_audit") or {}
    rank = audit_payload.get("rank")
    return int(rank) if rank is not None else 999999


def _build_query_lookup(
    query_definitions: list[dict[str, Any]],
    node_labels: dict[str, str],
) -> dict[str, dict[str, Any]]:
    query_lookup: dict[str, dict[str, Any]] = {}
    for item in query_definitions:
        query_id = str(item["consulta_id"])
        qids = [str(qid) for qid in item.get("qids_empresas", [])]
        query_terms = [str(term).strip() for term in item.get("query_terms", []) if str(term).strip()]
        labels = [str(node_labels.get(qid, qid)) for qid in qids]
        query_lookup[query_id] = {
            "qids": qids,
            "labels": labels,
            "query_terms": query_terms,
            "query_text": " ".join(_unique_in_order([str(item["nombre"])] + query_terms + labels)),
        }
    return query_lookup


def _join_values(values: list[object]) -> str:
    return "; ".join(str(value) for value in values if str(value).strip())


def _unique_in_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        normalized = str(value).strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        ordered.append(normalized)
    return ordered
