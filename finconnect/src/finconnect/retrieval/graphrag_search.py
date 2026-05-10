"""GraphRAG retrieval primitives for FinConnect.

This module started as the CSV-backed GraphRAG implementation and still ships
the reference CSV backend. The search orchestration now targets a small backend
contract so the current CSV implementation and a future Neo4j implementation
can share the same retrieval semantics.

Historically the project used `data/grafo/*.csv` and `article_entities_v1.*`.
The current causal workflow instead reads the versioned artifacts configured by
the calling script, typically the `v5` graph plus `article_entities_corpus_v5`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Protocol

import pandas as pd

from finconnect.pipeline_defaults import GRAPH_RELATION_POLICY_JSON
from finconnect.retrieval.relation_policy import (
    RelationPolicy,
    load_relation_policy,
)


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
REVERSE_PROPERTY_SUFFIX = "_reverse"
GENERIC_FINANCIAL_ARTICLE_TERMS = {
    "acquires",
    "acquired",
    "advisors",
    "analyst",
    "analysts",
    "beat",
    "beats",
    "bullish",
    "buy",
    "dividend",
    "earnings",
    "etf",
    "fund",
    "funds",
    "gain",
    "gaining",
    "gains",
    "guidance",
    "holdings",
    "investor",
    "investors",
    "market",
    "markets",
    "midday",
    "moves",
    "outperform",
    "outperformed",
    "position",
    "positions",
    "premarket",
    "price",
    "prices",
    "quarter",
    "quarterly",
    "rally",
    "revenue",
    "revenues",
    "sell",
    "shares",
    "soars",
    "stock",
    "stocks",
    "street",
    "surged",
    "surges",
    "surging",
    "target",
    "targets",
    "trims",
    "upside",
    "wealth",
}

# Repo root resolved relative to this file:
# .../<repo>/finconnect/src/finconnect/retrieval/graphrag_search.py
#   parents[0] = retrieval
#   parents[1] = finconnect (inner package)
#   parents[2] = src
#   parents[3] = finconnect (outer top-level dir)
#   parents[4] = repo root
REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RELATION_POLICY = load_relation_policy(REPO_ROOT / GRAPH_RELATION_POLICY_JSON)


@dataclass(frozen=True)
class GraphSearchArtifacts:
    """CSV-backed implementation of the graph search backend."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    article_entities: pd.DataFrame

    def resolve_seed_nodes(self, portfolio_items: list[str]) -> pd.DataFrame:
        return resolve_seed_nodes(portfolio_items, self.nodes)

    def expand_seed_nodes(
        self,
        seed_nodes: pd.DataFrame,
        max_hops: int = 1,
        allowed_property_ids: set[str] | None = None,
        include_seed_nodes: bool = True,
        bidirectional_property_ids: set[str] | None = None,
    ) -> pd.DataFrame:
        return expand_seed_nodes(
            seed_nodes=seed_nodes,
            edges=self.edges,
            max_hops=max_hops,
            allowed_property_ids=allowed_property_ids,
            include_seed_nodes=include_seed_nodes,
            bidirectional_property_ids=bidirectional_property_ids,
        )

    def rank_articles(
        self,
        expanded_nodes: pd.DataFrame,
        corpus: pd.DataFrame,
        top_k: int = 10,
        relation_weights: dict[str, float] | None = None,
        thematic_terms: list[str] | None = None,
    ) -> pd.DataFrame:
        return rank_articles_from_graph(
            expanded_nodes=expanded_nodes,
            article_entities=self.article_entities,
            edges=self.edges,
            corpus=corpus,
            top_k=top_k,
            relation_weights=relation_weights,
            thematic_terms=thematic_terms,
        )


class GraphSearchBackend(Protocol):
    """Storage backend contract for GraphRAG retrieval."""

    def resolve_seed_nodes(self, portfolio_items: list[str]) -> pd.DataFrame:
        """Resolve user portfolio items into graph seeds."""

    def expand_seed_nodes(
        self,
        seed_nodes: pd.DataFrame,
        max_hops: int = 1,
        allowed_property_ids: set[str] | None = None,
        include_seed_nodes: bool = True,
        bidirectional_property_ids: set[str] | None = None,
    ) -> pd.DataFrame:
        """Expand the graph around the resolved seeds."""

    def rank_articles(
        self,
        expanded_nodes: pd.DataFrame,
        corpus: pd.DataFrame,
        top_k: int = 10,
        relation_weights: dict[str, float] | None = None,
        thematic_terms: list[str] | None = None,
    ) -> pd.DataFrame:
        """Rank articles linked to expanded graph nodes."""


def normalize_lookup_text(value: str) -> str:
    """Normalize user-provided labels for stable case-insensitive lookup."""

    return " ".join(TOKEN_PATTERN.findall(str(value).lower()))


def load_csv_graph_backend(
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
) -> GraphSearchArtifacts:
    """Load the reference CSV backend from disk."""

    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)
    article_entities = pd.read_csv(article_entities_path)

    required_nodes = {"node_id", "label"}
    required_edges = {"source_id", "property_id", "property_label", "target_id", "target_label"}
    required_links = {"article_id", "node_id", "entity_label", "confidence"}

    _require_columns(nodes, required_nodes, "nodes")
    _require_columns(edges, required_edges, "edges")
    _require_columns(article_entities, required_links, "article_entities")
    return GraphSearchArtifacts(nodes=nodes, edges=edges, article_entities=article_entities)


def load_graph_search_artifacts(
    nodes_path: Path,
    edges_path: Path,
    article_entities_path: Path,
) -> GraphSearchArtifacts:
    """Backward-compatible alias for the CSV backend loader."""

    return load_csv_graph_backend(
        nodes_path=nodes_path,
        edges_path=edges_path,
        article_entities_path=article_entities_path,
    )


def _require_columns(dataframe: pd.DataFrame, columns: set[str], table_name: str) -> None:
    missing = sorted(columns - set(dataframe.columns))
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def resolve_seed_nodes(portfolio_items: list[str], nodes: pd.DataFrame) -> pd.DataFrame:
    """Resolve portfolio QIDs or labels to graph nodes."""

    if not portfolio_items:
        raise ValueError("At least one portfolio item is required.")

    lookup = nodes.copy()
    lookup["label_norm"] = lookup["label"].map(normalize_lookup_text)
    records: list[pd.Series] = []
    unresolved: list[str] = []
    seen: set[str] = set()

    for item in portfolio_items:
        item = item.strip()
        if not item:
            continue

        matches = lookup[lookup["node_id"] == item]
        if matches.empty:
            item_norm = normalize_lookup_text(item)
            matches = lookup[lookup["label_norm"] == item_norm]

        if matches.empty:
            unresolved.append(item)
            continue

        row = matches.iloc[0]
        node_id = str(row["node_id"])
        if node_id not in seen:
            records.append(row)
            seen.add(node_id)

    if not records:
        raise ValueError(f"None of the portfolio items could be resolved: {unresolved}")

    resolved = pd.DataFrame(records).drop(columns=["label_norm"], errors="ignore")
    if unresolved:
        resolved.attrs["unresolved"] = unresolved
    return resolved.reset_index(drop=True)


def expand_seed_nodes(
    seed_nodes: pd.DataFrame,
    edges: pd.DataFrame,
    max_hops: int = 1,
    allowed_property_ids: set[str] | None = None,
    include_seed_nodes: bool = True,
    bidirectional_property_ids: set[str] | None = None,
) -> pd.DataFrame:
    """Expand seed nodes through outgoing graph edges up to `max_hops`."""

    if max_hops < 0:
        raise ValueError("max_hops must be >= 0.")

    bidirectional_property_ids = bidirectional_property_ids or set()
    seed_node_ids = {str(seed.node_id) for seed in seed_nodes.itertuples(index=False)}
    records: list[dict[str, object]] = []
    frontier: list[tuple[str, str, int, str, str]] = []
    visited_by_seed: set[tuple[str, str, str]] = set()

    for seed in seed_nodes.itertuples(index=False):
        seed_id = str(seed.node_id)
        seed_label = str(seed.label)
        frontier.append((seed_id, seed_label, 0, seed_id, seed_label))
        visited_by_seed.add((seed_id, "self", seed_id))
        if include_seed_nodes:
            records.append(
                {
                    "seed_node_id": seed_id,
                    "seed_label": seed_label,
                    "node_id": seed_id,
                    "node_label": seed_label,
                    "depth": 0,
                    "via_property_id": None,
                    "via_property_label": "self",
                    "previous_node_id": None,
                    "path": seed_id,
                    "path_labels": seed_label,
                    "default_weight": 1.0,
                    "max_hops_allowed": 0,
                }
            )

    edge_table = edges.copy()
    forward_property_ids = _forward_property_ids(allowed_property_ids)
    reverse_property_ids = _reverse_property_ids(allowed_property_ids, bidirectional_property_ids)
    if forward_property_ids:
        forward_edge_table = edge_table[edge_table["property_id"].isin(forward_property_ids)]
    else:
        forward_edge_table = edge_table
    reverse_edge_table = edge_table[edge_table["property_id"].isin(reverse_property_ids)]

    while frontier:
        current_id, seed_label, depth, path, path_labels = frontier.pop(0)
        if depth >= max_hops:
            continue

        outgoing = forward_edge_table[forward_edge_table["source_id"] == current_id]
        reverse_outgoing = reverse_edge_table[reverse_edge_table["target_id"] == current_id]
        for edge in outgoing.itertuples(index=False):
            edge_max_hops = _edge_max_hops(edge, fallback=max_hops)
            if depth + 1 > min(max_hops, edge_max_hops):
                continue
            target_id = str(edge.target_id)
            seed_id = str(path.split("->", 1)[0])
            _append_expansion_record(
                records=records,
                frontier=frontier,
                visited_by_seed=visited_by_seed,
                seed_id=seed_id,
                seed_label=seed_label,
                current_id=current_id,
                target_id=target_id,
                target_label=str(edge.target_label),
                property_id=str(edge.property_id),
                property_label=str(edge.property_label),
                depth=depth,
                path=path,
                path_labels=path_labels,
                excluded_node_ids=seed_node_ids,
                default_weight=_edge_default_weight(edge),
                max_hops_allowed=edge_max_hops,
            )

        for edge in reverse_outgoing.itertuples(index=False):
            edge_max_hops = _edge_max_hops(edge, fallback=max_hops)
            if depth + 1 > min(max_hops, edge_max_hops):
                continue
            target_id = str(edge.source_id)
            seed_id = str(path.split("->", 1)[0])
            reverse_property_id = _reverse_property_id(str(edge.property_id))
            reverse_property_label = _reverse_property_label(
                str(edge.property_id),
                str(edge.property_label),
            )
            _append_expansion_record(
                records=records,
                frontier=frontier,
                visited_by_seed=visited_by_seed,
                seed_id=seed_id,
                seed_label=seed_label,
                current_id=current_id,
                target_id=target_id,
                target_label=str(edge.source_label),
                property_id=reverse_property_id,
                property_label=reverse_property_label,
                depth=depth,
                path=path,
                path_labels=path_labels,
                excluded_node_ids=seed_node_ids,
                default_weight=_edge_default_weight(edge),
                max_hops_allowed=edge_max_hops,
            )

    expanded = pd.DataFrame.from_records(records)
    if expanded.empty:
        return expanded
    expanded = _dedupe_expanded_nodes(expanded)
    return expanded.sort_values(
        by=["depth", "seed_label", "node_label"],
        ascending=[True, True, True],
    ).reset_index(drop=True)


def rank_articles_from_graph(
    expanded_nodes: pd.DataFrame,
    article_entities: pd.DataFrame,
    edges: pd.DataFrame | None,
    corpus: pd.DataFrame,
    top_k: int = 10,
    relation_weights: dict[str, float] | None = None,
    thematic_terms: list[str] | None = None,
) -> pd.DataFrame:
    """Rank articles linked to expanded graph nodes."""

    if expanded_nodes.empty:
        return pd.DataFrame()

    matches = article_entities.merge(
        expanded_nodes,
        on="node_id",
        how="inner",
        validate="many_to_many",
    )
    if matches.empty:
        return pd.DataFrame()

    matches = matches.copy()
    node_semantic_hints = _build_node_semantic_hints(edges)
    matches["node_semantic_hints"] = matches["node_id"].map(node_semantic_hints).fillna("")
    matches["depth_weight"] = matches["depth"].map(_depth_weight)
    matches["relation_weight"] = matches.apply(
        lambda row: _relation_weight(
            row.get("via_property_id"),
            relation_weights,
            fallback_weight=row.get("default_weight"),
        ),
        axis=1,
    )
    matches["path_score"] = (
        matches["confidence"].astype(float)
        * matches["depth_weight"]
        * matches["relation_weight"]
    )
    matches["graph_score"] = matches["path_score"]
    node_scores = (
        matches.groupby(["article_id", "node_id"], as_index=False)
        .agg(
            graph_score=("graph_score", "max"),
            depth=("depth", "min"),
        )
    )
    article_scores = (
        node_scores.groupby("article_id", as_index=False)
        .agg(
            graph_score=("graph_score", "sum"),
            min_depth=("depth", "min"),
            matched_nodes=("node_id", "nunique"),
        )
    )
    evidence = (
        matches.groupby("article_id", as_index=False)
        .agg(
            matched_mentions=("mention", "nunique"),
            evidence=("node_label", _join_unique),
            relation_evidence=("via_property_label", _join_unique),
            seed_evidence=("seed_label", _join_unique),
            node_semantic_hints=("node_semantic_hints", _join_unique),
        )
    )
    explainability = _build_explainability_paths(matches)

    ranking = (
        article_scores.merge(evidence, on="article_id", how="left", validate="one_to_one")
        .merge(explainability, on="article_id", how="left", validate="one_to_one")
        .merge(corpus, on="article_id", how="left", validate="one_to_one")
    )
    normalized_thematic_terms = normalize_thematic_terms(thematic_terms)
    if normalized_thematic_terms:
        thematic_features = ranking.apply(
            lambda row: pd.Series(_thematic_signal(row, normalized_thematic_terms)),
            axis=1,
        )
        ranking = pd.concat([ranking, thematic_features], axis=1)
        ranking["score"] = ranking["graph_score"] * ranking["thematic_multiplier"]
    else:
        ranking["matched_thematic_terms"] = [[] for _ in range(len(ranking))]
        ranking["thematic_term_count"] = 0
        ranking["thematic_term_total"] = 0
        ranking["thematic_term_coverage"] = 0.0
        ranking["thematic_multiplier"] = 1.0
        ranking["score"] = ranking["graph_score"]

    ranking = (
        ranking.sort_values(
            by=["score", "thematic_term_count", "min_depth", "matched_nodes", "matched_mentions", "article_id"],
            ascending=[False, False, True, False, False, True],
            kind="mergesort",
        )
        .head(top_k)
        .reset_index(drop=True)
    )
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    preferred_order = [
        "rank",
        "score",
        "graph_score",
        "article_id",
        "title",
        "summary",
        "url",
        "source_type",
        "source",
        "published_at",
        "language",
        "min_depth",
        "matched_nodes",
        "matched_mentions",
        "seed_evidence",
        "evidence",
        "relation_evidence",
        "matched_thematic_terms",
        "thematic_term_count",
        "thematic_term_total",
        "thematic_term_coverage",
        "thematic_multiplier",
        "explainability_paths",
    ]
    ordered_columns = [column for column in preferred_order if column in ranking.columns]
    trailing_columns = [column for column in ranking.columns if column not in ordered_columns]
    return ranking[ordered_columns + trailing_columns]


def search_graph(
    portfolio_items: list[str],
    artifacts: GraphSearchBackend,
    corpus: pd.DataFrame,
    max_hops: int = 1,
    top_k: int = 10,
    allowed_property_ids: set[str] | None = None,
    include_seed_nodes: bool = True,
    relation_weights: dict[str, float] | None = None,
    bidirectional_property_ids: set[str] | None = None,
    relation_policy: RelationPolicy | None = DEFAULT_RELATION_POLICY,
    thematic_terms: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Resolve a portfolio, expand the graph, and rank linked articles."""

    if relation_policy is not None and relation_weights is None:
        relation_weights = relation_policy.relation_weights()

    if bidirectional_property_ids is None:
        if relation_policy is not None:
            bidirectional_property_ids = relation_policy.bidirectional_relation_ids()
        else:
            bidirectional_property_ids = set()

    seed_nodes = artifacts.resolve_seed_nodes(portfolio_items)
    selected_property_ids = allowed_property_ids
    if selected_property_ids is None and relation_policy is not None:
        selected_property_ids = relation_policy.enabled_relation_ids()
    elif selected_property_ids is None and relation_weights is not None:
        selected_property_ids = set(relation_weights)

    expanded_nodes = artifacts.expand_seed_nodes(
        seed_nodes=seed_nodes,
        max_hops=max_hops,
        allowed_property_ids=selected_property_ids,
        include_seed_nodes=include_seed_nodes,
        bidirectional_property_ids=bidirectional_property_ids,
    )
    results = artifacts.rank_articles(
        expanded_nodes=expanded_nodes,
        corpus=corpus,
        top_k=top_k,
        relation_weights=relation_weights,
        thematic_terms=thematic_terms,
    )
    return seed_nodes, expanded_nodes, results


def normalize_thematic_terms(values: list[str] | None) -> list[str]:
    if not values:
        return []
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized_value = normalize_lookup_text(str(value))
        if not normalized_value or normalized_value in seen:
            continue
        seen.add(normalized_value)
        normalized.append(normalized_value)
    return normalized


def _depth_weight(depth: int) -> float:
    if depth <= 0:
        return 1.0
    if depth == 1:
        return 0.75
    return 0.5


def _relation_weight(
    property_id: object,
    relation_weights: dict[str, float] | None,
    fallback_weight: object = None,
) -> float:
    if property_id is None or pd.isna(property_id):
        return 1.0
    if relation_weights is not None and str(property_id) in relation_weights:
        return relation_weights[str(property_id)]
    if fallback_weight is not None and not pd.isna(fallback_weight):
        return float(fallback_weight)
    return 0.25


def _join_unique(values: pd.Series) -> str:
    unique_values = [str(value) for value in values.dropna().unique()]
    return "; ".join(unique_values)


def _build_node_semantic_hints(edges: pd.DataFrame | None) -> dict[str, str]:
    if edges is None or edges.empty:
        return {}

    hints_by_node: dict[str, list[str]] = {}
    seen_by_node: dict[str, set[str]] = {}
    for edge in edges.itertuples(index=False):
        source_id = str(edge.source_id)
        hint = normalize_lookup_text(getattr(edge, "target_label", ""))
        if not hint:
            continue
        seen = seen_by_node.setdefault(source_id, set())
        if hint in seen:
            continue
        seen.add(hint)
        hints_by_node.setdefault(source_id, []).append(hint)

    return {
        node_id: " ".join(hints)
        for node_id, hints in hints_by_node.items()
    }


def _contains_normalized_term(text_norm: str, term_norm: str) -> bool:
    if not text_norm or not term_norm:
        return False
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(term_norm)}(?![a-z0-9])")
    return bool(pattern.search(text_norm))


def _thematic_signal(row: pd.Series, thematic_terms: list[str]) -> dict[str, object]:
    text_norm = normalize_lookup_text(
        " ".join(
            str(value)
            for value in [
                row.get("title"),
                row.get("summary"),
                row.get("text_for_embedding"),
            ]
            if value is not None and not pd.isna(value)
        )
    )
    graph_hint_norm = normalize_lookup_text(str(row.get("node_semantic_hints") or ""))
    matched_terms: list[str] = []
    term_scores: list[float] = []
    for term in thematic_terms:
        if _contains_normalized_term(text_norm, term) or _contains_normalized_term(graph_hint_norm, term):
            matched_terms.append(term)
            term_scores.append(1.0)
            continue

        tokens = term.split()
        if len(tokens) <= 1:
            term_scores.append(0.0)
            continue

        matched_token_count = sum(
            1
            for token in tokens
            if _contains_normalized_term(text_norm, token)
            or _contains_normalized_term(graph_hint_norm, token)
        )
        partial_score = matched_token_count / len(tokens)
        if partial_score > 0:
            matched_terms.append(term)
        term_scores.append(partial_score)

    term_total = len(thematic_terms)
    coverage = sum(term_scores) / term_total if term_total else 0.0
    term_count = len(matched_terms)
    generic_financial_penalty = _generic_financial_penalty(text_norm, term_count, coverage)
    multiplier = (0.25 + coverage) * generic_financial_penalty if term_total else 1.0
    return {
        "matched_thematic_terms": matched_terms,
        "thematic_term_count": term_count,
        "thematic_term_total": term_total,
        "thematic_term_coverage": coverage,
        "thematic_multiplier": multiplier,
    }


def _generic_financial_penalty(text_norm: str, term_count: int, coverage: float) -> float:
    if not _is_generic_financial_article(text_norm):
        return 1.0
    if term_count == 0:
        return 0.35
    if coverage < 0.5:
        return 0.6
    return 1.0


def _is_generic_financial_article(text_norm: str) -> bool:
    tokens = set(text_norm.split())
    return bool(tokens & GENERIC_FINANCIAL_ARTICLE_TERMS)


def _forward_property_ids(allowed_property_ids: set[str] | None) -> set[str] | None:
    if allowed_property_ids is None:
        return None
    return {
        property_id
        for property_id in allowed_property_ids
        if not property_id.endswith(REVERSE_PROPERTY_SUFFIX)
    }


def _reverse_property_ids(
    allowed_property_ids: set[str] | None,
    bidirectional_property_ids: set[str],
) -> set[str]:
    if allowed_property_ids is None:
        return set(bidirectional_property_ids)

    reverse_ids = {
        property_id.removesuffix(REVERSE_PROPERTY_SUFFIX)
        for property_id in allowed_property_ids
        if property_id.endswith(REVERSE_PROPERTY_SUFFIX)
    }
    return reverse_ids | (allowed_property_ids & bidirectional_property_ids)


def _append_expansion_record(
    *,
    records: list[dict[str, object]],
    frontier: list[tuple[str, str, int, str, str]],
    visited_by_seed: set[tuple[str, str, str]],
    seed_id: str,
    seed_label: str,
    current_id: str,
    target_id: str,
    target_label: str,
    property_id: str,
    property_label: str,
    depth: int,
    path: str,
    path_labels: str,
    excluded_node_ids: set[str],
    default_weight: float,
    max_hops_allowed: int,
) -> None:
    if target_id in excluded_node_ids:
        return

    visit_key = (seed_id, property_id, target_id)
    if visit_key in visited_by_seed:
        return

    visited_by_seed.add(visit_key)
    next_path = f"{path}->{property_id}->{target_id}"
    next_path_labels = f"{path_labels} -> {property_label} -> {target_label}"
    next_depth = depth + 1
    records.append(
        {
            "seed_node_id": seed_id,
            "seed_label": seed_label,
            "node_id": target_id,
            "node_label": target_label,
            "depth": next_depth,
            "via_property_id": property_id,
            "via_property_label": property_label,
            "previous_node_id": current_id,
            "path": next_path,
            "path_labels": next_path_labels,
            "default_weight": default_weight,
            "max_hops_allowed": max_hops_allowed,
        }
    )
    frontier.append((target_id, seed_label, next_depth, next_path, next_path_labels))


def _reverse_property_id(property_id: str) -> str:
    return f"{property_id}{REVERSE_PROPERTY_SUFFIX}"


def _reverse_property_label(property_id: str, property_label: str) -> str:
    if property_id == "P452":
        return "industry peer"
    return f"{property_label} (reverse)"


def _dedupe_expanded_nodes(expanded: pd.DataFrame) -> pd.DataFrame:
    return (
        expanded.sort_values(
            by=["depth", "seed_label", "node_label", "via_property_id", "path"],
            ascending=[True, True, True, True, True],
        )
        .drop_duplicates(subset=["seed_node_id", "node_id", "path"], keep="first")
        .reset_index(drop=True)
    )


def _edge_default_weight(edge) -> float:
    value = getattr(edge, "default_weight", None)
    if value is None or pd.isna(value):
        return 0.25
    return float(value)


def _edge_max_hops(edge, fallback: int) -> int:
    value = getattr(edge, "max_hops_allowed", None)
    if value is None or pd.isna(value):
        return int(fallback)
    return int(value)


def _build_explainability_paths(matches: pd.DataFrame) -> pd.DataFrame:
    records: list[dict[str, object]] = []
    for article_id, group in matches.groupby("article_id", sort=False):
        ordered = (
            group.sort_values(
                by=["path_score", "depth", "node_label", "seed_label"],
                ascending=[False, True, True, True],
            )
            .drop_duplicates(subset=["seed_node_id", "node_id", "path"], keep="first")
            .head(3)
        )
        paths = []
        for row in ordered.itertuples(index=False):
            path_labels = str(getattr(row, "path_labels", "") or getattr(row, "node_label", ""))
            paths.append(
                {
                    "path": f"{path_labels} -> article",
                    "score": round(float(row.path_score), 6),
                    "seed": str(row.seed_label),
                    "relation": str(getattr(row, "via_property_label", "self")),
                    "node": str(row.node_label),
                    "depth": int(row.depth),
                }
            )
        records.append({"article_id": article_id, "explainability_paths": paths})
    return pd.DataFrame.from_records(records)
