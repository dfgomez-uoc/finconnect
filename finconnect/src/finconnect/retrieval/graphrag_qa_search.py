"""Query-aware GraphRAG retriever (graphrag_qa).

The current ``graphrag`` retriever performs a structural BFS expansion from
portfolio seeds and only injects query semantics at scoring time through
thematic-term overlap. ``graphrag_qa`` integrates the query embedding earlier:

1. **Seed gating** keeps the portfolio-defined seeds untouched (the portfolio is
   the anchor; the query does not change which seeds are used).
2. **Edge-level pruning during k-hop expansion.** For each candidate
   ``(entity, relation, target)`` the retriever computes
   ``score_edge = cos(e_q, e_relation) + cos(e_q, e_target)`` and keeps the
   top ``N_edge`` edges per source per hop. This replaces the uniform
   policy-driven expansion of ``graphrag``.
3. **Path-level scoring of candidate articles.** A candidate article reached
   through path ``seed -> ... -> entity`` receives
   ``score_article = α * path_semantic + β * structural_decay + γ * cos(e_q, e_article)``,
   aggregated over all reaching paths via log-sum-exp.

The retriever returns a DataFrame compatible with the existing GraphRAG
pipeline (same headline columns) plus a ``graphrag_qa_paths`` column that
exposes the top reaching paths for downstream rendering (manuscript and
generation demo).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import re
from typing import Iterable

import numpy as np
import pandas as pd

from finconnect.embeddings.providers import EmbeddingProvider
from finconnect.retrieval.graphrag_search import (
    REVERSE_PROPERTY_SUFFIX,
    GraphSearchArtifacts,
    resolve_seed_nodes,
)
from finconnect.retrieval.relation_policy import RelationPolicy


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class GraphEmbeddingIndex:
    """Aligned matrix + metadata view used for cosine lookups."""

    vectors: np.ndarray
    metadata: pd.DataFrame
    key_column: str

    def vector(self, key: str) -> np.ndarray | None:
        row = self._row_index().get(str(key))
        if row is None:
            return None
        return self.vectors[row]

    def cosine(self, key: str, query_vector: np.ndarray) -> float:
        vec = self.vector(key)
        if vec is None:
            return 0.0
        return float(np.dot(vec, query_vector))

    def _row_index(self) -> dict[str, int]:
        cached = self.__dict__.get("_cache")
        if cached is None:
            cached = {
                str(value): idx
                for idx, value in enumerate(self.metadata[self.key_column].tolist())
            }
            object.__setattr__(self, "_cache", cached)
        return cached


@dataclass(frozen=True)
class GraphRAGQAArtifacts:
    """Bundle the artifacts the query-aware retriever needs."""

    graph: GraphSearchArtifacts
    relation_index: GraphEmbeddingIndex
    entity_index: GraphEmbeddingIndex
    article_index: GraphEmbeddingIndex


ENTITY_SCORE_NORMALIZATIONS = ("none", "sqrt_degree", "log_idf")


@dataclass(frozen=True)
class GraphRAGQAConfig:
    """Hyperparameters for the query-aware retriever."""

    n_edge: int = 5
    k_hop: int = 2
    alpha: float = 0.5
    beta: float = 0.2
    gamma: float = 0.3
    structural_decay: float = 0.5
    aggregation: str = "logsumexp"  # or "max"
    entity_score_normalization: str = "none"  # one of ENTITY_SCORE_NORMALIZATIONS

    def __post_init__(self) -> None:
        if self.entity_score_normalization not in ENTITY_SCORE_NORMALIZATIONS:
            raise ValueError(
                f"entity_score_normalization must be one of "
                f"{ENTITY_SCORE_NORMALIZATIONS}, got '{self.entity_score_normalization}'."
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "n_edge": int(self.n_edge),
            "k_hop": int(self.k_hop),
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "gamma": float(self.gamma),
            "structural_decay": float(self.structural_decay),
            "aggregation": str(self.aggregation),
            "entity_score_normalization": str(self.entity_score_normalization),
        }


DEFAULT_QA_CONFIG = GraphRAGQAConfig()


def load_graph_embedding_index(
    vectors_path: Path,
    metadata_path: Path,
    key_column: str,
) -> GraphEmbeddingIndex:
    """Load a row-aligned embedding index from .npy + .csv files."""

    vectors = np.load(vectors_path).astype(np.float32)
    metadata = pd.read_csv(metadata_path)
    if len(metadata) != vectors.shape[0]:
        raise ValueError(
            f"{metadata_path.name} and {vectors_path.name} are misaligned: "
            f"{len(metadata)} rows vs {vectors.shape[0]} vectors."
        )
    if key_column not in metadata.columns:
        raise ValueError(f"Metadata is missing key column '{key_column}'.")
    return GraphEmbeddingIndex(vectors=vectors, metadata=metadata, key_column=key_column)


def build_article_embedding_index(
    *,
    vectors: np.ndarray,
    metadata: pd.DataFrame,
) -> GraphEmbeddingIndex:
    """Wrap an existing vector index (article embeddings) as a GraphEmbeddingIndex."""

    if "article_id" not in metadata.columns:
        raise ValueError("Article vector metadata must include 'article_id'.")
    return GraphEmbeddingIndex(
        vectors=np.asarray(vectors, dtype=np.float32),
        metadata=metadata.reset_index(drop=True),
        key_column="article_id",
    )


def search_graph_qa(
    *,
    portfolio_items: list[str],
    query_text: str,
    artifacts: GraphRAGQAArtifacts,
    provider: EmbeddingProvider,
    corpus: pd.DataFrame,
    relation_policy: RelationPolicy,
    bidirectional_property_ids: set[str] | None = None,
    config: GraphRAGQAConfig = DEFAULT_QA_CONFIG,
    top_k: int = 10,
) -> dict[str, object]:
    """Run the query-aware graph traversal and return a top-k DataFrame.

    Returns a dict with keys ``seed_nodes``, ``expanded_nodes``, ``results``,
    ``diagnostics`` mirroring the legacy graph search return shape so the
    retrieval report can plug in without churn.
    """

    if config.k_hop < 1:
        raise ValueError("k_hop must be >= 1.")

    seed_nodes = resolve_seed_nodes(portfolio_items, artifacts.graph.nodes)
    query_vector = _l2_normalize(provider.embed_texts([query_text])[0])

    allowed_relations = relation_policy.enabled_relation_ids()
    bidirectional = bidirectional_property_ids
    if bidirectional is None:
        bidirectional = relation_policy.bidirectional_relation_ids()

    entity_score_factor = _compute_entity_score_factor(
        normalization=config.entity_score_normalization,
        edges=artifacts.graph.edges,
        article_entities=artifacts.graph.article_entities,
    )

    expansion_paths = _expand_query_aware(
        seed_nodes=seed_nodes,
        edges=artifacts.graph.edges,
        relation_index=artifacts.relation_index,
        entity_index=artifacts.entity_index,
        query_vector=query_vector,
        allowed_relations=allowed_relations,
        bidirectional_relations=bidirectional,
        config=config,
        entity_score_factor=entity_score_factor,
    )

    expanded_nodes = _materialize_expanded_nodes(expansion_paths)
    results = _rank_articles_qa(
        expansion_paths=expansion_paths,
        article_entities=artifacts.graph.article_entities,
        article_index=artifacts.article_index,
        corpus=corpus,
        query_vector=query_vector,
        config=config,
        top_k=top_k,
    )

    diagnostics = {
        "status": "ok",
        "expanded_nodes": int(len(expanded_nodes)),
        "result_count": int(len(results)),
        "direct_result_count": int((results["min_depth"] == 0).sum()) if not results.empty else 0,
        "indirect_result_count": int((results["min_depth"] > 0).sum()) if not results.empty else 0,
        "config": config.to_dict(),
        "policy_id": relation_policy.policy_id,
    }
    return {
        "seed_nodes": seed_nodes,
        "expanded_nodes": expanded_nodes,
        "results": results,
        "diagnostics": diagnostics,
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return vector.astype(np.float32)
    return (vector / norm).astype(np.float32)


@dataclass
class _PathRecord:
    seed_id: str
    seed_label: str
    target_id: str
    target_label: str
    depth: int
    relations: list[str]  # effective relation ids along the path (with reverse suffix where applicable)
    relation_labels: list[str]
    nodes: list[str]  # node ids along the path including the seed
    node_labels: list[str]
    edge_scores: list[float]

    def path_semantic(self) -> float:
        if not self.edge_scores:
            return 0.0
        return float(sum(self.edge_scores) / len(self.edge_scores))

    def structural_decay(self, decay_rate: float) -> float:
        if self.depth <= 0:
            return 1.0
        return float(math.exp(-decay_rate * (self.depth - 1)))

    def path_label(self) -> str:
        parts: list[str] = [self.node_labels[0]] if self.node_labels else []
        for relation_label, target_label in zip(self.relation_labels, self.node_labels[1:]):
            parts.append(relation_label)
            parts.append(target_label)
        return " -> ".join(parts)


def _compute_entity_score_factor(
    *,
    normalization: str,
    edges: pd.DataFrame,
    article_entities: pd.DataFrame,
) -> dict[str, float]:
    """Pre-compute multiplicative factors applied to ``cos(query, entity)``.

    The factor is keyed by ``node_id`` (target QID). For the default
    ``none`` mode every entity gets factor 1.0, so we return an empty
    dict and let the caller fall back to 1.0 — no allocations on the
    locked v1 path.

    ``sqrt_degree``: inverse-sqrt of the node's total degree in
    ``edges`` (in + out). Hub nodes (Nvidia, semiconductor industry)
    get a smaller factor; nicheentities are left near 1.0.

    ``log_idf``: classic IDF
    ``log(N / max(document_frequency, 1))`` where N is the number of
    articles linked through ``article_entities`` and the document
    frequency is the count of distinct articles mentioning the node.
    Document frequency (not raw mention count) is what makes the
    Neo4j and CSV backends agree exactly: the loader collapses
    duplicate (article, entity) rows but the set of distinct
    article_ids per node_id is identical.
    """

    if normalization == "none":
        return {}

    if normalization == "sqrt_degree":
        if edges is None or edges.empty:
            return {}
        # Deduplicate on (source, property, target) to match Neo4j MERGE
        # semantics — the CSV table holds the raw expansion records (one
        # per source-system / expansion-mode), while Neo4j collapses them
        # on the directed edge identity. Counting unique triples here
        # keeps both backends bit-for-bit equal in the parity test.
        unique_edges = edges.drop_duplicates(
            subset=["source_id", "property_id", "target_id"]
        )
        sources = unique_edges["source_id"].astype(str).value_counts()
        targets = unique_edges["target_id"].astype(str).value_counts()
        degree = sources.add(targets, fill_value=0)
        # 1/sqrt(degree); guard against degree==0 (returns 1.0).
        return {
            qid: 1.0 / math.sqrt(max(float(value), 1.0))
            for qid, value in degree.items()
        }

    if normalization == "log_idf":
        if (
            article_entities is None
            or article_entities.empty
            or "node_id" not in article_entities.columns
            or "article_id" not in article_entities.columns
        ):
            return {}
        # Document frequency = distinct articles per entity.
        df_per_qid = (
            article_entities[["article_id", "node_id"]]
            .drop_duplicates()
            .groupby("node_id")["article_id"]
            .nunique()
        )
        total_articles = int(article_entities["article_id"].astype(str).nunique())
        if total_articles <= 0:
            return {}
        factors: dict[str, float] = {}
        for qid, value in df_per_qid.items():
            df = max(int(value), 1)
            # log(N / df) is non-negative because df <= N.
            factors[str(qid)] = math.log(total_articles / df)
        return factors

    raise ValueError(f"Unknown entity_score_normalization: '{normalization}'.")


def _expand_query_aware(
    *,
    seed_nodes: pd.DataFrame,
    edges: pd.DataFrame,
    relation_index: GraphEmbeddingIndex,
    entity_index: GraphEmbeddingIndex,
    query_vector: np.ndarray,
    allowed_relations: set[str],
    bidirectional_relations: set[str],
    config: GraphRAGQAConfig,
    entity_score_factor: dict[str, float] | None = None,
) -> list[_PathRecord]:
    forward_table = edges[edges["property_id"].astype(str).isin(allowed_relations)]
    reverse_property_ids = allowed_relations & bidirectional_relations
    reverse_table = edges[edges["property_id"].astype(str).isin(reverse_property_ids)]

    by_source: dict[str, pd.DataFrame] = {
        str(source): group for source, group in forward_table.groupby("source_id")
    }
    by_target: dict[str, pd.DataFrame] = {
        str(target): group for target, group in reverse_table.groupby("target_id")
    }

    paths: list[_PathRecord] = []
    for seed in seed_nodes.itertuples(index=False):
        seed_id = str(seed.node_id)
        seed_label = str(seed.label)
        # Self path (depth 0) so seed-linked articles still appear.
        paths.append(
            _PathRecord(
                seed_id=seed_id,
                seed_label=seed_label,
                target_id=seed_id,
                target_label=seed_label,
                depth=0,
                relations=[],
                relation_labels=[],
                nodes=[seed_id],
                node_labels=[seed_label],
                edge_scores=[],
            )
        )

    frontier: list[_PathRecord] = [p for p in paths if p.depth == 0]

    for hop in range(1, config.k_hop + 1):
        next_frontier: list[_PathRecord] = []
        for path in frontier:
            current_id = path.target_id
            candidates = _enumerate_candidate_edges(
                current_id=current_id,
                by_source=by_source,
                by_target=by_target,
                bidirectional_relations=bidirectional_relations,
            )
            scored = _score_edges(
                candidates,
                relation_index,
                entity_index,
                query_vector,
                entity_score_factor=entity_score_factor,
            )
            visited_targets = set(path.nodes)
            kept = _keep_top_n_edges(scored, config.n_edge, visited_targets)
            for edge in kept:
                extended = _PathRecord(
                    seed_id=path.seed_id,
                    seed_label=path.seed_label,
                    target_id=edge["target_id"],
                    target_label=edge["target_label"],
                    depth=hop,
                    relations=path.relations + [edge["effective_relation_id"]],
                    relation_labels=path.relation_labels + [edge["effective_relation_label"]],
                    nodes=path.nodes + [edge["target_id"]],
                    node_labels=path.node_labels + [edge["target_label"]],
                    edge_scores=path.edge_scores + [edge["score"]],
                )
                paths.append(extended)
                next_frontier.append(extended)
        frontier = next_frontier

    return paths


def _enumerate_candidate_edges(
    *,
    current_id: str,
    by_source: dict[str, pd.DataFrame],
    by_target: dict[str, pd.DataFrame],
    bidirectional_relations: set[str],
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []

    forward = by_source.get(current_id)
    if forward is not None:
        for row in forward.itertuples(index=False):
            candidates.append(
                {
                    "effective_relation_id": str(row.property_id),
                    "effective_relation_label": str(row.property_label),
                    "target_id": str(row.target_id),
                    "target_label": str(row.target_label),
                }
            )

    reverse = by_target.get(current_id)
    if reverse is not None:
        for row in reverse.itertuples(index=False):
            property_id = str(row.property_id)
            if property_id not in bidirectional_relations:
                continue
            candidates.append(
                {
                    "effective_relation_id": f"{property_id}{REVERSE_PROPERTY_SUFFIX}",
                    "effective_relation_label": _reverse_label(property_id, str(row.property_label)),
                    "target_id": str(row.source_id),
                    "target_label": str(row.source_label),
                }
            )
    return candidates


def _reverse_label(property_id: str, label: str) -> str:
    if property_id == "P452":
        return "industry peer"
    return f"{label} (reverse)"


def _score_edges(
    candidates: list[dict[str, object]],
    relation_index: GraphEmbeddingIndex,
    entity_index: GraphEmbeddingIndex,
    query_vector: np.ndarray,
    entity_score_factor: dict[str, float] | None = None,
) -> list[dict[str, object]]:
    scored: list[dict[str, object]] = []
    for cand in candidates:
        relation_score = relation_index.cosine(str(cand["effective_relation_id"]), query_vector)
        target_id = str(cand["target_id"])
        raw_target_score = entity_index.cosine(target_id, query_vector)
        if entity_score_factor:
            factor = float(entity_score_factor.get(target_id, 1.0))
            target_score = raw_target_score * factor
        else:
            target_score = raw_target_score
        scored.append({
            **cand,
            "relation_score": relation_score,
            "target_score": target_score,
            "score": relation_score + target_score,
        })
    return scored


def _keep_top_n_edges(
    scored: list[dict[str, object]],
    n_edge: int,
    visited_targets: set[str],
) -> list[dict[str, object]]:
    deduped: dict[str, dict[str, object]] = {}
    for edge in scored:
        target_id = str(edge["target_id"])
        if target_id in visited_targets:
            continue
        existing = deduped.get(target_id)
        if existing is None or float(edge["score"]) > float(existing["score"]):
            deduped[target_id] = edge
    sorted_edges = sorted(deduped.values(), key=lambda e: float(e["score"]), reverse=True)
    return sorted_edges[: max(0, int(n_edge))]


def _materialize_expanded_nodes(paths: list[_PathRecord]) -> pd.DataFrame:
    if not paths:
        return pd.DataFrame()
    records: list[dict[str, object]] = []
    for path in paths:
        path_string = _build_arrow_path(path)
        previous_node = path.nodes[-2] if len(path.nodes) >= 2 else None
        records.append(
            {
                "seed_node_id": path.seed_id,
                "seed_label": path.seed_label,
                "node_id": path.target_id,
                "node_label": path.target_label,
                "depth": path.depth,
                "via_property_id": path.relations[-1] if path.relations else None,
                "via_property_label": path.relation_labels[-1] if path.relation_labels else "self",
                "previous_node_id": previous_node,
                "path": path_string,
                "path_relation_ids": ",".join(path.relations),
                "path_node_ids": ",".join(path.nodes),
                "path_label": path.path_label(),
                "path_semantic": path.path_semantic(),
            }
        )
    expanded = pd.DataFrame.from_records(records)
    expanded = expanded.sort_values(by=["depth", "seed_label", "node_label"], ascending=[True, True, True])
    expanded = expanded.drop_duplicates(subset=["seed_node_id", "node_id", "path_relation_ids"], keep="first")
    return expanded.reset_index(drop=True)


def _build_arrow_path(path: _PathRecord) -> str:
    if not path.nodes:
        return ""
    parts: list[str] = [path.nodes[0]]
    for relation_id, target_id in zip(path.relations, path.nodes[1:]):
        parts.append(relation_id)
        parts.append(target_id)
    return "->".join(parts)


def _rank_articles_qa(
    *,
    expansion_paths: list[_PathRecord],
    article_entities: pd.DataFrame,
    article_index: GraphEmbeddingIndex,
    corpus: pd.DataFrame,
    query_vector: np.ndarray,
    config: GraphRAGQAConfig,
    top_k: int,
) -> pd.DataFrame:
    if not expansion_paths:
        return pd.DataFrame()

    paths_by_node: dict[str, list[_PathRecord]] = {}
    for path in expansion_paths:
        paths_by_node.setdefault(path.target_id, []).append(path)

    if "node_id" not in article_entities.columns or "article_id" not in article_entities.columns:
        return pd.DataFrame()

    relevant_links = article_entities[article_entities["node_id"].astype(str).isin(paths_by_node.keys())]
    if relevant_links.empty:
        return pd.DataFrame()

    # Mirror graphrag_search.py:422-428: collapse duplicate mention rows
    # for the same (article, entity) by keeping the max-confidence row.
    # Without this, the score (logsumexp over per-row path-scores) inflates
    # for article-entity pairs with redundant rows in the CSV — making
    # rankings sensitive to whether the data came through `--storage csv`
    # (39 045 raw rows) or `--storage neo4j` (38 986 edges, with the
    # loader's MERGE collapsing 59 degenerate NER-substring duplicates).
    scoring_links = (
        relevant_links.sort_values("confidence", ascending=False, kind="mergesort")
        .drop_duplicates(subset=["article_id", "node_id"], keep="first")
    )

    # Track distinct mention strings per article from the *raw* table — this
    # mirrors `matched_mentions=("mention", "nunique")` in graphrag_search.py:440
    # and is used as a final tiebreaker only.
    article_mentions: dict[str, set[str]] = {}
    for raw in relevant_links.itertuples(index=False):
        mention_value = getattr(raw, "mention", None)
        if mention_value is None or (isinstance(mention_value, float) and math.isnan(mention_value)):
            continue
        article_mentions.setdefault(str(raw.article_id), set()).add(str(mention_value))

    article_path_scores: dict[str, list[dict[str, object]]] = {}
    article_min_depth: dict[str, int] = {}
    article_seeds: dict[str, set[str]] = {}
    article_evidence_nodes: dict[str, set[str]] = {}
    article_relation_evidence: dict[str, set[str]] = {}
    article_top_paths: dict[str, list[dict[str, object]]] = {}

    for row in scoring_links.itertuples(index=False):
        article_id = str(row.article_id)
        node_id = str(row.node_id)
        link_confidence = float(getattr(row, "confidence", 1.0) or 1.0)
        article_cos = article_index.cosine(article_id, query_vector)
        for path in paths_by_node.get(node_id, []):
            path_semantic = path.path_semantic()
            structural = path.structural_decay(config.structural_decay)
            score = (
                config.alpha * path_semantic
                + config.beta * structural
                + config.gamma * article_cos
            ) * link_confidence
            article_path_scores.setdefault(article_id, []).append(
                {"score": score, "depth": path.depth}
            )
            article_min_depth[article_id] = min(article_min_depth.get(article_id, path.depth), path.depth)
            article_seeds.setdefault(article_id, set()).add(path.seed_label)
            article_evidence_nodes.setdefault(article_id, set()).add(path.target_label)
            for relation_label in path.relation_labels:
                article_relation_evidence.setdefault(article_id, set()).add(relation_label)
            article_top_paths.setdefault(article_id, []).append(
                {
                    "path": path.path_label(),
                    "depth": path.depth,
                    "path_semantic": path_semantic,
                    "structural_decay": structural,
                    "article_cosine": article_cos,
                    "seed": path.seed_label,
                    "relations": list(path.relation_labels),
                    "score": score,
                }
            )

    if not article_path_scores:
        return pd.DataFrame()

    aggregated_records: list[dict[str, object]] = []
    for article_id, entries in article_path_scores.items():
        scores = [float(entry["score"]) for entry in entries]
        if config.aggregation == "max":
            aggregated = max(scores)
        else:
            aggregated = _logsumexp(scores)
        sorted_paths = sorted(article_top_paths.get(article_id, []), key=lambda p: float(p["score"]), reverse=True)[:3]
        aggregated_records.append(
            {
                "article_id": article_id,
                "score": aggregated,
                "graph_score": aggregated,
                "min_depth": int(article_min_depth.get(article_id, 0)),
                "matched_nodes": len(article_evidence_nodes.get(article_id, set())),
                "matched_mentions": len(article_mentions.get(article_id, set())),
                "seed_evidence": "; ".join(sorted(article_seeds.get(article_id, set()))),
                "evidence": "; ".join(sorted(article_evidence_nodes.get(article_id, set()))),
                "relation_evidence": "; ".join(sorted(article_relation_evidence.get(article_id, set()))),
                "graphrag_qa_paths": sorted_paths,
                "explainability_paths": [
                    {
                        "path": p["path"] + " -> article",
                        "score": round(float(p["score"]), 6),
                        "seed": p["seed"],
                        "relation": "; ".join(p["relations"]) if p["relations"] else "self",
                        "node": p["path"].split(" -> ")[-1] if p["path"] else "",
                        "depth": int(p["depth"]),
                    }
                    for p in sorted_paths
                ],
            }
        )

    ranking = pd.DataFrame.from_records(aggregated_records)
    ranking = ranking.merge(corpus, on="article_id", how="left")
    ranking = ranking.sort_values(
        by=["score", "min_depth", "matched_nodes", "matched_mentions", "article_id"],
        ascending=[False, True, False, False, True],
        kind="mergesort",
    ).head(top_k).reset_index(drop=True)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    return ranking


def _logsumexp(values: Iterable[float]) -> float:
    arr = list(values)
    if not arr:
        return 0.0
    m = max(arr)
    return float(m + math.log(sum(math.exp(v - m) for v in arr)))
