"""Graph coherence scoring for the hybrid linker (Stage 4).

Given all candidate links for a single article, reward candidates whose
node_ids are connected in the FinConnect graph (directly or within 2 hops
via company/supplier/technology edges) and penalise isolated candidates
when the rest of the article already hangs together coherently.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


COMPANY_LIKE_FAMILIES = {"company"}


@dataclass(frozen=True)
class CoherenceScore:
    node_id: str
    neighbours_in_article: int
    coherence_score: float
    multiplier: float
    drop: bool


class GraphCoherenceScorer:
    """Pre-builds an adjacency map from the graph edges, then scores per-article sets."""

    def __init__(
        self,
        edges: pd.DataFrame,
        *,
        max_hops: int = 2,
        reward_threshold: float = 0.5,
        reward_multiplier: float = 1.1,
        drop_threshold: int = 5,
    ) -> None:
        self._max_hops = max_hops
        self._reward_threshold = reward_threshold
        self._reward_multiplier = reward_multiplier
        self._drop_threshold = drop_threshold
        self._adjacency = self._build_adjacency(edges)
        self._hop_cache: dict[str, set[str]] = {}

    @staticmethod
    def _build_adjacency(edges: pd.DataFrame) -> dict[str, set[str]]:
        adjacency: dict[str, set[str]] = {}
        if edges.empty:
            return adjacency
        src_col = "source_id" if "source_id" in edges.columns else "source_node_id"
        dst_col = "target_id" if "target_id" in edges.columns else "target_node_id"
        for row in edges[[src_col, dst_col]].itertuples(index=False):
            src, dst = str(row[0]), str(row[1])
            if not src or not dst or src == "nan" or dst == "nan":
                continue
            adjacency.setdefault(src, set()).add(dst)
            adjacency.setdefault(dst, set()).add(src)
        return adjacency

    def _neighbourhood(self, node_id: str) -> set[str]:
        if node_id in self._hop_cache:
            return self._hop_cache[node_id]
        visited = {node_id}
        frontier = {node_id}
        for _ in range(self._max_hops):
            next_frontier: set[str] = set()
            for node in frontier:
                next_frontier.update(self._adjacency.get(node, set()) - visited)
            if not next_frontier:
                break
            visited.update(next_frontier)
            frontier = next_frontier
        visited.discard(node_id)
        self._hop_cache[node_id] = visited
        return visited

    def score(self, candidate_node_ids: list[str]) -> dict[str, CoherenceScore]:
        """Return a coherence report for each candidate in an article."""

        unique_candidates = list(dict.fromkeys(candidate_node_ids))
        result: dict[str, CoherenceScore] = {}
        if len(unique_candidates) <= 1:
            # Nothing to be coherent with; leave everything neutral.
            for node_id in unique_candidates:
                result[node_id] = CoherenceScore(
                    node_id=node_id,
                    neighbours_in_article=0,
                    coherence_score=0.0,
                    multiplier=1.0,
                    drop=False,
                )
            return result

        coherent_counts: dict[str, int] = {}
        for node_id in unique_candidates:
            neighbourhood = self._neighbourhood(node_id)
            count = sum(1 for other in unique_candidates if other != node_id and other in neighbourhood)
            coherent_counts[node_id] = count

        total_other = len(unique_candidates) - 1
        coherent_peers = sum(1 for count in coherent_counts.values() if count > 0)

        for node_id, count in coherent_counts.items():
            coherence_score = count / total_other if total_other else 0.0
            multiplier = self._reward_multiplier if coherence_score >= self._reward_threshold else 1.0
            drop = (
                count == 0
                and coherent_peers >= self._drop_threshold
            )
            result[node_id] = CoherenceScore(
                node_id=node_id,
                neighbours_in_article=count,
                coherence_score=coherence_score,
                multiplier=multiplier,
                drop=drop,
            )
        return result
