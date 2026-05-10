from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.retrieval.graphrag_qa_search import (  # noqa: E402
    GraphEmbeddingIndex,
    GraphRAGQAArtifacts,
    GraphRAGQAConfig,
    search_graph_qa,
)
from finconnect.retrieval.graphrag_search import GraphSearchArtifacts  # noqa: E402
from finconnect.retrieval.relation_policy import (  # noqa: E402
    build_relation_policy_from_weights,
)


@dataclass
class _FakeProvider:
    """Embed-by-keyword provider for deterministic tests.

    Tokens map to dimensions: ``taiwan->0, foundry->1, capacity->2, headquarters->3,
    industry->4, semiconductor->5, nvidia->6, amd->7``. Unknown tokens fall into
    a residual bucket. All vectors are L2-normalised by the caller.
    """

    name: str = "test-fake"
    dimension: int = 9

    _VOCAB = {
        "taiwan": 0,
        "foundry": 1,
        "capacity": 2,
        "headquarters": 3,
        "location": 3,
        "industry": 4,
        "semiconductor": 5,
        "nvidia": 6,
        "amd": 7,
    }

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row_idx, text in enumerate(texts):
            for token in text.lower().split():
                bucket = self._VOCAB.get(token.strip(",.;()"), self.dimension - 1)
                rows[row_idx, bucket] += 1.0
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return rows / norms


class GraphRagQaSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.provider = _FakeProvider()

        self.nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Nvidia", "node_type": "entity", "is_seed": True},
                {"node_id": "Q2", "label": "Taiwan", "node_type": "entity", "is_seed": False},
                {"node_id": "Q3", "label": "Semiconductor industry", "node_type": "entity", "is_seed": False},
            ]
        )
        self.edges = pd.DataFrame(
            [
                {
                    "source_id": "Q1",
                    "source_label": "Nvidia",
                    "property_id": "P159",
                    "property_label": "headquarters location",
                    "target_id": "Q2",
                    "target_label": "Taiwan",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q1",
                    "source_label": "Nvidia",
                    "property_id": "P452",
                    "property_label": "industry",
                    "target_id": "Q3",
                    "target_label": "Semiconductor industry",
                    "target_type": "entity",
                },
            ]
        )
        self.article_entities = pd.DataFrame(
            [
                {"article_id": "a_taiwan", "node_id": "Q2", "entity_label": "Taiwan", "mention": "taiwan", "confidence": 1.0},
                {"article_id": "a_industry", "node_id": "Q3", "entity_label": "Semi industry", "mention": "semiconductor", "confidence": 1.0},
                {"article_id": "a_nvidia", "node_id": "Q1", "entity_label": "Nvidia", "mention": "nvidia", "confidence": 1.0},
            ]
        )
        graph = GraphSearchArtifacts(nodes=self.nodes, edges=self.edges, article_entities=self.article_entities)

        relation_meta = pd.DataFrame(
            [
                {"relation_id": "P159", "text": "headquarters location"},
                {"relation_id": "P452", "text": "industry"},
                {"relation_id": "P159_reverse", "text": "headquarters location reverse"},
                {"relation_id": "P452_reverse", "text": "industry peer"},
            ]
        )
        relation_vectors = self.provider.embed_texts(relation_meta["text"].tolist())
        relation_index = GraphEmbeddingIndex(
            vectors=relation_vectors,
            metadata=relation_meta,
            key_column="relation_id",
        )

        entity_meta = self.nodes[["node_id", "label"]].rename(columns={"label": "text"})
        entity_vectors = self.provider.embed_texts(entity_meta["text"].tolist())
        entity_index = GraphEmbeddingIndex(
            vectors=entity_vectors,
            metadata=entity_meta,
            key_column="node_id",
        )

        article_meta = pd.DataFrame(
            [
                {"article_id": "a_taiwan", "text": "taiwan foundry capacity"},
                {"article_id": "a_industry", "text": "semiconductor industry overview"},
                {"article_id": "a_nvidia", "text": "nvidia announcement"},
            ]
        )
        article_vectors = self.provider.embed_texts(article_meta["text"].tolist())
        article_index = GraphEmbeddingIndex(
            vectors=article_vectors,
            metadata=article_meta[["article_id"]],
            key_column="article_id",
        )

        self.artifacts = GraphRAGQAArtifacts(
            graph=graph,
            relation_index=relation_index,
            entity_index=entity_index,
            article_index=article_index,
        )

        self.policy = build_relation_policy_from_weights(
            policy_id="test-policy",
            description="test",
            relation_weights={"P159": 0.5, "P452": 0.5},
            relation_max_hops={"P159": 2, "P452": 2},
        )
        self.corpus = pd.DataFrame(
            [
                {"article_id": "a_taiwan", "title": "Taiwan foundry"},
                {"article_id": "a_industry", "title": "Semi industry"},
                {"article_id": "a_nvidia", "title": "Nvidia announcement"},
            ]
        )

    def test_query_aware_traversal_promotes_query_aligned_path(self) -> None:
        response = search_graph_qa(
            portfolio_items=["Q1"],
            query_text="taiwan foundry capacity",
            artifacts=self.artifacts,
            provider=self.provider,
            corpus=self.corpus,
            relation_policy=self.policy,
            config=GraphRAGQAConfig(n_edge=1, k_hop=1, alpha=1.0, beta=0.0, gamma=0.0),
            top_k=3,
        )
        results = response["results"]
        self.assertFalse(results.empty)
        # n_edge=1 forces the retriever to commit to the single best edge for
        # each seed; for "taiwan foundry capacity" the headquarters→Taiwan edge
        # must outrank industry→Semiconductor industry.
        depth_one = results[results["min_depth"] == 1]
        self.assertIn("a_taiwan", set(depth_one["article_id"]))
        self.assertNotIn("a_industry", set(depth_one["article_id"]))

    def test_seed_articles_are_returned_at_depth_zero(self) -> None:
        response = search_graph_qa(
            portfolio_items=["Q1"],
            query_text="nvidia",
            artifacts=self.artifacts,
            provider=self.provider,
            corpus=self.corpus,
            relation_policy=self.policy,
            config=GraphRAGQAConfig(n_edge=2, k_hop=1, alpha=0.5, beta=0.2, gamma=0.3),
            top_k=3,
        )
        results = response["results"]
        self.assertFalse(results.empty)
        depth_zero = results[results["min_depth"] == 0]
        self.assertIn("a_nvidia", set(depth_zero["article_id"]))

    def test_paths_are_exposed_for_downstream_rendering(self) -> None:
        response = search_graph_qa(
            portfolio_items=["Q1"],
            query_text="taiwan foundry capacity",
            artifacts=self.artifacts,
            provider=self.provider,
            corpus=self.corpus,
            relation_policy=self.policy,
            config=GraphRAGQAConfig(n_edge=2, k_hop=1, alpha=1.0, beta=0.0, gamma=0.0),
            top_k=3,
        )
        results = response["results"]
        taiwan_row = results[results["article_id"] == "a_taiwan"].iloc[0]
        self.assertTrue(len(taiwan_row["graphrag_qa_paths"]) >= 1)
        first_path = taiwan_row["graphrag_qa_paths"][0]
        self.assertIn("Nvidia", first_path["path"])
        self.assertIn("Taiwan", first_path["path"])


if __name__ == "__main__":
    unittest.main()
