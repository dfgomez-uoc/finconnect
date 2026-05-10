from __future__ import annotations

import unittest
from pathlib import Path

import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.retrieval.graphrag_search import (
    DEFAULT_RELATION_POLICY,
    GraphSearchArtifacts,
    expand_seed_nodes,
    resolve_seed_nodes,
    search_graph,
)
from finconnect.pipeline_defaults import GRAPH_RELATION_POLICY_JSON
from finconnect.retrieval.relation_policy import load_relation_policy


# Test fixture mirroring the legacy hardcoded BALANCED_RELATION_WEIGHTS so the
# retrieval tests below stay independent of the shipped JSON policy weights.
TEST_RELATION_WEIGHTS = {
    "P169": 0.95,
    "P452": 0.45,
    "P355": 0.80,
    "P749": 0.80,
    "P1830": 0.75,
    "P127": 0.45,
}


class GraphRagSearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Nvidia", "node_type": "entity", "is_seed": True},
                {"node_id": "Q2", "label": "Semiconductor industry", "node_type": "entity", "is_seed": False},
                {"node_id": "Q3", "label": "Taiwan", "node_type": "entity", "is_seed": False},
                {"node_id": "Q4", "label": "AMD", "node_type": "entity", "is_seed": True},
            ]
        )
        self.edges = pd.DataFrame(
            [
                {
                    "source_id": "Q1",
                    "source_label": "Nvidia",
                    "property_id": "P452",
                    "property_label": "industry",
                    "target_id": "Q2",
                    "target_label": "Semiconductor industry",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q1",
                    "source_label": "Nvidia",
                    "property_id": "P159",
                    "property_label": "headquarters location",
                    "target_id": "Q3",
                    "target_label": "Taiwan",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q4",
                    "source_label": "AMD",
                    "property_id": "P452",
                    "property_label": "industry",
                    "target_id": "Q2",
                    "target_label": "Semiconductor industry",
                    "target_type": "entity",
                },
            ]
        )
        self.article_entities = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "node_id": "Q1",
                    "entity_label": "Nvidia",
                    "mention": "Nvidia",
                    "confidence": 1.0,
                },
                {
                    "article_id": "a2",
                    "node_id": "Q2",
                    "entity_label": "Semiconductor industry",
                    "mention": "semiconductor",
                    "confidence": 0.9,
                },
                {
                    "article_id": "a3",
                    "node_id": "Q3",
                    "entity_label": "Taiwan",
                    "mention": "Taiwan",
                    "confidence": 1.0,
                },
                {
                    "article_id": "a4",
                    "node_id": "Q4",
                    "entity_label": "AMD",
                    "mention": "AMD",
                    "confidence": 1.0,
                },
            ]
        )
        self.corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "title": "Nvidia earnings",
                    "summary": "Direct Nvidia news",
                    "url": "https://example.com/a1",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-01T00:00:00Z",
                    "language": "en",
                },
                {
                    "article_id": "a2",
                    "title": "Chip industry pressure",
                    "summary": "Indirect semiconductor news",
                    "url": "https://example.com/a2",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-02T00:00:00Z",
                    "language": "en",
                },
                {
                    "article_id": "a3",
                    "title": "Taiwan policy news",
                    "summary": "Broad geography news",
                    "url": "https://example.com/a3",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-03T00:00:00Z",
                    "language": "en",
                },
                {
                    "article_id": "a4",
                    "title": "AMD AI chip news",
                    "summary": "Peer semiconductor news",
                    "url": "https://example.com/a4",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-04T00:00:00Z",
                    "language": "en",
                },
            ]
        )

    def test_resolve_seed_nodes_accepts_qid_and_label(self) -> None:
        by_qid = resolve_seed_nodes(["Q1"], self.nodes)
        by_label = resolve_seed_nodes(["nvidia"], self.nodes)

        self.assertEqual(by_qid.iloc[0]["node_id"], "Q1")
        self.assertEqual(by_label.iloc[0]["node_id"], "Q1")

    def test_expand_seed_nodes_includes_seed_and_allowed_neighbors(self) -> None:
        seed_nodes = resolve_seed_nodes(["Q1"], self.nodes)
        expanded = expand_seed_nodes(
            seed_nodes=seed_nodes,
            edges=self.edges,
            max_hops=1,
            allowed_property_ids={"P452"},
        )

        self.assertEqual(set(expanded["node_id"]), {"Q1", "Q2"})
        self.assertEqual(int(expanded[expanded["node_id"] == "Q1"].iloc[0]["depth"]), 0)
        self.assertEqual(int(expanded[expanded["node_id"] == "Q2"].iloc[0]["depth"]), 1)

    def test_search_graph_ranks_direct_and_indirect_article_matches(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        seed_nodes, expanded_nodes, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            allowed_property_ids={"P452"},
        )

        self.assertEqual(seed_nodes.iloc[0]["node_id"], "Q1")
        self.assertEqual(set(expanded_nodes["node_id"]), {"Q1", "Q2"})
        self.assertEqual(list(results["article_id"]), ["a1", "a2"])
        self.assertEqual(results.iloc[0]["title"], "Nvidia earnings")
        self.assertIn("industry", results.iloc[1]["relation_evidence"])

    def test_search_graph_can_exclude_direct_seed_matches(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, expanded_nodes, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            allowed_property_ids={"P452"},
            include_seed_nodes=False,
        )

        self.assertEqual(set(expanded_nodes["node_id"]), {"Q2"})
        self.assertEqual(list(results["article_id"]), ["a2"])
        self.assertEqual(int(results.iloc[0]["min_depth"]), 1)

    def test_search_graph_can_expand_industry_peers_through_reverse_p452(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, expanded_nodes, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=2,
            top_k=5,
            include_seed_nodes=False,
            allowed_property_ids={"P452", "P452_reverse"},
            relation_weights={"P452": 0.45, "P452_reverse": 0.2},
            bidirectional_property_ids={"P452"},
        )

        self.assertIn("Q4", set(expanded_nodes["node_id"]))
        self.assertNotIn("Q1", set(expanded_nodes["node_id"]))
        self.assertIn("a4", set(results["article_id"]))
        peer_result = results[results["article_id"] == "a4"].iloc[0]
        self.assertEqual(int(peer_result["min_depth"]), 2)
        self.assertIn("industry peer", peer_result["relation_evidence"])

    def test_reverse_p452_uses_lower_peer_weight_than_direct_industry(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, _, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=2,
            top_k=5,
            include_seed_nodes=False,
            allowed_property_ids={"P452", "P452_reverse"},
            relation_weights={"P452": 0.45, "P452_reverse": 0.2},
            bidirectional_property_ids={"P452"},
        )

        direct_industry_score = float(results[results["article_id"] == "a2"].iloc[0]["score"])
        peer_score = float(results[results["article_id"] == "a4"].iloc[0]["score"])
        self.assertGreater(direct_industry_score, peer_score)

    def test_default_policy_includes_industry_and_headquarters_relations(self) -> None:
        # The unified JSON-backed policy enables both P452 (industry) and
        # P159 (headquarters location) by default to support multi-sector
        # retrieval, so a 1-hop expansion from Q1 reaches both Q2 and Q3.
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, expanded_nodes, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            include_seed_nodes=False,
        )

        self.assertEqual(set(expanded_nodes["node_id"]), {"Q2", "Q3"})

    def test_search_graph_accepts_backend_protocol_not_just_csv_artifacts(self) -> None:
        class StubBackend:
            def __init__(self) -> None:
                self.calls: list[str] = []

            def resolve_seed_nodes(self, portfolio_items: list[str]) -> pd.DataFrame:
                self.calls.append("resolve")
                self.portfolio_items = portfolio_items
                return pd.DataFrame(
                    [
                        {
                            "node_id": "Q1",
                            "label": "Nvidia",
                            "node_type": "entity",
                            "is_seed": True,
                        }
                    ]
                )

            def expand_seed_nodes(
                self,
                seed_nodes: pd.DataFrame,
                max_hops: int = 1,
                allowed_property_ids: set[str] | None = None,
                include_seed_nodes: bool = True,
                bidirectional_property_ids: set[str] | None = None,
            ) -> pd.DataFrame:
                self.calls.append("expand")
                self.max_hops = max_hops
                self.include_seed_nodes = include_seed_nodes
                self.allowed_property_ids = allowed_property_ids
                self.bidirectional_property_ids = bidirectional_property_ids
                return pd.DataFrame(
                    [
                        {
                            "seed_node_id": "Q1",
                            "seed_label": "Nvidia",
                            "node_id": "Q2",
                            "node_label": "Semiconductor industry",
                            "depth": 1,
                            "via_property_id": "P452",
                            "via_property_label": "industry",
                            "previous_node_id": "Q1",
                            "path": "Q1->P452->Q2",
                        }
                    ]
                )

            def rank_articles(
                self,
                expanded_nodes: pd.DataFrame,
                corpus: pd.DataFrame,
                top_k: int = 10,
                relation_weights: dict[str, float] | None = None,
                thematic_terms: list[str] | None = None,
            ) -> pd.DataFrame:
                self.calls.append("rank")
                self.top_k = top_k
                self.relation_weights = relation_weights
                self.thematic_terms = thematic_terms
                return pd.DataFrame(
                    [
                        {
                            "rank": 1,
                            "score": 0.7,
                            "article_id": "a2",
                            "title": "Chip industry pressure",
                            "min_depth": 1,
                            "matched_nodes": 1,
                            "matched_mentions": 1,
                            "seed_evidence": "Nvidia",
                            "evidence": "Semiconductor industry",
                            "relation_evidence": "industry",
                        }
                    ]
                )

        backend = StubBackend()
        seed_nodes, expanded_nodes, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=backend,
            corpus=self.corpus,
            max_hops=2,
            top_k=3,
            include_seed_nodes=False,
            allowed_property_ids=set(TEST_RELATION_WEIGHTS),
            relation_weights=TEST_RELATION_WEIGHTS,
        )

        self.assertEqual(backend.calls, ["resolve", "expand", "rank"])
        self.assertEqual(backend.portfolio_items, ["Q1"])
        self.assertEqual(backend.max_hops, 2)
        self.assertFalse(backend.include_seed_nodes)
        self.assertEqual(backend.allowed_property_ids, set(TEST_RELATION_WEIGHTS))
        self.assertEqual(backend.top_k, 3)
        self.assertIsNone(backend.thematic_terms)
        self.assertEqual(seed_nodes.iloc[0]["node_id"], "Q1")
        self.assertEqual(expanded_nodes.iloc[0]["node_id"], "Q2")
        self.assertEqual(results.iloc[0]["article_id"], "a2")
        self.assertEqual(list(results["article_id"]), ["a2"])
        self.assertNotIn("a3", set(results["article_id"]))

    def test_relation_weights_affect_indirect_ranking(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, _, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            allowed_property_ids={"P452", "P159"},
            include_seed_nodes=False,
            relation_weights=TEST_RELATION_WEIGHTS,
        )

        self.assertEqual(list(results["article_id"]), ["a2", "a3"])
        self.assertGreater(float(results.iloc[0]["score"]), float(results.iloc[1]["score"]))

    def test_ranked_results_include_explainability_paths(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, _, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            allowed_property_ids={"P452"},
            include_seed_nodes=False,
        )

        paths = results.iloc[0]["explainability_paths"]
        self.assertTrue(paths)
        self.assertIn("Nvidia -> industry -> Semiconductor industry -> article", paths[0]["path"])

    def test_thematic_terms_demote_broad_graph_matches(self) -> None:
        artifacts = GraphSearchArtifacts(
            nodes=self.nodes,
            edges=self.edges,
            article_entities=self.article_entities,
        )
        _, _, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=self.corpus,
            max_hops=1,
            top_k=5,
            allowed_property_ids={"P452", "P159"},
            include_seed_nodes=False,
            thematic_terms=["industry", "pressure"],
        )

        self.assertEqual(list(results["article_id"]), ["a2", "a3"])
        self.assertEqual(results.iloc[0]["matched_thematic_terms"], ["industry", "pressure"])
        self.assertEqual(results.iloc[1]["matched_thematic_terms"], [])
        self.assertGreater(float(results.iloc[0]["score"]), float(results.iloc[1]["score"]))

    def test_thematic_terms_use_graph_hints_and_penalize_generic_financial_noise(self) -> None:
        nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "TSMC", "node_type": "entity", "is_seed": True},
                {"node_id": "Q2", "label": "ASML", "node_type": "entity", "is_seed": False},
                {"node_id": "Q3", "label": "EUV", "node_type": "entity", "is_seed": False},
                {"node_id": "Q4", "label": "Lithography", "node_type": "entity", "is_seed": False},
                {"node_id": "Q5", "label": "Dutch export licensing", "node_type": "entity", "is_seed": False},
                {"node_id": "Q6", "label": "Apple Inc.", "node_type": "entity", "is_seed": False},
            ]
        )
        edges = pd.DataFrame(
            [
                {
                    "source_id": "Q2",
                    "source_label": "ASML",
                    "property_id": "technology_supplier_of",
                    "property_label": "technology supplier of",
                    "target_id": "Q1",
                    "target_label": "TSMC",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q2",
                    "source_label": "ASML",
                    "property_id": "produces_technology",
                    "property_label": "produces technology",
                    "target_id": "Q3",
                    "target_label": "EUV",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q2",
                    "source_label": "ASML",
                    "property_id": "produces_technology",
                    "property_label": "produces technology",
                    "target_id": "Q4",
                    "target_label": "Lithography",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q2",
                    "source_label": "ASML",
                    "property_id": "subject_to_regulation",
                    "property_label": "subject to regulation",
                    "target_id": "Q5",
                    "target_label": "Dutch export licensing",
                    "target_type": "entity",
                },
                {
                    "source_id": "Q1",
                    "source_label": "TSMC",
                    "property_id": "foundry_supplier_of",
                    "property_label": "foundry supplier of",
                    "target_id": "Q6",
                    "target_label": "Apple Inc.",
                    "target_type": "entity",
                },
            ]
        )
        article_entities = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "node_id": "Q6",
                    "entity_label": "Apple Inc.",
                    "mention": "Apple",
                    "confidence": 1.0,
                },
                {
                    "article_id": "a2",
                    "node_id": "Q2",
                    "entity_label": "ASML",
                    "mention": "ASML",
                    "confidence": 1.0,
                },
            ]
        )
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "title": "TSMC stock rises after quarterly revenue beat",
                    "summary": "Investors cheer the chipmaker after earnings.",
                    "url": "https://example.com/a1",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-01T00:00:00Z",
                    "language": "en",
                },
                {
                    "article_id": "a2",
                    "title": "ASML shares fall after Congress pressure",
                    "summary": "The equipment maker faces new limits.",
                    "url": "https://example.com/a2",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-01-02T00:00:00Z",
                    "language": "en",
                },
            ]
        )
        artifacts = GraphSearchArtifacts(
            nodes=nodes,
            edges=edges,
            article_entities=article_entities,
        )

        _, _, results = search_graph(
            portfolio_items=["Q1"],
            artifacts=artifacts,
            corpus=corpus,
            max_hops=2,
            top_k=5,
            include_seed_nodes=False,
            allowed_property_ids={
                "technology_supplier_of",
                "technology_supplier_of_reverse",
                "produces_technology",
                "foundry_supplier_of",
            },
            relation_weights={
                "technology_supplier_of_reverse": 0.66,
                "produces_technology": 0.87,
                "foundry_supplier_of": 0.92,
            },
            bidirectional_property_ids={"technology_supplier_of", "foundry_supplier_of"},
            relation_policy=None,
            thematic_terms=["euv", "lithography", "export license"],
        )

        self.assertEqual(list(results["article_id"]), ["a2", "a1"])
        self.assertEqual(results.iloc[0]["matched_thematic_terms"], ["euv", "lithography", "export license"])
        self.assertEqual(results.iloc[1]["matched_thematic_terms"], [])
        self.assertGreater(float(results.iloc[0]["score"]), float(results.iloc[1]["score"]))


class DefaultRelationPolicyJsonContractTests(unittest.TestCase):
    """Lock the contract between graphrag_search.DEFAULT_RELATION_POLICY and
    the shipped graph_relation_policy.json. The JSON is the single source of
    truth; if these tests drift, the loader or the JSON has regressed."""

    def setUp(self) -> None:
        self.json_policy = load_relation_policy(REPO_ROOT / GRAPH_RELATION_POLICY_JSON)

    def test_default_policy_matches_json(self) -> None:
        # `relation_weights()` filters fallback-only relations by default;
        # using `include_fallback=True` covers every enabled relation.
        self.assertEqual(
            DEFAULT_RELATION_POLICY.relation_weights(include_fallback=True),
            self.json_policy.relation_weights(include_fallback=True),
        )
        self.assertEqual(
            set(DEFAULT_RELATION_POLICY.relations.keys()),
            set(self.json_policy.relations.keys()),
        )

    def test_multi_sector_relations_present_and_enabled(self) -> None:
        for relation_id in ("P159", "P17", "P1056", "P306"):
            self.assertIn(relation_id, DEFAULT_RELATION_POLICY.relations)
            self.assertTrue(
                DEFAULT_RELATION_POLICY.relations[relation_id].enabled,
                f"{relation_id} must be enabled in the default policy",
            )

    def test_p31_present_but_disabled(self) -> None:
        self.assertIn("P31", DEFAULT_RELATION_POLICY.relations)
        self.assertFalse(DEFAULT_RELATION_POLICY.relations["P31"].enabled)


if __name__ == "__main__":
    unittest.main()
