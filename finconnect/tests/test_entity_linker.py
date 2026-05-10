from __future__ import annotations

import unittest

import pandas as pd

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.linking.entity_linker import build_entity_catalog, link_articles


class EntityLinkerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Nvidia", "node_type": "entity", "is_seed": True, "node_family": "company"},
                {"node_id": "Q2", "label": "Taiwan", "node_type": "entity", "is_seed": False, "node_family": "geography"},
                {"node_id": "Q3", "label": "HBM", "node_type": "entity", "is_seed": False, "node_family": "technology"},
                {"node_id": "Q4", "label": "ASML", "node_type": "entity", "is_seed": False, "node_family": "company"},
                {"node_id": "Q5", "label": "Strait of Hormuz", "node_type": "entity", "is_seed": False, "node_family": "geography"},
            ]
        )
        self.edges = pd.DataFrame(
            [
                {"source_id": "Q1", "property_id": "foundry_supplier_of", "target_id": "Q1"},
                {"source_id": "Q4", "property_id": "technology_supplier_of", "target_id": "Q1"},
            ]
        )
        self.aliases = {
            "Q1": [{"text": "nvidia", "alias_priority": 120, "requires_context": False, "source": "manual"}],
            "Q2": [{"text": "taiwan", "alias_priority": 110, "requires_context": False, "source": "manual", "node_family": "geography"}],
            "Q3": [{"text": "hbm", "alias_priority": 120, "requires_context": True, "source": "manual", "node_family": "technology"}],
            "Q4": [{"text": "dutch lithography maker", "alias_priority": 90, "requires_context": True, "source": "manual"}],
        }

    def test_catalog_preserves_node_family_and_alias_metadata(self) -> None:
        catalog = build_entity_catalog(self.nodes, self.edges, alias_definitions=self.aliases)

        taiwan = catalog[catalog["node_id"] == "Q2"].iloc[0]
        self.assertEqual(taiwan["node_family"], "geography")
        self.assertIn("alias_priority", catalog.columns)
        self.assertIn("requires_context", catalog.columns)
        self.assertNotIn("Q5", set(catalog["node_id"]))

    def test_link_articles_links_typed_nodes_and_records_reason(self) -> None:
        catalog = build_entity_catalog(self.nodes, self.edges, alias_definitions=self.aliases)
        corpus = pd.DataFrame(
            [
                {"article_id": "a1", "text_for_embedding": "Taiwan foundry capacity keeps HBM supply tight for Nvidia."},
            ]
        )

        linked = link_articles(corpus, catalog)

        self.assertEqual(set(linked["node_id"]), {"Q1", "Q2", "Q3"})
        self.assertIn("node_family", linked.columns)
        self.assertIn("disambiguation_reason", linked.columns)

    def test_link_articles_requires_context_for_technology_aliases(self) -> None:
        catalog = build_entity_catalog(self.nodes, self.edges, alias_definitions=self.aliases)
        corpus = pd.DataFrame(
            [
                {"article_id": "a1", "text_for_embedding": "HBM impressed fans at the concert."},
                {"article_id": "a2", "text_for_embedding": "HBM memory supply is tight for AI accelerators."},
            ]
        )

        linked = link_articles(corpus, catalog)

        self.assertNotIn("a1", set(linked["article_id"]))
        self.assertIn("a2", set(linked["article_id"]))

    def test_link_articles_links_company_in_generic_financial_article(self) -> None:
        # After removing the domain-specific chip-vocab filters, generic
        # financial coverage of a known company is no longer rejected.
        catalog = build_entity_catalog(self.nodes, self.edges, alias_definitions=self.aliases)
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "text_for_embedding": "Nvidia stock surges as investors cheer quarterly revenue guidance.",
                },
                {
                    "article_id": "a2",
                    "text_for_embedding": "Nvidia expands chip packaging capacity with foundry partners in Taiwan.",
                },
            ]
        )

        linked = link_articles(corpus, catalog)

        self.assertIn("a1", set(linked["article_id"]))
        self.assertIn("a2", set(linked["article_id"]))

    def test_link_articles_links_single_token_company_alias_without_context(self) -> None:
        # The single-token-company guard depended on hardcoded chip-vocab
        # context terms; it has been removed in favour of corpus-agnostic
        # behaviour. Single-token company aliases now match unconditionally.
        catalog = build_entity_catalog(self.nodes, self.edges, alias_definitions=self.aliases)
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "text_for_embedding": "Nvidia unveils a new logo for its annual celebration.",
                },
                {
                    "article_id": "a2",
                    "text_for_embedding": "Nvidia expands chip packaging capacity with foundry partners in Taiwan.",
                },
            ]
        )

        linked = link_articles(corpus, catalog)

        self.assertIn("a1", set(linked["article_id"]))
        self.assertIn("a2", set(linked["article_id"]))
