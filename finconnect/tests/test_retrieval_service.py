from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.retrieval.service import (
    build_portfolio_aware_query_text,
    load_local_comparison_service,
    load_local_graph_service,
    load_local_vector_service,
)


class RetrievalServiceTests(unittest.TestCase):
    def test_build_portfolio_aware_query_text_appends_missing_labels_once(self) -> None:
        query_text = build_portfolio_aware_query_text(
            "supply bottleneck in memory",
            ["Micron Technology", "Samsung Electronics"],
        )

        self.assertEqual(
            query_text,
            "supply bottleneck in memory Micron Technology Samsung Electronics",
        )

    def test_build_portfolio_aware_query_text_skips_existing_labels(self) -> None:
        query_text = build_portfolio_aware_query_text(
            "cloud capex Nvidia AMD",
            ["Nvidia", "AMD"],
        )

        self.assertEqual(query_text, "cloud capex Nvidia AMD")

    def test_build_portfolio_aware_query_text_appends_aliases_once(self) -> None:
        query_text = build_portfolio_aware_query_text(
            "taiwan foundry exposure",
            ["TSMC"],
            portfolio_aliases=["Taiwan Semiconductor", "TSM", "TSMC"],
        )

        self.assertEqual(query_text, "taiwan foundry exposure TSMC Taiwan Semiconductor TSM")

    def test_local_vector_service_returns_enriched_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_search_fixture(Path(tmpdir))
            service = load_local_vector_service(
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                corpus_path=paths["corpus"],
                provider_name="debug-hash",
                debug_dimension=16,
            )

            results = service.search(query_text="nvidia ai chips", top_k=2)

        self.assertEqual(results.iloc[0]["article_id"], "a1")
        self.assertEqual(results.iloc[0]["title"], "Nvidia article")
        self.assertIn("url_canonica", results.columns)

    def test_local_graph_service_returns_structured_graph_response(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_search_fixture(Path(tmpdir))
            service = load_local_graph_service(
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
            )

            # Constrain to P452 so the test focuses on the industry hop and
            # is not affected by other multi-sector relations now enabled in
            # the default JSON policy (e.g. P159).
            result = service.search(
                portfolio_items=["Q1"],
                max_hops=1,
                top_k=5,
                allowed_property_ids={"P452"},
                include_seed_nodes=False,
            )

        self.assertEqual(list(result.seed_nodes["node_id"]), ["Q1"])
        self.assertEqual(set(result.expanded_nodes["node_id"]), {"Q2"})
        self.assertEqual(list(result.results["article_id"]), ["a2"])
        self.assertIn("industry", result.results.iloc[0]["relation_evidence"])

    def test_local_graph_service_uses_query_text_for_thematic_reranking(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_search_fixture(Path(tmpdir))
            service = load_local_graph_service(
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
            )

            result = service.search(
                portfolio_items=["Q1"],
                query_text="industry pressure",
                max_hops=1,
                top_k=5,
                allowed_property_ids={"P452", "P159"},
                include_seed_nodes=False,
                relation_weights={"P452": 0.45, "P159": 0.45},
        )

        self.assertEqual(list(result.results["article_id"]), ["a2", "a3"])
        self.assertEqual(result.results.iloc[0]["matched_thematic_terms"], ["industry"])
        self.assertEqual(result.results.iloc[1]["matched_thematic_terms"], [])

    def test_local_comparison_service_combines_vector_and_graph_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_search_fixture(Path(tmpdir))
            service = load_local_comparison_service(
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                provider_name="debug-hash",
                debug_dimension=16,
            )

            # Constrain to P452 so the test focuses on the industry hop and
            # is not affected by other multi-sector relations now enabled in
            # the default JSON policy (e.g. P159).
            result = service.search(
                query_text="industry pressure",
                portfolio_items=["Q1"],
                vector_top_k=1,
                graph_top_k=5,
                max_hops=1,
                allowed_property_ids={"P452"},
                include_seed_nodes=False,
            )

        self.assertEqual(result.query_text, "industry pressure")
        self.assertEqual(result.vector_query_text, "industry pressure Nvidia")
        self.assertEqual(result.portfolio_items, ["Q1"])
        self.assertEqual(list(result.vector_results["article_id"]), ["a2"])
        self.assertEqual(list(result.graph.results["article_id"]), ["a2"])
        self.assertEqual(set(result.graph.expanded_nodes["node_id"]), {"Q2"})


def _build_search_fixture(tmpdir: Path) -> dict[str, Path]:
    provider_dimension = 16
    provider_texts = [
        "nvidia ai chips",
        "chip industry pressure",
        "agriculture crops",
    ]

    from finconnect.embeddings.providers import DebugHashEmbeddingProvider

    provider = DebugHashEmbeddingProvider(dimension=provider_dimension)
    vectors = provider.embed_texts(provider_texts)
    metadata = pd.DataFrame(
        [
            {
                "row_id": 0,
                "article_id": "a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-01T00:00:00Z",
                "language": "en",
                "text_for_embedding": provider_texts[0],
                "embedding_provider": "debug-hash",
                "embedding_dimension": provider_dimension,
            },
            {
                "row_id": 1,
                "article_id": "a2",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-02T00:00:00Z",
                "language": "en",
                "text_for_embedding": provider_texts[1],
                "embedding_provider": "debug-hash",
                "embedding_dimension": provider_dimension,
            },
            {
                "row_id": 2,
                "article_id": "a3",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-03T00:00:00Z",
                "language": "en",
                "text_for_embedding": provider_texts[2],
                "embedding_provider": "debug-hash",
                "embedding_dimension": provider_dimension,
            },
        ]
    )
    corpus = pd.DataFrame(
        [
            {
                "article_id": "a1",
                "title": "Nvidia article",
                "summary": "Direct Nvidia coverage",
                "url": "https://example.com/a1",
                "url_canonica": "https://example.com/a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-01T00:00:00Z",
                "language": "en",
            },
            {
                "article_id": "a2",
                "title": "Industry article",
                "summary": "Indirect industry coverage",
                "url": "https://example.com/a2",
                "url_canonica": "https://example.com/a2",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-02T00:00:00Z",
                "language": "en",
            },
            {
                "article_id": "a3",
                "title": "Agriculture article",
                "summary": "Irrelevant coverage",
                "url": "https://example.com/a3",
                "url_canonica": "https://example.com/a3",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-03T00:00:00Z",
                "language": "en",
            },
        ]
    )
    nodes = pd.DataFrame(
        [
            {"node_id": "Q1", "label": "Nvidia", "node_type": "entity", "is_seed": True},
            {
                "node_id": "Q2",
                "label": "Semiconductor industry",
                "node_type": "entity",
                "is_seed": False,
            },
            {"node_id": "Q3", "label": "California", "node_type": "entity", "is_seed": False},
        ]
    )
    edges = pd.DataFrame(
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
                "target_label": "California",
                "target_type": "entity",
            },
        ]
    )
    article_entities = pd.DataFrame(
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
                "mention": "industry",
                "confidence": 0.9,
            },
            {
                "article_id": "a3",
                "node_id": "Q3",
                "entity_label": "California",
                "mention": "California",
                "confidence": 1.0,
            },
        ]
    )

    vectors_path = tmpdir / "vectors.npy"
    metadata_path = tmpdir / "metadata.csv"
    manifest_path = tmpdir / "manifest.json"
    corpus_path = tmpdir / "corpus.csv"
    nodes_path = tmpdir / "nodes.csv"
    edges_path = tmpdir / "edges.csv"
    article_entities_path = tmpdir / "article_entities.csv"

    np.save(vectors_path, vectors)
    metadata.to_csv(metadata_path, index=False)
    manifest_path.write_text(json.dumps({"provider": "debug-hash"}), encoding="utf-8")
    corpus.to_csv(corpus_path, index=False)
    nodes.to_csv(nodes_path, index=False)
    edges.to_csv(edges_path, index=False)
    article_entities.to_csv(article_entities_path, index=False)

    return {
        "vectors": vectors_path,
        "metadata": metadata_path,
        "manifest": manifest_path,
        "corpus": corpus_path,
        "nodes": nodes_path,
        "edges": edges_path,
        "article_entities": article_entities_path,
    }


if __name__ == "__main__":
    unittest.main()
