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

from finconnect.ui.local_review_app import (
    LocalReviewUIConfig,
    LocalReviewWSGIApp,
    build_expansion_graph_payload,
    parse_portfolio_items,
)


class LocalReviewAppTests(unittest.TestCase):
    def test_parse_portfolio_items_preserves_multi_token_labels(self) -> None:
        items = parse_portfolio_items("Q1, Samsung Electronics\nMicron Technology;AMD")
        self.assertEqual(items, ["Q1", "Samsung Electronics", "Micron Technology", "AMD"])

    def test_build_expansion_graph_payload_creates_seed_and_expansion_edges(self) -> None:
        seed_nodes = pd.DataFrame([{"node_id": "Q1", "label": "Nvidia"}])
        expanded_nodes = pd.DataFrame(
            [
                {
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

        payload = build_expansion_graph_payload(seed_nodes=seed_nodes, expanded_nodes=expanded_nodes)

        self.assertEqual(len(payload["nodes"]), 2)
        self.assertEqual(payload["edges"][0]["from"], "Q1")
        self.assertEqual(payload["edges"][0]["to"], "Q2")

    def test_build_page_context_runs_saved_query_and_returns_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_ui_fixture(Path(tmpdir))
            config = LocalReviewUIConfig(
                queries_path=paths["queries"],
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                aliases_path=paths["aliases"],
                provider_name="debug-hash",
                debug_dimension=16,
            )
            app = LocalReviewWSGIApp(config)

            context = app.build_page_context({"query_id": "chip_exposure"})

        self.assertIsNone(context["error_message"])
        self.assertIsNotNone(context["results"])
        self.assertEqual(context["results"]["summary"]["resolved_seeds"], 1)
        self.assertEqual(context["results"]["vector_rows"][0]["article_id"], "a1")
        self.assertEqual(context["results"]["graph_rows"][0]["article_id"], "a1")
        self.assertEqual(context["results"]["vector_query_text"], "Chip exposure ai chips Nvidia")

    def test_render_index_page_contains_graph_panel_heading(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_ui_fixture(Path(tmpdir))
            config = LocalReviewUIConfig(
                queries_path=paths["queries"],
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                aliases_path=paths["aliases"],
                provider_name="debug-hash",
                debug_dimension=16,
            )
            app = LocalReviewWSGIApp(config)

            html = app.render_index_page({"query_id": "chip_exposure"})

        self.assertIn("Expansión del Grafo", html)
        self.assertIn("RAG vectorial", html)
        self.assertIn("GraphRAG", html)
        self.assertIn("Reciprocal Rank Fusion", html)
        self.assertIn("Consulta efectiva", html)
        self.assertIn("Empresas semilla", html)
        self.assertIn('"nodes":', html)

    def test_build_request_state_inferrs_qids_from_free_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_ui_fixture(Path(tmpdir))
            config = LocalReviewUIConfig(
                queries_path=paths["queries"],
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                aliases_path=paths["aliases"],
                provider_name="debug-hash",
                debug_dimension=16,
            )
            app = LocalReviewWSGIApp(config)

            state = app._build_request_state(
                {
                    "query_text": "market pressure on chipmakers",
                    "portfolio": "Nvidia AMD",
                }
            )

        self.assertEqual(state["portfolio_items"], ["Q1", "Q3"])
        self.assertEqual(
            [item["label"] for item in state["portfolio_resolution"]["resolved_entities"]],
            ["Nvidia", "AMD"],
        )
        self.assertEqual(state["vector_query_text"], "market pressure on chipmakers Nvidia AMD")

    def test_build_request_state_reads_portfolio_items_from_multi_select(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_ui_fixture(Path(tmpdir))
            config = LocalReviewUIConfig(
                queries_path=paths["queries"],
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                aliases_path=paths["aliases"],
                provider_name="debug-hash",
                debug_dimension=16,
            )
            app = LocalReviewWSGIApp(config)

            state = app._build_request_state(
                {
                    "query_text": "market pressure",
                    "portfolio_item": ["Q3", "Q1"],
                }
            )

        self.assertEqual(state["portfolio_items"], ["Q3", "Q1"])
        self.assertEqual(state["portfolio_labels"], ["AMD", "Nvidia"])

    def test_saved_query_uses_labels_instead_of_raw_qids(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = _build_ui_fixture(Path(tmpdir))
            config = LocalReviewUIConfig(
                queries_path=paths["queries"],
                vectors_path=paths["vectors"],
                metadata_path=paths["metadata"],
                manifest_path=paths["manifest"],
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                article_entities_path=paths["article_entities"],
                corpus_path=paths["corpus"],
                aliases_path=paths["aliases"],
                provider_name="debug-hash",
                debug_dimension=16,
            )
            app = LocalReviewWSGIApp(config)

            context = app.build_page_context({"query_id": "chip_exposure"})

        self.assertEqual(context["state"]["portfolio"], "Q1")
        self.assertEqual(context["saved_queries"][0]["portfolio_text"], "Nvidia")
        self.assertEqual(context["saved_queries"][0]["portfolio_qids"], "Q1")


def _build_ui_fixture(tmpdir: Path) -> dict[str, Path]:
    from finconnect.embeddings.providers import DebugHashEmbeddingProvider

    provider = DebugHashEmbeddingProvider(dimension=16)
    texts = ["nvidia ai chips", "chip industry pressure", "agriculture crops"]
    vectors = provider.embed_texts(texts)

    metadata = pd.DataFrame(
        [
            {
                "row_id": 0,
                "article_id": "a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-01T00:00:00Z",
                "language": "en",
                "text_for_embedding": texts[0],
                "embedding_provider": "debug-hash",
                "embedding_dimension": 16,
            },
            {
                "row_id": 1,
                "article_id": "a2",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-02T00:00:00Z",
                "language": "en",
                "text_for_embedding": texts[1],
                "embedding_provider": "debug-hash",
                "embedding_dimension": 16,
            },
            {
                "row_id": 2,
                "article_id": "a3",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-01-03T00:00:00Z",
                "language": "en",
                "text_for_embedding": texts[2],
                "embedding_provider": "debug-hash",
                "embedding_dimension": 16,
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
            {"node_id": "Q3", "label": "AMD", "node_type": "entity", "is_seed": True},
            {
                "node_id": "Q2",
                "label": "Semiconductor industry",
                "node_type": "entity",
                "is_seed": False,
            },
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
            }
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
                "confidence": 1.0,
            },
        ]
    )
    aliases = {
        "version": "entity-aliases-test",
        "description": "Fixture aliases for the local review UI tests.",
        "aliases": {
            "Q1": ["nvidia", "nvda"],
            "Q3": ["amd", "advanced micro devices"],
        },
    }
    queries = [
        {
            "consulta_id": "chip_exposure",
            "nombre": "Chip exposure",
            "qids_empresas": ["Q1"],
            "query_terms": ["ai", "chips"],
        }
    ]

    vectors_path = tmpdir / "vectors.npy"
    metadata_path = tmpdir / "metadata.csv"
    manifest_path = tmpdir / "manifest.json"
    corpus_path = tmpdir / "corpus.csv"
    nodes_path = tmpdir / "nodes.csv"
    edges_path = tmpdir / "edges.csv"
    article_entities_path = tmpdir / "article_entities.csv"
    queries_path = tmpdir / "queries.json"
    aliases_path = tmpdir / "aliases.json"

    np.save(vectors_path, vectors)
    metadata.to_csv(metadata_path, index=False)
    manifest_path.write_text(json.dumps({"provider": "debug-hash"}), encoding="utf-8")
    corpus.to_csv(corpus_path, index=False)
    nodes.to_csv(nodes_path, index=False)
    edges.to_csv(edges_path, index=False)
    article_entities.to_csv(article_entities_path, index=False)
    queries_path.write_text(json.dumps(queries), encoding="utf-8")
    aliases_path.write_text(json.dumps(aliases), encoding="utf-8")

    return {
        "vectors": vectors_path,
        "metadata": metadata_path,
        "manifest": manifest_path,
        "corpus": corpus_path,
        "nodes": nodes_path,
        "edges": edges_path,
        "article_entities": article_entities_path,
        "queries": queries_path,
        "aliases": aliases_path,
    }


class LocalReviewAppNeo4jSmokeTests(unittest.TestCase):
    """Smoke test: the UI app constructs and resolves services in Neo4j mode.

    Runs against the live Neo4j container. Skips when Neo4j is unreachable
    so this file stays usable on machines without Docker.
    """

    @classmethod
    def setUpClass(cls) -> None:
        try:
            from finconnect.storage.neo4j_client import build_driver
        except Exception as exc:
            raise unittest.SkipTest(f"Neo4j client unavailable: {exc}")
        try:
            driver = build_driver()
            with driver.session(database="neo4j") as session:
                session.run("RETURN 1").consume()
            driver.close()
        except Exception as exc:
            raise unittest.SkipTest(f"Neo4j unreachable: {exc}")

    def test_app_resolves_neo4j_services(self) -> None:
        from finconnect.pipeline_defaults import (
            ARTICLE_ENTITIES_CSV,
            EMBEDDINGS_FASTEMBED_MANIFEST_JSON,
            EMBEDDINGS_FASTEMBED_METADATA_CSV,
            EMBEDDINGS_FASTEMBED_NPY,
            EVAL_QUERIES_JSON,
            GRAPH_EDGES_CSV,
            GRAPH_ENTITY_EMBEDDINGS_CSV,
            GRAPH_ENTITY_EMBEDDINGS_NPY,
            GRAPH_NODES_CSV,
            GRAPH_RELATION_EMBEDDINGS_CSV,
            GRAPH_RELATION_EMBEDDINGS_NPY,
            GRAPHRAG_QA_CONFIG_JSON,
            NORMALIZED_CORPUS_CSV,
        )

        config = LocalReviewUIConfig(
            queries_path=Path(EVAL_QUERIES_JSON),
            vectors_path=Path(EMBEDDINGS_FASTEMBED_NPY),
            metadata_path=Path(EMBEDDINGS_FASTEMBED_METADATA_CSV),
            manifest_path=Path(EMBEDDINGS_FASTEMBED_MANIFEST_JSON),
            nodes_path=Path(GRAPH_NODES_CSV),
            edges_path=Path(GRAPH_EDGES_CSV),
            article_entities_path=Path(ARTICLE_ENTITIES_CSV),
            corpus_path=Path(NORMALIZED_CORPUS_CSV),
            relation_vectors_path=Path(GRAPH_RELATION_EMBEDDINGS_NPY),
            relation_metadata_path=Path(GRAPH_RELATION_EMBEDDINGS_CSV),
            entity_vectors_path=Path(GRAPH_ENTITY_EMBEDDINGS_NPY),
            entity_metadata_path=Path(GRAPH_ENTITY_EMBEDDINGS_CSV),
            qa_config_path=Path(GRAPHRAG_QA_CONFIG_JSON),
            storage="neo4j",
        )
        app = LocalReviewWSGIApp(config)

        nodes_df = app.graph_nodes
        self.assertGreater(len(nodes_df), 0)

        comparison = app.comparison_service
        self.assertIsNotNone(comparison.vector_service)
        self.assertIsNotNone(comparison.graph_service)
        comparison_result = comparison.search(
            query_text="ai data center demand",
            portfolio_items=["Q128896"],
            vector_top_k=3,
            graph_top_k=3,
        )
        self.assertGreaterEqual(len(comparison_result.vector_results), 1)
        self.assertGreaterEqual(len(comparison_result.graph.results), 1)

        qa = app.graph_qa_service
        self.assertIsNotNone(qa)
        qa_response = qa.search(
            portfolio_items=["Q128896"],
            query_text="ai data center demand",
            top_k=3,
        )
        self.assertGreaterEqual(len(qa_response["results"]), 1)


if __name__ == "__main__":
    unittest.main()
