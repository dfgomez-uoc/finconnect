from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.corpus_first import (
    WikidataSearchResult,
    build_seed_config,
    discover_corpus_entities,
    resolve_candidates_to_wikidata,
    summarize_graph_expansion,
    write_corpus_first_outputs,
)


class CorpusFirstGraphTests(unittest.TestCase):
    def test_discover_corpus_entities_combines_links_and_surface_mentions(self) -> None:
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "source": "BBC",
                    "title": "Nvidia and TSMC expand CoWoS capacity in Taiwan",
                    "summary": "Nvidia relies on TSMC packaging capacity.",
                    "body": "",
                    "text_for_embedding": "Nvidia and TSMC expand CoWoS capacity in Taiwan.",
                },
                {
                    "article_id": "a2",
                    "source": "CNBC",
                    "title": "Apple weighs AI chip plans with TSMC",
                    "summary": "Apple and TSMC discuss supply.",
                    "body": "",
                    "text_for_embedding": "Apple and TSMC discuss supply.",
                },
            ]
        )
        article_entities = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "qid": "Q182477",
                    "node_id": "Q182477",
                    "entity_label": "Nvidia",
                    "node_family": "company",
                    "mention": "Nvidia",
                }
            ]
        )

        candidates = discover_corpus_entities(corpus, article_entities=article_entities)

        self.assertIn("Nvidia", set(candidates["entity_canonical_candidate"]))
        self.assertIn("TSMC", set(candidates["entity_canonical_candidate"]))
        nvidia = candidates[candidates["entity_canonical_candidate"] == "Nvidia"].iloc[0]
        self.assertEqual(nvidia["known_qid"], "Q182477")
        self.assertIn("article_entities", nvidia["discovery_methods"])

    def test_resolve_candidates_uses_local_hints_before_wikidata_search(self) -> None:
        candidates = pd.DataFrame(
            [
                {
                    "entity_surface": "Nvidia",
                    "entity_canonical_candidate": "Nvidia",
                    "entity_type": "company",
                    "document_frequency": 2,
                    "title_frequency": 1,
                    "source_diversity": 1,
                    "rank_score": 5.0,
                    "known_qid": "Q182477",
                    "discovery_methods": "article_entities",
                },
                {
                    "entity_surface": "OpenAI",
                    "entity_canonical_candidate": "OpenAI",
                    "entity_type": "company",
                    "document_frequency": 1,
                    "title_frequency": 1,
                    "source_diversity": 1,
                    "rank_score": 3.0,
                    "known_qid": "",
                    "discovery_methods": "heuristic_title",
                },
            ]
        )
        nodes = pd.DataFrame(
            [
                {"node_id": "Q182477", "label": "Nvidia"},
            ]
        )

        def fake_search(query: str, limit: int) -> list[WikidataSearchResult]:
            self.assertEqual(query, "OpenAI")
            self.assertEqual(limit, 5)
            return [
                WikidataSearchResult(
                    qid="Q21708200",
                    label="OpenAI",
                    description="American artificial intelligence company",
                )
            ]

        resolutions = resolve_candidates_to_wikidata(
            candidates,
            nodes=nodes,
            search_fn=fake_search,
            use_wikidata_search=True,
        )

        by_label = resolutions.set_index("canonical_candidate")
        self.assertEqual(by_label.at["Nvidia", "qid"], "Q182477")
        self.assertEqual(by_label.at["Nvidia", "resolution_source"], "local_hint")
        self.assertEqual(by_label.at["OpenAI", "qid"], "Q21708200")
        self.assertEqual(by_label.at["OpenAI", "resolution_status"], "exact")

    def test_build_seed_config_keeps_exact_qids_by_default(self) -> None:
        resolutions = pd.DataFrame(
            [
                {"qid": "Q1", "resolution_status": "exact"},
                {"qid": "Q2", "resolution_status": "probable"},
                {"qid": "Q3", "resolution_status": "ambiguous"},
                {"qid": "", "resolution_status": "unresolved"},
            ]
        )

        config = build_seed_config(resolutions, property_ids=["P31", "P452"])

        self.assertEqual(config["seed_qids"], ["Q1"])
        self.assertEqual(config["property_ids"], ["P31", "P452"])

    def test_build_seed_config_can_include_probable_qids_explicitly(self) -> None:
        resolutions = pd.DataFrame(
            [
                {"qid": "Q1", "resolution_status": "exact"},
                {"qid": "Q2", "resolution_status": "probable"},
            ]
        )

        config = build_seed_config(
            resolutions,
            property_ids=["P31"],
            statuses={"exact", "probable"},
        )

        self.assertEqual(config["seed_qids"], ["Q1", "Q2"])

    def test_summarize_graph_expansion_reports_connectivity_and_seed_coverage(self) -> None:
        nodes = pd.DataFrame(
            [
                {"node_id": "Q1"},
                {"node_id": "Q2"},
                {"node_id": "Q3"},
            ]
        )
        edges = pd.DataFrame(
            [
                {"source_id": "Q1", "property_id": "P452", "target_id": "Q2"},
            ]
        )

        report = summarize_graph_expansion(nodes, edges, seed_qids=["Q1", "Q4"])

        self.assertEqual(report["nodes"], 3)
        self.assertEqual(report["edges"], 1)
        self.assertEqual(report["connected_components"], 2)
        self.assertEqual(report["largest_component_size"], 2)
        self.assertEqual(report["seeds_present"], ["Q1"])
        self.assertEqual(report["seeds_missing"], ["Q4"])

    def test_write_corpus_first_outputs_creates_review_artifacts(self) -> None:
        candidates = pd.DataFrame(
            [
                {
                    "entity_surface": "Nvidia",
                    "entity_canonical_candidate": "Nvidia",
                    "entity_type": "company",
                    "document_frequency": 1,
                    "title_frequency": 1,
                    "source_diversity": 1,
                    "rank_score": 4.0,
                    "known_qid": "Q182477",
                    "discovery_methods": "article_entities",
                    "surface_variant_count": 1,
                    "top_surface_count": 1,
                }
            ]
        )
        resolutions = pd.DataFrame(
            [
                {
                    "entity_surface": "Nvidia",
                    "canonical_candidate": "Nvidia",
                    "entity_type": "company",
                    "document_frequency": 1,
                    "rank_score": 4.0,
                    "qid": "Q182477",
                    "resolution_status": "exact",
                    "wikidata_label": "Nvidia",
                    "wikidata_description": "",
                    "resolution_score": 100.0,
                    "resolution_source": "local_hint",
                    "candidate_count": 1,
                }
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_corpus_first_outputs(
                output_dir=Path(tmpdir),
                candidates=candidates,
                resolutions=resolutions,
                expansion_report={"nodes": 1, "edges": 0},
                seed_config={"seed_qids": ["Q182477"], "property_ids": ["P31"]},
            )

            self.assertTrue(Path(outputs["candidates"]).exists())
            self.assertTrue(Path(outputs["resolutions"]).exists())
            self.assertTrue(Path(outputs["markdown"]).exists())


if __name__ == "__main__":
    unittest.main()
