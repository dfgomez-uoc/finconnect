from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.wikidata import (
    build_wikidata_sparql_query,
    load_wikidata_csv,
    normalize_wikidata_rows,
)


class WikidataGraphTests(unittest.TestCase):
    def test_query_contains_seed_entities_and_properties(self) -> None:
        query = build_wikidata_sparql_query(seed_qids=["Q182477"])
        self.assertIn("wd:Q182477", query)
        self.assertIn("wdt:P452", query)
        self.assertIn("seed_neighborhood", query)

    def test_query_without_seeds_raises(self) -> None:
        with self.assertRaises(ValueError):
            build_wikidata_sparql_query(seed_qids=None)
        with self.assertRaises(ValueError):
            build_wikidata_sparql_query(seed_qids=[])

    def test_industry_peer_query_contains_reproducible_expansion(self) -> None:
        query = build_wikidata_sparql_query(
            seed_qids=["Q182477"],
            property_ids=["P452", "P249"],
            expansion_mode="industry-peers",
            industry_peer_limit=50,
            industry_min_seed_count=2,
        )

        self.assertIn("?sourceSeed wdt:P452 ?sourceIndustry", query)
        self.assertIn("?empresa wdt:P452 ?sourceIndustry", query)
        self.assertIn("HAVING(COUNT(DISTINCT ?seedForIndustry) >= 2)", query)
        self.assertIn("LIMIT 50", query)
        self.assertIn("wdt:P249", query)

    def test_normalize_wikidata_rows_creates_entity_and_literal_nodes(self) -> None:
        rows = [
            {
                "empresa": "http://www.wikidata.org/entity/Q2283",
                "empresaLabel": "Microsoft",
                "prop": "http://www.wikidata.org/prop/direct/P1128",
                "propLabel": "employees",
                "valor": "228000",
                "valorLabel": "228000",
            },
            {
                "empresa": "http://www.wikidata.org/entity/Q2283",
                "empresaLabel": "Microsoft",
                "prop": "http://www.wikidata.org/prop/direct/P452",
                "propLabel": "industry",
                "valor": "http://www.wikidata.org/entity/Q11661",
                "valorLabel": "semiconductor industry",
                "expansionMode": "industry_peer",
                "sourceSeed": "http://www.wikidata.org/entity/Q182477",
                "sourceIndustry": "http://www.wikidata.org/entity/Q11661",
                "sourceIndustryLabel": "semiconductor industry",
            },
        ]

        artifacts = normalize_wikidata_rows(rows, seed_qids=["Q182477"])
        self.assertEqual(len(artifacts.edges), 2)
        self.assertIn("literal:228000", set(artifacts.nodes["node_id"]))
        self.assertIn("Q11661", set(artifacts.nodes["node_id"]))
        self.assertIn("expansion_mode", artifacts.edges.columns)
        self.assertIn("source_industry_id", artifacts.edges.columns)
        self.assertFalse(bool(artifacts.nodes[artifacts.nodes["node_id"] == "Q2283"].iloc[0]["is_seed"]))

    def test_load_wikidata_csv_reads_example_export(self) -> None:
        sample = "empresa,empresaLabel,prop,propLabel,valor,valorLabel\nhttp://www.wikidata.org/entity/Q312,Apple,http://www.wikidata.org/prop/direct/P159,headquarters location,http://www.wikidata.org/entity/Q189471,Cupertino\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "wikidata.csv"
            path.write_text(sample, encoding="utf-8")
            rows = load_wikidata_csv(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["empresaLabel"], "Apple")


if __name__ == "__main__":
    unittest.main()
