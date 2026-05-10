from __future__ import annotations

import unittest

import pandas as pd

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.linker_report import LinkingGoldEntry, compute_linking_metrics


class LinkerReportTests(unittest.TestCase):
    def test_compute_linking_metrics_reports_per_family_scores(self) -> None:
        predictions = pd.DataFrame(
            [
                {"article_id": "a1", "node_id": "Q1", "node_family": "company"},
                {"article_id": "a1", "node_id": "Q2", "node_family": "geography"},
                {"article_id": "a2", "node_id": "Q3", "node_family": "technology"},
            ]
        )
        gold = [
            LinkingGoldEntry(article_id="a1", node_id="Q1", node_family="company"),
            LinkingGoldEntry(article_id="a1", node_id="Q2", node_family="geography"),
            LinkingGoldEntry(article_id="a2", node_id="Q4", node_family="technology"),
        ]

        metrics = compute_linking_metrics(predictions, gold)

        self.assertEqual(metrics["true_positives"], 2)
        self.assertIn("technology", metrics["per_family"])
        self.assertLess(metrics["per_family"]["technology"]["f1"], 1.0)
