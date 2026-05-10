from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.gold_judgments import build_gold_judgments
from finconnect.evaluation.gold_judgments import convert_review_csv_to_gold_judgments


class GoldJudgmentsTests(unittest.TestCase):
    def test_build_gold_judgments_accepts_valid_review_rows(self) -> None:
        rows = [
            {
                "consulta_id": "c1",
                "article_id": "a1",
                "annotation_version": "gold-v4",
                "review_status": "approved",
                "relevancia": " 3 ",
                "justificacion": " Direct match with query intent. ",
            }
        ]

        judgments = build_gold_judgments(rows)

        self.assertEqual(
            judgments,
            [
                {
                    "consulta_id": "c1",
                    "article_id": "a1",
                    "relevancia": 3,
                    "annotation_version": "gold-v4",
                    "review_status": "approved",
                    "justificacion": "Direct match with query intent.",
                }
            ],
        )

    def test_build_gold_judgments_rejects_invalid_relevance(self) -> None:
        rows = [
            {
                "consulta_id": "c1",
                "article_id": "a1",
                "annotation_version": "gold-v4",
                "review_status": "approved",
                "relevancia": "4",
                "justificacion": "Out of range.",
            }
        ]

        with self.assertRaises(ValueError):
            build_gold_judgments(rows)

    def test_convert_review_csv_to_gold_judgments_writes_json_summary(self) -> None:
        csv_payload = (
            "consulta_id,article_id,annotation_version,review_status,relevancia,justificacion\n"
            "c1,a1,gold-v4,approved,2,Relevant enough\n"
            "c1,a2,gold-v4,approved,0,Not relevant\n"
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            review_csv = Path(tmpdir) / "review.csv"
            output_json = Path(tmpdir) / "judgments.json"
            review_csv.write_text(csv_payload, encoding="utf-8")

            summary = convert_review_csv_to_gold_judgments(review_csv, output_json)
            judgments = json.loads(output_json.read_text(encoding="utf-8"))

        self.assertEqual(summary["rows"], 2)
        self.assertEqual(summary["relevance_distribution"], {"0": 1, "2": 1})
        self.assertEqual(judgments[0]["article_id"], "a1")
        self.assertEqual(judgments[1]["relevancia"], 0)


if __name__ == "__main__":
    unittest.main()
