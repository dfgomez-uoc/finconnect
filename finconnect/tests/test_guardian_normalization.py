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

from finconnect.corpus.guardian import normalize_guardian_file


class GuardianNormalizationTests(unittest.TestCase):
    def test_normalize_guardian_file_extracts_summary_body_and_author(self) -> None:
        payload = {
            "response": {
                "status": "ok",
                "results": [
                    {
                        "id": "technology/2026/apr/23/private-health-records-uk-biobank",
                        "type": "article",
                        "sectionId": "technology",
                        "sectionName": "Technology",
                        "webPublicationDate": "2026-04-23T13:31:08Z",
                        "webTitle": "Private health records offered for sale",
                        "webUrl": "https://www.theguardian.com/technology/2026/apr/23/private-health-records-uk-biobank?CMP=share_btn_url",
                        "fields": {
                            "trailText": "<p>Leak exposes data governance risk.</p>",
                            "bodyText": "Full article body text.",
                            "byline": "Jane Doe"
                        }
                    }
                ]
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "guardian.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            rows = normalize_guardian_file(
                path,
                ingestion_version="corpus-guardian-v1",
                retrieved_at="2026-04-23T14:00:00Z",
            )

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["source_type"], "guardian")
        self.assertEqual(row["source"], "The Guardian")
        self.assertEqual(row["language"], "en")
        self.assertEqual(row["summary"], "Leak exposes data governance risk.")
        self.assertEqual(row["body"], "Full article body text.")
        self.assertEqual(row["authors"], ["Jane Doe"])
        self.assertEqual(
            row["url_canonica"],
            "https://www.theguardian.com/technology/2026/apr/23/private-health-records-uk-biobank",
        )
        self.assertIn("Leak exposes data governance risk.", row["text_for_embedding"])

    def test_normalize_guardian_file_allows_missing_fields(self) -> None:
        payload = {
            "response": {
                "status": "ok",
                "results": [
                    {
                        "id": "business/2026/apr/23/chip-policy-risk",
                        "webPublicationDate": "2026-04-23T13:44:29Z",
                        "webTitle": "Chip policy risk rises",
                        "webUrl": "https://www.theguardian.com/business/2026/apr/23/chip-policy-risk"
                    }
                ]
            }
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "guardian.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            rows = normalize_guardian_file(path, ingestion_version="corpus-guardian-v1")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["summary"], None)
        self.assertEqual(rows[0]["authors"], None)
        self.assertEqual(rows[0]["language"], "en")

    def test_normalize_guardian_file_allows_empty_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "empty.json"
            path.write_text("{}", encoding="utf-8")
            rows = normalize_guardian_file(path, ingestion_version="corpus-guardian-v1")

        self.assertEqual(rows, [])


if __name__ == "__main__":
    unittest.main()
