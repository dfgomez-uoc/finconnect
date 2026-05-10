from __future__ import annotations

import unittest

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.filtering import filter_normalized_records


class CorpusFilteringTests(unittest.TestCase):
    def test_filter_normalized_records_keeps_rows_matching_any_term(self) -> None:
        records = [
            {"article_id": "a1", "title": "TSMC capacity update", "language": "en"},
            {"article_id": "a2", "title": "Retail earnings beat", "language": "en"},
        ]

        filtered, summary = filter_normalized_records(
            records,
            {"require_any_terms": ["tsmc", "packaging"]},
        )

        self.assertEqual([row["article_id"] for row in filtered], ["a1"])
        self.assertEqual(summary["records_kept"], 1)
        self.assertEqual(summary["removed_by_terms"], 1)

    def test_filter_normalized_records_applies_exact_source_domain_and_language_filters(self) -> None:
        records = [
            {
                "article_id": "a1",
                "title": "ASML update",
                "source": "Finance.Yahoo.com",
                "domain": "finance.yahoo.com",
                "language": "en",
            },
            {
                "article_id": "a2",
                "title": "ASML update",
                "source": "Example",
                "domain": "example.com",
                "language": "en",
            },
            {
                "article_id": "a3",
                "title": "ASML update",
                "source": "Finance.Yahoo.com",
                "domain": "finance.yahoo.com",
                "language": "ko",
            },
        ]

        filtered, summary = filter_normalized_records(
            records,
            {
                "allow_sources": ["finance.yahoo.com"],
                "allow_domains": ["finance.yahoo.com"],
                "allow_languages": ["en"],
                "require_any_terms": ["asml"],
            },
        )

        self.assertEqual([row["article_id"] for row in filtered], ["a1"])
        self.assertEqual(summary["removed_by_source"], 1)
        self.assertEqual(summary["removed_by_language"], 1)


if __name__ == "__main__":
    unittest.main()
