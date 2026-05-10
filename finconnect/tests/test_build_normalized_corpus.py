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

from finconnect.scripts.pipeline.corpus.build_normalized_corpus import filter_records_by_published_at


class BuildNormalizedCorpusTests(unittest.TestCase):
    def test_csv_round_trip_preserves_rows(self) -> None:
        rows = [
            {
                "article_id": "a1",
                "source_type": "rss",
                "source": "CNBC",
                "title": "Title",
                "summary": None,
                "url": "https://example.com/a1",
                "url_canonica": "https://example.com/a1",
                "domain": "example.com",
                "published_at": "2026-02-20T00:00:00Z",
                "retrieved_at": "2026-02-21T00:00:00Z",
                "language": "en",
                "raw_source_id": None,
                "body": None,
                "authors": None,
                "ingestion_version": "corpus-v1",
                "text_for_embedding": "Title",
                "raw_payload_path": "path.xml",
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "rows.csv"
            pd.DataFrame.from_records(rows).to_csv(path, index=False)
            loaded = pd.read_csv(path).where(pd.notnull(pd.read_csv(path)), None).to_dict(
                orient="records"
            )

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded[0]["article_id"], "a1")

    def test_filter_records_by_published_at_uses_inclusive_bounds(self) -> None:
        records = [
            {"article_id": "old", "published_at": "2026-03-31T23:59:59Z"},
            {"article_id": "start", "published_at": "2026-04-01T00:00:00Z"},
            {"article_id": "inside", "published_at": "2026-04-13T12:00:00Z"},
            {"article_id": "future", "published_at": "2026-04-14T00:00:00Z"},
            {"article_id": "missing", "published_at": None},
        ]

        filtered = filter_records_by_published_at(
            records,
            min_published_at="2026-04-01T00:00:00Z",
            max_published_at="2026-04-13T23:59:59Z",
        )

        self.assertEqual([record["article_id"] for record in filtered], ["start", "inside"])


if __name__ == "__main__":
    unittest.main()
