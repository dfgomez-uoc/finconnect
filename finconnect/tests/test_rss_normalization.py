from __future__ import annotations

import tempfile
import textwrap
import unittest
from pathlib import Path

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.normalization import (
    canonicalize_url,
    compose_text_for_embedding,
    normalize_title_for_dedup,
)
from finconnect.corpus.rss import deduplicate_records, normalize_rss_file


class RssNormalizationTests(unittest.TestCase):
    def test_canonicalize_url_removes_tracking_params(self) -> None:
        url = "https://www.example.com/news/item/?utm_source=rss&mod=feed&story=42"
        self.assertEqual(
            canonicalize_url(url),
            "https://www.example.com/news/item?story=42",
        )

    def test_compose_text_for_embedding_uses_title_when_summary_missing(self) -> None:
        self.assertEqual(
            compose_text_for_embedding("Only title", None),
            "Only title",
        )

    def test_normalize_rss_file_extracts_summary_and_language(self) -> None:
        xml = textwrap.dedent(
            """\
            <rss version="2.0">
              <channel>
                <title>Tech</title>
                <link>https://www.cnbc.com/technology/</link>
                <language>en-us</language>
                <item>
                  <guid isPermaLink="false">123</guid>
                  <title>Nvidia suppliers rally on AI demand</title>
                  <description>Chipmakers rose after new AI signals.</description>
                  <link>https://www.cnbc.com/2026/02/20/nvidia-ai.html?utm_source=rss</link>
                  <pubDate>Fri, 20 Feb 2026 15:10:00 GMT</pubDate>
                </item>
              </channel>
            </rss>
            """
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "feed.xml"
            path.write_text(xml, encoding="utf-8")
            rows = normalize_rss_file(path, ingestion_version="corpus-v1", retrieved_at="2026-02-21T09:00:00Z")

        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["source"], "CNBC")
        self.assertEqual(row["language"], "en")
        self.assertEqual(row["summary"], "Chipmakers rose after new AI signals.")
        self.assertEqual(row["url_canonica"], "https://www.cnbc.com/2026/02/20/nvidia-ai.html")
        self.assertIn("\n\n", row["text_for_embedding"])

    def test_deduplicate_records_prefers_record_with_summary(self) -> None:
        records = [
            {
                "url_canonica": "https://example.com/news",
                "title": "Shared story title",
                "summary": None,
                "text_for_embedding": "Title only",
            },
            {
                "url_canonica": "https://example.com/news",
                "title": "Shared story title",
                "summary": "Better summary",
                "text_for_embedding": "Title\n\nBetter summary",
            },
        ]
        deduplicated = deduplicate_records(records)
        self.assertEqual(len(deduplicated), 1)
        self.assertEqual(deduplicated[0]["summary"], "Better summary")

    def test_deduplicate_records_collapses_syndicated_title_variants(self) -> None:
        records = [
            {
                "url_canonica": "https://example.com/news/a",
                "title": "TSMC likely to book fourth straight quarter of record profit",
                "summary": None,
                "text_for_embedding": "Short",
            },
            {
                "url_canonica": "https://example.net/news/b",
                "title": "TSMC likely to book fourth straight quarter of record profit",
                "summary": "More complete syndicated copy",
                "text_for_embedding": "Title\n\nMore complete syndicated copy",
            },
        ]

        deduplicated = deduplicate_records(records)

        self.assertEqual(len(deduplicated), 1)
        self.assertEqual(deduplicated[0]["url_canonica"], "https://example.net/news/b")

    def test_normalize_title_for_dedup_ignores_case_and_punctuation(self) -> None:
        self.assertEqual(
            normalize_title_for_dedup("Oil plunges toward $90, as the Dow surges!"),
            "oil plunges toward 90 as the dow surges",
        )


if __name__ == "__main__":
    unittest.main()
