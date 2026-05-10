from __future__ import annotations

import json
import unittest
from urllib.parse import parse_qs, urlparse

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.corpus.fetching import (
    build_guardian_search_url,
    count_guardian_results,
    count_rss_items,
    slugify,
)


class CorpusFetchingTests(unittest.TestCase):
    def test_slugify_makes_stable_file_name(self) -> None:
        self.assertEqual(slugify("Nasdaq AI / Chips"), "nasdaq_ai_chips")

    def test_count_rss_items_parses_rss_payload(self) -> None:
        xml = b"""<?xml version="1.0"?>
        <rss version="2.0">
          <channel>
            <item><title>A</title></item>
            <item><title>B</title></item>
          </channel>
        </rss>
        """
        self.assertEqual(count_rss_items(xml), 2)

    def test_count_guardian_results_parses_response_results(self) -> None:
        payload = {"response": {"results": [{"id": "a"}, {"id": "b"}, {"id": "c"}]}}
        self.assertEqual(count_guardian_results(json.dumps(payload).encode("utf-8")), 3)

    def test_build_guardian_search_url_preserves_query_parameters(self) -> None:
        url = build_guardian_search_url(
            {
                "query": "Nvidia OR TSMC",
                "section": "business|technology",
                "order-by": "newest",
                "page-size": 50,
                "show-fields": "trailText,bodyText,byline",
                "type": "article",
            },
            api_key="test-key",
        )
        parsed = urlparse(url)
        params = parse_qs(parsed.query)

        self.assertEqual(parsed.scheme, "https")
        self.assertEqual(params["api-key"], ["test-key"])
        self.assertEqual(params["q"], ["Nvidia OR TSMC"])
        self.assertEqual(params["section"], ["business|technology"])
        self.assertEqual(params["order-by"], ["newest"])
        self.assertEqual(params["page-size"], ["50"])
        self.assertEqual(params["show-fields"], ["trailText,bodyText,byline"])
        self.assertEqual(params["type"], ["article"])


if __name__ == "__main__":
    unittest.main()
