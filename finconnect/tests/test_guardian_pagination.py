from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
SCRIPTS_ROOT = REPO_ROOT / "finconnect" / "scripts"
for path in (SRC_ROOT, SCRIPTS_ROOT, REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from finconnect.scripts.pipeline.corpus.fetch_guardian_search import fetch_guardian_query_paginated  # noqa: E402


def _mock_guardian_page(total, pages, current_page, results_n):
    return json.dumps(
        {
            "response": {
                "status": "ok",
                "total": total,
                "pages": pages,
                "currentPage": current_page,
                "pageSize": 50,
                "results": [
                    {"id": f"art-{current_page}-{i}", "webTitle": f"T{i}"}
                    for i in range(results_n)
                ],
            }
        }
    ).encode("utf-8")


def _mock_response(content):
    return MagicMock(content=content, url="u", status=200, content_type="application/json")


def test_paginates_until_pages_exhausted():
    responses = [
        _mock_response(_mock_guardian_page(75, 2, 1, 50)),
        _mock_response(_mock_guardian_page(75, 2, 2, 25)),
    ]
    with patch(
        "finconnect.scripts.pipeline.corpus.fetch_guardian_search.fetch_url",
        side_effect=responses,
    ):
        content, meta = fetch_guardian_query_paginated(
            query_config={"q": "test", "page-size": 50},
            api_key="x",
            timeout_seconds=5.0,
            max_pages=10,
            sleep_between_pages=0,
        )
    payload = json.loads(content.decode("utf-8"))
    assert len(payload["response"]["results"]) == 75
    assert meta["pages_fetched"] == 2


def test_respects_max_pages():
    response = _mock_response(_mock_guardian_page(500, 10, 1, 50))
    with patch(
        "finconnect.scripts.pipeline.corpus.fetch_guardian_search.fetch_url",
        return_value=response,
    ):
        content, meta = fetch_guardian_query_paginated(
            query_config={"q": "test", "page-size": 50},
            api_key="x",
            timeout_seconds=5.0,
            max_pages=1,
            sleep_between_pages=0,
        )
    payload = json.loads(content.decode("utf-8"))
    assert len(payload["response"]["results"]) == 50
