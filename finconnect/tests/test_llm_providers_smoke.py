"""Live smoke tests for the LLM provider abstraction.

Hits real LLM providers end-to-end. Skipped by default so the regular
``pytest`` run stays offline and token-free; enable explicitly via:

    set -a && source .env && set +a
    RUN_LLM_SMOKE=1 pytest finconnect/tests/test_llm_providers_smoke.py -v

Or use the marker form to combine with other selectors:

    RUN_LLM_SMOKE=1 pytest -m llm_smoke

Per-provider behaviour: if the relevant API key is not in the environment
(``ANTHROPIC_API_KEY`` / ``GOOGLE_API_KEY``) the matching tests skip
individually rather than failing — so partial setups still produce a
clean report.

Cost is intentionally tiny (~5-10 cents total across both providers with
the prompts below) and a temporary cache directory keeps
``data/cache/*.jsonl`` untouched.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from finconnect.linking.providers.llm_disambiguation import (
    LLMBackedDisambiguator,
    LLMCandidate,
)
from finconnect.llm.clients import build_llm_client
from finconnect.llm.news_summarizer import LLMNewsSummarizer


# Two-layer gate: the marker lets you select these via -m, the skipif keeps
# them off in the default `pytest` run even if someone forgets the marker.
pytestmark = [
    pytest.mark.llm_smoke,
    pytest.mark.skipif(
        not os.environ.get("RUN_LLM_SMOKE"),
        reason="Set RUN_LLM_SMOKE=1 to enable the live LLM smoke tests.",
    ),
]


PROVIDER_ENV: dict[str, str] = {
    "anthropic": "ANTHROPIC_API_KEY",
    "google": "GOOGLE_API_KEY",
}

ARTICLES: list[dict[str, object]] = [
    {
        "article_id": "sha256:aaa111",
        "title": "Apple supply chain hit by tariffs",
        "summary": "New US tariffs raise Apple's iPhone production cost in China.",
        "retrieval_sources": "graphrag",
    },
    {
        "article_id": "sha256:bbb222",
        "title": "TSMC expands Arizona fab",
        "summary": "TSMC announces additional capacity in Arizona for Apple chips.",
        "retrieval_sources": "graphrag",
    },
]

CANDIDATES: list[LLMCandidate] = [
    LLMCandidate(
        node_id="Q312",
        label="Apple Inc.",
        family="company",
        description="US consumer electronics company",
    ),
    LLMCandidate(
        node_id="Q5290",
        label="Delta Air Lines",
        family="company",
        description="US airline",
    ),
]


def _require_key(provider: str) -> None:
    env_var = PROVIDER_ENV[provider]
    if not os.environ.get(env_var):
        pytest.skip(f"{env_var} not set; skipping {provider} smoke test.")


@pytest.fixture(scope="module")
def smoke_cache_dir() -> Path:
    with tempfile.TemporaryDirectory(prefix="finconnect-smoke-") as tmp:
        yield Path(tmp)


@pytest.mark.parametrize("provider", list(PROVIDER_ENV))
def test_raw_structured_output_returns_schema_compliant_dict(provider: str) -> None:
    _require_key(provider)
    client = build_llm_client(provider)
    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    }
    out = client.complete_structured(
        system="Reply with the requested JSON only.",
        user="What is 2+2? Put the digit in field 'answer'.",
        schema=schema,
        max_tokens=50,
    )
    assert isinstance(out, dict)
    assert "answer" in out
    assert "4" in str(out["answer"])


@pytest.mark.parametrize("provider", list(PROVIDER_ENV))
def test_summarizer_end_to_end_and_cache_hit(
    provider: str, smoke_cache_dir: Path
) -> None:
    _require_key(provider)
    summarizer = LLMNewsSummarizer(
        client=build_llm_client(provider),
        cache_path=smoke_cache_dir / f"sum_{provider}.jsonl",
        max_tokens=400,
        max_articles=2,
    )

    fresh = summarizer.summarise(
        query_text="Apple supply chain risk",
        portfolio_labels=["Apple Inc."],
        articles=ARTICLES,
    )
    assert fresh is not None
    assert fresh.synthesis
    assert fresh.synthesis != "(model returned no valid response)"
    assert fresh.cached is False
    expected_ids = {str(a["article_id"]) for a in ARTICLES}
    assert set(fresh.per_article).issubset(expected_ids)

    again = summarizer.summarise(
        query_text="Apple supply chain risk",
        portfolio_labels=["Apple Inc."],
        articles=ARTICLES,
    )
    assert again is not None
    assert again.cached is True
    assert again.synthesis == fresh.synthesis


@pytest.mark.parametrize("provider", list(PROVIDER_ENV))
def test_disambiguator_end_to_end_returns_documented_decision(
    provider: str, smoke_cache_dir: Path
) -> None:
    _require_key(provider)
    disambiguator = LLMBackedDisambiguator(
        client=build_llm_client(provider),
        cache_path=smoke_cache_dir / f"dis_{provider}.jsonl",
        max_tokens=120,
    )
    decision = disambiguator.disambiguate(
        article_title="Apple supply chain hit by tariffs",
        snippet="Apple's iPhone production cost rose due to new China tariffs.",
        mention="Apple",
        candidates=CANDIDATES,
    )
    # Either provider can defensibly answer Q312 (Apple Inc.) or NONE; what
    # we verify is that the decision is a documented value, not a parse
    # error and not an invented node_id outside the candidate set.
    valid_node_ids = {None, "Q312", "Q5290"}
    assert decision.node_id in valid_node_ids
    assert 0.0 <= decision.confidence <= 1.0
    assert decision.reason
    assert decision.reason != "parse_error"
