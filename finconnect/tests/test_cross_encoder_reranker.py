"""Unit tests for CrossEncoderReranker.

The real cross-encoder model is not loaded in these tests. Scoring is injected
via the `scorer` parameter so tests are deterministic and do not hit the
network.
"""

from __future__ import annotations

import importlib.util

import pandas as pd
import pytest

from finconnect.retrieval.cross_encoder_reranker import (
    CrossEncoderReranker,
    build_reranker_input_text,
)


def _sample_candidates() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"rank": 1, "score": 0.9, "article_id": "a1", "title": "Apple earnings", "summary": "iPhone sales rose"},
            {"rank": 2, "score": 0.8, "article_id": "a2", "title": "Tesla recall", "summary": "Autopilot issue"},
            {"rank": 3, "score": 0.7, "article_id": "a3", "title": "Nvidia chips", "summary": "H100 demand"},
        ]
    )


def test_build_reranker_input_text_accepts_dict_and_series() -> None:
    record = {"title": "Apple", "summary": "Growth"}
    assert build_reranker_input_text(record) == "Apple. Growth"
    series = pd.Series(record)
    assert build_reranker_input_text(series) == "Apple. Growth"


def test_build_reranker_input_text_handles_missing_fields() -> None:
    assert build_reranker_input_text({"title": "Apple"}) == "Apple"
    assert build_reranker_input_text({"summary": "Growth"}) == "Growth"
    assert build_reranker_input_text({}) == ""


def test_rerank_reorders_by_fake_scorer() -> None:
    def fake_scorer(pairs: list[tuple[str, str]]) -> list[float]:
        scores = []
        for _, document in pairs:
            if "Nvidia" in document:
                scores.append(5.0)
            elif "Tesla" in document:
                scores.append(3.0)
            else:
                scores.append(1.0)
        return scores

    reranker = CrossEncoderReranker(scorer=fake_scorer)
    reranked = reranker.rerank("chip demand", _sample_candidates(), top_k=3)

    assert list(reranked["article_id"]) == ["a3", "a2", "a1"]
    assert list(reranked["rank"]) == [1, 2, 3]
    assert list(reranked["pre_rerank_rank"]) == [3, 2, 1]
    assert reranked["rerank_score"].tolist() == [5.0, 3.0, 1.0]
    assert reranked["score"].tolist() == [5.0, 3.0, 1.0]


def test_rerank_truncates_to_top_k() -> None:
    reranker = CrossEncoderReranker(scorer=lambda pairs: [float(len(p[1])) for p in pairs])
    reranked = reranker.rerank("q", _sample_candidates(), top_k=2)
    assert len(reranked) == 2
    assert list(reranked["rank"]) == [1, 2]


def test_rerank_empty_dataframe_returns_empty() -> None:
    reranker = CrossEncoderReranker(scorer=lambda pairs: [])
    reranked = reranker.rerank("q", pd.DataFrame(), top_k=5)
    assert reranked.empty


def test_rerank_raises_on_scorer_length_mismatch() -> None:
    reranker = CrossEncoderReranker(scorer=lambda pairs: [0.0])
    with pytest.raises(ValueError):
        reranker.rerank("q", _sample_candidates(), top_k=3)


@pytest.mark.skipif(
    importlib.util.find_spec("sentence_transformers") is None,
    reason="sentence-transformers not installed (extra `reranker`).",
)
def test_rerank_with_real_model_smoke() -> None:
    reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")
    reranked = reranker.rerank("Nvidia chip demand", _sample_candidates(), top_k=3)
    assert len(reranked) == 3
    assert "rerank_score" in reranked.columns
