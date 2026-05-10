"""Unit tests for the BM25 lexical retrieval module."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

pytest.importorskip("rank_bm25")

from finconnect.retrieval.lexical_search import (  # noqa: E402
    build_bm25_index,
    load_bm25_index,
    save_bm25_index,
    search_bm25,
    tokenize,
)


CORPUS = pd.DataFrame(
    [
        {"article_id": "a1", "text_for_embedding": "TSMC expands CoWoS packaging capacity in Taiwan"},
        {"article_id": "a2", "text_for_embedding": "NVIDIA reports strong demand for H100 GPUs"},
        {"article_id": "a3", "text_for_embedding": "ASML ships more EUV lithography systems to Samsung"},
        {"article_id": "a4", "text_for_embedding": "SK Hynix ramps HBM3 memory production"},
        {"article_id": "a5", "text_for_embedding": "Generic article about semiconductor industry trends"},
    ]
)


def test_tokenize_lowercase_alphanumeric() -> None:
    assert tokenize("CoWoS, HBM3 -- EUV!") == ["cowos", "hbm3", "euv"]
    assert tokenize(None) == []  # type: ignore[arg-type]
    assert tokenize("") == []


def test_search_bm25_ranks_specific_term_first() -> None:
    index = build_bm25_index(CORPUS)
    results = search_bm25("CoWoS packaging", index, top_k=3)

    assert list(results.columns) == ["rank", "article_id", "score"]
    assert results.iloc[0]["article_id"] == "a1"
    assert results.iloc[0]["rank"] == 1
    assert len(results) == 3


def test_search_bm25_is_deterministic() -> None:
    index = build_bm25_index(CORPUS)
    first = search_bm25("EUV lithography", index, top_k=5)
    second = search_bm25("EUV lithography", index, top_k=5)
    assert first.equals(second)


def test_search_bm25_handles_empty_query() -> None:
    index = build_bm25_index(CORPUS)
    results = search_bm25("", index, top_k=3)
    assert len(results) == 3
    assert (results["score"] == 0.0).all()


def test_search_bm25_top_k_zero_returns_empty() -> None:
    index = build_bm25_index(CORPUS)
    results = search_bm25("nvidia", index, top_k=0)
    assert results.empty
    assert list(results.columns) == ["rank", "article_id", "score"]


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    index = build_bm25_index(CORPUS)
    index_path = tmp_path / "bm25.pkl"
    manifest_path = tmp_path / "bm25_manifest.json"
    manifest = save_bm25_index(index, index_path, manifest_path)

    assert index_path.exists()
    assert manifest_path.exists()
    assert manifest["document_count"] == len(CORPUS)
    assert manifest["tokenizer"] == "graphrag_search.TOKEN_PATTERN"

    loaded = load_bm25_index(index_path)
    original = search_bm25("HBM3 memory", index, top_k=3)
    restored = search_bm25("HBM3 memory", loaded, top_k=3)
    assert original.equals(restored)


def test_build_bm25_index_rejects_missing_columns() -> None:
    bad = pd.DataFrame([{"article_id": "a1"}])
    with pytest.raises(ValueError):
        build_bm25_index(bad)
