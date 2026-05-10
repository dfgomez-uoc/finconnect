"""BM25 lexical retrieval for FinConnect.

Provides a precomputed Okapi BM25 index over the normalized corpus, sharing the
tokenization rules used by the rest of the retrieval stack (see
``graphrag_search.TOKEN_PATTERN``). The index is serialized to disk as a pickle
file alongside a JSON manifest that records the corpus SHA-256 and the
tokenization options.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import pickle

import pandas as pd

from finconnect.retrieval.graphrag_search import TOKEN_PATTERN


DEFAULT_TEXT_COLUMN = "text_for_embedding"
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """Tokenize using the shared TOKEN_PATTERN (lowercase alphanumerics)."""

    if not text:
        return []
    return TOKEN_PATTERN.findall(str(text).lower())


@dataclass
class BM25Index:
    """In-memory BM25 index bound to a list of article ids."""

    article_ids: list[str]
    tokens: list[list[str]]
    bm25: object
    text_column: str = DEFAULT_TEXT_COLUMN
    k1: float = DEFAULT_BM25_K1
    b: float = DEFAULT_BM25_B

    def score(self, query_text: str) -> list[float]:
        query_tokens = tokenize(query_text)
        if not query_tokens:
            return [0.0] * len(self.article_ids)
        scores = self.bm25.get_scores(query_tokens)
        return [float(value) for value in scores]


def build_bm25_index(
    corpus_df: pd.DataFrame,
    *,
    text_column: str = DEFAULT_TEXT_COLUMN,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> BM25Index:
    """Construct a BM25Index from a normalized corpus DataFrame."""

    from rank_bm25 import BM25Okapi  # type: ignore

    if "article_id" not in corpus_df.columns:
        raise ValueError("corpus_df must contain an 'article_id' column")
    if text_column not in corpus_df.columns:
        raise ValueError(f"corpus_df must contain a '{text_column}' column")

    article_ids = [str(value) for value in corpus_df["article_id"].tolist()]
    tokens = [tokenize(str(value or "")) for value in corpus_df[text_column].tolist()]
    safe_tokens = [token_list if token_list else [""] for token_list in tokens]
    bm25 = BM25Okapi(safe_tokens, k1=k1, b=b)
    return BM25Index(
        article_ids=article_ids,
        tokens=tokens,
        bm25=bm25,
        text_column=text_column,
        k1=k1,
        b=b,
    )


def search_bm25(
    query_text: str,
    index: BM25Index,
    top_k: int,
) -> pd.DataFrame:
    """Score every document and return the top_k as a ranked DataFrame."""

    if top_k <= 0 or not index.article_ids:
        return pd.DataFrame(columns=["rank", "article_id", "score"])

    scores = index.score(query_text)
    ranked = sorted(
        zip(index.article_ids, scores, strict=False),
        key=lambda item: (-item[1], item[0]),
    )[:top_k]

    records = [
        {"rank": position, "article_id": article_id, "score": float(score)}
        for position, (article_id, score) in enumerate(ranked, start=1)
    ]
    return pd.DataFrame.from_records(records, columns=["rank", "article_id", "score"])


def save_bm25_index(
    index: BM25Index,
    index_path: Path,
    manifest_path: Path,
    *,
    corpus_path: Path | None = None,
) -> dict[str, object]:
    """Persist the BM25 index as pickle plus a JSON manifest."""

    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("wb") as handle:
        pickle.dump(index, handle, protocol=pickle.HIGHEST_PROTOCOL)

    manifest: dict[str, object] = {
        "index_path": str(index_path),
        "document_count": len(index.article_ids),
        "text_column": index.text_column,
        "k1": index.k1,
        "b": index.b,
        "tokenizer": "graphrag_search.TOKEN_PATTERN",
        "index_sha256": _hash_file(index_path),
    }
    if corpus_path is not None and Path(corpus_path).exists():
        manifest["corpus_path"] = str(corpus_path)
        manifest["corpus_sha256"] = _hash_file(Path(corpus_path))

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_bm25_index(index_path: Path) -> BM25Index:
    with Path(index_path).open("rb") as handle:
        return pickle.load(handle)


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
