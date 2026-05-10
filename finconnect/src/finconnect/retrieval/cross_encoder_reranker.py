"""Cross-encoder reranker for FinConnect retrieval pipelines.

Wraps a sentence-transformers CrossEncoder behind a small, testable API.
The scorer can be injected for unit tests so that nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import pandas as pd


DEFAULT_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_MAX_LENGTH = 512


def build_reranker_input_text(row: Mapping[str, object] | pd.Series) -> str:
    """Concatenate title and summary into a single input string.

    Accepts dicts and pandas Series indistinctly.
    """

    if isinstance(row, pd.Series):
        get = row.get
    else:
        get = row.get  # type: ignore[assignment]
    title = str(get("title") or "").strip()
    summary = str(get("summary") or "").strip()
    if title and summary:
        return f"{title}. {summary}"
    return title or summary


@dataclass
class CrossEncoderReranker:
    """Rerank a candidate DataFrame with a cross-encoder model."""

    model_name: str = DEFAULT_MODEL_NAME
    device: str = "cpu"
    batch_size: int = 32
    max_length: int = DEFAULT_MAX_LENGTH
    scorer: Callable[[list[tuple[str, str]]], list[float]] | None = None
    _model: object | None = field(default=None, init=False, repr=False)

    def _load_model(self) -> None:
        if self._model is not None or self.scorer is not None:
            return
        try:
            import torch  # type: ignore

            torch.set_num_threads(1)
        except Exception:
            pass
        from sentence_transformers import CrossEncoder  # type: ignore

        self._model = CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
        )

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        if self.scorer is not None:
            return list(self.scorer(pairs))
        self._load_model()
        assert self._model is not None
        predictions = self._model.predict(  # type: ignore[attr-defined]
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [float(value) for value in predictions]

    def rerank(
        self,
        query_text: str,
        candidates: pd.DataFrame,
        top_k: int,
        text_builder: Callable[[Mapping[str, object]], str] = build_reranker_input_text,
    ) -> pd.DataFrame:
        """Score each (query, candidate) pair and return the top_k reordered."""

        if candidates.empty or top_k <= 0:
            return candidates.head(top_k).copy() if top_k > 0 else candidates.iloc[0:0].copy()

        records = candidates.to_dict(orient="records")
        pairs: list[tuple[str, str]] = []
        for record in records:
            document_text = text_builder(record)
            pairs.append((query_text, document_text))

        scores = self._score(pairs)
        if len(scores) != len(records):
            raise ValueError(
                f"Reranker scorer returned {len(scores)} scores for {len(records)} candidates."
            )

        reranked = candidates.copy().reset_index(drop=True)
        if "rank" in reranked.columns:
            reranked["pre_rerank_rank"] = reranked["rank"].astype(int)
        reranked["rerank_score"] = scores
        reranked = reranked.sort_values(
            by=["rerank_score", "article_id"],
            ascending=[False, True],
            kind="mergesort",
        ).head(top_k).reset_index(drop=True)
        reranked["rank"] = range(1, len(reranked) + 1)
        reranked["score"] = reranked["rerank_score"].astype(float)
        return reranked
