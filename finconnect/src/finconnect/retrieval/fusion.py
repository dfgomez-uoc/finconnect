"""Reciprocal Rank Fusion utilities for FinConnect retrievers.

Shared by the evaluation harness (``scripts/build_retrieval_report.py``) and
the local review UI so that both surfaces fuse rankings with identical
semantics. Tuning the fusion in a single place keeps the demo coherent with
the numbers reported in the memoria.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import pandas as pd


DEFAULT_RRF_K = 60

# Sort fallback for items missing in every channel; the value just needs to
# rank after any real position, so any sufficiently large integer works.
_NO_RANK_SENTINEL = 10**6

_GRAPH_ONLY_COLUMNS: tuple[str, ...] = (
    "min_depth",
    "matched_nodes",
    "matched_mentions",
    "seed_evidence",
    "evidence",
    "relation_evidence",
    "explainability_paths",
)
_SHARED_COLUMNS: tuple[str, ...] = (
    "title",
    "summary",
    "url",
    "source_type",
    "source",
    "published_at",
    "language",
)


def fuse_rrf_vector_graph(
    *,
    vector_results: pd.DataFrame,
    graph_results: pd.DataFrame,
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> dict[str, object]:
    """Fuse a vector and a graph ranking with Reciprocal Rank Fusion.

    The output schema mirrors the harness ``hybrid_rrf_dense`` system: a
    DataFrame with per-channel ranks (``vector_rank``, ``graphrag_rank``) and
    a ``retrieval_sources`` column listing every channel that contributed.
    """

    rank_columns: tuple[str, ...] = ("vector_rank", "graphrag_rank")
    fused: dict[str, dict[str, object]] = {}

    for channel, rank_field, frame in (
        ("vector_baseline", "vector_rank", vector_results),
        ("graphrag", "graphrag_rank", graph_results),
    ):
        _ingest_channel(
            fused=fused,
            channel=channel,
            rank_field=rank_field,
            frame=frame,
            rrf_k=rrf_k,
            rank_columns=rank_columns,
        )

    diagnostics: dict[str, object] = {
        "status": "ok",
        "fusion": "rrf",
        "rrf_k": rrf_k,
        "fused_candidates": len(fused),
        "shared_candidates": 0,
        "vector_candidates": int(len(vector_results)),
        "graphrag_candidates": int(len(graph_results)),
    }

    if not fused:
        return {"results": pd.DataFrame(), "diagnostics": diagnostics}

    hybrid = _rank_fused_records(fused.values(), top_k=top_k, rank_columns=rank_columns)
    diagnostics["shared_candidates"] = int(
        (
            hybrid["retrieval_sources"].str.contains("graphrag")
            & hybrid["retrieval_sources"].str.contains("vector_baseline")
        ).sum()
    )
    return {"results": hybrid, "diagnostics": diagnostics}


def fuse_rrf_channels(
    *,
    channels: Mapping[str, pd.DataFrame],
    top_k: int,
    rrf_k: int = DEFAULT_RRF_K,
) -> dict[str, object]:
    """Generalized Reciprocal Rank Fusion over an arbitrary set of channels.

    Each input DataFrame must carry at least ``rank`` and ``article_id``. The
    output adds one ``{channel}_rank`` column per input plus the shared
    ``retrieval_sources``, ``score`` and ``rank`` columns.
    """

    channel_names = list(channels.keys())
    rank_columns: tuple[str, ...] = tuple(f"{name}_rank" for name in channel_names)
    fused: dict[str, dict[str, object]] = {}

    for channel, frame in channels.items():
        if frame is None or frame.empty:
            continue
        _ingest_channel(
            fused=fused,
            channel=channel,
            rank_field=f"{channel}_rank",
            frame=frame,
            rrf_k=rrf_k,
            rank_columns=rank_columns,
        )

    diagnostics: dict[str, object] = {
        "status": "ok",
        "fusion": "rrf",
        "rrf_k": rrf_k,
        "channels": channel_names,
        "channel_candidates": {
            name: int(len(frame)) if frame is not None else 0
            for name, frame in channels.items()
        },
        "fused_candidates": len(fused),
        "shared_candidates": 0,
    }

    if not fused:
        return {"results": pd.DataFrame(), "diagnostics": diagnostics}

    hybrid = _rank_fused_records(fused.values(), top_k=top_k, rank_columns=rank_columns)
    full_coverage_threshold = max(len(channel_names) - 1, 0)
    diagnostics["shared_candidates"] = int(
        (hybrid["retrieval_sources"].str.count(";") >= full_coverage_threshold).sum()
    )
    return {"results": hybrid, "diagnostics": diagnostics}


def _ingest_channel(
    *,
    fused: dict[str, dict[str, object]],
    channel: str,
    rank_field: str,
    frame: pd.DataFrame,
    rrf_k: int,
    rank_columns: tuple[str, ...],
) -> None:
    """Accumulate one channel's ranking into the running fusion table."""

    is_graph_channel = channel == "graphrag"
    for record in frame.to_dict(orient="records"):
        article_id = str(record["article_id"])
        rank = int(record["rank"])
        entry = fused.setdefault(article_id, _new_entry(article_id, rank_columns))
        entry["score"] = float(entry["score"]) + 1.0 / (rrf_k + rank)
        entry["retrieval_sources"].add(channel)  # type: ignore[union-attr]
        entry[rank_field] = rank
        _copy_first_seen(entry, record, _SHARED_COLUMNS)
        if is_graph_channel:
            _copy_first_seen(entry, record, _GRAPH_ONLY_COLUMNS)


def _new_entry(article_id: str, rank_columns: Iterable[str]) -> dict[str, object]:
    """Build the seed dict for a fused record with empty rank slots."""

    entry: dict[str, object] = {
        "article_id": article_id,
        "score": 0.0,
        "retrieval_sources": set(),
    }
    for column in rank_columns:
        entry[column] = None
    return entry


def _copy_first_seen(
    entry: dict[str, object],
    source: Mapping[str, object],
    columns: Iterable[str],
) -> None:
    """Copy ``columns`` from ``source`` into ``entry`` without overriding."""

    for column in columns:
        if entry.get(column) is not None:
            continue
        value = source.get(column)
        if value is not None:
            entry[column] = value


def _rank_fused_records(
    records: Iterable[dict[str, object]],
    *,
    top_k: int,
    rank_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Sort fused records by RRF score and return the top-k as a DataFrame."""

    hybrid = pd.DataFrame.from_records(list(records))
    hybrid["retrieval_sources"] = hybrid["retrieval_sources"].map(
        lambda items: "; ".join(sorted(items))
    )
    hybrid["source_count"] = hybrid["retrieval_sources"].str.count(";").add(1)
    hybrid["best_rank"] = hybrid[list(rank_columns)].apply(_min_rank_or_sentinel, axis=1)
    hybrid = (
        hybrid.sort_values(
            by=["score", "source_count", "best_rank", "article_id"],
            ascending=[False, False, True, True],
        )
        .head(top_k)
        .reset_index(drop=True)
    )
    hybrid.insert(0, "rank", range(1, len(hybrid) + 1))
    return hybrid.drop(columns=["source_count", "best_rank"], errors="ignore")


def _min_rank_or_sentinel(row: pd.Series) -> int:
    values = [int(value) for value in row if pd.notna(value)]
    return min(values) if values else _NO_RANK_SENTINEL
