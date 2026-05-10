"""Hybrid entity linker: dictionary + NER + LLM + graph coherence.

Public entry point: `link_articles_hybrid`. The dictionary alias matcher
from `entity_linker` is reused for Stage 1; Stages 2-4 add NER, LLM
disambiguation, and graph coherence and produce the same
`article_entities.csv` schema with extra provenance columns.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import pandas as pd

from finconnect.linking.entity_linker import (
    _catalog_entries,
    _score_match,
    link_articles,
    normalize_match_text,
)
from finconnect.linking.providers import (
    EmbeddingLinker,
    GraphCoherenceScorer,
    LLMCandidate,
    LLMDisambiguator,
    NERProvider,
    NERSpan,
)


NER_EXACT_CONFIDENCE = 0.7
NER_SUBSTRING_CONFIDENCE = 0.55
LLM_CONFIDENCE_DISCOUNT = 0.9
EMBEDDING_CONFIDENCE_FACTOR = 0.5


@dataclass(frozen=True)
class HybridLinkingConfig:
    linker_version: str = "hybrid-linker"
    snippet_window_chars: int = 300
    ambiguity_min_candidates: int = 2
    llm_always_families: tuple[str, ...] = ("company", "geography")


def link_articles_hybrid(
    corpus: pd.DataFrame,
    entity_catalog: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    ner_provider: NERProvider,
    llm_judge: LLMDisambiguator,
    coherence: GraphCoherenceScorer,
    embedding_linker: EmbeddingLinker | None = None,
    config: HybridLinkingConfig | None = None,
) -> pd.DataFrame:
    """Run the four-stage hybrid linker over a normalized corpus.

    Returns the same schema as `link_articles` with these extra columns:
      - `link_method` (exact_alias | ner_exact | ner_substring | llm)
      - `graph_coherence_score` (0..1)
      - `graph_coherence_multiplier` (>=1 reward, 1.0 neutral, 0.0 if dropped)
    """

    cfg = config or HybridLinkingConfig()

    # Stage 1 — reuse the dictionary matcher.
    stage1 = link_articles(
        corpus,
        entity_catalog,
        linker_version=cfg.linker_version,
    )
    if not stage1.empty and "link_method" not in stage1.columns:
        stage1 = stage1.copy()
        stage1["link_method"] = stage1["link_method"].where(
            stage1["link_method"].notna(), "exact_alias"
        )
    stage1 = stage1.copy()
    stage1["link_method"] = "exact_alias"

    # Prepare auxiliary lookups from the catalog for Stages 2-3.
    catalog_by_node = entity_catalog.drop_duplicates(subset=["node_id"]).set_index("node_id")
    aliases_by_norm: dict[str, list[str]] = defaultdict(list)
    for row in entity_catalog.itertuples(index=False):
        aliases_by_norm[row.alias_norm].append(row.node_id)

    # Reuse per-alias entries so we can re-apply context rules to NER
    # matches. Keyed by node_id -> first entry (all entries for a node share
    # the same node-level flags; alias_norm-specific state does not matter
    # for the family/financial context checks).
    entries_by_node: dict[str, object] = {}
    for entry in _catalog_entries(entity_catalog):
        entries_by_node.setdefault(entry.node_id, entry)

    all_records: list[dict] = stage1.to_dict("records")

    # Stages 2 & 3 run per article.
    for article in corpus.itertuples(index=False):
        article_id = article.article_id
        text_for_embedding = getattr(article, "text_for_embedding", "") or ""
        title = getattr(article, "title", "") or ""
        # Work on original-cased title + text so spaCy NER can use capitalisation,
        # but the resolution step uses normalized forms.
        source_text = f"{title}. {text_for_embedding}" if text_for_embedding else title
        if not source_text:
            continue
        text_norm = normalize_match_text(source_text)

        existing_spans: set[tuple[str, str]] = {
            (str(record["node_id"]), record.get("matched_text_norm", ""))
            for record in all_records
            if record.get("article_id") == article_id
        }
        existing_nodes_for_article: set[str] = {
            str(record["node_id"])
            for record in all_records
            if record.get("article_id") == article_id
        }

        spans = ner_provider.extract(source_text)
        for span in spans:
            span_norm = normalize_match_text(span.text)
            if not span_norm:
                continue

            # Attempt to resolve the span to one or more graph nodes.
            candidate_node_ids = _resolve_span(span_norm, aliases_by_norm)
            if not candidate_node_ids:
                continue

            # Drop spans that were already captured by Stage 1 against the
            # exact same node to avoid double-counting.
            new_candidate_ids = [
                node_id for node_id in candidate_node_ids
                if (str(node_id), span_norm) not in existing_spans
            ]
            if not new_candidate_ids:
                continue

            # Re-apply context rules to each candidate. If the scorer would
            # reject the match outright, drop it so we don't regress precision.
            validated_candidate_ids: list[str] = []
            for node_id in new_candidate_ids:
                entry = entries_by_node.get(node_id)
                if entry is None:
                    validated_candidate_ids.append(node_id)
                    continue
                score, _ = _score_match(entry, text_norm)
                if score > 0:
                    validated_candidate_ids.append(node_id)
            if not validated_candidate_ids:
                continue
            new_candidate_ids = validated_candidate_ids

            # Determine whether to consult the LLM.
            needs_llm = len(new_candidate_ids) >= cfg.ambiguity_min_candidates
            if not needs_llm:
                # Single candidate: treat as NER exact/substring match.
                node_id = new_candidate_ids[0]
                link_method, confidence = _ner_confidence(span, span_norm, catalog_by_node, node_id)
                all_records.append(_build_record(
                    article_id=article_id,
                    node_id=node_id,
                    catalog=catalog_by_node,
                    mention=span.text,
                    matched_text_norm=span_norm,
                    confidence=confidence,
                    link_method=link_method,
                    selected_reason=f"ner-{span.label.lower()}",
                    linker_version=cfg.linker_version,
                ))
                existing_spans.add((str(node_id), span_norm))
                existing_nodes_for_article.add(str(node_id))
                continue

            # Stage 3 — LLM disambiguation on ambiguous spans.
            snippet = _extract_snippet(source_text, span.start_char, span.end_char, cfg.snippet_window_chars)
            llm_candidates = [_to_llm_candidate(node_id, catalog_by_node) for node_id in new_candidate_ids]
            decision = llm_judge.disambiguate(
                article_title=title,
                snippet=snippet,
                mention=span.text,
                candidates=llm_candidates,
            )
            if decision.node_id is None:
                continue
            if decision.node_id not in new_candidate_ids:
                # Model hallucinated an id outside the provided list.
                continue
            confidence = decision.confidence * LLM_CONFIDENCE_DISCOUNT
            all_records.append(_build_record(
                article_id=article_id,
                node_id=decision.node_id,
                catalog=catalog_by_node,
                mention=span.text,
                matched_text_norm=span_norm,
                confidence=confidence,
                link_method="llm",
                selected_reason=decision.reason or "llm",
                linker_version=cfg.linker_version,
            ))
            existing_spans.add((str(decision.node_id), span_norm))
            existing_nodes_for_article.add(str(decision.node_id))

        # Stage 2.5 — embedding-based candidates for conceptual families.
        # Produces synthetic candidates without span boundaries; precision
        # is delegated to the graph coherence stage downstream.
        if embedding_linker is not None:
            for emb_candidate in embedding_linker.candidates(source_text):
                node_id = emb_candidate.node_id
                if node_id in existing_nodes_for_article:
                    continue
                confidence = EMBEDDING_CONFIDENCE_FACTOR * emb_candidate.cosine_similarity
                all_records.append(_build_embedding_record(
                    article_id=article_id,
                    node_id=node_id,
                    label=emb_candidate.label,
                    node_family=emb_candidate.node_family,
                    confidence=confidence,
                    cosine_similarity=emb_candidate.cosine_similarity,
                    linker_version=cfg.linker_version,
                ))
                existing_nodes_for_article.add(node_id)

    dataframe = pd.DataFrame.from_records(all_records)
    if dataframe.empty:
        return dataframe

    # Stage 4 — graph coherence.
    dataframe = _apply_graph_coherence(dataframe, coherence)

    return dataframe.sort_values(
        by=["article_id", "confidence", "entity_label"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


MIN_SUBSTRING_ALIAS_LEN = 5
MIN_SUBSTRING_SPAN_LEN = 4


def _resolve_span(span_norm: str, aliases_by_norm: dict[str, list[str]]) -> list[str]:
    if span_norm in aliases_by_norm:
        return list(dict.fromkeys(aliases_by_norm[span_norm]))
    if len(span_norm) < MIN_SUBSTRING_SPAN_LEN:
        return []
    # Substring fallback: require a shared contiguous anchor of MIN_SUBSTRING_ALIAS_LEN
    # characters to avoid firing on short tokens like "amd" or "gta".
    matches: list[str] = []
    for alias_norm, node_ids in aliases_by_norm.items():
        if not alias_norm or len(alias_norm) < MIN_SUBSTRING_ALIAS_LEN:
            continue
        if alias_norm in span_norm or span_norm in alias_norm:
            matches.extend(node_ids)
    return list(dict.fromkeys(matches))


def _ner_confidence(
    span: NERSpan,
    span_norm: str,
    catalog: pd.DataFrame,
    node_id: str,
) -> tuple[str, float]:
    if node_id not in catalog.index:
        return "ner_substring", NER_SUBSTRING_CONFIDENCE
    alias_norm = str(catalog.at[node_id, "alias_norm"]) if "alias_norm" in catalog.columns else ""
    if alias_norm == span_norm:
        return "ner_exact", NER_EXACT_CONFIDENCE
    return "ner_substring", NER_SUBSTRING_CONFIDENCE


def _extract_snippet(text: str, start: int, end: int, window: int) -> str:
    start_idx = max(0, start - window)
    end_idx = min(len(text), end + window)
    return text[start_idx:end_idx]


def _to_llm_candidate(node_id: str, catalog: pd.DataFrame) -> LLMCandidate:
    if node_id not in catalog.index:
        return LLMCandidate(node_id=node_id, label=node_id, family="unknown")
    label = str(catalog.at[node_id, "entity_label"]) if "entity_label" in catalog.columns else node_id
    family = str(catalog.at[node_id, "node_family"]) if "node_family" in catalog.columns else "unknown"
    description = ""
    return LLMCandidate(node_id=node_id, label=label, family=family, description=description)


def _build_record(
    *,
    article_id: str,
    node_id: str,
    catalog: pd.DataFrame,
    mention: str,
    matched_text_norm: str,
    confidence: float,
    link_method: str,
    selected_reason: str,
    linker_version: str,
) -> dict:
    entity_label = node_id
    node_family = "unknown"
    if node_id in catalog.index:
        if "entity_label" in catalog.columns:
            entity_label = str(catalog.at[node_id, "entity_label"])
        if "node_family" in catalog.columns:
            node_family = str(catalog.at[node_id, "node_family"])
    return {
        "article_id": article_id,
        "node_id": node_id,
        "qid": node_id if str(node_id).startswith("Q") else None,
        "entity_label": entity_label,
        "node_family": node_family,
        "mention": mention,
        "alias_source": "ner",
        "match_type": link_method,
        "matched_text_norm": matched_text_norm,
        "start_char_norm": 0,
        "end_char_norm": 0,
        "confidence": confidence,
        "selected_reason": selected_reason,
        "disambiguation_reason": selected_reason,
        "candidate_count": 1,
        "link_method": link_method,
        "linker_version": linker_version,
    }


def _build_embedding_record(
    *,
    article_id: str,
    node_id: str,
    label: str,
    node_family: str,
    confidence: float,
    cosine_similarity: float,
    linker_version: str,
) -> dict:
    return {
        "article_id": article_id,
        "node_id": node_id,
        "qid": node_id if str(node_id).startswith("Q") else None,
        "entity_label": label,
        "node_family": node_family,
        "mention": label,
        "alias_source": "embedding",
        "match_type": "embedding",
        "matched_text_norm": "",
        "start_char_norm": 0,
        "end_char_norm": 0,
        "confidence": confidence,
        "selected_reason": f"embedding cosine={cosine_similarity:.3f}",
        "disambiguation_reason": f"embedding cosine={cosine_similarity:.3f}",
        "candidate_count": 1,
        "link_method": "embedding",
        "linker_version": linker_version,
    }


def _apply_graph_coherence(
    dataframe: pd.DataFrame,
    coherence: GraphCoherenceScorer,
) -> pd.DataFrame:
    dataframe = dataframe.copy()
    scores_by_article: dict[str, dict[str, object]] = {}
    for article_id, group in dataframe.groupby("article_id", sort=False):
        candidate_nodes = list(group["node_id"].astype(str).unique())
        scores_by_article[article_id] = coherence.score(candidate_nodes)

    def score_row(row) -> tuple[float, float, bool]:
        by_node = scores_by_article.get(row["article_id"], {})
        report = by_node.get(str(row["node_id"]))
        if report is None:
            return 0.0, 1.0, False
        return report.coherence_score, report.multiplier, report.drop

    coherence_scores: list[float] = []
    multipliers: list[float] = []
    drops: list[bool] = []
    for record in dataframe.to_dict("records"):
        score, multiplier, drop = score_row(record)
        coherence_scores.append(score)
        multipliers.append(multiplier)
        drops.append(drop)
    dataframe["graph_coherence_score"] = coherence_scores
    dataframe["graph_coherence_multiplier"] = multipliers
    dataframe = dataframe.loc[[not drop for drop in drops]].copy()
    # Apply multipliers. Leave Stage 1 (exact_alias) untouched on multiplier > 1
    # to avoid artificially saturating confidence above 1.0.
    dataframe["confidence"] = (dataframe["confidence"] * dataframe["graph_coherence_multiplier"]).clip(upper=1.0)
    return dataframe.reset_index(drop=True)
