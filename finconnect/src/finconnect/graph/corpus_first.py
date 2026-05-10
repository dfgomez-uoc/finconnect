"""Corpus-first graph exploration helpers.

This module implements the short experiment described in
`docs/implementation/propuesta_grafo_corpus_first_2026-04-25.md`:

1. discover candidate entities from the normalized corpus,
2. resolve the top candidates to Wikidata when possible,
3. summarize the structural graph that would be produced from those seeds.

The functions are intentionally artifact-oriented and deterministic by
default. Live Wikidata lookup is available, but callers must opt in.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Callable, Iterable
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
CAPITALIZED_ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&.\-]+|[A-Z]{2,})(?:\s+(?:of|and|the|for|in|on|to|de|&|[A-Z][A-Za-z0-9&.\-]+|[A-Z]{2,})){0,5}"
)

GENERIC_SURFACES = {
    "about",
    "after",
    "against",
    "all",
    "also",
    "as",
    "american",
    "analyst",
    "analysts",
    "before",
    "british",
    "business",
    "buy",
    "but",
    "ceo",
    "cfo",
    "chinese",
    "company",
    "continue",
    "could",
    "day",
    "earnings",
    "etf",
    "european",
    "fund",
    "government",
    "hold",
    "how",
    "inside",
    "is",
    "its",
    "last",
    "market",
    "markets",
    "million",
    "month",
    "more",
    "nasdaq",
    "news",
    "nyse",
    "off",
    "oil",
    "price",
    "quarter",
    "said",
    "sell",
    "shares",
    "stock",
    "stocks",
    "street",
    "technology",
    "that",
    "the",
    "there",
    "these",
    "they",
    "this",
    "today",
    "unlike",
    "with",
    "within",
    "what",
    "when",
    "week",
    "year",
    "you",
    "however",
    "iranian",
    "financialcontent",
    "one",
    "parts",
    "don",
    "even",
    "get",
    "here",
    "magyar",
    "orb",
    "since",
    "some",
    "trump",
    "while",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
}

SOURCE_NAMES = {
    "bbc",
    "cnbc",
    "ft",
    "guardian",
    "marketwatch",
    "nasdaq",
    "the guardian",
}

CONNECTOR_TERMS = {"and", "de", "for", "in", "of", "on", "the", "to"}

CORPORATE_SUFFIXES = (
    " incorporated",
    " inc.",
    " inc",
    " corporation",
    " corp.",
    " corp",
    " company",
    " co.",
    " limited",
    " ltd.",
    " ltd",
    " llc",
    " plc",
    " s.a.",
    " sa",
    " ag",
)

WIKIDATA_BAD_DESCRIPTION_TERMS = {
    "album",
    "brand of electronics",
    "city in and county seat",
    "conference paper",
    "family name",
    "fictional character",
    "given name",
    "genus",
    "mythology",
    "open wiki",
    "programming language",
    "scholarly article",
    "scientific article",
    "screen reader",
    "song",
    "surname",
}

TYPE_DESCRIPTION_TERMS = {
    "company": {
        "business",
        "company",
        "corporation",
        "enterprise",
        "manufacturer",
        "semiconductor",
        "stock",
        "technology company",
    },
    "person": {
        "businessperson",
        "chief executive",
        "entrepreneur",
        "person",
        "politician",
        "president",
    },
    "geography": {
        "city",
        "country",
        "island",
        "location",
        "province",
        "region",
        "state",
        "strait",
        "territory",
    },
    "location": {
        "city",
        "country",
        "location",
        "place",
        "region",
        "state",
    },
    "facility": {
        "building",
        "campus",
        "factory",
        "facility",
        "plant",
    },
    "regulation": {
        "act",
        "law",
        "policy",
        "regulation",
        "sanction",
        "treaty",
    },
    "technology": {
        "architecture",
        "computing",
        "hardware",
        "process",
        "semiconductor",
        "software",
        "technology",
    },
}


@dataclass(frozen=True)
class WikidataSearchResult:
    qid: str
    label: str
    description: str = ""
    aliases: tuple[str, ...] = ()


SearchFunction = Callable[[str, int], list[WikidataSearchResult]]


def normalize_entity_text(value: object) -> str:
    """Normalize an entity surface for grouping and matching."""

    return " ".join(TOKEN_PATTERN.findall(str(value).lower()))


def discover_corpus_entities(
    corpus: pd.DataFrame,
    *,
    article_entities: pd.DataFrame | None = None,
    top_n: int | None = None,
) -> pd.DataFrame:
    """Build a ranked candidate-entity table from corpus text and links.

    The discovery signal combines two deterministic sources:
    - already materialized article-entity links, when available;
    - a conservative capitalization heuristic over title/summary/body text.

    This keeps the experiment runnable without optional NER dependencies while
    still surfacing unresolved corpus entities that are absent from the current
    graph.
    """

    article_index = _article_metadata(corpus)
    groups: dict[str, dict[str, object]] = {}

    if article_entities is not None and not article_entities.empty:
        _add_linked_entity_candidates(groups, article_entities, article_index)

    _add_heuristic_surface_candidates(groups, corpus, article_index)

    rows: list[dict[str, object]] = []
    for key, payload in groups.items():
        doc_ids = set(payload.get("document_ids", set()))
        title_ids = set(payload.get("title_ids", set()))
        sources = set(payload.get("sources", set()))
        surfaces = Counter(payload.get("surfaces", []))
        qids = Counter(qid for qid in payload.get("qids", []) if qid)

        if not doc_ids or not surfaces:
            continue

        surface, surface_count = surfaces.most_common(1)[0]
        canonical = str(payload.get("canonical_candidate") or surface)
        entity_type = str(payload.get("entity_type") or "unknown")
        known_qid = qids.most_common(1)[0][0] if qids else ""

        document_frequency = len(doc_ids)
        title_frequency = len(title_ids)
        source_diversity = len(sources)
        linked_bonus = 2.0 if known_qid else 0.0
        rank_score = (
            document_frequency
            + title_frequency * 1.5
            + source_diversity * 0.5
            + min(surface_count, 10) * 0.1
            + linked_bonus
        )

        rows.append(
            {
                "entity_surface": surface,
                "entity_canonical_candidate": canonical,
                "entity_type": entity_type,
                "document_frequency": document_frequency,
                "title_frequency": title_frequency,
                "source_diversity": source_diversity,
                "rank_score": round(float(rank_score), 4),
                "known_qid": known_qid,
                "discovery_methods": "|".join(sorted(set(payload.get("methods", [])))),
                "surface_variant_count": len(surfaces),
                "top_surface_count": int(surface_count),
            }
        )

    dataframe = pd.DataFrame.from_records(rows)
    if dataframe.empty:
        return _empty_discovery_frame()

    dataframe = dataframe.sort_values(
        by=["rank_score", "document_frequency", "title_frequency", "entity_canonical_candidate"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)
    if top_n is not None:
        dataframe = dataframe.head(top_n).reset_index(drop=True)
    return dataframe


def resolve_candidates_to_wikidata(
    candidates: pd.DataFrame,
    *,
    nodes: pd.DataFrame | None = None,
    search_fn: SearchFunction | None = None,
    use_wikidata_search: bool = False,
    search_limit: int = 5,
) -> pd.DataFrame:
    """Resolve candidate entities to Wikidata QIDs.

    Existing QID hints from article links or local graph nodes are used first.
    Live Wikidata search is only used when `use_wikidata_search=True`.
    """

    node_lookup = _local_node_lookup(nodes)
    search = search_fn or search_wikidata_entities
    rows: list[dict[str, object]] = []

    for row in candidates.itertuples(index=False):
        canonical = str(row.entity_canonical_candidate)
        surface = str(row.entity_surface)
        entity_type = str(getattr(row, "entity_type", "") or "unknown")
        known_qid = str(getattr(row, "known_qid", "") or "")

        local_result = _resolve_from_local_hint(known_qid, canonical, node_lookup)
        if local_result is not None:
            rows.append(_resolution_record(row, local_result, "exact", 100.0, "local_hint", 1))
            continue

        if not use_wikidata_search:
            rows.append(_unresolved_record(row, "wikidata_search_disabled"))
            continue

        search_results = search(canonical or surface, search_limit)
        scored = sorted(
            (
                (_score_wikidata_result(canonical, entity_type, result), result)
                for result in search_results
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        if not scored or scored[0][0] < 45:
            rows.append(_unresolved_record(row, "no_reliable_wikidata_match"))
            continue

        best_score, best = scored[0]
        if best_score <= 0:
            rows.append(_unresolved_record(row, "rejected_wikidata_match_type"))
            continue
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        status = _resolution_status(canonical, best, best_score, second_score)
        rows.append(_resolution_record(row, best, status, best_score, "wikidata_search", len(scored)))

    dataframe = pd.DataFrame.from_records(rows)
    if dataframe.empty:
        return _empty_resolution_frame()
    return dataframe


def search_wikidata_entities(query: str, limit: int = 5) -> list[WikidataSearchResult]:
    """Search Wikidata entities by label/alias using the public API."""

    params = urlencode(
        {
            "action": "wbsearchentities",
            "search": query,
            "language": "en",
            "format": "json",
            "limit": str(limit),
        }
    )
    request = Request(
        f"{WIKIDATA_API_ENDPOINT}?{params}",
        headers={"User-Agent": "FinConnectTFM/0.1 (academic project)"},
    )
    with urlopen(request, timeout=30) as response:  # noqa: S310 - fixed Wikidata endpoint
        payload = json.loads(response.read().decode("utf-8"))

    results: list[WikidataSearchResult] = []
    for item in payload.get("search", []):
        qid = str(item.get("id") or "")
        if not qid.startswith("Q"):
            continue
        aliases = tuple(str(alias) for alias in item.get("aliases", []) if alias)
        results.append(
            WikidataSearchResult(
                qid=qid,
                label=str(item.get("label") or qid),
                description=str(item.get("description") or ""),
                aliases=aliases,
            )
        )
    return results


def summarize_graph_expansion(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    *,
    seed_qids: Iterable[str] | None = None,
) -> dict[str, object]:
    """Summarize graph connectivity and property distribution."""

    seed_set = {str(qid) for qid in (seed_qids or []) if str(qid)}
    node_ids = set(nodes["node_id"].astype(str)) if "node_id" in nodes.columns else set()
    if not edges.empty:
        node_ids.update(edges["source_id"].astype(str))
        node_ids.update(edges["target_id"].astype(str))

    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for edge in edges.itertuples(index=False):
        source = str(edge.source_id)
        target = str(edge.target_id)
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)

    components = _connected_components(adjacency)
    isolated_nodes = sorted(node_id for node_id, neighbors in adjacency.items() if not neighbors)
    property_counts = (
        edges["property_id"].astype(str).value_counts().head(25).to_dict()
        if "property_id" in edges.columns and not edges.empty
        else {}
    )

    return {
        "nodes": int(len(node_ids)),
        "edges": int(len(edges)),
        "properties": {str(key): int(value) for key, value in property_counts.items()},
        "connected_components": int(len(components)),
        "largest_component_size": int(max((len(component) for component in components), default=0)),
        "isolated_nodes": int(len(isolated_nodes)),
        "isolated_node_ratio": round(len(isolated_nodes) / len(node_ids), 4) if node_ids else 0.0,
        "seed_qids": sorted(seed_set),
        "seeds_present": sorted(seed_set & node_ids),
        "seeds_missing": sorted(seed_set - node_ids),
        "isolated_seed_qids": sorted(seed_set & set(isolated_nodes)),
    }


def write_corpus_first_outputs(
    *,
    output_dir: Path,
    candidates: pd.DataFrame,
    resolutions: pd.DataFrame,
    expansion_report: dict[str, object],
    seed_config: dict[str, object],
) -> dict[str, str]:
    """Write CSV, JSON, and Markdown artifacts for the experiment."""

    output_dir.mkdir(parents=True, exist_ok=True)
    candidates_path = output_dir / "entity_candidates.csv"
    resolutions_path = output_dir / "wikidata_resolution.csv"
    expansion_json_path = output_dir / "expansion_report.json"
    seed_config_path = output_dir / "wikidata_seed_config.json"
    markdown_path = output_dir / "corpus_first_report.md"

    candidates.to_csv(candidates_path, index=False)
    resolutions.to_csv(resolutions_path, index=False)
    expansion_json_path.write_text(json.dumps(expansion_report, indent=2, ensure_ascii=False), encoding="utf-8")
    seed_config_path.write_text(json.dumps(seed_config, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(
        _build_markdown_report(candidates, resolutions, expansion_report, seed_config_path),
        encoding="utf-8",
    )

    return {
        "candidates": str(candidates_path),
        "resolutions": str(resolutions_path),
        "expansion_report": str(expansion_json_path),
        "seed_config": str(seed_config_path),
        "markdown": str(markdown_path),
    }


def build_seed_config(
    resolutions: pd.DataFrame,
    *,
    property_ids: list[str],
    expansion_mode: str = "seed-neighborhood",
    industry_peer_limit: int = 200,
    industry_min_seed_count: int = 1,
    statuses: set[str] | None = None,
) -> dict[str, object]:
    """Build a config compatible with `build_wikidata_subgraph.py`."""

    accepted_statuses = statuses or {"exact"}
    if resolutions.empty:
        seed_qids: list[str] = []
    else:
        resolved = resolutions[
            resolutions["resolution_status"].isin(accepted_statuses)
            & resolutions["qid"].astype(str).str.startswith("Q")
        ]
        seed_qids = list(dict.fromkeys(resolved["qid"].astype(str).tolist()))

    return {
        "seed_qids": seed_qids,
        "property_ids": property_ids,
        "expansion_mode": expansion_mode,
        "industry_peer_limit": industry_peer_limit,
        "industry_min_seed_count": industry_min_seed_count,
    }


def _article_metadata(corpus: pd.DataFrame) -> dict[str, dict[str, str]]:
    metadata: dict[str, dict[str, str]] = {}
    for row in corpus.itertuples(index=False):
        article_id = str(getattr(row, "article_id"))
        source = str(getattr(row, "source", "") or getattr(row, "domain", "") or "")
        title = str(getattr(row, "title", "") or "")
        metadata[article_id] = {
            "source": source,
            "title_norm": normalize_entity_text(title),
        }
    return metadata


def _add_linked_entity_candidates(
    groups: dict[str, dict[str, object]],
    article_entities: pd.DataFrame,
    article_index: dict[str, dict[str, str]],
) -> None:
    for row in article_entities.itertuples(index=False):
        canonical = str(getattr(row, "entity_label", "") or getattr(row, "mention", "") or "").strip()
        surface = str(getattr(row, "mention", "") or canonical).strip()
        if not canonical or not surface:
            continue
        key = normalize_entity_text(canonical)
        if not key or _is_generic_surface(key):
            continue
        payload = groups.setdefault(
            key,
            {
                "canonical_candidate": canonical,
                "entity_type": str(getattr(row, "node_family", "") or "unknown"),
                "document_ids": set(),
                "title_ids": set(),
                "sources": set(),
                "surfaces": [],
                "qids": [],
                "methods": set(),
            },
        )
        article_id = str(getattr(row, "article_id"))
        payload["document_ids"].add(article_id)
        payload["surfaces"].append(surface)
        payload["methods"].add("article_entities")
        qid = str(getattr(row, "qid", "") or getattr(row, "node_id", "") or "")
        if qid.startswith("Q"):
            payload["qids"].append(qid)
        metadata = article_index.get(article_id, {})
        if metadata.get("source"):
            payload["sources"].add(metadata["source"])
        title_norm = metadata.get("title_norm", "")
        if key and key in title_norm:
            payload["title_ids"].add(article_id)


def _add_heuristic_surface_candidates(
    groups: dict[str, dict[str, object]],
    corpus: pd.DataFrame,
    article_index: dict[str, dict[str, str]],
) -> None:
    for row in corpus.itertuples(index=False):
        article_id = str(getattr(row, "article_id"))
        title = str(getattr(row, "title", "") or "")
        title_norm = normalize_entity_text(title)
        source = article_index.get(article_id, {}).get("source", "")
        text_parts = [
            ("title", title),
            ("summary", str(getattr(row, "summary", "") or "")),
            ("body", str(getattr(row, "body", "") or "")),
            ("text_for_embedding", str(getattr(row, "text_for_embedding", "") or "")),
        ]
        seen_in_article: set[str] = set()
        for method, text in text_parts:
            if not text:
                continue
            for surface in _extract_candidate_surfaces(text):
                key = normalize_entity_text(surface)
                if not key or key in seen_in_article or _is_generic_surface(key):
                    continue
                seen_in_article.add(key)
                payload = groups.setdefault(
                    key,
                    {
                        "canonical_candidate": surface,
                        "entity_type": "unknown",
                        "document_ids": set(),
                        "title_ids": set(),
                        "sources": set(),
                        "surfaces": [],
                        "qids": [],
                        "methods": set(),
                    },
                )
                payload["document_ids"].add(article_id)
                payload["surfaces"].append(surface)
                payload["methods"].add(f"heuristic_{method}")
                if source:
                    payload["sources"].add(source)
                if key in title_norm:
                    payload["title_ids"].add(article_id)


def _merge_single_token_last_name_candidates(groups: dict[str, dict[str, object]]) -> None:
    """Merge `Trump` into `Donald Trump` when the full-name candidate exists."""

    keys = list(groups)
    for key in keys:
        if key not in groups or len(key.split()) != 1:
            continue
        if len(key) <= 4:
            continue
        full_name_keys = [
            candidate_key
            for candidate_key in groups
            if candidate_key != key
            and len(candidate_key.split()) >= 2
            and candidate_key.split()[-1] == key
        ]
        if not full_name_keys:
            continue
        target_key = max(
            full_name_keys,
            key=lambda candidate_key: len(groups[candidate_key].get("document_ids", set())),
        )
        source = groups.pop(key)
        target = groups[target_key]
        for field in ("document_ids", "title_ids", "sources", "methods"):
            target[field].update(source.get(field, set()))
        for field in ("surfaces", "qids"):
            target[field].extend(source.get(field, []))


def _extract_candidate_surfaces(text: str) -> Iterable[str]:
    for match in CAPITALIZED_ENTITY_PATTERN.finditer(text):
        surface = _clean_surface(match.group(0))
        if not surface:
            continue
        if "." in surface and re.fullmatch(r"(?:[A-Z]\.){2,}", surface) is None:
            continue
        normalized = normalize_entity_text(surface)
        tokens = normalized.split()
        if len(tokens) == 1 and len(tokens[0]) < 3:
            continue
        if len(tokens) > 6:
            continue
        if _is_sentence_start_noise(surface, normalized):
            continue
        yield surface


def _clean_surface(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip(" \t\r\n.,:;!?()[]{}'\"")).strip()


def _is_sentence_start_noise(surface: str, normalized: str) -> bool:
    tokens = normalized.split()
    if not tokens:
        return True
    if normalized in SOURCE_NAMES:
        return True
    if tokens[0] in CONNECTOR_TERMS or tokens[-1] in CONNECTOR_TERMS:
        return True
    if tokens[0] in GENERIC_SURFACES or tokens[-1] in GENERIC_SURFACES:
        return True
    if len(tokens) == 1 and tokens[0] in GENERIC_SURFACES:
        return True
    if surface.lower().startswith(("the ", "a ", "an ")):
        return True
    return False


def _is_generic_surface(normalized: str) -> bool:
    return normalized in GENERIC_SURFACES or normalized in SOURCE_NAMES


def _local_node_lookup(nodes: pd.DataFrame | None) -> dict[str, WikidataSearchResult]:
    if nodes is None or nodes.empty or "node_id" not in nodes.columns:
        return {}
    lookup: dict[str, WikidataSearchResult] = {}
    for row in nodes.itertuples(index=False):
        qid = str(getattr(row, "node_id", "") or "")
        label = str(getattr(row, "label", "") or qid)
        if not qid.startswith("Q"):
            continue
        result = WikidataSearchResult(qid=qid, label=label)
        lookup[qid] = result
        norm = normalize_entity_text(label)
        if norm:
            lookup.setdefault(norm, result)
        stripped = _strip_corporate_suffix(label)
        stripped_norm = normalize_entity_text(stripped)
        if stripped_norm and stripped_norm != norm:
            lookup.setdefault(stripped_norm, result)
    return lookup


def _strip_corporate_suffix(label: str) -> str:
    lowered = label.lower().strip()
    for suffix in CORPORATE_SUFFIXES:
        if lowered.endswith(suffix):
            return label[: -len(suffix)].strip(" ,.")
    return label


def _resolve_from_local_hint(
    known_qid: str,
    canonical: str,
    node_lookup: dict[str, WikidataSearchResult],
) -> WikidataSearchResult | None:
    if known_qid.startswith("Q"):
        return node_lookup.get(known_qid) or WikidataSearchResult(qid=known_qid, label=canonical)
    return node_lookup.get(normalize_entity_text(canonical))


def _score_wikidata_result(canonical: str, entity_type: str, result: WikidataSearchResult) -> float:
    canonical_norm = normalize_entity_text(canonical)
    label_norm = normalize_entity_text(result.label)
    alias_norms = {normalize_entity_text(alias) for alias in result.aliases}
    description = result.description.lower()

    if _is_bad_wikidata_result(canonical_norm, entity_type, result):
        return 0.0

    score = 0.0
    if label_norm == canonical_norm or canonical_norm in alias_norms:
        score += 75.0
    elif label_norm.startswith(canonical_norm) or canonical_norm.startswith(label_norm):
        score += 55.0
    elif canonical_norm and (canonical_norm in label_norm or label_norm in canonical_norm):
        score += 40.0

    terms = TYPE_DESCRIPTION_TERMS.get(entity_type, set())
    if terms and any(term in description for term in terms):
        score += 15.0
    elif entity_type == "unknown":
        score += 5.0

    if result.description:
        score += 5.0
    return min(score, 100.0)


def _is_bad_wikidata_result(
    canonical_norm: str,
    entity_type: str,
    result: WikidataSearchResult,
) -> bool:
    label_norm = normalize_entity_text(result.label)
    description = result.description.lower()
    alias_norms = {normalize_entity_text(alias) for alias in result.aliases}

    if canonical_norm in GENERIC_SURFACES:
        return True
    if any(term in description for term in WIKIDATA_BAD_DESCRIPTION_TERMS):
        return True
    if entity_type == "company":
        company_terms = TYPE_DESCRIPTION_TERMS["company"]
        return bool(result.description) and not any(term in description for term in company_terms)
    if label_norm != canonical_norm and canonical_norm not in alias_norms:
        return True
    return False


def _resolution_status(
    canonical: str,
    best: WikidataSearchResult,
    best_score: float,
    second_score: float,
) -> str:
    exact_label = normalize_entity_text(canonical) == normalize_entity_text(best.label)
    if exact_label and best_score >= 75:
        return "exact"
    if best_score >= 65 and best_score - second_score >= 8:
        return "probable"
    return "ambiguous"


def _resolution_record(
    source_row: object,
    result: WikidataSearchResult,
    status: str,
    score: float,
    source: str,
    candidate_count: int,
) -> dict[str, object]:
    return {
        "entity_surface": str(getattr(source_row, "entity_surface")),
        "canonical_candidate": str(getattr(source_row, "entity_canonical_candidate")),
        "entity_type": str(getattr(source_row, "entity_type")),
        "document_frequency": int(getattr(source_row, "document_frequency")),
        "rank_score": float(getattr(source_row, "rank_score")),
        "qid": result.qid,
        "resolution_status": status,
        "wikidata_label": result.label,
        "wikidata_description": result.description,
        "resolution_score": round(float(score), 4),
        "resolution_source": source,
        "candidate_count": int(candidate_count),
    }


def _unresolved_record(source_row: object, reason: str) -> dict[str, object]:
    return {
        "entity_surface": str(getattr(source_row, "entity_surface")),
        "canonical_candidate": str(getattr(source_row, "entity_canonical_candidate")),
        "entity_type": str(getattr(source_row, "entity_type")),
        "document_frequency": int(getattr(source_row, "document_frequency")),
        "rank_score": float(getattr(source_row, "rank_score")),
        "qid": "",
        "resolution_status": "unresolved",
        "wikidata_label": "",
        "wikidata_description": "",
        "resolution_score": 0.0,
        "resolution_source": reason,
        "candidate_count": 0,
    }


def _connected_components(adjacency: dict[str, set[str]]) -> list[set[str]]:
    remaining = set(adjacency)
    components: list[set[str]] = []
    while remaining:
        start = remaining.pop()
        component = {start}
        queue: deque[str] = deque([start])
        while queue:
            current = queue.popleft()
            for neighbor in adjacency.get(current, set()):
                if neighbor not in remaining:
                    continue
                remaining.remove(neighbor)
                component.add(neighbor)
                queue.append(neighbor)
        components.append(component)
    return components


def _empty_discovery_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "entity_surface",
            "entity_canonical_candidate",
            "entity_type",
            "document_frequency",
            "title_frequency",
            "source_diversity",
            "rank_score",
            "known_qid",
            "discovery_methods",
            "surface_variant_count",
            "top_surface_count",
        ]
    )


def _empty_resolution_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "entity_surface",
            "canonical_candidate",
            "entity_type",
            "document_frequency",
            "rank_score",
            "qid",
            "resolution_status",
            "wikidata_label",
            "wikidata_description",
            "resolution_score",
            "resolution_source",
            "candidate_count",
        ]
    )


def _build_markdown_report(
    candidates: pd.DataFrame,
    resolutions: pd.DataFrame,
    expansion_report: dict[str, object],
    seed_config_path: Path,
) -> str:
    status_counts = (
        resolutions["resolution_status"].value_counts().to_dict()
        if not resolutions.empty and "resolution_status" in resolutions.columns
        else {}
    )
    type_counts = (
        candidates["entity_type"].value_counts().head(10).to_dict()
        if not candidates.empty and "entity_type" in candidates.columns
        else {}
    )
    top_candidates = candidates.head(15).to_dict("records") if not candidates.empty else []
    top_rows = "\n".join(
        f"- {row['entity_canonical_candidate']} ({row['entity_type']}): df={row['document_frequency']}, score={row['rank_score']}"
        for row in top_candidates
    )
    if not top_rows:
        top_rows = "- No candidates generated."

    return "\n".join(
        [
            "# Corpus-first graph experiment",
            "",
            "## Entity discovery",
            "",
            f"- candidates: {len(candidates)}",
            f"- type_counts_top10: `{json.dumps(type_counts, ensure_ascii=False)}`",
            "",
            "Top candidates:",
            "",
            top_rows,
            "",
            "## Wikidata resolution",
            "",
            f"- resolution_status_counts: `{json.dumps(status_counts, ensure_ascii=False)}`",
            f"- seed_config: `{seed_config_path}`",
            "",
            "## Expansion report",
            "",
            f"- nodes: {expansion_report.get('nodes', 0)}",
            f"- edges: {expansion_report.get('edges', 0)}",
            f"- connected_components: {expansion_report.get('connected_components', 0)}",
            f"- largest_component_size: {expansion_report.get('largest_component_size', 0)}",
            f"- isolated_node_ratio: {expansion_report.get('isolated_node_ratio', 0.0)}",
            f"- seeds_present: {len(expansion_report.get('seeds_present', []))}",
            f"- seeds_missing: {len(expansion_report.get('seeds_missing', []))}",
            "",
        ]
    )
