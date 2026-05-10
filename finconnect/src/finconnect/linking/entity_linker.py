"""Traceable entity linking for the FinConnect knowledge graph."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Iterable, Mapping

import pandas as pd


TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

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

GENERIC_ALIASES = {
    "business",
    "company",
    "computer industry",
    "consumer electronics industry",
    "digital distribution",
    "electrical industry",
    "electronics industry",
    "enterprise",
    "information technology",
    "information technology industry",
    "international standard industrial classification",
    "massive",
    "mobile phone industry",
    "organization",
    "public company",
    "retail",
    "software",
    "software development",
    "software industry",
    "technology",
    "technology industry",
}

AMBIGUOUS_SINGLE_TOKEN_ALIASES = {
    "delta",
    "dutch",
}

FINANCIAL_CONTEXT_TERMS = {
    "nasdaq",
    "nyse",
    "stock",
    "stocks",
    "share",
    "shares",
    "market",
    "markets",
    "earnings",
    "revenue",
    "investor",
    "investors",
    "ticker",
}

FAMILY_CONTEXT_TERMS = {
    "company": FINANCIAL_CONTEXT_TERMS,
    "geography": {
        "strait",
        "taiwan",
        "china",
        "foundry",
        "semiconductor",
        "fab",
        "supply",
        "military",
        "exercise",
        "shipping",
        "capacity",
    },
    "facility": {
        "fab",
        "facility",
        "capacity",
        "foundry",
        "packaging",
        "wafer",
        "line",
    },
    "location": {
        "fab",
        "facility",
        "capacity",
        "foundry",
        "packaging",
    },
    "technology": {
        "chip",
        "chips",
        "lithography",
        "packaging",
        "memory",
        "gpu",
        "ai",
        "accelerator",
        "foundry",
        "wafer",
        "tool",
        "tools",
    },
    "material": {
        "supply",
        "shortage",
        "critical",
        "raw",
        "materials",
        "semiconductor",
        "chip",
        "foundry",
        "gas",
        "wafer",
    },
    "regulation": {
        "export",
        "controls",
        "control",
        "license",
        "licensing",
        "entity",
        "list",
        "restriction",
        "compliance",
        "act",
        "subsidy",
        "sanction",
    },
    "industry": {
        "industry",
        "sector",
        "peer",
    },
}

SAFE_SINGLE_TOKEN_FAMILIES = {"geography", "technology", "material", "regulation"}


@dataclass(frozen=True)
class CatalogEntry:
    node_id: str
    entity_label: str
    alias_text: str
    alias_norm: str
    alias_source: str
    base_confidence: float
    node_type: str
    node_family: str
    is_seed: bool
    is_company_like: bool
    graph_degree: int
    alias_priority: int
    requires_context: bool
    source: str


def normalize_match_text(value: object) -> str:
    tokens = TOKEN_PATTERN.findall(str(value).lower())
    return " ".join(tokens)


def load_alias_definitions_layered(
    paths: Iterable[Path],
) -> dict[str, list[dict[str, object]]]:
    """Load and merge typed alias definitions from multiple JSON files.

    Aliases for the same node are concatenated in input order; duplicate
    surface forms are deduplicated case-insensitively, keeping the entry
    with the higher `alias_priority`. Missing files are skipped silently
    so the pipeline still works when an optional layer (e.g. CEO aliases)
    has not been generated yet.
    """

    merged: dict[str, list[dict[str, object]]] = {}
    seen_by_node: dict[str, dict[str, int]] = {}
    for path in paths:
        if not path or not Path(path).exists():
            continue
        layer = load_alias_definitions(Path(path))
        for node_id, entries in layer.items():
            bucket = merged.setdefault(str(node_id), [])
            seen = seen_by_node.setdefault(str(node_id), {})
            for entry in entries:
                surface = str(entry.get("text") or "").strip().lower()
                if not surface:
                    continue
                priority = int(entry.get("alias_priority", 100))
                existing_index = seen.get(surface)
                if existing_index is None:
                    bucket.append(entry)
                    seen[surface] = len(bucket) - 1
                    continue
                existing_priority = int(
                    bucket[existing_index].get("alias_priority", 100)
                )
                if priority > existing_priority:
                    bucket[existing_index] = entry
    return merged


def load_alias_definitions(path: Path) -> dict[str, list[dict[str, object]]]:
    """Load typed alias definitions with priority and context metadata."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_aliases = payload.get("aliases", payload)
    if not isinstance(raw_aliases, dict):
        raise ValueError("Alias config must contain an object under 'aliases'.")

    aliases: dict[str, list[dict[str, object]]] = {}
    for node_id, values in raw_aliases.items():
        if not isinstance(values, list):
            raise ValueError(f"Aliases for {node_id} must be a list.")
        normalized_values: list[dict[str, object]] = []
        for value in values:
            if isinstance(value, str):
                text = value.strip()
                if not text:
                    continue
                normalized_values.append(
                    {
                        "text": text,
                        "alias_priority": 100,
                        "requires_context": len(normalize_match_text(text).split()) == 1 and len(text) <= 4,
                        "source": "manual",
                    }
                )
                continue

            if not isinstance(value, dict):
                raise ValueError(f"Unsupported alias item for {node_id}: {value!r}")
            text = str(value.get("text") or "").strip()
            if not text:
                continue
            normalized_values.append(
                {
                    "text": text,
                    "alias_priority": int(value.get("alias_priority", 100)),
                    "requires_context": bool(value.get("requires_context", False)),
                    "source": str(value.get("source") or "manual"),
                    "node_family": value.get("node_family"),
                }
            )
        aliases[str(node_id)] = normalized_values
    return aliases


def load_manual_aliases(path: Path) -> dict[str, list[str]]:
    """Load manually curated aliases from a JSON config file.

    Returns a mapping from node_id to a list of alias strings, used by the
    UI review app and standalone catalog builders.
    """

    payload = json.loads(path.read_text(encoding="utf-8"))
    raw_aliases = payload.get("aliases", payload)
    if not isinstance(raw_aliases, dict):
        raise ValueError("Alias config must contain an object under 'aliases'.")

    aliases: dict[str, list[str]] = {}
    for node_id, values in raw_aliases.items():
        if not isinstance(values, list):
            raise ValueError(f"Aliases for {node_id} must be a list.")
        normalized_values: list[str] = []
        for value in values:
            if isinstance(value, str):
                text = value.strip()
                if text:
                    normalized_values.append(text)
            elif isinstance(value, dict):
                text = str(value.get("text") or "").strip()
                if text:
                    normalized_values.append(text)
        aliases[str(node_id)] = normalized_values
    return aliases


def build_entity_catalog(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    alias_definitions: Mapping[str, Iterable[dict[str, object]]] | None = None,
) -> pd.DataFrame:
    """Build a typed entity catalog from graph nodes and rich alias metadata."""

    alias_definitions = alias_definitions or {}
    entity_nodes = nodes[nodes["node_type"] == "entity"].copy()
    entity_nodes["graph_degree"] = entity_nodes["node_id"].map(_degree_by_node(edges)).fillna(0).astype(int)
    company_like_nodes = _company_like_nodes(edges)

    records: list[dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()

    for row in entity_nodes.itertuples(index=False):
        node_id = str(row.node_id)
        label = str(row.label)
        is_seed = bool(getattr(row, "is_seed", False))
        explicit_family = str(getattr(row, "node_family", "") or "")
        node_family = explicit_family if (explicit_family and explicit_family != "unknown") else "unknown"
        is_company_like = node_family == "company" or node_id in company_like_nodes or is_seed
        graph_degree = int(row.graph_degree)

        wikidata_aliases_raw = str(getattr(row, "wikidata_aliases", "") or "")
        wikidata_aliases = [
            alias.strip() for alias in wikidata_aliases_raw.split("|") if alias.strip()
        ]

        for alias_payload in _aliases_for_node(
            node_id=node_id,
            label=label,
            node_family=node_family,
            is_seed=is_seed,
            is_company_like=is_company_like,
            alias_definitions=alias_definitions,
            wikidata_aliases=wikidata_aliases,
        ):
            alias_text = str(alias_payload["text"])
            alias_norm = normalize_match_text(alias_text)
            if not _is_allowed_alias(
                alias_norm=alias_norm,
                alias_source=str(alias_payload["alias_source"]),
                node_family=node_family,
                is_seed=is_seed,
                is_company_like=is_company_like,
            ):
                continue

            key = (node_id, alias_norm, str(alias_payload["alias_source"]))
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "node_id": node_id,
                    "entity_label": label,
                    "alias_text": alias_text,
                    "alias_norm": alias_norm,
                    "alias_source": str(alias_payload["alias_source"]),
                    "base_confidence": float(alias_payload["base_confidence"]),
                    "node_type": str(row.node_type),
                    "node_family": node_family,
                    "is_seed": is_seed,
                    "is_company_like": is_company_like,
                    "graph_degree": graph_degree,
                    "alias_priority": int(alias_payload["alias_priority"]),
                    "requires_context": bool(alias_payload["requires_context"]),
                    "source": str(alias_payload["source"]),
                }
            )

    catalog = pd.DataFrame.from_records(records)
    if catalog.empty:
        return catalog

    return catalog.sort_values(
        by=["alias_priority", "base_confidence", "graph_degree", "alias_norm"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def link_articles(
    corpus: pd.DataFrame,
    entity_catalog: pd.DataFrame,
    linker_version: str = "entity-linker",
) -> pd.DataFrame:
    """Link articles to graph entities using the typed catalog."""

    records: list[dict[str, object]] = []
    entries = _catalog_entries(entity_catalog)

    for row in corpus.itertuples(index=False):
        text = str(row.text_for_embedding or "")
        text_norm = normalize_match_text(text)
        if not text_norm:
            continue

        matched_by_node_span: dict[tuple[str, int, int], dict[str, object]] = {}
        for entry in entries:
            for start_char, end_char in _find_alias_occurrences(text_norm, entry.alias_norm):
                confidence, reason = _score_match(entry, text_norm)
                if confidence <= 0:
                    continue

                candidate = {
                    "article_id": row.article_id,
                    "node_id": entry.node_id,
                    "qid": entry.node_id if entry.node_id.startswith("Q") else None,
                    "entity_label": entry.entity_label,
                    "node_family": entry.node_family,
                    "mention": entry.alias_text,
                    "alias_source": entry.alias_source,
                    "match_type": "exact_alias",
                    "matched_text_norm": entry.alias_norm,
                    "start_char_norm": start_char,
                    "end_char_norm": end_char,
                    "confidence": confidence,
                    "selected_reason": reason,
                    "disambiguation_reason": reason,
                    "candidate_count": 1,
                    "link_method": "exact_alias",
                    "linker_version": linker_version,
                }
                key = (entry.node_id, start_char, end_char)
                previous = matched_by_node_span.get(key)
                if previous is None or confidence > float(previous["confidence"]):
                    matched_by_node_span[key] = candidate

        records.extend(matched_by_node_span.values())

    dataframe = pd.DataFrame.from_records(records)
    if dataframe.empty:
        return dataframe

    dataframe = _resolve_ambiguous_aliases(dataframe)
    return dataframe.sort_values(
        by=["article_id", "confidence", "entity_label"],
        ascending=[True, False, True],
    ).reset_index(drop=True)


def build_linking_manifest(
    article_entities: pd.DataFrame,
    entity_catalog: pd.DataFrame,
    corpus_rows: int,
    nodes_path: str,
    edges_path: str,
    corpus_path: str,
    linker_version: str,
    aliases_config_path: str | None = None,
) -> dict[str, object]:
    if article_entities.empty:
        linked_articles = 0
        linked_nodes = 0
        average_links = 0.0
        alias_source_counts: dict[str, int] = {}
        family_counts: dict[str, int] = {}
    else:
        linked_articles = int(article_entities["article_id"].nunique())
        linked_nodes = int(article_entities["node_id"].nunique())
        average_links = float(article_entities.groupby("article_id").size().mean())
        alias_source_counts = {
            str(key): int(value)
            for key, value in article_entities["alias_source"].value_counts().items()
        }
        family_counts = {
            str(key): int(value)
            for key, value in article_entities["node_family"].value_counts().items()
        }

    return {
        "linker_version": linker_version,
        "corpus_rows": corpus_rows,
        "entity_catalog_size": int(len(entity_catalog)),
        "linked_articles": linked_articles,
        "linked_nodes": linked_nodes,
        "average_links_per_linked_article": average_links,
        "alias_source_counts": alias_source_counts,
        "family_counts": family_counts,
        "source_corpus": corpus_path,
        "source_nodes": nodes_path,
        "source_edges": edges_path,
        "aliases_config": aliases_config_path,
    }


def write_entity_catalog(catalog: pd.DataFrame, output_path: Path) -> str:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    catalog.to_csv(output_path, index=False)
    return str(output_path)


def write_linking_outputs(
    article_entities: pd.DataFrame,
    manifest: dict[str, object],
    output_dir: Path,
    dataset_name: str,
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / f"{dataset_name}.csv"
    jsonl_path = output_dir / f"{dataset_name}.jsonl"
    manifest_path = output_dir / f"{dataset_name}_manifest.json"

    article_entities.to_csv(csv_path, index=False)
    article_entities.to_json(jsonl_path, orient="records", lines=True, force_ascii=False)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "csv": str(csv_path),
        "jsonl": str(jsonl_path),
        "manifest": str(manifest_path),
    }


def _aliases_for_node(
    *,
    node_id: str,
    label: str,
    node_family: str,
    is_seed: bool,
    is_company_like: bool,
    alias_definitions: Mapping[str, Iterable[dict[str, object]]],
    wikidata_aliases: Iterable[str] = (),
) -> Iterable[dict[str, object]]:
    if node_family != "geography":
        yield {
            "text": label,
            "alias_source": "label",
            "base_confidence": 0.95 if is_company_like else 0.84,
            "alias_priority": 80,
            "requires_context": node_family in {"technology", "regulation", "material"},
            "source": "graph-label",
        }

    stripped = _strip_corporate_suffix(label)
    if stripped != label and _allow_stripped_alias(stripped, node_family):
        yield {
            "text": stripped,
            "alias_source": "suffix_stripped",
            "base_confidence": 0.88,
            "alias_priority": 70,
            "requires_context": False,
            "source": "suffix-stripped",
        }

    for wikidata_alias in wikidata_aliases:
        # Conceptual families (industry/material/regulation/technology) emit
        # Wikidata altLabels as plain aliases: they are domain vocabulary
        # ("oil", "crude") that we want to fire on. Companies are stricter
        # because corporate altLabels can be very generic ("Apple"); we
        # require family context for those.
        is_conceptual = node_family in {
            "industry",
            "material",
            "regulation",
            "technology",
        }
        yield {
            "text": wikidata_alias,
            "alias_source": "wikidata_alias",
            "base_confidence": 0.8 if is_conceptual else 0.85,
            "alias_priority": 60 if is_conceptual else 70,
            "requires_context": not is_conceptual,
            "source": "wikidata-altlabel",
        }

    for manual_alias in alias_definitions.get(node_id, []):
        yield {
            "text": str(manual_alias["text"]),
            "alias_source": "manual",
            "base_confidence": 1.0,
            "alias_priority": int(manual_alias.get("alias_priority", 100)),
            "requires_context": bool(manual_alias.get("requires_context", False)),
            "source": str(manual_alias.get("source") or "manual"),
        }


def _is_allowed_alias(
    *,
    alias_norm: str,
    alias_source: str,
    node_family: str,
    is_seed: bool,
    is_company_like: bool,
) -> bool:
    if not alias_norm or alias_norm in GENERIC_ALIASES:
        return False

    tokens = alias_norm.split()
    if len(tokens) >= 2:
        return True

    token = tokens[0]
    if token in AMBIGUOUS_SINGLE_TOKEN_ALIASES and alias_source != "manual":
        return False
    if alias_source == "manual":
        return len(token) >= 2
    if node_family in SAFE_SINGLE_TOKEN_FAMILIES:
        return len(token) >= 3
    if is_company_like and token.isalnum() and len(token) >= 5:
        return True
    if is_seed and token.isalnum() and len(token) >= 4:
        return True
    return False


def _strip_corporate_suffix(label: str) -> str:
    lowered = label.lower().strip()
    for suffix in CORPORATE_SUFFIXES:
        if lowered.endswith(suffix):
            return label[: -len(suffix)].strip(" ,.")
    return label


def _allow_stripped_alias(stripped_alias: str, node_family: str) -> bool:
    normalized = normalize_match_text(stripped_alias)
    tokens = normalized.split()
    if normalized in GENERIC_ALIASES:
        return False
    if len(tokens) >= 2:
        return True
    if node_family in SAFE_SINGLE_TOKEN_FAMILIES:
        return len(normalized) >= 3
    return stripped_alias.isupper() and 2 <= len(stripped_alias) <= 6


def _degree_by_node(edges: pd.DataFrame) -> dict[str, int]:
    source_counts = edges["source_id"].value_counts()
    target_counts = edges["target_id"].value_counts()
    combined = source_counts.add(target_counts, fill_value=0).astype(int)
    return {str(key): int(value) for key, value in combined.items()}


def _company_like_nodes(edges: pd.DataFrame) -> set[str]:
    company_properties = {"P452", "P355", "P749", "P1830"}
    company_sources = set(edges.loc[edges["property_id"].isin(company_properties), "source_id"].astype(str))
    corporate_targets = set(edges.loc[edges["property_id"].isin({"P355", "P749", "P1830"}), "target_id"].astype(str))
    return company_sources | corporate_targets


def _catalog_entries(catalog: pd.DataFrame) -> list[CatalogEntry]:
    entries = [
        CatalogEntry(
            node_id=str(row.node_id),
            entity_label=str(row.entity_label),
            alias_text=str(row.alias_text),
            alias_norm=str(row.alias_norm),
            alias_source=str(row.alias_source),
            base_confidence=float(row.base_confidence),
            node_type=str(row.node_type),
            node_family=str(row.node_family),
            is_seed=bool(row.is_seed),
            is_company_like=bool(row.is_company_like),
            graph_degree=int(row.graph_degree),
            alias_priority=int(row.alias_priority),
            requires_context=bool(row.requires_context),
            source=str(row.source),
        )
        for row in catalog.itertuples(index=False)
    ]
    return sorted(
        entries,
        key=lambda item: (-item.alias_priority, -len(item.alias_norm), -item.base_confidence, item.alias_norm),
    )


def _find_alias_occurrences(text_norm: str, alias_norm: str) -> Iterable[tuple[int, int]]:
    pattern = re.compile(rf"(?<![a-z0-9]){re.escape(alias_norm)}(?![a-z0-9])")
    for match in pattern.finditer(text_norm):
        yield match.start(), match.end()


# Single-token aliases whose normalized form falls in this set are rejected
# unconditionally. The list is a conservative set of common English
# stopwords / fragments that occasionally surface as Wikidata entity labels
# through low-quality corpus resolution. Keeping it short avoids accidentally
# rejecting legitimate single-token brands ("Boeing", "Shell").
SINGLE_TOKEN_ALIAS_STOPWORDS_BYPASS = {
    "will", "would", "should", "could", "despite", "however", "although",
    "after", "before", "while", "during", "between", "without", "within",
    "since", "throughout", "across", "against",
    "series", "street", "investment", "federation", "republic", "kingdom",
    "industry", "sector", "company", "concept", "category", "group",
    "trust", "access", "freedom", "peace", "march", "banner",
    "the", "of", "and", "for", "in", "on", "at", "by", "to", "as", "is",
    "us", "uk", "eu",
}


def _score_match(entry: CatalogEntry, text_norm: str) -> tuple[float, str]:
    """Score a single catalog entry against an article's normalized text.

    Domain-agnostic scorer. ``requires_context`` (per-alias), the
    single-token stopword guard, and the short-manual-alias guard are the
    only hard filters; family context still contributes a positive bonus
    when present but never rejects a candidate.
    """

    confidence = entry.base_confidence
    reasons = [entry.alias_source, entry.node_family]
    has_company_family_context = _has_family_context(text_norm, "company")

    if entry.requires_context and not _has_family_context(text_norm, entry.node_family):
        return 0.0, "requires_context"

    if (
        len(entry.alias_norm.split()) == 1
        and entry.alias_norm in SINGLE_TOKEN_ALIAS_STOPWORDS_BYPASS
    ):
        return 0.0, "single_token_alias_stopword"

    if (
        entry.alias_source == "manual"
        and not entry.is_seed
        and len(entry.alias_norm.split()) == 1
        and len(entry.alias_norm) <= 4
        and not _has_family_context(text_norm, entry.node_family)
    ):
        return 0.0, "short_manual_alias_requires_context"

    if entry.is_seed:
        confidence += 0.03
        reasons.append("seed_entity")
    if entry.is_company_like and has_company_family_context:
        confidence += 0.02
        reasons.append("financial_context")
    if entry.node_family != "company" and _has_family_context(text_norm, entry.node_family):
        confidence += 0.03
        reasons.append("family_context")
    if len(entry.alias_norm.split()) >= 2:
        confidence += 0.02
        reasons.append("multi_token_alias")
    if entry.alias_priority >= 100:
        confidence += 0.01
        reasons.append("high_priority_alias")

    return min(confidence, 1.0), "+".join(reasons)


def _has_family_context(text_norm: str, node_family: str) -> bool:
    tokens = set(text_norm.split())
    family_terms = FAMILY_CONTEXT_TERMS.get(node_family, set())
    return bool(tokens & family_terms)


def _resolve_ambiguous_aliases(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.copy()
    dataframe["span_key"] = dataframe.apply(
        lambda row: (
            row["article_id"],
            row["start_char_norm"],
            row["end_char_norm"],
            row["matched_text_norm"],
        ),
        axis=1,
    )
    dataframe["candidate_count"] = dataframe.groupby("span_key")["node_id"].transform("nunique")
    dataframe = dataframe.sort_values(
        by=["span_key", "confidence", "entity_label"],
        ascending=[True, False, True],
    )
    deduped = dataframe.drop_duplicates(subset=["span_key"], keep="first")
    return deduped.drop(columns=["span_key"]).reset_index(drop=True)
