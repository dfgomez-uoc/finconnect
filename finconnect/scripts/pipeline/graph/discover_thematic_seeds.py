#!/usr/bin/env python3
"""Discover thematic seed QIDs automatically and corpus-validated.

Two-stage discovery, no hardcoded QIDs:

  Stage 1 (industry SPARQL).
    For each theme, look up its industry/instance-type QID via
    wbsearchentities (no QID literals in code), then SPARQL Wikidata
    for all companies whose `industry` (P452) or `instance of` (P31)
    matches that QID. Up to N candidates per theme.

  Stage 2 (corpus validation).
    For each candidate company, check whether its label or any
    Wikidata alias actually appears in the normalized corpus. Keep
    only the ones that do — these are companies the linker has a
    chance of resolving once they exist as graph nodes.

Optionally also retains theme-filtered surface candidates from the
existing discover_corpus_entities heuristic, restricted to multi-word
phrases that look corporate (>=2 tokens or known suffix). These are
resolved via wbsearchentities and unioned with the SPARQL hits.

Outputs a CSV with one row per (theme, qid) and a JSON log with
per-theme counts and the resolved industry QIDs.
"""
from __future__ import annotations

import argparse
import io
import csv as _csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.corpus_first import (  # noqa: E402
    discover_corpus_entities,
    search_wikidata_entities,
)
from finconnect.graph.wikidata import fetch_wikidata_csv  # noqa: E402
from finconnect.pipeline_defaults import NORMALIZED_CORPUS_CSV  # noqa: E402


CORPUS_FIRST_NODES = "data/grafo/nodes.csv"
DEFAULT_OUTPUT_DIR = "data/grafo/seeds"
SPARQL_LIMIT_PER_INDUSTRY = 250
WIKIDATA_SEARCH_LIMIT = 5
INTER_QUERY_PAUSE_SECONDS = 1.0
MIN_THEME_ARTICLES = 30
HEURISTIC_TOP_N = 60
HEURISTIC_MIN_TOKENS = 2

# Suffixes used to recognize a phrase as corporate-shaped (heuristic input).
# This is intentionally broader than the structural-suffix set below.
CORPORATE_SUFFIX_TOKENS = {
    "inc", "corp", "corporation", "company", "co", "ltd", "limited",
    "group", "holdings", "holding", "bank", "bancorp", "airlines",
    "airways", "industries", "motors", "energy", "petroleum", "oil",
    "communications", "pictures", "studios", "capital", "partners",
    "ag", "sa", "se", "nv", "plc", "hldgs",
}

# Strictly structural suffixes that may be safely stripped from a primary
# label without losing the brand identity. Industry words like ``Bank``,
# ``Energy``, ``Oil``, ``Motors``, ``Airlines`` are intentionally NOT here:
# stripping them turns ``One Bank PLC`` into ``One`` and floods the corpus
# probe with false matches.
STRUCTURAL_SUFFIX_TOKENS = {
    "inc", "inc.", "incorporated",
    "corp", "corp.", "corporation",
    "co", "co.", "company",
    "ltd", "ltd.", "limited",
    "plc", "ag", "sa", "se", "nv", "gmbh",
    "group", "holdings", "holding", "hldgs",
}

# Each theme declares one or more `industry_queries`, free-text
# phrases used to look up the industry or instance-type QID via
# wbsearchentities. The `property` field selects whether the SPARQL
# filter pivots on `industry` (P452) or `instance of` (P31).
THEMES: list[dict] = [
    {
        "theme_id": "geopolitics_oil_iran",
        "category": "geopolitics_oil",
        "seed_terms": ["iran", "hormuz", "oil", "crude", "opec"],
        "industry_queries": [
            {"q": "petroleum industry", "property": "P452"},
            {"q": "oil and gas industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "geopolitics_middle_east_energy",
        "category": "geopolitics_oil",
        "seed_terms": ["israel", "iran", "gas", "energy", "market"],
        "industry_queries": [
            {"q": "petroleum industry", "property": "P452"},
            {"q": "natural gas industry", "property": "P452"},
            {"q": "energy industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "defense_spending",
        "category": "defense",
        "seed_terms": ["defense", "military", "nato", "weapons", "contract"],
        "industry_queries": [
            {"q": "arms industry", "property": "P452"},
            {"q": "defense industry", "property": "P452"},
            {"q": "aerospace industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "renewables_policy",
        "category": "renewables",
        "seed_terms": ["renewable", "wind", "solar", "subsidy", "ira"],
        "industry_queries": [
            {"q": "renewable energy industry", "property": "P452"},
            {"q": "solar power industry", "property": "P452"},
            {"q": "wind power industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "airlines_fuel_cost",
        "category": "airlines",
        "seed_terms": ["jet fuel", "fuel surcharge", "airline", "oil price"],
        "industry_queries": [
            {"q": "airline", "property": "P31"},
        ],
    },
    {
        "theme_id": "tourism_geopolitical_risk",
        "category": "tourism",
        "seed_terms": ["tourism", "travel", "hotel", "vacation", "advisory"],
        "industry_queries": [
            {"q": "hotel chain", "property": "P31"},
            {"q": "travel agency", "property": "P31"},
        ],
    },
    {
        "theme_id": "tariffs_china_tech",
        "category": "tariffs_trade",
        "seed_terms": ["tariff", "trump", "china", "import", "duty"],
        "industry_queries": [
            {"q": "consumer electronics industry", "property": "P452"},
            {"q": "semiconductor industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "tariffs_eu_china_auto",
        "category": "tariffs_trade",
        "seed_terms": ["eu tariff", "china auto", "trade", "ev"],
        "industry_queries": [
            {"q": "automotive industry", "property": "P452"},
            {"q": "automobile manufacturer", "property": "P31"},
        ],
    },
    {
        "theme_id": "ai_compute_capex",
        "category": "ai_infrastructure",
        "seed_terms": ["ai", "data center", "capex", "gpu", "hyperscaler"],
        "industry_queries": [
            {"q": "cloud computing", "property": "P452"},
            {"q": "data center", "property": "P31"},
            {"q": "artificial intelligence industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "ai_partnerships_funding",
        "category": "ai_infrastructure",
        "seed_terms": ["openai", "anthropic", "partnership", "ai model", "funding"],
        "industry_queries": [
            {"q": "artificial intelligence industry", "property": "P452"},
            {"q": "artificial intelligence company", "property": "P31"},
        ],
    },
    {
        "theme_id": "banking_rate_policy",
        "category": "banking",
        "seed_terms": ["fed", "rate", "bank", "earnings", "monetary policy"],
        "industry_queries": [
            {"q": "investment bank", "property": "P31"},
            {"q": "commercial bank", "property": "P31"},
            {"q": "bank", "property": "P31"},
            {"q": "financial services industry", "property": "P452"},
        ],
    },
    {
        "theme_id": "industrials_steel_demand",
        "category": "industrials_metals",
        "seed_terms": ["steel", "metals", "industrial", "infrastructure"],
        "industry_queries": [
            {"q": "steel industry", "property": "P452"},
            {"q": "mining industry", "property": "P452"},
            {"q": "metallurgy", "property": "P452"},
        ],
    },
]


WDQS_ENDPOINT = "https://query.wikidata.org/sparql"


def _theme_term_regex(seed_terms: list[str]) -> re.Pattern:
    parts = [re.escape(t.strip()).replace(r"\ ", r"\s+") for t in seed_terms if t.strip()]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


def _corpus_blob(row: pd.Series) -> str:
    parts = []
    for col in ("title", "summary", "body"):
        val = row.get(col)
        if isinstance(val, str):
            parts.append(val)
    return " \n ".join(parts)


def _strip_structural_suffix(label: str) -> str:
    """Strip only structural corporate suffixes (Inc, Corp, PLC…). Industry
    words (Bank, Energy, Motors…) are preserved because they are part of
    the brand."""

    pattern = re.compile(
        r"\s*[, ]+(?:" + "|".join(re.escape(s) for s in STRUCTURAL_SUFFIX_TOKENS) + r")\s*$",
        re.IGNORECASE,
    )
    while True:
        new = pattern.sub("", label).strip()
        if new == label:
            return new
        label = new


def _looks_corporate(surface: str) -> bool:
    tokens = surface.split()
    if not tokens:
        return False
    if len(tokens) >= HEURISTIC_MIN_TOKENS:
        return True
    last_norm = tokens[-1].lower().strip(".,;:")
    return last_norm in CORPORATE_SUFFIX_TOKENS


def resolve_industry_qid(query_text: str) -> tuple[str, str] | None:
    results = search_wikidata_entities(query_text, limit=5)
    if not results:
        return None
    # Prefer results whose description mentions industry/sector/business/economy.
    hint_words = ("industry", "sector", "economic", "branch", "business")
    for result in results:
        desc = (result.description or "").lower()
        if any(w in desc for w in hint_words):
            return result.qid, result.label
    # Otherwise return the top result; the SPARQL filter will simply not return
    # rows for non-industry QIDs, which is harmless.
    return results[0].qid, results[0].label


def fetch_industry_companies(
    industry_qid: str, property_id: str, limit: int = SPARQL_LIMIT_PER_INDUSTRY
) -> list[dict]:
    # We also pull the entity description so the Python side can reject
    # taxonomy/concept entries (``Generator``, ``Airline``, ``David``,
    # ``industry sector``) that share an industry/instance-of edge with the
    # target QID but are not themselves operating companies.
    sparql = f"""
SELECT DISTINCT ?company ?companyLabel ?companyDescription ?alias WHERE {{
  ?company wdt:{property_id} wd:{industry_qid} .
  OPTIONAL {{ ?company skos:altLabel ?alias . FILTER(LANG(?alias) = "en") }}
  SERVICE wikibase:label {{
    bd:serviceParam wikibase:language "en".
    ?company rdfs:label ?companyLabel .
    ?company schema:description ?companyDescription .
  }}
}}
LIMIT {limit}
""".strip()
    rows = fetch_wikidata_csv(sparql)
    grouped: dict[str, dict] = {}
    for row in rows:
        company_iri = row.get("company", "")
        if not company_iri:
            continue
        qid = company_iri.rsplit("/", 1)[-1]
        if not qid.startswith("Q"):
            continue
        label = row.get("companyLabel") or qid
        description = row.get("companyDescription", "") or ""
        alias = row.get("alias") or ""
        record = grouped.setdefault(
            qid,
            {"qid": qid, "label": label, "description": description, "aliases": set()},
        )
        if alias:
            record["aliases"].add(alias)
    return [
        {
            "qid": v["qid"],
            "label": v["label"],
            "description": v["description"],
            "aliases": sorted(v["aliases"]),
        }
        for v in grouped.values()
    ]


# Phrases in the Wikidata description that strongly indicate a TAXONOMY or
# CONCEPT entry rather than an operating company.
DESCRIPTION_REJECT_HINTS = (
    "type of",
    "kind of",
    "category of",
    "industry sector",
    "sector of the economy",
    "section in classification",
    "economic activity",
    "branch of",
    "concept of",
    "given name",
    "family name",
    "surname",
    "first name",
    "biblical figure",
    "fictional",
    "musical group",
    "village in",
    "town in",
    "city in",
    "river in",
    "mountain",
    "wikimedia disambiguation page",
    "wikimedia category",
    "wikimedia list",
    "factory in kiev",
    "factory in kyiv",
    "1923-1943",
    "1910-1959",
    "1921-1967",
    "former",  # broad: defunct historical companies less useful as seeds
)


def _description_looks_like_concept(description: str) -> bool:
    if not description:
        return False
    desc = description.lower()
    return any(hint in desc for hint in DESCRIPTION_REJECT_HINTS)


# Single-token aliases that match common English words or generic
# corporate descriptors trigger massive false positives ("First",
# "National", "Standard", "Capital"…). They are only accepted when
# combined with another token in the same alias.
ALIAS_STOPWORDS_SINGLE_TOKEN = {
    # generic corporate qualifiers
    "first", "second", "third", "national", "international", "global",
    "standard", "general", "premier", "prime", "capital", "central",
    "access", "trust", "equity", "freedom", "peace", "march", "banner",
    "united", "republic", "kingdom", "imperial", "royal", "federal",
    "alliance", "partners", "holdings", "industries",
    # nationalities / demonyms
    "american", "european", "asian", "british", "english", "french",
    "german", "italian", "spanish", "japanese", "chinese", "indian",
    "korean", "russian", "turkish", "iranian", "israeli", "saudi",
    "thai", "indonesian", "vietnamese", "filipino", "polish", "ukrainian",
    "swiss", "swedish", "norwegian", "danish", "dutch", "belgian",
    # directional / cardinal adjectives
    "southern", "northern", "eastern", "western", "atlantic", "pacific",
    "continental", "transatlantic", "transpacific", "midwest",
    # generic-noun names of utilities/instruments wrongly tagged as companies
    "pursuit", "generator", "airline", "utility", "supply", "naval",
    "investment", "retail", "wholesale", "consumer", "commercial",
    "renewable", "industrial", "primary", "secondary", "tertiary",
    "platform", "service", "services", "production", "manufacturing",
    "distribution", "logistics", "transport", "transportation",
    # common given names that surface as single-word company labels
    "david", "john", "mary", "michael", "james", "robert", "william",
    "richard", "joseph", "thomas", "charles", "daniel", "matthew",
    "anthony", "donald", "mark", "paul", "andrew", "george",
    "edward", "stephen", "kevin", "brian", "frank", "henry", "victor",
    # color and other generic adjectives
    "green", "red", "blue", "white", "black", "silver", "golden", "iron",
    # industry-suffix words (NOT stripped, but are bad standalone aliases)
    "petrol", "petroleum", "energy", "oil", "gas", "bank", "banking",
    "communications", "technologies", "systems", "solutions",
    "motors", "airlines", "airways", "pictures", "studios",
    # functional words
    "the", "of", "and", "for", "in", "on", "at", "by", "to",
    "company", "corporation", "limited", "incorporated", "group",
    "co", "inc", "ltd",
}

# Single-word aliases shorter than this are rejected outright.
ALIAS_MIN_SINGLE_TOKEN_LEN = 5


def _alias_priority(alias: str, primary_label: str, primary_label_stripped: str) -> int:
    """Lower is better.

    - 0: alias is the primary label, or the primary label minus a structural
      suffix (Inc/Corp/PLC). Even a single-token result is accepted here, but
      it must not collapse into a generic stopword (e.g. ``One Bank PLC`` does
      NOT become ``One`` because ``Bank`` is not a structural suffix; ``Bank
      of America`` stays multi-token).
    - 1: well-formed multi-token altLabel (no all-stopword phrases).
    - 2: single-token altLabel that is also a token of the primary label
      (e.g. ``Chevron`` for ``Chevron Corporation``).
    - 999: reject.
    """

    alias_lower = alias.lower().strip(".,;:")
    tokens = alias.split()
    is_single_token = len(tokens) == 1

    # Reject single-token aliases that are stopwords or too short.
    if is_single_token:
        if len(alias) < ALIAS_MIN_SINGLE_TOKEN_LEN:
            return 999
        if alias_lower in ALIAS_STOPWORDS_SINGLE_TOKEN:
            return 999

    if alias == primary_label:
        return 0
    if alias and primary_label_stripped and alias == primary_label_stripped:
        return 0
    if len(tokens) >= 2:
        if all(t.lower().strip(".,;:") in ALIAS_STOPWORDS_SINGLE_TOKEN for t in tokens):
            return 999
        return 1
    primary_tokens = {t.lower().strip(".,;:") for t in primary_label.split()}
    if alias_lower in primary_tokens:
        return 2
    return 999


def validate_seed_against_corpus(
    candidate: dict, corpus_blob: pd.Series
) -> dict | None:
    primary_label = (candidate.get("label") or "").strip()
    raw_aliases: set[str] = set()
    if primary_label:
        raw_aliases.add(primary_label)
    for alias in candidate.get("aliases", []) or []:
        if isinstance(alias, str):
            stripped = alias.strip()
            if stripped:
                raw_aliases.add(stripped)

    primary_label_stripped = _strip_structural_suffix(primary_label) if primary_label else ""

    expanded: set[str] = set(raw_aliases)
    for alias in raw_aliases:
        stripped = _strip_structural_suffix(alias)
        if stripped and stripped != alias and len(stripped) >= 3:
            expanded.add(stripped)

    sorted_aliases = sorted(
        expanded,
        key=lambda a: (_alias_priority(a, primary_label, primary_label_stripped), -len(a), a),
    )

    for alias in sorted_aliases:
        priority = _alias_priority(alias, primary_label, primary_label_stripped)
        if priority >= 999:
            continue
        pattern = rf"\b{re.escape(alias)}\b"
        try:
            count = int(corpus_blob.str.contains(pattern, regex=True, na=False, case=False).sum())
        except re.error:
            continue
        if count > 0:
            return {
                "qid": candidate["qid"],
                "label": primary_label or candidate["qid"],
                "matched_alias": alias,
                "corpus_match_count": count,
                "discovery_method": "industry_sparql",
                "alias_priority": priority,
            }
    return None


def discover_via_industry(
    theme: dict, corpus_blob: pd.Series, log: dict
) -> list[dict]:
    accepted: list[dict] = []
    industry_log: list[dict] = []
    for query in theme.get("industry_queries", []):
        try:
            resolution = resolve_industry_qid(query["q"])
        except Exception as exc:  # network/api errors
            industry_log.append(
                {"query": query["q"], "property": query["property"], "error": str(exc)}
            )
            continue
        if resolution is None:
            industry_log.append(
                {"query": query["q"], "property": query["property"], "industry_qid": None}
            )
            continue
        industry_qid, industry_label = resolution
        try:
            candidates = fetch_industry_companies(industry_qid, query["property"])
        except Exception as exc:
            industry_log.append(
                {
                    "query": query["q"],
                    "property": query["property"],
                    "industry_qid": industry_qid,
                    "industry_label": industry_label,
                    "error": str(exc),
                }
            )
            continue
        kept_for_query = 0
        for candidate in candidates:
            if _description_looks_like_concept(candidate.get("description", "")):
                continue
            validated = validate_seed_against_corpus(candidate, corpus_blob)
            if validated is None:
                continue
            validated["industry_qid"] = industry_qid
            validated["industry_label"] = industry_label
            validated["industry_property"] = query["property"]
            validated["industry_search_query"] = query["q"]
            validated["wikidata_description"] = candidate.get("description", "")
            accepted.append(validated)
            kept_for_query += 1
        industry_log.append(
            {
                "query": query["q"],
                "property": query["property"],
                "industry_qid": industry_qid,
                "industry_label": industry_label,
                "candidates_total": len(candidates),
                "kept_after_corpus_validation": kept_for_query,
            }
        )
        time.sleep(INTER_QUERY_PAUSE_SECONDS)
    log["industry_resolutions"] = industry_log
    return accepted


def discover_via_heuristic(
    theme: dict, corpus: pd.DataFrame, existing_nodes: pd.DataFrame | None
) -> list[dict]:
    """Fallback: theme-filtered corpus heuristic, restricted to corporate-shaped surfaces."""

    regex = _theme_term_regex(theme["seed_terms"])
    blob = corpus.apply(_corpus_blob, axis=1)
    sub = corpus.loc[blob.str.contains(regex, na=False)].reset_index(drop=True)
    if len(sub) < MIN_THEME_ARTICLES:
        return []
    candidates = discover_corpus_entities(sub, top_n=HEURISTIC_TOP_N)
    if candidates.empty:
        return []
    corporate = candidates[
        candidates["entity_canonical_candidate"].apply(_looks_corporate)
    ].reset_index(drop=True)
    if corporate.empty:
        return []
    accepted: list[dict] = []
    for row in corporate.itertuples(index=False):
        canonical = str(row.entity_canonical_candidate)
        try:
            search_results = search_wikidata_entities(canonical, limit=WIKIDATA_SEARCH_LIMIT)
        except Exception:
            continue
        if not search_results:
            continue
        # Pick first result whose description suggests company/business.
        company_hint = ("company", "corporation", "bank", "airline", "manufacturer", "inc.", "energy")
        chosen = None
        for r in search_results:
            desc = (r.description or "").lower()
            if any(h in desc for h in company_hint):
                chosen = r
                break
        if chosen is None:
            continue
        accepted.append(
            {
                "qid": chosen.qid,
                "label": chosen.label,
                "matched_alias": canonical,
                "corpus_match_count": int(getattr(row, "document_frequency", 0) or 0),
                "discovery_method": "heuristic_corpus",
                "industry_qid": None,
                "industry_label": None,
                "industry_property": None,
                "industry_search_query": None,
            }
        )
        time.sleep(0.3)
    return accepted


def discover_for_theme(
    corpus: pd.DataFrame,
    corpus_blob: pd.Series,
    existing_nodes: pd.DataFrame | None,
    theme: dict,
    *,
    use_heuristic_fallback: bool = True,
) -> dict:
    log: dict = {
        "theme_id": theme["theme_id"],
        "category": theme["category"],
        "seed_terms": theme["seed_terms"],
    }
    matching_count = int(corpus_blob.str.contains(_theme_term_regex(theme["seed_terms"]), na=False).sum())
    log["matching_articles"] = matching_count

    industry_seeds = discover_via_industry(theme, corpus_blob, log)
    log["industry_seeds_kept"] = len(industry_seeds)

    heuristic_seeds: list[dict] = []
    if use_heuristic_fallback:
        heuristic_seeds = discover_via_heuristic(theme, corpus, existing_nodes)
        log["heuristic_seeds_kept"] = len(heuristic_seeds)
    else:
        log["heuristic_seeds_kept"] = 0

    by_qid: dict[str, dict] = {}
    for seed in industry_seeds + heuristic_seeds:
        existing_seed = by_qid.get(seed["qid"])
        if existing_seed is None or seed["corpus_match_count"] > existing_seed["corpus_match_count"]:
            by_qid[seed["qid"]] = seed
    log["unique_seeds"] = len(by_qid)
    log["seeds"] = sorted(by_qid.values(), key=lambda s: -s["corpus_match_count"])
    return log


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=NORMALIZED_CORPUS_CSV)
    parser.add_argument("--existing-nodes", default=CORPUS_FIRST_NODES)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--no-heuristic-fallback",
        action="store_true",
        help="Skip the heuristic corpus surface scan; only use industry SPARQL.",
    )
    parser.add_argument(
        "--themes",
        nargs="*",
        default=None,
        help="Restrict to a subset of theme_ids (default: all).",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    corpus = pd.read_csv(Path(args.corpus))
    corpus_blob = corpus.apply(_corpus_blob, axis=1)
    existing_nodes = (
        pd.read_csv(Path(args.existing_nodes))
        if Path(args.existing_nodes).exists()
        else None
    )

    selected_themes = (
        [t for t in THEMES if t["theme_id"] in set(args.themes)]
        if args.themes
        else THEMES
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    full_log: list[dict] = []
    seed_rows: list[dict] = []
    for index, theme in enumerate(selected_themes):
        print(f"[{index + 1}/{len(selected_themes)}] {theme['theme_id']}", flush=True)
        record = discover_for_theme(
            corpus,
            corpus_blob,
            existing_nodes,
            theme,
            use_heuristic_fallback=not args.no_heuristic_fallback,
        )
        full_log.append(record)
        for seed in record["seeds"]:
            seed_rows.append(
                {
                    "theme_id": record["theme_id"],
                    "category": record["category"],
                    **seed,
                }
            )
        print(
            f"   arts={record['matching_articles']:>4}  "
            f"industry={record['industry_seeds_kept']:>3}  "
            f"heuristic={record['heuristic_seeds_kept']:>3}  "
            f"unique={record['unique_seeds']:>3}",
            flush=True,
        )

    seeds_df = pd.DataFrame.from_records(seed_rows)
    if seeds_df.empty:
        seeds_df = pd.DataFrame(
            columns=[
                "theme_id",
                "category",
                "qid",
                "label",
                "matched_alias",
                "corpus_match_count",
                "discovery_method",
                "alias_priority",
                "industry_qid",
                "industry_label",
                "industry_property",
                "industry_search_query",
            ]
        )
    seeds_csv = output_dir / "thematic_seeds.csv"
    seeds_df.to_csv(seeds_csv, index=False)

    log_path = output_dir / "thematic_seed_discovery_log.json"
    log_path.write_text(
        json.dumps(
            {
                "config": {
                    "min_theme_articles": MIN_THEME_ARTICLES,
                    "sparql_limit_per_industry": SPARQL_LIMIT_PER_INDUSTRY,
                    "heuristic_top_n": HEURISTIC_TOP_N,
                    "heuristic_fallback_enabled": not args.no_heuristic_fallback,
                    "existing_nodes_path": args.existing_nodes,
                },
                "themes": full_log,
                "unique_seed_qids": sorted(set(seeds_df["qid"])) if not seeds_df.empty else [],
                "unique_seed_count": int(seeds_df["qid"].nunique()) if not seeds_df.empty else 0,
            },
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nWrote {len(seeds_df)} seed rows -> {seeds_csv}")
    print(f"Unique QIDs: {seeds_df['qid'].nunique() if not seeds_df.empty else 0}")
    print(f"Log -> {log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
