"""Wikidata subgraph extraction helpers for FinConnect.

The graph pipeline is split in two stages:

1. fetch or load a flat SPARQL result table,
2. normalize it into `nodes.csv` and `edges.csv`.

This keeps network access, raw evidence, and graph modeling decoupled so the
same normalization can be reused whether the data comes from a live query or a
previous CSV export.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote
from urllib.request import Request, urlopen
import csv
import io
import json
import re
import time

import pandas as pd


PROPERTY_CATALOG = {
    "P31": "instance of",
    "P127": "owned by",
    "P159": "headquarters location",
    "P169": "chief executive officer",
    "P355": "subsidiary",
    "P452": "industry",
    "P749": "parent organization",
    "P1830": "owner of",
    "P17": "country",
    "P1056": "product or material produced",
    "P306": "regulator",
}

# Anchor superclasses used by the SPARQL-based `node_family` resolver. For each
# coarse family we list the upper-class QIDs that, when reached transitively
# through `wdt:P279*` (subclass of) from a P31 target, identify membership in
# that family. The order in this dict defines the resolution priority used by
# `derive_node_family_from_p31`: first match wins.
ANCHOR_SUPERCLASSES: dict[str, list[str]] = {
    # Order matters: `_resolve_family_from_supers` returns the FIRST family
    # whose anchors intersect with the P279* closure. `company` comes first
    # because most discovered neighbors are organizations whose P279* tree
    # naturally reaches concrete corporate anchors (business / company); the
    # generic `regulation` anchor Q4164871 was promiscuous enough that
    # automobile manufacturers, banks and similar were mis-classified as
    # `regulation` (Wave-D fix).
    "person": ["Q5"],                                            # human
    # Q43229 ("organization") was removed from company anchors: every country
    # / sovereign state reaches it via P279*, so under the company-first order
    # countries were getting classified as `company`. Real corpus companies
    # reach Q4830453 (business) directly, so the anchor set stays effective.
    "company": ["Q4830453", "Q6881511", "Q783794"],             # business, enterprise, company
    "facility": ["Q13226383", "Q3947", "Q1248784"],             # facility, factory, airport
    "geography": ["Q6256", "Q515", "Q3624078", "Q486972", "Q7275"],  # country, city, sovereign state, human settlement, state
    "industry": ["Q268592", "Q161726", "Q8148"],                # industry, multinational, industry sector
    "technology": ["Q35127", "Q116777014", "Q11862829"],        # software, hardware, academic discipline
    "material": ["Q11344", "Q11173", "Q214609"],                # chemical compound, chemical element, alloy
    # Q4164871 ("regulation" as an abstract Wikidata class) was removed from
    # this anchor list: too many real-world entities reach it via P279* and
    # got incorrectly classified as regulations. Real corpus regulations are
    # captured by Q820655 (act of parliament / statute) and Q1156854 (treaty).
    "regulation": ["Q820655", "Q1156854"],                       # statute, treaty
}

WDQS_ENDPOINT = "https://query.wikidata.org/sparql"

# Default pause between consecutive WDQS calls. Wikidata's public endpoint
# enforces fair-use throttling; one second matches the project-wide convention
# already used by `discover_thematic_seeds.py`.
INTER_QUERY_PAUSE_SECONDS = 1.0

# Default location of the JSON cache that maps each P31 target QID to the
# `node_family` resolved via SPARQL `wdt:P279*` lookups. Centralised here so the
# bootstrap script and the runtime resolver agree on a single path.
DEFAULT_P31_FAMILY_CACHE_PATH = (
    Path(__file__).resolve().parents[3].parent
    / "data"
    / "grafo"
    / "cache"
    / "p31_family_resolution.json"
)


def _load_p31_family_cache(cache_path: Path) -> dict[str, str]:
    """Load the P31-target -> family cache, returning an empty dict if missing."""

    if not cache_path.exists():
        return {}
    try:
        with cache_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(data, dict):
        return {}
    # Coerce to str/str so the on-disk schema is always flat.
    return {str(k): str(v) for k, v in data.items() if isinstance(k, str)}


def _save_p31_family_cache(cache_path: Path, cache: dict[str, str]) -> None:
    """Write the cache atomically; never lose existing entries on partial failures."""

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=2, sort_keys=True, ensure_ascii=False)
    tmp_path.replace(cache_path)


def fetch_p279_superclasses(
    qid: str,
    *,
    timeout: int = 60,
    max_retries: int = 3,
) -> set[str]:
    """Return the set of QIDs reachable from `qid` via `wdt:P279*` (transitive subclass)."""

    query = (
        "SELECT ?super WHERE { "
        f"wd:{qid} wdt:P279* ?super . "
        "}"
    )

    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            rows = fetch_wikidata_csv(query, timeout=timeout)
            supers: set[str] = set()
            for row in rows:
                value = row.get("super")
                extracted = _extract_uri_id(value)
                if extracted and extracted.startswith("Q"):
                    supers.add(extracted)
            return supers
        except Exception as exc:  # noqa: BLE001 - tolerate transient WDQS errors
            last_error = exc
            if attempt == max_retries:
                break
            time.sleep(2 * attempt)
    assert last_error is not None
    raise last_error


def _resolve_family_from_supers(supers: set[str]) -> str:
    """Pick the first family whose anchor superclasses intersect `supers`."""

    for family, anchors in ANCHOR_SUPERCLASSES.items():
        if any(anchor in supers for anchor in anchors):
            return family
    return "unknown"


def fetch_p31_for_nodes(
    qids: Iterable[str],
    *,
    batch_size: int = 50,
    timeout: int = 60,
    max_retries: int = 3,
    pause_seconds: float = INTER_QUERY_PAUSE_SECONDS,
) -> dict[str, list[str]]:
    """Fetch `wdt:P31` (instance of) targets for a list of node QIDs in batches.

    Used by the second-pass family resolution: the first SPARQL extraction only
    populates P31 for source nodes (`?empresa`); discovered neighbors that
    appear only as `?valor` end up without P31 and therefore default to
    `node_family=unknown`. This helper closes that gap by issuing a batched
    `VALUES` query that returns `{qid: [P31 target QIDs]}` for offline
    resolution against the existing P279* cache.

    Returns a dict that always contains an entry for each input QID — empty
    list when WDQS returns no P31 statement (e.g., literal nodes or QIDs
    without an `instance of` claim).
    """

    qid_list = [q for q in dict.fromkeys(qids) if isinstance(q, str) and q.startswith("Q")]
    p31_targets: dict[str, list[str]] = {qid: [] for qid in qid_list}
    if not qid_list:
        return p31_targets

    for start in range(0, len(qid_list), batch_size):
        batch = qid_list[start : start + batch_size]
        values_clause = " ".join(f"wd:{q}" for q in batch)
        query = (
            "SELECT ?node ?type WHERE { "
            f"VALUES ?node {{ {values_clause} }} "
            "?node wdt:P31 ?type . "
            "}"
        )

        rows: list[dict[str, str]] = []
        last_error: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                rows = fetch_wikidata_csv(query, timeout=timeout)
                last_error = None
                break
            except Exception as exc:  # noqa: BLE001 - tolerate transient WDQS errors
                last_error = exc
                if attempt == max_retries:
                    break
                time.sleep(2 * attempt)
        if last_error is not None:
            print(
                f"[wikidata] P31 batch {start}-{start + len(batch)} failed after {max_retries} attempts: {last_error}",
                flush=True,
            )

        for row in rows:
            node_id = _extract_uri_id(row.get("node"))
            type_id = _extract_uri_id(row.get("type"))
            if not node_id or not type_id or not type_id.startswith("Q"):
                continue
            if node_id not in p31_targets:
                continue
            if type_id not in p31_targets[node_id]:
                p31_targets[node_id].append(type_id)

        if pause_seconds > 0 and start + batch_size < len(qid_list):
            time.sleep(pause_seconds)

    return p31_targets


def apply_p31_pass(
    nodes: pd.DataFrame,
    *,
    batch_size: int = 50,
    cache_path: Path | None = None,
    pause_seconds: float = INTER_QUERY_PAUSE_SECONDS,
    fetch_missing_families: bool = True,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Run a second-pass P31 resolution over nodes whose `node_family` is unknown.

    Selects entity-type rows whose current `node_family` is missing or equal
    to ``"unknown"``, batches their QIDs through `fetch_p31_for_nodes`, and
    resolves each result against the project-wide P279* taxonomy via
    `derive_node_family_from_p31` (cache-first, write-through).

    The returned DataFrame is a copy of the input with the `node_family`
    column updated in place. The stats dict reports counts useful for
    operational logging and the Wave-D verification table.
    """

    stats = {
        "candidates": 0,
        "p31_returned": 0,
        "resolved": 0,
        "still_unknown": 0,
    }

    if "node_id" not in nodes.columns:
        return nodes.copy(), stats

    updated = nodes.copy()
    if "node_family" not in updated.columns:
        updated["node_family"] = ""

    family_series = updated["node_family"].astype(str).fillna("")
    is_entity = (
        updated["node_type"].astype(str).eq("entity")
        if "node_type" in updated.columns
        else pd.Series([True] * len(updated), index=updated.index)
    )
    needs_resolution = is_entity & family_series.isin({"", "unknown"})
    candidate_qids = [
        qid for qid in updated.loc[needs_resolution, "node_id"].astype(str).tolist()
        if qid.startswith("Q")
    ]
    stats["candidates"] = len(candidate_qids)
    if not candidate_qids:
        return updated, stats

    p31_by_qid = fetch_p31_for_nodes(
        candidate_qids,
        batch_size=batch_size,
        pause_seconds=pause_seconds,
    )
    stats["p31_returned"] = sum(1 for v in p31_by_qid.values() if v)

    resolved_cache_path = (
        cache_path if cache_path is not None else DEFAULT_P31_FAMILY_CACHE_PATH
    )
    family_cache = _load_p31_family_cache(resolved_cache_path)
    initial_cache_size = len(family_cache)

    resolved_families: dict[str, str] = {}
    for qid, targets in p31_by_qid.items():
        if not targets:
            resolved_families[qid] = "unknown"
            continue
        family = derive_node_family_from_p31(
            targets,
            cache_path=resolved_cache_path,
            cache=family_cache,
            fetch_missing=fetch_missing_families,
            pause_seconds=pause_seconds,
        )
        resolved_families[qid] = family or "unknown"

    if fetch_missing_families and len(family_cache) > initial_cache_size:
        try:
            _save_p31_family_cache(resolved_cache_path, family_cache)
        except OSError as exc:
            print(f"[wikidata] failed to persist P31 family cache: {exc}", flush=True)

    qid_to_family = pd.Series(resolved_families)
    target_index = updated.index[needs_resolution & updated["node_id"].astype(str).isin(qid_to_family.index)]
    new_families = updated.loc[target_index, "node_id"].astype(str).map(qid_to_family)
    updated.loc[target_index, "node_family"] = new_families.fillna("unknown")

    stats["resolved"] = int((new_families != "unknown").sum())
    stats["still_unknown"] = int((new_families == "unknown").sum())
    return updated, stats


def derive_node_family_from_p31(
    p31_targets: Iterable[str],
    *,
    cache_path: Path | None = None,
    cache: dict[str, str] | None = None,
    fetch_missing: bool = True,
    pause_seconds: float = INTER_QUERY_PAUSE_SECONDS,
) -> str:
    """Resolve `node_family` for a node given its P31 targets.

    The resolver is cache-first: each P31 target QID is looked up in the JSON
    cache at `cache_path`; on a miss, it issues a SPARQL `wdt:P279*` query and
    persists the result back to the cache (write-through). The first P31 target
    that resolves to a non-`unknown` family wins. When `fetch_missing` is False,
    cache misses are treated as `unknown` (used by tests and offline flows).
    """

    resolved_path = cache_path if cache_path is not None else DEFAULT_P31_FAMILY_CACHE_PATH
    cache_dict: dict[str, str]
    cache_was_provided = cache is not None
    if cache_was_provided:
        cache_dict = cache  # type: ignore[assignment]
    else:
        cache_dict = _load_p31_family_cache(resolved_path)

    targets = [t for t in p31_targets if t]
    cache_dirty = False
    chosen = "unknown"

    for qid in targets:
        family = cache_dict.get(qid)
        if family is None:
            if not fetch_missing:
                continue
            try:
                supers = fetch_p279_superclasses(qid)
            except Exception as exc:  # noqa: BLE001 - log and continue
                print(
                    f"[wikidata] P279* lookup failed for {qid}: {exc}",
                    flush=True,
                )
                continue
            family = _resolve_family_from_supers(supers)
            cache_dict[qid] = family
            cache_dirty = True
            if pause_seconds > 0:
                time.sleep(pause_seconds)

        if family and family != "unknown" and chosen == "unknown":
            chosen = family

    if cache_dirty and not cache_was_provided:
        try:
            _save_p31_family_cache(resolved_path, cache_dict)
        except OSError as exc:
            print(f"[wikidata] failed to persist P31 family cache: {exc}", flush=True)

    return chosen



# Example:
# - "http://www.wikidata.org/entity/Q182477" -> "Q182477"
# - "http://www.wikidata.org/prop/direct/P452" -> "P452"
# We use this to convert full Wikidata URIs into the compact ids used in our
# graph tables (`nodes.csv` and `edges.csv`).
URI_ID_PATTERN = re.compile(r"/(Q\d+|P\d+)$")


@dataclass(frozen=True)
class GraphArtifacts:
    """Container for normalized graph dataframes.

    `frozen=True` makes the dataclass immutable after creation. The intention is
    to treat the pair `(nodes, edges)` as a stable result artifact, not as a
    mutable working object that changes unexpectedly across pipeline steps.
    """

    nodes: pd.DataFrame
    edges: pd.DataFrame


def build_wikidata_sparql_query(
    seed_qids: list[str] | None = None,
    property_ids: list[str] | None = None,
    expansion_mode: str = "seed-neighborhood",
    industry_peer_limit: int = 200,
    industry_min_seed_count: int = 1,
) -> str:
    """Build the SPARQL query used to extract the project subgraph.

    `seed-neighborhood` keeps the original 1-hop extraction around seed
    companies. `industry-peers` also adds companies sharing a seed industry,
    which makes sector expansion reproducible without manually curating peers.
    """

    if not seed_qids:
        raise ValueError(
            "seed_qids is required; pass --seed-qids or set seed_qids in the config "
            "JSON. No fallback list is provided to enforce corpus-first construction."
        )
    selected_seeds = list(seed_qids)
    selected_properties = property_ids or list(PROPERTY_CATALOG.keys())

    # In Wikidata SPARQL:
    # - `wd:Q...` references an entity item, for example wd:Q182477 = Nvidia
    # - `wdt:P...` references a direct property, for example wdt:P452 = industry
    # Here we build the literal lists used in the VALUES clause of the query.
    seeds_clause = " ".join(f"wd:{qid}" for qid in selected_seeds)
    properties_clause = " ".join(f"wdt:{pid}" for pid in selected_properties)

    if expansion_mode == "seed-neighborhood":
        company_block = f"""
  VALUES ?empresa {{ {seeds_clause} }}
  BIND("seed_neighborhood" AS ?expansionMode)
  BIND(?empresa AS ?sourceSeed)
  OPTIONAL {{ ?empresa wdt:P452 ?sourceIndustry . }}
""".rstrip()
    elif expansion_mode == "industry-peers":
        shared_industry_filter = ""
        if industry_min_seed_count > 1:
            shared_industry_filter = f"""
        {{
          SELECT ?sourceIndustry WHERE {{
            VALUES ?seedForIndustry {{ {seeds_clause} }}
            ?seedForIndustry wdt:P452 ?sourceIndustry .
          }}
          GROUP BY ?sourceIndustry
          HAVING(COUNT(DISTINCT ?seedForIndustry) >= {industry_min_seed_count})
        }}
""".rstrip()

        company_block = f"""
  {{
    VALUES ?empresa {{ {seeds_clause} }}
    BIND("seed_neighborhood" AS ?expansionMode)
    BIND(?empresa AS ?sourceSeed)
    OPTIONAL {{ ?empresa wdt:P452 ?sourceIndustry . }}
  }}
  UNION
  {{
    {{
      SELECT DISTINCT ?empresa ?sourceSeed ?sourceIndustry WHERE {{
        VALUES ?sourceSeed {{ {seeds_clause} }}
        ?sourceSeed wdt:P452 ?sourceIndustry .
{shared_industry_filter}
        ?empresa wdt:P452 ?sourceIndustry .
        FILTER(?empresa != ?sourceSeed)
      }}
      ORDER BY ?sourceIndustry ?empresa
      LIMIT {industry_peer_limit}
    }}
    BIND("industry_peer" AS ?expansionMode)
  }}
""".rstrip()
    else:
        raise ValueError(f"Unsupported expansion_mode: {expansion_mode}")

    return f"""
SELECT ?empresa ?empresaLabel ?prop ?propLabel ?valor ?valorLabel ?expansionMode ?sourceSeed ?sourceSeedLabel ?sourceIndustry ?sourceIndustryLabel WHERE {{
{company_block}
  VALUES ?prop {{ {properties_clause} }}
  ?empresa ?prop ?valor .
  # We keep graph labels in English so the graph stays aligned with the
  # English-first corpus, embeddings, and retrieval pipeline used in the MVP.
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
""".strip()


def fetch_wikidata_csv(query: str, *, timeout: int = 60) -> list[dict[str, str]]:
    """Execute a SPARQL query against WDQS and return CSV rows."""

    encoded_query = quote(query, safe="")
    request = Request(
        f"{WDQS_ENDPOINT}?query={encoded_query}",
        headers={
            "Accept": "text/csv",
            "User-Agent": "FinConnectTFM/0.1 (academic project)",
        },
    )

    # `# noqa: S310` suppresses a static-analysis warning about opening URLs
    # directly. In this case the endpoint is intentional and fixed
    # (`query.wikidata.org`), so this network call is part of the trusted
    # extraction pipeline rather than arbitrary user-controlled input.
    with urlopen(request, timeout=timeout) as response:  # noqa: S310 - trusted endpoint
        payload = response.read().decode("utf-8")

    return list(csv.DictReader(io.StringIO(payload)))


def fetch_wikidata_aliases(
    qids: Iterable[str],
    *,
    batch_size: int = 50,
    language: str = "en",
    timeout: int = 90,
    max_retries: int = 3,
) -> dict[str, list[str]]:
    """Fetch English skos:altLabel aliases for the given Wikidata QIDs."""

    import time

    qid_list = [q for q in dict.fromkeys(qids) if q.startswith("Q")]
    aliases: dict[str, list[str]] = {qid: [] for qid in qid_list}
    if not qid_list:
        return aliases

    for start in range(0, len(qid_list), batch_size):
        batch = qid_list[start : start + batch_size]
        values_clause = " ".join(f"wd:{q}" for q in batch)
        query = f"""
SELECT ?entity ?alias WHERE {{
  VALUES ?entity {{ {values_clause} }}
  ?entity skos:altLabel ?alias .
  FILTER(LANG(?alias) = "{language}")
}}
""".strip()

        rows: list[dict[str, str]] = []
        for attempt in range(1, max_retries + 1):
            try:
                rows = fetch_wikidata_csv(query, timeout=timeout)
                break
            except Exception as exc:  # noqa: BLE001 - tolerate transient WDQS errors
                if attempt == max_retries:
                    print(
                        f"[wikidata] aliases batch {start}-{start+len(batch)} failed after {attempt} attempts: {exc}",
                        flush=True,
                    )
                    rows = []
                    break
                time.sleep(2 * attempt)

        for row in rows:
            qid = _extract_uri_id(row.get("entity"))
            alias = (row.get("alias") or "").strip()
            if qid and alias and qid in aliases:
                if alias not in aliases[qid]:
                    aliases[qid].append(alias)
    return aliases


def attach_aliases_to_nodes(
    nodes: pd.DataFrame,
    aliases: dict[str, list[str]],
) -> pd.DataFrame:
    """Persist fetched aliases into the `wikidata_aliases` column (pipe-separated)."""

    updated = nodes.copy()
    if "wikidata_aliases" not in updated.columns:
        updated["wikidata_aliases"] = ""
    updated["wikidata_aliases"] = updated.apply(
        lambda row: "|".join(aliases.get(str(row["node_id"]), []))
        if str(row.get("node_type")) == "entity"
        else row.get("wikidata_aliases", ""),
        axis=1,
    )
    return updated


def load_wikidata_csv(csv_path: Path) -> list[dict[str, str]]:
    """Load a previously exported SPARQL CSV file."""

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _extract_uri_id(value: str | None) -> str | None:
    """Extract QID or PID from a Wikidata URI when present."""

    if not value:
        return None
    match = URI_ID_PATTERN.search(value)
    if match:
        return match.group(1)
    return None


def _normalize_node_id(raw_value: str | None) -> tuple[str | None, str]:
    """Return a stable node id plus its coarse node type."""

    if raw_value is None or raw_value == "":
        return None, "unknown"

    entity_id = _extract_uri_id(raw_value)
    if entity_id:
        if entity_id.startswith("Q"):
            return entity_id, "entity"
        return entity_id, "property"

    literal = str(raw_value).strip()
    return f"literal:{literal}", "literal"


def normalize_wikidata_rows(
    rows: list[dict[str, str]],
    seed_qids: list[str] | None = None,
    *,
    family_cache_path: Path | None = None,
    fetch_missing_families: bool = True,
) -> GraphArtifacts:
    """Transform flat WDQS rows into node and edge tables."""

    if not seed_qids:
        raise ValueError(
            "seed_qids is required; pass --seed-qids or set seed_qids in the config "
            "JSON. No fallback list is provided to enforce corpus-first construction."
        )
    selected_seed_qids = set(seed_qids)
    node_records: dict[str, dict[str, object]] = {}
    edge_records: dict[tuple[str, str, str, str, str, str], dict[str, object]] = {}
    p31_targets_by_source: dict[str, list[str]] = {}

    for row in rows:
        source_uri = row.get("empresa")
        source_label = row.get("empresaLabel") or _extract_uri_id(source_uri) or "unknown"
        property_uri = row.get("prop")
        target_uri = row.get("valor")
        target_label = row.get("valorLabel") or target_uri or "unknown"

        source_id, source_type = _normalize_node_id(source_uri)
        target_id, target_type = _normalize_node_id(target_uri)
        property_id = _extract_uri_id(property_uri)
        raw_property_label = row.get("propLabel")
        property_label = (
            PROPERTY_CATALOG.get(property_id or "")
            or (raw_property_label if raw_property_label and not raw_property_label.startswith("http") else None)
            or property_id
            or "unknown"
        )

        if source_id is None or target_id is None or property_id is None:
            continue

        expansion_mode = row.get("expansionMode") or "unknown"
        source_seed_id = _extract_uri_id(row.get("sourceSeed"))
        source_industry_id = _extract_uri_id(row.get("sourceIndustry"))
        source_industry_label = row.get("sourceIndustryLabel") or None

        node_records[source_id] = {
            "node_id": source_id,
            "label": source_label,
            "node_type": source_type,
            "is_seed": source_id in selected_seed_qids,
            "source_system": "wikidata",
        }
        node_records[target_id] = {
            "node_id": target_id,
            "label": target_label,
            "node_type": target_type,
            "is_seed": target_id in selected_seed_qids,
            "source_system": "wikidata",
        }

        if property_id == "P31" and target_type == "entity":
            p31_targets_by_source.setdefault(source_id, []).append(target_id)

        edge_key = (
            source_id,
            property_id,
            target_id,
            expansion_mode,
            source_seed_id or "",
            source_industry_id or "",
        )
        edge_records[edge_key] = {
            "source_id": source_id,
            "source_label": source_label,
            "property_id": property_id,
            "property_label": property_label,
            "target_id": target_id,
            "target_label": target_label,
            "target_type": target_type,
            "source_system": "wikidata",
            "expansion_mode": expansion_mode,
            "source_seed_id": source_seed_id,
            "source_industry_id": source_industry_id,
            "source_industry_label": source_industry_label,
        }

    resolved_cache_path = (
        family_cache_path if family_cache_path is not None else DEFAULT_P31_FAMILY_CACHE_PATH
    )
    family_cache = _load_p31_family_cache(resolved_cache_path)
    initial_cache_size = len(family_cache)

    for source_id, p31_targets in p31_targets_by_source.items():
        record = node_records.get(source_id)
        if record is not None:
            record["node_family"] = derive_node_family_from_p31(
                p31_targets,
                cache_path=resolved_cache_path,
                cache=family_cache,
                fetch_missing=fetch_missing_families,
            )

    if fetch_missing_families and len(family_cache) > initial_cache_size:
        try:
            _save_p31_family_cache(resolved_cache_path, family_cache)
        except OSError as exc:
            print(f"[wikidata] failed to persist P31 family cache: {exc}", flush=True)

    for record in node_records.values():
        record.setdefault("node_family", "unknown" if record["node_type"] == "entity" else "")
        record.setdefault("wikidata_aliases", "")

    nodes = pd.DataFrame.from_records(list(node_records.values())).sort_values(
        by=["is_seed", "node_type", "label"],
        ascending=[False, True, True],
    )
    edges = pd.DataFrame.from_records(list(edge_records.values())).sort_values(
        by=["source_label", "property_id", "target_label"]
    )
    return GraphArtifacts(nodes=nodes.reset_index(drop=True), edges=edges.reset_index(drop=True))


def write_graph_artifacts(artifacts: GraphArtifacts, output_dir: Path) -> dict[str, str]:
    """Write normalized graph tables to disk."""

    output_dir.mkdir(parents=True, exist_ok=True)
    nodes_path = output_dir / "nodes.csv"
    edges_path = output_dir / "edges.csv"

    artifacts.nodes.to_csv(nodes_path, index=False)
    artifacts.edges.to_csv(edges_path, index=False)

    return {
        "nodes": str(nodes_path),
        "edges": str(edges_path),
    }


def write_raw_wikidata_rows(rows: list[dict[str, str]], output_path: Path) -> str:
    """Persist raw SPARQL rows for reproducibility."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        fieldnames = ["empresa", "empresaLabel", "prop", "propLabel", "valor", "valorLabel"]
    else:
        fieldnames = list(rows[0].keys())

    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return str(output_path)
