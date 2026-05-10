#!/usr/bin/env python3
"""Exploratory analysis of the multi-sector FinConnect corpus.

Produces an anchor report used to anchor the benchmark redesign.

The script reads the normalized corpus, the per-article entity links, and the
graph nodes/edges, and writes:

- ``data/conjunto_evaluacion/corpus_composition.md`` — human-readable report.
- ``data/conjunto_evaluacion/corpus_composition.json`` — structured payload
  consumed by Phase 2.1 (benchmark draft).

Sectors are derived from the ``raw_payload_path`` filename (each ingestion
batch is a topical query). The mapping below is intentionally explicit: any
unknown payload basename is bucketed as ``other`` and surfaced in the report
so the user can extend the mapping before Phase 2.1.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Iterable

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]

NORMALIZED_CORPUS_CSV = REPO_ROOT / "data" / "noticias" / "procesadas" / "noticias_normalizadas.csv"
ARTICLE_ENTITIES_CSV = REPO_ROOT / "data" / "noticias" / "procesadas" / "article_entities.csv"
NODES_CSV = REPO_ROOT / "data" / "grafo" / "nodes.csv"
EDGES_CSV = REPO_ROOT / "data" / "grafo" / "edges.csv"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "conjunto_evaluacion"

LOW_DENSITY_THRESHOLD = 30
CROSS_PAIR_MIN_ARTICLES = 5
MULTIHOP_MIN_ARTICLES = 3
TOP_ENTITIES_PER_SECTOR = 20
ANCHOR_SAMPLE_SIZE = 8


# Mapping from payload-basename (filename without extension) → sector key.
# Any basename absent from this dict is bucketed under ``other`` and surfaced
# in the report so the user can extend the mapping if needed.
PAYLOAD_TO_SECTOR: dict[str, str] = {
    # --- semi_ai ---
    "ai_datacenter_capex": "semi_ai",
    "guardian_ai_datacenter_capex": "semi_ai",
    "semiconductors_supply_chain": "semi_ai",
    "guardian_semiconductors_supply_chain": "semi_ai",
    "china_export_controls_chips": "semi_ai",
    "foundry_equipment_export_controls": "semi_ai",
    "guardian_taiwan_export_controls": "semi_ai",
    "taiwan_geopolitical_risk": "semi_ai",
    "hbm_memory_supply": "semi_ai",
    "device_supply_chain_components": "semi_ai",
    "nasdaq_ai": "semi_ai",
    "nasdaq_technology": "semi_ai",
    "cnbc_technology": "semi_ai",
    # --- oil_energy ---
    "oil_majors_earnings": "oil_energy",
    "oil_geopolitics_supply": "oil_energy",
    "guardian_oil_energy": "oil_energy",
    "renewables_transition": "oil_energy",
    "oilprice_news": "oil_energy",
    # --- banking_finance ---
    "banking_majors_results": "banking_finance",
    "banking_rates_policy": "banking_finance",
    "banking_regulation": "banking_finance",
    "guardian_banking_finance": "banking_finance",
    "macro_rates_market_risk": "banking_finance",
    "portfolio_bigtech_finance": "banking_finance",
    "banking_dive": "banking_finance",
    "cnbc_finance": "banking_finance",
    "cnbc_markets": "banking_finance",
    "marketwatch_market_pulse": "banking_finance",
    "marketwatch_top_stories": "banking_finance",
    "nasdaq_markets": "banking_finance",
    "nasdaq_stocks": "banking_finance",
    "bbc_business": "banking_finance",
    "theguardian_business": "banking_finance",
    # --- pharma_healthcare ---
    "pharma_majors_pipeline": "pharma_healthcare",
    "pharma_regulation_policy": "pharma_healthcare",
    "guardian_pharma_healthcare": "pharma_healthcare",
    "fiercebiotech_news": "pharma_healthcare",
    # --- automotive ---
    "automotive_ev_majors": "automotive",
    "automotive_supply_chain_tariffs": "automotive",
    "guardian_automotive": "automotive",
    "insideevs_news": "automotive",
    # --- defence ---
    "defence_geopolitics": "defence",
    "defence_spending_majors": "defence",
    "guardian_defence": "defence",
    "defense_news": "defence",
    # --- general / cross-sector noise ---
    "bbc_world": "other",
    "theguardian_world": "other",
}

# Display order for sectors in the markdown report.
SECTOR_DISPLAY_ORDER = [
    "semi_ai",
    "oil_energy",
    "banking_finance",
    "pharma_healthcare",
    "automotive",
    "defence",
    "other",
]


def _payload_basename(raw_payload_path: object) -> str:
    if not isinstance(raw_payload_path, str) or not raw_payload_path:
        return ""
    stem = Path(raw_payload_path).stem
    return stem


def _classify_sector(basename: str) -> str:
    if not basename:
        return "other"
    return PAYLOAD_TO_SECTOR.get(basename, "other")


def _node_lookup(nodes_df: pd.DataFrame) -> dict[str, dict[str, str]]:
    lookup: dict[str, dict[str, str]] = {}
    for _, row in nodes_df.iterrows():
        node_id = str(row.get("node_id") or "").strip()
        if not node_id:
            continue
        lookup[node_id] = {
            "label": str(row.get("label") or "").strip() or node_id,
            "node_family": str(row.get("node_family") or "").strip(),
        }
    return lookup


def _format_table(rows: Iterable[Iterable[str]], headers: list[str]) -> str:
    rows = [list(map(str, r)) for r in rows]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    lines = [
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    return "\n".join(lines)


def analyze(
    corpus_csv: Path,
    entities_csv: Path,
    nodes_csv: Path,
    edges_csv: Path,
) -> dict:
    corpus_df = pd.read_csv(corpus_csv, dtype=str, keep_default_na=False)
    entities_df = pd.read_csv(entities_csv, dtype=str, keep_default_na=False)
    nodes_df = pd.read_csv(nodes_csv, dtype=str, keep_default_na=False)
    edges_df = pd.read_csv(edges_csv, dtype=str, keep_default_na=False)

    corpus_size = len(corpus_df)

    # --- 1. Article → sector mapping (from payload basename) ---
    corpus_df["payload_basename"] = corpus_df["raw_payload_path"].map(_payload_basename)
    corpus_df["sector"] = corpus_df["payload_basename"].map(_classify_sector)

    article_to_sector: dict[str, str] = dict(zip(corpus_df["article_id"], corpus_df["sector"]))
    article_to_basename: dict[str, str] = dict(zip(corpus_df["article_id"], corpus_df["payload_basename"]))

    unmapped_basenames = sorted(
        {
            basename
            for basename, sector in zip(corpus_df["payload_basename"], corpus_df["sector"])
            if basename and sector == "other" and basename not in PAYLOAD_TO_SECTOR
        }
    )

    # --- Node lookup for labels & families ---
    node_meta = _node_lookup(nodes_df)

    # --- Filter entity links: drop unresolved / non-Q rows where useful ---
    entities_df = entities_df.copy()
    entities_df["sector"] = entities_df["article_id"].map(article_to_sector).fillna("other")

    linked_articles = entities_df["article_id"].nunique()

    # --- 2. Articles per sector (primary = payload-derived) ---
    sector_article_counts: dict[str, int] = (
        corpus_df["sector"].value_counts().to_dict()
    )

    # Secondary breakdown: per article, which entity-family families are linked.
    family_counts: Counter[str] = Counter()
    for family, group in entities_df.groupby("node_family"):
        family_counts[family or "unknown"] = group["article_id"].nunique()

    # --- 3. Top entities per sector (by mention count) ---
    top_entities_per_sector: dict[str, list[dict]] = {}
    anchor_articles_per_sector: dict[str, list[str]] = {}
    for sector, sector_group in entities_df.groupby("sector"):
        counts = sector_group.groupby(["qid", "entity_label"]).size().sort_values(ascending=False)
        top_rows: list[dict] = []
        for (qid, label), mention_count in counts.head(TOP_ENTITIES_PER_SECTOR).items():
            meta = node_meta.get(qid, {})
            display_label = meta.get("label") or label or qid
            top_rows.append(
                {
                    "qid": qid,
                    "label": display_label,
                    "node_family": meta.get("node_family") or "",
                    "mention_count": int(mention_count),
                }
            )
        top_entities_per_sector[sector] = top_rows
        # Anchor sample: stable selection by article_id sort.
        sector_articles = sorted(sector_group["article_id"].unique().tolist())
        anchor_articles_per_sector[sector] = sector_articles[:ANCHOR_SAMPLE_SIZE]

    # --- 4. Article → distinct linked QIDs (for co-occurrence and multihop) ---
    article_to_qids: dict[str, set[str]] = defaultdict(set)
    qid_to_sector_majority: dict[str, Counter] = defaultdict(Counter)
    qid_to_label: dict[str, str] = {}
    for article_id, qid, label, sector in zip(
        entities_df["article_id"],
        entities_df["qid"],
        entities_df["entity_label"],
        entities_df["sector"],
    ):
        if not qid:
            continue
        article_to_qids[article_id].add(qid)
        qid_to_sector_majority[qid][sector] += 1
        if qid not in qid_to_label:
            meta = node_meta.get(qid, {})
            qid_to_label[qid] = meta.get("label") or label or qid

    # Assign each entity to its dominant article-sector.
    qid_primary_sector: dict[str, str] = {
        qid: counter.most_common(1)[0][0] for qid, counter in qid_to_sector_majority.items()
    }

    # --- 5. Cross-sector co-occurring pairs ---
    pair_counts: Counter[tuple[str, str]] = Counter()
    for article_id, qids in article_to_qids.items():
        if len(qids) < 2:
            continue
        sorted_qids = sorted(qids)
        for a, b in combinations(sorted_qids, 2):
            sa = qid_primary_sector.get(a, "other")
            sb = qid_primary_sector.get(b, "other")
            if sa == sb:
                continue
            pair_counts[(a, b)] += 1

    cross_sector_pairs: list[dict] = []
    for (a, b), count in pair_counts.most_common():
        if count < CROSS_PAIR_MIN_ARTICLES:
            continue
        cross_sector_pairs.append(
            {
                "qid_a": a,
                "label_a": qid_to_label.get(a, a),
                "sector_a": qid_primary_sector.get(a, "other"),
                "qid_b": b,
                "label_b": qid_to_label.get(b, b),
                "sector_b": qid_primary_sector.get(b, "other"),
                "article_count": int(count),
            }
        )

    # --- 6. Multihop chains via graph adjacency ---
    adjacency: dict[str, set[str]] = defaultdict(set)
    for src, tgt in zip(edges_df["source_id"], edges_df["target_id"]):
        if not src or not tgt or src == tgt:
            continue
        adjacency[src].add(tgt)
        adjacency[tgt].add(src)

    # qid → set(article_ids that link it)
    qid_to_articles: dict[str, set[str]] = defaultdict(set)
    for article_id, qids in article_to_qids.items():
        for qid in qids:
            qid_to_articles[qid].add(article_id)

    # Restrict the multihop search to entities that appear in the corpus
    # and whose neighbours also appear in the corpus, otherwise the search
    # space explodes with off-corpus graph noise.
    corpus_qids = set(qid_to_articles.keys())

    multihop_chains: list[dict] = []
    seen_chains: set[tuple[str, str, str]] = set()
    for b in sorted(corpus_qids):
        neighbours_in_corpus = [n for n in adjacency.get(b, ()) if n in corpus_qids and n != b]
        if len(neighbours_in_corpus) < 2:
            continue
        for a, c in combinations(sorted(neighbours_in_corpus), 2):
            key = tuple(sorted([a, b, c]))
            if key in seen_chains:
                continue
            seen_chains.add(key)
            common = qid_to_articles[a] & qid_to_articles[b] & qid_to_articles[c]
            if len(common) < MULTIHOP_MIN_ARTICLES:
                continue
            multihop_chains.append(
                {
                    "a": {
                        "qid": a,
                        "label": qid_to_label.get(a, a),
                        "sector": qid_primary_sector.get(a, "other"),
                    },
                    "b": {
                        "qid": b,
                        "label": qid_to_label.get(b, b),
                        "sector": qid_primary_sector.get(b, "other"),
                    },
                    "c": {
                        "qid": c,
                        "label": qid_to_label.get(c, c),
                        "sector": qid_primary_sector.get(c, "other"),
                    },
                    "article_count": len(common),
                }
            )
    multihop_chains.sort(key=lambda x: x["article_count"], reverse=True)

    # --- 7. Temporal density: month × sector ---
    temporal_density: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sector, published_at in zip(corpus_df["sector"], corpus_df["published_at"]):
        if not published_at:
            continue
        month = published_at[:7]  # YYYY-MM
        temporal_density[month][sector] += 1
    temporal_density_sorted: dict[str, dict[str, int]] = {
        month: dict(sorted(sectors.items())) for month, sectors in sorted(temporal_density.items())
    }

    # --- 8. Low-density sectors ---
    low_density_sectors = [
        sector
        for sector, count in sector_article_counts.items()
        if count < LOW_DENSITY_THRESHOLD
    ]

    sectors_payload: dict[str, dict] = {}
    for sector in sorted(set(list(sector_article_counts.keys()) + list(top_entities_per_sector.keys()))):
        article_count = int(sector_article_counts.get(sector, 0))
        sectors_payload[sector] = {
            "article_count": article_count,
            "low_density": article_count < LOW_DENSITY_THRESHOLD,
            "top_entities": top_entities_per_sector.get(sector, []),
            "anchor_articles_sample": anchor_articles_per_sector.get(sector, []),
        }

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "corpus_size": int(corpus_size),
        "linked_articles": int(linked_articles),
        "sectors": sectors_payload,
        "cross_sector_pairs": cross_sector_pairs,
        "multihop_chains": multihop_chains,
        "temporal_density": temporal_density_sorted,
        "low_density_sectors": low_density_sectors,
        "unmapped_payload_basenames": unmapped_basenames,
        "thresholds": {
            "low_density_articles": LOW_DENSITY_THRESHOLD,
            "cross_pair_min_articles": CROSS_PAIR_MIN_ARTICLES,
            "multihop_min_articles": MULTIHOP_MIN_ARTICLES,
            "top_entities_per_sector": TOP_ENTITIES_PER_SECTOR,
        },
        "entity_family_breakdown": {fam: int(c) for fam, c in family_counts.items()},
    }
    return payload


def render_markdown(payload: dict) -> str:
    corpus_size = payload["corpus_size"]
    linked = payload["linked_articles"]
    lines: list[str] = []
    lines.append("# Corpus Composition Report\n")
    lines.append(f"_Generated_: `{payload['generated_at']}`")
    lines.append("")
    lines.append(
        f"**Corpus size**: {corpus_size:,} articles. "
        f"**Articles with at least one linked entity**: {linked:,} "
        f"({(linked / corpus_size * 100 if corpus_size else 0):.1f}% of the corpus)."
    )
    lines.append("")
    lines.append(
        f"Sectors are derived from the ingestion payload basename "
        f"(filename of `raw_payload_path`). Thresholds: low-density < {LOW_DENSITY_THRESHOLD} articles, "
        f"cross-sector pairs ≥ {CROSS_PAIR_MIN_ARTICLES} co-occurrences, multihop chains ≥ {MULTIHOP_MIN_ARTICLES} shared articles."
    )
    lines.append("")

    # --- Section 1: Articles per sector ---
    lines.append("## 1. Articles per sector\n")
    rows = []
    ordered_sectors = [s for s in SECTOR_DISPLAY_ORDER if s in payload["sectors"]]
    extras = sorted(s for s in payload["sectors"] if s not in SECTOR_DISPLAY_ORDER)
    for sector in ordered_sectors + extras:
        info = payload["sectors"][sector]
        pct = (info["article_count"] / corpus_size * 100) if corpus_size else 0.0
        flag = " (low density)" if info["low_density"] else ""
        rows.append([sector + flag, f"{info['article_count']:,}", f"{pct:.1f}%"])
    lines.append(_format_table(rows, ["sector", "articles", "% of corpus"]))
    lines.append("")

    if payload.get("entity_family_breakdown"):
        lines.append("### Sanity cross-check: articles per entity family\n")
        fam_rows = sorted(
            payload["entity_family_breakdown"].items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        lines.append(_format_table([[k, f"{v:,}"] for k, v in fam_rows], ["node_family", "linked articles"]))
        lines.append("")

    # --- Section 2: Top entities per sector ---
    lines.append("## 2. Top entities per sector\n")
    for sector in ordered_sectors + extras:
        info = payload["sectors"][sector]
        if not info["top_entities"]:
            continue
        lines.append(f"### {sector}: top {len(info['top_entities'])} by mention count\n")
        rows = [
            [
                e["qid"],
                e["label"],
                e.get("node_family") or "",
                f"{e['mention_count']:,}",
            ]
            for e in info["top_entities"]
        ]
        lines.append(_format_table(rows, ["qid", "label", "node_family", "mentions"]))
        lines.append("")

    # --- Section 3: Cross-sector pairs ---
    lines.append("## 3. Cross-sector co-occurring pairs\n")
    pairs = payload["cross_sector_pairs"]
    lines.append(f"**Total pairs (≥{CROSS_PAIR_MIN_ARTICLES} shared articles)**: {len(pairs)}.\n")
    if pairs:
        rows = [
            [
                p["label_a"],
                p["sector_a"],
                p["label_b"],
                p["sector_b"],
                f"{p['article_count']:,}",
            ]
            for p in pairs[:50]
        ]
        lines.append(_format_table(rows, ["entity A", "sector A", "entity B", "sector B", "shared articles"]))
        if len(pairs) > 50:
            lines.append(f"\n_Showing top 50 of {len(pairs)} pairs (full list in the JSON output)._")
    lines.append("")

    # --- Section 4: Multihop chains ---
    lines.append("## 4. Multihop chains (A to B to C, graph-anchored)\n")
    chains = payload["multihop_chains"]
    lines.append(
        f"**Total chains (>= {MULTIHOP_MIN_ARTICLES} shared articles, A to B and B to C linked in `edges.csv`)**: {len(chains)}.\n"
    )
    if chains:
        rows = [
            [
                c["a"]["label"],
                c["b"]["label"],
                c["c"]["label"],
                c["a"]["sector"],
                c["b"]["sector"],
                c["c"]["sector"],
                f"{c['article_count']:,}",
            ]
            for c in chains[:30]
        ]
        lines.append(
            _format_table(
                rows,
                ["A", "B", "C", "sector A", "sector B", "sector C", "shared articles"],
            )
        )
        if len(chains) > 30:
            lines.append(f"\n_Showing top 30 of {len(chains)} chains (full list in the JSON output)._")
    lines.append("")

    # --- Section 5: Temporal density ---
    lines.append("## 5. Temporal density (articles per month × sector)\n")
    density = payload["temporal_density"]
    if density:
        all_sectors = sorted({s for sectors in density.values() for s in sectors})
        headers = ["month"] + all_sectors + ["total"]
        rows = []
        for month in sorted(density.keys()):
            row = [month]
            total = 0
            for sector in all_sectors:
                count = density[month].get(sector, 0)
                total += count
                row.append(str(count))
            row.append(str(total))
            rows.append(row)
        lines.append(_format_table(rows, headers))
    else:
        lines.append("_No temporal data available._")
    lines.append("")

    # --- Section 6: Low density and unmapped basenames ---
    lines.append("## 6. Insufficient density and unmapped payloads\n")
    if payload["low_density_sectors"]:
        lines.append(f"**Sectors with fewer than {LOW_DENSITY_THRESHOLD} articles** (cannot sustain dedicated queries):")
        for sector in payload["low_density_sectors"]:
            count = payload["sectors"][sector]["article_count"]
            lines.append(f"- `{sector}` ({count} articles)")
    else:
        lines.append("_All sectors meet the minimum density threshold._")
    lines.append("")

    if payload["unmapped_payload_basenames"]:
        lines.append(
            "**Payload basenames bucketed as `other`**. Extend `PAYLOAD_TO_SECTOR` "
            "in the script if any of these should map to a real sector:"
        )
        for basename in payload["unmapped_payload_basenames"]:
            lines.append(f"- `{basename}`")
    else:
        lines.append("_All payload basenames are explicitly mapped (no unknowns)._")
    lines.append("")

    # --- Anchor articles ---
    lines.append("## 7. Anchor article samples (for spot-checking)\n")
    for sector in ordered_sectors + extras:
        anchors = payload["sectors"][sector]["anchor_articles_sample"]
        if not anchors:
            continue
        lines.append(f"- **{sector}**: " + ", ".join(f"`{a}`" for a in anchors))
    lines.append("")

    return "\n".join(lines)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze the FinConnect corpus composition for benchmark redesign (Phase 1).",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help=f"Directory to write the report into (default: {DEFAULT_OUTPUT_DIR}).",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in (NORMALIZED_CORPUS_CSV, ARTICLE_ENTITIES_CSV, NODES_CSV, EDGES_CSV):
        if not path.exists():
            print(f"[ERROR] Required input not found: {path}", file=sys.stderr)
            return 1

    payload = analyze(NORMALIZED_CORPUS_CSV, ARTICLE_ENTITIES_CSV, NODES_CSV, EDGES_CSV)

    json_path = output_dir / "corpus_composition.json"
    md_path = output_dir / "corpus_composition.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    md_path.write_text(render_markdown(payload), encoding="utf-8")

    # --- Console summary ---
    print(f"[OK] corpus_size={payload['corpus_size']} linked_articles={payload['linked_articles']}")
    print("[OK] sector article counts:")
    ordered = [s for s in SECTOR_DISPLAY_ORDER if s in payload["sectors"]]
    extras = sorted(s for s in payload["sectors"] if s not in SECTOR_DISPLAY_ORDER)
    for sector in ordered + extras:
        info = payload["sectors"][sector]
        flag = "  (LOW DENSITY)" if info["low_density"] else ""
        print(f"  - {sector:<20} {info['article_count']:>5}{flag}")
    print(f"[OK] cross_sector_pairs={len(payload['cross_sector_pairs'])}")
    print(f"[OK] multihop_chains={len(payload['multihop_chains'])}")
    if payload["unmapped_payload_basenames"]:
        print(f"[WARN] unmapped_payload_basenames ({len(payload['unmapped_payload_basenames'])}):")
        for basename in payload["unmapped_payload_basenames"]:
            print(f"  - {basename}")
    else:
        print("[OK] all payload basenames mapped explicitly")
    print(f"[OK] wrote {json_path}")
    print(f"[OK] wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
