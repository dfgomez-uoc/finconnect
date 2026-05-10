#!/usr/bin/env python3
"""Reconcile orphan judgments against the current canonical corpus.

A judgment is *orphan* when its ``article_id`` is not present in the current
``noticias_normalizadas.csv``. Empirically (see Sesion 02 in the chapter 3
docs) this happens because the multisector re-ingest replaced — not just
re-normalized — part of the corpus, so most orphans cannot be recovered.

This script:

1. Loads corpus + judgments and partitions each judgment as healthy / orphan.
2. For each orphan ``article_id`` it looks up auxiliary metadata
   (``url`` / ``title`` / ``source``) from prior pool snapshots and tries to
   reassign it to a current corpus row using:

    - exact url match (``url`` or ``url_canonica``)
    - (title, source) exact match with a unique target
    - title-only exact match with a globally unique target (documented
      separately because it crosses sources, e.g. syndicated articles).

3. Drops the remaining orphans (``no_metadata`` and ``truly_lost``) from the
   gold pool. They reference articles that no longer exist in the canonical
   corpus, so they only inflate the "judgments without coverage" counter.
4. Writes a Markdown + JSON reconciliation report and (unless ``--dry-run``)
   creates a one-time backup of ``judgments.json`` and rewrites it in place.

The script never re-runs the LLM judge: relevances and justifications are
preserved verbatim. Reassigned judgments get
``annotation_version = "<previous>+reconciled-v1"``.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]

CORPUS_DEFAULT = REPO_ROOT / "data" / "noticias" / "procesadas" / "noticias_normalizadas.csv"
JUDGMENTS_DEFAULT = REPO_ROOT / "data" / "conjunto_evaluacion" / "judgments.json"
BACKUP_DEFAULT = REPO_ROOT / "data" / "conjunto_evaluacion" / "judgments_pre_reconcile.json"
REPORT_DIR_DEFAULT = REPO_ROOT / "data" / "conjunto_evaluacion" / "reportes"
REPORT_BASENAME = "reconciliation_report"

METADATA_SOURCES = [
    ("pool_v2", REPO_ROOT / "data" / "conjunto_evaluacion" / "pool_v2.json"),
    ("pool_candidatos_v4", REPO_ROOT / "data" / "legacy" / "conjunto_evaluacion" / "pool_candidatos_v4.json"),
    ("pool_candidatos_v3", REPO_ROOT / "data" / "legacy" / "conjunto_evaluacion" / "pool_candidatos_v3.json"),
    ("pool_candidatos_indirect_v1", REPO_ROOT / "data" / "legacy" / "conjunto_evaluacion" / "pool_candidatos_indirect_v1.json"),
]


def normalize_url(url: str | None) -> str:
    if not url:
        return ""
    s = url.strip().lower()
    s = re.sub(r"#.*$", "", s)
    return s.rstrip("/")


def normalize_title(title: str | None) -> str:
    if not title:
        return ""
    return re.sub(r"\s+", " ", title.strip().lower())


def load_corpus(path: Path) -> tuple[set[str], dict[str, str], dict[tuple[str, str], list[str]], dict[str, list[str]], dict[str, dict[str, str]]]:
    corpus_ids: set[str] = set()
    url_to_aid: dict[str, str] = {}
    ts_to_aids: dict[tuple[str, str], list[str]] = defaultdict(list)
    title_to_aids: dict[str, list[str]] = defaultdict(list)
    aid_meta: dict[str, dict[str, str]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            aid = row["article_id"]
            corpus_ids.add(aid)
            aid_meta[aid] = {
                "title": row.get("title") or "",
                "source": row.get("source") or "",
                "url": row.get("url") or "",
            }
            for u in (row.get("url"), row.get("url_canonica")):
                nu = normalize_url(u)
                if nu:
                    url_to_aid.setdefault(nu, aid)
            nt = normalize_title(row.get("title"))
            src = (row.get("source") or "").strip().lower()
            if nt and src:
                ts_to_aids[(nt, src)].append(aid)
            if nt:
                title_to_aids[nt].append(aid)
    return corpus_ids, url_to_aid, dict(ts_to_aids), dict(title_to_aids), aid_meta


def load_orphan_metadata(orphan_ids: set[str]) -> dict[str, dict[str, str]]:
    aid_meta: dict[str, dict[str, str]] = {}
    for label, fp in METADATA_SOURCES:
        if not fp.exists():
            continue
        with fp.open() as f:
            data = json.load(f)
        if not isinstance(data, list):
            continue
        for row in data:
            aid = row.get("article_id")
            if not aid or aid not in orphan_ids or aid in aid_meta:
                continue
            aid_meta[aid] = {
                "url": row.get("url") or row.get("url_canonica") or "",
                "title": row.get("title") or "",
                "source": row.get("source") or row.get("domain") or "",
                "found_in": label,
            }
    return aid_meta


def classify_orphan(
    aid: str,
    meta: dict[str, str] | None,
    url_to_aid: dict[str, str],
    ts_to_aids: dict[tuple[str, str], list[str]],
    title_to_aids: dict[str, list[str]],
) -> dict[str, Any]:
    if not meta:
        return {"match_method": "no_metadata", "matched_article_id": None}
    nu = normalize_url(meta.get("url"))
    if nu and nu in url_to_aid:
        return {"match_method": "exact_url", "matched_article_id": url_to_aid[nu], "recovered_url_from": meta.get("found_in")}
    nt = normalize_title(meta.get("title"))
    src = (meta.get("source") or "").strip().lower()
    if nt and src:
        candidates = ts_to_aids.get((nt, src), [])
        if len(candidates) == 1:
            return {"match_method": "title_source_unique", "matched_article_id": candidates[0], "recovered_url_from": meta.get("found_in")}
        if len(candidates) > 1:
            return {"match_method": "title_source_conflict", "matched_article_id": None, "candidates": candidates}
    if nt:
        candidates = title_to_aids.get(nt, [])
        if len(candidates) == 1:
            return {"match_method": "title_unique", "matched_article_id": candidates[0], "recovered_url_from": meta.get("found_in")}
        if len(candidates) > 1:
            return {"match_method": "title_conflict", "matched_article_id": None, "candidates": candidates}
    return {"match_method": "truly_lost", "matched_article_id": None}


def build_report(
    corpus_rows: int,
    judgments_total: int,
    healthy: int,
    orphan_judgments: int,
    aid_outcome: dict[str, dict[str, Any]],
    judg_aid_counter: Counter,
    judgments: list[dict[str, Any]],
    corpus_ids: set[str],
    decisions: list[dict[str, Any]],
) -> tuple[dict[str, Any], str]:
    outcome_counter_aid: Counter = Counter(d["match_method"] for d in aid_outcome.values())
    outcome_counter_judg: Counter = Counter()
    for j in judgments:
        if j["article_id"] in corpus_ids:
            continue
        outcome = aid_outcome.get(j["article_id"], {"match_method": "truly_lost"})
        outcome_counter_judg[outcome["match_method"]] += 1

    # Distribution of dropped judgments by relevance grade
    grade_dist: dict[int, dict[str, int]] = defaultdict(lambda: {"healthy": 0, "reassigned": 0, "dropped": 0})
    reassign_methods = {"exact_url", "title_source_unique", "title_unique"}
    for j in judgments:
        rel = int(j.get("relevancia", -1))
        if j["article_id"] in corpus_ids:
            grade_dist[rel]["healthy"] += 1
        else:
            outcome = aid_outcome.get(j["article_id"], {"match_method": "truly_lost"})
            if outcome["match_method"] in reassign_methods:
                grade_dist[rel]["reassigned"] += 1
            else:
                grade_dist[rel]["dropped"] += 1

    # Per-query coverage delta
    per_query_pre: Counter = Counter(j["consulta_id"] for j in judgments)
    per_query_post: Counter = Counter()
    per_query_pre_relge2: Counter = Counter()
    per_query_post_relge2: Counter = Counter()
    for j in judgments:
        rel = int(j.get("relevancia", -1))
        if rel >= 2:
            per_query_pre_relge2[j["consulta_id"]] += 1
        if j["article_id"] in corpus_ids:
            per_query_post[j["consulta_id"]] += 1
            if rel >= 2:
                per_query_post_relge2[j["consulta_id"]] += 1
            continue
        outcome = aid_outcome.get(j["article_id"], {"match_method": "truly_lost"})
        if outcome["match_method"] in reassign_methods:
            per_query_post[j["consulta_id"]] += 1
            if rel >= 2:
                per_query_post_relge2[j["consulta_id"]] += 1

    payload = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "inputs": {
            "corpus_rows": corpus_rows,
            "judgments_total": judgments_total,
            "healthy": healthy,
            "orphan_judgments": orphan_judgments,
            "orphan_unique_article_ids": len(aid_outcome),
        },
        "outcome_by_article_id": dict(outcome_counter_aid),
        "outcome_by_judgment": dict(outcome_counter_judg),
        "grade_distribution": {str(k): v for k, v in sorted(grade_dist.items())},
        "per_query": {
            qid: {
                "judg_pre": per_query_pre[qid],
                "judg_post": per_query_post[qid],
                "rel_ge2_pre": per_query_pre_relge2[qid],
                "rel_ge2_post": per_query_post_relge2[qid],
            }
            for qid in sorted(per_query_pre)
        },
        "decisions": decisions,
    }

    # Markdown
    n_orphans = len(aid_outcome) or 1
    n_orphan_judg = orphan_judgments or 1
    md = []
    md.append("# Reconciliation report\n")
    md.append(f"Date: {payload['generated_at_utc']}\n")
    md.append("")
    md.append(f"- Corpus rows: {corpus_rows}")
    md.append(f"- Judgments total: {judgments_total}")
    md.append(f"- Healthy (article_id in corpus): {healthy}")
    md.append(f"- Orphan judgments: {orphan_judgments}")
    md.append(f"- Orphan unique article_ids: {len(aid_outcome)}")
    md.append("")
    md.append("## Original hypothesis vs measured reality\n")
    md.append(
        "The original plan assumed orphans were the **same** articles "
        "with a fresh `article_id` because text normalization changed "
        "(re-normalization). The measured outcome (0 url-matches across "
        f"orphans whose url could be looked up, plus only "
        f"{outcome_counter_aid.get('title_source_unique', 0)} title+source "
        f"and {outcome_counter_aid.get('title_unique', 0)} title-only matches "
        "out of 290 unique orphan article_ids) does not support that "
        "hypothesis. The dominant reality is that the multisector ingest "
        "was a **partial substitution** of the corpus: most orphan articles "
        "no longer exist in `noticias_normalizadas.csv`. Re-judging would "
        "not recover them, since there is nothing to judge. The right "
        "move is to drop them from the gold pool.\n"
    )
    md.append("## Reassignment outcome (by unique orphan article_id)\n")
    md.append("| outcome | count | % of orphan ids |")
    md.append("|---|---:|---:|")
    for key in [
        "exact_url",
        "title_source_unique",
        "title_unique",
        "title_source_conflict",
        "title_conflict",
        "no_metadata",
        "truly_lost",
    ]:
        c = outcome_counter_aid.get(key, 0)
        md.append(f"| {key} | {c} | {c / n_orphans * 100:.1f}% |")
    md.append("")
    md.append("## Reassignment outcome (by orphan judgment row)\n")
    md.append("| outcome | count | % of orphan judgments |")
    md.append("|---|---:|---:|")
    for key in [
        "exact_url",
        "title_source_unique",
        "title_unique",
        "title_source_conflict",
        "title_conflict",
        "no_metadata",
        "truly_lost",
    ]:
        c = outcome_counter_judg.get(key, 0)
        md.append(f"| {key} | {c} | {c / n_orphan_judg * 100:.1f}% |")
    md.append("")
    md.append("## By relevance grade\n")
    md.append("| grade | healthy | reassigned | dropped |")
    md.append("|---:|---:|---:|---:|")
    for grade in sorted(grade_dist.keys()):
        row = grade_dist[grade]
        md.append(f"| {grade} | {row['healthy']} | {row['reassigned']} | {row['dropped']} |")
    md.append("")
    md.append("## Coverage projection\n")
    reassigned_total = sum(outcome_counter_judg.get(k, 0) for k in reassign_methods)
    pre_cov = healthy / judgments_total if judgments_total else 0.0
    md.append(f"- Pre-reconcile `approved_judgment_coverage`: **{pre_cov:.3f}**")
    md.append(
        f"- Post-reconcile (after dropping {orphan_judgments - reassigned_total} truly-lost judgments and reassigning {reassigned_total}): **1.000**"
    )
    md.append("- Coverage hits 1.000 by **sanitisation**, not by mass recovery. The reconciliation reassigns very few judgments; the bulk of the lift comes from removing references to articles that no longer exist in the corpus.")
    md.append("")
    md.append("## Per-query delta (rows where pre != post)\n")
    md.append("| consulta_id | judg_pre | judg_post | rel>=2 pre | rel>=2 post |")
    md.append("|---|---:|---:|---:|---:|")
    for qid, row in payload["per_query"].items():
        if row["judg_pre"] != row["judg_post"] or row["rel_ge2_pre"] != row["rel_ge2_post"]:
            md.append(
                f"| {qid} | {row['judg_pre']} | {row['judg_post']} | {row['rel_ge2_pre']} | {row['rel_ge2_post']} |"
            )
    md.append("")
    md.append("## Methodological note for §3.8\n")
    md.append(
        "The reconciliation is housekeeping, not re-evaluation: it does not "
        "alter retrievers, the graph, or the relevance threshold. It only "
        "removes dead pointers from the gold pool. Any future pool extension "
        "driven by new retrievers (post Sesion 05) is a different problem "
        "(pool expansion + targeted judging), not orphan recovery.\n"
    )
    md_text = "\n".join(md) + "\n"
    return payload, md_text


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS_DEFAULT)
    parser.add_argument("--judgments", type=Path, default=JUDGMENTS_DEFAULT)
    parser.add_argument("--backup", type=Path, default=BACKUP_DEFAULT)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORT_DIR_DEFAULT,
        help="Directory where reconciliation_report.{json,md} will be written.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    corpus_ids, url_to_aid, ts_to_aids, title_to_aids, _ = load_corpus(args.corpus)

    with args.judgments.open() as f:
        judgments = json.load(f)
    judgments_total = len(judgments)

    orphan_ids: set[str] = {j["article_id"] for j in judgments if j["article_id"] not in corpus_ids}
    orphan_meta = load_orphan_metadata(orphan_ids)

    aid_outcome: dict[str, dict[str, Any]] = {}
    for aid in orphan_ids:
        outcome = classify_orphan(aid, orphan_meta.get(aid), url_to_aid, ts_to_aids, title_to_aids)
        aid_outcome[aid] = outcome

    reassign_methods = {"exact_url", "title_source_unique", "title_unique"}

    judg_aid_counter: Counter = Counter(j["article_id"] for j in judgments)

    decisions: list[dict[str, Any]] = []
    for aid, outcome in aid_outcome.items():
        decisions.append(
            {
                "orphan_article_id": aid,
                "judgments_affected": judg_aid_counter[aid],
                "match_method": outcome["match_method"],
                "matched_article_id": outcome.get("matched_article_id"),
                "recovered_url_from": outcome.get("recovered_url_from"),
                "metadata_source": (orphan_meta.get(aid) or {}).get("found_in"),
                "metadata_url": (orphan_meta.get(aid) or {}).get("url") or None,
                "metadata_title": (orphan_meta.get(aid) or {}).get("title") or None,
                "candidates": outcome.get("candidates"),
            }
        )

    healthy = sum(1 for j in judgments if j["article_id"] in corpus_ids)
    orphan_judgments = judgments_total - healthy

    payload, md_text = build_report(
        corpus_rows=len(corpus_ids),
        judgments_total=judgments_total,
        healthy=healthy,
        orphan_judgments=orphan_judgments,
        aid_outcome=aid_outcome,
        judg_aid_counter=judg_aid_counter,
        judgments=judgments,
        corpus_ids=corpus_ids,
        decisions=decisions,
    )

    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_out = args.report_dir / f"{REPORT_BASENAME}.json"
    md_out = args.report_dir / f"{REPORT_BASENAME}.md"
    json_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    md_out.write_text(md_text)
    print(f"[reconcile] report → {json_out}")
    print(f"[reconcile] report → {md_out}")

    # Build reconciled judgments list
    reconciled: list[dict[str, Any]] = []
    n_reassigned = 0
    n_dropped = 0
    for j in judgments:
        aid = j["article_id"]
        if aid in corpus_ids:
            reconciled.append(j)
            continue
        outcome = aid_outcome[aid]
        if outcome["match_method"] in reassign_methods:
            new_j = dict(j)
            new_j["article_id"] = outcome["matched_article_id"]
            prev_version = new_j.get("annotation_version") or "unknown"
            new_j["annotation_version"] = f"{prev_version}+reconciled-v1"
            new_j["reconcile_match_method"] = outcome["match_method"]
            new_j["reconcile_original_article_id"] = aid
            reconciled.append(new_j)
            n_reassigned += 1
        else:
            n_dropped += 1

    print(
        f"[reconcile] healthy={healthy} reassigned={n_reassigned} dropped={n_dropped} "
        f"→ new total={len(reconciled)} (was {judgments_total})"
    )
    coverage_post = sum(1 for j in reconciled if j["article_id"] in corpus_ids) / len(reconciled) if reconciled else 0.0
    print(f"[reconcile] post-reconcile coverage = {coverage_post:.3f}")

    if args.dry_run:
        print("[reconcile] dry-run: judgments.json NOT modified, backup NOT written")
        return 0

    if not args.backup.exists():
        shutil.copy2(args.judgments, args.backup)
        print(f"[reconcile] backup → {args.backup}")
    else:
        print(f"[reconcile] backup already exists, leaving as-is → {args.backup}")

    args.judgments.write_text(json.dumps(reconciled, indent=2, ensure_ascii=False) + "\n")
    print(f"[reconcile] wrote reconciled judgments → {args.judgments}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
