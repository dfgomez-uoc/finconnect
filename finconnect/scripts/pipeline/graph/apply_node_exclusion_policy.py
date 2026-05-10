#!/usr/bin/env python3
"""Apply the node-exclusion policy to the canonical graph artifacts.

Reads `finconnect/configs/node_exclusion_policy.json` and filters in place:

    data/grafo/nodes.csv
    data/grafo/edges.csv
    data/noticias/procesadas/article_entities.csv
    data/noticias/procesadas/article_entities.jsonl
    data/noticias/procesadas/article_entities_manifest.json

Backups are written next to each canonical file as `*_pre_exclusion.csv`.
The article-entities manifest is rewritten with refreshed counts.

By default the script also refreshes the corresponding tables in Neo4j
(:Entity, :RELATES_TO, :MENTIONS); pass ``--no-load-neo4j`` to skip.

The exclusion mechanism is intentionally explicit: every entry in the
policy JSON carries its own justification, with no opaque heuristics.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.pipeline_defaults import (  # noqa: E402
    ARTICLE_ENTITIES_CSV,
    ARTICLE_ENTITIES_JSONL,
    ARTICLE_ENTITIES_MANIFEST_JSON,
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
)


DEFAULT_POLICY = "finconnect/configs/node_exclusion_policy.json"


def _load_policy(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"[exclusion] Policy file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _compile_patterns(entries: list[dict]) -> list[tuple[re.Pattern, str]]:
    compiled: list[tuple[re.Pattern, str]] = []
    for entry in entries or []:
        pattern = entry.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            continue
        compiled.append((re.compile(pattern), entry.get("reason", "")))
    return compiled


def _resolve_excluded_node_ids(
    nodes: pd.DataFrame,
    policy: dict,
) -> tuple[set[str], dict[str, int]]:
    qid_block = {
        str(entry.get("qid"))
        for entry in policy.get("criteria", {}).get("qid_blocklist", [])
        if isinstance(entry, dict) and isinstance(entry.get("qid"), str)
    }
    pattern_block = _compile_patterns(
        policy.get("criteria", {}).get("label_pattern_blocklist", [])
    )
    abstract_class_qids = set(
        policy.get("criteria", {}).get("abstract_class_qids", []) or []
    )

    excluded_by_qid: set[str] = set()
    excluded_by_pattern: set[str] = set()
    excluded_by_class: set[str] = set()

    instance_of_col = "instance_of" if "instance_of" in nodes.columns else None

    for _, row in nodes.iterrows():
        node_id = str(row["node_id"])
        label = str(row.get("label", "") or "")
        if node_id in qid_block:
            excluded_by_qid.add(node_id)
            continue
        matched = False
        for regex, _ in pattern_block:
            if regex.search(label):
                excluded_by_pattern.add(node_id)
                matched = True
                break
        if matched:
            continue
        if instance_of_col and abstract_class_qids:
            io_value = row.get(instance_of_col)
            if isinstance(io_value, str) and io_value:
                tokens = {tok.strip() for tok in io_value.split("|") if tok.strip()}
                if tokens & abstract_class_qids:
                    excluded_by_class.add(node_id)

    excluded = excluded_by_qid | excluded_by_pattern | excluded_by_class
    counts = {
        "by_qid": len(excluded_by_qid),
        "by_pattern": len(excluded_by_pattern),
        "by_abstract_class": len(excluded_by_class),
        "total": len(excluded),
    }
    return excluded, counts


def _backup(path: Path, suffix: str = "_pre_exclusion") -> Path | None:
    if not path.exists():
        return None
    target = path.with_name(f"{path.stem}{suffix}{path.suffix}")
    if target.exists():
        # Don't overwrite a previous backup — keeps the original pre-exclusion
        # state stable across re-runs.
        return target
    shutil.copy2(path, target)
    return target


def _refresh_manifest(
    manifest_path: Path,
    *,
    article_entities: pd.DataFrame,
    policy_id: str,
    policy_version: str,
    excluded_qid_count: int,
) -> None:
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["linked_articles"] = int(article_entities["article_id"].nunique())
    manifest["linked_nodes"] = int(article_entities["node_id"].nunique())
    if "alias_source" in article_entities.columns:
        manifest["alias_source_counts"] = (
            article_entities["alias_source"].value_counts().to_dict()
        )
    if "node_family" in article_entities.columns:
        manifest["family_counts"] = (
            article_entities["node_family"].value_counts().to_dict()
        )
    if "link_method" in article_entities.columns:
        manifest["link_method_counts"] = (
            article_entities["link_method"].value_counts().to_dict()
        )
    linked = manifest["linked_articles"] or 1
    manifest["average_links_per_linked_article"] = float(len(article_entities)) / float(
        linked
    )
    manifest["mention_count"] = int(len(article_entities))
    manifest["node_exclusion_policy"] = {
        "policy_id": policy_id,
        "policy_version": policy_version,
        "excluded_qid_count": int(excluded_qid_count),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", default=DEFAULT_POLICY)
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV)
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV)
    parser.add_argument("--article-entities", default=ARTICLE_ENTITIES_CSV)
    parser.add_argument("--article-entities-jsonl", default=ARTICLE_ENTITIES_JSONL)
    parser.add_argument(
        "--article-entities-manifest", default=ARTICLE_ENTITIES_MANIFEST_JSON
    )
    parser.add_argument(
        "--load-neo4j",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="After filtering CSVs, refresh entities/RELATES_TO/MENTIONS in Neo4j.",
    )
    args = parser.parse_args()

    policy_path = Path(args.policy)
    policy = _load_policy(policy_path)
    policy_id = str(policy.get("policy_id", policy_path.stem))
    policy_version = str(policy.get("policy_version", ""))

    nodes_path = Path(args.nodes)
    edges_path = Path(args.edges)
    ae_path = Path(args.article_entities)
    ae_jsonl_path = Path(args.article_entities_jsonl)
    ae_manifest_path = Path(args.article_entities_manifest)

    nodes = pd.read_csv(nodes_path)
    edges = pd.read_csv(edges_path)
    ae = pd.read_csv(ae_path)

    pre_counts = {
        "nodes": len(nodes),
        "edges": len(edges),
        "article_entities": len(ae),
        "linked_articles": int(ae["article_id"].nunique()) if "article_id" in ae.columns else 0,
        "distinct_node_ids_in_ae": int(ae["node_id"].nunique()) if "node_id" in ae.columns else 0,
    }

    excluded, mech_counts = _resolve_excluded_node_ids(nodes, policy)

    if not excluded:
        print(
            f"[exclusion] policy {policy_id}@{policy_version} matched 0 nodes — nothing to do.",
            flush=True,
        )
        return 0

    print(
        f"[exclusion] Policy {policy_id}@{policy_version} excludes {len(excluded)} nodes "
        f"(by_qid={mech_counts['by_qid']}, by_pattern={mech_counts['by_pattern']}, "
        f"by_abstract_class={mech_counts['by_abstract_class']}).",
        flush=True,
    )

    # Backups (stable: overwritten only if absent).
    for path in (nodes_path, edges_path, ae_path):
        backup = _backup(path)
        if backup is not None:
            print(f"[exclusion] Backup {path} -> {backup}", flush=True)

    # Filter nodes.
    nodes_kept = nodes[~nodes["node_id"].astype(str).isin(excluded)].reset_index(drop=True)

    # Filter edges (cascade): drop if either endpoint is excluded.
    edges_mask_drop = (
        edges["source_id"].astype(str).isin(excluded)
        | edges["target_id"].astype(str).isin(excluded)
    )
    edges_kept = edges[~edges_mask_drop].reset_index(drop=True)
    edges_dropped = int(edges_mask_drop.sum())

    # Filter article_entities (cascade).
    ae_mask_drop = ae["node_id"].astype(str).isin(excluded)
    ae_kept = ae[~ae_mask_drop].reset_index(drop=True)
    ae_dropped = int(ae_mask_drop.sum())

    # Write back canonical artifacts.
    nodes_kept.to_csv(nodes_path, index=False)
    edges_kept.to_csv(edges_path, index=False)
    ae_kept.to_csv(ae_path, index=False)

    # Mirror to JSONL.
    if ae_jsonl_path.exists() or ae_jsonl_path.parent.exists():
        ae_kept.to_json(ae_jsonl_path, orient="records", lines=True, force_ascii=False)

    # Refresh manifest stats.
    _refresh_manifest(
        ae_manifest_path,
        article_entities=ae_kept,
        policy_id=policy_id,
        policy_version=policy_version,
        excluded_qid_count=len(excluded),
    )

    post_counts = {
        "nodes": len(nodes_kept),
        "edges": len(edges_kept),
        "article_entities": len(ae_kept),
        "linked_articles": int(ae_kept["article_id"].nunique()),
        "distinct_node_ids_in_ae": int(ae_kept["node_id"].nunique()),
    }

    summary = {
        "policy_id": policy_id,
        "policy_version": policy_version,
        "excluded_node_count": len(excluded),
        "by_mechanism": mech_counts,
        "edges_dropped_by_cascade": edges_dropped,
        "article_entity_links_dropped_by_cascade": ae_dropped,
        "pre": pre_counts,
        "post": post_counts,
        "deltas": {
            "nodes_pct": (post_counts["nodes"] - pre_counts["nodes"]) / pre_counts["nodes"]
            if pre_counts["nodes"]
            else 0.0,
            "edges_pct": (post_counts["edges"] - pre_counts["edges"]) / pre_counts["edges"]
            if pre_counts["edges"]
            else 0.0,
            "article_entities_pct": (
                post_counts["article_entities"] - pre_counts["article_entities"]
            )
            / pre_counts["article_entities"]
            if pre_counts["article_entities"]
            else 0.0,
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if args.load_neo4j:
        from finconnect.storage.neo4j_writer import run_neo4j_load

        keys = ["entities", "relates_to_edges", "mentions"]
        print(f"[exclusion] Loading into Neo4j: {', '.join(keys)}", flush=True)
        run_neo4j_load(keys, on_unreachable="warn")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
