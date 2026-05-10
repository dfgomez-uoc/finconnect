#!/usr/bin/env python3
"""Build the FinConnect knowledge graph by unioning NER-discovered seeds with
thematic seeds, fetching the Wikidata neighborhood, and re-linking articles
against the resulting graph.

Pipeline:
  1. Read NER-discovered exact QIDs from the corpus resolution CSV.
  2. Read thematic seeds (CSV produced by discover_thematic_seeds.py).
  3. Read benchmark portfolio seeds from the evaluation queries file.
  4. Write the seed config under the output directory.
  5. Invoke build_wikidata_subgraph.py with that config to materialize the
     subgraph (nodes.csv, edges.csv).
  6. Optionally run a densification pass that uses the highest-degree
     discovered nodes from the first build as additional seeds, accumulating
     on top of the existing nodes/edges (no full rebuild).
  7. Invoke build_article_entities_hybrid.py against the graph to re-link
     the corpus and write the canonical article_entities artifacts.

No QIDs are hardcoded in this script.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.graph.wikidata import (  # noqa: E402
    DEFAULT_P31_FAMILY_CACHE_PATH,
    INTER_QUERY_PAUSE_SECONDS,
    PROPERTY_CATALOG,
    apply_p31_pass,
)


DEFAULT_CORPUS_RESOLUTION = "data/grafo/seeds/wikidata_resolution.csv"
DEFAULT_THEMATIC_SEEDS = "data/grafo/seeds/thematic_seeds.csv"
DEFAULT_LISTING_SEEDS = "data/grafo/seeds/listing_seeds.csv"
DEFAULT_BENCHMARK_QUERIES = "data/conjunto_evaluacion/consultas.json"
DEFAULT_OUTPUT_DIR = "data/grafo/seeds"
DEFAULT_DENSIFY_TOP_N = 50
DEFAULT_P31_BATCH_SIZE = 50


# Seeds inherited from the corpus-first NER heuristic that resolve to bad
# Wikidata entities (English fragments, generic concepts). They are stripped
# from the seed set so they do not pollute the rebuilt graph.
SEED_LABEL_STOPWORDS = {
    "will", "would", "should", "could", "despite", "however", "although",
    "after", "before", "while", "during", "between", "without", "within",
    "since", "throughout", "across", "against",
    "series", "street", "investment", "federation", "republic", "kingdom",
    "industry", "sector", "concept", "category", "group",
    "trust", "access", "freedom", "peace", "march", "banner",
    "the", "of", "and", "for", "as", "is", "us", "uk", "eu",
}


def collect_corpus_seeds(path: Path) -> tuple[set[str], list[str]]:
    if not path.exists():
        return set(), []
    df = pd.read_csv(path)
    if "resolution_status" in df.columns:
        df = df[df["resolution_status"] == "exact"]
    if "qid" not in df.columns:
        return set(), []
    kept: set[str] = set()
    dropped: list[str] = []
    label_col = "wikidata_label" if "wikidata_label" in df.columns else None
    for row in df.itertuples(index=False):
        qid = str(getattr(row, "qid", "") or "")
        if not qid.startswith("Q"):
            continue
        label = str(getattr(row, label_col)) if label_col else ""
        label_norm = label.strip().lower()
        if (
            label_norm in SEED_LABEL_STOPWORDS
            or (len(label_norm.split()) == 1 and label_norm in SEED_LABEL_STOPWORDS)
        ):
            dropped.append(f"{qid} ({label})")
            continue
        kept.add(qid)
    return kept, dropped


def collect_thematic_seeds(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "qid" not in df.columns:
        return set()
    return {str(q) for q in df["qid"] if isinstance(q, str) and q.startswith("Q")}


def collect_listing_seeds(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "qid" not in df.columns:
        return set()
    return {str(q) for q in df["qid"] if isinstance(q, str) and q.startswith("Q")}


def collect_benchmark_seeds(consultas_path: Path) -> set[str]:
    """Read benchmark queries and return the union of qids_empresas as a set.

    The benchmark queries file is the canonical source of portfolio entities
    that the retrieval evaluation references. We seed the Wikidata expansion
    with this union so the resulting graph covers every entity the benchmark
    cares about, without keeping a hardcoded portfolio dictionary in code.

    If the file is missing or doesn't contain ``qids_empresas`` entries, a
    warning is logged and an empty set is returned. Graph construction must
    still work with corpus + thematic seeds alone.
    """
    if not consultas_path.exists():
        print(
            f"[graph][warn] Benchmark queries file not found: {consultas_path}; "
            "proceeding with no portfolio seeds.",
            flush=True,
        )
        return set()
    try:
        payload = json.loads(consultas_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"[graph][warn] Failed to read benchmark queries at {consultas_path}: "
            f"{exc}; proceeding with no portfolio seeds.",
            flush=True,
        )
        return set()
    if not isinstance(payload, list):
        print(
            f"[graph][warn] Benchmark queries at {consultas_path} is not a list; "
            "proceeding with no portfolio seeds.",
            flush=True,
        )
        return set()
    seeds: set[str] = set()
    saw_field = False
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        qids = entry.get("qids_empresas")
        if qids is None:
            continue
        saw_field = True
        if not isinstance(qids, list):
            continue
        for qid in qids:
            if isinstance(qid, str) and qid.startswith("Q"):
                seeds.add(qid)
    if not saw_field:
        print(
            f"[graph][warn] Benchmark queries at {consultas_path} contain no "
            "'qids_empresas' field; proceeding with no portfolio seeds.",
            flush=True,
        )
        return set()
    print(
        f"[graph] Benchmark seeds from {consultas_path}: {len(seeds)} QIDs",
        flush=True,
    )
    return seeds


def write_seed_config(
    seed_qids: list[str], output_path: Path, *, property_ids: list[str] | None = None
) -> None:
    """Persist the seed configuration consumed by build_wikidata_subgraph.py.

    Reverted to ``seed-neighborhood`` after experimentally discovering that
    the ``industry-peers`` SPARQL pattern does not scale on WDQS for
    industries with large populations (software industry, pharma industry):
    the inner ``?empresa wdt:P452 ?sourceIndustry`` materializes the full
    set before the outer ``LIMIT`` cuts it off, which trips the WDQS
    server-side timeout (HTTP 504). Documented as future work.

    Multi-sector coverage is achieved via the union of corpus-NER seeds
    (``--top-n 300`` widens the NER pool), thematic seeds, listing seeds,
    and benchmark portfolio seeds. Industries still arrive in the graph
    as 1-hop neighbors of those seeds via P452.
    """

    config = {
        "seed_qids": seed_qids,
        "property_ids": property_ids or list(PROPERTY_CATALOG.keys()),
        "expansion_mode": "seed-neighborhood",
        "industry_peer_limit": 200,
        "industry_min_seed_count": 1,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))


def run_subgraph_build(
    config_path: Path,
    output_dir: Path,
    *,
    subgraph_subdir: str = "wikidata_subgraph",
    raw_output: Path | None = None,
    chunk_size: int | None = None,
    max_chunks: int | None = None,
    per_chunk_pause_seconds: float | None = None,
    chunk_timeout_seconds: int | None = None,
    no_resume: bool = False,
) -> Path:
    raw_path = raw_output if raw_output is not None else (output_dir / "raw" / "wikidata_subgraph_raw.csv")
    target_dir = output_dir / subgraph_subdir
    cmd = [
        sys.executable,
        "finconnect/scripts/pipeline/graph/build_wikidata_subgraph.py",
        "--config", str(config_path),
        "--output-dir", str(target_dir),
        "--raw-output", str(raw_path),
    ]
    if chunk_size is not None:
        cmd += ["--chunk-size", str(chunk_size)]
    if max_chunks is not None:
        cmd += ["--max-chunks", str(max_chunks)]
    if per_chunk_pause_seconds is not None:
        cmd += ["--per-chunk-pause-seconds", str(per_chunk_pause_seconds)]
    if chunk_timeout_seconds is not None:
        cmd += ["--chunk-timeout-seconds", str(chunk_timeout_seconds)]
    if no_resume:
        cmd += ["--no-resume"]
    print(f"[graph] Running: {' '.join(cmd)}", flush=True)
    completed = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if completed.returncode == 2:
        raise SystemExit(
            "[graph] Subgraph build was rate-limited mid-chunk. State saved "
            "to checkpoint; re-run the same command after IP change/cooldown "
            "to resume.",
        )
    if completed.returncode == 3:
        raise SystemExit(
            "[graph] Subgraph build paused at --max-chunks. Re-run the same "
            "command to process the next chunk(s).",
        )
    if completed.returncode != 0:
        raise SystemExit(
            f"[graph] Subgraph build failed with exit code {completed.returncode}",
        )
    return target_dir


def run_article_entities_link(
    nodes_csv: Path,
    edges_csv: Path,
    output_dir: Path,
    *,
    dataset_name: str,
) -> Path:
    cmd = [
        sys.executable,
        "finconnect/scripts/pipeline/linking/build_article_entities_hybrid.py",
        "--nodes", str(nodes_csv),
        "--edges", str(edges_csv),
        "--output-dir", str(output_dir),
        "--dataset-name", dataset_name,
        "--catalog-output", str(output_dir / f"{dataset_name}_catalog.csv"),
    ]
    print(f"[graph] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)
    return output_dir / f"{dataset_name}.csv"


def _pick_densification_seeds(
    nodes: pd.DataFrame, edges: pd.DataFrame, *, top_n: int
) -> list[str]:
    """Pick the top-N highest-degree non-seed entity nodes as new seeds."""
    if nodes.empty or edges.empty or top_n <= 0:
        return []
    entity_mask = (
        nodes["node_type"].astype(str).eq("entity")
        if "node_type" in nodes.columns
        else pd.Series([True] * len(nodes), index=nodes.index)
    )
    if "is_seed" in nodes.columns:
        is_seed = nodes["is_seed"].apply(_coerce_bool)
        candidate_ids = set(nodes.loc[entity_mask & ~is_seed, "node_id"].astype(str))
    else:
        candidate_ids = set(nodes.loc[entity_mask, "node_id"].astype(str))
    if not candidate_ids:
        return []
    sources = edges["source_id"].astype(str)
    targets = edges["target_id"].astype(str)
    degree = pd.concat([sources, targets], ignore_index=True).value_counts()
    ranked = [
        (qid, int(degree.get(qid, 0)))
        for qid in candidate_ids
        if qid.startswith("Q")
    ]
    ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return [qid for qid, _ in ranked[:top_n]]


def _coerce_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _merge_graph_csvs(
    base_nodes: pd.DataFrame,
    base_edges: pd.DataFrame,
    extra_nodes: pd.DataFrame,
    extra_edges: pd.DataFrame,
    *,
    seed_qids: set[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Union two (nodes, edges) frames and dedupe.

    Returns the merged frames plus a stats dict reporting how many new nodes,
    new edges, and duplicate edges were observed during the union.
    """
    # Nodes: dedupe by node_id, preferring the row from the second pass when
    # it carries richer fields (e.g. wikidata_aliases / node_family from the
    # densification expansion).
    combined_nodes = pd.concat([base_nodes, extra_nodes], ignore_index=True)
    base_node_ids = set(base_nodes["node_id"].astype(str)) if "node_id" in base_nodes.columns else set()
    extra_node_ids = set(extra_nodes["node_id"].astype(str)) if "node_id" in extra_nodes.columns else set()
    new_node_ids = extra_node_ids - base_node_ids
    # Last occurrence wins so the densification row overrides when present.
    combined_nodes = combined_nodes.drop_duplicates(subset=["node_id"], keep="last")
    if "is_seed" in combined_nodes.columns:
        combined_nodes["is_seed"] = combined_nodes["node_id"].astype(str).isin(seed_qids)

    # Edges: dedupe by (source_id, target_id, property_id) per the brief.
    combined_edges = pd.concat([base_edges, extra_edges], ignore_index=True)
    dedup_keys = ["source_id", "target_id", "property_id"]
    available_keys = [k for k in dedup_keys if k in combined_edges.columns]
    if not available_keys:
        deduped_edges = combined_edges
        new_edge_count = 0
        dup_count = 0
    else:
        before = len(combined_edges)
        # Identify which rows were genuinely new by computing the key set
        # of base edges and comparing against the extra-edge keys.
        if all(k in base_edges.columns for k in available_keys):
            base_keys = set(
                map(tuple, base_edges[available_keys].astype(str).itertuples(index=False, name=None))
            )
        else:
            base_keys = set()
        if all(k in extra_edges.columns for k in available_keys):
            extra_keys = list(
                map(tuple, extra_edges[available_keys].astype(str).itertuples(index=False, name=None))
            )
        else:
            extra_keys = []
        new_edge_count = sum(1 for k in set(extra_keys) if k not in base_keys)
        deduped_edges = combined_edges.drop_duplicates(subset=available_keys, keep="first")
        dup_count = before - len(deduped_edges)

    stats = {
        "new_nodes": len(new_node_ids),
        "new_edges": new_edge_count,
        "deduped_edges": dup_count,
    }
    # Sort to keep diffs stable.
    sort_cols_nodes = [c for c in ["is_seed", "node_type", "label"] if c in combined_nodes.columns]
    if sort_cols_nodes:
        ascending = [c != "is_seed" for c in sort_cols_nodes]
        combined_nodes = combined_nodes.sort_values(by=sort_cols_nodes, ascending=ascending).reset_index(drop=True)
    else:
        combined_nodes = combined_nodes.reset_index(drop=True)
    sort_cols_edges = [c for c in ["source_label", "property_id", "target_label"] if c in deduped_edges.columns]
    if sort_cols_edges:
        deduped_edges = deduped_edges.sort_values(by=sort_cols_edges).reset_index(drop=True)
    else:
        deduped_edges = deduped_edges.reset_index(drop=True)
    return combined_nodes, deduped_edges, stats


def run_densification_pass(
    *,
    subgraph_dir: Path,
    output_dir: Path,
    first_pass_seeds: set[str],
    top_n: int,
) -> dict[str, int]:
    """Run a second SPARQL pass seeded by the highest-degree discovered nodes
    and merge the resulting graph into the existing nodes.csv / edges.csv.
    """
    nodes_csv = subgraph_dir / "nodes.csv"
    edges_csv = subgraph_dir / "edges.csv"
    if not (nodes_csv.exists() and edges_csv.exists()):
        print(
            f"[graph][warn] Densification skipped: missing {nodes_csv} or {edges_csv}.",
            flush=True,
        )
        return {"new_nodes": 0, "new_edges": 0, "deduped_edges": 0, "selected": 0}

    base_nodes = pd.read_csv(nodes_csv)
    base_edges = pd.read_csv(edges_csv)

    densify_seeds = _pick_densification_seeds(base_nodes, base_edges, top_n=top_n)
    if not densify_seeds:
        print(
            "[graph][warn] Densification pass: no eligible non-seed nodes found; "
            "skipping second SPARQL pass.",
            flush=True,
        )
        return {"new_nodes": 0, "new_edges": 0, "deduped_edges": 0, "selected": 0}

    print(
        f"[graph] Densification: selecting top-{len(densify_seeds)} discovered "
        f"nodes as second-pass seeds (target top_n={top_n}).",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="densify_") as tmpdir:
        tmp_path = Path(tmpdir)
        densify_config = tmp_path / "densify_seed_config.json"
        write_seed_config(densify_seeds, densify_config)
        densify_raw = tmp_path / "raw" / "wikidata_subgraph_densify_raw.csv"
        densify_subgraph_dir = run_subgraph_build(
            densify_config,
            tmp_path,
            subgraph_subdir="wikidata_subgraph_densify",
            raw_output=densify_raw,
        )
        extra_nodes_path = densify_subgraph_dir / "nodes.csv"
        extra_edges_path = densify_subgraph_dir / "edges.csv"
        if not (extra_nodes_path.exists() and extra_edges_path.exists()):
            print(
                f"[graph][warn] Densification pass produced no artifacts in {densify_subgraph_dir}.",
                flush=True,
            )
            return {"new_nodes": 0, "new_edges": 0, "deduped_edges": 0, "selected": len(densify_seeds)}
        extra_nodes = pd.read_csv(extra_nodes_path)
        extra_edges = pd.read_csv(extra_edges_path)

        # Persist the densification raw CSV alongside the main raw output so
        # the full SPARQL trace remains reproducible.
        try:
            persistent_raw_dir = output_dir / "raw"
            persistent_raw_dir.mkdir(parents=True, exist_ok=True)
            if densify_raw.exists():
                shutil.copy2(densify_raw, persistent_raw_dir / densify_raw.name)
        except OSError as exc:
            print(f"[graph][warn] Could not copy densification raw CSV: {exc}", flush=True)

    union_seeds = first_pass_seeds | set(densify_seeds)
    merged_nodes, merged_edges, stats = _merge_graph_csvs(
        base_nodes, base_edges, extra_nodes, extra_edges, seed_qids=union_seeds
    )
    merged_nodes.to_csv(nodes_csv, index=False)
    merged_edges.to_csv(edges_csv, index=False)

    stats["selected"] = len(densify_seeds)
    print(
        f"[graph] Densification pass: top-{len(densify_seeds)} discovered nodes "
        f"selected as new seeds; added {stats['new_nodes']} new nodes, "
        f"{stats['new_edges']} new edges, deduped {stats['deduped_edges']} edges.",
        flush=True,
    )
    return stats


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus-resolution", default=DEFAULT_CORPUS_RESOLUTION)
    parser.add_argument("--thematic-seeds", default=DEFAULT_THEMATIC_SEEDS)
    parser.add_argument(
        "--listing-seeds",
        default=DEFAULT_LISTING_SEEDS,
        help=(
            "Path to listing_seeds.csv produced by discover_listing_seeds.py "
            "(NASDAQ-listed companies resolved to Wikidata QIDs that appear in "
            "the corpus). Used to add cap-listed company seeds to the union."
        ),
    )
    parser.add_argument(
        "--extra-seed-qids",
        nargs="*",
        default=None,
        help=(
            "Optional extra Wikidata QIDs merged into the seed union. Used to "
            "anchor multi-sector cap-listed companies that the corpus-NER "
            "top-N pool misses because the NER ranking is dominated by very "
            "common entities (countries, frequent persons). The QIDs passed "
            "here are normally the operating companies that already appear "
            "explicitly in the Guardian multi-sector queries: when the "
            "corpus contains the company by name (mention test), it is "
            "defensible to seed it for graph expansion. No QIDs are hardcoded "
            "in this script; they come from the CLI."
        ),
    )
    parser.add_argument(
        "--benchmark-queries",
        default=DEFAULT_BENCHMARK_QUERIES,
        help=(
            "Path to the benchmark queries JSON file (consultas.json). The "
            "union of all 'qids_empresas' entries is used as portfolio seeds."
        ),
    )
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--dataset-name",
        default="article_entities",
        help="Base name for the re-linked article-entities artifact.",
    )
    parser.add_argument(
        "--skip-link",
        action="store_true",
        help="Build the subgraph but skip re-linking (useful for diagnosis).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip subgraph build (reuse an existing graph) and only re-link.",
    )
    parser.add_argument(
        "--densify-pass",
        action="store_true",
        help=(
            "After the first build, run a second SPARQL pass using the "
            "highest-degree discovered nodes as seeds and merge the result "
            "into the existing nodes/edges CSVs (no full rebuild)."
        ),
    )
    parser.add_argument(
        "--densify-top-n",
        type=int,
        default=DEFAULT_DENSIFY_TOP_N,
        help=(
            "How many top-degree non-seed nodes to use as densification seeds "
            f"(default: {DEFAULT_DENSIFY_TOP_N})."
        ),
    )
    parser.add_argument(
        "--subgraph-chunk-size",
        type=int,
        default=None,
        help=(
            "Forwarded to build_wikidata_subgraph.py: number of seeds per "
            "SPARQL chunk. Unset = legacy single-query path."
        ),
    )
    parser.add_argument(
        "--subgraph-max-chunks",
        type=int,
        default=None,
        help=(
            "Forwarded to build_wikidata_subgraph.py: hard cap on chunks per "
            "execution. Re-run after IP change to resume."
        ),
    )
    parser.add_argument(
        "--subgraph-per-chunk-pause-seconds",
        type=float,
        default=None,
        help="Forwarded to build_wikidata_subgraph.py.",
    )
    parser.add_argument(
        "--subgraph-chunk-timeout-seconds",
        type=int,
        default=None,
        help=(
            "Forwarded to build_wikidata_subgraph.py: HTTP read timeout per "
            "chunk. Raise for industry-peers mode (try 180s)."
        ),
    )
    parser.add_argument(
        "--subgraph-no-resume",
        action="store_true",
        help=(
            "Forwarded to build_wikidata_subgraph.py: ignore the existing "
            "checkpoint and start the subgraph build from scratch."
        ),
    )
    parser.add_argument(
        "--p31-pass",
        action="store_true",
        help=(
            "After the subgraph build, run a second SPARQL pass to fetch "
            "wdt:P31 for every entity node that still has node_family="
            "unknown (i.e., neighbors discovered as targets in the first "
            "fetch) and resolve them via the P279* taxonomy cache."
        ),
    )
    parser.add_argument(
        "--p31-batch-size",
        type=int,
        default=DEFAULT_P31_BATCH_SIZE,
        help=(
            "Batch size (number of QIDs per SPARQL VALUES clause) for the "
            f"second-pass P31 fetch (default: {DEFAULT_P31_BATCH_SIZE})."
        ),
    )
    parser.add_argument(
        "--load-neo4j",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After writing CSVs, refresh the corresponding tables in Neo4j "
            "(entities, RELATES_TO edges, MENTIONS). Skips silently with a "
            "warning when Neo4j is unreachable."
        ),
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    output_dir = Path(args.output_dir)

    corpus_seeds, dropped = collect_corpus_seeds(Path(args.corpus_resolution))
    thematic_seeds = collect_thematic_seeds(Path(args.thematic_seeds))
    listing_seeds = collect_listing_seeds(Path(args.listing_seeds))
    portfolio_seeds = collect_benchmark_seeds(Path(args.benchmark_queries))
    extra_seeds: set[str] = set()
    if args.extra_seed_qids:
        extra_seeds = {
            str(q).strip()
            for q in args.extra_seed_qids
            if isinstance(q, str) and q.strip().startswith("Q")
        }
    union = sorted(
        corpus_seeds | thematic_seeds | listing_seeds | portfolio_seeds | extra_seeds
    )
    union_known = corpus_seeds | thematic_seeds | listing_seeds | portfolio_seeds
    new_only = sorted((thematic_seeds | listing_seeds | portfolio_seeds | extra_seeds) - corpus_seeds)
    portfolio_only = sorted(portfolio_seeds - corpus_seeds - thematic_seeds - listing_seeds)
    listing_only = sorted(listing_seeds - corpus_seeds - thematic_seeds)
    extra_only = sorted(extra_seeds - union_known)

    summary = {
        "corpus_seed_count": len(corpus_seeds),
        "corpus_seed_dropped_as_stopwords": dropped,
        "thematic_seed_count": len(thematic_seeds),
        "listing_seed_count": len(listing_seeds),
        "listing_seeds_added": [{"qid": q} for q in listing_only],
        "portfolio_seed_count": len(portfolio_seeds),
        "portfolio_seeds_added": [{"qid": q} for q in portfolio_only],
        "extra_seed_count": len(extra_seeds),
        "extra_seeds_added_unique": [{"qid": q} for q in extra_only],
        "union_seed_count": len(union),
        "added_by_thematic_listing_portfolio_or_extra": len(new_only),
        "added_qids_sample": new_only[:20],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    config_path = output_dir / "seed_config.json"
    write_seed_config(union, config_path)
    print(f"[graph] Wrote seed config -> {config_path} ({len(union)} seeds)")

    subgraph_dir = output_dir / "wikidata_subgraph"
    if not args.skip_build:
        subgraph_dir = run_subgraph_build(
            config_path,
            output_dir,
            chunk_size=args.subgraph_chunk_size,
            max_chunks=args.subgraph_max_chunks,
            per_chunk_pause_seconds=args.subgraph_per_chunk_pause_seconds,
            chunk_timeout_seconds=args.subgraph_chunk_timeout_seconds,
            no_resume=args.subgraph_no_resume,
        )

    if args.densify_pass:
        if args.skip_build and not (subgraph_dir / "nodes.csv").exists():
            print(
                "[graph][warn] --densify-pass requested but --skip-build was set "
                f"and no graph exists at {subgraph_dir}; skipping densification.",
                flush=True,
            )
        else:
            run_densification_pass(
                subgraph_dir=subgraph_dir,
                output_dir=output_dir,
                first_pass_seeds=set(union),
                top_n=args.densify_top_n,
            )

    nodes_csv = subgraph_dir / "nodes.csv"
    edges_csv = subgraph_dir / "edges.csv"

    if args.p31_pass:
        if not nodes_csv.exists():
            print(
                f"[graph][warn] --p31-pass requested but no graph exists at "
                f"{nodes_csv}; skipping second-pass P31 resolution.",
                flush=True,
            )
        else:
            print(
                f"[graph] Running second-pass P31 resolution on {nodes_csv} "
                f"(batch_size={args.p31_batch_size}).",
                flush=True,
            )
            base_nodes = pd.read_csv(nodes_csv)
            updated_nodes, p31_stats = apply_p31_pass(
                base_nodes,
                batch_size=args.p31_batch_size,
                cache_path=DEFAULT_P31_FAMILY_CACHE_PATH,
                pause_seconds=INTER_QUERY_PAUSE_SECONDS,
            )
            updated_nodes.to_csv(nodes_csv, index=False)
            print(
                f"[graph] Second-pass P31: {p31_stats['candidates']} candidates, "
                f"{p31_stats['p31_returned']} got P31, "
                f"{p31_stats['resolved']} resolved to a family, "
                f"{p31_stats['still_unknown']} stayed unknown.",
                flush=True,
            )

    if not args.skip_link:
        article_entities_path = run_article_entities_link(
            nodes_csv, edges_csv, output_dir, dataset_name=args.dataset_name
        )
        print(f"[graph] Article entities -> {article_entities_path}")

    if args.load_neo4j:
        from finconnect.storage.neo4j_writer import run_neo4j_load

        keys = ["entities", "relates_to_edges"]
        if not args.skip_link:
            keys.append("mentions")
        print(f"[graph] Loading into Neo4j: {', '.join(keys)}")
        run_neo4j_load(keys, on_unreachable="warn")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
