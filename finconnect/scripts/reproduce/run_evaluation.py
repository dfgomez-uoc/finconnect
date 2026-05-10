#!/usr/bin/env python3
"""Single-command reproducible evaluation runner.

Loads `data/conjunto_evaluacion/harness_config.json`, runs the linking
report and the retrieval report against the canonical unversioned
artefacts, and prints the combined snapshot hash plus headline metrics.

The snapshot hash is the SHA-256 of all input files concatenated; identical
inputs produce an identical hash across runs, so memoria numbers can be
reproduced bit-for-bit on a clean checkout.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / "finconnect" / "scripts"
REPRODUCE = SCRIPTS / "reproduce"
PIPELINE_EVAL = SCRIPTS / "pipeline" / "evaluation"
CONFIG_PATH = REPO_ROOT / "data" / "conjunto_evaluacion" / "harness_config.json"
RETRIEVAL_REPORT_JSON = REPO_ROOT / "data" / "conjunto_evaluacion" / "reportes" / "retrieval_report.json"


def _run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}", flush=True)
    result = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main() -> int:
    if not CONFIG_PATH.exists():
        raise SystemExit(f"missing harness config at {CONFIG_PATH}")
    config = json.loads(CONFIG_PATH.read_text())

    _run([sys.executable, str(REPRODUCE / "check_pipeline_artifacts.py")])
    _run([sys.executable, str(PIPELINE_EVAL / "build_linker_evaluation_report.py")])
    retrieval_cmd = [
        sys.executable,
        str(PIPELINE_EVAL / "build_retrieval_report.py"),
        "--provider",
        config["provider"],
        "--top-k",
        str(config["top_k"]),
        "--max-hops",
        str(config["max_hops"]),
        "--hybrid-depth",
        str(config["hybrid_depth"]),
        "--hybrid-rrf-k",
        str(config["hybrid_rrf_k"]),
        "--audit-size",
        str(config["audit_size"]),
        "--metric-thresholds",
        *[str(x) for x in config["metric_thresholds"]],
        "--bidirectional-relations",
        *config["bidirectional_relations"],
    ]
    _run(retrieval_cmd)

    report = json.loads(RETRIEVAL_REPORT_JSON.read_text())
    snapshot = report.get("config", {}).get("snapshot", {})
    summary = report.get("comparative_summary", {}).get("systems", {})
    print("\n=== snapshot ===")
    print(f"combined_sha256: {snapshot.get('combined_sha256')}")
    print("\n=== headline nDCG@10 ===")
    for name, m in summary.items():
        if isinstance(m, dict) and "mean_ndcg_at_k" in m:
            print(f"  {name:22s} {m['mean_ndcg_at_k']:.4f}  (n={m['computed_queries']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
