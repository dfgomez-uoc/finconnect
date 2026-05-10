#!/usr/bin/env python3
"""Build a deduplicated annotation pool from a retrieval report."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.pool import build_candidate_pool
from finconnect.evaluation.pool import build_blind_annotation_queue
from finconnect.evaluation.pool import extract_false_negative_audit


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a candidate annotation pool (experimental helper).")
    parser.add_argument(
        "--report-json",
        required=True,
        help="Retrieval report JSON.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output pool JSON.",
    )
    parser.add_argument(
        "--blind-output",
        default=None,
        help="Optional blind annotation queue JSON.",
    )
    parser.add_argument(
        "--audit-output",
        default=None,
        help="Optional false-negative audit JSON.",
    )
    parser.add_argument(
        "--include-false-negative-audit",
        action="store_true",
        help="Include report false-negative audit items in the combined pool.",
    )
    parser.add_argument(
        "--annotation-version",
        default="gold-v4",
        help="Annotation version prefilled in the blind review queue when --blind-output is used.",
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()
    report_path = Path(args.report_json)
    output_path = Path(args.output)
    report_payload = json.loads(report_path.read_text(encoding="utf-8"))
    pool = build_candidate_pool(
        report_payload,
        include_false_negative_audit=args.include_false_negative_audit,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(pool, indent=2, ensure_ascii=False), encoding="utf-8")

    summary: dict[str, object] = {
        "candidates": len(pool),
        "output": str(output_path),
    }

    if args.blind_output:
        blind_output_path = Path(args.blind_output)
        blind_queue = build_blind_annotation_queue(
            pool,
            annotation_version=args.annotation_version,
        )
        blind_output_path.parent.mkdir(parents=True, exist_ok=True)
        blind_output_path.write_text(
            json.dumps(blind_queue, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary["blind_output"] = str(blind_output_path)
        summary["blind_candidates"] = len(blind_queue)
        summary["annotation_version"] = args.annotation_version

    if args.audit_output:
        audit_output_path = Path(args.audit_output)
        audit_records = extract_false_negative_audit(report_payload)
        audit_output_path.parent.mkdir(parents=True, exist_ok=True)
        audit_output_path.write_text(
            json.dumps(audit_records, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        summary["audit_output"] = str(audit_output_path)
        summary["audit_candidates"] = len(audit_records)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
