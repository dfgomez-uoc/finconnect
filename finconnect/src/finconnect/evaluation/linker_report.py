"""Evaluation helpers for entity linking reports."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class LinkingGoldEntry:
    article_id: str
    node_id: str
    node_family: str


def load_linking_gold_annotations(path: Path) -> list[LinkingGoldEntry]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    records: list[LinkingGoldEntry] = []
    for item in payload:
        records.append(
            LinkingGoldEntry(
                article_id=str(item["article_id"]),
                node_id=str(item["node_id"]),
                node_family=str(item.get("node_family") or "unknown"),
            )
        )
    return records


def compute_linking_metrics(
    predictions: pd.DataFrame,
    gold_entries: list[LinkingGoldEntry],
) -> dict[str, object]:
    gold_pairs = {(entry.article_id, entry.node_id) for entry in gold_entries}
    pred_pairs = {
        (str(row.article_id), str(row.node_id))
        for row in predictions.itertuples(index=False)
    }

    tp = len(pred_pairs & gold_pairs)
    fp = len(pred_pairs - gold_pairs)
    fn = len(gold_pairs - pred_pairs)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = _f1(precision, recall)

    per_family: dict[str, dict[str, float]] = {}
    families = sorted({entry.node_family for entry in gold_entries})
    for family in families:
        family_gold = {(entry.article_id, entry.node_id) for entry in gold_entries if entry.node_family == family}
        family_pred = {
            (str(row.article_id), str(row.node_id))
            for row in predictions.itertuples(index=False)
            if str(getattr(row, "node_family", "unknown")) == family
        }
        family_tp = len(family_pred & family_gold)
        family_fp = len(family_pred - family_gold)
        family_fn = len(family_gold - family_pred)
        family_precision = family_tp / (family_tp + family_fp) if (family_tp + family_fp) else 0.0
        family_recall = family_tp / (family_tp + family_fn) if (family_tp + family_fn) else 0.0
        per_family[family] = {
            "precision": family_precision,
            "recall": family_recall,
            "f1": _f1(family_precision, family_recall),
            "gold_links": len(family_gold),
            "predicted_links": len(family_pred),
        }

    return {
        "status": "computed",
        "gold_links": len(gold_pairs),
        "predicted_links": len(pred_pairs),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_family": per_family,
    }


def render_linking_report(metrics: dict[str, object]) -> str:
    lines = [
        "# FinConnect entity linking report",
        "",
    ]
    for key in [
        "gold_links",
        "predicted_links",
        "true_positives",
        "false_positives",
        "false_negatives",
        "precision",
        "recall",
        "f1",
    ]:
        lines.append(f"- `{key}`: {metrics.get(key)}")
    lines.append("")
    lines.append("## Per family")
    lines.append("")
    for family, values in metrics.get("per_family", {}).items():
        lines.append(f"- `{family}`: `{values}`")
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _f1(precision: float, recall: float) -> float:
    if precision + recall == 0.0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
