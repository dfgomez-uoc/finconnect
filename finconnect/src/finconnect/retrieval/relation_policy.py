"""Versioned relation policy helpers for GraphRAG retrieval.

The project started with hardcoded relation-weight dictionaries. v5 keeps
backward compatibility with that shape, but introduces an explicit policy file
that also controls hop limits, reverse traversal, and explanation templates.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class RelationRule:
    """One relation entry from a versioned retrieval policy."""

    relation_id: str
    relation_label: str
    default_weight: float
    max_hops_allowed: int
    enabled: bool = True
    bidirectional: bool = False
    fallback_only: bool = False
    explanation_template: str | None = None


@dataclass(frozen=True)
class RelationPolicy:
    """Retrieval policy loaded from JSON or built in code."""

    policy_id: str
    description: str
    relations: dict[str, RelationRule]

    def enabled_relation_ids(self, include_fallback: bool = False) -> set[str]:
        enabled: set[str] = set()
        for relation_id, rule in self.relations.items():
            if not rule.enabled:
                continue
            if rule.fallback_only and not include_fallback:
                continue
            enabled.add(relation_id)
        return enabled

    def relation_weights(self, include_fallback: bool = False) -> dict[str, float]:
        return {
            relation_id: rule.default_weight
            for relation_id, rule in self.relations.items()
            if relation_id in self.enabled_relation_ids(include_fallback=include_fallback)
        }

    def relation_max_hops(self, include_fallback: bool = False) -> dict[str, int]:
        return {
            relation_id: rule.max_hops_allowed
            for relation_id, rule in self.relations.items()
            if relation_id in self.enabled_relation_ids(include_fallback=include_fallback)
        }

    def bidirectional_relation_ids(self, include_fallback: bool = False) -> set[str]:
        return {
            relation_id
            for relation_id, rule in self.relations.items()
            if relation_id in self.enabled_relation_ids(include_fallback=include_fallback)
            and rule.bidirectional
        }

    def explanation_template(self, relation_id: str) -> str | None:
        rule = self.relations.get(relation_id)
        if rule is None:
            return None
        return rule.explanation_template


def load_relation_policy(path: Path) -> RelationPolicy:
    """Load a relation policy from a versioned JSON file."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    relations_payload = payload.get("relations", {})
    relations: dict[str, RelationRule] = {}
    for relation_id, item in relations_payload.items():
        relations[str(relation_id)] = RelationRule(
            relation_id=str(item.get("relation_id") or relation_id),
            relation_label=str(item.get("relation_label") or relation_id),
            default_weight=float(item.get("default_weight", 0.5)),
            max_hops_allowed=int(item.get("max_hops_allowed", 1)),
            enabled=bool(item.get("enabled", True)),
            bidirectional=bool(item.get("bidirectional", False)),
            fallback_only=bool(item.get("fallback_only", False)),
            explanation_template=(
                str(item["explanation_template"])
                if item.get("explanation_template") is not None
                else None
            ),
        )
    return RelationPolicy(
        policy_id=str(payload.get("policy_id") or path.stem),
        description=str(payload.get("description") or ""),
        relations=relations,
    )


def build_relation_policy_from_weights(
    *,
    policy_id: str,
    description: str,
    relation_weights: dict[str, float],
    bidirectional_relation_ids: set[str] | None = None,
    relation_max_hops: dict[str, int] | None = None,
) -> RelationPolicy:
    """Create a policy from the legacy hardcoded dictionaries."""

    relation_max_hops = relation_max_hops or {}
    bidirectional_relation_ids = bidirectional_relation_ids or set()
    relations: dict[str, RelationRule] = {}
    for relation_id, weight in relation_weights.items():
        relations[str(relation_id)] = RelationRule(
            relation_id=str(relation_id),
            relation_label=str(relation_id),
            default_weight=float(weight),
            max_hops_allowed=int(relation_max_hops.get(str(relation_id), 2)),
            enabled=True,
            bidirectional=str(relation_id) in bidirectional_relation_ids,
        )
    return RelationPolicy(
        policy_id=policy_id,
        description=description,
        relations=relations,
    )
