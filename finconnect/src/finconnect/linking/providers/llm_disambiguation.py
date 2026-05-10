"""LLM disambiguation for the hybrid linker (Stage 3).

Picks the single best knowledge-graph node for an ambiguous mention given
the candidates produced by the upstream stages and an article snippet for
context. Provider-agnostic: the actual LLM call is delegated to
``finconnect.llm.clients`` so adding a new provider only touches that
subpackage. JSONL cache is shared with the news summariser
(``finconnect.llm.cache``).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from finconnect.llm.cache import JsonlCache, hash_key
from finconnect.llm.clients import (
    LLMClient,
    LLMResponseError,
    build_llm_client,
)


SYSTEM_PROMPT = """You are an entity linker for finance news about the semiconductor industry.
Given an article snippet and a list of candidate entities from a curated knowledge graph,
return the single best node_id for the given mention, or "NONE" if no candidate fits
the article context.

Rules:
- Prefer a company candidate only if the article is clearly about that company's
  business (fabs, earnings, product, regulation targeting them).
- A mention of an ambiguous term (e.g. "Delta", "Apple") inside generic financial
  copy without company-specific context must return "NONE".
- Geography or regulation candidates are valid only if the article ties the
  mention to the semiconductor supply chain.
"""

# Schema for the structured response. ``node_id`` is a string (not nullable
# enum) so providers without rich enum support still validate correctly;
# the literal string ``"NONE"`` is interpreted by the parser below.
_DECISION_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "node_id": {
            "type": "string",
            "description": "Best candidate node_id, or 'NONE' if no fit.",
        },
        "confidence": {
            "type": "number",
            "description": "Confidence in the chosen node_id, 0.0 to 1.0.",
        },
        "reason": {
            "type": "string",
            "description": "Short justification (≤ 200 chars).",
        },
    },
    "required": ["node_id", "confidence", "reason"],
}


@dataclass(frozen=True)
class LLMCandidate:
    node_id: str
    label: str
    family: str
    description: str = ""


@dataclass(frozen=True)
class LLMDecision:
    node_id: str | None  # ``None`` when the model returned "NONE".
    confidence: float
    reason: str


class LLMDisambiguator(Protocol):
    name: str

    def disambiguate(
        self,
        *,
        article_title: str,
        snippet: str,
        mention: str,
        candidates: list[LLMCandidate],
    ) -> LLMDecision:
        ...


class DebugLLMDisambiguator:
    """Picks the first candidate with fixed confidence. For tests and ablations."""

    name = "debug"

    def disambiguate(
        self,
        *,
        article_title: str,  # noqa: ARG002
        snippet: str,  # noqa: ARG002
        mention: str,  # noqa: ARG002
        candidates: list[LLMCandidate],
    ) -> LLMDecision:
        if not candidates:
            return LLMDecision(node_id=None, confidence=0.0, reason="no candidates")
        return LLMDecision(
            node_id=candidates[0].node_id, confidence=0.9, reason="debug-first"
        )


class NullLLMDisambiguator:
    """Drops every ambiguous candidate instead of picking one.

    Used in the 'LLM off' ablation so the coverage gains of Stage 2 NER can
    be measured cleanly without the debug picker masking as an LLM.
    """

    name = "off"

    def disambiguate(
        self,
        *,
        article_title: str,  # noqa: ARG002
        snippet: str,  # noqa: ARG002
        mention: str,  # noqa: ARG002
        candidates: list[LLMCandidate],  # noqa: ARG002
    ) -> LLMDecision:
        return LLMDecision(node_id=None, confidence=0.0, reason="llm_off")


class LLMBackedDisambiguator:
    """LLM-driven disambiguator with JSONL cache and provider-agnostic backend.

    The cache key hashes ``(mention, snippet, sorted candidate ids, provider,
    model)`` so two runs with identical inputs return the same decision
    without re-spending tokens. Switching providers or models invalidates
    the relevant cache rows automatically.
    """

    def __init__(
        self,
        *,
        client: LLMClient,
        cache_path: Path = Path("data/cache/llm_disambiguation.jsonl"),
        max_tokens: int = 200,
    ) -> None:
        self._client = client
        self._cache = JsonlCache(cache_path)
        self._max_tokens = max_tokens

    @property
    def name(self) -> str:
        return f"{self._client.provider}-llm"

    def disambiguate(
        self,
        *,
        article_title: str,
        snippet: str,
        mention: str,
        candidates: list[LLMCandidate],
    ) -> LLMDecision:
        if not candidates:
            return LLMDecision(node_id=None, confidence=0.0, reason="no candidates")

        key = hash_key(
            {
                "task": "disambiguation",
                "mention": mention.lower().strip(),
                "snippet": snippet.lower().strip()[:600],
                "candidates": sorted(c.node_id for c in candidates),
                "provider": self._client.provider,
                "model": self._client.model,
            }
        )
        cached = self._cache.get(key)
        if cached is not None:
            return LLMDecision(
                node_id=cached.get("node_id"),
                confidence=float(cached.get("confidence", 0.0)),
                reason=str(cached.get("reason", "cached")),
            )

        candidate_lines = "\n".join(
            f"- {c.node_id} ({c.family}): {c.label} — {c.description}"
            for c in candidates
        )
        user_prompt = (
            f"Article title: {article_title}\n"
            f"Article snippet (around the mention):\n{snippet}\n\n"
            f'Mention: "{mention}"\n'
            f"Candidates:\n{candidate_lines}"
        )
        try:
            data = self._client.complete_structured(
                system=SYSTEM_PROMPT,
                user=user_prompt,
                schema=_DECISION_SCHEMA,
                max_tokens=self._max_tokens,
                temperature=0.0,
            )
        except LLMResponseError:
            return LLMDecision(node_id=None, confidence=0.0, reason="parse_error")

        decision = _decision_from_payload(data)
        self._cache.set(
            key,
            {
                "node_id": decision.node_id,
                "confidence": decision.confidence,
                "reason": decision.reason,
            },
        )
        return decision


def build_llm_disambiguator(name: str = "debug") -> LLMDisambiguator:
    """Map a CLI/config value to a concrete disambiguator.

    Accepted values: ``off`` (NullLLMDisambiguator), ``debug``
    (DebugLLMDisambiguator), or a provider name registered in
    ``llm.clients`` (e.g. ``anthropic``, ``google``).
    """
    key = name.strip().lower()
    if key == "off":
        return NullLLMDisambiguator()
    if key == "debug":
        return DebugLLMDisambiguator()
    return LLMBackedDisambiguator(client=build_llm_client(key))


def _decision_from_payload(data: dict) -> LLMDecision:
    raw_node_id = data.get("node_id")
    if isinstance(raw_node_id, str) and raw_node_id.strip().upper() == "NONE":
        node_id: str | None = None
    elif isinstance(raw_node_id, str) and raw_node_id.strip():
        node_id = raw_node_id.strip()
    else:
        node_id = None
    return LLMDecision(
        node_id=node_id,
        confidence=float(data.get("confidence", 0.0) or 0.0),
        reason=str(data.get("reason", ""))[:200],
    )
