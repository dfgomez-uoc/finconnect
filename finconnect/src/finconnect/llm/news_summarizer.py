"""Generation layer used by the local review UI and the qualitative demo.

Two entry points sit on top of the shared provider-agnostic LLM client:

- ``LLMNewsSummarizer.summarise(query, portfolio, articles)`` — returns a
  short briefing plus a per-article note. Used by the local review UI.
- ``synthesize_for_query(query, retrieved_docs, retriever_name)`` — returns
  a free-form synthesis with inline ``[id=...]`` citations and a paths
  table extracted from the retriever's explainability fields. Used by
  ``run_generation_demo.py`` for the manuscript's qualitative figures.

Retrieval is what the evaluation harness measures; this module implements
the generation layer on top, so it is qualitative and feature-flagged.
Both entry points share the same JSONL cache layout and the same provider
abstraction (``finconnect.llm.clients``); switching providers is a one-line
change and adding a new provider only touches ``llm/clients/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Protocol

from finconnect.llm.cache import JsonlCache, hash_key
from finconnect.llm.clients import (
    LLMClient,
    LLMResponseError,
    Provider,
    build_llm_client,
)


SYSTEM_PROMPT_BRIEFING = """You are a finance-news analyst writing short briefings for a portfolio manager.
Given a user query and the top retrieved articles, produce:
- A 3-4 sentence synthesis covering the common thread and portfolio implications.
- A per-article note (max 25 words) explaining why each article matters here.

Rules:
- Use the exact article_id strings provided (including any "sha256:" prefix).
- Do not invent facts beyond the article titles and snippets provided.
- If an article is weakly relevant, say so in one short phrase.
- Keep sentences crisp and actionable. No marketing language.
"""

# Per-article notes are returned as a list (rather than a dict keyed by
# article_id) so the JSON schema can fully describe the response shape;
# Gemini's response_schema cannot constrain dict keys.
_BRIEFING_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "synthesis": {
            "type": "string",
            "description": "3-4 sentence cross-article synthesis.",
        },
        "per_article": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "article_id": {"type": "string"},
                    "note": {
                        "type": "string",
                        "description": "Single sentence, max 25 words.",
                    },
                },
                "required": ["article_id", "note"],
            },
        },
    },
    "required": ["synthesis", "per_article"],
}


@dataclass(frozen=True)
class NewsSummaryResult:
    synthesis: str
    per_article: dict[str, str]
    cached: bool = False


class NewsSummarizer(Protocol):
    name: str
    enabled: bool

    def summarise(
        self,
        *,
        query_text: str,
        portfolio_labels: list[str],
        articles: list[dict[str, object]],
    ) -> NewsSummaryResult | None:
        ...


class DisabledNewsSummarizer:
    """No-op summariser used when the feature is off."""

    name = "disabled"
    enabled = False

    def summarise(
        self,
        *,
        query_text: str,  # noqa: ARG002
        portfolio_labels: list[str],  # noqa: ARG002
        articles: list[dict[str, object]],  # noqa: ARG002
    ) -> NewsSummaryResult | None:
        return None


class LLMNewsSummarizer:
    """Briefing summariser cached by ``(query, portfolio, article_ids, model)``.

    Provider-agnostic: the actual model call is delegated to ``LLMClient``.
    Switching to Google is ``LLMNewsSummarizer(client=build_llm_client("google"))``.
    """

    enabled = True

    def __init__(
        self,
        *,
        client: LLMClient,
        cache_path: Path = Path("data/cache/news_summaries.jsonl"),
        max_tokens: int = 900,
        max_articles: int = 10,
    ) -> None:
        self._client = client
        self._cache = JsonlCache(cache_path)
        self._max_tokens = max_tokens
        self._max_articles = max_articles

    @property
    def name(self) -> str:
        return f"{self._client.provider}-news-summary"

    def summarise(
        self,
        *,
        query_text: str,
        portfolio_labels: list[str],
        articles: list[dict[str, object]],
    ) -> NewsSummaryResult | None:
        if not articles:
            return None
        trimmed = articles[: self._max_articles]

        key = hash_key(
            {
                "task": "briefing",
                "query": query_text.lower().strip(),
                "portfolio": sorted(label.lower() for label in portfolio_labels),
                "articles": sorted(str(a.get("article_id", "")) for a in trimmed),
                "provider": self._client.provider,
                "model": self._client.model,
            }
        )
        cached = self._cache.get(key)
        if cached is not None:
            return NewsSummaryResult(
                synthesis=str(cached.get("synthesis", "")),
                per_article={
                    str(k): str(v) for k, v in cached.get("per_article", {}).items()
                },
                cached=True,
            )

        user_prompt = _format_briefing_prompt(query_text, portfolio_labels, trimmed)
        try:
            data = self._client.complete_structured(
                system=SYSTEM_PROMPT_BRIEFING,
                user=user_prompt,
                schema=_BRIEFING_SCHEMA,
                max_tokens=self._max_tokens,
                temperature=0.0,
            )
        except LLMResponseError:
            return NewsSummaryResult(
                synthesis="(model returned no valid response)",
                per_article={},
            )

        per_article = _filter_to_input_ids(data.get("per_article"), trimmed)
        value = {
            "synthesis": str(data.get("synthesis", "")),
            "per_article": per_article,
        }
        self._cache.set(key, value)
        return NewsSummaryResult(
            synthesis=value["synthesis"],
            per_article=value["per_article"],
            cached=False,
        )


def build_news_summarizer(name: str = "off") -> NewsSummarizer:
    """Map a CLI/config value to a concrete summariser.

    Accepted values: ``off`` / ``disabled`` (no-op), or a provider name
    registered in ``llm.clients`` (e.g. ``anthropic``, ``google``).
    """
    key = name.strip().lower()
    if key in {"off", "disabled"}:
        return DisabledNewsSummarizer()
    return LLMNewsSummarizer(client=build_llm_client(key))


def _format_briefing_prompt(
    query_text: str,
    portfolio_labels: list[str],
    articles: list[dict[str, object]],
) -> str:
    article_lines = []
    for article in articles:
        aid = str(article.get("article_id", ""))
        title = str(article.get("title") or "(no title)")
        summary = str(article.get("summary") or "")[:300]
        provenance = str(article.get("retrieval_sources") or "")
        article_lines.append(
            f"- {aid} [{provenance}] | {title}"
            + (f" | {summary}" if summary else "")
        )
    portfolio = ", ".join(portfolio_labels) if portfolio_labels else "(none)"
    return (
        f"Query: {query_text}\n"
        f"Portfolio: {portfolio}\n\n"
        "Top retrieved articles:\n"
        + "\n".join(article_lines)
    )


def _filter_to_input_ids(
    raw_notes: object,
    articles: list[dict[str, object]],
) -> dict[str, str]:
    """Drop any article_id the model invented; keep only those in the input set."""
    expected = {
        str(a.get("article_id", "")) for a in articles if a.get("article_id")
    }
    notes: dict[str, str] = {}
    if not isinstance(raw_notes, list):
        return notes
    for item in raw_notes:
        if not isinstance(item, dict):
            continue
        aid = str(item.get("article_id", ""))
        note = str(item.get("note", ""))
        if aid in expected and note:
            notes[aid] = note
    return notes


# ---------------------------------------------------------------------------
# Demo synthesis layer used by ``scripts/run_generation_demo.py``
# ---------------------------------------------------------------------------


SYNTHESIS_DEMO_TEMPERATURE = 0.2
SYNTHESIS_DEMO_MAX_TOKENS = 600

SYNTHESIS_PROMPT_TEMPLATE = """You are summarizing financial news for a portfolio analyst.

Query: {query}

Retrieved articles:
{numbered_articles}

Write a 4-6 sentence synthesis that:
- Identifies which retrieved articles are most relevant to the portfolio query.
- States explicitly the connection between each cited article and the query.
- Cites article ids inline as [id=...].
- Does not invent facts not present in the retrieved articles.

If none of the retrieved articles are relevant, say so explicitly."""

# Tiny schema: a single string field. We use structured output anyway so the
# response is guaranteed JSON-shaped instead of free text wrapped in prose.
_SYNTHESIS_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "synthesis_text": {
            "type": "string",
            "description": "4-6 sentence synthesis with inline [id=...] citations.",
        },
    },
    "required": ["synthesis_text"],
}


@dataclass(frozen=True)
class PathRow:
    seed: str
    relation: str
    entity: str
    article_id: str
    depth: int
    score: float


@dataclass(frozen=True)
class SynthesisResult:
    """Output of the demo synthesis layer.

    ``paths_table`` is populated only when the retriever exposes graph paths
    (``graphrag_qa_paths`` or ``explainability_paths``). ``provider`` and
    ``model`` record exactly which LLM produced ``synthesis_text`` so the UI
    and the demo report can label the figure.
    """

    query: str
    retriever_name: str
    synthesis_text: str
    provider: str = ""
    model: str = ""
    paths_table: list[PathRow] = field(default_factory=list)
    cached: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "query": self.query,
            "retriever_name": self.retriever_name,
            "synthesis_text": self.synthesis_text,
            "provider": self.provider,
            "model": self.model,
            "paths_table": [
                {
                    "seed": row.seed,
                    "relation": row.relation,
                    "entity": row.entity,
                    "article_id": row.article_id,
                    "depth": int(row.depth),
                    "score": float(row.score),
                }
                for row in self.paths_table
            ],
            "cached": bool(self.cached),
        }


def synthesize_for_query(
    *,
    query: str,
    retrieved_docs: list[dict[str, object]],
    retriever_name: str,
    cache_path: Path = Path("data/cache/synthesis_demo.jsonl"),
    provider: Provider = "anthropic",
    model: str | None = None,
    max_articles: int = 5,
    max_tokens: int = SYNTHESIS_DEMO_MAX_TOKENS,
    temperature: float = SYNTHESIS_DEMO_TEMPERATURE,
    client: LLMClient | None = None,
) -> SynthesisResult:
    """Run the demo synthesis layer over the top-k retrieved documents.

    Side-effect-free wrapper over the LLM client with a JSONL cache so
    repeated invocations on the same ``(query, retriever, model)`` do not
    re-spend tokens. Path rows come from ``retrieved_docs`` (not from the
    prompt) and are returned alongside the synthesis text.
    """
    client = client or build_llm_client(provider, model=model)

    if not retrieved_docs:
        return SynthesisResult(
            query=query,
            retriever_name=retriever_name,
            synthesis_text="(no retrieved documents)",
            provider=client.provider,
            model=client.model,
            paths_table=[],
            cached=False,
        )

    trimmed = retrieved_docs[:max_articles]
    cache = JsonlCache(cache_path)
    key = hash_key(
        {
            "task": "synthesis",
            "query": query.strip().lower(),
            "retriever": retriever_name,
            "provider": client.provider,
            "model": client.model,
            "articles": [str(doc.get("article_id", "")) for doc in trimmed],
        }
    )
    cached_value = cache.get(key)
    if cached_value is not None:
        return SynthesisResult(
            query=query,
            retriever_name=retriever_name,
            synthesis_text=str(cached_value.get("synthesis_text", "")),
            provider=client.provider,
            model=client.model,
            paths_table=_extract_paths_table(trimmed),
            cached=True,
        )

    prompt = SYNTHESIS_PROMPT_TEMPLATE.format(
        query=query,
        numbered_articles=_format_articles_for_prompt(trimmed),
    )
    try:
        data = client.complete_structured(
            system=(
                "You are a careful financial-news synthesiser. "
                "Always reply with strict JSON matching the requested schema."
            ),
            user=prompt,
            schema=_SYNTHESIS_SCHEMA,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        text = str(data.get("synthesis_text", "")).strip()
    except LLMResponseError:
        text = "(model returned no valid response)"

    cache.set(key, {"synthesis_text": text})
    return SynthesisResult(
        query=query,
        retriever_name=retriever_name,
        synthesis_text=text,
        provider=client.provider,
        model=client.model,
        paths_table=_extract_paths_table(trimmed),
        cached=False,
    )


def _format_articles_for_prompt(documents: list[dict[str, object]]) -> str:
    lines: list[str] = []
    for index, doc in enumerate(documents, start=1):
        article_id = str(doc.get("article_id", ""))
        title = str(doc.get("title") or "(no title)")
        excerpt = _three_sentence_excerpt(str(doc.get("summary") or ""))
        lines.append(f"{index}. [id={article_id}] {title}\n   {excerpt}")
    return "\n".join(lines)


def _three_sentence_excerpt(text: str) -> str:
    if not text:
        return "(no summary available)"
    chunks = text.replace("\n", " ").split(". ")
    excerpt = ". ".join(chunks[:3]).strip()
    if not excerpt.endswith("."):
        excerpt += "."
    return excerpt[:600]


def _extract_paths_table(documents: list[dict[str, object]]) -> list[PathRow]:
    rows: list[PathRow] = []
    for doc in documents:
        article_id = str(doc.get("article_id", ""))
        paths = doc.get("graphrag_qa_paths") or doc.get("explainability_paths") or []
        if isinstance(paths, str):
            try:
                paths = json.loads(paths)
            except json.JSONDecodeError:
                paths = []
        for path in paths or []:
            if not isinstance(path, dict):
                continue
            relation_value = path.get("relation")
            if not relation_value:
                relations_list = path.get("relations") or []
                if isinstance(relations_list, list) and relations_list:
                    relation_value = "; ".join(str(r) for r in relations_list)
                else:
                    relation_value = "self"
            entity_value = path.get("node") or path.get("entity")
            if not entity_value:
                path_label = str(path.get("path", ""))
                entity_value = path_label.split(" -> ")[-1] if path_label else ""
            rows.append(
                PathRow(
                    seed=str(path.get("seed", "")),
                    relation=str(relation_value),
                    entity=str(entity_value),
                    article_id=article_id,
                    depth=int(path.get("depth", 0) or 0),
                    score=float(path.get("score", 0.0) or 0.0),
                )
            )
    return rows
