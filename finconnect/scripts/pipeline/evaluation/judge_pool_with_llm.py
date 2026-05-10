#!/usr/bin/env python3
"""LLM-as-judge for the FinConnect evaluation pool.

Permanent companion to ``build_bootstrap_judgments.py``. Reads a candidate
pool produced by ``build_evaluation_pool.py``, then for each (query, article)
pair NOT already present in ``--existing-judgments`` asks an LLM to assign
a 0-3 relevance label per ``data/conjunto_evaluacion/criterio_relevancia.md``.

Anthropic primary / Google fallback by default -- chosen for coherence with
the existing canonical judgments (annotated with claude-sonnet-4-6 /
claude-haiku-4-5). Same juez = comparability with v1 ``judgments.json``.
To run, set ``ANTHROPIC_API_KEY`` (and optionally ``GOOGLE_API_KEY``).

Caching, checkpoint/resume, and pre-flight cost confirmation are mandatory;
see flags below.

The script never modifies the existing judgments file. It only emits the
NEW judgments. The caller is responsible for the merge step::

    # caller does:
    merged = json.load(existing_judgments_path) + json.load(output_path)
    json.dump(merged, judgments_v2_path, indent=2, ensure_ascii=False)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.llm.cache import JsonlCache, hash_key  # noqa: E402
from finconnect.llm.clients import (  # noqa: E402
    DEFAULT_MODELS,
    LLMClient,
    LLMResponseError,
    build_llm_client,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# USD per million tokens (input / output). Easy to update when prices shift.
PRICING: dict[str, dict[str, float]] = {
    "claude-haiku-4-5-20251001": {"input": 1.0, "output": 5.0},
    "claude-sonnet-4-6":         {"input": 3.0, "output": 15.0},
    "gemini-2.5-flash":          {"input": 0.30, "output": 2.50},
}

DEFAULT_CACHE_PATH = REPO_ROOT / "data" / "cache" / "llm_judge.jsonl"
DEFAULT_ANNOTATION_VERSION = "llm-judge-multisector-v1"

# Bump SYSTEM_PROMPT_VERSION whenever SYSTEM_PROMPT changes so cache hits
# from older prompt revisions are invalidated automatically (the version
# string is part of the cache key).
SYSTEM_PROMPT_VERSION = "v1"

SYSTEM_PROMPT = """\
You are an information retrieval relevance judge for FinConnect, a portfolio-aware
financial news GraphRAG benchmark. For each (query, article) pair you receive,
read the article's title, summary, and a short body snippet, then assign an
integer relevance label on a 0-3 scale per the rubric. Be conservative and
audit-friendly: when in doubt between two adjacent levels, pick the lower one
and explain why in `justificacion`.

Rubric (mirrors data/conjunto_evaluacion/criterio_relevancia.md):
- 0  Not relevant. No material connection to the portfolio companies / sectors /
     countries implied by the query.
- 1  Tangential. General sector or macro context without a clear impact path.
- 2  Relevant. Direct or indirect impact on a portfolio company in the query
     OR on its value chain (supplier, key competitor with a material event,
     regulation in a country where it operates).
- 3  Highly relevant. Actionable impact: earnings, guidance, litigation,
     sanction, M&A, critical supply disruption, query-specific regulation.

Operational rules:
- Key supplier of a portfolio company mentioned -> minimum 2.
- Main competitor with a material event -> minimum 2.
- Regulation in a country where a portfolio company operates with clear effect -> 2 or 3.
- Global/macro mention without entity grounding -> 0 or 1.
- When in doubt between two levels, pick the lower and note it in `justificacion`.
- The `query_text` and `query_terms` constrain the topic. If the article mentions
  the portfolio company but is on a topic clearly unrelated to the query
  (e.g. Apple stock article when query is about Apple drug-pricing exposure),
  it is at most 1 unless the off-topic event is itself a major company event.
- If the query has `required_terms`, the article must engage with at least one
  of those concepts (or a clear synonym) to be rated >= 2.

Return a single JSON object matching the schema. `justificacion` is one short
sentence (max 30 words) referencing the specific evidence in the article.
"""


JUDGMENT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "relevancia": {
            "type": "integer",
            # Gemini's response_schema rejects ``enum`` on integer types
            # (it only allows enums on strings). The 0-3 range is enforced
            # in the description and clamped post-hoc by ``_coerce_relevance``.
            "description": (
                "Integer relevance label per the rubric. Allowed values: "
                "0 (not relevant), 1 (tangential), 2 (relevant), "
                "3 (highly relevant). Return only one of {0, 1, 2, 3}."
            ),
        },
        "justificacion": {
            "type": "string",
            "description": (
                "One short sentence (max 30 words) anchoring the label "
                "in the article evidence."
            ),
        },
    },
    "required": ["relevancia", "justificacion"],
}

# Heuristic chars-per-token ratio used for the cost estimate.
_CHARS_PER_TOKEN = 4
# Rough token budget for the system prompt and the static parts of the
# user prompt (excluding the body snippet, which we add separately).
_SYSTEM_TOKENS_HEURISTIC = 350
_USER_BASE_TOKENS_HEURISTIC = 700

# Hard cap on the persisted ``justificacion`` length (chars). The prompt
# asks for <= 30 words; we trim defensively in case the model overruns.
_JUSTIFICATION_MAX_CHARS = 250

# Substrings used to detect provider-side rate-limit / overload exceptions
# without importing provider-specific exception classes.
_FALLBACK_TRIGGER_TOKENS = (
    "ratelimit",
    "rate_limit",
    "apistatuserror",
    "overloaded",
    "503",
)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _load_pool(path: Path) -> list[dict]:
    """Load the candidate pool JSON produced by ``build_evaluation_pool.py``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(
            f"Pool at {path} must be a JSON list, got {type(data).__name__}."
        )
    return data


def _load_queries(path: Path) -> dict[str, dict]:
    """Load ``consultas.json`` and index by ``consulta_id``."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(
            f"Queries at {path} must be a JSON list, got {type(data).__name__}."
        )
    out: dict[str, dict] = {}
    for entry in data:
        cid = entry.get("consulta_id")
        if not cid:
            continue
        out[str(cid)] = entry
    return out


def _load_existing_keys(path: Path) -> set[tuple[str, str]]:
    """Return the set of ``(consulta_id, article_id)`` already judged."""
    if not path.exists():
        return set()
    data = json.loads(path.read_text(encoding="utf-8"))
    keys: set[tuple[str, str]] = set()
    for entry in data:
        cid = entry.get("consulta_id")
        aid = entry.get("article_id")
        if cid and aid:
            keys.add((str(cid), str(aid)))
    return keys


def _load_checkpoint_keys(path: Path) -> tuple[set[tuple[str, str]], list[dict]]:
    """Read the checkpoint JSONL; return seen keys and recovered entries."""
    if not path.exists():
        return set(), []
    keys: set[tuple[str, str]] = set()
    entries: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                # Skip a corrupt trailing line rather than aborting a long
                # resume; the user can inspect the checkpoint manually.
                continue
            cid = entry.get("consulta_id")
            aid = entry.get("article_id")
            if cid and aid:
                keys.add((str(cid), str(aid)))
                entries.append(entry)
    return keys, entries


def _load_corpus_bodies(path: Path) -> dict[str, str]:
    """Load the normalized corpus once and return ``article_id -> body``.

    Uses pandas with ``keep_default_na=False`` to match the load idiom in
    ``analyze_corpus_composition.py`` and avoid spurious NaN values for
    empty body strings.
    """
    import pandas as pd  # local import: only needed when actually loading

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    bodies: dict[str, str] = {}
    body_col = "body" if "body" in df.columns else None
    if body_col is None:
        # Some pipelines name it differently; fall back gracefully so the
        # script still works (everyone gets ``(empty)`` as the snippet).
        return {str(a): "" for a in df.get("article_id", [])}
    for article_id, body in zip(df["article_id"], df[body_col]):
        if not article_id:
            continue
        bodies[str(article_id)] = str(body or "")
    return bodies


# ---------------------------------------------------------------------------
# Prompt + cost helpers
# ---------------------------------------------------------------------------

def _join_terms(value) -> str:
    if not value:
        return ""
    if isinstance(value, str):
        return value
    return ", ".join(str(v) for v in value)


def _format_user_prompt(
    *,
    query: dict,
    pool_entry: dict,
    body: str,
    body_snippet_chars: int,
) -> str:
    """Render the per-pair user prompt."""
    consulta_id = query.get("consulta_id", "")
    nombre = query.get("nombre", "")
    query_text = query.get("query_text", "")
    query_terms = _join_terms(query.get("query_terms"))
    required_terms_value = query.get("required_terms") or []
    required_terms = _join_terms(required_terms_value) or "(none)"
    benchmark_note = query.get("benchmark_note", "")
    qids_empresas = _join_terms(query.get("qids_empresas"))

    article_id = pool_entry.get("article_id", "")
    title = pool_entry.get("title") or "(empty)"
    summary = pool_entry.get("summary") or "(empty)"

    snippet = (body or "").strip()
    if not snippet:
        snippet_text = "(empty)"
    else:
        snippet_text = snippet[:body_snippet_chars]

    return (
        "QUERY\n"
        f"  consulta_id: {consulta_id}\n"
        f"  nombre:      {nombre}\n"
        f"  query_text:  {query_text}\n"
        f"  query_terms: {query_terms}\n"
        f"  required_terms: {required_terms}\n"
        f"  benchmark_note: {benchmark_note}\n"
        f"  portfolio_qids: {qids_empresas}\n"
        "\n"
        "ARTICLE\n"
        f"  article_id: {article_id}\n"
        f"  title:   {title}\n"
        f"  summary: {summary}\n"
        f"  body_snippet: {snippet_text}\n"
        "\n"
        "Apply the rubric. Return JSON.\n"
    )


def _resolved_required_terms(query: dict) -> list[str]:
    """Return ``required_terms`` as a stable list (empty when missing)."""
    value = query.get("required_terms") or []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _estimate_cost(
    *,
    pair_count: int,
    model: str,
    body_snippet_chars: int,
    max_tokens_output: int,
) -> dict:
    """Return a cost estimate dict for the given pair count and model."""
    user_tokens = (
        _USER_BASE_TOKENS_HEURISTIC + (body_snippet_chars // _CHARS_PER_TOKEN)
    )
    input_tokens_per_pair = _SYSTEM_TOKENS_HEURISTIC + user_tokens
    total_input_tokens = input_tokens_per_pair * pair_count
    total_output_tokens = max_tokens_output * pair_count

    pricing = PRICING.get(model)
    if pricing is None:
        return {
            "model": model,
            "pair_count": pair_count,
            "input_tokens_per_pair": input_tokens_per_pair,
            "max_tokens_output": max_tokens_output,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "input_usd": None,
            "output_usd": None,
            "total_usd": None,
            "pricing_known": False,
        }

    input_usd = total_input_tokens / 1_000_000 * pricing["input"]
    output_usd = total_output_tokens / 1_000_000 * pricing["output"]
    return {
        "model": model,
        "pair_count": pair_count,
        "input_tokens_per_pair": input_tokens_per_pair,
        "max_tokens_output": max_tokens_output,
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "input_usd": input_usd,
        "output_usd": output_usd,
        "total_usd": input_usd + output_usd,
        "pricing_known": True,
        "rate_input_per_mtok": pricing["input"],
        "rate_output_per_mtok": pricing["output"],
    }


def _print_cost_estimate(estimate: dict) -> None:
    print("=== Cost estimate ===")
    print(f"  pairs to judge:        {estimate['pair_count']:,}")
    print(f"  model:                 {estimate['model']}")
    print(
        f"  input tokens/pair:     ~{estimate['input_tokens_per_pair']:,} "
        f"(heuristic, {_CHARS_PER_TOKEN} chars/token)"
    )
    print(f"  max output tokens:     {estimate['max_tokens_output']:,}")
    print(f"  total input tokens:   ~{estimate['total_input_tokens']:,}")
    print(f"  total output tokens:  ~{estimate['total_output_tokens']:,}")
    if not estimate["pricing_known"]:
        print(
            f"  [WARN] no pricing entry for model {estimate['model']!r}; "
            "cost estimate is unknown. Update PRICING in the script if needed."
        )
        print("  estimated cost:        unknown")
        return
    print(
        f"  rates (USD/Mtok):      input={estimate['rate_input_per_mtok']:.2f}, "
        f"output={estimate['rate_output_per_mtok']:.2f}"
    )
    print(
        f"  estimated input cost:  ${estimate['input_usd']:.4f}\n"
        f"  estimated output cost: ${estimate['output_usd']:.4f}\n"
        f"  estimated total cost:  ${estimate['total_usd']:.4f}"
    )


# ---------------------------------------------------------------------------
# LLM invocation
# ---------------------------------------------------------------------------

def _is_fallback_trigger(exc: BaseException) -> bool:
    """Return True if ``exc`` indicates a transient/rate-limit error."""
    if isinstance(exc, LLMResponseError):
        return True
    name = type(exc).__name__.lower()
    if any(token in name for token in _FALLBACK_TRIGGER_TOKENS):
        return True
    msg = str(exc).lower()
    if any(token in msg for token in _FALLBACK_TRIGGER_TOKENS):
        return True
    return False


def _judge_one(
    *,
    primary: LLMClient,
    fallback: LLMClient | None,
    system: str,
    user: str,
    schema: dict,
    max_tokens_output: int,
) -> tuple[dict, str, str]:
    """Call the LLM (with fallback) and return (payload, provider, model)."""
    try:
        payload = primary.complete_structured(
            system=system,
            user=user,
            schema=schema,
            max_tokens=max_tokens_output,
            temperature=0.0,
        )
        return payload, primary.provider, primary.model
    except Exception as exc:  # noqa: BLE001 - intentional broad catch
        if fallback is None or not _is_fallback_trigger(exc):
            raise
        # Don't include str(exc) in the warning -- it could embed a key
        # fragment from a misconfigured SDK error message.
        print(
            f"[WARN] primary provider {primary.provider} ({primary.model}) "
            f"failed with {type(exc).__name__}; falling back to "
            f"{fallback.provider} ({fallback.model}).",
            file=sys.stderr,
        )
        payload = fallback.complete_structured(
            system=system,
            user=user,
            schema=schema,
            max_tokens=max_tokens_output,
            temperature=0.0,
        )
        return payload, fallback.provider, fallback.model


def _trim_justification(text: object) -> str:
    s = str(text or "").strip()
    if len(s) > _JUSTIFICATION_MAX_CHARS:
        s = s[: _JUSTIFICATION_MAX_CHARS - 3].rstrip() + "..."
    return s


def _confirm(prompt: str) -> bool:
    """Interactive y/N prompt; default no."""
    try:
        reply = input(prompt).strip().lower()
    except EOFError:
        return False
    return reply in {"y", "yes"}


def _write_consolidated_output(
    *,
    output_path: Path,
    checkpoint_entries: Iterable[dict],
    existing_keys: set[tuple[str, str]],
) -> None:
    """Write the consolidated NEW judgments JSON (sorted, dedup vs existing)."""
    seen: set[tuple[str, str]] = set()
    rows: list[dict] = []
    for entry in checkpoint_entries:
        cid = str(entry.get("consulta_id") or "")
        aid = str(entry.get("article_id") or "")
        if not cid or not aid:
            continue
        if (cid, aid) in existing_keys:
            continue
        if (cid, aid) in seen:
            continue
        seen.add((cid, aid))
        rows.append(entry)
    rows.sort(key=lambda e: (str(e["consulta_id"]), str(e["article_id"])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(rows, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "LLM-as-judge for the FinConnect evaluation pool. "
            "Anthropic primary / Google fallback by default for coherence "
            "with the canonical judgments.json (annotated with claude-sonnet-4-6 "
            "/ claude-haiku-4-5). Same juez = comparability with v1."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pool", required=True, help="Pool JSON.")
    parser.add_argument("--queries", required=True, help="consultas JSON.")
    parser.add_argument(
        "--existing-judgments",
        required=True,
        help="Current judgments JSON; pairs already judged are skipped.",
    )
    parser.add_argument(
        "--corpus",
        required=True,
        help="noticias_normalizadas.csv for body snippets.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output judgments JSON (only newly-judged pairs).",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="JSONL append-only checkpoint, one entry per judged pair.",
    )
    parser.add_argument(
        "--provider",
        choices=["anthropic", "google"],
        default="anthropic",
        help=(
            "Primary provider. Defaults to anthropic because the canonical "
            "judgments.json was annotated with claude-sonnet-4-6 / "
            "claude-haiku-4-5 -- same juez = comparability."
        ),
    )
    parser.add_argument(
        "--fallback-provider",
        choices=["anthropic", "google", "off"],
        default="google",
        help="Fallback when primary returns LLMResponseError or rate-limit/503.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Override model id. Defaults to provider default from "
            "finconnect.llm.clients.factory.DEFAULT_MODELS."
        ),
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Override fallback model id.",
    )
    parser.add_argument(
        "--annotation-version",
        default=DEFAULT_ANNOTATION_VERSION,
        help=f"annotation_version stamp (default: {DEFAULT_ANNOTATION_VERSION}).",
    )
    parser.add_argument(
        "--cache-path",
        default=str(DEFAULT_CACHE_PATH),
        help=f"Cache JSONL path (default: {DEFAULT_CACHE_PATH}).",
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=0,
        help="Cap on pairs to judge (0 = no cap; useful for smoke tests).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute cost estimate and exit; do not call the LLM.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip the interactive cost confirmation prompt.",
    )
    parser.add_argument(
        "--body-snippet-chars",
        type=int,
        default=600,
        help="Max body chars to include in user prompt (default: 600).",
    )
    parser.add_argument(
        "--max-tokens-output",
        type=int,
        default=256,
        help="max_tokens for the LLM response (default: 256).",
    )
    parser.add_argument(
        "--pause-seconds",
        type=float,
        default=0.0,
        help="Sleep N seconds after each LLM call to avoid provider throttling.",
    )
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:  # noqa: C901 - linear orchestration, easier as one fn
    args = build_argument_parser().parse_args()

    pool_path = Path(args.pool)
    queries_path = Path(args.queries)
    existing_path = Path(args.existing_judgments)
    corpus_path = Path(args.corpus)
    output_path = Path(args.output)
    checkpoint_path = Path(args.checkpoint)
    cache_path = Path(args.cache_path)

    # --- Resolve model defaults so the cache key includes a real string ---
    model = args.model or DEFAULT_MODELS.get(args.provider) or args.provider
    fallback_provider: str | None
    fallback_model: str | None
    if args.fallback_provider == "off":
        fallback_provider = None
        fallback_model = None
    else:
        fallback_provider = args.fallback_provider
        fallback_model = (
            args.fallback_model
            or DEFAULT_MODELS.get(args.fallback_provider)
            or args.fallback_provider
        )

    # --- Load inputs ---
    pool = _load_pool(pool_path)
    queries = _load_queries(queries_path)
    existing_keys = _load_existing_keys(existing_path)
    checkpoint_keys, checkpoint_entries = _load_checkpoint_keys(checkpoint_path)

    # --- Filter pool: must have a known query, not in existing, not in ckpt ---
    pending: list[dict] = []
    skipped_unknown_query = 0
    skipped_existing = 0
    skipped_checkpoint = 0
    for entry in pool:
        cid = str(entry.get("consulta_id") or "")
        aid = str(entry.get("article_id") or "")
        if not cid or not aid:
            continue
        if cid not in queries:
            skipped_unknown_query += 1
            continue
        key = (cid, aid)
        if key in existing_keys:
            skipped_existing += 1
            continue
        if key in checkpoint_keys:
            skipped_checkpoint += 1
            continue
        pending.append(entry)

    # Stable order so resumed runs hit the same pairs in the same sequence.
    pending.sort(key=lambda e: (str(e.get("consulta_id")), str(e.get("article_id"))))

    if args.max_pairs and args.max_pairs > 0:
        pending = pending[: args.max_pairs]

    # --- Cost estimate (after dedupe) ---
    estimate = _estimate_cost(
        pair_count=len(pending),
        model=model,
        body_snippet_chars=args.body_snippet_chars,
        max_tokens_output=args.max_tokens_output,
    )

    print(f"[INFO] pool entries:                {len(pool):,}")
    print(f"[INFO] queries indexed:             {len(queries):,}")
    print(f"[INFO] already-judged (existing):   {skipped_existing:,}")
    print(f"[INFO] already-judged (checkpoint): {skipped_checkpoint:,}")
    if skipped_unknown_query:
        print(
            f"[WARN] pool entries with unknown consulta_id: "
            f"{skipped_unknown_query:,} (skipped)"
        )
    print(f"[INFO] pending pairs to judge:      {len(pending):,}")
    print(f"[INFO] primary:  provider={args.provider} model={model}")
    if fallback_provider is None:
        print("[INFO] fallback: off")
    else:
        print(
            f"[INFO] fallback: provider={fallback_provider} "
            f"model={fallback_model}"
        )
    print(f"[INFO] annotation_version: {args.annotation_version}")
    print(f"[INFO] cache_path:         {cache_path}")
    print(f"[INFO] checkpoint:         {checkpoint_path}")

    _print_cost_estimate(estimate)

    if args.dry_run:
        print("[DRY-RUN] exiting without contacting any LLM provider.")
        return 0

    if len(pending) == 0:
        print("[OK] nothing to judge; consolidating checkpoint into output.")
        _write_consolidated_output(
            output_path=output_path,
            checkpoint_entries=checkpoint_entries,
            existing_keys=existing_keys,
        )
        return 0

    if not args.yes:
        if not _confirm("Proceed? [y/N]: "):
            print("[ABORT] user declined cost confirmation.")
            return 1

    # --- Real run from here on. Load corpus bodies (pandas import deferred). ---
    corpus_bodies = _load_corpus_bodies(corpus_path)

    # --- Build clients (lazy: only on a real run) ---
    primary_client = build_llm_client(args.provider, model=model)
    fallback_client: LLMClient | None = None
    if fallback_provider is not None:
        fallback_client = build_llm_client(
            fallback_provider, model=fallback_model
        )

    cache = JsonlCache(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    new_entries: list[dict] = []
    cache_hits = 0
    llm_calls = 0
    fallback_uses = 0
    failures = 0

    # Open checkpoint in append mode and flush per-pair so a crash leaves
    # a usable resume point.
    with checkpoint_path.open("a", encoding="utf-8") as ckpt:
        for idx, pool_entry in enumerate(pending, start=1):
            cid = str(pool_entry["consulta_id"])
            aid = str(pool_entry["article_id"])
            query = queries[cid]
            body = corpus_bodies.get(aid, "")
            user_prompt = _format_user_prompt(
                query=query,
                pool_entry=pool_entry,
                body=body,
                body_snippet_chars=args.body_snippet_chars,
            )

            # Cache key: provider, model, annotation_version, pair ids,
            # required_terms, system-prompt version + hash of user prompt.
            user_prompt_hash = hash_key({"user": user_prompt})
            system_prompt_hash = hash_key({"system": SYSTEM_PROMPT})
            key = hash_key(
                {
                    "provider": args.provider,
                    "model": model,
                    "annotation_version": args.annotation_version,
                    "consulta_id": cid,
                    "article_id": aid,
                    "system_prompt_version": SYSTEM_PROMPT_VERSION,
                    "system_prompt_hash": system_prompt_hash,
                    "user_prompt_hash": user_prompt_hash,
                    "required_terms": _resolved_required_terms(query),
                    "schema": JUDGMENT_SCHEMA,
                    "max_tokens_output": args.max_tokens_output,
                }
            )

            cached = cache.get(key)
            if cached is not None:
                payload = cached["payload"]
                used_provider = cached.get("provider", args.provider)
                used_model = cached.get("model", model)
                cached_flag = True
                cache_hits += 1
            else:
                try:
                    payload, used_provider, used_model = _judge_one(
                        primary=primary_client,
                        fallback=fallback_client,
                        system=SYSTEM_PROMPT,
                        user=user_prompt,
                        schema=JUDGMENT_SCHEMA,
                        max_tokens_output=args.max_tokens_output,
                    )
                except Exception as exc:  # noqa: BLE001
                    failures += 1
                    print(
                        f"[ERROR] {cid} :: {aid} -> "
                        f"{type(exc).__name__} (skipped). "
                        "Re-run to retry; checkpoint preserves progress.",
                        file=sys.stderr,
                    )
                    continue
                llm_calls += 1
                if used_provider != args.provider:
                    fallback_uses += 1
                cache.set(
                    key,
                    {
                        "payload": payload,
                        "provider": used_provider,
                        "model": used_model,
                    },
                )
                cached_flag = False
                if args.pause_seconds > 0:
                    time.sleep(args.pause_seconds)

            try:
                relevancia = int(payload["relevancia"])
            except (KeyError, TypeError, ValueError):
                failures += 1
                print(
                    f"[ERROR] {cid} :: {aid} -> malformed relevancia "
                    f"in payload; skipped.",
                    file=sys.stderr,
                )
                continue
            if relevancia not in (0, 1, 2, 3):
                failures += 1
                print(
                    f"[ERROR] {cid} :: {aid} -> relevancia out of range "
                    f"({relevancia!r}); skipped.",
                    file=sys.stderr,
                )
                continue
            justificacion = _trim_justification(payload.get("justificacion"))

            judgment = {
                "consulta_id": cid,
                "article_id": aid,
                "relevancia": relevancia,
                "annotation_version": args.annotation_version,
                "review_status": "approved",
                "justificacion": justificacion,
                "judge_model": used_model,
                "judge_provider": used_provider,
                "cached": cached_flag,
            }
            ckpt.write(json.dumps(judgment, ensure_ascii=False) + "\n")
            ckpt.flush()
            new_entries.append(judgment)

            if idx % 25 == 0 or idx == len(pending):
                print(
                    f"[PROGRESS] {idx}/{len(pending)} "
                    f"(cache_hits={cache_hits}, llm_calls={llm_calls}, "
                    f"fallback_uses={fallback_uses}, failures={failures})"
                )

    # Merge with previously-checkpointed entries so a resumed run still
    # writes a complete output JSON of every NEW judgment.
    _write_consolidated_output(
        output_path=output_path,
        checkpoint_entries=checkpoint_entries + new_entries,
        existing_keys=existing_keys,
    )

    print("[OK] done.")
    print(f"[OK]   judged this run:    {len(new_entries):,}")
    print(f"[OK]   cache_hits:         {cache_hits:,}")
    print(f"[OK]   llm_calls:          {llm_calls:,}")
    print(f"[OK]   fallback_uses:      {fallback_uses:,}")
    print(f"[OK]   failures:           {failures:,}")
    print(f"[OK]   output:             {output_path}")
    print(
        "[NEXT] merge step (caller responsibility): "
        "merged = json.load(existing_judgments) + json.load(output); "
        "json.dump(merged, judgments_v2, indent=2, ensure_ascii=False)"
    )
    return 0 if failures == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
