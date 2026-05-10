"""Google Gemini-backed ``LLMClient`` using native JSON structured output.

Uses the modern ``google-genai`` SDK (single namespace, supersedes the older
``google-generativeai``). Gemini 2.5 Flash is materially cheaper than
Anthropic's Haiku tier and is the default model for this provider.

Gemini's ``response_schema`` only supports a subset of JSON Schema (no
``additionalProperties``, no ``oneOf``/``anyOf``); ``base.py`` documents the
safe subset and the schemas in this codebase already stay inside it.
"""

from __future__ import annotations

import json
import os

from finconnect.llm.clients.base import LLMClient, LLMResponseError


# Default Google model. Gemini 2.5 Flash supports response_schema and is
# noticeably cheaper than Claude Haiku for the same workload.
DEFAULT_GOOGLE_MODEL = "gemini-2.5-flash"


class GoogleClient(LLMClient):
    provider = "google"

    def __init__(self, *, model: str = DEFAULT_GOOGLE_MODEL) -> None:
        self.model = model
        self._client = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai SDK is required for the Google provider. "
                "Install via `pip install google-genai` and set GOOGLE_API_KEY."
            ) from exc
        api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY (or GEMINI_API_KEY) is not set in the environment."
            )
        self._client = genai.Client(api_key=api_key)

    def complete_structured(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> dict:
        self._ensure_client()
        assert self._client is not None

        response = self._client.models.generate_content(
            model=self.model,
            contents=user,
            config={
                "system_instruction": system,
                "max_output_tokens": max_tokens,
                "temperature": temperature,
                "response_mime_type": "application/json",
                "response_schema": schema,
                # Gemini 2.5 enables "thinking" by default, which consumes
                # output tokens before the actual response. For structured
                # output we want determinism, not reasoning — disable it.
                "thinking_config": {"thinking_budget": 0},
            },
        )

        text = (response.text or "").strip()
        if not text:
            finish = ""
            try:
                finish = str(response.candidates[0].finish_reason)
            except (AttributeError, IndexError, TypeError):
                pass
            raise LLMResponseError(
                f"Google returned an empty response (finish_reason={finish or 'unknown'})."
            )
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMResponseError(
                f"Google returned non-JSON output: {text[:200]!r}"
            ) from exc
        if not isinstance(payload, dict):
            raise LLMResponseError(
                f"Google returned a non-object JSON value: {type(payload).__name__}"
            )
        return payload
