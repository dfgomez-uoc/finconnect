"""Anthropic-backed ``LLMClient`` using ``tool_use`` for structured output.

The system prompt is sent with ``cache_control: ephemeral`` so repeated
calls during a single run benefit from Anthropic's prompt cache. The
``anthropic`` SDK is imported lazily so users who only need the Google
backend (or the disabled / debug stubs) do not pay the import cost.
"""

from __future__ import annotations

from finconnect.llm.clients.base import LLMClient, LLMResponseError


# Default Anthropic model. The summariser/disambiguator default to the
# cheapest fast model that still supports tool_use reliably.
DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5-20251001"

# Tool name used to force structured JSON output. The actual value is
# irrelevant, but it must match between the ``tools`` declaration and the
# ``tool_choice`` constraint.
_TOOL_NAME = "emit_result"


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(self, *, model: str = DEFAULT_ANTHROPIC_MODEL) -> None:
        self.model = model
        self._client = None

    def _ensure_client(self) -> None:
        if self._client is not None:
            return
        try:
            import anthropic
        except ImportError as exc:
            raise RuntimeError(
                "anthropic SDK is required for the Anthropic provider. "
                "Install via `pip install anthropic` and set ANTHROPIC_API_KEY."
            ) from exc
        # The SDK reads ANTHROPIC_API_KEY from the environment automatically.
        self._client = anthropic.Anthropic()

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

        response = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=temperature,
            system=[
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[{"role": "user", "content": user}],
            tools=[
                {
                    "name": _TOOL_NAME,
                    "description": "Emit the structured result.",
                    "input_schema": schema,
                }
            ],
            tool_choice={"type": "tool", "name": _TOOL_NAME},
        )

        for block in response.content:
            if (
                getattr(block, "type", None) == "tool_use"
                and getattr(block, "name", None) == _TOOL_NAME
            ):
                payload = getattr(block, "input", None)
                if isinstance(payload, dict):
                    return payload
        raise LLMResponseError(
            "Anthropic returned no tool_use block matching the requested schema."
        )
