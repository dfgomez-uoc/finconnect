"""LLM client contract shared by every provider implementation.

The rest of the codebase depends only on ``LLMClient`` and uses
``build_llm_client`` to obtain a concrete instance. This keeps task code
(news summarisation, entity disambiguation) free of SDK-specific calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal


# Short, stable identifiers used in CLI flags, cache keys and config files.
# Keep this in sync with the providers registered in ``factory.py``.
Provider = Literal["anthropic", "google"]


class LLMResponseError(RuntimeError):
    """Raised when a provider returns no parseable structured response."""


class LLMClient(ABC):
    """Provider-agnostic client returning structured JSON objects.

    Implementations translate the abstract call into the provider's native
    structured-output mechanism (Anthropic ``tool_use``, Google
    ``response_schema``) so callers always get back a parsed ``dict``.
    """

    provider: Provider
    model: str

    @abstractmethod
    def complete_structured(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> dict:
        """Run a structured-output completion and return the parsed object.

        ``schema`` is a JSON Schema-style dict describing the expected
        response shape. Use only the subset that every provider supports
        (``type``, ``properties``, ``required``, ``items``, ``enum``,
        ``description``, ``nullable``); avoid ``additionalProperties``,
        ``oneOf``/``anyOf`` and ``$ref``, none of which Gemini accepts.

        Raises ``LLMResponseError`` when the provider does not return a
        valid object matching the schema.
        """
