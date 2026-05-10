"""Factory mapping provider names to concrete ``LLMClient`` classes.

Centralised here so callers never import provider modules directly. Adding
a new provider is a two-line change: register it in ``_BUILDERS`` and
publish its default model in ``DEFAULT_MODELS``.
"""

from __future__ import annotations

from finconnect.llm.clients.base import LLMClient
from finconnect.llm.clients.anthropic import (
    DEFAULT_ANTHROPIC_MODEL,
    AnthropicClient,
)
from finconnect.llm.clients.google import DEFAULT_GOOGLE_MODEL, GoogleClient


# Map provider name -> default model id. Exposed publicly so CLI tools can
# show defaults in help text without importing each provider module.
DEFAULT_MODELS: dict[str, str] = {
    "anthropic": DEFAULT_ANTHROPIC_MODEL,
    "google": DEFAULT_GOOGLE_MODEL,
}

SUPPORTED_PROVIDERS: tuple[str, ...] = tuple(DEFAULT_MODELS)


def build_llm_client(provider: str, *, model: str | None = None) -> LLMClient:
    """Return an ``LLMClient`` for ``provider`` (case-insensitive).

    ``model`` overrides the provider's default. Raises ``ValueError`` for
    unknown providers so the caller can report a useful error to the user.
    """
    key = provider.strip().lower()
    chosen_model = model or DEFAULT_MODELS.get(key)
    if key == "anthropic":
        return AnthropicClient(model=chosen_model or DEFAULT_ANTHROPIC_MODEL)
    if key == "google":
        return GoogleClient(model=chosen_model or DEFAULT_GOOGLE_MODEL)
    raise ValueError(
        f"Unknown LLM provider: {provider!r}. "
        f"Supported: {sorted(SUPPORTED_PROVIDERS)}."
    )
