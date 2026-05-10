"""Provider-agnostic LLM client layer.

Public API:
- ``LLMClient``        — every provider implements this interface.
- ``LLMResponseError`` — raised when a provider cannot return a valid
                         structured response.
- ``build_llm_client`` — factory; the only place that knows about
                         concrete provider classes.

To add a new provider, add a module under this package, register it in
``factory.py``, and update the ``Provider`` literal alias. No caller of
this package needs to change.
"""

from finconnect.llm.clients.base import LLMClient, LLMResponseError, Provider
from finconnect.llm.clients.factory import (
    DEFAULT_MODELS,
    SUPPORTED_PROVIDERS,
    build_llm_client,
)

__all__ = [
    "LLMClient",
    "LLMResponseError",
    "Provider",
    "build_llm_client",
    "DEFAULT_MODELS",
    "SUPPORTED_PROVIDERS",
]
