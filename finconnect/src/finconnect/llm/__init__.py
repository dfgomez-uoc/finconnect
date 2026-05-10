"""LLM-backed helpers used by the review UI and the qualitative demo.

Public surface:
- ``NewsSummarizer`` / ``NewsSummaryResult`` / ``DisabledNewsSummarizer`` —
  the briefing layer's protocol and types.
- ``LLMNewsSummarizer`` — provider-agnostic concrete implementation.
- ``build_news_summarizer`` — factory accepting ``off`` or a provider name.
- ``build_llm_client`` / ``LLMClient`` — provider abstraction for any
  caller that needs raw structured-output completions.
"""

from finconnect.llm.clients import LLMClient, LLMResponseError, build_llm_client
from finconnect.llm.news_summarizer import (
    DisabledNewsSummarizer,
    LLMNewsSummarizer,
    NewsSummarizer,
    NewsSummaryResult,
    build_news_summarizer,
)

__all__ = [
    "DisabledNewsSummarizer",
    "LLMClient",
    "LLMNewsSummarizer",
    "LLMResponseError",
    "NewsSummarizer",
    "NewsSummaryResult",
    "build_llm_client",
    "build_news_summarizer",
]
