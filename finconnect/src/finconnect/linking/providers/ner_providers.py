"""NER providers for the hybrid linker (Stage 2).

`SpacyNERProvider` wraps a spaCy pipeline. `DebugNERProvider` returns empty
results and is used by tests to keep the dependency optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


TARGET_LABELS = {"ORG", "GPE", "PRODUCT", "PERSON", "EVENT", "LAW", "FAC"}
STOPWORD_SURFACES = {
    "ai", "us", "eu", "it", "uk", "nasdaq", "nyse", "ceo", "cfo",
}


@dataclass(frozen=True)
class NERSpan:
    """A named-entity span produced by a NER provider."""

    text: str
    label: str
    start_char: int
    end_char: int

    def is_meaningful(self) -> bool:
        normalized = self.text.strip().lower()
        if not normalized or normalized in STOPWORD_SURFACES:
            return False
        if len(normalized) < 2:
            return False
        return self.label in TARGET_LABELS


class NERProvider(Protocol):
    name: str

    def extract(self, text: str) -> list[NERSpan]:
        ...


class DebugNERProvider:
    """Inert NER provider used for tests and ablations."""

    name = "debug-ner"

    def extract(self, text: str) -> list[NERSpan]:  # noqa: ARG002
        return []


class SpacyNERProvider:
    """spaCy-backed NER provider.

    Lazy-loaded: the spaCy pipeline is instantiated on the first call so
    that importing this module never requires spaCy to be installed.
    """

    name = "spacy-ner"

    def __init__(self, model: str = "en_core_web_sm") -> None:
        self._model_name = model
        self._nlp = None

    def _ensure_loaded(self) -> None:
        if self._nlp is not None:
            return
        try:
            import spacy
        except ImportError as exc:
            raise RuntimeError(
                "spaCy is required for SpacyNERProvider. "
                "Install via `pip install spacy` and "
                "`python -m spacy download en_core_web_sm`."
            ) from exc
        self._nlp = spacy.load(self._model_name)

    def extract(self, text: str) -> list[NERSpan]:
        if not text:
            return []
        self._ensure_loaded()
        assert self._nlp is not None  # for type checkers
        doc = self._nlp(text)
        spans: list[NERSpan] = []
        seen: set[tuple[str, str, int, int]] = set()
        for ent in doc.ents:
            span = NERSpan(
                text=ent.text,
                label=ent.label_,
                start_char=int(ent.start_char),
                end_char=int(ent.end_char),
            )
            if not span.is_meaningful():
                continue
            key = (span.text.lower(), span.label, span.start_char, span.end_char)
            if key in seen:
                continue
            seen.add(key)
            spans.append(span)
        return spans


def build_ner_provider(name: str = "spacy") -> NERProvider:
    if name == "spacy":
        return SpacyNERProvider()
    if name == "debug-ner":
        return DebugNERProvider()
    raise ValueError(f"Unknown NER provider: {name}")
