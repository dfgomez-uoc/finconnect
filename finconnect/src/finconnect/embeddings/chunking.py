"""Paragraph/sentence chunking for long articles.

Uses whitespace tokens as a lightweight proxy for model tokens so the splitter
remains dependency-free. Target sizes are documented in `chunk_article`.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


PARAGRAPH_SEPARATOR = re.compile(r"\n\s*\n+")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WHITESPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Chunk:
    """A single contiguous passage extracted from an article body."""

    chunk_id: int
    text: str
    token_count: int


def _count_tokens(text: str) -> int:
    text = text.strip()
    if not text:
        return 0
    return len(WHITESPACE.split(text))


def _split_long_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    sentences = [s.strip() for s in SENTENCE_BOUNDARY.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        tokens = WHITESPACE.split(paragraph.strip())
        pieces: list[str] = []
        for start in range(0, len(tokens), chunk_size):
            window = tokens[start : start + chunk_size]
            if window:
                pieces.append(" ".join(window))
        return pieces

    units: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sentence_tokens = _count_tokens(sentence)
        if current and current_tokens + sentence_tokens > chunk_size:
            units.append(" ".join(current))
            current = [sentence]
            current_tokens = sentence_tokens
        else:
            current.append(sentence)
            current_tokens += sentence_tokens
    if current:
        units.append(" ".join(current))
    return units


def _apply_overlap(units: list[str], overlap: int) -> list[str]:
    if overlap <= 0 or len(units) <= 1:
        return units

    overlapped: list[str] = [units[0]]
    for index in range(1, len(units)):
        previous_tokens = WHITESPACE.split(units[index - 1].strip())
        tail = previous_tokens[-overlap:] if len(previous_tokens) > overlap else previous_tokens
        merged = " ".join(tail) + " " + units[index]
        overlapped.append(merged.strip())
    return overlapped


def chunk_article(
    text: str,
    *,
    chunk_size: int = 300,
    overlap: int = 50,
    min_chunk_tokens: int = 50,
    short_article_threshold: int = 400,
) -> list[Chunk]:
    """Split an article body into token-bounded chunks.

    - chunk_size: target number of whitespace tokens per chunk.
    - overlap: tokens repeated from the previous chunk at the start of the next.
    - min_chunk_tokens: chunks below this size after splitting are dropped
      unless they are the only chunk in the article.
    - short_article_threshold: if the full text is shorter than this, return a
      single chunk containing the whole text (preserves current behaviour for
      RSS notes).
    """

    normalized = (text or "").strip()
    if not normalized:
        return []

    total_tokens = _count_tokens(normalized)
    if total_tokens <= short_article_threshold:
        return [Chunk(chunk_id=0, text=normalized, token_count=total_tokens)]

    paragraphs = [p.strip() for p in PARAGRAPH_SEPARATOR.split(normalized) if p.strip()]
    if not paragraphs:
        paragraphs = [normalized]

    units: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for paragraph in paragraphs:
        paragraph_tokens = _count_tokens(paragraph)
        if paragraph_tokens > chunk_size:
            if current:
                units.append("\n\n".join(current))
                current = []
                current_tokens = 0
            units.extend(_split_long_paragraph(paragraph, chunk_size))
            continue
        if current and current_tokens + paragraph_tokens > chunk_size:
            units.append("\n\n".join(current))
            current = [paragraph]
            current_tokens = paragraph_tokens
        else:
            current.append(paragraph)
            current_tokens += paragraph_tokens
    if current:
        units.append("\n\n".join(current))

    units = _apply_overlap(units, overlap)

    chunks: list[Chunk] = []
    for text_unit in units:
        token_count = _count_tokens(text_unit)
        if token_count < min_chunk_tokens and len(units) > 1:
            continue
        chunks.append(Chunk(chunk_id=len(chunks), text=text_unit, token_count=token_count))

    if not chunks:
        chunks.append(Chunk(chunk_id=0, text=normalized, token_count=total_tokens))
    return chunks
