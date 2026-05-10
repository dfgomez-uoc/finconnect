from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.chunking import chunk_article


class ChunkArticleTests(unittest.TestCase):
    def test_empty_text_returns_no_chunks(self) -> None:
        self.assertEqual(chunk_article(""), [])
        self.assertEqual(chunk_article("   \n\n  "), [])

    def test_short_article_becomes_single_chunk(self) -> None:
        text = "Nvidia posts strong quarter on AI demand."
        chunks = chunk_article(text, chunk_size=300, overlap=50)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].chunk_id, 0)
        self.assertEqual(chunks[0].text, text)

    def test_long_article_is_split_into_multiple_chunks(self) -> None:
        paragraphs = []
        for section in range(5):
            words = " ".join(f"word{section}_{index}" for index in range(120))
            paragraphs.append(words)
        text = "\n\n".join(paragraphs)

        chunks = chunk_article(text, chunk_size=150, overlap=20, min_chunk_tokens=20)
        self.assertGreater(len(chunks), 1)
        self.assertEqual([chunk.chunk_id for chunk in chunks], list(range(len(chunks))))
        for chunk in chunks:
            self.assertGreaterEqual(chunk.token_count, 20)

    def test_overlap_is_present_between_consecutive_chunks(self) -> None:
        words = " ".join(f"w{index}" for index in range(600))
        chunks = chunk_article(words, chunk_size=100, overlap=10, min_chunk_tokens=5)
        self.assertGreater(len(chunks), 2)
        first_tail = chunks[0].text.split()[-10:]
        second_head = chunks[1].text.split()[:10]
        self.assertEqual(first_tail, second_head)

    def test_paragraph_larger_than_chunk_size_is_sentence_split(self) -> None:
        sentences = ". ".join(
            "Sentence " + " ".join(f"S{group}_{index}" for index in range(40))
            for group in range(8)
        ) + "."
        chunks = chunk_article(
            sentences,
            chunk_size=80,
            overlap=0,
            min_chunk_tokens=10,
            short_article_threshold=100,
        )
        self.assertGreater(len(chunks), 1)

    def test_min_chunk_tokens_filters_tiny_tail(self) -> None:
        words = " ".join(f"t{index}" for index in range(420))
        chunks = chunk_article(
            words,
            chunk_size=200,
            overlap=0,
            min_chunk_tokens=50,
            short_article_threshold=400,
        )
        self.assertTrue(all(chunk.token_count >= 50 for chunk in chunks))


if __name__ == "__main__":
    unittest.main()
