from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.providers import DebugHashEmbeddingProvider
from finconnect.retrieval.vector_search import (
    enrich_results_with_corpus,
    load_corpus_projection,
    load_vector_index,
    search_index,
    search_index_chunked,
)


class VectorSearchTests(unittest.TestCase):
    def test_search_index_returns_ranked_results(self) -> None:
        provider = DebugHashEmbeddingProvider(dimension=16)
        texts = ["nvidia ai chips", "agriculture crops", "microsoft cloud"]
        vectors = provider.embed_texts(texts)
        metadata = pd.DataFrame(
            [
                {"row_id": 0, "article_id": "a1", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": texts[0], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 1, "article_id": "a2", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": texts[1], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 2, "article_id": "a3", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": texts[2], "embedding_provider": "debug-hash", "embedding_dimension": 16},
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            vectors_path = Path(tmpdir) / "vectors.npy"
            metadata_path = Path(tmpdir) / "metadata.csv"
            manifest_path = Path(tmpdir) / "manifest.json"

            np.save(vectors_path, vectors)
            metadata.to_csv(metadata_path, index=False)
            manifest_path.write_text('{"provider":"debug-hash"}', encoding="utf-8")

            index = load_vector_index(vectors_path, metadata_path, manifest_path)
            results = search_index("nvidia chips", index=index, provider=provider, top_k=2)

        self.assertEqual(len(results), 2)
        self.assertEqual(int(results.iloc[0]["rank"]), 1)
        self.assertIn(results.iloc[0]["article_id"], {"a1", "a3"})

    def test_enrich_results_with_corpus_adds_navigation_fields(self) -> None:
        provider = DebugHashEmbeddingProvider(dimension=16)
        texts = ["nvidia ai chips", "agriculture crops"]
        vectors = provider.embed_texts(texts)
        metadata = pd.DataFrame(
            [
                {"row_id": 0, "article_id": "a1", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": texts[0], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 1, "article_id": "a2", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": texts[1], "embedding_provider": "debug-hash", "embedding_dimension": 16},
            ]
        )
        corpus = pd.DataFrame(
            [
                {"article_id": "a1", "title": "Nvidia article", "summary": "About chips", "url": "https://example.com/a1", "url_canonica": "https://example.com/a1"},
                {"article_id": "a2", "title": "Farming article", "summary": "About crops", "url": "https://example.com/a2", "url_canonica": "https://example.com/a2"},
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            vectors_path = Path(tmpdir) / "vectors.npy"
            metadata_path = Path(tmpdir) / "metadata.csv"
            manifest_path = Path(tmpdir) / "manifest.json"
            corpus_path = Path(tmpdir) / "corpus.csv"

            np.save(vectors_path, vectors)
            metadata.to_csv(metadata_path, index=False)
            manifest_path.write_text('{"provider":"debug-hash"}', encoding="utf-8")
            corpus.to_csv(corpus_path, index=False)

            index = load_vector_index(vectors_path, metadata_path, manifest_path)
            results = search_index("nvidia chips", index=index, provider=provider, top_k=1)
            corpus_projection = load_corpus_projection(corpus_path)
            enriched = enrich_results_with_corpus(results, corpus_projection)

        self.assertEqual(enriched.iloc[0]["article_id"], "a1")
        self.assertEqual(enriched.iloc[0]["title"], "Nvidia article")
        self.assertEqual(enriched.iloc[0]["url"], "https://example.com/a1")


    def test_search_index_chunked_aggregates_by_article(self) -> None:
        provider = DebugHashEmbeddingProvider(dimension=16)
        chunk_texts = [
            "nvidia ai chips demand surges",
            "farming update crops harvest",
            "microsoft azure cloud revenue",
            "nvidia gpu manufacturing capacity",
        ]
        vectors = provider.embed_texts(chunk_texts)
        metadata = pd.DataFrame(
            [
                {"row_id": 0, "article_id": "a1", "chunk_id": 0, "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": chunk_texts[0], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 1, "article_id": "a2", "chunk_id": 0, "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": chunk_texts[1], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 2, "article_id": "a3", "chunk_id": 0, "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": chunk_texts[2], "embedding_provider": "debug-hash", "embedding_dimension": 16},
                {"row_id": 3, "article_id": "a1", "chunk_id": 1, "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z", "language": "en", "text_for_embedding": chunk_texts[3], "embedding_provider": "debug-hash", "embedding_dimension": 16},
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            vectors_path = Path(tmpdir) / "vectors.npy"
            metadata_path = Path(tmpdir) / "metadata.csv"
            manifest_path = Path(tmpdir) / "manifest.json"

            np.save(vectors_path, vectors)
            metadata.to_csv(metadata_path, index=False)
            manifest_path.write_text('{"provider":"debug-hash"}', encoding="utf-8")

            index = load_vector_index(vectors_path, metadata_path, manifest_path)
            results = search_index_chunked("nvidia chips", index=index, provider=provider, top_k=3)

        self.assertEqual(len(results), 3)
        self.assertEqual(len(set(results["article_id"].tolist())), 3)
        self.assertEqual(int(results.iloc[0]["rank"]), 1)
        self.assertEqual(results.iloc[0]["article_id"], "a1")


if __name__ == "__main__":
    unittest.main()
