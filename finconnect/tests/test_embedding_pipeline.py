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

from finconnect.embeddings.pipeline import (
    build_metadata_dataframe,
    generate_embeddings,
    prepare_embedding_input,
    write_embedding_artifacts,
)
from finconnect.embeddings.providers import DebugHashEmbeddingProvider, build_provider


class EmbeddingPipelineTests(unittest.TestCase):
    def test_prepare_embedding_input_filters_language(self) -> None:
        dataframe = pd.DataFrame(
            [
                {"article_id": "a1", "language": "en", "text_for_embedding": "hello", "source_type": "rss", "source": "CNBC", "published_at": "2026-01-01T00:00:00Z"},
                {"article_id": "a2", "language": "tr", "text_for_embedding": "merhaba", "source_type": "rss", "source": "site", "published_at": "2026-01-01T00:00:00Z"},
            ]
        )
        prepared = prepare_embedding_input(dataframe, language_filter="en")
        self.assertEqual(len(prepared), 1)
        self.assertEqual(prepared.iloc[0]["article_id"], "a1")

    def test_generate_embeddings_returns_expected_shape(self) -> None:
        dataframe = pd.DataFrame([{"text_for_embedding": "nvidia amd microsoft"}])
        provider = DebugHashEmbeddingProvider(dimension=16)
        vectors = generate_embeddings(dataframe, provider=provider, batch_size=8)
        self.assertEqual(vectors.shape, (1, 16))

    def test_write_embedding_artifacts_persists_files(self) -> None:
        vectors = np.ones((2, 8), dtype=np.float32)
        metadata = pd.DataFrame(
            [
                {
                    "row_id": 0,
                    "article_id": "a1",
                    "source_type": "rss",
                    "source": "CNBC",
                    "published_at": "2026-01-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "hello",
                    "embedding_provider": "debug-hash",
                    "embedding_dimension": 8,
                }
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            artifacts = write_embedding_artifacts(
                vectors=vectors,
                metadata=metadata,
                output_dir=Path(tmpdir),
                dataset_name="sample_embeddings",
                provider_name="debug-hash",
                source_dataset="sample.csv",
                language_filter="en",
            )
            self.assertTrue(Path(artifacts.vectors_path).exists())
            self.assertTrue(Path(artifacts.metadata_path).exists())
            self.assertTrue(Path(artifacts.manifest_path).exists())

    def test_build_metadata_dataframe_adds_provider_info(self) -> None:
        dataframe = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "source_type": "rss",
                    "source": "CNBC",
                    "published_at": "2026-01-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "hello",
                }
            ]
        )
        metadata = build_metadata_dataframe(dataframe, provider_name="debug-hash", vector_dimension=64)
        self.assertEqual(metadata.iloc[0]["embedding_provider"], "debug-hash")
        self.assertEqual(metadata.iloc[0]["embedding_dimension"], 64)


class BuildProviderTests(unittest.TestCase):
    def test_debug_hash_ignores_model_name(self) -> None:
        provider = build_provider("debug-hash", dimension=32, model_name="ignored")
        self.assertIsInstance(provider, DebugHashEmbeddingProvider)
        self.assertEqual(provider.dimension, 32)

    def test_fastembed_accepts_model_name_without_instantiating(self) -> None:
        from finconnect.embeddings import providers as providers_module

        captured: dict[str, str] = {}

        class _FakeFastEmbedProvider:
            def __init__(self, model_name: str = "default-small") -> None:
                captured["model_name"] = model_name

            def embed_texts(self, texts):  # pragma: no cover - not invoked
                raise NotImplementedError

        original = providers_module.FastEmbedProvider
        providers_module.FastEmbedProvider = _FakeFastEmbedProvider
        try:
            build_provider("fastembed")
            self.assertEqual(captured["model_name"], "default-small")
            build_provider("fastembed", model_name="BAAI/bge-large-en-v1.5")
            self.assertEqual(captured["model_name"], "BAAI/bge-large-en-v1.5")
        finally:
            providers_module.FastEmbedProvider = original


if __name__ == "__main__":
    unittest.main()

