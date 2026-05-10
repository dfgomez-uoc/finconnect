from __future__ import annotations

import json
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

from finconnect.evaluation.pipeline_health import run_pipeline_health_check


class PipelineHealthTests(unittest.TestCase):
    def test_valid_artifacts_pass_health_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._write_fixture(Path(tmpdir))
            result = run_pipeline_health_check(**paths, check_provider_import=False)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.errors, [])
        self.assertEqual(result.summary["corpus_rows"], 2)

    def test_duplicate_article_ids_fail_health_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            paths = self._write_fixture(base)
            corpus = pd.read_csv(paths["corpus_path"])
            corpus.loc[1, "article_id"] = "a1"
            corpus.to_csv(paths["corpus_path"], index=False)
            result = run_pipeline_health_check(**paths, check_provider_import=False)

        self.assertEqual(result.status, "failed")
        self.assertTrue(any("duplicate article_id" in error for error in result.errors))

    def test_unresolved_query_qids_fail_health_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            paths = self._write_fixture(base)
            paths["queries_path"].write_text(
                json.dumps(
                    [
                        {
                            "consulta_id": "c1",
                            "nombre": "Broken",
                            "qids_empresas": ["Q404"],
                        }
                    ]
                ),
                encoding="utf-8",
            )
            result = run_pipeline_health_check(**paths, check_provider_import=False)

        self.assertEqual(result.status, "failed")
        self.assertTrue(any("unresolved QIDs" in error for error in result.errors))

    def test_metadata_vector_misalignment_fails_health_check(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            paths = self._write_fixture(base)
            np.save(paths["vectors_path"], np.ones((1, 4), dtype=np.float32))
            result = run_pipeline_health_check(**paths, check_provider_import=False)

        self.assertEqual(result.status, "failed")
        self.assertTrue(any("misaligned" in error for error in result.errors))

    def _write_fixture(self, base: Path) -> dict[str, Path]:
        corpus_path = base / "corpus.csv"
        nodes_path = base / "nodes.csv"
        edges_path = base / "edges.csv"
        article_entities_path = base / "article_entities.csv"
        vectors_path = base / "vectors.npy"
        metadata_path = base / "metadata.csv"
        manifest_path = base / "manifest.json"
        queries_path = base / "queries.json"

        pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "source_type": "rss",
                    "title": "Nvidia news",
                    "url": "https://example.com/a1",
                    "published_at": "2026-01-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Nvidia news",
                },
                {
                    "article_id": "a2",
                    "source_type": "rss",
                    "title": "AMD news",
                    "url": "https://example.com/a2",
                    "published_at": "2026-01-02T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "AMD news",
                },
            ]
        ).to_csv(corpus_path, index=False)
        pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Nvidia", "node_type": "entity", "is_seed": True},
                {"node_id": "Q2", "label": "AMD", "node_type": "entity", "is_seed": True},
            ]
        ).to_csv(nodes_path, index=False)
        pd.DataFrame(
            [
                {
                    "source_id": "Q1",
                    "property_id": "P452",
                    "property_label": "industry",
                    "target_id": "Q2",
                }
            ]
        ).to_csv(edges_path, index=False)
        pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "node_id": "Q1",
                    "entity_label": "Nvidia",
                    "confidence": 1.0,
                }
            ]
        ).to_csv(article_entities_path, index=False)
        pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "embedding_provider": "debug-hash",
                    "embedding_dimension": 4,
                },
                {
                    "article_id": "a2",
                    "embedding_provider": "debug-hash",
                    "embedding_dimension": 4,
                },
            ]
        ).to_csv(metadata_path, index=False)
        np.save(vectors_path, np.ones((2, 4), dtype=np.float32))
        manifest_path.write_text(
            json.dumps({"provider": "debug-hash", "rows": 2, "dimension": 4}),
            encoding="utf-8",
        )
        queries_path.write_text(
            json.dumps(
                [
                    {
                        "consulta_id": "c1",
                        "nombre": "Valid",
                        "qids_empresas": ["Q1", "Q2"],
                    }
                ]
            ),
            encoding="utf-8",
        )
        return {
            "corpus_path": corpus_path,
            "nodes_path": nodes_path,
            "edges_path": edges_path,
            "article_entities_path": article_entities_path,
            "vectors_path": vectors_path,
            "metadata_path": metadata_path,
            "manifest_path": manifest_path,
            "queries_path": queries_path,
        }


if __name__ == "__main__":
    unittest.main()
