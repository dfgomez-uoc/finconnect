from __future__ import annotations

import unittest

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.evaluation.pool import build_bootstrap_judgments, build_candidate_pool
from finconnect.evaluation.pool import build_blind_annotation_queue
from finconnect.evaluation.pool import build_blind_review_rows
from finconnect.evaluation.pool import extract_false_negative_audit


class EvaluationPoolTests(unittest.TestCase):
    def test_candidate_pool_deduplicates_articles_across_systems(self) -> None:
        report = {
            "queries": [
                {
                    "query_id": "c1",
                    "name": "Query",
                    "systems": {
                        "vector_baseline": {
                            "results": [
                                {"rank": 1, "score": 0.9, "article_id": "a1", "title": "A"}
                            ]
                        },
                        "graphrag": {
                            "results": [
                                {
                                    "rank": 2,
                                    "score": 1.0,
                                    "article_id": "a1",
                                    "title": "A",
                                    "min_depth": 0,
                                    "matched_nodes": 2,
                                }
                            ]
                        },
                    },
                }
            ]
        }

        pool = build_candidate_pool(report)

        self.assertEqual(len(pool), 1)
        self.assertEqual(set(pool[0]["systems"]), {"vector_baseline", "graphrag"})

    def test_bootstrap_judgments_marks_vector_and_graph_overlap_as_high_relevance(self) -> None:
        pool = [
            {
                "consulta_id": "c1",
                "article_id": "a1",
                "systems": {
                    "vector_baseline": {"rank": 1},
                    "graphrag": {"rank": 1, "min_depth": 0, "matched_nodes": 1},
                },
            }
        ]

        judgments = build_bootstrap_judgments(pool)

        self.assertEqual(judgments[0]["relevancia"], 3)
        self.assertEqual(judgments[0]["review_status"], "needs_human_review")

    def test_candidate_pool_can_include_false_negative_audit_without_system_provenance_loss(self) -> None:
        report = {
            "queries": [
                {
                    "query_id": "c1",
                    "name": "Query",
                    "systems": {},
                    "false_negative_audit": [
                        {
                            "rank": 1,
                            "article_id": "a1",
                            "title": "A",
                            "lexical_score": 3,
                            "matched_terms": ["memory", "micron"],
                        }
                    ],
                }
            ]
        }

        pool = build_candidate_pool(report, include_false_negative_audit=True)

        self.assertEqual(len(pool), 1)
        self.assertEqual(pool[0]["selection_sources"], ["false_negative_audit"])
        self.assertEqual(pool[0]["false_negative_audit"]["lexical_score"], 3)

    def test_blind_annotation_queue_strips_system_details(self) -> None:
        pool = [
            {
                "consulta_id": "c1",
                "consulta_nombre": "Query",
                "article_id": "a1",
                "title": "A",
                "summary": "S",
                "url": "https://example.com/a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-04-01T00:00:00Z",
                "language": "en",
                "selection_sources": ["vector_baseline", "graphrag"],
                "systems": {
                    "vector_baseline": {"rank": 1},
                    "graphrag": {"rank": 2, "relation_evidence": "industry peer"},
                },
            }
        ]

        queue = build_blind_annotation_queue(pool)

        self.assertEqual(len(queue), 1)
        self.assertNotIn("systems", queue[0])
        self.assertNotIn("selection_sources", queue[0])
        self.assertEqual(queue[0]["review_status"], "pending_review")

    def test_blind_annotation_queue_accepts_custom_annotation_version(self) -> None:
        pool = [
            {
                "consulta_id": "c1",
                "consulta_nombre": "Query",
                "article_id": "a1",
                "title": "A",
                "summary": "S",
                "url": "https://example.com/a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-04-01T00:00:00Z",
                "language": "en",
                "selection_sources": ["graphrag"],
                "systems": {
                    "graphrag": {"rank": 1},
                },
            }
        ]

        queue = build_blind_annotation_queue(pool, annotation_version="gold-v5")

        self.assertEqual(queue[0]["annotation_version"], "gold-v5")

    def test_blind_review_rows_add_query_context_without_system_provenance(self) -> None:
        blind_queue = [
            {
                "queue_id": "c1::a1",
                "consulta_id": "c1",
                "consulta_nombre": "Memory bottleneck",
                "article_id": "a1",
                "title": "Micron update",
                "summary": "HBM shortage",
                "url": "https://example.com/a1",
                "source_type": "rss",
                "source": "Example",
                "published_at": "2026-04-01T00:00:00Z",
                "language": "en",
                "annotation_version": "gold-v4",
                "review_status": "pending_review",
                "relevancia": None,
                "justificacion": None,
            }
        ]
        query_definitions = [
            {
                "consulta_id": "c1",
                "nombre": "Memory bottleneck",
                "qids_empresas": ["Q1", "Q2"],
                "query_terms": ["hbm", "memory"],
            }
        ]
        node_labels = {
            "Q1": "Nvidia",
            "Q2": "Micron Technology",
        }

        rows = build_blind_review_rows(blind_queue, query_definitions, node_labels)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["review_position"], 1)
        self.assertEqual(rows[0]["portfolio_qids"], "Q1; Q2")
        self.assertEqual(rows[0]["portfolio_labels"], "Nvidia; Micron Technology")
        self.assertEqual(rows[0]["query_terms"], "hbm; memory")
        self.assertEqual(
            rows[0]["query_text"],
            "Memory bottleneck hbm memory Nvidia Micron Technology",
        )
        self.assertNotIn("systems", rows[0])

    def test_extract_false_negative_audit_flattens_per_query_records(self) -> None:
        report = {
            "queries": [
                {
                    "query_id": "c1",
                    "name": "Query",
                    "false_negative_audit": [
                        {"rank": 1, "article_id": "a1", "title": "A", "lexical_score": 2}
                    ],
                }
            ]
        }

        records = extract_false_negative_audit(report)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["consulta_id"], "c1")
        self.assertEqual(records[0]["lexical_score"], 2)


if __name__ == "__main__":
    unittest.main()
