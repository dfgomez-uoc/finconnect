from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
from finconnect.scripts.pipeline.evaluation.build_retrieval_report import _build_false_negative_audit
from finconnect.scripts.pipeline.evaluation.build_retrieval_report import _build_hybrid_rrf_results
from finconnect.evaluation.retrieval_report import (
    EvaluationQuery,
    aggregate_by_subset,
    build_report_payload,
    compute_metrics,
    load_evaluation_queries,
    load_relevance_judgments,
    render_markdown_report,
    summarize_judgment_coverage,
)


class RetrievalReportTests(unittest.TestCase):
    def test_compute_metrics_returns_not_computed_without_judgments(self) -> None:
        metrics = compute_metrics(["a1", "a2"], {}, k=2)

        self.assertEqual(metrics["status"], "not_computed")

    def test_compute_metrics_uses_relevance_threshold(self) -> None:
        metrics = compute_metrics(
            ranked_article_ids=["a3", "a2", "a1"],
            judgments={"a1": 3, "a2": 1, "a3": 2, "a4": 2},
            k=3,
            relevant_threshold=2,
        )

        self.assertEqual(metrics["status"], "computed")
        self.assertAlmostEqual(metrics["precision_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["recall_at_k"], 2 / 3)
        self.assertAlmostEqual(metrics["mrr_at_k"], 1.0)
        self.assertGreater(metrics["ndcg_at_k"], 0.0)

    def test_load_evaluation_queries_keeps_thematic_query_separate_from_portfolio_context(self) -> None:
        nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Nvidia"},
                {"node_id": "Q2", "label": "TSMC"},
            ]
        )
        payload = (
            '[{"consulta_id":"c1","nombre":"Semiconductors","qids_empresas":["Q1","Q3"],'
            '"query_terms":["taiwan","foundry"]}]'
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "queries.json"
            path.write_text(payload, encoding="utf-8")
            queries = load_evaluation_queries(path, nodes)

        self.assertEqual(queries[0].query_id, "c1")
        self.assertEqual(queries[0].qids, ["Q1", "Q3"])
        self.assertEqual(queries[0].query_terms, ["taiwan", "foundry"])
        self.assertIn("taiwan", queries[0].query_text)
        self.assertNotIn("Nvidia", queries[0].query_text)
        self.assertNotIn("Q3", queries[0].query_text)
        self.assertEqual(queries[0].portfolio_context, ["Nvidia"])

    def test_load_relevance_judgments_accepts_noticia_id_alias(self) -> None:
        payload = (
            '[{"consulta_id":"c1","noticia_id":"a1","relevancia":3,'
            '"annotation_version":"gold-v4","review_status":"approved"}]'
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "judgments.json"
            path.write_text(payload, encoding="utf-8")
            judgments = load_relevance_judgments(path)

        self.assertEqual(judgments, {"c1": {"a1": 3}})

    def test_load_relevance_judgments_rejects_bootstrap_annotations(self) -> None:
        payload = (
            '[{"consulta_id":"c1","article_id":"a1","relevancia":3,'
            '"annotation_version":"bootstrap-v3","review_status":"approved"}]'
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "judgments.json"
            path.write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_relevance_judgments(path)

    def test_load_relevance_judgments_requires_approved_review_status(self) -> None:
        payload = (
            '[{"consulta_id":"c1","article_id":"a1","relevancia":3,'
            '"annotation_version":"gold-v4","review_status":"needs_human_review"}]'
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "judgments.json"
            path.write_text(payload, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_relevance_judgments(path)

    def test_hybrid_rrf_prioritizes_shared_candidates_deterministically(self) -> None:
        vector_results = pd.DataFrame(
            [
                {"rank": 1, "article_id": "a1", "title": "A1", "score": 0.9},
                {"rank": 2, "article_id": "a2", "title": "A2", "score": 0.8},
            ]
        )
        graph_results = pd.DataFrame(
            [
                {"rank": 1, "article_id": "a3", "title": "A3", "score": 2.0, "relation_evidence": "peer"},
                {"rank": 2, "article_id": "a1", "title": "A1", "score": 1.5, "relation_evidence": "self"},
            ]
        )

        hybrid = _build_hybrid_rrf_results(
            vector_results=vector_results,
            graph_results=graph_results,
            top_k=3,
            rrf_k=60,
        )

        self.assertEqual(list(hybrid["results"]["article_id"]), ["a1", "a3", "a2"])
        self.assertEqual(hybrid["results"].iloc[0]["retrieval_sources"], "graphrag; vector_baseline")
        self.assertEqual(hybrid["diagnostics"]["shared_candidates"], 1)

    def test_false_negative_audit_excludes_union_top_k_and_uses_query_terms_plus_aliases(self) -> None:
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "title": "Micron memory update",
                    "summary": None,
                    "url": "https://example.com/a1",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Micron memory update",
                },
                {
                    "article_id": "a2",
                    "title": "HBM supply tightens for Micron",
                    "summary": None,
                    "url": "https://example.com/a2",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-02T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "HBM supply tightens for Micron",
                },
                {
                    "article_id": "a3",
                    "title": "Macro update",
                    "summary": None,
                    "url": "https://example.com/a3",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-03T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Macro update",
                },
            ]
        )

        audit = _build_false_negative_audit(
            query_terms=["hbm", "memory"],
            qids=["Q1"],
            resolved_labels=["Micron Technology"],
            corpus=corpus,
            excluded_article_ids={"a1"},
            manual_aliases={"Q1": ["Micron", "MU"]},
            audit_size=5,
        )

        self.assertEqual(list(audit["article_id"]), ["a2"])
        self.assertIn("micron", audit.iloc[0]["matched_entity_terms"])
        self.assertIn("hbm", audit.iloc[0]["matched_query_terms"])
        self.assertIn("hbm", audit.iloc[0]["matched_terms"])
        self.assertIn("micron", audit.iloc[0]["matched_terms"])

    def test_false_negative_audit_requires_non_generic_query_term(self) -> None:
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "title": "Micron demand update",
                    "summary": None,
                    "url": "https://example.com/a1",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Micron demand update",
                },
                {
                    "article_id": "a2",
                    "title": "Micron HBM demand update",
                    "summary": None,
                    "url": "https://example.com/a2",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-02T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Micron HBM demand update",
                },
            ]
        )

        audit = _build_false_negative_audit(
            query_terms=["hbm", "demand"],
            qids=["Q1"],
            resolved_labels=["Micron Technology"],
            corpus=corpus,
            excluded_article_ids=set(),
            manual_aliases={"Q1": ["Micron", "MU"]},
            audit_size=5,
        )

        self.assertEqual(list(audit["article_id"]), ["a2"])
        self.assertNotIn("demand", audit.iloc[0]["matched_query_terms"])

    def test_false_negative_audit_keeps_supplier_as_thematic_signal(self) -> None:
        corpus = pd.DataFrame(
            [
                {
                    "article_id": "a1",
                    "title": "Apple supplier update",
                    "summary": None,
                    "url": "https://example.com/a1",
                    "source_type": "rss",
                    "source": "Example",
                    "published_at": "2026-04-01T00:00:00Z",
                    "language": "en",
                    "text_for_embedding": "Apple supplier update",
                }
            ]
        )

        audit = _build_false_negative_audit(
            query_terms=["supplier", "demand"],
            qids=["Q1"],
            resolved_labels=["Apple Inc."],
            corpus=corpus,
            excluded_article_ids=set(),
            manual_aliases={"Q1": ["Apple", "AAPL"]},
            audit_size=5,
        )

        self.assertEqual(list(audit["article_id"]), ["a1"])
        self.assertIn("supplier", audit.iloc[0]["matched_query_terms"])

    def test_build_report_payload_includes_pairwise_summary(self) -> None:
        queries = [
            EvaluationQuery("q1", "Query 1", ["Q1"], ["memory"], "Query 1 memory", "Query 1", ["Nvidia"]),
            EvaluationQuery("q2", "Query 2", ["Q2"], ["foundry"], "Query 2 foundry", "Query 2", ["TSMC"]),
        ]
        query_reports = [
            {
                "query_id": "q1",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.2,
                            "recall_at_k": 0.3,
                            "ndcg_at_k": 0.2,
                            "mrr_at_k": 0.5,
                        }
                    },
                    "graphrag": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.4,
                            "recall_at_k": 0.5,
                            "ndcg_at_k": 0.5,
                            "mrr_at_k": 0.7,
                        }
                    },
                },
            },
            {
                "query_id": "q2",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.3,
                            "recall_at_k": 0.4,
                            "ndcg_at_k": 0.4,
                            "mrr_at_k": 0.6,
                        }
                    },
                    "graphrag": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.5,
                            "recall_at_k": 0.6,
                            "ndcg_at_k": 0.6,
                            "mrr_at_k": 0.8,
                        }
                    },
                },
            },
        ]

        payload = build_report_payload(
            queries=queries,
            query_reports=query_reports,
            corpus=pd.DataFrame(),
            graph_nodes=pd.DataFrame(),
            graph_edges=pd.DataFrame(),
            article_entities=pd.DataFrame(),
            config={},
        )

        summary = payload["comparative_summary"]
        self.assertEqual(summary["status"], "computed")
        self.assertEqual(summary["systems"]["vector_baseline"]["computed_queries"], 2)
        self.assertAlmostEqual(summary["systems"]["graphrag"]["mean_ndcg_at_k"], 0.55)

        ndcg_pairwise = summary["pairwise"]["graphrag_vs_vector_baseline"]["metrics"]["ndcg_at_k"]
        self.assertEqual(ndcg_pairwise["wins"], 2)
        self.assertEqual(ndcg_pairwise["ties"], 0)
        self.assertEqual(ndcg_pairwise["losses"], 0)
        self.assertAlmostEqual(ndcg_pairwise["mean_delta"], 0.25)
        self.assertAlmostEqual(ndcg_pairwise["median_delta"], 0.25)
        self.assertAlmostEqual(ndcg_pairwise["wilcoxon_p_value"], 0.5)

    def test_summarize_judgment_coverage_counts_documents_present_in_corpus(self) -> None:
        queries = [
            EvaluationQuery("q1", "Query 1", ["Q1"], ["memory"], "Query 1 memory", "Query 1", ["Nvidia"]),
            EvaluationQuery("q2", "Query 2", ["Q2"], ["foundry"], "Query 2 foundry", "Query 2", ["TSMC"]),
        ]
        judgments = {
            "q1": {"a1": 3, "a2": 1},
            "q2": {"a3": 2},
        }
        corpus = pd.DataFrame(
            [
                {"article_id": "a1"},
                {"article_id": "a4"},
            ]
        )

        coverage = summarize_judgment_coverage(
            queries=queries,
            judgments=judgments,
            corpus=corpus,
        )

        self.assertEqual(coverage["status"], "computed")
        self.assertEqual(coverage["approved_judgments_total"], 3)
        self.assertEqual(coverage["approved_judgments_present_in_corpus"], 1)
        self.assertEqual(coverage["relevant_judgments_total"], 2)
        self.assertEqual(coverage["relevant_judgments_present_in_corpus"], 1)
        self.assertAlmostEqual(coverage["approved_judgment_coverage"], 1 / 3)
        self.assertAlmostEqual(coverage["relevant_judgment_coverage"], 0.5)
        self.assertAlmostEqual(coverage["query_relevant_coverage"], 0.5)

    def test_build_report_payload_marks_comparison_not_comparable_with_low_relevant_coverage(self) -> None:
        queries = [
            EvaluationQuery("q1", "Query 1", ["Q1"], ["memory"], "Query 1 memory", "Query 1", ["Nvidia"]),
            EvaluationQuery("q2", "Query 2", ["Q2"], ["foundry"], "Query 2 foundry", "Query 2", ["TSMC"]),
        ]
        query_reports = [
            {
                "query_id": "q1",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.2,
                            "recall_at_k": 0.3,
                            "ndcg_at_k": 0.2,
                            "mrr_at_k": 0.5,
                        }
                    },
                    "graphrag": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.4,
                            "recall_at_k": 0.5,
                            "ndcg_at_k": 0.5,
                            "mrr_at_k": 0.7,
                        }
                    },
                },
            },
            {
                "query_id": "q2",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.3,
                            "recall_at_k": 0.4,
                            "ndcg_at_k": 0.4,
                            "mrr_at_k": 0.6,
                        }
                    },
                    "graphrag": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.5,
                            "recall_at_k": 0.6,
                            "ndcg_at_k": 0.6,
                            "mrr_at_k": 0.8,
                        }
                    },
                },
            },
        ]
        judgments = {
            "q1": {"a1": 3},
            "q2": {"a2": 2},
        }

        payload = build_report_payload(
            queries=queries,
            query_reports=query_reports,
            corpus=pd.DataFrame([{"article_id": "ax"}]),
            graph_nodes=pd.DataFrame(),
            graph_edges=pd.DataFrame(),
            article_entities=pd.DataFrame(),
            config={},
            judgments=judgments,
        )

        self.assertEqual(payload["comparative_summary"]["status"], "not_comparable")
        self.assertEqual(
            payload["comparative_summary"]["reason"],
            "insufficient_relevant_judgment_coverage",
        )
        self.assertEqual(
            payload["dataset_summary"]["judgment_coverage"]["relevant_judgments_present_in_corpus"],
            0,
        )


    def test_aggregate_by_subset_groups_metrics_per_view_and_bucket(self) -> None:
        query_reports = [
            {
                "query_id": "q1",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.2,
                            "recall_at_k": 0.4,
                            "ndcg_at_k": 0.5,
                            "mrr_at_k": 0.5,
                        }
                    },
                    "graphrag": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.4,
                            "recall_at_k": 0.6,
                            "ndcg_at_k": 0.7,
                            "mrr_at_k": 0.8,
                        }
                    },
                },
            },
            {
                "query_id": "q2",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.6,
                            "recall_at_k": 0.6,
                            "ndcg_at_k": 0.6,
                            "mrr_at_k": 0.7,
                        }
                    },
                    "graphrag": {
                        "metrics": {"status": "not_computed"}
                    },
                },
            },
            {
                "query_id": "q3",
                "systems": {
                    "vector_baseline": {
                        "metrics": {
                            "status": "computed",
                            "precision_at_k": 0.1,
                            "recall_at_k": 0.1,
                            "ndcg_at_k": 0.1,
                            "mrr_at_k": 0.2,
                        }
                    },
                },
            },
        ]
        raw_queries = [
            {"consulta_id": "q1", "profile": "graph", "qids_empresas": ["Q182477"]},
            {"consulta_id": "q2", "profile": "bm25",  "qids_empresas": ["Q1"]},
            {"consulta_id": "q3", "profile": "graph", "qids_empresas": ["Q2"]},
        ]
        subset_config = {
            "version": "subset-views-test",
            "views": [
                {
                    "name": "by_profile",
                    "field": "profile",
                    "buckets": [
                        {"label": "graph", "values": ["graph"]},
                        {"label": "bm25",  "values": ["bm25"]},
                    ],
                },
                {
                    "name": "by_hub_density",
                    "field": "computed:hub_density",
                    "buckets": [
                        {"label": "high", "rule": "max_seed_mentions >= 200"},
                        {"label": "low",  "rule": "max_seed_mentions < 200"},
                    ],
                },
            ],
        }

        result = aggregate_by_subset(
            query_reports=query_reports,
            raw_queries=raw_queries,
            subset_config=subset_config,
            qid_mention_counts={"Q182477": 325, "Q1": 30, "Q2": 10},
        )

        self.assertEqual(result["version"], "subset-views-test")
        by_profile = next(v for v in result["views"] if v["name"] == "by_profile")
        graph_bucket = next(b for b in by_profile["buckets"] if b["label"] == "graph")
        self.assertEqual(graph_bucket["n_queries"], 2)
        self.assertEqual(graph_bucket["query_ids"], ["q1", "q3"])
        graph_vector_summary = graph_bucket["systems"]["vector_baseline"]
        self.assertEqual(graph_vector_summary["computed_queries"], 2)
        self.assertAlmostEqual(graph_vector_summary["mean_ndcg_at_k"], 0.3)
        graph_graphrag_summary = graph_bucket["systems"]["graphrag"]
        self.assertEqual(graph_graphrag_summary["computed_queries"], 1)
        self.assertAlmostEqual(graph_graphrag_summary["mean_ndcg_at_k"], 0.7)

        by_hub = next(v for v in result["views"] if v["name"] == "by_hub_density")
        high_bucket = next(b for b in by_hub["buckets"] if b["label"] == "high")
        self.assertEqual(high_bucket["query_ids"], ["q1"])
        low_bucket = next(b for b in by_hub["buckets"] if b["label"] == "low")
        self.assertEqual(sorted(low_bucket["query_ids"]), ["q2", "q3"])

        bucket_totals = {
            view["name"]: sum(b["n_queries"] for b in view["buckets"])
            for view in result["views"]
        }
        self.assertEqual(bucket_totals, {"by_profile": 3, "by_hub_density": 3})

    def test_render_markdown_report_includes_subset_summary_when_present(self) -> None:
        payload = {
            "generated_at": "2026-04-29T00:00:00Z",
            "dataset_summary": {"queries": 1},
            "comparative_summary": {
                "status": "computed",
                "system_order": [],
                "systems": {},
                "pairwise_order": [],
                "pairwise": {},
            },
            "subset_summary": {
                "version": "subset-views-test",
                "system_order": ["graphrag"],
                "views": [
                    {
                        "name": "by_profile",
                        "field": "profile",
                        "narrative": "Main view.",
                        "buckets": [
                            {
                                "label": "graph",
                                "n_queries": 1,
                                "query_ids": ["q1"],
                                "systems": {
                                    "graphrag": {
                                        "status": "computed",
                                        "computed_queries": 1,
                                        "mean_ndcg_at_k": 0.42,
                                        "mean_recall_at_k": 0.5,
                                        "mean_mrr_at_k": 0.6,
                                        "mean_precision_at_k": 0.3,
                                    }
                                },
                            }
                        ],
                    }
                ],
            },
            "queries": [],
        }

        markdown = render_markdown_report(payload)

        self.assertIn("## Subset summary", markdown)
        self.assertIn("### View: by_profile", markdown)
        self.assertIn("#### bucket: graph (n=1)", markdown)
        self.assertIn("| `graphrag` | 1 | 0.420 | 0.500 | 0.600 | 0.300 |", markdown)


if __name__ == "__main__":
    unittest.main()
