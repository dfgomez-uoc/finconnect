"""Local review UI for comparing FinConnect retrieval systems.

The UI is intentionally small and local-first. It runs as a WSGI app using the
standard library plus `jinja2`, which is already available in the environment.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import cached_property
import json
import mimetypes
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from finconnect.evaluation.retrieval_report import EvaluationQuery, load_evaluation_queries
from finconnect.linking.entity_linker import load_manual_aliases
from finconnect.llm.news_summarizer import (
    SynthesisResult,
    synthesize_for_query,
)
from finconnect.retrieval.fusion import DEFAULT_RRF_K, fuse_rrf_vector_graph
from finconnect.retrieval.graphrag_qa_search import GraphRAGQAConfig
from finconnect.retrieval.service import (
    GraphQARetrievalService,
    GraphSearchResult,
    RetrievalComparisonResult,
    RetrievalComparisonService,
    build_portfolio_aware_query_text,
    load_local_comparison_service,
    load_local_graph_qa_service,
)


PORTFOLIO_SPLIT_PATTERN = re.compile(r"[\n,;]+")
QID_PATTERN = re.compile(r"\bQ\d+\b")


@dataclass(frozen=True)
class LocalReviewUIConfig:
    """Artifact and runtime configuration for the local review UI."""

    queries_path: Path
    vectors_path: Path
    metadata_path: Path
    manifest_path: Path
    nodes_path: Path
    edges_path: Path
    article_entities_path: Path
    corpus_path: Path
    aliases_path: Path | None = None
    provider_name: str = "fastembed"
    debug_dimension: int = 64
    default_vector_top_k: int = 5
    default_graph_top_k: int = 10
    default_max_hops: int = 2
    news_summarizer_name: str = "off"
    llm_provider: str = "anthropic"
    relation_vectors_path: Path | None = None
    relation_metadata_path: Path | None = None
    entity_vectors_path: Path | None = None
    entity_metadata_path: Path | None = None
    qa_config_path: Path | None = None
    storage: str = "csv"


@dataclass(frozen=True)
class PortfolioMatch:
    """One resolved portfolio entity ready for UI display."""

    raw_text: str
    node_id: str
    label: str
    matched_on: str
    match_type: str


@dataclass(frozen=True)
class PortfolioResolution:
    """Resolved portfolio payload used by the UI and the retrieval service."""

    raw_text: str
    portfolio_items: list[str]
    resolved_entities: list[PortfolioMatch]
    unresolved_inputs: list[str]


class PortfolioResolver:
    """Resolve human-readable portfolio text into canonical graph node ids."""

    def __init__(
        self,
        nodes: pd.DataFrame,
        *,
        manual_aliases: dict[str, list[str]] | None = None,
    ) -> None:
        manual_aliases = manual_aliases or {}
        entity_nodes = nodes.copy()
        if "node_type" in entity_nodes.columns:
            entity_nodes = entity_nodes[entity_nodes["node_type"] == "entity"].copy()

        self._nodes_by_id: dict[str, dict[str, str]] = {}
        self._direct_lookup: dict[str, list[dict[str, object]]] = {}
        self._scan_entries: list[dict[str, object]] = []

        seed_node_ids = {
            str(row.node_id)
            for row in entity_nodes.itertuples(index=False)
            if _coerce_bool(getattr(row, "is_seed", False))
        }
        if not seed_node_ids:
            seed_node_ids = {str(row.node_id) for row in entity_nodes.itertuples(index=False)}

        seen_direct: set[tuple[str, str, str]] = set()
        seen_scan: set[tuple[str, str]] = set()

        for row in entity_nodes.itertuples(index=False):
            node_id = str(row.node_id)
            label = str(row.label)
            self._nodes_by_id[node_id] = {"node_id": node_id, "label": label}
            self._register_direct_entry(
                node_id=node_id,
                label=label,
                match_text=label,
                match_type="label exacta",
                priority=3,
                seen=seen_direct,
            )
            if node_id in seed_node_ids:
                self._register_scan_entry(
                    node_id=node_id,
                    label=label,
                    match_text=label,
                    match_type="label inferida",
                    priority=3,
                    seen=seen_scan,
                )

        for node_id, aliases in manual_aliases.items():
            node = self._nodes_by_id.get(str(node_id))
            if node is None:
                continue
            for alias in aliases:
                self._register_direct_entry(
                    node_id=node["node_id"],
                    label=node["label"],
                    match_text=alias,
                    match_type="alias manual",
                    priority=2,
                    seen=seen_direct,
                )
                if node["node_id"] in seed_node_ids:
                    self._register_scan_entry(
                        node_id=node["node_id"],
                        label=node["label"],
                        match_text=alias,
                        match_type="alias inferido",
                        priority=2,
                        seen=seen_scan,
                    )

        self._scan_entries.sort(
            key=lambda entry: (
                -int(entry["token_count"]),
                -int(entry["priority"]),
                str(entry["label"]),
            )
        )

    def resolve(self, raw_text: str) -> PortfolioResolution:
        raw_text = raw_text.strip()
        if not raw_text:
            return PortfolioResolution(
                raw_text="",
                portfolio_items=[],
                resolved_entities=[],
                unresolved_inputs=[],
            )

        resolved_by_node: dict[str, PortfolioMatch] = {}
        unresolved_inputs: list[str] = []

        for qid in QID_PATTERN.findall(raw_text):
            match = self._resolve_qid(qid)
            if match is None:
                unresolved_inputs.append(qid)
                continue
            resolved_by_node.setdefault(match.node_id, match)

        remaining_text = QID_PATTERN.sub(" ", raw_text).strip()
        for item in parse_portfolio_items(remaining_text):
            direct_match = self._resolve_direct(item)
            if direct_match is not None:
                resolved_by_node.setdefault(direct_match.node_id, direct_match)
                continue

            inferred_matches = self._infer_from_text(item)
            if inferred_matches:
                for inferred_match in inferred_matches:
                    resolved_by_node.setdefault(inferred_match.node_id, inferred_match)
                continue

            unresolved_inputs.append(item)

        return PortfolioResolution(
            raw_text=raw_text,
            portfolio_items=list(resolved_by_node.keys()),
            resolved_entities=list(resolved_by_node.values()),
            unresolved_inputs=unresolved_inputs,
        )

    def _resolve_qid(self, qid: str) -> PortfolioMatch | None:
        node = self._nodes_by_id.get(str(qid))
        if node is None:
            return None
        return PortfolioMatch(
            raw_text=str(qid),
            node_id=node["node_id"],
            label=node["label"],
            matched_on=str(qid),
            match_type="QID exacto",
        )

    def _resolve_direct(self, raw_text: str) -> PortfolioMatch | None:
        raw_text = raw_text.strip()
        if not raw_text:
            return None

        normalized = normalize_lookup_text(raw_text)
        if not normalized:
            return None

        candidates = self._direct_lookup.get(normalized, [])
        node_ids = {str(candidate["node_id"]) for candidate in candidates}
        if len(node_ids) != 1:
            return None

        best = sorted(
            candidates,
            key=lambda candidate: (-int(candidate["priority"]), str(candidate["label"])),
        )[0]
        return PortfolioMatch(
            raw_text=raw_text,
            node_id=str(best["node_id"]),
            label=str(best["label"]),
            matched_on=str(best["match_text"]),
            match_type=str(best["match_type"]),
        )

    def _infer_from_text(self, raw_text: str) -> list[PortfolioMatch]:
        normalized_text = normalize_lookup_text(raw_text)
        if not normalized_text:
            return []

        candidates: list[dict[str, object]] = []
        for entry in self._scan_entries:
            pattern = re.compile(rf"(?<!\S){re.escape(str(entry['match_norm']))}(?!\S)")
            search = pattern.search(normalized_text)
            if search is None:
                continue
            candidates.append(
                {
                    "entry": entry,
                    "span": search.span(),
                }
            )

        candidates.sort(
            key=lambda candidate: (
                int(candidate["span"][0]),
                -int(candidate["entry"]["token_count"]),
                -int(candidate["entry"]["priority"]),
                str(candidate["entry"]["label"]),
            )
        )

        matches: list[PortfolioMatch] = []
        occupied_spans: list[tuple[int, int]] = []
        seen_nodes: set[str] = set()

        for candidate in candidates:
            entry = candidate["entry"]
            span = candidate["span"]
            if str(entry["node_id"]) in seen_nodes:
                continue
            if any(_spans_overlap(span, occupied) for occupied in occupied_spans):
                continue
            occupied_spans.append(span)
            seen_nodes.add(str(entry["node_id"]))
            matches.append(
                PortfolioMatch(
                    raw_text=raw_text.strip(),
                    node_id=str(entry["node_id"]),
                    label=str(entry["label"]),
                    matched_on=str(entry["match_text"]),
                    match_type=str(entry["match_type"]),
                )
            )

        return matches

    def _register_direct_entry(
        self,
        *,
        node_id: str,
        label: str,
        match_text: str,
        match_type: str,
        priority: int,
        seen: set[tuple[str, str, str]],
    ) -> None:
        normalized = normalize_lookup_text(match_text)
        if not normalized:
            return
        key = (node_id, normalized, match_type)
        if key in seen:
            return
        seen.add(key)
        self._direct_lookup.setdefault(normalized, []).append(
            {
                "node_id": node_id,
                "label": label,
                "match_text": match_text,
                "match_type": match_type,
                "priority": priority,
            }
        )

    def _register_scan_entry(
        self,
        *,
        node_id: str,
        label: str,
        match_text: str,
        match_type: str,
        priority: int,
        seen: set[tuple[str, str]],
    ) -> None:
        normalized = normalize_lookup_text(match_text)
        if not normalized:
            return
        key = (node_id, normalized)
        if key in seen:
            return
        seen.add(key)
        self._scan_entries.append(
            {
                "node_id": node_id,
                "label": label,
                "match_text": match_text,
                "match_norm": normalized,
                "match_type": match_type,
                "priority": priority,
                "token_count": len(normalized.split()),
            }
        )


class LocalReviewWSGIApp:
    """WSGI app that renders a local retrieval comparison UI."""

    def __init__(self, config: LocalReviewUIConfig) -> None:
        self.config = config
        self.template_environment = Environment(
            loader=FileSystemLoader(str(self.template_root)),
            autoescape=select_autoescape(enabled_extensions=("html", "xml")),
        )
        try:
            from finconnect.llm.news_summarizer import build_news_summarizer

            self.news_summarizer = build_news_summarizer(config.news_summarizer_name)
        except Exception:
            # Never let a summariser init failure break the UI.
            from finconnect.llm.news_summarizer import DisabledNewsSummarizer

            self.news_summarizer = DisabledNewsSummarizer()

    @property
    def template_root(self) -> Path:
        return Path(__file__).resolve().parent / "templates"

    @property
    def static_root(self) -> Path:
        return Path(__file__).resolve().parent / "static"

    @property
    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[4]

    @cached_property
    def graph_nodes(self) -> pd.DataFrame:
        if self.config.storage == "neo4j":
            from finconnect.storage.neo4j_backend import _fetch_nodes_df

            with self._neo4j_driver.session(
                database=self._neo4j_database
            ) as session:
                return _fetch_nodes_df(session)
        return pd.read_csv(self.config.nodes_path)

    @cached_property
    def _neo4j_driver(self):
        from finconnect.storage.neo4j_client import build_driver

        return build_driver()

    @property
    def _neo4j_database(self) -> str:
        from finconnect.pipeline_defaults import NEO4J_DATABASE

        return NEO4J_DATABASE

    @cached_property
    def manual_aliases(self) -> dict[str, list[str]]:
        aliases_path = self.config.aliases_path
        if aliases_path is None or not aliases_path.exists():
            return {}
        return load_manual_aliases(aliases_path)

    @cached_property
    def portfolio_resolver(self) -> PortfolioResolver:
        return PortfolioResolver(self.graph_nodes, manual_aliases=self.manual_aliases)

    @cached_property
    def saved_queries(self) -> list[EvaluationQuery]:
        nodes = self.graph_nodes[["node_id", "label"]].copy()
        return load_evaluation_queries(self.config.queries_path, nodes)

    @cached_property
    def comparison_service(self) -> RetrievalComparisonService:
        if self.config.storage == "neo4j":
            from finconnect.storage.neo4j_backend import (
                load_neo4j_comparison_service,
            )

            return load_neo4j_comparison_service(
                corpus_path=self.config.corpus_path,
                driver=self._neo4j_driver,
                provider_name=self.config.provider_name,
                debug_dimension=self.config.debug_dimension,
            )
        return load_local_comparison_service(
            vectors_path=self.config.vectors_path,
            metadata_path=self.config.metadata_path,
            manifest_path=self.config.manifest_path,
            nodes_path=self.config.nodes_path,
            edges_path=self.config.edges_path,
            article_entities_path=self.config.article_entities_path,
            corpus_path=self.config.corpus_path,
            provider_name=self.config.provider_name,
            debug_dimension=self.config.debug_dimension,
        )

    @cached_property
    def graph_qa_service(self) -> GraphQARetrievalService | None:
        cfg = self.config
        if cfg.storage == "neo4j":
            from finconnect.storage.neo4j_backend import (
                load_neo4j_graph_qa_service,
            )

            qa_config = self._load_qa_config()
            return load_neo4j_graph_qa_service(
                corpus_path=cfg.corpus_path,
                driver=self._neo4j_driver,
                provider_name=cfg.provider_name,
                debug_dimension=cfg.debug_dimension,
                config=qa_config,
            )
        required = (
            cfg.relation_vectors_path,
            cfg.relation_metadata_path,
            cfg.entity_vectors_path,
            cfg.entity_metadata_path,
        )
        if any(path is None or not Path(path).exists() for path in required):
            return None
        qa_config = self._load_qa_config()
        return load_local_graph_qa_service(
            nodes_path=cfg.nodes_path,
            edges_path=cfg.edges_path,
            article_entities_path=cfg.article_entities_path,
            relation_vectors_path=Path(cfg.relation_vectors_path),
            relation_metadata_path=Path(cfg.relation_metadata_path),
            entity_vectors_path=Path(cfg.entity_vectors_path),
            entity_metadata_path=Path(cfg.entity_metadata_path),
            article_vectors_path=cfg.vectors_path,
            article_metadata_path=cfg.metadata_path,
            article_manifest_path=cfg.manifest_path,
            corpus_path=cfg.corpus_path,
            provider_name=cfg.provider_name,
            debug_dimension=cfg.debug_dimension,
            config=qa_config,
        )

    def _load_qa_config(self) -> GraphRAGQAConfig:
        path = self.config.qa_config_path
        if path is None or not Path(path).exists():
            return GraphRAGQAConfig()
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return GraphRAGQAConfig(
            n_edge=int(payload.get("n_edge", 5)),
            k_hop=int(payload.get("k_hop", 2)),
            alpha=float(payload.get("alpha", 0.5)),
            beta=float(payload.get("beta", 0.2)),
            gamma=float(payload.get("gamma", 0.3)),
            structural_decay=float(payload.get("structural_decay", 0.5)),
            aggregation=str(payload.get("aggregation", "logsumexp")),
            entity_score_normalization=str(
                payload.get("entity_score_normalization", "none")
            ),
        )

    def __call__(self, environ: dict[str, Any], start_response) -> list[bytes]:
        path = environ.get("PATH_INFO", "/") or "/"
        if path == "/" or path == "/index":
            params = parse_query_params(environ.get("QUERY_STRING", ""))
            html = self.render_index_page(params)
            body = html.encode("utf-8")
            start_response(
                "200 OK",
                [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                ],
            )
            return [body]

        if path.startswith("/static/"):
            return self._serve_file(
                start_response,
                root=self.static_root,
                relative_path=path.removeprefix("/static/"),
            )

        if path.startswith("/vendor/"):
            return self._serve_file(
                start_response,
                root=self.repo_root / "lib",
                relative_path=path.removeprefix("/vendor/"),
            )

        body = b"Not found"
        start_response(
            "404 Not Found",
            [
                ("Content-Type", "text/plain; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]

    @cached_property
    def portfolio_catalog(self) -> list[dict[str, str]]:
        nodes = self.graph_nodes.copy()
        if "node_type" in nodes.columns:
            nodes = nodes[nodes["node_type"] == "entity"].copy()
        if "is_seed" in nodes.columns:
            nodes = nodes[nodes["is_seed"].map(_coerce_bool)].copy()

        records: list[dict[str, str]] = []
        for row in nodes.itertuples(index=False):
            node_id = str(row.node_id)
            aliases = self.manual_aliases.get(node_id, [])
            records.append(
                {
                    "node_id": node_id,
                    "label": str(row.label),
                    "aliases_text": ", ".join(aliases),
                }
            )
        return sorted(records, key=lambda item: item["label"])

    def render_index_page(self, params: dict[str, Any]) -> str:
        template = self.template_environment.get_template("local_review.html")
        context = self.build_page_context(params)
        return template.render(**context)

    def build_page_context(self, params: dict[str, Any]) -> dict[str, Any]:
        state = self._build_request_state(params)
        state["llm_summary_available"] = bool(getattr(self.news_summarizer, "enabled", False))
        context: dict[str, Any] = {
            "page_title": "FinConnect Local Review",
            "saved_queries": [self._query_option(query) for query in self.saved_queries],
            "portfolio_catalog": self.portfolio_catalog,
            "state": state,
            "results": None,
            "error_message": None,
            "artifact_summary": {
                "queries": str(self.config.queries_path),
                "corpus": str(self.config.corpus_path),
                "nodes": str(self.config.nodes_path),
                "edges": str(self.config.edges_path),
                "article_entities": str(self.config.article_entities_path),
                "provider": self.config.provider_name,
            },
        }

        if not state["submitted"]:
            return context

        if not state["query_text"] or not state["portfolio_items"]:
            context["error_message"] = self._request_error_message(state)
            return context

        try:
            comparison = self.comparison_service.search(
                query_text=state["query_text"],
                portfolio_items=state["portfolio_items"],
                vector_top_k=state["vector_top_k"],
                graph_top_k=state["graph_top_k"],
                max_hops=state["max_hops"],
                include_seed_nodes=not state["indirect_only"],
            )
        except Exception as exc:
            context["error_message"] = str(exc)
            return context

        qa_response = None
        qa_service = self.graph_qa_service
        if qa_service is not None:
            try:
                qa_response = qa_service.search(
                    portfolio_items=state["portfolio_items"],
                    query_text=state["query_text"],
                    top_k=state["graph_top_k"],
                )
            except Exception as exc:  # pragma: no cover - surface as warning
                context["qa_warning"] = f"graphrag_qa failed: {exc}"
                qa_response = None

        context["results"] = self._build_results_context(comparison, qa_response)
        if state.get("enable_ai_synthesis"):
            context["ai_synthesis"] = self._run_ai_synthesis(
                query_text=state["query_text"],
                results_context=context["results"],
            )
        if state.get("enable_llm_summary") and self.news_summarizer.enabled:
            try:
                summary_articles = self._articles_for_summary(context["results"])
                portfolio_labels = state.get("portfolio_resolution", {}).get(
                    "resolved_labels", []
                )
                summary = self.news_summarizer.summarise(
                    query_text=state["query_text"],
                    portfolio_labels=portfolio_labels,
                    articles=summary_articles,
                )
            except Exception as exc:  # pragma: no cover - surface as warning
                context["llm_summary_error"] = f"LLM summary failed: {exc}"
            else:
                if summary is not None:
                    context["llm_summary"] = {
                        "synthesis": summary.synthesis,
                        "per_article": summary.per_article,
                        "cached": summary.cached,
                    }
        return context

    def _run_ai_synthesis(
        self,
        *,
        query_text: str,
        results_context: dict[str, Any],
    ) -> dict[str, Any]:
        """Run the demo synthesis layer over the graph panel's top results.

        Always uses the GraphRAG panel (graphrag_qa when available, otherwise
        the structural fallback). Returns a context-shape ready for the
        template.
        """

        graph_rows = results_context.get("graph_rows") or []
        if not graph_rows:
            return {
                "available": False,
                "reason": "No hay resultados del retriever para sintetizar.",
            }
        retrieved_docs: list[dict[str, object]] = []
        short_id_by_full: dict[str, str] = {}
        seen_ids: set[str] = set()
        for row in graph_rows[:10]:
            article_id = str(row.get("article_id") or "")
            if not article_id or article_id in seen_ids:
                continue
            seen_ids.add(article_id)
            extra = row.get("extra") or {}
            paths = extra.get("explainability_paths") or []
            short_id = _short_article_id(article_id)
            short_id_by_full[article_id] = short_id
            retrieved_docs.append(
                {
                    "article_id": short_id,
                    "title": row.get("title"),
                    "summary": row.get("summary"),
                    "explainability_paths": paths,
                }
            )
        retriever_name = results_context.get("graph_kind") or "graph"
        try:
            result: SynthesisResult = synthesize_for_query(
                query=query_text,
                retrieved_docs=retrieved_docs,
                retriever_name=retriever_name,
                provider=self.config.llm_provider,
            )
        except Exception as exc:  # pragma: no cover - surfaced as warning
            return {
                "available": False,
                "reason": f"Error al llamar al modelo: {exc}",
            }
        return {
            "available": True,
            "provider": result.provider,
            "model": result.model,
            "retriever_name": retriever_name,
            "synthesis_text": result.synthesis_text,
            "paths_table": [
                {
                    "seed": row.seed,
                    "relation": row.relation,
                    "entity": row.entity,
                    "article_id": row.article_id,
                    "depth": row.depth,
                }
                for row in result.paths_table
            ][:10],
            "cached": result.cached,
        }

    def _articles_for_summary(self, results_context: dict[str, Any]) -> list[dict[str, object]]:
        """Pick top graphrag rows first, fall back to vector rows for coverage."""

        seen: set[str] = set()
        articles: list[dict[str, object]] = []
        for row in (results_context.get("graph_rows") or [])[:10]:
            aid = str(row["article_id"])
            if aid in seen:
                continue
            seen.add(aid)
            articles.append(
                {
                    "article_id": aid,
                    "title": row.get("title"),
                    "summary": row.get("summary"),
                    "retrieval_sources": row.get("provenance"),
                }
            )
        if len(articles) < 10:
            for row in (results_context.get("vector_rows") or [])[:10]:
                aid = str(row["article_id"])
                if aid in seen:
                    continue
                seen.add(aid)
                articles.append(
                    {
                        "article_id": aid,
                        "title": row.get("title"),
                        "summary": row.get("summary"),
                        "retrieval_sources": row.get("provenance"),
                    }
                )
                if len(articles) >= 10:
                    break
        return articles

    def _build_request_state(self, params: dict[str, Any]) -> dict[str, Any]:
        selected_query = self._selected_query(_param_str(params, "query_id"))
        query_text = _param_str(params, "query_text").strip()
        selected_portfolio_items = _param_list(params, "portfolio_item")
        legacy_portfolio_text = _param_str(params, "portfolio").strip()

        if selected_query is not None:
            if not query_text:
                query_text = selected_query.query_text
            if not selected_portfolio_items and not legacy_portfolio_text:
                selected_portfolio_items = list(selected_query.qids)

        portfolio_text = ", ".join(selected_portfolio_items).strip()
        resolution_source = portfolio_text or legacy_portfolio_text
        portfolio_resolution = self.portfolio_resolver.resolve(resolution_source)
        portfolio_items = portfolio_resolution.portfolio_items
        portfolio_labels = [match.label for match in portfolio_resolution.resolved_entities]
        vector_query_text = build_portfolio_aware_query_text(query_text, portfolio_labels)
        submitted = bool(
            _param_str(params, "query_id").strip()
            or _param_str(params, "query_text").strip()
            or selected_portfolio_items
            or legacy_portfolio_text
        )

        return {
            "query_id": selected_query.query_id if selected_query is not None else "",
            "query_name": selected_query.name if selected_query is not None else "",
            "query_terms": selected_query.query_terms if selected_query is not None else [],
            "query_text": query_text,
            "query_text_display": _collapse_repeated_query(query_text),
            "portfolio": portfolio_text,
            "portfolio_items": portfolio_items,
            "portfolio_labels": portfolio_labels,
            "vector_query_text": vector_query_text,
            "portfolio_resolution": asdict(portfolio_resolution),
            "vector_top_k": parse_positive_int(
                _param_str(params, "vector_top_k") or None,
                default=self.config.default_vector_top_k,
                minimum=1,
                maximum=20,
            ),
            "graph_top_k": parse_positive_int(
                _param_str(params, "graph_top_k") or None,
                default=self.config.default_graph_top_k,
                minimum=1,
                maximum=20,
            ),
            "max_hops": parse_positive_int(
                _param_str(params, "max_hops") or None,
                default=self.config.default_max_hops,
                minimum=1,
                maximum=4,
            ),
            "indirect_only": _param_str(params, "indirect_only") == "on",
            "enable_llm_summary": _param_str(params, "llm_summary") in {"on", "1", "true"},
            "enable_ai_synthesis": _param_str(params, "ai_synthesis") in {"on", "1", "true"},
            "submitted": submitted,
        }

    def _selected_query(self, query_id: str) -> EvaluationQuery | None:
        if not query_id:
            return None
        for query in self.saved_queries:
            if query.query_id == query_id:
                return query
        return None

    def _query_option(self, query: EvaluationQuery) -> dict[str, Any]:
        payload = asdict(query)
        payload["portfolio_text"] = self._portfolio_display_text(query.qids)
        payload["portfolio_qids"] = ",".join(query.qids)
        payload["query_terms_text"] = ", ".join(query.query_terms)
        return payload

    def _portfolio_display_text(self, qids: list[str]) -> str:
        labels_by_qid = dict(
            zip(self.graph_nodes["node_id"], self.graph_nodes["label"], strict=False)
        )
        labels = [str(labels_by_qid.get(qid, qid)) for qid in qids]
        return ", ".join(labels)

    def _request_error_message(self, state: dict[str, Any]) -> str:
        if not state["query_text"] and not state["portfolio_items"]:
            return (
                "La consulta necesita texto y al menos una entidad de cartera para ejecutar la comparación."
            )

        if not state["query_text"]:
            return "La consulta necesita texto para ejecutar la comparación."

        unresolved = state["portfolio_resolution"].get("unresolved_inputs", [])
        base_message = (
            "La comparacion necesita al menos una entidad de cartera. Selecciona empresas de la cartera activa."
        )
        if unresolved:
            return f"{base_message} No resueltas: {', '.join(unresolved)}."
        return base_message

    def _build_results_context(
        self,
        comparison: RetrievalComparisonResult,
        qa_response: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if qa_response is not None and not qa_response.get("results", pd.DataFrame()).empty:
            graph_results = qa_response["results"]
            graph_seed_nodes = qa_response["seed_nodes"]
            graph_expanded_nodes = qa_response["expanded_nodes"]
            graph_label = "GraphRAG (query-aware)"
            graph_kind = "graphrag_qa"
        else:
            graph_results = comparison.graph.results
            graph_seed_nodes = comparison.graph.seed_nodes
            graph_expanded_nodes = comparison.graph.expanded_nodes
            graph_label = "GraphRAG (structural)"
            graph_kind = "graphrag"

        vector_ids = article_ids(comparison.vector_results)
        graph_ids = article_ids(graph_results)
        overlap = vector_ids & graph_ids

        hybrid_pool_size = max(
            len(comparison.vector_results), len(graph_results), 1
        )
        hybrid_payload = fuse_rrf_vector_graph(
            vector_results=comparison.vector_results,
            graph_results=graph_results,
            top_k=hybrid_pool_size,
            rrf_k=DEFAULT_RRF_K,
        )
        hybrid_results = hybrid_payload["results"]

        return {
            "summary": {
                "vector_results": int(len(comparison.vector_results)),
                "graph_results": int(len(graph_results)),
                "expanded_nodes": int(len(graph_expanded_nodes)),
                "resolved_seeds": int(len(graph_seed_nodes)),
                "overlap": int(len(overlap)),
            },
            "graph_label": graph_label,
            "graph_kind": graph_kind,
            "vector_query_text": comparison.vector_query_text,
            "vector_rows": self._table_rows(
                comparison.vector_results,
                overlap=overlap,
                graph_ids=graph_ids,
                score_key="score",
                extra_columns=[],
                is_graph_table=False,
            ),
            "graph_rows": self._table_rows(
                graph_results,
                overlap=overlap,
                graph_ids=graph_ids,
                score_key="score",
                extra_columns=[
                    "min_depth",
                    "matched_nodes",
                    "relation_evidence",
                    "seed_evidence",
                    "explainability_paths",
                ],
                is_graph_table=True,
            ),
            "hybrid_rows": self._hybrid_table_rows(hybrid_results),
            "hybrid_diagnostics": hybrid_payload["diagnostics"],
            "graph_payload_json": json.dumps(
                build_expansion_graph_payload(
                    seed_nodes=graph_seed_nodes,
                    expanded_nodes=graph_expanded_nodes,
                ),
                ensure_ascii=False,
            ),
            "seed_rows": dataframe_rows(graph_seed_nodes, ["node_id", "label"]),
            "expanded_rows": dataframe_rows(
                graph_expanded_nodes,
                ["node_id", "node_label", "depth", "via_property_label", "path"],
            ),
            "expansion_paths_table": _build_expansion_paths_table(graph_expanded_nodes),
            "top_graph_result": self._top_graph_result_from_frame(graph_results),
        }

    def _table_rows(
        self,
        dataframe: pd.DataFrame,
        *,
        overlap: set[str],
        graph_ids: set[str],
        score_key: str,
        extra_columns: list[str],
        is_graph_table: bool,
    ) -> list[dict[str, Any]]:
        if dataframe.empty:
            return []

        rows: list[dict[str, Any]] = []
        for record in dataframe.to_dict(orient="records"):
            article_id = str(record.get("article_id", ""))
            provenance = _row_provenance(
                article_id=article_id,
                overlap=overlap,
                graph_ids=graph_ids,
                is_graph_table=is_graph_table,
            )
            rows.append(
                {
                    **_base_row_payload(record, score_key=score_key),
                    "article_id": article_id,
                    "overlap": article_id in overlap,
                    "provenance": provenance,
                    "extra": _build_row_extras(record, extra_columns),
                }
            )
        return rows

    def _hybrid_table_rows(self, dataframe: pd.DataFrame) -> list[dict[str, Any]]:
        if dataframe is None or dataframe.empty:
            return []

        rows: list[dict[str, Any]] = []
        for record in dataframe.to_dict(orient="records"):
            sources = _parse_retrieval_sources(record.get("retrieval_sources"))
            rows.append(
                {
                    **_base_row_payload(record, score_key="score"),
                    "article_id": str(record.get("article_id", "")),
                    "provenance": _provenance_from_sources(sources),
                    "vector_rank": _safe_int(record.get("vector_rank")),
                    "graphrag_rank": _safe_int(record.get("graphrag_rank")),
                    "extra": {
                        "min_depth": _safe_int(record.get("min_depth")),
                        "relation_evidence": _clean_value(record.get("relation_evidence")),
                        "seed_evidence": _clean_value(record.get("seed_evidence")),
                    },
                }
            )
        return rows

    def _top_graph_result(self, graph: GraphSearchResult) -> dict[str, Any] | None:
        return self._top_graph_result_from_frame(graph.results)

    def _top_graph_result_from_frame(self, frame: pd.DataFrame) -> dict[str, Any] | None:
        if frame is None or frame.empty:
            return None
        row = frame.iloc[0].to_dict()
        article_id = _clean_value(row.get("article_id"))
        relation_evidence = _clean_value(row.get("relation_evidence"))
        min_depth = _safe_int(row.get("min_depth"))
        if not relation_evidence:
            relation_evidence = (
                "atribución directa" if min_depth == 0 else "—"
            )
        return {
            "title": _clean_value(row.get("title")) or "(sin título)",
            "article_id": str(article_id) if article_id is not None else "",
            "article_id_short": _short_article_id(article_id),
            "relation_evidence": relation_evidence,
            "seed_evidence": _clean_value(row.get("seed_evidence")) or "—",
            "min_depth": min_depth if min_depth is not None else "—",
        }

    def _serve_file(
        self,
        start_response,
        *,
        root: Path,
        relative_path: str,
    ) -> list[bytes]:
        target = (root / relative_path).resolve()
        root_resolved = root.resolve()
        if root_resolved not in target.parents and target != root_resolved:
            return self._not_found(start_response)
        if not target.exists() or not target.is_file():
            return self._not_found(start_response)

        body = target.read_bytes()
        content_type = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        start_response(
            "200 OK",
            [
                ("Content-Type", content_type),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]

    def _not_found(self, start_response) -> list[bytes]:
        body = b"Not found"
        start_response(
            "404 Not Found",
            [
                ("Content-Type", "text/plain; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]


def create_local_review_app(config: LocalReviewUIConfig) -> LocalReviewWSGIApp:
    """Factory for the local review WSGI app."""

    return LocalReviewWSGIApp(config)


def parse_query_params(query_string: str) -> dict[str, Any]:
    """Parse a query string, preserving repeated portfolio items."""

    parsed = parse_qs(query_string, keep_blank_values=False)
    compact: dict[str, Any] = {}
    for key, values in parsed.items():
        if not values:
            continue
        if key == "portfolio_item":
            compact[key] = values
            continue
        compact[key] = values[-1]
    return compact


def parse_portfolio_items(raw_value: str) -> list[str]:
    """Parse portfolio text preserving multi-token labels."""

    return [token.strip() for token in PORTFOLIO_SPLIT_PATTERN.split(raw_value.strip()) if token.strip()]


def normalize_lookup_text(value: str) -> str:
    """Normalize free text for stable alias and label matching."""

    return " ".join(re.findall(r"[a-z0-9]+", str(value).lower()))


def parse_positive_int(
    raw_value: str | None,
    *,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    """Parse and clamp an integer option for UI forms."""

    try:
        value = int(str(raw_value).strip())
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, value))


def format_score(value: object) -> str:
    """Render ranking scores in a compact, stable way."""

    if value is None:
        return ""
    try:
        return f"{float(value):.3f}"
    except (TypeError, ValueError):
        return str(value)


def _base_row_payload(record: dict[str, Any], *, score_key: str) -> dict[str, Any]:
    """Common shape for any row rendered in the result panels."""

    title = _clean_value(record.get("title")) or "(sin título)"
    summary = _strip_html(record.get("summary"))
    return {
        "rank": record.get("rank"),
        "score": format_score(record.get(score_key)),
        "title": title,
        "summary": summary,
        "url": _clean_value(record.get("url")),
        "source": _clean_value(record.get("source")),
        "published_at": _clean_value(record.get("published_at")),
    }


def _build_row_extras(record: dict[str, Any], columns: list[str]) -> dict[str, Any]:
    """Project optional graph-only columns and trim long explainability paths."""

    extras = {column: _clean_value(record.get(column)) for column in columns}
    if "min_depth" in extras:
        extras["min_depth"] = _safe_int(extras["min_depth"])
    if "matched_nodes" in extras:
        extras["matched_nodes"] = _safe_int(extras["matched_nodes"])
    if "explainability_paths" in extras:
        explainability = extras["explainability_paths"]
        if isinstance(explainability, list):
            extras["explainability_paths"] = explainability[:2]
        else:
            extras["explainability_paths"] = []
    return extras


def _row_provenance(
    *,
    article_id: str,
    overlap: set[str],
    graph_ids: set[str],
    is_graph_table: bool,
) -> str:
    """Resolve the per-row provenance pill for the vector and graph panels."""

    if article_id in overlap:
        return "both"
    if is_graph_table or article_id in graph_ids:
        return "graph"
    return "vector"


def _parse_retrieval_sources(value: object) -> list[str]:
    """Split the ``"a; b"`` retrieval_sources field into a clean token list."""

    if not value:
        return []
    return [token.strip() for token in str(value).split(";") if token.strip()]


def _provenance_from_sources(sources: list[str]) -> str:
    """Provenance pill for fused rows, derived from the contributing channels."""

    in_vector = "vector_baseline" in sources
    in_graph = "graphrag" in sources
    if in_vector and in_graph:
        return "both"
    if in_graph:
        return "graph"
    return "vector"


def dataframe_rows(dataframe: pd.DataFrame, columns: list[str]) -> list[dict[str, Any]]:
    """Return selected dataframe rows ready for HTML rendering."""

    if dataframe.empty:
        return []
    selected = dataframe[[column for column in columns if column in dataframe.columns]].copy()
    selected = selected.where(selected.notna(), None)
    return selected.to_dict(orient="records")


def article_ids(dataframe: pd.DataFrame) -> set[str]:
    """Return article ids from a retrieval dataframe, tolerating empty tables."""

    if "article_id" not in dataframe.columns:
        return set()
    return {str(value) for value in dataframe["article_id"].dropna().tolist()}


def _param_str(params: dict[str, Any], key: str) -> str:
    value = params.get(key, "")
    if isinstance(value, list):
        return str(value[-1]) if value else ""
    return str(value)


def _param_list(params: dict[str, Any], key: str) -> list[str]:
    value = params.get(key, [])
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    return [text] if text else []


def _coerce_bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def _safe_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _clean_value(value: Any) -> Any:
    """Collapse pandas NaN to None so dicts shipped to Jinja never render 'nan'."""

    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _strip_html(text: object) -> str:
    """Strip HTML tags from corpus snippets that occasionally leak markup."""

    if text is None:
        return ""
    cleaned = _clean_value(text)
    if cleaned is None:
        return ""
    stripped = _HTML_TAG_RE.sub(" ", str(cleaned))
    return _WHITESPACE_RE.sub(" ", stripped).strip()


def _collapse_repeated_query(text: str) -> str:
    """Collapse the exact-half duplication that the loader produces when
    ``query_terms`` are a token-level split of ``query_text`` (bigrams escape
    ``_unique_in_order`` in retrieval_report.py). Display-only; the canonical
    chain still flows through the original ``query_text``."""

    tokens = text.split()
    n = len(tokens)
    if n >= 2 and n % 2 == 0 and tokens[: n // 2] == tokens[n // 2 :]:
        return " ".join(tokens[: n // 2])
    return text


def _short_article_id(article_id: object, *, head: int = 12) -> str:
    """Truncate sha256 article ids for compact display and prompt citations."""

    text = str(article_id or "").strip()
    if not text:
        return ""
    if text.startswith("sha256:") and len(text) > 7 + head:
        return f"{text[: 7 + head]}…"
    if len(text) > head + 4:
        return f"{text[: head]}…"
    return text


def _build_expansion_paths_table(
    expanded_nodes: pd.DataFrame, *, limit: int = 16
) -> list[dict[str, Any]]:
    """Project the multihop expansion into a flat table for the UI.

    Filters to depth>=1 rows so the table shows the actual graph traversal
    (seed --P_xxx--> entity) rather than the trivial seed-self attribution
    that already appears in the synthesis paths_table. Sorted by depth then
    seed label so consecutive rows share a seed.
    """

    if expanded_nodes is None or expanded_nodes.empty:
        return []
    needed = {
        "seed_label",
        "via_property_id",
        "via_property_label",
        "node_label",
        "depth",
    }
    if not needed.issubset(expanded_nodes.columns):
        return []
    frame = expanded_nodes[expanded_nodes["depth"].fillna(0).astype(int) >= 1]
    if frame.empty:
        return []
    frame = frame.sort_values(by=["depth", "seed_label", "node_label"])
    rows: list[dict[str, Any]] = []
    for record in frame.head(limit).to_dict(orient="records"):
        rows.append(
            {
                "seed": _clean_value(record.get("seed_label")) or "",
                "relation": _clean_value(record.get("via_property_label")) or "self",
                "relation_id": _clean_value(record.get("via_property_id")) or "",
                "entity": _clean_value(record.get("node_label")) or "",
                "depth": _safe_int(record.get("depth")) or 0,
            }
        )
    return rows


def _spans_overlap(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def build_expansion_graph_payload(
    *,
    seed_nodes: pd.DataFrame,
    expanded_nodes: pd.DataFrame,
) -> dict[str, Any]:
    """Build a vis-network payload from the graph expansion trace."""

    nodes_by_id: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    for row in seed_nodes.itertuples(index=False):
        nodes_by_id[str(row.node_id)] = {
            "id": str(row.node_id),
            "label": str(row.label),
            "shape": "star",
            "size": 30,
            "color": {"background": "#000078", "border": "#00005a"},
            "title": f"{row.label} ({row.node_id})",
        }

    for row in expanded_nodes.itertuples(index=False):
        node_id = str(row.node_id)
        depth = int(row.depth)
        label = str(getattr(row, "node_label", node_id))
        if node_id not in nodes_by_id:
            nodes_by_id[node_id] = {
                "id": node_id,
                "label": label,
                "shape": "dot",
                "size": 22 if depth == 1 else 18,
                "color": {
                    "background": "#73EDFF" if depth == 1 else "#DDD5C2",
                    "border": "#1BA7BA" if depth == 1 else "#A58D63",
                },
                "title": f"{label} ({node_id})<br>depth={depth}<br>path={row.path}",
            }
        if getattr(row, "previous_node_id", None) and getattr(row, "via_property_id", None):
            edges.append(
                {
                    "from": str(row.previous_node_id),
                    "to": node_id,
                    "label": str(row.via_property_label),
                    "arrows": "to",
                    "color": {"color": "#9999C9", "highlight": "#000078"},
                    "title": str(row.via_property_id),
                }
            )

    return {
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
    }
