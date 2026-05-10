#!/usr/bin/env python3
"""Build article-entity links with the hybrid linker (experimental helper)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.linking.entity_linker import (
    build_entity_catalog,
    build_linking_manifest,
    load_alias_definitions_layered,
    write_entity_catalog,
    write_linking_outputs,
)
from finconnect.linking.hybrid_linker import HybridLinkingConfig, link_articles_hybrid
from finconnect.linking.providers import (
    EmbeddingLinker,
    GraphCoherenceScorer,
    build_llm_disambiguator,
    build_ner_provider,
    build_node_family_by_id,
)
from finconnect.embeddings.providers import build_provider as build_embedding_provider
from finconnect.pipeline_defaults import (
    ARTICLE_ENTITIES_CSV,
    ARTICLE_ENTITIES_DATASET,
    DEFAULT_EMBEDDING_MODEL,
    ENTITY_ALIASES_EXECUTIVES_JSON,
    ENTITY_ALIASES_JSON,
    ENTITY_CATALOG_CSV,
    GRAPH_EDGES_CSV,
    GRAPH_ENTITY_EMBEDDINGS_CSV,
    GRAPH_ENTITY_EMBEDDINGS_NPY,
    GRAPH_NODES_CSV,
    NORMALIZED_CORPUS_CSV,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Link normalized articles with the hybrid linker (dict + NER + LLM + graph coherence)."
    )
    parser.add_argument("--corpus", default=NORMALIZED_CORPUS_CSV)
    parser.add_argument("--nodes", default=GRAPH_NODES_CSV)
    parser.add_argument("--edges", default=GRAPH_EDGES_CSV)
    parser.add_argument("--output-dir", default="data/noticias/procesadas")
    parser.add_argument(
        "--dataset-name",
        default=ARTICLE_ENTITIES_DATASET,
        help="Base name for generated linking files. Use 'article_entities_hybrid' to avoid overwriting the v3 output.",
    )
    parser.add_argument("--catalog-output", default=ENTITY_CATALOG_CSV)
    parser.add_argument("--aliases-config", default=ENTITY_ALIASES_JSON)
    parser.add_argument(
        "--aliases-executives-config",
        default=ENTITY_ALIASES_EXECUTIVES_JSON,
        help=(
            "Optional secondary alias layer with CEO aliases registered "
            "under each company QID. Skipped if the file does not exist."
        ),
    )
    parser.add_argument(
        "--ner-provider",
        default="spacy",
        choices=["spacy", "debug-ner"],
        help="Stage-2 NER provider.",
    )
    parser.add_argument(
        "--llm-disambiguator",
        default="debug",
        choices=["off", "debug", "anthropic", "google"],
        help=(
            "Stage-3 disambiguator. 'off' drops ambiguous mentions, "
            "'debug' picks the first candidate, 'anthropic' / 'google' route "
            "real LLM calls through the provider (require ANTHROPIC_API_KEY "
            "or GOOGLE_API_KEY)."
        ),
    )
    parser.add_argument(
        "--linker-version",
        default="hybrid-linker-v1",
        help="Label stored in the linking output.",
    )
    parser.add_argument(
        "--embedding-linker",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Stage 2.5 embedding linker. Embeds article text and proposes "
            "top-k semantically similar conceptual graph nodes "
            "(industry/material/regulation/technology). Disable with "
            "--no-embedding-linker."
        ),
    )
    parser.add_argument(
        "--embedding-threshold",
        type=float,
        default=0.55,
        help="Cosine similarity threshold for embedding-linker candidates.",
    )
    parser.add_argument(
        "--embedding-topk",
        type=int,
        default=20,
        help="Top-k conceptual candidates per article from the embedding linker.",
    )
    parser.add_argument(
        "--embedding-vectors",
        default=GRAPH_ENTITY_EMBEDDINGS_NPY,
        help="Path to the entity embedding matrix used by Stage 2.5.",
    )
    parser.add_argument(
        "--embedding-metadata",
        default=GRAPH_ENTITY_EMBEDDINGS_CSV,
        help="Path to the metadata CSV aligned with the entity embedding matrix.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBEDDING_MODEL,
        help="Hugging Face model id used to embed article text in Stage 2.5.",
    )
    parser.add_argument(
        "--drop-threshold",
        type=int,
        default=5,
        help=(
            "Minimum number of coherent peers required before isolated "
            "candidates are dropped by the graph coherence stage."
        ),
    )
    parser.add_argument(
        "--load-neo4j",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After writing article_entities.csv, refresh the MENTIONS edges "
            "in Neo4j. Skips with a warning if Neo4j is unreachable. Only "
            "runs when --dataset-name matches the canonical artifact path."
        ),
    )
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    corpus = pd.read_csv(Path(args.corpus))
    nodes = pd.read_csv(Path(args.nodes))
    edges = pd.read_csv(Path(args.edges))
    alias_definitions = load_alias_definitions_layered(
        [Path(args.aliases_config), Path(args.aliases_executives_config)]
    )

    catalog = build_entity_catalog(nodes, edges, alias_definitions)
    write_entity_catalog(catalog, Path(args.catalog_output))

    ner_provider = build_ner_provider(args.ner_provider)
    llm_judge = build_llm_disambiguator(args.llm_disambiguator)
    coherence = GraphCoherenceScorer(edges, drop_threshold=args.drop_threshold)

    embedding_linker = None
    if args.embedding_linker:
        vectors_path = Path(args.embedding_vectors)
        metadata_path = Path(args.embedding_metadata)
        if not vectors_path.exists() or not metadata_path.exists():
            print(
                f"[linker] Skipping Stage 2.5: missing {vectors_path} or {metadata_path}. "
                "Run finconnect/scripts/pipeline/embeddings/build_graph_embeddings.py first."
            )
        else:
            embedder = build_embedding_provider("fastembed", model_name=args.embedding_model)
            embedding_linker = EmbeddingLinker.from_paths(
                embedder=embedder,
                vectors_path=vectors_path,
                metadata_path=metadata_path,
                node_family_by_id=build_node_family_by_id(catalog),
                threshold=args.embedding_threshold,
                top_k=args.embedding_topk,
            )

    linking = link_articles_hybrid(
        corpus,
        catalog,
        edges,
        ner_provider=ner_provider,
        llm_judge=llm_judge,
        coherence=coherence,
        embedding_linker=embedding_linker,
        config=HybridLinkingConfig(linker_version=args.linker_version),
    )
    manifest = build_linking_manifest(
        article_entities=linking,
        entity_catalog=catalog,
        corpus_rows=int(len(corpus)),
        nodes_path=args.nodes,
        edges_path=args.edges,
        corpus_path=args.corpus,
        linker_version=args.linker_version,
        aliases_config_path=args.aliases_config,
    )
    manifest["ner_provider"] = ner_provider.name
    manifest["llm_disambiguator"] = llm_judge.name
    manifest["embedding_linker"] = (
        {
            "enabled": True,
            "threshold": args.embedding_threshold,
            "top_k": args.embedding_topk,
            "model": args.embedding_model,
        }
        if embedding_linker is not None
        else {"enabled": False}
    )
    if not linking.empty:
        manifest["link_method_counts"] = (
            linking["link_method"].value_counts().to_dict()
        )
    outputs = write_linking_outputs(
        linking,
        manifest,
        Path(args.output_dir),
        args.dataset_name,
    )
    csv_path = outputs["csv"]
    jsonl_path = outputs["jsonl"]
    manifest_path = outputs["manifest"]

    summary = {
        "corpus_rows": int(len(corpus)),
        "entity_catalog_size": int(len(catalog)),
        "aliases_config": args.aliases_config,
        "ner_provider": ner_provider.name,
        "llm_disambiguator": llm_judge.name,
        "links": int(len(linking)),
        "linked_articles": int(linking["article_id"].nunique()) if not linking.empty else 0,
        "linked_nodes": int(linking["node_id"].nunique()) if not linking.empty else 0,
        "link_method_counts": manifest.get("link_method_counts", {}),
        "outputs": {
            "csv": csv_path,
            "jsonl": jsonl_path,
            "manifest": manifest_path,
            "catalog": str(Path(args.catalog_output)),
        },
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.load_neo4j:
        canonical_csv = Path(ARTICLE_ENTITIES_CSV).resolve()
        written_csv = Path(csv_path).resolve()
        if written_csv == canonical_csv:
            from finconnect.storage.neo4j_writer import run_neo4j_load

            print("[linker] Loading mentions into Neo4j")
            run_neo4j_load(["mentions"], on_unreachable="warn")
        else:
            print(
                f"[linker] Skipping Neo4j load: {written_csv} is not the "
                f"canonical artifact ({canonical_csv})."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
