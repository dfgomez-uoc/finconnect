#!/usr/bin/env python3
"""Build article embeddings for the normalized FinConnect corpus.

What it does:
- loads the normalized corpus
- reads `text_for_embedding`
- generates one vector per article
- writes vectors, metadata, and a manifest

Example:
    python3 finconnect/scripts/pipeline/embeddings/build_article_embeddings.py \
      data/noticias/procesadas/noticias_normalizadas_v1.csv \
      --provider fastembed \
      --dataset-name article_embeddings_fastembed_v1 \
      --language-filter en
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.embeddings.pipeline import (
    build_chunk_metadata_dataframe,
    build_metadata_dataframe,
    expand_chunks_dataframe,
    generate_embeddings,
    load_corpus_dataframe,
    prepare_embedding_input,
    write_embedding_artifacts,
)
from finconnect.embeddings.providers import build_provider


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build article embeddings for the normalized FinConnect corpus (experimental helper)."
    )
    parser.add_argument(
        "input_dataset",
        help="Normalized corpus dataset in CSV or JSONL format.",
    )
    parser.add_argument(
        "--output-dir",
        default="data/noticias/embeddings",
        help="Directory where embedding artifacts will be written.",
    )
    parser.add_argument(
        "--dataset-name",
        default="article_embeddings_v1",
        help="Base name for the generated embedding artifacts.",
    )
    parser.add_argument(
        "--provider",
        default="debug-hash",
        choices=["debug-hash", "fastembed"],
        help="Embedding backend. `debug-hash` is for wiring only; `fastembed` is the real local provider.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help=(
            "Hugging Face model id for the fastembed provider. "
            "Defaults to the provider default (BAAI/bge-small-en-v1.5). "
            "Use BAAI/bge-large-en-v1.5 for the large-embedding ablation."
        ),
    )
    parser.add_argument(
        "--language-filter",
        default="en",
        help="Optional language filter. Use an empty string to keep all languages.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Embedding batch size.",
    )
    parser.add_argument(
        "--debug-dimension",
        type=int,
        default=64,
        help="Vector size for the debug-hash provider.",
    )
    parser.add_argument(
        "--chunking",
        action="store_true",
        help="Split long article bodies into chunks and embed one vector per chunk.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=300,
        help="Target whitespace-token size per chunk (with --chunking).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=50,
        help="Tokens overlapping between consecutive chunks (with --chunking).",
    )
    parser.add_argument(
        "--chunk-min-tokens",
        type=int,
        default=50,
        help="Drop chunks smaller than this unless they are the only chunk (with --chunking).",
    )
    parser.add_argument(
        "--chunk-short-article-threshold",
        type=int,
        default=400,
        help="Articles below this many tokens are kept as a single chunk (with --chunking).",
    )
    parser.add_argument(
        "--load-neo4j",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "After writing the embedding artifacts, refresh the corresponding "
            "table in Neo4j. Loads :Article (chunking off) or :Chunk (chunking "
            "on) only when the written paths match the canonical fastembed "
            "artifacts; out-of-scope ablations (large) are skipped silently."
        ),
    )
    return parser


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    input_path = Path(args.input_dataset)
    dataframe = load_corpus_dataframe(input_path)

    language_filter = args.language_filter or None
    prepared = prepare_embedding_input(dataframe, language_filter=language_filter)
    if args.chunking:
        prepared = expand_chunks_dataframe(
            prepared,
            chunk_size=args.chunk_size,
            overlap=args.chunk_overlap,
            min_chunk_tokens=args.chunk_min_tokens,
            short_article_threshold=args.chunk_short_article_threshold,
        )
    provider = build_provider(
        args.provider,
        dimension=args.debug_dimension,
        model_name=args.embedding_model,
    )
    vectors = generate_embeddings(prepared, provider=provider, batch_size=args.batch_size)
    if args.chunking:
        metadata = build_chunk_metadata_dataframe(
            prepared,
            provider_name=provider.name,
            vector_dimension=vectors.shape[1] if vectors.ndim == 2 and vectors.size else 0,
        )
    else:
        metadata = build_metadata_dataframe(
            prepared,
            provider_name=provider.name,
            vector_dimension=vectors.shape[1] if vectors.ndim == 2 and vectors.size else 0,
        )
    artifacts = write_embedding_artifacts(
        vectors=vectors,
        metadata=metadata,
        output_dir=Path(args.output_dir),
        dataset_name=args.dataset_name,
        provider_name=provider.name,
        source_dataset=str(input_path),
        language_filter=language_filter,
    )

    summary = {
        "input_dataset": str(input_path),
        "provider": provider.name,
        "embedding_model": getattr(provider, "model_name", None),
        "rows_input": len(dataframe),
        "rows_embedded": len(prepared),
        "chunking": bool(args.chunking),
        "chunk_size": args.chunk_size if args.chunking else None,
        "chunk_overlap": args.chunk_overlap if args.chunking else None,
        "language_filter": language_filter,
        "dimension": int(vectors.shape[1]) if vectors.ndim == 2 and vectors.size else 0,
        "artifacts": {
            "vectors": artifacts.vectors_path,
            "metadata": artifacts.metadata_path,
            "manifest": artifacts.manifest_path,
        },
        "warning": (
            "debug-hash is a wiring provider only and must not be used for final experimental results."
            if provider.name == "debug-hash"
            else None
        ),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.load_neo4j:
        from finconnect.pipeline_defaults import (
            EMBEDDINGS_CHUNKED_NPY,
            EMBEDDINGS_FASTEMBED_NPY,
        )

        written_npy = Path(artifacts.vectors_path).resolve()
        if args.chunking and written_npy == Path(EMBEDDINGS_CHUNKED_NPY).resolve():
            from finconnect.storage.neo4j_writer import run_neo4j_load

            print("[embeddings] Loading chunks into Neo4j")
            run_neo4j_load(["chunks"], on_unreachable="warn")
        elif (
            not args.chunking
            and written_npy == Path(EMBEDDINGS_FASTEMBED_NPY).resolve()
        ):
            from finconnect.storage.neo4j_writer import run_neo4j_load

            print("[embeddings] Loading articles into Neo4j")
            run_neo4j_load(["articles"], on_unreachable="warn")
        else:
            print(
                f"[embeddings] Skipping Neo4j load: {written_npy} is not the "
                "canonical fastembed/chunk artifact for this migration."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
