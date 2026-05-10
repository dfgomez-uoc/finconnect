#!/usr/bin/env python3
"""Build the BM25 lexical index for the FinConnect normalized corpus.

Reads the normalized corpus CSV, tokenizes ``text_for_embedding`` using the
shared TOKEN_PATTERN, trains an Okapi BM25 model, and persists the index as a
pickle alongside a JSON manifest (document count, hashes, tokenizer).
"""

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

from finconnect.pipeline_defaults import (
    BM25_INDEX_MANIFEST,
    BM25_INDEX_PATH,
    NORMALIZED_CORPUS_CSV,
)
from finconnect.retrieval.lexical_search import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_TEXT_COLUMN,
    build_bm25_index,
    save_bm25_index,
)


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build the BM25 lexical index for FinConnect.")
    parser.add_argument("--corpus", default=NORMALIZED_CORPUS_CSV, help="Normalized corpus CSV.")
    parser.add_argument("--output", default=BM25_INDEX_PATH, help="Path for the BM25 pickle.")
    parser.add_argument("--manifest", default=BM25_INDEX_MANIFEST, help="Path for the manifest JSON.")
    parser.add_argument("--text-column", default=DEFAULT_TEXT_COLUMN, help="Column used for tokenization.")
    parser.add_argument("--k1", type=float, default=DEFAULT_BM25_K1)
    parser.add_argument("--b", type=float, default=DEFAULT_BM25_B)
    return parser


def main() -> int:
    args = build_argument_parser().parse_args()

    corpus_path = Path(args.corpus)
    corpus = pd.read_csv(corpus_path)
    index = build_bm25_index(
        corpus,
        text_column=args.text_column,
        k1=args.k1,
        b=args.b,
    )
    manifest = save_bm25_index(
        index,
        Path(args.output),
        Path(args.manifest),
        corpus_path=corpus_path,
    )
    print(json.dumps({"output": args.output, "manifest": args.manifest, **manifest}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
