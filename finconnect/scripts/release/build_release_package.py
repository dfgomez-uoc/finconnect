"""Build the FinConnect release package under ``dist/finconnect_system/``.

The script copies an explicit allowlist of paths from the working repo
into a clean staging tree, applies global exclusion patterns
(`__pycache__`, `.DS_Store`, ...), validates that no prohibited path
slipped in, and emits a ``MANIFEST.txt`` with file sizes and sha256.

Usage:
    python finconnect/scripts/release/build_release_package.py
    python finconnect/scripts/release/build_release_package.py --output dist/finconnect_system
    python finconnect/scripts/release/build_release_package.py --check-only

The allowlist below is the single source of truth for what ships in
the package. Update it in lockstep with the canonical artefacts under
``data/`` and the public documentation under ``docs/release/``.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT = REPO_ROOT / "dist" / "finconnect_system"


# ---------------------------------------------------------------------------
# Allowlist: root-level files copied verbatim.
# ---------------------------------------------------------------------------
ROOT_FILES: list[str] = [
    "docker-compose.yml",
    "Makefile",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
]


# ---------------------------------------------------------------------------
# Allowlist: directories copied recursively. Exclusion patterns apply within.
# ---------------------------------------------------------------------------
ROOT_DIRS: list[str] = [
    "finconnect",
    "lib",
]


# ---------------------------------------------------------------------------
# Allowlist: data/ artefacts. Strict file-by-file list to keep the package
# small and reviewable. Mirrors §B of phase1_inventory_and_decisions.md.
# ---------------------------------------------------------------------------
DATA_FILES: list[str] = [
    # Top-level reference
    "data/nasdaq-listed.csv",
    # Corpus
    "data/noticias/procesadas/noticias_normalizadas.csv",
    "data/noticias/procesadas/noticias_normalizadas.jsonl",
    "data/noticias/procesadas/article_entities.csv",
    "data/noticias/procesadas/article_entities.jsonl",
    "data/noticias/procesadas/article_entities_manifest.json",
    "data/noticias/procesadas/entity_catalog.csv",
    # Article embeddings (canonical + ablations consumed by load_neo4j --what all)
    "data/noticias/embeddings/article_embeddings_fastembed.npy",
    "data/noticias/embeddings/article_embeddings_fastembed_metadata.csv",
    "data/noticias/embeddings/article_embeddings_fastembed_manifest.json",
    "data/noticias/embeddings/article_embeddings_fastembed_large.npy",
    "data/noticias/embeddings/article_embeddings_fastembed_large_metadata.csv",
    "data/noticias/embeddings/article_embeddings_fastembed_large_manifest.json",
    "data/noticias/embeddings/article_chunk_embeddings.npy",
    "data/noticias/embeddings/article_chunk_embeddings_metadata.csv",
    "data/noticias/embeddings/article_chunk_embeddings_manifest.json",
    # BM25 lexical index
    "data/noticias/lexical/bm25_index.pkl",
    "data/noticias/lexical/bm25_index_manifest.json",
    # Graph
    "data/grafo/schema.md",
    "data/grafo/nodes.csv",
    "data/grafo/edges.csv",
    "data/grafo/embeddings/entities.npy",
    "data/grafo/embeddings/entities.csv",
    "data/grafo/embeddings/relations.npy",
    "data/grafo/embeddings/relations.csv",
    # Graph reproducibility seeds
    "data/grafo/seeds/wikidata_resolution.csv",
    "data/grafo/seeds/thematic_seeds.csv",
    "data/grafo/seeds/seed_config.json",
    # Evaluation set
    "data/conjunto_evaluacion/criterio_relevancia.md",
    "data/conjunto_evaluacion/judgments_usage.md",
    "data/conjunto_evaluacion/consultas.json",
    "data/conjunto_evaluacion/judgments.json",
    "data/conjunto_evaluacion/harness_config.json",
    "data/conjunto_evaluacion/linking_gold.json",
    "data/conjunto_evaluacion/corpus_composition.json",
    "data/conjunto_evaluacion/corpus_composition.md",
    "data/conjunto_evaluacion/reportes/retrieval_report.json",
    "data/conjunto_evaluacion/reportes/retrieval_report.md",
    "data/conjunto_evaluacion/reportes/reconciliation_report.json",
    "data/conjunto_evaluacion/reportes/reconciliation_report.md",
    # Historical references kept on purpose, marked in DATA.md
    "data/conjunto_evaluacion/judgments_pre_v3_merge.json",
    "data/grafo/nodes_pre_exclusion.csv",
    "data/grafo/edges_pre_exclusion.csv",
]


# ---------------------------------------------------------------------------
# Allowlist: explicit (src -> dst) copies. Used for path remapping, e.g.
# placing the public README at the package root from a source location.
# ---------------------------------------------------------------------------
EXPLICIT_COPIES: list[tuple[str, str]] = [
    # Public documentation drafted under docs/release/ in the working repo
    # and surfaced at the package root.
    ("docs/release/README.md", "README.md"),
    ("docs/release/INSTALL.md", "INSTALL.md"),
    ("docs/release/DATA.md", "DATA.md"),
    ("docs/release/ARCHITECTURE.md", "ARCHITECTURE.md"),
    ("docs/release/EVALUATION.md", "EVALUATION.md"),
    ("docs/release/LICENSE", "LICENSE"),
    # Technical reference reused under a flat docs/ folder.
    ("docs/implementation/neo4j_demo_queries.md", "docs/neo4j_demo_queries.md"),
]


# ---------------------------------------------------------------------------
# Patterns dropped silently when copying allowed trees.
# ---------------------------------------------------------------------------
EXCLUDE_GLOB_PATTERNS: list[str] = [
    "__pycache__",
    "*.pyc",
    "*.pyo",
    ".pytest_cache",
    ".DS_Store",
    "*.egg-info",
    ".ipynb_checkpoints",
    "*.log",
    "*.bak",
]


# ---------------------------------------------------------------------------
# Validation: substrings or names that must NOT appear in any path inside
# the staging tree. The script aborts with a non-zero exit if a hit lands.
# ---------------------------------------------------------------------------
PROHIBITED_PATH_SUBSTRINGS: list[str] = [
    "/M1/",
    "/M2/",
    "/M3/",
    "Toda la info del TFM",
    "TreballsFinals_20252",
    "correo_profesora",
    "internal_notes",
    "fechas_importantes",
    "personas_clave",
    "explorando-papers",
    "/.claude/",
    "/.vscode/",
    "/colors/",
    "__pycache__",
    ".pytest_cache",
    ".DS_Store",
    ".egg-info",
]


# ---------------------------------------------------------------------------
# Validation: file names that must never appear at any depth.
# ---------------------------------------------------------------------------
PROHIBITED_FILE_NAMES: list[str] = [
    ".env",
    "fechas_importantes.md",
    "personas_clave_tfm.md",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def matches_any(name: str, patterns: Iterable[str]) -> bool:
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def is_excluded(path: Path) -> bool:
    for part in path.parts:
        if matches_any(part, EXCLUDE_GLOB_PATTERNS):
            return True
    return False


def copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src_dir: Path, dst_dir: Path) -> int:
    count = 0
    for src_path in src_dir.rglob("*"):
        if src_path.is_dir():
            continue
        rel = src_path.relative_to(src_dir)
        if is_excluded(rel):
            continue
        copy_file(src_path, dst_dir / rel)
        count += 1
    return count


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(output_dir: Path) -> Path:
    manifest_path = output_dir / "MANIFEST.txt"
    files: list[tuple[str, int, str]] = []
    for path in sorted(output_dir.rglob("*")):
        if path.is_dir() or path == manifest_path:
            continue
        rel = path.relative_to(output_dir).as_posix()
        files.append((rel, path.stat().st_size, sha256_of(path)))

    total_bytes = sum(size for _, size, _ in files)
    with manifest_path.open("w", encoding="utf-8") as fh:
        fh.write("# FinConnect release package manifest\n")
        fh.write(f"# files: {len(files)}\n")
        fh.write(f"# total_bytes: {total_bytes}\n")
        fh.write("# columns: sha256<TAB>bytes<TAB>relative_path\n")
        for rel, size, digest in files:
            fh.write(f"{digest}\t{size}\t{rel}\n")
    return manifest_path


def validate(output_dir: Path) -> list[str]:
    issues: list[str] = []
    for path in output_dir.rglob("*"):
        if path.is_dir():
            continue
        rel = path.relative_to(output_dir).as_posix()

        if path.name in PROHIBITED_FILE_NAMES:
            issues.append(f"prohibited file name: {rel}")

        for needle in PROHIBITED_PATH_SUBSTRINGS:
            if needle in f"/{rel}":
                issues.append(f"prohibited path substring '{needle}': {rel}")
                break
    return issues


def reset_output_dir(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------


def build(output_dir: Path, check_only: bool = False) -> int:
    print(f"[release] source root: {REPO_ROOT}")
    print(f"[release] output:      {output_dir}")
    if check_only:
        print("[release] mode: check-only (no copy)")

    missing = check_sources()
    if missing:
        print("[release] ABORT: missing source paths:")
        for m in missing:
            print(f"  - {m}")
        return 2

    if check_only:
        print("[release] all source paths exist.")
        return 0

    reset_output_dir(output_dir)

    copied = 0

    for rel in ROOT_FILES:
        src = REPO_ROOT / rel
        copy_file(src, output_dir / rel)
        copied += 1

    for rel in ROOT_DIRS:
        src = REPO_ROOT / rel
        copied += copy_tree(src, output_dir / rel)

    for rel in DATA_FILES:
        src = REPO_ROOT / rel
        copy_file(src, output_dir / rel)
        copied += 1

    for src_rel, dst_rel in EXPLICIT_COPIES:
        src = REPO_ROOT / src_rel
        if not src.exists():
            print(f"[release] WARN: optional explicit source missing: {src_rel}")
            continue
        copy_file(src, output_dir / dst_rel)
        copied += 1

    print(f"[release] copied {copied} files")

    issues = validate(output_dir)
    if issues:
        print("[release] FAIL: validation issues:")
        for issue in issues:
            print(f"  - {issue}")
        return 1

    manifest = write_manifest(output_dir)
    print(f"[release] manifest: {manifest.relative_to(REPO_ROOT)}")
    print("[release] OK")
    return 0


def check_sources() -> list[str]:
    missing: list[str] = []
    for rel in ROOT_FILES + DATA_FILES:
        if not (REPO_ROOT / rel).is_file():
            missing.append(rel)
    for rel in ROOT_DIRS:
        if not (REPO_ROOT / rel).is_dir():
            missing.append(rel + "/")
    # EXPLICIT_COPIES are tolerated as missing during early stages
    # because the public docs are drafted later in the process.
    return missing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output directory for the staged package.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify source paths exist and exit without copying.",
    )
    args = parser.parse_args(argv)
    return build(args.output, check_only=args.check_only)


if __name__ == "__main__":
    sys.exit(main())
