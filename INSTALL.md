# Installation

This document covers a clean install from the package root, the Neo4j
bootstrap, environment variables, and how to validate the installation
against the shipped tests and the reference evaluation report.

## Requirements

- Python 3.11 or newer.
- Docker with Compose v2 (`docker compose ...`).
- ~5 GB of free disk: ~1 GB for Python dependencies, ~100 MB for the
  packaged data, and ~3 GB for the Neo4j volume after a full load.
- ~4 GB of available RAM for Neo4j (`heap_max=2g`, `pagecache=1g`).

The package is regularly exercised on macOS (Apple Silicon) and Linux.
Windows is supported via WSL2.

## Python package

From the package root:

```bash
python3 -m pip install -e .                  # base
python3 -m pip install -e ".[fastembed]"     # add semantic embeddings
python3 -m pip install -e ".[reranker]"      # add cross-encoder reranker
python3 -m pip install -e ".[anthropic]"     # add Claude client
python3 -m pip install -e ".[google]"        # add Gemini client
python3 -m pip install -e ".[dev]"           # add pytest
```

Base dependencies: `jinja2`, `neo4j>=5.20`, `numpy`, `pandas`, `pyvis`,
`rank_bm25>=0.2.2`. The optional extras are required only by the
features they imply.

The hybrid linker, when run with LLM disambiguation, additionally needs
`spacy` and the `en_core_web_sm` model:

```bash
python3 -m pip install spacy
python3 -m spacy download en_core_web_sm
```

## Environment variables

`.env.example` is the source of truth. Copy it to `.env` and fill in the
required values:

```
ANTHROPIC_API_KEY=        # optional; Claude provider for synthesis or LLM-as-judge
GOOGLE_API_KEY=           # optional; Gemini provider for synthesis or LLM-as-judge
NEO4J_PASSWORD=           # required; ≥ 8 characters and ≠ "neo4j"
```

The Anthropic and Google keys are optional. Only `NEO4J_PASSWORD` must
be set before bringing the database up.

## Neo4j (default storage)

The graph and the 384-dim vector indexes live in
`neo4j:5.20-community` with the APOC core plugin, behind Docker
Compose. The CSV/NPY artefacts under `data/` remain the canonical,
diffable source of truth; Neo4j is the runtime store.

```bash
make neo4j-up                                       # start container, wait until healthy
python3 finconnect/scripts/reproduce/init_neo4j_schema.py     # constraints + 4 vector indexes
python3 finconnect/scripts/reproduce/load_neo4j.py --what all # populate from data/
```

Container details:

- Browser UI: <http://localhost:7474>
- Bolt: `bolt://localhost:7687`
- Container name: `finconnect-neo4j`
- Volumes: `neo4j_data`, `neo4j_logs` (created on first run)

Helper Make targets:

```bash
make neo4j-up        # start + wait for healthy
make neo4j-down      # stop and remove the container
make neo4j-shell     # cypher-shell as user "neo4j"
make neo4j-logs      # tail container logs
make neo4j-status    # docker compose ps neo4j
```

The CSV-backed retrievers stay alive as the no-Docker fallback. Pass
`--storage csv` to any read-side script (`build_retrieval_report.py`,
`run_local_review_ui.py`, `tune_graphrag_qa.py`) to bypass Neo4j.

## Validation

After installation:

```bash
python3 -m pytest finconnect/tests -q                  # unit + integration suite
python3 finconnect/scripts/reproduce/check_pipeline_artifacts.py # health check on data/
python3 finconnect/scripts/reproduce/run_evaluation.py           # reproducible evaluation
```

Expected outcomes on a clean install with the shipped data:

- `pytest` with a healthy Neo4j: 130 tests pass, 6 skip (LLM smoke
  and other env-gated tests), 1 known pre-existing failure
  (`test_neo4j_backend_parity.py::test_graphrag_parity`) covering
  a CSV vs Neo4j drift on the unnormalised `graphrag` ranker. It
  is documented in `EVALUATION.md` and is not a regression
  introduced by the install.
- `pytest` without Neo4j running: the two parity tests skip
  cleanly and there are no failures.
- `check_pipeline_artifacts.py`: prints the file inventory, sizes,
  and any drift relative to the manifests under `data/`.
- `run_evaluation.py`: emits the linking and retrieval reports
  under `data/conjunto_evaluacion/reportes/` and prints a SHA-256
  snapshot hash covering every input artefact. The hash matches
  across runs whenever the inputs are unchanged.

## Optional: synthesis demo

`finconnect/scripts/demo/run_generation_demo.py` produces a
portfolio-aware synthesis on top of the retrieval output. It calls a
remote LLM provider (Anthropic Claude or Google Gemini) and is not
part of the quickstart. It runs only when the relevant API key is
present in `.env`. See `EVALUATION.md` for the invocation.

## Common issues

- **Neo4j health check times out**: `NEO4J_PASSWORD` is missing,
  shorter than 8 characters, or equal to the literal string `neo4j`.
  Fix `.env` and run `make neo4j-down && make neo4j-up`.
- **`ImportError` for `fastembed`**: install the `fastembed` extra
  (`pip install -e ".[fastembed]"`).
- **Memory pressure on Neo4j**: the compose file caps the JVM heap at
  2 GB and the page cache at 1 GB. On hosts with less than 4 GB of
  free RAM, consider running with `--storage csv` instead.
- **Vector index missing on first read**: rerun
  `init_neo4j_schema.py` and `load_neo4j.py --what all` against an
  empty database; the constraint + index step is idempotent and must
  precede the load.
