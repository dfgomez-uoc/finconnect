# reproduce

Reproduce the headline evaluation report from a clean checkout. The
scripts here read the bundled artefacts under `data/` and the
configuration under `finconnect/configs/`, and write the linker and
retrieval reports under `data/conjunto_evaluacion/reportes/`.

## Order

Run the scripts in the order below. Each step is idempotent and safe
to re-run.

1. `init_neo4j_schema.py` creates constraints and the four vector
   indexes in the local Neo4j instance.
2. `load_neo4j.py --what all` populates Neo4j from the canonical
   CSV and NPY artefacts.
3. `check_pipeline_artifacts.py` verifies file inventory, sizes, and
   manifest hashes against the bundled state.
4. `run_evaluation.py` runs the linker and retrieval reports and
   prints a SHA-256 snapshot hash over every input artefact. A clean
   run on the shipped data reproduces the headline numbers in
   `EVALUATION.md`.

## Requirements

A running Neo4j instance reachable at `bolt://localhost:7687` with
`NEO4J_PASSWORD` set in `.env`. See `INSTALL.md` for the full
bootstrap procedure.

No external API key is required for any of these four scripts.
