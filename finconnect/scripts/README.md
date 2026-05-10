# Scripts

Command-line entry points for FinConnect, grouped by intention.

## reproduce/

The four commands a reviewer runs to reproduce the headline numbers
from a clean checkout. They read only from the bundled artefacts and
from a local Neo4j container. No external API key is required.

## demo/

Three commands that show the system in action against the bundled
data. The interactive review UI and the graph visualisation are
offline. The synthesis demo calls a remote LLM and runs only when an
API key is present.

## pipeline/

The build pipeline that produced the bundled artefacts, organised in
five stages (`corpus`, `graph`, `linking`, `embeddings`, `evaluation`).
The scripts are kept as evidence of how the data was built.
Re-running them requires Guardian and Wikidata access, IP rotation
against Wikidata throttling, and remote LLM credentials. The bundled
artefacts under `data/` are the canonical outputs.

## release/

The packager that produces `dist/finconnect_system/` from this repo.

Each subdirectory has its own README describing the scripts inside,
their inputs, their outputs, and the order in which they run.
