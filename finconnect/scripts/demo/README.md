# demo

Three commands that exercise the system interactively against the
bundled data. None of them are part of the headline reproduction;
they exist to show what the retrievers and the generation layer do
on real queries.

## run_local_review_ui.py

A local web UI that places two retrievers side by side, surfaces
their top-k articles, and shows the judgment metadata. Used during
the live defence to compare vector retrieval against GraphRAG on the
same query. Offline. Reads from Neo4j by default; pass
`--storage csv` to bypass Docker.

## build_graph_visualization.py

Renders the knowledge graph (or a seed neighbourhood) to an
interactive HTML file using vis-network. Offline. Useful for
inspecting the graph structure without writing Cypher.

## run_generation_demo.py

Produces a portfolio-aware synthesis on top of any retriever's
top-k. Calls a remote LLM provider (Anthropic Claude or Google
Gemini), so it runs only when `ANTHROPIC_API_KEY` or
`GOOGLE_API_KEY` is present in `.env`. The headline metrics do not
depend on this script.
