# pipeline/linking

Links article mentions to graph entities.

## Reads

The normalised corpus produced by `pipeline/corpus/`, the graph
produced by `pipeline/graph/`, and the alias dictionaries under
`finconnect/configs/entity_aliases*.json`.

## Writes

`data/noticias/procesadas/article_entities.{csv,jsonl}` plus the
manifest with the run hash and counts. The canonical run holds
18,536 mention links covering 3,482 articles and 585 entities.

## build_article_entities_hybrid.py

The hybrid linker combines three candidate sources:

1. String matching against the alias dictionary.
2. Embedding similarity between mentions and entity labels.
3. Optional LLM disambiguation when the first two disagree.

The LLM step is configurable through the unified client factory
under `finconnect/src/finconnect/llm/clients/` and supports both
Anthropic Claude and Google Gemini. It is gated by the
corresponding API key.

## External dependencies

`ANTHROPIC_API_KEY` or `GOOGLE_API_KEY` only when the LLM
disambiguation step is enabled. The string and embedding paths are
offline.
