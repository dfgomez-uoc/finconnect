# pipeline

The build pipeline that produced the bundled artefacts under
`data/`. The scripts run in five stages and are not part of the
reproduction flow. They are kept as evidence of how the data was
built and require external API access (Guardian, Wikidata, an LLM
provider) to re-execute.

## Stages and order

```
corpus      -> noticias_normalizadas.{csv,jsonl}
linking      requires the corpus
graph       -> nodes.csv, edges.csv (depends on the corpus for seeds)
linking     -> article_entities.csv (depends on corpus and graph)
embeddings  -> article and graph element vectors, BM25 index
evaluation  -> retrieval and linker reports
```

1. `corpus/` ingests Guardian articles and RSS feeds and produces
   the normalised corpus.
2. `graph/` discovers Wikidata seeds from the corpus, fetches the
   neighbourhood, and writes the canonical graph.
3. `linking/` runs the hybrid linker (string match, embedding
   match, optional LLM disambiguation) and writes the article
   to entity links.
4. `embeddings/` builds the article embeddings, the graph element
   embeddings, and the BM25 lexical index.
5. `evaluation/` runs the retriever pool, builds the judgment set,
   and writes the canonical retrieval and linker reports.

Each subdirectory has its own README with the scripts, their
inputs, their outputs, and any external dependency.
