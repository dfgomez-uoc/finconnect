# pipeline/corpus

Produces the canonical news corpus.

## Reads

The Guardian Content API and a registry of Tier-A RSS feeds.
Configuration: `finconnect/configs/guardian_queries.json` and
`finconnect/configs/rss_sources.json`.

## Writes

`data/noticias/procesadas/noticias_normalizadas.{csv,jsonl}`
(3,815 articles in the canonical run: 3,595 from The Guardian and
220 from RSS).

## Order

1. `fetch_guardian_search.py` pulls Guardian articles into a raw
   layer, paginated.
2. `fetch_rss_sources.py` does the same for the RSS feeds.
3. `normalize_guardian_corpus.py` and `normalize_rss_corpus.py`
   produce per-source tables under a common schema.
4. `build_normalized_corpus.py` merges the per-source tables into
   the canonical corpus and deduplicates by canonical URL.
5. `filter_normalized_corpus.py` applies the language filter
   declared in `finconnect/configs/corpus_filter.json`.

## External dependencies

`GUARDIAN_API_KEY` for The Guardian Content API. RSS is
unauthenticated.
