# pipeline/graph

Builds the corpus-anchored Wikidata knowledge graph.

## Reads

The normalised corpus produced by `pipeline/corpus/` and the
Wikidata SPARQL endpoint.

## Writes

`data/grafo/nodes.csv` and `data/grafo/edges.csv` (3,108 nodes and
11,220 edges in the canonical run, after applying the node
exclusion policy). Pre-exclusion snapshots are kept under the same
directory.

## Order

1. `discover_corpus_seeds.py` runs NER over the corpus and resolves
   candidate entities against Wikidata (`wbsearchentities`).
2. `discover_thematic_seeds.py` adds industry-anchored seeds via
   thematic SPARQL queries. Wikidata throttles SPARQL by IP, so
   each thematic chunk needs a different egress address.
3. `build_wikidata_subgraph.py` (called from `build_corpus_graph.py`)
   fetches the seed neighbourhood along the property identifiers
   listed in `finconnect/configs/graph_relation_policy.json`.
4. `bootstrap_p31_cache.py` caches the `P31` (instance of) values
   needed by the densification pass.
5. `apply_p31_pass.py` performs the second-pass `P31` resolution.
6. `build_corpus_graph.py` orchestrates the steps above into a
   single chunked, resumable run, and writes the canonical
   `nodes.csv` and `edges.csv`.
7. `apply_node_exclusion_policy.py` prunes hub and noise nodes
   listed in `finconnect/configs/node_exclusion_policy.json` and
   writes the pre-exclusion snapshots.

## External dependencies

The Wikidata SPARQL endpoint. The chunked discovery and the
subgraph fetch both rate-limit themselves and expose
`--subgraph-chunk-size` and `--subgraph-max-chunks` knobs for
manual IP rotation.
