# Graph schema

The canonical corpus-anchored Wikidata knowledge graph. 3,108 nodes,
11,220 directed edges, twelve thematic clusters.

## Seed sources

The seed set is derived from three union sources (no manual QID overlay):

1. **Corpus NER + capitalization heuristic.** The original v0 entities
   surfaced by `discover_corpus_entities` over the normalized corpus
   (filtered to remove single-token English-stopword collisions).
2. **Thematic SPARQL discovery.** Per-theme industry queries via
   `wbsearchentities` + corpus-validation (`discover_thematic_seeds.py`).
   No QIDs are hardcoded; each candidate must appear in the corpus.
3. **v6 backward-compat seeds.** Five named QIDs required by the
   pre-existing v6 benchmark fixture: ASML, Huawei, SK Hynix, SMIC,
   Samsung Electronics.

Total resolved seeds passed to Wikidata expansion: 131.

## Wikidata properties traversed

| Property | Meaning |
|---|---|
| `P31` | instance of (kept as type metadata; disabled at retrieval) |
| `P159` | headquarters location |
| `P249` | ticker symbol |
| `P414` | stock exchange |
| `P452` | industry |
| `P1128` | employees |
| `P127` | owned by |
| `P355` | subsidiary |
| `P169` | chief executive officer |
| `P749` | parent organization |
| `P1830` | owner of |

## `nodes.csv`

One row per normalized node.

Columns:
- `node_id`
- `label`
- `node_type` (`entity` | `literal`)
- `is_seed`
- `source_system`

## `edges.csv`

One row per directed edge.

Columns:
- `source_id`
- `source_label`
- `property_id`
- `property_label`
- `target_id`
- `target_label`
- `target_type`
- `source_system`

## Modeling decisions

- `literal` nodes are kept (employee counts, ticker symbols) for
  traceability; the relation policy disables them at retrieval time so
  they do not leak into rankings.
- `P31` (instance of) is retained as type metadata but its retrieval
  weight is 0 in the canonical policy. Companies are reachable through
  the operational properties (P127, P355, P749, P452, P1830) instead.
