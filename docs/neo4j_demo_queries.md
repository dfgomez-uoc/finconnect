# Neo4j demo queries

A handful of Cypher queries that exercise the FinConnect graph in the
Neo4j Browser. They cover seed lookup, k-hop expansion, mention
inspection, native vector search, and a hybrid vector + graph pattern.

All queries assume the schema and counts produced by:

```bash
make neo4j-up
python finconnect/scripts/reproduce/init_neo4j_schema.py
python finconnect/scripts/reproduce/load_neo4j.py --what all
```

Open the Browser at <http://localhost:7474> and connect with
`bolt://localhost:7687`, user `neo4j`, password from `.env`.


## 1. Seed lookup (uses `entity_label_norm` index)

Resolve a portfolio item by either Wikidata QID or normalised label.
Mirrors `Neo4jGraphArtifacts.resolve_seed_nodes` against the
`entity_label_norm` index created at bootstrap.

```cypher
MATCH (n:Entity)
WHERE n.node_id IN ['Q128896', 'Q1058033']
   OR n.label_normalized IN ['amd', 'taiwan semiconductor manufacturing']
RETURN n.node_id, n.label, n.is_seed, n.source_system;
```


## 2. Two-hop policy-aware expansion (uses APOC)

Expand AMD's neighbourhood by two hops, restricted to the relations
enabled in `finconnect/configs/graph_relation_policy.json`. This is the
Neo4j-pushdown equivalent of the Python BFS in
`expand_seed_nodes`. APOC ships with the official Neo4j Docker image
via `NEO4J_PLUGINS=["apoc"]` and is loaded automatically at startup.

```cypher
MATCH (s:Entity {node_id: 'Q128896'})
CALL apoc.path.expandConfig(s, {
    relationshipFilter: 'RELATES_TO',
    maxLevel: 2,
    uniqueness: 'NODE_GLOBAL'
}) YIELD path
WITH nodes(path) AS ns, relationships(path) AS rs, length(path) AS depth
RETURN [n IN ns | n.label] AS path,
       [r IN rs | r.property_label] AS via,
       depth
ORDER BY depth
LIMIT 25;
```

To restrict by property id (the same effect as
`relation_policy.enabled_relation_ids()`), filter the relationships:

```cypher
MATCH (s:Entity {node_id: 'Q128896'})-[r:RELATES_TO*1..2]-(n:Entity)
WHERE all(rel IN r WHERE rel.property_id IN
          ['P169', 'P452', 'P355', 'P749', 'P1830', 'P127',
           'fab_location', 'foundry_supplier_of',
           'technology_supplier_of', 'located_in'])
RETURN s.label AS seed, n.label AS reached,
       [rel IN r | rel.property_label] AS path
LIMIT 25;
```


## 3. Articles that mention an expanded entity

The article ranking step in Python receives an *expanded set* of
entities and joins them with `:MENTIONS`. Inspect that join directly:

```cypher
MATCH (a:Article)-[m:MENTIONS]->(e:Entity {node_id: 'Q128896'})
RETURN a.article_id, a.title, a.published_at,
       m.confidence, m.mention
ORDER BY m.confidence DESC, a.published_at DESC
LIMIT 15;
```


## 4. Native vector top-k for `vector_baseline`

Exercise the 384-dim cosine vector index built at bootstrap. The Python
service pulls the matrix once and computes top-k in numpy for parity
with the CSV backend; this query is the Neo4j-native alternative used
in the defence demo.

```cypher
// Replace the placeholder with a real 384-dim query embedding.
// In the Browser, use a fixed seed query for live demoing.
WITH [0.0] * 384 AS q
CALL db.index.vector.queryNodes('article_embedding', 5, q)
YIELD node, score
RETURN node.article_id AS article_id,
       node.title AS title,
       score
ORDER BY score DESC;
```

The same pattern works on the entity index for graphrag_qa-style
relation/entity matching:

```cypher
WITH [0.0] * 384 AS q
CALL db.index.vector.queryNodes('relation_embedding', 5, q)
YIELD node, score
RETURN node.relation_id, node.property_label, score;
```


## 5. Hybrid: vector top-k filtered by graph membership

The kind of query that motivates the migration: "give me the articles
closest to this query vector, but only those that mention an entity
within two hops of my portfolio". Single-statement push-down.

```cypher
WITH [0.0] * 384 AS q
CALL db.index.vector.queryNodes('article_embedding', 50, q)
YIELD node AS a, score
MATCH (a)-[:MENTIONS]->(e:Entity)
MATCH (e)-[:RELATES_TO*0..2]-(:Entity {node_id: 'Q128896'})
RETURN DISTINCT a.article_id, a.title, score
ORDER BY score DESC
LIMIT 10;
```


## Operational notes

- All queries use only `apoc.path.expandConfig` and
  `db.index.vector.queryNodes`, which are available in the Neo4j
  Community Edition image with the bundled APOC core plugin.
- The vector indexes (`article_embedding`, `entity_embedding`,
  `relation_embedding`, `chunk_embedding`) are 384-dim with cosine
  similarity (see `init_neo4j_schema.py`).
- The dataset has 3,108 entity nodes and 3,815 article nodes. The
  canonical `edges.csv` records 11,220 directed edges; Neo4j
  collapses parallel edges between the same pair of entities and
  stores fewer `:RELATES_TO` rows. The queries above return well
  under 100 ms locally.
