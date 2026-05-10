"""Storage backends for FinConnect.

Currently exposes the Neo4j client used by bootstrap and loader scripts.
The CSV/NPY backends remain the canonical, diffable source of truth and
are accessed through `pipeline_defaults` paths directly.
"""
