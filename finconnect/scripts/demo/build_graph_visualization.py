#!/usr/bin/env python3
"""Build an interactive HTML visualization of the FinConnect subgraph.

What it does:
- loads `nodes.csv` and `edges.csv`
- renders an interactive HTML graph with PyVis
- can show the full graph or just the seed neighborhood

Examples:
    python3 finconnect/scripts/demo/build_graph_visualization.py

    python3 finconnect/scripts/demo/build_graph_visualization.py \
      --seed-neighborhood-only \
      --output data/grafo/visualizaciones/subgrafo_wikidata_seed_neighborhood.html
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from pyvis.network import Network


REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = REPO_ROOT / "finconnect" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from finconnect.pipeline_defaults import (
    GRAPH_EDGES_CSV,
    GRAPH_NODES_CSV,
    GRAPH_VISUALIZATION_HTML,
)


SEED_COLOR = "#0d3b66"
ENTITY_COLOR = "#2a9d8f"
LITERAL_COLOR = "#e9c46a"
EDGE_COLOR = "#adb5bd"
HIGHLIGHT_COLOR = "#ee6c4d"


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build an interactive HTML visualization for the FinConnect graph (canonical current pipeline)."
    )
    parser.add_argument(
        "--nodes",
        default=GRAPH_NODES_CSV,
        help="Path to nodes.csv for the canonical current pipeline.",
    )
    parser.add_argument(
        "--edges",
        default=GRAPH_EDGES_CSV,
        help="Path to edges.csv for the canonical current pipeline.",
    )
    parser.add_argument(
        "--output",
        default=GRAPH_VISUALIZATION_HTML,
        help="Output HTML path for the canonical current visualization.",
    )
    parser.add_argument(
        "--seed-neighborhood-only",
        action="store_true",
        help="If enabled, render only seed nodes and their direct neighbors.",
    )
    return parser


def _node_style(row: pd.Series) -> dict[str, object]:
    is_seed = bool(row["is_seed"])
    node_type = row["node_type"]

    if is_seed:
        return {"color": SEED_COLOR, "size": 28}
    if node_type == "literal":
        return {"color": LITERAL_COLOR, "size": 16}
    return {"color": ENTITY_COLOR, "size": 20}


def _build_seed_neighborhood(nodes: pd.DataFrame, edges: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only seed nodes and their direct neighbors."""

    seed_ids = set(nodes[nodes["is_seed"]]["node_id"])
    neighbor_ids = set()

    for row in edges.itertuples(index=False):
        if row.source_id in seed_ids:
            neighbor_ids.add(row.target_id)
        if row.target_id in seed_ids:
            neighbor_ids.add(row.source_id)

    allowed_ids = seed_ids | neighbor_ids
    filtered_nodes = nodes[nodes["node_id"].isin(allowed_ids)].copy()
    filtered_edges = edges[
        edges["source_id"].isin(allowed_ids) & edges["target_id"].isin(allowed_ids)
    ].copy()
    return filtered_nodes, filtered_edges


def build_network(nodes: pd.DataFrame, edges: pd.DataFrame) -> Network:
    """Create the interactive PyVis graph."""

    network = Network(
        height="900px",
        width="100%",
        bgcolor="#f7f4ea",
        font_color="#1f2933",
        directed=True,
    )

    network.set_options(
        """
        const options = {
          "nodes": {
            "borderWidth": 1,
            "borderWidthSelected": 3,
            "font": {"face": "Georgia", "size": 17, "strokeWidth": 0},
            "shape": "dot"
          },
          "edges": {
            "color": {"color": "#adb5bd", "highlight": "#ee6c4d"},
            "font": {"size": 11, "align": "top"},
            "arrows": {"to": {"enabled": true, "scaleFactor": 0.6}},
            "smooth": {"type": "dynamic"}
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true,
            "keyboard": true
          },
          "physics": {
            "enabled": true,
            "stabilization": {"iterations": 300},
            "barnesHut": {
              "gravitationalConstant": -9000,
              "centralGravity": 0.18,
              "springLength": 160,
              "springConstant": 0.035
            }
          }
        }
        """
    )

    for row in nodes.itertuples(index=False):
        style = _node_style(pd.Series(row._asdict()))
        is_seed = bool(row.is_seed)
        title = (
            f"<b>{row.label}</b><br>"
            f"node_id: {row.node_id}<br>"
            f"node_type: {row.node_type}<br>"
            f"is_seed: {is_seed}"
        )
        network.add_node(
            row.node_id,
            label=row.label,
            title=title,
            color=style["color"],
            size=style["size"],
            shape="star" if is_seed else "dot",
        )

    for row in edges.itertuples(index=False):
        network.add_edge(
            row.source_id,
            row.target_id,
            label=row.property_id,
            title=f"{row.source_label} --{row.property_label}--> {row.target_label}",
            color=HIGHLIGHT_COLOR if row.source_id == row.target_id else EDGE_COLOR,
        )

    return network


def main() -> int:
    parser = build_argument_parser()
    args = parser.parse_args()

    nodes = pd.read_csv(args.nodes)
    edges = pd.read_csv(args.edges)

    if args.seed_neighborhood_only:
        nodes, edges = _build_seed_neighborhood(nodes, edges)

    network = build_network(nodes, edges)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    network.write_html(str(output_path), notebook=False)

    print(f"Visualization written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
