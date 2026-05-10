from __future__ import annotations

import unittest

import pandas as pd

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class GraphVisualizationTests(unittest.TestCase):
    def test_seed_neighborhood_filter_keeps_seed_and_neighbors(self) -> None:
        from finconnect.scripts.demo.build_graph_visualization import _build_seed_neighborhood

        nodes = pd.DataFrame(
            [
                {"node_id": "Q1", "label": "Seed", "node_type": "entity", "is_seed": True},
                {"node_id": "Q2", "label": "Neighbor", "node_type": "entity", "is_seed": False},
                {"node_id": "Q3", "label": "Far", "node_type": "entity", "is_seed": False},
            ]
        )
        edges = pd.DataFrame(
            [
                {"source_id": "Q1", "target_id": "Q2"},
                {"source_id": "Q2", "target_id": "Q3"},
            ]
        )

        filtered_nodes, filtered_edges = _build_seed_neighborhood(nodes, edges)
        self.assertEqual(set(filtered_nodes["node_id"]), {"Q1", "Q2"})
        self.assertEqual(len(filtered_edges), 1)


if __name__ == "__main__":
    unittest.main()

