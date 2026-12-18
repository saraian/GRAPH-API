#!/usr/bin/env python3
# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: Pose-graph fallback viewpoints (rtabmap_topology). The start gap used to be the nearest pose's (x, y)
#         tuple instead of its distance, so both functions raised TypeError (hm3d_00847 ep 3040: info gain failed
#         on every tick and the robot stood still).
# *****
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

import rtabmap_topology as topo  # noqa: E402

GRAPH = {"poses": {1: (0.0, 0.0), 2: (2.0, 0.0), 3: (4.0, 0.0)}, "links": [(1, 2), (2, 3)]}


def test_viewpoint_candidates_snaps_to_the_nearest_pose():
    rows = topo.viewpoint_candidates(GRAPH, (0.1, 0.0))
    assert [r["node_id"] for r in rows] == [2, 3]
    assert rows[0]["source"] == "pose_graph_view" and rows[0]["reachable"]
    assert topo.viewpoint_candidates(GRAPH, (0.0, 5.0)) == []          # farther than start_snap_m


def test_next_viewpoint_snaps_to_the_nearest_pose():
    best = topo.next_viewpoint(GRAPH, (0.1, 0.0))
    assert best is not None and best["node_id"] in (2, 3)
    assert topo.next_viewpoint(GRAPH, (0.0, 5.0)) is None
