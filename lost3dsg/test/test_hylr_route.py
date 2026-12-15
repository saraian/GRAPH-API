#!/usr/bin/env python3
# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: Lifecycle P2 unit tests -- coarse cost grid, geodesic fields, RPT* subset DP against brute force,
#         route ranking, anchor viewpoints and the switching hysteresis.
# *****
import itertools
import math
import os
import sys
from collections import namedtuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "perception_module"))

import hylr_route as route  # noqa: E402

GridInfo = namedtuple("GridInfo", "resolution origin_x origin_y")


def grid_from(rows, free=0, occ=100, unknown=-1):
    """Build a coarse occupancy grid from a character map: '.' free, '#' occupied, '?' unknown."""
    value = {".": free, "#": occ, "?": unknown}
    return np.array([[value[ch] for ch in row] for row in rows], dtype=np.int16)


def coarse(rows, res_m=1.0):
    data = grid_from(rows)
    return route.CoarseGrid(data, GridInfo(res_m, 0.0, 0.0),
                            {"coarse_res_m": res_m, "free_thresh": 25, "occ_thresh": 65})


def test_coarse_grid_classification():
    cg = coarse(["...",
                 "#??",
                 "?.?"])
    assert cg.shape == (3, 3)
    assert bool(cg.free[0, 0]) and not bool(cg.unknown[0, 0]) and not bool(cg.occupied[0, 0])
    assert bool(cg.occupied[1, 0])
    assert bool(cg.unknown[1, 1]) and not bool(cg.free[1, 1])
    assert bool(cg.unknown[2, 0]) and bool(cg.free[2, 1]) and bool(cg.unknown[2, 2])


def test_coarse_grid_pooling_blocks_any_obstacle():
    # 0.2 m cells pooled to 1.0 m: a block holding one obstacle and nine free cells is blocked
    data = np.zeros((10, 10), dtype=np.int16)
    data[0, 0] = 100
    cg = route.CoarseGrid(data, GridInfo(0.2, 0.0, 0.0), {"coarse_res_m": 1.0})
    assert cg.factor == 5
    assert bool(cg.occupied[0, 0])
    assert bool(cg.free[0, 1]) and bool(cg.free[1, 1])


def test_coarse_grid_world_coordinates():
    cg = coarse([".", ".", "."], res_m=0.5)
    assert cg.cell(0.1, 0.1) == (0, 0)
    assert cg.cell(0.0, 1.1) == (2, 0)
    assert cg.xy(0, 0) == (0.25, 0.25)
    assert cg.cell(-1.0, 0.0) is None


def test_distance_field_straight_line():
    cg = coarse(["....."], res_m=1.0)
    dist = route.distance_field(cg, (0.5, 0.5))
    assert route._at(cg, dist, (2.5, 0.5)) == 2.0
    assert route._at(cg, dist, (4.5, 0.5)) == 4.0


def test_distance_field_detours_around_wall():
    cg = coarse(["..#..",
                 "..#..",
                 "..#..",
                 "....."], res_m=1.0)
    dist = route.distance_field(cg, (0.5, 0.5))
    value = route._at(cg, dist, (3.5, 0.5))
    assert value is not None
    # straight line is 3 m; the wall forces the path through the last row
    assert value > 3.5


def test_distance_field_charges_unknown_cells():
    known = coarse(["..."], res_m=1.0)
    d_known = route.distance_field(known, (0.5, 0.5))
    unsure = coarse([".??"], res_m=1.0)
    d_unsure = route.distance_field(unsure, (0.5, 0.5))
    assert route._at(known, d_known, (2.5, 0.5)) == 2.0
    # two unknown cells entered at kappa 1.75
    assert abs(route._at(unsure, d_unsure, (2.5, 0.5)) - 2.0 * 1.75) < 1e-4


def test_distance_field_blocked_unknown_keeps_known_only():
    cg = coarse([".??"], res_m=1.0)
    assert route._at(cg, route.distance_field(cg, (0.5, 0.5), blocked_unknown=True),
                     (2.5, 0.5)) is None


def _brute_xi(prob, cost, d0, n):
    best = math.inf
    for order in itertools.permutations(range(n)):
        value = d0[order[0]]
        q = 1.0 - prob[order[0]]
        for k in range(1, n):
            value += q * cost[order[k - 1]][order[k]]
            q *= 1.0 - prob[order[k]]
        best = min(best, value)
    return best


def test_expected_cost_matches_brute_force():
    prob = [0.5, 0.2, 0.8, 0.1]
    d0 = [2.0, 1.0, 4.0, 3.0]
    cost = [[0.0, 1.5, 2.5, 3.0],
            [1.5, 0.0, 2.0, 2.0],
            [2.5, 2.0, 0.0, 1.0],
            [3.0, 2.0, 1.0, 0.0]]
    n = len(prob)
    full_best = _brute_xi(prob, cost, d0, n)
    per_first = {}
    for first in range(n):
        xi, order = route._expected_cost(prob, cost, d0, first)
        per_first[first] = xi
        assert order[0] == first
        assert sorted(order) == list(range(n))
        # the returned order must reproduce its own cost
        value = d0[first]
        q = 1.0 - prob[first]
        for k in range(1, n):
            value += q * cost[order[k - 1]][order[k]]
            q *= 1.0 - prob[order[k]]
        assert abs(value - xi) < 1e-9
    assert abs(min(per_first.values()) - full_best) < 1e-9


def test_expected_cost_prefers_high_probability_first():
    prob = [0.9, 0.05, 0.05]
    cost = [[0.0, 5.0, 5.0], [5.0, 0.0, 1.0], [5.0, 1.0, 0.0]]
    d0 = [1.0, 1.0, 1.0]
    xi, order = route._expected_cost(prob, cost, d0, 0)
    # 1.0 for the first leg + 0.1 * 5.0 for the second + 0.1 * 0.95 * 1.0 for the third
    assert order[0] == 0 and abs(xi - 1.595) < 1e-9


def test_plan_route_ranks_by_expected_cost():
    cg = coarse(["........",
                 "........",
                 "........"], res_m=1.0)
    candidates = [
        {"id": "near_weak", "viewpoint": (1.5, 0.5), "reachable": True, "sem_gain": 0.1},
        {"id": "far_strong", "viewpoint": (6.5, 0.5), "reachable": True, "sem_gain": 0.95},
        {"id": "far_weak", "viewpoint": (5.5, 1.5), "reachable": True, "sem_gain": 0.05},
    ]
    plan = route.plan_route(candidates, cg, (0.5, 0.5), {"max_vertices": 8})
    assert plan["first"] == "near_weak" or plan["first"] == "far_strong"
    assert plan["vertices"] == 3
    assert plan["per_first"]["near_weak"] <= plan["per_first"]["far_weak"]
    assert plan["order"][0] == plan["first"]
    assert set(plan["order"]) == {"near_weak", "far_strong", "far_weak"}


def test_plan_route_skips_unreachable_and_caps_vertices():
    cg = coarse(["......",
                 "......"], res_m=1.0)
    candidates = [{"id": "blocked", "viewpoint": (1.5, 0.5), "reachable": False, "sem_gain": 1.0}]
    candidates += [{"id": f"c{i}", "viewpoint": (float(i) + 0.5, 0.5), "reachable": True,
                    "sem_gain": 0.3} for i in range(1, 6)]
    plan = route.plan_route(candidates, cg, (0.0, 0.0), {"max_vertices": 3})
    assert plan["vertices"] == 3
    assert "blocked" not in plan["per_first"]


def test_fused_probability_combines_semantics_and_geometry():
    cands = [{"id": "sem", "sem_gain": 0.8, "geo_gain_bits": 0.0},
             {"id": "geo", "sem_gain": 0.0, "geo_gain_bits": 10.0},
             {"id": "both", "sem_gain": 0.8, "geo_gain_bits": 10.0},
             {"id": "none", "sem_gain": 0.0, "geo_gain_bits": 0.0}]
    p = route.fused_probability(cands, geo_weight=0.5)
    assert abs(p["sem"] - 0.8) < 1e-9
    assert abs(p["geo"] - 0.5) < 1e-9
    assert abs(p["both"] - (1 - 0.2 * 0.5)) < 1e-9
    assert p["none"] == 0.0
    assert p["both"] > max(p["sem"], p["geo"])
    assert route.fused_probability(cands, geo_weight=0.0)["geo"] == 0.0


def test_plan_route_keeps_best_utility_vertices_not_nearest():
    cg = coarse(["............"], res_m=1.0)
    cands = [{"id": f"near{i}", "viewpoint": (float(i) + 0.5, 0.5), "reachable": True,
              "sem_gain": 0.1, "utility": 0.1} for i in range(1, 4)]
    cands.append({"id": "far_rich", "viewpoint": (11.5, 0.5), "reachable": True, "sem_gain": 0.1,
                  "utility": 5.0})
    plan = route.plan_route(cands, cg, (0.5, 0.5), {"max_vertices": 2})
    assert "far_rich" in plan["per_first"]


def test_plan_route_empty_pool():
    cg = coarse(["..."], res_m=1.0)
    plan = route.plan_route([], cg, (0.5, 0.5))
    assert plan["vertices"] == 0 and plan["first"] is None


def test_unknown_fraction_of_first_leg():
    cg = coarse([".?."], res_m=1.0)
    candidates = [{"id": "a", "viewpoint": (2.5, 0.5), "reachable": True, "sem_gain": 0.5}]
    plan = route.plan_route(candidates, cg, (0.5, 0.5), {"max_vertices": 4})
    assert plan["unknown_frac"]["a"] > 0.0


def test_trace_path_follows_the_grid_and_ends_at_the_target():
    cg = coarse([".....",
                 "..#..",
                 "....."], res_m=1.0)
    dist, parent = route.distance_field(cg, (0.5, 0.5), parents=True)
    target = (4.5, 0.5)
    path = route.trace_path(cg, parent, dist, target)
    assert len(path) > 2
    assert math.dist(path[0], (0.5, 0.5)) < 1e-6
    assert math.dist(path[-1], target) < 1e-6
    for x, y in path:
        rc = cg.cell(x, y)
        assert rc is not None and not bool(cg.occupied[rc])
    for a, b in zip(path, path[1:]):
        assert math.dist(a, b) <= math.sqrt(2.0) * cg.res_m + 1e-6


def test_trace_path_returns_nothing_when_unreachable():
    cg = coarse([".#."], res_m=1.0)
    dist, parent = route.distance_field(cg, (0.5, 0.5), parents=True)
    assert route.trace_path(cg, parent, dist, (2.5, 0.5)) == []


def test_plan_route_carries_the_full_polyline():
    cg = coarse(["..........",
                 ".........."], res_m=1.0)
    candidates = [
        {"id": "a", "viewpoint": (1.5, 0.5), "reachable": True, "sem_gain": 0.4},
        {"id": "b", "viewpoint": (5.5, 0.5), "reachable": True, "sem_gain": 0.3},
        {"id": "c", "viewpoint": (8.5, 1.5), "reachable": True, "sem_gain": 0.2},
    ]
    plan = route.plan_route(candidates, cg, (0.5, 1.5), {"max_vertices": 8})
    assert len(plan["waypoints"]) == plan["vertices"] == 3
    assert len(plan["path"]) > plan["vertices"]
    assert math.dist(plan["path"][0], (0.5, 1.5)) < 1e-6
    last = plan["waypoints"][-1]
    assert math.dist(plan["path"][-1], last) < 1e-6
    # the polyline visits every waypoint in order
    for point in plan["waypoints"]:
        assert any(math.dist(point, q) < 1e-6 for q in plan["path"])


def test_anchor_viewpoints_sit_on_passable_cells_at_stand_off():
    cg = coarse(["..........",
                 "..........",
                 "..........",
                 ".........."], res_m=1.0)
    points = route.anchor_viewpoints(cg, (5.0, 2.0), {"anchor_view_m": 1.2}, headings=8)
    assert points
    for x, y in points:
        rc = cg.cell(x, y)
        assert rc is not None and not bool(cg.occupied[rc])
        assert abs(math.hypot(x - 5.0, y - 2.0) - 1.2) < 0.75


def test_anchor_viewpoints_avoid_blocked_ring():
    cg = coarse([".....",
                 "..#..",
                 "....."], res_m=0.5)
    points = route.anchor_viewpoints(cg, (1.25, 0.75), {"anchor_view_m": 0.5}, headings=8)
    for x, y in points:
        rc = cg.cell(x, y)
        assert rc is None or not bool(cg.occupied[rc])


def test_should_switch_hysteresis():
    assert route.should_switch(10.0, 8.9, 0.9) is True
    assert route.should_switch(10.0, 9.5, 0.9) is False
    assert route.should_switch(None, 9.5, 0.9) is True
    assert route.should_switch(10.0, math.inf, 0.9) is False


def test_route_defaults_match_config_defaults():
    """The switch block in config/graphapi.yaml and config.py must carry every route parameter."""
    import config
    cfg = config._DEFAULTS["task"]["objectnav"]["route"]
    for key, value in route.ROUTE_DEFAULTS.items():
        assert key in cfg, f"{key} missing from config.py defaults"
        assert cfg[key] == value, f"{key}: config {cfg[key]!r} != code {value!r}"


def test_route_params_clamps_and_ignores_unknown_keys():
    p = route.route_params({"mode": "GREEDY", "max_vertices": 0, "unknown_cost": 0.5, "nonsense": 1})
    assert p["mode"] == "greedy"
    assert p["max_vertices"] == 1
    assert p["unknown_cost"] == 1.0
    assert "nonsense" not in p


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Element model of the remaining probability q (no double counting of overlapping views).
# *****
def test_element_cover_identical_views_count_once():
    cover = route.ElementCover({"e": 1.0}, [(("v",), {"e": 0.6}), (("v",), {"e": 0.6})])
    assert math.isclose(cover.q([0]), 0.4)
    assert math.isclose(cover.q([0, 1]), 0.4)          # the second look adds nothing (1 - 0.6 - 0.6 = -0.2 was wrong)


def test_element_cover_distinct_views_multiply():
    cover = route.ElementCover({"e": 1.0}, [(("a",), {"e": 0.6}), (("b",), {"e": 0.6})])
    assert math.isclose(cover.q([0, 1]), 0.16)


def test_element_cover_disjoint_elements_match_product():
    cover = route.ElementCover({"a": 0.5, "b": 0.5}, [(("x",), {"a": 1.0}), (("y",), {"b": 1.0})])
    assert math.isclose(cover.p(0), 0.5) and math.isclose(cover.p(1), 0.5)
    assert math.isclose(cover.q([0, 1]), 0.0)
    assert math.isclose(cover.q([]), 1.0)


def test_element_cover_monotone_and_bounded():
    rng = np.random.default_rng(3)
    mass = {f"e{k}": float(m) for k, m in enumerate(rng.random(5) / 3.0)}
    views = [((int(rng.integers(0, 3)),), {e: float(rng.random()) for e in mass if rng.random() < 0.6})
             for _ in range(6)]
    cover = route.ElementCover(mass, views)
    for r in range(6):
        for subset in itertools.combinations(range(6), r):
            q = cover.q(subset)
            assert 0.0 <= q <= 1.0
            for extra in range(6):
                assert cover.q(set(subset) | {extra}) <= q + 1e-12


def test_expected_cost_with_elements_matches_brute_force():
    mass = {"e0": 0.3, "e1": 0.3, "e2": 0.2}
    views = [(("same",), {"e0": 0.7}), (("same",), {"e0": 0.7, "e1": 0.4}),
             ((2,), {"e1": 0.7}), ((3,), {"e2": 0.9}), ((4,), {"e0": 0.5, "e2": 0.3})]
    cover = route.ElementCover(mass, views)
    prob = [cover.p(i) for i in range(5)]
    rng = np.random.default_rng(5)
    pts = rng.uniform(0.0, 5.0, size=(5, 2))
    cost = [[float(np.linalg.norm(a - b)) for b in pts] for a in pts]
    d0 = [float(np.linalg.norm(a)) for a in pts]
    brute = math.inf
    for order in itertools.permutations(range(5)):
        value = d0[order[0]]
        for k in range(1, 5):
            value += cover.q(order[:k]) * cost[order[k - 1]][order[k]]
        brute = min(brute, value)
    best = min(route._expected_cost(prob, cost, d0, f, q_fn=cover.q)[0] for f in range(5))
    assert abs(best - brute) < 1e-9


def test_belief_elements_masses_and_covers():
    class Where:
        region_mode = False
        post_instance = {7: 0.4}
        post_room = {"r1": 0.2}
        unexplored = 0.3

        def instance_of(self, row, carrier):
            return {"key": 7} if carrier == "table" else None

    cands = [{"id": "f1", "viewpoint": [1.0, 1.0], "geo_gain_bits": 3.0, "room_id": "r1",
              "visible_objects": [{"carrier": "table", "distance_m": 1.0}]},
             {"id": "f2", "viewpoint": [4.0, 1.0], "geo_gain_bits": 1.0},
             {"id": "A1", "viewpoint": [1.0, 1.1], "source": "anchor",
              "visible_objects": [{"carrier": "table", "distance_m": 1.0}]}]
    mass, cover_of = route.belief_elements(cands, Where(), {})
    assert math.isclose(mass["f:f1"], 0.225) and math.isclose(mass["f:f2"], 0.075)
    assert "f:A1" not in mass and mass["i:7"] == 0.4 and mass["r:r1"] == 0.2
    key1, c1 = cover_of(cands[0])
    key3, c3 = cover_of(cands[2])
    assert set(c1) == {"i:7", "r:r1", "f:f1"} and set(c3) == {"i:7"}
    cover = route.ElementCover(mass, [cover_of(c) for c in cands])
    assert 0.0 < cover.q([0, 1, 2]) < cover.q([0]) < 1.0
