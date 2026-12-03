# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: Unit tests of the CRMI geometric gain (info_gain.py) on synthetic occupancy grids (no ROS needed).
# *****
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

from frontier_extractor import GridInfo  # noqa: E402
from info_gain import (DEFAULT_GAIN_PARAMS, UNKNOWN_ROW, GeometricGain, SemanticGain,  # noqa: E402
                       beam_mi, belief_table, entropy_bits, evaluate_candidates, outcome_likelihood,
                       pool_grid, utility)

RES = 0.05
INFO = GridInfo(RES, 0.0, 0.0)
FREE, OCC, UNK = 0, 100, -1


def test_unknown_belief_has_max_entropy_and_known_is_lower():
    centers, table = belief_table(10, 20.0)
    assert math.isclose(entropy_bits(table[UNKNOWN_ROW]), math.log2(10), rel_tol=1e-9)
    assert entropy_bits(table[0]) < 0.5 * math.log2(10)
    assert entropy_bits(table[100]) < 0.5 * math.log2(10)
    assert np.allclose(table.sum(axis=1), 1.0)


def test_outcome_distribution_sums_to_one():
    p = dict(DEFAULT_GAIN_PARAMS)
    centers, table = belief_table()
    rows = np.array([[UNKNOWN_ROW] * 8 + [100] * 4])           # unknown cells then a wall
    pmf = table[rows]
    dist = (np.arange(rows.shape[1]) + 1) * 0.2
    I, p_out = beam_mi(pmf, np.ones(rows.shape, bool), dist, centers, p)
    assert math.isclose(p_out.sum(), 1.0, rel_tol=1e-9)
    lik, none = outcome_likelihood(dist[None, :], p)
    assert np.allclose(lik.sum(-1), 1.0) and math.isclose(none.sum(), 1.0)
    assert (I >= 0).all()


def test_known_free_cells_carry_little_information():
    p = dict(DEFAULT_GAIN_PARAMS)
    centers, table = belief_table()
    dist = (np.arange(10) + 1) * 0.2
    free = table[np.zeros((1, 10), np.int16)]
    unk = table[np.full((1, 10), UNKNOWN_ROW, np.int16)]
    I_free, _ = beam_mi(free, np.ones((1, 10), bool), dist, centers, p)
    I_unk, _ = beam_mi(unk, np.ones((1, 10), bool), dist, centers, p)
    assert I_unk.sum() > 3 * I_free.sum()


def _room(open_side):
    """8 x 8 m map: a known free 4 x 4 m room in the middle, walls on 3 sides, unknown elsewhere."""
    g = np.full((160, 160), UNK, np.int16)
    g[40:120, 40:120] = FREE
    g[40:42, 40:120] = OCC
    g[118:120, 40:120] = OCC
    g[40:120, 40:42] = OCC
    if not open_side:
        g[40:120, 118:120] = OCC                                   # closed room
    return g


def test_viewpoint_facing_unknown_beats_closed_room():
    geo = GeometricGain()
    geo.set_grid(_room(open_side=True), INFO)
    g_open = geo.evaluate((5.7, 4.0))                              # by the open (east) side
    geo.set_grid(_room(open_side=False), INFO)
    g_closed = geo.evaluate((5.7, 4.0))
    assert g_open > 2 * g_closed


def test_known_wall_blocks_unknown_behind_it():
    # 10 x 10 m, known free except the east strip; the 4 m scan from (5, 5) stays inside the map,
    # so the east strip is the only unknown space it can see.
    g = np.full((200, 200), FREE, np.int16)
    g[:, 120:] = UNK
    with_wall = g.copy()
    with_wall[:, 116:119] = OCC                                    # wall between robot and unknown
    all_known = np.full((200, 200), FREE, np.int16)
    all_known[:, 116:119] = OCC
    geo = GeometricGain()
    gains = []
    for grid in (g, with_wall, all_known):
        geo.set_grid(grid, INFO)
        gains.append(geo.evaluate((5.0, 5.0)))
    open_gain, walled_gain, base = gains
    # Known cells keep a little uncertainty (finite confidence), so compare above that baseline.
    assert walled_gain - base < 0.2 * (open_gain - base)


def test_pooling_keeps_thin_walls_and_unknown_majority():
    g = np.zeros((8, 8), np.int16)
    g[0, 0] = OCC                                                  # one occupied cell in block (0,0)
    g[4:8, 4:8] = UNK                                              # block (1,1) fully unknown
    pooled, f = pool_grid(g, 0.05, 0.2)
    assert f == 4 and pooled[0, 0] == 100 and pooled[1, 1] == -1 and pooled[0, 1] == 0


def test_utility_discounts_distance_and_unreachable():
    assert utility(10, 0, 0.0, True) > utility(10, 0, 4.0, True)
    assert math.isclose(utility(10, 0, 2.0, False), 0.5 * utility(10, 0, 2.0, True))
    # semantic weight 0: the semantic gain does not change the utility
    assert utility(10, 99, 1.0, True) == utility(10, 0, 1.0, True)
    assert SemanticGain().evaluate({"id": 0}) == 0.0


def test_evaluate_candidates_ranks_and_uses_path_or_straight_distance():
    g = _room(open_side=True)
    payload = {"stamp": 1.0, "robot": [4.0, 4.0], "frontiers": [
        {"id": 0, "viewpoint": [5.7, 4.0], "reachable": True, "path_dist_m": 1.7},
        {"id": 1, "viewpoint": [3.0, 3.0], "reachable": False, "path_dist_m": -1.0},
    ]}
    out = evaluate_candidates(g, INFO, payload)
    assert out["best_id"] == 0
    by_id = {c["id"]: c for c in out["candidates"]}
    assert by_id[0]["distance_m"] == 1.7
    assert math.isclose(by_id[1]["distance_m"], math.hypot(1.0, 1.0), rel_tol=1e-3)
    assert [c["rank"] for c in out["candidates"]] == [0, 1]


def test_timing_25_candidates_on_400x400_grid():
    rng = np.random.default_rng(0)
    g = np.full((400, 400), UNK, np.int16)
    g[100:300, 100:300] = FREE
    g[rng.random(g.shape) < 0.01] = OCC
    payload = {"robot": [10.0, 10.0], "frontiers": [
        {"id": i, "viewpoint": [5.0 + 0.4 * i, 5.0 + 0.3 * i], "reachable": True, "path_dist_m": 1.0}
        for i in range(25)]}
    t0 = time.perf_counter()
    out = evaluate_candidates(g, INFO, payload)
    dt = time.perf_counter() - t0
    print(f"25 candidates on 400x400: {dt * 1000:.0f} ms (reported {out['compute_ms']} ms)")
    assert dt < 3.0


# *****
# Date: 2026-11-24
# Editor: WangZX
# Remark: The visibility model must place the camera at its absolute map-frame height (z_m). On a floor at
#         z=-2.6 (hm3d_00337) a camera at z=1.5 sees nothing within 1.8 m; at z=-1.1 it sees the chair.
# *****
def test_visibility_uses_absolute_camera_height():
    from info_gain import objects_in_camera_view
    chair = {"object_id": "c", "label": "chair",
             "bbox": {"x_min": 1.0, "x_max": 1.5, "y_min": -0.25, "y_max": 0.25, "z_min": -2.6, "z_max": -1.7}}
    cam = {"hfov_deg": 90.0, "vfov_deg": 73.7, "pitch_deg": -30.0, "height_m": 1.5, "max_range_m": 1.8}
    assert objects_in_camera_view((0.0, 0.0), [chair], cam) == []             # old: camera 4 m above
    seen = objects_in_camera_view((0.0, 0.0), [chair], dict(cam, z_m=-1.1))
    assert [r["object_id"] for r in seen] == ["c"]
    assert objects_in_camera_view((0.0, 0.0), [chair], dict(cam, z_m=None)) == []   # None = old behaviour


# *****
# Date: 2026-12-03
# Editor: WangZX
# Remark: ObjectNav heading mode: per-heading geometric gain, per-heading visibility, best_yaw of a candidate,
#         and scan360 output unchanged.
# *****
def test_heading_gain_points_at_the_open_side_and_total_is_unchanged():
    from info_gain import heading_angles
    geo = GeometricGain()
    geo.set_grid(_room(open_side=True), INFO)
    total = geo.evaluate((5.7, 4.0))
    headings = heading_angles(12)
    total2, gains = geo.evaluate((5.7, 4.0), headings, 90.0)
    assert math.isclose(total, total2, rel_tol=1e-9)
    assert max(range(12), key=lambda k: gains[k]) in (11, 0, 1)                # east = +x = yaw 0
    assert gains[0] > 3 * gains[6]                                             # west faces the known room
    assert sum(gains) <= 3.0 * total + 1e-9                                    # 90 deg windows, 30 deg apart


def test_visibility_per_heading():
    from info_gain import heading_angles, objects_in_camera_view
    chair = {"object_id": "c", "label": "chair",
             "bbox": {"x_min": 1.0, "x_max": 1.5, "y_min": -0.25, "y_max": 0.25, "z_min": 0.0, "z_max": 0.9}}
    cam = {"hfov_deg": 90.0, "vfov_deg": 73.7, "pitch_deg": 0.0, "z_m": 1.2, "max_range_m": 4.0}
    rows = objects_in_camera_view((0.0, 0.0), [chair], cam, headings=heading_angles(12))
    assert rows and 0 in rows[0]["headings"] and 6 not in rows[0]["headings"]
    assert "headings" not in objects_in_camera_view((0.0, 0.0), [chair], cam)[0]


def test_fov_candidates_carry_best_yaw_scan360_unchanged():
    g = _room(open_side=True)
    payload = {"stamp": 1.0, "robot": [4.0, 4.0], "frontiers": [
        {"id": 0, "viewpoint": [5.7, 4.0], "reachable": True, "path_dist_m": 1.7}]}
    base = evaluate_candidates(g, INFO, payload)
    assert "best_yaw" not in base["candidates"][0] and base["heading_mode"] == "scan360"
    fov = evaluate_candidates(g, INFO, payload, dict(DEFAULT_GAIN_PARAMS, heading_mode="fov"))
    c = fov["candidates"][0]
    assert fov["heading_mode"] == "fov" and len(c["heading_utilities"]) == 12
    yaw = c["best_yaw"]
    assert min(abs(yaw), abs(yaw - 2 * math.pi)) <= math.radians(30) + 1e-3
    assert c["geo_gain_bits"] < c["geo_gain_360_bits"] and c["utility"] == max(c["heading_utilities"])


def test_heading_action_turns_the_short_way():
    from path_follower import heading_action
    assert heading_action(0.0, math.radians(90), 10) == "turn_left"
    assert heading_action(0.0, math.radians(-90), 10) == "turn_right"
    assert heading_action(math.radians(170), math.radians(-170), 10) == "turn_left"   # across +-pi
    assert heading_action(0.0, math.radians(4), 10) is None


# 2026-12-03 WangZX: turn cost -- among near-equal headings the arrival direction wins; a clearly better one still wins
def test_heading_turn_cost_prefers_the_arrival_direction():
    closed = _room(open_side=False)                       # near-flat heading utilities inside a closed room
    for robot, want in (([3.0, 4.0], 0), ([5.0, 4.0], 180)):
        payload = {"robot": robot, "frontiers": [{"id": 0, "viewpoint": [4.0, 4.0], "reachable": True,
                                                  "path_dist_m": 1.0}]}
        c = evaluate_candidates(closed, INFO, payload,
                                dict(DEFAULT_GAIN_PARAMS, heading_mode="fov", heading_turn_cost=0.3))["candidates"][0]
        assert round(math.degrees(c["best_yaw"])) % 360 == want and c["heading_turn_deg"] == 0
    payload = {"robot": [7.0, 4.0], "frontiers": [{"id": 0, "viewpoint": [5.7, 4.0], "reachable": True,
                                                   "path_dist_m": 1.3}]}
    c = evaluate_candidates(_room(open_side=True), INFO, payload,
                            dict(DEFAULT_GAIN_PARAMS, heading_mode="fov", heading_turn_cost=0.3))["candidates"][0]
    # still toward the open (east) side, possibly turned part-way toward the arrival direction, never back west
    assert min(abs(c["best_yaw"]), abs(c["best_yaw"] - 2 * math.pi)) <= math.radians(60) + 1e-3
