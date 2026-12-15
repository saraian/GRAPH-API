# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: Unit tests of the HyLR hypothesis lifecycle P0/P1 (hylr_belief.py, hylr_memory.py), synthetic data,
#         no ROS. The cup/table example of the design doc is a regression test: covering the table must LOWER the
#         kitchen belief without zeroing it and must RAISE the share of the counter inside the kitchen.
# *****
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

from hylr_belief import (LIFECYCLE_DEFAULTS, RejectSet, WhatBelief, WhereBelief,  # noqa: E402
                         detection_probability, lifecycle_params, object_extents, size_check,
                         vlm_confirm_mode)
from hylr_memory import (EpisodeRecord, memory_dir, memory_source, online_cache_path,  # noqa: E402
                         write_enabled)


def obj(object_id, label, xyz, room_id=None):
    x, y, z = xyz
    return {"object_id": object_id, "label": label, "room_id": room_id,
            "bbox": {"x_min": x - 0.3, "x_max": x + 0.3, "y_min": y - 0.2, "y_max": y + 0.2,
                     "z_min": z - 0.4, "z_max": z + 0.4}}


def row(o, distance=1.0):
    return {"_node": o, "object_id": o["object_id"], "label": o["label"], "distance_m": distance}


def carrier_of(label):
    return {"table": "table", "counter": "counter", "bed": "bed"}.get(label)


def room_of(o):
    return o.get("room_id")


CUP_HYPS = [
    {"region_type": "kitchen", "b0": 0.6, "other": 0.2,
     "anchors": [{"id": "k.on.table", "rel": "on", "carrier": "table", "p": 0.5},
                 {"id": "k.on.counter", "rel": "on", "carrier": "counter", "p": 0.3}]},
    {"region_type": "other_region", "b0": 0.4, "anchors": [], "other": 1.0},
]


def cup_world():
    w = WhereBelief(CUP_HYPS)
    w.set_rooms({"r0": "kitchen"})
    w.sync_objects([obj("t0", "table", (1.0, 1.0, 0.0), "r0"),
                    obj("c0", "counter", (3.0, 1.0, 0.0), "r0")], carrier_of, room_of)
    return w


# ------------------------------------------------------------------------------------------------ Where
def test_lifecycle_defaults_match_config_defaults():
    import config
    cfg = config._DEFAULTS["task"]["objectnav"]["lifecycle"]
    for key, value in LIFECYCLE_DEFAULTS.items():
        assert key in cfg, key
        if isinstance(value, dict):
            assert set(cfg[key]) == set(value), key
        else:
            assert cfg[key] == value, key


def test_detection_probability_ramp():
    p = lifecycle_params()
    assert detection_probability(0.5, p) == 1.0
    assert detection_probability(1.8, p) == 1.0
    assert math.isclose(detection_probability(2.65, p), 0.5, abs_tol=1e-9)
    assert detection_probability(3.5, p) == 0.0
    assert detection_probability(9.0, p) == 0.0


def test_posterior_is_a_probability_distribution():
    """Instances + room residuals + unexplored (undiscovered rooms and other_region) = 1. post_h is the
    room-type marginal of the same mass, so it is not added on top."""
    w = cup_world()
    w.compute()
    total = sum(w.post_instance.values()) + sum(w.post_room.values()) + w.unexplored
    assert math.isclose(total, 1.0, abs_tol=1e-9), total
    assert math.isclose(sum(w.post_h.values()), 1.0, abs_tol=1e-9)
    assert w.z <= 1.0 + 1e-9


def test_covering_the_table_lowers_kitchen_but_does_not_zero_it():
    w = cup_world()
    table = obj("t0", "table", (1.0, 1.0, 0.0), "r0")
    counter = obj("c0", "counter", (3.0, 1.0, 0.0), "r0")
    before_kitchen = None
    w.compute()
    before_kitchen = w.post_h["kitchen"]
    before_pair = (w.anchor_score(table, "table"), w.anchor_score(counter, "counter"))
    n = w.observe([row(table, 1.0)], carrier_of, (0.0, 0.0, 0.0))
    w.compute()
    assert n == 1
    assert w.post_h["kitchen"] < before_kitchen            # the prior gave up some mass ...
    assert w.post_h["kitchen"] > 1e-6                      # ... but the kitchen is not discarded
    after_pair = (w.anchor_score(table, "table"), w.anchor_score(counter, "counter"))
    assert after_pair[0] < before_pair[0]                  # the table lost its mass
    # among the anchors of the room, the counter now carries the larger share (it is the remaining candidate)
    assert after_pair[1] / (sum(after_pair) + 1e-12) > before_pair[1] / (sum(before_pair) + 1e-12)
    assert after_pair[1] > after_pair[0]
    assert w.z < 1.0 - 1e-6


def test_closed_form_of_the_design_example():
    """One look at 1.8 m with pd = 1: c = alpha; b(kitchen) = 0.6 (1 - 0.5 alpha)."""
    w = cup_world()
    w.observe([row(obj("t0", "table", (1.0, 1.0, 0.0), "r0"))], carrier_of, (0.0, 0.0, 0.0))
    w.compute()
    alpha = float(LIFECYCLE_DEFAULTS["alpha_detect"])
    u = float(LIFECYCLE_DEFAULTS["undiscovered_floor"])    # 1 kitchen expected, 1 found
    # S(kitchen) = u + (1-u) * [P(table)(1-alpha) + P(counter) + P(other)]
    survive = u + (1.0 - u) * (0.5 * (1.0 - alpha) + 0.3 + 0.2)
    assert math.isclose(w.z, 0.6 * survive + 0.4, abs_tol=1e-9)


def test_full_detection_degrades_to_the_hard_zeroing():
    p = dict(LIFECYCLE_DEFAULTS, alpha_detect=1.0, detect_zero_m=9.0)
    w = WhereBelief(CUP_HYPS, p)
    w.set_rooms({"r0": "kitchen"})
    w.sync_objects([obj("t0", "table", (1.0, 1.0, 0.0), "r0")], carrier_of, room_of)
    w.observe([row(obj("t0", "table", (1.0, 1.0, 0.0), "r0"), 1.5)], carrier_of, (0.0, 0.0, 0.0))
    w.compute()
    assert w.post_instance[0] < 1e-9
    assert w.coverage(obj("t0", "table", (1.0, 1.0, 0.0), "r0"), "table") == 1.0


def test_one_look_counts_once_per_pose_and_heading():
    w = cup_world()
    table = obj("t0", "table", (1.0, 1.0, 0.0), "r0")
    assert w.observe([row(table)], carrier_of, (0.0, 0.0, 0.0), yaw=0.0) == 1
    assert w.observe([row(table)], carrier_of, (0.1, 0.0, 0.0), yaw=0.2) == 0     # same cell + heading bin
    assert w.observe([row(table)], carrier_of, (0.0, 0.0, 0.0), yaw=1.0) == 1     # another heading
    assert w.observe([row(table)], carrier_of, (2.0, 0.0, 0.0), yaw=0.0) == 1     # another cell


def test_carrier_matched_by_position_across_a_scene_graph_merge():
    w = cup_world()
    w.observe([row(obj("t0", "table", (1.0, 1.0, 0.0), "r0"))], carrier_of, (0.0, 0.0, 0.0))
    merged = obj("t1", "table", (1.05, 1.0, 0.0), "r0")          # same instance, new object_id
    w.sync_objects([merged], carrier_of, room_of)
    assert len(w.instances) == 1
    assert w.instances[0]["oid"] == "t1"
    assert w.instances[0]["c"] > 0.0                              # coverage survived the rename


def test_undiscovered_rooms_decay_with_expected_count():
    w = WhereBelief([{"region_type": "bedroom", "b0": 1.0, "other": 1.0, "anchors": []}])
    w.set_rooms({"r0": "bedroom"})
    w.compute()
    u_after_one = 1.0 - w.post_instance.get(0, 0.0) - w.post_room.get("r0", 0.0)
    # expected 2 bedrooms, 1 found: (2 - 1) / 2 = 0.5 of the type's mass is still undiscovered
    assert math.isclose(w.unexplored, 0.5, abs_tol=1e-9), (u_after_one, w.unexplored)
    w.exhausted = True
    w.compute()
    assert math.isclose(w.unexplored, 0.0, abs_tol=1e-9)


def test_visiting_a_room_covers_its_residual():
    w = cup_world()
    w.compute()
    before = w.post_room["r0"]
    assert w.visit_room("r0") is True
    assert w.visit_room("r0") is False                            # counted once
    w.compute()
    assert before > 0.0 and w.post_room["r0"] < before


def test_b0_summed_slightly_above_one_does_not_lift_z_above_one():
    """Run 20261210_112849: hypotheses rounded to 4 decimals summed to 1.0001 and Z_t followed."""
    hyps = [{"region_type": "office", "b0": 0.3971, "anchors": [], "other": 1.0},
            {"region_type": "dining_room", "b0": 0.3086, "anchors": [], "other": 1.0},
            {"region_type": "other_region", "b0": 0.2944, "anchors": [], "other": 1.0}]
    w = WhereBelief(hyps)
    w.compute()
    assert w.z <= 1.0 + 1e-9, w.z


def test_region_mode_frontier_base_is_the_posterior_unexplored_mass():
    w = WhereBelief(CUP_HYPS, region_mode=True)
    w.set_rooms({"r0": "kitchen"})
    w.compute()
    # other_region 0.4 + the kitchen's undiscovered share 0.6 * undiscovered_floor (1 expected, 1 found)
    assert math.isclose(w.unexplored, 0.4 + 0.6 * float(LIFECYCLE_DEFAULTS["undiscovered_floor"]),
                        abs_tol=1e-9)


def test_anchor_free_template_still_scores_a_room():
    """Run 20261210_113018 (target chair): the shipped template has no anchors (surface, other 1.0) and every
    frontier scored S = 0. With the Where belief such a template is scored like a region target."""
    from info_gain import AnchorGain

    class Lost:
        def score_visible_objects(self, visible, context=None):
            return 0.0, [{"object_id": r.get("object_id"), "label": r.get("label"),
                          "lost_similarity": 0.1, "label_similarity": 0.1} for r in visible]

    hyps = [{"region_type": "kitchen", "b0": 1.0, "anchors": [], "other": 1.0}]
    gain = AnchorGain(Lost(), hyps, anchor_mode="surface")
    assert gain.anchor_free is True
    assert gain.region_mode is True            # no anchors -> region semantics, whatever the label said
    gain.set_rooms({"r0": "kitchen"})
    gain.where = WhereBelief(hyps)
    gain.where.set_rooms({"r0": "kitchen"})
    gain.where.compute()
    table = obj("t0", "table", (1.0, 1.0, 0.0), "r0")
    s, _ = gain.score_viewpoint([1.0, 1.0], [row(table)], {})
    assert s > 0.3, s                       # room term (decoupled S) or unexplored mass (anchor S), not 0


def _decoupled_gain(hyps, lost_sim=0.0):
    from info_gain import AnchorGain

    class Lost:
        def score_visible_objects(self, visible, context=None):
            return 0.0, [{"object_id": (r.get("_node") or {}).get("object_id"), "lost_similarity": lost_sim,
                          "label_similarity": 0.1} for r in visible]

    gain = AnchorGain(Lost(), hyps, anchor_mode="region")
    gain.where = WhereBelief(hyps, region_mode=True)
    return gain


def test_decoupled_s_has_no_geometry_and_follows_the_room_posterior():
    """Run 20261210_142530: every frontier showed S = 1.00 (whole unexplored mass to each). Decoupled S is
    w_target * T + w_room * R: identical inputs give identical S wherever the viewpoint is (no geometry), a room
    of a likelier type scores higher, and nothing saturates."""
    hyps = [{"region_type": "office", "b0": 0.6, "anchors": [], "other": 1.0},
            {"region_type": "kitchen", "b0": 0.2, "anchors": [], "other": 1.0},
            {"region_type": "other_region", "b0": 0.2, "anchors": [], "other": 1.0}]
    gain = _decoupled_gain(hyps)
    gain.set_rooms({"r_off": "office", "r_kit": "kitchen"},
                   {"r_off": [[0, 0], [4, 0], [4, 4], [0, 4]], "r_kit": [[10, 0], [14, 0], [14, 4], [10, 4]]})
    gain.where.set_rooms(gain.rooms)
    gain.where.compute()
    s_off, _ = gain.score_viewpoint([2.0, 2.0], [], {})
    s_kit, _ = gain.score_viewpoint([12.0, 2.0], [], {})
    s_out_a, _ = gain.score_viewpoint([30.0, 30.0], [], {})
    s_out_b, _ = gain.score_viewpoint([-30.0, 5.0], [], {})
    assert s_off > s_kit > 0.0
    assert s_off < 1.0                              # no saturation
    assert abs(s_out_a - s_out_b) < 1e-12           # far apart, same semantics -> same S
    gain.where.visit_room("r_off")                  # the office was searched: its room term drops
    gain.where.compute()
    s_off_after, _ = gain.score_viewpoint([2.0, 2.0], [], {})
    assert s_off_after < s_off


def test_decoupled_s_uses_lost_similarity_of_visible_objects():
    hyps = [{"region_type": "office", "b0": 1.0, "anchors": [], "other": 1.0}]
    weak = _decoupled_gain(hyps, lost_sim=0.1)
    strong = _decoupled_gain(hyps, lost_sim=0.7)
    for g in (weak, strong):
        g.where.compute()
    mug = obj("m0", "mug", (1.0, 1.0, 0.0), None)
    s_weak, _ = weak.score_viewpoint([1.0, 1.0], [row(mug)], {})
    s_strong, _ = strong.score_viewpoint([1.0, 1.0], [row(mug)], {})
    assert s_strong > s_weak


def test_template_with_anchors_is_not_treated_as_anchor_free():
    from info_gain import AnchorGain

    class Lost:
        def score_visible_objects(self, visible, context=None):
            return 0.0, []

    gain = AnchorGain(Lost(), CUP_HYPS, anchor_mode="surface")
    assert gain.anchor_free is False
    assert gain.region_mode is False


# ------------------------------------------------------------------------------------------------- What
def test_exact_label_without_confusables_is_accepted_at_once():
    b = WhatBelief()
    o = obj("o1", "cup", (1.0, 1.0, 1.0))
    it = b.update(o, "exact", confusable=False)
    assert it["state"] == "accepted" and b.probability(it) >= 0.9


def test_exact_label_with_confusables_needs_one_more_evidence():
    b = WhatBelief()
    o = obj("o1", "wardrobe", (1.0, 1.0, 1.0))
    it = b.update(o, "exact", confusable=True, stamp=1.0)
    assert it["state"] == "candidate" and 0.1 < b.probability(it) < 0.9
    b.update(o, "exact", confusable=True, stamp=2.0)               # a re-detection
    assert it["state"] == "accepted"


def test_redetections_are_capped_and_need_a_newer_stamp():
    b = WhatBelief()
    o = obj("o1", "cup", (1.0, 1.0, 1.0))
    it = b.update(o, "pass", stamp=1.0)
    assert it["redetect"] == 0                                    # the first sighting is the prior only
    b.update(o, "pass", stamp=1.0)
    assert it["redetect"] == 0                                    # same stamp: no new evidence
    for stamp in (2.0, 3.0, 4.0):
        b.update(o, "pass", stamp=stamp)
    assert it["redetect"] == int(LIFECYCLE_DEFAULTS["max_redetections"])


def test_a_better_match_class_lifts_the_prior():
    b = WhatBelief()
    o = obj("o1", "cup", (1.0, 1.0, 1.0))
    it = b.update(o, "group")
    p_group = b.probability(it)
    b.update(o, "exact", confusable=True)
    assert b.probability(it) > p_group


def test_vlm_verdicts_decide_and_veto_rejects():
    b = WhatBelief()
    yes = b.update(obj("o1", "cup", (1.0, 1.0, 1.0)), "pass")
    assert yes["state"] == "candidate"
    b.vlm(yes, True)                                              # an explicit yes is decisive
    assert yes["state"] == "accepted" and b.probability(yes) >= 0.94
    no = b.update(obj("o2", "cup", (4.0, 1.0, 1.0)), "pass")
    b.vlm(no, False)                                              # and so is a no
    assert no["state"] == "rejected" and b.probability(no) <= 0.06
    b.vlm(yes, False)                                             # one verdict per candidate only
    assert yes["state"] == "accepted"
    vetoed = b.update(obj("o3", "cup", (7.0, 1.0, 1.0)), "pass")
    b.veto(vetoed)
    assert vetoed["state"] == "rejected" and b.probability(vetoed) < 0.01


def test_what_belief_accepts_a_flat_scored_row_without_node():
    """Run 20261210_*: SemanticGain.score_visible_objects returns flat rows (bbox, label, object_id) and no
    "_node"; the What belief has to accept such a row, otherwise no match is ever accepted."""
    b = WhatBelief()
    flat = {"object_id": "o1", "label": "cup", "bbox": obj("o1", "cup", (1.0, 1.0, 1.0))["bbox"],
            "lost_similarity": 0.93, "label_similarity": 0.95, "distance_m": 1.2,
            "observation_stamp": 100.0, "_node": None}
    it = b.update(flat, "exact", confusable=False, stamp=flat["observation_stamp"])
    assert it is not None and it["state"] == "accepted"


def test_what_belief_matches_by_position_not_object_id():
    b = WhatBelief()
    b.update(obj("o1", "cup", (1.0, 1.0, 1.0)), "group")
    merged = obj("o9", "cup", (1.1, 1.0, 1.0))
    assert b.lookup(merged) is not None
    assert b.lookup(obj("o9", "cup", (5.0, 5.0, 1.0))) is None


# ------------------------------------------------------------------------------------------- RejectSet
def test_reject_set_is_geometric_and_idempotent():
    r = RejectSet(0.5)
    assert r.add(obj("o1", "cup", (1.0, 1.0, 0.0)), "VLM no") is True
    assert r.add(obj("o2", "cup", (1.1, 1.0, 0.0)), "again") is False       # same spot, other id
    assert r.contains(obj("o3", "mug", (1.2, 1.05, 0.0))) is True
    assert r.contains(obj("o3", "mug", (3.0, 3.0, 0.0))) is False
    assert r.summary()[0]["reason"] == "VLM no"


# -------------------------------------------------------------------------------------- memory (P0)
def test_memory_dir_resolution_order():
    assert online_cache_path({}, {}, {}) .as_posix().endswith("/anchor_cache/online.json")
    assert memory_dir({"memory_dir": "/tmp/m"}, {}).as_posix() == "/tmp/m"
    assert memory_dir({"memory_dir": "/tmp/m"}, {"GRAPH_API_MEMORY_DIR": "/tmp/e"}).as_posix() == "/tmp/e"
    assert online_cache_path({"online_cache_path": "/x/online.json"}, {}, {}).as_posix() == "/x/online.json"
    assert memory_source({}, {"GRAPH_API_MEMORY_DIR": "/tmp/e"}) == "env GRAPH_API_MEMORY_DIR"
    assert memory_source({"memory_dir": "/tmp/m"}, {}) == "task.objectnav.lifecycle.memory_dir"
    assert memory_source({}, {}) == "default"


def test_write_gate():
    assert write_enabled({}, {}) is True
    assert write_enabled({"memory_write": False}, {}) is False
    assert write_enabled({}, {"GRAPH_API_MEMORY_WRITE": "0"}) is False
    assert write_enabled({"memory_write": True}, {"GRAPH_API_MEMORY_WRITE": "false"}) is False


def test_episode_record_writes_atomically_and_only_when_dirty(tmp_path):
    rec = EpisodeRecord(tmp_path, period_s=0.0)
    rec.set("run_id", "r1")
    assert rec.flush() is True
    path = tmp_path / "memory" / "episode_record.json"
    assert json.loads(path.read_text())["run_id"] == "r1"
    assert rec.flush() is False                                     # not dirty
    rec.append("decisions", {"best": "F3"})
    assert rec.flush() is True
    assert json.loads(path.read_text())["decisions"] == [{"best": "F3"}]
    assert not list((tmp_path / "memory").glob("*.tmp"))            # atomic replace leaves no temp file


def test_episode_record_is_capped_and_can_be_disabled(tmp_path):
    rec = EpisodeRecord(tmp_path, period_s=0.0, max_items=3)
    for i in range(5):
        rec.append("decisions", i)
    rec.flush()
    assert json.loads((tmp_path / "memory" / "episode_record.json").read_text())["decisions"] == [2, 3, 4]
    off = EpisodeRecord(tmp_path / "off", enabled=False)
    off.set("x", 1)
    assert off.flush() is False and not (tmp_path / "off").exists()


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Target confirmation -- FOUND size check (oversize only, FITS-ANY), vlm_confirm modes, and a What
#         belief that needs a VLM yes (vlm_confirm all / a mildly oversized candidate).
# *****
PICTURE_ENVS = [
    {"key": "picture_frames", "n": 47, "small": [0.005, 0.126], "mid": [0.1, 0.35], "large": [0.19, 0.44]},
    {"key": "wall_art", "n": 565, "small": [0.01, 0.05], "mid": [0.2, 1.1], "large": [0.3, 1.52]},
]


def test_size_check_severe_oversize_box():
    grade, ratio, env = size_check((10.52, 2.27, 1.67), PICTURE_ENVS)
    assert grade == "severe" and ratio > 2.0


def test_size_check_fits_any_envelope():
    # 0.03 thick, 0.6 x 0.9 picture: too large for picture_frames, inside wall_art -> ok
    grade, ratio, env = size_check((0.9, 0.03, 0.6), PICTURE_ENVS)
    assert grade == "ok" and env["key"] == "wall_art"


def test_size_check_mild_oversize_between_one_and_the_factor():
    grade, ratio, _ = size_check((2.4, 0.04, 1.0), PICTURE_ENVS)       # large 2.4 / 1.52 = 1.58
    assert grade == "mild" and 1.0 < ratio <= 2.0
    assert size_check((2.4, 0.04, 1.0), PICTURE_ENVS, severe_factor=1.5)[0] == "severe"


def test_size_check_thin_axis_smear_is_only_mild():
    # a real 1.0 x 0.7 m painting whose depth-smeared box is 0.15 m thick: 3x the thin bound, longest axis fine
    grade, ratio, _ = size_check((1.0, 0.15, 0.7), PICTURE_ENVS)
    assert grade == "mild"
    assert size_check((0.26, 0.10, 0.77), PICTURE_ENVS)[0] == "mild"  # the railing sliver: VLM decides


def test_size_check_has_no_undersize_reject_and_abstains_without_grounds():
    assert size_check((0.02, 0.01, 0.01), PICTURE_ENVS)[0] == "ok"      # partly seen: never rejected small
    assert size_check(None, PICTURE_ENVS) == (None, None, None)
    assert size_check((1.0, 1.0, 1.0), []) == (None, None, None)
    assert size_check((1.0, 1.0, 1.0), None) == (None, None, None)


def test_object_extents_prefers_the_oriented_box():
    b = {"x_min": 0, "x_max": 2, "y_min": 0, "y_max": 1, "z_min": 0, "z_max": 0.5}
    assert object_extents({"bbox": b}) == (2.0, 1.0, 0.5)
    assert object_extents({"bbox": dict(b, oriented_extents=[0.7, 0.4, 0.3])}) == (0.7, 0.4, 0.3)
    assert object_extents({"bbox": {}}) is None


def test_vlm_confirm_modes_keep_the_old_booleans():
    assert vlm_confirm_mode(True) == "confusable" and vlm_confirm_mode(None) == "confusable"
    assert vlm_confirm_mode(False) == "off" and vlm_confirm_mode("false") == "off"
    assert vlm_confirm_mode("all") == "all" and vlm_confirm_mode(" ALL ") == "all"


def test_require_vlm_holds_a_clear_exact_label_until_a_vlm_yes():
    b = WhatBelief()
    b.require_vlm = True
    o = obj("o1", "picture", (1.0, 1.0, 1.0))
    it = b.update(o, "exact", confusable=False, stamp=1.0)
    assert it["state"] == "candidate" and b.probability(it) >= 0.9    # believed, but not accepted
    b.update(o, "exact", confusable=False, stamp=2.0)                 # re-detections do not replace the VLM
    assert it["state"] == "candidate"
    b.vlm(it, True)
    assert it["state"] == "accepted"


def test_require_vlm_no_rejects():
    b = WhatBelief()
    b.require_vlm = True
    it = b.update(obj("o1", "picture", (1.0, 1.0, 1.0)), "exact")
    b.vlm(it, False)
    assert it["state"] == "rejected"


def test_require_check_takes_back_a_vlm_less_acceptance():
    b = WhatBelief()
    it = b.update(obj("o1", "picture", (1.0, 1.0, 1.0)), "exact")
    assert it["state"] == "accepted"
    b.require_check(it)
    assert it["state"] == "candidate" and b.needs_vlm(it)
    b.vlm(it, True)
    assert it["state"] == "accepted" and not b.needs_vlm(it)


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Run 20261215_121040 (chair): every frontier had R = 1 (outside every room polygon -> the best
#         undiscovered type, 1 while office was not found) and T = 0 for every non-target (gated LOST), so S was
#         0.40 everywhere. R now uses the classified room next to the viewpoint and an expected (not best)
#         undiscovered value; T of a related object is a ramp of its label similarity.
# *****
HOUSE = [{"region_type": "office", "b0": 0.6, "anchors": [], "other": 1.0},
         {"region_type": "kitchen", "b0": 0.2, "anchors": [], "other": 1.0},
         {"region_type": "living_room", "b0": 0.1, "anchors": [], "other": 1.0},
         {"region_type": "other_region", "b0": 0.1, "anchors": [], "other": 1.0}]
ROOMS = {"r_kit": [[10, 0], [14, 0], [14, 4], [10, 4]], "r_liv": [[0, 0], [4, 0], [4, 4], [0, 4]]}


def _house(label_sim=0.1):
    from info_gain import AnchorGain

    class Lost:
        def score_visible_objects(self, visible, context=None):
            return 0.0, [{"object_id": (r.get("_node") or {}).get("object_id"), "lost_similarity": 0.0,
                          "label_similarity": label_sim} for r in visible]

    gain = AnchorGain(Lost(), HOUSE, anchor_mode="region")
    gain.where = WhereBelief(HOUSE, region_mode=True)
    gain.set_rooms({"r_kit": "kitchen", "r_liv": "living_room"}, ROOMS)
    gain.where.set_rooms(gain.rooms)
    gain.where.compute()
    return gain


def test_unknown_room_relevance_is_the_expected_not_the_best_undiscovered_type():
    gain = _house()
    w = gain.where
    top = max(w.post_h.values())
    u = {rt: 1.0 if rt == "other_region" else w._undiscovered_share(rt, 1 if rt in ("kitchen", "living_room")
                                                                     else 0) for rt in w.post_h}
    want = sum(u[rt] * b for rt, b in w.post_h.items()) / sum(u.values()) / top
    assert math.isclose(w.room_relevance(None), want, rel_tol=1e-9)
    assert w.room_relevance(None) < 0.9                       # office (top) undiscovered: was exactly 1


def test_frontiers_next_to_different_rooms_get_different_r():
    gain = _house()
    r = {}
    for name, vp in (("in_kit", [12.0, 2.0]), ("by_kit", [14.6, 2.0]), ("by_liv", [4.5, 2.0]),
                     ("far", [30.0, 30.0])):
        gain.score_viewpoint(vp, [], {})
        r[name] = gain.last_terms[1]
    assert r["by_kit"] == r["in_kit"]                          # 0.6 m from the kitchen edge -> the kitchen
    assert r["by_kit"] > r["by_liv"]                            # kitchen likelier than living room
    assert math.isclose(r["far"], gain.where.room_relevance(None), abs_tol=1e-4) and r["far"] < 1.0
    assert len(set(r.values())) == 3


def test_an_object_without_a_room_does_not_lift_r():
    gain = _house()
    stray = obj("s0", "box", (30.0, 30.0, 0.0), None)              # outside every polygon
    gain.score_viewpoint([12.0, 2.0], [], {})
    alone = gain.last_terms[1]
    gain.score_viewpoint([12.0, 2.0], [row(stray)], {})
    assert gain.last_terms[1] == alone < 1.0


def test_related_objects_raise_t_by_label_similarity():
    t = {}
    for ls in (0.3, 0.4, 0.61, 0.73, 0.75):          # higher counts as a target match (T = 1)
        gain = _house(label_sim=ls)
        gain.score_viewpoint([12.0, 2.0], [row(obj("o", "sofa", (12.0, 2.0, 0.0), None))], {})
        t[ls] = gain.last_terms[0]
    assert t[0.3] == t[0.4] == 0.0
    assert 0.0 < t[0.61] < t[0.73] < t[0.75] == 0.5
    assert math.isclose(t[0.73], 0.5 * (0.73 - 0.4) / 0.35, abs_tol=1e-4)
