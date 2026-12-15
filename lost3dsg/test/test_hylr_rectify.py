#!/usr/bin/env python3
# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Lifecycle P3 unit tests -- Monitor detectors L1-L4, the rectify ladder (M_E direct reuse, R+ first,
#         R- demoted / H^R skipped, exhaustion and escalation), the experience memory (retrieval, write-back, merge,
#         prune by retention, concurrent writers) and the mass-conserving Where-belief edits.
# *****
import math
import multiprocessing
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "src", "perception_module"))

import hylr_belief as hb  # noqa: E402
import hylr_rectify as hr  # noqa: E402

P = hr.recovery_params()


# ---------------------------------------------------------------------------------------------- detectors
def test_stuck_fires_only_without_motion_over_the_window():
    still = [(t, 1.0 + 0.01 * (t % 2), 2.0) for t in range(0, 22)]
    ev = hr.detect_stuck(still, 21.0, P)
    assert ev is not None and ev.level == "L1" and ev.type == "stuck"
    moving = [(t, 1.0 + 0.1 * t, 2.0) for t in range(0, 22)]
    assert hr.detect_stuck(moving, 21.0, P) is None
    short = [(t, 1.0, 2.0) for t in range(10, 22)]
    assert hr.detect_stuck(short, 21.0, P) is None


def test_oscillation_needs_a_b_a_b_far_apart():
    assert hr.detect_oscillation([(0, 0), (3, 0), (0.1, 0), (3, 0.1)], P).type == "oscillation"
    assert hr.detect_oscillation([(0, 0), (0.6, 0), (0, 0), (0.6, 0)], P) is None     # A, B too close
    assert hr.detect_oscillation([(0, 0), (3, 0), (5, 5), (3, 0)], P) is None


def test_repeat_failure_counts_failures_nearby():
    fails = [(1.0, 2.0, 2.0), (2.0, 2.3, 2.1)]
    assert hr.detect_repeat_failure(fails, (2.2, 2.0), P).type == "repeat_failure"
    assert hr.detect_repeat_failure(fails[:1], (2.2, 2.0), P) is None
    assert hr.detect_repeat_failure(fails, (8.0, 8.0), P) is None


def test_expectation_miss_compares_realised_and_predicted_gain():
    expected, before = {1: 0.8, 2: 0.6}, {1: 0.0, 2: 0.2}
    assert math.isclose(hr.predicted_gain(expected, before), 0.8 + 0.48)
    miss = hr.detect_expectation_miss(expected, before, {1: 0.1, 2: 0.25}, P, (1, 1), {1: "table", 2: "counter"})
    assert miss is not None and miss.level == "L2" and miss.evidence["carriers"] == ["1", "2"]
    assert hr.detect_expectation_miss(expected, before, {1: 0.8, 2: 0.3}, P) is None
    assert hr.detect_expectation_miss({1: 0.01}, {1: 0.0}, {1: 0.0}, P) is None   # nothing was expected


def test_semantic_mismatch_kinds():
    evs = hr.detect_semantic_mismatch("r1", "kitchen", 0.9, {"counter": 0.5, "table": 0.1}, {"shelf"},
                                      ["shelf", "counter"], P)
    kinds = {e.type: e for e in evs}
    assert set(kinds) == {"missing_carrier", "unexpected_carrier"}
    assert kinds["missing_carrier"].evidence["carriers"] == ["counter"]      # table below l3_min_p
    assert kinds["unexpected_carrier"].evidence["carriers"] == ["shelf"]
    assert hr.detect_semantic_mismatch("r1", "kitchen", 0.5, {"counter": 0.5}, set(), [], P) == []
    assert hr.detect_semantic_mismatch("r2", None, 0.8, {}, set(), [], P)[0].type == "unclassified_room"


def test_prior_contradicted_and_stagnation():
    assert hr.detect_prior_contradicted(0.01, P).level == "L4"
    assert hr.detect_prior_contradicted(0.2, P) is None
    arr = [(0, 1.0, 1.0, 0.3), (10, 1.2, 1.1, 0.305), (20, 0.9, 1.0, 0.302)]
    assert hr.detect_stagnation(arr, P).type == "stagnation"
    assert hr.detect_stagnation(arr[:2], P) is None
    assert hr.detect_stagnation(arr[:2] + [(20, 4.0, 4.0, 0.3)], P) is None
    assert hr.detect_stagnation(arr[:2] + [(20, 1.0, 1.0, 0.25)], P) is None     # Z_t moved


def test_escalation_chain_ends_after_l4():
    ev = hr.AnomalyEvent("L1", "stuck", "x", xy=(1, 2))
    chain = [ev.level]
    while ev is not None:
        ev = ev.escalate()
        if ev is not None:
            chain.append(ev.level)
    assert chain == ["L1", "L2", "L3", "L4"]


# ---------------------------------------------------------------------------------------------- key
def test_geometry_features_corridor_and_doorway():
    grid = np.full((40, 80), 100, dtype=np.int16)
    grid[18:22, :] = 0                       # 0.2 m wide, 4 m long corridor along x (res 0.05)
    f = hr.geometry_features(grid, 0.05, 0.0, 0.0, (2.0, 1.0), doorways=[(2.2, 1.0)], room_type="hallway")
    assert len(f) == 4 + len(hr.ROOM_TYPES)
    assert f[0] < 0.1 and f[1] < 0.1            # little clearance, narrow passage
    assert math.isclose(f[2], 2 / 8)             # open along +x and -x only
    assert f[3] == 1.0 and f[4 + hr.ROOM_TYPES.index("hallway")] == 1.0


def test_retrieval_key_is_unit_and_similar_for_similar_events():
    g = [0.1, 0.2, 0.25, 0.0] + [0.0] * len(hr.ROOM_TYPES)
    a = hr.retrieval_key(g, "motion stuck in hallway")
    b = hr.retrieval_key(g, "motion stuck in hallway")
    c = hr.retrieval_key([0.9, 0.9, 1.0, 1.0] + [0.0] * len(hr.ROOM_TYPES), "semantic missing carrier counter")
    assert math.isclose(sum(x * x for x in a), 1.0, rel_tol=1e-3)
    assert hr.cosine(a, b) > 0.99 > hr.cosine(a, c)


# ---------------------------------------------------------------------------------------------- memory
def _key(seed=0):
    rng = np.random.default_rng(seed)
    return hr.retrieval_key(list(rng.random(4 + len(hr.ROOM_TYPES))), "motion stuck")


def test_memory_write_back_updates_or_creates(tmp_path):
    mem = hr.ExperienceMemory(tmp_path / "experience.json", P)
    ev = hr.AnomalyEvent("L1", "stuck", "x", xy=(0, 0))
    k = _key()
    e1 = mem.record(k, ev, "backtrack", True)
    e2 = mem.record(k, ev, "backtrack", False)
    assert e1["id"] == e2["id"] and (e2["s"], e2["n"]) == (1, 2)
    e3 = mem.record(k, ev, "rotate_scan", True)
    assert e3["id"] != e1["id"]
    again = hr.ExperienceMemory(tmp_path / "experience.json", P)
    by = {e["actions"][0]: e for e in again.entries}
    assert (by["backtrack"]["s"], by["backtrack"]["n"]) == (1, 2) and by["rotate_scan"]["n"] == 1


def test_memory_frozen_writes_nothing(tmp_path):
    mem = hr.ExperienceMemory(tmp_path / "experience.json", P, writable=False)
    assert mem.record(_key(), hr.AnomalyEvent("L1", "stuck", "x"), "backtrack", True) is None
    assert not (tmp_path / "experience.json").exists()


def test_memory_merge_and_prune_by_retention(tmp_path):
    params = dict(P, capacity=2)
    mem = hr.ExperienceMemory(tmp_path / "e.json", params)
    k = _key(1)
    near = [round(x + 1e-4, 5) for x in k]
    a = {"id": "a", "level": "L1", "actions": ["backtrack"], "s": 3, "n": 4, "e": k}
    b = {"id": "b", "level": "L1", "actions": ["backtrack"], "s": 1, "n": 1, "e": near}
    merged = mem._merge([a, b])
    assert len(merged) == 1 and (merged[0]["s"], merged[0]["n"]) == (4, 5)
    low = {"id": "c", "level": "L1", "actions": ["x"], "s": 0, "n": 1, "e": _key(2)}
    high = {"id": "d", "level": "L1", "actions": ["y"], "s": 9, "n": 10, "e": _key(3)}
    mid = {"id": "e", "level": "L1", "actions": ["z"], "s": 2, "n": 3, "e": _key(4)}
    kept = {e["id"] for e in mem._prune([low, high, mid])}
    assert kept == {"d", "e"}
    assert hr.retention(high, params) > hr.retention(mid, params) > hr.retention(low, params)


def _writer(path, action, count):
    mem = hr.ExperienceMemory(path, P)
    ev = hr.AnomalyEvent("L1", "stuck", "x")
    k = _key(7)
    for _ in range(count):
        mem.record(k, ev, action, True)


def test_memory_concurrent_writers_do_not_lose_counts(tmp_path):
    path = str(tmp_path / "experience.json")
    hr.ExperienceMemory(path, P).record(_key(7), hr.AnomalyEvent("L1", "stuck", "x"), "backtrack", True)
    ctx = multiprocessing.get_context("fork")
    procs = [ctx.Process(target=_writer, args=(path, "backtrack", 5)) for _ in range(3)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    entries = hr.ExperienceMemory(path, P).entries
    total = sum(e["n"] for e in entries if e["actions"] == ["backtrack"])
    assert total == 16


# ---------------------------------------------------------------------------------------------- ladder
class _Mem:
    def __init__(self, hits):
        self.hits = hits

    def retrieve(self, key, level=None):
        return self.hits


def test_direct_reuse_needs_sim_rho_and_n():
    ev = hr.AnomalyEvent("L1", "stuck", "x", xy=(0, 0))
    good = {"id": "g", "level": "L1", "actions": ["switch_driver"], "s": 4, "n": 5}
    ch = hr.choose_action(ev, [1.0], _Mem([(0.9, good)]), hr.RecoveryHistory(), P)
    assert ch["action"] == "switch_driver" and ch["how"].startswith("M_E reuse #g")
    few = dict(good, s=1, n=1)
    ch = hr.choose_action(ev, [1.0], _Mem([(0.9, few)]), hr.RecoveryHistory(), P)
    assert ch["action"] == "switch_driver" and "R+ first" in ch["how"]       # rho 1.0 but n < n_min
    ch = hr.choose_action(ev, [1.0], _Mem([(0.5, good)]), hr.RecoveryHistory(), P)
    assert "R+ first" in ch["how"]                                            # sim below theta


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: R- demotes instead of skipping, and needs n >= n_min and sim >= theta (run 00871: three 0/1 entries
#         emptied the target_unreachable ladder and a confirmed plant was given up at the first anomaly).
# *****
def test_ladder_demotes_r_minus_skips_history_then_exhausts():
    ev = hr.AnomalyEvent("L1", "stuck", "x", xy=(0, 0))
    bad = {"id": "b", "level": "L1", "actions": ["backtrack"], "s": 0, "n": 4}
    hist = hr.RecoveryHistory()
    ch = hr.choose_action(ev, [1.0], _Mem([(0.95, bad)]), hist, P)
    assert ch["action"] == "rotate_scan" and "R- last backtrack" in ch["how"]
    hist.add(ev.cluster(), "rotate_scan", "failed")
    ch = hr.choose_action(ev, [1.0], _Mem([(0.95, bad)]), hist, P)
    assert ch["action"] == "switch_driver"
    hist.add(ev.cluster(), "switch_driver", "failed")
    hist.add(ev.cluster(), "blacklist", "failed")
    ch = hr.choose_action(ev, [1.0], _Mem([(0.95, bad)]), hist, P)
    assert ch["action"] == "backtrack" and "only R- left backtrack" in ch["how"]
    hist.add(ev.cluster(), "backtrack", "failed")
    assert hr.choose_action(ev, [1.0], _Mem([(0.95, bad)]), hist, P) is None


def test_r_minus_needs_n_min_and_similarity():
    ev = hr.AnomalyEvent("L1", "stuck", "x", xy=(0, 0))
    once = {"id": "o", "level": "L1", "actions": ["backtrack"], "s": 0, "n": 1}
    ch = hr.choose_action(ev, [1.0], _Mem([(0.95, once)]), hr.RecoveryHistory(), P)
    assert ch["action"] == "backtrack" and "R-" not in ch["how"] and ch["r_minus"] == []
    far = {"id": "f", "level": "L1", "actions": ["backtrack"], "s": 0, "n": 6}
    ch = hr.choose_action(ev, [1.0], _Mem([(0.5, far)]), hr.RecoveryHistory(), P)
    assert ch["action"] == "backtrack" and ch["r_minus"] == []


def test_failed_entries_for_every_action_do_not_empty_the_target_ladder():
    ev = hr.AnomalyEvent("L2", "target_unreachable", "plant 1.3 m away", xy=(0, 0))
    acts = hr.LADDERS_BY_TYPE["target_unreachable"]
    single = [(0.99, {"id": a, "level": "L2", "actions": [a], "s": 0, "n": 1}) for a in acts]
    ch = hr.choose_action(ev, [1.0], _Mem(single), hr.RecoveryHistory(), P, available=set(acts))
    assert ch is not None and ch["action"] == acts[0]
    many = [(0.99, {"id": a, "level": "L2", "actions": [a], "s": 0, "n": 3}) for a in acts]
    ch = hr.choose_action(ev, [1.0], _Mem(many), hr.RecoveryHistory(), P, available=set(acts))
    assert ch is not None and ch["action"] == acts[0] and "only R- left" in ch["how"]


def test_ladder_respects_available_actions():
    ev = hr.AnomalyEvent("L3", "unclassified_room", "x", xy=(0, 0))
    ch = hr.choose_action(ev, [1.0], None, hr.RecoveryHistory(), P, available={"split_room_type"})
    assert ch["action"] == "split_room_type" and ch["rank"] == 3 and ch["of"] == 4


def test_log_lines_carry_class_and_method():
    ev = hr.AnomalyEvent("L1", "stuck", "0.3 m in 20 s near (1.0, 2.0)", xy=(1, 2))
    assert hr.log_monitor(ev).startswith("[HyLR][MONITOR] L1/motion stuck: 0.3 m")
    ch = {"action": "backtrack", "how": "M_E reuse #ab12cd sim 0.91 rho 0.80 n 5"}
    assert hr.log_rectify(ev, ch, "to (2.1, 4.0)") == \
        "[HyLR][RECTIFY] L1/motion -> backtrack to (2.1, 4.0) [M_E reuse #ab12cd sim 0.91 rho 0.80 n 5]"
    assert "escalate to L2" in hr.log_escalate(ev, ev.escalate())
    assert "success" in hr.log_outcome(ev, "backtrack", True, "1.6 m in 12 s", {"id": "x", "s": 5, "n": 6})


def test_judge_l1():
    att = hr.Attempt(hr.AnomalyEvent("L1", "stuck", "x"), {"action": "backtrack", "how": ""}, [1.0], t=0.0,
                     start_xy=(0.0, 0.0))
    assert hr.judge_l1(att, (0.2, 0.0), 5.0, False, P)[0] is False
    assert hr.judge_l1(att, (1.2, 0.0), 5.0, False, P)[:2] == (True, True)
    assert hr.judge_l1(att, (0.2, 0.0), 5.0, True, P)[:2] == (True, True)
    assert hr.judge_l1(att, (0.2, 0.0), 31.0, False, P)[:2] == (True, False)


# ---------------------------------------------------------------------------------------------- belief edits
HYPS = [{"region_type": "kitchen", "b0": 0.6, "anchors": [{"carrier": "counter", "rel": "on", "p": 0.5},
                                                         {"carrier": "table", "rel": "on", "p": 0.2}],
         "other": 0.3},
        {"region_type": "living_room", "b0": 0.4, "anchors": [{"carrier": "table", "rel": "on", "p": 0.4}],
         "other": 0.6}]


def _sums(w):
    return [sum(a["p"] for a in h["anchors"]) + h["other"] for h in w.hyps], sum(h["b0"] for h in w.hyps)


def test_belief_edits_conserve_mass():
    w = hb.WhereBelief(HYPS)
    assert w.drop_carrier("counter", "kitchen") > 0
    assert w.add_carrier("shelf", "kitchen", 0.15) > 0
    w.boost_other(0.3)
    per_type, total = _sums(w)
    assert all(math.isclose(s, 1.0) for s in per_type) and math.isclose(total, 1.0)
    assert math.isclose(next(h for h in w.hyps if h["region_type"] == "other_region")["b0"], 0.3)
    w.compute()
    assert 0.0 <= w.z <= 1.0 + 1e-9


def test_discount_coverage_and_room_override():
    w = hb.WhereBelief(HYPS)
    w.instances = [{"key": 0, "carrier": "table", "xyz": (0, 0, 0), "room": "r1", "c": 0.8, "views": {(0, 0, 0)}}]
    w.room_cov = {"r1": 0.5}
    w.discount_coverage(0.5)
    assert math.isclose(w.instances[0]["c"], 0.4) and not w.instances[0]["views"] and w.room_cov["r1"] == 0.25
    w.set_rooms({"r1": None})
    w.set_room_type("r1", "kitchen")
    w.set_rooms({"r1": None, "r2": "living_room"})
    assert w.rooms == {"r1": "kitchen", "r2": "living_room"}


def test_reset_hypotheses_keep_b0():
    w = hb.WhereBelief(HYPS)
    new = [{"region_type": "kitchen", "b0": 0.9, "anchors": [{"carrier": "shelf", "rel": "on", "p": 0.4}],
            "other": 0.6}]
    w.reset_hypotheses(new, keep_b0=True)
    b0 = {h["region_type"]: h["b0"] for h in w.hyps}
    assert math.isclose(b0["kitchen"], 0.6) and math.isclose(b0["living_room"], 0.4)
    assert w.expected_carriers("kitchen") == {"shelf": 0.4}
    w.reset_hypotheses(new, keep_b0=False)
    assert [h["region_type"] for h in w.hyps] == ["kitchen"] and math.isclose(w.hyps[0]["b0"], 1.0)


def test_recovery_defaults_match_config_defaults():
    import config
    cfg = config._DEFAULTS["task"]["objectnav"]["recovery"]
    for key, value in hr.RECOVERY_DEFAULTS.items():
        assert key in cfg, f"{key} missing from config.py defaults"
        assert cfg[key] == value, f"{key}: config {cfg[key]!r} != code {value!r}"


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: fixes after the first OVON sweep -- no carrier check without template carriers, unclassified rooms
#         wait for the classifier, escalation only after a real failure, LLM timeouts are "unavailable",
#         split_room_type by content, experience.json readable from the host.
# *****
def test_semantic_mismatch_needs_template_carriers():
    # a room type with no carrier anchors (not a hypothesis / region-only template): nothing to contradict
    assert hr.detect_semantic_mismatch("r1", "living_room", 0.9, {}, {"sofa", "rug"}, ["sofa", "rug"], P) == []


def test_unclassified_room_waits_for_the_classifier():
    wait = float(P["l3_unclassified_wait_s"])
    assert hr.detect_semantic_mismatch("r2", None, 0.8, {}, set(), [], P, unclassified_s=wait - 1) == []
    evs = hr.detect_semantic_mismatch("r2", None, 0.8, {}, set(), [], P, unclassified_s=wait + 1)
    assert evs and evs[0].type == "unclassified_room"


def test_escalation_needs_a_real_failure():
    ev = hr.AnomalyEvent("L3", "unexpected_carrier", "x", xy=(0, 0))
    hist = hr.RecoveryHistory()
    hist.add(ev.cluster(), "add_carrier", "unavailable")
    hist.add(ev.cluster(), "llm_reground", "unavailable")
    assert not hist.failed(ev.cluster())
    assert hr.choose_action(ev, [1.0], None, hist, P, available={"add_carrier", "llm_reground"}) is None
    assert "hold, no escalation" in hr.log_hold(ev, hist.actions(ev.cluster()))
    hist.add(ev.cluster(), "drop_carrier", "failed")
    assert hist.failed(ev.cluster())


def test_unavailable_outcome_log():
    ev = hr.AnomalyEvent("L3", "missing_carrier", "kitchen r1 has no counter", xy=(0, 0))
    line = hr.log_outcome(ev, "llm_reground", None, "LLM: APITimeoutError")
    assert line == "[HyLR][RECTIFY] L3/semantic llm_reground: unavailable (LLM: APITimeoutError)"


def test_split_room_type_by_content():
    w = hb.WhereBelief(HYPS)
    assert w.type_from_carriers({"counter"}) == "kitchen"
    assert w.type_from_carriers({"table"}) == "living_room"      # 0.4 * 0.4 > 0.6 * 0.5 * 0.2
    assert w.type_from_carriers({"sofa"}) is None                # no template carrier present: no guess
    assert w.type_from_carriers(set()) is None


def test_classifier_labels_kept_beside_override():
    w = hb.WhereBelief(HYPS)
    w.set_rooms({"r1": None})
    w.set_room_type("r1", "kitchen")
    w.set_rooms({"r1": None})
    assert w.rooms["r1"] == "kitchen" and w.rooms_raw["r1"] is None
    w.set_rooms({"r1": "living_room"})
    assert w.rooms["r1"] == "living_room" and w.rooms_raw["r1"] == "living_room"


def test_experience_file_is_world_readable(tmp_path):
    mem = hr.ExperienceMemory(tmp_path / "experience.json", P)
    mem.record(_key(), hr.AnomalyEvent("L1", "stuck", "x", xy=(0, 0)), "backtrack", True)
    assert (os.stat(tmp_path / "experience.json").st_mode & 0o777) == 0o644


def test_feasible_carriers_exclude_the_target():
    try:
        carriers = hr.feasible_carriers("mirror")
    except Exception:                                   # noqa: BLE001 - FOUND priors not available here
        return
    assert "mirror" not in carriers


def test_target_unreachable_has_its_own_ladder():
    ev = hr.AnomalyEvent("L2", "target_unreachable", "bed at (9, 0)", xy=(9, 0))
    ch = hr.choose_action(ev, [1.0], None, hr.RecoveryHistory(), P)
    assert ch["action"] == "defer_retry" and ch["of"] == 3
    other = hr.AnomalyEvent("L2", "expectation_miss", "x", xy=(0, 0))
    assert hr.choose_action(other, [1.0], None, hr.RecoveryHistory(), P)["action"] == "alt_viewpoint"
