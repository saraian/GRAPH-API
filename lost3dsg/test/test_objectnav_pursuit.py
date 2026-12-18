#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: ObjectNav found-but-unreachable handling (exploration_controller_node pursuit / give-up) and the room
#         semantics staleness rule (room_manager). Needs ROS message packages (run with ROS sourced); skipped
#         otherwise.
# *****
import math
import os
import sys
import time
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))
pytest.importorskip("rclpy")


def _controller():
    import exploration_controller_node as ec
    cls = ec._node_class()
    c = object.__new__(cls)
    c.blacklist, c.reached, c.blacklist_radius = [], [], 0.5
    c.object_pursuit, c.object_given_up, c.max_pursuits = None, set(), 2
    c.object_approach, c.checked_match, c.candidates = None, None, None
    c.state, c.sent, c.goto_end = {}, [], 0.0
    c.task_executor, c.planned_seq, c.last_plan, c.replan_period = "primitive", None, 0.0, 1.0
    c.auto_target = c.sent_at = c.prev_seq = None
    # 2026-12-14 WangZX: Nav2 cool-down state (exploration_controller_node, 2026-12-10), off by default
    c.nav2_fail_fast_s, c.nav2_fail_window_s, c.nav2_fail_count, c.nav2_cooldown_s = 0.5, 60.0, 3, 60.0
    c.nav2_fail_times, c.nav2_cooldown_until, c.nav2_goal_sent = [], 0.0, 0.0
    c.given_up_objects = {}
    # 2026-12-14 WangZX: deferral of targets not reachable yet, P3 target_unreachable (off here)
    c.unreachable_retry_s, c.unreachable_growth_m2, c.unreachable_max_retries = 45.0, 2.0, 3
    c.unreachable_max_wait_s, c.other_side_radius_m = 180.0, 4.0
    c.object_deferred, c.object_defer_count, c.rect_target, c.rect_target_status = {}, {}, None, None
    c.rect_on, c.map, c.checked_match = False, None, None
    c.pre_stop_confirm, c.pre_stop_min_approach_m = False, 2.0   # 2026-12-18 WangZX: task-driven pre-STOP check off
    c.get_logger = lambda: types.SimpleNamespace(info=lambda *a, **k: None, warn=lambda *a, **k: None)
    c.send_goto = lambda robot, xy, cid, **k: c.sent.append((tuple(xy[:2]), cid)) or True   # 12-18: yaw=
    c.plan_and_post = lambda *a, **k: None
    return c


BED = {"object_id": "bed1", "label": "bed", "bbox": {"x_min": 9.0, "x_max": 10.0, "y_min": 0.0, "y_max": 1.0}}
# 2026-12-02 WangZX: positive utilities -- since Sara's fbdb3d0, choose_candidate skips candidates whose
# utility is not above exploration.auto.min_candidate_utility (0.0)
CANDS = [{"id": 1, "viewpoint": [1.0, 0.0], "reachable": True, "utility": 0.9},
         {"id": 2, "viewpoint": [6.0, 0.5], "reachable": True, "utility": 0.6},
         {"id": 3, "viewpoint": [8.0, 0.5], "reachable": False, "utility": 0.3}]


def test_pick_found_skips_given_up_objects():
    c = _controller()
    other = dict(BED, object_id="bed2")
    payload = {"target_found": True, "found_object": BED, "found_candidates": [BED, other]}
    assert c.pick_found(payload)["object_id"] == "bed1"
    c.object_given_up.add("bed1")
    assert c.pick_found(payload)["object_id"] == "bed2"
    assert c.pick_found({"target_found": False, "found_object": BED}) is None


def test_pursuit_heads_to_reachable_frontier_nearest_the_object_then_gives_up():
    c = _controller()
    c.try_approach = lambda robot, found: None                 # never approachable
    assert c.start_pursuit((0, 0, 0), BED, {"candidates": CANDS})
    assert c.sent[-1] == ((6.0, 0.5), 2) and c.state["phase"] == "pursue"   # reachable one preferred
    c.candidates = (time.monotonic(), {"candidates": CANDS})
    c.object_pursuit["sent"] -= 10                              # goto ended without the feed reporting it
    assert c.pursuit_step((6.0, 0.5, 0), None, {}) is True      # at F2; try 2: next frontier toward the bed
    assert c.sent[-1][0] == (8.0, 0.5) and [6.0, 0.5] in c.reached     # F1 is behind the robot: not chosen
    c.object_pursuit["sent"] -= 10
    assert c.pursuit_step((8.0, 0.5, 0), None, {}) is False     # max_pursuits reached
    assert "bed1" in c.object_given_up and c.object_pursuit is None


def test_pursuit_switches_to_approach_when_reachable():
    c = _controller()
    c.try_approach = lambda robot, found: None
    c.start_pursuit((0, 0, 0), BED, {"candidates": CANDS})
    c.try_approach = lambda robot, found: (8.5, 0.5)
    started = []
    c.start_approach = lambda robot, found, goal: started.append(goal) or True
    c.candidates = (time.monotonic(), {"target_found": True, "found_object": BED, "found_candidates": [BED]})
    assert c.pursuit_step((5, 0, 0), None, {}) is True and started == [(8.5, 0.5)]
    assert c.object_pursuit is None


# *****
# Date: 2026-11-26
# Editor: WangZX
# Remark: Direct pursuit: a confirmed target with no mapped stand-off cell is approached directly (stand-off
#         point on the robot's side of the box); a leg with progress keeps the tries, a leg without progress
#         switches the pursuit to frontiers.
# *****
def _direct(c):
    c.direct_pursuit, c.direct_min_progress, c.object_standoff, c.goal_tol = True, 0.5, 0.6, 0.3
    c.try_approach = lambda robot, found: None
    return c


def test_direct_pursuit_goes_straight_to_the_target_before_any_frontier():
    c = _direct(_controller())
    assert c.start_pursuit((0, 0, 0), BED, {"candidates": CANDS})
    goal, cid = c.sent[-1]
    assert cid is None and math.isclose(goal[0], 8.4) and math.isclose(goal[1], 0.0)   # 0.6 m before x_min
    assert c.state["phase"] == "pursue" and "directly" in c.state["message"]
    assert c.object_pursuit["direct"] is True
    # the leg ended 5 m closer: no try used, nothing added to the frontier `reached` list, direct again
    c.candidates = (time.monotonic(), {"candidates": CANDS})
    c.object_pursuit["sent"] -= 10
    assert c.pursuit_step((3.0, 0.0, 0), None, {}) is True
    assert c.object_pursuit["tries"] == 0 and c.reached == [] and c.object_pursuit["direct"] is True
    assert math.isclose(c.sent[-1][0][0], 8.4)


def test_direct_pursuit_without_progress_falls_back_to_frontiers():
    c = _direct(_controller())
    c.start_pursuit((0, 0, 0), BED, {"candidates": CANDS})
    c.candidates = (time.monotonic(), {"candidates": CANDS})
    c.object_pursuit["sent"] -= 10
    assert c.pursuit_step((0.2, 0.0, 0), None, {}) is True       # moved 0.2 m only
    assert c.object_pursuit["direct_failed"] and c.object_pursuit["tries"] == 1
    assert c.sent[-1] == ((6.0, 0.5), 2) and c.object_pursuit["direct"] is False   # frontier leg now


def test_room_answer_staleness_rule():
    from room_manager import RoomManager
    ok = RoomManager._room_evidence_current
    assert ok(("bed", "lamp"), ("bed", "lamp", "rug", "chair"))     # objects were added: still valid
    assert ok(("bed", "lamp", "rug", "pillow"), ("bed", "lamp"))     # half still there
    assert not ok(("bed", "lamp", "rug"), ("sink",))                 # different room content
    assert not ok((), ("bed",))


# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: The first frontier after the initial scan waits for the anchor initialisation (anchor.hold_s), and
#         stops waiting once it is ready / failed or the hold times out.
# *****
def _held_controller(hold_s=60.0):
    c = _controller()
    c.anchor_hold_s, c.anchor_hold_t0, c.anchor_hold_done = hold_s, None, hold_s <= 0
    c.bootstrapped, c.goto_end = True, time.monotonic() - 1.0
    c.candidate_wait_s = 8.0
    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: Attributes auto_step reads since the merge of Sara's fbdb3d0 (topology retry, nav2 recovery,
    #         candidate utility floor) and of the give-up timer; primitive executor so no nav2 path is taken.
    # *****
    c.nav2_retrace_needed, c.topology_retry_targets, c.task_executor = False, [], "primitive"
    c.min_candidate_utility, c.graph_goal_targets = 0.0, set()
    c.gave_up, c.give_up_when_exhausted, c.task_mode = False, True, "ObjectNav"
    c.viewpoints_need_utility, c.uses_nav2, c.nav2_idle_scan, c.nav2_fallback_request = True, False, None, None
    c.goal_tol, c.max_duration_s, c.task_started = 0.3, 0.0, time.monotonic()
    return c


def test_auto_step_holds_while_anchor_initialises_then_explores_when_ready():
    c = _held_controller()
    c.candidates = (time.monotonic(), {"candidates": CANDS, "anchor": {"state": "initialising", "stage": "llm"}})
    c.auto_step((0.0, 0.0, 0.0))
    assert c.sent == [] and "anchor" in c.state["message"]
    c.candidates = (time.monotonic(), {"candidates": CANDS, "anchor": {"state": "ready", "mode": "L"}})
    c.auto_step((0.0, 0.0, 0.0))
    assert c.sent and c.anchor_hold_done


def test_anchor_hold_times_out_and_failed_state_releases():
    c = _held_controller(hold_s=5.0)
    c.candidates = (time.monotonic(), {"candidates": CANDS, "anchor": {"state": "initialising", "stage": "llm"}})
    c.auto_step((0.0, 0.0, 0.0))
    assert c.sent == []
    c.anchor_hold_t0 -= 10.0                                    # the hold has run out
    c.auto_step((0.0, 0.0, 0.0))
    assert c.sent and c.anchor_hold_done
    c2 = _held_controller()
    c2.candidates = (time.monotonic(), {"candidates": CANDS, "anchor": {"state": "failed"}})
    c2.auto_step((0.0, 0.0, 0.0))
    assert c2.sent
    c3 = _held_controller(hold_s=0.0)                           # switch off / no hold: unchanged behaviour
    c3.candidates = (time.monotonic(), {"candidates": CANDS})
    c3.auto_step((0.0, 0.0, 0.0))
    assert c3.sent


# *****
# Date: 2026-11-26
# Editor: WangZX
# Remark: Plain category targets skip the VLM attribute extraction (info_gain_node.is_plain_target).
# *****
def test_plain_target_detection():
    from info_gain_node import is_plain_target
    for t in ("bed", "Fire Extinguisher", "tv_monitor", "potted plant", "coffee-table"):
        assert is_plain_target(t), t
    for t in ("red chair", "chair near the window", "the bed", "small wooden table", "chair 2", "",
              "a b c d", "lamp on the desk"):
        assert not is_plain_target(t), t


# *****
# Date: 2026-11-26
# Editor: WangZX
# Remark: A scene-graph object query that is never answered must not block every later query
#         (run 20261126_144412: the node saw no object for the whole run).
# *****
def test_unanswered_object_query_is_resent():
    import json as _json
    import info_gain_node as ig
    cls = ig._node_class()
    n = object.__new__(cls)

    class Fut:
        def __init__(self): self.cbs, self.res = [], None
        def add_done_callback(self, cb): self.cbs.append(cb)
        def result(self): return self.res
        def answer(self, objs):
            self.res = types.SimpleNamespace(success=True, serialized_json=_json.dumps(objs))
            for cb in self.cbs:
                cb(self)

    sent, removed = [], []
    n.object_query = types.SimpleNamespace(service_is_ready=lambda: True,
                                           call_async=lambda req: sent.append(Fut()) or sent[-1],
                                           remove_pending_request=lambda f: removed.append(f))
    n.anchor_enabled, n.sem_context, n.object_generation = False, {}, 0
    n.object_query_period, n.object_query_timeout = 2.0, 10.0
    n.last_object_query, n.object_query_pending = 0.0, False
    n.object_query_future, n.object_query_count = None, None
    logs = []
    n.get_logger = lambda: types.SimpleNamespace(info=lambda m, **k: logs.append(m),
                                                 warn=lambda m, **k: logs.append(m))
    n.refresh_scene_objects()
    assert len(sent) == 1 and n.object_query_pending
    n.refresh_scene_objects()
    assert len(sent) == 1                                     # still waiting: no second query
    n.last_object_query -= 11.0                               # 11 s without an answer
    n.refresh_scene_objects()
    assert len(sent) == 2 and removed == [sent[0]] and any("re-sending" in m for m in logs)
    sent[0].answer([{"object_id": "stale"}])                  # late answer to the dropped query: ignored
    assert n.object_query_pending and "objects" not in n.sem_context
    sent[1].answer([{"object_id": "p1", "label": "pillow"}])
    assert not n.object_query_pending and n.sem_context["objects"][0]["object_id"] == "p1"
    assert any("scene-graph objects: 1" in m for m in logs)


# *****
# Date: 2026-11-27
# Editor: WangZX
# Remark: Evidence of a successful episode for the template write-back (info_gain_node.success_evidence).
# *****
def test_success_evidence_room_carrier_and_size():
    from info_gain import AnchorGain
    from info_gain_node import success_evidence

    def box(x0, y0, z0, x1, y1, z1):
        return {"x_min": x0, "y_min": y0, "z_min": z0, "x_max": x1, "y_max": y1, "z_max": z1}

    gain = AnchorGain(None, [], anchor_mode="region")
    gain.set_rooms({"room_3": "master bedroom", "room_4": "kitchen"},
                   {"room_3": [[0, 0], [4, 0], [4, 4], [0, 4]], "room_4": [[5, 0], [9, 0], [9, 4], [5, 4]]})
    pillow = {"object_id": "p", "label": "pillow", "room_id": "room_4", "bbox": box(1.0, 1.0, 0.55, 1.4, 1.3, 0.7)}
    bed = {"object_id": "b", "label": "bed", "bbox": box(0.5, 0.5, 0.0, 2.5, 2.5, 1.1)}
    ev = success_evidence(pillow, [bed, pillow], gain)
    assert ev["room_id"] == "room_3" and ev["room_type"] == "bedroom"     # polygon beats the stale room_id
    assert (ev["rel"], ev["carrier"], ev["supporter"]) == ("on", "bed", "b") and ev["size_class"] == "small"
    ev2 = success_evidence(pillow, [], None)                              # no rooms known, nothing under it
    assert ev2["room_type"] is None and ev2["carrier"] is None


# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: Executor hybrid: per-segment driver choice and the Nav2-failure hand-off to the grid planner.
# *****
def _hybrid(reachable=True, ready=True):
    c = _controller()
    c.task_executor = "hybrid"
    c.goal_tol = 0.3
    c.hybrid_key = c.hybrid_mode = None
    c.hybrid_primitive_seqs = set()
    c.topology_retry_targets, c.graph_goal_targets = [], set()
    c.target_found_sent = False
    c.planned_key = ("old", 0)
    stopped = []
    c.nav2_follower = types.SimpleNamespace(ready=lambda: ready, key=("prev", 0),
                                            sync=lambda active: stopped.append(active))
    c.reachable_on_map = lambda robot, target: reachable
    return c, stopped


def test_hybrid_driver_nav2_on_mapped_floor_primitive_beyond_it():
    c, stopped = _hybrid(reachable=True)
    assert c.choose_driver((5, 0), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "nav2" and not stopped
    c.reachable_on_map = lambda robot, target: False
    assert c.choose_driver((5, 0), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "nav2"          # fixed per segment
    assert c.choose_driver((5, 1), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "primitive"     # next segment re-decides
    assert stopped == [None] and c.planned_key is None                                  # old Nav2 goal cancelled


def test_hybrid_driver_primitive_for_graph_routes_and_nav2_down():
    c, _ = _hybrid(reachable=True)
    c.topology_retry_targets = [(3.0, 0.0)]
    assert c.choose_driver((6, 0), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "primitive"
    c, _ = _hybrid(reachable=True, ready=False)
    assert c.choose_driver((6, 0), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "primitive"
    c, _ = _hybrid(reachable=False, ready=False)
    assert c.choose_driver((6, 0), [0.1, 0.0, 0.0], (0.0, 0.0, 0.0)) == "nav2"          # scan in place


def test_hybrid_nav2_failure_hands_the_goto_to_the_grid_planner():
    c, _ = _hybrid(reachable=True)
    assert c.choose_driver((7, 0), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "nav2"
    c.planned_key = (7, 0)
    assert c.nav2_failed((6, 0), "status 6") is False                                    # stale segment
    assert c.nav2_failed((7, 0), "Nav2 NavigateToPose ended with status 6") is True
    assert c.hybrid_mode == "primitive" and c.planned_key is None and 7 in c.hybrid_primitive_seqs
    assert c.choose_driver((7, 1), [3.0, 0.0, 0.0], (0.0, 0.0, 0.0)) == "primitive"     # rest of this goto


def test_nav2_follower_failure_hook_suppresses_the_failed_report():
    import nav2_follower as nf
    for handled, expect in ((True, []), (False, ["failed"])):
        f = object.__new__(nf.Nav2Follower)
        sent = []
        f.key = f.action_key = (3, 0)
        f.handle, f.running, f.pending = None, True, None
        f.on_failure = lambda key, error, h=handled: h
        f.publish = lambda payload: sent.append(payload["result"])
        f.finish((3, 0), "Nav2 NavigateToPose ended with status 6")
        assert sent == expect and (f.key is None) == handled


# 2026-12-02 WangZX: pre-merge arrival rule (arrival_reobserve off) vs Sara's re-observation rule
def test_arrival_at_standoff_ends_the_task_without_a_new_detection():
    for reobserve, done in ((False, True), (True, False)):
        c = _controller()
        c.arrival_reobserve, c.goal_tol, c.target_found_sent = reobserve, 0.3, False
        c.observation_max_age = 20.0
        c.candidates = (1.0, {"matching_objects": [dict(BED, observation_stamp=1.0)]})
        c.object_approach = {"goal": (8.4, 0.5), "object": BED, "sent": 0.0, "seq": 4,
                             "started_at": 100.0, "confirmation_deadline": None}
        c.at_observed_object = lambda robot, box: True
        c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=200e9))
        actions = []
        c._http = lambda path, body=None, timeout=0.5: actions.append(path) or {"success": True}
        active = {"seq": 4, "phase": "scan", "target_ros": [8.4, 0.5, 0.0], "arrival_stamp": 150.0}
        assert c.object_step((8.45, 0.5, 0.0), active, {"last": {}}) is True
        assert (actions == ["/action?act=task_done"]) == done and c.target_found_sent == done


# *****
# Date: 2026-12-03
# Editor: WangZX
# Remark: Viewpoints need utility above the threshold; event-based give-up (no timer).
# *****
def test_viewpoints_below_the_threshold_are_not_picked():
    import exploration_controller_node as ec
    cands = [{"id": 9, "viewpoint": [2.0, 0.0], "reachable": True, "utility": 0.0, "source": "sampled_view"}]
    assert ec.choose_candidate(cands, [], 0.5, 0.0) is None
    assert ec.choose_candidate(cands, [], 0.5, 0.0, exempt_sources=ec.VIEWPOINT_SOURCES)["id"] == 9
    cands[0]["utility"] = 0.2
    assert ec.choose_candidate(cands, [], 0.5, 0.0)["id"] == 9


def _exhausted_controller(uses_nav2):
    c = _held_controller(hold_s=0.0)
    c.uses_nav2 = uses_nav2
    c.task_executor = "hybrid" if uses_nav2 else "primitive"
    c.candidates = (time.monotonic(), {"candidates": [
        {"id": 9, "viewpoint": [2.0, 0.0], "reachable": True, "utility": 0.0, "source": "sampled_view"}]})
    c.actions = []
    c._http = lambda path, body=None, timeout=0.5: c.actions.append(path) or {"success": True}
    c.try_backtrack_nav2 = lambda robot: c.actions.append("backtrack") or True
    c.send_goto = lambda robot, xy, cid, retrace=False: c.actions.append(("goto", cid)) or True
    return c


def test_give_up_needs_a_scan_here_then_aborts_at_once():
    c = _exhausted_controller(uses_nav2=False)
    c.auto_step((0.0, 0.0, 0.0))
    assert c.actions == [("goto", None)] and not c.gave_up                  # first: scan in place here
    c.goto_end = time.monotonic() - 1.0
    c.candidates = (time.monotonic(), c.candidates[1])                        # fresh ranking after the scan
    c.auto_step((0.0, 0.0, 0.0))
    assert c.actions[-1] == "/action?act=abort" and c.gave_up


def test_hybrid_give_up_waits_for_the_viewpoint_answer_and_skips_backtracks():
    c = _exhausted_controller(uses_nav2=True)
    c.nav2_idle_scan = (0.0, 0.0)                                             # already scanned here
    c.auto_step((0.0, 0.0, 0.0))
    assert not c.gave_up and c.nav2_fallback_request is not None             # viewpoint request sent
    c.candidates = (time.monotonic(), dict(c.candidates[1], viewpoint_request=c.nav2_fallback_request))
    c.auto_step((0.0, 0.0, 0.0))
    assert c.gave_up and "backtrack" not in c.actions and c.actions[-1] == "/action?act=abort"


def test_give_up_off_keeps_recovering():
    c = _exhausted_controller(uses_nav2=False)
    c.give_up_when_exhausted, c.nav2_idle_scan = False, (0.0, 0.0)
    c.auto_step((0.0, 0.0, 0.0))
    assert not c.gave_up and c.actions == [("goto", None)]


# 2026-12-03 WangZX: heading mode -- candidate gotos carry the best heading and the dwell
def test_goto_candidate_sends_heading_only_in_fov_mode():
    c = _controller()
    calls = []
    c.send_goto = lambda robot, xy, cid, retrace=False, yaw=None, dwell=None: calls.append((cid, yaw, dwell)) or True
    c.heading_dwell_frames = 6
    cand = {"id": 4, "viewpoint": [1.0, 2.0], "best_yaw": 1.5708}
    c.heading_mode = "fov"
    c.goto_candidate((0.0, 0.0, 0.0), cand)
    c.goto_candidate((0.0, 0.0, 0.0), {"id": 5, "viewpoint": [1.0, 2.0]})       # no heading: full scan
    c.heading_mode = "scan360"
    c.goto_candidate((0.0, 0.0, 0.0), cand)
    assert calls == [(4, 1.5708, 6), (5, None, None), (4, None, None)]


# 2026-12-15 WangZX: look-up frames requested by info_gain_node reach the feed's goto query
def test_goto_candidate_passes_look_up_frames_to_the_feed():
    import urllib.parse
    c = _controller()
    del c.send_goto                                     # the real one: it builds the feed's query
    sent = []
    c.heading_mode, c.heading_dwell_frames, c.goal_tol = "fov", 3, 0.3
    c.nav2_replacement = c.nav2_fallback_request = None
    c._http = lambda path: sent.append(path) or {"success": True}
    c.goto_candidate((0.0, 0.0, 0.0), {"id": 4, "viewpoint": [1.0, 2.0], "best_yaw": 0.5,
                                       "look_up_frames": 3, "look_up_deg": 10.0})
    c.goto_candidate((0.0, 0.0, 0.0), {"id": 5, "viewpoint": [1.0, 2.0], "best_yaw": 0.5})
    first = dict(urllib.parse.parse_qsl(sent[0].split("?", 1)[1]))
    second = dict(urllib.parse.parse_qsl(sent[1].split("?", 1)[1]))
    assert first["look_up"] == "3" and first["look_up_deg"] == "10.0" and first["amount"] == "3"
    assert "look_up" not in second and "look_up_deg" not in second


# 2026-12-03 WangZX: heading_preselect -- a ranking received during the dwell lets the next goto leave at once
def test_ranking_received_during_the_dwell_counts_as_fresh():
    for preselect, sent in ((True, True), (False, False)):
        c = _held_controller(hold_s=0.0)
        c.heading_preselect, c.heading_settle_s = preselect, 0.5
        now = time.monotonic()
        c.dwell_arrival, c.goto_end = now - 3.0, now                          # dwell ended just now
        c.candidates = (now - 1.0, {"candidates": CANDS})                     # computed during the dwell
        c.sent = []
        c.send_goto = lambda robot, xy, cid, retrace=False, yaw=None, dwell=None: c.sent.append(cid) or True
        c.auto_step((0.0, 0.0, 0.0))
        assert bool(c.sent) == sent


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: A target with no reachable frontier *now* is deferred (not given up): retried after the map grew /
#         the wait cap / when nothing else is left, given up for good after the last retry. With recovery on the
#         P3 L2 ladder target_unreachable runs defer_retry -> approach_other_side -> known_reachable and writes M_E.
# *****
def test_no_reachable_frontier_defers_instead_of_giving_up():
    c = _controller()
    assert c.target_blocked((0, 0, 0), BED, {}, "no reachable frontier toward it") is False
    assert "bed1" in c.object_deferred and "bed1" not in c.object_given_up
    assert c.pick_found({"target_found": True, "found_object": BED}) is None      # parked while deferred
    assert not c.target_ready("bed1")                                             # too early, map not grown
    c.object_deferred["bed1"]["t"] -= 200.0                                       # past unreachable_max_wait_s
    assert c.target_ready("bed1") and "bed1" not in c.object_deferred
    for _ in range(2):
        c.target_blocked((0, 0, 0), BED, {}, "no reachable frontier toward it")
        c.object_deferred.clear()
    assert c.object_defer_count["bed1"] == 3 and "bed1" not in c.object_given_up
    c.target_blocked((0, 0, 0), BED, {}, "no reachable frontier toward it")     # 4th time: given up for good
    assert "bed1" in c.object_given_up and "bed1" not in c.object_deferred


def test_exhausted_exploration_retries_deferred_targets_before_aborting():
    c = _controller()
    c.gave_up, c.uses_nav2 = False, False
    c.may_give_up = lambda: True
    c.scanned_here = lambda robot: True
    c._http = lambda path: {"success": True}
    c.target_blocked((0, 0, 0), BED, {}, "no reachable frontier toward it")
    assert c.give_up_if_exhausted((0, 0, 0), {}, True) is False                  # forced retry instead of abort
    assert c.target_ready("bed1")
    c.target_blocked((0, 0, 0), BED, {}, "no reachable frontier toward it")
    c.give_up_if_exhausted((0, 0, 0), {}, True)
    c.object_deferred["bed1"]["forced"] -= 20.0                                   # never offered again
    assert c.give_up_if_exhausted((0, 0, 0), {}, True) is True
    assert "bed1" in c.object_given_up and c.gave_up


def test_recovery_ladder_for_an_unreachable_target(tmp_path):
    import hylr_rectify as hr
    c = _controller()
    c.rect_on, c.recovery, c.rect_history = True, hr.recovery_params(), hr.RecoveryHistory()
    mem = hr.ExperienceMemory(tmp_path / "experience.json", c.recovery)
    c.rect_key = lambda event: [1.0, 0.0]
    c.rect_open_memory = lambda: mem
    c.mark_target = lambda *a, **k: None
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=0))
    payload = {"candidates": CANDS}
    # 1. defer_retry
    assert c.target_blocked((0, 0, 0), BED, payload, "no reachable frontier toward it") is False
    assert c.rect_target["action"] == "defer_retry" and "bed1" in c.object_deferred
    # 2. still blocked after the retry: defer_retry failed -> approach_other_side via F2 (3.5 m from the bed)
    c.object_deferred.clear()
    assert c.target_blocked((0, 0, 0), BED, payload, "no reachable frontier toward it") is True
    assert c.rect_target["action"] == "approach_other_side" and c.sent[-1] == ((6.0, 0.5), 2)
    assert c.object_pursuit["rect"] == "approach_other_side"
    # 3. the leg ended and a stand-off cell exists now: approach, the action succeeded
    c.try_approach = lambda robot, found: (8.5, 0.5)
    c.candidates = (time.monotonic(), payload)
    c.object_pursuit["sent"] -= 10
    assert c.pursuit_step((6.0, 0.5, 0), None, {}) is True and c.object_approach["goal"] == (8.5, 0.5)
    assert c.rect_target is None and c.rect_target_status["outcome"] == "success"
    by = {e["actions"][0]: (e["s"], e["n"]) for e in mem.entries}
    assert by == {"defer_retry": (0, 1), "approach_other_side": (1, 1)}


def test_recovery_ladder_exhausted_gives_up_for_good(tmp_path):
    import hylr_rectify as hr
    c = _controller()
    c.rect_on, c.recovery, c.rect_history = True, hr.recovery_params(), hr.RecoveryHistory()
    c.rect_key = lambda event: [1.0, 0.0]
    c.rect_open_memory = lambda: hr.ExperienceMemory(tmp_path / "experience.json", c.recovery)
    c.object_defer_count["bed1"] = 3                       # no retry left, no frontier near it, nothing reached
    assert c.target_blocked((0, 0, 0), BED, {"candidates": []}, "no reachable frontier toward it") is False
    assert "bed1" in c.object_given_up and c.rect_target_status["how"] == "exhausted"


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Run 20261215_121040 (chair): a sofa accepted as a group match was approached although a real chair
#         was accepted 0.4 s later. A same-label match now replaces an approached group match; the group judge
#         asks "is it a <target>, or another kind that only resembles one" and states the measured size.
# *****
def test_same_label_match_replaces_an_approached_group_match(monkeypatch):
    import numpy as np
    import exploration_controller_node as ec
    c = _controller()
    c.arrival_reobserve, c.goal_tol, c.target_found_sent, c.observation_max_age = True, 0.3, False, 20.0
    c.map = types.SimpleNamespace(data=[0] * 4)
    c.costmap = lambda: (np.zeros((2, 2)), None)
    c.pparams, c.object_standoff, c.fparams, c.object_attempts = {"robot_radius_m": 0.2}, 0.8, {}, {}
    monkeypatch.setattr(ec, "object_approach_goal",
                        lambda cost, grid, info, robot, bbox, *a: (bbox["x_min"] - 0.8, 0.5))
    c.follow_active_goal = lambda *a, **k: None
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=200e9))
    started = []
    c.start_approach = lambda robot, found, goal: started.append((found["object_id"], goal)) or True
    sofa = dict(BED, object_id="sofa1", label="sofa", confirm="group-yes")
    chair = {"object_id": "chair1", "label": "chair", "confirm": "evidence",
             "bbox": {"x_min": 3.0, "x_max": 3.5, "y_min": 0.0, "y_max": 0.5}}
    c.object_approach = {"goal": (8.2, 0.5), "object": sofa, "sent": 0.0, "seq": 4, "started_at": 100.0,
                         "confirmation_deadline": None}
    active = {"seq": 4, "phase": "travel", "target_ros": [8.2, 0.5, 0.0]}
    c.candidates = (1.0, {"matching_objects": [sofa]})
    assert c.object_step((5.0, 0.5, 0.0), active, {"last": {}}) is True and started == []   # keeps going
    c.candidates = (2.0, {"matching_objects": [chair, sofa]})
    assert c.object_step((5.0, 0.5, 0.0), active, {"last": {}}) is True
    assert started == [("chair1", (2.2, 0.5))]
    # a same-label approach is never replaced by another match
    started.clear()
    c.object_approach = dict(c.object_approach or {}, object=chair, goal=(2.2, 0.5), seq=5)
    c.candidates = (3.0, {"matching_objects": [chair, dict(chair, object_id="chair2")]})
    c.object_step((4.0, 0.5, 0.0), {"seq": 5, "phase": "travel", "target_ros": [2.2, 0.5, 0.0]}, {"last": {}})
    assert started == []


def test_group_judge_prompt_asks_for_the_kind_and_states_the_size():
    from info_gain_node import group_judge_prompt
    p = group_judge_prompt("sofa#1", "chair", ["seat"], (1.13, 2.46, 0.74))
    assert "reasonably" not in p and 'Is this object a "chair" (also known as: seat)?' in p
    assert "only resembles" in p and "only part of it" in p
    assert "about 2.46 x 1.13 x 0.74 m" in p and '"sofa"' in p
    assert "measured size" not in group_judge_prompt("sofa", "chair", [], None)


# *****
# Date: 2026-12-16
# Editor: WangZX
# Remark: Focus confirmation trigger: a verify-view goto publishes confirmation_view_stamp once, when the feed
#         reports it dwelling (phase scan) at that viewpoint; other gotos and travel phases publish nothing.
# *****
def _confirm_view_controller():
    import json as _json
    c = _controller()
    c.published = []
    c.pub_confirm_view = types.SimpleNamespace(publish=lambda m: c.published.append(_json.loads(m.data)))
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=123_500_000_000))
    c.heading_mode, c.heading_dwell_frames, c.confirm_view_xy = "fov", 3, None
    return c


def test_verify_view_publishes_confirmation_stamp_once_at_its_dwell():
    c = _confirm_view_controller()
    c.send_goto = lambda robot, xy, cid, **kw: True
    assert c.goto_candidate((0.0, 0.0, 0.0), {"id": "V0", "viewpoint": [2.0, 1.0], "best_yaw": 0.5,
                                               "rectify": "verify"})
    assert c.confirm_view_check({"phase": "travel", "target_ros": [2.0, 1.0, 0.0]}) is False
    assert c.confirm_view_check({"phase": "scan", "target_ros": [5.0, 1.0, 0.0]}) is False
    assert c.confirm_view_check({"phase": "scan", "target_ros": [2.0, 1.0, 0.0]}) is True
    assert len(c.published) == 1 and c.published[0]["source"] == "verify_view"
    assert c.published[0]["confirmation_view_stamp"] == pytest.approx(123.5)
    assert c.published[0]["viewpoint"] == [2.0, 1.0]
    assert c.confirm_view_check({"phase": "scan", "target_ros": [2.0, 1.0, 0.0]}) is False
    assert len(c.published) == 1


def test_ordinary_heading_goto_requests_no_confirmation_view():
    c = _confirm_view_controller()
    c.send_goto = lambda robot, xy, cid, **kw: True
    c.goto_candidate((0.0, 0.0, 0.0), {"id": 4, "viewpoint": [2.0, 1.0], "best_yaw": 0.5})
    assert c.confirm_view_check({"phase": "scan", "target_ros": [2.0, 1.0, 0.0]}) is False
    assert c.published == []


# *****
# Date: 2026-12-16
# Editor: WangZX
# Remark: Observe wait (task.objectnav.observe_wait): the robot stays at a stop until perception is idle with a
#         frame examined after the stop, and, when that published detections, until the ranking includes them
#         with no target confirmation pending; each stage times out; no perception status disables it.
# *****
def _observe_controller(ros_now=100.0):
    c = _controller()
    c.observe_on, c.observe_timeout_s, c.observe_graph_timeout_s = True, 150.0, 30.0
    c.observe, c.perception_status = None, None
    c.logged = []
    c.get_logger = lambda: types.SimpleNamespace(info=lambda m, **k: c.logged.append(m),
                                                 warn=lambda m, **k: c.logged.append(m))
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=int(ros_now * 1e9)))
    return c


def _status(c, **kw):
    c.perception_status = dict({"checked_stamp": 101.0, "idle": True, "busy": False, "queue_depth": 0,
                                "published_stamp": 90.0}, **kw, _rx=time.monotonic())


def test_observe_waits_for_perception_then_leaves_when_nothing_new_was_detected():
    c = _observe_controller()
    _status(c, idle=False, busy=True, queue_depth=1)
    c.observe_arm((1.0, 2.0, 0.0))
    assert c.observe["pub0"] == 90.0
    assert c.observe_step() is True and c.state["phase"] == "observing"
    _status(c, checked_stamp=99.0)                     # idle, but nothing examined after the stop yet
    assert c.observe_step() is True
    _status(c)                                         # idle, frame after the stop, same published batch
    assert c.observe_step() is False and c.observe is None
    assert "no new detections" in c.logged[-1]


def test_observe_follows_new_detections_into_the_ranking():
    c = _observe_controller()
    _status(c)
    c.observe_arm((1.0, 2.0, 0.0))
    _status(c, published_stamp=101.5)
    assert c.observe_step() is True and c.observe["stage"] == "graph" and c.observe["need"] == 101.5
    c.candidates = (time.monotonic() + 1.0, {"graph_processed_stamp": 95.0, "target_confirm_pending": 0})
    assert c.observe_step() is True                    # ranking older than the batch
    c.candidates = (time.monotonic() + 1.0, {"graph_processed_stamp": 101.5, "target_confirm_pending": 1})
    assert c.observe_step() is True                    # a target confirmation still pending
    c.candidates = (time.monotonic() + 1.0, {"graph_processed_stamp": 101.5, "target_confirm_pending": 0})
    assert c.observe_step() is False and c.observe is None
    assert "ranking includes the detections" in c.logged[-1]


def test_observe_stages_time_out():
    c = _observe_controller()
    _status(c, idle=False, busy=True)
    c.observe_arm(None)
    c.observe["t0"] -= 151.0
    assert c.observe_step() is False and "timeout" in c.logged[-1]
    _status(c)
    c.observe_arm(None)
    _status(c, published_stamp=101.5)
    assert c.observe_step() is True
    c.observe["t_idle"] -= 31.0
    assert c.observe_step() is False and "timeout" in c.logged[-1]


def test_observe_is_disabled_without_a_perception_status():
    c = _observe_controller()
    c.observe_arm(None)
    assert c.observe_step() is True
    c.observe["t0"] -= 6.0
    assert c.observe_step() is False and c.observe_on is False and c.observe is None
    c.observe_on = False
    c.observe_arm(None)
    assert c.observe is None


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: STOP position consistency: an approach to a near match beside a same-label object given up as
#         unreachable stores why the pre-STOP check must run and faces the object at the stand-off.
# *****
def test_approach_to_a_suspect_near_match_requests_the_pre_stop_check():
    c = _controller()
    c.pre_stop_confirm, c.pre_stop_consistency = True, True
    c.pre_stop_near_robot_m, c.pre_stop_unreachable_radius_m = 0.6, 2.5
    c.mark_target = lambda *a, **k: None
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=0))
    yaws = []
    c.send_goto = lambda robot, xy, cid, **k: yaws.append(k.get("yaw")) or True
    mirror = {"object_id": "m5", "label": "mirror",
              "bbox": {"x_min": -5.4, "x_max": -5.0, "y_min": 9.2, "y_max": 9.6}}
    assert c.start_approach((-6.4, 9.4, 0), mirror, (-5.8, 9.4))
    assert c.object_approach["verify"] is None and yaws[-1] is None          # 1.2 m away, nothing given up
    c.given_up_objects["m2"] = {"object_id": "m2", "label": "mirror", "xyz": [-3.7, 9.0, 1.0]}
    assert c.start_approach((-6.4, 9.4, 0), mirror, (-5.8, 9.4))
    assert "given up as unreachable" in c.object_approach["verify"]
    assert abs(yaws[-1]) < 1e-6                                              # facing +x, toward the box
    assert c.needs_pre_stop(c.object_approach)


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: Region-level give-up: a match with no reachable stand-off beside a same-label object given up (or
#         deferred) as unreachable shares its fate instead of running its own pursuit and P3 ladder; a match
#         with a stand-off is still approached; other labels and far matches are pursued as before.
# *****
def _region(monkeypatch, standoff):
    import numpy as np
    import exploration_controller_node as ec
    c = _controller()
    c.unreachable_region_m, c.goal_tol = 1.5, 0.3
    c.map = types.SimpleNamespace(data=[0] * 4)
    c.costmap = lambda: (np.zeros((2, 2)), None)
    c.pparams, c.object_standoff, c.fparams, c.object_attempts = {"robot_radius_m": 0.2}, 0.8, {}, {}
    monkeypatch.setattr(ec, "object_approach_goal", lambda *a: standoff)
    c.started = []
    c.start_approach = lambda robot, found, goal: c.started.append(found["object_id"]) or True
    c.pursued = []
    c.start_pursuit = lambda robot, found, payload: c.pursued.append(found["object_id"]) or True
    c.given_up_objects["m1"] = {"object_id": "m1", "label": "mirror", "xyz": [-3.72, 9.18, 1.0]}
    c.object_given_up.add("m1")
    return c


def _mirror(oid, x, y, label="mirror"):
    return {"object_id": oid, "label": label, "bbox": {"x_min": x - 0.2, "x_max": x + 0.2,
                                                       "y_min": y - 0.2, "y_max": y + 0.2}}


def test_fragment_of_an_unreachable_object_is_given_up_at_once(monkeypatch):
    c = _region(monkeypatch, None)
    frag, far = _mirror("m2", -3.70, 9.01), _mirror("m3", 1.0, 0.2)
    c.candidates = (1.0, {"matching_objects": [frag, far]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is True
    assert "m2" in c.object_given_up and "same region" in c.state["message"]
    assert c.pursued == ["m3"] and c.sent == []                        # the far mirror is pursued
    assert set(c.given_up_objects) == {"m1", "m2"}


def test_only_fragments_left_means_no_pursuit(monkeypatch):
    c = _region(monkeypatch, None)
    c.candidates = (1.0, {"matching_objects": [_mirror("m2", -3.70, 9.01), _mirror("m4", -3.93, 9.48)]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is False
    assert {"m2", "m4"} <= c.object_given_up and c.pursued == []


def test_fragment_with_a_reachable_stand_off_is_still_approached(monkeypatch):
    c = _region(monkeypatch, (-4.5, 9.1))
    c.candidates = (1.0, {"matching_objects": [_mirror("m2", -3.70, 9.01)]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is True
    assert c.started == ["m2"] and "m2" not in c.object_given_up


def test_other_labels_and_the_switch_off_are_not_affected(monkeypatch):
    c = _region(monkeypatch, None)
    c.candidates = (1.0, {"matching_objects": [_mirror("s1", -3.70, 9.01, label="sink")]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is True and c.pursued == ["s1"]
    c = _region(monkeypatch, None)
    c.unreachable_region_m = 0.0
    c.candidates = (1.0, {"matching_objects": [_mirror("m2", -3.70, 9.01)]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is True and c.pursued == ["m2"]


def test_fragment_of_a_deferred_object_joins_its_deferral(monkeypatch):
    c = _region(monkeypatch, None)
    c.given_up_objects.clear()
    c.object_given_up.clear()
    c.object_deferred["m1"] = {"object": _mirror("m1", -3.72, 9.18), "t": 50.0, "area": 12.0,
                               "why": "no reachable frontier toward it", "forced": None}
    c.object_defer_count["m1"] = 2
    c.candidates = (1.0, {"matching_objects": [_mirror("m2", -3.70, 9.01)]})
    assert c.object_step((-5.6, 9.5, 0.0), None, {"last": {}}) is False
    d = c.object_deferred["m2"]
    assert d["t"] == 50.0 and d["area"] == 12.0 and d["object"]["object_id"] == "m2"
    assert "same region" in d["why"] and c.object_defer_count["m2"] == 2 and c.pursued == []
