#!/usr/bin/env python3
# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: Exploration controller for unknown-scene tasks. (1) Plans every travelling goto of executor
#         "primitive" on the rtabmap grid with the clearance-aware grid_planner and posts the path to the feed.
#         (2) In auto mode, sends a goto to the best information-gain candidate whenever the robot is idle.
#         (3) Publishes its state for the BEV status line. Manual commands from the GUI switch the feed's
#         auto_mode off, and the controller then only plans.
# *****
"""Exploration controller node.

Subscribes : /rtabmap/map (TRANSIENT_LOCAL + RELIABLE), /exploration/candidates (JSON), TF <world> <- <base>
HTTP       : GET  <feed>/revisit_status   auto_mode, the active goto (seq, phase, target), last outcome
             POST <feed>/goto_path        {seq, points [[x, y], ...]} or {seq, error}
             GET  <feed>/action?act=goto  auto-mode goto to the chosen candidate
Publishes  : /exploration/status  std_msgs/String JSON
                 {stamp, auto, phase, target, candidate_id, path_len_m, plan_ms, last_outcome, message}

Never exits on its own (a required launch component that exits shuts the run down); idle in Building mode.
"""

import json
import math
import os
import sys
import time
import traceback
import urllib.parse
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from frontier_extractor import GridInfo, cells_to_world, world_to_cell
from grid_planner import build_costmap, plan_partial, plan_path, planner_params
from info_gain import OBJECT_NAV_OBSERVATION_MAX_AGE_S
from rtabmap_topology import route as rtabmap_graph_route, snapshot_from_msg

STATUS_TOPIC = "/exploration/status"
CANDIDATES_TOPIC = "/exploration/candidates"
NAV2_RETARGET_INTERVAL_S = 8.0
NAV2_RETARGET_STABLE_S = 3.0


def _load_cfg():
    try:
        from config import CFG
        return CFG
    except Exception:
        return {}


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def feed_url(cfg):
    """Same resolution as graph_api_bridge.FEED_HOST."""
    svc = (cfg.get("services") or {}) if isinstance(cfg, dict) else {}
    return os.environ.get("FEED_HOST") or f"http://{svc.get('feed_host', '127.0.0.1')}:{svc.get('feed_port', 7790)}"


# *****
# Date: 2026-12-03
# Editor: WangZX
# Remark: exempt_sources: candidate sources picked even at or below min_utility. Sara's version always exempted
#         the viewpoints (pose_graph_view / sampled_view), so after the frontiers ran out the robot visited every
#         sampled viewpoint of the explored rooms, gain or not, and each pick restarted the give-up wait. The
#         controller now passes them only when exploration.auto.viewpoints_need_utility is false.
# *****
VIEWPOINT_SOURCES = frozenset({"pose_graph_view", "sampled_view"})


def choose_candidate(candidates, blacklist, radius_m, min_utility=0.0, require_reachable=False,
                     exempt_sources=()):
    """Prefer reachable candidates, then the router's order, then combined geometric/semantic utility.

    2026-12-10 WangZX: lifecycle P2 -- when info_gain_node publishes route_rank (route mode "rpt"), the greedy
    "highest utility first" re-sort would undo the route ordering, so route_rank wins among reachable
    candidates. Candidates without it (route off, or not in the planned vertex set) fall back to utility.
    """
    ranked = sorted(candidates or [], key=lambda c: (
        not bool(c.get("reachable", False)),
        float(c["route_rank"]) if c.get("route_rank") is not None else float("inf"),
        -float(c.get("utility", 0.0))))
    for c in ranked:
        if require_reachable and not c.get("reachable"):
            continue
        if float(c.get("utility", 0.0)) <= min_utility and c.get("source") not in exempt_sources:
            continue
        vp = c.get("viewpoint") or []
        if len(vp) < 2:
            continue
        if any(math.hypot(vp[0] - b[0], vp[1] - b[1]) <= radius_m for b in blacklist):
            continue
        return c
    return None


def replacement_candidate(candidates, active_xy, blacklist, radius_m, goal_tol, min_utility,
                          hysteresis=0.9):
    """Choose a materially better destination using map coordinates across rankings.

    2026-12-10 WangZX: lifecycle P2 -- with an expected route cost (xi_first) the switch test is the same one
    the router uses: change course only if the new route is at least `hysteresis` cheaper. Without xi_first
    the pre-P2 utility rule (strictly 10% better) stays in force.
    """
    best = choose_candidate(candidates, blacklist, radius_m, min_utility)
    if (best is None or not best.get("reachable")
            or math.dist(best["viewpoint"][:2], active_xy) <= max(radius_m, goal_tol)):
        return None
    nearby = [candidate for candidate in candidates if len(candidate.get("viewpoint") or []) >= 2
              and math.dist(candidate["viewpoint"][:2], active_xy) <= goal_tol]
    if not nearby:
        return best
    current = min(nearby, key=lambda candidate: math.dist(candidate["viewpoint"][:2], active_xy))
    if bool(best.get("reachable")) != bool(current.get("reachable")):
        return best if best.get("reachable") else None
    best_xi, current_xi = best.get("xi_first"), current.get("xi_first")
    if best_xi is not None and current_xi is not None:
        from hylr_route import should_switch
        return best if should_switch(current_xi, best_xi, hysteresis) else None
    utility = float(current.get("utility", 0.0))
    return best if float(best.get("utility", 0.0)) > utility + 0.1 * abs(utility) else None


def backtrack_viewpoint(visited, robot_xy, skipped, radius_m, goal_tol=0.3):
    """Pick a recent pose on the actual trajectory, separated from failed recovery goals."""
    nearby = None
    for xy in reversed(visited):
        distance = math.dist(robot_xy, xy)
        if distance <= goal_tol or any(math.dist(xy, point) <= radius_m for point in skipped):
            continue
        if distance >= max(1.0, 2.0 * radius_m):
            return xy
        if nearby is None:
            nearby = xy
    return nearby


def object_clearance(x, y, box):
    dx = np.maximum(np.maximum(box["x_min"] - x, x - box["x_max"]), 0)
    dy = np.maximum(np.maximum(box["y_min"] - y, y - box["y_max"]), 0)
    return np.hypot(dx, dy)


def object_costmap(cost, info, box, radius):
    rows, cols = np.ogrid[:cost.shape[0], :cost.shape[1]]
    x, y = cells_to_world(rows, cols, info)
    distance = object_clearance(x, y, box)
    return np.where(distance <= radius, np.inf, cost), distance


def clear_to_object(grid, info, xy, box, occ_thresh):
    # Trace to the nearest surface. The cell containing the surface may be occupied by the object.
    edge = [np.clip(xy[i], box[a + "_min"], box[a + "_max"]) for i, a in enumerate("xy")]
    cells = max(1, math.ceil(math.dist(xy, edge) / (info.resolution * 0.5)))
    end = world_to_cell(*edge, info)
    for i in range(cells):
        t = i / cells
        r, c = world_to_cell(xy[0] + t * (edge[0] - xy[0]), xy[1] + t * (edge[1] - xy[1]), info)
        if not (0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]):
            return False
        if (r, c) != end and grid[r, c] >= occ_thresh:
            return False
    return True


def object_approach_goal(cost, grid, info, robot, box, radius, stand_off, excluded, tol, frontier):
    cost, distance = object_costmap(cost, info, box, radius)
    r, c = world_to_cell(*robot[:2], info)
    reachable = np.isfinite(cost).astype(np.uint8)
    if not (0 <= r < cost.shape[0] and 0 <= c < cost.shape[1] and reachable[r, c]):
        return None
    cv2.floodFill(reachable, None, (c, r), 2, flags=8)
    candidates = ((reachable == 2) & (grid >= 0) & (grid <= frontier.get("free_thresh", 25))
                  & (distance <= stand_off))
    rr, cc = np.nonzero(candidates)
    xs, ys = cells_to_world(rr, cc, info)
    for idx in np.argsort(np.hypot(xs - robot[0], ys - robot[1])):
        xy = (float(xs[idx]), float(ys[idx]))
        if any(math.dist(xy, old) <= tol for old in excluded):
            continue
        if clear_to_object(grid, info, xy, box, frontier.get("occ_thresh", 65)):
            return xy
    return None


def _node_class():
    from nav_msgs.msg import OccupancyGrid
    from rtabmap_msgs.msg import MapGraph
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.time import Time
    from std_msgs.msg import String
    from tf2_ros import Buffer, TransformException, TransformListener

    class ExplorationController(Node):
        def __init__(self):
            super().__init__("exploration_controller_node")
            cfg = _load_cfg()
            task = cfg.get("task") or {}
            self.task_mode = str(task.get("mode") or "Building")
            # Named task_executor: rclpy.Node already has an `executor` property (assigning it raises).
            self.task_executor = str(task.get("executor") or "hybrid")
            # *****
            # Date: 2026-12-02
            # Editor: WangZX
            # Remark: Executor "hybrid" (default) fuses Sara's Nav2 driving with the grid planner of executor
            #         "primitive". Candidate choice is primitive's (a frontier not yet reachable through mapped
            #         free space is still chosen, its utility already scaled by unreachable_factor), and each goto
            #         segment picks its driver: Nav2 when the goal is reachable on the mapped floor, else the grid
            #         planner, whose partial path drives to the edge of mapped space, rescans there and replans
            #         (the "try"). A Nav2 failure (status 6) hands the same goto to the grid planner instead of
            #         ending it. Executor "nav2" alone skipped every unmapped-side frontier and fell back to
            #         sampled viewpoints inside the explored rooms.
            # *****
            self.uses_nav2 = self.task_executor in ("nav2", "hybrid")
            self.hybrid_key = None            # (seq, segment) whose driver was chosen
            self.hybrid_mode = None           # "nav2" | "primitive" for hybrid_key
            self.hybrid_primitive_seqs = set()  # gotos whose Nav2 attempt failed: grid planner from then on
            self.known_cost, self.known_info, self.known_key = None, None, None
            ecfg = cfg.get("exploration") or {}
            acfg = ecfg.get("auto") or {}
            # 2026-12-10 WangZX: lifecycle P2 -- switch course only if the new route is this much cheaper
            self.route_hysteresis = float(((cfg.get("task") or {}).get("objectnav") or {}).get(
                "route", {}).get("hysteresis", 0.9))
            self.pparams = planner_params(ecfg.get("planner") or {})
            self.fparams = dict(ecfg.get("frontier") or {})
            self.replan_period = float((ecfg.get("planner") or {}).get("replan_period_s", 1.0))
            tcfg = ecfg.get("planner") or {}
            self.topology_enabled = bool(tcfg.get("topology_enabled", True))
            self.topology_topic = str(tcfg.get("topology_topic", "/rtabmap/mapGraph"))
            self.topology_start_snap_m = float(tcfg.get("topology_start_snap_m", 1.0))
            self.topology_goal_snap_m = float(tcfg.get("topology_goal_snap_m", 0.8))
            self.max_duration_s = max(0.0, float(task.get("max_duration_s", 1800.0)))
            self.poll_period = 1.0 / max(0.5, float(acfg.get("poll_hz", 5.0)))
            self.max_failures = int(acfg.get("max_failures", 2))
            self.blacklist_radius = float(acfg.get("blacklist_radius_m", 0.5))
            self.goal_tol = float(acfg.get("goal_tol_m", 0.3))
            self.candidate_wait_s = float(acfg.get("candidate_wait_s", 8.0))
            self.min_candidate_utility = float(acfg.get("min_candidate_utility", 0.0))
            # *****
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Nav2 cool-down (exploration.auto.nav2_*): after nav2_fail_count goals that failed within
            #         nav2_fail_fast_s of being sent, inside nav2_fail_window_s, every segment drives with the
            #         grid planner for nav2_cooldown_s. 0 = off (behaviour before 2026-12-10).
            # *****
            self.nav2_fail_fast_s = float(acfg.get("nav2_fail_fast_s", 0.5))
            self.nav2_fail_window_s = float(acfg.get("nav2_fail_window_s", 60.0))
            self.nav2_fail_count = int(acfg.get("nav2_fail_count", 3))
            self.nav2_cooldown_s = float(acfg.get("nav2_cooldown_s", 60.0))
            self.nav2_fail_times = []             # monotonic times of instant Nav2 failures inside the window
            self.nav2_cooldown_until = 0.0
            self.nav2_goal_sent = 0.0
            self.world = (cfg.get("tf") or {}).get("world_frame", "map")
            bev = cfg.get("bev") or {}
            self.base = bev.get("base_frame", "base_link")
            self.map_topic = bev.get("map_topic", "/rtabmap/map")
            self.feed = feed_url(cfg)
            self.active = self.task_mode != "Building"
            self.task_started = time.monotonic()
            if not self.active:
                self.get_logger().info(f"exploration controller idle (task={self.task_mode})")
                return
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.pub_status = self.create_publisher(String, STATUS_TOPIC, latched)
            # *****
            # Date: 2026-12-16
            # Editor: WangZX
            # Remark: Focus confirmation trigger. When a verify view (info_gain_node candidate V0, rectify
            #         "verify") reaches its heading dwell, the robot faces the object: publish
            #         {"confirmation_view_stamp": now} so perception_2 moves the next frame to the head of its
            #         queue and (Boxer) asks a target-focused VLM in parallel. Own topic, not
            #         /habitat/scan_complete, because object_manager_6 starts a merge pass on every message there.
            # *****
            self.pub_confirm_view = self.create_publisher(
                String, os.environ.get("CONFIRMATION_VIEW_TOPIC", "/objectnav/confirmation_view"), 10)
            self.confirm_view_xy = None       # viewpoint of the verify goto in flight, until its dwell is seen
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
            self.map = None
            self.cost = None
            self.cost_key = None
            self.cost_info = None
            self.candidates = None            # (receive time, payload)
            self.rtabmap_graph = None
            self.target_found_sent = False
            self.object_approach = None
            self.object_attempts = {}
            self.checked_match = None
            self.object_standoff = float((task.get("objectnav") or {}).get("approach_distance_m", 0.6))
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: A target found in the scene graph but not reachable yet (no free stand-off cell, e.g. seen
            #         through a doorway into unmapped space) is pursued: goto the reachable frontier nearest to it
            #         until an approach goal exists; after max_pursuits frontiers without one the object is given
            #         up and the next match (or the normal search) takes over. Before, the controller silently went
            #         back to the frontier search while the BEV already showed the target.
            # *****
            self.object_pursuit = None
            self.object_given_up = set()
            # 2026-12-10 WangZX: lifecycle P1 -- the position of every given-up object, for the reject set
            self.given_up_objects = {}
            self.max_pursuits = int((task.get("objectnav") or {}).get("max_pursuits", 3))
            # *****
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: A found target that is not reachable *right now* (no stand-off cell and no frontier closer
            #         to it, typically because the area around it is not mapped yet) is deferred, not given up:
            #         it is retried once unreachable_retry_s passed and the mapped area grew by
            #         unreachable_map_growth_m2 (at once when nothing else is left to explore, at the latest after
            #         unreachable_max_wait_s), at most unreachable_max_retries times, then given up for good.
            #         "Not reachable after max_pursuits frontiers" stays permanent. With recovery on, the P3 L2
            #         ladder target_unreachable (defer_retry -> approach_other_side -> known_reachable) drives it
            #         and writes M_E. Before: the first "no reachable frontier toward it" dropped the target for
            #         good and info_gain rejected it (hm3d_00821: the real picture was dropped after 40 s).
            # *****
            on_cfg = task.get("objectnav") or {}
            self.unreachable_retry_s = float(on_cfg.get("unreachable_retry_s", 45.0))
            self.unreachable_growth_m2 = float(on_cfg.get("unreachable_map_growth_m2", 2.0))
            self.unreachable_max_retries = int(on_cfg.get("unreachable_max_retries", 3))
            self.unreachable_max_wait_s = float(on_cfg.get("unreachable_max_wait_s", 180.0))
            self.other_side_radius_m = float(on_cfg.get("unreachable_other_side_m", 4.0))
            # *****
            # Date: 2026-12-18
            # Editor: WangZX
            # Remark: Region-level give-up (unreachable_region_m, 0 = off). The scene graph often splits one object
            #         that cannot be reached into several instances; each used to get its own direct leg, frontier
            #         pursuit and P3 ladder before being dropped (hm3d_00880 ep 3003: four mirror fragments behind a
            #         wall, 357 of 500 actions; hm3d_00847 ep 3040: rug fragments). A match with no reachable
            #         stand-off whose centre lies within unreachable_region_m of a same-label object given up as
            #         unreachable is given up at once; one near a same-label deferred object joins that deferral
            #         (same retry time and retry count). A match WITH a reachable stand-off is still approached.
            # *****
            self.unreachable_region_m = float(on_cfg.get("unreachable_region_m", 1.5))
            self.object_deferred = {}             # object id -> {"object", "t", "area", "why", "forced"}
            self.object_defer_count = {}          # object id -> deferrals so far
            self.rect_target = None               # P3 L2 target_unreachable action in flight
            self.rect_target_status = None
            # *****
            # Date: 2026-11-26
            # Editor: WangZX
            # Remark: direct_pursuit (default on): a confirmed target with no mapped stand-off cell yet is first
            #         pursued DIRECTLY (goto the stand-off point on the robot's side of its box; the planner drives
            #         the partial path through known space and replans as the map fills in) instead of via the
            #         frontier nearest to it. A direct leg that brings the robot >= direct_min_progress_m closer
            #         does not use up a pursuit try; one that does not switches the pursuit to frontiers.
            # *****
            self.direct_pursuit = bool((task.get("objectnav") or {}).get("direct_pursuit", True))
            self.direct_min_progress = float((task.get("objectnav") or {}).get("direct_min_progress_m", 0.5))
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: With the anchor cache on, the first frontier after the initial scan waits for the anchor
            #         initialisation (mode L sends Prompt B only after that scan) for at most anchor.hold_s, so
            #         the first decision uses the anchor prior instead of the LOST fallback. 0 = do not wait.
            # *****
            objectnav = task.get("objectnav") or {}
            anchor_cfg = objectnav.get("anchor") or {}
            self.anchor_hold_s = (float(anchor_cfg.get("hold_s", 60.0))
                                  if self.task_mode == "ObjectNav" and anchor_cfg.get("enabled", False)
                                  and objectnav.get("target") else 0.0)
            self.anchor_hold_t0 = None        # when the hold began (None = not yet / over)
            self.anchor_hold_done = self.anchor_hold_s <= 0.0
            # *****
            # Date: 2026-12-01
            # Editor: WangZX
            # Remark: ObjectNav ends itself when the ranking has nothing reachable left (give_up_after_s), instead
            #         of sitting until task.max_duration_s. `empty_since` is the first tick of that condition and
            #         `gave_up` makes the abort request happen once.
            # *****
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: The give-up is now event-based, no timer (give_up_after_s retired): ObjectNav aborts as soon
            #         as a ranking computed after the last goto ended -- and, under nav2 / hybrid, after the
            #         controller's viewpoint request was answered -- offers nothing selectable while the robot has
            #         already scanned in place at this spot. Before, any pick restarted a 60 s wait and the
            #         recovery (three backtracks, scans) ran first. give_up_when_exhausted false = never give up.
            # *****
            self.give_up_when_exhausted = bool(objectnav.get("give_up_when_exhausted", True))
            self.gave_up = False
            self.viewpoints_need_utility = bool(acfg.get("viewpoints_need_utility", True))   # 2026-12-03
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: ObjectNav heading mode: a candidate goto carries the candidate's best_yaw; the feed turns
            #         to it on arrival and holds still for heading_dwell_frames instead of scanning 360 deg. The
            #         initial scan, scans in place, recovery and object approaches keep the full scan.
            # *****
            self.heading_mode = (str(objectnav.get("heading_mode") or "fov")
                                 if self.task_mode == "ObjectNav" else "scan360")
            self.heading_dwell_frames = max(1, int(objectnav.get("heading_dwell_frames", 3)))   # 2026-12-14 WangZX
            # *****
            # Date: 2026-12-16
            # Editor: WangZX
            # Remark: Observe wait (task.objectnav.observe_wait). After a goto ends the robot stays where it is until
            #         perception has processed every frame captured up to the stop (/perception/status idle, a frame
            #         examined after the stop) and, if that published detections, until the ranking includes that
            #         batch with no target confirmation pending. A stop costs no OVON action, so the wait trades
            #         wall-clock time for frames that were otherwise dropped unseen. Each stage has a timeout.
            # *****
            observe_cfg = objectnav.get("observe_wait") or {}
            self.observe_on = self.task_mode == "ObjectNav" and bool(observe_cfg.get("enabled", False))
            self.observe_timeout_s = float(observe_cfg.get("timeout_s", 150.0))
            self.observe_graph_timeout_s = float(observe_cfg.get("graph_timeout_s", 30.0))
            self.observe = None
            self.perception_status = None
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: heading_preselect: after a heading goto, a ranking received heading_settle_s after the robot
            #         arrived counts as fresh, so the next goto leaves as soon as the dwell ends. Before, the
            #         controller waited for a ranking computed after the dwell: 1-3 s standing still per stop.
            # *****
            self.heading_preselect = bool(objectnav.get("heading_preselect", True))
            self.heading_settle_s = float(objectnav.get("heading_settle_s", 0.5))
            self.dwell_goto = False           # the goto in flight is a heading goto (turn + dwell)
            self.dwell_arrival = None         # monotonic time the robot reached it
            # 2026-12-02 WangZX: from Sara (fbdb3d0), detection freshness for the found decision
            self.observation_max_age = float(objectnav.get(
                "observation_max_age_s", OBJECT_NAV_OBSERVATION_MAX_AGE_S))
            # *****
            # Date: 2026-12-02
            # Editor: WangZX
            # Remark: arrival_reobserve (default off). Off = the pre-merge rule: the match was already accepted
            #         (similarity thresholds + VLM confirmation), so arriving at the stand-off (goal tolerance,
            #         clearance band, clear line to the box) ends the task. On = Sara's rule: a detection captured
            #         after the approach started must arrive within observation_max_age_s. With a ~20 s remote VLM
            #         per perception cycle that detection almost never comes in time, and the robot cycled stand-off
            #         goals beside a sofa it had reached (00813, 2026-12-02).
            # *****
            self.arrival_reobserve = bool(objectnav.get("arrival_reobserve", False))
            td_cfg = objectnav.get("task_driven_3dsg") or {}
            self.pre_stop_confirm = (
                self.task_mode == "ObjectNav"
                and bool(td_cfg.get("enabled", False))
                and bool(td_cfg.get("pre_stop_confirm", True))
            )
            self.pre_stop_min_approach_m = float(td_cfg.get("pre_stop_min_approach_m", 2.0))
            # *****
            # Date: 2026-12-18
            # Editor: WangZX
            # Remark: The pre-STOP check uses Sara's confirmation view: request a view frame on
            #         CONFIRMATION_VIEW_TOPIC (source pre_stop, request_id) and wait for perception's target-focused
            #         verdict on CONFIRMATION_RESULT_TOPIC. No verdict within pre_stop_timeout_s, or a VLM error,
            #         allows the STOP (fail-open, as the old live-frame check). A "yes" whose accepted boxes all lie
            #         farther than pre_stop_match_margin_m from the approached object is another instance -> reject.
            # *****
            self.pre_stop_timeout_s = float(td_cfg.get("pre_stop_timeout_s", 60.0))
            self.pre_stop_match_margin_m = float(td_cfg.get("pre_stop_match_margin_m", 1.0))
            # *****
            # Date: 2026-12-18
            # Editor: WangZX
            # Remark: STOP position consistency (pre_stop_consistency, default on). The confirmation view before
            #         STOP also runs for a near detection (closer than pre_stop_min_approach_m) whose position is
            #         suspect: its box centre lay within pre_stop_near_robot_m of the robot when the approach
            #         started (a box on top of the robot is a lifting error), or a same-label object that was given
            #         up or deferred as unreachable lies within pre_stop_unreachable_radius_m of it (a mislocalized
            #         fragment of the object that cannot be reached). hm3d_00880 ep 3003: the mirror behind a wall
            #         was given up as unreachable, then a fragment of it lifted 0.4 m from the robot was approached
            #         and STOP was called without a check (SR 0, 143 actions left for the reachable mirror).
            # *****
            self.pre_stop_consistency = bool(td_cfg.get("pre_stop_consistency", True))
            self.pre_stop_near_robot_m = float(td_cfg.get("pre_stop_near_robot_m", 0.6))
            self.pre_stop_unreachable_radius_m = float(td_cfg.get("pre_stop_unreachable_radius_m", 2.5))
            self.confirm_results = {}
            self.visited = []
            # Goto bookkeeping
            self.planned_key = None
            self.last_plan = 0.0
            self.prev_seq = None
            self.goto_end = time.monotonic()
            self.auto_target = None           # [x, y] of the goto this node sent, until it ends
            self.sent_at = None               # when that goto was sent, until the feed reports it
            self.bootstrapped = False         # the one scan-in-place used when nothing is ranked yet
            self.failures = {}                # rounded target -> count
            self.topology_retry_targets = []  # ordered candidate targets whose grid/follower attempt failed
            self.graph_goal_targets = set()    # graph-sweep goals: prefer graph routing over the local grid
            self.blacklist = []
            self.reached = []                 # targets of gotos that were reached (skipped like the blacklist)
            self.nav2_idle_scan = None
            self.nav2_backtrack_attempts = []
            self.nav2_replacement = None
            self.nav2_replaced_targets = []
            self.nav2_retrace_needed = False
            self.nav2_fallback_request = None
            # *****
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: Lifecycle P3, level L1 (motion) of the closed-loop Monitor / Rectify (hylr_rectify.py,
            #         task.objectnav.recovery). Detectors: stuck / oscillation / repeated failure. Ladder:
            #         backtrack -> rotate_scan -> switch_driver -> blacklist, with M_E direct reuse and R+ / R- /
            #         H^R ordering; an exhausted ladder is handed to info_gain_node as an L2 event (status
            #         "rectify.escalate"). last_reached feeds info_gain_node's L2 check. mode off = no change.
            # *****
            from hylr_rectify import MiniLM, RecoveryHistory, enabled as recovery_enabled, recovery_params
            self.recovery = recovery_params(objectnav.get("recovery"))
            self.rect_on = self.task_mode == "ObjectNav" and recovery_enabled(self.recovery)
            self.rect_lifecycle = dict(objectnav.get("lifecycle") or {})
            self.rect_memory = None               # ExperienceMemory, opened at the first anomaly
            self.rect_encoder = MiniLM().start() if self.rect_on else None
            self.rect_history = RecoveryHistory()
            self.rect_attempt = None
            self.rect_track, self.rect_track_seq = [], None
            self.rect_targets = []                # candidate goto targets in sending order
            self.rect_failures = []               # (t, x, y) of failed gotos
            self.rect_quiet_until = 0.0
            self.rect_status = None
            self.rect_escalate = None
            self.last_reached = None
            self.state = {"auto": None, "phase": "idle", "target": None, "candidate_id": None,
                          "path_len_m": None, "plan_ms": None, "last_outcome": None, "message": "starting"}
            self.last_status_json = None
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Plan on the drop-off-filtered map of negative_obstacle_node (a stairwell is a wall to the
            #         planner), raw map until the first filtered one arrives.
            # *****
            from negative_obstacle_node import FILTERED_MAP_TOPIC, PreferFilteredMap, filter_enabled
            if filter_enabled(cfg):
                self.map_source = PreferFilteredMap(self, self.map_topic, FILTERED_MAP_TOPIC, self.on_map, latched)
            else:
                self.create_subscription(OccupancyGrid, self.map_topic, self.on_map, latched)
            self.create_subscription(String, CANDIDATES_TOPIC, self.on_candidates, latched)
            if self.observe_on:                         # 2026-12-16 WangZX: observe wait
                self.create_subscription(String, os.environ.get("PERCEPTION_STATUS_TOPIC", "/perception/status"),
                                         self.on_perception_status, 10)
            if self.pre_stop_confirm:                   # 2026-12-18 WangZX: confirmation-view verdicts
                self.create_subscription(
                    String, os.environ.get("CONFIRMATION_RESULT_TOPIC", "/objectnav/confirmation_result"),
                    self.on_confirmation_result, 10)
            if self.topology_enabled:
                self.create_subscription(MapGraph, self.topology_topic, self.on_rtabmap_graph, latched)
            self.create_timer(self.poll_period, self.tick)
            self.nav2_follower = None
            if self.uses_nav2:
                from nav2_follower import Nav2Follower
                self.nav2_follower = Nav2Follower(
                    self, self.world, self._http, self.goal_tol,
                    on_failure=self.nav2_failed if self.task_executor == "hybrid" else None)
            self.get_logger().info(f"exploration controller active (task={self.task_mode}, executor="
                                   f"{self.task_executor}, feed={self.feed}) planner={self.pparams} "
                                   f"rtabmap_topology={self.topology_enabled} topic={self.topology_topic}")

        # ---- inputs -------------------------------------------------------------------------------
        def on_map(self, msg):
            self.map = msg

        def on_candidates(self, msg):
            try:
                self.candidates = (time.monotonic(), json.loads(msg.data))
            except ValueError:
                pass

        def on_perception_status(self, msg):
            try:
                status = json.loads(msg.data)
            except ValueError:
                return
            if isinstance(status, dict):
                status["_rx"] = time.monotonic()
                self.perception_status = status

        def on_rtabmap_graph(self, msg):
            try:
                self.rtabmap_graph = snapshot_from_msg(msg)
            except Exception as exc:
                self.get_logger().warn(f"could not read RTAB-Map pose graph: {exc}",
                                       throttle_duration_sec=10.0)

        def robot(self):
            try:
                tf = self.buffer.lookup_transform(self.world, self.base, Time())
            except TransformException:
                return None
            t = tf.transform.translation
            return (t.x, t.y, t.z)

        def _http(self, path, body=None, timeout=0.5):
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(self.feed + path, data=data,
                                         headers={"Content-Type": "application/json"} if data else {})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())

        # ---- planning -----------------------------------------------------------------------------
        def costmap(self):
            msg = self.map
            if msg is None:
                return None, None
            info = msg.info
            key = (msg.header.stamp.sec, msg.header.stamp.nanosec, info.width, info.height, len(self.visited))
            if key != self.cost_key:
                if info.width <= 0 or info.height <= 0 or len(msg.data) != info.width * info.height:
                    return None, None
                grid = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
                gi = GridInfo(info.resolution, info.origin.position.x, info.origin.position.y,
                              _yaw(info.origin.orientation))
                self.cost, _ = build_costmap(grid, gi, self.pparams, self.visited, self.fparams)
                self.cost_info, self.cost_key = gi, key
            return self.cost, self.cost_info

        def follow_active_goal(self, active, executor, robot, object_box=None):
            if active.get("phase") != "travel" or active.get("retrace") or robot is None:
                return
            key = (active["seq"], active.get("partial_scan_count", 0))
            if executor == "hybrid":                    # 2026-12-02 WangZX: per-segment driver
                executor = self.choose_driver(key, active["target_ros"], robot) \
                    if self.nav2_follower is not None else "primitive"
            if executor == "nav2" and self.nav2_follower is not None:
                if key != self.planned_key:
                    self.start_nav2_goal(key, active["target_ros"], robot)
            elif executor == "primitive" and (
                    key != self.planned_key or time.monotonic() - self.last_plan >= self.replan_period):
                self.plan_and_post(key, active["target_ros"], robot, object_box)

        def start_nav2_goal(self, key, target, robot):
            stationary = math.dist(target[:2], robot[:2]) <= self.goal_tol
            if not stationary and not self.nav2_follower.ready():
                self.get_logger().warn("waiting for Nav2 /navigate_to_pose", throttle_duration_sec=5.0)
                return
            seq, segment = key
            if not self.post_path({"seq": seq, "segment": segment, "stationary": stationary, "mode": "nav2"}):
                return
            self.planned_key, self.last_plan = key, time.monotonic()
            if stationary:
                self.nav2_follower.sync(None)
                return
            self.nav2_goal_sent = time.monotonic()      # 2026-12-10 WangZX: for the instant-failure test
            self.nav2_follower.navigate(key, target, robot[:2])
            self.get_logger().info(f"goto #{seq}: Nav2 NavigateToPose ({target[0]:.2f}, {target[1]:.2f})")

        # *****
        # Date: 2026-12-02
        # Editor: WangZX
        # Remark: Executor hybrid helpers. choose_driver fixes the driver of one goto segment: the grid planner
        #         when this goto already failed under Nav2, when it targets a frontier queued for a topology retry
        #         or a pose-graph view (graph routes are grid-planner paths), when Nav2 is not up, or when the goal
        #         has no path through MAPPED free space (Nav2's planner runs with allow_unknown false and can only
        #         fail there); Nav2 otherwise. nav2_failed is the Nav2Follower hook that switches a failed segment.
        # *****
        def known_costmap(self):
            """Costmap of mapped free space only (allow_unknown off), cached like costmap()."""
            msg = self.map
            if msg is None:
                return None, None
            info = msg.info
            key = (msg.header.stamp.sec, msg.header.stamp.nanosec, info.width, info.height, len(self.visited))
            if key != self.known_key:
                if info.width <= 0 or info.height <= 0 or len(msg.data) != info.width * info.height:
                    return None, None
                grid = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
                gi = GridInfo(info.resolution, info.origin.position.x, info.origin.position.y,
                              _yaw(info.origin.orientation))
                self.known_cost, _ = build_costmap(grid, gi, dict(self.pparams, allow_unknown=False),
                                                   self.visited, self.fparams)
                self.known_info, self.known_key = gi, key
            return self.known_cost, self.known_info

        def reachable_on_map(self, robot, target):
            cost, info = self.known_costmap()
            if cost is None:
                return False
            params = dict(self.pparams, allow_unknown=False, snap_radius_m=max(self.goal_tol, 0.3))
            res, _ = plan_path(cost, info, robot[:2], target[:2], params)
            return res is not None

        def choose_driver(self, key, target, robot):
            if key == self.hybrid_key and self.hybrid_mode is not None:
                return self.hybrid_mode
            tkey = (round(float(target[0]), 1), round(float(target[1]), 1))
            if math.dist(target[:2], robot[:2]) <= self.goal_tol:
                mode, why = "nav2", "scan in place"
            elif key[0] in self.hybrid_primitive_seqs:
                mode, why = "primitive", "Nav2 failed on this goto"
            elif tkey in self.topology_retry_targets or tkey in self.graph_goal_targets:
                mode, why = "primitive", "RTAB-Map graph route"
            elif not self.nav2_follower.ready():
                mode, why = "primitive", "Nav2 not ready"
            elif time.monotonic() < self.nav2_cooldown_until:
                # 2026-12-10 WangZX: Nav2 kept failing within a fraction of a second (node halt race) -- give the
                # grid planner the segment instead of standing still through another abort/retry cycle
                mode, why = "primitive", (f"Nav2 cooling down {self.nav2_cooldown_until - time.monotonic():.0f} s "
                                          "after repeated instant failures")
            elif self.reachable_on_map(robot, target):
                mode, why = "nav2", "reachable on the mapped floor"
            else:
                mode, why = "primitive", "goal beyond mapped free space"
            if mode == "primitive" and self.nav2_follower.key is not None:
                self.nav2_follower.sync(None)           # stop a Nav2 goal of an earlier segment
            self.hybrid_key, self.hybrid_mode = key, mode
            self.planned_key = None
            self.get_logger().info(f"goto #{key[0]}.{key[1]}: driver {mode} ({why})")
            return mode

        def nav2_failed(self, key, error):
            """Nav2Follower hook: True = the grid planner takes the segment over (the feed is not told)."""
            # *****
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Cool-down accounting: a goal that failed within nav2_fail_fast_s of being sent is an
            #         instant failure (the Nav2 node halts the goal and reports it). nav2_fail_count of them
            #         inside nav2_fail_window_s hold Nav2 for nav2_cooldown_s (see choose_driver).
            # *****
            now = time.monotonic()
            if self.nav2_cooldown_s > 0.0 and now - self.nav2_goal_sent <= self.nav2_fail_fast_s:
                self.nav2_fail_times = [t for t in self.nav2_fail_times if now - t <= self.nav2_fail_window_s]
                self.nav2_fail_times.append(now)
                if len(self.nav2_fail_times) >= max(1, self.nav2_fail_count):
                    self.nav2_cooldown_until = now + self.nav2_cooldown_s
                    self.nav2_fail_times = []
                    self.get_logger().warn(
                        f"Nav2 failed {self.nav2_fail_count} times within {self.nav2_fail_window_s:.0f} s of the goal "
                        f"being sent; grid planner for the next {self.nav2_cooldown_s:.0f} s")
            if self.target_found_sent or key != self.hybrid_key:
                return False
            self.hybrid_primitive_seqs.add(key[0])
            self.hybrid_mode = "primitive"
            self.planned_key = None
            self.get_logger().warn(f"goto #{key[0]}.{key[1]}: {error}; continuing with the grid planner "
                                   "(partial path toward the goal)")
            return True

        def post_path(self, body):
            try:
                result = self._http("/goto_path", body)
                if not result.get("success", False):
                    raise ValueError(result.get("message") or "feed rejected path")
            except (OSError, ValueError) as exc:
                self.get_logger().warn(f"POST /goto_path failed: {exc}", throttle_duration_sec=10.0)
                return False
            return True

        def plan_and_post(self, key, target, robot, object_box=None):
            seq, segment = key
            t0 = time.perf_counter()
            if math.hypot(target[0] - robot[0], target[1] - robot[1]) <= self.goal_tol:
                body = {"seq": seq, "points": [[robot[0], robot[1]], [target[0], target[1]]]}
                length = 0.0
            else:
                cost, info = self.costmap()
                if cost is None:
                    body, length = {"seq": seq, "error": f"no map on {self.map_topic} yet"}, None
                else:
                    if object_box is not None:
                        cost, _ = object_costmap(cost, info, object_box, self.pparams["robot_radius_m"])
                    target_key = (round(float(target[0]), 1), round(float(target[1]), 1))
                    res, why = None, "no RTAB-Map graph route available"
                    # After a grid/follower failure, retry along RTAB-Map's recorded trajectory
                    # before asking the occupancy grid to produce the same route again.
                    if (object_box is None and self.topology_enabled and self.rtabmap_graph
                            and (target_key in self.topology_retry_targets
                                 or target_key in self.graph_goal_targets)):
                        res = rtabmap_graph_route(
                            self.rtabmap_graph, robot[:2], target[:2],
                            self.topology_start_snap_m, self.topology_goal_snap_m)
                        if res is not None:
                            self.get_logger().info(
                                f"goto #{seq}: retry via RTAB-Map graph ({res['node_count']} nodes, "
                                f"{res['length_m']:.2f} m)"
                                + ("; scan at staging node" if res["partial"] else ""),
                                throttle_duration_sec=3.0)
                    if res is None:
                        res, why = plan_path(cost, info, robot[:2], target[:2], self.pparams)
                    # The occupancy grid can contain false barriers even where RTAB-Map's
                    # sequential pose graph records that the robot previously travelled.
                    # Use that graph as a recovery corridor when the local grid has no route.
                    if (res is None and object_box is None and self.topology_enabled
                            and self.rtabmap_graph):
                        topo = rtabmap_graph_route(
                            self.rtabmap_graph, robot[:2], target[:2],
                            self.topology_start_snap_m, self.topology_goal_snap_m)
                        if topo is not None:
                            res = topo
                            self.get_logger().info(
                                f"goto #{seq}: RTAB-Map graph route {topo['node_count']} nodes, "
                                f"{topo['length_m']:.2f} m, goal gap {topo['goal_gap_m']:.2f} m"
                                + (" (staging scan)" if topo["partial"] else ""),
                                throttle_duration_sec=3.0)
                    # *****
                    # Date: 2026-11-23
                    # Editor: WangZX
                    # Remark: No full path: drive the partial path towards the goal and keep re-planning (an
                    #         obstacle seen from afar, like a low lintel, often vanishes on approach).
                    # *****
                    if res is None and self.pparams.get("allow_partial"):
                        part, pwhy = plan_partial(cost, info, robot[:2], target[:2], self.pparams)
                        if part is not None:
                            res = part
                            self.get_logger().info(
                                f"goto #{seq}: no full path ({why}); partial path {part['length_m']:.2f} m, "
                                f"ends {part['remaining_m']:.2f} m from the goal", throttle_duration_sec=3.0)
                        else:
                            why = f"{why}; {pwhy}"
                    if res is None:
                        body, length = {"seq": seq, "error": why}, None
                    else:
                        body = {"seq": seq, "points": res["points"],
                                "partial": bool(res.get("partial", False))}
                        length = res["length_m"]
            ms = (time.perf_counter() - t0) * 1000.0
            body["segment"] = segment
            body["mode"] = "primitive"                  # 2026-12-02 WangZX: read by the feed under executor hybrid
            if not self.post_path(body):
                return
            self.planned_key, self.last_plan = key, time.monotonic()
            self.state.update(path_len_m=length, plan_ms=round(ms, 1))
            if body.get("error"):
                self.get_logger().warn(f"goto #{seq}: no grid path ({body['error']})")
            else:
                self.get_logger().info(f"goto #{seq}: path {length:.2f} m, {len(body['points'])} points, "
                                       f"{ms:.0f} ms", throttle_duration_sec=3.0)

        # ---- main loop ----------------------------------------------------------------------------
        def tick(self):
            try:
                self._tick()
            except Exception:
                self.get_logger().error("exploration controller tick failed:\n" + traceback.format_exc(),
                                        throttle_duration_sec=10.0)
            self.publish_status()

        def _tick(self):
            robot = self.robot()
            if robot is not None and (not self.visited or math.hypot(
                    robot[0] - self.visited[-1][0], robot[1] - self.visited[-1][1]) >= 0.25):
                self.visited.append(robot[:2])
                del self.visited[:-4000]
            try:
                st = self._http("/revisit_status")
            except Exception as exc:
                self.state.update(phase="offline", message=f"feed unreachable: {type(exc).__name__}")
                return
            auto = bool(st.get("auto_mode"))
            active = st.get("active")
            # *****
            # Date: 2026-12-16
            # Editor: WangZX
            # Remark: How the feed ended the task (task_complete | task_failed | task_timeout | action_budget) and
            #         the OVON score, for the viewer's TASK FAIL banner. Set before the target_found return.
            # *****
            self.state["task_end"] = st.get("task_termination")
            self.state["ovon_result"] = st.get("ovon_result")
            if self.nav2_follower is not None:
                self.nav2_follower.sync(None if active and active.get("retrace") else active)
            self.state["auto"] = auto
            if self.target_found_sent:
                return
            if self.task_mode == "ObjectNav":
                if not auto:
                    if self.object_approach is not None:
                        self.goto_end = time.monotonic()
                    self.object_approach = None
                elif (not self.nav2_retrace_needed and not (active and active.get("retrace"))
                      and self.object_step(robot, active, st)):
                    return
            seq = active.get("seq") if active else None
            rect_reached, rect_failed = False, None      # 2026-12-14 WangZX: P3 L1 inputs of this tick
            if self.rect_on:
                if active and robot is not None and active.get("phase") != "scan":
                    if seq != self.rect_track_seq:
                        self.rect_track, self.rect_track_seq = [], seq
                    self.rect_track.append((time.time(), float(robot[0]), float(robot[1])))
                    self.rect_track = [t for t in self.rect_track if t[0] >= time.time() - 120.0]
                else:
                    self.rect_track, self.rect_track_seq = [], None
            # A goto ended (or was replaced): remember when, and count failures of this node's own gotos.
            if self.prev_seq is not None and seq != self.prev_seq:
                self.goto_end = time.monotonic()
                if seq is None and auto:                 # 2026-12-16 WangZX: observe wait at the stop
                    self.observe_arm(robot)
                last = st.get("last") or {}
                outcome = last.get("outcome")
                self.state["last_outcome"] = (outcome + (f": {last.get('detail')}" if last.get("detail") else "")
                                              if outcome else None)
                # A reached target is skipped from now on: a stale ranking (or a frontier that stays after the
                # scan) must not send the robot back to a place it has already scanned from.
                if outcome == "reached" and last.get("seq") == self.prev_seq and last.get("target_ros"):
                    self.reached.append(list(last["target_ros"][:2]))
                    rect_reached = True
                    self.last_reached = {"xy": [round(float(v), 3) for v in last["target_ros"][:2]],
                                         "candidate_id": self.state.get("candidate_id"), "t": time.time(),
                                         "seq": self.prev_seq}
                    if self.sent_at is None and self.state.get("candidate_id") is not None:
                        self.nav2_backtrack_attempts.clear()
                        self.nav2_idle_scan = None
                    key = (round(float(last["target_ros"][0]), 1),
                           round(float(last["target_ros"][1]), 1))
                    self.graph_goal_targets.discard(key)
                    if key in self.topology_retry_targets:
                        self.topology_retry_targets.remove(key)
                # Only a goto that ended counts; one replaced by a newer goto (a manual click) did not fail.
                if (self.sent_at is None and self.auto_target is not None and seq is None
                        and last.get("seq") == self.prev_seq and outcome and outcome != "reached"):
                    if last.get("blocked_motion"):
                        self.nav2_retrace_needed = True
                    key = (round(self.auto_target[0], 1), round(self.auto_target[1], 1))
                    self.failures[key] = self.failures.get(key, 0) + 1
                    rect_failed = tuple(self.auto_target[:2])
                    self.rect_failures.append((time.time(), rect_failed[0], rect_failed[1]))
                    if key in self.topology_retry_targets:
                        self.topology_retry_targets.remove(key)
                    self.topology_retry_targets.append(key)
                    if last.get("blocked_motion") or self.failures[key] >= self.max_failures:
                        self.blacklist.append(list(self.auto_target))
                        self.topology_retry_targets.remove(key)
                        reason = "after blocked Habitat motion" if last.get("blocked_motion") else (
                            f"after {self.failures[key]} failures")
                        self.get_logger().warn(f"candidate at ({self.auto_target[0]:.2f}, "
                                               f"{self.auto_target[1]:.2f}) blacklisted {reason}")
                if self.sent_at is None:
                    self.auto_target = None
                    self.nav2_replaced_targets.clear()
            self.prev_seq = seq
            # A goto this node sent but the feed never started (refused: off navmesh, off storey): count it as
            # ended once the feed has had time to report it.
            if self.sent_at is not None:
                if seq is not None and self.auto_target is not None and math.dist(
                        active["target_ros"][:2], self.auto_target) < 0.002:
                    self.sent_at = None
                elif time.monotonic() - self.sent_at > 3.0:
                    self.sent_at = None
                    self.goto_end = time.monotonic()
                    last = st.get("last") or {}
                    self.state["last_outcome"] = f"{last.get('outcome', 'refused')}: {last.get('detail', '')}"
                    if self.auto_target is not None:
                        key = (round(self.auto_target[0], 1), round(self.auto_target[1], 1))
                        if key not in self.topology_retry_targets:
                            self.topology_retry_targets.append(key)
                            self.get_logger().warn(f"auto goto to ({self.auto_target[0]:.2f}, "
                                                   f"{self.auto_target[1]:.2f}) refused; retrying")
                        else:
                            self.blacklist.append(list(self.auto_target))
                            self.topology_retry_targets.remove(key)
                            self.get_logger().warn(f"auto goto to ({self.auto_target[0]:.2f}, "
                                                   f"{self.auto_target[1]:.2f}) refused again; blacklisted")
                    self.auto_target = None

            self.confirm_view_check(active)                      # 2026-12-16 WangZX: before rectify_step returns
            if self.rect_on and self.rectify_step(robot, active, rect_reached, rect_failed):
                return
            if (active and active.get("phase") == "scan" and self.dwell_goto
                    and self.dwell_arrival is None):     # 2026-12-03 WangZX: heading goto reached
                self.dwell_arrival = time.monotonic()
            if active:
                target = active.get("target_ros") or [0.0, 0.0, 0.0]
                self.state.update(phase=active.get("phase"), target=[round(target[0], 2), round(target[1], 2)])
                executor = st.get("executor") or self.task_executor
                # 2026-12-02 WangZX: under hybrid, retarget only Nav2 segments (a grid-planner try toward an
                # unmapped frontier would otherwise be replaced by any reachable candidate at once)
                nav2_segment = executor == "nav2" or (
                    executor == "hybrid" and self.hybrid_mode == "nav2"
                    and self.hybrid_key == (active.get("seq"), active.get("partial_scan_count", 0)))
                if auto and nav2_segment and self.retarget_frontier(robot, active):
                    return
                self.follow_active_goal(active, executor, robot)
                self.state["message"] = ("AUTO" if auto else "MANUAL") + f" goto #{seq} {active.get('phase')}"
                return

            self.state.update(phase="idle", target=None, path_len_m=None)
            if not auto:
                self.nav2_fallback_request = None
                self.state.update(candidate_id=None, message="MANUAL: waiting for a BEV click or AUTO")
                return
            self.auto_step(robot)

        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: The match to act on: the nearest accepted one that has not been given up.
        # *****
        def pick_found(self, payload):
            # 2026-12-02 WangZX: Sara's matching_objects (every match, fresh or not) first; found_candidates is
            # the pre-merge name of the same list
            rows = payload.get("matching_objects") or payload.get("found_candidates") or []
            if not rows and payload.get("target_found"):
                rows = [payload.get("found_object")]
            return next((r for r in rows if isinstance(r, dict) and r.get("bbox")
                         and r.get("object_id") not in self.object_given_up
                         and r.get("object_id") not in self.object_deferred), None)

        def try_approach(self, robot, found):
            """Approach goal next to the object, or None when no reachable stand-off cell exists yet."""
            cost, info = self.costmap()
            if cost is None:
                return None
            grid = np.asarray(self.map.data).reshape(cost.shape)
            failed = self.object_attempts.setdefault(found["object_id"], [])
            return object_approach_goal(cost, grid, info, robot, found["bbox"], self.pparams["robot_radius_m"],
                                        self.object_standoff, failed, self.goal_tol, self.fparams)

        # *****
        # Date: 2026-11-26
        # Editor: WangZX
        # Remark: Direct pursuit goal: the point approach_distance_m out from the object's box, on the line from
        #         the box towards the robot. None when the robot is already that close (the approach logic owns it).
        # *****
        def direct_goal(self, robot, found):
            b = found["bbox"]
            ex = min(max(robot[0], b["x_min"]), b["x_max"])
            ey = min(max(robot[1], b["y_min"]), b["y_max"])
            d = math.dist(robot[:2], (ex, ey))
            if d <= self.object_standoff + self.goal_tol:
                return None
            ux, uy = (robot[0] - ex) / d, (robot[1] - ey) / d
            return (ex + ux * self.object_standoff, ey + uy * self.object_standoff)

        def start_direct_pursuit(self, robot, found):
            goal = self.direct_goal(robot, found)
            if goal is None or not self.send_goto(robot, goal, None):
                return False
            pursuit = self.object_pursuit or {"object": found, "tries": 0}
            pursuit.update(object=found, goal=list(goal), sent=time.monotonic(), seq=None, direct=True,
                           start_dist=math.dist(robot[:2], goal))
            self.object_pursuit = pursuit
            self.auto_target = self.sent_at = self.prev_seq = None
            self.mark_target(robot, found, "heading straight to it (stand-off area not mapped yet)")
            msg = (f"ObjectNav: heading directly to {found['label']} (stand-off area not mapped yet) "
                   f"[{pursuit['tries'] + 1}/{self.max_pursuits}]")
            self.state.update(phase="pursue", message=msg)
            self.get_logger().info(msg)
            return True

        def start_pursuit(self, robot, found, payload):
            """Direct pursuit first (direct_pursuit), else goto the reachable frontier viewpoint nearest to the
            object; False when there is none."""
            # 2026-11-26 WangZX: direct first, unless an earlier direct leg made no progress
            if (getattr(self, "direct_pursuit", False) and not (self.object_pursuit or {}).get("direct_failed")
                    and self.start_direct_pursuit(robot, found)):
                return True
            b = found["bbox"]
            centre = ((b["x_min"] + b["x_max"]) / 2.0, (b["y_min"] + b["y_max"]) / 2.0)
            skip = self.blacklist + self.reached
            here = math.dist(robot[:2], centre)
            best = None
            for c in payload.get("candidates") or []:
                vp = c.get("viewpoint") or []
                if len(vp) < 2 or any(math.hypot(vp[0] - q[0], vp[1] - q[1]) <= self.blacklist_radius
                                      for q in skip):
                    continue
                if math.dist(vp[:2], centre) >= here:      # only frontiers that bring the robot closer
                    continue
                key = (not c.get("reachable"), math.dist(vp[:2], centre))
                if best is None or key < best[0]:
                    best = (key, c)
            if best is None or not self.send_goto(robot, best[1]["viewpoint"], best[1].get("id")):
                return False
            pursuit = self.object_pursuit or {"object": found, "tries": 0}
            pursuit.update(object=found, goal=list(best[1]["viewpoint"][:2]), sent=time.monotonic(), seq=None,
                           direct=False)   # 2026-11-26 WangZX: a frontier leg
            self.object_pursuit = pursuit
            self.auto_target = self.sent_at = self.prev_seq = None
            self.mark_target(robot, found, f"not reachable yet, via F{best[1].get('id')}")
            msg = (f"ObjectNav: heading toward {found['label']} (not reachable yet), via F{best[1].get('id')} "
                   f"[{pursuit['tries'] + 1}/{self.max_pursuits}]")
            self.state.update(phase="pursue", message=msg)
            self.get_logger().info(msg)
            return True

        def give_up(self, found, why):
            self.object_given_up.add(found["object_id"])
            self.object_deferred.pop(found["object_id"], None)          # 2026-12-14 WangZX
            if self.rect_target is not None and self.rect_target["oid"] == found["object_id"]:
                self.rect_target_judge(False, why)
            # *****
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Lifecycle P1: the given-up object and its 3D position go out in the status, where
            #         info_gain_node adds it to the reject set (it used to stay S = 1 for every viewpoint).
            # *****
            box = found.get("bbox") or {}
            try:
                self.given_up_objects[found["object_id"]] = {
                    "object_id": found["object_id"], "label": found.get("label"),
                    "xyz": [(float(box[f"{a}_min"]) + float(box[f"{a}_max"])) / 2.0 for a in "xyz"]}
            except (KeyError, TypeError, ValueError):
                self.given_up_objects[found["object_id"]] = {"object_id": found["object_id"],
                                                             "label": found.get("label")}
            self.object_pursuit = None
            self.state["target_object"] = None          # 2026-12-03 WangZX
            self.goto_end = time.monotonic()
            self.state.update(phase="idle", message=f"ObjectNav: gave up {found['label']} ({why}); searching")
            self.get_logger().warn(f"ObjectNav: gave up {found['label']} {found['object_id']}: {why}")

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Deferral of a target that is not reachable yet, and the P3 L2 ladder target_unreachable (see
        #         __init__). target_blocked() replaces the old immediate give_up() on "no reachable frontier".
        # *****
        def known_area(self):
            if self.map is None or self.map.info.width == 0:
                return 0.0
            return float(np.count_nonzero(np.asarray(self.map.data) >= 0)) * float(self.map.info.resolution) ** 2

        def target_ready(self, oid):
            """False while the object is deferred; a deferral ends (True, logged once) when the map grew enough
            after unreachable_retry_s, after unreachable_max_wait_s, or when nothing else is left (forced)."""
            d = self.object_deferred.get(oid)
            if d is None:
                return True
            age = time.monotonic() - d["t"]
            why = ("nothing else left to explore" if d.get("forced") else
                   f"waited {age:.0f} s" if age >= self.unreachable_max_wait_s else None)
            if why is None and age >= self.unreachable_retry_s:
                grown = self.known_area() - d["area"]
                if grown >= self.unreachable_growth_m2:
                    why = f"the map grew {grown:.1f} m^2"
            if why is None:
                return False
            del self.object_deferred[oid]
            self.checked_match = None
            self.get_logger().info(f"ObjectNav: retrying {d['object'].get('label')} {oid} ({why})")
            return True

        # *****
        # Date: 2026-12-18
        # Editor: WangZX
        # Remark: Region-level give-up (see unreachable_region_m in __init__). unreachable_region returns
        #         ("given up" | "deferred", object id, label, distance) for the nearest same-label object within the
        #         radius that was given up / is deferred as unreachable, else None. join_unreachable_region gives
        #         `found` up or defers it with that object; True when it did.
        # *****
        def unreachable_region(self, found):
            radius = float(getattr(self, "unreachable_region_m", 0.0) or 0.0)
            b = found.get("bbox") or {}
            try:
                centre = ((float(b["x_min"]) + float(b["x_max"])) / 2.0, (float(b["y_min"]) + float(b["y_max"])) / 2.0)
            except (KeyError, TypeError, ValueError):
                return None
            if radius <= 0.0:
                return None
            oid, label = found.get("object_id"), str(found.get("label") or "").strip().lower()
            rows = [("given up", o.get("object_id"), o.get("label"), o.get("xyz") or [])
                    for o in (getattr(self, "given_up_objects", None) or {}).values()]
            for other, d in (self.object_deferred or {}).items():
                ob = (d.get("object") or {}).get("bbox") or {}
                try:
                    xy = [(float(ob["x_min"]) + float(ob["x_max"])) / 2.0, (float(ob["y_min"]) + float(ob["y_max"])) / 2.0]
                except (KeyError, TypeError, ValueError):
                    continue
                rows.append(("deferred", other, (d.get("object") or {}).get("label"), xy))
            best = None
            for kind, other, other_label, xy in rows:
                if other == oid or len(xy) < 2 or str(other_label or "").strip().lower() != label:
                    continue
                dist = math.dist(centre, xy[:2])
                if dist <= radius and (best is None or dist < best[3]):
                    best = (kind, other, other_label, dist)
            return best

        def join_unreachable_region(self, found):
            region = self.unreachable_region(found)
            if region is None:
                return False
            kind, other, other_label, dist = region
            oid = found["object_id"]
            why = f"{dist:.1f} m from {other_label} {other} ({kind} as unreachable)"
            if kind == "given up":
                self.give_up(found, f"same region: {why}")
                return True
            rec = self.object_deferred[other]
            self.object_defer_count[oid] = max(self.object_defer_count.get(oid, 0),
                                               self.object_defer_count.get(other, 0))
            self.object_deferred[oid] = dict(rec, object=found, why=f"same region: {why}")
            self.get_logger().warn(f"ObjectNav: deferred {found.get('label')} {oid} with {other}: {why}")
            return True

        def defer_target(self, found, why):
            """Park a not-yet-reachable target (the search goes on); give it up for good after the last retry."""
            oid = found["object_id"]
            n = self.object_defer_count.get(oid, 0)
            if n >= self.unreachable_max_retries:
                self.give_up(found, f"{why}; still not reachable after {n} retries")
                return False
            self.object_defer_count[oid] = n + 1
            self.object_deferred[oid] = {"object": found, "t": time.monotonic(), "area": self.known_area(),
                                         "why": why, "forced": None}
            self.object_pursuit = None
            self.state["target_object"] = None
            self.goto_end = time.monotonic()
            msg = (f"ObjectNav: deferred {found['label']} {oid}: {why}; retry after {self.unreachable_retry_s:.0f} s "
                   f"once the map grew {self.unreachable_growth_m2:.1f} m^2 [{n + 1}/{self.unreachable_max_retries}]")
            self.state.update(phase="idle", message=msg)
            self.get_logger().warn(msg)
            return False

        def target_blocked(self, robot, found, payload, why):
            """The target cannot be reached now: P3 ladder (recovery on) or a plain deferral. True = a goto runs."""
            if self.rect_on and robot is not None:
                return self.rect_target_step(robot, found, payload or {}, why)
            return self.defer_target(found, why)

        def rect_target_available(self, robot, found):
            avail = {"approach_other_side"}
            if self.object_defer_count.get(found["object_id"], 0) < self.unreachable_max_retries:
                avail.add("defer_retry")
            if self.reached:
                avail.add("known_reachable")
            return avail

        def rect_target_execute(self, action, robot, found, payload, why):
            """-> (description, goto started) or (None, False) when the action cannot run here."""
            b = found["bbox"]
            centre = ((b["x_min"] + b["x_max"]) / 2.0, (b["y_min"] + b["y_max"]) / 2.0)
            if action == "defer_retry":
                self.defer_target(found, why)
                return (f"retry after {self.unreachable_retry_s:.0f} s once the map grew "
                        f"{self.unreachable_growth_m2:.1f} m^2", False)
            skip = self.blacklist + self.reached
            if action == "approach_other_side":
                # the reachable frontier nearest the object on any side (the plain pursuit only takes frontiers
                # that bring the robot closer)
                best = None
                for c in payload.get("candidates") or []:
                    vp = c.get("viewpoint") or []
                    if len(vp) < 2 or not c.get("reachable") or any(
                            math.hypot(vp[0] - q[0], vp[1] - q[1]) <= self.blacklist_radius for q in skip):
                        continue
                    d = math.dist(vp[:2], centre)
                    if d <= self.other_side_radius_m and (best is None or d < best[0]):
                        best = (d, c)
                if best is None:
                    return None, False
                goal, label = list(best[1]["viewpoint"][:2]), f"via F{best[1].get('id')}"
                if not self.send_goto(robot, goal, best[1].get("id")):
                    return None, False
            elif action == "known_reachable":
                far = 3.0
                spots = [(math.dist(q[:2], centre), q) for q in self.reached
                         if math.dist(q[:2], centre) <= far and math.dist(q[:2], robot[:2]) > 0.5]
                if not spots:
                    return None, False
                d, q = min(spots, key=lambda t: t[0])
                goal, label = [float(q[0]), float(q[1])], "from a reached point"
                best = (d, None)
                if not self.send_goto(robot, goal, None):
                    return None, False
            else:
                return None, False
            self.object_pursuit = {"object": found, "tries": 0, "goal": goal, "sent": time.monotonic(), "seq": None,
                                   "direct": False, "direct_failed": True, "rect": action}
            self.auto_target = self.sent_at = self.prev_seq = None
            self.mark_target(robot, found, f"not reachable yet, {label} (recovery {action})")
            self.state.update(phase="pursue", message=f"ObjectNav: {found['label']} {label} (recovery {action})")
            return f"{label} ({goal[0]:.1f}, {goal[1]:.1f}), {best[0]:.1f} m from it", True

        def rect_target_judge(self, ok, why):
            """Outcome of the target_unreachable action in flight; ok None = unavailable (not written to M_E)."""
            from hylr_rectify import log_outcome
            att, self.rect_target = self.rect_target, None
            if att is None:
                return
            entry = None
            if ok is not None:
                entry = self.rect_open_memory().record(att["key"], att["event"], att["action"], ok,
                                                       {"node": "controller", "target": att["event"].evidence})
            self.rect_history.add(att["event"].cluster(), att["action"],
                                  "unavailable" if ok is None else ("success" if ok else "failed"))
            self.get_logger().warn(log_outcome(att["event"], att["action"], ok, why, entry))
            self.rect_target_status = {"level": "L2", "type": "target_unreachable", "action": att["action"],
                                       "active": False, "why": why,
                                       "outcome": "unavailable" if ok is None else ("success" if ok else "failed")}

        def rect_target_step(self, robot, found, payload, why):
            from hylr_rectify import AnomalyEvent, choose_action, log_monitor, log_rectify
            oid, label = found["object_id"], found.get("label")
            att = self.rect_target
            if att is not None and att["oid"] == oid:
                self.rect_target_judge(False, why)          # the action in flight did not make it reachable
                event = att["event"]
            else:
                if att is not None:
                    self.rect_target_judge(None, f"another target ({label}) took over")
                b = found["bbox"]
                cx, cy = (b["x_min"] + b["x_max"]) / 2.0, (b["y_min"] + b["y_max"]) / 2.0
                event = AnomalyEvent("L2", "target_unreachable",
                                     f"{label} {oid} at ({cx:.1f}, {cy:.1f}), {math.dist(robot[:2], (cx, cy)):.1f} m "
                                     f"away: {why}", {"object_id": oid, "label": label}, (cx, cy))
                self.get_logger().warn(log_monitor(event))
            key = self.rect_key(event)
            memory = self.rect_open_memory()
            while True:
                choice = choose_action(event, key, memory, self.rect_history, self.recovery,
                                       self.rect_target_available(robot, found))
                if choice is None:
                    self.get_logger().warn(f"[HyLR][RECTIFY] {event.label} target_unreachable ladder exhausted -> "
                                           f"give up {label} (permanent)")
                    self.rect_target_status = {"level": "L2", "type": "target_unreachable", "action": None,
                                               "active": False, "how": "exhausted", "cause": event.cause}
                    self.give_up(found, f"{why} (recovery ladder exhausted)")
                    return False
                detail, started = self.rect_target_execute(choice["action"], robot, found, payload, why)
                if detail is None:
                    self.rect_history.add(event.cluster(), choice["action"], "unavailable")
                    continue
                self.get_logger().warn(log_rectify(event, choice, detail))
                self.rect_target = {"oid": oid, "event": event, "choice": choice, "key": key,
                                    "action": choice["action"], "t0": time.monotonic()}
                self.rect_target_status = {"level": "L2", "type": "target_unreachable", "action": choice["action"],
                                           "active": True, "how": choice["how"], "cause": event.cause}
                return started

        def pursuit_step(self, robot, active, status):
            p = self.object_pursuit
            found = p["object"]
            # a fresh ranking may make the object approachable: switch to the approach
            if self.candidates and self.candidates[0] != self.checked_match and robot is not None:
                self.checked_match = self.candidates[0]
                latest = self.pick_found(self.candidates[1])
                if latest is not None and latest.get("object_id") == found["object_id"]:
                    p["object"] = found = latest
                    goal = self.try_approach(robot, found)
                    if goal is not None:
                        self.object_pursuit = None
                        return self.start_approach(robot, found, goal)
            xy = (active or {}).get("target_ros") or []
            matches = len(xy) >= 2 and math.dist(xy[:2], p["goal"]) < 0.002
            if matches:
                p["seq"] = active["seq"]
                # 2026-12-02 WangZX: planning goes through Sara's follow_active_goal (nav2 or primitive); a direct
                # leg plans around the object's box like the approach does
                self.follow_active_goal(active, status.get("executor") or self.task_executor, robot,
                                        found["bbox"] if p.get("direct") else None)
                return True
            if p["seq"] is None and time.monotonic() - p["sent"] < 3.0:
                return True
            # the pursuit goto ended (reached, failed or refused) and the object is still not approachable
            # *****
            # Date: 2026-11-26
            # Editor: WangZX
            # Remark: A direct leg is not a frontier: its goal is not added to `reached` (that list keeps frontier
            #         viewpoints out of the ranking). It costs a try only when it did not bring the robot at least
            #         direct_min_progress_m closer; such a leg also ends direct pursuit for this object.
            # *****
            if p.get("direct"):
                progress = (p.get("start_dist", 0.0) - math.dist(robot[:2], p["goal"])) if robot is not None else 0.0
                if progress < self.direct_min_progress:
                    p["direct_failed"] = True
                    p["tries"] += 1
            else:
                self.reached.append(list(p["goal"]))
                p["tries"] += 1
            payload = self.candidates[1] if self.candidates else {}
            # 2026-12-14 WangZX: a P3 recovery leg ended: approach now, else the ladder's next action
            if p.get("rect") and robot is not None:
                goal = self.try_approach(robot, found)
                if goal is not None:
                    self.object_pursuit = None
                    return self.start_approach(robot, found, goal)
                return self.target_blocked(robot, found, payload, f"no stand-off cell after {p['rect']}")
            if p["tries"] >= self.max_pursuits:
                if self.rect_on and robot is not None:      # 2026-12-14 WangZX: the ladder decides
                    return self.target_blocked(robot, found, payload, f"not reachable after {p['tries']} frontiers")
                self.give_up(found, f"not reachable after {p['tries']} frontiers")
                return False
            if robot is not None and self.candidates:
                goal = self.try_approach(robot, found)
                if goal is not None:
                    self.object_pursuit = None
                    return self.start_approach(robot, found, goal)
                if self.start_pursuit(robot, found, self.candidates[1]):
                    return True
            # 2026-12-14 WangZX: not reachable *now* -> deferral / P3 ladder instead of a permanent give-up
            return self.target_blocked(robot, found, payload, "no reachable frontier toward it")

        # *****
        # Date: 2026-12-03
        # Editor: WangZX
        # Remark: The object the controller is driving to (approach or pursuit) goes into its status as
        #         target_object {object_id, label}, so the viewer can mark that node in the 3DSG graph, and the
        #         first leg toward a new object logs one "ObjectNav: TARGET FOUND ..." line (KEY EVENTS).
        # *****
        def mark_target(self, robot, found, how):
            oid = found.get("object_id")
            first = (self.state.get("target_object") or {}).get("object_id") != oid
            self.state["target_object"] = {"object_id": oid, "label": found.get("label")}
            if first:
                b = found.get("bbox") or {}
                try:
                    c = ((b["x_min"] + b["x_max"]) / 2.0, (b["y_min"] + b["y_max"]) / 2.0)
                    where = f" at ({c[0]:.2f}, {c[1]:.2f}), {math.dist(robot[:2], c):.1f} m away"
                except (KeyError, TypeError):
                    where = ""
                self.get_logger().info(f"ObjectNav: TARGET FOUND {found.get('label')} {oid}{where}; {how}")

        def start_approach(self, robot, found, goal):
            b = found.get("bbox") or {}
            initial_dist_m = 0.0
            face_yaw = None
            try:
                cx = (float(b["x_min"]) + float(b["x_max"])) / 2.0
                cy = (float(b["y_min"]) + float(b["y_max"])) / 2.0
                initial_dist_m = math.dist(robot[:2], (cx, cy))
            except (KeyError, TypeError, ValueError):
                cx = cy = None
            # 2026-12-18 WangZX: why the pre-STOP confirmation view is needed (None = not needed)
            verify = self.pre_stop_reason(found, initial_dist_m)
            if verify and cx is not None:
                face_yaw = math.atan2(cy - goal[1], cx - goal[0])
                if initial_dist_m < self.pre_stop_min_approach_m:
                    self.get_logger().info(f"[PRE-STOP-CONFIRM] {found.get('label')} {found.get('object_id')} "
                                           f"will be checked before STOP: {verify}")
            if not self.send_goto(robot, goal, None, yaw=face_yaw):
                return False
            self.mark_target(robot, found, f"approaching the stand-off ({goal[0]:.2f}, {goal[1]:.2f})")
            # 2026-12-02 WangZX: Sara's approach record; started_at / confirmation_deadline drive the arrival check
            self.object_approach = {"goal": goal, "object": found, "sent": time.monotonic(),
                                    "started_at": self.get_clock().now().nanoseconds * 1e-9, "seq": None,
                                    "confirmation_deadline": None,
                                    "initial_dist_m": initial_dist_m,
                                    "verify": verify,
                                    "pre_stop": None}
            # This goto supersedes the frontier goto and owns its own acknowledgement and retries.
            self.auto_target = self.sent_at = self.prev_seq = None
            self.state.update(phase="approach", message=f"ObjectNav: approaching {found['label']}")
            self.get_logger().info(self.state["message"])
            self.object_deferred.pop(found.get("object_id"), None)
            if self.rect_target is not None and self.rect_target["oid"] == found.get("object_id"):
                self.rect_target_judge(True, "stand-off reachable, approaching")     # 2026-12-14 WangZX
            return True

        def retarget_frontier(self, robot, active):
            now = time.monotonic()
            if (robot is None or active.get("phase") != "travel" or self.sent_at is not None
                    or self.auto_target is None or self.state.get("candidate_id") is None
                    or self.planned_key is None or self.planned_key[0] != active["seq"]
                    or not self.candidates or self.candidates[0] <= self.last_plan):
                return False
            target = active["target_ros"][:2]
            if (math.dist(target, self.auto_target) >= 0.002
                    or math.dist(robot[:2], target) <= max(self.blacklist_radius, self.goal_tol)):
                self.nav2_replacement = None
                return False
            received = self.candidates[0]
            candidates = self.candidates[1].get("candidates") or []
            skipped = self.blacklist + self.reached + self.nav2_replaced_targets
            best = replacement_candidate(candidates, target, skipped,
                                         self.blacklist_radius, self.goal_tol, self.min_candidate_utility,
                                         self.route_hysteresis)
            if best is None:
                self.nav2_replacement = None
                return False
            proposal = self.nav2_replacement
            if proposal is None or math.dist(best["viewpoint"][:2], proposal[0]) > self.goal_tol:
                self.nav2_replacement = (tuple(best["viewpoint"][:2]), received)
                return False
            if (now - self.last_plan >= NAV2_RETARGET_INTERVAL_S
                    and received - proposal[1] >= NAV2_RETARGET_STABLE_S
                    and self.goto_candidate(robot, best)):
                self.nav2_replaced_targets.append(tuple(target))
                self.nav2_follower.sync(None)
                self.get_logger().info(f"goto #{active['seq']}: updating goal to frontier {best['id']}")
                return True
            return False

        # *****
        # Date: 2026-12-02
        # Editor: WangZX
        # Remark: Merged object step. Sara's skeleton (every match tried for a reachable stand-off goal; on arrival
        #         the target must be re-observed after the approach started before task_done) plus the pre-merge
        #         pursuit: when NO match has a reachable stand-off goal yet, the nearest match not given up is
        #         pursued (direct leg first, then frontiers toward it, max_pursuits tries) instead of being dropped.
        # *****
        def object_step(self, robot, active, status):
            approach = self.object_approach
            received, payload = self.candidates or (None, {})
            objects = [o for o in (payload.get("matching_objects") or [])
                       if isinstance(o, dict) and o.get("object_id") not in self.object_given_up
                       and self.target_ready(o.get("object_id"))]        # 2026-12-14 WangZX: deferral
            # *****
            # Date: 2026-12-15
            # Editor: WangZX
            # Remark: A same-label match accepted while a group match (confirm group-yes: a sofa judged a chair)
            #         is being approached or pursued replaces it, if it has a reachable stand-off. 00821: the
            #         real chair was accepted 0.4 s after the controller had committed to the sofa.
            # *****
            current = (approach or {}).get("object") or (self.object_pursuit or {}).get("object")
            if (current is not None and current.get("confirm") == "group-yes" and robot is not None
                    and self.map is not None and getattr(self, "switch_checked", None) != received):
                self.switch_checked = received
                if self.switch_to_same_label(robot, objects, current):
                    return True
            if approach is None and self.object_pursuit is not None:
                return self.pursuit_step(robot, active, status)
            if approach is None:
                if not objects or robot is None or self.map is None or self.checked_match == received:
                    return False
                cost, info = self.costmap()
                if cost is None:
                    return False
                grid = np.asarray(self.map.data).reshape(cost.shape)
                self.checked_match = received
                for found in objects:
                    failed = self.object_attempts.setdefault(found["object_id"], [])
                    goal = object_approach_goal(cost, grid, info, robot, found["bbox"],
                                                self.pparams["robot_radius_m"], self.object_standoff,
                                                failed, self.goal_tol, self.fparams)
                    if goal is None:
                        continue
                    return self.start_approach(robot, found, goal)
                # 2026-12-18 WangZX: region-level give-up -- matches beside an unreachable same-label object share
                # its fate; the first match outside such a region is pursued
                found = next((o for o in objects if not self.join_unreachable_region(o)), None)
                if found is None:
                    return False
                # 2026-12-14 WangZX: not reachable *now* -> deferral / P3 ladder instead of a permanent give-up
                return self.start_pursuit(robot, found, payload) or self.target_blocked(
                    robot, found, payload, "no reachable frontier toward it")

            goal, found = approach["goal"], approach["object"]
            active = active or {}
            xy = active.get("target_ros") or []
            matches = (len(xy) >= 2 and math.dist(xy[:2], goal) < 0.002
                       and approach["seq"] in (None, active["seq"]))
            if matches:
                approach["seq"] = active["seq"]
            # 2026-12-02 WangZX: pre-merge arrival rule (see arrival_reobserve)
            need_closeup = self.needs_pre_stop(approach)       # 2026-12-18 WangZX: also suspect near ones
            if (not self.arrival_reobserve and robot is not None and approach["seq"] is not None
                    and math.dist(robot[:2], goal) <= self.goal_tol
                    and (not need_closeup or not active)):
                box = next((o["bbox"] for o in objects if o["object_id"] == found["object_id"]), found["bbox"])
                if self.at_observed_object(robot, box):
                    gate = self._check_pre_stop_confirm(approach, found, active)
                    if gate == "wait":
                        return True
                    if gate == "reject":
                        return False
                    result = self._http("/action?act=task_done")
                    if result.get("success"):
                        self.target_found_sent = True
                        self.state.update(phase="target_found", target=None, candidate_id=None,
                                          message=f"ObjectNav: reached {found['label']}")
                        self.get_logger().info(self.state["message"])
                    return True
            last = status.get("last") or {}
            reached = (not active and approach["seq"] is not None
                       and last.get("seq") == approach["seq"] and last.get("outcome") == "reached")
            if reached and approach["confirmation_deadline"] is None:
                approach["confirmation_deadline"] = time.monotonic() + self.observation_max_age
            awaiting_confirmation = reached and time.monotonic() < approach["confirmation_deadline"]
            if matches or awaiting_confirmation:
                now = self.get_clock().now().nanoseconds * 1e-9
                # Perception may report a frame well after capture. Evidence from this
                # approach stays valid while it is active and the current pose is safe.
                for obj in objects:
                    stamp = obj.get("observation_stamp")
                    if (obj["object_id"] == found["object_id"]
                            and isinstance(stamp, (int, float))
                            and 0.0 < stamp <= now and stamp >= approach["started_at"]
                            and self.at_observed_object(robot, obj["bbox"])):
                        result = self._http("/action?act=task_done")
                        if result.get("success"):
                            self.target_found_sent = True
                            self.state.update(phase="target_found", target=None, candidate_id=None,
                                              message=f"ObjectNav: reached {obj['label']}")
                            self.get_logger().info(self.state["message"])
                        return True
            if awaiting_confirmation or (matches and active.get("arrival_stamp") is not None):
                self.state.update(phase="confirming_target",
                                  message=f"ObjectNav: looking for {found['label']} at the goal")
                return True
            if matches:
                self.follow_active_goal(active, status.get("executor") or self.task_executor,
                                        robot, found["bbox"])
                return True
            if approach["seq"] is None and time.monotonic() - approach["sent"] < 3.0:
                return True
            self.object_attempts[found["object_id"]].append(goal)
            if approach["seq"] == last.get("seq") and last.get("blocked_motion"):
                self.nav2_retrace_needed = True
            self.object_approach = None
            self.goto_end = time.monotonic()
            return False

        def on_confirmation_result(self, msg):
            try:
                result = json.loads(msg.data)
            except ValueError:
                return
            rid = result.get("request_id") if isinstance(result, dict) else None
            if rid:
                self.confirm_results[rid] = result

        @staticmethod
        def pre_stop_verdict(result, bbox, margin_m):
            """yes / no / error from a confirmation-view verdict for the approached object (2026-12-18 WangZX)."""
            verdict = result.get("verdict")
            if verdict != "yes":
                return verdict if verdict in ("no", "error") else "error"
            centers = [a["center"] for a in result.get("accepted") or [] if len(a.get("center") or []) >= 2]
            if not centers:
                return "yes"                 # accepted, but no 3D box to compare (VitSAM geometry / center view)
            try:
                lo = (float(bbox["x_min"]) - margin_m, float(bbox["y_min"]) - margin_m)
                hi = (float(bbox["x_max"]) + margin_m, float(bbox["y_max"]) + margin_m)
            except (KeyError, TypeError, ValueError):
                return "yes"
            inside = any(lo[0] <= c[0] <= hi[0] and lo[1] <= c[1] <= hi[1] for c in centers)
            return "yes" if inside else "no"

        # *****
        # Date: 2026-12-18
        # Editor: WangZX
        # Remark: STOP position consistency (see pre_stop_consistency in __init__). pre_stop_reason says why the
        #         confirmation view must run before STOP on `found` (None = it need not); needs_pre_stop reads the
        #         reason stored in the approach record (older records without one: the distance rule alone).
        # *****
        def pre_stop_reason(self, found, initial_dist_m):
            if not self.pre_stop_confirm:
                return None
            if initial_dist_m >= self.pre_stop_min_approach_m:
                return f"detected {initial_dist_m:.1f} m away"
            if not getattr(self, "pre_stop_consistency", False):
                return None
            if initial_dist_m < getattr(self, "pre_stop_near_robot_m", 0.6):
                return f"its box centre was {initial_dist_m:.1f} m from the robot"
            b = found.get("bbox") or {}
            try:
                centre = ((float(b["x_min"]) + float(b["x_max"])) / 2.0,
                          (float(b["y_min"]) + float(b["y_max"])) / 2.0)
            except (KeyError, TypeError, ValueError):
                return None
            label = str(found.get("label") or "").strip().lower()
            radius = getattr(self, "pre_stop_unreachable_radius_m", 2.5)
            dropped = [(o, "given up") for o in (getattr(self, "given_up_objects", None) or {}).values()]
            for d in (getattr(self, "object_deferred", None) or {}).values():
                obj = d.get("object") or {}
                ob = obj.get("bbox") or {}
                try:
                    xyz = [(float(ob["x_min"]) + float(ob["x_max"])) / 2.0,
                           (float(ob["y_min"]) + float(ob["y_max"])) / 2.0]
                except (KeyError, TypeError, ValueError):
                    continue
                dropped.append(({"object_id": obj.get("object_id"), "label": obj.get("label"), "xyz": xyz},
                                "deferred"))
            for o, how in dropped:
                xyz = o.get("xyz") or []
                if (o.get("object_id") == found.get("object_id") or len(xyz) < 2
                        or str(o.get("label") or "").strip().lower() != label):
                    continue
                d = math.dist(centre, xyz[:2])
                if d <= radius:
                    return f"{d:.1f} m from {o.get('label')} {o.get('object_id')} ({how} as unreachable)"
            return None

        def needs_pre_stop(self, approach):
            if not self.pre_stop_confirm:
                return False
            if "verify" in approach:
                return bool(approach["verify"])
            return (approach.get("initial_dist_m") or 0.0) >= self.pre_stop_min_approach_m

        def _check_pre_stop_confirm(self, approach, found, active):
            """Confirmation view before STOP for far-away (>= pre_stop_min_approach_m) detections and, since
            2026-12-18, for near ones whose position is suspect (pre_stop_reason).

            Returns 'allow' to proceed to task_done, 'wait' while turning or awaiting the verdict, or 'reject' to
            give up this false positive and resume exploration. 2026-12-18 WangZX: Sara's confirmation view
            (target-focused VLM in perception) replaces the controller's own live-frame VLM call.
            """
            if not self.needs_pre_stop(approach):
                return "allow"
            # Wait until the approach goto finishes rotating to face_yaw before requesting the view frame.
            if active:
                self.state.update(phase="confirming_target",
                                  message=f"ObjectNav: turning to inspect {found['label']} before STOP")
                return "wait"
            oid = found.get("object_id")
            label = str(found.get("label") or "").strip() or "target"
            pre = approach.get("pre_stop")
            if pre is None:
                rid = f"pre_stop-{oid}-{time.monotonic_ns()}"
                stamp = self.get_clock().now().nanoseconds * 1e-9
                pre = {"state": "pending", "request_id": rid, "t0": time.monotonic()}
                approach["pre_stop"] = pre
                msg = String()
                msg.data = json.dumps({"confirmation_view_stamp": stamp, "source": "pre_stop", "request_id": rid,
                                       "object_id": oid, "label": label})
                self.pub_confirm_view.publish(msg)
                self.get_logger().info(f"[PRE-STOP-CONFIRM] confirmation view requested for {label} {oid} "
                                       f"(from {float(approach.get('initial_dist_m') or 0.0):.1f} m"
                                       + (f"; {approach['verify']}" if approach.get("verify") else "") + ")")
            if pre["state"] == "pending":
                waited = time.monotonic() - pre["t0"]
                result = self.confirm_results.pop(pre["request_id"], None)
                if result is None and waited < self.pre_stop_timeout_s:
                    self.state.update(phase="confirming_target",
                                      message=f"ObjectNav: confirmation view of {label} before STOP ({waited:.0f} s)")
                    return "wait"
                if result is None:
                    verdict, why = "error", f"no verdict within {self.pre_stop_timeout_s:.0f} s"
                else:
                    verdict = self.pre_stop_verdict(result, found.get("bbox") or {}, self.pre_stop_match_margin_m)
                    why = (f"VLM {result.get('vlm_s')} s, returned {result.get('returned')}, "
                           f"accepted {len(result.get('accepted') or [])}"
                           + (f", {result.get('error')}" if result.get("error") else "")
                           + (", accepted box is another instance" if result.get("verdict") == "yes"
                              and verdict == "no" else ""))
                pre["state"] = "no" if verdict == "no" else "yes"
                log = self.get_logger().warn if verdict == "error" else self.get_logger().info
                log(f"[PRE-STOP-CONFIRM] {'REJECTED' if verdict == 'no' else 'ACCEPTED'} {label} {oid} "
                    f"after {waited:.1f} s ({verdict}{'; allowing STOP' if verdict == 'error' else ''}): {why}")
            if pre["state"] == "no":
                if oid:
                    self.object_given_up.add(oid)
                self.object_approach = None
                self.goto_end = time.monotonic()
                self.state["target_object"] = None
                return "reject"
            return "allow"

        def switch_to_same_label(self, robot, objects, current):
            """2026-12-15 WangZX: approach the nearest same-label match with a reachable stand-off instead of
            the group match `current`; False (keep going) when there is none."""
            same = [o for o in objects if o.get("confirm") != "group-yes" and o.get("bbox")
                    and o.get("object_id") != current.get("object_id")]
            if not same:
                return False
            cost, info = self.costmap()
            if cost is None:
                return False
            grid = np.asarray(self.map.data).reshape(cost.shape)
            for found in same:
                failed = self.object_attempts.setdefault(found["object_id"], [])
                goal = object_approach_goal(cost, grid, info, robot, found["bbox"], self.pparams["robot_radius_m"],
                                            self.object_standoff, failed, self.goal_tol, self.fparams)
                if goal is None:
                    continue
                self.get_logger().info(
                    f"ObjectNav: same-label match {found.get('label')} {found['object_id']} accepted; leaving the "
                    f"group match {current.get('label')} {current.get('object_id')}")
                self.object_approach = self.object_pursuit = None
                return self.start_approach(robot, found, goal)
            return False

        def at_observed_object(self, robot, box):
            if robot is None or self.map is None:
                return False
            clearance = object_clearance(*robot[:2], box)
            if not self.pparams["robot_radius_m"] <= clearance <= self.object_standoff + self.goal_tol:
                return False
            cost, info = self.costmap()
            return cost is not None and clear_to_object(
                np.asarray(self.map.data).reshape(cost.shape), info,
                robot[:2], box, self.fparams.get("occ_thresh", 65))

        # *****
        # Date: 2026-12-16
        # Editor: WangZX
        # Remark: Observe wait (see __init__). observe_arm: a goto ended with the robot standing; observe_step: True
        #         while the robot must stay; observe_done: log the wait and release the robot.
        # *****
        def observe_arm(self, robot):
            if not getattr(self, "observe_on", False):
                return
            status = self.perception_status or {}
            self.observe = {"t0": time.monotonic(), "t_ros": self.get_clock().now().nanoseconds * 1e-9,
                            "pub0": status.get("published_stamp"), "stage": "perception", "need": None,
                            "t_idle": None, "xy": None if robot is None else [round(robot[0], 2), round(robot[1], 2)]}

        def observe_done(self, why):
            o, now = self.observe, time.monotonic()
            idle = o.get("t_idle")
            split = (f"perception {(idle or now) - o['t0']:.1f} s" + (f", graph {now - idle:.1f} s" if idle else ""))
            self.get_logger().info(f"[OBSERVE] waited {now - o['t0']:.1f} s at {o.get('xy')} ({split}): {why}")
            self.observe = None
            return False

        def observe_step(self):
            o, now = self.observe, time.monotonic()
            waited = now - o["t0"]
            status = self.perception_status
            if status is None:
                if waited < 5.0:
                    self.state.update(phase="observing", message="AUTO: waiting for the perception status")
                    return True
                self.get_logger().warn("[OBSERVE] no /perception/status (frame queue off?); observe wait disabled")
                self.observe_on, self.observe = False, None
                return False
            if o["stage"] == "perception":
                if waited > self.observe_timeout_s:
                    return self.observe_done(f"perception still busy after {self.observe_timeout_s:.0f} s (timeout)")
                checked = status.get("checked_stamp")
                if not (status.get("idle") and status["_rx"] > o["t0"]
                        and isinstance(checked, (int, float)) and checked >= o["t_ros"]):
                    self.state.update(phase="observing",
                                      message=f"AUTO: perception at this stop ({waited:.0f} s, queue "
                                              f"{status.get('queue_depth')}, {'busy' if status.get('busy') else 'idle'})")
                    return True
                o["t_idle"] = now
                pub = status.get("published_stamp")
                if not isinstance(pub, (int, float)) or (isinstance(o["pub0"], (int, float)) and pub <= o["pub0"]):
                    return self.observe_done("perception idle, no new detections")
                o.update(stage="graph", need=float(pub))
            if now - o["t_idle"] > self.observe_graph_timeout_s:
                return self.observe_done(f"ranking did not include the detections within "
                                         f"{self.observe_graph_timeout_s:.0f} s (timeout)")
            got = self.candidates
            if got is not None and got[0] > o["t_idle"]:
                ranking = got[1]
                graph = ranking.get("graph_processed_stamp")
                pending = int(ranking.get("target_confirm_pending") or 0)
                if isinstance(graph, (int, float)) and graph >= o["need"] - 1e-6 and pending == 0:
                    return self.observe_done("ranking includes the detections")
            self.state.update(phase="observing",
                              message=f"AUTO: ranking the detections of this stop ({now - o['t_idle']:.0f} s)")
            return True

        def auto_step(self, robot):
            if robot is None:
                self.state["message"] = "AUTO: waiting for the robot pose"
                return
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Always start with one 360-degree scan in place (a goto to the robot's own position: the feed
            #         scans on arrival), then choose a frontier from the ranking of the scanned map. Before, the scan
            #         ran only when nothing was ranked yet, so a start with a few frontiers drove off at once.
            # *****
            if not self.bootstrapped:
                self.send_goto(robot, robot, None)
                if self.sent_at is not None:          # sent: the feed scans on arrival; else retry next tick
                    self.bootstrapped = True
                    self.state["message"] = "AUTO: initial 360-degree scan in place"
                return
            if getattr(self, "observe", None) is not None and self.observe_step():   # 2026-12-16 WangZX: observe
                return
            since_end = time.monotonic() - self.goto_end
            got = self.candidates
            fresh = got is not None and (got[0] > self.goto_end or (
                getattr(self, "heading_preselect", False) and getattr(self, "dwell_arrival", None) is not None
                and got[0] >= self.dwell_arrival + self.heading_settle_s))
            if self.nav2_retrace_needed:
                self.nav2_retrace_needed = False
                if self.try_local_retrace(robot):
                    return
            if not fresh and since_end < self.candidate_wait_s:
                self.state["message"] = "AUTO: waiting for the candidate ranking after the scan"
                return
            if not self.anchor_hold_done and self.hold_for_anchor(got):   # 2026-11-25 WangZX: anchor hold
                return
            ranking = got[1] if got else {}
            cands = ranking.get("candidates") or []
            nav2 = self.task_executor == "nav2"         # strict Nav2: reachable candidates only, no grid retries
            # Retry the most recently failed frontier via RTAB-Map's recorded trajectory
            # before the information-gain ranking sends us to another candidate.
            pick = None
            retries = self.topology_retry_targets if not nav2 else ()
            for key in reversed(retries):
                pick = next((c for c in cands
                             if len(c.get("viewpoint") or []) >= 2
                             and (round(float(c["viewpoint"][0]), 1),
                                  round(float(c["viewpoint"][1]), 1)) == key
                             and float(c.get("utility", 0.0)) > self.min_candidate_utility), None)
                if pick is not None:
                    break
            if pick is None:
                pick = choose_candidate(cands, self.blacklist + self.reached, self.blacklist_radius,
                                        self.min_candidate_utility, require_reachable=nav2,
                                        exempt_sources=() if self.viewpoints_need_utility else VIEWPOINT_SOURCES)
            if pick is None:
                # 2026-12-03 WangZX: event-based give-up (see give_up_when_exhausted), checked before recovery
                if self.give_up_if_exhausted(robot, ranking, fresh):
                    return
                remaining_gain = any(float(c.get("utility", 0.0)) > self.min_candidate_utility
                                     for c in cands)
                elapsed = time.monotonic() - self.task_started
                time_left = self.max_duration_s <= 0.0 or elapsed < self.max_duration_s
                if time_left:
                    if self.uses_nav2:                   # 2026-12-02 WangZX: hybrid recovers like nav2
                        now = time.monotonic()
                        if self.nav2_fallback_request is None:
                            self.nav2_fallback_request = now
                        if (ranking.get("viewpoint_request") != self.nav2_fallback_request
                                and now - self.nav2_fallback_request < self.candidate_wait_s):
                            self.state.update(phase="waiting_viewpoints",
                                              message="AUTO: scoring new viewpoints in reachable free space")
                            return
                        # 2026-12-03 WangZX: an ObjectNav that may give up skips the backtracks unless the
                        # executor is strict nav2 (reachable-only, where another pose changes reachability)
                        self.recover_nav2(robot, backtrack=not self.may_give_up() or self.task_executor == "nav2")
                        return
                    # Pose-graph viewpoints are published by info_gain_node and pass through
                    # the same geometric + semantic scoring as frontier candidates. If none
                    # remain selectable, rescan here and wait for refreshed observations.
                    if self.may_give_up() and self.scanned_here(robot):
                        self.state.update(phase="blocked", candidate_id=None,
                                          message="AUTO: nothing selectable after a scan here; waiting for the ranking")
                        return
                    if self.send_goto(robot, robot, None):
                        self.nav2_idle_scan = tuple(robot[:2])
                        self.state.update(message="AUTO: no selectable viewpoint; scanning here")
                        self.get_logger().info(
                            "no selectable gain viewpoint before task deadline; requesting an in-place scan",
                            throttle_duration_sec=30.0)
                    return
                reason = ("gain candidates remain" if remaining_gain
                          else "no frontier candidates remain")
                self.state.update(phase="idle", candidate_id=None,
                                  message=f"AUTO: task time budget expired; {reason}; waiting for feed timeout")
                return
            vp = pick["viewpoint"]
            if pick.get("source") == "pose_graph_view":
                self.graph_goal_targets.add((round(float(vp[0]), 1), round(float(vp[1]), 1)))
            self.goto_candidate(robot, pick)

        # *****
        # Date: 2026-12-01
        # Editor: WangZX
        # Remark: A ranking with nothing selectable left is the end of the search. For ObjectNav that is a
        #         failure, and waiting out task.max_duration_s changes nothing. The controller sends
        #         /action?act=abort and the feed ends the task with reason task_failed, which the episode runner
        #         scores as an ordinary failed episode.
        #         2026-12-03: event-based instead of a 60 s timer, see give_up_when_exhausted.
        # *****
        def may_give_up(self):
            return self.task_mode == "ObjectNav" and self.give_up_when_exhausted

        def scanned_here(self, robot):
            return (robot is not None and self.nav2_idle_scan is not None
                    and math.dist(robot[:2], self.nav2_idle_scan) <= self.goal_tol)

        def give_up_if_exhausted(self, robot, ranking, fresh):
            """True once the task has been (or is being) aborted; False = keep recovering."""
            if self.gave_up:
                return True
            if not self.may_give_up() or not fresh or not self.scanned_here(robot):
                return False
            # 2026-12-14 WangZX: nothing left to explore -> retry the deferred targets before aborting; one that
            # info_gain no longer lists (still deferred 15 s after being forced) is given up for good
            if self.object_deferred:
                now = time.monotonic()
                fresh_force = [d for d in self.object_deferred.values() if d.get("forced") is None]
                for d in fresh_force:
                    d["forced"] = now
                if fresh_force:
                    self.checked_match = None
                    return False
                if any(now - d["forced"] < 15.0 for d in self.object_deferred.values()):
                    return False
                for oid, d in list(self.object_deferred.items()):
                    del self.object_deferred[oid]
                    self.give_up(d["object"], "deferred and no longer offered")
            if self.uses_nav2:
                # the sampled viewpoints must have been offered too: the ranking answered this request, or
                # info_gain had twice the candidate wait to do so
                request = self.nav2_fallback_request
                if request is None or (ranking.get("viewpoint_request") != request
                                       and time.monotonic() - request < 2.0 * self.candidate_wait_s):
                    return False
            self.gave_up = True
            try:
                result = self._http("/action?act=abort")
            except Exception as exc:                      # the next tick retries
                self.gave_up = False
                self.get_logger().warn(f"abort failed to send: {exc}", throttle_duration_sec=10.0)
                return False
            if not result.get("success", True):
                self.gave_up = False
                self.state.update(candidate_id=None, message="AUTO: abort refused by the feed")
                return False
            self.get_logger().info("no frontier or viewpoint above the utility threshold after a scan in place: "
                                   "aborting the task")
            self.state.update(phase="failed", candidate_id=None, target=None,
                              message="AUTO: gave up (nothing left to explore)")
            return True

        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: True while the robot should stay put for the anchor initialisation (see anchor_hold_s).
        #         Ends for good when the anchor is ready or failed, or when the hold times out.
        # *****
        def hold_for_anchor(self, got):
            a = ((got[1] if got else None) or {}).get("anchor") or {}
            if a.get("state") in ("ready", "failed"):
                self.anchor_hold_done = True
                if self.anchor_hold_t0 is not None:
                    self.get_logger().info(f"anchor {a.get('state')} (mode {a.get('mode')}) after "
                                           f"{time.monotonic() - self.anchor_hold_t0:.0f}s hold; exploring")
                return False
            now = time.monotonic()
            if self.anchor_hold_t0 is None:
                self.anchor_hold_t0 = now
                self.get_logger().info(f"holding up to {self.anchor_hold_s:.0f}s for the anchor initialisation "
                                       f"(stage {a.get('stage', '?')})")
            waited = now - self.anchor_hold_t0
            if waited >= self.anchor_hold_s:
                self.anchor_hold_done = True
                self.get_logger().warn(f"anchor still {a.get('stage', 'initialising')} after {waited:.0f}s; "
                                       "exploring with the LOST semantic gain until it is ready")
                return False
            self.state["message"] = (f"AUTO: waiting for the anchor prior ({a.get('stage', 'init')}, "
                                     f"{waited:.0f}/{self.anchor_hold_s:.0f}s)")
            return True

        def try_local_retrace(self, robot):
            if len(self.nav2_backtrack_attempts) >= 3:
                return False
            retrace = next((xy for xy in reversed(self.visited)
                            if 0.25 <= math.dist(xy, robot[:2]) <= 0.50
                            and all(math.dist(xy, past) > 0.2 for past in self.nav2_backtrack_attempts)), None)
            if retrace is None or not self.send_goto(robot, retrace, None, retrace=True):
                return False
            self.nav2_backtrack_attempts.append(tuple(retrace))
            self.state["message"] = "AUTO: retracing to a nearby visited pose in Habitat"
            return True

        def try_backtrack_nav2(self, robot):
            if len(self.nav2_backtrack_attempts) >= 3:
                return False
            retreat = backtrack_viewpoint(self.visited, robot[:2],
                                          self.blacklist + self.nav2_backtrack_attempts,
                                          self.blacklist_radius, self.goal_tol)
            if retreat is None or not self.send_goto(robot, retreat, None):
                return False
            self.nav2_backtrack_attempts.append(tuple(retreat))
            self.state.update(message="AUTO: backtracking to a visited pose")
            return True

        def recover_nav2(self, robot, backtrack=True):
            if backtrack and self.try_backtrack_nav2(robot):
                return
            if self.nav2_idle_scan is None or math.dist(robot[:2], self.nav2_idle_scan) > self.goal_tol:
                if self.send_goto(robot, robot, None):
                    self.nav2_idle_scan = tuple(robot[:2])
                    return
            self.state.update(phase="blocked", candidate_id=None,
                              message="AUTO: no selectable frontiers after recovery; waiting for new candidates")

        def goto_candidate(self, robot, cand):
            """Goto to a ranked candidate; in heading mode with its best heading (2026-12-03 WangZX)."""
            yaw = cand.get("best_yaw")
            if getattr(self, "heading_mode", "scan360") == "fov" and isinstance(yaw, (int, float)):
                # 2026-12-15 WangZX: look-up frames after the dwell when info_gain_node asks for them
                look, extra = cand.get("look_up_frames"), {}
                if isinstance(look, (int, float)) and look > 0:
                    extra = {"look_up": int(look), "look_up_deg": cand.get("look_up_deg")}
                sent = self.send_goto(robot, cand["viewpoint"], cand.get("id"), yaw=float(yaw),
                                      dwell=self.heading_dwell_frames, **extra)
                if sent and cand.get("rectify") == "verify":     # 2026-12-16 WangZX: focus confirmation
                    self.confirm_view_xy = [float(cand["viewpoint"][0]), float(cand["viewpoint"][1])]
                return sent
            return self.send_goto(robot, cand["viewpoint"], cand.get("id"))

        # *****
        # Date: 2026-12-16
        # Editor: WangZX
        # Remark: Publish the confirmation view stamp once the verify goto in flight is dwelling at its
        #         viewpoint (feed phase "scan", same target). The stamp is this node's ROS clock, the clock the
        #         feed stamps its frames with, so the first frame captured after it is a dwell frame.
        # *****
        def confirm_view_check(self, active):
            xy = getattr(self, "confirm_view_xy", None)
            if xy is None or not active or active.get("phase") != "scan":
                return False
            target = active.get("target_ros") or []
            if len(target) < 2 or math.dist(target[:2], xy) > 0.05:
                return False
            stamp = self.get_clock().now().nanoseconds * 1e-9
            msg = String()
            msg.data = json.dumps({"confirmation_view_stamp": stamp, "source": "verify_view",
                                   "viewpoint": [round(xy[0], 3), round(xy[1], 3)]})
            self.pub_confirm_view.publish(msg)
            self.confirm_view_xy = None
            self.get_logger().info(f"[CONFIRM-VIEW] verify view reached at ({xy[0]:.2f}, {xy[1]:.2f}); "
                                   f"confirmation frame requested after {stamp:.3f}")
            return True

        def send_goto(self, robot, xy, cid, retrace=False, yaw=None, dwell=None, look_up=None, look_up_deg=None):
            params = {"act": "goto", "x": f"{xy[0]:.3f}", "y": f"{xy[1]:.3f}", "z": f"{robot[2]:.3f}"}
            if retrace:
                params["retrace"] = 1
            if yaw is not None:                         # 2026-12-03 WangZX: heading mode
                params["yaw"] = f"{yaw:.4f}"
                params["amount"] = int(dwell or 1)
                if look_up:                             # 2026-12-15 WangZX: look-up frames after the dwell
                    params["look_up"] = int(look_up)
                    if isinstance(look_up_deg, (int, float)):
                        params["look_up_deg"] = f"{float(look_up_deg):.1f}"
            q = urllib.parse.urlencode(params)
            try:
                result = self._http("/action?" + q)
                if not result.get("success", True):
                    return False
            except Exception as exc:
                self.get_logger().warn(f"auto goto failed to send: {exc}", throttle_duration_sec=10.0)
                return
            self.auto_target = [float(xy[0]), float(xy[1])]
            if cid is not None and getattr(self, "rect_on", False):          # 2026-12-14 WangZX: P3 L1
                self.rect_targets = (self.rect_targets + [(float(xy[0]), float(xy[1]))])[-8:]
            self.dwell_goto, self.dwell_arrival = yaw is not None, None      # 2026-12-03 WangZX
            self.confirm_view_xy = None       # 2026-12-16 WangZX: goto_candidate sets it again for a verify view
            self.nav2_replacement = None
            self.nav2_fallback_request = None
            # Wait for the feed to report the new goto (or to refuse it) before sending another.
            self.sent_at = time.monotonic()
            self.goto_end = time.monotonic() + 1e6
            self.state.update(candidate_id=cid, target=[round(xy[0], 2), round(xy[1], 2)],
                              target_yaw=None if yaw is None else round(float(yaw), 4),
                              message=f"AUTO: goto {'F%s' % cid if cid is not None else 'here'}")
            description = f"F{cid}" if cid is not None else "recovery waypoint"
            if yaw is not None:
                description += f", heading {math.degrees(yaw):.0f} deg, dwell {int(dwell or 1)} frames"
                if look_up:                             # 2026-12-15 WangZX
                    description += (f", look up {int(look_up)} frames"
                                    + (f" at {float(look_up_deg):+.0f} deg"
                                       if isinstance(look_up_deg, (int, float)) else ""))
            if retrace:
                description = "local retrace"
            elif cid is None and math.dist(robot[:2], xy[:2]) <= self.goal_tol:
                description = "scan in place"
            self.get_logger().info(f"auto goto -> {description} "
                                   f"({xy[0]:.2f}, {xy[1]:.2f})")
            return True

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Lifecycle P3 L1 Monitor / Rectify (see __init__). One action at a time: an action in flight is
        #         judged (moved l1_success_move_m within l1_success_s, or a goto reached); a failed one is followed
        #         by the next action of the ladder for the same anomaly; an exhausted ladder escalates to L2.
        # *****
        def rectify_step(self, robot, active, reached, failed_xy):
            from hylr_rectify import (detect_oscillation, detect_repeat_failure, detect_stuck, judge_l1,
                                      log_monitor)
            if robot is None:
                return False
            now = time.time()
            if self.rect_attempt is not None:
                done, ok, why = judge_l1(self.rect_attempt, robot[:2], now, reached, self.recovery)
                if not done:
                    return False
                event = self.rect_attempt.event
                self.rect_finish(ok, why)
                if ok:
                    return False
                return self.rect_act(event, robot, active)
            if now < self.rect_quiet_until:
                return False
            event = None
            if active and active.get("phase") != "scan":
                event = detect_stuck(self.rect_track, now, self.recovery)
            if event is None and failed_xy is not None:
                event = detect_repeat_failure(self.rect_failures, failed_xy, self.recovery)
            if event is None:
                event = detect_oscillation(self.rect_targets, self.recovery)
                if event is not None:
                    self.rect_targets.clear()
            if event is None:
                return False
            self.rect_track = []
            self.get_logger().warn(log_monitor(event))
            return self.rect_act(event, robot, active)

        def rect_key(self, event):
            from hylr_rectify import event_key, room_context
            grid, res, ox, oy = None, 0.05, 0.0, 0.0
            if self.map is not None and self.map.info.width > 0:
                info = self.map.info
                grid = np.asarray(self.map.data, dtype=np.int16).reshape(info.height, info.width)
                res, ox, oy = info.resolution, info.origin.position.x, info.origin.position.y
            doc = None
            try:
                out_dir = os.environ.get("GRAPH_API_OUTPUT_DIR") or os.environ.get("LOST3DSG_OUTPUT_DIR") or "output"
                doc = json.loads((Path(out_dir) / "room.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            _, rtype, doors = room_context(doc, event.xy)
            event.room_type = event.room_type or rtype
            encoder = self.rect_encoder if (self.rect_encoder is not None
                                            and self.rect_encoder.model is not None) else None
            return event_key(event, encoder, grid, res, ox, oy, doors)

        def rect_open_memory(self):
            if self.rect_memory is None:
                from hylr_memory import experience_path, write_enabled
                from hylr_rectify import ExperienceMemory
                self.rect_memory = ExperienceMemory(experience_path(self.rect_lifecycle), self.recovery,
                                                    writable=write_enabled(self.rect_lifecycle))
            return self.rect_memory

        def rect_act(self, event, robot, active):
            from hylr_rectify import Attempt, choose_action, log_escalate, log_hold, log_rectify
            if event.xy is None:
                event.xy = (float(robot[0]), float(robot[1]))
            key = self.rect_key(event)
            memory = self.rect_open_memory()
            available = {"backtrack", "rotate_scan", "blacklist"} | ({"switch_driver"} if self.uses_nav2 else set())
            while True:
                choice = choose_action(event, key, memory, self.rect_history, self.recovery, available)
                if choice is None and not self.rect_history.failed(event.cluster()):
                    # 2026-12-14 WangZX: nothing ran and failed -> no hand-over to L2
                    self.get_logger().warn(log_hold(event, self.rect_history.actions(event.cluster())))
                    self.rect_status = {"active": False, "level": event.level, "type": event.type,
                                        "action": None, "how": "hold", "cause": event.cause}
                    self.rect_quiet_until = time.time() + 10.0
                    return False
                if choice is None:
                    nxt = event.escalate()
                    self.get_logger().warn(log_escalate(event, nxt))
                    self.rect_escalate = dict(nxt.to_dict(), id=f"{event.type}@{time.time():.1f}") if nxt else None
                    self.rect_status = {"active": False, "level": event.level, "type": event.type,
                                        "action": None, "how": "exhausted", "cause": event.cause}
                    self.rect_quiet_until = time.time() + 10.0
                    return False
                detail = self.rect_execute(choice["action"], event, robot, active)
                if detail is None:
                    self.rect_history.add(event.cluster(), choice["action"], "unavailable")
                    continue
                self.get_logger().warn(log_rectify(event, choice, detail))
                self.rect_attempt = Attempt(event, choice, key, start_xy=tuple(robot[:2]))
                self.rect_status = self.rect_attempt.status()
                return True

        def rect_execute(self, action, event, robot, active):
            """Run one L1 action; a short description, or None when it cannot run here."""
            if action == "backtrack":
                if not self.try_backtrack_nav2(robot):
                    return None
                xy = self.nav2_backtrack_attempts[-1]
                return f"to ({xy[0]:.1f}, {xy[1]:.1f})"
            if action == "rotate_scan":
                if not self.send_goto(robot, robot, None):
                    return None
                self.nav2_idle_scan = tuple(robot[:2])
                return "in place"
            if action == "switch_driver":
                self.nav2_cooldown_until = time.monotonic() + max(30.0, self.nav2_cooldown_s)
                if active and active.get("seq") is not None:
                    self.hybrid_primitive_seqs.add(active.get("seq"))
                    self.hybrid_key = None
                elif event.xy is not None and not self.send_goto(robot, event.xy, None):
                    return None
                return "grid planner (Nav2 paused)"
            if action == "blacklist":
                target = list(event.xy) if event.xy is not None else (list(self.auto_target) if self.auto_target
                                                                       else None)
                if target is None:
                    return None
                self.blacklist.append(target)
                if active:
                    self.send_goto(robot, robot, None)
                return f"({target[0]:.1f}, {target[1]:.1f})"
            return None

        def rect_finish(self, ok, why):
            from hylr_rectify import log_outcome
            att = self.rect_attempt
            self.rect_attempt = None
            entry = None
            if self.rect_memory is not None:
                entry = self.rect_memory.record(att.key, att.event, att.action, ok,
                                                {"node": "controller", "executor": self.task_executor})
            self.rect_history.add(att.event.cluster(), att.action, "success" if ok else "failed")
            self.get_logger().warn(log_outcome(att.event, att.action, ok, why, entry))
            self.rect_status = dict(att.status(), active=False, outcome="success" if ok else "failed", why=why)
            if ok:
                self.rect_quiet_until = time.time() + 5.0
                self.rect_track = []

        def publish_status(self):
            out = dict(self.state, stamp=time.time())
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Also publish the points auto mode skips (blacklisted + reached targets) and the skip radius,
            #         so the BEV can mark skipped candidates and star the candidate actually chosen (the gold star
            #         used to follow info_gain's best_id even when the controller had skipped it).
            # *****
            out["skipped"] = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.blacklist + self.reached]
            # 2026-12-14 WangZX: deferred (not yet reachable) targets and the P3 target_unreachable action
            if self.object_deferred:
                out["deferred_objects"] = [{"object_id": oid, "label": d["object"].get("label"),
                                            "retry": self.object_defer_count.get(oid, 0)}
                                           for oid, d in self.object_deferred.items()]
            if self.rect_target_status:
                out["rectify_target"] = self.rect_target_status
            out["skip_radius_m"] = self.blacklist_radius
            # 2026-12-10 WangZX: lifecycle P1 -- objects given up on, by position (info_gain_node's reject set)
            if self.given_up_objects:
                out["given_up_objects"] = list(self.given_up_objects.values())
            out["executor"] = self.task_executor
            if self.hybrid_key is not None:            # 2026-12-02 WangZX: driver of the current segment
                out["driver"] = self.hybrid_mode
            if self.nav2_fallback_request is not None:
                out["viewpoint_request"] = self.nav2_fallback_request
            # 2026-12-14 WangZX: lifecycle P3 -- L1 rectify state, the hand-over to L2, the last arrival
            if getattr(self, "rect_on", False):
                out["rectify"] = dict(self.rect_status or {"active": False}, escalate=self.rect_escalate)
                out["last_reached"] = self.last_reached
            text = json.dumps(out)
            self.pub_status.publish(String(data=text))

    return ExplorationController


def main(args=None):
    import rclpy
    rclpy.init(args=args)
    try:
        node = _node_class()()
    except Exception:
        traceback.print_exc()
        from rclpy.node import Node
        node = Node("exploration_controller_node")
        node.get_logger().error("exploration controller disabled for this run: start-up failed (traceback above)")
    from rclpy.executors import ExternalShutdownException
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
