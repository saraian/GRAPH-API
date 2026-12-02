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

import cv2
import numpy as np

from frontier_extractor import GridInfo, cells_to_world, world_to_cell
from grid_planner import build_costmap, plan_partial, plan_path, planner_params

STATUS_TOPIC = "/exploration/status"
CANDIDATES_TOPIC = "/exploration/candidates"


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


def choose_candidate(candidates, blacklist, radius_m):
    """Highest-utility candidate whose viewpoint is not within radius_m of a blacklisted point."""
    for c in sorted(candidates or [], key=lambda c: -float(c.get("utility", 0.0))):
        vp = c.get("viewpoint") or []
        if len(vp) < 2:
            continue
        if any(math.hypot(vp[0] - b[0], vp[1] - b[1]) <= radius_m for b in blacklist):
            continue
        return c
    return None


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
            self.task_executor = str(task.get("executor") or "primitive")
            ecfg = cfg.get("exploration") or {}
            acfg = ecfg.get("auto") or {}
            self.pparams = planner_params(ecfg.get("planner") or {})
            self.fparams = dict(ecfg.get("frontier") or {})
            self.replan_period = float((ecfg.get("planner") or {}).get("replan_period_s", 1.0))
            self.poll_period = 1.0 / max(0.5, float(acfg.get("poll_hz", 5.0)))
            self.max_failures = int(acfg.get("max_failures", 2))
            self.blacklist_radius = float(acfg.get("blacklist_radius_m", 0.5))
            self.goal_tol = float(acfg.get("goal_tol_m", 0.3))
            self.candidate_wait_s = float(acfg.get("candidate_wait_s", 8.0))
            self.world = (cfg.get("tf") or {}).get("world_frame", "map")
            bev = cfg.get("bev") or {}
            self.base = bev.get("base_frame", "base_link")
            self.map_topic = bev.get("map_topic", "/rtabmap/map")
            self.feed = feed_url(cfg)
            self.active = self.task_mode != "Building"
            if not self.active:
                self.get_logger().info(f"exploration controller idle (task={self.task_mode})")
                return
            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.pub_status = self.create_publisher(String, STATUS_TOPIC, latched)
            self.buffer = Buffer()
            self.listener = TransformListener(self.buffer, self)
            self.map = None
            self.cost = None
            self.cost_key = None
            self.cost_info = None
            self.candidates = None            # (receive time, payload)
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
            self.max_pursuits = int((task.get("objectnav") or {}).get("max_pursuits", 3))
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
            self.give_up_after_s = float(objectnav.get("give_up_after_s", 60.0))
            self.empty_since = None
            self.gave_up = False
            self.visited = []
            # Goto bookkeeping
            self.planned_seq = None
            self.last_plan = 0.0
            self.prev_seq = None
            self.goto_end = time.monotonic()
            self.auto_target = None           # [x, y] of the goto this node sent, until it ends
            self.sent_at = None               # when that goto was sent, until the feed reports it
            self.bootstrapped = False         # the one scan-in-place used when nothing is ranked yet
            self.failures = {}                # rounded target -> count
            self.blacklist = []
            self.reached = []                 # targets of gotos that were reached (skipped like the blacklist)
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
            self.create_timer(self.poll_period, self.tick)
            self.get_logger().info(f"exploration controller active (task={self.task_mode}, executor="
                                   f"{self.task_executor}, feed={self.feed}) planner={self.pparams}")

        # ---- inputs -------------------------------------------------------------------------------
        def on_map(self, msg):
            self.map = msg

        def on_candidates(self, msg):
            try:
                self.candidates = (time.monotonic(), json.loads(msg.data))
            except ValueError:
                pass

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

        def plan_and_post(self, seq, target, robot, object_box=None):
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
                    res, why = plan_path(cost, info, robot[:2], target[:2], self.pparams)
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
                        body, length = {"seq": seq, "points": res["points"]}, res["length_m"]
            ms = (time.perf_counter() - t0) * 1000.0
            try:
                self._http("/goto_path", body)
            except Exception as exc:
                self.get_logger().warn(f"POST /goto_path failed: {exc}", throttle_duration_sec=10.0)
                return
            self.planned_seq, self.last_plan = seq, time.monotonic()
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
            self.state["auto"] = auto
            if self.target_found_sent:
                return
            if self.task_mode == "ObjectNav":
                if not auto:
                    if self.object_approach is not None:
                        self.goto_end = time.monotonic()
                    self.object_approach = None
                elif self.object_step(robot, active, st):
                    return
            seq = active.get("seq") if active else None
            # A goto ended (or was replaced): remember when, and count failures of this node's own gotos.
            if self.prev_seq is not None and seq != self.prev_seq:
                self.goto_end = time.monotonic()
                last = st.get("last") or {}
                outcome = last.get("outcome")
                self.state["last_outcome"] = (outcome + (f": {last.get('detail')}" if last.get("detail") else "")
                                              if outcome else None)
                # A reached target is skipped from now on: a stale ranking (or a frontier that stays after the
                # scan) must not send the robot back to a place it has already scanned from.
                if outcome == "reached" and last.get("target_ros"):
                    self.reached.append(list(last["target_ros"][:2]))
                # Only a goto that ended counts; one replaced by a newer goto (a manual click) did not fail.
                if self.auto_target is not None and seq is None and outcome and outcome != "reached":
                    key = (round(self.auto_target[0], 1), round(self.auto_target[1], 1))
                    self.failures[key] = self.failures.get(key, 0) + 1
                    if self.failures[key] >= self.max_failures:
                        self.blacklist.append(list(self.auto_target))
                        self.get_logger().warn(f"candidate at ({self.auto_target[0]:.2f}, "
                                               f"{self.auto_target[1]:.2f}) blacklisted after "
                                               f"{self.failures[key]} failures")
                self.auto_target = None
            self.prev_seq = seq
            # A goto this node sent but the feed never started (refused: off navmesh, off storey): count it as
            # ended once the feed has had time to report it.
            if self.sent_at is not None:
                if seq is not None:
                    self.sent_at = None
                elif time.monotonic() - self.sent_at > 3.0:
                    self.sent_at = None
                    self.goto_end = time.monotonic()
                    last = st.get("last") or {}
                    self.state["last_outcome"] = f"{last.get('outcome', 'refused')}: {last.get('detail', '')}"
                    if self.auto_target is not None:
                        self.blacklist.append(list(self.auto_target))
                        self.get_logger().warn(f"auto goto to ({self.auto_target[0]:.2f}, "
                                               f"{self.auto_target[1]:.2f}) was not started by the feed; "
                                               "blacklisted")
                    self.auto_target = None

            if active:
                target = active.get("target_ros") or [0.0, 0.0, 0.0]
                self.state.update(phase=active.get("phase"), target=[round(target[0], 2), round(target[1], 2)])
                executor = st.get("executor") or self.task_executor
                if (active.get("phase") == "travel" and executor == "primitive" and robot is not None
                        and (seq != self.planned_seq or time.monotonic() - self.last_plan >= self.replan_period)):
                    self.plan_and_post(seq, target, robot)
                self.state["message"] = ("AUTO" if auto else "MANUAL") + f" goto #{seq} {active.get('phase')}"
                return

            self.state.update(phase="idle", target=None, path_len_m=None)
            if not auto:
                self.state.update(candidate_id=None, message="MANUAL: waiting for a BEV click or AUTO")
                return
            self.auto_step(robot)

        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: The match to act on: the nearest accepted one that has not been given up.
        # *****
        def pick_found(self, payload):
            if not payload.get("target_found"):
                return None
            rows = payload.get("found_candidates") or [payload.get("found_object")]
            return next((r for r in rows if isinstance(r, dict) and r.get("bbox")
                         and r.get("object_id") not in self.object_given_up), None)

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
            msg = (f"ObjectNav: heading toward {found['label']} (not reachable yet), via F{best[1].get('id')} "
                   f"[{pursuit['tries'] + 1}/{self.max_pursuits}]")
            self.state.update(phase="pursue", message=msg)
            self.get_logger().info(msg)
            return True

        def give_up(self, found, why):
            self.object_given_up.add(found["object_id"])
            self.object_pursuit = None
            self.goto_end = time.monotonic()
            self.state.update(phase="idle", message=f"ObjectNav: gave up {found['label']} ({why}); searching")
            self.get_logger().warn(f"ObjectNav: gave up {found['label']} {found['object_id']}: {why}")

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
                if (active.get("phase") == "travel" and robot is not None
                        and (status.get("executor") or self.task_executor) == "primitive"
                        and (active["seq"] != self.planned_seq
                             or time.monotonic() - self.last_plan >= self.replan_period)):
                    # 2026-11-26 WangZX: a direct leg plans around the object's box like the approach does
                    self.plan_and_post(active["seq"], p["goal"], robot,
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
            if p["tries"] >= self.max_pursuits:
                self.give_up(found, f"not reachable after {p['tries']} frontiers")
                return False
            if robot is not None and self.candidates:
                goal = self.try_approach(robot, found)
                if goal is not None:
                    self.object_pursuit = None
                    return self.start_approach(robot, found, goal)
                if self.start_pursuit(robot, found, self.candidates[1]):
                    return True
            self.give_up(found, "no reachable frontier toward it")
            return False

        def start_approach(self, robot, found, goal):
            if not self.send_goto(robot, goal, None):
                return False
            self.object_approach = {"goal": goal, "object": found, "sent": time.monotonic(), "seq": None}
            # This goto supersedes the frontier goto and owns its own acknowledgement and retries.
            self.auto_target = self.sent_at = self.prev_seq = None
            self.state.update(phase="approach", message=f"ObjectNav: approaching {found['label']}")
            return True

        def object_step(self, robot, active, status):
            approach = self.object_approach
            if approach is None and self.object_pursuit is not None:
                return self.pursuit_step(robot, active, status)
            if approach is None:
                if not self.candidates or robot is None or self.map is None:
                    return False
                received, payload = self.candidates
                found = self.pick_found(payload)
                if not found or self.checked_match == received:
                    return False
                # 2026-11-25 WangZX: freshness of the found decision itself (info_gain's stamp), not of the
                # frontier set, which is not re-published while the map stands still
                stamp = payload.get("stamp") or payload.get("frontier_stamp") or 0
                if time.time() - stamp > max(3.0, self.candidate_wait_s):
                    return False
                if self.costmap()[0] is None:
                    return False
                goal = self.try_approach(robot, found)
                self.checked_match = received
                if goal is None:
                    return self.start_pursuit(robot, found, payload) or (
                        self.give_up(found, "no reachable frontier toward it") or False)
                if not self.send_goto(robot, goal, None):
                    return False
                approach = {"goal": goal, "object": found, "sent": time.monotonic(), "seq": None}
                self.object_approach = approach
                # This goto supersedes the frontier goto and owns its own acknowledgement and retries.
                self.auto_target = self.sent_at = self.prev_seq = None
                self.state.update(phase="approach", message=f"ObjectNav: approaching {found['label']}")
                return True

            goal, found = approach["goal"], approach["object"]
            xy = (active or {}).get("target_ros") or []
            matches = len(xy) >= 2 and math.dist(xy[:2], goal) < 0.002
            if matches:
                approach["seq"] = active["seq"]
            if robot is not None and approach["seq"] is not None and self.map is not None:
                box = found["bbox"]
                cost, info = self.costmap()
                tolerance = self.goal_tol
                if (cost is not None and math.dist(robot[:2], goal) <= tolerance
                        and self.pparams["robot_radius_m"] <= object_clearance(*robot[:2], box)
                        <= self.object_standoff + tolerance
                        and clear_to_object(np.asarray(self.map.data).reshape(cost.shape), info,
                                            robot[:2], box, self.fparams.get("occ_thresh", 65))):
                    result = self._http("/action?act=task_done")
                    if result.get("success"):
                        self.target_found_sent = True
                        self.state.update(phase="target_found", target=None, candidate_id=None,
                                          message=f"ObjectNav: reached {found['label']}")
                    return True
            if matches:
                seq = active["seq"]
                if (active.get("phase") == "travel" and robot is not None
                        and (status.get("executor") or self.task_executor) == "primitive"
                        and (seq != self.planned_seq or time.monotonic() - self.last_plan >= self.replan_period)):
                    self.plan_and_post(seq, goal, robot, found["bbox"])
                return True
            if approach["seq"] is None and time.monotonic() - approach["sent"] < 3.0:
                return True
            self.object_attempts[found["object_id"]].append(goal)
            self.object_approach = None
            self.goto_end = time.monotonic()
            return False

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
            since_end = time.monotonic() - self.goto_end
            got = self.candidates
            fresh = got is not None and got[0] > self.goto_end
            if not fresh and since_end < self.candidate_wait_s:
                self.state["message"] = "AUTO: waiting for the candidate ranking after the scan"
                return
            if not self.anchor_hold_done and self.hold_for_anchor(got):
                return
            cands = (got[1].get("candidates") if got else None) or []
            pick = choose_candidate(cands, self.blacklist + self.reached, self.blacklist_radius)
            if pick is None:
                self.give_up_if_stuck()
                return
            self.empty_since = None
            vp = pick["viewpoint"]
            self.send_goto(robot, vp, pick.get("id"))

        # *****
        # Date: 2026-12-01
        # Editor: WangZX
        # Remark: A ranking with no reachable candidate left is the end of the search. For ObjectNav that is a
        #         failure, and waiting out task.max_duration_s changes nothing: the frontier set is empty, so no
        #         later tick can produce a candidate. After give_up_after_s the controller sends
        #         /action?act=abort and the feed ends the task with reason task_failed, which the episode runner
        #         scores as an ordinary failed episode. give_up_after_s = 0 keeps the old behaviour.
        # *****
        def give_up_if_stuck(self):
            now = time.monotonic()
            if self.empty_since is None:
                self.empty_since = now
            waited = now - self.empty_since
            if (self.give_up_after_s <= 0 or self.task_mode != "ObjectNav" or self.gave_up):
                self.state.update(candidate_id=None,
                                  message="AUTO: exploration complete (no reachable candidate left)")
                return
            if waited < self.give_up_after_s:
                self.state.update(candidate_id=None,
                                  message=(f"AUTO: nothing reachable left, giving up in "
                                           f"{self.give_up_after_s - waited:.0f}s"))
                return
            self.gave_up = True
            try:
                result = self._http("/action?act=abort")
            except Exception as exc:                      # the next tick retries
                self.gave_up = False
                self.get_logger().warn(f"abort failed to send: {exc}", throttle_duration_sec=10.0)
                return
            if not result.get("success", True):
                self.gave_up = False
                self.state.update(candidate_id=None, message="AUTO: abort refused by the feed")
                return
            self.get_logger().info(f"no reachable candidate for {waited:.0f}s: aborting the task")
            self.state.update(phase="failed", candidate_id=None, target=None,
                              message="AUTO: gave up (nothing left to explore)")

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

        def send_goto(self, robot, xy, cid):
            q = urllib.parse.urlencode({"act": "goto", "x": f"{xy[0]:.3f}", "y": f"{xy[1]:.3f}",
                                        "z": f"{robot[2]:.3f}"})
            try:
                result = self._http("/action?" + q)
                if not result.get("success", True):
                    return False
            except Exception as exc:
                self.get_logger().warn(f"auto goto failed to send: {exc}", throttle_duration_sec=10.0)
                return
            self.auto_target = [float(xy[0]), float(xy[1])]
            # Wait for the feed to report the new goto (or to refuse it) before sending another.
            self.sent_at = time.monotonic()
            self.goto_end = time.monotonic() + 1e6
            self.state.update(candidate_id=cid, target=[round(xy[0], 2), round(xy[1], 2)],
                              message=f"AUTO: goto {'F%s' % cid if cid is not None else 'here'}")
            self.get_logger().info(f"auto goto -> {'F%s' % cid if cid is not None else 'scan in place'} "
                                   f"({xy[0]:.2f}, {xy[1]:.2f})")
            return True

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
            out["skip_radius_m"] = self.blacklist_radius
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
