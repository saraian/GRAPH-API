#!/usr/bin/env python3
# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: ROS 2 node that scores every frontier candidate with the CRMI geometric gain (info_gain.py),
#         discounted by distance and reachability, and publishes the ranking as JSON and RViz markers.
#         Compute-and-display only: auto_goto is a reserved switch. ObjectNav can add LOST semantic
#         similarity to the geometric gain when a target is configured.
# *****
"""Information gain node.

Subscribes : /exploration/frontiers  std_msgs/String JSON from frontier_node (latched)
             /rtabmap/map             nav_msgs/OccupancyGrid (TRANSIENT_LOCAL + RELIABLE)
Publishes  : /exploration/candidates         std_msgs/String JSON
                 {stamp, frame_id, frontier_stamp, compute_ms, weights, best_id,
                  candidates[{id, viewpoint, reachable, distance_m, geo_gain_bits, sem_gain, utility, rank}]}
             /exploration/candidate_markers  visualization_msgs/MarkerArray

Like frontier_node, it never exits on its own (a required component exiting shuts the run down) and
stays idle in Building mode.
"""

import importlib
import json
import math
import os
import sys
import threading
import time
import traceback
from pathlib import Path

from frontier_extractor import GridInfo
from info_gain import (DEFAULT_GAIN_PARAMS, OBJECT_NAV_OBSERVATION_MAX_AGE_S,
                       SemanticGain, evaluate_candidates, cached_ontology_alignment,
                       recent_observation, room_type_for_candidate, sample_viewpoint_candidates,
                       SUNRGBDRoomPrior)
# 2026-11-25 WangZX: HyLR anchor template cache (task.objectnav.anchor.enabled)
from info_gain import AnchorGain, objects_in_camera_view

FRONTIERS_TOPIC = "/exploration/frontiers"
CANDIDATES_TOPIC = "/exploration/candidates"
MARKERS_TOPIC = "/exploration/candidate_markers"


def _load_cfg():
    try:
        from config import CFG
        return CFG
    except Exception:  # config is optional for --selfcheck
        return {}


def gain_params(icfg):
    """Flatten exploration.info_gain (top level + sensor + belief) onto DEFAULT_GAIN_PARAMS."""
    flat = {}
    for section in (icfg, icfg.get("sensor") or {}, icfg.get("belief") or {}):
        flat.update({k: v for k, v in section.items() if not isinstance(v, dict)})
    return {k: flat.get(k, v) for k, v in DEFAULT_GAIN_PARAMS.items()}


# *****
# Date: 2026-11-26
# Editor: WangZX
# Remark: A plain category name ("bed", "fire extinguisher", "tv_monitor") states no attribute, so the VLM
#         attribute extraction is skipped for it: that call shares the remote VLM with perception and took 5-97 s
#         in the runs of 2026-11-26, and the anchor cache lookup (and the controller's anchor hold) waited for it.
#         Plain = at most 3 words of letters, no colour / material / size / shape / relation / number word.
#         Anything else still goes through the VLM, which returns the clean label and the stated attributes.
# *****
_ATTRIBUTE_WORDS = frozenset("""
red green blue yellow white black brown grey gray orange pink purple beige cream silver golden gold dark light
colored coloured striped wooden wood metal metallic glass plastic leather fabric ceramic stone marble steel
cotton wicker rattan velvet small large big tall short long little huge tiny round square rectangular oval
near on in under next beside with by of at left right behind above below front back between inside outside
the a an this that my one two three first second third old new open closed empty full""".split())


def is_plain_target(text):
    words = str(text or "").strip().lower().replace("_", " ").replace("-", " ").split()
    return (0 < len(words) <= 3 and all(w.isalpha() for w in words)
            and not any(w in _ATTRIBUTE_WORDS for w in words))


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: A confusable class that is a kind of the target ("side table" for "table": the target's words end the
#         class's words, plurals folded) is not another class. Offered beside the target in the confirmation
#         multiple choice it wins on any distinctive table and rejects real targets, so it is not offered.
#         A sibling ("side table" for "coffee table") stays.
# *****
def label_words(text):
    words = str(text or "").strip().lower().replace("_", " ").replace("-", " ").split()
    return [w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words]


def narrower_class(name, target):
    """True when `name` names a kind of `target` (more words, ending with the target's)."""
    c, t = label_words(name), label_words(target)
    return bool(t) and len(c) > len(t) and c[-len(t):] == t

# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Group judge prompt. "Could this object reasonably be called a chair?" let a sofa seen from one arm end
#         through as "a single-seat upholstered chair" (00821, 2.46 m long). Now: is it a <target>, or another
#         kind that only resembles one; the crop may show part of it; the measured 3D size is given.
# *****
def group_judge_prompt(seen_label, target, aliases=(), extents=None):
    seen = str(seen_label or "").split("#", 1)[0].strip()
    also = f" (also known as: {', '.join(aliases)})" if aliases else ""
    try:
        dims = sorted((float(v) for v in extents), reverse=True) if extents else []
    except (TypeError, ValueError):
        dims = []
    size = (f" Its measured size is about {' x '.join(f'{v:.2f}' for v in dims[:3])} m (longest side first)."
            if len(dims) >= 3 and dims[0] > 0 else "")
    return (f"Look at the object in the centre of this image. It was detected as \"{seen}\". The crop may show "
            f"only part of it.{size}\nIs this object a \"{target}\"{also}? Answer \"no\" if it is a different "
            f"kind of object that only resembles a \"{target}\" or shares parts with one.\n"
            'Return JSON {"answer": "yes" or "no", "reason": "<at most 15 words>"}.')

# *****
# Date: 2026-11-27
# Editor: WangZX
# Remark: Evidence of one successful episode for the template write-back: room type of the reached object
#         (its box centre in a room.json polygon, via AnchorGain.room_at / rooms; the object's room_id when no
#         polygon is known), the carrier it rests on (anchor_template.support_carrier) and its measured size.
# *****
def success_evidence(found, objects, anchor_gain=None):
    import anchor_template as at
    b = found.get("bbox") or {}
    room_id = found.get("room_id")
    try:
        cx = (float(b["x_min"]) + float(b["x_max"])) / 2.0
        cy = (float(b["y_min"]) + float(b["y_max"])) / 2.0
        if anchor_gain is not None and anchor_gain.polygons:
            room_id = anchor_gain.room_at(cx, cy)
    except (KeyError, TypeError, ValueError):
        pass
    room_type = (anchor_gain.rooms.get(room_id) if anchor_gain is not None and room_id is not None else None)
    carrier, supporter, supporter_label = at.support_carrier(found, objects)
    return {"object_id": found.get("object_id"), "room_id": room_id, "room_type": room_type, "rel": "on",
            "carrier": carrier, "supporter": supporter, "supporter_label": supporter_label,
            "size_class": at.observed_size_class(b)}


def _yaw(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def _node_class():
    import numpy as np
    from geometry_msgs.msg import Point
    from nav_msgs.msg import OccupancyGrid
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from std_msgs.msg import ColorRGBA, String
    from visualization_msgs.msg import Marker, MarkerArray
    from lost3dsg.srv import QueryObjects
    from rtabmap_msgs.msg import MapGraph
    from rtabmap_topology import snapshot_from_msg, viewpoint_candidates

    class InfoGainNode(Node):
        def __init__(self):
            super().__init__("info_gain_node")
            cfg = _load_cfg()
            self.task = cfg.get("task") or {}
            self.task_mode = str(self.task.get("mode") or "Building")
            icfg = ((cfg.get("exploration") or {}).get("info_gain") or {})
            self.enabled = bool(icfg.get("enabled", True))
            self.min_period = float(icfg.get("min_period_s", 2.0))
            self.params = gain_params(icfg)
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: One sensing range for the geometric ray casting, the semantic object visibility and the BEV
            #         cone: exploration.info_gain.sensor.max_range_m (4 m = rtabmap Grid/RangeMax; detections are
            #         mostly 2.4-3.3 m away, 90% within 4-7 m). perception.fov_max_depth_m (1.8 m) is NOT used
            #         here: it is only the conservative "seen but gone" removal range.
            # *****
            objectnav_cfg = ((self.task.get("objectnav") or {})
                             if self.task_mode == "ObjectNav" else {})
            self.objectnav_target = str(objectnav_cfg.get("target") or "").strip()
            self.found_threshold = float(objectnav_cfg.get("found_threshold", 0.80))
            self.found_label_threshold = float(objectnav_cfg.get("found_label_threshold", 0.75))
            self.observation_max_age = float(objectnav_cfg.get(
                "observation_max_age_s", OBJECT_NAV_OBSERVATION_MAX_AGE_S))
            # 2026-12-03 WangZX: the freshness rule below follows the controller's arrival rule switch
            self.arrival_reobserve = bool(objectnav_cfg.get("arrival_reobserve", False))
            # *****************************************************************************************
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: HyLR lifecycle (task.objectnav.lifecycle; switches documented in graphapi.yaml).
            #         where   WhereBelief, built with the anchor hypotheses (belief bayes) -- init_anchor
            #         what    WhatBelief (confirm evidence), ObjectNav with a target only
            #         rejects RejectSet (reject_memory)
            #         record  EpisodeRecord <run>/memory/episode_record.json (episode_record)
            # *****************************************************************************************
            from hylr_belief import RejectSet, WhatBelief, lifecycle_params
            from hylr_memory import EpisodeRecord
            objectnav_task = bool(self.task_mode == "ObjectNav" and self.objectnav_target)
            self.lifecycle = lifecycle_params(objectnav_cfg.get("lifecycle"))
            self.belief_mode = str(self.lifecycle.get("belief") or "hard")
            self.confirm_mode = str(self.lifecycle.get("confirm") or "oneshot")
            self.where = None
            self.what = WhatBelief(self.lifecycle) if (objectnav_task and self.confirm_mode == "evidence") else None
            self.rejects = (RejectSet(float(self.lifecycle["reject_radius_m"]))
                            if (objectnav_task and self.lifecycle.get("reject_memory")) else None)
            self.record = EpisodeRecord(_output_dir(), enabled=objectnav_task and bool(
                self.lifecycle.get("episode_record", True)))
            self.record.set("run_id", _run_id())
            self.record.set("target", self.objectnav_target or None)
            self.record.set("switches", {k: self.lifecycle.get(k) for k in
                                         ("belief", "confirm", "reject_memory", "memory_write", "episode_record",
                                          "s_score")})
            self.z_alarmed = False
            self.seen_frontiers = False
            # *****************************************************************************************
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Lifecycle P2 -- route-aware Hybrid (task.objectnav.route; switches in graphapi.yaml).
            #         mode "greedy" keeps the pre-P2 ranking: no anchor viewpoints, no route ordering.
            # *****************************************************************************************
            from hylr_route import route_params
            self.route = route_params(objectnav_cfg.get("route"))
            self.route_mode = str(self.route.get("mode") or "greedy")
            self.record.set("route", {k: self.route.get(k) for k in
                                      ("mode", "coarse_res_m", "unknown_cost", "max_vertices",
                                       "hysteresis", "anchor_viewpoints")})
            self._coarse = None
            # *****************************************************************************************
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: Lifecycle P3 -- closed-loop Monitor / Rectify, levels L2-L4 (hylr_rectify.py;
            #         task.objectnav.recovery, mode off = behaviour before P3). L1 runs in the controller.
            #         L2 viewpoint: a reached viewpoint added less coverage than its expectation E^ predicted.
            #         L3 semantic: a mapped room contradicts the template (carrier missing / feasible carrier not
            #         in the template / no room type). L4 hypothesis: Z_t below z_alarm, or arrivals stagnate.
            #         Only L3 / L4 may call the LLM (llm_max_calls per episode).
            # *****************************************************************************************
            from hylr_rectify import RecoveryHistory, enabled as recovery_enabled, recovery_params
            self.recovery = recovery_params(objectnav_cfg.get("recovery"))
            self.rect_on = bool(objectnav_task and recovery_enabled(self.recovery))
            self.rect_memory = None
            self.rect_history = RecoveryHistory()
            self.rect_attempt = None
            self.rect_expect = {}             # rounded viewpoint -> {"expected": {inst: d}, "before", "labels"}
            self.rect_pending_l2 = None       # an arrival waiting for its look to be judged
            self.rect_arrivals = []           # (t, x, y, Z_t) of reached viewpoints
            self.rect_skip = []               # [x, y, radius] viewpoints skipped by L2 actions
            self.rect_extra = []              # [x, y] viewpoints added by L2 known_reachable
            self.rect_inbox = []              # ("reached" | "escalate", payload) from the controller status
            self.rect_seen = {"reached": None, "escalate": None}
            self.rect_llm_calls = 0
            self.rect_llm_busy = False
            self.rect_llm_result = None
            self.rect_reported = {}           # anomaly cluster -> last detection time
            self.rect_last_l3 = 0.0
            self.rect_unclassified = {}       # room id -> first time it was mapped and still unclassified
            self.rect_feasible = None
            self.rect_status = None
            self.rect_log = []                # recent events for the BEV anchor panel
            # *****
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: L2/verify (hylr_verify): a target candidate whose VLM "no" came from an unusable view (cut
            #         by the image border / tiny) is re-viewed instead of rejected: recrop -> approach_view ->
            #         alt_side_view; verify_negatives "no" answers on qualified views, or the exhausted ladder,
            #         reject it for good. Without recovery (mode off) the VLM verdict stays final, as before.
            # *****
            self.verify_inbox = []            # events queued by the confirm worker thread
            self.verify_tail = None           # hylr_verify.DetectionTail on the run's detections.jsonl
            self.verify_center = {}           # object id -> 3D centre (from the row the confirm was asked for)
            self.verify_negatives = {}        # object id -> VLM "no" answers on qualified views
            self.verify_asked = {}            # object id -> detection ids already shown to the VLM
            self.verify_vlm = {}              # object id -> {"state": pending | yes | no | error, ...}
            self.verify_sizes = {}            # frame id -> (width, height) or None
            self.verify_vp = None             # {"xy", "oid", "action"}: viewpoint of the action in flight
            self.verify_prev = None           # the previous one (alt_side_view avoids it)
            self.verify_lock = threading.Lock()   # the confirm worker and the ranking both read the archive
            self.rect_grid = None             # (grid, gi) of this ranking, for the viewpoint actions
            self.rect_robot = None
            self.record.set("recovery", {k: self.recovery.get(k) for k in
                                         ("mode", "top_n", "sim_reuse", "rho_plus", "rho_minus", "n_min",
                                          "capacity", "llm_max_calls", "experience_write")})
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: w_sem comes from exploration.info_gain.w_sem in graphapi.yaml; the hidden
            #         task.objectnav.semantic_weight override (code default 5.0) is removed. Without a target
            #         (Exploration, or ObjectNav with no target) there is nothing to match, so w_sem is 0.
            # *****
            if not (self.task_mode == "ObjectNav" and self.objectnav_target):
                self.params["w_sem"] = 0.0
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: ObjectNav heading mode (task.objectnav.heading_mode fov | scan360): candidates are scored
            #         per heading and carry best_yaw. Exploration keeps the 360 deg scan.
            # *****
            self.heading_mode = (str(objectnav_cfg.get("heading_mode") or "fov")
                                 if self.task_mode == "ObjectNav" else "scan360")
            self.params["heading_mode"] = self.heading_mode
            self.params["heading_turn_cost"] = float(objectnav_cfg.get("heading_turn_cost", 0.3))
            self.params["hfov_deg"] = float((cfg.get("habitat") or {}).get("hfov", 90.0))
            # *****
            # Date: 2026-12-15
            # Editor: WangZX
            # Remark: Look-up frames (task.objectnav.look_up): a heading goto may end with `frames` frames at
            #         `pitch_deg` (the feed raises the camera, then puts it back). Asked for on every heading
            #         candidate when the target is a high category (labels), and on the L2/verify viewpoint
            #         of a candidate cut by the top border.
            # *****
            from hylr_verify import LOOK_UP_LABELS, high_label
            look_cfg = objectnav_cfg.get("look_up") or {}
            self.look_up = {"on": bool(look_cfg.get("enabled", True)) and self.heading_mode == "fov",
                            "frames": max(0, int(look_cfg.get("frames", 3))),
                            "deg": float(look_cfg.get("pitch_deg", 10.0)),
                            "labels": list(look_cfg.get("labels") or LOOK_UP_LABELS)}
            self.look_up["on"] = self.look_up["on"] and self.look_up["frames"] > 0
            self.target_high = bool(self.look_up["on"] and self.task_mode == "ObjectNav"
                                    and high_label(self.objectnav_target, self.look_up["labels"]))
            if self.target_high:
                self.get_logger().info(f"[HyLR][LOOKUP] target {self.objectnav_target!r} is a high category: "
                                       f"every heading goto ends with {self.look_up['frames']} frames at "
                                       f"{self.look_up['deg']:+.0f} deg")
            self.world = (cfg.get("tf") or {}).get("world_frame", "map")
            self.map_topic = (cfg.get("bev") or {}).get("map_topic", "/rtabmap/map")
            self.active = self.enabled and self.task_mode != "Building"
            if not self.active:
                self.get_logger().info(
                    f"information gain idle (task={self.task_mode}, enabled={self.enabled})")
                return
            if icfg.get("auto_goto"):
                self.get_logger().warn("exploration.info_gain.auto_goto is a reserved switch, not "
                                       "implemented: candidates are computed and displayed only")
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: ObjectNav semantic score compares visible scene-graph objects with the parsed target
            #         through LOST similarity. Target parsing and embedding warm-up run in a worker thread.
            # *****
            semantic_params = dict(icfg.get("semantic") or {})
            semantic_params.setdefault("label_threshold", self.found_label_threshold)
            self.semantic = SemanticGain(semantic_params)
            habitat = cfg.get("habitat") or {}
            perception = cfg.get("perception") or {}
            hfov = float(habitat.get("hfov", 90.0))
            width = max(1, int(habitat.get("width", 640)))
            height = max(1, int(habitat.get("height", 480)))
            vfov = math.degrees(2.0 * math.atan(math.tan(math.radians(hfov) / 2.0) * height / width))
            self.sem_context = {
                "target": (self.task.get("objectnav") or {}).get("target", ""),
                "target_fields": None,
                "target_parse_status": "pending",
                "objects": None,
                "rooms": [],
                "room_prior": None,
                "ontology_aligner": None,
                "ontology_alignment_cache": {},
                "ontology_alignment_lock": threading.RLock(),
                "ontology_alignment_status": "disabled",
                "camera": {
                    "hfov_deg": hfov,
                    "vfov_deg": vfov,
                    "pitch_deg": float(habitat.get("camera_pitch_deg", 0.0)),
                    "height_m": float(habitat.get("camera_height_m",
                                                  perception.get("floor_fallback_camera_height_m", 1.5))),
                    # *****
                    # Date: 2026-11-24
                    # Editor: WangZX
                    # Remark: Same sensing range as the geometric gain: exploration.info_gain.sensor.max_range_m.
                    # *****
                    "max_range_m": float(self.params["max_range_m"]),
                },
            }
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: The virtual camera of the visibility model needs its absolute map-frame height (the map
            #         floor is not at z=0). Read it from TF: map -> frames.agent_pose (the camera body), else
            #         map -> base_link plus the camera height above the base.
            # *****
            from tf2_ros import Buffer, TransformListener
            self.tf_buffer = Buffer()
            self.tf_listener = TransformListener(self.tf_buffer, self)
            self.camera_frame = str((cfg.get("frames") or {}).get("agent_pose") or "habitat_camera")
            self.base_frame = str((cfg.get("bev") or {}).get("base_frame") or "base_link")
            self.object_query = self.create_client(QueryObjects, "/graph/query_objects")
            self.object_query_period = 2.0
            self.last_object_query = 0.0
            self.object_query_pending = False
            # *****
            # Date: 2026-12-16
            # Editor: WangZX
            # Remark: Observe wait (task.objectnav.observe_wait). graph_processed_stamp: the newest detection batch
            #         object_manager_6 has put in the graph (/graph/perception_processed). objects_processed_stamp:
            #         the newest batch the last object answer includes (the value when its query was sent). The
            #         ranking reports the latter and how many target confirmations are pending, so the controller
            #         leaves a viewpoint only after the ranking has seen what was detected there.
            # *****
            self.graph_processed_stamp = None
            self.objects_processed_stamp = None
            self.object_query_processed = None
            if self.task_mode == "ObjectNav":
                from builtin_interfaces.msg import Time as TimeMsg
                self.create_subscription(TimeMsg, "/graph/perception_processed", self.on_perception_processed, 10)
            # *****
            # Date: 2026-11-26
            # Editor: WangZX
            # Remark: A scene-graph object query whose answer never arrives used to leave object_query_pending
            #         set for the whole run, so no further query was sent and the node saw NO object: run
            #         20261126_144412 (target pillow) had S = 0 in all 80 rankings and never found any of the 11
            #         pillows in the graph. A query unanswered after object_query_timeout_s is now dropped and
            #         re-sent, with a warning; the first answer and every change of the object count are logged.
            # *****
            self.object_query_timeout = 10.0
            self.object_query_future = None
            self.object_query_count = None
            self.object_generation = 0
            self.target_parse_thread = None
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: HyLR anchor template cache. One switch, task.objectnav.anchor.enabled: false keeps every
            #         behaviour above unchanged (no cache, no LLM, no hypotheses, LOST semantic gain); true runs
            #         the template lookup (mode T / mode L / fallback) after the target is parsed, scores
            #         frontiers with the anchor score and adds template aliases and a VLM check against
            #         confusable classes to the found test. Until the initialisation finishes, LOST is used.
            # *****
            self.anchor_cfg = dict(objectnav_cfg.get("anchor") or {})
            self.anchor_enabled = bool(self.task_mode == "ObjectNav" and self.objectnav_target
                                       and self.anchor_cfg.get("enabled", False))
            self.anchor = None
            self.anchor_gain = None
            # 2026-11-25 WangZX: where the initialisation is (lookup / scan / llm / ready / failed) and since when
            self.anchor_stage = {"stage": "lookup", "since": time.time()}
            self.deferred_l = None            # 2026-12-14 WangZX: background mode L (start_deferred_l)
            self.room_labels = {}
            self.room_polygons = {}
            self.confirm = {}
            self.veto_aligner = None          # 2026-12-02 WangZX: FOUND disjointness veto (disjoint_veto)
            self.vetoed = {}
            self.group_judge = {}             # 2026-12-03 WangZX: object_id -> VLM yes/no verdict (same-group)
            self.group_member = {}
            # *****
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: Target confirmation (task.objectnav.anchor). vlm_confirm "all": every candidate needs a VLM
            #         yes on its crop (multiple choice: target / confusable classes / none of these), confusable
            #         classes or not; a VLM timeout or error or a missing crop leaves it pending (neither accepted
            #         nor rejected) and the VLM is asked again after vlm_retry_s. "confusable" (old true): only
            #         when the template lists confusable classes, VLM failure -> the old rule. "off" (old false).
            #         size_gate "found": FOUND envelope check at confirmation (target_size): severe oversize ->
            #         not accepted in this ranking, mild oversize -> a VLM yes is required. Not a global filter.
            # *****
            from hylr_belief import vlm_confirm_mode
            self.vlm_mode = vlm_confirm_mode(self.anchor_cfg.get("vlm_confirm", True))
            self.vlm_retry_s = float(self.anchor_cfg.get("vlm_retry_s", 20.0))
            self.size_gate = str(self.anchor_cfg.get("size_gate", "off") or "off").strip().lower()
            self.size_severe = float(self.anchor_cfg.get("size_severe_factor", 2.0))
            self.size_state = {}              # object_id -> last size grade (logged on change)
            if self.what is not None:
                self.what.require_vlm = self.vlm_mode == "all"
            self.removal_range = float(perception.get("fov_max_depth_m", 1.8))
            self.scan_done = threading.Event()
            self._task_vocab_pub = None
            self._td_max_carriers = int(((objectnav_cfg.get("task_driven_3dsg") or {}).get("max_carriers", 12)))
            if self.task_mode == "ObjectNav" and self.objectnav_target:
                td_topic = str(((objectnav_cfg.get("task_driven_3dsg") or {}).get("vocab_topic")) or "/objectnav/task_vocab")
                td_qos = QoSProfile(
                    depth=5,
                    reliability=ReliabilityPolicy.RELIABLE,
                    durability=DurabilityPolicy.TRANSIENT_LOCAL,
                )
                self._task_vocab_pub = self.create_publisher(String, td_topic, td_qos)
            if self.anchor_enabled:
                self.create_subscription(String, "/habitat/scan_complete",
                                         lambda _msg: self.scan_done.set(), 10)
                # *****
                # Date: 2026-11-27
                # Editor: WangZX
                # Remark: Experience write-back (anchor.learn): the first time the controller reports phase
                #         target_found (target reached, task_done accepted) the template of the target is updated
                #         with the room type, carrier and size of the object it reached. Once per run.
                # *****
                self.last_found = None
                self.learned = False
                self.create_subscription(String, "/exploration/status", self.on_status_learn, 10)
                self.get_logger().info(f"HyLR anchor template cache enabled: {self.anchor_cfg}")
            # 2026-12-10 WangZX: lifecycle P1 -- objects the controller gave up on join the reject set
            if self.rejects is not None:
                self.create_subscription(String, "/exploration/status", self.on_status_memory, 10)
            if self.task_mode == "ObjectNav":
                if self.objectnav_target:
                    fallback_target = {"label": self.objectnav_target,
                                       "color": None, "material": None, "description": None}
                    self.sem_context["target_fields"] = fallback_target
                    self.target_parse_thread = threading.Thread(
                        target=self.prepare_objectnav_semantics, daemon=True,
                        name="objectnav-semantic-target")
                    self.target_parse_thread.start()
                else:
                    self.get_logger().warn("ObjectNav has no target; semantic gain is inactive")

            latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                                 reliability=ReliabilityPolicy.RELIABLE)
            self.pub_json = self.create_publisher(String, CANDIDATES_TOPIC, latched)
            self.pub_markers = self.create_publisher(MarkerArray, MARKERS_TOPIC, latched)
            self.map = None
            self.navigation_map = None
            self.viewpoint_request = None
            self.skipped_viewpoints = ()
            self.viewpoint_skip_radius = 0.5
            self.frontiers = None
            self.rtabmap_graph = None
            self.done_stamp = None
            self.last_run = 0.0
            self.last_room_refresh = 0.0
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Score on the drop-off-filtered map of negative_obstacle_node (beams stop at a stairwell
            #         instead of counting the floor below), raw map until the first filtered one arrives.
            # *****
            from negative_obstacle_node import FILTERED_MAP_TOPIC, PreferFilteredMap, filter_enabled
            if filter_enabled(cfg):
                self.map_source = PreferFilteredMap(self, self.map_topic, FILTERED_MAP_TOPIC, self.on_map, latched)
            else:
                self.create_subscription(OccupancyGrid, self.map_topic, self.on_map, latched)
            self.create_subscription(String, FRONTIERS_TOPIC, self.on_frontiers, latched)
            if self.rect_on:                  # 2026-12-14 WangZX: lifecycle P3 (arrivals, L1 hand-over)
                self.create_subscription(String, "/exploration/status", self.on_status_rectify, 10)
            # 2026-12-02 WangZX: executor hybrid also drives with Nav2 (and asks for sampled viewpoints)
            if (self.task.get("executor") or "hybrid") in ("nav2", "hybrid"):
                self.create_subscription(String, "/exploration/status", self.on_exploration_status, latched)
                self.create_subscription(OccupancyGrid, "/graphapi/nav2_map", self.on_navigation_map, latched)
            planner_cfg = ((cfg.get("exploration") or {}).get("planner") or {})
            self.planner_cfg = dict(planner_cfg)
            self.frontier_cfg = dict((cfg.get("exploration") or {}).get("frontier") or {})
            self.topology_enabled = bool(planner_cfg.get("topology_enabled", True))
            self.topology_start_snap_m = float(planner_cfg.get("topology_start_snap_m", 1.0))
            if self.topology_enabled:
                self.create_subscription(MapGraph, str(planner_cfg.get(
                    "topology_topic", "/rtabmap/mapGraph")), self.on_rtabmap_graph, latched)
            self.create_timer(0.25, self.tick)
            self.get_logger().info(f"information gain active (task={self.task_mode}) params={self.params}")

        def prepare_objectnav_semantics(self):
            """Load LOST once and extract explicitly stated target attributes once per run."""
            aligner_path = os.environ.get("EXT_INFO_GAIN_ONTOLOGY_PATH", "").strip()
            if aligner_path and aligner_path not in sys.path:
                sys.path.insert(0, aligner_path)
            aligner_spec = (os.environ.get("EXT_INFO_GAIN_ONTOLOGY_ALIGNER")
                            or os.environ.get("INFO_GAIN_ONTOLOGY_ALIGNER", "")).strip()
            if aligner_spec:
                try:
                    module_name, class_name = aligner_spec.rsplit(":", 1)
                    aligner_class = getattr(importlib.import_module(module_name), class_name)
                    self.sem_context["ontology_aligner"] = aligner_class()
                    self.sem_context["ontology_alignment_status"] = "ready"
                    self.get_logger().info(
                        f"ObjectNav ontology aligner ready ({aligner_spec}); alignment cache enabled")
                except Exception as exc:
                    self.sem_context["ontology_alignment_status"] = "unavailable"
                    self.get_logger().warn(
                        f"ObjectNav ontology aligner unavailable: {type(exc).__name__}: {exc}")

            # FOUND's SUN RGB-D table is the measured object-category x room-type prior.
            # Locate it beside the configured FOUND checkout (or use an explicit path); do
            # not duplicate or regenerate the corpus in GRAPH-API.
            compat_path = os.environ.get("FOUND_SUNRGBD_COMPAT_PATH", "").strip()
            candidates = [Path(compat_path)] if compat_path else []
            data_root = os.environ.get("FOUND_DATA_DIR", "").strip()
            if data_root:
                candidates.append(Path(data_root) / "sunrgbd" / "compat.json")
            if aligner_spec:
                try:
                    module_name = aligner_spec.rsplit(":", 1)[0]
                    module = importlib.import_module(module_name)
                    source = Path(__import__("inspect").getfile(module)).resolve()
                    candidates.extend((source.parent.parent / "data" / "sunrgbd" / "compat.json",
                                       source.parent.parent.parent / "data" / "sunrgbd" / "compat.json"))
                except Exception:
                    pass
            candidates.append(Path("/found/data/sunrgbd/compat.json"))
            for path in candidates:
                try:
                    if path.is_file():
                        table = json.loads(path.read_text(encoding="utf-8"))
                        try:
                            found_room_types = importlib.import_module("found.room_type").ROOM_TYPES
                        except Exception:
                            found_room_types = ()
                        self.sem_context["room_prior"] = SUNRGBDRoomPrior(
                            table, room_types=found_room_types)
                        self.sem_context["room_prior_path"] = str(path)
                        self.get_logger().info(f"ObjectNav SUN RGB-D room prior ready ({path})")
                        break
                except Exception as exc:
                    self.get_logger().warn(
                        f"SUN RGB-D room prior unavailable at {path}: {type(exc).__name__}: {exc}")
            if self.sem_context.get("room_prior") is None:
                self.get_logger().warn("ObjectNav SUN RGB-D room prior unavailable; room gain is neutral")

            try:
                from nlp_utils import get_embedding, lost_similarity_detailed, world2vec
                self.sem_context.update({"get_embedding": get_embedding,
                                         "lost_similarity_detailed": lost_similarity_detailed,
                                         "embedding_model": world2vec,
                                         "object_embeddings": {}})
                self.object_generation += 1
                self.get_logger().info(
                    f"ObjectNav LOST similarity ready (SentenceTransformer="
                    f"{bool(getattr(world2vec, 'st_model', None))}, "
                    f"Word2Vec={bool(getattr(world2vec, 'w2v_model', None))})")
            except Exception as exc:
                self.get_logger().error(f"ObjectNav LOST similarity unavailable: {type(exc).__name__}: {exc}")
                self.init_anchor()            # 2026-11-25 WangZX: the template cache does not need LOST
                return

            # 2026-11-26 WangZX: a plain category name has no attribute to extract: no VLM call, and the
            # anchor cache lookup starts right after LOST is loaded (see is_plain_target)
            if is_plain_target(self.objectnav_target):
                fields = {"label": str(self.objectnav_target).strip(),
                          "color": None, "material": None, "description": None}
                self.semantic.set_target(fields)
                # 2026-12-02 WangZX: Sara's found test reads target_parse_status; a plain category is parsed as is
                self.sem_context.update(target_fields=fields, target_parse_status="parsed")
                self.object_generation += 1
                self.get_logger().info("ObjectNav target is a plain category; attribute extraction skipped: "
                                       + json.dumps(fields, ensure_ascii=False))
                self.init_anchor()
                return

            prompt = ("Extract only attributes explicitly stated in this ObjectNav target. Do not infer "
                      "typical colors, materials, or properties. Return JSON with required non-empty "
                      "'label' (the object category), and optional 'color', 'material', 'description'. "
                      "The description should contain explicit identifying details beyond category, "
                      "color, and material. Use null for each optional field that is not stated. "
                      "Target: " + json.dumps(self.objectnav_target, ensure_ascii=False))
            try:
                from cv_utils import vlm_call
                raw = vlm_call(prompt, timeout=30.0, response_format={"type": "json_object"},
                               request_kind="objectnav_target_fields")
                parsed = json.loads(raw)
                label = self._known_target_field(parsed.get("label"))
                if not label:
                    raise ValueError("target parser returned no category")
                fields = {"label": label,
                          "color": self._known_target_field(parsed.get("color")),
                          "material": self._known_target_field(parsed.get("material")),
                          "description": self._known_target_field(parsed.get("description"))}
                self.sem_context.update(target_fields=fields, target_parse_status="parsed")
                self.object_generation += 1
                self.get_logger().info(
                    "ObjectNav target attributes parsed: " + json.dumps(fields, ensure_ascii=False))
            except Exception as exc:
                self.sem_context["target_parse_status"] = "fallback"
                self.object_generation += 1
                self.get_logger().warn(
                    f"ObjectNav target attribute extraction failed; using label only: "
                    f"{type(exc).__name__}: {exc}", throttle_duration_sec=10.0)
            self.init_anchor()                # 2026-11-25 WangZX: after the target label is known

        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: Episode initialisation from the anchor template cache (runs in the target worker thread):
        #         lookup -> mode T, else mode L (waits for the initial 360-degree scan, then one Prompt-B call
        #         with the scene snapshot) or fallback. The result drives AnchorGain.
        # *****
        def init_anchor(self):
            if not self.anchor_enabled:
                return
            try:
                from anchor_cache import AnchorCache, init_target, load_aligner
                from llm_utils import llm_call
                label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
                model = self.sem_context.get("embedding_model")
                st = getattr(model, "st_model", None)
                embed_fn = (lambda texts: st.encode(list(texts))) if st is not None else None
                # 2026-12-10 WangZX: the online layer lives in the run's memory directory (hylr_memory.py)
                from hylr_memory import memory_dir, memory_source, online_cache_path, write_enabled
                online_path = online_cache_path(self.anchor_cfg, self.lifecycle)
                cache = AnchorCache(self.anchor_cfg.get("cache_path") or None, str(online_path))
                self.record.set("memory", {"dir": str(memory_dir(self.lifecycle)),
                                           "source": memory_source(self.lifecycle),
                                           "online_cache": str(online_path),
                                           "write": write_enabled(self.lifecycle)})
                self.get_logger().info(f"[HyLR][MEMORY] dir {memory_dir(self.lifecycle)} "
                                       f"({memory_source(self.lifecycle)}), online layer {online_path}, "
                                       f"write-back {'on' if write_enabled(self.lifecycle) else 'OFF'}")
                wait_s = float(self.anchor_cfg.get("scan_wait_s", 60.0))
                # *****
                # Date: 2026-11-25
                # Editor: WangZX
                # Remark: Stage reporting for the BEV and the controller's hold, and a shorter LLM budget for the
                #         online Prompt B (anchor.llm_timeout_s x (anchor.llm_retries + 1)) than the offline build.
                # *****
                llm_timeout = float(self.anchor_cfg.get("llm_timeout_s", 30.0))
                llm_retries = int(self.anchor_cfg.get("llm_retries", 1))

                def stage(name):
                    self.anchor_stage = {"stage": name, "since": time.time()}

                def wait_scan():
                    stage("scan")
                    self.scan_done.wait(timeout=wait_s)

                def call_llm(sy, us, t):
                    stage("llm")
                    return llm_call(sy, us, temperature=t, timeout=llm_timeout, retries=llm_retries,
                                    log=self.get_logger().warn)

                res = init_target(
                    label, cache, llm_fn=call_llm,
                    embed_fn=embed_fn, online_llm=bool(self.anchor_cfg.get("online_llm", True)),
                    nn_threshold=float(self.anchor_cfg.get("nn_threshold", 0.80)),
                    wait_scan=wait_scan, snapshot_fn=self.scene_snapshot,
                    out_dir=_output_dir(), log=self.get_logger().info,
                    scene_labels=[o.get("label", "") for o in self.sem_context.get("objects") or []],
                    aligner=self.anchor_aligner(load_aligner),
                    # 2026-12-02 WangZX: FOUND's SUN RGB-D table replaces b0 where it has support
                    compat=(getattr(self.sem_context.get("room_prior"), "compat", None)
                            if self.anchor_cfg.get("sun_prior", True) else None),
                    sun_min_samples=int(self.params.get("room_min_target_samples", 30)),
                    defer_l=bool(self.anchor_cfg.get("llm_async", True)))
                # *****
                # Date: 2026-12-14
                # Editor: WangZX
                # Remark: Deferred mode L (anchor.llm_async): Prompt B runs in the background; the episode waits
                #         at most anchor.llm_wait_s for it, else starts on the fallback prior and mode L is
                #         swapped in when it answers (apply_deferred_l, from process()).
                # *****
                resume = res.pop("resume_l", None)
                if resume is not None:
                    res = self.start_deferred_l(resume, res, float(self.anchor_cfg.get("llm_wait_s", 0.0)),
                                                llm_timeout)
                objectnav = self.task.get("objectnav") or {}
                gain = AnchorGain(self.semantic, res["hypotheses"],
                                  aliases=(res["template"].get("key") or {}).get("aliases") or [],
                                  found_threshold=float(objectnav.get("found_threshold", 0.80)),
                                  label_threshold=float(objectnav.get("found_label_threshold", 0.75)),
                                  anchor_mode=res["template"].get("anchor_mode") or "surface")
                gain.set_rooms(self.room_labels, self.room_polygons)
                # *****
                # Date: 2026-12-10
                # Editor: WangZX
                # Remark: Lifecycle P1: attach the Where belief (from the same hypotheses), the What belief and
                #         the reject set to the anchor score; H0 into the episode record.
                # *****
                if self.belief_mode == "bayes":
                    from hylr_belief import WhereBelief
                    self.where = WhereBelief(res["hypotheses"], self.lifecycle, region_mode=gain.region_mode)
                    self.where.set_rooms(gain.rooms)
                    gain.where = self.where
                if self.what is not None:
                    gain.what = self.what_probability
                gain.rejects = self.rejects
                gain.p_accept = float(self.lifecycle["p_accept"])
                gain.s_mode = str(self.lifecycle.get("s_score") or "decoupled")   # 2026-12-10 WangZX
                gain.s_w_target = float(self.lifecycle["s_w_target"])
                gain.s_w_room = float(self.lifecycle["s_w_room"])
                # 2026-12-15 WangZX: T ramp for related objects, R from the room next to the viewpoint
                for key in ("s_related_lo", "s_related_hi", "s_related_max", "s_room_adjacent_m"):
                    setattr(gain, key, float(self.lifecycle[key]))
                self.record.set("h0", {"mode": res.get("mode"), "how": res.get("how"),
                                       "b0_source": res.get("b0_source"),
                                       "anchor_mode": "region" if gain.region_mode else "surface",
                                       "hypotheses": [{"region_type": h["region_type"], "b0": h["b0"],
                                                       "anchors": [[x["carrier"], x["rel"], x["p"]]
                                                                   for x in h["anchors"]],
                                                       "other": h["other"]} for h in res["hypotheses"]]})
                self.record.flush(force=True)
                self.anchor, self.anchor_gain = res, gain
                self._publish_task_vocab(res)
                stage("ready")
                self.object_generation += 1
            except Exception:
                self.anchor_stage = {"stage": "failed", "since": time.time()}
                self.get_logger().error("HyLR anchor initialisation failed; LOST semantic gain kept:\n"
                                        + traceback.format_exc())

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Deferred mode L. start_deferred_l runs resume_l (scan wait, Prompt B, write-back) in a thread
        #         and returns the mode-L result if it lands within wait_s of Prompt B going out, else the
        #         fallback result the episode starts on. apply_deferred_l (process() thread, so the belief is
        #         never changed under a ranking) swaps the mode-L hypotheses into AnchorGain and the Where
        #         belief: carrier instances, their coverage and the visited rooms are kept (instances are bound
        #         by the vocabulary, not the template), only the room-type prior and the anchors change.
        # *****
        def start_deferred_l(self, resume, res, wait_s, budget_s):
            box = {"done": threading.Event(), "t0": time.time(), "fallback": res.get("reason")}

            def work():
                try:
                    box["res"] = resume()
                except Exception as exc:          # noqa: BLE001 - the fallback stays
                    box["error"] = f"{type(exc).__name__}: {exc}"
                finally:
                    box["done"].set()

            threading.Thread(target=work, daemon=True, name="hylr-mode-l").start()
            if wait_s > 0:
                limit = time.time() + float(self.anchor_cfg.get("scan_wait_s", 60.0)) + wait_s
                sent = None
                while not box["done"].wait(0.2) and time.time() < limit:
                    if sent is None and self.anchor_stage["stage"] == "llm":
                        sent = time.time()
                    if sent is not None and time.time() - sent >= wait_s:
                        break
            if box["done"].is_set():
                age = time.time() - box["t0"]
                if "res" in box:
                    self.get_logger().info(f"[HyLR][INIT] mode L ready within the wait ({age:.1f} s); "
                                           "fallback not used")
                    return box["res"]
                res["reason"] = f"mode L failed: {box['error']}; {res.get('reason')}"
                self.get_logger().warn(f"[HyLR][INIT] mode L failed after {age:.1f} s ({box['error']}); "
                                       "fallback kept")
                return res
            self.deferred_l = box
            res["deferred_l"] = {"state": "pending"}
            self.get_logger().info(f"[HyLR][INIT] exploring on the fallback prior; mode L is swapped in when "
                                   f"Prompt B answers (budget {budget_s:.0f} s)")
            return res

        def apply_deferred_l(self):
            box, self.deferred_l = self.deferred_l, None
            age = round(time.time() - box["t0"], 1)
            self.anchor_stage = {"stage": "ready", "since": time.time()}     # the background L set it to "llm"
            if "res" not in box:
                self.get_logger().warn(f"[HyLR][INIT] mode L failed in the background after {age:.0f} s "
                                       f"({box.get('error')}); fallback prior kept")
                if self.anchor is not None:
                    self.anchor["deferred_l"] = {"state": "failed", "after_s": age, "error": box.get("error")}
                self.record.set("deferred_l", {"state": "failed", "after_s": age, "error": box.get("error")})
                self.record.flush(force=True)
                return False
            new, gain = box["res"], self.anchor_gain
            tmpl = new["template"]
            gain.hypotheses = new["hypotheses"]
            gain.aliases = [a for a in (tmpl.get("key") or {}).get("aliases") or [] if a]
            gain.anchor_free = not any(h.get("anchors") for h in gain.hypotheses)
            gain.region_mode = tmpl.get("anchor_mode") == "region" or gain.anchor_free
            if self.where is not None:
                self.where.region_mode = gain.region_mode
                self.where.reset_hypotheses(new["hypotheses"], keep_b0=False)
            old = self.anchor or {}
            new["deferred_l"] = {"state": "applied", "after_s": age, "replaced": old.get("mode"),
                                 "fallback": box.get("fallback")}
            self.anchor = new
            self._publish_task_vocab(new)
            hyps = new["hypotheses"]
            self.record.set("deferred_l", {"state": "applied", "after_s": age, "timing": new.get("timing"),
                                           "replaced": old.get("mode"), "b0_source": new.get("b0_source"),
                                           "anchor_mode": "region" if gain.region_mode else "surface",
                                           "hypotheses": [{"region_type": h["region_type"], "b0": h["b0"],
                                                           "anchors": [[x["carrier"], x["rel"], x["p"]]
                                                                       for x in h["anchors"]],
                                                           "other": h["other"]} for h in hyps]})
            self.record.flush(force=True)
            self.get_logger().info(f"[HyLR][INIT] mode L applied after {age:.0f} s (Prompt B "
                                   f"{(new.get('timing') or {}).get('llm_s')} s): {old.get('mode')} -> L, "
                                   f"{len(hyps)} hypotheses, coverage kept")
            self.object_generation += 1
            return True

        def _publish_task_vocab(self, anchor_res):
            """Publish ObjectNav target + template aliases/carriers/confusables to TaskDrivenOwlv2Detector."""
            if getattr(self, "_task_vocab_pub", None) is None or not isinstance(anchor_res, dict):
                return
            try:
                from task_driven_owlv2 import extract_template_confusables, extract_template_terms
                tmpl = anchor_res.get("template")
                aliases, carriers = extract_template_terms(
                    tmpl,
                    max_carriers=self._td_max_carriers,
                )
                confusables = extract_template_confusables(tmpl)
                msg = String()
                msg.data = json.dumps({
                    "target": self.objectnav_target,
                    "aliases": aliases,
                    "carriers": carriers,
                    "confusables": confusables,
                })
                self._task_vocab_pub.publish(msg)
            except Exception as exc:
                self.get_logger().warn(f"[TASK-3DSG] failed to publish task vocab: {exc}")

        # *****
        # Date: 2026-12-02
        # Editor: WangZX
        # Remark: The anchor's ontology aligner. FoundAnchorAligner wraps the KGAlignerAdapter this node already
        #         loaded for Sara's semantic gain (one e5 model and ontology per run); any other spec is loaded
        #         as before. Without FOUND mounted the aligner is skipped with a warning, and the anchor keeps
        #         looking templates up by label, exactly as before the merge.
        # *****
        def anchor_aligner(self, load_aligner):
            spec = str(self.anchor_cfg.get("aligner") or "").strip()
            if not spec:
                return None
            try:
                inner = self.sem_context.get("ontology_aligner")
                if spec.endswith(":FoundAnchorAligner") and inner is not None:
                    from found_anchor_aligner import FoundAnchorAligner
                    return FoundAnchorAligner(inner)
                return load_aligner(spec)
            except Exception as exc:            # noqa: BLE001 - FOUND absent: label lookup only
                self.get_logger().warn(f"anchor aligner {spec!r} unavailable ({type(exc).__name__}: {exc}); "
                                       "templates are looked up by label only")
                return None

        # *****
        # Date: 2026-11-27
        # Editor: WangZX
        # Remark: Template write-back on task success (see anchor_template.apply_success). Runs once per run, in
        #         a worker thread (file I/O); any failure is logged and never touches the episode.
        # *****
        # 2026-12-02 WangZX: renamed from on_exploration_status, which Sara's viewpoint handler of the same name
        # (nav2) silently replaced, so the template write-back never ran
        def on_status_learn(self, msg):
            if self.learned or not self.anchor_cfg.get("learn", True):
                return
            try:
                phase = (json.loads(msg.data) or {}).get("phase")
            except (ValueError, AttributeError):
                return
            if phase != "target_found" or self.last_found is None or self.anchor is None:
                return
            self.learned = True
            threading.Thread(target=self.learn_from_success, args=(dict(self.last_found),), daemon=True,
                             name="objectnav-learn").start()

        def learn_from_success(self, found):
            try:
                import anchor_template as at
                from anchor_cache import AnchorCache
                from hylr_memory import online_cache_path, write_enabled
                # *****
                # Date: 2026-12-10
                # Editor: WangZX
                # Remark: Lifecycle P0 write gate: no write-back when memory writing is off (lifecycle.memory_write
                #         false / runner --memory-freeze), or, with the What belief, when the reached object is
                #         believed less than learn_min_belief (a false positive must not become a prior).
                # *****
                belief = found.get("belief")
                if not write_enabled(self.lifecycle):
                    why = "memory write-back off (ablation)"
                elif self.what is not None and (belief is None
                                                or float(belief) < float(self.lifecycle["learn_min_belief"])):
                    why = f"target belief {belief} < learn_min_belief {self.lifecycle['learn_min_belief']}"
                else:
                    why = None
                if why is not None:
                    self.get_logger().info(f"[HyLR][LEARN] no write-back: {why}")
                    self.record.set("learn", {"written": False, "reason": why})
                    self.record.flush(force=True)
                    return
                evidence = success_evidence(found, self.sem_context.get("objects") or [], self.anchor_gain)
                evidence["run"] = _run_id()
                label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
                cache = AnchorCache(self.anchor_cfg.get("cache_path") or None,
                                    str(online_cache_path(self.anchor_cfg, self.lifecycle)))
                cache.record_success(label, evidence,
                                     n0_offline=float(self.anchor_cfg.get("learn_n0_offline", at.LEARN_N0["offline"])),
                                     n0_online=float(self.anchor_cfg.get("learn_n0_online", at.LEARN_N0["online"])),
                                     log=self.get_logger().info)
                self.record.set("learn", {"written": True, "belief": belief, "evidence": evidence})
                self.record.flush(force=True)
            except Exception:
                self.get_logger().error("HyLR template write-back failed:\n" + traceback.format_exc())

        # *****
        # Date: 2026-12-10
        # Editor: WangZX
        # Remark: Lifecycle P1. what_probability: P(target) of a scene-graph object for AnchorGain (None = not a
        #         tracked candidate). on_status_memory: objects the controller gave up on (unreachable) join the
        #         reject set by position. reject: one place that adds to the reject set and logs it once.
        # *****
        def what_probability(self, obj):
            it = self.what.lookup(obj) if self.what is not None else None
            return None if it is None else self.what.probability(it)

        def on_status_memory(self, msg):
            try:
                gone = (json.loads(msg.data) or {}).get("given_up_objects") or []
            except (ValueError, AttributeError):
                return
            for g in gone:
                xyz = g.get("xyz")
                if isinstance(xyz, (list, tuple)) and len(xyz) >= 2:
                    self.reject({"object_id": g.get("object_id"), "label": g.get("label")},
                                "given up by the controller (unreachable)", xyz=tuple(float(v) for v in xyz))

        def reject(self, row, reason, xyz=None):
            if self.rejects is None:
                return
            if self.rejects.add(row, reason, xyz=xyz):
                self.object_generation += 1
                self.get_logger().info(f"[HyLR][REJECT] {row.get('object_id')} "
                                       f"{str(row.get('label') or '').split('#', 1)[0]!r}: {reason}")

        def scene_snapshot(self):
            """Rooms seen (with mapped room types) and carriers seen, for Prompt B. Empty dict if nothing."""
            import anchor_template as at
            rooms = [{"id": rid, "type": at.room_type(lbl), "label": lbl}
                     for rid, lbl in sorted(self.room_labels.items())]
            carriers = sorted({c for c in (at.bind_carrier(o.get("label", ""))
                                           for o in self.sem_context.get("objects") or []) if c})
            if not rooms and not carriers:
                return {}
            return {"rooms": rooms, "carriers": carriers, "openings": []}

        def load_room_labels(self):
            """{room_id: semantic_label} from the run's room.json (written by room_manager)."""
            try:
                with open(os.path.join(_output_dir(), "room.json")) as fh:
                    data = json.load(fh)
            except (OSError, ValueError):
                return
            rooms = data.get("rooms") if isinstance(data, dict) else data
            labels = {r.get("room_id"): r.get("semantic_label") for r in rooms or []
                      if isinstance(r, dict) and r.get("room_id") and r.get("active", True) is not False}
            # 2026-11-25 WangZX: region mode -- a room the robot has been inside is checked for a large target
            current = data.get("current_room_id") if isinstance(data, dict) else None
            if (self.anchor_gain is not None and self.anchor_gain.region_mode and current
                    and current not in self.anchor_gain.checked_rooms):
                self.anchor_gain.checked_rooms.add(current)
                self.object_generation += 1
            # 2026-12-10 WangZX: lifecycle P1 -- the Where belief covers every room the robot stood in (both modes)
            if self.where is not None and current and self.where.visit_room(current):
                self.object_generation += 1
            # 2026-11-25 WangZX: room polygons too -- objects and viewpoints are placed in rooms by geometry
            polys = {r.get("room_id"): r.get("polygon") for r in rooms or []
                     if isinstance(r, dict) and r.get("room_id") in labels and r.get("polygon")}
            if labels != self.room_labels or polys != self.room_polygons:
                self.room_labels, self.room_polygons = labels, polys
                if self.anchor_gain is not None:
                    self.anchor_gain.set_rooms(labels, polys)
                    if self.where is not None:              # 2026-12-10 WangZX: lifecycle P1
                        self.where.set_rooms(self.anchor_gain.rooms)
                    self.object_generation += 1

        def update_checked(self, robot_xy, cam_z, grid, gi):
            """Carriers visible from the current pose within the reliable detection range are 'checked':
            had the target been on them, perception would have mapped it."""
            if self.anchor_gain is None or robot_xy is None or cam_z is None:
                return
            import anchor_template as at
            camera = dict(self.sem_context.get("camera") or {}, z_m=cam_z, max_range_m=self.removal_range,
                          grid=grid, grid_info=gi)
            # 2026-12-03 WangZX: heading mode turns to one heading instead of scanning, so only the carriers in
            # the camera's view at the robot's current yaw are checked (360 deg would zero unseen carriers)
            headings = None
            yaw = None
            if self.heading_mode == "fov":
                yaw = self.robot_yaw()
                if yaw is None:
                    return
                headings = [yaw]
            # *****
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Lifecycle P1 (belief bayes): the look raises the soft coverage of every carrier in view out to
            #         detect_zero_m (probability alpha_detect * pd(distance), one count per pose cell and heading
            #         bin); "checked" (BEV / summary) = coverage >= 0.8. Hard mode below is unchanged.
            # *****
            if self.where is not None:
                camera_far = dict(camera, max_range_m=float(self.lifecycle["detect_zero_m"]))
                rows = [r for r in objects_in_camera_view(robot_xy, self.sem_context.get("objects"), camera_far,
                                                          include_nodes=True, headings=headings)
                        if headings is None or r.get("headings")]
                self.where.observe(rows, at.bind_carrier, robot_xy, yaw)
                self.anchor_gain.checked = {i["oid"] for i in self.where.instances if i["c"] >= 0.8 and i["oid"]}
                return
            for row in objects_in_camera_view(robot_xy, self.sem_context.get("objects"), camera,
                                              headings=headings):
                if headings is not None and not row.get("headings"):
                    continue
                if at.bind_carrier(row.get("label", "")) and row.get("object_id"):
                    self.anchor_gain.checked.add(row["object_id"])

        # *****
        # Date: 2026-12-02
        # Editor: WangZX
        # Remark: task.objectnav.disjoint_veto (default on, needs FOUND's aligner): a match whose label aligns to a
        #         class FOUND's ontology declares disjoint with the target's class (owl:disjointWith /
        #         AllDisjointClasses over subClassOf; e.g. an armchair for the target sofa, which the embedding
        #         similarity can pass) is dropped before the VLM confirmation, so it costs no VLM call and cannot
        #         be accepted when the VLM is unavailable. Labels that do not align are never vetoed.
        # *****
        def disjoint_veto(self, row):
            if not bool((self.task.get("objectnav") or {}).get("disjoint_veto", True)):
                return False
            label = str(row.get("label") or "").split("#", 1)[0].strip()
            key = (row.get("object_id"), label)
            if key in self.vetoed:
                return self.vetoed[key]
            if self.found_aligner(need="disjoint") is None:
                return False
            target = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            if not label or label.casefold() == str(target or "").casefold():
                self.vetoed[key] = False
                return False
            verdict, why = self.veto_aligner.disjoint(label, target)
            self.vetoed[key] = bool(verdict)
            if verdict:
                self.get_logger().info(f"[HyLR][VETO] {row.get('object_id')} {label!r} is not a {target!r}: "
                                       f"FOUND disjoint classes ({why}); no VLM check")
            return bool(verdict)

        def found_aligner(self, need=None):
            """FOUND's aligner wrapped once (FoundAnchorAligner), or None without FOUND (2026-12-03 WangZX)."""
            inner = self.sem_context.get("ontology_aligner")
            if inner is None or (need and not callable(getattr(inner, need, None))):
                return None
            if self.veto_aligner is None:
                from found_anchor_aligner import FoundAnchorAligner
                self.veto_aligner = FoundAnchorAligner(inner)
            return self.veto_aligner

        # *****
        # Date: 2026-12-03
        # Editor: WangZX
        # Remark: Same-group candidates (task.objectnav.group_candidates). A detection whose label misses the
        #         found thresholds but is close enough (label similarity >= group_label_threshold) and that FOUND
        #         puts in the target's confusability group -- the HM3D "wardrobe" the VLM called a "dresser" -- is
        #         a candidate the slow system has to accept: a yes/no VLM judgement on its crop ("could this be
        #         called a <target>?"), once per object, in a worker thread, so detection and navigation never
        #         wait for it. Only an explicit yes accepts; no crop / VLM failure does not. The verdict is kept
        #         here, never written into the scene graph.
        # *****
        def in_target_group(self, row):
            label = str(row.get("label") or "").split("#", 1)[0].strip()
            key = (row.get("object_id"), label)
            if key not in self.group_member:
                aligner = self.found_aligner()
                target = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
                verdict, why = (aligner.same_group(label, target) if aligner is not None and label
                                else (None, "no FOUND aligner"))
                self.group_member[key] = bool(verdict)
                if verdict:
                    self.get_logger().info(f"[HyLR][CONFIRM] {row.get('object_id')} {label!r}: same-group candidate "
                                           f"for {target!r} ({why}); asking the VLM judge")
            return self.group_member[key]

        def judge_group(self, row):
            oid = row.get("object_id")
            state = self.group_judge.get(oid)
            if state is not None:
                # 2026-12-14 WangZX: vlm_confirm all -- a failed judgement is asked again after vlm_retry_s
                if state["state"] != "retry":
                    return state["state"]
                if time.monotonic() < state["after"]:
                    return "pending"
            self.group_judge[oid] = {"state": "pending", "fails": (state or {}).get("fails", 0)}
            from hylr_belief import object_extents      # 2026-12-15 WangZX: the measured size goes into the prompt
            threading.Thread(target=self._judge_group_worker, args=(oid, row.get("label"), object_extents(row)),
                             daemon=True, name="objectnav-group-judge").start()
            return "pending"

        def _judge_group_worker(self, oid, seen_label, extents=None):
            import base64
            import urllib.request
            t0 = time.perf_counter()
            target = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            aliases = list(((self.anchor or {}).get("template") or {}).get("key", {}).get("aliases") or [])[:4]
            port = os.environ.get("BRIDGE_PORT") or "8081"
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/crop/{oid}", timeout=3.0) as r:
                    img = base64.b64encode(r.read()).decode()
            except Exception as exc:
                if self.vlm_mode == "all":                  # 2026-12-14 WangZX: pending, asked again
                    self.vlm_retry(self.group_judge, oid, f"no crop for the group judge ({exc})", t0)
                    return
                self.group_judge[oid] = {"state": "rejected", "reason": f"no crop: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: no crop for the group judge, not accepted ({exc})")
                return
            prompt = group_judge_prompt(seen_label, target, aliases, extents)
            try:
                from cv_utils import vlm_call
                raw = vlm_call(prompt, encoded_image=img, timeout=30.0, response_format={"type": "json_object"},
                               image_mime_type="image/jpeg", request_kind="objectnav_group_judge")
                reply = json.loads(raw)
                answer = str(reply.get("answer") or "").strip().lower()
            except Exception as exc:
                if self.vlm_mode == "all":                  # 2026-12-14 WangZX: pending, asked again
                    self.vlm_retry(self.group_judge, oid, f"group judge failed ({exc})", t0)
                    return
                self.group_judge[oid] = {"state": "rejected", "reason": f"VLM: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: group judge failed, not accepted ({exc}) "
                                       f"({time.perf_counter() - t0:.1f} s)")
                return
            state = "accepted" if answer.startswith("y") else "rejected"
            self.group_judge[oid] = {"state": state, "reason": str(reply.get("reason") or "")[:120]}
            self.get_logger().info(f"[HyLR][CONFIRM] {oid}: group judge -- is {seen_label!r} a {target!r}? "
                                   f"{answer or '?'} -> {state} ({time.perf_counter() - t0:.1f} s): "
                                   f"{self.group_judge[oid]['reason']}")
            self.object_generation += 1

        # *****
        # Date: 2026-12-10
        # Editor: WangZX
        # Remark: Lifecycle P1 (confirm evidence): the What belief decides the target instead of the first match
        #         that passes the thresholds. Every candidate (exact label / passes the thresholds / FOUND
        #         same-group) accumulates evidence -- label prior, one count per newer observation, one VLM
        #         verdict -- and is accepted at p_accept, rejected at p_reject (-> reject set). The VLM is asked
        #         once per undecided candidate only (slow system), so an exact label with no confusable class and
        #         an explicit VLM yes are accepted at once, as with confirm oneshot.
        # *****
        def evidence_confirm(self, current_matches, passing, required_fields, objectnav_cfg):
            taken = {r.get("object_id") for r in passing}
            attrs = [k for k in required_fields if k != "label"]
            group_threshold = float(objectnav_cfg.get("group_label_threshold", 0.6))
            groups_on = bool(objectnav_cfg.get("group_candidates", True))
            confusables = bool(((self.anchor or {}).get("template") or {}).get("confirmation", {})
                               .get("confusables"))
            exact = float(self.lifecycle["exact_label"])
            target = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            accepted = []
            for row in current_matches:
                oid = row.get("object_id")
                if self.rejects is not None and self.rejects.contains(row):
                    continue
                ok_fields = all((row.get("evidence") or {}).get(k) for k in required_fields)
                ok_attrs = all((row.get("evidence") or {}).get(k) for k in attrs)
                if row.get("label_similarity", 0.0) >= exact and ok_fields:
                    kind = "exact"
                elif oid in taken:
                    kind = "pass"
                elif (groups_on and ok_attrs and row.get("label_similarity", 0.0) >= group_threshold
                        and self.in_target_group(row)):
                    kind = "group"
                else:
                    continue
                # 2026-12-14 WangZX: FOUND size check at confirmation -- severe oversize: not accepted in this
                # ranking (no reject: the box may shrink as observations merge); mild: a VLM yes is required
                size = self.target_size(row, target)
                if size == "severe":
                    continue
                # 2026-12-10 WangZX: pass the scored row itself -- SemanticGain.score_visible_objects returns
                # flat rows (bbox / label / object_id) and NOT "_node"; taking "_node" here gave every candidate
                # a position of None, so nothing was ever accepted and "found" stayed None in every run.
                it = self.what.update(row, kind, confusable=confusables,
                                      stamp=row.get("observation_stamp"))
                if it is None:
                    continue
                it["size"] = size
                if (self.confirm.get(oid) or {}).get("state") == "verify":
                    self.what.require_check(it)            # 2026-12-14 WangZX: L2/verify pending: VLM yes needed
                if size == "mild":
                    self.what.require_check(it)            # 2026-12-14 WangZX: takes a VLM-less acceptance back
                if it["state"] == "candidate" and it["vlm"] is None:
                    force = self.what.needs_vlm(it)        # 2026-12-14 WangZX: vlm_confirm all / mild oversize
                    state = self.judge_group(row) if kind == "group" else self.confirm_target(row, force=force)
                    # 2026-12-10 WangZX: "unavailable" (no crop / VLM error) keeps the pre-2026-12-10 rule -- the
                    # thresholds decide. Without this an exact label whose crop could not be fetched sat at 0.85
                    # and was never accepted: the target took much longer to show, or never did.
                    # 2026-12-14 WangZX: not for a candidate that needs a VLM yes (it stays pending instead)
                    if state == "unavailable" and kind == "exact" and not force:
                        it["l"], it["state"] = max(it["l"], math.log(0.95 / 0.05)), "accepted"
                    elif state in ("accepted", "rejected"):
                        self.what.vlm(it, state == "accepted")
                        if state == "rejected" and kind != "group":
                            self.reject(row, self.confirm.get(oid, {}).get("why")      # 2026-12-14 WangZX
                                        or f"VLM picked another class ({self.confirm.get(oid, {}).get('choice')})")
                        elif state == "rejected":
                            self.reject(row, "VLM judged it not the target (same-group)")
                if self.disjoint_veto(row):
                    self.what.veto(it)
                    self.reject(row, "FOUND disjoint class (veto)")
                    continue
                if it["state"] == "rejected":
                    self.reject(row, "belief rejected (evidence)")
                if it["state"] == "accepted":
                    accepted.append(dict(row, confirm=("group-yes" if kind == "group" else "evidence"),
                                         belief=round(self.what.probability(it), 3)))
            # 2026-12-15 WangZX: same-label matches before group matches, each by distance
            accepted.sort(key=lambda r: (r.get("confirm") == "group-yes", r.get("distance_m") or 0.0))
            return accepted

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: FOUND size check at target confirmation (anchor.size_gate: found | off). The candidate's
        #         extents against the TARGET class's measured envelopes (FoundAnchorAligner.size_envelopes,
        #         hylr_belief.size_check): "ok" / "mild" / "severe", None to abstain (no FOUND, no envelope, no
        #         box). Checked every ranking, so a box that shrinks after a merge is accepted again; logged on a
        #         change of grade only.
        # *****
        def target_size(self, row, target):
            if self.size_gate != "found" or not target:
                return None
            aligner = self.found_aligner()
            if aligner is None or not callable(getattr(aligner, "size_envelopes", None)):
                return None
            from hylr_belief import object_extents, size_check
            ext = object_extents(row)
            grade, ratio, env = size_check(ext, aligner.size_envelopes(target), self.size_severe)
            oid = row.get("object_id")
            last = self.size_state.get(oid)
            self.size_state[oid] = grade
            if grade != last and (grade in ("mild", "severe") or last in ("mild", "severe")):
                what = {"severe": f"> {self.size_severe:g}x: not accepted in this ranking",
                        "mild": "outside: VLM check required"}.get(grade, "within the envelope again")
                dims = "x".join(f"{v:.2f}" for v in sorted(ext or (), reverse=True))
                self.get_logger().info(
                    f"[HyLR][SIZE] {oid} {str(row.get('label') or '').split('#', 1)[0]!r} as {target!r}: "
                    f"{dims} m, {ratio}x the FOUND envelope ({env['key']}, n={env['n']}, "
                    f"large <= {env['large'][1]:.2f} m) -> {grade}: {what}"
                    if env else f"[HyLR][SIZE] {oid}: {dims} m -> {grade}: {what}")
            return grade

        def confirm_target(self, row, force=False):
            """VLM multiple choice between the target and its confusable classes on the object's crop.
            Returns 'accepted', 'rejected', 'pending' or 'unavailable' (no crop / VLM error -> old rule).
            2026-12-14 WangZX: vlm_confirm all or force (a candidate that needs a VLM yes): asked without
            confusable classes too ("target / none of these"), and a failure is 'pending' until asked again."""
            confus = (((self.anchor or {}).get("template") or {}).get("confirmation") or {}).get("confusables") or []
            # 2026-12-15 WangZX: kinds of the target are not counter-classes (see narrower_class)
            target = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            narrow = [c.get("class") for c in confus if narrower_class(c.get("class"), target)]
            if narrow:
                confus = [c for c in confus if not narrower_class(c.get("class"), target)]
                if not getattr(self, "narrow_said", False):
                    self.narrow_said = True
                    self.get_logger().info(
                        f"[HyLR][CONFIRM] {', '.join(repr(n) for n in narrow)} "
                        f"{'is a kind' if len(narrow) == 1 else 'are kinds'} of {target!r}: "
                        f"not offered as another class")
            must = force or self.vlm_mode == "all"
            if not must and (self.vlm_mode == "off" or self.anchor is None or not confus):
                return "unavailable"
            oid = row.get("object_id")
            from hylr_verify import bbox_center          # 2026-12-14 WangZX: L2/verify needs the object's centre
            self.verify_center[oid] = bbox_center(row.get("bbox")) or self.verify_center.get(oid)
            state = self.confirm.get(oid)
            if state is not None:
                if state["state"] != "retry" and not (must and state["state"] == "unavailable"):
                    return state["state"]
                if state["state"] == "retry" and time.monotonic() < state["after"]:
                    return "pending"
            self.confirm[oid] = {"state": "pending", "fails": (state or {}).get("fails", 0), "retry": must}
            threading.Thread(target=self._confirm_worker, args=(oid, confus), daemon=True,
                             name="objectnav-confirm").start()
            return "pending"

        def vlm_retry(self, table, oid, why, t0):
            """A VLM verdict that could not be had: pending, asked again after vlm_retry_s (2026-12-14 WangZX)."""
            fails = int((table.get(oid) or {}).get("fails", 0)) + 1
            table[oid] = {"state": "retry", "after": time.monotonic() + self.vlm_retry_s, "fails": fails,
                          "reason": why}
            self.get_logger().info(f"[HyLR][CONFIRM] {oid}: {why} ({time.perf_counter() - t0:.1f} s); pending, "
                                   f"VLM asked again in {self.vlm_retry_s:.0f} s (failure {fails})")

        def _confirm_worker(self, oid, confus):
            import base64
            import urllib.request
            label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            attrs = (((self.anchor or {}).get("template") or {}).get("confirmation") or {}).get("attributes") or []
            letters = "ABCDEFG"
            options = [(label, "; ".join(attrs))] + [(c["class"], c.get("cue", "")) for c in confus[:5]]
            text = "\n".join(f"{letters[i]}) {n}" + (f" -- {cue}" if cue else "")
                             for i, (n, cue) in enumerate(options))
            none_letter = letters[len(options)]
            prompt = (
                "Look at the outlined object in the centre of this image. "
                "IMPORTANT: any black, white, or colored contour line around the region is an artificial "
                "software overlay, NOT a physical border or frame of the object.\n"
                "Step 1: objectively name what the outlined region actually is in plain words (observed_object).\n"
                "Step 2: choose an option ONLY if the outlined region clearly and unambiguously belongs to that "
                "category (do NOT mistake recessed door panels, walls, windows/blinds, dark glossy TV/monitor "
                "screens, wall clocks, framed artwork/pictures, lamp shades, or small doorway mats for the target). "
                f"If uncertain or none match, choose {none_letter}.\n"
                + text
                + f"\n{none_letter}) none of these\n"
                'Return JSON {"observed_object": "<short plain name>", "choice": "<letter>", "reason": "<at most 15 words>"}.'
            )
            port = os.environ.get("BRIDGE_PORT") or "8081"
            t0 = time.perf_counter()                        # 2026-12-03 WangZX: latency in the CONFIRM line
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/crop/{oid}", timeout=3.0) as r:
                    img = base64.b64encode(r.read()).decode()
            except Exception as exc:
                if (self.confirm.get(oid) or {}).get("retry"):     # 2026-12-14 WangZX: pending, asked again
                    self.vlm_retry(self.confirm, oid, f"no crop ({exc})", t0)
                    return
                self.confirm[oid] = {"state": "unavailable", "reason": f"no crop: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: no crop, old rule applies ({exc})")
                return
            try:
                from cv_utils import vlm_call
                raw = vlm_call(prompt, encoded_image=img, timeout=30.0, response_format={"type": "json_object"},
                               image_mime_type="image/jpeg", request_kind="objectnav_confirm")
                reply = json.loads(raw)
                choice = str(reply.get("choice") or "").strip().upper()[:1]
                observed = str(reply.get("observed_object") or "").strip()[:48]
                reason = str(reply.get("reason") or "").strip()[:120]      # 2026-12-14 WangZX: logged
                if observed and observed.lower() not in reason.lower():
                    reason = f"[saw: {observed}] {reason}"[:120]
            except Exception as exc:
                if (self.confirm.get(oid) or {}).get("retry"):     # 2026-12-14 WangZX: pending, asked again
                    self.vlm_retry(self.confirm, oid, f"VLM failed ({exc})", t0)
                    return
                self.confirm[oid] = {"state": "unavailable", "reason": f"VLM: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: VLM failed, old rule applies ({exc})")
                return
            state = "accepted" if choice == "A" else "rejected"
            picked = options[letters.index(choice)][0] if choice in letters[:len(options)] else "none"
            # 2026-12-14 WangZX: a "no" on an unusable view goes to L2/verify instead of rejecting for good
            if state == "rejected" and self.rect_on and self.verify_handoff(oid, label, picked, reason):
                state = "verify"
            self.confirm[oid] = {"state": state, "choice": picked, "reason": reason}
            self.get_logger().info(f"[HyLR][CONFIRM] {oid}: VLM picked {picked!r} -> {state} "
                                   f"({time.perf_counter() - t0:.1f} s): {reason or 'no reason given'}")
            self.object_generation += 1

            target_fields = self.sem_context.get("target_fields") or {}
            alignment, _ = cached_ontology_alignment(target_fields.get("label"), self.sem_context)
            if alignment is not None:
                self.get_logger().info(
                    "ObjectNav target ontology alignment: "
                    + json.dumps(alignment, ensure_ascii=False))

        @staticmethod
        def _known_target_field(value):
            if value is None:
                return None
            value = str(value).strip()
            return value if value and value.lower() not in {"unknown", "none", "n/a", "null"} else None

        # *****
        # Date: 2026-11-24
        # Editor: WangZX
        # Remark: Absolute map-frame camera height, or None when TF has neither the camera nor the base yet.
        #         Frontier viewpoints are on the robot's floor, so the robot's camera height is used for all.
        # *****
        def robot_yaw(self):
            """Map-frame yaw of the base (2026-12-03 WangZX: heading mode), None without TF."""
            from rclpy.time import Time
            try:
                q = self.tf_buffer.lookup_transform(self.world, self.base_frame, Time()).transform.rotation
            except Exception:
                return None
            return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        def camera_z(self):
            from rclpy.time import Time
            try:
                return float(self.tf_buffer.lookup_transform(
                    self.world, self.camera_frame, Time()).transform.translation.z)
            except Exception:
                pass
            try:
                base = self.tf_buffer.lookup_transform(self.world, self.base_frame, Time())
                return float(base.transform.translation.z) + float(
                    self.sem_context["camera"].get("height_m", 1.5))
            except Exception:
                return None

        def on_map(self, msg):
            self.map = msg

        def on_navigation_map(self, msg):
            self.navigation_map = msg

        def on_exploration_status(self, msg):
            try:
                status = json.loads(msg.data)
                self.viewpoint_request = status.get("viewpoint_request")
                self.skipped_viewpoints = tuple(tuple(xy[:2]) for xy in status.get("skipped", []))
                self.viewpoint_skip_radius = float(status.get("skip_radius_m", 0.5))
            except (TypeError, ValueError):
                self.get_logger().warn("malformed exploration status ignored", throttle_duration_sec=10.0)

        def on_frontiers(self, msg):
            try:
                self.frontiers = json.loads(msg.data)
            except ValueError:
                self.get_logger().warn("malformed frontier JSON ignored", throttle_duration_sec=10.0)

        def on_rtabmap_graph(self, msg):
            try:
                self.rtabmap_graph = snapshot_from_msg(msg)
            except Exception as exc:
                self.get_logger().warn(f"could not read RTAB-Map pose graph: {exc}",
                                       throttle_duration_sec=10.0)

        def tick(self):
            fr, msg = self.frontiers, self.map
            self.refresh_scene_objects()
            self.refresh_room_regions()
            if fr is None or msg is None:
                return
            work_stamp = (fr.get("stamp"), self.object_generation, self.viewpoint_request)
            if work_stamp == self.done_stamp or time.monotonic() - self.last_run < self.min_period:
                return
            self.last_run = time.monotonic()
            try:
                self.process(fr, msg)
                self.done_stamp = work_stamp
            except Exception:
                self.get_logger().error("information gain failed:\n" + traceback.format_exc())

        def on_perception_processed(self, msg):
            stamp = msg.sec + msg.nanosec * 1e-9          # 2026-12-16 WangZX: observe wait (see __init__)
            if self.graph_processed_stamp is None or stamp > self.graph_processed_stamp:
                self.graph_processed_stamp = stamp

        def target_confirm_pending(self):
            """Target VLM confirmations in flight (confirm / same-group judge), 2026-12-16 WangZX: observe wait."""
            return sum(1 for table in (getattr(self, "confirm", {}), getattr(self, "group_judge", {}))
                       for state in table.values() if isinstance(state, dict) and state.get("state") == "pending")

        def refresh_scene_objects(self):
            """Refresh persistent scene-graph object boxes without blocking scoring."""
            now = time.monotonic()
            if self.object_query_pending and now - self.last_object_query > self.object_query_timeout:
                self.get_logger().warn(
                    f"scene-graph object query unanswered after {self.object_query_timeout:.0f} s; re-sending",
                    throttle_duration_sec=10.0)
                try:
                    self.object_query.remove_pending_request(self.object_query_future)
                except Exception:              # noqa: BLE001 - only a cleanup; the re-send is what matters
                    pass
                self.object_query_pending = False
            if self.object_query_pending or now - self.last_object_query < self.object_query_period:
                return
            if self.anchor_enabled:
                self.load_room_labels()       # 2026-11-25 WangZX: room types for the anchor score
            if not self.object_query.service_is_ready():
                return
            req = QueryObjects.Request()
            req.uncertain_only = False
            req.room_id = ""
            req.label_filter = ""
            req.area_filter = []
            self.object_query_pending = True
            self.last_object_query = now
            self.object_query_processed = getattr(self, "graph_processed_stamp", None)   # 2026-12-16 WangZX
            future = self.object_query.call_async(req)
            self.object_query_future = future

            def on_done(done):
                if done is not self.object_query_future:
                    return                     # 2026-11-26 WangZX: answer to a dropped (timed-out) query
                self.object_query_pending = False
                try:
                    response = done.result()
                    if response.success:
                        objects = json.loads(response.serialized_json or "[]")
                        objects = [o for o in objects if isinstance(o, dict)]
                        for obj in objects:
                            label = obj.get("label") or obj.get("name") or ""
                            alignment, created = cached_ontology_alignment(label, self.sem_context)
                            if created and alignment is not None:
                                self.get_logger().info(
                                    "Scene object ontology alignment: "
                                    + json.dumps(alignment, ensure_ascii=False))
                        if objects != self.sem_context.get("objects"):
                            self.sem_context["objects"] = objects
                            self.object_generation += 1
                        # 2026-12-16 WangZX: observe wait -- this answer includes every batch processed before its query;
                        # a new value re-runs the ranking even when the objects did not change
                        sent = getattr(self, "object_query_processed", None)
                        if sent is not None and (getattr(self, "objects_processed_stamp", None) is None
                                                 or sent > self.objects_processed_stamp):
                            self.objects_processed_stamp = sent
                            self.object_generation += 1
                        if len(objects) != self.object_query_count:     # 2026-11-26 WangZX
                            self.get_logger().info(f"scene-graph objects: {len(objects)}",
                                                   throttle_duration_sec=30.0)
                            self.object_query_count = len(objects)
                except Exception as exc:
                    self.get_logger().warn(f"scene-graph object query failed: {exc}",
                                           throttle_duration_sec=10.0)
            future.add_done_callback(on_done)

        def refresh_room_regions(self):
            """Read live room polygons and FOUND's per-room SUN vocabulary types."""
            now = time.monotonic()
            if now - self.last_room_refresh < 1.0:
                return
            self.last_room_refresh = now
            output_dir = (os.environ.get("GRAPH_API_OUTPUT_DIR")
                          or os.environ.get("LOST3DSG_OUTPUT_DIR") or "output")
            room_path = Path(output_dir) / "room.json"
            try:
                document = json.loads(room_path.read_text(encoding="utf-8"))
                rooms = (document if isinstance(document, list) else
                         document.get("rooms") or (document.get("building") or {}).get("rooms") or [])
                type_paths = []
                configured_types = os.environ.get("FOUND_ROOM_TYPES_PATH", "").strip()
                if configured_types:
                    type_paths.append(Path(configured_types))
                type_paths.extend((Path(output_dir) / "room_types.json",
                                   Path("/found/output/room_types.json")))
                typed = {}
                for type_path in type_paths:
                    if type_path.is_file():
                        payload = json.loads(type_path.read_text(encoding="utf-8"))
                        if isinstance(payload, dict):
                            typed.update(payload)
                        break
                enriched = []
                for room in rooms:
                    if not isinstance(room, dict) or room.get("active") is False:
                        continue
                    room = dict(room)
                    rec = typed.get(str(room.get("room_id") or ""), {})
                    if isinstance(rec, dict) and rec.get("room_type"):
                        room["room_type"] = rec["room_type"]
                    enriched.append(room)
                if enriched != self.sem_context["rooms"]:
                    self.sem_context["rooms"] = enriched
                    self.object_generation += 1
            except FileNotFoundError:
                if self.sem_context["rooms"]:
                    self.sem_context["rooms"] = []
                    self.object_generation += 1
            except Exception as exc:
                self.get_logger().warn(f"room polygons/types unavailable: {exc}",
                                       throttle_duration_sec=15.0)

        # *****
        # Date: 2026-12-10
        # Editor: WangZX
        # Remark: Lifecycle P2 -- route-aware Hybrid helpers. route_anchor_viewpoints adds one viewpoint per top
        #         uncovered carrier (nearest to the robot, not blacklisted) and keeps the coarse grid for the
        #         ordering; apply_route annotates every candidate with route_rank / xi_first / unknown_frac.
        #         Both run only with route mode "rpt".
        # *****
        def route_anchor_viewpoints(self, scored_fr, grid, gi):
            self._coarse = None
            if self.where is None or self.anchor_gain is None:
                return
            targets = self.where.top_targets(self.route["anchor_viewpoints"],
                                             self.route["anchor_cover_max"],
                                             self.route["anchor_min_p"])
            if not targets:
                return
            from hylr_route import CoarseGrid, anchor_viewpoints, cell_cost, distance_field
            try:
                cg = CoarseGrid(grid, gi, self.route)
            except ValueError:
                return
            self._coarse = cg
            robot = (scored_fr.get("robot") or [None, None])[:2]
            # 2026-12-10 WangZX: reachability comes from the same coarse grid the router uses (unknown passable at
            # unknown_cost); without the flag evaluate_candidates would apply unreachable_factor to every anchor
            # viewpoint (the frontier payload carries reachability, these entries are built here).
            field = distance_field(cg, robot) if robot[0] is not None else None
            skip = self.skipped_viewpoints
            radius = float(self.viewpoint_skip_radius)
            added = 0
            for target in targets:
                points = anchor_viewpoints(cg, target["xyz"][:2], self.route)
                if robot[0] is not None:
                    points.sort(key=lambda p: math.dist(p, robot))
                for x, y in points:
                    if any(math.hypot(x - sx, y - sy) <= radius for sx, sy in skip):
                        continue
                    if any(math.hypot(x - sx, y - sy) <= sr for sx, sy, sr in self.rect_skip):   # 2026-12-14
                        continue
                    reachable = field is None or math.isfinite(cell_cost(field, cg, (x, y)))
                    if not reachable:
                        continue
                    scored_fr["frontiers"].append({
                        "id": f"A{added}", "viewpoint": [x, y], "source": "anchor", "reachable": True,
                        "anchor": {"carrier": target["carrier"],
                                   "xyz": [round(float(v), 2) for v in target["xyz"][:3]],
                                   "p": round(target["p"], 4), "c": round(target["c"], 3)}})
                    added += 1
                    break                    # one viewpoint per carrier, the rest is covered by re-scoring

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Lifecycle P3 L2-L4 Monitor / Rectify (see __init__). rectify() runs once per ranking on the
        #         fresh posterior: judge the action in flight, read the controller's arrivals and escalations,
        #         run the detectors, act. Returns True when the Where belief was edited (recompute).
        # *****
        def on_status_rectify(self, msg):
            try:
                st = json.loads(msg.data) or {}
            except (ValueError, AttributeError):
                return
            lr = st.get("last_reached")
            if isinstance(lr, dict) and lr.get("t") != self.rect_seen["reached"]:
                self.rect_seen["reached"] = lr.get("t")
                self.rect_inbox.append(("reached", lr))
            esc = (st.get("rectify") or {}).get("escalate")
            if isinstance(esc, dict) and esc.get("id") != self.rect_seen["escalate"]:
                self.rect_seen["escalate"] = esc.get("id")
                self.rect_inbox.append(("escalate", esc))
                self.object_generation += 1

        def rect_open_memory(self):
            if self.rect_memory is None:
                from hylr_memory import experience_path, write_enabled
                from hylr_rectify import ExperienceMemory
                self.rect_memory = ExperienceMemory(experience_path(self.lifecycle), self.recovery,
                                                    writable=write_enabled(self.lifecycle))
                self.get_logger().info(f"[HyLR][MEMORY] M_E {self.rect_memory.path} "
                                       f"({len(self.rect_memory.entries)} entries, write-back "
                                       f"{'on' if self.rect_memory.writable else 'OFF'})")
            return self.rect_memory

        def rect_room_doc(self):
            try:
                with open(os.path.join(_output_dir(), "room.json")) as fh:
                    return json.load(fh)
            except (OSError, ValueError):
                return None

        def rect_key(self, event, grid, gi):
            from hylr_rectify import event_key, room_context
            _, rtype, doors = room_context(self.rect_room_doc(), event.xy)
            event.room_type = event.room_type or rtype
            st = getattr(self.sem_context.get("embedding_model"), "st_model", None)
            encoder = (lambda texts: st.encode(list(texts))) if st is not None else None
            return event_key(event, encoder, grid, gi.resolution, gi.origin_x, gi.origin_y, doors)

        def rect_note(self, kind, event, choice=None, outcome=None, why=None):
            item = {"t": round(time.time(), 1), "kind": kind, "level": event.level, "type": event.type,
                    "cause": event.cause, "action": choice["action"] if choice else None,
                    "how": choice["how"] if choice else None, "outcome": outcome, "why": why}
            self.rect_log = (self.rect_log + [item])[-20:]
            self.record.append("anomalies", dict(item, xy=event.xy, room_type=event.room_type))

        def rect_inst_cover(self, keys):
            by_key = {i["key"]: i for i in self.where.instances}
            return {k: float(by_key[k]["c"]) for k in keys if k in by_key}

        def rect_detect(self, robot, grid, gi):
            """Run the L2-L4 detectors; the first new event, or None."""
            from hylr_rectify import (AnomalyEvent, detect_expectation_miss, detect_prior_contradicted,
                                      detect_semantic_mismatch, detect_stagnation)
            p, now = self.recovery, time.time()
            for kind, payload in self.rect_inbox:
                if kind == "reached":
                    xy = tuple(float(v) for v in (payload.get("xy") or [])[:2])
                    if len(xy) < 2:
                        continue
                    self.rect_arrivals = (self.rect_arrivals + [(now, xy[0], xy[1], self.where.z)])[-20:]
                    near = min(self.rect_expect.items(), key=lambda kv: math.dist(kv[0], xy), default=None)
                    if near is not None and math.dist(near[0], xy) <= 0.3:
                        e = near[1]
                        self.rect_pending_l2 = {"xy": xy, "expected": dict(e["expected"]), "labels": e["labels"],
                                                "before": dict(e["before"]), "t": now}
            escalations = [pl for k, pl in self.rect_inbox if k == "escalate"]
            self.rect_inbox = []
            if escalations:
                e = escalations[-1]
                return AnomalyEvent(e.get("level", "L2"), "escalated", e.get("cause") or "L1 exhausted",
                                    e.get("evidence"), e.get("xy"), e.get("room_type"))
            while self.verify_inbox:                      # 2026-12-14 WangZX: L2/verify from the confirm worker
                v = self.verify_inbox.pop(0)
                if (self.confirm.get(v["oid"]) or {}).get("state") != "verify":
                    continue
                return AnomalyEvent("L2", "verify", (
                    f"{v['label']!r} {v['oid']}: VLM {v['picked']!r} on a {v['grade'] or 'unchecked'} view "
                    f"({v['detail']}) -> needs a better view"),
                    {"oid": v["oid"], "labels": [v["label"]], "center": list(v["center"]),
                     "negatives": self.verify_negatives.get(v["oid"], 0), "reason": v["reason"],
                     "edges": v.get("edges") or [], "camera": v.get("camera")},    # 2026-12-15 WangZX
                    v["center"][:2])
            pend = self.rect_pending_l2
            if pend is not None and now - pend["t"] >= float(p["expect_settle_s"]):
                self.rect_pending_l2 = None
                after = self.rect_inst_cover(pend["expected"].keys())
                ev = detect_expectation_miss(pend["expected"], pend["before"], after, p, pend["xy"], pend["labels"])
                if ev is not None:
                    return ev
            ev = detect_prior_contradicted(self.where.z, p, robot)
            if ev is not None and not self.z_alarmed:
                return ev
            ev = detect_stagnation(self.rect_arrivals, p)
            if ev is not None and now - self.rect_reported.get(ev.cluster(), 0.0) > float(p["l4_window_s"]):
                self.rect_reported[ev.cluster()] = now
                return ev
            if now - self.rect_last_l3 < 5.0 or self.anchor_gain is None:
                return None
            self.rect_last_l3 = now
            if self.rect_feasible is None:
                try:
                    from hylr_rectify import feasible_carriers
                    label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
                    self.rect_feasible = feasible_carriers(label)
                except Exception:                 # noqa: BLE001 - FOUND priors missing: no unexpected-carrier check
                    self.rect_feasible = []
            for rid in sorted(self.where.visited_rooms, key=str):
                poly = self.room_polygons.get(rid)
                if not poly:
                    continue
                explored = self.rect_explored(poly, grid, gi)
                rtype = self.where.rooms.get(rid)
                present = {i["carrier"] for i in self.where.instances if i.get("room") == rid}
                # 2026-12-14 WangZX: how long the room has been mapped and unclassified (classifier latency)
                if rtype or explored < float(p["l3_room_explored"]):
                    self.rect_unclassified.pop(rid, None)
                    unclassified_s = None
                else:
                    unclassified_s = now - self.rect_unclassified.setdefault(rid, now)
                for ev in detect_semantic_mismatch(rid, rtype, explored, self.where.expected_carriers(rtype),
                                                   present, self.rect_feasible, p, self.rect_centroid(poly),
                                                   unclassified_s=unclassified_s):
                    ev.room_type = rtype
                    if ev.cluster() in self.rect_reported:
                        continue
                    self.rect_reported[ev.cluster()] = now
                    return ev
            return None

        @staticmethod
        def rect_centroid(poly):
            return (sum(float(q[0]) for q in poly) / len(poly), sum(float(q[1]) for q in poly) / len(poly))

        @staticmethod
        def rect_explored(poly, grid, gi):
            """Share of the room polygon's cells that are mapped (not unknown)."""
            import cv2
            pts = np.array([[int((float(q[0]) - gi.origin_x) / gi.resolution),
                             int((float(q[1]) - gi.origin_y) / gi.resolution)] for q in poly], dtype=np.int32)
            mask = np.zeros(grid.shape, dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            inside = mask.astype(bool)
            n = int(inside.sum())
            return float((grid[inside] >= 0).sum()) / n if n else 0.0

        def rect_available(self, event):
            llm_ok = (self.rect_llm_calls < int(self.recovery["llm_max_calls"]) and not self.rect_llm_busy
                      and self.anchor is not None and bool(self.anchor_cfg.get("online_llm", True)))
            llm = {"L3": {"llm_reground"}, "L4": {"llm_reinstantiate"}}.get(event.level, set()) if llm_ok else set()
            if event.type == "verify":                   # 2026-12-14 WangZX: L2/verify ladder
                return self.verify_available(event)
            if event.level == "L2":
                return {"alt_viewpoint", "blacklist_viewpoint", "known_reachable"}
            if event.level == "L3":
                base = {"missing_carrier": {"drop_carrier"}, "unexpected_carrier": {"add_carrier"},
                        "unclassified_room": {"split_room_type"}}.get(event.type, {"drop_carrier"})
                # 2026-12-14 WangZX: re-grounding the hypotheses does not classify a room
                return base if event.type == "unclassified_room" else base | llm
            return {"discount_coverage", "boost_other_region"} | llm

        def rectify(self, fr, grid, gi):
            from hylr_rectify import log_monitor
            robot = tuple(float(v) for v in (fr.get("robot") or [])[:2]) or None
            self.rect_grid, self.rect_robot = (grid, gi), robot      # 2026-12-14 WangZX: L2/verify viewpoints
            changed = self.rect_apply_llm()
            if self.rect_attempt is not None:
                changed |= self.rect_judge(robot, grid, gi)
                if self.rect_attempt is not None:
                    self.rect_inbox = [m for m in self.rect_inbox if m[0] == "reached"]
                    return changed
            event = self.rect_detect(robot, grid, gi)
            if event is None:
                return changed
            if event.xy is None and robot is not None:
                event.xy = robot
            self.get_logger().warn(log_monitor(event))
            self.rect_note("monitor", event)
            return self.rect_act(event, grid, gi) or changed

        def rect_act(self, event, grid, gi):
            from hylr_rectify import Attempt, choose_action, log_escalate, log_hold, log_rectify
            key = self.rect_key(event, grid, gi)
            memory = self.rect_open_memory()
            changed = False
            while True:
                choice = choose_action(event, key, memory, self.rect_history, self.recovery,
                                       self.rect_available(event))
                if choice is None and event.type == "verify":   # 2026-12-14 WangZX: ends in a decision
                    tried = self.rect_history.actions(event.cluster())
                    why = f"verify ladder exhausted ({', '.join(tried) or 'no action could run'})"
                    self.get_logger().warn(f"[HyLR][RECTIFY] {event.label} verify exhausted -> final rejection "
                                           f"of {event.evidence.get('oid')} ({', '.join(tried) or 'none ran'})")
                    self.verify_decide(event.evidence.get("oid"), False, why)
                    self.rect_note("exhausted", event, why=why)
                    self.rect_status = {"active": False, "level": event.level, "type": event.type,
                                        "action": None, "how": "final rejection", "cause": event.cause}
                    return changed
                if choice is None and not self.rect_history.failed(event.cluster()):
                    # 2026-12-14 WangZX: no action ran and failed -> no evidence this level is insufficient
                    self.get_logger().warn(log_hold(event, self.rect_history.actions(event.cluster())))
                    self.rect_note("hold", event, why="nothing ran and failed")
                    self.rect_status = {"active": False, "level": event.level, "type": event.type,
                                        "action": None, "how": "hold", "cause": event.cause}
                    return changed
                if choice is None:
                    nxt = event.escalate()
                    self.get_logger().warn(log_escalate(event, nxt))
                    self.rect_note("escalate", event, why=nxt.level if nxt else "none")
                    if nxt is None:
                        self.rect_status = {"active": False, "level": event.level, "type": event.type,
                                            "action": None, "how": "exhausted", "cause": event.cause}
                        return changed
                    event, key = nxt, self.rect_key(nxt, grid, gi)
                    continue
                detail = self.rect_execute(choice, event)
                if detail is None:
                    self.rect_history.add(event.cluster(), choice["action"], "unavailable")
                    continue
                self.get_logger().warn(log_rectify(event, choice, detail))
                self.rect_note("rectify", event, choice)
                baseline = {"z": self.where.z, "esc": self.rect_seen["escalate"], "cover": self.rect_inst_cover(
                    [int(k) if str(k).isdigit() else k for k in event.evidence.get("carriers") or []])}
                if choice["action"] == "split_room_type":     # 2026-12-14 WangZX: for the classifier check
                    baseline.update(room_id=event.evidence.get("room_id"),
                                    room_type=self.where.rooms.get(event.evidence.get("room_id")))
                self.rect_attempt = Attempt(event, choice, key, baseline=baseline)
                self.rect_status = self.rect_attempt.status()
                return True

        def rect_execute(self, choice, event):
            """Run one L2-L4 action; a short description, or None when it does not apply."""
            a, w, ev = choice["action"], self.where, event.evidence
            xy = event.xy
            if a == "recrop":                             # 2026-12-14 WangZX: L2/verify actions
                return self.verify_ask(event)
            if a in ("approach_view", "alt_side_view", "look_up_view"):     # 2026-12-15 WangZX: + look_up_view
                return self.verify_go(event, {"approach_view": "near", "alt_side_view": "far"}.get(a, "look"), a)
            if a == "alt_viewpoint" and xy is not None:
                self.rect_skip.append([xy[0], xy[1], float(self.recovery["l2_skip_radius_m"])])
                return f"skip ({xy[0]:.1f}, {xy[1]:.1f}); another side of the carrier"
            if a == "blacklist_viewpoint" and xy is not None:
                self.rect_skip.append([xy[0], xy[1], 2.0 * float(self.recovery["l2_skip_radius_m"])])
                return f"skip {2.0 * float(self.recovery['l2_skip_radius_m']):.1f} m around ({xy[0]:.1f}, {xy[1]:.1f})"
            if a == "known_reachable":
                keys = [int(k) if str(k).isdigit() else k for k in ev.get("carriers") or []]
                insts = [i for i in w.instances if i["key"] in keys and i.get("xyz")]
                if not insts:
                    return None
                far = float(self.lifecycle["detect_zero_m"])
                spots = [(math.dist(a_[1:3], insts[0]["xyz"][:2]), a_[1:3]) for a_ in self.rect_arrivals
                         if xy is None or math.dist(a_[1:3], xy) > 0.5]
                spots = [sp for sp in spots if sp[0] <= far]
                if not spots:
                    return None
                best = min(spots)[1]
                self.rect_extra.append([best[0], best[1]])
                return f"look again from reached ({best[0]:.1f}, {best[1]:.1f})"
            if a == "drop_carrier":
                carriers = ev.get("carriers") or []
                if event.type == "escalated":           # instance keys from L2: their carrier types
                    keys = {int(k) if str(k).isdigit() else k for k in carriers}
                    pairs = {(i["carrier"], w.rooms.get(i.get("room"))) for i in w.instances if i["key"] in keys}
                else:
                    pairs = {(c, event.room_type) for c in carriers}
                moved = sum(w.drop_carrier(c, rt, keep=0.0 if event.type != "escalated" else 0.5) for c, rt in pairs)
                if moved <= 0.0:
                    return None
                return f"{', '.join(sorted(c for c, _ in pairs))} (p moved {moved:.2f} to the room residual)"
            if a == "add_carrier":
                added = sum(w.add_carrier(c, event.room_type) for c in ev.get("carriers") or [])
                if added <= 0.0:
                    return None
                return f"{', '.join(ev.get('carriers') or [])} into {event.room_type} (p {added:.2f})"
            if a == "split_room_type":
                # 2026-12-14 WangZX: by the carriers found in the room, not the target's most likely type
                rid = ev.get("room_id")
                present = {i["carrier"] for i in w.instances if i.get("room") == rid}
                rtype = w.type_from_carriers(present) if rid else None
                if not rtype:
                    return None
                w.set_room_type(rid, rtype)
                return f"room {rid} -> {rtype} (by {', '.join(sorted(present)) or 'no carriers'})"
            if a == "discount_coverage":
                n = w.discount_coverage(0.5)
                return f"coverage x0.5 on {n} carriers (revisits allowed)"
            if a == "boost_other_region":
                b = w.boost_other(0.3)
                return f"b0(other_region) -> {b:.2f}"
            if a in ("llm_reground", "llm_reinstantiate"):
                return self.rect_start_llm(choice, event)
            return None

        def rect_start_llm(self, choice, event):
            from hylr_rectify import llm_hypotheses, recovery_note
            label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            template = (self.anchor or {}).get("template")
            if template is None:
                return None
            snapshot = self.scene_snapshot()
            note = recovery_note(event, choice, self.rect_history)
            keep_b0 = choice["action"] == "llm_reground"
            timeout = float(self.recovery.get("llm_timeout_s") or self.anchor_cfg.get("llm_timeout_s", 30.0))
            self.rect_llm_calls += 1
            self.rect_llm_busy = True

            def work():
                try:
                    from llm_utils import llm_call
                    hyps, notes, meta = llm_hypotheses(
                        label, template, snapshot,
                        lambda sy, us, t: llm_call(sy, us, temperature=t, timeout=timeout, retries=0,
                                                   log=self.get_logger().warn), note)
                    self.rect_llm_result = {"hyps": hyps, "keep_b0": keep_b0, "notes": notes,
                                            "latency": meta.get("latency_s")}
                except Exception as exc:            # noqa: BLE001 - judged as a failed action
                    self.rect_llm_result = {"error": f"{type(exc).__name__}: {exc}"}
                finally:
                    self.rect_llm_busy = False

            threading.Thread(target=work, daemon=True, name="hylr-rectify-llm").start()
            return (f"Prompt B with recovery context ({len(snapshot.get('rooms') or [])} rooms, "
                    f"call {self.rect_llm_calls}/{self.recovery['llm_max_calls']}, "
                    f"{'anchors only' if keep_b0 else 'b0 + anchors'})")

        def rect_apply_llm(self):
            res, self.rect_llm_result = self.rect_llm_result, None
            if res is None:
                return False
            att = self.rect_attempt
            if res.get("error") or not res.get("hyps"):
                if att is not None and att.action in ("llm_reground", "llm_reinstantiate"):
                    # 2026-12-14 WangZX: an exception / timeout is infrastructure ("unavailable"); an answer
                    # with no usable hypothesis is a failed action
                    if res.get("error"):
                        att.baseline["llm_unavailable"] = res["error"]
                    else:
                        att.baseline["llm_failed"] = "no hypotheses"
                return False
            self.where.reset_hypotheses(res["hyps"], keep_b0=res["keep_b0"])
            if self.anchor is not None:
                self.anchor["hypotheses"] = res["hyps"]
            self.get_logger().info(f"[HyLR][RECTIFY] LLM hypotheses applied ({len(res['hyps'])} room types, "
                                   f"{res.get('latency')} s): {[h['region_type'] for h in res['hyps']]}")
            self.object_generation += 1
            return True

        def rect_judge(self, robot, grid, gi):
            """Success / failure of the action in flight; a failure moves on to the next action."""
            from hylr_rectify import log_outcome
            att, p, now = self.rect_attempt, self.recovery, time.time()
            lvl, age = att.event.level, now - att.t0
            done, ok, why, stop = False, False, "", False
            if att.baseline.get("llm_unavailable"):
                return self.rect_unavailable(att, f"LLM: {att.baseline['llm_unavailable']}", grid, gi)
            if att.baseline.get("llm_failed"):
                done, why = True, f"LLM: {att.baseline['llm_failed']}"
            elif att.event.type == "verify":              # 2026-12-14 WangZX: L2/verify (hylr_verify)
                res = self.verify_judge(att, age)
                if res is not None:
                    done, ok, why, stop = True, res[0], res[1], res[2]
                    self.verify_prev, self.verify_vp = self.verify_vp or self.verify_prev, None
            elif att.action == "split_room_type":
                # 2026-12-14 WangZX: confirmed only by the room classifier; when it disagrees the room is
                # classified anyway (anomaly gone): record the failure, do not climb the ladder
                rid, given = att.baseline.get("room_id"), att.baseline.get("room_type")
                raw = (getattr(self.where, "rooms_raw", {}) or {}).get(rid)
                if raw:
                    done, ok, stop = True, raw == given, True
                    why = f"classifier says {raw}" + ("" if ok else f", not {given}")
                elif age >= float(p["l3_confirm_s"]):
                    return self.rect_unavailable(att, f"not confirmed by the classifier in {age:.0f} s",
                                                 grid, gi, retry=False)
            elif lvl == "L2" and not att.baseline["cover"]:
                # no carrier involved (hand-over from L1): success = no further L1 hand-over in the window
                if self.rect_seen["escalate"] != att.baseline.get("esc"):
                    done, why = True, "L1 handed over again"
                elif age >= float(p["l2_window_s"]):
                    done, ok, why = True, True, f"no L1 hand-over for {age:.0f} s"
            elif lvl == "L2":
                cov = self.rect_inst_cover(att.baseline["cover"].keys())
                best = max(cov.values(), default=0.0)
                if best >= float(p["l2_success_cover"]):
                    done, ok, why = True, True, f"carrier coverage {best:.2f}"
                elif age >= float(p["l2_window_s"]):
                    done, why = True, f"coverage {best:.2f} after {age:.0f} s"
            elif lvl == "L3":
                again = self.rect_reported.get(att.event.cluster(), 0.0) > att.t0
                if again:
                    done, why = True, "anomaly recurred"
                elif age >= float(p["l3_quiet_s"]):
                    done, ok, why = True, True, f"quiet for {age:.0f} s"
            else:
                z_ok = self.where.z >= float(p["z_alarm"])
                if att.action in ("llm_reground", "llm_reinstantiate") and self.rect_llm_busy:
                    pass
                elif att.event.type == "prior_contradicted" and z_ok:
                    done, ok, why = True, True, f"Z_t {self.where.z:.3f}"
                elif age >= float(p["l4_window_s"]):
                    ok = z_ok and self.rect_reported.get(att.event.cluster(), 0.0) <= att.t0
                    done, why = True, f"Z_t {self.where.z:.3f} after {age:.0f} s"
            if not done:
                return False
            self.rect_attempt = None
            entry = self.rect_open_memory().record(att.key, att.event, att.action, ok,
                                                   {"node": "info_gain", "target": self.objectnav_target})
            self.rect_history.add(att.event.cluster(), att.action, "success" if ok else "failed")
            self.get_logger().warn(log_outcome(att.event, att.action, ok, why, entry))
            self.rect_note("outcome", att.event, att.choice, "success" if ok else "failed", why)
            self.rect_status = dict(att.status(), active=False, outcome="success" if ok else "failed", why=why)
            if ok or stop:
                return False
            return self.rect_act(att.event, grid, gi)

        def rect_unavailable(self, att, why, grid, gi, retry=True):
            """2026-12-14 WangZX: the action could not be judged (LLM timeout / exception, no confirmation):
            no M_E write-back, H^R marks it unavailable, and the ladder goes on (retry) or stops."""
            from hylr_rectify import log_outcome
            self.rect_attempt = None
            self.rect_history.add(att.event.cluster(), att.action, "unavailable")
            self.get_logger().warn(log_outcome(att.event, att.action, None, why))
            self.rect_note("outcome", att.event, att.choice, "unavailable", why)
            self.rect_status = dict(att.status(), active=False, outcome="unavailable", why=why)
            return self.rect_act(att.event, grid, gi) if retry else False

        def rect_add_viewpoints(self, scored_fr):
            for k, (x, y) in enumerate(self.rect_extra[-3:]):
                scored_fr["frontiers"].append({"id": f"R{k}", "viewpoint": [x, y], "source": "anchor",
                                               "reachable": True, "rectify": "known_reachable"})
            if self.verify_vp is not None:                # 2026-12-14 WangZX: L2/verify viewpoint (id V0)
                x, y = self.verify_vp["xy"]
                scored_fr["frontiers"].append({"id": "V0", "viewpoint": [x, y], "source": "anchor",
                                               "reachable": True, "rectify": "verify"})

        def rect_verify_first(self, out):
            """2026-12-14 WangZX: the L2/verify viewpoint goes first (route_rank -1, top utility)."""
            if self.verify_vp is None:
                return
            cands = out.get("candidates") or []
            top = max((float(c.get("utility", 0.0)) for c in cands), default=0.0)
            for c in cands:
                if str(c.get("id")) == "V0":
                    c["route_rank"], c["utility"], c["rectify"] = -1, round(top + 1.0, 4), "verify"
                    # 2026-12-15 WangZX: face the object, and ask for look-up frames when the action wants them
                    vp, center = self.verify_vp, self.verify_vp.get("center")
                    if center and getattr(self, "heading_mode", "fov") == "fov":
                        c["best_yaw"] = round(math.atan2(center[1] - vp["xy"][1], center[0] - vp["xy"][0]), 4)
                    lk = getattr(self, "look_up", {})
                    if vp.get("look_up") and lk.get("frames"):
                        c["look_up_frames"], c["look_up_deg"] = lk["frames"], lk["deg"]

        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: L2/verify helpers (see __init__ and hylr_verify). The view the VLM is asked on is rebuilt from
        #         the archived frame (frames/<frame_id>.jpg) and the detection's 2D box: square, centred, with
        #         context, the box drawn in red. Only views graded "ok" (not cut by the border, not tiny) count.
        # *****
        def verify_views(self, oid, since=None):
            from hylr_verify import DetectionTail, views_of
            with self.verify_lock:
                if self.verify_tail is None:
                    self.verify_tail = DetectionTail(os.path.join(_output_dir(), "detections.jsonl"))
                rows = list(self.verify_tail.poll())
            return views_of(rows, self.verify_center.get(oid), float(self.recovery["verify_match_m"]), since=since)

        def verify_size(self, frame_id):
            if frame_id not in self.verify_sizes:
                import cv2
                from hylr_verify import frame_path
                img = cv2.imread(frame_path(_output_dir(), frame_id))
                self.verify_sizes[frame_id] = (img.shape[1], img.shape[0]) if img is not None else None
            return self.verify_sizes[frame_id]

        def verify_handoff(self, oid, label, picked, reason):
            """Called by the confirm worker on a VLM "no": True = L2/verify takes over (queued), False = the
            verdict stands (a qualified view, and a confusable class picked or enough "no" answers)."""
            from hylr_verify import crop_grade
            center = self.verify_center.get(oid)
            if center is None:
                return False
            views = self.verify_views(oid)
            first = views[0] if views else None   # the admission view: the crop the VLM was shown
            size = self.verify_size(first["frame_id"]) if first else None
            grade, detail = (crop_grade(first["bbox_2d"], size[0], size[1], self.recovery) if size
                             else (None, "admission view not found in the archive"))
            if grade == "ok":
                self.verify_asked.setdefault(oid, set()).add(first["id"])
                if picked != "none":
                    return False
                n = self.verify_negatives[oid] = self.verify_negatives.get(oid, 0) + 1
                if n >= int(self.recovery["verify_negatives"]):
                    return False
            from hylr_verify import cut_edges        # 2026-12-15 WangZX: which border, and where it was seen from
            edges = cut_edges(first["bbox_2d"], size[0], size[1], self.recovery) if size else []
            self.verify_inbox.append({"oid": oid, "label": label, "picked": picked, "reason": reason,
                                      "grade": grade, "detail": detail, "center": center, "edges": edges,
                                      "camera": (first or {}).get("camera")})
            return True

        def verify_available(self, event):
            out = {"approach_view", "alt_side_view"}
            if self.verify_pick(event.evidence.get("oid"))[0] is not None:
                out.add("recrop")
            if self.verify_look_up(event):                # 2026-12-15 WangZX: top cut or a high category
                out.add("look_up_view")
            return out

        def verify_look_up(self, event):
            """2026-12-15 WangZX: look-up frames help this candidate (cut by the top border, or a high label)."""
            from hylr_verify import high_label
            if not getattr(self, "look_up", {}).get("on"):
                return False
            ev = event.evidence
            return ("top" in (ev.get("edges") or []) or self.target_high
                    or any(high_label(l, self.look_up["labels"]) for l in ev.get("labels") or []))

        def verify_pick(self, oid, since=None):
            from hylr_verify import best_view
            return best_view(self.verify_views(oid, since=since), self.verify_size, self.recovery,
                             exclude=self.verify_asked.get(oid, set()))

        def verify_ask(self, event, since=None):
            """Ask the VLM on the best qualified view not shown yet; a description, or None (no such view)."""
            import base64
            import cv2
            from hylr_verify import build_view_crop, frame_path, verify_prompt
            oid = event.evidence.get("oid")
            row, detail = self.verify_pick(oid, since=since)
            if row is None:
                return None
            jpg = build_view_crop(cv2.imread(frame_path(_output_dir(), row["frame_id"])), row["bbox_2d"],
                                  self.recovery)
            if jpg is None:
                return None
            self.verify_asked.setdefault(oid, set()).add(row["id"])
            label = (event.evidence.get("labels") or [self.objectnav_target])[0]
            attrs = (((self.anchor or {}).get("template") or {}).get("confirmation") or {}).get("attributes") or []
            confus = (((self.anchor or {}).get("template") or {}).get("confirmation") or {}).get("confusables") or []
            options = [(label, "; ".join(attrs))] + [(c["class"], c.get("cue", "")) for c in confus[:5]]
            self.verify_vlm[oid] = {"state": "pending", "view": row["frame_id"], "detail": detail}
            img = base64.b64encode(jpg).decode()

            def work():
                t0 = time.perf_counter()
                try:
                    from cv_utils import vlm_call
                    raw = vlm_call(verify_prompt(options), encoded_image=img, timeout=30.0,
                                   response_format={"type": "json_object"}, image_mime_type="image/jpeg",
                                   request_kind="objectnav_verify")
                    reply = json.loads(raw)
                    choice = str(reply.get("choice") or "").strip().upper()[:1]
                    letters = "ABCDEFG"
                    picked = options[letters.index(choice)][0] if choice in letters[:len(options)] else "none"
                    self.verify_vlm[oid] = {"state": "yes" if choice == "A" else "no", "picked": picked,
                                            "reason": str(reply.get("reason") or "").strip()[:120],
                                            "view": row["frame_id"], "detail": detail,
                                            "latency": round(time.perf_counter() - t0, 1)}
                except Exception as exc:                  # noqa: BLE001 - judged as a failed look
                    self.verify_vlm[oid] = {"state": "error", "reason": f"{type(exc).__name__}: {exc}",
                                            "view": row["frame_id"], "detail": detail}
                self.object_generation += 1

            threading.Thread(target=work, daemon=True, name="hylr-verify-vlm").start()
            return f"asking the VLM on view {row['frame_id']} ({detail})"

        def verify_go(self, event, side, action):
            """Viewpoint facing the object on the robot's side (near) or the other side (far); None if none."""
            from hylr_route import CoarseGrid, anchor_viewpoints
            from hylr_verify import look_up_distance, side_viewpoint
            center, oid = event.evidence.get("center"), event.evidence.get("oid")
            if not center or self.rect_grid is None:
                return None
            grid, gi = self.rect_grid
            try:
                cg = CoarseGrid(grid, gi, self.route)
            except ValueError:
                return None
            # 2026-12-15 WangZX: look_up_view stands where the object was admitted from (clamped), not closer
            cam = event.evidence.get("camera")
            if not (cam and len(cam) >= 2 and cam[0] is not None and cam[1] is not None):
                cam = self.rect_robot or center
            stand = (look_up_distance(cam, center, self.recovery) if side == "look"
                     else float(self.recovery["verify_view_m"]))
            points = anchor_viewpoints(cg, center[:2], dict(self.route, anchor_view_m=stand))
            robot = self.rect_robot
            last = self.verify_vp or self.verify_prev
            if last is not None and side == "far":
                points = [p for p in points if math.dist(p, last["xy"]) > 0.5] or points
            xy = side_viewpoint(points, center[:2], robot, "far" if side == "far" else "near")
            if xy is None:
                return None
            # 2026-12-15 WangZX: face the object; raise the camera on look_up_view, and on every view of a
            # candidate cut by the top border (driving closer alone cuts more of it)
            lk = getattr(self, "look_up", {"on": False, "frames": 0, "deg": 0.0})
            look = action == "look_up_view" or (lk["on"] and "top" in (event.evidence.get("edges") or []))
            self.verify_vp = {"xy": [float(xy[0]), float(xy[1])], "oid": oid, "action": action,
                              "center": [float(center[0]), float(center[1])], "look_up": bool(look)}
            return (f"drive to ({xy[0]:.1f}, {xy[1]:.1f}), {math.dist(xy, center[:2]):.1f} m from the object, "
                    f"{'its other side' if side == 'far' else 'facing it'}"
                    + (f", camera raised to {lk['deg']:+.0f} deg for {lk['frames']} frames" if look else ""))

        def verify_decide(self, oid, yes, why):
            """The final verdict of L2/verify, applied by the next ranking (What belief + reject set)."""
            if oid is None:
                return
            self.verify_vp = None
            label = (self.confirm.get(oid) or {}).get("choice")
            self.confirm[oid] = ({"state": "accepted", "choice": label, "why": why} if yes else
                                 {"state": "rejected", "choice": "none", "why": f"L2/verify: {why}"})
            self.get_logger().info(f"[HyLR][CONFIRM] {oid}: L2/verify -> {'accepted' if yes else 'rejected'} "
                                   f"({why})")
            self.object_generation += 1

        def verify_judge(self, att, age):
            """-> None (not decided yet) or (success, why, stop) for the L2/verify action in flight."""
            ev, p = att.event.evidence, self.recovery
            oid = ev.get("oid")
            res = self.verify_vlm.get(oid)
            if res is not None and res["state"] != "pending":
                self.verify_vlm.pop(oid, None)
                if res["state"] == "yes":
                    why = f"VLM picked the target on view {res['view']} ({res['detail']}): {res.get('reason')}"
                    self.verify_decide(oid, True, why)
                    return True, why, True
                if res["state"] == "error":
                    return False, f"VLM failed: {res['reason']}", False
                n = self.verify_negatives[oid] = self.verify_negatives.get(oid, 0) + 1
                why = (f"VLM {res['picked']!r} on qualified view {res['view']} ({n}/{p['verify_negatives']}): "
                       f"{res.get('reason')}")
                if n >= int(p["verify_negatives"]) or res["picked"] != "none":
                    self.verify_decide(oid, False, why)
                    return False, why, True
                return False, why, False
            if res is not None:                           # the VLM is still answering
                return (False, "VLM did not answer", False) if age > float(p["verify_window_s"]) + 60.0 else None
            if att.action in ("approach_view", "alt_side_view", "look_up_view"):   # 2026-12-15 WangZX
                detail = self.verify_ask(att.event, since=att.t0)
                if detail is not None:
                    self.get_logger().info(f"[HyLR][RECTIFY] {att.event.label} verify {att.action}: new view, "
                                           f"{detail}")
                    return None
            if age >= float(p["verify_window_s"]):
                self.verify_vp = None
                return False, f"no qualified view in {age:.0f} s", False
            return None

        def rect_candidates(self, out):
            """Drop L2-skipped candidates; attach the expected observation E^ (carrier key -> d) to the rest."""
            from hylr_belief import detection_probability
            cands = out.get("candidates") or []
            if self.rect_skip:
                cands = [c for c in cands if not any(
                    math.hypot(float(c["viewpoint"][0]) - sx, float(c["viewpoint"][1]) - sy) <= sr
                    for sx, sy, sr in self.rect_skip)]
                out["candidates"] = cands
            alpha = float(self.lifecycle["alpha_detect"])
            by_key = {i["key"]: i for i in self.where.instances}
            for c in cands:
                expected, labels = {}, {}
                for row in c.get("visible_objects") or []:
                    if not row.get("carrier") or row.get("in_view") is False:
                        continue
                    inst = self.where.instance_of(row, row["carrier"])
                    if inst is None:
                        continue
                    d = alpha * detection_probability(row.get("distance_m"), self.lifecycle)
                    if d > expected.get(inst["key"], 0.0):
                        expected[inst["key"]] = d
                        labels[inst["key"]] = inst.get("label") or row["carrier"]
                if not expected:
                    continue
                c["expect"] = {str(k): round(v, 3) for k, v in expected.items()}
                vp = c["viewpoint"]
                self.rect_expect[(round(float(vp[0]), 1), round(float(vp[1]), 1))] = {
                    "expected": expected, "labels": labels,
                    "before": {k: float(by_key[k]["c"]) for k in expected if k in by_key}}
            if len(self.rect_expect) > 400:
                self.rect_expect = dict(list(self.rect_expect.items())[-200:])

        def apply_route(self, out, fr, grid, gi):
            robot = fr.get("robot")
            if robot is None:
                return
            from hylr_route import CoarseGrid, plan_route
            cg = self._coarse
            if cg is None:
                try:
                    cg = CoarseGrid(grid, gi, self.route)
                except ValueError:
                    return
            self._coarse = None
            # *****
            # Date: 2026-12-14
            # Editor: WangZX
            # Remark: p_model elements (default): the remaining probability q of the route is computed on the
            #         belief elements with identical views counted once (hylr_route.ElementCover), so overlapping
            #         viewpoints no longer count the same evidence twice. p_model fused = the 12-10 heuristic
            #         p(v) = 1 - (1 - S)(1 - geo_weight * G/maxG) with independent vertices (ablation).
            # *****
            from hylr_route import belief_elements, fused_probability
            candidates = out.get("candidates") or []
            if self.route.get("p_model") == "elements" and self.where is not None:
                mass, cover_of = belief_elements(candidates, self.where, self.lifecycle)
                plan = plan_route(candidates, cg, robot[:2], self.route, cover_of=cover_of, mass=mass)
                for candidate in candidates:
                    if str(candidate.get("id")) in plan.get("p", {}):
                        candidate["p_route"] = plan["p"][str(candidate.get("id"))]
            else:
                fused = fused_probability(candidates, self.route["geo_weight"])
                for candidate in candidates:
                    candidate["p_route"] = round(fused.get(str(candidate.get("id")), 0.0), 4)
                plan = plan_route(candidates, cg, robot[:2], self.route,
                                  p_of=lambda c: fused.get(str(c.get("id")), 0.0))
            if not plan["vertices"]:
                return
            rank = {cid: i for i, cid in enumerate(plan["order"])}
            for candidate in out.get("candidates") or []:
                cid = str(candidate.get("id"))
                if cid not in plan["per_first"]:
                    continue
                candidate["route_rank"] = rank.get(cid, len(rank))
                candidate["xi_first"] = plan["per_first"][cid]
                candidate["unknown_frac"] = plan["unknown_frac"].get(cid)
            # 2026-12-10 WangZX: the full ordered route (path + waypoints) travels with the payload so the BEV can
            #                 draw the whole RPT* plan, not only the leg the executor is currently driving.
            out["route"] = {"first": plan["first"], "order": plan["order"],
                            "vertices": plan["vertices"], "xi": plan["per_first"],
                            "unknown_frac": plan["unknown_frac"],
                            "path": plan.get("path") or [],
                            "waypoints": plan.get("waypoints") or [],
                            "p_model": plan.get("p_model")}
            self.get_logger().info(
                f"[HyLR][ROUTE] first {plan['first']} xi {plan['per_first'].get(plan['first'])} "
                f"over {plan['vertices']} vertices, unknown share "
                f"{plan['unknown_frac'].get(plan['first'])}", throttle_duration_sec=10.0)

        def process(self, fr, msg):
            graph_stamp = getattr(self, "objects_processed_stamp", None)   # 2026-12-16 WangZX: observe wait
            info = msg.info
            if info.width <= 0 or info.height <= 0 or len(msg.data) != info.width * info.height:
                return
            grid = np.asarray(msg.data, dtype=np.int16).reshape(info.height, info.width)
            gi = GridInfo(info.resolution, info.origin.position.x, info.origin.position.y,
                          _yaw(info.origin.orientation))
            scored_fr = dict(fr)
            scored_fr["frontiers"] = [dict(frontier) for frontier in fr.get("frontiers") or []]
            if self.viewpoint_request is not None and fr.get("robot") and self.navigation_map is not None:
                nav = self.navigation_map
                meta = nav.info
                if meta.width > 0 and meta.height > 0 and len(nav.data) == meta.width * meta.height:
                    nav_grid = np.asarray(nav.data, dtype=np.int16).reshape(meta.height, meta.width)
                    nav_info = GridInfo(meta.resolution, meta.origin.position.x, meta.origin.position.y,
                                        _yaw(meta.origin.orientation))
                    scored_fr["frontiers"].extend(sample_viewpoint_candidates(
                        nav_grid, nav_info, fr["robot"][:2], self.rtabmap_graph,
                        self.planner_cfg, self.frontier_cfg, skipped=self.skipped_viewpoints,
                        skip_radius_m=self.viewpoint_skip_radius))
            # With no unknown boundary left, score spatially distinct, reachable RTAB-Map poses
            # exactly like ordinary frontier viewpoints. This keeps CRMI and ObjectNav semantics
            # active while the controller searches for a useful new viewing position.
            if (not scored_fr["frontiers"] and self.topology_enabled and self.rtabmap_graph
                    and fr.get("robot")):
                scored_fr["frontiers"] = sample_viewpoint_candidates(
                    grid, gi, fr["robot"][:2], self.rtabmap_graph,
                    self.planner_cfg, self.frontier_cfg)
                if not scored_fr["frontiers"]:
                    # Retain a safe fallback to known graph poses when the free-space map has
                    # no novel sampled cell with enough clearance.
                    scored_fr["frontiers"] = viewpoint_candidates(
                        self.rtabmap_graph, fr["robot"][:2], self.topology_start_snap_m)
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: Give the visibility model the absolute camera height. Without it (no TF yet) skip
            #         visibility for this round instead of placing the camera at z=1.5 in the map frame.
            #         The shallow copy shares the embedding cache with sem_context.
            # *****
            cam_z = self.camera_z()
            sem_context = dict(self.sem_context)
            sem_context["camera"] = dict(self.sem_context.get("camera") or {}, z_m=cam_z)
            if cam_z is None:
                sem_context["objects"] = None
                self.get_logger().warn(
                    f"no TF {self.world}->{self.camera_frame} / {self.base_frame}: "
                    "object visibility skipped this round", throttle_duration_sec=10.0)
            # 2026-12-02 WangZX: Sara's room of every candidate (room.json polygons + FOUND room types)
            context = sem_context
            rooms = context["rooms"]
            for frontier in scored_fr["frontiers"]:
                room_id, room_type = room_type_for_candidate(frontier["viewpoint"], rooms)
                if room_id:
                    frontier.update(room_id=room_id, room_type=room_type)
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: Anchor score instead of LOST once the template initialisation is done (switch on only).
            # *****
            scorer = self.semantic
            # 2026-12-14 WangZX: a background mode L that has answered is swapped in before the ranking
            if self.deferred_l is not None and self.anchor_gain is not None and self.deferred_l["done"].is_set():
                self.apply_deferred_l()
            if self.anchor_gain is not None:
                # *****
                # Date: 2026-12-10
                # Editor: WangZX
                # Remark: Lifecycle P1 (belief bayes): register the carriers of the scene graph, add this look,
                #         recompute the posterior before scoring. Exploration counts as exhausted only once the
                #         frontier list is empty after having been non-empty (not at the very start).
                # *****
                if self.where is not None:
                    import anchor_template as at
                    has_frontiers = bool(fr.get("frontiers"))
                    self.seen_frontiers = self.seen_frontiers or has_frontiers
                    self.where.exhausted = self.seen_frontiers and not has_frontiers
                    self.where.sync_objects(sem_context.get("objects") or [], at.bind_carrier,
                                            self.anchor_gain.object_room)
                self.update_checked(fr.get("robot"), cam_z, grid, gi)
                if self.where is not None:
                    self.where.compute()
                    # 2026-12-14 WangZX: lifecycle P3 -- L2-L4 Monitor / Rectify on the fresh posterior
                    if self.rect_on and self.rectify(fr, grid, gi):
                        self.where.compute()
                    # *****
                    # Date: 2026-12-10
                    # Editor: WangZX
                    # Remark: Lifecycle P2: viewpoints around the best uncovered carriers join the candidate set
                    #         even while frontiers are still left, so "the table was clean, check the counter in
                    #         this room" is reachable at all. The coarse grid is reused by the route ordering.
                    # *****
                    if self.route_mode == "rpt":
                        self.route_anchor_viewpoints(scored_fr, grid, gi)
                    if self.rect_on:
                        self.rect_add_viewpoints(scored_fr)
                    alarm = self.where.z < float(self.lifecycle["z_alarm"])
                    if alarm and not self.z_alarmed:
                        self.get_logger().warn(f"[HyLR][BELIEF] evidence Z_t={self.where.z:.3f} < z_alarm "
                                               f"{self.lifecycle['z_alarm']}: the prior is contradicted "
                                               f"(rooms {self.where.summary()['rooms']})")
                    self.z_alarmed = alarm
                scorer = self.anchor_gain
            out = evaluate_candidates(grid, gi, scored_fr, self.params, scorer, sem_context)
            if self.rect_on and self.where is not None:       # 2026-12-14 WangZX: P3 L2 skips and E^
                self.rect_candidates(out)
            if self.route_mode == "rpt" and out.get("candidates"):
                self.apply_route(out, fr, grid, gi)
            if self.rect_on and self.where is not None:       # 2026-12-14 WangZX: L2/verify viewpoint first
                self.rect_verify_first(out)
            if getattr(self, "target_high", False):           # 2026-12-15 WangZX: look-up frames, high target
                for c in out.get("candidates") or []:
                    if "look_up_frames" not in c and isinstance(c.get("best_yaw"), (int, float)):
                        c["look_up_frames"], c["look_up_deg"] = self.look_up["frames"], self.look_up["deg"]
            if self.viewpoint_request is not None:
                out["viewpoint_request"] = self.viewpoint_request
            target_fields = self.sem_context.get("target_fields") or {}
            room_prior = context.get("room_prior")
            out.update({"stamp": time.time(), "frame_id": self.world,
                        "task": self.task_mode,
                        # 2026-12-16 WangZX: observe wait (see on_perception_processed)
                        "graph_processed_stamp": graph_stamp,
                        "target": self.objectnav_target or None,
                        "ontology_alignment_status": context.get(
                            "ontology_alignment_status", "disabled"),
                        "target_ontology_alignment": cached_ontology_alignment(
                            target_fields.get("label"), context)[0],
                        "room_prior_status": ("ready" if room_prior
                                              is not None else "unavailable"),
                        "room_prior_path": context.get("room_prior_path"),
                        "target_room_alignment": (room_prior.distribution(context)
                                                  if room_prior is not None else None),
                        "target_fields": {k: target_fields.get(k) for k in
                                          ("label", "color", "material", "description")}
                        if self.task_mode == "ObjectNav" and target_fields else None})
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: Target found = an object already in the scene graph matches the target. Perception put it
            #         there, so it has been seen; the former extra test (predicted visible from the current pose
            #         within fov_max_depth_m) left a labelled chair "not found" until the robot was within
            #         ~1.4 m of it horizontally (camera 1.5 m up, 1.8 m range), while perception had mapped it
            #         from much farther. Thresholds and the evidence rule are unchanged. Among the matches the
            #         one nearest to the camera is taken (same floor first); the controller then plans the
            #         approach to it. Predicted visibility stays in use for the frontier semantic gain only.
            # *****
            if self.task_mode == "ObjectNav" and self.objectnav_target and fr.get("robot"):
                rx, ry = float(fr["robot"][0]), float(fr["robot"][1])
                # *****
                # Date: 2026-12-02
                # Editor: WangZX
                # Remark: Sara's parse gate: no match while the target attributes are still being parsed; after a
                #         failed parse only exact-label objects count.
                # *****
                graph_objects = sem_context.get("objects") or []
                parse = sem_context.get("target_parse_status")
                if parse == "pending":
                    graph_objects = []
                elif parse == "fallback":
                    want = self.objectnav_target.casefold()
                    graph_objects = [o for o in graph_objects
                                     if str(o.get("label") or "").split("#", 1)[0].strip().casefold() == want]
                graph_rows = []
                for obj in graph_objects:
                    box = obj.get("bbox") if isinstance(obj, dict) else None
                    if not isinstance(box, dict):
                        continue
                    try:
                        c = [(float(box[f"{a}_min"]) + float(box[f"{a}_max"])) / 2.0 for a in "xyz"]
                    except (KeyError, TypeError, ValueError):
                        continue
                    dz = (c[2] - cam_z) if cam_z is not None else 0.0
                    graph_rows.append({"_node": obj, "distance_m": round(math.dist((rx, ry, 0.0),
                                                                                   (c[0], c[1], dz)), 3)})
                _, current_matches = self.semantic.score_visible_objects(graph_rows, sem_context)
                # *****
                # Date: 2026-11-25
                # Editor: WangZX
                # Remark: Switch on: the label similarity also counts the template aliases.
                # *****
                if self.anchor_gain is not None:
                    for row in current_matches:
                        row["label_similarity"] = round(self.anchor_gain.label_similarity(
                            row.get("label", ""), sem_context, row.get("label_similarity", 0.0)), 4)
                target = self.sem_context.get("target_fields") or {}
                required_fields = ["label"] + [
                    key for key in ("color", "material", "description") if target.get(key)]
                threshold = float(((self.task.get("objectnav") or {}).get("found_threshold", 0.80)))
                label_threshold = float(((self.task.get("objectnav") or {}).get(
                    "found_label_threshold", 0.75)))
                passing = [row for row in current_matches
                           if row.get("lost_similarity", 0.0) >= threshold
                           and row.get("label_similarity", 0.0) >= label_threshold
                           and all((row.get("evidence") or {}).get(key) for key in required_fields)]
                passing.sort(key=lambda row: (row.get("distance_m") or 0.0, -row.get("lost_similarity", 0.0)))
                # *****
                # Date: 2026-12-10
                # Editor: WangZX
                # Remark: Lifecycle P1. reject_memory: a match in the reject set (by position) is skipped, so a
                #         merge that renames a rejected object neither revives it nor costs a second VLM call;
                #         veto and genuine VLM "no" verdicts are added to it. confirm evidence: the What belief
                #         decides (evidence_confirm); confirm oneshot: the rule below, unchanged otherwise.
                # *****
                if self.rejects is not None:
                    passing = [row for row in passing if not self.rejects.contains(row)]
                objectnav_cfg = self.task.get("objectnav") or {}
                if self.what is not None:
                    ok_rows = self.evidence_confirm(current_matches, passing, required_fields, objectnav_cfg)
                    found = ok_rows[0] if ok_rows else None
                else:
                    passing = [row for row in passing if not self.disjoint_veto(row)]   # 2026-12-02 WangZX
                    found = passing[0] if passing else None
                    # *****
                    # Date: 2026-11-25
                    # Editor: WangZX
                    # Remark: Switch on and the template lists confusable classes: the nearest match must also pass a
                    #         VLM multiple choice on its crop (pending -> not found yet, rejected -> next match,
                    #         no crop / VLM error -> the old rule). One VLM call per object, cached.
                    # *****
                    ok_rows = list(passing)
                    waiting = False
                    if self.anchor_gain is not None:
                        ok_rows = []
                        for row in passing:
                            state = self.confirm_target(row)
                            if state in ("accepted", "unavailable"):
                                ok_rows.append(dict(row, confirm=state))
                            elif state == "pending":
                                waiting = True
                                break
                        found = ok_rows[0] if ok_rows else None
                    # 2026-12-03 WangZX: same-group candidates (see in_target_group), after the ordinary matches,
                    # nearest first, one VLM judgement at a time; only an explicit yes is accepted
                    objectnav_cfg = self.task.get("objectnav") or {}
                    if not waiting and bool(objectnav_cfg.get("group_candidates", True)):
                        group_threshold = float(objectnav_cfg.get("group_label_threshold", 0.6))
                        taken = {r.get("object_id") for r in passing}
                        attrs = [k for k in required_fields if k != "label"]
                        group = sorted((row for row in current_matches
                                        if row.get("object_id") not in taken
                                        and row.get("label_similarity", 0.0) >= group_threshold
                                        and all((row.get("evidence") or {}).get(k) for k in attrs)
                                        and not self.disjoint_veto(row) and self.in_target_group(row)),
                                       key=lambda row: row.get("distance_m") or 0.0)
                        for row in group:
                            state = self.judge_group(row)
                            if state == "accepted":
                                ok_rows.append(dict(row, confirm="group-yes"))
                            elif state == "pending":
                                break
                        found = ok_rows[0] if ok_rows else None
                # *****
                # Date: 2026-11-25
                # Editor: WangZX
                # Remark: Every accepted match, nearest first, so the controller can move on to the next one
                #         when it gives up on an object it cannot reach.
                # *****
                out["found_candidates"] = [
                    {k: r.get(k) for k in ("object_id", "label", "bbox", "distance_m", "lost_similarity")}
                    for r in ok_rows[:5]]
                # *****
                # Date: 2026-12-02
                # Editor: WangZX
                # Remark: Sara's freshness rule: "found" needs a detection younger than observation_max_age_s;
                #         matching_objects (every accepted match, with observation_stamp) feeds the controller's
                #         approach and its arrival confirmation.
                # *****
                # 2026-12-10 WangZX: lifecycle P1 -- belief of every accepted match (None without the What belief)
                if self.what is not None:
                    for row in ok_rows:
                        if row.get("belief") is None:
                            row["belief"] = round(self.what.probability(self.what.lookup(row)), 3)
                out["matching_objects"] = ok_rows
                # *****
                # Date: 2026-12-03
                # Editor: WangZX
                # Remark: With arrival_reobserve off (default, the controller's pre-merge arrival rule) "found" is
                #         the nearest accepted match, as before the merge. The freshness rule (a detection younger
                #         than observation_max_age_s) almost never held with a ~20 s remote VLM per cycle, so
                #         target_found stayed false: the BEV lost its purple target box and the write-back its
                #         evidence while the controller was already approaching the match.
                # *****
                if self.arrival_reobserve:
                    now = self.get_clock().now().nanoseconds * 1e-9
                    fresh = [r for r in ok_rows
                             if recent_observation(r.get("observation_stamp"), now, self.observation_max_age)]
                    found = fresh[0] if fresh else None
                else:
                    found = ok_rows[0] if ok_rows else None
                out["target_found"] = found is not None
                if found is not None:
                    self.get_logger().info(
                        f"ObjectNav target in the scene graph: {found['label']} {found['object_id']} "
                        f"at {found['distance_m']} m (sim {found['lost_similarity']}, "
                        f"{len(passing)} match(es))", throttle_duration_sec=10.0)
                out["found_object"] = found
                if found is not None:
                    self.last_found = found            # 2026-11-27 WangZX: evidence for the write-back
                    # 2026-12-10 WangZX: lifecycle P0/P1 -- the found decision and its evidence into the record
                    self.record.set("found", {
                        "object_id": found.get("object_id"), "label": found.get("label"),
                        "distance_m": found.get("distance_m"), "lost_similarity": found.get("lost_similarity"),
                        "label_similarity": found.get("label_similarity"), "belief": found.get("belief"),
                        "confirm": found.get("confirm"),
                        "what": [{"label": i["label"], "p": round(self.what.probability(i), 3),
                                  "state": i["state"], "kind": i["kind"], "vlm": i["vlm"],
                                  "size": i.get("size")}
                                 for i in sorted(self.what.items, key=lambda x: -x["l"])[:8]]
                        if self.what is not None else None})
                    self.record.set("rejects", self.rejects.summary() if self.rejects is not None else None)
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: Anchor initialisation summary for the BEV / replay (switch on only).
            # *****
            if self.anchor_enabled:
                a = self.anchor or {}
                out["anchor"] = {
                    "state": ("ready" if self.anchor_gain is not None
                              else "failed" if self.anchor_stage["stage"] == "failed" else "initialising"),
                    "stage": self.anchor_stage["stage"],               # 2026-11-25 WangZX: lookup/scan/llm/...
                    "stage_s": round(time.time() - self.anchor_stage["since"], 1),
                    "mode": a.get("mode"), "how": a.get("how"), "score": a.get("score"),
                    "llm_calls": a.get("llm_calls"), "reason": a.get("reason"),
                    "b0_source": a.get("b0_source"), "sun_prior": a.get("sun_prior"),   # 2026-12-02 WangZX
                    # 2026-11-26 WangZX: init wall time and the mode L steps (dashboard COMPUTATION panel)
                    "init_s": a.get("latency_s"), "timing": a.get("timing"),
                    "deferred_l": a.get("deferred_l"),            # 2026-12-14 WangZX: pending / applied / failed
                    # 2026-11-27 WangZX: how S is scored (template anchor_mode), template origin and experience
                    "anchor_mode": (self.anchor_gain and ("region" if self.anchor_gain.region_mode else "surface"))
                    or (a.get("template") or {}).get("anchor_mode"),
                    "template_origin": ((a.get("template") or {}).get("provenance") or {}).get("origin"),
                    "experience": (((a.get("template") or {}).get("provenance") or {}).get("experience")
                                   or {}).get("episodes", 0),
                    "needs_refresh": bool(((a.get("template") or {}).get("provenance") or {}).get("needs_refresh")),
                    "hypotheses": [{"hid": h["hid"], "region_type": h["region_type"], "b0": h["b0"],
                                    "anchors": [[x["carrier"], x["rel"], x["p"]] for x in h["anchors"]],
                                    "other": h["other"]} for h in a.get("hypotheses") or []],
                    "checked": sorted(self.anchor_gain.checked) if self.anchor_gain else [],
                    "checked_rooms": sorted(self.anchor_gain.checked_rooms) if self.anchor_gain else [],
                    "rooms": dict(self.anchor_gain.rooms) if self.anchor_gain else {},
                    "confirm": self.confirm,
                    # *****
                    # Date: 2026-12-10
                    # Editor: WangZX
                    # Remark: Lifecycle P1 posteriors for the BEV / replay / episode record: Where belief (Z_t,
                    #         room-type posterior, top anchors with coverage), What belief (top candidates) and
                    #         the reject set. None when the phase is off.
                    # *****
                    # 2026-12-10 WangZX: each part is optional -- the reject set exists from the start while the
                    # Where belief only after the anchor initialisation; calling summary() unguarded raised
                    # AttributeError and killed the whole ranking (run 20261210_130547, twice at startup)
                    "belief": ({"where": self.where.summary() if self.where is not None else None,
                                "what": self.what.summary() if self.what is not None else None,
                                "rejects": self.rejects.summary() if self.rejects is not None else None}
                               if (self.where is not None or self.what is not None or self.rejects is not None)
                               else None)}
                if self.rect_on:              # 2026-12-14 WangZX: lifecycle P3 state for the anchor panel
                    out["anchor"]["rectify"] = {"status": self.rect_status, "recent": self.rect_log[-5:],
                                                "llm_calls": self.rect_llm_calls}
                if self.where is not None:
                    self.record.set("belief", self.where.summary())
                self.record.set("rooms", {str(k): v for k, v in (self.room_labels or {}).items()})
                self.record.flush()
            best = out["candidates"][0] if out["candidates"] else None
            if best and self.params.get("w_sem", 0.0):
                best_label = "V" if best.get("source") in {"pose_graph_view", "sampled_view"} else "F"
                best_text = (f"{best_label}{best['id']} G={best['geo_gain_bits']:.2f}b "
                             f"S={best['sem_gain']:.2f} U={best['utility']:.3f}")
            elif best:
                best_label = "V" if best.get("source") in {"pose_graph_view", "sampled_view"} else "F"
                best_text = f"{best_label}{best['id']} G={best['geo_gain_bits']:.2f}b U={best['utility']:.3f}"
            else:
                best_text = "-"
            self.get_logger().info(
                f"candidates={len(out['candidates'])} best={best_text} "
                f"{out['compute_ms']:.0f} ms", throttle_duration_sec=5.0)
            out["target_confirm_pending"] = self.target_confirm_pending()   # 2026-12-16 WangZX: after the found rule
            self.pub_json.publish(String(data=json.dumps(out)))
            self.pub_markers.publish(self.markers(out, msg.header.stamp))

        def markers(self, out, stamp):
            arr = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            arr.markers.append(clear)
            gold = ColorRGBA(r=1.0, g=0.8, b=0.1, a=1.0)
            white = ColorRGBA(r=0.95, g=0.95, b=0.95, a=0.95)
            for k, c in enumerate(out["candidates"]):
                best = c["rank"] == 0
                t = Marker()
                t.header.frame_id, t.header.stamp = self.world, stamp
                # 2026-12-15 WangZX: Marker.id must be an int; rectify/verify candidates carry "R0"/"V0" ids
                mid = c["id"] if isinstance(c.get("id"), int) else 10000 + k
                t.ns, t.id, t.type, t.action = "candidate_gain", mid, Marker.TEXT_VIEW_FACING, Marker.ADD
                t.pose.position.x, t.pose.position.y, t.pose.position.z = c["viewpoint"][0], c["viewpoint"][1], 0.7
                t.pose.orientation.w = 1.0
                t.scale.z = 0.22 if best else 0.16
                t.color = gold if best else white
                sem_text = f" S={c.get('sem_gain', 0.0):.2f}" if self.params.get("w_sem", 0.0) else ""
                label = "V" if c.get("source") in {"pose_graph_view", "sampled_view"} else "F"
                room_text = f" (room {c.get('room_gain', 0.0):.2f})"
                t.text = f"{label}{c['id']} G={c['geo_gain_bits']:.1f}b{sem_text}{room_text} U={c['utility']:.2f}"
                arr.markers.append(t)
                if best:
                    ring = Marker()
                    ring.header.frame_id, ring.header.stamp = self.world, stamp
                    ring.ns, ring.id, ring.type, ring.action = "best_candidate", 0, Marker.CYLINDER, Marker.ADD
                    ring.pose.position.x, ring.pose.position.y, ring.pose.position.z = \
                        c["viewpoint"][0], c["viewpoint"][1], 0.05
                    ring.pose.orientation.w = 1.0
                    ring.scale.x = ring.scale.y = 0.45
                    ring.scale.z = 0.05
                    ring.color = ColorRGBA(r=1.0, g=0.8, b=0.1, a=0.6)
                    arr.markers.append(ring)
                    arrow = Marker()
                    arrow.header.frame_id, arrow.header.stamp = self.world, stamp
                    arrow.ns, arrow.id, arrow.type, arrow.action = "best_candidate", 1, Marker.ARROW, Marker.ADD
                    arrow.points = [Point(x=float(c["viewpoint"][0]), y=float(c["viewpoint"][1]), z=1.2),
                                    Point(x=float(c["viewpoint"][0]), y=float(c["viewpoint"][1]), z=0.25)]
                    arrow.scale.x, arrow.scale.y, arrow.scale.z = 0.06, 0.14, 0.18
                    arrow.color = gold
                    arr.markers.append(arrow)
            return arr

    return InfoGainNode


# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: Run output directory (room.json, anchor/ logs): the same lookup room_manager uses.
# *****
def _run_id():
    """Run id for the template write-back: GRAPH_API_RUN_ID / RUN_ID, else run_metadata.json (2026-11-27)."""
    rid = os.environ.get("GRAPH_API_RUN_ID") or os.environ.get("RUN_ID")
    if rid:
        return rid
    try:
        with open(os.path.join(_output_dir(), "run_metadata.json")) as fh:
            return json.load(fh).get("run_id")
    except (OSError, ValueError):
        return None


def _output_dir():
    return (os.environ.get("GRAPH_API_OUTPUT_DIR") or os.environ.get("LOST3DSG_OUTPUT_DIR")
            or ("/ws/output" if os.path.isdir("/ws/output") else os.path.join(os.getcwd(), "output")))


def _selfcheck():
    import numpy as np
    g = np.full((160, 160), -1, np.int16)
    g[40:120, 40:120] = 0
    payload = {"stamp": 1.0, "robot": [4.0, 4.0], "frontiers": [
        {"id": 0, "viewpoint": [5.9, 4.0], "reachable": True, "path_dist_m": 1.9},
        {"id": 1, "viewpoint": [4.0, 5.9], "reachable": False, "path_dist_m": -1.0}]}
    out = evaluate_candidates(g, GridInfo(0.05, 0.0, 0.0), payload, DEFAULT_GAIN_PARAMS)
    print(json.dumps(out)[:400])
    return 0 if out["candidates"] else 1


def main(args=None):
    if "--selfcheck" in (args or sys.argv):
        return _selfcheck()
    import rclpy
    rclpy.init(args=args)
    # *****
    # Date: 2026-11-22
    # Editor: WangZX
    # Remark: A required launch component that exits shuts the whole run down, so a start-up failure of this
    #         node is logged and replaced by an idle node instead of exiting.
    # *****
    try:
        node = _node_class()()
    except Exception:
        traceback.print_exc()
        from rclpy.node import Node
        node = Node("info_gain_node")
        node.get_logger().error("information gain disabled for this run: start-up failed (traceback above)")
    # *****
    # Date: 2026-11-22
    # Editor: WangZX
    # Remark: On SIGINT/SIGTERM rclpy shuts its context down itself (ExternalShutdownException), so shut down
    #         only if still running; otherwise the second shutdown printed a misleading traceback at run end.
    # *****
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
