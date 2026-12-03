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
            self.room_labels = {}
            self.room_polygons = {}
            self.confirm = {}
            self.veto_aligner = None          # 2026-12-02 WangZX: FOUND disjointness veto (disjoint_veto)
            self.vetoed = {}
            self.group_judge = {}             # 2026-12-03 WangZX: object_id -> VLM yes/no verdict (same-group)
            self.group_member = {}
            self.removal_range = float(perception.get("fov_max_depth_m", 1.8))
            self.scan_done = threading.Event()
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
                cache = AnchorCache(self.anchor_cfg.get("cache_path") or None,
                                    self.anchor_cfg.get("online_cache_path") or None)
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
                    sun_min_samples=int(self.params.get("room_min_target_samples", 30)))
                objectnav = self.task.get("objectnav") or {}
                gain = AnchorGain(self.semantic, res["hypotheses"],
                                  aliases=(res["template"].get("key") or {}).get("aliases") or [],
                                  found_threshold=float(objectnav.get("found_threshold", 0.80)),
                                  label_threshold=float(objectnav.get("found_label_threshold", 0.75)),
                                  anchor_mode=res["template"].get("anchor_mode") or "surface")
                gain.set_rooms(self.room_labels, self.room_polygons)
                self.anchor, self.anchor_gain = res, gain
                stage("ready")
                self.object_generation += 1
            except Exception:
                self.anchor_stage = {"stage": "failed", "since": time.time()}
                self.get_logger().error("HyLR anchor initialisation failed; LOST semantic gain kept:\n"
                                        + traceback.format_exc())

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
                evidence = success_evidence(found, self.sem_context.get("objects") or [], self.anchor_gain)
                evidence["run"] = _run_id()
                label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
                cache = AnchorCache(self.anchor_cfg.get("cache_path") or None,
                                    self.anchor_cfg.get("online_cache_path") or None)
                cache.record_success(label, evidence,
                                     n0_offline=float(self.anchor_cfg.get("learn_n0_offline", at.LEARN_N0["offline"])),
                                     n0_online=float(self.anchor_cfg.get("learn_n0_online", at.LEARN_N0["online"])),
                                     log=self.get_logger().info)
            except Exception:
                self.get_logger().error("HyLR template write-back failed:\n" + traceback.format_exc())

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
            # 2026-11-25 WangZX: room polygons too -- objects and viewpoints are placed in rooms by geometry
            polys = {r.get("room_id"): r.get("polygon") for r in rooms or []
                     if isinstance(r, dict) and r.get("room_id") in labels and r.get("polygon")}
            if labels != self.room_labels or polys != self.room_polygons:
                self.room_labels, self.room_polygons = labels, polys
                if self.anchor_gain is not None:
                    self.anchor_gain.set_rooms(labels, polys)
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
            if self.heading_mode == "fov":
                yaw = self.robot_yaw()
                if yaw is None:
                    return
                headings = [yaw]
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
                return state["state"]
            self.group_judge[oid] = {"state": "pending"}
            threading.Thread(target=self._judge_group_worker, args=(oid, row.get("label")), daemon=True,
                             name="objectnav-group-judge").start()
            return "pending"

        def _judge_group_worker(self, oid, seen_label):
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
                self.group_judge[oid] = {"state": "rejected", "reason": f"no crop: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: no crop for the group judge, not accepted ({exc})")
                return
            prompt = (f"Look at the object in the centre of this image. It was detected as "
                      f"\"{str(seen_label).split('#', 1)[0]}\". Could this object reasonably be called a "
                      f"\"{target}\"" + (f" (also known as: {', '.join(aliases)})" if aliases else "") + "?\n"
                      'Return JSON {"answer": "yes" or "no", "reason": "<at most 15 words>"}.')
            try:
                from cv_utils import vlm_call
                raw = vlm_call(prompt, encoded_image=img, timeout=30.0, response_format={"type": "json_object"},
                               image_mime_type="image/jpeg", request_kind="objectnav_group_judge")
                reply = json.loads(raw)
                answer = str(reply.get("answer") or "").strip().lower()
            except Exception as exc:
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

        def confirm_target(self, row):
            """VLM multiple choice between the target and its confusable classes on the object's crop.
            Returns 'accepted', 'rejected', 'pending' or 'unavailable' (no crop / VLM error -> old rule)."""
            if not self.anchor_cfg.get("vlm_confirm", True) or self.anchor is None:
                return "unavailable"
            confus = ((self.anchor.get("template") or {}).get("confirmation") or {}).get("confusables") or []
            if not confus:
                return "unavailable"
            oid = row.get("object_id")
            state = self.confirm.get(oid)
            if state is not None:
                return state["state"]
            self.confirm[oid] = {"state": "pending"}
            threading.Thread(target=self._confirm_worker, args=(oid, confus), daemon=True,
                             name="objectnav-confirm").start()
            return "pending"

        def _confirm_worker(self, oid, confus):
            import base64
            import urllib.request
            label = (self.sem_context.get("target_fields") or {}).get("label") or self.objectnav_target
            attrs = ((self.anchor.get("template") or {}).get("confirmation") or {}).get("attributes") or []
            letters = "ABCDEFG"
            options = [(label, "; ".join(attrs))] + [(c["class"], c.get("cue", "")) for c in confus[:5]]
            text = "\n".join(f"{letters[i]}) {n}" + (f" -- {cue}" if cue else "")
                             for i, (n, cue) in enumerate(options))
            none_letter = letters[len(options)]
            prompt = ("Look at the object in the centre of this image. Which option is it?\n" + text
                      + f"\n{none_letter}) none of these\n"
                      'Return JSON {"choice": "<letter>", "reason": "<at most 15 words>"}.')
            port = os.environ.get("BRIDGE_PORT") or "8081"
            t0 = time.perf_counter()                        # 2026-12-03 WangZX: latency in the CONFIRM line
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/crop/{oid}", timeout=3.0) as r:
                    img = base64.b64encode(r.read()).decode()
            except Exception as exc:
                self.confirm[oid] = {"state": "unavailable", "reason": f"no crop: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: no crop, old rule applies ({exc})")
                return
            try:
                from cv_utils import vlm_call
                raw = vlm_call(prompt, encoded_image=img, timeout=30.0, response_format={"type": "json_object"},
                               image_mime_type="image/jpeg", request_kind="objectnav_confirm")
                choice = str(json.loads(raw).get("choice") or "").strip().upper()[:1]
            except Exception as exc:
                self.confirm[oid] = {"state": "unavailable", "reason": f"VLM: {exc}"}
                self.get_logger().info(f"[HyLR][CONFIRM] {oid}: VLM failed, old rule applies ({exc})")
                return
            state = "accepted" if choice == "A" else "rejected"
            picked = options[letters.index(choice)][0] if choice in letters[:len(options)] else "none"
            self.confirm[oid] = {"state": state, "choice": picked}
            self.get_logger().info(f"[HyLR][CONFIRM] {oid}: VLM picked {picked!r} -> {state} "
                                   f"({time.perf_counter() - t0:.1f} s)")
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

        def process(self, fr, msg):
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
            if self.anchor_gain is not None:
                self.update_checked(fr.get("robot"), cam_z, grid, gi)
                scorer = self.anchor_gain
            out = evaluate_candidates(grid, gi, scored_fr, self.params, scorer, sem_context)
            if self.viewpoint_request is not None:
                out["viewpoint_request"] = self.viewpoint_request
            target_fields = self.sem_context.get("target_fields") or {}
            room_prior = context.get("room_prior")
            out.update({"stamp": time.time(), "frame_id": self.world,
                        "task": self.task_mode,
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
                    "confirm": self.confirm}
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
            self.pub_json.publish(String(data=json.dumps(out)))
            self.pub_markers.publish(self.markers(out, msg.header.stamp))

        def markers(self, out, stamp):
            arr = MarkerArray()
            clear = Marker()
            clear.action = Marker.DELETEALL
            arr.markers.append(clear)
            gold = ColorRGBA(r=1.0, g=0.8, b=0.1, a=1.0)
            white = ColorRGBA(r=0.95, g=0.95, b=0.95, a=0.95)
            for c in out["candidates"]:
                best = c["rank"] == 0
                t = Marker()
                t.header.frame_id, t.header.stamp = self.world, stamp
                t.ns, t.id, t.type, t.action = "candidate_gain", c["id"], Marker.TEXT_VIEW_FACING, Marker.ADD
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
