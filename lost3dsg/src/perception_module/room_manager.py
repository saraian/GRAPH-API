#!/usr/bin/env python3
"""2D GVD room manager with conservative RTAB-Map 3D evidence fusion.

This version keeps the pipeline intentionally small and standard:

1. classify the occupancy grid into free / occupied;
2. compute a 2D GVD on the free space using obstacle labels;
3. prune short skeleton spurs;
4. detect doorway candidates as low-clearance skeleton branches;
5. cut the free space locally at those candidates;
6. watershed the cut free space into room regions;
7. extract polygons and track them over time.

The occupancy grid remains the source of navigability. Point clouds and
depth-derived wall segments classify which occupied structures are credible
room boundaries; they never create free space or close an observed doorway.
"""

import json
import math
import os
import re
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
import base64
import io
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import Marker, MarkerArray
from config import world_frame

file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(file_path)
PROJECT_ROOT = (current_dir.split('/install/')[0] if '/install/' in current_dir
                else os.path.abspath(os.path.join(current_dir, "../..")))


@dataclass
class Region:
    region_id: str
    polygon: List[List[float]]
    area_m2: float
    centroid: Tuple[float, float]
    room_id: Optional[str] = None
    misses: int = 0
    last_seen: float = field(default_factory=time.time)


class RoomManager:
    """Room manager compatible with object_manager_6.py (2D-GVD segmentation)."""

    _ROOM_PALETTE = [
        (0.90, 0.10, 0.10), (0.10, 0.60, 0.90), (0.95, 0.65, 0.05),
        (0.10, 0.80, 0.30), (0.75, 0.10, 0.85), (0.95, 0.90, 0.10),
        (0.10, 0.85, 0.85), (0.85, 0.30, 0.55), (0.45, 0.85, 0.10),
        (0.30, 0.30, 0.95), (0.95, 0.45, 0.15), (0.65, 0.65, 0.65),
    ]

    def __init__(self, w2v_model=None, node=None, map_topic='/rtabmap/map',
                 cloud_map_topic='/rtabmap/cloud_map', live_obstacle_topic=None,
                 live_empty_topic=None, live_ground_topic=None,
                 enable_live_local_grids=False,
                 cloud_ground_topic='/rtabmap/cloud_ground',
                 cloud_obstacles_topic='/rtabmap/cloud_obstacles'):
        self.w2v = w2v_model
        self.node = None
        self.tf_buffer = None
        self.tf_listener = None
        self.map_topic = map_topic
        self.cloud_map_topic = cloud_map_topic
        self.cloud_ground_topic = cloud_ground_topic
        self.cloud_obstacles_topic = cloud_obstacles_topic

        self.scene_graph: Dict[str, dict] = {}
        self.rooms = self.scene_graph
        self.regions: Dict[str, Region] = {}
        self.room_counter = 0
        self.region_counter = 0
        self.current_room_id = None
        self.previous_room_id = None
        self.current_room_changed = False
        # GA-137 FOLLOW-ON (rule 15: the room fix ARMS this). Walls are keyed BY ROOM.
        # `current_room_walls` was a single list initialised once and never cleared, so
        # every wall segment ever received accumulated into it and `finalize_current_room`
        # wrote the whole accumulation into EVERY room's record. That was invisible while
        # the segmentation produced exactly one room -- the union of all walls and the walls
        # of the only room are the same list. Switching gvd_method to `ridge` makes multiple
        # rooms real, and would have given every one of them every wall in the building.
        self._walls_by_room = {}
        # Physical walls are global. Room IDs are outputs of segmentation and may change;
        # keying observations by them made persistence depend circularly on its consumer.
        self._detected_wall_map = []
        self.current_room_wall_segments = []
        self.last_grid = None
        self.last_robot_xy = None
        self._last_save_time = 0.0
        self._last_grid_signature = None
        self._last_grid_data = None
        self._last_marker_ids = set()
        self._lock = threading.RLock()
        self._sensor_lock = threading.Lock()
        self._pending_sensor_state = {}
        self._grid_sub = None
        self._marker_pub = None
        self._persistent_wall_marker_pub = None
        self._room_pub = None
        self._room_areas_pub = None
        self._cloud_sub = None
        self._latest_cloud_points = None
        self._latest_cloud_frame = None
        self._latest_cloud_stamp = None
        self._door_track_boxes = ()
        self._latest_cloud_received_at = None
        self._latest_cloud_ground_points = None
        self._latest_cloud_ground_received_at = None
        self._latest_cloud_ground_mask = None
        self._latest_cloud_obstacle_points = None
        self._latest_cloud_obstacle_received_at = None
        self._latest_cloud_observed_mask = None
        self._latest_cloud_nonwall_mask = None
        self._last_cloud_warn_time = 0.0
        self.last_segmentation_stats = {}
        self._pending_partition = None
        self._pending_partition_count = 0
        # Stable physical separators are re-derived from verified walls and
        # confirmed doorways on each map update.  They prevent an
        # intermittent GVD pass from merging two rooms through a known boundary.
        self._room_separators = {}
        # Doorway hypotheses are deliberately kept separate from the GVD state.  The
        # GVD/wall detector proposes; a background VLM call is the only thing allowed
        # to promote a proposal to a room cut.
        self._doorway_vlm_executor = None
        self._doorway_vlm_pending = {}
        self._doorway_vlm_state = {}
        # Optional provider installed by object_manager_6. It must return frames
        # keyed by the requested room id; never use a global/latest camera frame
        # for room semantics.
        self._room_frame_provider = None
        self._room_vlm_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix='room-vlm')
        self._room_vlm_pending = {}
        # Immutable doorway geometry. Once a doorway is validated, this registry
        # is the source of its cut; later GVD/occupancy updates must not move it.
        self._confirmed_door_cuts = {}
        self._window_vlm_pending = False
        self._window_vlm_last_call = 0.0
        self._window_vlm_state = []
        self._doorway_room_edges = {}
        self._structural_element_ids = {}
        self._next_structural_element_id = {'door': 0, 'window': 0}
        self._latest_rgb = None
        self._latest_rgb_stamp_ns = None
        self._latest_rgb_received_at = 0.0
        self._camera_info = None
        self._doorway_marker_pub = None

        from config import CFG  # local, as elsewhere in this file
        self._params = {
            # GA-137. Read from CFG so the switch is REACHABLE. `_params` is otherwise a
            # hardcoded dict and CFG["rooms"] is read nowhere in this file -- so adding the
            # key to config.py alone would have created a setting that exists and cannot be
            # reached, which is the defect class this review keeps finding. Checked before
            # shipping it, not after.
            'gvd_method': str(CFG.get('rooms', {}).get('gvd_method', 'ridge')),
            # 2D map classification
            'free_threshold': 20,
            'occupied_threshold': 50,
            'unknown_is_obstacle': True,
            'map_median_blur_ksize': 3,
            'min_room_area_m2': 1.5,
            'room_max_area_m2': 100.0,
            # Clutter filtering for topology extraction only
            'gvd_min_obstacle_length_m': 0.4,
            'gvd_wall_max_thickness_m': 0.18,
            'gvd_wall_min_aspect_ratio': 4.0,
            'gvd_wall_min_area_m2': 0.08,
            'gvd_wall_min_fill_ratio': 0.35,
            'gvd_wall_network_max_fill_ratio': 0.35,
            # Optional 3D support for structural obstacle filtering
            'enable_3d_structural_filter': bool(cloud_map_topic),
            'gvd_3d_min_points_per_cell': 4,
            'gvd_3d_min_vertical_span_m': 0.75,
            'gvd_3d_min_height_m': 0.25,
            'gvd_3d_mid_height_m': 0.80,
            'gvd_3d_high_height_m': 1.40,
            'gvd_3d_max_height_m': 2.20,
            'gvd_3d_required_height_bands': 2,
            'gvd_3d_min_points_per_band': 1,
            'gvd_3d_max_age_s': 15.0,
            'gvd_3d_floor_radius_m': 2.0,
            'gvd_3d_floor_min_points': 20,
            'gvd_3d_min_support_ratio': 0.05,
            'gvd_3d_support_dilation_px': 1,
            # Temporally fused wall_detector evidence for conservative doorway support.
            'enable_detected_wall_support': True,
            # A separate, provisional topology barrier. It uses the measured XY plane
            # of a wall even when its lower edge was outside the camera view; it never
            # promotes the observation to a validated wall.
            'detected_wall_provisional_topology': True,
            'detected_wall_provisional_thickness_m': 0.08,
            # Confirmed depth walls are stronger evidence than a compact 2D
            # occupancy blob (which may be furniture).  After an additional
            # confidence gate they can repair small free-space holes in the 2D
            # map, making the wall network usable as a room boundary.
            'detected_wall_reinforce_obstacles': True,
            # Walls must close the topology so a doorway cut can reach both wall
            # sides. Candidate generation below runs once on the unclosed topology,
            # so the VLM can inspect openings before this reinforcement is applied.
            'detected_wall_close_free_space': True,
            # A 5 cm wall raster can otherwise be crossed diagonally by the
            # 8-connected topology. This margin affects topology only.
            # Two independent observations already satisfy the persistence gate
            # below.  Do not silently impose a second three-frame gate here.
            'detected_wall_topology_confidence': 0.33,
            # Promotion from a provisional segment to a verified structural wall
            # requires independent camera positions, not repeated fits from one pose.
            'detected_wall_verify_min_viewpoints': 2,
            # One geometrically valid depth observation is enough to use a wall
            # as a temporary topological boundary. Persistence is still handled
            # by the wall map, not by requiring multiple observations here.
            'detected_wall_min_observations': 1,
            # Provisional wall candidates expire if they are not corroborated.
            # Verified walls do not expire merely because the robot leaves view.
            'detected_wall_max_age_s': 300.0,
            # Use the detector's own 0.5 m length floor. Requiring a longer
            # segment here discarded already validated, repeatedly observed wall
            # pieces (especially beside doors and partial occlusions).
            'detected_wall_min_length_m': 0.50,
            'detected_wall_min_vertical_extent_m': 0.90,
            'detected_wall_max_rms_m': 0.05,
            'detected_wall_min_confidence': 0.45,
            'detected_wall_map_max_segments': 256,
            # Viewpoint changes perturb a TLS line by several degrees/cell widths.
            # Fuse that jitter instead of restarting the observation counter.
            'detected_wall_merge_angle_deg': 15.0,
            'detected_wall_merge_distance_m': 0.22,
            'detected_wall_merge_gap_m': 0.50,
            'detected_wall_interpolation_gap_m': 0.20,
            # Keep the structural raster one cell wide. A thick band can seal a
            # narrow doorway and also makes two nearby wall surfaces look like a
            # single duplicate wall in RViz.
            'detected_wall_thickness_m': 0.06,
            # Close small acquisition gaps and imperfect corner junctions in the
            # confirmed wall network.  This is deliberately shorter than a door:
            # the network becomes topologically continuous without sealing a real
            # passage between two collinear wall pieces.
            'detected_wall_junction_gap_m': 0.30,
            'detected_wall_junction_angle_deg': 20.0,
            'detected_wall_door_endpoint_radius_m': 0.20,
            'detected_wall_door_endpoint_max_extension_m': 0.75,
            'detected_wall_door_min_support': 0.16,
            # Robust collinear wall gaps may create a topology cut without waiting
            # for a VLM result. The cut still must pass free-space and component
            # validation inside _detected_wall_doorway_cuts().
            'detected_wall_direct_door_cuts': True,
            'detected_wall_door_min_m': 0.55,
            # A measured wall pair can delimit a wide/open doorway; the generic
            # GVD door threshold remains conservative for clutter-induced gaps.
            'detected_wall_door_max_m': 2.00,
            'detected_wall_bottleneck_ratio': 0.90,
            # Beds and sofas commonly occupy 3--6 m².  Leaving those compact,
            # non-wall blobs in the topology makes the medial axis invent a room
            # around them when the cloud is sparse or temporarily stale.
            # Large furniture must be removed from the topology when obstacle
            # cloud evidence confirms it, even if the 2D blob is bigger than a
            # bed. Confirmed depth walls are protected separately.
            'gvd_topo_fill_max_area_m2': 20.0,
            'gvd_3d_nonwall_component_ratio': 0.01,
            'gvd_room_hole_fill_max_area_m2': 2.0,
            'room_nested_merge_max_area_m2': 8.0,
            'room_nested_merge_area_ratio': 0.30,
            'room_nested_merge_wall_support_max_ratio': 0.20,
            # GVD construction / pruning
            'gvd_site_min_separation_m': 0.30,
            'gvd_equidistance_tolerance_px': 1.5,
            'gvd_prune_min_branch_m': 0.35,
            'gvd_door_max_m': 1.20,
            'gvd_bottleneck_ratio': 0.80,
            # A narrow corridor produces several nearby clearance minima. Keep
            # one doorway hypothesis per local bottleneck instead of promoting
            # every raster fluctuation to a separate door.
            'gvd_door_nms_m': 1.60,
            'gvd_critical_endpoint_margin_m': 0.20,
            'gvd_cut_margin_px': 2,
            # Repair only short raster gaps between already classified wall
            # segments. This is topology evidence, not a new wall detection.
            'gvd_wall_gap_max_m': 0.25,
            'gvd_wall_gap_support_m': 0.30,
            # A tiny cut-off component may be raster noise if two real rooms
            # remain above min_room_area_m2 and the total residue is bounded.
            'room_cut_noise_max_area_m2': 0.10,
            'room_cut_noise_max_ratio': 0.01,
            # A confirmed doorway may expose a temporarily small side while the
            # map is still partial. This rescue applies only to locked door cuts;
            # ordinary GVD cuts keep the normal room-area gate.
            # Visual confirmation is lazy: no candidate, no image projection and no
            # request.  Calls run outside the ROS callback thread.
            'doorway_vlm_enabled': True,
            'doorway_vlm_min_confidence': 0.55,
            'doorway_vlm_min_confirmations': 2,
            'doorway_require_wall_support': True,
            'doorway_vlm_max_candidates_per_call': 8,
            'doorway_vlm_retry_s': 8.0,
            'doorway_vlm_max_image_age_s': 2.0,
            'doorway_vlm_state_max_age_s': 60.0,
            'doorway_vlm_key_resolution_m': 0.25,
            'doorway_vlm_show_rejected': False,
            'doorway_vlm_show_pending': False,
            'doorway_vlm_cluster_distance_m': 1.20,
            'doorway_vlm_camera_topic': '/camera/rgb',
            'doorway_vlm_camera_info_topic': '/camera/camera_info',
            'doorway_vlm_camera_frame': 'habitat_camera_optical',
            'window_vlm_enabled': True,
            'window_vlm_retry_s': 10.0,
            # Segmentation / region bookkeeping
            'min_region_pixels': 20,
            'region_match_distance_m': 3.0,
            'region_match_iou_min': 0.20,
            'max_region_misses': 8,
            # Once an accepted, globally re-segmented map has a fresh room that
            # covers most of an unmatched old room, retaining the old polygon
            # creates nested active rooms and ambiguous object assignments.
            'room_stale_overlap_retire_ratio': float(CFG.get('rooms', {}).get(
                'room_stale_overlap_retire_ratio', 0.50)),
            'poly_approx_epsilon_m': 0.08,
            'room_assignment_tolerance_m': 0.12,
            # A split/merge must be stable across several map updates.  One
            # frame is especially unreliable while RTAB-Map closes a wall or
            # the depth wall detector is still accumulating evidence.
            'room_partition_change_confirmations': 3,
            # Losing a doorway cut merges identities and is much harder to undo
            # than temporarily keeping an old split.  Use asymmetric hysteresis.
            'room_split_change_confirmations': 3,
            'room_merge_change_confirmations': 8,
            # A partial/temporarily occluded map must never retire most of the
            # already segmented floor just because it repeats for a few frames.
            'room_partition_min_area_retention_ratio': 0.75,
            'room_hold_empty_partition': True,
            # A doorway cut already defines connected room components. Watershed
            # reassigns the remaining free pixels by distance and can move a room
            # boundary through an open area, so it is opt-in only.
            'room_use_watershed': False,
            # Compatible contour refinements below this IoU are also held;
            # otherwise room polygons visibly breathe at every map callback.
            'room_partition_stable_iou_min': 0.65,
            # Map callbacks are frequent. Skip a full GVD pass when occupancy is
            # unchanged or only a tiny local raster patch changed.
            'room_resegment_local_change_max_cells': 100,
            'room_resegment_local_change_max_bbox_fraction': 0.002,
            'gvd_min_robot_component_ratio': 0.15,
            # A confirmed wall may intentionally disconnect two rooms.  Keeping only the
            # robot's connected component (or the largest one) therefore made valid rooms
            # disappear after 3D wall reinforcement.  Preserve all meaningful floor
            # components and discard only small scan-noise islands.
            'gvd_keep_disconnected_rooms': True,
            'gvd_disconnected_component_min_area_m2': 1.5,
            # GA-30: the nearest-room radius used to be the literal 0.45 in
            # `max(tolerance, 0.45)`, so the tolerance knob above never reached it.
            'room_nearest_fallback_m': 0.45,
            # Persistence/output
            'save_period_s': 1.0,
            'room_stale_prune_s': 10.0,
            'discard_border_regions': False,
        }
        # GA-30. Every threshold above is reachable from config.yaml's `rooms:` block; a key
        # that is not a threshold (default_room_id) is left to its own reader.
        self._params.update({k: v for k, v in CFG.get('rooms', {}).items() if k in self._params})
        self._params['room_stale_overlap_retire_ratio'] = float(
            self._params['room_stale_overlap_retire_ratio'])
        if not 0.0 < self._params['room_stale_overlap_retire_ratio'] <= 1.0:
            raise ValueError('rooms.room_stale_overlap_retire_ratio must be in (0, 1]')
        # The detector and its consumer must not silently qualify the same wall
        # against different geometry thresholds. ``walls`` is the single authority;
        # the legacy rooms keys remain accepted only when the shared key is absent.
        wall_quality = CFG.get('walls', {}) or {}
        shared = {
            'min_segment_length_m': 'detected_wall_min_length_m',
            'min_vertical_extent_m': 'detected_wall_min_vertical_extent_m',
            'max_inlier_rms_m': 'detected_wall_max_rms_m',
            'min_confidence': 'detected_wall_min_confidence',
        }
        for source, target in shared.items():
            if source in wall_quality:
                self._params[target] = wall_quality[source]
        self._params['detected_wall_viewpoint_separation_m'] = float(
            wall_quality.get('viewpoint_separation_m', 0.15))

        if node is not None:
            self.bind_ros_node(node)

    # ------------------------------------------------------------------
    # ROS setup and basic helpers
    # ------------------------------------------------------------------

    def bind_ros_node(self, node):
        self.node = node
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, node)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        # cloud_ground/cloud_obstacles are often emitted by a live obstacle
        # detector with sensor-data QoS (BEST_EFFORT + VOLATILE).  Requesting
        # TRANSIENT_LOCAL here is incompatible with those publishers.  VOLATILE
        # subscribers remain compatible with RTAB-Map's RELIABLE publishers.
        cloud_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        # Keep structural work off the perception group, but serialize it BEFORE
        # dispatching to executor workers. process_grid holds _lock throughout
        # segmentation; reentrant camera/cloud callbacks then occupied every other
        # worker waiting for that lock, starving even unrelated bbox subscriptions.
        # Waiting in a mutually-exclusive group consumes no worker. The depth-one
        # structural subscriptions retain the latest pending sample during a slow map.
        # The detected-wall subscriber must use this group too (see ObjectManager).
        self._cb_group = MutuallyExclusiveCallbackGroup()
        # Acquire fresh sensors independently; no sensor callback waits on _lock.
        self._sensor_cb_group = MutuallyExclusiveCallbackGroup()
        self._grid_sub = node.create_subscription(
            OccupancyGrid, self.map_topic, self._slow_map_callback, qos, callback_group=self._cb_group)
        from config import CFG
        if self._params.get('doorway_vlm_enabled', True):
            image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            self._rgb_sub = node.create_subscription(
                Image, self._params['doorway_vlm_camera_topic'],
                self._rgb_callback, image_qos, callback_group=self._sensor_cb_group)
            self._camera_info_sub = node.create_subscription(
                CameraInfo, self._params['doorway_vlm_camera_info_topic'],
                self._camera_info_callback, image_qos, callback_group=self._sensor_cb_group)
            self._doorway_vlm_executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix='doorway-vlm')
            self._log('info',
                      f"Doorway VLM enabled: image={self._params['doorway_vlm_camera_topic']}")
        self._marker_pub = node.create_publisher(MarkerArray, '/room_areas_array', qos)
        self._doorway_marker_pub = node.create_publisher(
            MarkerArray, '/room_doorway_vlm_markers', qos)
        self._doorway_vlm_pub = node.create_publisher(
            String, '/room_doorway_vlm_detections', qos)
        # This is deliberately a feature-specific topic.  Publishing doors/windows on
        # perception_2's /bbox_3d topic would make object_manager treat architectural
        # features as ordinary object detections.
        try:
            from lost3dsg.msg import Bbox3dArray
            self._feature_bbox_pub = node.create_publisher(
                Bbox3dArray, '/room_feature_bbox_3d', qos)
        except ImportError:
            self._feature_bbox_pub = None
        self._feature_bbox_marker_pub = node.create_publisher(
            MarkerArray, '/room_feature_bbox_markers', qos)
        self._window_vlm_pub = node.create_publisher(
            String, '/room_window_vlm_detections', qos)
        self._window_marker_pub = node.create_publisher(
            MarkerArray, '/room_window_vlm_markers', qos)
        self._persistent_wall_marker_pub = node.create_publisher(
            MarkerArray, '/room_detected_wall_markers', qos)
        self._room_pub = node.create_publisher(String, '/current_room', 10)
        self._room_areas_pub = node.create_publisher(String, '/room_areas', 10)
        if self.cloud_map_topic:
            self._cloud_sub = node.create_subscription(
                PointCloud2, self.cloud_map_topic, self._cloud_map_callback, cloud_qos, callback_group=self._sensor_cb_group)
            self._log(
                'info',
                f'RoomManager: 3D structural filter enabled from {self.cloud_map_topic}')
        self._cloud_ground_sub = None
        if self.cloud_ground_topic:
            self._cloud_ground_sub = node.create_subscription(
                PointCloud2, self.cloud_ground_topic, self._cloud_ground_callback, cloud_qos, callback_group=self._sensor_cb_group)
        self._cloud_obstacles_sub = None
        if self.cloud_obstacles_topic:
            self._cloud_obstacles_sub = node.create_subscription(
                PointCloud2, self.cloud_obstacles_topic,
                self._cloud_obstacles_callback, cloud_qos, callback_group=self._sensor_cb_group)
        if self.cloud_ground_topic or self.cloud_obstacles_topic:
            self._log(
                'info',
                f'RoomManager: floor/obstacle clouds enabled from '
                f'{self.cloud_ground_topic}, {self.cloud_obstacles_topic}')
        self._log(
            'info',
            f'RoomManager: subscribed to {self.map_topic} (simple 2D GVD segmentation)')

    def _rgb_callback(self, msg):
        """Keep only the newest camera frame; VLM work is never done in this callback."""
        try:
            height, width = int(msg.height), int(msg.width)
            channels = 4 if msg.encoding in ('rgba8', 'bgra8') else 3
            raw = np.frombuffer(msg.data, dtype=np.uint8)
            raw = raw.reshape((height, int(msg.step // max(1, channels)), channels))[:, :width]
            if msg.encoding in ('bgr8', 'bgra8'):
                raw = raw[:, :, :3][:, :, ::-1]
            else:
                raw = raw[:, :, :3]
            stamp = getattr(getattr(msg, "header", None), "stamp", None)
            stamp_ns = stamp.sec * 10**9 + stamp.nanosec if stamp is not None else None
            self._cache_sensor_state(_latest_rgb=np.ascontiguousarray(raw),
                                     _latest_rgb_stamp_ns=stamp_ns,
                                     _latest_rgb_received_at=time.monotonic())
        except Exception as exc:
            self._log('warn', f'Doorway VLM: cannot decode RGB frame: {exc}')

    def _camera_info_callback(self, msg):
        self._cache_sensor_state(_camera_info=msg)

    def _cache_sensor_state(self, **state):
        """A bounded latest-value mailbox, independent of the segmentation lock."""
        with self._sensor_lock:
            self._pending_sensor_state.update(state)

    def _consume_sensor_state(self):
        """Called under _lock: freeze one consistent sensor snapshot for this pass."""
        with self._sensor_lock:
            state = self._pending_sensor_state
            self._pending_sensor_state = {}
        if '_door_track_boxes' in state and state['_door_track_boxes'] != self._door_track_boxes:
            self._last_grid_signature = None
        self.__dict__.update(state)

    def _cache_cloud(self, points, kind, frame, stamp, received_at):
        fields = {"_last_grid_signature": None}
        if kind == 'ground':
            fields.update(_latest_cloud_ground_points=points,
                          _latest_cloud_ground_received_at=received_at)
        elif kind == 'obstacles':
            fields.update(_latest_cloud_obstacle_points=points,
                          _latest_cloud_obstacle_received_at=received_at)
        else:
            fields.update(_latest_cloud_points=points, _latest_cloud_frame=frame,
                          _latest_cloud_stamp=stamp, _latest_cloud_received_at=received_at)
        self._cache_sensor_state(**fields)

    @staticmethod
    def _rotate_point(q, point):
        qv = np.asarray([q.x, q.y, q.z], dtype=np.float64)
        v = np.asarray(point, dtype=np.float64)
        uv = np.cross(qv, v)
        uuv = np.cross(qv, uv)
        return v + 2.0 * (float(q.w) * uv + uuv)

    def _project_world_to_image(self, world_xy):
        if self.tf_buffer is None or self._camera_info is None:
            return None
        try:
            frame = self._camera_info.header.frame_id or self._params['doorway_vlm_camera_frame']
            tf = self.tf_buffer.lookup_transform(
                frame, world_frame(), rclpy.time.Time(), timeout=Duration(seconds=0.05))
            t = tf.transform.translation
            projection_height = float(self._params.get(
                'doorway_vlm_projection_height_m', 1.0))
            p = self._rotate_point(tf.transform.rotation,
                                   (float(world_xy[0]), float(world_xy[1]),
                                    self._robot_height() + projection_height))
            p += np.asarray([t.x, t.y, t.z], dtype=np.float64)
            if p[2] <= 0.05:
                return None
            k = self._camera_info.k
            u = float(k[0] * p[0] / p[2] + k[2])
            v = float(k[4] * p[1] / p[2] + k[5])
            if not (0 <= u < self._camera_info.width and 0 <= v < self._camera_info.height):
                return None
            return [u, v]
        except Exception:
            return None

    def _feature_bbox_3d(self, bbox_2d):
        """Measure a VLM image bbox against the latest map cloud.

        VLM supplies the same pixel convention used by perception_2.  RoomManager does
        not receive a depth image, so use the already transformed RTAB-Map cloud and
        project it through the current camera TF.  Returning None is intentional when
        no measured 3D support is available; a fabricated unit-depth box is worse than
        an explicitly absent box.
        """
        camera_info = getattr(self, '_camera_info', None)
        if camera_info is None or getattr(self, 'tf_buffer', None) is None:
            return None

        try:
            x0, y0, x1, y1 = [float(value) for value in bbox_2d]
            if x1 <= x0 or y1 <= y0:
                return None
            clouds = [points for points in (
                getattr(self, '_latest_cloud_points', None),
                getattr(self, '_latest_cloud_obstacle_points', None),
            ) if points is not None and len(points)]
            if not clouds:
                return None
            points_world = np.concatenate(clouds, axis=0).astype(np.float64, copy=False)
            tf = self.tf_buffer.lookup_transform(
                camera_info.header.frame_id or self._params['doorway_vlm_camera_frame'],
                world_frame(), rclpy.time.Time(), timeout=Duration(seconds=0.05))
            points_camera = self._transform_points(points_world, tf.transform)
            finite = np.isfinite(points_camera).all(axis=1) & (points_camera[:, 2] > 0.05)
            points_camera = points_camera[finite]
            if len(points_camera) == 0:
                return None
            k = camera_info.k
            u = k[0] * points_camera[:, 0] / points_camera[:, 2] + k[2]
            v = k[4] * points_camera[:, 1] / points_camera[:, 2] + k[5]
            inside = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
            selected = points_world[finite][inside]
            camera_inside = points_camera[inside]
            if len(selected) < 4:
                return None
            depth = camera_inside[:, 2]
            near = float(np.percentile(depth, 10.0))
            margin = max(0.12, min(0.24, 0.10 * near))
            foreground = depth <= near + margin
            if np.count_nonzero(foreground) >= 4:
                selected = selected[foreground]
            if len(selected) >= 8:
                low_q = np.percentile(selected, 1.0, axis=0)
                high_q = np.percentile(selected, 99.0, axis=0)
                inlier = np.all((selected >= low_q) & (selected <= high_q), axis=1)
                if np.count_nonzero(inlier) >= 4:
                    selected = selected[inlier]
            mins, maxs = np.min(selected, axis=0), np.max(selected, axis=0)
            if np.any((maxs - mins) <= 1e-4):
                return None
            return {f'{axis}_min': float(mins[index])
                    for index, axis in enumerate(('x', 'y', 'z'))} | \
                   {f'{axis}_max': float(maxs[index])
                    for index, axis in enumerate(('x', 'y', 'z'))}
        except Exception as exc:
            self._log('debug', f'Feature 3D bbox unavailable: {exc}')
            return None

    def _doorway_bbox_3d(self, item):
        """Build a door box from the measured opening, not from background cloud points."""
        try:
            centre = np.asarray(item['world'], dtype=float)
            left = np.asarray(item['left_world'], dtype=float)
            right = np.asarray(item['right_world'], dtype=float)
            if centre.shape != (2,) or left.shape != (2,) or right.shape != (2,):
                return None
            width = float(np.linalg.norm(right - left))
            if width <= 1e-3:
                return None
            theta = float(item.get('theta', 0.0))
            normal = np.array([-math.sin(theta), math.cos(theta)], dtype=float)
            tangent = np.array([math.cos(theta), math.sin(theta)], dtype=float)
            # Find the two measured wall pieces that terminate at the opening sides.
            wall_z = []
            wall_thicknesses = []
            endpoint_radius = max(0.20, float(self._params.get(
                'detected_wall_door_endpoint_radius_m', 0.20)) * 1.5)
            for wall in getattr(self, '_detected_wall_map', []):
                try:
                    p0, p1, _direction, _length = self._wall_geometry(wall)
                    for endpoint in (left, right):
                        segment = p1 - p0
                        t = np.clip(float((endpoint - p0) @ segment) /
                                    max(float(segment @ segment), 1e-9), 0.0, 1.0)
                        nearest = p0 + t * segment
                        if float(np.linalg.norm(endpoint - nearest)) <= endpoint_radius:
                            wall_z.extend((float(wall.get('z_min', 0.0)),
                                           float(wall.get('z_max', 0.0))))
                            wall_thicknesses.append(float(wall.get(
                                'thickness_m', self._params.get(
                                    'detected_wall_thickness_m', 0.06))))
                            break
                except (KeyError, TypeError, ValueError):
                    continue
            # The robot base height is not the floor height. Starting the box at
            # base_link.z removes the lower part of the door and destroys 3D IoU.
            # Prefer the local ground estimate; zero is the safe map-frame
            # fallback when no ground cloud is available yet.
            floor = 0.0
            try:
                floor_candidate, ground_fresh, _ = self._floor_height_from_ground(
                    time.monotonic(), float(self._params.get(
                        'gvd_3d_max_age_s', 15.0)))
                if ground_fresh and np.isfinite(floor_candidate):
                    floor = float(floor_candidate)
            except (AttributeError, TypeError, ValueError):
                pass
            z_min = floor
            z_max = max(max(wall_z) if wall_z else floor, floor + 2.10)
            if z_max <= z_min + 0.05:
                z_max = z_min + 2.10
            thickness = (float(np.median(wall_thicknesses))
                         if wall_thicknesses else float(self._params.get(
                             'detected_wall_thickness_m', 0.08)))
            thickness = max(0.05, thickness)
            half_w, half_t = width * 0.5, thickness * 0.5
            corners = []
            for z in (z_min, z_max):
                for along in (-half_w, half_w):
                    for across in (-half_t, half_t):
                        xy = centre + normal * along + tangent * across
                        corners.append((float(xy[0]), float(xy[1]), float(z)))
            corners = np.asarray(corners, dtype=float)
            mins, maxs = np.min(corners, axis=0), np.max(corners, axis=0)
            return {
                'x_min': float(mins[0]), 'x_max': float(maxs[0]),
                'y_min': float(mins[1]), 'y_max': float(maxs[1]),
                'z_min': float(mins[2]), 'z_max': float(maxs[2]),
                'source': 'doorway_center_and_walls',
            }
        except (KeyError, TypeError, ValueError):
            return None

    def _sanitize_feature_bbox_2d(self, bbox):
        """Clamp and reject VLM boxes that cannot describe one door/window."""
        try:
            values = np.asarray([float(value) for value in bbox], dtype=float)
            if values.shape != (4,) or not np.all(np.isfinite(values)):
                return None
            x0, y0, x1, y1 = values
            info = getattr(self, '_camera_info', None)
            if info is not None:
                x0, x1 = np.clip((x0, x1), 0.0, float(info.width))
                y0, y1 = np.clip((y0, y1), 0.0, float(info.height))
                frame_area = max(1.0, float(info.width * info.height))
                if ((x1 - x0) * (y1 - y0)) > 0.82 * frame_area:
                    return None
            if x1 - x0 < 4.0 or y1 - y0 < 4.0:
                return None
            return [float(x0), float(y0), float(x1), float(y1)]
        except (TypeError, ValueError):
            return None

    def _publish_feature_bboxes(self):
        """Publish door/window boxes using perception_2's Bbox3d field convention."""
        if (getattr(self, '_feature_bbox_pub', None) is None and
                getattr(self, '_feature_bbox_marker_pub', None) is None):
            return
        try:
            msg = None
            if self._feature_bbox_pub is not None:
                from lost3dsg.msg import Bbox3d, Bbox3dArray
                msg = Bbox3dArray()
                msg.header.frame_id = world_frame()
                msg.header.stamp = self.node.get_clock().now().to_msg()
                msg.cycle_id = f'room-features-{time.time_ns()}'
            entries = []
            for item in getattr(self, '_doorway_vlm_state', {}).values():
                if item.get('status') == 'confirmed' and item.get('bbox_3d'):
                    entries.append(('door' if item.get('type') == 'door' else 'window', item))
            for item in getattr(self, '_window_vlm_state', []):
                if item.get('bbox_3d'):
                    entries.append(('window', item))
            for label, item in entries:
                bbox = item['bbox_3d']
                if msg is not None:
                    box = Bbox3d()
                    box.label = label
                    for key, value in bbox.items():
                        if hasattr(box, key):
                            setattr(box, key, value)
                    if hasattr(box, 'has_bbox_2d') and len(item.get('bbox', [])) == 4:
                        box.has_bbox_2d = True
                        box.bbox_2d = [float(value) for value in item['bbox']]
                    msg.boxes.append(box)
            if msg is not None:
                self._feature_bbox_pub.publish(msg)

            if getattr(self, '_feature_bbox_marker_pub', None) is not None:
                markers = MarkerArray()
                clear = Marker()
                clear.header.frame_id = world_frame()
                clear.header.stamp = self.node.get_clock().now().to_msg()
                clear.action = Marker.DELETEALL
                markers.markers.append(clear)
                edges = ((0, 1), (0, 2), (0, 4), (1, 3), (1, 5),
                         (2, 3), (2, 6), (3, 7), (4, 5), (4, 6),
                         (5, 7), (6, 7))
                for marker_id, (label, item) in enumerate(entries):
                    b = item['bbox_3d']
                    low = (float(b['x_min']), float(b['y_min']), float(b['z_min']))
                    high = (float(b['x_max']), float(b['y_max']), float(b['z_max']))
                    corners = ((low[0], low[1], low[2]), (high[0], low[1], low[2]),
                               (low[0], high[1], low[2]), (high[0], high[1], low[2]),
                               (low[0], low[1], high[2]), (high[0], low[1], high[2]),
                               (low[0], high[1], high[2]), (high[0], high[1], high[2]))
                    marker = Marker()
                    marker.header = clear.header
                    marker.ns = 'room_feature_bbox'
                    marker.id = marker_id
                    marker.type = Marker.LINE_LIST
                    marker.action = Marker.ADD
                    marker.scale.x = 0.035
                    marker.color.r, marker.color.g, marker.color.b = (
                        (0.1, 0.95, 0.2) if label == 'door' else (0.1, 0.8, 1.0))
                    marker.color.a = 0.95
                    for start, end in edges:
                        marker.points.extend((
                            Point(x=corners[start][0], y=corners[start][1], z=corners[start][2]),
                            Point(x=corners[end][0], y=corners[end][1], z=corners[end][2])))
                    markers.markers.append(marker)
                self._feature_bbox_marker_pub.publish(markers)
        except Exception as exc:
            self._log('warn', f'Feature bbox publish failed: {exc}')

    def _doorway_key(self, world_xy, theta=None):
        resolution = float(self._params.get('doorway_vlm_key_resolution_m', 0.25))
        resolution = max(0.05, resolution)
        key = f'{round(float(world_xy[0]) / resolution) * resolution:.2f},' \
              f'{round(float(world_xy[1]) / resolution) * resolution:.2f}'
        if theta is not None:
            sector_size = max(5.0, float(self._params.get(
                'doorway_vlm_cluster_angle_deg', 30.0)))
            sector = int(round((math.degrees(float(theta)) % 180.0) /
                               sector_size))
            key += f',a{sector}'
        return key

    @staticmethod
    def _doorway_angle_distance(theta_a, theta_b):
        """Smallest angle between two unoriented doorway lines, in radians."""
        if theta_a is None or theta_b is None:
            return 0.0
        delta = abs(float(theta_a) - float(theta_b)) % math.pi
        return min(delta, math.pi - delta)

    def _doorway_same_cluster(self, world_a, theta_a, world_b, theta_b, radius=None):
        if radius is None:
            radius = float(self._params.get('doorway_vlm_cluster_distance_m', 0.60))
        if float(np.linalg.norm(np.asarray(world_a) - np.asarray(world_b))) > radius:
            return False
        max_angle = math.radians(float(self._params.get(
            'doorway_vlm_cluster_angle_deg', 30.0)))
        return self._doorway_angle_distance(theta_a, theta_b) <= max_angle

    def _doorway_confirmed(self, world_xy, theta=None):
        key = self._nearby_doorway_key(world_xy, theta) or self._doorway_key(world_xy, theta)
        item = self._doorway_vlm_state.get(key)
        return bool(item and item.get('status') == 'confirmed')

    def _doorway_cut_confirmed(self, world_xy, theta=None):
        """Only doors/open doorways may split rooms; windows remain annotations."""
        key = self._nearby_doorway_key(world_xy, theta) or self._doorway_key(world_xy, theta)
        item = self._doorway_vlm_state.get(key)
        return bool(item and item.get('status') == 'confirmed' and item.get('cuttable'))

    def _nearby_doorway_key(self, world_xy, theta=None):
        radius = float(self._params.get('doorway_vlm_cluster_distance_m', 0.60))
        point = np.asarray(world_xy, dtype=float)
        nearest_key, nearest_distance = None, float('inf')
        for key, item in self._doorway_vlm_state.items():
            other = item.get('world')
            if other is None:
                continue
            distance = float(np.linalg.norm(point - np.asarray(other, dtype=float)))
            if (distance <= radius and distance < nearest_distance and
                    self._doorway_same_cluster(world_xy, theta, other,
                                               item.get('theta'))):
                nearest_key, nearest_distance = key, distance
        return nearest_key

    def _visible_doorway_items(self):
        """Return confirmed/pending/rejected and validated geometric doorways."""
        visible = [item for item in self._doorway_vlm_state.values()
                   if item.get('status') == 'confirmed' or
                   (item.get('status') == 'pending_confirmation' and
                    self._params.get('doorway_vlm_show_pending', False)) or
                   (item.get('status') == 'rejected' and
                    self._params.get('doorway_vlm_show_rejected', False))]
        if self._params.get('doorway_show_geometric', False):
            visible.extend(getattr(self, '_latest_geometric_doorways', []))
        return visible

    def _publish_doorway_markers(self):
        """Publish the VLM state in map coordinates for RViz."""
        if getattr(self, '_doorway_marker_pub', None) is None:
            return
        output = MarkerArray()
        clear = Marker()
        clear.header.frame_id = world_frame()
        clear.header.stamp = self.node.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        output.markers.append(clear)
        visible = self._visible_doorway_items()
        # Render one marker per physical doorway cluster, even if a previous run
        # already accumulated several nearby candidates in memory.
        compact = []
        cluster_radius = float(self._params.get('doorway_vlm_cluster_distance_m', 0.60))
        for item in sorted(visible, key=lambda value: value.get('confidence', 0.0), reverse=True):
            world = item.get('world')
            if world is None:
                continue
            if any(self._doorway_same_cluster(
                    world, item.get('theta'), other.get('world'), other.get('theta'))
                   for other in compact):
                continue
            compact.append(item)
        for marker_id, item in enumerate(compact):
            world = item.get('world')
            if not world:
                continue
            marker = Marker()
            marker.header.frame_id = world_frame()
            marker.header.stamp = self.node.get_clock().now().to_msg()
            marker.ns = 'doorway_vlm'
            marker.id = marker_id
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD
            marker.pose.position.x = float(world[0])
            marker.pose.position.y = float(world[1])
            marker.pose.position.z = 0.12
            marker.pose.orientation.w = 1.0
            marker.scale.x = marker.scale.y = marker.scale.z = 0.22
            status = item.get('status')
            if status == 'confirmed':
                marker.color.r, marker.color.g, marker.color.b = 0.1, 0.9, 0.15
            elif status == 'rejected':
                marker.color.r, marker.color.g, marker.color.b = 0.9, 0.1, 0.1
            else:
                marker.color.r, marker.color.g, marker.color.b = 0.95, 0.75, 0.05
            marker.color.a = 0.9
            output.markers.append(marker)
            label = Marker()
            label.header = marker.header
            label.ns = 'doorway_vlm_labels'
            label.id = marker_id
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose = marker.pose
            label.pose.position.z = 0.42
            label.scale.z = 0.18
            label.color = marker.color
            label.text = f"{status}: {item.get('type', 'unknown')}"
            output.markers.append(label)
        self._doorway_marker_pub.publish(output)

    def _encode_rgb_for_vlm(self, image):
        from PIL import Image as PILImage
        stream = io.BytesIO()
        # cv_utils.vlm_call supplies the shared PNG data-URI transport.
        PILImage.fromarray(image).save(stream, format='PNG')
        return base64.b64encode(stream.getvalue()).decode('ascii')

    def _submit_doorway_vlm(self, hypotheses, image):
        """One batched, lazy confirmation request. The worker never touches ROS state."""
        # Use the shared transport used by perception_2.  Besides keeping retries and
        # timeouts identical, it resolves REGOLO/OPENROUTER/api.txt credentials and
        # refuses to send the literal local-only ``ollama`` key to a remote endpoint.
        from cv_utils import vlm_call
        from PIL import Image as PILImage, ImageDraw
        annotated = PILImage.fromarray(image.copy())
        draw = ImageDraw.Draw(annotated)
        for hypothesis in hypotheses:
            px, py = [int(round(value)) for value in hypothesis['pixel']]
            draw.ellipse((px-10, py-10, px+10, py+10), outline=(255, 220, 0), width=3)
            draw.text((px+12, py-12), hypothesis['candidate_id'], fill=(255, 220, 0))
        encoded = self._encode_rgb_for_vlm(np.asarray(annotated))
        prompt = (
            'You are confirming geometric doorway hypotheses in the attached current robot image. '
            'For each candidate_id, inspect a small area around the supplied pixel. Confirm only '
            'a real architectural opening: a door, open doorway, or window. Reject walls, furniture '
            'gaps and occlusions. Return ONLY JSON: '
            '{"doorways":[{"candidate_id":"...","confirmed":true|false,'
            '"type":"door|window|none","bbox":[x1,y1,x2,y2],"confidence":0.0}]} .\n'
            'The bbox must be pixel coordinates in the original image. A candidate is confirmed '
            'only when its pixel is near the centre of a tight returned bbox. Do not use a '
            'frame-sized bbox. Windows may be reported, but they are not room passages.\n'
            'Candidates:\n' +
            json.dumps(hypotheses, ensure_ascii=False))
        raw = (vlm_call(prompt, encoded) or '').strip()
        raw = re.sub(r'^```json\s*|```$', '', raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return data.get('doorways', []) if isinstance(data, dict) else []

    def _submit_window_vlm(self, image):
        """Detect windows directly from RGB, without GVD hypotheses."""
        from cv_utils import vlm_call
        encoded = self._encode_rgb_for_vlm(image)
        prompt = (
            'Inspect the full current robot RGB image and detect visible architectural windows. '
            'Do not infer windows from walls, furniture, reflections, screens, paintings, or '
            'bright openings. Return ONLY JSON in this exact form: '
            '{"windows":[{"type":"window","bbox":[x1,y1,x2,y2],'
            '"confidence":0.0}]} . The bbox must be tight pixel coordinates in the original image. '
            'Return an empty list when no real window is visible.')
        raw = (vlm_call(prompt, encoded) or '').strip()
        raw = re.sub(r'^```json\s*|```$', '', raw, flags=re.MULTILINE).strip()
        data = json.loads(raw)
        return data.get('windows', []) if isinstance(data, dict) else []

    def _on_window_vlm_done(self, future):
        try:
            detections = future.result()
            valid = []
            for item in detections:
                if not isinstance(item, dict):
                    continue
                bbox = self._sanitize_feature_bbox_2d(item.get('bbox', []))
                try:
                    x0, y0, x1, y1 = bbox
                    confidence = float(item.get('confidence', 0.0) or 0.0)
                except (TypeError, ValueError):
                    continue
                if x1 <= x0 or y1 <= y0 or confidence < 0.55:
                    continue
                valid.append({'type': 'window',
                              'bbox': [x0, y0, x1, y1],
                              'confidence': confidence,
                              'updated_at': time.time()})
            previous_windows = list(getattr(self, '_window_vlm_state', []))
            for item in valid:
                item['bbox_3d'] = self._feature_bbox_3d(item['bbox'])
                self._assign_window_element_id(item, previous_windows)
            self._window_vlm_state = valid
            if getattr(self, '_window_vlm_pub', None) is not None:
                self._window_vlm_pub.publish(String(
                    data=json.dumps({'windows': self._json_safe(valid)},
                                    ensure_ascii=False)))
            self._publish_feature_bboxes()
            self._publish_window_markers(valid)
            if getattr(self, 'node', None) is not None:
                self._save_rooms(force=True)
        except Exception as exc:
            self._log('warn', f'Window VLM failed: {exc}')
        finally:
            self._window_vlm_pending = False

    def _publish_window_markers(self, windows):
        """Draw RGB bounding boxes as camera-frame markers in RViz."""
        if (getattr(self, '_window_marker_pub', None) is None or
                self._camera_info is None or self.node is None):
            return
        output = MarkerArray()
        header = Marker().header
        header.frame_id = self._camera_info.header.frame_id or self._params.get(
            'doorway_vlm_camera_frame', 'camera_optical_frame')
        header.stamp = self.node.get_clock().now().to_msg()
        clear = Marker()
        clear.header = header
        clear.action = Marker.DELETEALL
        output.markers.append(clear)
        fx, fy = float(self._camera_info.k[0]), float(self._camera_info.k[4])
        cx, cy = float(self._camera_info.k[2]), float(self._camera_info.k[5])
        depth = 1.0
        for marker_id, item in enumerate(windows):
            x0, y0, x1, y1 = item['bbox']
            points = []
            for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)):
                point = Point()
                point.x = (float(u) - cx) * depth / max(fx, 1e-6)
                point.y = (float(v) - cy) * depth / max(fy, 1e-6)
                point.z = depth
                points.append(point)
            marker = Marker()
            marker.header = header
            marker.ns = 'window_vlm'
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.points = points
            marker.scale.x = 0.015
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.1, 0.9, 1.0, 0.95
            output.markers.append(marker)
            label = Marker()
            label.header = header
            label.ns = 'window_vlm_labels'
            label.id = marker_id
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD
            label.pose.position = points[0]
            label.pose.position.z += 0.08
            label.pose.orientation.w = 1.0
            label.scale.z = 0.08
            label.color = marker.color
            label.text = f"window ({item['confidence']:.2f})"
            output.markers.append(label)
        self._window_marker_pub.publish(output)

    def _schedule_window_vlm(self):
        """Run an independent, throttled RGB-only window detector."""
        if (not self._params.get('window_vlm_enabled', True) or
                getattr(self, '_doorway_vlm_executor', None) is None or
                self._window_vlm_pending or self._doorway_vlm_pending):
            return
        now = time.time()
        if now - float(self._window_vlm_last_call) < float(
                self._params.get('window_vlm_retry_s', 10.0)):
            return
        with self._lock:
            image = None if self._latest_rgb is None else self._latest_rgb.copy()
            image_age = time.monotonic() - self._latest_rgb_received_at
        if image is None or image_age > float(self._params.get(
                'doorway_vlm_max_image_age_s', 2.0)):
            return
        self._window_vlm_pending = True
        self._window_vlm_last_call = now
        future = self._doorway_vlm_executor.submit(self._submit_window_vlm, image)
        future.add_done_callback(self._on_window_vlm_done)

    def _doorway_center_traversable(self, grid, world):
        """Check a minimum-width crossing at the proposed midpoint."""
        support = getattr(self, '_active_detected_wall_support', None)
        if (grid is None or support is None or
                support.shape != (grid.info.height, grid.info.width)):
            return False
        x, y = self._world_to_grid(*world, grid)
        resolution = float(grid.info.resolution)
        radius = float(self._params['detected_wall_door_min_m']) / (2 * resolution)
        extent = math.ceil(radius) - 1
        if (x - extent < 0 or y - extent < 0 or
                x + extent >= grid.info.width or y + extent >= grid.info.height):
            return False
        patch = np.s_[y-extent:y+extent+1, x-extent:x+extent+1]
        cells = np.asarray(grid.data).reshape(grid.info.height, grid.info.width)[patch]
        dy, dx = np.ogrid[-extent:extent+1, -extent:extent+1]
        interior = dx*dx + dy*dy < radius*radius
        return bool(np.all((cells[interior] >= 0) &
                           (cells[interior] <= self._params['free_threshold'])) and
                    np.all(support[patch][interior] < self._params['detected_wall_door_min_support']))

    def _on_doorway_vlm_done(self, key, hypotheses, future):
        resegment_grid = None
        try:
            answers = future.result()
            by_id = {str(item.get('candidate_id')): item for item in answers
                     if isinstance(item, dict)}
            with self._lock:
                for hypothesis in hypotheses:
                    if hypothesis['candidate_id'] not in by_id:
                        # Preserve prior evidence and wait for the next retry.
                        state = self._doorway_vlm_state.setdefault(hypothesis['key'], {
                            'status': 'unanswered', 'world': hypothesis['world'],
                            'theta': hypothesis['theta']})
                        state['retry_after'] = time.time() + float(self._params['doorway_vlm_retry_s'])
                        state['updated_at'] = time.time()
                        continue
                    answer = by_id[hypothesis['candidate_id']]
                    bbox = self._sanitize_feature_bbox_2d(answer.get('bbox', []))
                    confidence = float(answer.get('confidence', 0.0) or 0.0)
                    try:
                        x0, y0, x1, y1 = bbox
                        bw, bh = max(0.0, x1-x0), max(0.0, y1-y0)
                        px, py = hypothesis['pixel']
                        # A huge bbox is not useful confirmation.  The candidate must
                        # be near the visual centre, not merely somewhere in the frame.
                        inside = (bw > 2.0 and bh > 2.0 and x0 <= px <= x1 and y0 <= py <= y1
                                  and abs(px-(x0+x1)*0.5) <= 0.75*bw
                                  and abs(py-(y0+y1)*0.5) <= 0.75*bh)
                    except (TypeError, ValueError):
                        inside = False
                        bbox = []
                    object_type = str(answer.get('type', 'none')).lower().strip()
                    normalized_type = object_type.replace('_', ' ').replace('-', ' ')
                    grid = self.last_grid
                    wall_score = 0.0
                    if grid is not None:
                        q = self._world_to_grid(
                            float(hypothesis['world'][0]),
                            float(hypothesis['world'][1]), grid)
                        if q is not None:
                            wall_score = self._door_wall_support_score(
                                int(q[1]), int(q[0]),
                                float(hypothesis.get('theta', 0.0)),
                                float(hypothesis.get('radius_px', 1.0)),
                                float(grid.info.resolution))
                    # A VLM-positive opening is a doorway only when both ends of
                    # the geometric opening have structural wall support.
                    wall_confirmed = wall_score >= float(self._params.get(
                        'detected_wall_door_min_support', 0.16))
                    previous = self._doorway_vlm_state.get(hypothesis['key'], {})
                    previously_validated = (
                        previous.get('status') == 'confirmed' and
                        previous.get('cuttable', False))
                    passage = normalized_type in (
                        'door', 'doorway', 'open doorway', 'opening', 'passage', 'open passage')
                    cuttable = passage and (previously_validated or (
                        wall_confirmed and self._doorway_center_traversable(grid, hypothesis['world'])))
                    visual_confirmed = str(answer.get('confirmed', 'false')).lower() == 'true'
                    positive = (visual_confirmed and inside and (not passage or cuttable) and
                                (wall_confirmed or previously_validated) and
                                confidence >= float(self._params['doorway_vlm_min_confidence']) and
                                normalized_type in (
                                    'door', 'doorway', 'window', 'open doorway',
                                'opening', 'passage', 'open passage'))
                    # A single image can mistake a wall gap or furniture edge for
                    # a doorway. Require repeated positive observations before
                    # promoting it to a permanent topological cut. A negative
                    # observation clears the consecutive-vote streak.
                    prior_votes = int(previous.get('positive_votes', 0))
                    if previous.get('cuttable') != cuttable:
                        prior_votes = 0
                    positive_votes = prior_votes + 1 if positive else 0
                    required_confirmations = max(1, int(self._params.get(
                        'doorway_vlm_min_confirmations', 2)))
                    confirmation_count = positive_votes
                    confirmed = (previous.get('status') == 'confirmed' or
                                 positive_votes >= required_confirmations)
                    existing_lock = self._confirmed_door_cuts.get(hypothesis['key'])
                    if confirmed and positive and cuttable and existing_lock is None:
                        self._confirmed_door_cuts[hypothesis['key']] = {
                            'world': tuple(hypothesis['world']),
                            'left_world': (None if hypothesis.get('left_world') is None
                                           else tuple(hypothesis['left_world'])),
                            'right_world': (None if hypothesis.get('right_world') is None
                                            else tuple(hypothesis['right_world'])),
                            'theta': float(hypothesis.get('theta', 0.0)),
                            'created_at': time.time(),
                        }
                    lock = self._confirmed_door_cuts.get(hypothesis['key'])
                    geometry = lock or {
                        'world': tuple(hypothesis['world']),
                        'left_world': hypothesis.get('left_world'),
                        'right_world': hypothesis.get('right_world'),
                        'theta': float(hypothesis.get('theta', 0.0)),
                    }
                    permanent = confirmed
                    recheck_at = 0.0
                    self._doorway_vlm_state[hypothesis['key']] = {
                        'element_id': self._structural_element_id(
                            'door' if object_type != 'window' else 'window',
                            hypothesis['key']),
                        'status': ('confirmed' if confirmed
                                   else 'pending_confirmation' if positive_votes else 'rejected'),
                        'cuttable': cuttable,
                        'rgb_id': hypothesis.get('rgb_id'),
                        'floor_z': hypothesis.get('floor_z'),
                        'positive_votes': positive_votes,
                        'confirmation_count': confirmation_count,
                        'permanent_confirmed': permanent,
                        'recheck_at': recheck_at,
                        'world': geometry['world'], 'pixel': hypothesis['pixel'],
                        'theta': float(geometry.get('theta', hypothesis.get('theta', 0.0))),
                        'radius_px': float(hypothesis.get('radius_px', 1.0)),
                        'left_world': geometry.get('left_world'),
                        'right_world': geometry.get('right_world'),
                        'type': object_type, 'confidence': confidence,
                        'wall_support_score': wall_score,
                        'visual_positive': visual_confirmed, 'pixel_inside_bbox': inside,
                        'bbox': bbox,
                        'bbox_3d': (self._doorway_bbox_3d({
                            'world': geometry['world'],
                            'left_world': geometry.get('left_world'),
                            'right_world': geometry.get('right_world'),
                            'theta': geometry.get('theta', hypothesis.get('theta', 0.0)),
                        }) if (geometry.get('left_world') is not None and
                               geometry.get('right_world') is not None) else
                                    (self._feature_bbox_3d(bbox) if len(bbox) == 4 else None)),
                        'updated_at': time.time(),
                    }
                self._doorway_vlm_pending.pop(key, None)
                if getattr(self, '_doorway_vlm_pub', None) is not None:
                    detections = [item for item in self._doorway_vlm_state.values()
                                  if item.get('status') == 'confirmed']
                    self._doorway_vlm_pub.publish(String(
                        data=json.dumps({'doorways': self._json_safe(detections)},
                                        ensure_ascii=False)))
                self._publish_feature_bboxes()
                self._publish_doorway_markers()
                if getattr(self, 'node', None) is not None:
                    self._save_rooms(force=True)
                resegment_grid = self.last_grid
        except Exception as exc:
            with self._lock:
                self._doorway_vlm_pending.pop(key, None)
            self._log('warn', f'Doorway VLM failed: {exc}')
        # Do not wait for a future map tick to make a confirmed doorway useful.  The
        # expensive VLM call is already complete; this short geometry pass runs off the
        # ROS subscription callback and is serialized by the same room lock.
        if resegment_grid is not None:
            self.process_grid(resegment_grid, True, force_resegment=True)

    @classmethod
    def is_door_track_label(cls, label):
        return cls._vlm_room_label(label) in (
            'door', 'doorway', 'door_frame', 'doorframe', 'open_door',
            'open_doorframe', 'open_door_frame', 'doorway_structure_(frame)')

    def update_door_tracks(self, objects):
        """Collect capture identities for each measured door box."""
        tracks = {}
        for obj in objects:
            fields = obj if isinstance(obj, dict) else vars(obj)
            if not self.is_door_track_label(fields.get('label', '')):
                continue
            bbox = fields.get('fused_bbox') or fields.get('bbox')
            try:
                bounds = tuple(float(bbox[axis + suffix]) for axis in 'xyz'
                               for suffix in ('_min', '_max'))
            except (TypeError, ValueError, KeyError):
                continue
            if not all(map(math.isfinite, bounds)):
                continue
            x0, x1, y0, y1, z0, z1 = bounds
            if x1 < x0 or y1 < y0 or z1 - z0 < self._params['detected_wall_min_vertical_extent_m']:
                continue
            captures = {str(obs.get('capture_id') or obs['frame_id'])
                        for obs in fields.get('observations') or [] if isinstance(obs, dict)
                        and (obs.get('capture_id') or obs.get('frame_id') is not None)}
            if captures:
                box = ((x0+x1)/2, (y0+y1)/2, x1-x0, y1-y0, z0, z1)
                tracks.setdefault(box, set()).update(captures)
        self._cache_sensor_state(_door_track_boxes=tuple(
            (box, frozenset(ids)) for box, ids in sorted(tracks.items())))

    def _tracked_doorway_points(self, grid):
        """Propose visual checks at observed openings bracketed by verified walls."""
        if not self._door_track_boxes or self._active_detected_wall_support is None:
            return []
        resolution = float(grid.info.resolution)
        yaw = self._yaw(grid.info.origin.orientation)
        data = np.asarray(grid.data).reshape(grid.info.height, grid.info.width)
        height = self._robot_height() + float(self._params.get('doorway_vlm_projection_height_m', 1.0))
        supported = []
        for box, captures in self._door_track_boxes:
            cx, cy, dx, dy, z0, z1 = box
            width = math.hypot(dx, dy)
            if not (z0 <= height <= z1 and self._params['detected_wall_door_min_m'] <=
                    width <= self._params['detected_wall_door_max_m']):
                continue
            x, y = self._world_to_grid(cx, cy, grid)
            if not (0 <= x < data.shape[1] and 0 <= y < data.shape[0] and
                    0 <= data[y, x] <= self._params['free_threshold']):
                continue
            if self._active_detected_wall_support[y, x] >= self._params['detected_wall_door_min_support']:
                continue
            # An axis-aligned box cannot distinguish the two diagonal directions.
            # Select the orientation with the stronger measured pair of jambs.
            angle = math.atan2(dy, dx)
            radius = width / (2 * resolution)
            orientations = [math.pi/2 + sign * angle - yaw for sign in (1, -1)]
            score, theta = max((self._door_wall_support_score(y, x, t, radius, resolution), t)
                               for t in orientations)
            if score >= self._params['detected_wall_door_min_support']:
                supported.append(((y, x, theta, radius, score), captures))

        points = []
        for point, captures in supported:
            if len(captures) >= 2:
                points.append(point)
                continue
            y, x, theta, radius, _ = point
            for other, other_captures in supported:
                oy, ox, other_theta, other_radius, _ = other
                # Both centres must fit inside each other's measured opening.
                # Cluster orientation uses the same criterion as the VLM scheduler.
                if captures == other_captures or not self._doorway_same_cluster(
                        (x, y), theta, (ox, oy), other_theta, radius=min(radius, other_radius)):
                    continue
                # Check the bounding grid patch, including diagonal corner cells.
                rows = slice(min(y, oy), max(y, oy) + 1)
                cols = slice(min(x, ox), max(x, ox) + 1)
                patch = data[rows, cols]
                if (np.all((patch >= 0) & (patch <= self._params['free_threshold'])) and
                        np.all(self._active_detected_wall_support[rows, cols] <
                               self._params['detected_wall_door_min_support'])):
                    points.append(point)
                    break
        return points

    def _schedule_doorway_confirmations(self, grid, points):
        if (not self._params.get('doorway_vlm_enabled', True) or
                getattr(self, '_doorway_vlm_executor', None) is None):
            return
        # One in-flight batch is enough.  Without this guard every map callback
        # queued another batch while the previous request was still running.
        if self._doorway_vlm_pending:
            return
        with self._lock:
            image = None if self._latest_rgb is None else self._latest_rgb.copy()
            image_age = time.monotonic() - self._latest_rgb_received_at
        if image is None or image_age > float(self._params['doorway_vlm_max_image_age_s']):
            return
        rgb_id = self._latest_rgb_stamp_ns or self._latest_rgb_received_at
        floor_z = self._robot_height()
        pending_points = []
        for state in self._doorway_vlm_state.values():
            if state.get('status') != 'pending_confirmation' or not state.get('cuttable'):
                continue
            if state.get('floor_z') is None or abs(state['floor_z'] - floor_z) > 0.5:
                continue
            left, right = state.get('left_world'), state.get('right_world')
            if left is None or right is None:
                continue
            x, y = self._world_to_grid(*state['world'], grid)
            if not (0 <= x < grid.info.width and 0 <= y < grid.info.height and
                    0 <= grid.data[y * grid.info.width + x] <= self._params['free_threshold']):
                continue
            dx, dy = right[0] - left[0], right[1] - left[1]
            theta = math.atan2(dx, -dy) - self._yaw(grid.info.origin.orientation)
            radius = math.hypot(dx, dy) / (2 * grid.info.resolution)
            support = self._door_wall_support_score(y, x, theta, radius, grid.info.resolution)
            if support >= self._params['detected_wall_door_min_support']:
                pending_points.append((y, x, theta, radius))

        hypotheses = []
        batch_worlds = []
        limit = int(self._params['doorway_vlm_max_candidates_per_call'])
        for index, point in enumerate([*pending_points, *points]):
            if len(hypotheses) >= limit:
                break
            world = self._grid_to_world(point[1], point[0], grid)
            pixel = self._project_world_to_image(world)
            if pixel is None:
                continue
            theta = float(point[2])
            key = self._doorway_key(world, theta)
            nearby_key = self._nearby_doorway_key(world, theta)
            if nearby_key is not None:
                key = nearby_key
            if any(self._doorway_same_cluster(
                    world, theta, other[0], other[1]) for other in batch_worlds):
                continue
            previous = self._doorway_vlm_state.get(key, {})
            if previous.get('status') == 'confirmed':
                continue
            if previous.get('rgb_id') == rgb_id or previous.get('retry_after', 0) > time.time():
                continue
            if (previous.get('status') in ('rejected', 'unanswered') and
                    time.time() - float(previous.get('updated_at', 0.0)) <
                    float(self._params['doorway_vlm_retry_s'])):
                continue
            hypotheses.append({
                'candidate_id': f'c{index}', 'key': key, 'rgb_id': rgb_id, 'floor_z': floor_z,
                'world': world, 'pixel': pixel,
                'theta': theta, 'radius_px': float(point[3]),
                'left_world': self._grid_to_world(
                    point[1] - point[3] * math.sin(float(point[2])),
                    point[0] + point[3] * math.cos(float(point[2])), grid),
                'right_world': self._grid_to_world(
                    point[1] + point[3] * math.sin(float(point[2])),
                    point[0] - point[3] * math.cos(float(point[2])), grid),
                'gvd_width_m': round(2.0 * float(point[3]) * float(grid.info.resolution), 3),
            })
            batch_worlds.append((world, theta))
        if not hypotheses:
            return
        batch_key = '|'.join(item['key'] for item in hypotheses)
        self._doorway_vlm_pending[batch_key] = len(hypotheses)
        future = self._doorway_vlm_executor.submit(
            self._submit_doorway_vlm, hypotheses, image)
        future.add_done_callback(
            lambda completed: self._on_doorway_vlm_done(batch_key, hypotheses, completed))
        self._publish_doorway_markers()

    def _log(self, level, text):
        if self.node is None:
            return
        logger = self.node.get_logger()
        if level in ('warn', 'warning'):
            logger.warning(text)
        elif level == 'error':
            logger.error(text)
        elif level == 'debug':
            logger.debug(text)
        else:
            logger.info(text)

    @staticmethod
    def _yaw(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                          1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _robot_pose(self):
        if self.tf_buffer is None:
            return None
        for frame in ('base_link', 'base_footprint', 'robot_base'):
            try:
                tf = self.tf_buffer.lookup_transform(
                    world_frame(), frame, rclpy.time.Time(),
                    timeout=Duration(seconds=0.3))
                return float(tf.transform.translation.x), float(tf.transform.translation.y)
            except Exception:
                continue
        return None

    def _robot_height(self):
        """Return the current base height in map coordinates.

        RTAB-Map's cloud is global.  Restricting it to a height range relative
        to the current floor prevents another storey from being projected onto
        the same 2D occupancy grid.
        """
        if self.tf_buffer is None:
            return 0.0
        for frame in ('base_link', 'base_footprint', 'robot_base'):
            try:
                tf = self.tf_buffer.lookup_transform(
                    world_frame(), frame, rclpy.time.Time(),
                    timeout=Duration(seconds=0.3))
                return float(tf.transform.translation.z)
            except Exception:
                continue
        return 0.0

    @staticmethod
    def _transform_points(points, transform):
        """Vectorised geometry_msgs Transform application for an N x 3 cloud."""
        q = transform.rotation
        qv = np.asarray([q.x, q.y, q.z], dtype=np.float64)
        qw = float(q.w)
        # Quaternion rotation: v' = v + 2(qw(qv x v) + qv x (qv x v)).
        uv = np.cross(np.broadcast_to(qv, points.shape), points)
        uuv = np.cross(np.broadcast_to(qv, points.shape), uv)
        rotated = points + 2.0 * (qw * uv + uuv)
        t = transform.translation
        return rotated + np.asarray([t.x, t.y, t.z], dtype=np.float64)

    def _grid_to_world(self, px, py, grid):
        origin = grid.info.origin
        yaw = self._yaw(origin.orientation)
        x, y = px * grid.info.resolution, py * grid.info.resolution
        return [origin.position.x + math.cos(yaw)*x - math.sin(yaw)*y,
                origin.position.y + math.sin(yaw)*x + math.cos(yaw)*y]

    def _world_to_grid(self, wx, wy, grid):
        origin = grid.info.origin
        yaw = self._yaw(origin.orientation)
        dx, dy = wx-origin.position.x, wy-origin.position.y
        x = math.cos(yaw)*dx + math.sin(yaw)*dy
        y = -math.sin(yaw)*dx + math.cos(yaw)*dy
        if grid.info.resolution <= 0:
            return None
        return int(round(x/grid.info.resolution)), int(round(y/grid.info.resolution))

    def _cloud_map_callback(self, msg: PointCloud2):
        self._cloud_callback(msg, 'map')

    def _cloud_ground_callback(self, msg: PointCloud2):
        self._cloud_callback(msg, 'ground')

    def _cloud_obstacles_callback(self, msg: PointCloud2):
        self._cloud_callback(msg, 'obstacles')

    def _cloud_callback(self, msg: PointCloud2, kind='map'):
        received_at = time.monotonic()
        try:
            raw_pts = list(point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=True))
            if raw_pts:
                points = np.array([[float(p[0]), float(p[1]), float(p[2])] for p in raw_pts], dtype=np.float64)
            else:
                points = np.empty((0, 3), dtype=np.float64)
        except Exception as exc:
            self._log('warn', f'Failed to parse 3D cloud: {exc}')
            return

        if points.size == 0:
            self._cache_cloud(None, kind, msg.header.frame_id or world_frame(),
                              msg.header.stamp, received_at)
            return

        if points.ndim == 1:
            points = points.reshape(1, -1)
        points = points[:, :3].astype(np.float64, copy=False)

        target_frame = world_frame().lstrip('/')
        source_frame = (msg.header.frame_id or target_frame).lstrip('/')
        if source_frame != target_frame:
            try:
                tf = self.tf_buffer.lookup_transform(
                    target_frame, source_frame, msg.header.stamp,
                    timeout=Duration(seconds=0.3))
                points = self._transform_points(points, tf.transform)
            except Exception as exc:
                now = time.time()
                if now - self._last_cloud_warn_time > 5.0:
                    self._log('warn', f'Cannot transform 3D cloud {target_frame}<-{source_frame}: {exc}')
                    self._last_cloud_warn_time = now
                return

        self._cache_cloud(points, kind, target_frame, msg.header.stamp, received_at)

    # ------------------------------------------------------------------
    # Geometry helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _polygon_area(poly):
        if len(poly) < 3:
            return 0.0
        p = np.asarray(poly, dtype=np.float64)
        return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) -
                         np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2.0)

    @staticmethod
    def _centroid(poly):
        """Area centroid (shoelace). GA-30: the vertex mean moved toward whichever side had
        more corners, so the room 'centre' jumped as detail was added."""
        p = np.asarray(poly, dtype=np.float64)
        x, y = p[:, 0], p[:, 1]
        xn, yn = np.roll(x, -1), np.roll(y, -1)
        cross = x * yn - xn * y
        a = cross.sum() / 2.0
        if abs(a) < 1e-9:
            return float(x.mean()), float(y.mean())
        return float(((x + xn) * cross).sum() / (6.0 * a)), float(((y + yn) * cross).sum() / (6.0 * a))

    @staticmethod
    def _polygon_edges(poly):
        return [[list(poly[i]), list(poly[(i+1) % len(poly)])]
                for i in range(len(poly))] if len(poly) >= 2 else []

    @staticmethod
    def _point_in_polygon(poly, xy, tolerance_m=0.0):
        if len(poly) < 3:
            return False
        distance = cv2.pointPolygonTest(
            np.asarray(poly, dtype=np.float32),
            (float(xy[0]), float(xy[1])), True)
        return distance >= -max(0.0, float(tolerance_m))

    @staticmethod
    def _polygon_iou(poly_a, poly_b, resolution=0.05):
        if len(poly_a) < 3 or len(poly_b) < 3:
            return 0.0
        a, b = np.asarray(poly_a, float), np.asarray(poly_b, float)
        lo, hi = np.minimum(a.min(0), b.min(0)), np.maximum(a.max(0), b.max(0))
        width, height = np.ceil((hi-lo)/resolution).astype(int) + 2
        width, height = max(1, int(width)), max(1, int(height))
        if width * height > 2_000_000:
            resolution *= math.sqrt((width*height)/2_000_000)
            width, height = np.ceil((hi-lo)/resolution).astype(int) + 2
            width, height = max(1, int(width)), max(1, int(height))
        def px(poly):
            return np.rint((np.asarray(poly)-lo)/resolution).astype(np.int32)
        ma = np.zeros((height, width), np.uint8)
        mb = np.zeros((height, width), np.uint8)
        cv2.fillPoly(ma, [px(poly_a)], 255)
        cv2.fillPoly(mb, [px(poly_b)], 255)
        union = np.count_nonzero((ma > 0) | (mb > 0))
        return float(np.count_nonzero((ma > 0) & (mb > 0))/union) if union else 0.0

    @staticmethod
    def _region_shape_metrics(mask, resolution):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {'area_m2': 0.0, 'perimeter_m': 0.0, 'aspect_ratio': 0.0, 'width_proxy_m': 0.0}
        contour = max(contours, key=cv2.contourArea)
        area_px = float(cv2.contourArea(contour))
        perimeter_px = float(cv2.arcLength(contour, True))
        rect = cv2.minAreaRect(contour)
        rw, rh = rect[1]
        short_side_px = max(1.0, min(rw, rh))
        long_side_px = max(rw, rh)
        return {
            'area_m2': area_px * resolution * resolution,
            'perimeter_m': perimeter_px * resolution,
            'aspect_ratio': float(long_side_px / short_side_px),
            'width_proxy_m': float((2.0 * area_px / max(perimeter_px, 1e-6)) * resolution),
        }

    def _is_corridor_like(self, mask, resolution):
        metrics = self._region_shape_metrics(mask, resolution)
        return metrics['width_proxy_m'] > 0.0 and metrics['aspect_ratio'] >= 2.5

    # ------------------------------------------------------------------
    # 2D GVD construction and room segmentation
    # ------------------------------------------------------------------

    def _binary_free_obstacle(self, grid):
        h, w = int(grid.info.height), int(grid.info.width)
        data = np.asarray(grid.data, np.int16).reshape((h, w))
        free = ((data >= 0) & (data <= self._params['free_threshold'])).astype(np.uint8) * 255
        occupied = ((data >= self._params['occupied_threshold']) & (data <= 100)).astype(np.uint8) * 255
        if self._params['unknown_is_obstacle']:
            occupied[data < 0] = 255
        blur_k = int(self._params.get('map_median_blur_ksize', 0) or 0)
        if blur_k >= 3 and blur_k % 2 == 1:
            occupied = cv2.medianBlur(occupied, blur_k)
        free[occupied > 0] = 0
        return free, occupied

    def _structural_obstacles(self, occupied, resolution, grid=None, cloud_support=None):
        """Return the occupied mask used by the GVD.

        Keep only wall-like occupied components for topology extraction:
        long and thin structures are likely walls, while large compact
        blobs such as beds or tables stay non-structural so they do not
        split a room into fake sub-rooms.
        """
        min_len_px = max(1, int(round(
            self._params['gvd_min_obstacle_length_m'] / max(resolution, 1e-6))))
        max_thickness_px = max(1, int(round(
            self._params['gvd_wall_max_thickness_m'] / max(resolution, 1e-6))))
        min_aspect = float(self._params.get('gvd_wall_min_aspect_ratio', 1.0))
        min_area_px = max(1, int(round(
            self._params['gvd_wall_min_area_m2'] / max(resolution * resolution, 1e-12))))
        min_fill_ratio = float(self._params.get('gvd_wall_min_fill_ratio', 0.0))

        obstacles_u8 = (occupied > 0).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(obstacles_u8, 8)
        structural = np.zeros_like(occupied)
        for i in range(1, count):
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            area_px = int(stats[i, cv2.CC_STAT_AREA])
            long_side = max(bw, bh)
            short_side = min(bw, bh)
            aspect = long_side / max(1.0, short_side)
            bbox_area = max(1, int(bw * bh))
            fill_ratio = float(area_px) / float(bbox_area)
            thin_segment = (
                long_side >= min_len_px
                and short_side <= max_thickness_px
                and aspect >= min_aspect
                and area_px >= min_area_px
                and fill_ratio >= min_fill_ratio
            )
            # A connected wall network (outer boundary plus internal walls) is neither
            # thin nor elongated as one bounding box. Its sparse footprint distinguishes
            # it from a compact furniture blob while preserving connected wall systems.
            sparse_network = (
                long_side >= min_len_px and area_px >= min_area_px and
                fill_ratio <= float(self._params.get('gvd_wall_network_max_fill_ratio', 0.35))
            )
            if thin_segment or sparse_network:
                structural[labels == i] = 255

        if cloud_support is not None and grid is not None:
            # The cloud has already passed the vertical-band and wall-shape
            # tests. Use it to retain measured portions of a wall whose 2D
            # component also contains furniture and fails the shape test.
            raw = np.asarray(grid.data).reshape(occupied.shape)
            measured = (raw >= self._params['occupied_threshold']) & (raw <= 100)
            structural[measured & (occupied > 0) & cloud_support] = 255
        return structural

    def _repair_wall_gaps(self, occupied, structural_support, grid, cloud_support=None):
        """Close short, measured gaps in wall topology without inventing walls.

        A short known-free run must be bounded by measured occupied cells on
        both sides, with independently classified structural support on at
        least one side. Confirmed doorways are protected, and repairs from this
        pass are not reused to discover additional gaps.
        """
        occupied = np.asarray(occupied)
        support = np.asarray(structural_support) > 0
        repaired = (support.astype(np.uint8) * 255)
        added = np.zeros_like(support, dtype=bool)
        max_gap_m = max(0.0, float(self._params.get('gvd_wall_gap_max_m', 0.0)))
        min_door_m = max(0.0, float(self._params.get('detected_wall_door_min_m', 0.55)))
        max_gap_m = min(max_gap_m, min_door_m * 0.5)
        support_m = max(0.0, float(self._params.get('gvd_wall_gap_support_m', 0.30)))
        resolution = max(float(grid.info.resolution), 1e-6)
        if max_gap_m <= 0.0 or not np.any(support):
            return repaired, added

        height, width = support.shape
        known = np.asarray(grid.data, dtype=np.int16).reshape(height, width) >= 0
        raw_occupied = np.asarray(occupied) > 0
        # Use occupancy as local support, but require at least one side of every
        # proposed repair to contain independently classified structural wall
        # cells. This recovers short wall arms omitted by the global component
        # filter while preventing two isolated clutter blobs from being joined.
        gap_support = support | raw_occupied
        eligible = known & ~gap_support
        protected = np.zeros_like(support, dtype=np.uint8)
        protected_radius = max(0.30, float(self._params.get('gvd_door_max_m', 1.20)) * 0.5)
        for lock in getattr(self, '_confirmed_door_cuts', {}).values():
            world = lock.get('world') if isinstance(lock, dict) else None
            if world is None:
                continue
            q = self._world_to_grid(float(world[0]), float(world[1]), grid)
            if q is not None:
                cv2.circle(protected, q, max(1, int(round(protected_radius / resolution))), 1, -1)
        for item in getattr(self, '_doorway_vlm_state', {}).values():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            q = self._world_to_grid(float(item['world'][0]), float(item['world'][1]), grid)
            if q is not None:
                cv2.circle(protected, q, max(1, int(round(protected_radius / resolution))), 1, -1)
        eligible &= protected == 0

        # Scan lines in four orientations. A gap is filled only when a short
        # free run is immediately bounded by the original wall support on both
        # sides, with the configured minimum support length beyond each end.
        directions = ((1, 0), (0, 1), (1, 1), (1, -1))
        for dx, dy in directions:
            step_m = resolution * math.hypot(dx, dy)
            max_run = max(1, int(math.floor(max_gap_m / step_m + 1e-6)))
            min_support = max(1, int(math.ceil(support_m / step_m)))
            if (dx, dy) == (1, 0):
                starts = [(0, y) for y in range(height)]
            elif (dx, dy) == (0, 1):
                starts = [(x, 0) for x in range(width)]
            elif dy > 0:
                starts = ([(x, 0) for x in range(width)] +
                          [(0, y) for y in range(1, height)])
            else:
                starts = ([(x, height - 1) for x in range(width)] +
                          [(0, y) for y in range(height - 1)])
            for sx, sy in starts:
                length = min(width - sx if dx else height - sy,
                             height - sy if dy > 0 else sy + 1 if dy < 0 else width - sx)
                indices = np.arange(length)
                xs, ys = sx + dx * indices, sy + dy * indices
                values = eligible[ys, xs]
                changes = np.diff(np.r_[False, values, False].astype(np.int8))
                run_starts = np.flatnonzero(changes == 1)
                run_ends = np.flatnonzero(changes == -1)
                for i, j in zip(run_starts, run_ends):
                    if j - i > max_run or i < min_support or length - j < min_support:
                        continue
                    left = slice(i - min_support, i)
                    right = slice(j, j + min_support)
                    if (gap_support[ys[left], xs[left]].all() and
                            gap_support[ys[right], xs[right]].all() and
                            (support[ys[left], xs[left]].any() or
                             support[ys[right], xs[right]].any())):
                        added[ys[i:j], xs[i:j]] = True
        if np.any(added):
            # Reclassify the repaired occupancy as a whole. Closing the raster
            # before the component filter lets a previously fragmented wall
            # network pass the same structural test as a continuous wall.
            repaired_occupied = np.asarray(occupied).copy()
            repaired_occupied[added] = 255
            reclassified = self._structural_obstacles(
                repaired_occupied, resolution, grid, cloud_support=cloud_support)
            repaired = np.maximum(repaired, reclassified)
            repaired[added] = 255
        return repaired, added

    def _cut_partition_valid(self, areas, min_component_px, resolution):
        """Require two real regions; tolerate only a bounded total noise residue."""
        areas = np.asarray(areas, dtype=np.int64)
        areas = areas[areas > 0]
        significant = areas[areas >= int(min_component_px)]
        noise = areas[areas < int(min_component_px)]
        if significant.size < 2:
            return False
        if noise.size == 0:
            return True
        max_area = max(0.0, float(self._params.get('room_cut_noise_max_area_m2', 0.0)))
        max_ratio = max(0.0, float(self._params.get('room_cut_noise_max_ratio', 0.0)))
        noise_area_m2 = float(noise.sum()) * float(resolution) ** 2
        significant_area_m2 = float(significant.sum()) * float(resolution) ** 2
        return (max_area > 0.0 and max_ratio > 0.0 and
                noise_area_m2 <= max_area and
                noise_area_m2 <= max_ratio * significant_area_m2)

    @staticmethod
    def _discard_cut_noise(trial, parent, min_component_px):
        """Remove accepted sub-threshold islands from the topological cut mask."""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            ((trial > 0) & parent).astype(np.uint8), 8)
        discarded = 0
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            if 0 < area < int(min_component_px):
                pixels = labels == label
                trial[pixels] = 0
                discarded += area
        return discarded

    def _fill_nonstructural_obstacles(self, free, occupied, structural_occ, resolution):
        topo_free = free.copy()
        nonwall_3d = self._latest_cloud_nonwall_mask
        direct_nonwall = np.zeros_like(occupied, dtype=bool)
        if (nonwall_3d is not None and nonwall_3d.shape == occupied.shape and
                self._params.get('gvd_fill_cloud_nonwall_direct', True)):
            # Do this before connected-component filtering. Furniture touching a
            # wall can share the same 2D occupied component as the wall and would
            # otherwise inherit the wall label instead of being filled into the
            # room floor.
            # Never reopen a cell belonging to a structural wall. The cloud's
            # non-wall classification is allowed to remove clutter only.
            direct_nonwall = ((occupied > 0) & nonwall_3d.astype(bool) &
                              (structural_occ == 0))
            topo_free[direct_nonwall] = 255
        nonstructural = (occupied > 0) & (structural_occ == 0)
        if not np.any(nonstructural):
            self._last_topology_fill_stats = {
                'components': 0, 'pixels': 0, 'confirmed_3d': 0,
                'direct_nonwall_pixels': int(np.count_nonzero(direct_nonwall))}
            return topo_free

        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            nonstructural.astype(np.uint8), 8)
        max_area_px = max(1, int(round(
            self._params['gvd_topo_fill_max_area_m2'] / max(resolution * resolution, 1e-12))))
        min_nonwall_ratio = float(self._params.get('gvd_3d_nonwall_component_ratio', 0.05))
        h, w = nonstructural.shape
        filled_components = 0
        filled_pixels = 0
        confirmed_components = 0
        for i in range(1, count):
            area_px = int(stats[i, cv2.CC_STAT_AREA])
            if area_px <= 0:
                continue
            component = labels == i
            confirmed_nonwall = False
            if nonwall_3d is not None and nonwall_3d.shape == component.shape:
                confirmed_nonwall = (
                    np.count_nonzero(component & nonwall_3d) / max(1, area_px)
                    >= min_nonwall_ratio)
            if area_px > max_area_px and not confirmed_nonwall:
                continue
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            bw = stats[i, cv2.CC_STAT_WIDTH]
            bh = stats[i, cv2.CC_STAT_HEIGHT]
            touches_border = (
                x <= 0 or y <= 0 or
                (x + bw) >= w or (y + bh) >= h
            )
            if touches_border:
                continue
            topo_free[component] = 255
            filled_components += 1
            filled_pixels += area_px
            confirmed_components += int(confirmed_nonwall)
        self._last_topology_fill_stats = {
            'components': filled_components,
            'pixels': filled_pixels,
            'confirmed_3d': confirmed_components,
            'direct_nonwall_pixels': int(np.count_nonzero(direct_nonwall)),
        }
        return topo_free

    def _fill_room_holes(self, mask, resolution, protected=None):
        """Fill small clutter holes, but never overwrite protected wall cells."""
        filled = mask.copy()
        hole_limit_px = max(1, int(round(
            self._params['gvd_room_hole_fill_max_area_m2'] / max(resolution * resolution, 1e-12))))
        contours, hierarchy = cv2.findContours(filled, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if not contours or hierarchy is None:
            return filled
        hierarchy = hierarchy[0]
        for idx, h in enumerate(hierarchy):
            if h[3] == -1:
                continue
            if cv2.contourArea(contours[idx]) <= hole_limit_px:
                if protected is not None and protected.shape == filled.shape:
                    hole = np.zeros_like(filled)
                    cv2.drawContours(hole, contours, idx, 255, thickness=-1)
                    if np.any((hole > 0) & (protected > 0)):
                        continue
                cv2.drawContours(filled, contours, idx, 255, thickness=-1)
        return filled

    def _navigable_free_component(self, free, grid):
        """Keep all meaningful floor components, including rooms separated by walls.

        The old implementation kept only the robot component (or the largest component).
        That assumption is invalid after a confirmed 3D wall is rasterised: the wall is
        supposed to disconnect adjacent rooms, so this step used to erase every room but
        one.  Only components smaller than the configured room-area floor are treated as
        mapping noise.
        """
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            (free > 0).astype(np.uint8), 8)
        if count <= 1:
            self._last_free_component_stats = {
                'before': max(0, count-1), 'kept_label': 0,
                'discarded_pixels': 0,
                'kept_ratio': 0.0,
            }
            return free

        if not self._params.get('gvd_keep_disconnected_rooms', True):
            # Compatibility escape hatch for deployments that explicitly want the old
            # reachable-only behaviour.
            keep = 0
            robot_label = 0
            if self.last_robot_xy is not None:
                pixel = self._world_to_grid(*self.last_robot_xy, grid)
                if pixel is not None:
                    x, y = pixel
                    if 0 <= y < labels.shape[0] and 0 <= x < labels.shape[1]:
                        robot_label = int(labels[y, x])
                        keep = robot_label
            if keep <= 0:
                keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            result = np.zeros_like(free)
            result[labels == keep] = 255
            self._last_free_component_stats = {
                'before': count - 1, 'kept_components': 1, 'kept_label': keep,
                'kept_pixels': int(stats[keep, cv2.CC_STAT_AREA]),
                'discarded_pixels': int(np.count_nonzero(free) - stats[keep, cv2.CC_STAT_AREA]),
                'kept_ratio': round(float(stats[keep, cv2.CC_STAT_AREA]) /
                                    max(1, int(np.count_nonzero(free))), 4),
                'legacy_reachable_only': True,
            }
            return result

        min_area_px = max(1, int(round(float(self._params.get(
            'gvd_disconnected_component_min_area_m2',
            self._params.get('min_room_area_m2', 1.5))) /
            max(float(grid.info.resolution) ** 2, 1e-12))))
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep_labels = np.flatnonzero(areas >= min_area_px) + 1
        # A wall can delimit a valid room before that room has accumulated enough
        # free cells to pass the generic noise-area gate. Preserve components that
        # actually reach confirmed wall support; isolated speckle stays filtered.
        wall_support = getattr(self, '_active_detected_wall_support', None)
        wall_labels = set()
        if (wall_support is not None and wall_support.shape == labels.shape and
                np.any(wall_support)):
            reach = cv2.dilate(
                (wall_support > 0).astype(np.uint8),
                np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
            wall_labels = set(np.unique(labels[reach]).tolist()) - {0}
            keep_labels = np.unique(np.concatenate((
                keep_labels, np.asarray(sorted(wall_labels), dtype=np.int32))))
        # Never return an empty topology just because the map is still fragmentary.
        if keep_labels.size == 0 and areas.size:
            keep_labels = np.asarray([1 + int(np.argmax(areas))])
        result = np.zeros_like(free)
        for label in keep_labels.tolist():
            result[labels == label] = 255
        kept_pixels = int(np.count_nonzero(result))
        self._last_free_component_stats = {
            'before': count - 1,
            'kept_components': int(keep_labels.size),
            'min_component_area_m2': round(min_area_px * float(grid.info.resolution) ** 2, 3),
            'kept_pixels': kept_pixels,
            'discarded_pixels': int(np.count_nonzero(free) - kept_pixels),
            'kept_ratio': round(kept_pixels / max(1, int(np.count_nonzero(free))), 4),
            'legacy_reachable_only': False,
            'wall_reached_components': int(len(wall_labels)),
        }
        return result

    def _polygon_boundary_support_ratio(self, polygon, support_mask, grid):
        if support_mask is None or grid is None or len(polygon) < 3:
            return 0.0

        pts = []
        for x, y in polygon:
            ij = self._world_to_grid(x, y, grid)
            if ij is not None:
                pts.append(ij)
        if len(pts) < 3:
            return 0.0

        boundary = np.zeros_like(support_mask, dtype=np.uint8)
        cv2.polylines(boundary, [np.asarray(pts, dtype=np.int32)], True, 255, 1)
        boundary_idx = boundary > 0
        if not np.any(boundary_idx):
            return 0.0

        support_u8 = support_mask.astype(np.uint8)
        support_near = cv2.dilate(support_u8, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        return float(np.count_nonzero(boundary_idx & support_near)) / float(np.count_nonzero(boundary_idx))

    def _merge_nested_candidates(self, candidates, cloud_support=None, grid=None):
        if len(candidates) < 2:
            return candidates

        ordered = sorted(candidates, key=lambda item: float(item[1]), reverse=True)
        kept = []
        max_nested_area = float(self._params.get('room_nested_merge_max_area_m2', 0.0))
        max_area_ratio = float(self._params.get('room_nested_merge_area_ratio', 0.0))
        max_wall_support = float(self._params.get('room_nested_merge_wall_support_max_ratio', 1.0))

        for polygon, area, centroid, flag in ordered:
            merge_into = None
            if area <= max_nested_area:
                boundary_support = self._polygon_boundary_support_ratio(polygon, cloud_support, grid)
                for parent in kept:
                    parent_polygon, parent_area, _, _ = parent
                    if parent_area <= area:
                        continue
                    if self._doorway_separates_polygons(polygon, parent_polygon):
                        continue
                    if not self._point_in_polygon(parent_polygon, centroid, tolerance_m=0.0):
                        continue
                    if area / max(parent_area, 1e-6) <= max_area_ratio:
                        if boundary_support > max_wall_support:
                            continue
                        merge_into = parent
                        break

            if merge_into is None:
                kept.append((polygon, area, centroid, flag))

        return kept

    def _deduplicate_overlapping_candidates(self, candidates):
        """Enforce one geometric region per room candidate.

        Room masks are disjoint, but polygon extraction intentionally keeps only
        the outer contour.  If a small label becomes a hole in a larger label,
        that conversion can produce nested or duplicate polygons.  Such geometry
        is never a valid room partition, so retain the largest candidate and drop
        the contained/near-duplicate one before temporal tracking sees it.
        """
        if len(candidates) < 2:
            return candidates

        kept = []
        removed_nested = 0
        removed_duplicate = 0
        for candidate in sorted(candidates, key=lambda item: float(item[1]), reverse=True):
            polygon, area, centroid, flag = candidate
            drop = False
            for parent_polygon, parent_area, _, _ in kept:
                if self._doorway_separates_polygons(polygon, parent_polygon):
                    continue
                ratio = float(area) / max(float(parent_area), 1e-6)
                iou = self._polygon_iou(polygon, parent_polygon)
                overlap_ratio = self._polygon_overlap_ratio(polygon, parent_polygon)
                # A valid single-floor partition cannot contain another room. Use
                # actual polygon coverage rather than testing only the smaller
                # polygon's centroid: a centroid can lie inside a parent even when
                # most of that candidate extends outside it.
                if overlap_ratio >= 0.90:
                    drop = True
                    removed_nested += 1
                    break
                if iou >= 0.55:
                    drop = True
                    removed_duplicate += 1
                    break
                # Polygon contours can overlap substantially even when their
                # centroids are different and IoU is below the duplicate gate.
                # Since candidates come from disjoint room masks, keep the larger
                # one whenever a meaningful part of the smaller one is covered.
                if overlap_ratio >= 0.20 and ratio <= 0.85:
                    drop = True
                    removed_duplicate += 1
                    break
            if not drop:
                kept.append(candidate)

        self._last_overlap_cleanup_stats = {
            'input_candidates': len(candidates),
            'output_candidates': len(kept),
            'removed_nested': removed_nested,
            'removed_duplicate': removed_duplicate,
        }
        return kept

    @staticmethod
    def _polygon_overlap_ratio(left, right):
        """Return intersection area divided by the area of the smaller polygon."""
        if len(left) < 3 or len(right) < 3:
            return 0.0
        points = np.asarray(list(left) + list(right), dtype=np.float64)
        if not np.all(np.isfinite(points)):
            return 0.0
        origin = np.min(points, axis=0)
        span = np.maximum(np.max(points, axis=0) - origin, 1e-3)
        # Keep fine resolution on normal rooms, but lower it for large maps rather
        # than silently reporting zero overlap once a fixed 1 cm raster exceeds the
        # allocation guard. A few centimetres is still enough to distinguish room
        # partitions and avoids making cleanup depend on floor-plan size.
        scale = min(100.0, math.sqrt(3500000.0 / float(span[0] * span[1])))
        size = np.ceil(span * scale).astype(int) + 3
        if np.any(size <= 0) or int(size[0]) * int(size[1]) > 4000000:
            return 0.0
        def rasterize(polygon):
            image = np.zeros((int(size[1]), int(size[0])), dtype=np.uint8)
            coords = np.rint((np.asarray(polygon, dtype=np.float64) - origin) * scale)
            cv2.fillPoly(image, [coords.astype(np.int32)], 1)
            return image
        left_mask, right_mask = rasterize(left), rasterize(right)
        intersection = int(np.count_nonzero(left_mask & right_mask))
        smaller = min(int(np.count_nonzero(left_mask)), int(np.count_nonzero(right_mask)))
        return float(intersection) / max(smaller, 1)

    def _detected_wall_support(self, grid):
        """Rasterise confirmed walls as one locally continuous support network.

        Depth views commonly stop a few centimetres before a corner.  Merely
        drawing each finite segment leaves leaks in the wall mask and a later
        GVD pass can join the rooms through that leak.  Confirmed endpoints are
        therefore joined when they are very close and either collinear or form
        a plausible corner.  The maximum gap is intentionally well below the
        doorway width used by segmentation, so doorway-separated pieces remain
        disconnected.
        """
        if not self._params.get('enable_detected_wall_support', True) or grid is None:
            return None
        height, width = int(grid.info.height), int(grid.info.width)
        support = np.zeros((height, width), dtype=np.float32)
        min_obs = max(1, int(self._params.get('detected_wall_min_observations', 1)))
        min_length = float(self._params.get('detected_wall_min_length_m', 0.50))
        min_vertical = float(self._params.get('detected_wall_min_vertical_extent_m', 1.20))
        max_rms = float(self._params.get('detected_wall_max_rms_m', 0.03))
        min_confidence = float(self._params.get('detected_wall_min_confidence', 0.0))
        thickness = max(1, int(round(float(self._params.get(
            'detected_wall_thickness_m', 0.06)) /
            max(float(grid.info.resolution), 1e-6))))
        segments = 0
        rejected = 0
        expired = 0
        qualified = []
        max_age_s = float(self._params.get('detected_wall_max_age_s', 0.0))
        now = time.time()
        for wall in self._detected_wall_map:
            if self._wall_is_expired(wall, now, max_age_s):
                expired += 1
                continue
            # Only independently corroborated walls become structural support.
            if not self._wall_is_verified(wall):
                continue
            observations = int(wall.get('observations', 1))
            if observations < min_obs:
                continue
            try:
                p0, p1, _, length = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue
            vertical = float(wall.get('z_max', 0.0)) - float(wall.get('z_min', 0.0))
            rms = float(wall.get('inlier_rms_m', float('inf')))
            measured_confidence = float(wall.get('confidence', 1.0))
            if (length < min_length or vertical < min_vertical or rms > max_rms or
                    measured_confidence < min_confidence):
                rejected += 1
                continue
            q0 = self._world_to_grid(float(p0[0]), float(p0[1]), grid)
            q1 = self._world_to_grid(float(p1[0]), float(p1[1]), grid)
            if q0 is None or q1 is None:
                continue
            confidence = measured_confidence * min(1.0, observations / 2.0)
            layer = np.zeros_like(support, dtype=np.uint8)
            cv2.line(layer, q0, q1, 255, thickness)
            support[layer > 0] = np.maximum(support[layer > 0], confidence)
            qualified.append((p0, p1, q0, q1, confidence))
            segments += 1

        # A confirmed doorway is an opening in the structural wall network too.
        # Remove its footprint from the support mask so the GVD/topology and the
        # RViz wall geometry cannot show a wall stripe over the passage.
        doorway_radius = max(0.20, float(self._params.get(
            'gvd_door_max_m', 1.20)) * 0.5)
        for doorway in getattr(self, '_doorway_vlm_state', {}).values():
            if (doorway.get('status') != 'confirmed' or
                    not doorway.get('cuttable') or doorway.get('world') is None):
                continue
            q = self._world_to_grid(*doorway['world'], grid)
            if q is not None:
                cv2.circle(support, q, max(1, int(round(
                    doorway_radius / max(float(grid.info.resolution), 1e-6)))),
                           0.0, -1)

        # Join only pairs of endpoints.  Drawing between arbitrary nearby line
        # interiors would create cross-walls in cluttered areas.  Both straight
        # continuations and near-right-angle corners are accepted; oblique pairs
        # are left untouched because their topology is ambiguous.
        max_gap_m = max(0.0, float(self._params.get(
            'detected_wall_junction_gap_m', 0.30)))
        angle_tol = math.radians(max(0.0, float(self._params.get(
            'detected_wall_junction_angle_deg', 20.0))))
        straight_min = math.cos(angle_tol)
        corner_max = math.sin(angle_tol)
        junctions = 0
        for i, first in enumerate(qualified):
            a0, a1, aq0, aq1, aconf = first
            adir = (a1 - a0) / max(float(np.linalg.norm(a1 - a0)), 1e-9)
            for second in qualified[i + 1:]:
                b0, b1, bq0, bq1, bconf = second
                bdir = (b1 - b0) / max(float(np.linalg.norm(b1 - b0)), 1e-9)
                alignment = abs(float(adir @ bdir))
                if alignment < straight_min and alignment > corner_max:
                    continue
                endpoint_pairs = [
                    (float(np.linalg.norm(ap - bp)), aq, bq)
                    for ap, aq in ((a0, aq0), (a1, aq1))
                    for bp, bq in ((b0, bq0), (b1, bq1))
                ]
                gap_m, qa, qb = min(endpoint_pairs, key=lambda item: item[0])
                if gap_m <= max_gap_m:
                    confidence = min(aconf, bconf)
                    layer = np.zeros_like(support, dtype=np.uint8)
                    cv2.line(layer, qa, qb, 255, thickness)
                    support[layer > 0] = np.maximum(
                        support[layer > 0], confidence)
                    junctions += 1
        self._last_detected_wall_stats = {
            'confirmed_segments': segments,
            'closed_junctions': junctions,
            'rejected_segments': rejected,
            'expired_segments': expired,
            'support_cells': int(np.count_nonzero(support)),
        }
        return support

    def _provisional_wall_topology_mask(self, grid):
        """Return a temporary barrier from wall *position*, without validating it.

        A depth view may see only the upper part of a wall.  Its vertical extent is
        therefore not sufficient to qualify it as a wall, but the fitted vertical
        plane still gives useful topological information: the free-space raster must
        not accidentally connect the two sides of that plane.  This mask is deliberately
        not fed back into ``_detected_wall_map`` or the wall-support qualification.
        """
        if (grid is None or not self._params.get(
                'detected_wall_provisional_topology', True)):
            return None
        height, width = int(grid.info.height), int(grid.info.width)
        mask = np.zeros((height, width), dtype=np.uint8)
        min_length = float(self._params.get('detected_wall_min_length_m', 0.50))
        max_rms = float(self._params.get('detected_wall_max_rms_m', 0.05))
        min_confidence = float(self._params.get('detected_wall_min_confidence', 0.45))
        thickness = max(1, int(round(float(self._params.get(
            'detected_wall_provisional_thickness_m', 0.08)) /
            max(float(grid.info.resolution), 1e-6))))
        used = 0
        now = time.time()
        max_age_s = float(self._params.get('detected_wall_max_age_s', 0.0))
        for wall in getattr(self, '_detected_wall_map', []):
            if self._wall_is_expired(wall, now, max_age_s):
                continue
            try:
                p0, p1, direction, length = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                continue
            # Do not turn a poor fit into a topological wall.  The only gate relaxed
            # here is the missing vertical contact/extent, which is precisely the
            # information lost when the camera did not frame the floor.
            if (length < min_length or
                    float(wall.get('inlier_rms_m', float('inf'))) > max_rms or
                    float(wall.get('confidence', 1.0)) < min_confidence):
                continue
            plane = wall.get('plane') or {}
            normal_data = plane.get('normal') if isinstance(plane, dict) else None
            offset = plane.get('offset_m') if isinstance(plane, dict) else None
            if isinstance(normal_data, dict) and offset is not None:
                try:
                    normal = np.asarray([float(normal_data['x']),
                                         float(normal_data['y'])], dtype=float)
                    norm = float(np.linalg.norm(normal))
                    if norm > 1e-6:
                        normal /= norm
                        tangent = np.asarray([-normal[1], normal[0]])
                        projections = np.asarray([float(tangent @ p0),
                                                   float(tangent @ p1)])
                        p0 = tangent * projections.min() + normal * float(offset) / norm
                        p1 = tangent * projections.max() + normal * float(offset) / norm
                except (KeyError, TypeError, ValueError):
                    pass
            q0 = self._world_to_grid(float(p0[0]), float(p0[1]), grid)
            q1 = self._world_to_grid(float(p1[0]), float(p1[1]), grid)
            if q0 is None or q1 is None:
                continue
            cv2.line(mask, q0, q1, 255, thickness)
            used += 1
        self._last_provisional_wall_stats = {
            'candidate_segments': used,
            'barrier_cells': int(np.count_nonzero(mask)),
        }
        return mask

    def _detected_wall_doorway_cuts(self, free, cut, grid, resolution, strokes=None, doorway_points=None):
        """Cut doorway-sized gaps between confirmed collinear wall pieces.

        The GVD remains useful for doors inferred only from free-space shape, but
        measured walls are stronger evidence: if two stable pieces lie on the
        same plane and terminate around a free gap, that gap is a doorway.  A
        proposed cut is retained only when it actually separates two regions at
        least as large as ``min_room_area_m2``.  This makes enclosing walls
        dominant without turning short wall fragments into tiny rooms.
        """
        stats = {'proposed': 0, 'accepted': 0, 'accepted_locked': 0,
                 'rejected_not_free': 0, 'rejected_no_split': 0,
                 'rejected_small_partition': 0, 'rejected_vlm_pending': 0}
        if (not self._params.get('detected_wall_direct_door_cuts', True) or
                grid is None or not np.any(cut)):
            self._last_wall_door_cut_stats = stats
            return cut

        min_obs = max(1, int(self._params.get('detected_wall_min_observations', 1)))
        min_length = float(self._params.get('detected_wall_min_length_m', 0.50))
        min_vertical = float(self._params.get('detected_wall_min_vertical_extent_m', 0.90))
        max_rms = float(self._params.get('detected_wall_max_rms_m', 0.05))
        min_confidence = float(self._params.get('detected_wall_min_confidence', 0.0))
        max_age_s = float(self._params.get('detected_wall_max_age_s', 0.0))
        now = time.time()
        walls = []
        for wall in self._detected_wall_map:
            if not self._wall_is_verified(wall):
                continue
            if int(wall.get('observations', 1)) < min_obs:
                continue
            if self._wall_is_expired(wall, now, max_age_s):
                continue
            try:
                p0, p1, direction, length = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                continue
            vertical = float(wall.get('z_max', 0.0)) - float(wall.get('z_min', 0.0))
            if (length < min_length or vertical < min_vertical or
                    float(wall.get('inlier_rms_m', float('inf'))) > max_rms or
                    float(wall.get('confidence', 1.0)) < min_confidence):
                continue
            walls.append((p0, p1, direction, length))

        angle_cos = math.cos(math.radians(float(self._params.get(
            'detected_wall_merge_angle_deg', 12.0))))
        plane_tol = float(self._params.get('detected_wall_merge_distance_m', 0.22))
        min_gap = float(self._params.get('detected_wall_door_min_m', 0.55))
        max_gap = float(self._params.get('detected_wall_door_max_m', 2.0))
        min_component_px = max(1, int(round(
            float(self._params['min_room_area_m2']) /
            max(resolution * resolution, 1e-12))))
        discarded_noise_px = 0
        thickness = max(1, 2*int(self._params.get('gvd_cut_margin_px', 2)) + 1)
        result = cut.copy()

        proposals = []
        for i, (a0, a1, adir, alen) in enumerate(walls):
            normal = np.array([-adir[1], adir[0]])
            for b0, b1, bdir, blen in walls[i + 1:]:
                if abs(float(adir @ bdir)) < angle_cos:
                    continue
                if abs(float((((b0 + b1) - (a0 + a1))*0.5) @ normal)) > plane_tol:
                    continue
                # Put both finite intervals on the first wall's tangent.  Only
                # disjoint intervals have a doorway between them.
                ai = sorted((0.0, alen))
                bt0, bt1 = float((b0-a0) @ adir), float((b1-a0) @ adir)
                bi = sorted((bt0, bt1))
                if bi[0] > ai[1]:
                    gap, left, right = bi[0]-ai[1], a1, (b0 if bt0 < bt1 else b1)
                elif ai[0] > bi[1]:
                    gap, left, right = ai[0]-bi[1], (b0 if bt0 > bt1 else b1), a0
                else:
                    continue
                if min_gap <= gap <= max_gap:
                    proposals.append((gap, left, right))

        # Narrow, strongly delimited openings first.  Once a cut has separated a
        # room, later candidates are validated only inside their current parent.
        wall_points = []
        height, width = result.shape
        for _gap, left, right in proposals:
            q0 = self._world_to_grid(float(left[0]), float(left[1]), grid)
            q1 = self._world_to_grid(float(right[0]), float(right[1]), grid)
            if q0 is None or q1 is None:
                continue
            if not (0 <= q0[0] < width and 0 <= q0[1] < height and
                    0 <= q1[0] < width and 0 <= q1[1] < height):
                continue
            midpoint = ((q0[0]+q1[0])//2, (q0[1]+q1[1])//2)
            # Hypotheses carry the passage direction in grid coordinates.
            # Their jamb-to-jamb cut is normal to that direction.
            passage_angle = math.atan2(q1[1] - q0[1], q1[0] - q0[0]) + math.pi / 2
            wall_points.append((midpoint[1], midpoint[0], passage_angle,
                                max(1.0, _gap / max(2.0 * resolution, 1e-6)), 1.0))
        if doorway_points is not None:
            doorway_points.extend(wall_points)

        for _gap, left, right in sorted(
                proposals, key=lambda item: item[0]):
            q0 = self._world_to_grid(float(left[0]), float(left[1]), grid)
            q1 = self._world_to_grid(float(right[0]), float(right[1]), grid)
            if q0 is None or q1 is None:
                continue
            height, width = result.shape
            if not (0 <= q0[0] < width and 0 <= q0[1] < height and
                    0 <= q1[0] < width and 0 <= q1[1] < height):
                continue
            stats['proposed'] += 1
            midpoint = ((q0[0]+q1[0])//2, (q0[1]+q1[1])//2)
            world_midpoint = self._grid_to_world(midpoint[0], midpoint[1], grid)
            # The wall-derived proposal is accepted or rejected by free-space occupancy
            # and the two-component validation below. The VLM confirmation is used to
            # lock/recover the opening, while wall geometry remains usable immediately.
            gap_layer = np.zeros_like(free, dtype=np.uint8)
            cv2.line(gap_layer, q0, q1, 255, 1)
            gap_pixels = gap_layer > 0
            if (not np.any(gap_pixels) or
                    np.count_nonzero(gap_pixels & (free > 0)) /
                    max(1, np.count_nonzero(gap_pixels)) < 0.60):
                stats['rejected_not_free'] += 1
                continue
            _, before = cv2.connectedComponents(result, 8)
            parent_label = int(before[midpoint[1], midpoint[0]])
            if parent_label <= 0:
                stats['rejected_no_split'] += 1
                continue
            trial = result.copy()
            cv2.line(trial, q0, q1, 0, thickness)
            _, after = cv2.connectedComponents(trial, 8)
            parent = before == parent_label
            children = np.unique(after[parent])
            children = children[children > 0]
            if children.size < 2:
                stats['rejected_no_split'] += 1
                continue
            areas = [np.count_nonzero(parent & (after == child)) for child in children]
            if not self._cut_partition_valid(areas, min_component_px, resolution):
                stats['rejected_small_partition'] += 1
                continue
            discarded_noise_px += self._discard_cut_noise(trial, parent, min_component_px)
            result = trial
            if strokes is not None:
                strokes.append((q0, q1, thickness))
            stats['accepted'] += 1

        stats['discarded_noise_area_m2'] = round(discarded_noise_px * resolution ** 2, 6)
        self._last_wall_door_cut_stats = stats
        return result

    def _confirmed_doorway_points(self, grid, free_topo, dist_real, resolution):
        """Recover confirmed openings whose GVD pixel moved between map updates."""
        recovered = []
        max_age = float(self._params.get('doorway_vlm_state_max_age_s', 60.0))
        for item in getattr(self, '_doorway_vlm_state', {}).values():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            if (item.get('status') == 'confirmed' and
                    not item.get('permanent_confirmed', False) and max_age > 0.0 and
                    time.time() - float(item.get('updated_at', 0.0)) > max_age):
                continue
            q = self._world_to_grid(*item['world'], grid)
            if q is None:
                continue
            x, y = q
            if not (0 <= x < free_topo.shape[1] and 0 <= y < free_topo.shape[0]):
                continue
            if free_topo[y, x] == 0 or float(dist_real[y, x]) <= 0.0:
                continue
            left_world = item.get('left_world')
            right_world = item.get('right_world')
            point = (y, x, float(item.get('theta', 0.0)),
                     float(dist_real[y, x]), 1.0, left_world, right_world, True)
            if all(math.hypot(y-other[0], x-other[1]) >
                   float(self._params.get('gvd_door_nms_m', 1.20)) /
                   max(resolution, 1e-6) for other in recovered):
                recovered.append(point)
        return recovered

    def _apply_confirmed_door_cuts(self, cut, grid, resolution, wall_mask=None, strokes=None):
        """Apply immutable doorway cuts only when they split free space."""
        applied = 0
        painted = 0

        def splits_doorway_component(before_mask, after_mask, a, b):
            """Check that this line splits the free component at this doorway."""
            count_before, before_labels = cv2.connectedComponents(before_mask, 8)
            del count_before
            segment = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
            length = float(np.linalg.norm(segment))
            samples = ([
                (int(round(a[0] + segment[0] * t / max(length, 1.0))),
                 int(round(a[1] + segment[1] * t / max(length, 1.0))))
                for t in range(max(1, int(round(length)) + 1))
            ] if length > 0.0 else [tuple(a)])
            free_samples = [point for point in samples
                            if 0 <= point[1] < before_mask.shape[0] and
                            0 <= point[0] < before_mask.shape[1] and
                            before_mask[point[1], point[0]] > 0]
            if not free_samples:
                return False
            x, y = free_samples[len(free_samples) // 2]
            parent_label = int(before_labels[y, x])
            if parent_label <= 0:
                return False
            parent = before_labels == parent_label
            children = np.unique(after_mask[parent])
            return int(np.count_nonzero(children > 0)) >= 2

        for lock in self._confirmed_door_cuts.values():
            left = lock.get('left_world')
            right = lock.get('right_world')
            if left is None or right is None:
                continue
            q0 = self._world_to_grid(float(left[0]), float(left[1]), grid)
            q1 = self._world_to_grid(float(right[0]), float(right[1]), grid)
            if q0 is None or q1 is None:
                continue
            thickness = max(1, 2 * int(self._params.get('gvd_cut_margin_px', 2)) + 1)
            trial = cut.copy()
            cv2.line(trial, q0, q1, 0, thickness)
            local_split = splits_doorway_component(cut, trial, q0, q1)

            # A metric endpoint can fall one or more cells short of the wall.
            # Extend only along the stored doorway axis, never sideways and never
            # by regenerating the line from the current GVD.
            if not local_split and wall_mask is not None:
                p0 = np.asarray(q0, dtype=float)
                p1 = np.asarray(q1, dtype=float)
                axis = p1 - p0
                length = float(np.linalg.norm(axis))
                if length > 1e-6:
                    axis /= length
                    max_scan = max(1, int(round(float(self._params.get(
                        'detected_wall_door_endpoint_max_extension_m', 0.75)) /
                        max(float(resolution), 1e-6))))

                    def extend_to_wall(start, direction):
                        current = tuple(np.rint(start).astype(int))
                        previous = current
                        h, w = wall_mask.shape
                        for step in range(1, max_scan + 1):
                            probe = np.rint(start + direction * step).astype(int)
                            x, y = int(probe[0]), int(probe[1])
                            if not (0 <= x < w and 0 <= y < h):
                                break
                            if wall_mask[y, x] > 0:
                                return previous
                            previous = (x, y)
                        return current

                    extended_q0 = extend_to_wall(p0, -axis)
                    extended_q1 = extend_to_wall(p1, axis)
                    extended = cut.copy()
                    cv2.line(extended, extended_q0, extended_q1, 0, thickness)
                    if splits_doorway_component(cut, extended,
                                                extended_q0, extended_q1):
                        local_split = True
                    # Keep the extended lock painted even while the surrounding
                    # wall is temporarily missing from the map.  The next cycle
                    # can then reconnect it to the recovered wall network.
                    trial = extended
                    q0, q1 = extended_q0, extended_q1

            # A confirmed doorway is itself a persistent separator.  It must be
            # retained even when this cycle's raster is too open for the line to
            # produce two connected components yet.
            cut = trial
            if strokes is not None:
                strokes.append((q0, q1, thickness))
            painted += 1
            applied += int(local_split)
        self._last_locked_door_cuts = applied
        self._last_locked_door_cut_lines = painted
        return cut

    def _floor_height_from_ground(self, now_mono, max_age_s):
        """Estimate this floor's map-frame height from ``cloud_ground``.

        Using base_link.z as floor height shifts all wall-height gates by the
        base mounting offset.  A local robust estimate also prevents points
        belonging to another storey from winning a global median.
        """
        points = self._latest_cloud_ground_points
        received_at = self._latest_cloud_ground_received_at
        fresh = (
            points is not None and points.shape[0] > 0 and
            (max_age_s <= 0.0 or received_at is None or
             now_mono - received_at <= max_age_s))
        robot_z = self._robot_height()
        if not fresh:
            return robot_z, False, 0

        finite = np.isfinite(points[:, 2])
        # First isolate the robot's storey.  This remains valid when the ground
        # cloud contains several floors projected into the same XY area.
        finite &= np.abs(points[:, 2] - robot_z) <= 0.75
        radius = float(self._params.get('gvd_3d_floor_radius_m', 2.0))
        if self.last_robot_xy is not None and radius > 0.0:
            dx = points[:, 0] - float(self.last_robot_xy[0])
            dy = points[:, 1] - float(self.last_robot_xy[1])
            finite &= dx * dx + dy * dy <= radius * radius
        z = points[finite, 2]
        min_points = max(1, int(self._params.get('gvd_3d_floor_min_points', 20)))
        if z.size < min_points:
            return robot_z, False, int(z.size)

        # Median/MAD trimming rejects stair edges and occasional misclassified
        # obstacle points without assuming a perfectly horizontal sensor cloud.
        centre = float(np.median(z))
        mad = float(np.median(np.abs(z - centre)))
        if mad > 1e-6:
            trimmed = z[np.abs(z - centre) <= max(0.03, 3.0 * 1.4826 * mad)]
            if trimmed.size >= min_points:
                centre = float(np.median(trimmed))
        return centre, True, int(z.size)

    def _cloud_structural_support(self, grid):
        max_age_s = float(self._params.get('gvd_3d_max_age_s', 0.0))
        now_mono = time.monotonic()
        obstacle_fresh = (
            self._latest_cloud_obstacle_points is not None and
            (max_age_s <= 0.0 or self._latest_cloud_obstacle_received_at is None or
             now_mono - self._latest_cloud_obstacle_received_at <= max_age_s))
        map_fresh = (
            self._latest_cloud_points is not None and
            (max_age_s <= 0.0 or self._latest_cloud_received_at is None or
             now_mono - self._latest_cloud_received_at <= max_age_s))
        # cloud_map provides global coverage, while cloud_obstacles is the cleaner
        # RTAB-Map structural stream for furniture/wall classification. Use both
        # when available: relying only on cloud_map can leave furniture projected
        # into the room boundary, especially close to a wall.
        if map_fresh and obstacle_fresh:
            points = np.concatenate((self._latest_cloud_points,
                                     self._latest_cloud_obstacle_points), axis=0)
            cloud_source = 'cloud_map+cloud_obstacles'
        elif map_fresh:
            points = self._latest_cloud_points
            cloud_source = 'cloud_map'
        elif obstacle_fresh:
            points = self._latest_cloud_obstacle_points
            cloud_source = 'cloud_obstacles_fallback'
        else:
            points = None
            cloud_source = 'none'
        if points is None or points.shape[0] == 0:
            self._latest_cloud_observed_mask = None
            self._latest_cloud_nonwall_mask = None
            self._latest_cloud_ground_mask = None
            self._last_3d_wall_stats = {'source': 'none', 'reason': 'no_fresh_cloud'}
            return None
        if grid is None or grid.info.resolution <= 0:
            return None

        resolution = float(grid.info.resolution)
        origin = grid.info.origin
        yaw = self._yaw(origin.orientation)
        c = math.cos(yaw)
        s = math.sin(yaw)

        x = points[:, 0] - float(origin.position.x)
        y = points[:, 1] - float(origin.position.y)
        gx = c * x + s * y
        gy = -s * x + c * y
        ix = np.floor(gx / resolution).astype(np.int64)
        iy = np.floor(gy / resolution).astype(np.int64)

        width = int(grid.info.width)
        height = int(grid.info.height)
        valid = (ix >= 0) & (iy >= 0) & (ix < width) & (iy < height)
        if not np.any(valid):
            self._latest_cloud_observed_mask = None
            self._latest_cloud_nonwall_mask = None
            self._last_3d_wall_stats = {
                'source': cloud_source, 'reason': 'cloud_outside_grid'}
            return None

        ix = ix[valid]
        iy = iy[valid]
        z = points[valid, 2].astype(np.float64, copy=False)

        floor_z, ground_fresh, ground_floor_points = self._floor_height_from_ground(
            now_mono, max_age_s)
        relative_z = z - floor_z

        # Keep a separate floor-observation mask.  It is deliberately not mixed
        # into ``observed``: a ground return means "this is floor", whereas an
        # obstacle return means "there is something standing here".
        ground_points = self._latest_cloud_ground_points
        ground_mask = np.zeros((height, width), dtype=bool)
        if ground_fresh:
            gxg = ground_points[:, 0] - float(origin.position.x)
            gyg = ground_points[:, 1] - float(origin.position.y)
            gix = np.floor((c * gxg + s * gyg) / resolution).astype(np.int64)
            giy = np.floor((-s * gxg + c * gyg) / resolution).astype(np.int64)
            gvalid = ((gix >= 0) & (giy >= 0) &
                      (gix < width) & (giy < height))
            if np.any(gvalid):
                ground_flat = gix[gvalid] + giy[gvalid] * width
                ground_counts = np.bincount(ground_flat, minlength=width * height)
                ground_mask = (ground_counts >= 1).reshape((height, width))
                dilation_px = max(0, int(self._params.get(
                    'gvd_3d_support_dilation_px', 0)))
                if dilation_px > 0:
                    kernel = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1),
                                     dtype=np.uint8)
                    ground_mask = cv2.dilate(
                        ground_mask.astype(np.uint8), kernel, iterations=1) > 0
        self._latest_cloud_ground_mask = ground_mask if ground_fresh else None

        min_height = float(self._params.get('gvd_3d_min_height_m', 0.25))
        mid_height = float(self._params.get('gvd_3d_mid_height_m', 0.80))
        high_height = float(self._params.get('gvd_3d_high_height_m', 1.40))
        max_height = float(self._params.get('gvd_3d_max_height_m', 2.20))
        floor_valid = (relative_z >= min_height) & (relative_z <= max_height)
        if not np.any(floor_valid):
            self._latest_cloud_observed_mask = None
            self._latest_cloud_nonwall_mask = None
            self._last_3d_wall_stats = {
                'source': cloud_source,
                'floor_z': round(float(floor_z), 3),
                'floor_points': ground_floor_points,
                'reason': 'no_points_in_height_band',
            }
            return None
        ix = ix[floor_valid]
        iy = iy[floor_valid]
        relative_z = relative_z[floor_valid]

        flat = ix + iy * width
        size = width * height
        counts = np.bincount(flat, minlength=size)
        zmin = np.full(size, np.inf, dtype=np.float64)
        zmax = np.full(size, -np.inf, dtype=np.float64)
        np.minimum.at(zmin, flat, relative_z)
        np.maximum.at(zmax, flat, relative_z)
        span = zmax - zmin

        min_band_points = int(self._params.get('gvd_3d_min_points_per_band', 1))
        band_count = np.zeros(size, dtype=np.uint8)
        for lo, hi in ((min_height, mid_height),
                       (mid_height, high_height),
                       (high_height, max_height)):
            in_band = (relative_z >= lo) & (relative_z < hi)
            if np.any(in_band):
                per_cell = np.bincount(flat[in_band], minlength=size)
                band_count += (per_cell >= min_band_points).astype(np.uint8)

        min_points = int(self._params.get('gvd_3d_min_points_per_cell', 1))
        min_span = float(self._params.get('gvd_3d_min_vertical_span_m', 0.0))
        required_bands = int(self._params.get('gvd_3d_required_height_bands', 2))
        support = ((counts >= min_points) & np.isfinite(span) &
                   (span >= min_span) & (band_count >= required_bands))
        support = support.reshape((height, width))
        observed = (counts >= min_points).reshape((height, width))

        # Height separates walls from low furniture; plan-view shape separates walls from
        # tall compact furniture such as wardrobes and refrigerators. Classify
        # BEFORE dilation: otherwise a one-cell wall becomes three cells thick
        # and can fail its own maximum-thickness gate on coarse maps.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            support.astype(np.uint8), 8)
        wall_support = np.zeros_like(support)
        min_len_px = max(1, int(round(
            self._params['gvd_min_obstacle_length_m'] / max(resolution, 1e-6))))
        max_thickness_px = max(1, int(round(
            self._params['gvd_wall_max_thickness_m'] / max(resolution, 1e-6))))
        min_aspect = float(self._params.get('gvd_wall_min_aspect_ratio', 4.0))
        max_network_fill = float(self._params.get('gvd_wall_network_max_fill_ratio', 0.35))
        for i in range(1, count):
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            area = int(stats[i, cv2.CC_STAT_AREA])
            long_side, short_side = max(bw, bh), min(bw, bh)
            aspect = long_side / max(1.0, short_side)
            fill = area / max(1.0, float(bw * bh))
            if long_side >= min_len_px and (
                    (short_side <= max_thickness_px and aspect >= min_aspect) or
                    fill <= max_network_fill):
                wall_support[labels == i] = True

        dilation_px = max(0, int(self._params.get('gvd_3d_support_dilation_px', 0)))
        if dilation_px > 0:
            kernel = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1), dtype=np.uint8)
            if np.any(wall_support):
                wall_support = cv2.dilate(
                    wall_support.astype(np.uint8), kernel, iterations=1) > 0
            if np.any(observed):
                observed = cv2.dilate(
                    observed.astype(np.uint8), kernel, iterations=1) > 0
        self._latest_cloud_observed_mask = observed
        self._latest_cloud_nonwall_mask = observed & ~wall_support
        self._last_3d_wall_stats = {
            'source': cloud_source,
            'floor_z': round(float(floor_z), 3),
            'floor_points': ground_floor_points,
            'observed_cells': int(np.count_nonzero(observed)),
            'wall_cells': int(np.count_nonzero(wall_support)),
            'nonwall_cells': int(np.count_nonzero(observed & ~wall_support)),
        }
        self._last_3d_wall_stats['ground_cloud_fresh'] = bool(ground_fresh)
        self._last_3d_wall_stats['obstacle_points'] = int(points.shape[0])
        return wall_support

    def _compute_medial_axis(self, free_topo, structural_occupied):
        """One-cell medial-axis approximation of the navigable free space.

        In a sampled occupancy grid the GVD/medial axis is obtained by topology-preserving
        thinning of free space. The Euclidean distance transform supplies the clearance
        function used to locate critical points along that graph. Structural obstacles are
        already reflected in ``free_topo``; the argument is kept to make the GVD backends
        share one interface.
        """
        del structural_occupied
        free = (free_topo > 0).astype(np.uint8) * 255
        if not np.any(free):
            return free, np.zeros(free.shape, dtype=np.float32)
        dist = cv2.distanceTransform(free, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        return self._thin_binary(free), dist

    def _compute_gvd_ridge(self, free_topo, structural_occupied, resolution=1.0):
        """Discrete generalized Voronoi diagram of obstacle-boundary sites.

        OpenCV assigns a distinct label to every occupied pixel (``DIST_LABEL_PIXEL``).
        A free cell is on a Voronoi boundary when an adjacent free cell has a different
        nearest site and the current cell is approximately equidistant from both sites.
        Requiring the sites to be physically separated rejects label changes between
        neighbouring samples of the same locally-flat wall.

        Unlike the legacy connected-component construction, this remains valid when all
        walls touch. Unlike the former local-maxima heuristic, every accepted cell carries
        an explicit pair of distinct generating sites.
        """
        occupied = structural_occupied > 0
        free = free_topo > 0
        skeleton = np.zeros(free.shape, dtype=np.uint8)
        if not np.any(occupied) or not np.any(free):
            return skeleton, np.zeros(free.shape, dtype=np.float32)

        src = np.where(occupied, 0, 255).astype(np.uint8)
        # The labelled variant uses the 5x5 chamfer mask; compute the clearance returned
        # downstream separately with the precise Euclidean transform.
        _, labels = cv2.distanceTransformWithLabels(
            src, cv2.DIST_L2, cv2.DIST_MASK_5,
            labelType=cv2.DIST_LABEL_PIXEL)
        dist = cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)

        obstacle_y, obstacle_x = np.nonzero(occupied)
        obstacle_labels = labels[obstacle_y, obstacle_x].astype(np.int64)
        max_label = int(labels.max())
        site_y = np.full(max_label + 1, -1, dtype=np.int32)
        site_x = np.full(max_label + 1, -1, dtype=np.int32)
        valid_labels = (obstacle_labels > 0) & (obstacle_labels <= max_label)
        site_y[obstacle_labels[valid_labels]] = obstacle_y[valid_labels]
        site_x[obstacle_labels[valid_labels]] = obstacle_x[valid_labels]

        min_sep_px = float(self._params.get('gvd_site_min_separation_m', 0.30)) / max(
            float(resolution), 1e-6)
        tolerance_px = float(self._params.get('gvd_equidistance_tolerance_px', 1.5))
        candidate = np.zeros(free.shape, dtype=bool)

        # Four undirected neighbour pairs cover the full 8-neighbourhood without wrapping.
        h, w = free.shape
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            if dx >= 0:
                ays, axs = slice(0, h-dy), slice(0, w-dx)
                bys, bxs = slice(dy, h), slice(dx, w)
            else:
                ays, axs = slice(0, h-dy), slice(-dx, w)
                bys, bxs = slice(dy, h), slice(0, w+dx)

            la = labels[ays, axs]
            lb = labels[bys, bxs]
            pair = free[ays, axs] & free[bys, bxs] & (la > 0) & (lb > 0) & (la != lb)
            if not np.any(pair):
                continue

            ya, xa = np.indices(la.shape)
            ya = ya + (ays.start or 0)
            xa = xa + (axs.start or 0)
            s1y, s1x = site_y[la], site_x[la]
            s2y, s2x = site_y[lb], site_x[lb]
            sites_known = (s1y >= 0) & (s2y >= 0)
            site_sep = np.hypot(s1y-s2y, s1x-s2x)
            d1 = np.hypot(ya-s1y, xa-s1x)
            d2 = np.hypot(ya-s2y, xa-s2x)
            accepted = pair & sites_known & (site_sep >= min_sep_px) & (np.abs(d1-d2) <= tolerance_px)
            candidate[ays, axs] |= accepted

        skeleton[candidate & free] = 255
        skeleton = self._thin_binary(skeleton)
        return skeleton, dist

    @staticmethod
    def _thin_binary(mask):
        """Topology-preserving Zhang-Suen thinning to a one-pixel skeleton.

        Kept local instead of requiring opencv-contrib's ``ximgproc.thinning`` so the room
        manager behaves the same in both the Habitat and robot environments.
        """
        image = (mask > 0).astype(np.uint8)
        if not np.any(image):
            return image * 255

        ximgproc = getattr(cv2, 'ximgproc', None)
        if ximgproc is not None and hasattr(ximgproc, 'thinning'):
            return ximgproc.thinning(image * 255)

        changed = True
        while changed:
            changed = False
            padded = np.pad(image, 1)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = p2+p3+p4+p5+p6+p7+p8+p9
            transitions = ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            for a, b in ((p3, p4), (p4, p5), (p5, p6), (p6, p7),
                         (p7, p8), (p8, p9), (p9, p2)):
                transitions += ((a == 0) & (b == 1)).astype(np.uint8)
            remove = ((image == 1) & (neighbours >= 2) & (neighbours <= 6) &
                      (transitions == 1) & ((p2*p4*p6) == 0) & ((p4*p6*p8) == 0))
            if np.any(remove):
                image[remove] = 0
                changed = True

            padded = np.pad(image, 1)
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = p2+p3+p4+p5+p6+p7+p8+p9
            transitions = ((p2 == 0) & (p3 == 1)).astype(np.uint8)
            for a, b in ((p3, p4), (p4, p5), (p5, p6), (p6, p7),
                         (p7, p8), (p8, p9), (p9, p2)):
                transitions += ((a == 0) & (b == 1)).astype(np.uint8)
            remove = ((image == 1) & (neighbours >= 2) & (neighbours <= 6) &
                      (transitions == 1) & ((p2*p4*p8) == 0) & ((p2*p6*p8) == 0))
            if np.any(remove):
                image[remove] = 0
                changed = True

        return image * 255

    @staticmethod
    def _compute_gvd(free_topo, structural_occupied):
        """Discrete brushfire/GVD on the *topological* free/obstacle
        masks: labels every topo-free pixel with the id of its nearest
        structural-obstacle connected component, then marks as skeleton
        every topo-free pixel adjacent to a topo-free pixel with a
        *different* label -- i.e. equidistant from two obstacles."""
        src = np.where(structural_occupied > 0, 0, 255).astype(np.uint8)
        dist, labels = cv2.distanceTransformWithLabels(
            src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE,
            labelType=cv2.DIST_LABEL_CCOMP)
        lbl = labels.astype(np.int32)
        freeb = free_topo > 0
        diff = np.zeros(lbl.shape, dtype=bool)
        diff[:, :-1] |= (lbl[:, :-1] != lbl[:, 1:]) & freeb[:, :-1] & freeb[:, 1:]
        diff[:-1, :] |= (lbl[:-1, :] != lbl[1:, :]) & freeb[:-1, :] & freeb[1:, :]
        diff[:-1, :-1] |= (lbl[:-1, :-1] != lbl[1:, 1:]) & freeb[:-1, :-1] & freeb[1:, 1:]
        diff[1:, :-1] |= (lbl[1:, :-1] != lbl[:-1, 1:]) & freeb[1:, :-1] & freeb[:-1, 1:]
        skeleton = np.zeros(lbl.shape, dtype=np.uint8)
        skeleton[diff & freeb] = 255
        return skeleton, dist

    def _prune_skeleton(self, skeleton, resolution):
        """Peels degree-1 spurs shorter than ``gvd_prune_min_branch_m`` off
        the raw GVD skeleton -- grid-discretisation artefacts, not real
        topological branches."""
        skel = skeleton > 0
        min_len_px = max(1, int(round(self._params['gvd_prune_min_branch_m'] / max(resolution, 1e-6))))
        for _ in range(min_len_px):
            deg = self._skeleton_degree(skel)
            endpoints = skel & (deg == 1)
            if not np.any(endpoints):
                break
            skel &= ~endpoints
        return (skel.astype(np.uint8) * 255)

    @staticmethod
    def _skeleton_degree(skel_bool):
        """Degree in the same corner-safe 8-neighbour graph used for tracing."""
        skel = skel_bool.astype(bool)
        h, w = skel.shape
        degree = np.zeros((h, w), dtype=np.uint8)
        ys, xs = np.nonzero(skel)
        for y, x in zip(ys, xs):
            degree[y, x] = len(RoomManager._skeleton_neighbors(skel, int(y), int(x)))
        return degree

    @staticmethod
    def _skeleton_neighbors(skel, y, x):
        """Graph neighbours without diagonal shortcut edges.

        In an 8-connected thinned raster, a one-pixel staircase creates triangles: two
        orthogonal edges plus their diagonal. Those triangles turn ordinary curve pixels
        into false degree-3 junctions. Keep a diagonal only when neither corresponding
        orthogonal bridge pixel exists.
        """
        h, w = skel.shape
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ny, nx = y+dy, x+dx
                if not (0 <= ny < h and 0 <= nx < w and skel[ny, nx]):
                    continue
                if dy != 0 and dx != 0:
                    bridge_a = 0 <= y < h and 0 <= x+dx < w and skel[y, x+dx]
                    bridge_b = 0 <= y+dy < h and 0 <= x < w and skel[y+dy, x]
                    if bridge_a or bridge_b:
                        continue
                out.append((ny, nx))
        return out

    def _trace_branches(self, skel_bool):
        """Splits the skeleton into branches between graph nodes
        (endpoints: degree 1, junctions: degree >= 3). Each branch is the
        pixel chain of degree-2 pixels connecting two nodes (or a direct
        node-node adjacency). Branches may be traced twice (once from each
        end) -- harmless here, since only the per-branch minimum/end-node
        clearances matter, and both traversals compute the same values."""
        deg = self._skeleton_degree(skel_bool)
        ys, xs = np.nonzero(skel_bool)
        is_node = deg[ys, xs] != 2
        node_set = set(zip(ys[is_node].tolist(), xs[is_node].tolist()))
        h, w = skel_bool.shape

        def neighbors(y, x):
            return self._skeleton_neighbors(skel_bool, y, x)

        def edge(a, b):
            return (a, b) if a <= b else (b, a)

        branches = []
        visited = set()
        max_steps = int(h) * int(w) + 8
        for node in node_set:
            for nbr in neighbors(*node):
                if edge(node, nbr) in visited:
                    continue
                path = [node, nbr]
                visited.add(edge(node, nbr))
                prev, curr = node, nbr
                steps = 0
                while curr not in node_set and steps < max_steps:
                    nxts = [n for n in neighbors(*curr)
                            if n != prev and edge(curr, n) not in visited]
                    if not nxts:
                        break
                    nxt = nxts[0]
                    path.append(nxt)
                    visited.add(edge(curr, nxt))
                    prev, curr = curr, nxt
                    steps += 1
                branches.append(path)

        # A pure cycle has no degree != 2 nodes, so seed its one branch from any unvisited
        # edge. The same loop also safely captures a residual edge in malformed input.
        for y, x in zip(ys.tolist(), xs.tolist()):
            start = (y, x)
            for nbr in neighbors(y, x):
                if edge(start, nbr) in visited:
                    continue
                path = [start, nbr]
                visited.add(edge(start, nbr))
                prev, curr = start, nbr
                steps = 0
                while steps < max_steps:
                    nxts = [n for n in neighbors(*curr)
                            if n != prev and edge(curr, n) not in visited]
                    if not nxts:
                        break
                    nxt = nxts[0]
                    path.append(nxt)
                    visited.add(edge(curr, nxt))
                    prev, curr = curr, nxt
                    steps += 1
                branches.append(path)
        return branches

    @staticmethod
    def _branch_direction(path, min_idx):
        """Returns a local branch direction angle in radians.

        The angle is estimated from nearby pixels around the critical point
        so the doorway cut can be drawn orthogonal to the corridor axis.
        """
        if len(path) < 2:
            return 0.0
        left_i = max(0, min_idx - 2)
        right_i = min(len(path) - 1, min_idx + 2)
        if left_i == right_i:
            left_i = max(0, min_idx - 1)
            right_i = min(len(path) - 1, min_idx + 1)
        y1, x1 = path[left_i]
        y2, x2 = path[right_i]
        dy = float(y2 - y1)
        dx = float(x2 - x1)
        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return 0.0
        return math.atan2(dy, dx)

    def _critical_points(self, skeleton, dist, resolution):
        """For every branch of the (pruned) skeleton, finds the single
        pixel of minimum clearance along that branch and accepts it as a
        doorway cut point only if BOTH hold:

        - absolute: the implied free-space width (2 * clearance) is below
          ``gvd_door_max_m``;
        - relative ("bottleneck"): that minimum clearance is smaller than
          ``gvd_bottleneck_ratio`` times the clearance at the wider of the
          branch's two end nodes.

        The relative test rejects narrow gaps that sit inside an already
        cramped/cluttered area (both ends of the branch are just as narrow
        as its middle -- e.g. a gap between two pieces of furniture), while
        accepting genuine doorways, where the branch narrows sharply
        relative to the open rooms on either side of it.
        """
        skel_bool = skeleton > 0
        if not np.any(skel_bool):
            self._last_critical_stats = {"branches": 0, "reason": "empty skeleton"}
            return []
        door_radius_px = (self._params['gvd_door_max_m'] / 2.0) / max(resolution, 1e-6)
        branches = self._trace_branches(skel_bool)
        points = []

        # GA-196. WHY a branch was rejected, counted. `branches_cut=0` was the only signal
        # this stage produced, and it is the same shape as every unlogged exit this review
        # has found: it says a thing did not happen and nothing about which test refused it.
        # Measured over two runs, 87% of sweeps cut nothing while the skeleton was ~18,600
        # px and NEVER empty -- so the failure is here, among these four filters, and no
        # bundle could say which. Counters only; no behaviour changes.
        rej = {"too_short_px": 0, "too_short_m": 0, "wider_than_door": 0,
               "minimum_at_endpoint": 0, "no_end_clearance": 0,
               "not_a_bottleneck": 0, "wall_supported_recovery": 0,
               "wall_supported_endpoint_recovery": 0, "insufficient_local_wall_support": 0, "accepted": 0}
        min_branch_px = max(4, int(round(
            self._params['gvd_prune_min_branch_m'] / max(resolution, 1e-6))))
        endpoint_margin_px = max(1, int(round(
            self._params.get('gvd_critical_endpoint_margin_m', 0.20) /
            max(resolution, 1e-6))))
        narrowest = None

        for path in branches:
            if len(path) < 2:
                rej["too_short_px"] += 1
                continue
            if len(path) < min_branch_px:
                rej["too_short_m"] += 1
                continue
            vals = [float(dist[y, x]) for y, x in path]
            min_idx = int(np.argmin(vals))
            min_val = vals[min_idx]
            end_clearance = max(vals[0], vals[-1])
            # The narrowest clearance any branch offered, in METRES of free width, so the
            # log says how far from a doorway the map actually was rather than only that
            # nothing qualified. A run where this sits just above gvd_door_max_m is a
            # threshold question; one where it sits far above is a map question.
            width_m = 2.0 * min_val * resolution
            if narrowest is None or width_m < narrowest:
                narrowest = width_m

            y, x = path[min_idx]
            theta = float(self._branch_direction(path, min_idx))
            jamb_scores = self._door_jamb_scores(
                int(y), int(x), theta, min_val, resolution)
            min_wall_support = float(self._params.get('detected_wall_door_min_support', 0.16))
            wall_score = min(jamb_scores)
            if (self._params.get('doorway_require_wall_support', True) and
                    max(jamb_scores) > 0 and wall_score < min_wall_support):
                rej['insufficient_local_wall_support'] += 1
                continue
            wall_supported_width = (
                wall_score >= min_wall_support and
                width_m <= float(self._params.get('detected_wall_door_max_m', 2.0)))
            if min_val > door_radius_px and not wall_supported_width:
                rej["wider_than_door"] += 1
                continue
            # A measured wall pair can place the bottleneck exactly at the end
            # of the sampled GVD branch. In that case the endpoint position is
            # evidence, not a reason to discard an otherwise supported doorway.
            at_endpoint = (min_idx < endpoint_margin_px or
                           min_idx >= len(path)-endpoint_margin_px)
            if at_endpoint:
                if wall_score < min_wall_support:
                    rej["minimum_at_endpoint"] += 1
                    continue
                rej["wall_supported_endpoint_recovery"] += 1
            if end_clearance <= 1e-6:
                rej["no_end_clearance"] += 1
                continue
            base_bottleneck = (
                min_val <= float(self._params['gvd_bottleneck_ratio']) * end_clearance)
            wall_recovery = (
                wall_score >= min_wall_support and
                min_val <= float(self._params.get(
                    'detected_wall_bottleneck_ratio', 0.95)) * end_clearance)
            if not base_bottleneck and not wall_recovery:
                rej["not_a_bottleneck"] += 1
                continue
            if wall_recovery and not base_bottleneck:
                rej["wall_supported_recovery"] += 1
            points.append((int(y), int(x), theta, float(min_val), float(wall_score)))

        # The graph representation can expose the same physical bottleneck on several
        # adjacent branches around a junction. Prefer a representative supported by measured
        # walls; use clearance only as the tie-breaker.
        nms_px = float(self._params.get('gvd_door_nms_m', 0.60)) / max(resolution, 1e-6)
        selected = []
        for point in sorted(points, key=lambda p: (-p[4], p[3])):
            point_world = (point[1] * resolution, point[0] * resolution)
            if all(not self._doorway_same_cluster(
                    point_world, point[2], (q[1] * resolution, q[0] * resolution), q[2],
                    radius=nms_px * resolution) for q in selected):
                selected.append(point)
        rej["accepted"] = len(selected)
        min_wall_support = float(self._params.get('detected_wall_door_min_support', 0.16))

        self._last_critical_stats = {
            "branches": len(branches),
            "min_branch_px": min_branch_px,
            "door_max_m": float(self._params['gvd_door_max_m']),
            "narrowest_branch_m": (None if narrowest is None else round(narrowest, 3)),
            "wall_supported_candidates": sum(p[4] >= min_wall_support for p in selected),
            "max_wall_support": round(max((p[4] for p in selected), default=0.0), 3),
            **rej,
        }
        return selected

    def _door_wall_support_score(self, y, x, theta, radius_px, resolution):
        return min(self._door_jamb_scores(y, x, theta, radius_px, resolution))

    def _door_jamb_scores(self, y, x, theta, radius_px, resolution):
        """Sample verified wall confidence near each predicted jamb independently."""
        support = getattr(self, '_active_detected_wall_support', None)
        if support is None:
            return (0.0, 0.0)
        nx, ny = -math.sin(theta), math.cos(theta)
        radius_px = max(1.0, float(radius_px))
        search_px = max(1, int(round(float(self._params.get(
            'detected_wall_door_endpoint_radius_m', 0.20)) / max(resolution, 1e-6))))
        h, w = support.shape
        scores = []
        for sign in (-1.0, 1.0):
            cx = int(round(x + sign * radius_px * nx))
            cy = int(round(y + sign * radius_px * ny))
            x0, x1 = max(0, cx - search_px), min(w, cx + search_px + 1)
            y0, y1 = max(0, cy - search_px), min(h, cy + search_px + 1)
            score = 0.0
            if x0 < x1 and y0 < y1:
                patch = support[y0:y1, x0:x1]
                if patch.any():
                    rows, cols = np.ogrid[y0:y1, x0:x1]
                    near = (cols - cx)**2 + (rows - cy)**2 <= search_px**2
                    side = sign * ((cols - x) * nx + (rows - y) * ny)
                    score = float(np.max(patch, where=near & (side > 0), initial=0))
            scores.append(score)
        return scores

    def _cut_free_space(self, free, dist_real, critical_points, resolution=None,
                        grid=None, wall_mask=None, strokes=None):
        """Insert critical lines orthogonal to the GVD at doorway minima.

        Each line spans the local clearance diameter and reconnects the two nearest sides
        of the obstacle boundary. This is the standard room partition induced by a critical
        GVD point; the previous disk removed free space in every direction and could erase
        corridor length or merge unrelated nearby cuts.
        """
        cut = free.copy()
        margin_px = max(1, int(self._params['gvd_cut_margin_px']))
        resolution = float(resolution if resolution is not None else
                           getattr(self, '_active_resolution', 1.0))
        min_component_px = max(1, int(round(
            float(self._params['min_room_area_m2']) /
            max(resolution ** 2, 1e-12))))
        accepted = []
        accepted_locked = 0
        rejected_small = 0
        rejected_no_split = 0
        rejected_parent_empty = 0
        rejected_trial_no_split = 0
        discarded_noise_px = 0
        deferred = []
        deferred_details = []
        accepted_collective = 0
        # Measured wall support first, then narrowest bottleneck. Once a valid partition
        # exists, later cuts are evaluated against the already partitioned map; ordering is
        # therefore a semantic decision, not merely a performance detail.
        for point in sorted(
                critical_points,
                key=lambda p: (-(p[4] if len(p) >= 5 else 0.0),
                               p[3] if len(p) >= 4 else 0.0)):
            if len(point) >= 4:
                y, x, theta, _ = point[:4]
            else:
                y, x = point[:2]
                theta = 0.0
            locked_doorway = len(point) >= 8 and bool(point[7])
            radius = int(round(float(dist_real[y, x]))) + margin_px
            radius = max(1, radius)
            # Normal to the local GVD tangent.
            if len(point) >= 7 and point[5] is not None and point[6] is not None:
                # A confirmed doorway carries its metric opening segment.  Do not
                # reconstruct it from the current, jittery medial-axis pixel.
                target_grid = grid if grid is not None else getattr(self, 'last_grid', None)
                p0 = self._world_to_grid(float(point[5][0]), float(point[5][1]), target_grid)
                p1 = self._world_to_grid(float(point[6][0]), float(point[6][1]), target_grid)
                if p0 is None or p1 is None:
                    rejected_no_split += 1
                    continue
                # The stored opening endpoints are metric estimates and can land one
                # raster cell short of the reinforced wall. Extend the separator
                # along its own axis, never sideways into the room.
                segment = np.asarray(p1, dtype=float) - np.asarray(p0, dtype=float)
                segment /= max(float(np.linalg.norm(segment)), 1e-9)
                p0 = tuple(np.rint(np.asarray(p0, dtype=float) - margin_px * segment).astype(int))
                p1 = tuple(np.rint(np.asarray(p1, dtype=float) + margin_px * segment).astype(int))
            else:
                nx, ny = -math.sin(theta), math.cos(theta)
                # Formal GVD cut: the branch supplies the local tangent, while
                # the two endpoints are obtained by intersecting its normal with
                # the nearest structural wall on each side. The distance-transform
                # diameter is only a fallback when no wall intersection is visible.
                wall_endpoints = None
                if wall_mask is not None:
                    max_scan = max(radius + margin_px, int(round(
                        float(self._params.get('gvd_door_max_m', 1.20)) /
                        max(resolution, 1e-6))))
                    h, w = wall_mask.shape
                    sides = []
                    for sign in (-1.0, 1.0):
                        previous = (int(round(x)), int(round(y)))
                        hit = None
                        for step in range(1, max_scan + 1):
                            qx = int(round(x + sign * step * nx))
                            qy = int(round(y + sign * step * ny))
                            if not (0 <= qx < w and 0 <= qy < h):
                                break
                            if wall_mask[qy, qx]:
                                hit = previous
                                break
                            previous = (qx, qy)
                        if hit is None:
                            sides = []
                            break
                        sides.append(hit)
                    if len(sides) == 2:
                        wall_endpoints = (sides[0], sides[1])
                if wall_endpoints is not None:
                    p0, p1 = wall_endpoints
                else:
                    p0 = (int(round(x-radius*nx)), int(round(y-radius*ny)))
                    p1 = (int(round(x+radius*nx)), int(round(y+radius*ny)))

            trial = cut.copy()
            thickness = 2 * margin_px + 1
            cv2.line(trial, p0, p1, 0, thickness)
            _, before_labels = cv2.connectedComponents(cut, 8)
            _, after_labels = cv2.connectedComponents(trial, 8)
            parent_label = int(before_labels[int(y), int(x)])
            if parent_label <= 0:
                rejected_no_split += 1
                rejected_parent_empty += 1
                continue
            parent = before_labels == parent_label
            children = np.unique(after_labels[parent])
            children = children[children > 0]
            if children.size < 2:
                rejected_no_split += 1
                rejected_trial_no_split += 1
                deferred.append((point, (cut > 0) & (trial == 0), (p0, p1, thickness)))
                deferred_details.append({
                    'x': int(x), 'y': int(y),
                    'locked': bool(locked_doorway),
                    'reason': 'no_split',
                    'component_areas_m2': [],
                })
                continue
            areas = np.asarray([
                np.count_nonzero(parent & (after_labels == child)) for child in children
            ])
            if not self._cut_partition_valid(areas, min_component_px, resolution):
                rejected_small += 1
                deferred_details.append({
                    'x': int(x), 'y': int(y),
                    'locked': bool(locked_doorway),
                    'reason': 'small_partition',
                    'required_area_m2': round(min_component_px * resolution ** 2, 3),
                    'component_areas_m2': [round(float(area) * resolution ** 2, 3)
                                           for area in areas],
                })
                continue
            discarded_noise_px += self._discard_cut_noise(trial, parent, min_component_px)
            cut = trial
            accepted.append(point)
            if strokes is not None:
                strokes.append((p0, p1, thickness))
            accepted_locked += int(locked_doorway)

        # Multiple entrances to the same room must be closed together. Keep only
        # no-split proposals here: a cut producing a tiny region is still rejected.
        # Group by the CURRENT parent, after all individually valid cuts, so one
        # noisy component cannot prevent recovery in another part of the map.
        _, parent_labels = cv2.connectedComponents(cut, 8)
        groups = {}
        for point, removed, stroke in deferred:
            parent_id = int(parent_labels[int(point[0]), int(point[1])])
            if parent_id > 0:
                groups.setdefault(parent_id, []).append((point, removed, stroke))
        for parent_id, proposals in groups.items():
            if len(proposals) < 2:
                continue
            parent = parent_labels == parent_id

            def partition(selected):
                trial = cut.copy()
                for _, removed, _ in selected:
                    trial[removed & parent] = 0
                _, labels = cv2.connectedComponents(trial, 8)
                areas = np.bincount(labels[parent])
                return trial, areas[1:][areas[1:] > 0]

            trial, areas = partition(proposals)
            if not self._cut_partition_valid(areas, min_component_px, resolution):
                continue
            # Remove redundant strokes: every retained cut must contribute to the
            # split, rather than just deleting extra free space near a doorway.
            selected = list(proposals)
            for proposal in proposals:
                reduced = [item for item in selected if item is not proposal]
                reduced_trial, reduced_areas = partition(reduced)
                if (len(reduced_areas) == len(areas) and
                        self._cut_partition_valid(reduced_areas, min_component_px, resolution)):
                    selected = reduced
                    trial, areas = reduced_trial, reduced_areas
            discarded_noise_px += self._discard_cut_noise(trial, parent, min_component_px)
            cut = trial
            accepted.extend(point for point, _, _ in selected)
            if strokes is not None:
                strokes.extend(stroke for _, _, stroke in selected)
            accepted_collective += len(selected)
            accepted_locked += sum(len(point) >= 8 and bool(point[7])
                                   for point, _, _ in selected)
            rejected_no_split -= len(selected)
            rejected_trial_no_split -= len(selected)
            recovered = {(int(point[1]), int(point[0])) for point, _, _ in selected}
            deferred_details = [detail for detail in deferred_details
                                if (detail['x'], detail['y']) not in recovered]

        self._last_validated_cuts = accepted
        self._last_cut_stats = {
            'proposed': len(critical_points),
            'accepted': len(accepted),
            'accepted_locked': accepted_locked,
            'accepted_collective': accepted_collective,
            'accepted_wall_supported': sum(
                len(point) >= 5 and point[4] >= float(self._params.get(
                    'detected_wall_door_min_support', 0.16)) for point in accepted),
            'rejected_no_split': rejected_no_split,
            'rejected_parent_empty': rejected_parent_empty,
            'rejected_trial_no_split': rejected_trial_no_split,
            'rejected_small_partition': rejected_small,
            'discarded_noise_area_m2': round(discarded_noise_px * resolution ** 2, 6),
            'deferred_details': deferred_details,
        }
        return cut

    @staticmethod
    def _restore_door_margins(markers, cut_floor, strokes):
        """Reclaim measured floor only where the thinner partition has one owner."""
        band = np.zeros(markers.shape, np.uint8)
        seam = np.zeros_like(band)
        for start, end, thickness in strokes:
            cv2.line(band, start, end, 1, thickness)
            cv2.line(seam, start, end, 1, 1, cv2.LINE_4)
        margins = cut_floor & (band > 0) & (seam == 0) & (markers == 0)
        count, thin = cv2.connectedComponents(((markers > 0) | margins).astype(np.uint8), 8)
        seeded = markers > 0
        low = np.full(count, np.iinfo(np.int32).max, np.int32)
        high = np.zeros(count, np.int32)
        np.minimum.at(low, thin[seeded], markers[seeded])
        np.maximum.at(high, thin[seeded], markers[seeded])
        restored = margins & (low[thin] == high[thin])
        markers[restored] = high[thin[restored]]
        return restored

    @staticmethod
    def _grow_labels(free, cut, dist_real):
        """Labels the connected components of the cut mask, then grows
        each label back to the full extent of the original (uncut) free
        mask via a distance-transform-guided watershed, restoring the true
        room shape instead of leaving a hole at every doorway."""
        count, labels = cv2.connectedComponents(cut, 8)
        if count <= 1:
            return None
        elevation = (255 - cv2.normalize(dist_real, None, 0, 255, cv2.NORM_MINMAX)).astype(np.uint8)
        elevation_bgr = cv2.cvtColor(elevation, cv2.COLOR_GRAY2BGR)
        markers = labels.astype(np.int32) + 1
        markers[free == 0] = 1
        unknown = (free > 0) & (labels == 0)
        markers[unknown] = 0
        cv2.watershed(elevation_bgr, markers)
        markers[markers == 1] = 0
        markers[markers == -1] = 0
        return markers

    def _doorway_marker_pairs(self, markers, grid):
        """Find labels immediately across confirmed door cuts.

        The cut itself is zero-valued in ``markers``. Sampling both sides of its
        centreline lets small-component cleanup distinguish a speck on one side
        from the room on the other side, without protecting unrelated neighbours.
        """
        markers = np.asarray(markers)
        height, width = markers.shape[:2]
        protected = set()
        radius = max(0.25, float(self._params.get(
            'detected_wall_door_endpoint_radius_m', 0.20)) * 1.5)
        sample_distances = (max(0.15, radius * 0.5), radius,
                            radius + 0.15, radius + 0.35, radius + 0.60)
        for item in getattr(self, '_doorway_vlm_state', {}).values():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            world = np.asarray(item['world'], dtype=float)
            theta = float(item.get('theta', 0.0))
            side_axis = np.asarray([math.cos(theta), math.sin(theta)], dtype=float)
            for distance in sample_distances:
                samples = [self._world_to_grid(*(world + sign * distance * side_axis), grid)
                           for sign in (-1.0, 1.0)]
                if any(point is None for point in samples):
                    continue
                labels = []
                for x, y in samples:
                    label = int(markers[y, x]) if 0 <= x < width and 0 <= y < height else 0
                    labels.append(label)
                if labels[0] > 0 and labels[1] > 0 and labels[0] != labels[1]:
                    protected.add(frozenset(labels))
        return protected

    def _merge_small_labels(self, markers, min_pixels, dist_real, resolution, grid=None):
        count = int(markers.max())
        if count <= 1:
            self._last_small_label_merge_stats = {
                'protected_doorway_pairs': 0, 'blocked_merges': 0, 'merged_labels': 0}
            self._last_small_label_doorway_labels = set()
            return markers
        protected_pairs = self._doorway_marker_pairs(markers, grid) if grid is not None else set()
        blocked_merges = 0
        merged_labels = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for label in range(1, count + 1):
            mask = (markers == label)
            size = int(mask.sum())
            if size == 0:
                continue
            if size >= min_pixels:
                continue
            dil = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2)
            neigh = markers[(dil > 0) & (markers != label) & (markers > 0)]
            if neigh.size == 0:
                continue
            vals, counts = np.unique(neigh, return_counts=True)
            eligible = [(int(candidate), int(n)) for candidate, n in zip(vals, counts)
                        if frozenset((int(label), int(candidate))) not in protected_pairs]
            if not eligible:
                blocked_merges += 1
                continue
            best = max(eligible, key=lambda pair: (pair[1], -pair[0]))[0]
            markers[markers == label] = best
            merged_labels += 1
            # Preserve the separator if this label was itself an intermediate
            # fragment that has now been absorbed into another label.
            updated_pairs = set()
            for pair in protected_pairs:
                mapped = frozenset(best if member == label else member for member in pair)
                if len(mapped) > 1:
                    updated_pairs.add(mapped)
            protected_pairs = updated_pairs
        self._last_small_label_merge_stats = {
            'protected_doorway_pairs': len(protected_pairs),
            'blocked_merges': blocked_merges,
            'merged_labels': merged_labels,
        }
        self._last_small_label_doorway_labels = {
            label for pair in protected_pairs for label in pair}
        return markers

    def _doorway_separates_polygons(self, polygon_a, polygon_b):
        """Whether two candidate polygons occupy opposite sides of a locked door."""
        endpoint_radius = float(self._params.get(
            'detected_wall_door_endpoint_radius_m', 0.20))
        sample_distances = (max(0.15, endpoint_radius * 0.5),
                            max(0.25, endpoint_radius * 1.5),
                            max(0.45, endpoint_radius * 2.25),
                            max(0.70, endpoint_radius * 3.5))
        for item in getattr(self, '_doorway_vlm_state', {}).values():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            world = np.asarray(item['world'], dtype=float)
            theta = float(item.get('theta', 0.0))
            side_axis = np.asarray([math.cos(theta), math.sin(theta)], dtype=float)
            for distance in sample_distances:
                a_minus = self._point_in_polygon(polygon_a, world - distance * side_axis, 0.05)
                a_plus = self._point_in_polygon(polygon_a, world + distance * side_axis, 0.05)
                b_minus = self._point_in_polygon(polygon_b, world - distance * side_axis, 0.05)
                b_plus = self._point_in_polygon(polygon_b, world + distance * side_axis, 0.05)
                if (a_minus and b_plus) or (a_plus and b_minus):
                    return True
        return False

    @staticmethod
    def _ear_clip_triangulate(polygon):
        pts = [tuple(p) for p in polygon]
        if len(pts) < 3:
            return []
        area2 = sum(pts[i][0]*pts[(i+1) % len(pts)][1] - pts[(i+1) % len(pts)][0]*pts[i][1]
                    for i in range(len(pts)))
        if area2 < 0:
            pts.reverse()

        def cross(o, a, b):
            return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])

        def point_in_tri(p, a, b, c):
            d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
            return not ((d1 < 0 or d2 < 0 or d3 < 0) and (d1 > 0 or d2 > 0 or d3 > 0))

        idx = list(range(len(pts)))
        triangles = []
        while len(idx) > 3:
            n = len(idx)
            for k in range(n):
                i0, i1, i2 = idx[(k-1) % n], idx[k], idx[(k+1) % n]
                a, b, c = pts[i0], pts[i1], pts[i2]
                if cross(a, b, c) <= 0:
                    continue
                if any(point_in_tri(pts[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                    continue
                triangles.extend([a, b, c])
                idx.pop(k)
                break
            else:
                break
        if len(idx) == 3:
            triangles.extend([pts[i] for i in idx])
        return triangles

    def _segment_regions_gvd(self, grid):
        self._growth_labels = None
        free, occupied = self._binary_free_obstacle(grid)
        if not np.any(free):
            return []
        resolution = float(grid.info.resolution)

        cloud_support = None
        if self._params.get('enable_3d_structural_filter', False) and grid is not None:
            cloud_support = self._cloud_structural_support(grid)

        detected_wall_support = self._detected_wall_support(grid)
        self._active_detected_wall_support = detected_wall_support
        provisional_wall_mask = self._provisional_wall_topology_mask(grid)
        structural_occ = self._structural_obstacles(occupied, resolution, grid, cloud_support=cloud_support)
        structural_occ, repaired_wall_gaps = self._repair_wall_gaps(
            occupied, structural_occ, grid, cloud_support=cloud_support)
        # Keep a copy before injecting measured walls. The latter can close a real
        # doorway in the occupancy raster and make the corresponding GVD branch
        # disappear before it can be used as a geometric partition hypothesis.
        pre_wall_structural_occ = structural_occ.copy()
        reinforced_cells = 0
        closed_free_cells = 0
        topology_wall_mask = None
        if (detected_wall_support is not None and
                self._params.get('detected_wall_reinforce_obstacles', False)):
            confidence_gate = float(self._params.get(
                'detected_wall_topology_confidence', 0.33))
            # Keep the raster OpenCV-compatible: doorway holes are drawn below
            # with cv2.circle(), which does not accept a boolean image.
            topology_wall_mask = (detected_wall_support >= confidence_gate).astype(np.uint8)
            dilation_px = max(0, int(self._params.get(
                'detected_wall_topology_dilation_px', 1)))
            if dilation_px > 0 and np.any(topology_wall_mask):
                kernel = np.ones((2 * dilation_px + 1, 2 * dilation_px + 1), np.uint8)
                topology_wall_mask = cv2.dilate(
                    topology_wall_mask, kernel, iterations=1)
            # Restore confirmed door openings after thickening the wall. The
            # doorway is the only intentional hole in this structural raster.
            doorway_radius = max(0.30, float(self._params.get(
                'gvd_door_max_m', 1.20)) * 0.5)
            for doorway in self._doorway_vlm_state.values():
                if (doorway.get('status') != 'confirmed' or
                        not doorway.get('cuttable') or doorway.get('world') is None):
                    continue
                q = self._world_to_grid(*doorway['world'], grid)
                if q is not None:
                    cv2.circle(topology_wall_mask, q,
                               max(1, int(round(doorway_radius / max(resolution, 1e-6)))),
                               0, -1)
            topology_wall_bool = topology_wall_mask.astype(bool)
            reinforced_cells = int(np.count_nonzero(
                topology_wall_bool & (structural_occ == 0)))
            structural_occ[topology_wall_bool] = 255
        unknown = np.asarray(grid.data).reshape(free.shape) < 0
        protected_unknown = unknown & bool(self._params['unknown_is_obstacle'])
        fillable_occupied = occupied.copy()
        fillable_occupied[protected_unknown] = 0
        free_topo = self._fill_nonstructural_obstacles(
            free, fillable_occupied, structural_occ, resolution)
        # Repaired cells were known-free in the occupancy raster; make them a
        # barrier in topology as well as in the structural wall mask.
        free_topo[repaired_wall_gaps] = 0
        # This is a topology-only barrier.  It prevents a partial wall from being
        # crossed through its unobserved lower part, while keeping the wall object and
        # all validation/door-support logic unchanged.
        topology_protected = structural_occ.copy()
        if provisional_wall_mask is not None:
            topology_protected[provisional_wall_mask > 0] = 255
            free_topo[provisional_wall_mask > 0] = 0

        # Preliminary pass on the raw free space. This is only a lazy doorway proposal
        # pass; it prevents wall reinforcement from hiding a door before the VLM sees it.
        pre_points = []
        if topology_wall_mask is not None:
            # This pass is intentionally based on the original occupancy map, not
            # on ``free_topo`` after measured-wall reinforcement.
            pre_free = self._fill_room_holes(
                free.copy(), resolution, protected=(pre_wall_structural_occ > 0) | protected_unknown)
            pre_free = self._navigable_free_component(pre_free, grid)
            pre_method = str(self._params.get('gvd_method', 'label_diff'))
            if pre_method == 'medial_axis':
                pre_raw, pre_dist = self._compute_medial_axis(pre_free, pre_wall_structural_occ)
            elif pre_method in ('boundary_sites', 'ridge'):
                pre_raw, pre_dist = self._compute_gvd_ridge(pre_free, pre_wall_structural_occ, resolution)
            else:
                pre_raw, pre_dist = self._compute_gvd(pre_free, pre_wall_structural_occ)
            pre_points = self._critical_points(
                self._prune_skeleton(pre_raw, resolution), pre_dist, resolution)

        if (topology_wall_mask is not None and
                self._params.get('detected_wall_close_free_space', True)):
            # A wall seen repeatedly in depth is direct surface evidence.  Let it
            # repair short false-free gaps left by the 2D mapper; endpoint joining
            # is capped below door width, so this cannot bridge an actual doorway.
            # Keep a confirmed doorway-sized hole in the reinforced wall. The later
            # GVD cut will close this opening deliberately, but only after it has a
            # visual confirmation and a valid two-component split.
            # Preserve every geometrically supported GVD opening long enough for
            # the actual GVD cut below. VLM confirmation is asynchronous and must
            # not be required merely to keep the geometric opening visible.
            for point in pre_points:
                if len(point) < 2:
                    continue
                q = (int(point[1]), int(point[0]))
                if 0 <= q[0] < topology_wall_mask.shape[1] and 0 <= q[1] < topology_wall_mask.shape[0]:
                    cv2.circle(topology_wall_mask, q,
                               max(1, int(round(0.5 * float(self._params.get(
                                   'gvd_door_max_m', 1.20)) / max(resolution, 1e-6)))),
                               0, -1)
            closed_free_cells = int(np.count_nonzero(
                topology_wall_mask.astype(bool) & (free_topo > 0)))
            free_topo[topology_wall_mask.astype(bool)] = 0
        # Furniture removed from the topology can leave isolated corner pixels after the
        # occupancy median filter. Closed holes below the configured area are clutter, not
        # navigable-space boundaries, and would create dense spurious medial-axis branches.
        hole_protection = (topology_protected > 0) | protected_unknown
        free_topo = self._fill_room_holes(
            free_topo, resolution, protected=hole_protection)
        free_topo = self._navigable_free_component(free_topo, grid)
        self._active_resolution = resolution
        # GA-137: `label_diff` is today's behaviour and stays the default -- it is provably
        # always-empty on a connected floorplan, but changing room segmentation changes
        # EVERY room-scoped number, which is a run-design decision, not mine to take.
        _method = str(self._params.get('gvd_method', 'label_diff'))
        if _method == 'medial_axis':
            skeleton_raw, dist_topo = self._compute_medial_axis(
                free_topo, structural_occ)
        elif _method in ('boundary_sites', 'ridge'):
            skeleton_raw, dist_topo = self._compute_gvd_ridge(
                free_topo, structural_occ, resolution)
        elif _method == 'label_diff':
            skeleton_raw, dist_topo = self._compute_gvd(free_topo, structural_occ)
        else:
            raise ValueError(f"unknown rooms.gvd_method {_method!r}; "
                             f"expected 'medial_axis', 'boundary_sites', 'ridge', or 'label_diff'")
        skeleton = self._prune_skeleton(skeleton_raw, resolution)
        critical_points = self._critical_points(skeleton, dist_topo, resolution)

        # The wall-reinforced pass can no longer see an opening that was closed by
        # the measured wall raster. Retain original GVD candidates and, after a
        # doorway has been confirmed, retain its metric cut even if the current
        # GVD branch temporarily disappears. Before confirmation, VLM never adds
        # anything here.
        for point in pre_points:
            if all(math.hypot(point[0] - other[0], point[1] - other[1]) >
                   float(self._params.get('gvd_door_nms_m', 1.20)) /
                   max(resolution, 1e-6) for other in critical_points):
                critical_points.append(point)
        # A VLM answer belongs to an image captured on a previous map update. Reuse
        # its metric endpoints when the current GVD still has a nearby branch.
        # Confirmed doorways are immutable locks. Do not recover or reposition
        # them from the current GVD; their stored metric line is applied below.
        recovered_points = self._confirmed_doorway_points(
            grid, free_topo, dist_topo, resolution)
        for recovered in recovered_points:
            distances = [math.hypot(recovered[0] - point[0], recovered[1] - point[1])
                         for point in critical_points]
            if not distances:
                continue
            nearest = int(np.argmin(distances))
            if distances[nearest] <= float(self._params.get('gvd_door_nms_m', 1.20)) / max(resolution, 1e-6):
                point = critical_points[nearest]
                # Preserve the current GVD position/orientation/clearance, while
                # reusing the confirmed metric opening endpoints for stability.
                base = tuple(point[:5]) if len(point) >= 5 else tuple(point[:4]) + (0.0,)
                critical_points[nearest] = base + tuple(recovered[5:7]) + (True,)
        for recovered in recovered_points:
            if all(math.hypot(recovered[0] - point[0], recovered[1] - point[1]) >
                   float(self._params.get('gvd_door_nms_m', 1.20)) /
                   max(resolution, 1e-6) for point in critical_points):
                # A confirmed doorway is a locked part of the accumulated
                # partition, so its cut may be restored if the current GVD branch
                # temporarily disappears.
                critical_points.append(recovered)

        strokes = []
        cut_wall_mask = (topology_protected > 0)
        cut = self._cut_free_space(
            free_topo, dist_topo, critical_points, resolution, grid=grid,
            wall_mask=cut_wall_mask, strokes=strokes)
        # A VLM-confirmed doorway is a persistent separator. Reapply its
        # measured cut before extracting connected room components.
        cut = self._apply_confirmed_door_cuts(
            cut, grid, resolution, wall_mask=structural_occ, strokes=strokes)
        validated_cuts = getattr(self, '_last_validated_cuts', [])
        wall_points = []
        cut = self._detected_wall_doorway_cuts(
            free_topo, cut, grid, resolution, strokes=strokes, doorway_points=wall_points)
        wall_door_cuts = getattr(self, '_last_wall_door_cut_stats', {})

        # A single request per image. Include wall gaps even when they do not
        # split the global free-space component (rooms can have two entrances).
        track_points = self._tracked_doorway_points(grid)
        proposals = [*track_points, *validated_cuts, *wall_points, *critical_points, *pre_points]
        self._schedule_doorway_confirmations(grid, proposals)
        states = list(self._doorway_vlm_state.values())
        self._last_doorway_vlm_stats = {
            'candidates': len(critical_points),
            'wall_proposals': len(wall_points),
            'persistent_track_proposals': len(track_points),
            'recovered_confirmed': len(recovered_points),
            'cuttable_confirmed': sum(self._doorway_cut_confirmed(
                self._grid_to_world(p[1], p[0], grid), p[2]) for p in critical_points),
            'pending': sum(self._doorway_vlm_pending.values()),
            'awaiting_second_view': sum(s.get('status') == 'pending_confirmation' for s in states),
            'visual_positives_without_jamb_support': sum(
                bool(s.get('visual_positive') and s.get('pixel_inside_bbox') and
                     s.get('status') == 'rejected' and
                     s.get('wall_support_score', 0) < self._params['detected_wall_door_min_support'])
                for s in states),
        }

        watershed = self._params.get('room_use_watershed', False)
        if watershed:
            markers = self._grow_labels(free_topo, cut, dist_topo)
        else:
            _, markers = cv2.connectedComponents(cut, 8)
        if markers is None:
            _, markers = cv2.connectedComponents(free_topo, 8)

        measured = np.asarray(grid.data).reshape(free.shape)
        measured_floor = (measured >= 0) & (measured <= self._params['free_threshold'])
        cut_floor = (free_topo > 0) & (cut == 0) & measured_floor & ~hole_protection
        restored = np.zeros_like(cut_floor)
        if strokes and not watershed:
            restored = self._restore_door_margins(markers, cut_floor, strokes)

        # Close only the small gaps between an already labelled component and a
        # detected wall. This is a local wall-boundary expansion; it does not
        # reassign the whole floor as watershed would.
        if (self._active_detected_wall_support is not None and
                np.any(self._active_detected_wall_support)):
            markers = self._expand_partition_unambiguously(
                markers, structural_occ > 0,
                eligible=(free > 0) & ~hole_protection & ~((free_topo > 0) & (cut == 0)))

        # A cut may create tiny connected components around clutter or map noise. Merge
        # them before polygon extraction using the configured minimum room area.
        min_pixels = max(
            int(self._params['min_region_pixels']),
            int(round(float(self._params['min_room_area_m2']) /
                      max(resolution * resolution, 1e-12))))
        markers = self._merge_small_labels(
            markers, min_pixels, dist_topo, resolution, grid=grid)

        # Keep measured floor and validated cuts for contour updates while a
        # different room count is awaiting temporal confirmation.
        self._growth_labels = np.where(
            measured_floor & ((cut > 0) | restored) & ~hole_protection, markers, 0)

        _skel_px = int(np.count_nonzero(skeleton))
        # GA-137: an empty skeleton is a FAILURE, not a measurement, and this line has been
        # printing the fact of its own failure at INFO since the beginning -- `regions=N`
        # comes from the watershed and is non-zero whether or not anything was segmented,
        # so the line reads like a result. skeleton_px=0 means no branches, nothing to cut,
        # and exactly one region per floor: the room gate, the room prior and every
        # room-scoped number downstream are then no-ops over a single room.
        # GA-196: the rejection breakdown travels with the line that reports the cut count,
        # so a bundle can say WHICH test refused every branch instead of only that none
        # survived. Rendered as key=value pairs; an exact-field reader parses it, and a
        # substring grep over `N regions` does not (rule 50 -- that grep is how the branch
        # count was misread as a region count in the first place).
        _cstats = getattr(self, '_last_critical_stats', {}) or {}
        _cdesc = ' '.join(f'{k}={v}' for k, v in _cstats.items())
        _fill_stats = getattr(self, '_last_topology_fill_stats', {}) or {}
        _fill_desc = ' '.join(f'{k}={v}' for k, v in _fill_stats.items())
        _wall_stats = getattr(self, '_last_3d_wall_stats', {}) or {}
        _wall_desc = ' '.join(f'{k}={v}' for k, v in _wall_stats.items())
        _provisional_stats = getattr(self, '_last_provisional_wall_stats', {}) or {}
        _provisional_desc = ' '.join(
            f'{k}={v}' for k, v in _provisional_stats.items())
        _detected_stats = getattr(self, '_last_detected_wall_stats', {}) or {}
        _detected_stats = {**_detected_stats,
                           'reinforced_cells': reinforced_cells,
                           'closed_false_free_cells': closed_free_cells,
                           'door_candidates_recovered': int(
                               _cstats.get('wall_supported_recovery', 0))}
        _detected_desc = ' '.join(f'{k}={v}' for k, v in _detected_stats.items())
        _cut_stats = getattr(self, '_last_cut_stats', {}) or {}
        _cut_desc = ' '.join(f'{k}={v}' for k, v in _cut_stats.items())
        _wall_cut_stats = getattr(self, '_last_wall_door_cut_stats', {}) or {}
        _wall_cut_desc = ' '.join(f'{k}={v}' for k, v in _wall_cut_stats.items())
        _doorway_vlm_desc = ' '.join(
            f'{k}={v}' for k, v in (getattr(self, '_last_doorway_vlm_stats', {}) or {}).items())
        _free_stats = getattr(self, '_last_free_component_stats', {}) or {}
        _free_desc = ' '.join(f'{k}={v}' for k, v in _free_stats.items())
        region_labels = np.unique(markers[markers > 0])
        self._log(
            'warn' if _skel_px == 0 else 'info',
            f'GVD segmentation: skeleton_px={_skel_px} '
            f'branches_cut={len(validated_cuts)} regions={len(region_labels)}'
            + (f' | critical_points: {_cdesc}' if _cdesc else '')
            + (f' | cut_validation: {_cut_desc}' if _cut_desc else '')
            + (f' | wall_door_cuts: {_wall_cut_desc}' if _wall_cut_desc else '')
            + (f' | doorway_vlm: {_doorway_vlm_desc}' if _doorway_vlm_desc else '')
            + (f' | free_component: {_free_desc}' if _free_desc else '')
            + (f' | topology_fill: {_fill_desc}' if _fill_desc else '')
            + (f' | provisional_wall_topology: {_provisional_desc}'
               if _provisional_desc else '')
            + (f' | cloud_3d: {_wall_desc}' if _wall_desc else '')
            + (f' | detected_walls: {_detected_desc}' if _detected_desc else '')
            + (' -- SKELETON EMPTY: no segmentation happened, every object will land in one'
               ' room. regions= here is the watershed count, not evidence of a split.'
               if _skel_px == 0 else ''))

        candidates = []
        wall_reach = cv2.dilate(
            (topology_protected > 0).astype(np.uint8),
            np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
        doorway_side_labels = getattr(self, '_last_small_label_doorway_labels', set())
        for label in region_labels:
            mask = (markers == label).astype(np.uint8) * 255
            pixels = int(cv2.countNonZero(mask))
            reached_by_wall = bool(np.any((mask > 0) & wall_reach))
            doorway_side = label in doorway_side_labels
            if pixels < min_pixels and not reached_by_wall and not doorway_side:
                continue
            area = pixels * resolution * resolution
            if not ((self._params['min_room_area_m2'] <= area <=
                     self._params['room_max_area_m2']) or
                    (reached_by_wall and area >= 0.25) or
                    (doorway_side and 0.0 < area <= self._params['room_max_area_m2'])):
                continue
            if self._params['discard_border_regions']:
                touches_border = bool(
                    np.any(mask[0, :]) or np.any(mask[-1, :]) or
                    np.any(mask[:, 0]) or np.any(mask[:, -1]))
                if touches_border:
                    continue
            mask = self._fill_room_holes(mask, resolution, protected=hole_protection)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                continue
            contour = max(contours, key=cv2.contourArea)
            epsilon = max(1.0, self._params['poly_approx_epsilon_m'] / resolution)
            outer_pts = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
            polygon = [self._grid_to_world(int(px), int(py), grid) for px, py in outer_pts]
            if len(polygon) >= 3:
                polygon_area = self._polygon_area(polygon)
                if ((self._params['min_room_area_m2'] <= polygon_area <=
                     self._params['room_max_area_m2']) or
                        (reached_by_wall and polygon_area >= 0.25) or
                        (doorway_side and 0.0 < polygon_area <=
                         self._params['room_max_area_m2'])):
                    candidates.append((polygon, polygon_area, self._centroid(polygon), False))
        merged_candidates = self._merge_nested_candidates(
            candidates, cloud_support=cloud_support, grid=grid)
        merged_candidates = self._deduplicate_overlapping_candidates(merged_candidates)
        overlap_stats = getattr(self, '_last_overlap_cleanup_stats', {}) or {}
        self.last_segmentation_stats = {
            'method': _method,
            'resolution_m': resolution,
            'skeleton_pixels': _skel_px,
            'graph_branches': int(_cstats.get('branches', 0)),
            'door_candidates': len(critical_points),
            'doorway_vlm': dict(getattr(self, '_last_doorway_vlm_stats', {})),
            'door_cuts': len(validated_cuts),
            'cut_floor_area_m2': float(cut_floor.sum() * resolution**2),
            'restored_door_margin_m2': float(restored.sum() * resolution**2),
            'locked_door_cuts_applied': int(getattr(self, '_last_locked_door_cuts', 0)),
            'wall_door_cuts': dict(wall_door_cuts),
            'cut_validation': dict(_cut_stats),
            'free_component': dict(_free_stats),
            'regions_after_small_merge': len(region_labels),
            'small_label_merge': dict(getattr(
                self, '_last_small_label_merge_stats', {}) or {}),
            'polygon_candidates_before_nested_merge': len(candidates),
            'polygon_candidates_final': len(merged_candidates),
            'candidate_areas_m2': [round(float(item[1]), 3) for item in merged_candidates],
            'overlap_cleanup': dict(overlap_stats),
            'critical_points': dict(_cstats),
            'topology_fill': dict(_fill_stats),
            'cloud_3d': dict(_wall_stats),
            'detected_walls': dict(_detected_stats),
            'wall_gap_repair': {
                'repaired_cells': int(np.count_nonzero(repaired_wall_gaps)),
                'repaired_area_m2': round(
                    int(np.count_nonzero(repaired_wall_gaps)) * resolution ** 2, 6),
                'max_gap_m': float(self._params.get('gvd_wall_gap_max_m', 0.0)),
            },
        }
        return merged_candidates

    def process_grid(self, grid, full_resegment=True, force_resegment=False):
        if grid.header.frame_id and grid.header.frame_id != world_frame():
            self._log('warn', f'Ignoring occupancy grid in {grid.header.frame_id!r}; '
                      f'expected {world_frame()!r}')
            return
        with self._lock:
            self.last_grid = grid
            self._consume_sensor_state()
            self.last_robot_xy = self._robot_pose()
            self.current_room_id = self._room_at(self.last_robot_xy)
            if not full_resegment:
                return
            grid_data = np.asarray(grid.data, dtype=np.int16)
            grid_signature = (int(grid.info.width), int(grid.info.height),
                              float(grid.info.resolution),
                              float(grid.info.origin.position.x),
                              float(grid.info.origin.position.y),
                              float(grid.info.origin.position.z),
                              self._yaw(grid.info.origin.orientation),
                              hash(grid_data.tobytes()))
            if (not force_resegment and self._pending_partition is None and
                    self._last_grid_signature is not None):
                if grid_signature == self._last_grid_signature:
                    return
                if (self._last_grid_data is not None and
                        grid_signature[:-1] == self._last_grid_signature[:-1] and
                        self._last_grid_data.shape == grid_data.shape):
                    changed = np.flatnonzero(grid_data != self._last_grid_data)
                    if changed.size:
                        max_cells = int(self._params.get(
                            'room_resegment_local_change_max_cells', 0))
                        max_fraction = float(self._params.get(
                            'room_resegment_local_change_max_bbox_fraction', 0.0))
                        if max_cells > 0 and max_fraction > 0.0:
                            ys, xs = np.unravel_index(
                                changed, (int(grid.info.height), int(grid.info.width)))
                            bbox_area = ((int(xs.max()) - int(xs.min()) + 1) *
                                         (int(ys.max()) - int(ys.min()) + 1))
                            total_area = max(1, int(grid.info.width) * int(grid.info.height))
                            if (changed.size <= max_cells and
                                    bbox_area / total_area <= max_fraction):
                                # Compare future changes with the last segmented
                                # map, so incremental updates accumulate.
                                return
            # Windows are detected directly from RGB and do not depend on the
            # presence of GVD doorway candidates.
            self._last_grid_signature = None
            self._schedule_window_vlm()
            if full_resegment:
                candidates = self._segment_regions_gvd(grid)
                held_refinement = {
                    'attempted': False,
                    'applied': False,
                    'reason': 'not_needed',
                }
                active_regions = [region for region in self.regions.values()
                                  if region.misses == 0]
                # Refresh these anchors against the last accepted partition and
                # the current wall/door evidence.  In particular, do not let a
                # transient empty GVD skeleton erase a separator already seen
                # between two rooms.
                self._remember_room_separators(active_regions)
                self.last_segmentation_stats['persistent_room_separators'] = len(
                    self._room_separators)
                # A confirmed doorway remains a hard separator. When the fresh
                # segmentation proposes one polygon across both sides, first try
                # to distribute its observed free-space envelope among the active
                # room seeds. This lets the map grow/change shape without erasing
                # the established room identities or the doorway cut.
                separator_merge_blocked = self._confirmed_doorway_blocks_merge(
                    candidates, active_regions)
                self.last_segmentation_stats['separator_merge_blocked'] = bool(
                    separator_merge_blocked)
                if separator_merge_blocked:
                    held_refinement['attempted'] = True
                    self._last_held_refinement_stats = None
                    refined = self._refine_held_partition(candidates)
                    refinement_stats = getattr(
                        self, '_last_held_refinement_stats', None)
                    if refinement_stats:
                        held_refinement.update(refinement_stats)
                    if refined is candidates:
                        held_refinement['reason'] = 'could_not_build_complete_partition'
                    elif self._confirmed_doorway_blocks_merge(refined, active_regions):
                        held_refinement['reason'] = 'doorway_separation_not_preserved'
                    else:
                        candidates = refined
                        held_refinement.update({
                            'applied': True,
                            'reason': 'preserved_active_room_seeds',
                            'regions': len(refined),
                            'robot_covered': bool(
                                self.last_robot_xy is not None and any(
                                    self._point_in_polygon(item[0], self.last_robot_xy, 0.20)
                                    for item in refined)),
                        })
                # Fast-path only a split made by an actually applied, persistent
                # confirmed-door cut. A confirmed doorway elsewhere in the map
                # must not make unrelated GVD candidates bypass temporal checks.
                strong_split = int(self.last_segmentation_stats.get(
                    'locked_door_cuts_applied', 0)) > 0
                accept, stability = self._stabilize_partition(
                    candidates, strong_split=strong_split)
                if held_refinement['attempted']:
                    stability['held_partition_refinement'] = held_refinement
                self.last_segmentation_stats['stability'] = stability
                if accept:
                    self._update_regions(candidates)
                    self._remember_room_separators([
                        region for region in self.regions.values()
                        if region.misses == 0])
                    self.last_segmentation_stats['persistent_room_separators'] = len(
                        self._room_separators)
                else:
                    if stability['reason'] == 'pending_topology_change':
                        stability['coverage_growth_cells'] = self._grow_held_rooms(grid, active_regions)
                    self._log(
                        'info',
                        'Room partition held: '
                        f"candidate_regions={stability['candidate_regions']} "
                        f"active_regions={stability['active_regions']} "
                        f"confirmations={stability['confirmations']}/"
                        f"{stability['required_confirmations']}")
                # A pending topology change must not leave already-invalid nested
                # active room tracks visible or eligible for object assignment.
                # This validator only retires near-contained duplicates; ordinary
                # partial overlaps still follow the partition stabilizer above.
                self._retire_contained_active_regions()
                if accept:
                    self._update_doorway_room_graph()
                self._assign_detected_walls_to_rooms()
                self.current_room_id = self._room_at(self.last_robot_xy)
                self._publish_geometry(grid)
                self._save_rooms()
                # Failed passes must remain retryable on an unchanged grid.
                self._last_grid_signature = grid_signature
                self._last_grid_data = grid_data.copy()

    @staticmethod
    def _partition_polygons(partition):
        return [item.polygon if isinstance(item, Region) else item[0] for item in partition]

    def _partitions_compatible(self, left, right, threshold=None):
        """One-to-one polygon compatibility for temporal partition hysteresis."""
        left_polys = self._partition_polygons(left)
        right_polys = self._partition_polygons(right)
        if len(left_polys) != len(right_polys):
            return False
        if not left_polys:
            return True
        if threshold is None:
            threshold = float(self._params.get('region_match_iou_min', 0.20))
        else:
            threshold = float(threshold)
        scores = np.asarray([[self._polygon_iou(a, b) for b in right_polys]
                             for a in left_polys], dtype=float)
        valid = scores >= threshold
        weights = np.where(valid, float(len(left_polys) + 1) + scores, 0.0)
        try:
            from scipy.optimize import linear_sum_assignment
            rows, cols = linear_sum_assignment(weights, maximize=True)
        except ImportError:
            pairs = sorted(((int(valid[i, j]), float(scores[i, j]), i, j)
                            for i in range(scores.shape[0])
                            for j in range(scores.shape[1])), reverse=True)
            rows, cols, used_left, used_right = [], [], set(), set()
            for _is_valid, _score, i, j in pairs:
                if i not in used_left and j not in used_right:
                    rows.append(i); cols.append(j)
                    used_left.add(i); used_right.add(j)
        return (len(rows) == len(left_polys) and
                all(valid[i, j] for i, j in zip(rows, cols)))

    def _remember_room_separators(self, active):
        """Remember wall/door separators witnessed between active regions."""
        # Rebuild instead of accumulating by wall-list index: wall indices can
        # change when the detector fuses or expires segments, and stale anchors
        # must not veto a legitimate later merge.
        separators = {}
        self._room_separators = separators
        if len(active) < 2:
            return

        def region_at(point):
            matches = [region for region in active
                       if self._point_in_polygon(region.polygon, point, 0.20)]
            return min(matches, key=lambda region: region.area_m2) if matches else None

        sample_distance = max(0.25, float(self._params.get(
            'detected_wall_thickness_m', 0.06)) * 3.0)
        min_obs = max(1, int(self._params.get('detected_wall_min_observations', 2)))
        min_length = float(self._params.get('detected_wall_min_length_m', 0.50))
        min_confidence = float(self._params.get('detected_wall_min_confidence', 0.0))
        max_rms = float(self._params.get('detected_wall_max_rms_m', 0.05))
        wall_max_age = float(self._params.get('detected_wall_max_age_s', 0.0))
        now = time.time()
        for index, wall in enumerate(getattr(self, '_detected_wall_map', [])):
            if (self._wall_is_expired(wall, now, wall_max_age) or
                    not self._wall_is_verified(wall) or
                    int(wall.get('observations', 1)) < min_obs or
                    float(wall.get('confidence', 1.0)) < min_confidence or
                    float(wall.get('inlier_rms_m', float('inf'))) > max_rms):
                continue
            try:
                p0, p1, direction, length = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                continue
            if length < min_length:
                continue
            normal = np.array([-direction[1], direction[0]])
            left, right = region_at((p0 + p1) * 0.5 - normal * sample_distance), \
                region_at((p0 + p1) * 0.5 + normal * sample_distance)
            if left is None or right is None or left.room_id == right.room_id:
                continue
            separators[f'wall:{index}'] = {
                'left_world': tuple((p0 + p1) * 0.5 - normal * sample_distance),
                'right_world': tuple((p0 + p1) * 0.5 + normal * sample_distance),
                'room_a': left.room_id,
                'room_b': right.room_id,
            }

        for key, item in getattr(self, '_doorway_vlm_state', {}).items():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            theta = float(item.get('theta', 0.0))
            tangent = np.array([math.cos(theta), math.sin(theta)])
            centre = np.asarray(item['world'], dtype=float)
            distance = max(0.25, float(self._params.get(
                'detected_wall_door_endpoint_radius_m', 0.20)) * 1.5)
            left, right = region_at(centre - tangent * distance), region_at(centre + tangent * distance)
            if left is None or right is None or left.room_id == right.room_id:
                continue
            separators[f'door:{key}'] = {
                'left_world': tuple(centre - tangent * distance),
                'right_world': tuple(centre + tangent * distance),
                'room_a': left.room_id,
                'room_b': right.room_id,
            }

    def _confirmed_doorway_blocks_merge(self, candidates, active):
        """Keep candidates from erasing a verified wall or confirmed door split."""
        if not candidates or not active:
            return False
        candidate_polys = self._partition_polygons(candidates)
        active_polys = self._partition_polygons(active)
        active_room_ids = {str(region.room_id) for region in active
                           if region.room_id is not None}
        for separator in getattr(self, '_room_separators', {}).values():
            room_a, room_b = str(separator.get('room_a')), str(separator.get('room_b'))
            if room_a not in active_room_ids or room_b not in active_room_ids:
                continue
            left = np.asarray(separator.get('left_world', ()), dtype=float)
            right = np.asarray(separator.get('right_world', ()), dtype=float)
            if left.shape != (2,) or right.shape != (2,):
                continue
            if any(self._point_in_polygon(polygon, left) and
                   self._point_in_polygon(polygon, right)
                   for polygon in candidate_polys):
                return True

        # Keep the direct state check as a fallback for doorways whose room-side
        # samples could not be assigned when the anchor set was refreshed.
        for item in getattr(self, '_doorway_vlm_state', {}).values():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            world = np.asarray(item['world'], dtype=float)
            theta = float(item.get('theta', 0.0))
            tangent = np.array([math.cos(theta), math.sin(theta)])
            sample_distance = max(0.25, float(self._params.get(
                'detected_wall_door_endpoint_radius_m', 0.20)) * 1.5)
            samples = (world - tangent * sample_distance,
                       world + tangent * sample_distance)
            owners = []
            for sample in samples:
                matches = [index for index, polygon in enumerate(active_polys)
                           if self._point_in_polygon(polygon, sample, 0.20)]
                owners.append(matches[0] if matches else None)
            if (owners[0] is None or owners[1] is None or owners[0] == owners[1]):
                continue
            if any(self._point_in_polygon(polygon, samples[0]) and
                   self._point_in_polygon(polygon, samples[1])
                   for polygon in candidate_polys):
                return True
        return False

    @staticmethod
    def _expand_partition_unambiguously(markers, structural, eligible, radius_px=3):
        """Extend labels only toward a structural boundary, never into ties."""
        markers = np.asarray(markers, dtype=np.int32)
        structural = np.asarray(structural, dtype=bool)
        result = markers.copy()
        labels = [int(label) for label in np.unique(markers) if label > 0]
        if not labels or not np.any(structural):
            return result
        near = cv2.dilate(structural.astype(np.uint8), np.ones(
            (2 * int(radius_px) + 1, 2 * int(radius_px) + 1), np.uint8)) > 0
        empty = (markers == 0) & near & eligible
        if not empty.any():
            return result
        best = np.full(np.count_nonzero(empty), np.inf, dtype=np.float32)
        second = best.copy()
        owners = np.zeros(best.shape, dtype=np.int32)
        for label in labels:
            distance = cv2.distanceTransform(
                (markers != label).astype(np.uint8), cv2.DIST_L2, 3)[empty]
            closer = distance < best
            second = np.minimum(second, np.maximum(best, distance))
            best = np.minimum(best, distance)
            owners[closer] = label
        result[empty] = np.where((best <= radius_px) & (second - best >= 0.75), owners, 0)
        return result

    @staticmethod
    def _grow_without_enclosing_holes(seed, target):
        """Preserve a single outer contour when floor surrounds an obstacle.

        Add a boundary pixel only when its occupied neighbours form one arc.
        Four interleaved passes keep simultaneously changed neighbourhoods
        from sharing an edge or corner.
        """
        bits = np.arange(256)
        transitions = bits ^ (((bits << 1) & 255) | (bits >> 7))
        simple = np.array([int(n).bit_count() == 2 for n in transitions])
        weights = np.array([[1, 2, 4], [128, 0, 8], [64, 32, 16]], np.float32)
        x, y, w, h = cv2.boundingRect(target)
        mask = seed[y:y+h, x:x+w]
        wanted = target[y:y+h, x:x+w]
        while True:
            changed = False
            for row, col in ((0, 0), (1, 1), (0, 1), (1, 0)):
                codes = cv2.filter2D(mask, cv2.CV_16U, weights,
                                     borderType=cv2.BORDER_CONSTANT)[row::2, col::2]
                part = mask[row::2, col::2]
                add = ((wanted[row::2, col::2] > part) & simple[codes] &
                       ((codes & 170) != 0))
                if add.any():
                    part[add] = 1
                    changed = True
            if not changed:
                return seed

    def _grow_held_rooms(self, grid, active):
        """Extend current tracks over connected measured floor within each fresh label."""
        labels = getattr(self, '_growth_labels', None)
        if labels is None or not active:
            return 0
        owners = np.zeros(labels.shape, np.int32)
        footprints = []
        for index, region in enumerate(active, 1):
            points = np.asarray([self._world_to_grid(*p, grid) for p in region.polygon], np.int32)
            footprint = np.zeros(labels.shape, np.uint8)
            cv2.fillPoly(footprint, [points], 1)
            inside = footprint > 0
            owners[inside] = np.where(owners[inside] == 0, index, -1)
            footprints.append(points)
        initial = owners.copy()
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for label in np.unique(labels[labels > 0]):
            x, y, w, h = cv2.boundingRect((labels == label).astype(np.uint8))
            domain = labels[y:y+h, x:x+w] == label
            local = owners[y:y+h, x:x+w]
            wave = np.where(domain & (local > 0), local, 0).astype(np.float64)
            available = domain & (local == 0)
            # Propagate from all room interiors together. Equal-distance
            # arrivals from different rooms leave the disputed cell unassigned.
            while available.any():
                high = cv2.dilate(wave, kernel)
                reached = available & (high > 0)
                if not reached.any():
                    break
                low = cv2.erode(np.where(wave > 0, wave, np.inf), kernel)
                unique = reached & (low == high)
                wave[unique] = high[unique]
                available[reached] = False
            local[domain & (wave > 0)] = wave[domain & (wave > 0)]

        added = 0
        height, width = labels.shape
        for index, (region, points) in enumerate(zip(active, footprints), 1):
            growth = (initial == 0) & (owners == index)
            if not growth.any() or (points < 0).any() or (points >= [width, height]).any():
                continue
            mask = np.zeros(labels.shape, np.uint8)
            cv2.fillPoly(mask, [points], 1)
            seed = mask.copy()
            mask[growth] = 1
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 1:
                continue
            outline = np.zeros_like(mask)
            cv2.drawContours(outline, contours, 0, 1, cv2.FILLED)
            if np.any((outline > 0) & (mask == 0)):
                mask = self._grow_without_enclosing_holes(seed, mask)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                outline.fill(0)
                cv2.drawContours(outline, contours, 0, 1, cv2.FILLED)
                if len(contours) != 1 or np.any(outline != mask):
                    continue
            polygon = [self._grid_to_world(int(x), int(y), grid)
                       for x, y in contours[0].reshape(-1, 2)]
            if self._confirmed_doorway_blocks_merge([(polygon,)], active):
                continue
            region.polygon = polygon
            region.area_m2 = self._polygon_area(polygon)
            region.centroid = self._centroid(polygon)
            self._store_region_geometry(region)
            added += int(np.count_nonzero(growth & (mask > 0)))
        return added

    def _refine_held_partition(self, candidates):
        """Repair only candidates spanning an established separator."""
        active = [region for region in self.regions.values() if region.misses == 0]
        grid = getattr(self, 'last_grid', None)
        if len(active) < 2 or not candidates or grid is None:
            return candidates
        refined = []
        stats = {'refined_candidates': 0, 'unaffected_candidates': 0}
        for candidate in candidates:
            if not self._confirmed_doorway_blocks_merge([candidate], active):
                refined.append(candidate)
                stats['unaffected_candidates'] += 1
                continue
            pieces = self._split_held_candidate(candidate, active, grid)
            if not pieces:
                self._last_held_refinement_stats = stats
                return candidates
            refined.extend(pieces)
            stats['refined_candidates'] += 1
        self._last_held_refinement_stats = stats
        return refined

    def _split_held_candidate(self, candidate, active, grid):
        height, width = int(grid.info.height), int(grid.info.width)
        envelope = np.zeros((height, width), dtype=np.uint8)
        points = [self._world_to_grid(x, y, grid) for x, y in candidate[0]]
        cv2.fillPoly(envelope, [np.asarray(points, dtype=np.int32)], 255)
        resolution = float(grid.info.resolution)
        seed_masks = []
        room_index = {}
        for region in active:
            points = [self._world_to_grid(x, y, grid) for x, y in region.polygon]
            if len(points) < 3:
                continue
            seed = np.zeros_like(envelope)
            cv2.fillPoly(seed, [np.asarray(points, dtype=np.int32)], 255)
            seed[envelope == 0] = 0
            # A shared contour pixel is insufficient evidence of a room interior.
            if not cv2.erode(seed, np.ones((3, 3), np.uint8)).any():
                continue
            room_index[str(region.room_id)] = len(seed_masks)
            seed_masks.append(seed)
        if len(seed_masks) < 2:
            return []
        # Pin a small observed patch on each side of every remembered separator to
        # its existing room. These anchors prevent a nearest-footprint boundary from
        # swallowing the wall-side samples that the hard separator check protects.
        hard_labels = np.zeros((height, width), dtype=np.int32)
        # Separator samples are placed 0.25 m from the wall on each side.
        # A 0.22 m radius made the raster anchors nearly touch at 5 cm
        # resolution; at door corners, overlapping anchors could overwrite
        # one room's seed with its neighbour's label. Keep anchors local to
        # the sampled free-space point.
        anchor_radius = max(1, int(math.ceil(0.08 / max(resolution, 1e-6))))
        for separator in getattr(self, '_room_separators', {}).values():
            for point_key, room_key in (('left_world', 'room_a'),
                                        ('right_world', 'room_b')):
                index = room_index.get(str(separator.get(room_key)))
                point = separator.get(point_key)
                if index is None or point is None:
                    continue
                q = self._world_to_grid(float(point[0]), float(point[1]), grid)
                if (q is None or not (0 <= q[0] < width and 0 <= q[1] < height) or
                        envelope[q[1], q[0]] == 0):
                    continue
                anchor = np.zeros((height, width), dtype=np.uint8)
                cv2.circle(anchor, q, anchor_radius, 255, -1)
                anchor[envelope == 0] = 0
                anchor_pixels = anchor > 0
                if np.any(anchor_pixels & (hard_labels > 0) & (hard_labels != index + 1)):
                    return []
                if not np.any(anchor_pixels):
                    continue
                seed_masks[index][anchor > 0] = 255
                hard_labels[anchor_pixels] = index + 1

        distances = []
        for seed in seed_masks:
            distances.append(cv2.distanceTransform(
                (seed == 0).astype(np.uint8), cv2.DIST_L2, 5))
        labels = np.argmin(np.stack(distances, axis=0), axis=0).astype(np.int32) + 1
        labels[envelope == 0] = 0
        labels[hard_labels > 0] = hard_labels[hard_labels > 0]

        refined = []
        for index in range(1, len(seed_masks) + 1):
            mask = (labels == index).astype(np.uint8) * 255
            if cv2.countNonZero(mask) == 0:
                continue
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea, default=None)
            if contour is None:
                continue
            polygon = [self._grid_to_world(int(x), int(y), grid)
                       for x, y in cv2.approxPolyDP(
                           contour, max(1.0, float(self._params.get(
                               'poly_approx_epsilon_m', 0.08)) / resolution), True
                       ).reshape(-1, 2)]
            area = self._polygon_area(polygon)
            if len(polygon) >= 3 and area > 0.0:
                refined.append((polygon, area, self._centroid(polygon), False))
        return refined if len(refined) == len(seed_masks) else []

    def _stabilize_partition(self, candidates, strong_split=False):
        """Require repeated evidence before replacing the active room topology.

        Split and merge errors are not equivalent.  A false split is reversible;
        a false merge collapses two room identities and reassigns their objects.
        Merges therefore need a longer, separately configurable confirmation run.
        An empty extraction is treated as sensor/SLAM failure once a valid
        partition exists and can never erase all rooms.
        """
        active = [region for region in self.regions.values() if region.misses == 0]
        default_required = max(1, int(self._params.get(
            'room_partition_change_confirmations', 1)))
        change_kind = ('merge' if len(candidates) < len(active) else
                       'split' if len(candidates) > len(active) else
                       'reshape')
        # A confirmed doorway is stronger evidence than the raw count of contour
        # candidates. Polygon cleanup can remove a small/duplicate region in the
        # same update that applies the doorway cut, making a real split look like
        # a merge (e.g. 5 active regions -> 4 candidates). Do not let the merge
        # hysteresis or merge blocker discard that confirmed topological change.
        if strong_split:
            required = 1
        elif change_kind == 'merge':
            required = max(1, int(self._params.get(
                'room_merge_change_confirmations', default_required)))
        elif change_kind == 'split':
            required = (1 if strong_split else max(1, int(self._params.get(
                'room_split_change_confirmations', default_required))))
        else:
            required = default_required
        stable_iou = float(self._params.get(
            'room_partition_stable_iou_min',
            self._params.get('region_match_iou_min', 0.20)))
        base = {
            'candidate_regions': len(candidates),
            'active_regions': len(active),
            'required_confirmations': required,
            'change_kind': change_kind,
        }
        # Area retention is independent of the region count.  A fragmented or
        # partial extraction can contain more polygons than the previous
        # partition while still covering only a small fraction of it; accepting
        # that result would erase the valid active rooms.
        if active and candidates:
            active_area = sum(float(region.area_m2) for region in active)
            candidate_area = sum(float(item[1]) for item in candidates)
            retention = candidate_area / max(active_area, 1e-6)
            minimum_retention = float(self._params.get(
                'room_partition_min_area_retention_ratio', 0.75))
            if retention < minimum_retention:
                self._pending_partition = None
                self._pending_partition_count = 0
                return False, {**base, 'accepted': False, 'confirmations': 0,
                               'reason': 'partial_partition_held',
                               'area_retention': round(retention, 3),
                               'minimum_area_retention': minimum_retention}
        # A separator is a hard topological invariant.  It must also win when
        # the caller labels the new proposal as a strong split: that flag only
        # shortens split confirmation and must never authorize a merge across a
        # confirmed door or wall.
        if self._confirmed_doorway_blocks_merge(candidates, active):
            self._pending_partition = None
            self._pending_partition_count = 0
            return False, {**base, 'accepted': False, 'confirmations': 0,
                           'reason': 'confirmed_doorway_merge_blocked'}
        if (active and not candidates and
                bool(self._params.get('room_hold_empty_partition', True))):
            self._pending_partition = None
            self._pending_partition_count = 0
            return False, {**base, 'accepted': False, 'confirmations': 0,
                           'reason': 'empty_partition_held'}
        # Bootstrap is immediate.  A genuinely small contour refinement is also
        # immediate; a larger geometry change, split, or merge is debounced.
        if not active or self._partitions_compatible(candidates, active, stable_iou):
            self._pending_partition = None
            self._pending_partition_count = 0
            return True, {**base, 'accepted': True, 'confirmations': 0,
                          'reason': 'bootstrap' if not active else 'compatible_update'}

        if (self._pending_partition is not None and
                self._partitions_compatible(candidates, self._pending_partition,
                                             stable_iou)):
            self._pending_partition_count += 1
        else:
            self._pending_partition_count = 1
        self._pending_partition = candidates
        if self._pending_partition_count >= required:
            confirmations = self._pending_partition_count
            self._pending_partition = None
            self._pending_partition_count = 0
            return True, {**base, 'accepted': True, 'confirmations': confirmations,
                          'reason': 'confirmed_topology_change'}
        return False, {**base, 'accepted': False,
                       'confirmations': self._pending_partition_count,
                       'reason': 'pending_topology_change'}

    def _slow_map_callback(self, msg):
        try:
            self.process_grid(msg, True)
        except Exception as exc:
            output_dir = (os.environ.get('GRAPH_API_OUTPUT_DIR')
                          or os.environ.get('LOST3DSG_OUTPUT_DIR')
                          or os.path.join(PROJECT_ROOT, 'output'))
            try:
                os.makedirs(output_dir, exist_ok=True)
                with open(os.path.join(output_dir, 'room_manager_crash.log'),
                          'a', encoding='utf-8') as stream:
                    stream.write(f'map callback failed: {type(exc).__name__}: {exc}\n')
                    stream.write(traceback.format_exc())
                    stream.write('\n')
            except Exception:
                pass
            raise

    # ------------------------------------------------------------------
    # Region management and compatibility API
    # ------------------------------------------------------------------

    def init_room_node(self, room_id):
        if room_id is None:
            return None
        room_id = str(room_id)
        if room_id not in self.scene_graph:
            self.scene_graph[room_id] = {
                'room_id': room_id, 'region_id': None,
                'semantic_label': 'UnknownRoom', 'description': '',
                'objects': [], 'polygon': [], 'area_m2': 0.0,
                'centroid': [], 'walls': [], 'wall_segments': [], 'detected_walls': [],
                'confirmed': False, 'boundaries': {}, 'last_seen': time.time(),
                'currently_detected': True,
                # GA-185: whether the region backing this room is currently detected. A
                # retired room stays in the registry and stays referenceable; it is simply
                # not the robot's current room any more.
                'active': True, 'retired_at': None,
            }
        return self.scene_graph[room_id]

    def _new_room_id(self):
        room_id = f'room_{self.room_counter}'
        self.room_counter += 1
        return room_id

    def _store_region_geometry(self, region):
        room = self.init_room_node(region.room_id)
        room.update({
            'region_id': region.region_id, 'polygon': list(region.polygon),
            'area_m2': float(region.area_m2), 'centroid': list(region.centroid),
            'walls': self._polygon_edges(region.polygon),
            'wall_segments': self._polygon_edges(region.polygon),
            'confirmed': region.area_m2 >= self._params['min_room_area_m2'],
            'last_seen': region.last_seen,
        })

    def _update_regions(self, candidates):
        now = time.time()
        updated = {}
        observed_room_ids = set()
        old = list(self.regions.values())
        used = set()
        overlap_retired_regions = 0
        candidate_to_previous = {}
        if candidates and old:
            scores = np.asarray([[self._polygon_iou(item[0], previous.polygon)
                                  for previous in old] for item in candidates], dtype=float)
            distances = np.asarray([[float(np.linalg.norm(
                np.asarray(item[2], dtype=float) -
                np.asarray(previous.centroid, dtype=float)))
                for previous in old] for item in candidates], dtype=float)
            valid = ((scores >= float(self._params['region_match_iou_min'])) &
                     (distances <= float(self._params['region_match_distance_m'])))
            # Maximize the number of valid identity matches first, then total IoU.
            # Greedy per-candidate matching can swap room IDs when two polygons
            # overlap similarly after a split, merge, or contour correction.
            bonus = float(min(scores.shape) + 1)
            weights = np.where(valid, bonus + scores, 0.0)
            try:
                from scipy.optimize import linear_sum_assignment
                rows, cols = linear_sum_assignment(weights, maximize=True)
            except ImportError:
                pairs = sorted(((float(scores[i, j]), -float(distances[i, j]), i, j)
                                for i in range(scores.shape[0])
                                for j in range(scores.shape[1]) if valid[i, j]),
                               reverse=True)
                rows, cols, used_rows, used_cols = [], [], set(), set()
                for _score, _distance, i, j in pairs:
                    if i not in used_rows and j not in used_cols:
                        rows.append(i); cols.append(j)
                        used_rows.add(i); used_cols.add(j)
            candidate_to_previous = {
                int(i): int(j) for i, j in zip(rows, cols) if valid[i, j]
            }

        for candidate_index, (polygon, area, centroid, _) in enumerate(candidates):
            best_index = candidate_to_previous.get(candidate_index)
            best = old[best_index] if best_index is not None else None
            if best is None:
                region_id = f'region_{self.region_counter}'
                self.region_counter += 1
                best = Region(region_id, polygon, area, centroid)
                best.room_id = self._new_room_id()
                self.init_room_node(best.room_id)
            else:
                used.add(best_index)
                best.polygon, best.area_m2, best.centroid = polygon, area, centroid
                best.misses = 0
            best.last_seen = now
            updated[best.region_id] = best
            observed_room_ids.add(best.room_id)
            self._store_region_geometry(best)
        for i, previous in enumerate(old):
            if i not in used and previous.region_id not in updated:
                # Candidate partition changes are accepted only after the topology
                # stabilizer approves them. Once accepted, however, an unmatched old
                # region that substantially overlaps a currently observed region is
                # a stale track, not a room to keep alive for the miss grace period.
                # Keeping it active made the BEV and room_at_bbox expose nested rooms
                # even after the new partition had replaced them.
                overlap_threshold = self._params.get(
                    'room_stale_overlap_retire_ratio', 0.50)
                overlaps_current = any(
                    current.misses == 0 and
                    self._polygon_overlap_ratio(previous.polygon, current.polygon)
                    >= overlap_threshold
                    for current in updated.values())
                if overlaps_current:
                    previous.misses = self._params['max_region_misses'] + 1
                    overlap_retired_regions += 1
                    continue
                previous.misses += 1
                if previous.misses <= self._params['max_region_misses']:
                    updated[previous.region_id] = previous
        self.regions = updated

        observed_rooms = [self.scene_graph[rid] for rid in observed_room_ids]
        retained_room_ids = {region.room_id for region in updated.values()}
        stale_rooms_retired = 0
        for room_id in list(self.scene_graph.keys()):
            if room_id in observed_room_ids:
                self.scene_graph[room_id]['active'] = True
                self.scene_graph[room_id]['currently_detected'] = True
                self.scene_graph[room_id]['retired_at'] = None
                continue
            room = self.scene_graph[room_id]
            if room_id in retained_room_ids:
                # A valid previous region may be absent from this partial map
                # update but is still held in ``self.regions`` by the miss
                # hysteresis above. Keep it active and publish its last known
                # geometry until the configured miss budget is exhausted.
                room['active'] = True
                room['currently_detected'] = False
                continue
            room['currently_detected'] = False
            # The occupancy grid is global: an accepted re-segmentation describes
            # the current partition of the mapped floor, not only the robot's local
            # view. Keeping old unmatched regions active caused stale bed-sized
            # rooms and overlapping room IDs to survive indefinitely in room.json.
            # Preserve them in the registry for history, but never expose them as
            # current geometry or use them as assignment fallbacks.
            was_active = bool(room.get('active', True))
            room['active'] = False
            room['retired_at'] = time.time() if was_active else room.get('retired_at')
            stale_rooms_retired += int(was_active)
            if was_active and self.current_room_id == room_id:
                self.current_room_id = None

        self.last_segmentation_stats['stale_rooms_retired'] = stale_rooms_retired
        self.last_segmentation_stats['stale_regions_retired_for_overlap'] = (
            overlap_retired_regions)

        return list(updated.values())

    def _retire_contained_active_regions(self):
        """Remove impossible nested room tracks, including while topology is pending.

        The candidate cleanup runs before temporal matching, but a previous room
        can remain in ``self.regions`` during the miss grace period or while a new
        partition awaits confirmation. A same-floor room partition cannot contain
        another room polygon, so retire the weaker member of a pair when one covers
        at least 90% of the smaller polygon.
        """
        regions = list(self.regions.values())
        retire = {}
        overlap_threshold = float(self._params.get(
            'room_stale_overlap_retire_ratio', 0.50))
        for index, left in enumerate(regions):
            if left.region_id in retire:
                continue
            for right in regions[index + 1:]:
                if right.region_id in retire:
                    continue
                if self._doorway_separates_polygons(left.polygon, right.polygon):
                    continue
                coverage = self._polygon_overlap_ratio(left.polygon, right.polygon)
                if coverage < 0.90:
                    continue

                # Prefer the freshly observed track. If both have the same
                # freshness, keep the larger containing region; stable ID order
                # resolves exact duplicates deterministically.
                left_rank = (left.misses == 0, float(left.area_m2), str(left.region_id))
                right_rank = (right.misses == 0, float(right.area_m2), str(right.region_id))
                loser = right if left_rank >= right_rank else left
                winner = left if loser is right else right
                retire[loser.region_id] = {
                    'room_id': loser.room_id,
                    'contained_by_room_id': winner.room_id,
                    'coverage': round(float(coverage), 3),
                }

        for region_id, detail in retire.items():
            self.regions.pop(region_id, None)
            room = self.scene_graph.get(str(detail['room_id']))
            if room is not None:
                was_active = bool(room.get('active', True))
                room['active'] = False
                room['currently_detected'] = False
                room['retired_at'] = time.time() if was_active else room.get('retired_at')

        self.last_segmentation_stats['active_nested_cleanup'] = {
            'checked_regions': len(regions),
            'retired_regions': len(retire),
            'retired': list(retire.values()),
        }
        return len(retire)

    def _update_doorway_room_graph(self):
        """Associate confirmed doorways with the two room regions they connect."""
        graph = dict(getattr(self, '_doorway_room_edges', {}))
        active = [region for region in self.regions.values() if region.misses == 0]
        sample_distance = max(0.25, float(self._params.get(
            'detected_wall_door_endpoint_radius_m', 0.20)) * 1.5)
        for key, item in getattr(self, '_doorway_vlm_state', {}).items():
            if (item.get('status') != 'confirmed' or not item.get('cuttable') or
                    item.get('world') is None):
                continue
            centre = np.asarray(item['world'], dtype=float)
            theta = float(item.get('theta', 0.0))
            tangent = np.array([math.cos(theta), math.sin(theta)])
            samples = (centre - sample_distance * tangent,
                       centre + sample_distance * tangent)
            owners = []
            for sample in samples:
                matches = [region.room_id for region in active
                           if self._point_in_polygon(region.polygon, sample, 0.20)]
                owners.append(matches[0] if matches else None)
            previous_edge = graph.get(key, {})
            if owners[0] is None or owners[1] is None or owners[0] == owners[1]:
                # Loop closures or a large contour change can move the doorway
                # sample just outside a polygon. Re-identify the old endpoint
                # rooms geometrically before giving up the topological edge.
                snapshots = (previous_edge.get('room_a_polygon'),
                              previous_edge.get('room_b_polygon'))
                recovered = []
                for snapshot in snapshots:
                    if not snapshot:
                        recovered.append(None)
                        continue
                    best_region, best_score = None, 0.0
                    old_centroid = np.asarray(self._centroid(snapshot), dtype=float)
                    old_area = max(self._polygon_area(snapshot), 1e-6)
                    for region in active:
                        score = self._polygon_iou(snapshot, region.polygon)
                        distance = float(np.linalg.norm(
                            old_centroid - np.asarray(region.centroid, dtype=float)))
                        area_ratio = min(old_area, float(region.area_m2)) / max(
                            old_area, float(region.area_m2), 1e-6)
                        combined = score + 0.15 * area_ratio if distance <= float(
                            self._params.get('region_match_distance_m', 3.0)) else 0.0
                        if combined > best_score:
                            best_region, best_score = region, combined
                    recovered.append(best_region.room_id if best_region is not None else None)
                if owners[0] is None:
                    owners[0] = recovered[0]
                if owners[1] is None:
                    owners[1] = recovered[1]
            if owners[0] is None or owners[1] is None or owners[0] == owners[1]:
                # Never keep presenting a stale edge as a valid room connection.
                # The doorway remains confirmed and protected, but its endpoints
                # are unresolved until the current partition exposes two distinct
                # regions again.
                graph[key] = {
                    **previous_edge,
                    'element_id': self._structural_element_id('door', key),
                    'doorway_key': key,
                    'room_a': None,
                    'room_b': None,
                    'resolved': False,
                    'structural_element_id': self._structural_element_id('door', key),
                    'permanent': bool(item.get('permanent_confirmed', True)),
                    'updated_at': time.time(),
                }
                continue
            if owners[0] is not None and owners[1] is not None and owners[0] != owners[1]:
                graph[key] = {
                    'element_id': self._structural_element_id('door', key),
                    'doorway_key': key,
                    'room_a': owners[0], 'room_b': owners[1],
                    'resolved': True,
                    'room_a_polygon': self._json_safe(next(
                        (region.polygon for region in active if region.room_id == owners[0]),
                        previous_edge.get('room_a_polygon', []))),
                    'room_b_polygon': self._json_safe(next(
                        (region.polygon for region in active if region.room_id == owners[1]),
                        previous_edge.get('room_b_polygon', []))),
                    'structural_element_id': self._structural_element_id('door', key),
                    'permanent': bool(item.get('permanent_confirmed', True)),
                    'updated_at': time.time(),
                }
        self._doorway_room_edges = graph
        for room in self.scene_graph.values():
            room['doorways'] = []
        for edge in graph.values():
            element_id = edge.get('structural_element_id')
            for room_id in (edge.get('room_a'), edge.get('room_b')):
                if element_id and room_id in self.scene_graph:
                    self.scene_graph[room_id].setdefault('doorways', []).append(element_id)
        self.last_segmentation_stats['doorway_room_edges'] = self._json_safe(graph)
        return graph

    def _structural_element_id(self, kind, key):
        """Return a stable ID for one detected architectural element."""
        if not hasattr(self, '_structural_element_ids'):
            self._structural_element_ids = {}
        if not hasattr(self, '_next_structural_element_id'):
            self._next_structural_element_id = {'door': 0, 'window': 0}
        token = f'{kind}:{key}'
        element_id = self._structural_element_ids.get(token)
        if element_id is None:
            index = int(self._next_structural_element_id.get(kind, 0))
            element_id = f'{kind}_{index}'
            self._next_structural_element_id[kind] = index + 1
            self._structural_element_ids[token] = element_id
        return element_id

    def _assign_window_element_id(self, item, previous):
        """Keep a window ID when consecutive VLM boxes overlap."""
        best, best_iou = None, 0.0
        for old in previous or []:
            try:
                ax0, ay0, ax1, ay1 = old['bbox']
                bx0, by0, bx1, by1 = item['bbox']
                inter = max(0.0, min(ax1, bx1) - max(ax0, bx0)) * max(
                    0.0, min(ay1, by1) - max(ay0, by0))
                union = ((ax1-ax0)*(ay1-ay0) + (bx1-bx0)*(by1-by0) - inter)
                iou = inter / union if union > 0.0 else 0.0
            except (KeyError, TypeError, ValueError):
                continue
            if iou > best_iou and old.get('element_id'):
                best, best_iou = old['element_id'], iou
        if best_iou >= 0.25:
            item['element_id'] = best
        else:
            item['element_id'] = self._structural_element_id(
                'window', tuple(round(float(v), 1) for v in item['bbox']))

    def _save_structural_elements(self, output_dir):
        elements = []
        for key, item in getattr(self, '_doorway_vlm_state', {}).items():
            if item.get('status') != 'confirmed':
                continue
            element_id = item.get('element_id') or self._structural_element_id('door', key)
            elements.append({
                'id': element_id,
                'type': 'door' if item.get('type') != 'window' else 'window',
                'bbox': item.get('bbox', []),
                'bbox_3d': item.get('bbox_3d'),
                'world': item.get('world'),
                'theta': item.get('theta'),
                'confidence': item.get('confidence'),
                'status': item.get('status'),
                'source': 'doorway_vlm',
            })
        for item in getattr(self, '_window_vlm_state', []):
            if not item.get('element_id'):
                continue
            elements.append({
                'id': item['element_id'], 'type': 'window',
                'bbox': item.get('bbox', []), 'bbox_3d': item.get('bbox_3d'),
                'confidence': item.get('confidence'), 'status': 'confirmed',
                'source': 'window_vlm',
            })
        payload = {'updated_at': time.time(), 'elements': self._json_safe(elements),
                   'doors': [e for e in elements if e['type'] == 'door'],
                   'windows': [e for e in elements if e['type'] == 'window']}
        path = os.path.join(output_dir, 'structural_elements.json')
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as stream:
            json.dump(self._json_safe(payload), stream, indent=2,
                      ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)

    def _save_walls(self, output_dir):
        """Persist the accumulated measured wall segments independently."""
        thickness = float(self._params.get('detected_wall_thickness_m', 0.06))
        wall_rows = []
        for wall in getattr(self, '_detected_wall_map', []):
            row = dict(wall)
            row.setdefault('thickness_m', thickness)
            wall_rows.append(row)
        walls = self._json_safe(wall_rows)
        payload = {
            'updated_at': time.time(),
            'count': len(walls),
            'walls': walls,
        }
        path = os.path.join(output_dir, 'walls.json')
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)

    def _room_at(self, xy):
        if xy is None:
            return None
        tolerance = self._params['room_assignment_tolerance_m']
        matches = [
            r for r in self.regions.values()
            if r.misses == 0 and self._point_in_polygon(r.polygon, xy, tolerance)
        ]
        if matches:
            return min(matches, key=lambda r: r.area_m2).room_id
        historical = [room for room in self.scene_graph.values()
                      if room.get('active', True) and
                      self._point_in_polygon(room.get('polygon', []), xy, tolerance)]
        return (min(historical, key=lambda room: float(room.get('area_m2', float('inf'))))
                .get('room_id')) if historical else None

    def _nearest_room(self, xy):
        # FIX: the guard used to return bare None while every other path
        # returns a (room_id, distance) tuple — callers unpack the result, so
        # the first query before any room existed crashed the node.
        if xy is None or not self.regions:
            return None, float('inf')
        best_room = None
        best_distance = float('inf')
        for region in self.regions.values():
            poly = region.polygon
            if not poly:
                continue
            distance = abs(cv2.pointPolygonTest(
                np.asarray(poly, dtype=np.float32),
                (float(xy[0]), float(xy[1])),
                True,
            ))
            if distance < best_distance:
                best_distance = distance
                best_room = region.room_id
        return best_room, best_distance

    @staticmethod
    def _object_label_key(label):
        return str(label).strip().lower()

    @staticmethod
    def _vlm_room_label(label):
        return str(label).split('#', 1)[0].strip().lower().replace(" ", "_")

    def _effective_room_id(self):
        """The room objects are actually filed under. (GA-350, from GRAPH-API 3a5a818.)

        `current_room_id` is None whenever the robot is not inside a GVD region polygon
        (no map yet, or standing in a doorway). Objects meanwhile fall back to
        rooms.default_room_id (object_services), so returning None here would leave every
        admitted object in a room the room-frame seam never looked at.
        """
        if self.current_room_id is not None:
            return self.current_room_id
        from config import CFG
        return CFG["rooms"]["default_room_id"] or None

    def update_current_room_semantics(self, persistent_objects):
        if self.current_room_id is None:
            return
        room = self.init_room_node(self.current_room_id)
        labels = list(room.get('objects', []) or [])
        for obj in persistent_objects or []:
            if isinstance(obj, dict):
                room_id = obj.get('room_id', self.current_room_id)
                label = obj.get('label', 'unknown')
            else:
                room_id = getattr(obj, 'room_id', self.current_room_id)
                label = getattr(obj, 'label', 'unknown')
            if room_id == self.current_room_id:
                label = str(label).strip()
                if label and all(self._object_label_key(label) != self._object_label_key(existing)
                                 for existing in labels):
                    labels.append(label)
        room['objects'] = sorted(labels)
        room['last_seen'] = time.time()
        if labels:
            encoded_image = self._current_room_frame_base64(self.current_room_id)
            evidence = [self._vlm_room_label(label) for label in labels]
            self._schedule_room_semantics(
                self.current_room_id, evidence, encoded_image=encoded_image)
        self._save_rooms()

    def update_all_rooms_semantics(self, persistent_objects):
        by_room = {}
        for obj in persistent_objects or []:
            if isinstance(obj, dict):
                room_id = obj.get('room_id')
                label = obj.get('label', 'unknown')
            else:
                room_id = getattr(obj, 'room_id', None)
                label = getattr(obj, 'label', 'unknown')
            if room_id is None:
                continue
            label = str(label).strip()
            if not label:
                continue
            by_room.setdefault(room_id, set()).add(label)

        now = time.time()
        for room_id, labels in by_room.items():
            room = self.init_room_node(room_id)
            merged_labels = set(room.get('objects', []) or [])
            merged_labels.update(labels)
            room['objects'] = sorted(merged_labels)
            room['last_seen'] = now
            if merged_labels:
                evidence = sorted(self._vlm_room_label(label) for label in merged_labels)
                previous_evidence = room.get('_semantic_evidence')
                semantic = str(room.get('semantic_label', '')).strip().lower()
                already_labelled = semantic not in ('', 'unknownroom', 'unknown_room')
                last_attempt = float(room.get('_semantic_last_attempt', 0.0) or 0.0)
                if evidence == previous_evidence and (
                        already_labelled or now-last_attempt < 30.0):
                    continue
                room['_semantic_last_attempt'] = now
                self._schedule_room_semantics(room_id, evidence)
        self._save_rooms()

    def _schedule_room_semantics(self, room_id, evidence, encoded_image=None):
        """Run room VLM off the perception callback and reject stale results."""
        if room_id is None or not evidence:
            return
        key = str(room_id)
        evidence = tuple(sorted(str(item) for item in evidence))
        pending = self._room_vlm_pending.get(key)
        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: One request per room in flight. A newer object list waits for the running answer (the next
        #         semantics update re-asks with it), instead of queueing one more ~20 s VLM call per change.
        # *****
        if pending is not None:
            return
        self._room_vlm_pending[key] = (evidence, time.time())
        future = self._room_vlm_executor.submit(
            self.ask_vlm_room_info, list(evidence), encoded_image)
        future.add_done_callback(
            lambda completed: self._on_room_semantics_done(
                key, evidence, completed))

    def _on_room_semantics_done(self, room_id, evidence, future):
        try:
            semantic_name, description = future.result()
            with self._lock:
                room = self.scene_graph.get(str(room_id))
                current_evidence = tuple(sorted(
                    self._vlm_room_label(label)
                    for label in (room or {}).get('objects', []) or []))
                # *****
                # Date: 2026-11-25
                # Editor: WangZX
                # Remark: Accept an answer whose objects are still (mostly) in the room. Requiring the object list
                #         to be identical discarded nearly every answer: the room VLM takes ~23 s while objects are
                #         added every few seconds, so all rooms but the first stayed UnknownRoom (run
                #         20261125_112744). The answer is stale only when under half of the objects it was asked
                #         about are still filed under this room.
                # *****
                if room is None or not self._room_evidence_current(evidence, current_evidence):
                    return
                if semantic_name:
                    room['semantic_label'] = semantic_name
                if description:
                    room['description'] = description
                if str(semantic_name).strip().lower() not in (
                        '', 'unknownroom', 'unknown_room'):
                    room['_semantic_evidence'] = list(evidence)
                self._save_rooms()
        except Exception as exc:
            self._log('warn', f'Room VLM failed for {room_id}: {exc}')
        finally:
            pending = self._room_vlm_pending.get(str(room_id))
            if pending is not None and pending[0] == evidence:
                self._room_vlm_pending.pop(str(room_id), None)

    @staticmethod
    def _room_evidence_current(asked, current):
        """True when at least half of the object labels a room answer was based on are still in the room."""
        asked, current = set(asked or ()), set(current or ())
        if not asked:
            return False
        return len(asked & current) * 2 >= len(asked)

    def _current_room_frame_base64(self, room_id):
        """Return only the newest image captured while this exact room was current."""
        if room_id is None or self._room_frame_provider is None:
            return None
        try:
            frames = self._room_frame_provider(str(room_id)) or []
            if not frames:
                return None
            path = frames[-1].get('path') if isinstance(frames[-1], dict) else None
            if not path or not os.path.isfile(path):
                return None
            with open(path, 'rb') as image_file:
                return base64.b64encode(image_file.read()).decode('ascii')
        except Exception as exc:
            self._log('warn', f'Room frame unavailable for {room_id}: {exc}')
            return None

    def update_current_room_geometry(self, room_id, bbox):
        room_id = room_id or self.current_room_id
        if room_id is None or not bbox:
            return
        room = self.init_room_node(room_id)
        room.setdefault('boundaries', {}).update(bbox)
        room['last_seen'] = time.time()

    update_room_geometry = update_current_room_geometry


    def ask_vlm_room_info(self, room_objects_labels, encoded_image=None):
        """
        Asks the VLM for the room's name and description.
        Supporta sia testo che immagini codificate in Base64.
        """
        if not room_objects_labels:
            return "Unknown_Room", "Stanza senza oggetti rilevanti."

        labels_str = ", ".join(set(room_objects_labels))

        try:
            from config import CFG
            from cv_utils import vlm_call

            text_prompt = (
                f"Analyze these relevant objects: {labels_str}.\n"
                "Identify the room type and describe it.\n"
                "ONLY answer in JSON format: "
                "{\"label\": \"name\", \"description\": \"description\"}. "
                "In the \"label\" field you have to specify one specific room type, "
                "it can't just be something generic like \"room type\""
            )

            raw_content = (vlm_call(
                text_prompt,
                encoded_image=encoded_image,
                timeout=CFG["vlm"]["timeout"],
                request_kind="room_semantics",
            ) or "").strip()
            clean_json = re.sub(r'^```json\s*|```$', '', raw_content, flags=re.MULTILINE).strip()
            data = json.loads(clean_json)
            semantic = str(data.get("label", "Unknown_Room")).strip() or "Unknown_Room"
            desc = str(data.get("description", "")).strip()
            return semantic, desc
        except Exception as e:
            print(f"[VLM ERROR] Fallimento chiamata: {e}")
            return "Unknown_Room", f"Errore: {e}"

    def save_room_to_json(self, room_id, label, description, objects, walls):
        room = self.init_room_node(room_id)
        room["semantic_label"] = label or "Unknown_Room"
        room["description"] = description or ""
        if objects is not None:
            room["objects"] = list(objects)
        if walls is not None:
            room["walls"] = walls
        room["last_seen"] = time.time()
        self._save_rooms(force=True)

    def room_at_bbox(self, bbox):
        """Which room this box is geometrically in, or None when geometry cannot say.

        GA-28 / GA-25: `assign_room_by_geometry` answers `self.current_room_id` — the
        ROBOT's room — when there is no bbox, no room polygon within tolerance, or no
        room at all, and it returns it in the same type as a geometric answer. A caller
        cannot tell "this object is in room 3" from "I do not know, and the robot is in
        room 3". A same-room gate built on that reads two objects in different rooms as
        the same room precisely when the map is least able to separate them.

        This is the honest query. `assign_room_by_geometry` keeps its behaviour and is
        now the one place that applies the fallback, so the two cannot drift.
        """
        if not bbox:
            return None
        candidates = [
            ((bbox['x_min'] + bbox['x_max']) / 2.0, (bbox['y_min'] + bbox['y_max']) / 2.0),
            (bbox['x_min'], bbox['y_min']),
            (bbox['x_min'], bbox['y_max']),
            (bbox['x_max'], bbox['y_min']),
            (bbox['x_max'], bbox['y_max']),
        ]

        for point in candidates:
            room_id = self._room_at(point)
            if room_id is not None:
                return room_id

        nearest = None
        nearest_dist = float('inf')
        for point in candidates:
            room_id, dist = self._nearest_room(point)
            if room_id is not None and dist < nearest_dist:
                nearest = room_id
                nearest_dist = dist

        if nearest is not None and nearest_dist <= float(self._params['room_nearest_fallback_m']):
            return nearest
        return None

    def reassign_objects_by_geometry(self, objects):
        """Re-file objects whose geometric room no longer matches their stored `room_id`.

        GA-28c: this had ONE call site (`object_manager_6.reassign_objects_to_rooms`, run
        after a map resegmentation) and NO definition anywhere in the tree, so the whole
        path raised AttributeError the first time a resegmentation happened.

        Returns ``[(obj, old_room, new_room), ...]`` for the objects that moved, which is
        the shape the caller already unpacks.

        Geometry only. `room_at_bbox` returns None when it cannot say, and an object is
        LEFT WHERE IT IS in that case -- a resegmentation that cannot place an object is
        not evidence the object went anywhere. Using `assign_room_by_geometry` here would
        re-file every unplaceable object into whichever room the robot happens to occupy,
        which is exactly the fallback-as-fact defect GA-28b names.
        """
        changed = []
        for obj in objects or []:
            bbox = getattr(obj, "bbox", None)
            if not bbox:
                continue
            new_room = self.room_at_bbox(bbox)
            if new_room is None:
                continue
            old_room = getattr(obj, "room_id", None)
            if old_room == new_room:
                continue
            obj.room_id = new_room
            if old_room and old_room in self.scene_graph:
                objs = self.scene_graph[old_room].get("objects", [])
                if obj.label in objs:
                    objs.remove(obj.label)
            node = self.init_room_node(new_room)
            if obj.label not in node.get("objects", []):
                node.setdefault("objects", []).append(obj.label)
            changed.append((obj, old_room, new_room))
        return changed

    def assign_room_by_geometry(self, bbox):
        """The room to file this box under, falling back to the robot's room.

        The fallback is deliberate for an assignment — an object must go somewhere —
        and it is wrong for a comparison. Call `room_at_bbox` when the answer matters,
        and treat None as "unknown", never as "same room".
        """
        room_id = self.room_at_bbox(bbox)
        return room_id if room_id is not None else self.current_room_id

    def evaluate_scene(self, descriptions=None, persistent_objects=None):
        self.last_robot_xy = self._robot_pose()
        self.current_room_id = self._room_at(self.last_robot_xy)
        self.update_current_room_semantics(persistent_objects or [])
        return self.current_room_id

    def finalize_current_room(self, persistent_objects):
        room_id = self.current_room_id
        print(f"[FINALISE] finalize called for: {room_id}")
        room_node = self.init_room_node(room_id)
        if room_node is None:
            # Ctrl-C can arrive before the first map/pose callback has selected a
            # room.  There is no room state to persist in that case, and calling
            # `.get()` on the result of init_room_node(None) used to turn a clean
            # shutdown into a traceback.
            print("[FINALISE] no current room; nothing to save")
            return

        # 1. Collect the room's objects, merging those already registered
        #    nella room ai label osservati in questa chiamata.
        room_labels = []
        for label in room_node.get("objects", []) or []:
            label = str(label).strip()
            if label and all(self._object_label_key(label) != self._object_label_key(existing)
                             for existing in room_labels):
                room_labels.append(label)

        for o in persistent_objects or []:
            if isinstance(o, dict):
                obj_room_id = o.get('room_id', room_id)
                obj_label = o.get('label', '')
            else:
                obj_room_id = getattr(o, 'room_id', room_id)
                obj_label = getattr(o, 'label', '')
            if obj_room_id == room_id:
                cleaned = str(obj_label or '').strip()
                if cleaned and all(self._object_label_key(cleaned) != self._object_label_key(existing)
                                   for existing in room_labels):
                    room_labels.append(cleaned)

        room_labels_vlm = [self._vlm_room_label(label) for label in room_labels if str(label).strip()]
        
        semantic_name = "Unknown_Room"
        description = "No description (the VLM was unavailable, or the room is empty)."



        if room_labels_vlm:
            vlm_name, vlm_desc = self.ask_vlm_room_info(
                room_labels_vlm,
                encoded_image=self._current_room_frame_base64(room_id),
            )
            if vlm_name and vlm_name != "Unknown_Room":
                semantic_name = vlm_name
            if vlm_desc:
                description = vlm_desc
        
        room_node["semantic_label"] = semantic_name
        room_node["description"] = description
        if room_labels:
            room_node["objects"] = sorted(room_labels)
        objs_to_save = room_node.get("objects", room_labels)



        self.save_room_to_json(
            room_id=room_id, 
            label=semantic_name, 
            description=description, 
            objects=objs_to_save, 
            # `walls` remains the occupancy-derived room boundary. Depth measurements live
            # under `detected_walls` and must not overwrite a different kind of geometry.
            walls=room_node.get("walls", [])
        )


    # ------------------------------------------------------------------
    # Visualization and persistence
    # ------------------------------------------------------------------

    @property
    def current_room_walls(self):
        """Walls of the CURRENT room only. Kept as a property so both existing call sites --
        the append in object_manager_6.walls_callback and the read in
        finalize_current_room -- keep working unchanged while the storage becomes per-room.
        """
        return self._walls_by_room.setdefault(self.current_room_id, [])

    def walls_of(self, room_id):
        return list(self._walls_by_room.get(room_id, []))

    @staticmethod
    def _wall_geometry(wall):
        p0 = np.array([wall["start"]["x"], wall["start"]["y"]], dtype=float)
        p1 = np.array([wall["end"]["x"], wall["end"]["y"]], dtype=float)
        direction = p1 - p0
        length = float(np.linalg.norm(direction))
        if length < 1e-6:
            raise ValueError("wall endpoints coincide")
        return p0, p1, direction / length, length

    @staticmethod
    def _wall_is_verified(wall):
        return isinstance(wall, dict) and wall.get('status') == 'verified'

    @staticmethod
    def _wall_is_expired(wall, now=None, max_age_s=None):
        """Only provisional candidates have a time-to-live."""
        if RoomManager._wall_is_verified(wall):
            return False
        if max_age_s is None:
            max_age_s = 0.0
        if max_age_s <= 0.0:
            return False
        now = time.time() if now is None else float(now)
        return now - float(wall.get('last_seen', now)) > float(max_age_s)

    def _wall_viewpoints(self, *walls):
        """Union finite XY camera positions while enforcing detector spacing."""
        separation = max(0.0, float(self._params.get(
            'detected_wall_viewpoint_separation_m', 0.15)))
        kept = []
        for wall in walls:
            positions = wall.get('viewpoint_positions_m', []) if isinstance(wall, dict) else []
            if not isinstance(positions, (list, tuple)):
                continue
            for position in positions:
                try:
                    point = np.asarray(position, dtype=float).reshape(-1)[:2]
                except (TypeError, ValueError):
                    continue
                if point.size != 2 or not np.all(np.isfinite(point)):
                    continue
                if not any(float(np.linalg.norm(point - old)) < separation for old in kept):
                    kept.append(point)
        # Two independent views are enough for the state transition. Bound the
        # serialized evidence so long runs do not grow the map indefinitely.
        return [[round(float(v), 3) for v in point] for point in kept[:16]]

    def _refresh_detected_wall_status(self, wall):
        """Promote only when geometry is sound and views are spatially independent."""
        if self._wall_is_verified(wall):
            return False
        positions = self._wall_viewpoints(wall)
        wall['viewpoint_positions_m'] = positions
        wall['distinct_viewpoints'] = len(positions)
        required = max(2, int(self._params.get('detected_wall_verify_min_viewpoints', 2)))
        try:
            _, _, _, length = self._wall_geometry(wall)
            vertical = float(wall.get('z_max', 0.0)) - float(wall.get('z_min', 0.0))
            rms = float(wall.get('inlier_rms_m', float('inf')))
            confidence = float(wall.get('confidence', 0.0))
        except (KeyError, TypeError, ValueError):
            length, vertical, rms, confidence = 0.0, 0.0, float('inf'), 0.0
        valid_geometry = (
            length >= float(self._params.get('detected_wall_min_length_m', 0.50)) and
            vertical >= float(self._params.get('detected_wall_min_vertical_extent_m', 0.90)) and
            rms <= float(self._params.get('detected_wall_max_rms_m', 0.05)) and
            confidence >= float(self._params.get('detected_wall_min_confidence', 0.45)))
        if len(positions) >= required and valid_geometry:
            wall['status'] = 'verified'
            wall['verified_at'] = time.time()
            wall['verification_reason'] = 'independent_viewpoints_and_geometry'
            return True
        wall['status'] = 'provisional'
        wall.pop('verified_at', None)
        wall['verification_reason'] = 'awaiting_independent_viewpoints_or_geometry'
        return False

    def _merge_detected_wall(self, stored, observed):
        """Fuse a repeated observation, or return False when it is a different wall."""
        if "floor_z" in stored and "floor_z" in observed:
            from config import CFG
            floor_tolerance = float(
                CFG.get("walls", {}).get("floor_reset_m", 0.60))
            if abs(float(stored["floor_z"]) - float(observed["floor_z"])) > floor_tolerance:
                return False
        a0, a1, adir, alen = self._wall_geometry(stored)
        b0, b1, bdir, blen = self._wall_geometry(observed)
        angle_deg = float(self._params.get('detected_wall_merge_angle_deg', 8.0))
        if abs(float(adir @ bdir)) < math.cos(math.radians(angle_deg)):
            return False
        amid, bmid = (a0 + a1) * 0.5, (b0 + b1) * 0.5
        normal = np.array([-adir[1], adir[0]])
        if abs(float((bmid - amid) @ normal)) > float(
                self._params.get('detected_wall_merge_distance_m', 0.12)):
            return False

        # Use the actual interval gap, not the midpoint distance.  Midpoints can
        # be close even when two collinear pieces are separated by a doorway;
        # fusing those pieces would rasterise a wall across the opening and merge
        # the two rooms.  Only overlap or a small acquisition gap is interpolated.
        b_t0 = float((b0 - a0) @ adir)
        b_t1 = float((b1 - a0) @ adir)
        b_min, b_max = sorted((b_t0, b_t1))
        interval_gap = max(0.0, max(0.0 - b_max, b_min - alen))
        interpolation_gap = float(self._params.get(
            'detected_wall_interpolation_gap_m', 0.20))
        if interval_gap > max(0.0, interpolation_gap):
            return False

        # Interpolate the line as evidence accumulates. Keeping the first direction
        # forever preserves the angle of the noisiest first view; using the latest
        # direction makes the marker jump. A weighted fit gives a stable canonical
        # line and removes small oblique duplicate strokes.
        support = max(1, int(stored.get("observations", 1)))
        if float(adir @ bdir) < 0:
            bdir = -bdir
        direction = adir * float(support) + bdir
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        normal = np.array([-direction[1], direction[0]])
        # Average the signed offset and midpoint in the new common frame.
        offset = (float(normal @ amid) * support + float(normal @ bmid)) / (support + 1)
        tangent_mid = (float(direction @ amid) * support + float(direction @ bmid)) / (support + 1)
        centre = normal * offset + direction * tangent_mid
        projections = np.array([(p - centre) @ direction for p in (a0, a1, b0, b1)])
        p0, p1 = centre + direction * projections.min(), centre + direction * projections.max()
        stored["start"] = {"x": float(p0[0]), "y": float(p0[1])}
        stored["end"] = {"x": float(p1[0]), "y": float(p1[1])}
        stored["z_min"] = min(float(stored.get("z_min", 0.0)),
                              float(observed.get("z_min", 0.0)))
        stored["z_max"] = max(float(stored.get("z_max", 0.0)),
                              float(observed.get("z_max", 0.0)))
        stored["observations"] = support + 1
        stored["last_seen"] = time.time()
        # A repeated observation can be noisier than the original fit (partial
        # occlusion, grazing angle, or a temporarily sparse depth image).  The
        # persistent marker is a fused wall, so one bad frame must not make an
        # already confirmed wall fail the RMS gate and disappear from RViz.
        stored["n_points"] = max(
            int(stored.get("n_points", 0)), int(observed.get("n_points", 0)))
        old_rms = float(stored.get("inlier_rms_m", float("inf")))
        new_rms = float(observed.get("inlier_rms_m", float("inf")))
        stored["inlier_rms_m"] = min(old_rms, new_rms)
        old_confidence = float(stored.get("confidence", 1.0))
        new_confidence = float(observed.get("confidence", 1.0))
        stored["confidence"] = round(
            (old_confidence * support + new_confidence) / (support + 1), 4)
        if new_confidence >= old_confidence and "evidence" in observed:
            stored["evidence"] = self._json_safe(observed["evidence"])
        stored["temporal_frames"] = max(
            int(stored.get("temporal_frames", 1)),
            int(observed.get("temporal_frames", 1)))
        stored['viewpoint_positions_m'] = self._wall_viewpoints(stored, observed)
        self._refresh_detected_wall_status(stored)
        return True

    def _consolidate_detected_walls(self):
        """Collapse transitive duplicate strokes into one fitted wall segment."""
        walls = list(self._detected_wall_map)
        thickness = float(self._params.get('detected_wall_thickness_m', 0.06))
        for wall in walls:
            wall.setdefault('thickness_m', thickness)
        merges = 0
        changed = True
        while changed and len(walls) > 1:
            changed = False
            for i in range(len(walls)):
                for j in range(i + 1, len(walls)):
                    if self._merge_detected_wall(walls[i], walls[j]):
                        walls.pop(j)
                        merges += 1
                        changed = True
                        break
                if changed:
                    break
        self._detected_wall_map = walls
        self._last_detected_wall_fusion_stats = {
            'segments_after_fusion': len(walls),
            'duplicate_merges': merges,
        }

    def _assign_detected_walls_to_rooms(self):
        """Derive room membership from the current partition without owning persistence."""
        for room in self.scene_graph.values():
            room['detected_walls'] = []
        assigned = 0
        for wall in self._detected_wall_map:
            try:
                p0, p1, _, _ = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                continue
            midpoint = (p0 + p1) * 0.5
            matching = [room for room in self.scene_graph.values()
                        if room.get("active", True) and
                        self._point_in_polygon(room.get("polygon", []), midpoint, 0.15)]
            for room in matching:
                room['detected_walls'].append(self._json_safe(wall))
                assigned += 1
        return assigned

    def ingest_detected_walls(self, walls):
        """Fuse observations globally, then project them onto the current room partition."""
        with self._lock:
            changed = False
            max_age_s = float(self._params.get('detected_wall_max_age_s', 0.0))
            if max_age_s > 0.0:
                now = time.time()
                before = len(self._detected_wall_map)
                self._detected_wall_map = [
                    wall for wall in self._detected_wall_map
                    if not self._wall_is_expired(wall, now, max_age_s)
                ]
                changed = len(self._detected_wall_map) != before
            for observed in walls:
                self._wall_geometry(observed)
                if not any(self._merge_detected_wall(old, observed)
                           for old in self._detected_wall_map):
                    wall = self._json_safe(dict(observed))
                    wall["observations"] = 1
                    wall["last_seen"] = time.time()
                    wall['viewpoint_positions_m'] = self._wall_viewpoints(wall)
                    wall['status'] = 'provisional'
                    self._refresh_detected_wall_status(wall)
                    self._detected_wall_map.append(wall)
                changed = True
            # A new observation may bridge two old partial strokes. Run a second,
            # transitive pass so A+B and B+C become one continuous interpolated wall.
            self._consolidate_detected_walls()
            max_wall_map = int(self._params.get('detected_wall_map_max_segments', 0))
            if max_wall_map > 0 and len(self._detected_wall_map) > max_wall_map:
                def wall_priority(wall):
                    try:
                        _, _, _, length = self._wall_geometry(wall)
                    except (KeyError, TypeError, ValueError):
                        length = 0.0
                    return (self._wall_is_verified(wall),
                            int(wall.get('observations', 1)),
                            float(wall.get('confidence', 0.0)),
                            float(length),
                            float(wall.get('last_seen', 0.0)))
                ordered = sorted(self._detected_wall_map, key=wall_priority, reverse=True)
                verified = [wall for wall in ordered if self._wall_is_verified(wall)]
                provisional = [wall for wall in ordered if not self._wall_is_verified(wall)]
                self._detected_wall_map = verified + provisional[:max(0, max_wall_map-len(verified))]
            assigned = self._assign_detected_walls_to_rooms()
            if changed:
                self._last_grid_signature = None
                self._save_rooms()
                self._publish_detected_wall_markers()
        return assigned

    def _publish_detected_wall_markers(self):
        """Render only fused walls that pass the structural-support qualification."""
        if self._persistent_wall_marker_pub is None or self.node is None:
            return
        output = MarkerArray()
        clear = Marker()
        clear.header.frame_id = world_frame()
        clear.header.stamp = self.node.get_clock().now().to_msg()
        clear.action = Marker.DELETEALL
        output.markers.append(clear)

        marker_id = 0
        min_obs = max(1, int(self._params.get('detected_wall_min_observations', 1)))
        min_length = float(self._params.get('detected_wall_min_length_m', 0.50))
        min_vertical = float(self._params.get('detected_wall_min_vertical_extent_m', 1.20))
        max_rms = float(self._params.get('detected_wall_max_rms_m', 0.03))
        min_confidence = float(self._params.get('detected_wall_min_confidence', 0.0))
        max_age_s = float(self._params.get('detected_wall_max_age_s', 0.0))
        now = time.time()

        def wall_parts_without_doors(p0, p1):
            direction = (p1 - p0) / max(float(np.linalg.norm(p1 - p0)), 1e-9)
            normal = np.array([-direction[1], direction[0]])
            total = float(np.linalg.norm(p1 - p0))
            intervals = [(0.0, total)]
            for doorway in getattr(self, '_doorway_vlm_state', {}).values():
                if (doorway.get('status') != 'confirmed' or
                        not doorway.get('cuttable') or doorway.get('world') is None):
                    continue
                centre = np.asarray(doorway['world'], dtype=float)
                if abs(float((centre - p0) @ normal)) > float(self._params.get(
                        'detected_wall_endpoint_radius_m', 0.30)):
                    continue
                along = float((centre - p0) @ direction)
                left = doorway.get('left_world')
                right = doorway.get('right_world')
                opening = (float(np.linalg.norm(np.asarray(right) - np.asarray(left)))
                           if left is not None and right is not None else 0.0)
                half = max(0.25, 0.5 * opening + 0.06)
                cut_a, cut_b = max(0.0, along - half), min(total, along + half)
                if cut_b <= cut_a:
                    continue
                updated = []
                for a, b in intervals:
                    if cut_b <= a or cut_a >= b:
                        updated.append((a, b))
                    else:
                        if a < cut_a:
                            updated.append((a, cut_a))
                        if cut_b < b:
                            updated.append((cut_b, b))
                intervals = updated
            return [(p0 + direction * a, p0 + direction * b)
                    for a, b in intervals if b - a >= min_length]

        for wall in self._detected_wall_map:
            if not self._wall_is_verified(wall):
                continue
            observations = max(1, int(wall.get("observations", 1)))
            if observations < min_obs:
                continue
            if self._wall_is_expired(wall, now, max_age_s):
                continue
            try:
                p0, p1, _, length = self._wall_geometry(wall)
            except (KeyError, TypeError, ValueError):
                continue
            z0 = float(wall.get("z_min", 0.4))
            z1 = float(wall.get("z_max", 2.0))
            if (length < min_length or z1-z0 < min_vertical or
                    float(wall.get("inlier_rms_m", float("inf"))) > max_rms or
                    float(wall.get("confidence", 1.0)) < min_confidence):
                continue
            strength = min(1.0, observations / 6.0)
            for part0, part1 in wall_parts_without_doors(p0, p1):
                part_length = float(np.linalg.norm(part1 - part0))
                yaw = math.atan2(part1[1] - part0[1], part1[0] - part0[0])
                marker = Marker()
                marker.header = clear.header
                marker.ns = "persistent_detected_walls"
                marker.id = marker_id
                marker_id += 1
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                marker.pose.position.x = float((part0[0] + part1[0]) * 0.5)
                marker.pose.position.y = float((part0[1] + part1[1]) * 0.5)
                marker.pose.position.z = (z0 + z1) * 0.5
                marker.pose.orientation.z = math.sin(yaw * 0.5)
                marker.pose.orientation.w = math.cos(yaw * 0.5)
                marker.scale.x = max(0.01, part_length)
                marker.scale.y = 0.06
                marker.scale.z = max(0.01, z1 - z0)
                marker.color.r = 0.10 * (1.0 - strength)
                marker.color.g = 0.25 + 0.25 * strength
                marker.color.b = 0.55 + 0.45 * strength
                marker.color.a = 0.25 + 0.65 * strength
                output.markers.append(marker)
        self._persistent_wall_marker_pub.publish(output)

    @staticmethod
    def _room_color(room_id):
        try:
            index = int(str(room_id).rsplit('_', 1)[1])
        except Exception:
            index = abs(hash(room_id))
        return RoomManager._ROOM_PALETTE[index % len(RoomManager._ROOM_PALETTE)]

    @staticmethod
    def _fan_triangles(polygon):
        if len(polygon) < 3:
            return []
        cx = sum(p[0] for p in polygon) / len(polygon)
        cy = sum(p[1] for p in polygon) / len(polygon)
        triangles = []
        for i in range(len(polygon)):
            a, b = polygon[i], polygon[(i + 1) % len(polygon)]
            triangles.extend([(cx, cy), a, b])
        return triangles

    def _publish_geometry(self, grid):
        if self._marker_pub is None:
            return
        output = MarkerArray()
        current = set()
        for room_id, room in self.scene_graph.items():
            if not room.get('active', True):
                continue
            polygon = room.get('polygon', [])
            if len(polygon) < 3:
                continue
            try:
                marker_id = int(str(room_id).rsplit('_', 1)[1])
            except Exception:
                marker_id = abs(hash(room_id)) % 100000
            current.add(marker_id)
            color_r, color_g, color_b = self._room_color(room_id)

            fill = Marker()
            fill.header = grid.header
            fill.ns = 'room_fill'
            fill.id = marker_id
            fill.type = Marker.TRIANGLE_LIST
            fill.action = Marker.ADD
            fill.pose.orientation.w = 1.0
            fill.scale.x = fill.scale.y = fill.scale.z = 1.0
            fill.color.r, fill.color.g, fill.color.b = color_r, color_g, color_b
            fill.color.a = 0.28
            for x, y in self._ear_clip_triangulate(polygon):
                point = Point()
                point.x = float(x)
                point.y = float(y)
                point.z = 0.02
                fill.points.append(point)
            output.markers.append(fill)

            marker = Marker()
            marker.header = grid.header
            marker.ns = 'rooms'
            marker.id = marker_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.pose.orientation.w = 1.0
            marker.scale.x = 0.10
            marker.color.r, marker.color.g, marker.color.b = color_r, color_g, color_b
            marker.color.a = 1.0
            for x, y in polygon + [polygon[0]]:
                point = Point()
                point.x = float(x)
                point.y = float(y)
                point.z = 0.05
                marker.points.append(point)
            output.markers.append(marker)

            centroid = room.get('centroid') or self._centroid(polygon)
            area = float(room.get('area_m2', 0.0))
            text_marker = Marker()
            text_marker.header = grid.header
            text_marker.ns = 'room_labels'
            text_marker.id = marker_id
            text_marker.type = Marker.TEXT_VIEW_FACING
            text_marker.action = Marker.ADD
            text_marker.pose.position.x = float(centroid[0])
            text_marker.pose.position.y = float(centroid[1])
            text_marker.pose.position.z = 0.6
            text_marker.pose.orientation.w = 1.0
            text_marker.scale.z = 0.30
            text_marker.color.r, text_marker.color.g, text_marker.color.b = color_r, color_g, color_b
            text_marker.color.a = 1.0
            semantic_label = room.get('semantic_label', '').strip()
            if semantic_label and semantic_label != "UnknownRoom":
                text_marker.text = f'{semantic_label}\n{room_id}\n{area:.2f} m2'
            else:
                text_marker.text = f'{room_id}\n{area:.2f} m2'
            output.markers.append(text_marker)

        for marker_id in self._last_marker_ids - current:
            for ns in ('rooms', 'room_labels', 'room_fill'):
                marker = Marker()
                marker.header = grid.header
                marker.ns = ns
                marker.id = marker_id
                marker.action = Marker.DELETE
                output.markers.append(marker)
        self._last_marker_ids = current
        self._marker_pub.publish(output)

        if self._room_areas_pub is not None:
            areas = {rid: round(float(r.get('area_m2', 0.0)), 2) for rid, r in self.scene_graph.items()}
            payload = {'current_room_id': self.current_room_id, 'areas_m2': areas}
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False)
            self._room_areas_pub.publish(msg)

    @staticmethod
    def _json_safe(value):
        if isinstance(value, dict):
            return {k: RoomManager._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [RoomManager._json_safe(v) for v in value]
        if isinstance(value, np.generic):
            return RoomManager._json_safe(value.item())
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _save_rooms(self, force=False):
        if not force and time.time()-self._last_save_time < self._params['save_period_s']:
            return
        self._last_save_time = time.time()
        output_dir = (os.environ.get('GRAPH_API_OUTPUT_DIR')
                      or os.environ.get('LOST3DSG_OUTPUT_DIR')
                      or os.path.join(PROJECT_ROOT, 'output'))
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, 'room.json')
        rooms_payload = self._json_safe(list(self.scene_graph.values()))
        building_payload = {
            'building_id': 'building_0',
            'semantic_label': 'building',
            'description': '',
            'rooms': rooms_payload,
        }
        payload = {
            'current_room_id': self.current_room_id,
            'updated_at': time.time(),
            'segmentation': self._json_safe(self.last_segmentation_stats),
            'detected_walls': self._json_safe(self._detected_wall_map),
            'doorway_room_edges': self._json_safe(
                getattr(self, '_doorway_room_edges', {})),
            'confirmed_door_cuts': self._json_safe(
                getattr(self, '_confirmed_door_cuts', {})),
            'building': building_payload,
            'rooms': rooms_payload,
        }
        # habitat_launch starts more than one node containing a RoomManager.
        # A shared room.json.tmp lets concurrent writers interleave; isolate
        # the staging file while retaining the atomic final replacement.
        tmp = f'{path}.{os.getpid()}.{threading.get_ident()}.tmp'
        with open(tmp, 'w', encoding='utf-8') as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
        os.replace(tmp, path)
        self._save_structural_elements(output_dir)
        self._save_walls(output_dir)

    def save_rooms_to_json(self):
        self._save_rooms(force=True)
