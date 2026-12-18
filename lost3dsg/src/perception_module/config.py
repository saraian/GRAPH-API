#!/usr/bin/env python3
"""Central runtime configuration for the perception module.

Values come from config.yaml next to this file (override the location with the
GRAPH_API_CONFIG env var). Anything missing from the yaml falls back to the
defaults below, which reproduce the historical hardcoded behaviour — so a
checkout with no config.yaml at all runs exactly as before.
"""
import os
import sys

_DEFAULTS = {
    # pre-existing flag (this module used to contain only this line)
    "simulation": False,
    # THE ROBOT DASHBOARD IS OPT-IN (2026-09-14). `tiago_viewer.html` used to be chosen by
    # `not simulation`, and because the line above ships False and nothing ever sets it, every
    # run -- simulations included -- got the physical-TIAGO dashboard, which has no SPATIAL 3D
    # tab. A separate positive key, so the choice is made by something SAYING there is a robot
    # rather than by the absence of a flag. `PAL_ROBOT_CONNECTED` in the environment does the
    # same thing. `simulation` is untouched: perception reads it for the agent pose.
    "robot_dashboard": False,
    # *****
    # Date: 2026-11-25
    # Editor: WangZX
    # Remark: Text LLM of the HyLR anchor template cache (llm_utils.py). Every null falls back to `vlm`, so
    #         today it is the same endpoint and model; set these to replace the LLM without touching the VLM.
    # *****
    # 2026-12-14 WangZX: + stream (llm_utils._streamed: timeout = wall-clock budget per attempt)
    "llm": {"base_url": None, "model": None, "api_key_env": None, "timeout": 60, "retries": 2, "stream": True,
            "server_retries": 1},                                  # 2026-12-14 WangZX: llm_utils._server_error
    "vlm": {
        # GA-209. Crops per VLM request. 0 or 1 keeps the previous behaviour, one call per
        # crop at crop_concurrency. Measured 2026-09-01: five separate calls at concurrency
        # 8 took 1.69 s, one 3x2 grid took 0.88 s -- 1.91x, by removing the straggler rather
        # than by tuning around it. Above ~6 the cells fall below 224 px and the describer
        # starts losing detail, so crop_grid batches instead of building one large grid.
        # MEASURED OFF, 2026-09-03. The grid was benchmarked at 1.41x against SEQUENTIAL
        # per-crop calls -- but the system runs them CONCURRENTLY at crop_concurrency 8, and
        # my own probe script says so in a comment I then ignored. A number measured under a
        # different execution model is not a prediction about this system.
        #
        # What it cost, on run 20260903_110622: the BLOCKING whole-image label call went from
        # a 2.11 s median (n=26) to 11.03 s (n=16), 5.2x. The grid does not slow the crop
        # describer -- that is asynchronous and never appears in vlm_ms. It SATURATES THE
        # SHARED VLM PROVIDER with 4 large multi-cell images at ~5 s each, and the blocking
        # label call queues behind them.
        #
        # The straggler the grid was meant to remove is real (one call in five at 13.7 s
        # against a 0.55 s median) but costs less than paying 5 s every cycle to insure
        # against it. Set to 6 to re-enable; the code is unchanged and self-checking.
        "grid_cells": 0,
        "base_url": "https://api.regolo.ai/v1",
        "model": "qwen3.5-9b",           # compact multimodal model for faster VLM cycles
        # `auto` keeps the existing OpenAI-compatible transport. Set this to `gemini` for
        # Google's generateContent API, or leave it unset and use a Vertex AI base_url: the
        # transport also detects aiplatform.googleapis.com automatically.
        "provider": "auto",               # auto | openai_compatible | gemini
        # Gemini's thinking controls are provider-specific and inert for other VLMs. `low`
        # matches the generateContent request used by the Gemini deployment.
        "thinking_level": "low",
        "image_mime_type": "image/png",
        # Aspect-preserving maximum side for images sent to the VLM. 448 retains
        # useful object detail while reducing the image payload vs the former 512.
        "image_max_side": 448,
        # Whole-scene VLM output fields: full (all attributes) | compact (label+color+bbox) | minimal (label+bbox)
        "scene_fields": "full",
        # vlm_completion_kwargs() below is INERT unless this is exactly False, so a config
        # passed through GRAPH_API_CONFIG that omits the key would fall back to a default
        # without it and silently re-enable hidden reasoning, with nothing in the bundle to
        # show it. Ported from the merge-algorithm branch (522c5f1), which found the hole.
        "enable_thinking": False,
        # empty -> use GEMINI_API_KEY/GOOGLE_API_KEY for Gemini, OPENAI_API_KEY for an
        # OpenAI-compatible endpoint, then the legacy api.txt next to cv_utils.py, else
        # "ollama" (local server ignores it)
        "api_key": "",
        "timeout": 180.0,
        "retries": 2,
        # Boxer semantics already receives the complete frame. Add enlarged crops only
        # for the smallest proposals, where the frame alone has the least detail. Sending
        # one crop per proposal made a cycle's image payload grow with every detection.
        "boxer_max_proposal_crops": 6,
        "crop_concurrency": 4,
        # GA-303: seconds per describer call (single crop and crop grid). Declared since
        # the first crop_grid measurements but read by nothing until 2026-09-07: the bound
        # actually in force was `timeout` above (30 s here, 60 s in regolo_config.yaml).
        "crop_timeout": 15.0,
        # Optional dedicated endpoint/model for low-frequency ObjectNav target confirmation
        # (objectnav_confirm / objectnav_group_judge / objectnav_verify); null fields fall back to vlm.
        "confirm": {
            "base_url": None,
            "model": None,
            "timeout": None,
            "retries": None,
            "enable_thinking": None,
            "extra_body": None,
        },
        # GA-53: `fallback_labels` stood here. Non-empty, it replaced an unreachable
        # VLM with a static open-vocabulary list and let the cycle continue — working
        # rule 14's third shape, a run reporting success on behalf of something that
        # never ran. WORKING_RULES.md already lists a fallback label list among the
        # substitutions found and removed; that removal was in the other checkout, and
        # this is the tree that runs. A yaml that still sets the key now sets nothing.
    },
    "embedding": {
        # Keep semantic matching on MiniLM; do not fall back to Word2Vec when
        # the Sentence Transformers model is unavailable.
        "backend": "sentence_transformer",  # sentence_transformer | word2vec
        "word2vec_path": "/root/gensim-data/word2vec-google-news-300/word2vec-google-news-300.gz",
        "word2vec_limit": 200000,
    },
    # Runtime image appearance vectors.  This is deliberately a separate namespace from
    # `embedding` above: the latter is the text/description vector used by the legacy
    # semantic score, while this is the normalized CLIP image vector used by association
    # appearance evidence and persisted as `bbox.clip_embedding`.
    "appearance": {
        "enabled": True,
        "model_id": "openai/clip-vit-base-patch32",
        "device": "auto",
        "require_cuda": False,
        "min_crop_px": 4,
        "batch_size": 8,
    },
    # lost_similarity weights; must sum to 1.0
    "similarity": {"label": 0.25, "color": 0.25, "material": 0.15, "description": 0.35},
    "association": {
        "exploration_iou_threshold": 0.10,
        "sim_threshold": 0.85,
        # GA-101: how many of the three OPTIONAL terms (colour, material, description) must
        # have been comparable before a merge is allowed. With none of them the divisor is
        # the label weight alone, so two identical labels score exactly 1.0000 -- above any
        # threshold, on zero measured evidence. 0 restores the old behaviour.
        "merge_min_evidence": 1,
        # GA-289. Tracking path (check_tracking_transition): a persistent object with no
        # position covariance yet has no measurable shell, so its search reach is its own
        # extent plus this radius. Objects WITH a covariance use association.search_radius
        # and never read this. `merge_min_evidence` above governs the tracking win as well.
        # Category (c), stated policy: 1.0 m is where 95% of the day's tracking comparisons
        # already sat beyond, and 2.3x the nearest recorded loser (0.355 m).
        "tracking_fallback_radius_m": 1.0,

        # --- merge thresholds -------------------------------------------------------------
        "merge_max_distance_m": 0.8,       # maximum centre distance for legacy merge locality
        "merge_max_surface_gap_m": 0.02,   # tight box-surface exception to the centre gate
        "merge_visual_review": False,
        "merge_near_distance_m": 0.02,     # AABB surface gap for same-label overlap override
        "merge_near_iou_threshold": 0.25,
        "merge_near_containment_threshold": 0.80,
        "merge_near_max_volume_ratio": 6.0,
        "merge_min_similarity": 0.925,
        # --- what may absorb, move or delete an object ------------------------------------
        "update_in_place_distance_m": 0.5,   # a new box this close updates in place, not a move
        "transition_move_distance_m": 0.35,  # movement that promotes exploration to tracking
        "uncertain_move_distance_m": 0.8,    # an uncertain object moving further is a new object
        "max_misses_before_delete": 5,       # unseen sweeps before a tracked object is dropped
        "delete_undetected": True,           # remove an object that goes unseen in its own view
        "max_observations_per_object": 64,   # sightings kept per object; the oldest are dropped
        # Multi-observation object geometry. Values were selected offline on
        # 20260911_173938_hm3d_00861 and remain explicit so a later run records
        # the exact reconstruction policy it used.
        "bbox_fusion_voxel_m": 0.03,
        "bbox_fusion_min_views": 2,
        "bbox_fusion_agreement_start_views": 4,
        # A box larger than these is refused as implausible. Both entered as bare literals and
        # have no measured basis; with a reference box they scale to the admitted size (GA-365).
        "suspicious_max_extent_m": 3.0,
        "suspicious_max_volume_m3": 1.5,
        # GA-83 / GA-94: input-starvation watchdog. Seconds of /bbox_3d silence per check,
        # and consecutive silent checks before the node ends the run.
        "input_silence_timeout_s": 60.0,
        "input_silence_max_strikes": 3,
        # GA-09: consecutive FAILED Graph API calls (unreachable, 5xx, unreadable body)
        # before om6 ends the run, as the VLM strike counter does. 0 = count and log only.
        "graph_api_max_strikes": 5,
        # GA-94b. Robot STOPS that must pass with no detection before the producer is called
        # dead. Detection is gated on the robot stopping, so with dwell=0 a two-minute
        # silence is a normal gap between incidental halts -- run 042828 had 4 cycles and 3
        # stops in 9 minutes, and the time-only guard ended a healthy run. Stops are the unit
        # in which "the producer had its chance and did not take it" is measurable.
        "input_silence_min_stops": 3,
        "tracking_iou_threshold": 0.3,
        "volume_expansion_ratio": 0.01,
        "exploration_frame_limit": 10,
        "object_stability_timeout": 3.0,
        "pov_scale_factor": 1.0,
        "max_volume_threshold": 0.5,
        "bbox_reduction_ratio": 0.30,
        # GA-49: `max_match_distance_m` stood here, documented as the tracking match
        # gate with "0 = off". Nothing has read it since GA-04 replaced it, so the key
        # and its comment were a false statement about the system — a comment that
        # outlived its code, in a file an operator edits to change behaviour.
        # Its replacement is read in object_manager_6.py through a `.get` fallback of
        # 2.0 and was declared nowhere, so the value in force could not be seen in any
        # config file. The default below is that same 2.0: declaring the key documents
        # the behaviour, it does not change it.
        # Radius, in metres, within which a changed object triggers re-evaluation of
        # its neighbours.
        "reevaluation_radius_m": 2.0,
        # GA-11. One object churning must not flood the second-look queue, and one update must not
        # fan out to the whole room. Debounce: an object re-queued within this many seconds of its
        # last queueing is skipped (cost: a genuine second change inside the window is examined
        # once, not twice). Fan-out: at most this many neighbours are queued per update (cost: in a
        # dense room the farthest neighbours are not re-examined on that event).
        "reevaluation_debounce_s": 2.0,
        "reevaluation_max_fanout": 12,
    },
    # GA-270. SERVICE ADDRESSES BELONG IN CONFIG, not in module literals.
    #
    # Two separate outages this session came from the same shape of defect: a hardcoded
    # "http://127.0.0.1:8081" in habitat_feed_host (the belief poller reached nothing, so the
    # Habitat window drew no boxes for a whole run) and another in object_manager_6 (every
    # Graph API POST failed, so 4 admit decisions minted 0 objects and the run ended with an
    # empty map). The bridge moves to 8091 whenever 8081 is taken, which it is on this
    # machine -- and neither literal moved with it.
    #
    # A resource address is configuration. It is stated once, recorded in the bundle with the
    # rest of the config, and every consumer reads it from here. The env var still overrides
    # for a single run; what is gone is the module-level default that nothing can reach.
    "walls": {
        # A wall does not move, so re-fitting one per depth frame buys nothing and costs a
        # core. At 30 fps the detector demanded ~5 cores and starved rtabmap; this is the
        # knob that made it affordable, not a fitter micro-optimisation.
        "min_interval_s": 0.5,
        "height_band_m": [0.4, 2.0],
        "depth_range_m": [0.3, 8.0],
        "pixel_stride": 4,
        # Accumulate only a short local history; voxelisation prevents a stopped
        # camera from manufacturing confidence by repeating identical pixels.
        "temporal_window_s": 2.5,
        "temporal_max_frames": 8,
        "temporal_voxel_m": 0.035,
        "floor_reset_m": 0.60,
        # Estimate the current floor from connected horizontal depth patches.
        "floor_min_points": 20,
        "floor_cache_s": 10.0,
        "floor_fallback_camera_height_m": 1.5,
        # Connected, near-vertical depth patches seed the metric line detector.
        "use_normal_prefilter": True,
        "vertical_normal_tolerance_deg": 20.0,
        "normal_max_depth_jump_ratio": 0.08,
        "normal_min_component_px": 12,
        # One structural qualification shared with RoomManager.
        "min_segment_length_m": 0.50,
        "min_vertical_extent_m": 0.80,
        "max_inlier_rms_m": 0.05,
        "min_confidence": 0.45,
        "confidence_target_frames": 4,
        "viewpoint_separation_m": 0.15,
        "pose_covariance_topic": "/rtabmap/localization_pose",
        "max_pose_std_m": 0.25,
        # Range-aware support: angular sampling and depth error worsen with range.
        "line_inlier_tolerance_m": 0.05,
        "depth_noise_per_m": 0.006,
        "min_inliers": 60,
        "min_inliers_floor": 20,
        "inlier_reference_range_m": 2.0,
        # Validation in the fitted vertical-plane coordinates: a wall must have
        # two-dimensional surface support, rather than a long bird's-eye line.
        "support_cell_m": 0.20,
        "min_along_coverage": 0.60,
        "min_height_coverage": 0.70,
        "min_surface_coverage": 0.30,
        "plane_cluster_angle_deg": 4.0,
        "plane_cluster_distance_m": 0.08,
        "plane_cluster_min_overlap": 0.35,
        "max_segments": 12,
    },
    "cloud": {
        # GA-278. Scale applied to the frame BEFORE it is sent to the perception backend.
        # The request is bandwidth-bound to ~1.76 s; 0.75 captures the whole saving (-21%
        # request time) at -4% detections across six frames, which is inside the per-frame
        # variance. 1.0 sends the frame untouched, exactly as before this knob existed.
        "send_scale": 0.75,
    },
    "services": {
        "bridge_host": "127.0.0.1",
        "bridge_port": 8081,
        "feed_host": "127.0.0.1",
        "feed_port": 7790,
    },
    "frames": {
        # GA-236. Frames the motion detector watches. Default is the Habitat camera
        # ALONE, because that is the only one that exists here: the previous literal
        # named two TIAGo head joints and two wheel joints, none of which resolve in
        # this deployment, and their absence was reported as four lookup failures a
        # second rather than once. A TIAGo deployment sets these to its own frames.
        "motion_watch": ["habitat_camera"],
        "motion_watch_base": [],
        # DECLARED 2026-09-11. Both were hardcoded in perception_2.py (:404 and :438), so no
        # run could change them. MEASURED on 20260911_133641 and _140421: two COMPLETE tours,
        # 4344 frames each, produced ONE and TWO perception cycles. Over 1832 one-second
        # windows only ~1% fall below 0.05, and the longest continuous still stretch in 24
        # minutes is 1 SECOND -- the same size as the sampling period, so a 1 Hz sampler
        # measuring the delta since its last sample almost always straddles the pause.
        # NOTE, and this is why raising the threshold is not the fix: the score adds METRES to
        # RADIANS (perception_2.py:1561), so a full turn on the spot scores 6.28 while
        # standing still, and any threshold that admits a scan rotation admits six metres of
        # driving. These keys make the gate tunable and record what it costs; they do not make
        # the quantity it compares physically meaningful.
        # None MEANS DERIVE IT, and it must stay None. config.py merges _DEFAULTS UNDER the yaml
        # (_merge below), so a concrete number here reaches `frames` even when no config mentions
        # the key -- and perception_2.py's "no explicit value" branch then never runs. The derived
        # default follows perception.frame_queue_max: 4.0 with the queue on, 0.05 with it off.
        "motion_position_threshold": None,
        "motion_min_stationary_s": 0.5,
        # The frame the perception back-projects into. Must be an OPTICAL frame
        # (x right, y down, z forward). Publishing a body pose under this name
        # puts depth into the height axis — see habitat_camera_node.py, which
        # publishes habitat_camera (body) -> habitat_camera_optical.
        "camera": "habitat_camera_optical",
        # Physical camera frame used for the saved agent trajectory.
        "agent_pose": "habitat_camera",
    },
    "paths": {
        "operations_log": "/root/exchange/output/operations.txt",
        # GA-166. THE RUN'S OUTPUT DIRECTORY -- what the bundle collector reads. The
        # per-detection archive resolves here, and NOT from operations_log's directory: a
        # log's directory is not where data goes, and deriving one from the other put an
        # entire run's archive in /tmp.
        "output_dir": "/root/exchange/output",
        # empty -> <this package>/utils/l2_{encoder,decoder}.onnx
        "vitsam_encoder": "",
        "vitsam_decoder": "",
        # empty -> <this package>/prompts/scene_analysis_prompt.txt
        "scene_analysis_prompt": "",
        # empty -> <this package>/prompts/<name>.txt
        "identification_prompt": "",
        "visual_prompt": "",
    },
    "crop": {
        # How the image handed to the describer AND the embedder is built. The A/B arms ARE
        # this switch: one code path, one setting, no parallel implementation.
        #   tight          -> today's behaviour EXACTLY: the detector box, no padding, no
        #                     mask, no contour. The default, so nothing changes silently.
        #   padded         -> mask bbox + adaptive context window (absolute floor included)
        #   contour        -> padded + mask contour + background dimmed (never blacked)
        #   contour_metric -> contour, plus the metric sentence in the TEXT prompt
        #                     (same pixels as `contour`; the difference is the words)
        # DEFAULT IS contour, by owner ruling 2026-09-01 (interactive prompt ~02:00,
        # "contour only"). contour_metric is HELD until box error is measured against
        # GROUND TRUTH rather than against itself: on sub-litre objects the box's own
        # longest side disagrees with itself by a median 2.94x (337 near same-label pairs),
        # monotonically worse as objects shrink, over the same population that produces 59%
        # of the unknown descriptions. contour asserts NOTHING and so cannot mislead; the
        # metric arm would inject its most confident falsehoods exactly where the describer
        # already fails. The self-limiting machinery in crop_context is the honest form of
        # that option, NOT a route back to shipping it -- do not flip this casually.
        "construction": "contour",
        # RESOLUTION IS PER-CONSUMER. One construction, two renderings: identical geometry
        # -- same window, same contour, same dimming -- rendered at whatever each consumer
        # can actually use. Sharing the window was the point; sharing the pixel count was
        # never required by it.
        #
        # At a single fixed 224 the pipeline did both wrong things at once on a 640x480
        # feed: a large object's window is several hundred source px wide, so 224 DISCARDS
        # real detail; the sliver's window is floored at 120 px, so 224 INVENTS pixels the
        # sensor never captured.
        #
        # 224 for the embedder because that is DINOv2's patch grid (16 patches of 14) and a
        # different size buys nothing.
        "embedder_size": 224,
        # 0 -> the describer gets the window at NATIVE source resolution, unresampled.
        # A positive value caps it. COST OF RAISING THIS: more tokens per crop, more upload
        # per cycle, and more latency on a path that already carries ~42 s/cycle of
        # unexplained overhead -- so it is a config value the run can carry as a measured
        # arm rather than an assumption.
        "describer_size": 0,
    },
    "reid": {
        # Explicit enable for the visual re-ID channel. Implicit-by-wiring is how a
        # component becomes impossible to sever from a configuration it should not be in.
        "enabled": False,
        # facebook/dinov2-small (ViT-S/14). ViT-B measured at ~350 MB fp16 on a card shared
        # with the simulator; ViT-S runs in 23 ms and ~138 MiB.
        "model_id": "facebook/dinov2-small",
        # Half-angle of the comparability cone, degrees. Two views outside it are NOT
        # comparable, and the channel ABSTAINS rather than reporting "dissimilar".
        "cone_half_angle_deg": 45.0,
        # Descriptors kept per object, selected for BEARING DIVERSITY rather than recency.
        "max_views": 8,
    },
    "archive": {
        # Per-detection archiving: frame id + the RGB frame + the 2D box + the per-detection
        # mask + the crop construction meta. OFF by default -- a frame per cycle is not free.
        #
        # It is what makes CO-VISIBILITY answerable, and co-visibility is what stops the
        # containment channel merging a pillow into the bed it rests on (measured: ten such
        # pairs in run 20260831_200858, containment up to 0.850). It also ends "the merge
        # destroys its own diagnostic evidence" -- in run 20260831_022033, 100% of merge
        # decisions became unauditable because the objects were gone.
        "per_detection": False,
        # empty -> the directory holding operations_log
        "dir": "",
    },
    "tf": {
        # Common frame for robot poses, occupancy grids and projected 3D boxes. Habitat keeps
        # the historical ``map`` frame; a TIAGo config can select its connected world frame.
        "world_frame": "map",
        # seconds to wait for a transform lookup before giving up on the frame
        "lookup_timeout": 0.1,
        # GA-95: the TF buffer's cache window. A frame whose stamp is older than this can
        # never be transformed again -- the data has been evicted -- so it is dropped
        # rather than retried. Must match the Buffer(cache_time=...) in perception_2.
        # GA-284. RAISED 30 -> 90, and the reason is a coupling the comment above states as a
        # rule that nothing enforced. `max_frame_age_s` went 5.0 -> 15.0 (GA-281, to break a
        # deadlock where the cycle outlived its own freshness window), which lets a frame wait
        # three times longer before it is transformed. On run 20260903_123748 that produced
        # 7 `habitat_camera_optical->map` extrapolation failures and 16 agent-pose failures --
        # lookups a median 6.4 s, max 31.3 s BEFORE the oldest data still in the buffer.
        #
        # A BOX BUILT ON A FAILED TRANSFORM LANDS BESIDE ITS OBJECT. That is visible in the
        # feed overlay as boxes offset from the furniture they describe, and it is not a
        # projection bug: the overlay projects with the CURRENT pose onto the CURRENT frame,
        # correctly. The world coordinates were wrong before they ever reached it.
        #
        # THE STAMPS WERE NEVER THE PROBLEM. utils.py:109 already looks the transform up at
        # `cached_rgb.header.stamp`, the frame's own timestamp, which is exactly right. You
        # cannot look up a time that has been EVICTED, however precisely you name it.
        #
        # 90 s is 6x the frame window, so a frame that survives max_frame_age can always be
        # transformed. Cost is memory for TF history, which is small. preflight probe a11 now
        # refuses a run where this does not exceed max_frame_age_s with margin.
        "buffer_cache_s": 90.0,
    },
    "rooms": {
        # How many tagged frames one room keeps, and how far the agent must travel
        # between them. More frames give the room typer more evidence and cost one
        # JPEG each. Overrides: ROOM_FRAME_MAX, ROOM_FRAME_STRIDE_M.
        "room_frame_max": 5,
        "room_frame_stride_m": 1.5,
        # GA-137. How the GVD skeleton is built.
        #   label_diff -> today's behaviour: mark pixels whose neighbours have different
        #                 nearest-obstacle COMPONENT ids. Provably empty on any floorplan
        #                 whose walls are connected -- which is every floorplan -- so the
        #                 map is never split and every object lands in one room.
        #   ridge      -> the medial axis as a ridge of the distance transform. Works
        #                 regardless of obstacle connectivity.
        # DEFAULT IS ridge, by owner ruling 2026-09-01 (rulings doc item 5, "ON BY DEFAULT").
        # CAVEAT THAT MUST TRAVEL WITH ANY ROOM COUNT FROM THE NEXT RUN: `ridge` is proven
        # on a SYNTHETIC floorplan where the answer was known -- skeleton_px 22278 against
        # label_diff's 0, with the doorway a clean clearance minimum. Whether it segments a
        # REAL occupancy grid into sensible rooms is what the pre-validation run measures.
        # On-by-default is a decision to measure it, not a claim that it works.
        "gvd_method": "ridge",
        # non-empty -> objects detected before any room polygon exists are
        # assigned to this room instead of being rejected. Empty (default)
        # keeps the strict behaviour: no room known -> AddObject refuses.
        "default_room_id": "",
        # Doorway proposals from the GVD/wall network are promoted only after a
        # lazy asynchronous check against the current RGB camera frame.
        "doorway_vlm_enabled": True,
        "doorway_vlm_min_confidence": 0.55,
        "doorway_vlm_min_confirmations": 2,
        "doorway_require_wall_support": False,
        "doorway_vlm_key_resolution_m": 0.25,
        "doorway_vlm_show_rejected": False,
        "doorway_vlm_show_pending": False,
        "doorway_show_geometric": True,
        "doorway_vlm_cluster_distance_m": 0.80,
        "room_use_watershed": False,
        "gvd_fill_cloud_nonwall_direct": True,
        "doorway_vlm_max_candidates_per_call": 8,
        "doorway_vlm_retry_s": 8.0,
        "doorway_vlm_max_image_age_s": 2.0,
        "doorway_vlm_projection_height_m": 1.0,
        "doorway_vlm_state_max_age_s": 60.0,
        "doorway_vlm_camera_topic": "/camera/rgb",
        "doorway_vlm_camera_info_topic": "/camera/camera_info",
        "doorway_vlm_camera_frame": "habitat_camera_optical",
        "window_vlm_enabled": True,
        "window_vlm_retry_s": 10.0,
    },
    "habitat": {  # HM3D (Matterport) scenes; defaults = previous hardcoded values
        "localization_mode": "rtabmap",
        "scene": "/root/exchange/lost3dsg/habitat/hm3d-val-habitat-v0.2/00824-Dd4bFSTQ8gi/Dd4bFSTQ8gi.basis.glb",
        "scene_dataset": "/root/exchange/lost3dsg/habitat/hm3d-val-semantic-configs-v0.2/hm3d_annotated_basis.scene_dataset_config.json",
        "nav_scene": "/root/exchange/lost3dsg/habitat/hm3d-val-habitat-v0.2/00824-Dd4bFSTQ8gi/Dd4bFSTQ8gi.basis.glb",
        "nav_scene_dataset": "/root/exchange/lost3dsg/habitat/hm3d-val-semantic-configs-v0.2/hm3d_annotated_basis.scene_dataset_config.json",
        "nav_navmesh": "/root/exchange/lost3dsg/habitat/hm3d-val-habitat-v0.2/00824-Dd4bFSTQ8gi/Dd4bFSTQ8gi.basis.navmesh",
        "width": 640,
        "height": 480,
        # keep the agent on the floor it starts on: a 2D grid cannot separate
        # storeys, and HM3D navmeshes join them through the stairs
        "single_floor": True,
        "floor_tolerance_m": 0.5,

        # --- the camera the simulator renders ----------------------------------------------
        "hfov": 90.0,              # horizontal field of view, degrees; changes the intrinsics
        "camera_pitch_deg": 0.0,   # negative looks down; a downward tilt sees floor clutter
        #                            and loses the top of tall furniture
        # --- how the agent tours a house ----------------------------------------------------
        # `teleport` moves the agent to the next storey when one is done; the alternative keeps
        # it on the storey it spawned on, which is what `single_floor` above enforces.
        "floor_confinement": "teleport",
        # THE MOTION POLICY. A schedule is the only one (owner 2026-09-11): the agent drives the
        # storey's precomputed Voronoi roadmap and turns a full circle at each stop. run_sim.sh
        # builds and caches the schedule per scene, so no path is named here.
        "exploration_laps": 3,      # identical laps; a difference between two is a difference in
        #                             the WORLD, not in the route
        "navigation_mode": "navigate",   # or "teleport": no travel frames, only the scans
        # THE MULTIPLE-STOP TOUR. Degrees the agent turns when the route RE-ENTERS a waypoint it
        # already scanned, which happens every time it leaves a branch -- 23 and 24 times on the
        # two storeys of hm3d_00861. It is already standing there, so the second look costs scan
        # frames and NO travel, allowing another view of the same waypoint.
        # 0 is the single-stop tour every schedule before 2026-09-12 used.
        "revisit_scan_deg": 0.0,
        # How far from the waypoint a RE-OBSERVATION stands, in metres. Standing on the same spot
        # twice gives the same parallax and the same occlusions; a metre to the side keeps the same
        # objects in view and changes which edge of each is visible and what hides behind what.
        # Applies to BOTH returns: the backtrack through a parent, and the same waypoint next lap.
        # 0 stands on the waypoint every time, which is what every schedule before 2026-09-12 did.
        "revisit_offset_m": 0.0,
        # Degrees per turn action. ONE number for the agent, the schedule's frame budget and the
        # scan counter; schedule_batch.py --turn-step-deg must match it. It is a MERGE parameter:
        # a full 360 scan is 360/step frames. Owner 2026-09-11, after 20 was tried and measured.
        "turn_step_deg": 10.0,
        "tour_end_settle_s": 90.0,  # stand still at the end so the last merges can commit
        "min_floor_share": 0.10,    # a storey holding less than this share of the navmesh is
        #                             not a storey; it is a landing or a stairwell
        "dataset_root": "/root/exchange/lost3dsg/habitat",

        "fps": 3.0,
    },
    # extension seam (see hooks.py): empty = the pass-through blueprints
    # The choices a person makes when starting a run. config.yaml carries the same keys with
    # a comment each; these are the fallbacks when no file declares them. Credentials and
    # machine paths are NOT here -- they live in lost3dsg/test/env.local.sh.
    "run": {
        "cap_min": None,            # unset for a base run: a completed tour ends a launch
        "start_after_stack": True,
        "bridge_port": 8081,
        "rviz": True,
        "show": True,
        "overlay": True,
        "mapping_only": False,      # true = NO DETECTOR RAN, which a zero-detection bundle
        #                             cannot otherwise be told apart from a failed run
        "map_draw": True,
        "rtabmap_slam": False,      # SLAM is banned by ruling; a run localises against a map
        "rtabmap_localize_db": "",
        "rtabmap_close_timeout": 150,
        "rtabmap_grid_args": "",
        "localize_db_copy": True,   # work on a COPY so a run cannot modify the shared map
        "pose_source": "simulator",  # simulator | rtabmap; also decides who owns map->odom
        # ON since 2026-09-11. The MODULE default matters because a config passed as
        # GRAPH_API_CONFIG REPLACES config.yaml rather than layering on it, so a config that
        # does not mention this key -- the colleague's regolo_config.yaml does not -- lands
        # here. With it False the wall detector never runs, detected_walls is [], every
        # doorway candidate fails its wall-support test, and a storey stays ONE room.
        "wall_detector": True,
        "gt_semantic": True,        # archived for the offline join only; never on the
        #                             decision path, and a preflight probe enforces that
        "gt_scene_instance": "",
        "house_id": "",
        "house_floors": "",
        "hf_offline": True,         # no in-run fetches: a missing model fails at the gate
        "cfg_name": "regolo_config.yaml",
    },
    # The size check that ships WITH this repository: envelope_size.SizeFilter, keyed on the
    # detector label. On by default; set enabled: false to turn it off without editing any code.
    "size_check": {
        "enabled": True,
        # Off by default on purpose. A filter that starts REFUSING the day it is installed
        # changes what every later number means; the annotation is enough to measure the
        # change first, and enforcing is then a decision taken against evidence.
        "enforce": False,
    },
    "hooks": {
        "search_paths": [],
        # EMPTY IN THE CODE DEFAULTS, and the default belongs in config.yaml instead. A run that
        # loaded NO config file is a run configured by nothing, and it must not quietly start
        # filtering proposals: test_a2_returns_False_when_no_config_file_was_loaded asserts
        # exactly that, and it caught this line when the size check was first defaulted here.
        "filter": "",
        "refiner": "",
        "store": "",           # subclass of hooks.Store; empty -> SQLite temporal map
        "decisions_log": "",   # empty -> <package>/output/hook_decisions.jsonl
    },
    "visualization": {
        "strict_visibility": False,   # true -> min_visible_points defaults to 5
        "min_visible_points": 0,      # 0 -> 5 if strict else 1; 1 = draw partial (thin), 8 = full
        "depth_tol_abs": 0.10,        # depth-buffer tolerance, metres
        "depth_tol_rel": 0.05,
    },
    "perception": {
        # THE FRAME QUEUE, declared 2026-09-11. OFF at 0, which is what every run before this
        # did: perception waits for the motion gate and processes the live frame. Above 0,
        # frames are captured into a queue regardless of motion and each is processed on its
        # OWN transform, because a snapshot cannot be invalidated by motion after it.
        # MEASURED, and this is why it exists: two COMPLETE tours produced ONE and TWO cycles
        # out of 4344 frames each (20260911_133641, _140421).
        # CORRECTED 2026-09-11 by the first armed run: depth is NOT bounded by the TF buffer.
        # Full discards the oldest, so a popped frame's age is depth x CAPTURE interval
        # (measured 0.53 s), about 4.2 s at depth 8 -- not depth x cycle time. That run logged
        # no TF failure at all. What depth actually costs is STALENESS, and while the queue is
        # saturated it buys lag rather than coverage; `queue_age_s` on the per-cycle row is
        # the measurement.
        "frame_queue_max": 0,
        # A frame joins the queue only if the viewpoint moved this far since the last one
        # ACCEPTED. Translation and rotation are SEPARATE thresholds: the motion gate's own
        # score adds metres to radians, which is precisely why it cannot say "turning in
        # place is fine, driving is not". 0.26 rad is about 15 degrees.
        "frame_queue_min_translation_m": 0.25,
        "frame_queue_min_rotation_rad": 0.26,
        # GA-276. IoU-NMS cannot see a nested box: fully contained at a 5x size
        # difference gives IoU 0.2. Suppress on IoS (intersection over the SMALLER box)
        # as well. Measured 61 fully-contained same-class pairs in one run, every one
        # with IoU < 0.5. Set to 1.01 to disable containment suppression entirely.
        "containment_threshold": 0.85,
        # GA-288. Consecutive perception cycles whose VLM label call FAILED before the run is
        # ended. Mirrors association.input_silence_max_strikes (om6's watchdog), which the
        # owner approved for the same shape. One failed cycle is skipped LOUDLY and counted;
        # this many in a row means the VLM is gone, not blinking. 0 disables the guard and
        # restores crash-on-first-failure.
        "vlm_strikes_max": 3,
        # GA-164. Oldest frame get_synced_data will accept, seconds. Was a hardcoded 1.0
        # that no config could reach. At 1280x960 frames arrived a MEDIAN 7.14 s stale and
        # this check rejected all 1650 of them, so ZERO perception cycles ran in 17 minutes.
        # The backlog itself is fixed by QoS depth=1 (see utils.py); this stays 1.0 so the
        # freshness guarantee is unchanged, and is now a knob rather than a literal.
        "max_frame_age_s": 1.0,
        # GA-42. Far edge of the visible volume used for "seen but gone" removal. Was the
        # literal `min(depth_threshold, 1.8)` in perception_utils.py, so the 4.0 m default
        # never applied and objects beyond 1.8 m were never marked as gone. Same value, now
        # a knob.
        "fov_max_depth_m": 1.8,
        "backend": "local",  # "modal", "managed", "local"
        # Optional original Boxer pipeline. Its OWLv2 detector supplies the 2D boxes,
        # BoxerNet predicts world-frame OBBs, and the upstream tracker smooths them.
        "detector": "vlm",  # "vlm" | "boxer"
        "boxer": {
            "labels": "lvisplus",
            "threshold_2d": 0.20,
            "threshold_3d": 0.50,
            "nms_iou_threshold": 0.50,
            "precision": "auto",
            "depth_stride": 8,
            "max_depth_m": 10.0,
            "max_depth_points": 12000,
            "startup_timeout_s": 900,
        },
        "modal_endpoint": "",  # e.g. "https://<user>--lost3dsg-perception-predict.modal.run"
        "score_threshold": 0.15,
        "nms_threshold": 0.50,
        # GA-19: `reachability_strict` and `detect_while_moving` stood here; no code read either.
        # Socket timeout for a remote perception call, seconds. Was hardcoded at
        # 25.0 at one call site; the testing lane measured seven Modal cold starts
        # on 2026-08-30/31 at 25.3, 42.3, 45.8, 41.1, 26.6, 47.7 and 45.6 s, so
        # every one exceeded it and the first call after a cold container could
        # not succeed. The default below clears the measured maximum; raise it
        # here rather than in code if the distribution moves.
        "cloud_timeout_s": 60.0,
        "provider": "fal",   # managed backend when perception.backend is "managed"
        # Structural surfaces and openings already come from room geometry. Keep them
        # out of the whole-scene VLM response; set [] to let the model return them.
        # The GT RViz layer uses this same list to route semantic-GLB boxes into its
        # structural and actual-object displays. Keep architectural variants here too:
        # HM3D uses labels such as "shower wall" and "window frame", not only the
        # generic wall/door/window names.
        "excluded_labels": [
            "wall", "wall panel", "fireplace wall", "shower wall", "partition",
            "column", "compound wall", "recessed wall", "panel",
            "floor", "flooring", "shower floor",
            "ceiling", "shower ceiling", "ceiling dome",
            "door", "doorway", "door frame", "doorframe", "shower door frame",
            "window", "window frame", "window shutter",
            "bar", "air conditioner", "lamp",
            "stairs", "staircase", "railing", "stairs railing", "handrail",
        ],
    },
    # Execution settings for the batched bbox-fusion encoder inside perception_2.py, selected by
    # perception_parallel.enabled. The existing launch
    # still starts perception_2.py. Four spawned CPU processes are the portable
    # measured candidate; CUDA remains an explicit calibration arm.
    "perception_parallel": {
        "bbox_backend": "cpu_processes",  # sequential | cpu_processes | cuda
        "bbox_cpu_workers": 4,
        "bbox_cpu_chunksize": 1,
        "bbox_cuda_devices": [0],
        # 0 packs all eligible objects from the current frame into one tensor.
        # A positive value starts a new batch before this point count is exceeded.
        "bbox_cuda_max_batch_points": 0,
    },
    # *****
    # Date: 2026-11-18
    # Editor: WangZX
    # Remark: Added task defaults. Building = known scene with fixed tour (original behaviour);
    #         Exploration / ObjectNav = unknown-scene tasks. A config without this section falls back to Building.
    # *****
    "task": {
        "mode": "Building",          # Building | Exploration | ObjectNav
        # *****
        # Date: 2026-11-22
        # Editor: WangZX
        # Remark: Nav2 plans and drives from the RTAB-Map grid in Exploration / ObjectNav by default.
        # *****
        # 2026-12-02 WangZX: default hybrid (Nav2 on mapped floor + grid planner toward unmapped goals)
        "executor": "hybrid",        # hybrid | nav2 | primitive (grid planner) | navmesh (ground-truth follower)
        "max_duration_s": 1800.0,    # timeout fallback for task modes; unused by Building
        # *****
        # Date: 2026-11-24
        # Editor: WangZX
        # Remark: semantic_weight removed; the semantic weight is exploration.info_gain.w_sem.
        # *****
        "objectnav": {"target": "", "found_threshold": 0.80, "found_label_threshold": 0.75,
                      "max_pursuits": 3,   # 2026-11-25 WangZX: frontiers tried toward an unreachable target
                      # 2026-11-26 WangZX: direct pursuit of a confirmed target before frontiers
                      "direct_pursuit": True, "direct_min_progress_m": 0.5,
                      # 2026-12-14 WangZX: defer (not give up) a target with no reachable frontier yet
                      "unreachable_retry_s": 45.0, "unreachable_map_growth_m2": 2.0,
                      "unreachable_max_retries": 3, "unreachable_max_wait_s": 180.0,
                      "unreachable_other_side_m": 4.0,
                      # 2026-12-18 WangZX: a match with no stand-off near a same-label unreachable one shares its fate
                      "unreachable_region_m": 1.5,
                      # 2026-12-03 WangZX: end the task as soon as nothing selectable is left (event-based)
                      "give_up_when_exhausted": True,
                      # 2026-12-03 WangZX: heading mode (fov | scan360) and the dwell at the heading
                      "heading_mode": "fov", "heading_dwell_frames": 3,   # 2026-12-14 WangZX: 6 -> 3
                      # 2026-12-03 WangZX: turn cost of the heading choice; next goto chosen during the dwell
                      "heading_turn_cost": 0.3, "heading_preselect": True, "heading_settle_s": 0.5,
                      # 2026-12-16 WangZX: observe wait at each stop (perception processed, ranking updated)
                      "observe_wait": {"enabled": False, "timeout_s": 150.0, "graph_timeout_s": 30.0},
                      # ObjectNav-only fast local OWLv2 frontend for Task-Driven 3DSG (Building/Exploration ignore).
                      "task_driven_3dsg": {
                          "enabled": False,
                          "threshold": 0.22,
                          "target_threshold": 0.16,
                          "nms_iou_threshold": 0.50,
                          "precision": "auto",
                          "max_detections": 16,
                          "max_carriers": 12,
                          "min_box_frac": 0.02,
                          "max_box_frac": 0.98,
                          "vocab_topic": "/objectnav/task_vocab",
                          "pre_stop_confirm": True,
                          "pre_stop_min_approach_m": 2.0,
                          # 2026-12-18 WangZX: BoxerNet 3D boxes for the OWLv2 boxes (boxernet) or VitSAM (vitsam);
                          # Sara's confirmation view (target-focused VLM) on view frames, also used before STOP
                          "geometry": "vitsam",
                          "lift_threshold_3d": 0.5,
                          "lift_target_threshold_3d": 0.3,
                          "focus_confirmation": True,
                          "confirm_timeout_s": 40.0,
                          "pre_stop_timeout_s": 60.0,
                          "pre_stop_match_margin_m": 1.0,
                          # 2026-12-18 WangZX: STOP position consistency -- the pre-STOP check also runs for a
                          # near detection lifted onto the robot or close to a same-label unreachable object
                          "pre_stop_consistency": True,
                          "pre_stop_near_robot_m": 0.6,
                          "pre_stop_unreachable_radius_m": 2.5,
                          "base_furniture": [
                              "bed", "sofa", "couch", "chair", "table", "desk", "cabinet",
                              "counter", "refrigerator", "toilet", "sink", "bathtub",
                              "television", "wardrobe", "bookshelf", "dresser", "nightstand",
                              "lamp", "rug", "mirror",
                          ],
                      },
                      # 2026-12-15 WangZX: look-up frames after a heading dwell (hylr_verify.LOOK_UP_LABELS)
                      "look_up": {"enabled": True, "pitch_deg": 10.0, "frames": 3,
                                  "labels": ["window", "shutter", "shade", "curtain", "picture", "painting",
                                             "photo", "poster", "frame", "mirror", "clock", "tv", "television",
                                             "wardrobe", "closet", "refrigerator", "fridge", "cabinet", "shelf",
                                             "lamp"]},
                      # *****
                      # Date: 2026-12-10
                      # Editor: WangZX
                      # Remark: lifecycle P2 -- route-aware Hybrid (hylr_route.py). mode greedy = pre-P2 ranking.
                      # *****
                      "route": {"mode": "rpt", "coarse_res_m": 0.3, "unknown_cost": 1.75,
                                "max_vertices": 8, "hysteresis": 0.9, "anchor_viewpoints": 3,
                                "anchor_view_m": 1.2, "anchor_cover_max": 0.8, "anchor_min_p": 0.02,
                                "free_thresh": 25, "occ_thresh": 65, "geo_weight": 0.5,
                                "p_model": "elements"},
                      # *****
                      # Date: 2026-12-14
                      # Editor: WangZX
                      # Remark: lifecycle P3 -- Monitor / Rectify + M_E (hylr_rectify.RECOVERY_DEFAULTS).
                      #         mode off = pre-P3 behaviour.
                      # *****
                      "recovery": {"mode": "hylr", "stuck_window_s": 20.0, "stuck_min_move_m": 0.5,
                                   "oscillation_targets": 4, "oscillation_radius_m": 0.5,
                                   "repeat_fail_radius_m": 1.0, "repeat_fail_count": 2,
                                   "l1_success_s": 30.0, "l1_success_move_m": 1.0,
                                   "expect_min_ratio": 0.5, "expect_min_pred": 0.05, "expect_settle_s": 3.0,
                                   "l2_window_s": 120.0, "l2_success_cover": 0.8, "l2_skip_radius_m": 0.5,
                                   "l3_room_explored": 0.7, "l3_min_p": 0.15, "l3_quiet_s": 60.0,
                                   "l3_unclassified_wait_s": 45.0, "l3_confirm_s": 120.0,
                                   "z_alarm": 0.05, "stagnation_visits": 3, "stagnation_radius_m": 1.0,
                                   "stagnation_dz": 0.01, "l4_window_s": 90.0,
                                   "top_n": 5, "sim_reuse": 0.85, "rho_plus": 0.7, "rho_minus": 0.3, "n_min": 2,
                                   "alpha_rho": 0.6, "alpha_n": 0.4, "capacity": 500, "llm_max_calls": 2,
                                   "llm_timeout_s": 60.0,
                                   "experience_write": True,
                                   # 2026-12-14 WangZX: L2/verify (hylr_verify.VERIFY_DEFAULTS)
                                   "verify_border_px": 4, "verify_min_side_px": 40, "verify_min_area": 0.004,
                                   "verify_match_m": 0.6, "verify_view_m": 1.2, "verify_window_s": 75.0,
                                   "verify_negatives": 2, "verify_pad": 0.6, "verify_crop_px": 448,
                                   # 2026-12-15 WangZX: look_up_view and large one-side cuts
                                   "verify_large_area": 0.12, "verify_look_max_m": 3.0},
                      # *****
                      # Date: 2026-11-25
                      # Editor: WangZX
                      # Remark: HyLR anchor template cache; enabled false = the LOST + geometry behaviour.
                      # *****
                      "anchor": {"enabled": False, "cache_path": "", "online_cache_path": "",
                                 "online_llm": True, "nn_threshold": 0.80, "scan_wait_s": 60.0,
                                 "vlm_confirm": "all", "aligner": "", "sun_prior": True,   # 2026-12-02 WangZX: SUN RGB-D b0
                                 # 2026-11-25 WangZX: controller hold and the online Prompt-B budget
                                 "hold_s": 90.0, "llm_timeout_s": 90.0, "llm_retries": 0,
                                 # *****
                                 # Date: 2026-12-14
                                 # Editor: WangZX
                                 # Remark: mode L in the background (llm_async; llm_wait_s = how long the episode
                                 #         waits for it after Prompt B goes out, 0 = start on the fallback at once);
                                 #         one streamed attempt of llm_timeout_s (old: 30 s x 2, always timed out)
                                 # *****
                                 "llm_async": True, "llm_wait_s": 0.0,
                                 # 2026-11-27 WangZX: template write-back on task success
                                 "learn": True, "learn_n0_offline": 10.0, "learn_n0_online": 3.0,
                                 # *****
                                 # Date: 2026-12-14
                                 # Editor: WangZX
                                 # Remark: target confirmation -- vlm_confirm all | confusable (old true) | off,
                                 #         retry after a VLM failure; FOUND size check at confirmation
                                 # *****
                                 "vlm_retry_s": 20.0, "size_gate": "found", "size_severe_factor": 2.0},
                      # 2026-12-02 WangZX: from Sara (fbdb3d0), detection freshness for the found decision
                      "observation_max_age_s": 20.0,
                      # 2026-12-02 WangZX: FOUND disjointness veto on target matches
                      "disjoint_veto": True,
                      # 2026-12-03 WangZX: same-group candidates judged by the VLM (yes/no)
                      "group_candidates": True, "group_label_threshold": 0.6,
                      # 2026-12-02 WangZX: re-observation on arrival off (pre-merge rule)
                      "arrival_reobserve": False,
                      # *****************************************************************************
                      # Date: 2026-12-10
                      # Editor: WangZX
                      # Remark: HyLR lifecycle ablation switches + parameters (P0 memory, P1 posterior);
                      #         values = hylr_belief.LIFECYCLE_DEFAULTS. Pre-2026-12-10 behaviour:
                      #         belief hard, confirm oneshot, reject_memory False.
                      # *****************************************************************************
                      "lifecycle": {
                          "belief": "bayes", "confirm": "evidence", "reject_memory": True, "s_score": "decoupled", "s_w_target": 0.6, "s_w_room": 0.4,
                          "s_related_lo": 0.4, "s_related_hi": 0.75, "s_related_max": 0.5, "s_room_adjacent_m": 1.0,
                          "memory_write": True, "episode_record": True, "memory_dir": "",
                          "alpha_detect": 0.85, "detect_full_m": 1.8, "detect_zero_m": 3.5,
                          "view_cell_m": 0.5, "view_heading_deg": 30.0, "carrier_match_m": 0.6,
                          "room_coverage_region": 0.9, "room_coverage_residual": 0.5,
                          "undiscovered_floor": 0.1,
                          "expected_rooms": {"kitchen": 1.0, "living_room": 1.0, "dining_room": 1.0,
                                             "bathroom": 1.5, "bedroom": 2.0, "office": 1.0, "hallway": 1.0,
                                             "entryway": 1.0, "laundry_room": 1.0, "closet": 1.0,
                                             "garage": 1.0, "balcony": 1.0, "default": 1.0},
                          "z_alarm": 0.05,
                          "p_accept": 0.9, "p_reject": 0.1, "exact_label": 0.9, "prior_exact": 0.85,
                          "prior_exact_clear": 0.92, "prior_pass": 0.6, "prior_group": 0.3,
                          "lr_redetect": [0.8, 0.3], "max_redetections": 2,
                          "lr_vlm_yes": [0.9, 0.2], "lr_vlm_no": [0.1, 0.8],
                          "reject_radius_m": 0.5, "learn_min_belief": 0.95}},
                      # *****************************************************************************
    },
    # *****
    # Date: 2026-11-19
    # Editor: WangZX
    # Remark: Frontier extraction defaults (frontier_node.py); a config without this section uses them.
    # *****
    "exploration": {
        "frontier": {
            "enabled": True,
            "rate_hz": 1.0,
            "free_thresh": 25,
            "occ_thresh": 65,
            "robot_radius_m": 0.20,
            "min_frontier_size_m": 0.3,
            "max_frontier_length_m": 2.0,
            "min_unknown_area_m2": 0.10,
            # *****
            # Date: 2026-11-19
            # Editor: WangZX
            # Remark: Live-test additions: robot snapping over the camera blind zone, and ray-tracing seam filling.
            # *****
            "start_search_radius_m": 1.5,
            "fill_gap_m": 0.15,
            # *****
            # Date: 2026-11-20
            # Editor: WangZX
            # Remark: Camera blind zone clearing around visited poses (fake frontier ring around the robot).
            # *****
            "blind_radius_m": 1.0,
            "visit_spacing_m": 0.25,
        },
        # *****
        # Date: 2026-11-22
        # Editor: WangZX
        # Remark: CRMI information gain defaults (info_gain_node.py); a config without this section uses them.
        # *****
        "info_gain": {
            "enabled": True,
            "min_period_s": 2.0,
            "w_geo": 1.0,
            "w_sem": 0.0,
            "room_min_target_samples": 30,
            "distance_decay_per_m": 0.25,
            "unreachable_factor": 0.5,
            "auto_goto": False,
            # *****
            # Date: 2026-11-24
            # Editor: WangZX
            # Remark: max_range_m is the sensing range of both gains and of the BEV cone (= rtabmap RangeMax).
            # *****
            "sensor": {"max_range_m": 4.0, "n_beams": 180, "z_step_m": 0.1, "sigma_hit_m": 0.1,
                       "z_hit": 0.7, "z_short": 0.1, "z_max": 0.1, "z_rand": 0.1, "lambda_short": 0.2},
            "belief": {"cell_m": 0.2, "n_bins": 10, "known_confidence": 20.0, "stop_prob": 0.001,
                       "dedup_cells": True},
        },
        # *****
        # Date: 2026-11-22
        # Editor: WangZX
        # Remark: Grid planner and exploration auto-mode defaults (exploration_controller_node.py, feed executor
        #         primitive); a config without these sections uses them.
        # *****
        "planner": {
            "robot_radius_m": 0.20,
            "preferred_clearance_m": 0.60,
            "clearance_weight": 5.0,
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Unknown cells near observed free space are traversable at a higher cost (grid_planner).
            # *****
            "allow_unknown": True,
            "unknown_cost": 3.0,
            "unknown_reach_m": 0.5,
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Partial paths towards an unreachable goal (grid_planner.plan_partial).
            # *****
            "allow_partial": True,
            "partial_min_progress_m": 0.3,
            "snap_radius_m": 1.5,
            "simplify_tol_m": 0.10,
            "replan_period_s": 1.0,
            "topology_enabled": True,
            "topology_topic": "/rtabmap/mapGraph",
            "topology_start_snap_m": 1.0,
            "topology_goal_snap_m": 0.8,
        },
        "auto": {
            "start_enabled": True,
            "poll_hz": 5.0,
            "candidate_wait_s": 8.0,
            "min_candidate_utility": 0.0,
            "viewpoints_need_utility": True,   # 2026-12-03 WangZX: viewpoints must exceed min_candidate_utility too
            "max_failures": 2,
            "blacklist_radius_m": 0.5,
            "lookahead_m": 0.4,
            "goal_tol_m": 0.3,
            "stuck_frames": 5,
            "progress_radius_m": 0.2,
            # 2026-12-10 WangZX: Nav2 cool-down after repeated instant goal failures (0 cooldown = off)
            "nav2_fail_fast_s": 0.5, "nav2_fail_window_s": 60.0,
            "nav2_fail_count": 3, "nav2_cooldown_s": 60.0,
            "progress_timeout_s": 12.0,
            "path_wait_s": 5.0,
        },
        # *****
        # Date: 2026-11-23
        # Editor: WangZX
        # Remark: Negative obstacle filter defaults (negative_obstacle_node.py); a config without it uses them.
        # *****
        "negative_obstacles": {
            "enabled": True,
            "cloud_topic": "/rtabmap/cloud_map",
            # 2026-12-01 WangZX: 1.0 -> 2.0; the BEV draws this map and 1 Hz lagged behind the robot
            # while process() only costs 19-171 ms (~30 ms median), measured on run 20261201_145622
            "rate_hz": 2.0,
            "drop_m": 0.15,
            "floor_band_m": 0.10,
            "min_points": 2,
            "floor_ratio": 0.5,
            "grow_max_m": 1.5,
            "close_radius_m": 0.10,
            "keep_radius_m": 0.6,
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: False-positive guards of negative_obstacle_node.negative_mask.
            # *****
            "min_seed_area_m2": 0.05,
            "floor_neighbors": 4,
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Ramp tolerance of negative_obstacle_node.continuous_ground.
            # *****
            "max_step_m": 0.07,
            "gap_bridge_m": 0.10,
            # *****
            # Date: 2026-11-23
            # Editor: WangZX
            # Remark: Overhead obstacle clearing of negative_obstacle_node.overhead_cells.
            # *****
            "clear_overhead": True,
            "ground_max_m": 0.25,
            "overhead_min_m": 1.5,
        },
    },
}


def _merge(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        out[k] = _merge(base[k], v) if isinstance(base.get(k), dict) and isinstance(v, dict) else v
    return out


def _load():
    """Return (config, path_actually_read). The path is None when no file was found
    and the defaults are in force.

    GA-52: this computed `path` as a local and discarded it, so no artefact recorded
    which yaml a run had loaded or what value was in force, and no care taken at run
    time could recover it afterwards. A path that merely EXISTS does not prove it is
    the one that was read, which is why the "not found" case returns None rather than
    the location that was searched.
    """
    path = os.environ.get(
        "GRAPH_API_CONFIG",
        next((str(p) for p in [
            __import__("pathlib").Path(__file__).resolve().parents[3] / "config/graphapi.yaml",
            __import__("pathlib").Path("/graph_api/config/graphapi.yaml"),
            __import__("pathlib").Path(__file__).parent / "config.yaml",
        ] if p.is_file()), os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")),
    )
    if not os.path.exists(path):
        return dict(_DEFAULTS), None, None
    import yaml
    with open(path) as f:
        cfg = _merge(_DEFAULTS, yaml.safe_load(f) or {})

    # A LOCAL OVERRIDE, MERGED AND ANNOUNCED. `config.local.yaml` beside the tracked config is
    # gitignored and wins key by key. It exists so a deployment can wire ITS OWN extension --
    # hooks.search_paths and hooks.filter -- without the shared repository naming a package or a
    # path that only one machine has. The tracked config once carried both, so a clean clone
    # depended on a checkout nobody else had.
    #
    # ANNOUNCED, because a silent config change is the fault this file already carries a comment
    # about: the returned path is the tracked file, so a bundle recording only that path would say
    # nothing about the override. The keys it touched are printed and returned.
    local = os.path.join(os.path.dirname(os.path.abspath(path)), "config.local.yaml")
    if os.environ.get("GRAPHAPI_RESOLVED_CONFIG") != "1" and os.path.exists(local):
        with open(local) as f:
            over = yaml.safe_load(f) or {}
        if over:
            cfg = _merge(cfg, over)
            _keys = sorted(f"{k}.{sk}" if isinstance(v, dict) else k
                           for k, v in over.items() for sk in (v if isinstance(v, dict) else [k]))
            # TO STDERR, NOT STDOUT. The announcement is a message, not a value, and the
            # launcher CAPTURES this program's stdout to read the merged-config sha
            # (run_sim.sh, `--print-merged-sha`). On stdout the line landed INSIDE the JSON
            # string in run_metadata.json, newline and all, and the launcher then refused the
            # bundle with "run_metadata.json is not valid JSON". Measured 2026-09-10 on the first
            # run that ever used a local override -- the feature that makes the override honest
            # broke the metadata of every run that used it.
            print(f"[config] local override {local} in force: {', '.join(_keys)}",
                  file=sys.stderr, flush=True)
            # THE PATH RETURNED IS A PATH, AND THE OVERRIDE IS ITS OWN VALUE. This used to return
            # f"{path} + {local}" to keep the override visible, and that string is not openable:
            # preflight probe a2 opens CFG_PATH to prove the container loaded the file the launcher
            # intended, so with an override in force a2 raised FileNotFoundError on
            # "<config> + <local>" and SKIPPED -- and a skipped probe fails the gate. Measured
            # 2026-09-10 on Gin, where install.sh writes a local override precisely because there
            # is no labelling credential there, so the thing that made the machine runnable was
            # the thing that stopped it passing. This module's OWN self-check disagreed with the
            # old form too (`assert CFG_PATH is None or os.path.exists(CFG_PATH)`).
            # The override stays visible: it is returned separately and recorded separately.
            return cfg, path, local
    return cfg, path, None


# CFG_PATH is the file that was read, or None when the defaults are in force. A
# consumer that logs the configuration must log this beside the values, or the two
# arms of an ablation are indistinguishable in the bundle.
#
# CFG_LOCAL_PATH is the local override that won over it, or None. It is a SEPARATE value rather
# than part of CFG_PATH because CFG_PATH must stay openable -- see the comment at the return.
# A consumer that records the configuration must record BOTH, or an overridden run and a plain
# one look the same in the bundle.
CFG, CFG_PATH, CFG_LOCAL_PATH = _load()


def habitat_value(key):
    """Return one Habitat setting with its command-line environment override.

    Host-side tools such as scene_script.py are also run outside ROS and need
    the same precedence as the launch scripts: a per-run environment value
    wins over config.yaml, while the merged config remains the default.
    """
    env_key = {
        "scene": "HABITAT_SCENE",
        "scene_dataset": "HABITAT_SCENE_DATASET",
        "nav_scene": "HABITAT_NAV_SCENE",
        "nav_scene_dataset": "HABITAT_NAV_SCENE_DATASET",
        "nav_navmesh": "HABITAT_NAVMESH",
    }.get(key)
    if env_key and os.environ.get(env_key, "").strip():
        return os.path.expanduser(os.environ[env_key].strip())
    try:
        return CFG["habitat"][key]
    except KeyError as exc:
        raise KeyError(f"configurazione habitat.{key} mancante") from exc


# Backward compatibility: utils.py does `import config` / `config.simulation`.
simulation = CFG["simulation"]


def vlm_completion_kwargs(vlm_cfg=None):
    """Return provider-specific completion options without hard-coding a backend.

    llama.cpp accepts ``chat_template_kwargs.enable_thinking`` through the OpenAI client's
    ``extra_body`` argument.  Other compatible providers can still supply their own body through
    ``vlm.extra_body``; an empty result keeps the historical request unchanged.
    """
    vlm = (CFG.get("vlm") or {}) if vlm_cfg is None else (vlm_cfg or {})
    extra = dict(vlm.get("extra_body") or {})
    # This option is specific to llama.cpp chat templates. The official OpenAI
    # endpoint rejects it as an unknown request argument, even inside extra_body.
    from urllib.parse import urlparse
    host = (urlparse(str(vlm.get("base_url") or "")).hostname or "").lower()
    if host == "api.openai.com":
        extra.pop("chat_template_kwargs", None)
        if not extra:
            return {}
    if vlm.get("enable_thinking") is False and host not in {"api.openai.com"}:
        template = dict(extra.get("chat_template_kwargs") or {})
        template["enable_thinking"] = False
        extra["chat_template_kwargs"] = template
    return {"extra_body": extra} if extra else {}


def world_frame():
    """Return the configured frame shared by perception, markers and the robot BEV."""
    return str((CFG.get("tf") or {}).get("world_frame") or "map")


def visibility(live=None):
    """Resolve the overlay visibility gate to ``(min_visible_points, tol_abs, tol_rel)``.

    `live` is the simulator host's /set_config state (habitat_feed_host.CTRL.config),
    which wins over the yaml. Those values arrive as URL query strings — "true", "5" —
    so nothing here may assume a real bool/int came out of the yaml.
    """
    viz = {**_DEFAULTS["visualization"], **(CFG.get("visualization") or {}), **(live or {})}

    def _num(key, cast, default):
        try:
            return cast(viz.get(key, default))
        except (TypeError, ValueError):
            return default

    strict = str(viz.get("strict_visibility", False)).strip().lower() in ("true", "1", "yes")
    # The host seeds min_visible_points on startup, so it is never absent and a
    # "default when missing" would make the strict toggle a no-op. Strict is a floor
    # instead: at least 5 of the 9 projected corners, and the slider may only raise it.
    min_vis = _num("min_visible_points", int, 0) or 1
    return (max(min_vis, 5) if strict else min_vis,
            _num("depth_tol_abs", float, 0.10),
            _num("depth_tol_rel", float, 0.05))


MOTION_GATE_OPEN = 4.0
MOTION_GATE_STOP_AND_LOOK = 0.05


def motion_gate(frame_queue_max: int, explicit=None):
    """-> (threshold, source, refusal). The motion gate tied to the frame queue.

    `frames.motion_position_threshold` decides whether perception_2 calls itself MOVING, which
    gates whether a detection cycle runs. `perception.frame_queue_max` decides whether a frame is
    processed live or from a queue on the transform captured with it. They answer one question
    from two ends, and on 2026-09-12 two people set them independently while fixing one fault.

    LEFT INDEPENDENT THEY HAVE A SILENT BAD CORNER: queue OFF with the threshold still 4.0 fires
    cycles while driving, and object_manager_6 discards every resulting pair as "observed during
    motion" -- zero objects, from a configuration that reads as the old conservative setting.

    `explicit` is the config value or MOTION_POSITION_THRESHOLD, and None means "derive it".
    `refusal` is a message when the pair is incoherent, else None; the caller decides to exit.
    """
    if explicit is None:
        return ((MOTION_GATE_OPEN if frame_queue_max > 0 else MOTION_GATE_STOP_AND_LOOK),
                "derived", None)
    value = float(explicit)
    refusal = None
    if frame_queue_max == 0 and value > MOTION_GATE_STOP_AND_LOOK * 4:
        refusal = (f"perception.frame_queue_max is 0 (frames processed live) but the motion gate "
                   f"is {value} -- cycles would fire while moving and object_manager_6 would "
                   f"discard every pair as 'observed during motion'. Set "
                   f"frames.motion_position_threshold to about {MOTION_GATE_STOP_AND_LOOK} for "
                   f"stop-and-look, or turn the frame queue on.")
    return value, "explicit", refusal


if __name__ == "__main__":
    assert CFG["vlm"]["model"], CFG
    # THE MOTION GATE FOLLOWS THE QUEUE when nothing sets it, and the tracked config sets nothing.
    assert CFG["frames"]["motion_position_threshold"] is None, CFG["frames"]
    assert motion_gate(8, None) == (MOTION_GATE_OPEN, "derived", None)
    assert motion_gate(0, None) == (MOTION_GATE_STOP_AND_LOOK, "derived", None)
    # An explicit value wins in BOTH directions -- this ties the defaults, it does not take the
    # knob away.
    assert motion_gate(8, 0.05)[:2] == (0.05, "explicit")
    assert motion_gate(8, "1.5")[:2] == (1.5, "explicit")      # env vars arrive as strings
    # ... but the incoherent pair is named rather than run.
    assert motion_gate(0, 4.0)[2] is not None
    assert motion_gate(0, 0.05)[2] is None
    assert motion_gate(8, 4.0)[2] is None                      # high gate WITH the queue is fine
    assert abs(sum(CFG["similarity"].values()) - 1.0) < 1e-6, CFG["similarity"]
    assert _merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 9}}) == {"a": {"b": 9, "c": 2}}
    # visibility(): the host sends query STRINGS, and they must win over the yaml
    assert visibility({"min_visible_points": "7"})[0] == 7
    assert visibility({"strict_visibility": "false"})[0] == 1
    assert visibility({"depth_tol_abs": "0.25"})[1] == 0.25
    assert visibility({"min_visible_points": "junk"})[0] == 1       # garbage never raises
    assert visibility()[1:] == (0.10, 0.05)
    # strict is a floor, not a default: it must bite even though the host always
    # seeds min_visible_points, and the slider may raise it but not lower it
    assert visibility({"strict_visibility": "true", "min_visible_points": "1"})[0] == 5
    assert visibility({"strict_visibility": "true", "min_visible_points": "8"})[0] == 8
    # BOTH must be openable when set. The whole point of splitting them is that a consumer can
    # open either one; a value that only looks like a path is what broke probe a2.
    assert CFG_PATH is None or os.path.exists(CFG_PATH), CFG_PATH
    assert CFG_LOCAL_PATH is None or os.path.exists(CFG_LOCAL_PATH), CFG_LOCAL_PATH
    print("config OK:", {k: (list(v) if isinstance(v, dict) else v) for k, v in CFG.items()})
    print("config loaded from:", CFG_PATH if CFG_PATH else "<defaults, no file found>")
    print("local override:   ", CFG_LOCAL_PATH if CFG_LOCAL_PATH else "<none>")
