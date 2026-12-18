import logging
import http.client
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from config import CFG
from box_view import pca_oriented_box as _fit_pca_oriented_box
from cv_utils import _apply_transform, _filter_object_points
from detection_types import Detection


# RViz is an inspection surface: when the filtered point set has any measurable XY
# anisotropy, keep its PCA axis even for a clipped mask.  A clipped mask is recorded as a
# warning below, but suppressing its OBB made RViz silently fall back to an AABB for exactly
# the objects the operator was trying to inspect.  The shared fitter still rejects truly
# degenerate point sets; 1.0 only removes the arbitrary visual stability gate.
RVIZ_PCA_MIN_ANISOTROPY = 1.0


def _native_boxer_bbox(box):
    """Validate a world-frame Boxer prediction and keep its center/extent contract."""
    center = np.asarray(box["center"], dtype=float)
    extents = np.asarray(box["extents"], dtype=float)
    lower = np.asarray(box["aabb_min"], dtype=float)
    upper = np.asarray(box["aabb_max"], dtype=float)
    yaw, confidence = float(box["yaw"]), float(box["confidence"])
    vectors = (center, extents, lower, upper)
    if (any(v.shape != (3,) or not np.all(np.isfinite(v)) for v in vectors)
            or not np.isfinite(yaw) or not np.isfinite(confidence)
            or np.any(extents <= 0) or np.any(upper <= lower)):
        raise ValueError("Boxer geometry must have finite coordinates and positive extents")
    return {
        "x_min": float(lower[0]), "x_max": float(upper[0]),
        "y_min": float(lower[1]), "y_max": float(upper[1]),
        "z_min": float(lower[2]), "z_max": float(upper[2]),
        "yaw": yaw, "oriented_center": center.tolist(),
        "oriented_extents": extents.tolist(), "has_orientation": True,
        "boxer_confidence": confidence,
    }


def mask_touches_border(mask, margin_px=2):
    """True when the mask has a pixel within `margin_px` of any image edge — i.e. the
    object very likely continues OUTSIDE the frame and the mask is a clipped wedge.

    GA-315. PCA on a wedge can return its hypotenuse: a right isosceles triangle has an
    eigenvalue ratio of 3.0 and a principal axis at 45 degrees, whatever the object's real
    axis. The predicate is retained as provenance for the visualisation warning; the RViz
    path still emits the measured PCA box because its purpose is to expose the geometry that
    was actually used by the detector.

    The 2D box could stand in for the mask, but the wedge is in the raw mask (re-lifts of
    the depth PNGs reproduce the archived yaws to 1.8 degrees), so the mask is the instrument."""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[:, :, 0]
    k = max(int(margin_px), 1)
    return bool(m[:k].any() or m[-k:].any() or m[:, :k].any() or m[:, -k:].any())


def pca_oriented_box(pts_map, min_anisotropy=1.2, top_fraction=0.2, top_min_points=30):
    """Compatibility wrapper around the shared, exact PCA box fitter.

    ``top_fraction`` and ``top_min_points`` remain in the signature for callers from older
    builds, but are intentionally ignored. Fitting a top-surface rectangle and using trimmed
    percentiles made the orientation and the extents describe different subsets of one mask.
    The shared fitter uses the complete filtered point set and exact projections instead.
    """
    del top_fraction, top_min_points
    return _fit_pca_oriented_box(pts_map, min_anisotropy=min_anisotropy)


def _backend_health_no_roundtrip(backend, backend_type):
    """LAT-4. Telemetry must never add a network round trip to the detect path.

    `backend.health()` was called once per cycle to fill one telemetry field. On the HTTP
    client that is a SECOND Modal request beside the detection itself -- ~1.5 s warm, and a
    cold container turns it into tens of seconds for a field nobody controls anything with.

    The HTTP client already caches its last result in `last_health`, refreshed by whoever
    probes it deliberately, so the field is served from that. With no probe yet the value is
    reported as UNKNOWN rather than as reachable: this path cannot tell, and writing `True`
    here would be the telemetry asserting something it did not measure.

    Local and provider backends compute their health from state already in memory, with no
    I/O at all, so they are still called directly.
    """
    if backend is None or not hasattr(backend, "health"):
        return {"reachable": True, "type": backend_type}
    if hasattr(backend, "health_url"):          # the HTTP client: cached only, never probed here
        cached = getattr(backend, "last_health", None)
        if cached:
            return dict(cached, source="cached (LAT-4: not probed on the detect path)")
        return {"reachable": None, "type": backend_type,
                "source": "not probed on the detect path (LAT-4)"}
    return backend.health()


class DetectionPipelineMixin:
    def run_detection(self, camera_data):
        self.log_both("info", "=== START DETECTION ===")
        t_cycle_start = time.time()
        self._refresh_room_geometry_if_available()

        if self._abort_if_moving("detection startup"):
            return []

        # None on the local path, and None is the honest value there: a local backend makes
        # no request, so there is no wire time to report. 0.0 would read as "measured zero".
        client_timings = None
        t_clip = 0.0
        clip_reported = False
        backend = getattr(self, "perception_backend", None)
        backend_type = CFG.get("perception", {}).get("backend", "local").lower()
        detector_type = CFG.get("perception", {}).get("detector", "vlm").lower()

        boxer_timing = {"owl": 0.0, "boxernet": 0.0}
        t_vlm = 0.0
        target = None
        deadline = None
        # 2026-12-18 WangZX: native (BoxerNet) 3D boxes -- the Boxer detector, or the task-driven OWLv2 + lift
        native_3d = detector_type == "boxer"
        if detector_type == "boxer":
            if backend_type != "local":
                raise RuntimeError("perception.detector=boxer requires perception.backend=local")
            if getattr(self, "boxer_runtime", None) is None:
                raise RuntimeError("Boxer is selected but its runtime was not initialized")
            semantic_by_index = {}
            semantic_wall_s = [0.0]
            semantic_future = [None]
            deadline = None
            budget_s = float((CFG.get("vlm") or {}).get("boxer_frame_timeout_s") or 0)
            target = camera_data.get("_confirmation_target")
            confirmation_executor = getattr(self, "_confirmation_vlm_executor", None)
            executor = (confirmation_executor if target and confirmation_executor is not None
                        else self._vlm_executor)

            def classify_proposals(proposals):
                nonlocal deadline
                # Run one batch VLM request while BoxerNet computes 3D boxes.
                semantic_wall_s[0] = time.time()
                deadline = time.monotonic() + budget_s if budget_s > 0 else None
                semantic_future[0] = executor.submit(
                    self._classify_boxer_frame, camera_data["rgb"], proposals, target, deadline)

            result = self.boxer_runtime.infer(
                camera_data["rgb"], camera_data["depth"], camera_data["camera_info"],
                camera_data["transform"], on_boxes_2d=classify_proposals,
            )
            if semantic_future[0] is not None:
                future = semantic_future[0]
                if confirmation_executor is not None and not target and "_queued_at_mono" in camera_data:
                    self._wait_for_exploration_vlm(future, camera_data, deadline)
                    if camera_data.get("_superseded_by_confirmation"):
                        future.cancel()
                        return []
                try:
                    remaining = None if deadline is None else deadline - time.monotonic()
                    if remaining is not None and remaining <= 0:
                        raise TimeoutError("Boxer frame VLM budget exhausted")
                    semantic_by_index.update(future.result(timeout=remaining))
                except Exception as exc:
                    future.cancel()
                    self.log_both(
                        "error", f"[BOXER] full-frame VLM attributes failed: "
                        f"{type(exc).__name__}: {str(exc)[:200]}")
                    if target or deadline is not None:
                        camera_data["_boxer_vlm_failed"] = True
                    if isinstance(exc, TimeoutError) or (
                            deadline is not None and time.monotonic() >= deadline):
                        camera_data["_boxer_vlm_timed_out"] = True
                semantic_wall_s[0] = time.time() - semantic_wall_s[0]
            boxer_timing.update(result.get("timing_ms") or {})
            t_vlm = semantic_wall_s[0]
            scene_objects = []
            for item in (() if camera_data.get("_boxer_vlm_failed") else result.get("detections", [])):
                proposal_index = int(item.get("proposal_index", -1))
                semantic = semantic_by_index.get(proposal_index) or {}
                if target and not semantic:
                    continue
                # The VLM decides the semantic label; proposal_index binds its answer
                # to the detector's exact box. OWLv2's label is only a visual hint.
                label = str(semantic.get("label") or "unknown").strip()
                if label.lower() in ("", "unknown", "none", "n/a"):
                    label = "unknown"
                scene_objects.append(SimpleNamespace(
                    label=label,
                    bbox=tuple(item["bbox"]),
                    score=item.get("score"),
                    boxer_bbox_3d=item.get("box_3d"),
                    description=semantic.get("description", "unknown"),
                    color=semantic.get("color", "unknown"),
                    material=semantic.get("material", "unknown"),
                    shape="unknown",
                ))
            self.log_both(
                "info", f"[BOXER] {len(scene_objects)} native 3D proposals with VLM attributes",
            )
            if not scene_objects and not target and not camera_data.get("_boxer_vlm_failed"):
                self.log_both("warn", "[BOXER] no 3D proposals survived BoxerNet")
                return []
        elif getattr(self, "task_driven_owlv2", None) is not None:
            # ObjectNav-only fast local OWLv2 frontend: target + template carriers + base furniture.
            # Building and Exploration modes never set self.task_driven_owlv2.
            # 2026-12-18 WangZX: + BoxerNet 3D boxes (geometry: boxernet) and the target-focused confirmation view
            target = camera_data.get("_confirmation_target")
            scene_objects, td_timing, t_vlm, native_3d = self._task_driven_detect(camera_data)
            boxer_timing.update(td_timing)
            owl_ms = td_timing.get("owl", 0.0)
            self._vlm_status = {
                "status": "ok",
                "model": "owlv2-task-driven",
                "latency_ms": round(owl_ms, 1),
            }
            if not scene_objects:
                self.log_both("info", f"[TASK-3DSG][OWLv2] 0 detections ({owl_ms:.1f}ms)")
                return []
            self.log_both(
                "info",
                f"[TASK-3DSG][OWLv2] {len(scene_objects)} detections ({owl_ms:.1f}ms"
                + (f", BoxerNet {td_timing.get('boxernet', 0.0):.1f}ms" if native_3d else "") + "): "
                f"{[o.label for o in scene_objects[:8]]}",
            )
        else:
            t0 = time.time()
            scene_objects = self._extract_scene_objects(camera_data["rgb"])
            if not scene_objects:
                return []
            t_vlm = time.time() - t0

        if backend_type != "local":
            if backend is None:
                raise RuntimeError(
                    f"perception backend {backend_type!r} was selected but no backend was constructed"
                )
            t0 = time.time()
            try:
                detections, cloud_timings = backend.segment_scene(
                    camera_data["rgb"], scene_objects)
            except (TimeoutError, OSError, http.client.HTTPException, RuntimeError) as exc:
                # A transient remote segmentation failure skips one cycle and is counted;
                # repeated failures terminate the run instead of silently substituting data.
                self._det_strikes = getattr(self, "_det_strikes", 0) + 1
                strikes_max = int(CFG.get("perception", {}).get("detector_strikes_max", 3))
                self._detector_status = {
                    "status": "unreachable",
                    "backend": backend_type,
                    "error": f"{type(exc).__name__}: {str(exc)[:260]}",
                    "consecutive_failures": self._det_strikes,
                    "strikes_max": strikes_max,
                }
                self.log_both(
                    "error",
                    f"[SEGMENTATION] segment_scene FAILED ({type(exc).__name__}: "
                    f"{str(exc)[:160]}); cycle skipped; strike "
                    f"{self._det_strikes}/{strikes_max}",
                )
                if strikes_max > 0 and self._det_strikes >= strikes_max:
                    self.log_both(
                        "error",
                        f"[SEGMENTATION] ENDING THE RUN: the perception service failed "
                        f"on {self._det_strikes} consecutive cycles.",
                    )
                    for handler in list(logging.getLogger().handlers):
                        try:
                            handler.flush()
                        except Exception:
                            pass
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)
                if strikes_max <= 0:
                    raise
                return []
            self._det_strikes = 0
            t_cloud = time.time() - t0
            client_timings = cloud_timings.get("client")
            if len(detections) == 0:
                raise RuntimeError(
                    "segmentation backend returned no masks for a non-empty VLM scene"
                )
            # Masks without a segmentation timing are a broken backend contract. There
            # is deliberately no detector timing: the VLM supplied the only boxes.
            missing = [k for k in ("sam2",) if k not in cloud_timings]
            if missing:
                raise RuntimeError(
                    f"perception backend returned no timing for {missing}; refusing to "
                    f"estimate it from the wall clock "
                    f"(reported keys: {sorted(cloud_timings)})"
                )
            t_owlv2 = 0.0
            t_nms = 0.0
            nms_reported = False
            t_sam = cloud_timings["sam2"] / 1000.0
            t_backend_overhead = max(0.0, t_cloud - (t_owlv2 + t_nms + t_sam))
            server_total = cloud_timings.get("total")
            server_total_reported = server_total is not None
            t_wire = max(0.0, t_cloud - server_total / 1000.0) if server_total_reported else None
        else:
            # Boxer includes the original OWLv2 detector and BoxerNet in this local path.
            t_owlv2 = boxer_timing["owl"] / 1000.0
            t_nms = 0.0
            nms_reported = not native_3d
            t_backend_overhead = boxer_timing["boxernet"] / 1000.0
            t_wire = 0.0               # likewise: no wire
            server_total_reported = False

            if native_3d:
                detections = []
                for obj in scene_objects:
                    try:
                        _native_boxer_bbox(obj.boxer_bbox_3d)
                    except (KeyError, TypeError, ValueError) as exc:
                        self.log_both("warn", f"[BOXER] invalid native box skipped: {exc}")
                        continue
                    detections.append(Detection(
                        bbox=obj.bbox, label=obj.label, score=obj.score, mask=None,
                        description=obj.description, color=obj.color,
                        material=obj.material, shape=obj.shape,
                        boxer_bbox_3d=obj.boxer_bbox_3d))
                t_sam = 0.0
            else:
                t0 = time.time()
                detections = self._segment_scene_objects(camera_data["rgb"], scene_objects)
                t_sam = time.time() - t0
            if not detections and not target and not camera_data.get("_boxer_vlm_failed"):
                self.log_both("warn", "No valid detections from the local perception pipeline")
                return []

        if self._abort_if_moving("perception inference"):
            return []

        if backend_type == "local":
            # Regolo supplies the boxes and local VitSAM supplies the masks.  The
            # appearance channel must still be populated on this path, using the same
            # CLIP ViT-B/32 crop contract as the cloud backend.  Do this before the
            # detection is archived or published so every downstream representation sees
            # the same per-detection vector.
            t0 = time.time()
            self._attach_local_clip_embeddings(
                camera_data["rgb"], detections
            )
            t_clip = time.time() - t0
            clip_reported = getattr(self, "clip_embedder", None) is not None

        t0 = time.time()
        if not native_3d:
            self._publish_detection_pointclouds(detections, camera_data)
        t_proj = time.time() - t0

        t_total = time.time() - t_cycle_start
        self._refresh_room_geometry_if_available()

        vlm_info = dict(getattr(self, "_vlm_status", {"status": "unknown"}))

        latencies = {
            "vlm_ms": round(t_vlm * 1000.0, 1),
            "owlv2_ms": round(t_owlv2 * 1000.0, 1),
            "nms_ms": round(t_nms * 1000.0, 1),
            # GA-14: 0.0 in nms_ms means BOTH "measured as zero" and "not reported
            # separately by the backend". This says which, so a reader can tell them
            # apart. A field that distinguishes two cases is worth nothing until a
            # reader distinguishes them — so any consumer quoting nms_ms must read this.
            "nms_reported": nms_reported,
            "backend_overhead_ms": round(t_backend_overhead * 1000.0, 1),
            "wire_ms": round(t_wire * 1000.0, 1) if t_wire is not None else None,
            "server_total_reported": server_total_reported,
            # The CLIENT's own decomposition of what `wire_ms` lumps together, forwarded
            # from cloud/client.py. Item 13 turns on being able to split it:
            #     total_ms - client.request_ms  our encode and mask decode
            #     client.request_ms - server total   connection, queueing, COLD START
            # Nested under its own key because everything above it is the SERVER's number
            # and these are ours; run 19 put 42,256 ms of 42,275 into `wire` and nothing
            # could say which half it was. `payload_bytes` is here because it is MEASURED:
            # a 36.6 KiB body cannot take 42 s, and that was an inference until now.
            "client": client_timings,
            "sam_ms": round(t_sam * 1000.0, 1),
            "sam_enabled": not native_3d,
            "boxernet_ms": round(boxer_timing["boxernet"], 1),
            "clip_ms": round(t_clip * 1000.0, 1),
            "clip_reported": clip_reported,
            "projection_ms": round(t_proj * 1000.0, 1),
            # WN1. This is the DETECTION sub-span only (entry of run_detection to here) --
            # NOT the cycle: `publish_objects` wraps it with FOV computation, 3D geometry,
            # PCA orientation, crops, archiving and the world-model write, which together
            # roughly double the wall time. Kept under this name because summarize_run and
            # the viewer read it; the true cycle is `cycle_ms`, written by publish_objects
            # at cycle completion. Any latency table must quote `cycle_ms`.
            "total_ms": round(t_total * 1000.0, 1),
            "last_updated": time.time(),
            "components": {
                "vlm": vlm_info,
                "perception_backend": _backend_health_no_roundtrip(backend, backend_type),
            }
        }
        if native_3d and target:
            latencies["confirmation_target"] = target
            latencies["confirmation_failed"] = bool(camera_data.get("_boxer_vlm_failed"))
            latencies["confirmation_overlapped_exploration"] = bool(camera_data.get("_overlapped_exploration"))
        if detector_type == "boxer" and deadline is not None:
            latencies["boxer_vlm_failed"] = bool(camera_data.get("_boxer_vlm_failed"))
            latencies["boxer_vlm_timed_out"] = bool(camera_data.get("_boxer_vlm_timed_out"))
        self.latest_latencies = latencies
        try:
            import json
            metrics_root = os.environ.get("GRAPH_API_OUTPUT_DIR", "/root/exchange/output")
            for target_path in (
                    "/tmp/perception_latencies.json",
                    os.path.join(metrics_root, "perception_latencies.json")):
                try:
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)
                    with open(target_path, "w") as f:
                        json.dump(latencies, f, indent=2)
                except Exception:
                    pass
        except Exception:
            pass

        self.log_both("info", f"Detection complete: {len(detections)} objects (detection span: {t_total:.3f}s; "
                              f"the full cycle is `cycle_ms`, written at publish_objects completion -- WN1)")
        return detections

    # *****
    # Date: 2026-12-18
    # Editor: WangZX
    # Remark: ObjectNav task-driven frame. OWLv2 (task vocabulary) gives the 2D boxes; with geometry boxernet the
    #         Boxer worker (lift_only) predicts one world-frame 3D box per 2D box instead of VitSAM + depth
    #         back-projection, and boxes below the 3D threshold (lower for the target) are dropped. A confirmation
    #         view frame (_confirmation_target) also asks the target-focused VLM (Sara's prompt, routed to
    #         vlm.confirm as boxer_confirmation) in parallel with BoxerNet: only the proposals it names as the target
    #         are published, relabelled to the target with its description/color/material, and the verdict goes to
    #         the controller on /objectnav/confirmation_result. A VLM failure discards the cycle (as Boxer does)
    #         and reports verdict "error".
    #         Returns (scene_objects, timing_ms, vlm_seconds, native_3d).
    # *****
    def _task_driven_detect(self, camera_data):
        from task_driven_owlv2 import center_view_proposal, matches_target_label

        detector = self.task_driven_owlv2
        lift = getattr(self, "task_driven_lift", None)
        td_cfg = ((CFG.get("task") or {}).get("objectnav") or {}).get("task_driven_3dsg") or {}
        rgb = camera_data["rgb"]
        target = camera_data.get("_confirmation_target")
        objects, owl_ms = detector.detect(rgb)
        timing = {"owl": owl_ms, "boxernet": 0.0}
        proposals = [{"proposal_index": i, "bbox": [round(float(v), 1) for v in obj.bbox],
                      "score": round(float(obj.score or 0.0), 3)} for i, obj in enumerate(objects)]
        future, deadline, t_vlm0 = None, None, time.time()
        if target:
            height, width = rgb.shape[:2]
            asked = proposals or [center_view_proposal(width, height)]
            deadline = time.monotonic() + float(td_cfg.get("confirm_timeout_s", 40.0))
            prompt_path = os.path.join(os.path.dirname(__file__), "prompts", "boxer_guided_semantics_prompt.txt")
            future = self._vlm_executor.submit(
                self.vlm.call_boxer_proposals_semantics, prompt_path, rgb, asked, target=target, deadline=deadline)
        lifted, lift_error = {}, None
        if lift is not None and objects:
            try:
                result = lift.lift(rgb, camera_data["depth"], camera_data["camera_info"],
                                   camera_data["transform"], [obj.bbox for obj in objects])
                timing["boxernet"] = float((result.get("timing_ms") or {}).get("boxernet") or 0.0)
                lifted = {int(item["proposal_index"]): item for item in result.get("detections") or []}
            except Exception as exc:
                lift_error = exc
                self.log_both("error", f"[TASK-3DSG][BoxerNet] lift failed: {type(exc).__name__}: {str(exc)[:200]}")
        semantic, vlm_error = {}, None
        if future is not None:
            try:
                semantic = future.result(timeout=max(0.0, deadline - time.monotonic()) + 1.0) or {}
            except Exception as exc:
                future.cancel()
                vlm_error = exc
                camera_data["_boxer_vlm_failed"] = True
                if isinstance(exc, TimeoutError) or time.monotonic() >= deadline:
                    camera_data["_boxer_vlm_timed_out"] = True
        t_vlm = time.time() - t_vlm0 if future is not None else 0.0

        thr = float(td_cfg.get("lift_threshold_3d", 0.5))
        thr_target = float(td_cfg.get("lift_target_threshold_3d", 0.3))
        target_terms = set(getattr(detector, "target_prompts", ()) or ()) | {detector.target}
        if target:
            target_terms.add(str(target))
        out, accepted, returned = [], [], []
        for index, obj in enumerate(objects):
            sem = semantic.get(index) if target else None
            if target:
                if not sem:
                    continue
                returned.append(str(sem.get("label") or "unknown"))
                if not matches_target_label(sem.get("label"), target_terms):
                    continue
            box3d = None
            if lift is not None:
                item = lifted.get(index) or {}
                box3d = item.get("box_3d")
                is_target = target is not None or obj.label in target_terms
                if box3d is None or float(item.get("score_3d") or 0.0) < (thr_target if is_target else thr):
                    box3d = None
            entry = {"bbox": [round(float(v), 1) for v in obj.bbox], "score": round(float(obj.score or 0.0), 3)}
            if box3d is not None:
                entry["center"] = [round(float(v), 3) for v in box3d["center"]]
                entry["extents"] = [round(float(v), 3) for v in box3d["extents"]]
            if target:
                entry["label"] = str(sem.get("label") or "")
                accepted.append(entry)
            if lift is not None and box3d is None:
                continue
            out.append(SimpleNamespace(
                label=str(target or obj.label), bbox=tuple(obj.bbox), score=obj.score, boxer_bbox_3d=box3d,
                description=(sem or {}).get("description", getattr(obj, "description", "unknown")),
                color=(sem or {}).get("color") or getattr(obj, "color", "unknown"),
                material=(sem or {}).get("material", getattr(obj, "material", "unknown")),
                shape="unknown"))
        if target and not proposals and 0 in semantic and matches_target_label(
                (semantic.get(0) or {}).get("label"), target_terms):
            accepted.append({"bbox": asked[0]["bbox"], "center_view": True,
                             "label": str(semantic[0].get("label") or "")})
            returned.append(str(semantic[0].get("label") or ""))
        if target:
            verdict = "error" if vlm_error is not None else ("yes" if accepted else "no")
            request = camera_data.get("_confirmation_request") or {}
            self.log_both("info", f"[TASK-3DSG][CONFIRM-VIEW] {verdict} for {target!r} "
                                  f"({request.get('source', 'view')}, {len(proposals)} proposals, VLM {t_vlm:.1f}s"
                                  + (f", error {type(vlm_error).__name__}" if vlm_error is not None else "")
                                  + f"): returned {returned}, accepted {len(accepted)}")
            publish = getattr(self, "_publish_confirmation_result", None)
            if publish is not None:
                stamp = camera_data.get("timestamp")
                publish({**request, "target": target, "verdict": verdict, "accepted": accepted,
                         "returned": returned, "proposals": len(proposals), "vlm_s": round(t_vlm, 2),
                         "frame_stamp": (stamp.sec + stamp.nanosec * 1e-9) if stamp is not None else None,
                         "error": None if vlm_error is None else f"{type(vlm_error).__name__}: {str(vlm_error)[:160]}"})
        if lift_error is not None or camera_data.get("_boxer_vlm_failed"):
            return [], timing, t_vlm, lift is not None
        return out, timing, t_vlm, lift is not None

    def _classify_boxer_frame(self, image, proposals, target=None, deadline=None):
        """Ask the LLM for visible attributes in one indexed full-frame proposal batch."""
        prompt_path = os.path.join(
            os.path.dirname(__file__), "prompts", "boxer_guided_semantics_prompt.txt")
        if target or deadline is not None:
            return self.vlm.call_boxer_proposals_semantics(
                prompt_path, image, proposals, target=target, deadline=deadline)
        proposal_semantics = {}
        try:
            proposal_semantics = self.vlm.call_boxer_proposals_semantics(
                prompt_path, image, proposals)
        except Exception as exc:
            self.log_both(
                "error", f"[BOXER] full-frame VLM semantics call failed: "
                f"{type(exc).__name__}: {str(exc)[:200]}")
        results = {}
        attribute_fields = ("description", "color", "material")
        known_attributes = {field: 0 for field in attribute_fields}
        known_labels = 0
        for proposal in proposals:
            index = int(proposal["proposal_index"])
            semantic = proposal_semantics.get(index) or {}
            label = str(semantic.get("label") or "unknown").strip()
            if label.lower() not in ("", "unknown", "none", "n/a"):
                known_labels += 1
            results[index] = {
                "label": label or "unknown",
                "description": semantic.get("description", "unknown"),
                "color": semantic.get("color", "unknown"),
                "material": semantic.get("material", "unknown"),
            }
            for field in attribute_fields:
                value = str(semantic.get(field) or "unknown").strip().lower()
                if value not in ("", "unknown", "none", "n/a"):
                    known_attributes[field] += 1
        self.log_both(
            "info", f"[BOXER] VLM labels {known_labels}/{len(proposals)}; "
            f"attributes " + " ".join(
                f"{field}={count}/{len(proposals)}"
                for field, count in known_attributes.items()) +
            "; unanswered fields remain unknown")
        return results

    def _refresh_room_geometry_if_available(self):
        refresh_fn = getattr(self, "refresh_current_room_geometry", None)
        if not callable(refresh_fn):
            return

        try:
            refresh_fn()
        except Exception as exc:
            if hasattr(self, "log_both"):
                self.log_both("warn", f"Room geometry refresh skipped: {exc}")

    def _extract_scene_objects(self, rgb_image):
        """Return boxes and attributes from exactly one whole-frame VLM call."""
        t0 = time.time()
        prompt_path = CFG["paths"].get("scene_analysis_prompt") or os.path.join(
            os.path.dirname(__file__), "prompts", "scene_analysis_prompt.txt")
        try:
            scene_objects = self.vlm.call_scene(prompt_path, rgb_image)
            scene_latency_ms = round((time.time() - t0) * 1000.0, 1)
            self._vlm_status = {
                "status": "ok",
                "model": CFG.get("vlm", {}).get("model", "unknown"),
                # This outer value includes local prompt/image preparation and response
                # parsing. The per-attempt HTTP round trip is logged by vlm_call itself.
                "latency_ms": scene_latency_ms,
            }
        except Exception as exc:
            # Match the current label-call outage policy: a transient failure skips
            # this cycle loudly, while repeated failures stop a run. Crucially, no
            # fallback detector or static labels substitute for a failed scene call.
            self._vlm_strikes = getattr(self, "_vlm_strikes", 0) + 1
            strikes_max = int(CFG.get("perception", {}).get("vlm_strikes_max", 3))
            self._vlm_status = {
                "status": "unreachable",
                "model": CFG.get("vlm", {}).get("model", "unknown"),
                "latency_ms": round((time.time() - t0) * 1000.0, 1),
                "error": str(exc)[:300],
                "consecutive_failures": self._vlm_strikes,
                "strikes_max": strikes_max,
            }
            self.log_both(
                "error",
                f"[VLM] unified scene call FAILED ({type(exc).__name__}: "
                f"{str(exc)[:160]}); cycle skipped; strike "
                f"{self._vlm_strikes}/{strikes_max}",
            )
            if strikes_max > 0 and self._vlm_strikes >= strikes_max:
                self.log_both(
                    "error",
                    f"[VLM] ENDING THE RUN: the unified scene call failed on "
                    f"{self._vlm_strikes} consecutive cycles.",
                )
                for handler in list(logging.getLogger().handlers):
                    try:
                        handler.flush()
                    except Exception:
                        pass
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)
            if strikes_max <= 0:
                raise
            return []

        self._vlm_strikes = 0
        self.log_both(
            "info",
            f"[PROFILE] Unified VLM scene analysis: {time.time() - t0:.3f}s; "
            f"{len(scene_objects)} object(s)",
        )
        if self._abort_if_moving("unified VLM scene analysis"):
            return []
        if not scene_objects:
            self.log_both("warn", "Unified VLM scene analysis returned no objects")
            return []
        return scene_objects

    def _attach_local_clip_embeddings(self, rgb_image, detections):
        """Attach one normalized appearance vector to each local detection.

        The embedder returns a slot for every input box, including ``None`` for an invalid
        or sub-pixel crop.  Keeping the positional contract here prevents a skipped crop
        from shifting the next object's vector onto the wrong detection.
        """
        embedder = getattr(self, "clip_embedder", None)
        if embedder is None:
            # `appearance.enabled: false` is a deliberate ablation.  Do not invent a
            # placeholder vector, because association must treat this as absent evidence.
            return 0
        vectors = embedder.embed_boxes(
            rgb_image, [getattr(det, "bbox", None) for det in detections]
        )
        if len(vectors) != len(detections):
            raise RuntimeError(
                f"local CLIP returned {len(vectors)} vectors for "
                f"{len(detections)} detections"
            )
        attached = 0
        for detection, vector in zip(detections, vectors):
            detection.clip_embedding = vector
            if vector is not None:
                attached += 1
        self.log_both(
            "info",
            f"[PROFILE] Local CLIP appearance embeddings: "
            f"{attached}/{len(detections)} attached",
        )
        return attached

    def _segment_scene_objects(self, rgb_image, scene_objects):
        """Run local VitSAM on VLM boxes and retain their same-call attributes."""
        t0 = time.time()
        detections = []
        with torch.inference_mode():
            for scene_object in scene_objects:
                masks, _ = self.vitsam(rgb_image, scene_object.bbox)
                masks_np = np.asarray(masks)
                if masks_np.ndim == 2:
                    masks_np = masks_np[None, :, :]
                elif masks_np.ndim == 3 and masks_np.shape[-1] == 1:
                    masks_np = np.transpose(masks_np, (2, 0, 1))

                for mask in masks_np:
                    mask = (np.squeeze(np.asarray(mask)) > 0).astype(np.uint8)
                    detections.append(
                        Detection(
                            bbox=tuple(scene_object.bbox),
                            label=scene_object.label,
                            # OWLv2's calibrated score is retained in Boxer mode;
                            # VLM proposals have no detector score.
                            score=getattr(scene_object, "score", None),
                            mask=mask[..., None],
                            description=scene_object.description,
                            color=scene_object.color,
                            material=scene_object.material,
                            shape=scene_object.shape,
                            boxer_bbox_3d=getattr(scene_object, "boxer_bbox_3d", None),
                        )
                    )
        self.log_both(
            "info",
            f"[PROFILE] VitSAM on detector-proposed boxes: {time.time() - t0:.3f}s",
        )
        return detections

    def _publish_detection_pointclouds(self, detections, camera_data):
        self.pcl_object_id_counter = 0
        t0 = time.time()
        self.color_pcl(detections, camera_data)
        self.log_both("info", f"[PROFILE] PointCloud2 (color_pcl): {time.time() - t0:.3f}s")

    def _compute_boxer_geometry(self, detections):
        boxes = [_native_boxer_bbox(det.boxer_bbox_3d) for det in detections]
        for det in detections:
            # No segmented surface was measured. Never fabricate voxel evidence.
            det.points_map = None
            det.fusion_voxel_keys = None
        return [box["oriented_center"] for box in boxes], boxes

    def _add_pca_orientation(self, detections, bboxes_3d, depth, camera_info, transform):
        """Add the optional PCA keys to each valid bbox dict, in place.
        Reads the points the geometry stage kept on each detection (2026-09-06); the
        re-lift it used to do per mask was pure duplication of the AABB pass (W8)."""
        fx, fy, cx, cy = camera_info.k[0], camera_info.k[4], camera_info.k[2], camera_info.k[5]
        for det, bbox in zip(detections, bboxes_3d):
            if not bbox:
                continue
            if getattr(det, "boxer_bbox_3d", None) is not None:
                # Native geometry is already complete; no mask projection or PCA.
                continue
            try:
                # GA-315. A mask that runs off the image edge is a wedge of the object. Keep
                # that fact as a warning, but let the RViz inspection path show the PCA of the
                # filtered points instead of silently replacing it with an AABB.
                mask_clipped = mask_touches_border(det.mask)
                if mask_clipped:
                    # Keep the provenance warning, but do not suppress the PCA box used by
                    # RViz. The point set is still the filtered depth measurement, and the
                    # operator explicitly asked to see that oriented geometry. If PCA cannot
                    # produce a box at all, the fallback below records the old skip reason.
                    bbox["orientation_warning"] = "mask_clipped"
                # The geometry stage now keeps the map-frame points it measured the box
                # from on the detection (cv_utils points_out), and this reads them. The
                # re-lift below is IDENTICAL work (W8, same mask, same parameters, same
                # transform) and runs only for a caller that skipped _compute_3d_geometry.
                pts_map = getattr(det, "points_map", None)
                if pts_map is None:
                    if transform is None:
                        continue
                    pts = _filter_object_points(
                        det.mask[:, :, 0], depth, fx, fy, cx, cy,
                        # W8. The SAME parameters `mask_list_to_centroid_and_bbox` (the AABB
                        # pass) uses. The previous 2k-point remove_outliers=False subsample
                        # did NOT "already have validated points" -- it re-lifted a FRESH
                        # subsample with no SOR, so a mask bleeding onto the wall/floor kept
                        # its far points in `oriented_extents` while the AABB dropped them:
                        # two extents for one object, and the size gate PREFERS the oriented
                        # one, so the bleed could flip admit/hold/decline. With the same
                        # arguments the subsample is deterministic, so this is literally the
                        # same kept point set the AABB was built from.
                        max_points_per_obj=20000, remove_outliers=True,
                        sor_k=30, sor_std=1.5,
                    )
                    if pts is None:
                        continue
                    pts_map = _apply_transform(pts, transform)
                obb = pca_oriented_box(
                    pts_map, min_anisotropy=RVIZ_PCA_MIN_ANISOTROPY)
                if obb:
                    bbox.update(obb)
                    bbox["has_orientation"] = True
                elif mask_clipped:
                    bbox["orientation_skipped"] = "mask_clipped"
            except Exception as exc:
                self.log_both("warn", f"PCA orientation failed for {det.instance_label}: {exc}")

if __name__ == "__main__":
    # Self-check for pca_oriented_box (run inside the perception container).
    yaw_true = 0.5
    xs, ys, zs = np.meshgrid(np.arange(-1.0, 1.0, 0.05), np.arange(-0.25, 0.25, 0.05), np.arange(0.0, 0.5, 0.1))
    pts = np.stack([xs.ravel(), ys.ravel(), zs.ravel()], axis=1)
    c, s = np.cos(yaw_true), np.sin(yaw_true)
    pts[:, :2] = pts[:, :2] @ np.array([[c, s], [-s, c]])  # rotate xy by yaw_true
    pts += np.array([3.0, 4.0, 0.2])
    box = pca_oriented_box(pts)
    assert box is not None and abs(box["yaw"] - yaw_true) < 0.05, box
    assert np.allclose(box["oriented_extents"], [1.95, 0.45, 0.40], atol=0.02), box
    assert np.allclose(box["oriented_center"], [2.975, 3.975, 0.40], atol=0.1), box
    theta = np.linspace(0, 2 * np.pi, 500)
    circle = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    assert pca_oriented_box(circle) is None          # isotropic -> keep AABB
    assert pca_oriented_box(pts[:5]) is None         # too few points
    # GA-315: a mask running off the bottom edge is clipped; an interior one is not.
    m = np.zeros((960, 1280, 1), dtype=np.uint8)
    m[300:600, 400:900] = 1
    assert not mask_touches_border(m)
    m[958:, 400:900] = 1
    assert mask_touches_border(m)
    print("detection_pipeline PCA self-check OK")
