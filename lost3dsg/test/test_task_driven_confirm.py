# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: ObjectNav task-driven 3DSG with Sara's mechanisms: OWLv2 boxes lifted by BoxerNet (geometry boxernet)
#         and the target-focused confirmation view, used by the controller before STOP.
# *****
import json
import os
import sys
import types
from concurrent.futures import Future

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))


# ---------------------------------------------------------------- helpers (no ROS, no torch)

def test_target_label_match_is_word_based_and_plural_insensitive():
    from task_driven_owlv2 import matches_target_label
    rug = {"rug"}
    assert matches_target_label("area rug", rug)
    assert matches_target_label("Rugs", rug)
    assert not matches_target_label("doormat", rug)
    assert not matches_target_label("bath mat", rug)
    assert not matches_target_label("unknown", rug)
    assert not matches_target_label("", rug)
    stairs = {"stair", "stairs", "staircase"}
    assert matches_target_label("staircase", stairs)
    assert matches_target_label("wooden stairs", stairs)
    assert matches_target_label("chest of drawers", {"chest of drawers"})
    assert not matches_target_label("chest", {"chest of drawers"})


def test_center_view_proposal_covers_the_middle_of_the_frame():
    from task_driven_owlv2 import center_view_proposal
    p = center_view_proposal(640, 480)
    assert p["center_view"] and p["proposal_index"] == 0
    x1, y1, x2, y2 = p["bbox"]
    assert x1 < 320 < x2 and y1 < 240 < y2 and x2 <= 640 and y2 <= 480


def test_lift_boxes_use_boxer_model_order_and_scale():
    from boxer_worker import lift_boxes_for_model
    rows = lift_boxes_for_model([[10, 20, 110, 220]], s_x=0.5, s_y=2.0)
    assert rows.shape == (1, 4)
    assert rows[0].tolist() == [5.0, 55.0, 40.0, 440.0]          # x1, x2, y1, y2 in the model image
    assert lift_boxes_for_model([], 1.0, 1.0).shape == (0, 4)


# ---------------------------------------------------------------- perception: _task_driven_detect

def _obj(label, bbox, score=0.5):
    return types.SimpleNamespace(label=label, bbox=bbox, score=score, description="unknown",
                                 color="brown", material="unknown", shape="unknown")


def _box3d(center, conf):
    c = np.asarray(center, float)
    return {"center": c.tolist(), "extents": [1.0, 1.0, 0.1], "yaw": 0.0, "confidence": conf,
            "aabb_min": (c - 0.5).tolist(), "aabb_max": (c + 0.5).tolist()}


class _NowExecutor:
    def submit(self, fn, *args, **kwargs):
        f = Future()
        try:
            f.set_result(fn(*args, **kwargs))
        except Exception as exc:              # noqa: BLE001 -- surfaced through the future, as a pool does
            f.set_exception(exc)
        return f


def _node(objects, scores_3d, semantics=None, vlm_error=None, lift=True):
    pytest.importorskip("torch")
    from detection_pipeline import DetectionPipelineMixin
    node = types.SimpleNamespace()
    node.published, node.logs, node.vlm_calls = [], [], []
    node.task_driven_owlv2 = types.SimpleNamespace(
        target="rug", target_prompts={"rug", "rugs"}, detect=lambda rgb: (list(objects), 12.0))

    def _lift(rgb, depth, info, tf, bboxes):
        assert len(bboxes) == len(objects)
        return {"detections": [{"proposal_index": i, "box_3d": _box3d([i, 0.0, 0.0], s), "score_3d": s}
                               for i, s in enumerate(scores_3d)], "timing_ms": {"boxernet": 30.0}}
    node.task_driven_lift = types.SimpleNamespace(lift=_lift) if lift else None

    def _vlm(prompt_path, rgb, proposals, target=None, deadline=None):
        node.vlm_calls.append((list(proposals), target))
        if vlm_error is not None:
            raise vlm_error
        return dict(semantics or {})
    node.vlm = types.SimpleNamespace(call_boxer_proposals_semantics=_vlm)
    node._vlm_executor = _NowExecutor()
    node.log_both = lambda level, msg: node.logs.append(msg)
    node._publish_confirmation_result = node.published.append
    node.run = types.MethodType(DetectionPipelineMixin._task_driven_detect, node)
    return node


def _camera(target=None, request=None):
    data = {"rgb": np.zeros((480, 640, 3), np.uint8), "depth": np.ones((480, 640), np.float32),
            "camera_info": object(), "transform": object(),
            "timestamp": types.SimpleNamespace(sec=100, nanosec=0)}
    if target:
        data["_confirmation_target"] = target
        data["_confirmation_request"] = request or {}
    return data


def test_exploration_frame_keeps_boxes_above_the_3d_threshold_target_lower():
    objs = [_obj("rug", (0, 200, 300, 400)), _obj("sofa", (300, 100, 600, 300)), _obj("chair", (10, 10, 50, 50))]
    node = _node(objs, scores_3d=[0.35, 0.45, 0.9])
    out, timing, t_vlm, native = node.run(_camera())
    assert native and t_vlm == 0.0 and node.vlm_calls == [] and node.published == []
    assert [o.label for o in out] == ["rug", "chair"]               # target kept at 0.35, sofa 0.45 < 0.5 dropped
    assert out[0].boxer_bbox_3d["center"] == [0.0, 0.0, 0.0]
    assert timing == {"owl": 12.0, "boxernet": 30.0}


def test_confirmation_view_publishes_only_the_proposals_named_as_the_target():
    objs = [_obj("rug", (0, 200, 300, 400)), _obj("rug", (400, 300, 600, 400)), _obj("bed", (100, 50, 500, 250))]
    sem = {0: {"label": "area rug", "description": "striped", "color": "beige", "material": "fabric"},
           1: {"label": "doormat", "description": "small", "color": "grey", "material": "fabric"}}
    node = _node(objs, scores_3d=[0.8, 0.8, 0.8], semantics=sem)
    cam = _camera("rug", {"request_id": "r1", "source": "pre_stop", "object_id": "o7"})
    out, _timing, _t, native = node.run(cam)
    assert native and len(node.vlm_calls) == 1 and node.vlm_calls[0][1] == "rug"
    assert [(o.label, o.color) for o in out] == [("rug", "beige")]
    (res,) = node.published
    assert res["verdict"] == "yes" and res["request_id"] == "r1" and res["object_id"] == "o7"
    assert res["returned"] == ["area rug", "doormat"] and len(res["accepted"]) == 1
    assert res["accepted"][0]["center"] == [0.0, 0.0, 0.0] and res["frame_stamp"] == 100.0


def test_confirmation_view_vlm_failure_discards_the_cycle_and_reports_error():
    node = _node([_obj("rug", (0, 200, 300, 400))], scores_3d=[0.8], vlm_error=RuntimeError("relay 502"))
    cam = _camera("rug", {"request_id": "r2"})
    out, *_ = node.run(cam)
    assert out == [] and cam["_boxer_vlm_failed"]
    assert node.published[0]["verdict"] == "error" and "relay 502" in node.published[0]["error"]


def test_confirmation_view_without_owl_proposals_asks_about_the_center_view():
    node = _node([], scores_3d=[], semantics={0: {"label": "rug"}})
    out, *_ = node.run(_camera("rug", {"request_id": "r3"}))
    assert out == []                                                  # nothing to put in the graph
    assert node.vlm_calls[0][0][0].get("center_view") is True
    res = node.published[0]
    assert res["verdict"] == "yes" and res["accepted"][0]["center_view"] and "center" not in res["accepted"][0]


def test_confirmation_view_with_no_match_is_a_no():
    node = _node([_obj("rug", (0, 200, 300, 400))], scores_3d=[0.8], semantics={})
    out, *_ = node.run(_camera("rug", {"request_id": "r4"}))
    assert out == [] and node.published[0]["verdict"] == "no"


def test_vitsam_geometry_keeps_every_owl_box_without_3d():
    node = _node([_obj("rug", (0, 200, 300, 400)), _obj("sofa", (1, 1, 9, 9))], scores_3d=[], lift=False)
    out, timing, _t, native = node.run(_camera())
    assert not native and [o.label for o in out] == ["rug", "sofa"] and out[0].boxer_bbox_3d is None


# ---------------------------------------------------------------- controller: pre-STOP confirmation view

RUG = {"object_id": "rug1", "label": "rug", "bbox": {"x_min": 2.0, "x_max": 4.0, "y_min": 0.0, "y_max": 1.0}}


def _ctrl():
    pytest.importorskip("rclpy")
    import exploration_controller_node as ec
    cls = ec._node_class()
    c = object.__new__(cls)
    c.pre_stop_confirm, c.pre_stop_min_approach_m = True, 2.0
    c.pre_stop_timeout_s, c.pre_stop_match_margin_m = 60.0, 1.0
    # 2026-12-18 WangZX: STOP position consistency
    c.pre_stop_consistency, c.pre_stop_near_robot_m, c.pre_stop_unreachable_radius_m = True, 0.6, 2.5
    c.given_up_objects, c.object_deferred = {}, {}
    c.confirm_results, c.object_given_up, c.state = {}, set(), {}
    c.object_approach, c.goto_end = {"x": 1}, 0.0
    c.published = []
    c.pub_confirm_view = types.SimpleNamespace(publish=lambda msg: c.published.append(json.loads(msg.data)))
    c.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(nanoseconds=500e9))
    c.logs = []
    c.get_logger = lambda: types.SimpleNamespace(info=c.logs.append, warn=c.logs.append)
    return c


def _result(c, verdict, centers=(), **extra):
    rid = c.published[-1]["request_id"]
    msg = types.SimpleNamespace(data=json.dumps({"request_id": rid, "verdict": verdict,
                                                 "accepted": [{"center": list(p)} for p in centers], **extra}))
    c.on_confirmation_result(msg)


def test_pre_stop_requests_a_confirmation_view_and_waits_for_the_verdict():
    c = _ctrl()
    approach = {"initial_dist_m": 5.0}
    assert c._check_pre_stop_confirm(approach, RUG, {"seq": 3}) == "wait"          # still turning
    assert c.published == []
    assert c._check_pre_stop_confirm(approach, RUG, None) == "wait"
    (req,) = c.published
    assert req["source"] == "pre_stop" and req["object_id"] == "rug1" and abs(req["confirmation_view_stamp"] - 500.0) < 1e-6
    assert c._check_pre_stop_confirm(approach, RUG, None) == "wait" and len(c.published) == 1
    _result(c, "yes", centers=[(3.0, 0.5, 0.0)])
    assert c._check_pre_stop_confirm(approach, RUG, None) == "allow"
    assert c._check_pre_stop_confirm(approach, RUG, None) == "allow"               # decided once


def test_pre_stop_rejects_a_no_and_another_instance():
    for verdict, centers in (("no", ()), ("yes", [(9.0, 9.0, 0.0)])):
        c = _ctrl()
        approach = {"initial_dist_m": 5.0}
        c._check_pre_stop_confirm(approach, RUG, None)
        _result(c, verdict, centers=centers)
        assert c._check_pre_stop_confirm(approach, RUG, None) == "reject"
        assert "rug1" in c.object_given_up and c.object_approach is None


def test_pre_stop_fails_open_on_error_and_timeout():
    c = _ctrl()
    approach = {"initial_dist_m": 5.0}
    c._check_pre_stop_confirm(approach, RUG, None)
    _result(c, "error", error="TimeoutError")
    assert c._check_pre_stop_confirm(approach, RUG, None) == "allow"
    c = _ctrl()
    approach = {"initial_dist_m": 5.0}
    c._check_pre_stop_confirm(approach, RUG, None)
    approach["pre_stop"]["t0"] -= 61.0
    assert c._check_pre_stop_confirm(approach, RUG, None) == "allow"
    assert any("no verdict" in line for line in c.logs)


def test_pre_stop_is_skipped_for_near_detections_and_when_off():
    c = _ctrl()
    assert c._check_pre_stop_confirm({"initial_dist_m": 1.0}, RUG, None) == "allow"
    c.pre_stop_confirm = False
    assert c._check_pre_stop_confirm({"initial_dist_m": 5.0}, RUG, None) == "allow"
    assert c.published == []


def test_pre_stop_verdict_without_3d_centers_trusts_the_vlm():
    c = _ctrl()
    assert c.pre_stop_verdict({"verdict": "yes", "accepted": [{"center_view": True}]}, RUG["bbox"], 1.0) == "yes"
    assert c.pre_stop_verdict({"verdict": "garbled"}, RUG["bbox"], 1.0) == "error"


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: STOP position consistency: a near detection lifted onto the robot or close to a same-label object given
#         up / deferred as unreachable is checked before STOP (hm3d_00880 ep 3003 geometry).
# *****
def _box(x, y, h=0.2):
    return {"x_min": x - h, "x_max": x + h, "y_min": y - h, "y_max": y + h}


def test_pre_stop_reason_for_far_and_suspect_near_detections():
    c = _ctrl()
    mirror = {"object_id": "m5", "label": "mirror", "bbox": _box(-5.20, 9.41)}
    assert "away" in c.pre_stop_reason(mirror, 3.0)
    assert "from the robot" in c.pre_stop_reason(mirror, 0.4)            # box lifted onto the robot
    assert c.pre_stop_reason(mirror, 1.2) is None                          # nothing given up: trusted
    c.given_up_objects["m2"] = {"object_id": "m2", "label": "Mirror", "xyz": [-3.70, 9.01, 1.0]}
    assert "m2 (given up as unreachable)" in c.pre_stop_reason(mirror, 1.2)
    c.given_up_objects["m2"]["label"] = "sofa"                             # other labels do not count
    assert c.pre_stop_reason(mirror, 1.2) is None
    c.object_deferred["m1"] = {"object": {"object_id": "m1", "label": "mirror", "bbox": _box(-3.72, 9.18)}}
    assert "m1 (deferred as unreachable)" in c.pre_stop_reason(mirror, 1.2)
    c.object_deferred["m1"]["object"]["bbox"] = _box(1.0, 0.0)            # beyond the radius
    assert c.pre_stop_reason(mirror, 1.2) is None
    c.pre_stop_consistency = False
    assert c.pre_stop_reason(mirror, 0.4) is None
    c.pre_stop_confirm = False
    assert c.pre_stop_reason(mirror, 3.0) is None


def test_suspect_near_detection_is_checked_and_rejected_when_the_view_disagrees():
    c = _ctrl()
    approach = {"initial_dist_m": 0.4, "verify": "its box centre was 0.4 m from the robot"}
    assert c.needs_pre_stop(approach)
    assert c._check_pre_stop_confirm(approach, RUG, None) == "wait"
    assert c.published and "0.4 m from the robot" in c.logs[-1]
    _result(c, "yes", centers=[(9.0, 9.0, 0.0)])                           # the VLM sees the target elsewhere
    assert c._check_pre_stop_confirm(approach, RUG, None) == "reject"
    assert "rug1" in c.object_given_up


def test_trusted_near_detection_skips_the_check():
    c = _ctrl()
    approach = {"initial_dist_m": 1.0, "verify": None}
    assert not c.needs_pre_stop(approach)
    assert c._check_pre_stop_confirm(approach, RUG, None) == "allow" and c.published == []
