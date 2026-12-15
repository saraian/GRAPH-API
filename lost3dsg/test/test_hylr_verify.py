#!/usr/bin/env python3
# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: L2/verify (hylr_verify.py + info_gain_node wiring): view grading, the detection archive tail, view
#         matching, the rebuilt crop, the ladder in hylr_rectify, and the node flow -- a VLM "no" on a view cut by
#         the image border is handed to L2/verify (not rejected), a qualified view is asked again, a yes accepts,
#         verify_negatives "no" answers or the exhausted ladder reject for good.
# *****
import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

import hylr_verify as hv  # noqa: E402

TOWEL_BOX = [581.12, 121.44, 640.0, 328.32]          # run 152328z: the towel at the right image border


def _det(fid, box, center=(0.58, -4.64, -1.57), label="towel", idx=0):
    c = center
    return {"frame_id": fid, "stamp": fid, "detection_id": f"{fid}:{idx}", "label": label, "bbox_2d": box,
            "bbox_3d": {"x_min": c[0] - 0.3, "x_max": c[0] + 0.3, "y_min": c[1] - 0.02, "y_max": c[1] + 0.02,
                        "z_min": c[2] - 0.25, "z_max": c[2] + 0.25}, "camera_position": [0.0, 0.0, 0.0]}


def test_crop_grade_truncated_small_and_ok():
    assert hv.crop_grade(TOWEL_BOX, 640, 480)[0] == "truncated"
    assert "right" in hv.crop_grade(TOWEL_BOX, 640, 480)[1]
    assert hv.crop_grade([300, 200, 320, 215], 640, 480)[0] == "small"
    assert hv.crop_grade([200, 120, 420, 330], 640, 480)[0] == "ok"
    assert hv.crop_grade(None, 640, 480)[0] is None and hv.crop_grade(TOWEL_BOX, 0, 0)[0] is None


def test_detection_tail_reads_only_complete_new_lines(tmp_path):
    path = tmp_path / "detections.jsonl"
    path.write_text(json.dumps(_det("100_0", TOWEL_BOX)) + "\n" + json.dumps(_det("101_0", [1, 2, 3, 4]))[:30])
    tail = hv.DetectionTail(str(path))
    assert [r["frame_id"] for r in tail.poll()] == ["100_0"]
    with open(path, "w") as fh:                       # the partial line completed, one more appended
        fh.write(json.dumps(_det("100_0", TOWEL_BOX)) + "\n" + json.dumps(_det("101_0", [200, 120, 420, 330]))
                 + "\n")
    rows = tail.poll()
    assert [r["frame_id"] for r in rows] == ["100_0", "101_0"] and rows[1]["t"] == pytest.approx(101.0)
    assert hv.DetectionTail(str(tmp_path / "missing.jsonl")).poll() == []


def test_views_of_and_best_view():
    rows = [dict(r, center=hv.bbox_center(r["bbox_3d"]), id=r["detection_id"], t=float(r["frame_id"][:3]))
            for r in (_det("100_0", TOWEL_BOX), _det("101_0", [200, 120, 420, 330]),
                      _det("102_0", [100, 100, 300, 300], center=(5.0, 5.0, 0.0)),
                      _det("103_0", [250, 150, 400, 300]))]
    views = hv.views_of(rows, (0.58, -4.64, -1.57), 0.6)
    assert [v["frame_id"] for v in views] == ["100_0", "101_0", "103_0"]           # 102 is another object
    assert [v["frame_id"] for v in hv.views_of(rows, (0.58, -4.64, -1.57), 0.6, since=101.5)] == ["103_0"]
    size = {"100_0": (640, 480), "101_0": (640, 480), "103_0": (640, 480)}.get
    row, detail = hv.best_view(views, size)
    assert row["frame_id"] == "101_0" and "px" in detail                            # largest qualified box
    row, _ = hv.best_view(views, size, exclude={"101_0:0"})
    assert row["frame_id"] == "103_0"
    row, why = hv.best_view(views[:1], size)
    assert row is None and "border" in why
    assert hv.best_view(views[1:2], lambda fid: None) == (None, "frame not archived")


def test_build_view_crop_is_centred_with_the_box_drawn():
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    img = np.full((480, 640, 3), 128, np.uint8)
    jpg = hv.build_view_crop(img, [300, 200, 340, 280], {"verify_crop_px": 200})
    out = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert max(out.shape[:2]) <= 200
    red = (out[:, :, 2] > 200) & (out[:, :, 0] < 80)
    assert red.any()                                                                # the box is drawn
    assert hv.build_view_crop(None, TOWEL_BOX) is None


def test_side_viewpoint_and_prompt():
    ring = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)]
    assert hv.side_viewpoint(ring, (0.0, 0.0), (5.0, 0.2), "near") == (1.0, 0.0)
    assert hv.side_viewpoint(ring, (0.0, 0.0), (5.0, 0.2), "far") == (-1.0, 0.0)
    assert hv.side_viewpoint([], (0, 0), None, "near") is None
    text = hv.verify_prompt([("towel", ""), ("blanket", "thicker")])
    assert "red rectangle" in text and "A) towel" in text and "C) none of these" in text


def test_ladder_params_and_no_escalation():
    from hylr_rectify import LADDERS_BY_TYPE, AnomalyEvent, recovery_params
    assert LADDERS_BY_TYPE["verify"] == ("recrop", "look_up_view", "approach_view", "alt_side_view")  # 12-15
    p = recovery_params({"verify_negatives": "3", "verify_border_px": 6.7})
    assert p["verify_negatives"] == 3 and p["verify_border_px"] == 6 and p["verify_window_s"] == 75.0
    assert AnomalyEvent("L2", "verify", "x").escalate() is None
    assert AnomalyEvent("L2", "expectation_miss", "x").escalate().level == "L3"


# ------------------------------------------------------------------------------------------------
# Node flow (info_gain_node): handoff -> recrop -> VLM verdict -> decision
# ------------------------------------------------------------------------------------------------
class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(msg)

    warning = warn = info


def _verify_node(tmp_path, monkeypatch, answers):
    pytest.importorskip("rclpy")
    np = pytest.importorskip("numpy")
    cv2 = pytest.importorskip("cv2")
    import types

    import info_gain_node as ig
    from hylr_rectify import RecoveryHistory, recovery_params
    monkeypatch.setenv("GRAPH_API_OUTPUT_DIR", str(tmp_path))
    (tmp_path / "frames").mkdir()
    for fid in ("100_0", "101_0", "102_0"):
        cv2.imwrite(str(tmp_path / "frames" / f"{fid}.jpg"), np.full((480, 640, 3), 90, np.uint8))
    (tmp_path / "detections.jsonl").write_text(json.dumps(_det("100_0", TOWEL_BOX)) + "\n")
    calls = []

    def vlm_call(prompt, **kw):
        calls.append(prompt)
        return json.dumps(answers.pop(0))
    monkeypatch.setitem(sys.modules, "cv_utils", types.SimpleNamespace(vlm_call=vlm_call))
    n = object.__new__(ig._node_class())
    log = _Log()
    n.get_logger = lambda: log
    n.log = log
    n.recovery = recovery_params()
    n.rect_on, n.rect_history = True, RecoveryHistory()
    n.anchor, n.objectnav_target, n.object_generation = None, "towel", 0
    n.confirm = {}
    import threading
    n.verify_inbox, n.verify_tail, n.verify_center, n.verify_negatives = [], None, {}, {}
    n.verify_asked, n.verify_vlm, n.verify_sizes = {}, {}, {}
    n.verify_vp = n.verify_prev = None
    n.verify_lock = threading.Lock()
    n.verify_center["obj_t"] = (0.58, -4.64, -1.57)
    n.calls = calls
    # 2026-12-15 WangZX: look-up frames (task.objectnav.look_up)
    n.look_up = {"on": True, "frames": 3, "deg": 10.0, "labels": list(hv.LOOK_UP_LABELS)}
    n.target_high, n.heading_mode = False, "fov"
    return n


def _event(n):
    from hylr_rectify import AnomalyEvent
    v = n.verify_inbox.pop(0)
    return AnomalyEvent("L2", "verify", "x", {"oid": v["oid"], "labels": [v["label"]], "center": list(v["center"]),
                                             "edges": v.get("edges") or [], "camera": v.get("camera")},
                        v["center"][:2])


def _wait(n, oid="obj_t"):
    for _ in range(200):
        if (n.verify_vlm.get(oid) or {}).get("state") != "pending":
            return
        time.sleep(0.01)


def test_node_no_on_a_border_view_goes_to_verify_and_a_qualified_yes_accepts(tmp_path, monkeypatch):
    from hylr_rectify import Attempt
    n = _verify_node(tmp_path, monkeypatch, [{"choice": "A", "reason": "white towel over the door"}])
    assert n.verify_handoff("obj_t", "towel", "none", "door frame only") is True      # not rejected
    ev = _event(n)
    assert "recrop" not in n.verify_available(ev)                                     # no qualified view yet
    with open(tmp_path / "detections.jsonl", "a") as fh:                              # a better view arrives
        fh.write(json.dumps(_det("101_0", [200, 120, 420, 330], idx=3)) + "\n")
    assert "recrop" in n.verify_available(ev)
    detail = n.verify_ask(ev)
    assert detail.startswith("asking the VLM on view 101_0")
    _wait(n)
    att = Attempt(ev, {"action": "recrop", "how": "ladder 1/3"}, None, baseline={})
    ok, why, stop = n.verify_judge(att, 1.0)
    assert ok and stop and n.confirm["obj_t"]["state"] == "accepted"
    assert "red rectangle" in n.calls[0]


def test_node_two_qualified_noes_reject_for_good(tmp_path, monkeypatch):
    from hylr_rectify import Attempt
    n = _verify_node(tmp_path, monkeypatch, [{"choice": "C", "reason": "a door"}])
    (tmp_path / "detections.jsonl").write_text(json.dumps(_det("100_0", [200, 120, 420, 330])) + "\n")
    assert n.verify_handoff("obj_t", "towel", "none", "a door") is True               # qualified "no" #1
    assert n.verify_negatives["obj_t"] == 1
    ev = _event(n)
    with open(tmp_path / "detections.jsonl", "a") as fh:
        fh.write(json.dumps(_det("102_0", [180, 100, 440, 360], idx=1)) + "\n")
    n.verify_ask(ev)
    _wait(n)
    ok, why, stop = n.verify_judge(Attempt(ev, {"action": "recrop", "how": "-"}, None, baseline={}), 1.0)
    assert not ok and stop and "2/2" in why
    assert n.confirm["obj_t"]["state"] == "rejected" and n.confirm["obj_t"]["why"].startswith("L2/verify")


def test_node_qualified_confusable_is_final_and_approach_times_out(tmp_path, monkeypatch):
    from hylr_rectify import Attempt
    n = _verify_node(tmp_path, monkeypatch, [])
    (tmp_path / "detections.jsonl").write_text(json.dumps(_det("100_0", [200, 120, 420, 330])) + "\n")
    assert n.verify_handoff("obj_t", "towel", "blanket", "thick") is False             # the verdict stands
    n.verify_handoff("obj_x", "towel", "none", "-")                                     # no centre: stands
    assert n.verify_inbox == []
    n.verify_center["obj_t"] = (0.58, -4.64, -1.57)
    n.verify_negatives.clear()
    (tmp_path / "detections.jsonl").write_text(json.dumps(_det("100_0", TOWEL_BOX)) + "\n")
    n.verify_tail = None
    assert n.verify_handoff("obj_t", "towel", "none", "-") is True
    ev = _event(n)
    att = Attempt(ev, {"action": "approach_view", "how": "-"}, None, baseline={})
    assert n.verify_judge(att, 10.0) is None                                            # still driving
    ok, why, stop = n.verify_judge(att, 80.0)
    assert not ok and not stop and why.startswith("no qualified view")


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Look-up rung: which border cuts a box, large one-side cuts count as ok, high labels, the look_up_view
#         distance, and the node -- a top cut offers look_up_view (a side cut does not), look_up_view stands at
#         the admission distance and raises the camera, and the verify viewpoint V0 faces the object.
# *****
def test_cut_edges_and_large_one_side_cut():
    assert hv.cut_edges(TOWEL_BOX, 640, 480) == ["right"]
    assert hv.cut_edges([200, 0, 260, 150], 640, 480) == ["top"]
    assert hv.cut_edges([200, 120, 420, 330], 640, 480) == [] and hv.cut_edges(None, 640, 480) == []
    grade, detail = hv.crop_grade([100, 0, 500, 300], 640, 480)          # 39 % of the image, top cut only
    assert grade == "ok" and "cut by the top border" in detail
    assert hv.crop_grade([0, 0, 500, 300], 640, 480)[0] == "truncated"   # two borders
    assert hv.crop_grade([200, 0, 260, 150], 640, 480)[0] == "truncated"  # small and cut


def test_high_labels_and_look_up_distance():
    assert hv.high_label("Windows") and hv.high_label("bathroom cabinet") and hv.high_label("TV")
    assert not hv.high_label("chair") and not hv.high_label("") and not hv.high_label("toilet")
    assert hv.high_label("chair", ["chair"])
    assert hv.look_up_distance([0, 0], [2, 0]) == 2.0
    assert hv.look_up_distance([0, 0], [5, 0]) == 3.0
    assert hv.look_up_distance([0, 0], [0.5, 0]) == 1.2
    assert hv.look_up_distance([None, None], [1, 0]) == 1.2


def test_node_top_cut_offers_look_up_and_the_view_raises_the_camera(tmp_path, monkeypatch):
    n = _verify_node(tmp_path, monkeypatch, [])
    (tmp_path / "detections.jsonl").write_text(json.dumps(_det("100_0", [200, 0, 260, 150])) + "\n")
    assert n.verify_handoff("obj_t", "towel", "none", "only the lower edge") is True
    assert n.verify_inbox[0]["edges"] == ["top"]
    ev = _event(n)
    assert "look_up_view" in n.verify_available(ev)
    # a side cut of a low target: no look-up rung
    side = _event_from(n, ["right"], ["towel"])
    assert "look_up_view" not in n.verify_available(side)
    # ... unless the target is a high category
    assert "look_up_view" in n.verify_available(_event_from(n, ["right"], ["picture"]))

    import hylr_route
    stands = []
    monkeypatch.setattr(hylr_route, "CoarseGrid", lambda grid, gi, route: object())
    monkeypatch.setattr(hylr_route, "anchor_viewpoints", lambda cg, xy, cfg: (
        stands.append(cfg["anchor_view_m"]) or [(xy[0] - cfg["anchor_view_m"], xy[1]),
                                                (xy[0] + cfg["anchor_view_m"], xy[1])]))
    n.rect_grid, n.route, n.rect_robot = (None, None), {}, (-4.0, -4.64, 0.0)
    detail = n.verify_go(ev, "look", "look_up_view")
    assert stands == [3.0]                              # admitted from 4.7 m away: clamped to verify_look_max_m
    assert n.verify_vp["look_up"] and "camera raised to +10 deg for 3 frames" in detail
    assert n.verify_vp["xy"] == [0.58 - 3.0, -4.64]     # the robot's side
    # the approach of a top-cut candidate raises the camera too; of a side-cut one it does not
    n.verify_go(ev, "near", "approach_view")
    assert n.verify_vp["look_up"] and stands[-1] == 1.2
    n.verify_go(side, "near", "approach_view")
    assert not n.verify_vp["look_up"]


def test_node_verify_viewpoint_faces_the_object_and_asks_for_look_up_frames(tmp_path, monkeypatch):
    import math
    n = _verify_node(tmp_path, monkeypatch, [])
    n.verify_vp = {"xy": [0.0, 0.0], "oid": "obj_t", "action": "look_up_view", "center": [1.0, 1.0],
                   "look_up": True}
    out = {"candidates": [{"id": 3, "utility": 0.5, "best_yaw": 0.0}, {"id": "V0", "utility": 0.1}]}
    n.rect_verify_first(out)
    v0 = out["candidates"][1]
    assert v0["route_rank"] == -1 and v0["utility"] == 1.5
    assert v0["best_yaw"] == round(math.pi / 4, 4) and v0["look_up_frames"] == 3 and v0["look_up_deg"] == 10.0
    assert "look_up_frames" not in out["candidates"][0]


def _event_from(n, edges, labels):
    from hylr_rectify import AnomalyEvent
    return AnomalyEvent("L2", "verify", "x", {"oid": "obj_t", "labels": labels, "center": [0.58, -4.64, -1.57],
                                             "edges": edges, "camera": [0.0, 0.0, 0.0]}, [0.58, -4.64])
