#!/usr/bin/env python3
# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Look-up frames and the target exemption from perception.excluded_labels:
#         - feed (habitat_feed_host, imported with the sim-only modules stubbed): look_up_step, live_pitch_deg,
#           a heading goto that dwells, raises the camera for its look-up frames and ends at the base pitch,
#           and a new goto that puts a raised camera back;
#         - scene_analysis.effective_excluded_labels: the ObjectNav target is let through, nothing else.
# *****
import importlib.util
import os
import sys
import types

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src", "perception_module"))


@pytest.fixture
def feed(monkeypatch):
    fake_hab = types.ModuleType("habitat_sim")
    fake_hab.agent = types.SimpleNamespace(ActionSpec=object, ActuationSpec=object, AgentConfiguration=object)
    fake_hab.SensorType = types.SimpleNamespace(COLOR=0, DEPTH=1)
    fake_box = types.ModuleType("box_view")
    fake_box.BOX_EDGES, fake_box.box_corners_map, fake_box.project_visible = [], None, None
    fake_cfg = types.ModuleType("config")
    fake_cfg.CFG = {"habitat": {"single_floor": True, "floor_tolerance_m": 0.5, "camera_pitch_deg": -20.0}}
    fake_cfg.CFG_PATH = None
    for name, mod in (("habitat_sim", fake_hab), ("box_view", fake_box), ("config", fake_cfg)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setenv("FEED_CTRL_PORT", "0")
    monkeypatch.delenv("FEED_CAMERA_PITCH_DEG", raising=False)
    spec = importlib.util.spec_from_file_location("hfh_look_up", os.path.join(HERE, "habitat_feed_host.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_look_up_step_dwells_then_raises_holds_and_restores(feed):
    seq, dwell, look, tilted = [], 3, 3, False
    while True:
        act, dwell, look = feed.look_up_step(dwell, look, tilted)
        seq.append(act)
        tilted = act in ("tilt", "hold")
        if act in ("restore", "done"):
            break
    assert seq == ["dwell", "dwell", "dwell", "tilt", "hold", "hold", "restore"]
    # no look-up frames: the old dwell (ends on its last frame)
    seq, dwell = [], 3
    while True:
        act, dwell, _ = feed.look_up_step(dwell, 0, False)
        seq.append(act)
        if act in ("restore", "done"):
            break
    assert seq == ["dwell", "dwell", "done"]


def test_live_pitch_is_the_applied_tilt_else_the_configured_pitch(feed):
    ns = types.SimpleNamespace
    assert feed.CAMERA_PITCH_DEG == -20.0
    assert feed.live_pitch_deg(ns(tilt_now=None)) == -20.0
    assert feed.live_pitch_deg(ns(tilt_now=10.0)) == 10.0
    assert feed.live_pitch_deg(ns(_tilt_now=-45.0)) == -45.0          # ScheduledTour's stepped scan
    assert feed.live_pitch_deg(None) == -20.0


def _executor(feed, pitches):
    ex = feed.TaskExecutor.__new__(feed.TaskExecutor)
    agent_state = types.SimpleNamespace(position=[0.0, 0.0, 0.0])
    ex.sim = types.SimpleNamespace(get_agent=lambda i: types.SimpleNamespace(get_state=lambda: agent_state))
    ex.executor, ex.house_done, ex.tilt_now, ex.tilt_warned = "primitive", False, None, False
    ex.scans_done = ex.revisits_reached = ex.revisits_requested = ex.revisits_failed = 0
    ex.goto_seq, ex.leg = 0, {"frames": 0}
    r = feed.RevisitState([0, 0, 0], (1.0, 2.0, 0.0), 3, True, None, 0.0, 1)
    r.phase, r.yaw, r.turned = feed.RevisitState.SCAN, 0.5, True
    r.look_up_left, r.look_up_deg = 2, 10.0
    ex.revisit, ex.scan_left = r, 3
    return ex


def test_heading_goto_raises_the_camera_after_the_dwell_and_ends_level(feed, monkeypatch):
    pitches = []
    monkeypatch.setattr(feed, "set_sensor_pitch", lambda sim, deg: pitches.append(deg))
    monkeypatch.setattr(feed, "_fire_post_scan", lambda ctx: None)
    ex = _executor(feed, pitches)
    agent = types.SimpleNamespace(act=lambda a: pytest.fail("a heading dwell must not turn"))
    seen = []
    for _ in range(10):
        if ex.revisit is None:
            break
        ex.step(agent)
        seen.append(feed.live_pitch_deg(ex))
    assert ex.revisit is None and ex.last_revisit["outcome"] == "reached"
    assert seen == [-20.0, -20.0, -20.0, 10.0, 10.0, -20.0]     # 3 dwell, 2 raised, back to the base pitch
    assert pitches == [10.0, -20.0]


def test_a_new_goto_or_an_idle_executor_puts_the_camera_back(feed, monkeypatch):
    pitches = []
    monkeypatch.setattr(feed, "set_sensor_pitch", lambda sim, deg: pitches.append(deg))
    ex = _executor(feed, pitches)
    ex.tilt_now = 10.0
    ex.revisit = None
    ex.step(types.SimpleNamespace(act=lambda a: None))
    assert ex.tilt_now is None and pitches == [-20.0]


def test_a_refused_tilt_keeps_the_base_pitch_and_ends_the_goto(feed, monkeypatch):
    def refuse(sim, deg):
        raise RuntimeError("no magnum")
    monkeypatch.setattr(feed, "set_sensor_pitch", refuse)
    monkeypatch.setattr(feed, "_fire_post_scan", lambda ctx: None)
    ex = _executor(feed, [])
    agent = types.SimpleNamespace(act=lambda a: None)
    for _ in range(10):
        if ex.revisit is None:
            break
        ex.step(agent)
        assert feed.live_pitch_deg(ex) == -20.0
    assert ex.revisit is None and ex.tilt_warned


def test_the_objectnav_target_is_let_through_the_excluded_labels():
    from scene_analysis import effective_excluded_labels
    excluded = ["wall", "floor", "window", "window frame", "door"]
    said = []
    cfg = {"perception": {"excluded_labels": excluded},
           "task": {"mode": "ObjectNav", "objectnav": {"target": "Windows"}}}
    assert effective_excluded_labels(cfg, log=said.append) == ["wall", "floor", "window frame", "door"]
    assert len(said) == 1 and "'Windows'" in said[0]
    cfg["task"]["objectnav"]["target"] = "window_frame"
    assert effective_excluded_labels(cfg, log=said.append) == ["wall", "floor", "window", "door"]
    cfg["task"]["objectnav"]["target"] = "chair"                        # not excluded: list unchanged
    assert effective_excluded_labels(cfg) == excluded
    cfg["task"]["mode"] = "Building"
    cfg["task"]["objectnav"]["target"] = "window"
    assert effective_excluded_labels(cfg) == excluded                   # only ObjectNav exempts its target
