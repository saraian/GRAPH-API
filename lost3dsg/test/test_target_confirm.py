#!/usr/bin/env python3
# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Target confirmation in info_gain_node.evidence_confirm: FOUND size check at confirmation (severe
#         oversize skipped in the ranking, mild -> VLM required), vlm_confirm all (no acceptance without a VLM
#         yes; a VLM failure stays pending and is asked again after vlm_retry_s).
# *****
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))
pytest.importorskip("rclpy")

from hylr_belief import WhatBelief, lifecycle_params  # noqa: E402

ENVS = [{"key": "wall_art", "n": 565, "class": "Q860792",
         "small": [0.01, 0.05], "mid": [0.2, 1.1], "large": [0.3, 1.52]}]


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(msg)

    warning = info
    warn = info          # 2026-12-14 WangZX: rclpy loggers have both


class _Aligner:
    def size_envelopes(self, label):
        return ENVS if label == "picture" else []


def _box(cx, ext):
    return {f"{a}_{m}": c + (e / 2 if m == "max" else -e / 2)
            for a, c, e in zip("xyz", (cx, 0.0, 1.0), ext) for m in ("min", "max")}


def _row(oid, ext, cx=1.0):
    return {"object_id": oid, "label": "picture", "label_similarity": 1.0, "evidence": {"label": True},
            "bbox": _box(cx, ext), "distance_m": cx, "observation_stamp": 1.0}


def node(vlm_mode="all", size_gate="found", verdict="A"):
    import info_gain_node as ig
    n = object.__new__(ig._node_class())
    log = _Log()
    n.get_logger = lambda: log
    n.log = log
    n.lifecycle = lifecycle_params()
    n.what = WhatBelief(n.lifecycle)
    n.what.require_vlm = vlm_mode == "all"
    n.rejects = None
    n.anchor = None
    n.anchor_cfg = {}
    n.task = {"objectnav": {"disjoint_veto": False, "group_candidates": False}}
    n.objectnav_target = "picture"
    n.sem_context = {"target_fields": {"label": "picture"}, "ontology_aligner": object()}
    n.veto_aligner = _Aligner()
    n.vlm_mode, n.vlm_retry_s = vlm_mode, 20.0
    n.size_gate, n.size_severe, n.size_state = size_gate, 2.0, {}
    n.confirm, n.group_judge, n.group_member, n.vetoed = {}, {}, {}, {}
    n.object_generation = 0
    n.asked = []
    n.verify_center, n.rect_on = {}, False                 # 2026-12-14 WangZX: L2/verify (off here)

    def worker(oid, confus):                 # synchronous stand-in for the VLM thread
        n.asked.append(oid)
        if verdict is None:
            import time
            n.vlm_retry(n.confirm, oid, "VLM failed (timeout)", time.perf_counter())
        else:
            n.confirm[oid] = {"state": "accepted" if verdict == "A" else "rejected", "choice": verdict}
    n._confirm_worker = worker
    return n


def confirm(n, rows):
    import threading
    out = n.evidence_confirm(rows, [], ["label"], {"group_candidates": False})
    for t in threading.enumerate():          # the stand-in verdict lands before the next ranking
        if t.name == "objectnav-confirm":
            t.join(2.0)
    return out


def test_severe_oversize_is_skipped_every_ranking_and_never_asked():
    n = node()
    big = _row("obj_big", (10.52, 2.27, 1.67))
    assert confirm(n, [big]) == [] and confirm(n, [big]) == []
    assert n.asked == [] and n.what.items == []
    assert sum("[HyLR][SIZE]" in m for m in n.log.lines) == 1          # logged once, on the change
    big["bbox"] = _box(1.0, (0.9, 0.03, 0.6))                          # the box shrank after a merge
    assert [r["object_id"] for r in confirm(n, [big])] == []           # now asked (VLM pending this round)
    assert n.asked == ["obj_big"]
    assert [r["object_id"] for r in confirm(n, [big])] == ["obj_big"]


def test_vlm_all_needs_a_yes_even_without_confusables():
    n = node(verdict="A")
    r = _row("obj_a", (0.9, 0.03, 0.6))
    assert confirm(n, [r]) == []                                       # asked, verdict lands for the next round
    assert n.asked == ["obj_a"]
    out = confirm(n, [r])
    assert [x["object_id"] for x in out] == ["obj_a"] and out[0]["belief"] >= 0.95


def test_vlm_all_no_is_not_accepted():
    n = node(verdict="B")
    r = _row("obj_b", (0.26, 0.1, 0.77))
    confirm(n, [r])
    assert confirm(n, [r]) == [] and n.what.items[0]["state"] == "rejected"


def test_vlm_failure_stays_pending_and_is_asked_again_after_retry_s():
    n = node(verdict=None)
    r = _row("obj_c", (0.9, 0.03, 0.6))
    assert confirm(n, [r]) == [] and confirm(n, [r]) == []
    assert n.asked == ["obj_c"] and n.confirm["obj_c"]["state"] == "retry"
    assert n.what.items[0]["state"] == "candidate"                     # neither accepted nor rejected
    n.confirm["obj_c"]["after"] = 0.0                                  # retry time reached
    confirm(n, [r])
    assert n.asked == ["obj_c", "obj_c"] and n.confirm["obj_c"]["fails"] == 2


def test_confusable_mode_mild_oversize_forces_the_vlm():
    n = node(vlm_mode="confusable", verdict="A")
    ok = _row("obj_ok", (0.9, 0.03, 0.6))
    assert [x["object_id"] for x in confirm(n, [ok])] == ["obj_ok"]    # old rule: accepted at once, no VLM
    assert n.asked == []
    mild = _row("obj_mild", (2.4, 0.04, 1.0), cx=3.0)                  # 1.58x the wall-art bound
    assert [x["object_id"] for x in confirm(n, [mild])] == []
    assert n.asked == ["obj_mild"]
    assert [x["object_id"] for x in confirm(n, [mild])] == ["obj_mild"]


def test_size_gate_off_and_unknown_class_abstain():
    n = node(size_gate="off")
    big = _row("obj_big", (10.52, 2.27, 1.67))
    confirm(n, [big])
    assert n.asked == ["obj_big"]                                      # no size check: VLM decides
    n2 = node()
    n2.sem_context["target_fields"]["label"] = "unknownthing"
    n2.objectnav_target = "unknownthing"
    assert n2.target_size(big, "unknownthing") is None


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Deferred mode L in the node: start_deferred_l (fallback first, or the mode-L result when it lands
#         within llm_wait_s) and apply_deferred_l (hypotheses swapped into AnchorGain and the Where belief,
#         carrier coverage kept; a background failure keeps the fallback).
# *****
FALLBACK = [{"hid": "h0", "region_type": "kitchen", "b0": 1.0,
             "anchors": [{"carrier": "counter", "rel": "on", "p": 0.5}], "other": 0.5}]
LATE = [{"hid": "h0", "region_type": "living_room", "b0": 0.7,
         "anchors": [{"carrier": "sofa", "rel": "on", "p": 0.6}], "other": 0.4},
        {"hid": "h1", "region_type": "other_region", "b0": 0.3, "anchors": [], "other": 1.0}]


class _Rec:
    def __init__(self):
        self.data = {}

    def set(self, k, v):
        self.data[k] = v

    def flush(self, force=False):
        pass


def anchor_node():
    import info_gain_node as ig
    from hylr_belief import WhereBelief
    from info_gain import AnchorGain
    n = object.__new__(ig._node_class())
    log = _Log()
    n.get_logger = lambda: log
    n.log = log
    n.lifecycle = lifecycle_params()
    n.anchor_cfg = {"scan_wait_s": 5.0}
    n.anchor_stage = {"stage": "llm", "since": 0.0}
    n.object_generation = 0
    n.record = _Rec()
    n.anchor = {"mode": "fallback", "hypotheses": FALLBACK,
                "template": {"key": {"aliases": []}, "anchor_mode": "surface"}}
    n.anchor_gain = AnchorGain(None, FALLBACK, anchor_mode="surface")
    n.where = WhereBelief(FALLBACK, n.lifecycle)
    n.where.instances = [{"key": 0, "carrier": "table", "c": 0.7, "views": {(1, 1, "scan")},
                          "xyz": (1.0, 1.0, 0.5), "room": "r1", "oid": "o1", "label": "table"}]
    n.anchor_gain.where = n.where
    n.deferred_l = None
    return n


def _late(delay=0.0, fail=False):
    import time

    def resume():
        time.sleep(delay)
        if fail:
            raise TimeoutError("no complete reply within 90s")
        return {"mode": "L", "hypotheses": LATE, "llm_calls": 1, "timing": {"llm_s": 21.0},
                "template": {"key": {"aliases": ["mister"]}, "anchor_mode": "surface"}}
    return resume


def test_deferred_l_starts_on_fallback_then_swaps_in_with_coverage_kept():
    n = anchor_node()
    res = n.start_deferred_l(_late(0.2), dict(n.anchor), wait_s=0.0, budget_s=90.0)
    assert res["mode"] == "fallback" and res["deferred_l"]["state"] == "pending" and n.deferred_l is not None
    assert n.deferred_l["done"].wait(3.0)
    assert n.apply_deferred_l() and n.deferred_l is None
    assert n.anchor["mode"] == "L" and n.anchor["deferred_l"]["state"] == "applied"
    assert n.anchor_gain.hypotheses is LATE and n.anchor_gain.aliases == ["mister"]
    assert [h["region_type"] for h in n.where.hyps] == ["living_room", "other_region"]
    assert n.where.instances[0]["c"] == 0.7 and n.anchor_stage["stage"] == "ready"
    assert n.record.data["deferred_l"]["state"] == "applied" and n.object_generation == 1
    assert any("mode L applied" in m for m in n.log.lines)


def test_deferred_l_within_the_wait_is_used_from_the_start():
    n = anchor_node()
    res = n.start_deferred_l(_late(0.1), dict(n.anchor), wait_s=5.0, budget_s=90.0)
    assert res["mode"] == "L" and n.deferred_l is None


def test_deferred_l_wait_expires_then_fallback():
    import time
    n = anchor_node()
    t0 = time.time()
    res = n.start_deferred_l(_late(2.0), dict(n.anchor), wait_s=0.3, budget_s=90.0)
    assert res["mode"] == "fallback" and n.deferred_l is not None and time.time() - t0 < 1.5


def test_deferred_l_background_failure_keeps_the_fallback():
    n = anchor_node()
    n.start_deferred_l(_late(0.1, fail=True), dict(n.anchor), wait_s=0.0, budget_s=90.0)
    assert n.deferred_l["done"].wait(3.0)
    assert n.apply_deferred_l() is False
    assert n.anchor["mode"] == "fallback" and n.anchor_gain.hypotheses is FALLBACK
    assert n.anchor["deferred_l"]["state"] == "failed" and n.record.data["deferred_l"]["state"] == "failed"
    assert [h["region_type"] for h in n.where.hyps] == ["kitchen"]


# 2026-12-14 WangZX: L2/verify pending -- the candidate is held (no acceptance without a VLM yes, no rejection)
def test_verify_pending_holds_the_candidate():
    n = node(vlm_mode="confusable", verdict="A")
    n.confirm["obj_v"] = {"state": "verify", "choice": "none"}
    r = _row("obj_v", (0.9, 0.03, 0.6))
    for k in range(4):                                                  # redetections would accept it
        r["observation_stamp"] = 1.0 + k
        assert confirm(n, [r]) == []
    it = n.what.items[0]
    assert it["state"] == "candidate" and it["need_vlm"] and n.asked == []
    n.confirm["obj_v"] = {"state": "accepted", "choice": "picture", "why": "L2/verify yes"}
    assert [x["object_id"] for x in confirm(n, [r])] == ["obj_v"]


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Kinds of the target are not offered as other classes in the confirmation multiple choice ("side table"
#         rejected every real table when the target was "table"); siblings stay.
# *****
def test_narrower_class_is_a_kind_of_the_target_not_a_sibling():
    from info_gain_node import narrower_class
    assert narrower_class("side table", "table") and narrower_class("dining room table", "table")
    assert narrower_class("Side_Tables", "table")
    assert not narrower_class("table", "table") and not narrower_class("tables", "table")
    assert not narrower_class("side table", "coffee table")          # sibling: a real other class
    assert not narrower_class("table lamp", "table")                 # a lamp, not a table
    assert not narrower_class("picture frame", "picture")
    assert not narrower_class("", "table") and not narrower_class("side table", "")


def _confusable_node(classes, vlm_mode="confusable"):
    n = node(vlm_mode=vlm_mode)
    n.anchor = {"template": {"confirmation": {"confusables": [{"class": c, "cue": ""} for c in classes]}}}
    n.offered = []
    n._confirm_worker = lambda oid, confus: n.offered.append([c["class"] for c in confus])
    return n


def test_confirm_drops_kinds_of_the_target_and_keeps_other_classes():
    n = _confusable_node(["framed picture", "poster", "picture frame"])
    assert n.confirm_target(_row("obj_p", (0.9, 0.03, 0.6))) == "pending"
    import threading
    for t in threading.enumerate():
        if t.name == "objectnav-confirm":
            t.join(2.0)
    assert n.offered == [["poster", "picture frame"]]
    said = [m for m in n.log.lines if "not offered as another class" in m]
    assert len(said) == 1 and "'framed picture' is a kind of 'picture'" in said[0]
    n.confirm_target(_row("obj_q", (0.9, 0.03, 0.6)))
    assert sum("not offered as another class" in m for m in n.log.lines) == 1   # said once per run


def test_confirm_with_only_kinds_of_the_target_falls_back_to_the_old_rule():
    n = _confusable_node(["framed picture", "wall pictures"])
    assert n.confirm_target(_row("obj_p", (0.9, 0.03, 0.6))) == "unavailable"
    assert n.offered == []
    m = _confusable_node(["framed picture"], vlm_mode="all")            # vlm_confirm all still asks
    assert m.confirm_target(_row("obj_p", (0.9, 0.03, 0.6))) == "pending"
