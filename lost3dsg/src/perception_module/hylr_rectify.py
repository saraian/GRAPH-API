#!/usr/bin/env python3
# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: HyLR lifecycle P3 -- closed-loop Monitor / Rectify with an episodic experience memory M_E.
#         Pure Python (no ROS): the exploration controller owns L1 (motion), info_gain_node owns L2-L4.
#
#         Design follows the closed-loop rectification of HIE-Plan (Sec. IV-C/D):
#           anomaly perception -> structured event zeta = {level, type, cause, evidence}
#           lowest sufficient level first: L1 motion -> L2 viewpoint -> L3 semantic -> L4 hypothesis
#           episodic memory Gamma = (chi, S, e), S = {cause, level, actions, rho = s / n}, e = retrieval key
#           top-Nr retrieval by cosine; direct reuse when sim >= theta, rho >= rho_plus and n >= n_min;
#           otherwise R+ (rho >= rho_plus) first, R- (rho <= rho_minus, n >= n_min, sim >= theta) last
#           (2026-12-15: demoted, no longer skipped), the recovery history H^R skipped;
#           write-back updates s / n or creates an entry, merges entries closer than theta,
#           and prunes to the capacity by retention phi = a_rho * rho + a_n * log(1 + n).
#         Differences: the key is geometric features + MiniLM text instead of OpenCLIP; L1 / L2 run a rule
#         ladder (no LLM), only L3 / L4 may hand R+ / R- / H^R to the LLM (llm_max_calls per episode).
# *****
"""Monitor / Rectify / experience memory for the HyLR ObjectNav lifecycle (phase P3)."""

import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

RECOVERY_DEFAULTS = {
    "mode": "hylr",                 # hylr | off (off = behaviour before P3)
    # L1 motion (exploration controller)
    "stuck_window_s": 20.0,         # driving for this long ...
    "stuck_min_move_m": 0.5,        # ... with less net motion than this = stuck
    "oscillation_targets": 4,       # last N goto targets alternate A-B-A-B
    "oscillation_radius_m": 0.5,
    "repeat_fail_radius_m": 1.0,    # this many failed gotos within this radius
    "repeat_fail_count": 2,
    "l1_success_s": 30.0,           # an L1 action succeeds when the robot moves l1_success_move_m in this time
    "l1_success_move_m": 1.0,
    # L2 viewpoint
    "expect_min_ratio": 0.5,        # realised / predicted coverage gain of the expected carriers below this
    "expect_min_pred": 0.05,        # ... when the predicted gain was at least this
    "expect_settle_s": 3.0,         # judge this long after arrival (heading dwell + one ranking)
    "l2_window_s": 120.0,           # an L2 action succeeds if the carriers reach l2_success_cover in this time
    "l2_success_cover": 0.8,
    "l2_skip_radius_m": 0.5,
    # L3 semantic
    "l3_room_explored": 0.7,        # judge a room once this share of its polygon is mapped
    "l3_min_p": 0.15,               # template carriers with p(k | h) at least this are "expected"
    "l3_quiet_s": 60.0,             # an L3 action succeeds if the same anomaly does not recur in this time
    # 2026-12-14 WangZX: unclassified_room waits for the room classifier, split_room_type is confirmed by it
    "l3_unclassified_wait_s": 45.0, # a mapped room must stay unclassified this long (classifier latency)
    "l3_confirm_s": 120.0,          # split_room_type: wait this long for the classifier to confirm the type
    # L4 hypothesis
    "z_alarm": 0.05,                # evidence Z_t below this = the prior is contradicted
    "stagnation_visits": 3,         # this many arrivals within stagnation_radius_m without a change of Z_t
    "stagnation_radius_m": 1.0,
    "stagnation_dz": 0.01,
    "l4_window_s": 90.0,
    # M_E (HIE-Plan values)
    "top_n": 5,
    "sim_reuse": 0.85,              # theta
    "rho_plus": 0.7,
    "rho_minus": 0.3,
    "n_min": 2,
    "alpha_rho": 0.6,
    "alpha_n": 0.4,
    "capacity": 500,
    "llm_max_calls": 2,             # L3 / L4 LLM calls per episode
    "llm_timeout_s": 60.0,          # recovery LLM call (worker thread); a timeout is "unavailable", not "failed"
    "experience_write": True,       # false (or lifecycle.memory_write false): M_E is read-only
}
# 2026-12-14 WangZX: L2/verify parameters (hylr_verify.VERIFY_DEFAULTS), set in the same recovery block
from hylr_verify import VERIFY_DEFAULTS, verify_params  # noqa: E402
RECOVERY_DEFAULTS.update(VERIFY_DEFAULTS)

LEVELS = ("L1", "L2", "L3", "L4")
LEVEL_NAMES = {"L1": "motion", "L2": "viewpoint", "L3": "semantic", "L4": "hypothesis"}
LADDERS = {
    "L1": ("backtrack", "rotate_scan", "switch_driver", "blacklist"),
    "L2": ("alt_viewpoint", "blacklist_viewpoint", "known_reachable"),
    "L3": ("drop_carrier", "add_carrier", "split_room_type", "llm_reground"),
    "L4": ("discount_coverage", "boost_other_region", "llm_reinstantiate"),
}
# 2026-12-14 WangZX: event types with a ladder of their own (the controller's found-but-unreachable target)
LADDERS_BY_TYPE = {
    "target_unreachable": ("defer_retry", "approach_other_side", "known_reachable"),
    # 2026-12-14 WangZX: a target candidate whose VLM "no" came from an unusable view (hylr_verify): ask again on
    # a better archived view, drive to a view facing it, then to its other side. Exhausted = final rejection.
    "verify": ("recrop", "look_up_view", "approach_view", "alt_side_view"),   # 2026-12-15 WangZX: + look_up_view
}
# 2026-12-14 WangZX: event types whose exhausted ladder ends the anomaly instead of escalating
NO_ESCALATION = frozenset({"verify"})
LLM_ACTIONS = frozenset({"llm_reground", "llm_reinstantiate"})
ROOM_TYPES = ("kitchen", "living_room", "dining_room", "bathroom", "bedroom", "office", "hallway", "entryway",
              "laundry_room", "closet", "garage", "balcony", "other_region")
TEXT_DIM = 64                       # hashed bag of words when no sentence encoder is available


def recovery_params(cfg=None):
    p = dict(RECOVERY_DEFAULTS)
    for k, v in (cfg or {}).items():
        if k in p:
            p[k] = v
    p["mode"] = str(p.get("mode") or "hylr").lower()
    p.update(verify_params(p))                  # 2026-12-14 WangZX: L2/verify casts
    for k in ("top_n", "n_min", "capacity", "llm_max_calls", "oscillation_targets", "repeat_fail_count",
              "stagnation_visits"):
        p[k] = max(0, int(p[k]))
    return p


def enabled(params):
    return str((params or {}).get("mode", "hylr")).lower() == "hylr"


# ------------------------------------------------------------------------------------------------
# Events and recovery history
# ------------------------------------------------------------------------------------------------
class AnomalyEvent:
    """zeta = {level, type, cause, evidence}, located at xy (None = not located)."""

    def __init__(self, level, type_, cause, evidence=None, xy=None, room_type=None, t=None):
        self.level, self.type, self.cause = level, type_, cause
        self.evidence = dict(evidence or {})
        self.xy = None if xy is None else (float(xy[0]), float(xy[1]))
        self.room_type = room_type
        self.t = time.time() if t is None else float(t)

    @property
    def label(self):
        return f"{self.level}/{LEVEL_NAMES.get(self.level, '?')}"

    def cluster(self, cell_m=1.0):
        """H^R key: same anomaly type at about the same place."""
        if self.xy is None:
            return (self.level, self.type, None)
        return (self.level, self.type, round(self.xy[0] / cell_m), round(self.xy[1] / cell_m))

    def text(self):
        return f"{self.level} {LEVEL_NAMES.get(self.level, '')} {self.type.replace('_', ' ')}: {self.cause}" + (
            f" in {self.room_type.replace('_', ' ')}" if self.room_type else "")

    def escalate(self, cause=None):
        """The same anomaly one level up (its ladder was exhausted)."""
        if self.type in NO_ESCALATION:          # 2026-12-14 WangZX: L2/verify ends in a decision, not L3
            return None
        i = LEVELS.index(self.level)
        if i + 1 >= len(LEVELS):
            return None
        return AnomalyEvent(LEVELS[i + 1], "escalated", cause or f"{self.label} {self.type} exhausted",
                            dict(self.evidence, from_level=self.level, from_type=self.type), self.xy,
                            self.room_type)

    def key_text(self):
        """Text half of the retrieval key: what kind of anomaly where, without coordinates."""
        parts = [LEVEL_NAMES.get(self.level, ""), self.type.replace("_", " ")]
        if self.room_type:
            parts.append("in " + self.room_type.replace("_", " "))
        for k in ("carriers", "labels"):
            if self.evidence.get(k):
                parts.append(" ".join(str(x).replace("_", " ") for x in self.evidence[k])[:120])
        if self.evidence.get("from_type"):
            parts.append("after " + str(self.evidence["from_type"]).replace("_", " "))
        return " ".join(p for p in parts if p)

    def to_dict(self):
        return {"level": self.level, "type": self.type, "cause": self.cause, "xy": self.xy,
                "room_type": self.room_type, "evidence": self.evidence, "t": round(self.t, 2)}


class RecoveryHistory:
    """H^R: actions tried per anomaly cluster in this episode, with their outcome (loop guard)."""

    def __init__(self):
        self.tried = {}

    def actions(self, cluster):
        return [a for a, _ in self.tried.get(cluster, [])]

    def add(self, cluster, action, outcome):
        self.tried.setdefault(cluster, []).append((action, outcome))

    def summary(self, cluster):
        return [{"action": a, "outcome": o} for a, o in self.tried.get(cluster, [])]

    # *****
    # Date: 2026-12-14
    # Editor: WangZX
    # Remark: escalation needs evidence that this level is insufficient: at least one action of the cluster
    #         ran and failed. Actions that could not run ("unavailable", e.g. an LLM timeout) do not count.
    # *****
    def failed(self, cluster):
        return any(o == "failed" for _, o in self.tried.get(cluster, []))


# ------------------------------------------------------------------------------------------------
# Monitor: detectors (pure functions)
# ------------------------------------------------------------------------------------------------
def detect_stuck(track, now, params):
    """track: [(t, x, y)] samples of the robot while a goto drives (scan phases excluded)."""
    window, min_move = float(params["stuck_window_s"]), float(params["stuck_min_move_m"])
    recent = [s for s in track or [] if now - s[0] <= window]
    if len(recent) < 2 or recent[-1][0] - recent[0][0] < 0.9 * window or (track[0][0] > now - window):
        return None
    moved = max(math.dist(recent[0][1:3], s[1:3]) for s in recent)
    if moved >= min_move:
        return None
    x, y = recent[-1][1], recent[-1][2]
    return AnomalyEvent("L1", "stuck", f"{moved:.2f} m in {window:.0f} s near ({x:.1f}, {y:.1f})",
                        {"moved_m": round(moved, 3), "window_s": window}, (x, y))


def detect_oscillation(targets, params):
    """targets: goto targets [(x, y)] in sending order; A-B-A-B with A far from B."""
    n, r = int(params["oscillation_targets"]), float(params["oscillation_radius_m"])
    if n < 4 or len(targets or []) < n:
        return None
    last = [tuple(t[:2]) for t in targets[-n:]]
    evens, odds = last[0::2], last[1::2]
    same_a = all(math.dist(evens[0], p) <= r for p in evens)
    same_b = all(math.dist(odds[0], p) <= r for p in odds)
    if not (same_a and same_b) or math.dist(evens[0], odds[0]) <= 2.0 * r:
        return None
    a, b = evens[0], odds[0]
    return AnomalyEvent("L1", "oscillation", f"alternating ({a[0]:.1f}, {a[1]:.1f}) <-> ({b[0]:.1f}, {b[1]:.1f})",
                        {"a": list(a), "b": list(b)}, b)


def detect_repeat_failure(failures, xy, params):
    """failures: [(t, x, y)] of failed gotos; xy: the goto that just failed."""
    if xy is None:
        return None
    r, n = float(params["repeat_fail_radius_m"]), int(params["repeat_fail_count"])
    near = [f for f in failures or [] if math.dist(f[1:3], xy[:2]) <= r]
    if n <= 0 or len(near) < n:
        return None
    return AnomalyEvent("L1", "repeat_failure", f"{len(near)} failed gotos within {r:.1f} m of "
                        f"({xy[0]:.1f}, {xy[1]:.1f})", {"failures": len(near)}, xy)


def predicted_gain(expected, before):
    """Predicted coverage gain sum_k [1 - (1 - c_k)(1 - d_k)] - c_k of the expected carriers."""
    return sum((1.0 - (1.0 - float(before.get(k, 0.0))) * (1.0 - float(d))) - float(before.get(k, 0.0))
               for k, d in (expected or {}).items())


def detect_expectation_miss(expected, before, after, params, xy=None, labels=None):
    """L2: the look from a reached viewpoint added less than expect_min_ratio of the predicted coverage."""
    pred = predicted_gain(expected, before)
    if pred < float(params["expect_min_pred"]):
        return None
    real = sum(max(0.0, float(after.get(k, 0.0)) - float(before.get(k, 0.0))) for k in expected)
    ratio = real / pred
    if ratio >= float(params["expect_min_ratio"]):
        return None
    names = ", ".join(sorted({str((labels or {}).get(k, k)) for k in expected}))[:80]
    return AnomalyEvent("L2", "expectation_miss", f"coverage +{real:.2f} of predicted +{pred:.2f} "
                        f"({names})", {"carriers": sorted(str(k) for k in expected), "ratio": round(ratio, 3),
                                       "predicted": round(pred, 3), "realised": round(real, 3)}, xy)


def detect_semantic_mismatch(room_id, room_type, explored, expected, present, feasible, params, xy=None,
                             unclassified_s=None):
    """L3 for one mapped room: template carriers missing, feasible carriers the template lacks, no room type.

    expected: {carrier: p(k | h)} of the room's type; present: carrier types found in the room;
    feasible: carrier types the target can stand on (FOUND). Returns a list of events (one per kind).
    unclassified_s: how long the room has been mapped and unclassified (None = unknown, no wait).
    """
    if explored < float(params["l3_room_explored"]):
        return []
    out = []
    if not room_type:
        # 2026-12-14 WangZX: give the room classifier time before calling the room unclassified
        if unclassified_s is not None and unclassified_s < float(params["l3_unclassified_wait_s"]):
            return out
        out.append(AnomalyEvent("L3", "unclassified_room", f"room {room_id} {explored:.0%} mapped, "
                                f"no room type for {unclassified_s or 0.0:.0f} s",
                                {"room_id": room_id, "explored": round(explored, 3)}, xy))
        return out
    # 2026-12-14 WangZX: a room type with no carrier anchors (not a hypothesis, or a region-only template)
    # has no template to contradict -- no missing / unexpected carrier check
    if not expected:
        return out
    missing = sorted(k for k, p in (expected or {}).items() if p >= float(params["l3_min_p"]) and k not in present)
    if missing:
        out.append(AnomalyEvent("L3", "missing_carrier", f"{room_type} {room_id} has no {', '.join(missing)}",
                                {"room_id": room_id, "carriers": missing, "explored": round(explored, 3)}, xy,
                                room_type))
    extra = sorted(k for k in present if k not in (expected or {}) and k in (feasible or ()))
    if extra:
        out.append(AnomalyEvent("L3", "unexpected_carrier", f"{room_type} {room_id} has {', '.join(extra)} "
                                "(not in the template)", {"room_id": room_id, "carriers": extra}, xy, room_type))
    return out


def detect_prior_contradicted(z, params, xy=None):
    if z is None or z >= float(params["z_alarm"]):
        return None
    return AnomalyEvent("L4", "prior_contradicted", f"evidence Z_t={z:.3f} < {float(params['z_alarm']):.2f}",
                        {"z": round(float(z), 4)}, xy)


def detect_stagnation(arrivals, params):
    """arrivals: [(t, x, y, z)] reached viewpoints with Z_t at arrival; the robot keeps returning to one
    place while the evidence does not change."""
    n, r = int(params["stagnation_visits"]), float(params["stagnation_radius_m"])
    if n <= 1 or len(arrivals or []) < n:
        return None
    last = arrivals[-n:]
    if any(math.dist(last[0][1:3], a[1:3]) > r for a in last):
        return None
    dz = max(a[3] for a in last) - min(a[3] for a in last)
    if dz >= float(params["stagnation_dz"]):
        return None
    x, y = last[-1][1], last[-1][2]
    return AnomalyEvent("L4", "stagnation", f"{n} arrivals within {r:.1f} m of ({x:.1f}, {y:.1f}), "
                        f"dZ {dz:.3f}", {"visits": n, "dz": round(dz, 4)}, (x, y))


# ------------------------------------------------------------------------------------------------
# Retrieval key e: geometric features + text, each L2-normalised, concatenated, L2-normalised
# ------------------------------------------------------------------------------------------------
def _ray(grid, res, ox, oy, x, y, theta, max_m, occ_thresh=65):
    """Free length of a ray on an occupancy grid (unknown and occupied cells stop it)."""
    h, w = grid.shape
    step = max(res, 1e-3)
    d = 0.0
    while d < max_m:
        d += step
        c = int(math.floor((x + d * math.cos(theta) - ox) / res))
        r = int(math.floor((y + d * math.sin(theta) - oy) / res))
        if not (0 <= r < h and 0 <= c < w):
            return d - step
        v = int(grid[r, c])
        if v < 0 or v >= occ_thresh:
            return d - step
    return max_m


def geometry_features(grid, res, ox, oy, xy, doorways=(), room_type=None, max_m=3.0, open_m=1.5,
                      doorway_m=0.8):
    """[clearance, passage width, open directions, at a doorway] + room-type one-hot (len 4 + |ROOM_TYPES|).

    clearance: min free ray length over 16 directions; passage width: min over 8 axes of the two opposite
    ray lengths; open directions: share of 8 rays with at least open_m free; doorway: within doorway_m of
    a doorway point. Everything scaled to [0, 1].
    """
    feats = [0.0, 0.0, 0.0, 0.0]
    if grid is not None and xy is not None and getattr(grid, "size", 0):
        rays = [_ray(grid, res, ox, oy, xy[0], xy[1], 2.0 * math.pi * k / 16.0, max_m) for k in range(16)]
        clearance = min(rays)
        width = min(rays[k] + rays[k + 8] for k in range(8))
        open_dirs = sum(1 for k in range(0, 16, 2) if rays[k] >= open_m)
        feats = [clearance / max_m, min(1.0, width / (2.0 * max_m)), open_dirs / 8.0, 0.0]
    if xy is not None and any(math.dist(xy[:2], d[:2]) <= doorway_m for d in doorways or ()):
        feats[3] = 1.0
    onehot = [1.0 if room_type == t else 0.0 for t in ROOM_TYPES]
    return feats + onehot


def hashed_text(text, dim=TEXT_DIM):
    v = [0.0] * dim
    for tok in str(text or "").lower().replace("/", " ").replace(":", " ").split():
        v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
    return v


def _unit(v):
    n = math.sqrt(sum(float(x) * float(x) for x in v))
    return [float(x) / n for x in v] if n > 1e-12 else [0.0 for _ in v]


def retrieval_key(geom, text, embed_fn=None):
    """e = normalise(normalise(geom) ++ normalise(text vector)) (HIE-Plan: concatenated, L2-normalised)."""
    tv = None
    if embed_fn is not None:
        try:
            tv = [float(x) for x in list(embed_fn([text])[0])]
        except Exception:                 # noqa: BLE001 - encoder unavailable: hashed words
            tv = None
    if tv is None:
        tv = hashed_text(text)
    return [round(x, 5) for x in _unit(_unit(geom) + _unit(tv))]


def event_key(event, encoder=None, grid=None, res=0.05, ox=0.0, oy=0.0, doorways=(), room_type=None):
    """e for one event: geometry around event.xy + its key text."""
    rt = room_type or event.room_type
    return retrieval_key(geometry_features(grid, res, ox, oy, event.xy, doorways, rt), event.key_text(), encoder)


class MiniLM:
    """all-MiniLM-L6-v2 loaded in a background thread (the controller has no embedding model of its own).
    Until it is ready, or if it fails, encode() returns None and the hashed text vector is used."""

    def __init__(self, model=None):
        self.model = model
        self.failed = False
        self._thread = None

    def start(self):
        if self.model is not None or self._thread is not None:
            return self
        import threading

        def load():
            try:
                import importlib.util
                import sys
                try:
                    spec = importlib.util.find_spec("datasets")
                except (ImportError, ValueError):
                    spec = None
                if spec is not None and spec.origin in (None, "namespace"):
                    sys.modules["datasets"] = None       # the repo's datasets/ folder is not HF datasets
                from sentence_transformers import SentenceTransformer
                cache = (os.environ.get("HF_HUB_CACHE")
                         or os.path.join(os.environ.get("HF_HOME", "/models/hf"), "hub"))
                self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", cache_folder=cache)
            except Exception:                 # noqa: BLE001 - hashed text keys instead
                self.failed = True

        self._thread = threading.Thread(target=load, daemon=True, name="hylr-minilm")
        self._thread.start()
        return self

    def __call__(self, texts):
        if self.model is None:
            raise RuntimeError("MiniLM not loaded")
        return self.model.encode(list(texts))


def _point_in_polygon(xy, poly):
    x, y = xy[0], xy[1]
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i][0], poly[i][1]
        x2, y2 = poly[(i + 1) % n][0], poly[(i + 1) % n][1]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / ((y2 - y1) or 1e-12) + x1:
            inside = not inside
    return inside


def room_context(room_doc, xy):
    """(room_id, room type, doorway points) from room_manager's room.json document (dict) at xy."""
    if not isinstance(room_doc, dict):
        return None, None, []
    rooms = room_doc.get("rooms") or (room_doc.get("building") or {}).get("rooms") or []
    doors = []
    for cut in (room_doc.get("confirmed_door_cuts") or {}).values():
        if isinstance(cut, dict) and isinstance(cut.get("world"), (list, tuple)) and len(cut["world"]) >= 2:
            doors.append((float(cut["world"][0]), float(cut["world"][1])))
    for k in (room_doc.get("doorway_room_edges") or {}):
        try:
            x, y = str(k).split(",")[:2]
            doors.append((float(x), float(y)))
        except ValueError:
            pass
    rid, rtype = None, None
    for room in rooms:
        if not isinstance(room, dict) or room.get("active") is False:
            continue
        poly = room.get("polygon") or []
        if xy is not None and len(poly) >= 3 and _point_in_polygon(xy, poly):
            rid = room.get("room_id")
            try:
                import anchor_template as at
                rtype = at.room_type(room.get("semantic_label") or "")
            except Exception:                 # noqa: BLE001 - no vocabulary: no room type
                rtype = None
    return rid, rtype, doors


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


# ------------------------------------------------------------------------------------------------
# M_E: episodic experience memory
# ------------------------------------------------------------------------------------------------
def retention(entry, params):
    """phi = alpha_rho * rho + alpha_n * log(1 + n) (HIE-Plan, no recency term)."""
    n = float(entry.get("n", 0))
    rho = float(entry.get("s", 0)) / n if n > 0 else 0.0
    return float(params["alpha_rho"]) * rho + float(params["alpha_n"]) * math.log1p(n)


def _rho(entry):
    n = float(entry.get("n", 0))
    return float(entry.get("s", 0)) / n if n > 0 else 0.0


class ExperienceMemory:
    """Gamma = (chi, S, e) entries in <memory dir>/experience.json, shared by the controller and info_gain_node.

    Concurrency: each node keeps its own deltas (s, n increments and new entries) and applies them to the
    latest file content under an exclusive fcntl lock, then merges / prunes and replaces the file atomically.
    """

    def __init__(self, path, params=None, writable=True, log=None):
        self.path = Path(path) if path else None
        self.p = recovery_params(params)
        self.writable = bool(writable) and bool(self.p.get("experience_write", True)) and self.path is not None
        self.log = log or (lambda *_: None)
        self.entries = []
        self._delta = {}                  # id -> [ds, dn]
        self._new = {}                    # id -> entry created here, not saved yet
        self.reload()

    # ---- file
    def _read(self):
        if self.path is None or not self.path.is_file():
            return []
        try:
            doc = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [e for e in (doc.get("entries") if isinstance(doc, dict) else doc) or [] if isinstance(e, dict)]

    def reload(self):
        self.entries = self._read() + list(self._new.values())

    def save(self):
        """Apply this node's deltas to the latest file content; merge, prune, write atomically."""
        if not self.writable or (not self._delta and not self._new):
            return False
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        with open(lock_path, "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                disk = {e.get("id"): e for e in self._read()}
                for eid, entry in self._new.items():
                    disk.setdefault(eid, dict(entry))      # its s / n so far travel with it
                for eid, (ds, dn) in self._delta.items():
                    if eid in disk:
                        disk[eid]["s"] = int(disk[eid].get("s", 0)) + int(ds)
                        disk[eid]["n"] = int(disk[eid].get("n", 0)) + int(dn)
                        disk[eid]["t"] = time.time()
                entries = self._prune(self._merge(list(disk.values())))
                fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".experience.", suffix=".tmp")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump({"version": 1, "entries": entries}, fh, indent=1)
                os.chmod(tmp, 0o644)               # 2026-12-14 WangZX: readable from the host (mkstemp is 0600)
                os.replace(tmp, self.path)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)
        self._delta.clear()
        self._new.clear()
        self.entries = entries
        return True

    # ---- maintenance
    def _merge(self, entries):
        """Entries of one level and action closer than theta are merged (s, n summed, keys averaged)."""
        theta = float(self.p["sim_reuse"])
        out = []
        for e in sorted(entries, key=lambda x: -int(x.get("n", 0))):
            twin = next((o for o in out if o.get("level") == e.get("level")
                         and o.get("actions") == e.get("actions") and cosine(o.get("e"), e.get("e")) > theta), None)
            if twin is None:
                out.append(dict(e))
                continue
            na, nb = max(1, int(twin.get("n", 0))), max(1, int(e.get("n", 0)))
            twin["e"] = [round(x, 5) for x in _unit([(a * na + b * nb) for a, b in zip(twin["e"], e["e"])])]
            twin["s"] = int(twin.get("s", 0)) + int(e.get("s", 0))
            twin["n"] = int(twin.get("n", 0)) + int(e.get("n", 0))
            twin.setdefault("merged", []).append(e.get("id"))
        return out

    def _prune(self, entries):
        cap = int(self.p["capacity"])
        if cap <= 0 or len(entries) <= cap:
            return entries
        return sorted(entries, key=lambda e: -retention(e, self.p))[:cap]

    # ---- retrieval / write-back
    def retrieve(self, key, level=None):
        """Top-Nr (sim, entry) by cosine, same level only (the actions of a ladder belong to one level)."""
        scored = [(cosine(key, e.get("e")), e) for e in self.entries
                  if level is None or e.get("level") == level]
        scored.sort(key=lambda t: -t[0])
        return scored[:int(self.p["top_n"])]

    def record(self, key, event, action, success, context=None):
        """Write-back of one outcome: the closest entry with this level / action (sim > theta) or a new one."""
        if not self.writable:
            return None
        hits = [(s, e) for s, e in self.retrieve(key, event.level) if e.get("actions") == [action]]
        hit = next((e for s, e in hits if s > float(self.p["sim_reuse"])), None)
        if hit is None:
            eid = hashlib.sha1(f"{time.time()}-{os.getpid()}-{event.type}-{action}".encode()).hexdigest()[:6]
            hit = {"id": eid, "level": event.level, "cause": event.type, "actions": [action], "s": 0, "n": 0,
                   "e": list(key), "chi": dict(context or {}, text=event.text(), room_type=event.room_type),
                   "t": time.time()}
            self._new[eid] = hit
            self.entries.append(hit)
        hit["s"] = int(hit.get("s", 0)) + (1 if success else 0)
        hit["n"] = int(hit.get("n", 0)) + 1
        if hit["id"] not in self._new:
            d = self._delta.setdefault(hit["id"], [0, 0])
            d[0] += 1 if success else 0
            d[1] += 1
        self.save()
        return hit


def describe_entry(sim, entry):
    return f"#{entry.get('id')} sim {sim:.2f} rho {_rho(entry):.2f} n {int(entry.get('n', 0))}"


# ------------------------------------------------------------------------------------------------
# Rectify: choose the next action for an event
# ------------------------------------------------------------------------------------------------
def choose_action(event, key, memory, history, params, available=None):
    """The next action for `event` and how it was chosen.

    Returns {"action", "how", "entry", "sim", "rank", "of", "r_plus", "r_minus"} or None (ladder exhausted).
    1. direct reuse: the best M_E hit with sim >= theta, rho >= rho_plus, n >= n_min whose action is still
       untried for this cluster (H^R) and available;
    2. otherwise the level's ladder with the R+ actions moved first, the R- actions (n >= n_min, sim >= theta)
       moved last and H^R skipped (2026-12-15: R- demotes, it no longer skips).
    """
    ladder = list(LADDERS_BY_TYPE.get(event.type) or LADDERS[event.level])
    tried = set(history.actions(event.cluster()))
    ok = [a for a in ladder if a not in tried and (available is None or a in available)]
    hits = memory.retrieve(key, event.level) if memory is not None else []
    theta, rp, rm = float(params["sim_reuse"]), float(params["rho_plus"]), float(params["rho_minus"])
    for sim, e in hits:
        a = (e.get("actions") or [None])[0]
        if (a in ok and sim >= theta and _rho(e) >= rp and int(e.get("n", 0)) >= int(params["n_min"])):
            return {"action": a, "how": f"M_E reuse {describe_entry(sim, e)}", "entry": e, "sim": sim,
                    "rank": ladder.index(a) + 1, "of": len(ladder), "r_plus": [], "r_minus": []}
    r_plus = [(e.get("actions") or [None])[0] for s, e in hits if _rho(e) >= rp and int(e.get("n", 0)) > 0]
    # *****
    # Date: 2026-12-15
    # Editor: WangZX
    # Remark: R- needs the same evidence as direct reuse (n >= n_min, sim >= theta) and only demotes: R- actions
    #         go to the end of the ladder instead of being skipped. Before, one failure (s/n 0/1) from any past
    #         episode skipped an action, so three such entries emptied the target_unreachable ladder and the
    #         confirmed target was given up at the first anomaly. Only H^R and availability can exhaust a ladder.
    # *****
    nmin = int(params["n_min"])
    r_minus = [(e.get("actions") or [None])[0] for s, e in hits
               if _rho(e) <= rm and int(e.get("n", 0)) >= nmin and s >= theta]
    r_minus = [a for a in dict.fromkeys(r_minus) if a not in r_plus]
    order = [a for a in dict.fromkeys(r_plus) if a in ok] + [a for a in ok if a not in r_plus]
    order = [a for a in order if a not in r_minus] + [a for a in order if a in r_minus]
    if not order:
        return None
    a = order[0]
    notes = [f"ladder {ladder.index(a) + 1}/{len(ladder)}"]
    if a in r_plus:
        notes.append("R+ first")
    demoted = [x for x in r_minus if x in ok]
    if demoted:
        notes.append(("only R- left " if a in r_minus else "R- last ") + ",".join(demoted))
    if tried:
        notes.append("H^R " + ",".join(sorted(tried)))
    return {"action": a, "how": " | ".join(notes), "entry": None, "sim": None,
            "rank": ladder.index(a) + 1, "of": len(ladder), "r_plus": r_plus, "r_minus": r_minus}


def recovery_note(event, choice, history):
    """Text for the L3 / L4 LLM prompt: the anomaly, R+ / R- of M_E and the recovery history H^R."""
    return json.dumps({"anomaly": event.to_dict(),
                       "worked_before_R_plus": sorted(set(choice.get("r_plus") or [])),
                       "failed_before_R_minus": sorted(set(choice.get("r_minus") or [])),
                       "tried_this_episode_H_R": history.summary(event.cluster())}, ensure_ascii=False)


def log_monitor(event):
    return f"[HyLR][MONITOR] {event.label} {event.type.replace('_', ' ')}: {event.cause}"


def log_rectify(event, choice, detail=""):
    return (f"[HyLR][RECTIFY] {event.label} -> {choice['action']}{(' ' + detail) if detail else ''} "
            f"[{choice['how']}]")


def log_outcome(event, action, success, why, entry=None):
    """success None = unavailable (could not be judged; not written to M_E)."""
    tail = f"; M_E #{entry['id']} s/n {entry['s']}/{entry['n']}" if entry else ""
    word = "unavailable" if success is None else ("success" if success else "failed")
    return f"[HyLR][RECTIFY] {event.label} {action}: {word} ({why}){tail}"


def log_hold(event, tried):
    """2026-12-14 WangZX: the ladder is exhausted but nothing failed (every action unavailable): no escalation."""
    return (f"[HyLR][RECTIFY] {event.level} exhausted, no action ran and failed "
            f"({', '.join(tried) or 'none available'}) -> hold, no escalation")


def log_escalate(event, nxt):
    if nxt is None:
        return f"[HyLR][RECTIFY] {event.level} exhausted -> no level left (give-up rule decides)"
    return f"[HyLR][RECTIFY] {event.level} exhausted -> escalate to {nxt.level}"


class Attempt:
    """One action in flight, judged later by the owning node."""

    def __init__(self, event, choice, key, t=None, start_xy=None, baseline=None):
        self.event, self.choice, self.key = event, choice, key
        self.action = choice["action"]
        self.t0 = time.time() if t is None else float(t)
        self.start_xy = start_xy
        self.baseline = baseline

    def status(self):
        return {"active": True, "level": self.event.level, "type": self.event.type, "action": self.action,
                "how": self.choice["how"], "cause": self.event.cause, "since": round(self.t0, 2)}


def judge_l1(attempt, robot_xy, now, reached, params):
    """(done, success, why): moved l1_success_move_m or reached a goto within l1_success_s."""
    if reached:
        return True, True, "goto reached"
    if robot_xy is not None and attempt.start_xy is not None:
        moved = math.dist(robot_xy[:2], attempt.start_xy[:2])
        if moved >= float(params["l1_success_move_m"]):
            return True, True, f"{moved:.1f} m in {now - attempt.t0:.0f} s"
    if now - attempt.t0 >= float(params["l1_success_s"]):
        return True, False, f"no progress in {params['l1_success_s']:.0f} s"
    return False, False, ""


def episode_summary(events):
    """Compact anomaly list for the episode record."""
    return [dict(e) for e in events[-50:]]


# ------------------------------------------------------------------------------------------------
# L3 / L4 LLM re-grounding (Prompt B with the recovery context; nothing is written to the template cache)
# ------------------------------------------------------------------------------------------------
def llm_hypotheses(label, template, snapshot, llm_fn, note, vocab=None):
    """Prompt B over the current scene snapshot plus the recovery note (anomaly, R+ / R-, H^R).

    Returns (hypotheses, notes, meta). The template is only the clip reference of process_hypotheses_b.
    """
    import anchor_cache as ac
    import anchor_template as at
    v = vocab or at.load_vocab()
    seeds = ac._seed_aliases(label, v)
    found = at.found_priors(label, seeds, v)
    found["confusable_candidates"] = list(((template or {}).get("confirmation") or {}).get("confusables") or [])
    system, user = ac.prompt_b(label, found, seeds, found["confusable_candidates"], snapshot or {}, v)
    user += ("\n\nRECOVERY CONTEXT (closed-loop rectification). The search so far contradicts the current "
             "hypotheses as described below. Revise the hypotheses so that they explain it; prefer what worked "
             "before (R+), avoid what failed (R-) and what was already tried in this episode (H^R):\n" + note)
    text, meta = llm_fn(system, user, 0.2)
    reply = at.parse_json_reply(text)
    rooms = [r.get("id") for r in (snapshot or {}).get("rooms") or [] if isinstance(r, dict)]
    hyps, notes = at.process_hypotheses_b(reply.get("hypotheses") or [], template, found, rooms, v)
    return hyps, notes, meta


def feasible_carriers(label, vocab=None):
    """Carrier types the target can stand on / in (FOUND priors), for the unexpected-carrier check."""
    import anchor_cache as ac
    import anchor_template as at
    v = vocab or at.load_vocab()
    aliases = ac._seed_aliases(label, v)
    found = at.found_priors(label, aliases, v)
    # 2026-12-14 WangZX: the target (and its aliases) is never its own carrier
    own = {str(label).strip().lower().replace(" ", "_")} | {str(a).strip().lower().replace(" ", "_")
                                                             for a in (aliases or [])}
    return sorted({c for cs in (found.get("feasible") or {}).values() for c in cs} - own)
