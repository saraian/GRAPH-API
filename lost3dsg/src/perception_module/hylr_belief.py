# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: HyLR hypothesis lifecycle, P1 -- in-episode posterior (design doc 2026-12-10, sections 2-3).
#         Pure Python, no ROS, so it is unit-tested directly (lost3dsg/test/test_hylr_belief.py).
#         WhereBelief  "where is the target": detection coverage c of every carrier instance (by position, not
#                      object_id) and of every visited room; room-type posterior b_t(h), anchor posterior P_t(a)
#                      and the evidence Z_t (single-target mixture, exact Bayes for "not seen yet").
#                      Replaces the hard zeroing of AnchorGain.checked (task.objectnav.lifecycle.belief: bayes).
#         WhatBelief   "is this detection the target": log-odds per candidate from the label prior, re-detections
#                      and VLM verdicts; accept at p_accept, reject at p_reject (lifecycle.confirm: evidence).
#         RejectSet    rejected / given-up objects by 3D position, so a rejected object stops attracting
#                      viewpoints (it used to keep S = 1) and a scene-graph merge that renames it does not undo it.
# *****
import math

# ------------------------------------------------------------------------------------------------
# Defaults of task.objectnav.lifecycle (config.py / graphapi.yaml carry the same values)
# ------------------------------------------------------------------------------------------------
LIFECYCLE_DEFAULTS = {
    # switches
    "belief": "bayes",                 # bayes | hard
    "confirm": "evidence",             # evidence | oneshot
    "reject_memory": True,
    "memory_write": True,
    "episode_record": True,
    # 2026-12-10 WangZX: semantic gain S. decoupled = w_target*T + w_room*R, no geometry inside S
    #   (T: target semantics of the visible objects -- LOST similarity / What belief / carrier posterior;
    #    R: room semantics -- room-type posterior of the room the viewpoint stands in or looks into)
    #   | anchor = the pre-decoupling anchor score (unexplored + room residual + anchors, saturates at 1)
    "s_score": "decoupled",
    "s_w_target": 0.6,
    "s_w_room": 0.4,
    # *****
    # Date: 2026-12-15
    # Editor: WangZX
    # Remark: T for a visible object that is not a target match was the gated LOST similarity (0 below the label
    #         threshold), so related objects (armchair, sofa for a chair) gave nothing. Now a ramp of the ungated
    #         label similarity: 0 at s_related_lo, s_related_max at s_related_hi. R: a viewpoint outside every
    #         room polygon takes the classified room within s_room_adjacent_m of it.
    # *****
    "s_related_lo": 0.4,
    "s_related_hi": 0.75,
    "s_related_max": 0.5,
    "s_room_adjacent_m": 1.0,
    # Where belief
    "alpha_detect": 0.85,              # P(detect | target on a carrier in full view)
    "detect_full_m": 1.8,              # detection probability 1 up to here ...
    "detect_zero_m": 3.5,              # ... falling linearly to 0 here
    "view_cell_m": 0.5,                # one independent look per (pose cell, heading bin)
    "view_heading_deg": 30.0,
    "carrier_match_m": 0.6,            # same carrier instance when the centres are this close
    "room_coverage_region": 0.9,       # region target (large): having been inside a room covers it
    "room_coverage_residual": 0.5,     # surface target: the room's non-carrier residual
    "undiscovered_floor": 0.1,         # min share of a room type left for a not-yet-discovered room
    "expected_rooms": {"kitchen": 1.0, "living_room": 1.0, "dining_room": 1.0, "bathroom": 1.5,
                       "bedroom": 2.0, "office": 1.0, "hallway": 1.0, "entryway": 1.0,
                       "laundry_room": 1.0, "closet": 1.0, "garage": 1.0, "balcony": 1.0, "default": 1.0},
    "z_alarm": 0.05,                   # Z_t below this: the prior is contradicted (logged; P3 acts on it)
    # What belief
    "p_accept": 0.9,
    "p_reject": 0.1,
    "exact_label": 0.9,                # label similarity counted as an exact label match
    "prior_exact": 0.85,               # exact label, the target class has confusable classes
    "prior_exact_clear": 0.92,         # exact label, no confusable class (accepted at once)
    "prior_pass": 0.6,                 # passes the found thresholds, not exact
    "prior_group": 0.3,                # FOUND same-group candidate
    "lr_redetect": [0.8, 0.3],         # P(re-detected | target), P(re-detected | not target)
    "max_redetections": 2,             # re-detections are correlated: at most this many count
    "lr_vlm_yes": [0.9, 0.2],
    "lr_vlm_no": [0.1, 0.8],
    "reject_radius_m": 0.5,
    "learn_min_belief": 0.95,          # write-back only for a target believed at least this much
}


def lifecycle_params(cfg=None):
    """task.objectnav.lifecycle merged over the defaults (nested expected_rooms merged too)."""
    out = dict(LIFECYCLE_DEFAULTS)
    out["expected_rooms"] = dict(LIFECYCLE_DEFAULTS["expected_rooms"])
    for k, v in (cfg or {}).items():
        if k == "expected_rooms" and isinstance(v, dict):
            out["expected_rooms"].update({str(a): float(b) for a, b in v.items()})
        else:
            out[k] = v
    return out


def _center(obj):
    b = (obj or {}).get("bbox") or {}
    try:
        return tuple((float(b[f"{a}_min"]) + float(b[f"{a}_max"])) / 2.0 for a in "xyz")
    except (KeyError, TypeError, ValueError):
        return None


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Target-confirmation size check (task.objectnav.anchor.size_gate). The object's extents against the
#         target class's measured size envelopes (FOUND DimensionDB, every same-concept key: FITS-ANY), sorted
#         axes, OVERSIZE only (an undersize check is not done: a partly seen object is small). Per envelope:
#           "severe": the LONGEST axis > severe_factor x its 99th-percentile bound (the 10.5 m "picture" box);
#           "mild":   any axis above its bound (VLM check required);
#           "ok":     every axis within its bound.
#         Only the longest axis can make a box severe: the thin axis of a wall picture is smeared by depth noise
#         (a 0.15 m thick box is 3x a picture's 0.05 m bound) and must not reject a real object. The best grade
#         over the envelopes wins (FITS-ANY). ratio = the deciding quantity (longest-axis ratio when severe, the
#         largest axis ratio otherwise). None when there are no extents or no envelope (abstain).
# *****
def vlm_confirm_mode(value):
    """anchor.vlm_confirm -> "all" | "confusable" | "off" (true = confusable, false = off, as before)."""
    if value is None or value is True:
        return "confusable"
    if value is False:
        return "off"
    v = str(value).strip().lower()
    if v in ("all", "confusable", "off"):
        return v
    return "off" if v in ("false", "no", "0", "none") else "confusable"


def object_extents(obj):
    """(dx, dy, dz) in metres from the object's bbox (PCA-oriented extents first), or None."""
    b = (obj or {}).get("bbox") or {}
    ext = b.get("oriented_extents")
    try:
        if ext:
            return tuple(abs(float(v)) for v in ext)
        return tuple(abs(float(b[f"{a}_max"]) - float(b[f"{a}_min"])) for a in "xyz")
    except (KeyError, TypeError, ValueError):
        return None


def size_check(extents, envelopes, severe_factor=2.0):
    """-> (grade, ratio, envelope): grade ok | mild | severe, or (None, None, None) to abstain."""
    if not extents or not envelopes:
        return None, None, None
    dims = sorted(float(v) for v in extents)
    best = None
    for env in envelopes:
        try:
            highs = [float(env[axis][1]) for axis in ("small", "mid", "large")]
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if highs[2] <= 0:
            continue
        r_any = max(v / hi for v, hi in zip(dims, highs) if hi > 0)
        r_long = dims[2] / highs[2]
        if r_long > float(severe_factor):
            cand = (2, r_long, env)
        else:
            cand = (1 if r_any > 1.0 else 0, r_any, env)
        if best is None or cand[:2] < best[:2]:
            best = cand
    if best is None:
        return None, None, None
    rank, r, env = best
    return ("ok", "mild", "severe")[rank], round(r, 3), env


def _logit(p):
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x)) if x > -60 else 0.0


def detection_probability(distance_m, params):
    """pd(d): 1 within detect_full_m, linear to 0 at detect_zero_m."""
    full, zero = float(params["detect_full_m"]), float(params["detect_zero_m"])
    d = float(distance_m or 0.0)
    if d <= full:
        return 1.0
    if d >= zero or zero <= full:
        return 0.0
    return (zero - d) / (zero - full)


# ------------------------------------------------------------------------------------------------
# Where belief
# ------------------------------------------------------------------------------------------------
class WhereBelief:
    """Room-type posterior and carrier coverage for one episode.

    Model (single target): P(h) = b0(h); within h a share u_h of the mass lies in rooms of type h not
    discovered yet, the rest is split evenly over the n_h discovered rooms of that type; inside a room, a
    carrier type k takes p(k|h), split evenly over its instances in that room (no instance: it falls to the
    room residual), and the residual `other` covers everything else in the room. A look that would have
    detected the target with probability q raises the coverage c <- 1 - (1-c)(1-q). Then
        b_t(h) ~ b0(h) * S_h,   S_h = P(not detected so far | h),   Z_t = sum_h b0(h) S_h.
    """

    def __init__(self, hypotheses, params=None, region_mode=False):
        self.p = lifecycle_params(params)
        self.region_mode = bool(region_mode)
        self.hyps = []
        # 2026-12-10 WangZX: b0 is rounded to 4 decimals upstream and can sum to 1.0001; normalise it so that
        # Z_t never exceeds 1 (run 20261210_112849 logged z = 1.0001)
        b0_total = sum(float(h.get("b0", 0.0)) for h in hypotheses or [])
        for h in hypotheses or []:
            items = [dict(a) for a in h.get("anchors") or []]
            other = float(h.get("other", 1.0 if not items else 0.0))
            tot = sum(float(a["p"]) for a in items) + other
            if tot > 0:
                for a in items:
                    a["p"] = float(a["p"]) / tot
                other /= tot
            self.hyps.append({"region_type": h["region_type"],
                              "b0": (float(h["b0"]) / b0_total if b0_total > 0 else 0.0),
                              "anchors": items, "other": other})
        self.instances = []               # {"key", "carrier", "xyz", "room", "oid", "label", "c", "views"}
        self.room_cov = {}                # room_id -> residual coverage
        self.visited_rooms = set()
        self.rooms = {}                   # room_id -> room type (None = unclassified)
        self.exhausted = False
        self.z = 1.0
        self.post_h = {h["region_type"]: h["b0"] for h in self.hyps}
        self.post_instance = {}           # instance key -> P_t
        self.post_room = {}               # room_id -> P_t of the room residual
        self.unexplored = 0.0
        self._next_key = 0

    # -------------------------------------------------------------------- bookkeeping
    def _find(self, carrier, xyz):
        best, best_d = None, float(self.p["carrier_match_m"])
        for inst in self.instances:
            if inst["carrier"] != carrier:
                continue
            d = math.dist(inst["xyz"][:2], xyz[:2])
            if d <= best_d:
                best, best_d = inst, d
        return best

    def sync_objects(self, objects, carrier_of, room_of):
        """Register every carrier instance of the scene graph (position-matched, so a merge that changes
        the object_id keeps the coverage). carrier_of(label) -> carrier type or None; room_of(obj) -> id."""
        seen = set()
        for obj in objects or []:
            if not isinstance(obj, dict):
                continue
            label = str(obj.get("label") or "").split("#", 1)[0].strip()
            carrier = carrier_of(label)
            xyz = _center(obj)
            if not carrier or xyz is None:
                continue
            inst = self._find(carrier, xyz)
            if inst is None:
                inst = {"key": self._next_key, "carrier": carrier, "c": 0.0, "views": set()}
                self._next_key += 1
                self.instances.append(inst)
            inst.update(xyz=xyz, room=room_of(obj), oid=obj.get("object_id"), label=label)
            seen.add(inst["key"])
        # an instance the graph no longer has (merged away) is dropped; its views live on in the survivor
        self.instances = [i for i in self.instances if i["key"] in seen]

    def instance_of(self, obj, carrier):
        xyz = _center(obj)
        return self._find(carrier, xyz) if (carrier and xyz is not None) else None

    def observe(self, rows, carrier_of, robot_xy, yaw=None):
        """One look from robot_xy (heading yaw or None for a 360 deg scan): rows are the visible objects
        (objects_in_camera_view with include_nodes) with distance_m. Returns the number of updated carriers."""
        if robot_xy is None:
            return 0
        cell = float(self.p["view_cell_m"])
        hb = (round(math.degrees(yaw) / float(self.p["view_heading_deg"])) if yaw is not None else "scan")
        view = (round(float(robot_xy[0]) / cell), round(float(robot_xy[1]) / cell), hb)
        alpha = float(self.p["alpha_detect"])
        n = 0
        for row in rows or []:
            obj = row.get("_node") if isinstance(row, dict) else None
            label = str((obj or row).get("label") or "").split("#", 1)[0].strip()
            carrier = carrier_of(label)
            if not carrier:
                continue
            inst = self.instance_of(obj or {}, carrier)
            if inst is None or view in inst["views"]:
                continue
            q = alpha * detection_probability(row.get("distance_m"), self.p)
            if q <= 0.0:
                continue
            inst["views"].add(view)
            inst["c"] = 1.0 - (1.0 - inst["c"]) * (1.0 - q)
            n += 1
        return n

    def visit_room(self, room_id):
        """The robot stood in this room: its residual counts as covered (region / residual coverage)."""
        if room_id is None:
            return False
        new = room_id not in self.visited_rooms
        self.visited_rooms.add(room_id)
        key = "room_coverage_region" if self.region_mode else "room_coverage_residual"
        self.room_cov[room_id] = max(self.room_cov.get(room_id, 0.0), float(self.p[key]))
        return new

    def set_rooms(self, rooms):
        self.rooms = dict(rooms or {})
        self.rooms_raw = dict(self.rooms)        # 2026-12-14 WangZX: the classifier's own labels (P3 confirm)
        # 2026-12-14 WangZX: P3 split_room_type -- an unclassified room keeps the type a rectify gave it
        for rid, rtype in getattr(self, "room_override", {}).items():
            if rid in self.rooms and not self.rooms[rid]:
                self.rooms[rid] = rtype

    # -------------------------------------------------------------------- room semantics (decoupled S)
    def room_relevance(self, room_id):
        """R in [0, 1]: how strongly the room-type posterior points at this room, relative to the best type.

        A classified room of type h: b_t(h) * (1 - residual coverage of the room) / max_h b_t(h).
        No room (outside every polygon) or an unclassified one: the EXPECTED relevance of a room whose type is
        one that can still be undiscovered, sum_h u_h b_t(h) / sum_h u_h / max_h b_t(h) (other_region counts
        with u = 1). Pure semantics: nothing here depends on map geometry or on how much unknown space a
        viewpoint reveals.
        2026-12-15 WangZX: was the best such type (max_h b_t(h) u_h / max_h b_t(h)), which is 1 whenever the
        top room type has not been found yet -- every frontier then had R = 1 and S did not tell them apart.
        """
        top = max(self.post_h.values()) if self.post_h else 0.0
        if top <= 0.0:
            return 0.0
        rtype = self.rooms.get(room_id) if room_id is not None else None
        if rtype and rtype in self.post_h:
            cov = float(self.room_cov.get(room_id, 0.0))
            return max(0.0, min(1.0, self.post_h[rtype] * (1.0 - cov) / top))
        counts = {}
        for rt in self.rooms.values():
            if rt:
                counts[rt] = counts.get(rt, 0) + 1
        num = den = 0.0
        for rt, b in self.post_h.items():
            u = 1.0 if rt == "other_region" else self._undiscovered_share(rt, counts.get(rt, 0))
            num += u * b
            den += u
        return max(0.0, min(1.0, num / den / top)) if den > 0.0 else 0.0

    # -------------------------------------------------------------------- posterior
    def _undiscovered_share(self, rtype, n_found):
        if self.exhausted:
            return 0.0 if n_found > 0 else 1.0
        if n_found <= 0:
            return 1.0
        exp_n = float(self.p["expected_rooms"].get(rtype, self.p["expected_rooms"].get("default", 1.0)))
        floor = float(self.p["undiscovered_floor"])
        return max(floor, (exp_n - n_found) / exp_n) if exp_n > 0 else floor

    def compute(self):
        """Recompute b_t(h), the instance / room posteriors, the unexplored mass and Z_t."""
        rooms_by_type = {}
        for rid, rtype in self.rooms.items():
            if rtype:
                rooms_by_type.setdefault(rtype, []).append(rid)
        by_room_carrier = {}
        for inst in self.instances:
            by_room_carrier.setdefault((inst["room"], inst["carrier"]), []).append(inst)
        unnorm, inst_mass, room_mass, unexplored = {}, {}, {}, 0.0
        for h in self.hyps:
            rtype, b0 = h["region_type"], h["b0"]
            if rtype == "other_region":
                unnorm[rtype] = b0                       # anywhere the model does not describe: never covered
                unexplored += b0
                continue
            rids = rooms_by_type.get(rtype, [])
            u = self._undiscovered_share(rtype, len(rids))
            survive = u * (0.0 if self.exhausted else 1.0)
            unexplored += b0 * survive
            share = (1.0 - u) / len(rids) if rids else 0.0
            for rid in rids:
                res_c = self.room_cov.get(rid, 0.0)
                residual = h["other"]
                for a in h["anchors"]:
                    insts = by_room_carrier.get((rid, a["carrier"]), [])
                    if not insts:
                        residual += a["p"]                # no such carrier here: part of the room residual
                        continue
                    for inst in insts:
                        m = share * a["p"] / len(insts)
                        survive += m * (1.0 - inst["c"])
                        inst_mass[inst["key"]] = inst_mass.get(inst["key"], 0.0) + b0 * m * (1.0 - inst["c"])
                survive += share * residual * (1.0 - res_c)
                room_mass[rid] = room_mass.get(rid, 0.0) + b0 * share * residual * (1.0 - res_c)
            unnorm[rtype] = b0 * survive
        z = sum(unnorm.values())
        self.z = z
        if z <= 0:
            return
        self.post_h = {k: v / z for k, v in unnorm.items()}
        self.post_instance = {k: v / z for k, v in inst_mass.items()}
        self.post_room = {k: v / z for k, v in room_mass.items()}
        self.unexplored = unexplored / z
        # a carrier in an unclassified room: marginal over the room types that list it, not covered by rooms
        for inst in self.instances:
            if inst["key"] in self.post_instance or self.rooms.get(inst["room"]):
                continue
            m = sum(self.post_h.get(h["region_type"], 0.0) * a["p"]
                    for h in self.hyps for a in h["anchors"] if a["carrier"] == inst["carrier"])
            self.post_instance[inst["key"]] = m * (1.0 - inst["c"]) * 0.5   # half: it may not be in this room

    def anchor_score(self, obj, carrier):
        inst = self.instance_of(obj, carrier)
        return self.post_instance.get(inst["key"], 0.0) if inst is not None else 0.0

    def top_targets(self, limit=3, cover_max=0.8, min_p=0.02):
        """Uncovered carriers with the highest posterior (lifecycle P2: anchor viewpoints while frontiers remain)."""
        out, seen = [], set()
        for inst in self.instances:
            p = float(self.post_instance.get(inst["key"], 0.0))
            if p < float(min_p) or float(inst.get("c", 0.0)) >= float(cover_max):
                continue
            xyz = inst.get("xyz") or ()
            key = (inst.get("carrier"), round(float(xyz[0]), 1) if len(xyz) > 0 else 0.0,
                   round(float(xyz[1]), 1) if len(xyz) > 1 else 0.0)
            if key in seen:
                continue
            seen.add(key)
            out.append({"key": inst["key"], "carrier": inst.get("carrier"), "xyz": list(xyz),
                        "p": p, "c": float(inst.get("c", 0.0)), "room": inst.get("room")})
        out.sort(key=lambda target: target["p"], reverse=True)
        return out[:max(0, int(limit))]

    def room_score(self, room_id):
        return self.post_room.get(room_id, 0.0) if room_id is not None else 0.0

    def coverage(self, obj, carrier):
        inst = self.instance_of(obj, carrier)
        return inst["c"] if inst is not None else 0.0

    # *****
    # Date: 2026-12-14
    # Editor: WangZX
    # Remark: Lifecycle P3 rectify actions on the hypothesis structure. Every edit keeps the masses consistent:
    #         per room type sum_k p(k|h) + other = 1, and sum_h b0(h) = 1. compute() is left to the caller.
    # *****
    def _types(self, room_type):
        return [h for h in self.hyps if room_type is None or h["region_type"] == room_type]

    def drop_carrier(self, carrier, room_type=None, keep=0.0):
        """L3: carrier k is not where the template put it; p(k|h) * (1 - keep) moves to the room residual."""
        moved = 0.0
        for h in self._types(room_type):
            for a in h["anchors"]:
                if a["carrier"] == carrier:
                    dp = float(a["p"]) * (1.0 - float(keep))
                    a["p"] = float(a["p"]) - dp
                    h["other"] += dp
                    moved += dp
            h["anchors"] = [a for a in h["anchors"] if a["p"] > 1e-9]
        return moved

    def add_carrier(self, carrier, room_type, p=0.15, rel="on"):
        """L3: a feasible carrier the template lacks takes up to p(k|h) = p out of the room residual."""
        added = 0.0
        for h in self._types(room_type):
            if any(a["carrier"] == carrier for a in h["anchors"]):
                continue
            take = min(float(p), 0.5 * float(h["other"]))
            if take <= 1e-9:
                continue
            h["other"] -= take
            h["anchors"].append({"carrier": carrier, "rel": rel, "p": take})
            added += take
        return added

    def set_room_type(self, room_id, room_type):
        """L3: an unclassified room is given the type the posterior points at (kept across set_rooms)."""
        if not hasattr(self, "room_override"):
            self.room_override = {}
        self.room_override[room_id] = room_type
        self.rooms[room_id] = room_type

    def best_unclassified_type(self):
        """The room type an unclassified room most likely is: max_h b_t(h) * u_h (other_region excluded)."""
        counts = {}
        for rt in self.rooms.values():
            if rt:
                counts[rt] = counts.get(rt, 0) + 1
        best = max(((b * self._undiscovered_share(rt, counts.get(rt, 0)), rt) for rt, b in self.post_h.items()
                    if rt != "other_region"), default=(0.0, None))
        return best[1]

    # *****
    # Date: 2026-12-14
    # Editor: WangZX
    # Remark: P3 split_room_type by content -- the room type whose template carriers best explain the carriers
    #         found in the room: argmax_h b_t(h) * prod_k (p_k if k present else 1 - p_k), over the types with
    #         at least one of their carriers present. None without such evidence (region-only template, no
    #         template carrier in the room): the action is then unavailable instead of guessing the target type.
    # *****
    def type_from_carriers(self, present):
        present = set(present or ())
        best = (0.0, None)
        for h in self.hyps:
            rt = h["region_type"]
            anchors = h.get("anchors") or []
            if rt == "other_region" or not any(a["carrier"] in present for a in anchors):
                continue
            like = 1.0
            for a in anchors:
                pk = min(max(float(a["p"]), 1e-3), 1.0 - 1e-3)
                like *= pk if a["carrier"] in present else (1.0 - pk)
            score = float(self.post_h.get(rt, h.get("b0", 0.0))) * like
            if score > best[0]:
                best = (score, rt)
        return best[1]

    def discount_coverage(self, factor=0.5):
        """L4: soft coverage c <- factor * c (and the views forgotten), so places may be looked at again."""
        f = max(0.0, min(1.0, float(factor)))
        for inst in self.instances:
            inst["c"] *= f
            inst["views"] = set()
        self.room_cov = {k: v * f for k, v in self.room_cov.items()}
        return len(self.instances)

    def boost_other(self, min_b0=0.3):
        """L4: b0(other_region) raised to at least min_b0, the other types rescaled (sum stays 1)."""
        other = next((h for h in self.hyps if h["region_type"] == "other_region"), None)
        if other is None:
            other = {"region_type": "other_region", "b0": 0.0, "anchors": [], "other": 1.0}
            self.hyps.append(other)
        target = max(float(other["b0"]), float(min_b0))
        rest = sum(h["b0"] for h in self.hyps if h is not other)
        if rest > 0:
            for h in self.hyps:
                if h is not other:
                    h["b0"] = h["b0"] * (1.0 - target) / rest
        other["b0"] = target if rest > 0 else 1.0
        self.post_h.setdefault("other_region", 0.0)
        return other["b0"]

    def reset_hypotheses(self, hypotheses, keep_b0=False):
        """L3 / L4 LLM: new anchors (keep_b0: room-type prior kept) with the coverage evidence kept."""
        old_b0 = {h["region_type"]: h["b0"] for h in self.hyps}
        fresh = WhereBelief(hypotheses, self.p, self.region_mode).hyps
        if keep_b0:
            for h in fresh:
                h["b0"] = old_b0.get(h["region_type"], 0.0)
            missing = [h for t, b in old_b0.items() if t not in {x["region_type"] for x in fresh}
                       for h in [{"region_type": t, "b0": b, "anchors": [], "other": 1.0}]]
            fresh.extend(missing)
            total = sum(h["b0"] for h in fresh)
            for h in fresh:
                h["b0"] = h["b0"] / total if total > 0 else 0.0
        self.hyps = fresh
        for h in self.hyps:
            self.post_h.setdefault(h["region_type"], h["b0"])
        return len(self.hyps)

    def expected_carriers(self, room_type):
        h = next((x for x in self.hyps if x["region_type"] == room_type), None)
        return {a["carrier"]: float(a["p"]) for a in (h or {}).get("anchors", [])}

    def hypotheses(self):
        return [{"region_type": h["region_type"], "b0": round(h["b0"], 4),
                 "anchors": [{"carrier": a["carrier"], "rel": a.get("rel", "on"), "p": round(a["p"], 4)}
                             for a in h["anchors"]], "other": round(h["other"], 4)} for h in self.hyps]

    def summary(self, top=8):
        tops = sorted(((self.post_instance.get(i["key"], 0.0), i) for i in self.instances),
                      key=lambda t: -t[0])[:top]
        return {"z": round(self.z, 4), "z_alarm": self.z < float(self.p["z_alarm"]),
                "exhausted": self.exhausted, "unexplored": round(self.unexplored, 4),
                "rooms": {k: round(v, 4) for k, v in sorted(self.post_h.items(), key=lambda kv: -kv[1])},
                "top_anchors": [{"carrier": i["carrier"], "label": i["label"], "object_id": i["oid"],
                                 "room": i["room"], "p": round(p, 4), "c": round(i["c"], 3)} for p, i in tops],
                "carriers": len(self.instances),
                "covered": sum(1 for i in self.instances if i["c"] >= 0.8),
                "visited_rooms": sorted(str(r) for r in self.visited_rooms)}


# ------------------------------------------------------------------------------------------------
# What belief
# ------------------------------------------------------------------------------------------------
class WhatBelief:
    """Log-odds that a detected object is the target, per candidate (matched by position and label)."""

    def __init__(self, params=None):
        self.p = lifecycle_params(params)
        self.items = []                   # {"xyz", "label", "l0", "l", "redetect", "stamp", "vlm", "oid", "state"}
        # 2026-12-14 WangZX: anchor.vlm_confirm "all" -- no candidate is accepted without a VLM yes (an
        # item's "need_vlm" asks the same for one candidate, e.g. a mildly oversized one)
        self.require_vlm = False

    def _find(self, xyz, label):
        r = float(self.p["reject_radius_m"])
        for it in self.items:
            if it["label"] == label and math.dist(it["xyz"][:2], xyz[:2]) <= r:
                return it
        return None

    def prior(self, kind, confusable=False):
        if kind == "exact":
            return float(self.p["prior_exact"] if confusable else self.p["prior_exact_clear"])
        return float(self.p["prior_pass" if kind == "pass" else "prior_group"])

    def update(self, obj, kind, confusable=False, stamp=None):
        """Register / refresh a candidate seen this round. kind: exact | pass | group. A newer observation
        stamp than the last one counted is a re-detection (at most max_redetections count)."""
        xyz = _center(obj)
        if xyz is None:
            return None
        label = str(obj.get("label") or "").split("#", 1)[0].strip().casefold()
        it = self._find(xyz, label)
        l0 = _logit(self.prior(kind, confusable))
        if it is None:
            it = {"xyz": xyz, "label": label, "l0": l0, "l": l0, "redetect": 0, "stamp": stamp,
                  "vlm": None, "state": "candidate", "kind": kind}
            self.items.append(it)
        else:
            if l0 > it["l0"]:                       # a better match class (group -> pass -> exact) lifts the prior
                it["l"] += l0 - it["l0"]
                it["l0"], it["kind"] = l0, kind
            if (stamp is not None and (it["stamp"] is None or float(stamp) > float(it["stamp"]))
                    and it["redetect"] < int(self.p["max_redetections"]) and it["state"] == "candidate"):
                yes, no = self.p["lr_redetect"]
                it["l"] += math.log(float(yes) / float(no))
                it["redetect"] += 1
            if stamp is not None:
                it["stamp"] = stamp if it["stamp"] is None else max(float(it["stamp"]), float(stamp))
            it["xyz"] = xyz
        it["oid"] = obj.get("object_id")
        self._settle(it)
        return it

    def vlm(self, it, answer):
        """Apply one VLM verdict (True = yes / accepted, False = no / rejected) once per candidate. Decisive, as
        in the rules it replaces (a yes accepts, a no rejects and the next match takes over): the verdict is on
        the object's crop, the labels cannot outvote it. The log-odds are moved to the matching extreme so the
        probability stays consistent with the state."""
        if it is None or it["vlm"] is not None or answer is None:
            return
        yes, no = self.p["lr_vlm_yes"] if answer else self.p["lr_vlm_no"]
        it["l"] += math.log(float(yes) / float(no))
        it["vlm"] = bool(answer)
        self._settle(it)
        if answer and it["state"] != "accepted":
            it["l"], it["state"] = max(it["l"], _logit(0.95)), "accepted"
        elif not answer:
            it["l"], it["state"] = min(it["l"], _logit(0.05)), "rejected"

    def veto(self, it):
        if it is not None:
            it["l"], it["state"] = -60.0, "rejected"

    def probability(self, it):
        return _sigmoid(it["l"]) if it is not None else 0.0

    def needs_vlm(self, it):
        """True while this candidate may not be accepted without a VLM yes (2026-12-14 WangZX)."""
        return bool(it is not None and (self.require_vlm or it.get("need_vlm")) and it.get("vlm") is not True)

    def _settle(self, it):
        p = self.probability(it)
        if it["state"] != "rejected":
            it["state"] = ("accepted" if p >= float(self.p["p_accept"])
                           else "rejected" if p <= float(self.p["p_reject"]) else "candidate")
            if it["state"] == "accepted" and self.needs_vlm(it):   # 2026-12-14 WangZX: wait for the VLM
                it["state"] = "candidate"

    def require_check(self, it):
        """Mark one candidate as needing a VLM yes (a mildly oversized box): an acceptance without one is
        taken back to candidate (2026-12-14 WangZX)."""
        if it is not None and not it.get("need_vlm"):
            it["need_vlm"] = True
            self._settle(it)

    def lookup(self, obj):
        xyz = _center(obj)
        if xyz is None:
            return None
        label = str(obj.get("label") or "").split("#", 1)[0].strip().casefold()
        return self._find(xyz, label)

    def summary(self, top=8):
        rows = sorted(self.items, key=lambda it: -it["l"])[:top]
        return [{"object_id": it["oid"], "label": it["label"], "p": round(self.probability(it), 3),
                 "state": it["state"], "kind": it["kind"], "redetect": it["redetect"], "vlm": it["vlm"],
                 "size": it.get("size")}
                for it in rows]


# ------------------------------------------------------------------------------------------------
# Reject set
# ------------------------------------------------------------------------------------------------
class RejectSet:
    """Objects that are not (or cannot be reached as) the target, by 3D position."""

    def __init__(self, radius_m=0.5):
        self.radius = float(radius_m)
        self.items = []                   # {"xyz", "label", "reason", "oid"}

    def add(self, obj, reason, xyz=None):
        xyz = xyz or _center(obj)
        if xyz is None:
            return False
        label = str((obj or {}).get("label") or "").split("#", 1)[0].strip().casefold()
        if self.contains(obj, xyz):
            return False
        self.items.append({"xyz": tuple(xyz), "label": label, "reason": str(reason),
                           "oid": (obj or {}).get("object_id")})
        return True

    def contains(self, obj, xyz=None):
        xyz = xyz or _center(obj)
        if xyz is None:
            return any(it["oid"] is not None and it["oid"] == (obj or {}).get("object_id") for it in self.items)
        return any(math.dist(it["xyz"][:2], xyz[:2]) <= self.radius for it in self.items)

    def summary(self):
        return [{"object_id": it["oid"], "label": it["label"], "reason": it["reason"],
                 "xy": [round(it["xyz"][0], 2), round(it["xyz"][1], 2)]} for it in self.items]
