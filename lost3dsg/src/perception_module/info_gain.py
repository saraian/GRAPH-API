#!/usr/bin/env python3
# *****
# Date: 2026-11-19
# Editor: WangZX
# Remark: Interface skeleton for the information gain module (geometric ray-casting entropy reduction
# *****
# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: 360 deg virtual ray casting from each candidate viewpoint, per-cell mutual information between the
#         confidence-rich belief and the virtual measurement. The CR map is approximated from the rtabmap
#         occupancy grid (belief_from_grid, the replaceable layer). Semantic gain is enabled for
#         ObjectNav and remains off by default for other tasks. Pure numpy, no ROS import.
# *****
"""Information gain = w_geo * geometric gain + w_sem * semantic gain.

Inputs are the frontiers produced by frontier_extractor.extract_frontiers (published as JSON on
/exploration/frontiers) and the occupancy grid they were extracted from.

Geometric gain (CRMI with SCM), per candidate viewpoint:
  * the occupancy grid is pooled to `cell_m` cells and every cell gets a discrete belief over its
    occupancy level m (n_bins values); unknown cells are uniform, cells rtabmap has observed are a
    discretised Beta with mean = occupancy/100 and concentration `known_confidence`;
  * `n_beams` virtual beams over 360 deg, each up to `max_range_m`;
  * along a beam with cells 1..n, the cause of the reading is the first hit:
        F_j = prod_{l<j} (1 - m^_l) * m^_j,   F_none = prod_l (1 - m^_l)
    and the reading o (z discretised by `z_step_m`, plus a max-range outcome) has the beam mixture
    likelihood p(o | cause) (hit gaussian + short exponential + random + max);
  * the posterior of cell j after reading o is b_j(m) * L_j(m, o), with the likelihood ratio
        L_j(m, o) = C_before + c_j * m / m^_j + S_after * (1 - m) / (1 - m^_j)
    where c_l = p(o | l) F_l / p(o), C_before = sum_{l<j} c_l, S_after = sum_{l>j} c_l (+ none);
    E_b[L_j] = 1;
  * I_j = H(b_j) - sum_o p(o) H(b_j | o) in bits, and the candidate gain sums I_j over the cells the
    scan reaches, each cell counted once with its best beam (`dedup_cells`; off = the paper's Eq. 3).
"""

import math
import re
import time

import numpy as np

# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: Defaults of the CRMI geometric gain and of the utility; the node merges exploration.info_gain
#         (sensor / belief sub-sections flattened) over these.
# *****
DEFAULT_GAIN_PARAMS = {
    # utility
    "w_geo": 1.0,
    "w_sem": 0.0,                  # off by default; ObjectNav supplies task.objectnav.semantic_weight
    "room_min_target_samples": 30, # match FOUND's evidence floor; rare classes provide no room bonus
    "distance_decay_per_m": 0.2,  # utility *= exp(-decay * distance)
    "unreachable_factor": 0.5,     # utility *= factor for a frontier not yet reachable
    # sensor (virtual 360 deg scan, beam mixture model)
    "max_range_m": 4.0,
    "n_beams": 180,
    "z_step_m": 0.1,
    "sigma_hit_m": 0.1,
    "z_hit": 0.7,
    "z_short": 0.1,
    "z_max": 0.1,
    "z_rand": 0.1,
    "lambda_short": 0.2,
    # belief (approximate confidence-rich map)
    "cell_m": 0.2,                 # gain grid resolution; rtabmap cells are pooled to this size
    "n_bins": 10,
    "known_confidence": 20.0,      # Beta concentration for cells rtabmap has observed
    "free_thresh": 25,             # same thresholds as frontier_extractor
    "occ_thresh": 65,
    "stop_prob": 1e-3,             # cells the beam reaches with lower probability are skipped
    "dedup_cells": True,
    "beam_batch": 30,
    # *****
    # Date: 2026-12-03
    # Editor: WangZX
    # Remark: Heading mode (ObjectNav, task.objectnav.heading_mode). "scan360" scores the 360 deg scan the
    #         robot makes at every stop (unchanged). "fov" also scores heading_yaws headings per candidate:
    #         the geometric gain of the beams inside the camera's horizontal FOV around each heading and the
    #         semantic score of the objects visible from it; the candidate keeps its best heading (best_yaw)
    #         and that heading's utility, and the robot turns to it instead of scanning.
    # *****
    "heading_mode": "scan360",
    "heading_yaws": 12,
    "hfov_deg": 90.0,
    # 2026-12-03 WangZX: the heading is chosen on utility * (1 - heading_turn_cost * turn / 180 deg), turn = the
    # in-place turn from the arrival direction (robot -> viewpoint); the candidate's utility stays unpenalised
    "heading_turn_cost": 0.3,
}


def heading_angles(n):
    """n headings in the map frame (radians, counter-clockwise from +x), 0 first."""
    n = max(1, int(n))
    return [2.0 * math.pi * k / n for k in range(n)]


def _angle_diff(a, b):
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)

OBJECT_NAV_OBSERVATION_MAX_AGE_S = 20.0


def recent_observation(stamp, now, max_age_s):
    """Check the capture timestamp in the ROS clock domain."""
    return (isinstance(stamp, (int, float)) and 0.0 < stamp <= now
            and now - stamp <= max_age_s)

UNKNOWN_ROW = 101                  # belief table row for unknown cells (rows 0..100 = occupancy %)


def _params(params):
    out = dict(DEFAULT_GAIN_PARAMS)
    out.update({k: v for k, v in (params or {}).items() if v is not None})
    return out


def entropy_bits(pmf, axis=-1):
    """Discrete entropy in bits along `axis`."""
    p = np.clip(pmf, 1e-12, 1.0)
    return -(p * np.log2(p)).sum(axis=axis)


# ------------------------------------------------------------------------------------------------
# Approximate confidence-rich map (the replaceable layer)
# ------------------------------------------------------------------------------------------------
def belief_table(n_bins=10, known_confidence=20.0):
    """(centers, table): table[v] is the belief for occupancy v% (0..100), table[101] for unknown."""
    centers = (np.arange(n_bins) + 0.5) / n_bins
    table = np.empty((102, n_bins))
    for v in range(101):
        mean = min(max(v / 100.0, 0.02), 0.98)
        a, b = mean * known_confidence, (1.0 - mean) * known_confidence
        logp = (a - 1.0) * np.log(centers) + (b - 1.0) * np.log(1.0 - centers)
        p = np.exp(logp - logp.max())
        table[v] = p / p.sum()
    table[UNKNOWN_ROW] = 1.0 / n_bins
    return centers, table


def pool_grid(grid, res, cell_m, free_thresh=25, occ_thresh=65):
    """Pool an occupancy grid to `cell_m` cells. Returns (pooled int16 grid, factor).

    A pooled cell is occupied (100) if any source cell is occupied, unknown (-1) if more than half of
    its source cells are unknown, otherwise free (0). Conservative: a thin wall survives pooling.
    """
    g = np.asarray(grid, dtype=np.int16)
    f = max(1, int(round(cell_m / res)))
    if f == 1:
        return g, 1
    h, w = g.shape
    H, W = -(-h // f), -(-w // f)
    pad = np.full((H * f, W * f), -1, np.int16)
    pad[:h, :w] = g
    blocks = pad.reshape(H, f, W, f).swapaxes(1, 2).reshape(H, W, f * f)
    occ = (blocks >= occ_thresh).any(axis=2)
    unk = (blocks < 0).mean(axis=2) > 0.5
    out = np.zeros((H, W), np.int16)
    out[unk] = -1
    out[occ] = 100
    return out, f


def belief_rows(grid):
    """Belief-table row for every cell of `grid`: occupancy % for known cells, UNKNOWN_ROW for -1."""
    g = np.asarray(grid, dtype=np.int16)
    return np.where(g < 0, UNKNOWN_ROW, np.clip(g, 0, 100)).astype(np.int16)


# ------------------------------------------------------------------------------------------------
# Ray casting
# ------------------------------------------------------------------------------------------------
def ray_cells(origin_rc, angle, n_steps, step_cells):
    """Ordered distinct cells (rows, cols, distance in cells) along one ray from a fractional origin.

    Cells outside the grid are kept: the caller treats them as unknown, so a candidate at the map edge
    is not penalised for looking into space rtabmap has not allocated yet.
    """
    t = np.arange(1, n_steps + 1) * step_cells
    r = np.floor(origin_rc[0] + t * math.sin(angle)).astype(np.int64)
    c = np.floor(origin_rc[1] + t * math.cos(angle)).astype(np.int64)
    keep = np.ones(len(t), bool)
    keep[1:] = (r[1:] != r[:-1]) | (c[1:] != c[:-1])
    r0, c0 = int(math.floor(origin_rc[0])), int(math.floor(origin_rc[1]))
    keep &= ~((r == r0) & (c == c0))          # the viewpoint's own cell is where the robot stands
    return r[keep], c[keep], t[keep]


# ------------------------------------------------------------------------------------------------
# SCM likelihood and per-beam CRMI
# ------------------------------------------------------------------------------------------------
def outcome_likelihood(dists_m, p):
    """p(o | cause) for causes at `dists_m` (shape (..., L)) plus the no-hit cause.

    Outcomes: n_z range bins of width z_step_m over [0, R) and one max-range outcome (index n_z).
    Returns (lik_hit (..., L, n_z + 1), lik_none (n_z + 1,)), each row normalised to 1.
    """
    R, dz = float(p["max_range_m"]), float(p["z_step_m"])
    n_z = int(math.ceil(R / dz))
    z = (np.arange(n_z) + 0.5) * dz
    sig, lam = float(p["sigma_hit_m"]), float(p["lambda_short"])
    d = np.asarray(dists_m, dtype=np.float64)[..., None]
    hit = np.exp(-0.5 * ((z - d) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))
    short = np.where(z < d, lam * np.exp(-lam * z), 0.0)
    norm_short = 1.0 - np.exp(-lam * np.clip(d, 1e-6, None))
    short = short / norm_short
    rand = 1.0 / R
    dens = p["z_hit"] * hit + p["z_short"] * short + p["z_rand"] * rand
    lik = np.concatenate([dens * dz, np.full(d.shape[:-1] + (1,), 0.0) + p["z_max"]], axis=-1)
    lik = lik / lik.sum(axis=-1, keepdims=True)
    # no hit inside the range: the true reading is max range; short and random readings still possible
    short_n = lam * np.exp(-lam * z) / (1.0 - math.exp(-lam * R))
    none = np.concatenate([(p["z_short"] * short_n + p["z_rand"] * rand) * dz, [p["z_hit"] + p["z_max"]]])
    return lik, none / none.sum()


def beam_mi(pmf, valid, dists_m, centers, p):
    """CRMI of a batch of beams.

    pmf    (B, L, K) prior beliefs of the cells along each beam (padding rows arbitrary)
    valid  (B, L)    True for real cells
    dists_m (B, L)   distance of each cell from the viewpoint
    Returns (I (B, L) per-cell mutual information in bits, p_out (B, O) outcome distribution).
    """
    B, L, K = pmf.shape
    mhat = (pmf * centers).sum(-1)
    mhat = np.where(valid, np.clip(mhat, 1e-6, 1 - 1e-6), 0.0)
    passed = np.cumprod(np.concatenate([np.ones((B, 1)), 1.0 - mhat], axis=1), axis=1)
    pass_before, pass_all = passed[:, :L], passed[:, L]
    F = pass_before * mhat                                        # first-hit probability, (B, L)
    lik, lik_none = outcome_likelihood(dists_m, p)                # (B, L, O), (O,)
    joint = lik * F[..., None]                                    # p(o, cause = j)
    joint_none = pass_all[:, None] * lik_none[None, :]            # p(o, no hit)
    p_out = joint.sum(1) + joint_none                             # (B, O)
    c = joint / np.clip(p_out[:, None, :], 1e-300, None)          # posterior cause probability
    c_none = joint_none / np.clip(p_out, 1e-300, None)
    after = np.cumsum(c[:, ::-1, :], axis=1)[:, ::-1, :] - c + c_none[:, None, :]
    before = 1.0 - c - after
    m = centers[None, None, None, :]
    mh = mhat[..., None, None]
    ratio = (before[..., None] + c[..., None] * m / np.clip(mh, 1e-6, None)
             + after[..., None] * (1.0 - m) / np.clip(1.0 - mh, 1e-6, None))   # (B, L, O, K)
    post = pmf[:, :, None, :] * np.clip(ratio, 0.0, None)
    post = post / np.clip(post.sum(-1, keepdims=True), 1e-300, None)
    h_post = (p_out[:, None, :] * entropy_bits(post)).sum(-1)    # E_o[H(b | o)]
    I = entropy_bits(pmf) - h_post
    reach = valid & (pass_before >= p["stop_prob"])
    return np.where(reach, np.clip(I, 0.0, None), 0.0), p_out


# ------------------------------------------------------------------------------------------------
# Candidate-level gains
# ------------------------------------------------------------------------------------------------
class GeometricGain:
    """CRMI geometric gain of a 360 deg virtual scan at a candidate viewpoint (see module docstring)."""

    def __init__(self, params=None):
        self.p = _params(params)
        self.centers, self.table = belief_table(int(self.p["n_bins"]), float(self.p["known_confidence"]))
        self._grid_key = None

    def set_grid(self, grid, info):
        """Pool the occupancy grid once per map; `info` has resolution, origin_x, origin_y, yaw."""
        pooled, f = pool_grid(grid, info.resolution, self.p["cell_m"],
                              self.p["free_thresh"], self.p["occ_thresh"])
        self.rows = belief_rows(pooled)
        self.cell = info.resolution * f
        self.info = info

    def _origin_rc(self, xy):
        dx, dy = xy[0] - self.info.origin_x, xy[1] - self.info.origin_y
        c, s = math.cos(self.info.yaw), math.sin(self.info.yaw)
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        return ly / self.cell, lx / self.cell

    def evaluate(self, viewpoint_xy, headings=None, hfov_deg=90.0):
        """Gain in bits at a viewpoint (map-frame metres). Requires set_grid() first.

        2026-12-03 WangZX: with `headings` (map-frame yaws, radians) returns (total, [gain per heading]):
        each cell's information is credited to the beam that reaches it with the most, and a heading sums
        the beams within +-hfov/2 of it. The 360 deg total is unchanged."""
        p = self.p
        H, W = self.rows.shape
        o_rc = self._origin_rc(viewpoint_xy)
        n_steps = int(math.ceil(p["max_range_m"] / self.cell * 2))
        angles = np.linspace(0.0, 2 * math.pi, int(p["n_beams"]), endpoint=False)
        rays = [ray_cells(o_rc, a, n_steps, 0.5) for a in angles]
        L = max(1, max(len(r[0]) for r in rays))
        keys_all, mi_all, beam_all = [], [], []
        batch = max(1, int(p["beam_batch"]))
        for s in range(0, len(rays), batch):
            chunk = rays[s:s + batch]
            B = len(chunk)
            rr = np.zeros((B, L), np.int64)
            cc = np.zeros((B, L), np.int64)
            dist = np.full((B, L), p["max_range_m"])
            valid = np.zeros((B, L), bool)
            for i, (r, c, t) in enumerate(chunk):
                n = len(r)
                rr[i, :n], cc[i, :n], dist[i, :n], valid[i, :n] = r, c, t * self.cell, True
            inside = valid & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            rows = np.full((B, L), UNKNOWN_ROW, np.int16)
            rows[inside] = self.rows[rr[inside], cc[inside]]
            I, _ = beam_mi(self.table[rows], valid, dist, self.centers, p)
            keep = I > 0
            keys_all.append((rr[keep] + 100000) * 1000003 + (cc[keep] + 100000))
            mi_all.append(I[keep])
            beam_all.append(np.broadcast_to(np.arange(s, s + B)[:, None], (B, L))[keep])
        keys = np.concatenate(keys_all) if keys_all else np.zeros(0, np.int64)
        mis = np.concatenate(mi_all) if mi_all else np.zeros(0)
        beams = np.concatenate(beam_all) if beam_all else np.zeros(0, np.int64)
        per_heading = headings is not None
        if not len(mis):
            return (0.0, [0.0] * len(headings)) if per_heading else 0.0
        if p["dedup_cells"]:
            uniq, inv = np.unique(keys, return_inverse=True)
            best = np.zeros(len(uniq))
            np.maximum.at(best, inv, mis)
            total = float(best.sum())
            if not per_heading:
                return total
            # the entry holding each cell's maximum keeps the cell (first such entry on ties)
            order = np.lexsort((-mis, inv))
            first = np.ones(len(order), bool)
            first[1:] = inv[order][1:] != inv[order][:-1]
            mis, beams = mis[order][first], beams[order][first]
        else:
            total = float(mis.sum())
            if not per_heading:
                return total
        per_beam = np.bincount(beams, weights=mis, minlength=len(angles))
        world = angles + float(self.info.yaw)              # beam angles are in the grid frame
        half = math.radians(float(hfov_deg)) / 2.0
        gains = [float(per_beam[[_angle_diff(a, h) <= half for a in world]].sum()) for h in headings]
        return total, gains


class SemanticGain:
    """LOST-3DSG similarity between an ObjectNav target and visible graph objects."""

    def __init__(self, params=None):
        self.p = dict(params or {})
        self.target = None

    def set_target(self, target):
        self.target = dict(target or {})

    def score_visible_objects(self, visible, context=None):
        """Return the best LOST score and per-object evidence for a set of visible nodes."""
        context = context or {}
        target = self.target or context.get("target_fields") or {}
        target_label = str(target.get("label") or "").strip()
        compare = context.get("lost_similarity_detailed")
        embed = context.get("get_embedding")
        model = context.get("embedding_model")
        if not target_label or compare is None or embed is None or model is None:
            return 0.0, []

        required = tuple(key for key in ("color", "material", "description") if target.get(key))
        target_description = target.get("description")
        target_embedding = target.get("description_embedding")
        if target_embedding is None and target_description:
            target_embedding = embed(model, target_description)
            target["description_embedding"] = target_embedding
        target_alignment = cached_ontology_alignment(target_label, context)[0]

        scored, best = [], 0.0
        for row in visible or []:
            obj = row.get("_node") if isinstance(row, dict) else None
            if not isinstance(obj, dict):
                continue
            object_label = str(obj.get("label") or "").split("#", 1)[0].strip()
            if not object_label or object_label.lower() in {"unknown", "none", "n/a"}:
                continue
            description = obj.get("description")
            cache = context.setdefault("object_embeddings", {})
            cache_key = (str(obj.get("object_id") or object_label), str(description or ""))
            if cache_key not in cache:
                cache[cache_key] = embed(model, description) if description else None
            score, evidence = compare(
                model,
                target_label, object_label,
                target.get("color"), obj.get("color"),
                target.get("material"), obj.get("material"),
                target_embedding, cache[cache_key],
                required_attributes=required,
            )
            raw_score = float(score)
            label_score = evidence["component_scores"].get("label", 0.0)
            # Attribute agreement cannot compensate for an unrelated object category.
            label_threshold = float(self.p.get("label_threshold", 0.75))
            score = evidence["target_score"] if label_score >= label_threshold else 0.0
            object_alignment = cached_ontology_alignment(object_label, context)[0]
            best = max(best, score)
            scored.append({"object_id": obj.get("object_id"), "label": object_label,
                           "bbox": obj.get("bbox"),
                           "color": obj.get("color"), "material": obj.get("material"),
                           "description": description,
                           "observation_stamp": obj.get("last_perception_timestamp"),
                           "room_id": obj.get("room_id", "unknown"),
                           "distance_m": row.get("distance_m"),
                           "lost_similarity": round(score, 4),
                           "raw_lost_similarity": round(raw_score, 4),
                           "label_threshold": label_threshold,
                           "label_similarity": round(label_score, 4), "evidence": evidence,
                           "ontology_alignment": object_alignment,
                           "target_ontology_alignment": target_alignment})
        return best, scored

    def matching_objects(self, objects, context, threshold, label_threshold):
        """Return map objects that meet each requested constraint and have a usable position."""
        target = self.target or context.get("target_fields") or {}
        required = [key for key in ("color", "material", "description") if target.get(key)]
        rows = []
        for obj in objects or ():
            if not obj.get("object_id"):
                continue
            box = obj.get("bbox")
            if isinstance(box, dict) and all(
                    isinstance(box.get(key), (int, float)) and math.isfinite(box[key])
                    for key in ("x_min", "x_max", "y_min", "y_max")):
                rows.append({"_node": obj})
        if not rows:
            return []
        _, scores = self.score_visible_objects(rows, context)
        matches = []
        for row in scores:
            evidence = row["evidence"]
            components = evidence["component_scores"]
            if (components.get("label", 0.0) >= max(label_threshold, row["label_threshold"])
                    and evidence["target_score"] >= threshold
                    and all(key in components and components[key] >= threshold for key in required)):
                matches.append(row)
        return sorted(matches, key=lambda row: row["evidence"]["target_score"], reverse=True)

    def evaluate(self, candidate, context=None):
        context = context or {}
        rows = objects_in_camera_view(candidate.get("viewpoint", ()), context.get("objects"),
                                      context.get("camera"), include_nodes=True)
        return self.score_visible_objects(rows, context)[0]


# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: Anchor score of the HyLR template cache (task.objectnav.anchor.enabled). Same interface as
#         SemanticGain plus score_viewpoint (used by evaluate_candidates when present): for every object visible
#         from a viewpoint,
#         P(target at this anchor) = b0(room type) * p(carrier | room type) (marginal over room types when the
#         room is unclassified), 0 for carriers already checked from close range; the viewpoint score is the sum,
#         capped at 1, and 1 when the target itself (label or template alias) is visible.
# *****
class AnchorGain:
    def __init__(self, lost, hypotheses, aliases=(), found_threshold=0.80, label_threshold=0.75, vocab=None,
                 anchor_mode="surface"):
        import anchor_template as at
        self.at = at
        self.vocab = vocab or at.load_vocab()
        self.lost = lost                      # SemanticGain: LOST similarity of an object to the target
        self.hypotheses = hypotheses or []
        self.aliases = [a for a in aliases if a]
        self.found_threshold = float(found_threshold)
        self.label_threshold = float(label_threshold)
        self.rooms = {}                        # room_id -> room type (None = unclassified)
        self.rooms_of_type = {}
        self.checked = set()                   # object_ids of carriers seen from close range
        # *****
        # Date: 2026-11-25
        # Editor: WangZX
        # Remark: Region mode (large targets, no anchors, e.g. chair): a frontier viewpoint scores P(target) of
        #         the space it reveals: the unexplored prior (mean b0 of the room types not yet checked; every
        #         frontier borders unknown space), plus the room it stands in if not yet checked, plus every
        #         other unchecked room it looks into. Rooms the robot has been inside are checked (a large target is seen on entering).
        #         Rooms come from the room polygons of room.json, NOT from an object's room_id: object_services
        #         files an object under the room the robot was in when it was detected, so every object sat in a
        #         visited (checked) room and the region score was 0 almost everywhere (run 20261125_112214).
        # *****
        self.region_mode = anchor_mode == "region"
        self.checked_rooms = set()
        self.polygons = {}                     # room_id -> [(x, y), ...] in the map frame
        # *****
        # Date: 2026-12-10
        # Editor: WangZX
        # Remark: HyLR lifecycle P1 (hylr_belief.py), attached by info_gain_node after construction:
        #         where    WhereBelief (lifecycle.belief bayes): anchor / room / unexplored scores are posteriors
        #                  (soft coverage + renormalisation) instead of b0 * p with checked carriers zeroed.
        #         what     callable obj -> P(obj is the target) or None (lifecycle.confirm evidence): a target
        #                  match counts S = 1 only once believed (>= p_accept), else S = its probability.
        #         rejects  RejectSet (lifecycle.reject_memory): a rejected / given-up object is no target match.
        #         All None = the behaviour before 2026-12-10.
        # *****
        self.where = None
        self.what = None
        self.rejects = None
        self.p_accept = 0.9
        self.s_mode = "decoupled"               # 2026-12-10 WangZX: lifecycle.s_score (decoupled | anchor)
        self.s_w_target, self.s_w_room = 0.6, 0.4
        # *****
        # Date: 2026-12-10
        # Editor: WangZX
        # Remark: A template with no anchors at all (chair, table in the shipped cache: surface mode, anchors {},
        #         other 1.0) only says "the target is somewhere in a room of these types". Scoring it by anchors
        #         gave S = 0 on every candidate (run 20261210_113018, target chair: 38 of 38 rankings S = 0.00),
        #         so such a template is scored like a region target: the posterior unexplored mass plus the room
        #         residual. A target that sits on no carrier (chair, table) has no carrier prior to begin with:
        #         the anchor set, not the template's anchor_mode label, says which model applies. Unchanged for
        #         templates that do carry anchors.
        # *****
        self.anchor_free = not any(h.get("anchors") for h in self.hypotheses)
        self.region_mode = self.region_mode or self.anchor_free

    def set_rooms(self, room_labels, polygons=None):
        """room_labels: {room_id: room_manager semantic_label}; polygons: {room_id: [[x, y], ...]}."""
        self.rooms = {rid: self.at.room_type(lbl, self.vocab) for rid, lbl in (room_labels or {}).items()}
        self.polygons = {rid: [(float(p[0]), float(p[1])) for p in poly]
                         for rid, poly in (polygons or {}).items() if poly and len(poly) >= 3}
        counts = {}
        for rt in self.rooms.values():
            if rt:
                counts[rt] = counts.get(rt, 0) + 1
        self.rooms_of_type = counts

    def room_at(self, x, y):
        """Room whose polygon contains (x, y), or None (ray casting)."""
        for rid, poly in self.polygons.items():
            inside, n = False, len(poly)
            for i in range(n):
                (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
                if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                    inside = not inside
            if inside:
                return rid
        return None

    # 2026-12-15 WangZX: the classified room whose polygon edge is nearest to (x, y), within max_m; else None
    def room_near(self, x, y, max_m):
        best, best_d = None, float(max_m)
        for rid, poly in self.polygons.items():
            if not self.rooms.get(rid):
                continue
            n = len(poly)
            for i in range(n):
                (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
                dx, dy = x2 - x1, y2 - y1
                L2 = dx * dx + dy * dy
                t = 0.0 if L2 <= 0.0 else max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / L2))
                d = math.hypot(x - (x1 + t * dx), y - (y1 + t * dy))
                if d <= best_d:
                    best, best_d = rid, d
        return best

    def object_room(self, obj):
        """Room the object stands in: its box centre in a room polygon; room_id only without polygons."""
        if not self.polygons:
            return obj.get("room_id")
        b = obj.get("bbox") or {}
        try:
            return self.room_at((float(b["x_min"]) + float(b["x_max"])) / 2.0,
                                (float(b["y_min"]) + float(b["y_max"])) / 2.0)
        except (KeyError, TypeError, ValueError):
            return None

    def label_similarity(self, object_label, context, base=0.0):
        """Max label similarity of an object to the target and its template aliases."""
        best = float(base or 0.0)
        compare, model = context.get("semantic_similarity"), context.get("embedding_model")
        if compare is None or model is None:
            return best
        for a in self.aliases:
            try:
                best = max(best, float(compare(model, a, object_label)))
            except Exception:              # noqa: BLE001 - one bad alias must not stop scoring
                continue
        return best

    def is_target(self, row, context):
        if not row:
            return False
        lab = self.label_similarity(row.get("label", ""), context, row.get("label_similarity", 0.0))
        return lab >= self.label_threshold and (row.get("lost_similarity", 0.0) >= self.found_threshold
                                                or lab >= max(self.found_threshold, self.label_threshold))

    def _mean_b0(self, exclude_types=()):
        hyps = [h for h in self.hypotheses if h["region_type"] != "other_region"
                and h["region_type"] not in exclude_types]
        return sum(h["b0"] for h in hyps) / len(hyps) if hyps else 0.0

    def room_probability(self, room_id):
        """Region mode: P(target in this room) = b0(room type) / rooms of that type; mean b0 if unclassified."""
        if room_id is None or room_id in self.checked_rooms:
            return 0.0
        rtype = self.rooms.get(room_id)
        if rtype is None:
            return self._mean_b0()
        h = next((x for x in self.hypotheses if x["region_type"] == rtype), None)
        return h["b0"] / max(1, int(self.rooms_of_type.get(rtype, 1))) if h else 0.0

    def unexplored_probability(self):
        """Region mode, a viewpoint outside every known room: mean b0 of the room types not yet checked."""
        done = {self.rooms.get(r) for r in self.checked_rooms if self.rooms.get(r)}
        return self._mean_b0(done)

    def score_viewpoint(self, viewpoint, visible, context=None):
        """Score of one frontier viewpoint (called by evaluate_candidates when present)."""
        if self.where is not None and self.s_mode == "decoupled":
            return self._score_decoupled(viewpoint, visible, context or {})
        base, rooms_scored = 0.0, set()
        if (self.region_mode or self.anchor_free) and viewpoint is not None and len(viewpoint) >= 2:
            # A frontier borders unknown space by definition, so every frontier reveals some unexplored space:
            # the unexplored prior, plus its own room when that room has not been checked yet.
            # 2026-12-10 WangZX: belief bayes -> the posterior unexplored mass and room residual instead
            base = self.where.unexplored if self.where is not None else self.unexplored_probability()
            rooms_scored.add(None)
            vp_room = self.room_at(float(viewpoint[0]), float(viewpoint[1])) if self.polygons else None
            if vp_room is not None:
                base += (self.where.room_score(vp_room) if self.where is not None
                         else self.room_probability(vp_room))
                rooms_scored.add(vp_room)
        s, rows = self._score(visible, context or {}, rooms_scored)
        return min(1.0, base + s), rows

    def score_visible_objects(self, visible, context=None):
        if self.where is not None and self.s_mode == "decoupled":
            return self._score_decoupled(None, visible, context or {})
        return self._score(visible, context or {}, set())

    # *****
    # Date: 2026-12-10
    # Editor: WangZX
    # Remark: Decoupled semantic gain (lifecycle.s_score decoupled): S = w_target * T + w_room * R, both in [0, 1],
    #         and NOTHING geometric inside -- information about unknown space is the geometric term's job only.
    #         T = target semantics, max over the visible objects of
    #               1               a match believed to be the target (What >= p_accept)
    #               0               a rejected / given-up match
    #               P(target)       a match still being confirmed
    #               LOST similarity of the object to the target (what the anchor score had dropped since 11-25)
    #               carrier term    posterior of the object as a carrier, relative to the strongest carrier
    #         R = room semantics: room_relevance of the room the viewpoint stands in, and of every room it looks
    #               into (max), from the room-type posterior b_t(h). A viewpoint outside every room gets the best
    #               room type that may still be undiscovered.
    # *****
    def _score_decoupled(self, viewpoint, visible, context):
        _, lost_rows = self.lost.score_visible_objects(visible, context)
        by_id = {r.get("object_id"): r for r in lost_rows}
        top_inst = max(self.where.post_instance.values()) if self.where.post_instance else 0.0
        # *****
        # Date: 2026-12-15
        # Editor: WangZX
        # Remark: R from the viewpoint's room, or the classified room within s_room_adjacent_m of it (a frontier
        #         sits on a room polygon's edge, not inside it), and from the rooms of the visible objects that
        #         have one; nothing known -> the expected relevance of an undiscovered room (room_relevance(None)).
        #         Before, an unknown room counted as the best undiscovered type and R was 1 everywhere.
        #         T of a non-target object: max(gated LOST similarity, related_score(label similarity)).
        # *****
        room_ids = set()
        if viewpoint is not None and len(viewpoint) >= 2 and self.polygons:
            vx, vy = float(viewpoint[0]), float(viewpoint[1])
            vp_room = self.room_at(vx, vy)
            if vp_room is None:
                vp_room = self.room_near(vx, vy, float(getattr(self, "s_room_adjacent_m", 1.0)))
            if vp_room is not None:
                room_ids.add(vp_room)
        t_best, rows = 0.0, []
        for row in visible or []:
            obj = row.get("_node") if isinstance(row, dict) else None
            if not isinstance(obj, dict):
                continue
            oid = obj.get("object_id")
            label = str(obj.get("label") or "").split("#", 1)[0].strip()
            carrier = self.at.bind_carrier(label, self.vocab)
            rid = self.object_room(obj)
            if rid is not None:
                room_ids.add(rid)
            lost = by_id.get(oid) or {}
            target = self.is_target(lost, context)
            rejected = target and self.rejects is not None and self.rejects.contains(obj)
            if rejected:
                t = 0.0
            elif target:
                p_what = self.what(obj) if self.what is not None else None
                t = 1.0 if p_what is None or float(p_what) >= self.p_accept else float(p_what)
            else:
                t = max(float(lost.get("lost_similarity") or 0.0),
                        self.related_score(lost.get("label_similarity")))
                if carrier and not self.anchor_free and top_inst > 0.0:
                    t = max(t, self.where.anchor_score(obj, carrier) / top_inst)
            t = max(0.0, min(1.0, t))
            t_best = max(t_best, t)
            rows.append({"object_id": oid, "label": label, "carrier": carrier, "room_id": rid,
                         "room_type": self.rooms.get(rid), "anchor_score": round(t, 4),
                         "checked": bool(carrier) and self.where.coverage(obj, carrier) >= 0.8,
                         "target_match": bool(target and not rejected), "distance_m": row.get("distance_m"),
                         "lost_similarity": lost.get("lost_similarity"),
                         "label_similarity": lost.get("label_similarity"), "bbox": obj.get("bbox")})
        r_best = (max(self.where.room_relevance(rid) for rid in room_ids) if room_ids
                  else self.where.room_relevance(None))
        # 2026-12-14 WangZX: the two terms of the last call, for the candidate fields sem_t / sem_r
        self.last_terms = (round(t_best, 4), round(r_best, 4))
        if t_best >= 1.0:
            return 1.0, rows                     # the target itself is in view
        s = self.s_w_target * t_best + self.s_w_room * r_best
        return max(0.0, min(1.0, s)), rows

    def related_score(self, label_similarity):
        """2026-12-15 WangZX: T of a related, non-target object -- 0 at s_related_lo, s_related_max at
        s_related_hi and above (ungated label similarity to the target)."""
        try:
            ls = float(label_similarity)
        except (TypeError, ValueError):
            return 0.0
        lo, hi = float(getattr(self, "s_related_lo", 0.4)), float(getattr(self, "s_related_hi", 0.75))
        top = float(getattr(self, "s_related_max", 0.5))
        if hi <= lo or top <= 0.0:
            return 0.0
        return round(top * max(0.0, min(1.0, (ls - lo) / (hi - lo))), 4)

    def _score(self, visible, context, rooms_scored):
        _, lost_rows = self.lost.score_visible_objects(visible, context)
        by_id = {r.get("object_id"): r for r in lost_rows}
        total, rows, target_seen = 0.0, [], False
        for row in visible or []:
            obj = row.get("_node") if isinstance(row, dict) else None
            if not isinstance(obj, dict):
                continue
            oid = obj.get("object_id")
            label = str(obj.get("label") or "").split("#", 1)[0].strip()
            carrier = self.at.bind_carrier(label, self.vocab)
            rid = self.object_room(obj)
            rtype = self.rooms.get(rid)
            target = self.is_target(by_id.get(oid), context)
            checked = oid in self.checked
            # *****
            # Date: 2026-12-10
            # Editor: WangZX
            # Remark: Lifecycle P1. A match in the reject set is no target (it used to keep S = 1 after the VLM
            #         rejected it, pulling viewpoints back to it). With the What belief a match scores S = 1 only
            #         once believed (>= p_accept), else its probability; an unseen match keeps the old S = 1.
            #         With the Where belief carriers / rooms score their posterior; "checked" = coverage >= 0.8.
            # *****
            if target and self.rejects is not None and self.rejects.contains(obj):
                target = False
            target_p = 1.0
            if target and self.what is not None:
                p_what = self.what(obj)
                target_p = 1.0 if p_what is None else float(p_what)
            if self.where is not None and carrier:
                checked = self.where.coverage(obj, carrier) >= 0.8
            if target and target_p >= self.p_accept:
                score, target_seen = 1.0, True
            elif self.region_mode or self.anchor_free:
                if self.where is not None:
                    score = 0.0 if rid in rooms_scored else self.where.room_score(rid)
                else:
                    score = 0.0 if rid in rooms_scored else self.room_probability(rid)
                rooms_scored.add(rid)
            elif self.where is not None:
                score = self.where.anchor_score(obj, carrier)
            elif checked:
                score = 0.0
            else:
                score = self.at.anchor_probability(carrier, rtype, self.hypotheses, self.rooms_of_type)
            if target and target_p < self.p_accept:
                score = max(score, target_p)                 # 2026-12-10 WangZX: a candidate not believed yet
            total += score
            lost = by_id.get(oid) or {}
            rows.append({"object_id": oid, "label": label, "carrier": carrier, "room_id": rid,
                         "room_type": rtype, "anchor_score": round(score, 4), "checked": checked,
                         "target_match": target, "distance_m": row.get("distance_m"),
                         "lost_similarity": lost.get("lost_similarity"),
                         "label_similarity": lost.get("label_similarity"), "bbox": obj.get("bbox")})
        return (1.0 if target_seen else min(1.0, total)), rows

    def evaluate(self, candidate, context=None):
        context = context or {}
        rows = objects_in_camera_view(candidate.get("viewpoint", ()), context.get("objects"),
                                      context.get("camera"), include_nodes=True)
        return self.score_visible_objects(rows, context)[0]


def cached_ontology_alignment(label, context):
    """Align a label once per context and return a JSON-safe audit record and cache status."""
    aligner = context.get("ontology_aligner")
    if aligner is None:
        return None, False
    label = str(label or "").strip()
    if not label:
        return None, False
    key = re.sub(r"\s+", " ", re.sub(r"\d+", " ",
                    re.sub(r"[#_]", " ", label.casefold()))).strip()
    cache = context.setdefault("ontology_alignment_cache", {})
    lock = context.get("ontology_alignment_lock")
    if lock is not None:
        lock.acquire()
    try:
        if key in cache:
            return cache[key], False
        try:
            result = aligner.align(label)
            aligned = getattr(result, "aligned", None)
            record = {"input_label": label, "canonical_class": aligned,
                      "score": float(getattr(result, "score", 0.0)),
                      "evidence": str(getattr(result, "evidence", "")),
                      "status": "aligned" if aligned else "abstained"}
        except Exception as exc:
            record = {"input_label": label, "canonical_class": None, "score": 0.0,
                      "evidence": f"alignment error: {type(exc).__name__}: {exc}",
                      "status": "error"}
        cache[key] = record
        return record, True
    finally:
        if lock is not None:
            lock.release()


def _ray_box_hit(origin, target, box, eps=1e-6):
    """Whether a segment from camera origin to target enters an AABB before its end."""
    try:
        t0, t1 = 0.0, 1.0 - eps
        for axis in "xyz":
            lo, hi = float(box[f"{axis}_min"]), float(box[f"{axis}_max"])
            d = target["xyz".index(axis)] - origin["xyz".index(axis)]
            o = origin["xyz".index(axis)]
            if abs(d) < eps:
                if o < lo or o > hi:
                    return False
                continue
            a, b = (lo - o) / d, (hi - o) / d
            if a > b:
                a, b = b, a
            t0, t1 = max(t0, a), min(t1, b)
            if t0 > t1:
                return False
        return t1 >= t0
    except (KeyError, TypeError, ValueError):
        return False


def _map_occludes(origin, point, box, grid, info, threshold=65):
    """Check known occupied map cells between the camera and the near XY face of a target."""
    if grid is None or info is None:
        return False
    try:
        res = float(info.resolution)
        dx, dy = point[0] - origin[0], point[1] - origin[1]
        t0, t1 = 0.0, 1.0
        for o, d, lo, hi in ((origin[0], dx, box[0][0], box[0][1]),
                             (origin[1], dy, box[1][0], box[1][1])):
            if abs(d) < 1e-9:
                if o < lo or o > hi:
                    return False
                continue
            a, b = (lo - o) / d, (hi - o) / d
            if a > b:
                a, b = b, a
            t0, t1 = max(t0, a), min(t1, b)
            if t0 > t1:
                return False
        stop = max(0.0, t0 - res / max(math.hypot(dx, dy), res))
        steps = max(1, int(math.ceil(stop * math.hypot(dx, dy) / max(res * 0.5, 1e-4))))
        c, s = math.cos(float(getattr(info, "yaw", 0.0))), math.sin(float(getattr(info, "yaw", 0.0)))
        g = np.asarray(grid)
        for i in range(1, steps + 1):
            t = stop * i / steps
            wx, wy = origin[0] + t * dx, origin[1] + t * dy
            lx, ly = c * (wx - info.origin_x) + s * (wy - info.origin_y), \
                     -s * (wx - info.origin_x) + c * (wy - info.origin_y)
            col, row = int(math.floor(lx / res)), int(math.floor(ly / res))
            if 0 <= row < g.shape[0] and 0 <= col < g.shape[1] and g[row, col] >= threshold:
                return True
        return False
    except (AttributeError, TypeError, ValueError, IndexError):
        return False


def objects_in_camera_view(viewpoint, objects, camera=None, include_nodes=False, headings=None):
    """Return persistent object nodes visible in at least one pose of a 360-degree scan.

    The camera is modelled with its configured HFOV/pitch and a panoramic sequence of yaw poses.
    A target is included when part of its 3D AABB projects inside the image and a ray to that
    visible part is not blocked by known occupied map cells or another scene-graph object's AABB.
    This is a geometric first pass; the camera pans through a full 360-degree scan.

    2026-12-03 WangZX: with `headings` (map-frame yaws, radians) the camera takes exactly those poses, and
    each visible row carries "headings": the indices of the headings it is visible from. The occlusion by
    other objects' boxes does not depend on the yaw, so it is computed once per point (lazily).
    """
    camera = camera or {}
    try:
        x, y = float(viewpoint[0]), float(viewpoint[1])
        # *****
        # Date: 2026-11-24
        # Editor: WangZX
        # Remark: Object boxes are in the map frame, whose floor is not at z=0 (hm3d_00337 floor ~ -2.6 m),
        #         so the camera must sit at its absolute map-frame height. `z_m` is that height (the node
        #         reads it from TF); `height_m` alone is the old behaviour (height above z=0), kept for
        #         callers that pass no z_m. With height_m=1.5 every object of 00337 was ~4 m below the
        #         virtual camera, beyond max_range, so nothing was ever visible and sem_gain stayed 0.
        # *****
        height = float(camera["z_m"]) if camera.get("z_m") is not None else float(camera.get("height_m", 1.5))
        hfov = math.radians(float(camera.get("hfov_deg", 90.0)))
        vfov = math.radians(float(camera.get("vfov_deg", 60.0)))
        pitch = math.radians(float(camera.get("pitch_deg", -30.0)))
        max_range = float(camera.get("max_range_m", 4.0))
        yaw_step = max(math.radians(5), min(hfov / 2.0, math.radians(30)))
    except (TypeError, ValueError, IndexError):
        return []
    if hfov <= 0 or vfov <= 0 or max_range <= 0:
        return []
    origin = (x, y, height)
    rows = []
    for obj in objects or []:
        if not isinstance(obj, dict) or not isinstance(obj.get("bbox"), dict):
            continue
        box = obj["bbox"]
        try:
            bounds = [(float(box[f"{a}_min"]), float(box[f"{a}_max"])) for a in "xyz"]
            if any(lo > hi for lo, hi in bounds):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        corners = [(a, b, c) for a in bounds[0] for b in bounds[1] for c in bounds[2]]
        center = tuple((lo + hi) / 2.0 for lo, hi in bounds)
        # Face-centres help with broad boxes whose corners all fall outside a narrow image.
        points = corners + [center]
        points += [((bounds[0][0] + bounds[0][1]) / 2, yy, zz)
                   for yy in bounds[1] for zz in bounds[2]]
        points += [(xx, (bounds[1][0] + bounds[1][1]) / 2, zz)
                   for xx in bounds[0] for zz in bounds[2]]
        points += [(xx, yy, (bounds[2][0] + bounds[2][1]) / 2)
                   for xx in bounds[0] for yy in bounds[1]]
        distance = math.dist(origin, center)
        rows.append((obj, bounds, points, distance))

    visible = []
    for obj, bounds, points, distance in rows:
        if distance > max_range:
            continue
        seen = False
        seen_headings = set()
        for point in points:
            ray = tuple(point[i] - origin[i] for i in range(3))
            rng = math.sqrt(sum(v * v for v in ray))
            if rng <= 1e-6 or rng > max_range:
                continue
            if _map_occludes(origin, point, bounds, camera.get("grid"), camera.get("grid_info"),
                             camera.get("occ_thresh", 65)):
                continue
            yaws = (list(enumerate(headings)) if headings is not None
                    else [(None, i * yaw_step) for i in range(int(math.ceil(2 * math.pi / yaw_step)))])
            blocked = None
            for k, yaw in yaws:
                # Camera optical axes: forward is horizontal yaw with the configured down pitch.
                forward = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw),
                           math.sin(pitch))
                right = (-math.sin(yaw), math.cos(yaw), 0.0)
                up = (-math.sin(pitch) * math.cos(yaw), -math.sin(pitch) * math.sin(yaw),
                      math.cos(pitch))
                z = sum(ray[i] * forward[i] for i in range(3))
                if z <= 0:
                    continue
                px = sum(ray[i] * right[i] for i in range(3)) / z
                py = sum(ray[i] * up[i] for i in range(3)) / z
                if abs(px) > math.tan(hfov / 2) or abs(py) > math.tan(vfov / 2):
                    continue
                if blocked is None:
                    blocked = any(other is not obj and
                                  _ray_box_hit(origin, point, other_box)
                                  for other, other_box, _, _ in rows)
                if blocked:
                    break                                     # the same for every yaw of this point
                seen = True
                if k is None:
                    break
                seen_headings.add(k)
            if seen and headings is None:
                break
        if seen:
            row = {"object_id": obj.get("object_id"), "label": obj.get("label", ""),
                   "room_id": obj.get("room_id", "unknown"),
                   "distance_m": round(distance, 3)}
            if include_nodes:
                row["_node"] = obj
            if headings is not None:
                row["headings"] = sorted(seen_headings)
            visible.append(row)
    return visible


class BKIEstimator:
    """GP + BKIO (Bayesian Kernel Inference Optimization) surrogate of the geometric gain.

    TODO: evaluate the exact gain only on a selected subset of candidates, estimate mean/variance of
    the others with a sparse BKI kernel over the evaluated samples, and pick the next exact samples
    with an acquisition function (e.g. UCB).
    """

    def __init__(self, length_scale_m=1.0, exact_budget=8):
        self.length_scale_m = length_scale_m
        self.exact_budget = exact_budget

    def select_exact(self, candidates):
        raise NotImplementedError("BKIEstimator.select_exact not implemented yet")

    def update(self, samples):
        raise NotImplementedError("BKIEstimator.update not implemented yet")

    def predict(self, candidates):
        raise NotImplementedError("BKIEstimator.predict not implemented yet")


# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: Default weights follow the config (geometric only outside ObjectNav).
# *****
def combine(geometric, semantic, w_geo=1.0, w_sem=0.0):
    """Weighted sum of the two gains (semantic gain comes from the LOST-3DSG similarity scores)."""
    return w_geo * float(geometric) + w_sem * float(semantic)


# *****
# Date: 2026-11-22
# Editor: WangZX
# Remark: Utility of a candidate: combined gain discounted by distance and, for a frontier not yet
#         reachable through known free space, by unreachable_factor.
# *****
def candidate_distance(frontier, robot_xy):
    """Path length when reachable, else the straight-line distance (0 without a robot pose)."""
    if frontier.get("reachable") and frontier.get("path_dist_m", -1) >= 0:
        return float(frontier["path_dist_m"])
    if robot_xy is None:
        return 0.0
    vp = frontier["viewpoint"]
    return float(math.hypot(vp[0] - robot_xy[0], vp[1] - robot_xy[1]))


def _sun_key(value):
    return re.sub(r"\s+", " ", re.sub(r"[#_\-]+", " ",
                  re.sub(r"\d+", " ", str(value or "").casefold()))).strip()


class SUNRGBDRoomPrior:
    """Empirical P(room type | target class), loaded from FOUND's SUN RGB-D compat table."""

    def __init__(self, table, room_types=None):
        self.compat = {_sun_key(k): v for k, v in (table.get("compat") or {}).items()}
        self.room_types = {_sun_key(name) for name in (room_types or [])}

    def _target_counts(self, context):
        target = context.get("target_fields") or {}
        target_label = str(target.get("label") or context.get("target") or "").strip()
        if not target_label:
            return None
        alignment, _ = cached_ontology_alignment(target_label, context)
        classes = []
        if alignment and alignment.get("canonical_class"):
            canonical = alignment["canonical_class"]
            classes.append(canonical)
            aligner = context.get("ontology_aligner")
            aliases = getattr(aligner, "envelope_candidates", None)
            if callable(aliases):
                try:
                    classes.extend(aliases(canonical))
                except Exception:
                    pass
        classes.append(target_label)
        seen = set()
        for cls in classes:
            key = _sun_key(cls)
            if not key or key in seen:
                continue
            seen.add(key)
            counts = self.compat.get(key)
            if not isinstance(counts, dict):
                continue
            total = sum(max(0, int(v)) for v in counts.values())
            if total < max(1, int(context.get("room_min_target_samples", 30))):
                continue
            return key, counts, total
        return None

    def distribution(self, context, limit=3):
        """Return the most likely FOUND room types for the aligned target class."""
        match = self._target_counts(context)
        if match is None:
            return None
        key, counts, total = match
        rows = []
        for name, raw_count in counts.items():
            room = _sun_key(name)
            count = max(0, int(raw_count))
            if count and (not self.room_types or room in self.room_types):
                rows.append({"room_type": room, "count": count, "total": total,
                             "probability": round(count / total, 4)})
        rows.sort(key=lambda row: (-row["count"], row["room_type"]))
        if not rows:
            return None
        alignment, _ = cached_ontology_alignment(
            (context.get("target_fields") or {}).get("label") or context.get("target"), context)
        return {"status": "aligned" if alignment and alignment.get("canonical_class")
                else "dataset_match",
                "canonical_class": (alignment or {}).get("canonical_class"),
                "sunrgbd_class": key, "source": "SUN RGB-D",
                "rooms": rows[:max(1, int(limit))]}

    def score(self, room_type, context):
        if not room_type:
            return 0.0, None
        waypoint_key = _sun_key(room_type)
        if waypoint_key in {"unknown", "unknown room", "unknownroom", "none", "n a", "null"}:
            return 0.0, None
        if self.room_types and waypoint_key not in self.room_types:
            return 0.0, None
        match = self._target_counts(context)
        if match is None:
            return 0.0, None
        key, counts, total = match
        count = sum(max(0, int(value)) for name, value in counts.items()
                    if _sun_key(name) == waypoint_key)
        probability = count / total
        return probability, {"status": "scored", "class": key, "waypoint_room": waypoint_key,
                             "count": count, "total": total, "probability": round(probability, 4),
                             "source": "SUN RGB-D"}


def room_type_for_candidate(point, rooms):
    """Return (room_id, SUN vocabulary type) for a map-frame point, if known."""
    x, y = float(point[0]), float(point[1])
    matches = []
    for room in rooms or []:
        polygon = room.get("polygon") or []
        if len(polygon) < 3:
            continue
        inside = False
        j = len(polygon) - 1
        try:
            for i, vertex in enumerate(polygon):
                xi, yi = float(vertex[0]), float(vertex[1])
                xj, yj = float(polygon[j][0]), float(polygon[j][1])
                if ((yi > y) != (yj > y)) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                    inside = not inside
                j = i
        except (TypeError, ValueError, IndexError):
            continue
        if inside:
            room_type = room.get("room_type") or room.get("semantic_label")
            if (_sun_key(room_type) not in {"unknown", "unknown room", "unknownroom", "none", "n a", "null"}
                    and room.get("room_id") and room_type):
                matches.append((float(room.get("area_m2") or math.inf),
                                str(room["room_id"]), str(room_type)))
    if not matches:
        return None, None
    _, room_id, room_type = min(matches)
    return room_id, room_type


def sample_viewpoint_candidates(grid, info, robot_xy, graph=None, planner=None,
                                frontier=None, max_candidates=16, spacing_m=0.8,
                                visited_separation_m=0.5, skipped=(), skip_radius_m=0.5):
    """Sample new viewpoints in reachable known-free map cells, away from graph keyframes.

    RTAB-Map poses are used as a compact record of already observed locations; candidate goals
    themselves are sampled from the planner's traversable map, so they need not coincide with
    a pose-graph node. Unknown cells are excluded here because these are alternate viewpoints,
    not frontiers.
    """
    from frontier_extractor import DEFAULT_PARAMS as FRONTIER_DEFAULTS, cells_to_world, world_to_cell
    from grid_planner import build_costmap, planner_params, _snap
    from scipy.spatial import cKDTree
    from skimage.graph import MCP_Geometric

    robot_xy = tuple(map(float, robot_xy[:2]))
    pp = planner_params(planner)
    pp["allow_unknown"] = False
    fp = dict(FRONTIER_DEFAULTS)
    fp.update(frontier or {})
    pp["robot_radius_m"] = float(fp.get("robot_radius_m", pp["robot_radius_m"]))
    cost, _ = build_costmap(grid, info, pp, frontier_params=fp)
    traversable = np.isfinite(cost)
    radius_cells = int(math.ceil(float(pp["snap_radius_m"]) / float(info.resolution)))
    start, _ = _snap(traversable, world_to_cell(*robot_xy, info), radius_cells)
    if start is None:
        return []
    cumulative, _ = MCP_Geometric(cost).find_costs([start])
    reachable = np.isfinite(cumulative)
    step = max(1, int(round(float(spacing_m) / float(info.resolution))))
    nodes = np.asarray(list(((graph or {}).get("poses") or {}).values()), dtype=np.float64)
    node_tree = cKDTree(nodes) if nodes.size else None
    pool = []
    for row in range(step // 2, grid.shape[0], step):
        for col in range(step // 2, grid.shape[1], step):
            if not reachable[row, col]:
                continue
            xs, ys = cells_to_world([row], [col], info)
            point = (float(xs[0]), float(ys[0]))
            if math.dist(point, robot_xy) < float(visited_separation_m):
                continue
            if node_tree is not None and node_tree.query(point)[0] < float(visited_separation_m):
                continue
            if any(math.dist(point, xy) <= skip_radius_m for xy in skipped):
                continue
            path_m = float(cumulative[row, col]) * float(info.resolution)
            pool.append((path_m, row, col, point))
    pool.sort(key=lambda item: (item[0], item[1], item[2]))
    selected = []
    min_spacing = max(float(spacing_m), float(visited_separation_m))
    for path_m, row, col, point in pool:
        if any(math.dist(point, candidate["viewpoint"]) < min_spacing for candidate in selected):
            continue
        selected.append({"id": 200000 + len(selected), "viewpoint": list(point),
                         "reachable": True, "path_dist_m": path_m,
                         "source": "sampled_view"})
        if len(selected) >= max(1, int(max_candidates)):
            break
    return selected


def utility(geo, sem, distance_m, reachable, params=None):
    p = _params(params)
    u = combine(geo, sem, p["w_geo"], p["w_sem"])
    u *= math.exp(-p["distance_decay_per_m"] * distance_m)
    return u if reachable else u * p["unreachable_factor"]


def evaluate_candidates(grid, info, frontier_payload, params=None, semantic=None, context=None):
    """Score every frontier of a /exploration/frontiers payload. Returns the candidates payload."""
    p = _params(params)
    t0 = time.perf_counter()
    geo = GeometricGain(p)
    geo.set_grid(grid, info)
    robot = frontier_payload.get("robot")
    use_sem = semantic is not None and p["w_sem"] != 0.0
    semantic_context = context or {}
    # 2026-12-03 WangZX: heading mode (see DEFAULT_GAIN_PARAMS heading_mode)
    fov_mode = str(p.get("heading_mode") or "scan360") == "fov"
    headings = heading_angles(p.get("heading_yaws", 12)) if fov_mode else None
    hfov = float((semantic_context.get("camera") or {}).get("hfov_deg") or p.get("hfov_deg", 90.0))
    semantic_context.setdefault("room_min_target_samples", p.get("room_min_target_samples", 30))
    out = []
    for fr in frontier_payload.get("frontiers") or []:
        if fov_mode:
            g, g_heading = geo.evaluate(fr["viewpoint"], headings, hfov)
        else:
            g = geo.evaluate(fr["viewpoint"])
        s = 0.0
        s_heading = None
        view_heads = {}                  # 2026-12-14 WangZX: object_id -> heading indices it is visible from
        d = candidate_distance(fr, robot)
        room_gain, room_evidence = 0.0, None
        room_prior = semantic_context.get("room_prior")
        # *****
        # Date: 2026-12-02
        # Editor: WangZX
        # Remark: Sara's additive SUN RGB-D room term applies only to the LOST scorer (anchor off). AnchorGain
        #         (score_viewpoint) already carries the room probability in b0(room type), so adding room_gain
        #         on top would count the room twice.
        # *****
        if room_prior is not None and p["w_sem"] != 0.0 and not hasattr(semantic, "score_viewpoint"):
            room_gain, room_evidence = room_prior.score(fr.get("room_type"), semantic_context)
        candidate = {"id": fr["id"], "viewpoint": fr["viewpoint"], "reachable": bool(fr.get("reachable")),
                     "distance_m": round(d, 3), "geo_gain_bits": round(g, 3),
                     "room_gain": round(room_gain, 4)}
        if fr.get("room_id"):
            candidate["room_id"] = fr["room_id"]
        if fr.get("room_type"):
            candidate["room_type"] = fr["room_type"]
        if room_evidence is not None:
            candidate["room_evidence"] = room_evidence
        if fr.get("source"):
            candidate["source"] = fr["source"]
        if semantic_context.get("objects") is not None:
            camera = dict(semantic_context.get("camera") or {})
            camera["grid"], camera["grid_info"] = grid, info
            visible = objects_in_camera_view(fr["viewpoint"], semantic_context["objects"], camera,
                                             include_nodes=use_sem, headings=headings)
            # *****
            # Date: 2026-11-25
            # Editor: WangZX
            # Remark: A scorer with score_viewpoint (AnchorGain) also gets the viewpoint; SemanticGain has none,
            #         so the anchor-off path is unchanged.
            # *****
            if use_sem and hasattr(semantic, "score_viewpoint"):
                s, candidate["visible_objects"] = semantic.score_viewpoint(fr["viewpoint"], visible,
                                                                           semantic_context)
                terms = getattr(semantic, "last_terms", None)
                if terms is not None and getattr(semantic, "s_mode", None) == "decoupled" \
                        and getattr(semantic, "where", None) is not None:
                    candidate["sem_t"], candidate["sem_r"] = terms
            elif use_sem:
                s, candidate["visible_objects"] = semantic.score_visible_objects(visible, semantic_context)
            else:
                candidate["visible_objects"] = visible
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: Heading mode: the semantic score per heading uses only the objects visible from it; the
            #         anchor's region base (unexplored prior, the viewpoint's own room) does not depend on the
            #         heading and comes with every call of score_viewpoint.
            # *****
            if fov_mode and use_sem:
                s_heading = []
                for k in range(len(headings)):
                    seen = [r for r in visible if k in (r.get("headings") or ())]
                    if hasattr(semantic, "score_viewpoint"):
                        s_heading.append(semantic.score_viewpoint(fr["viewpoint"], seen, semantic_context)[0])
                    else:
                        s_heading.append(semantic.score_visible_objects(seen, semantic_context)[0])
                view_heads = {(r.get("_node") or {}).get("object_id") or r.get("object_id"):
                              tuple(r.get("headings") or ()) for r in visible}
                for row in candidate.get("visible_objects") or []:
                    row.pop("headings", None)
            for row in visible:
                row.pop("headings", None)
        if fov_mode and s_heading is None and use_sem and hasattr(semantic, "score_viewpoint"):
            # no object list yet: the region base alone, the same for every heading
            s_heading = [semantic.score_viewpoint(fr["viewpoint"], [], semantic_context)[0]] * len(headings)
        reachable = bool(fr.get("reachable"))
        if fov_mode:
            s_heading = s_heading or [0.0] * len(headings)
            u_heading = [utility(gk, sk + room_gain, d, reachable, p) for gk, sk in zip(g_heading, s_heading)]
            # *****
            # Date: 2026-12-03
            # Editor: WangZX
            # Remark: Turn cost: a heading far from the arrival direction costs an in-place turn on arrival and
            #         usually a turn back when the next path leaves (measured 1.5-3 s each on 00337). Among headings
            #         of similar utility the smaller turn wins; a clearly better (e.g. semantic) heading still wins.
            # *****
            arrive = None
            vp = fr.get("viewpoint") or ()
            if robot and len(vp) >= 2 and math.hypot(vp[0] - robot[0], vp[1] - robot[1]) > 0.3:
                arrive = math.atan2(vp[1] - robot[1], vp[0] - robot[0])
            cost = float(p.get("heading_turn_cost", 0.0))
            turn = [(_angle_diff(h, arrive) if arrive is not None else 0.0) for h in headings]
            k = max(range(len(headings)), key=lambda i: u_heading[i] * (1.0 - cost * turn[i] / math.pi))
            candidate.update(best_yaw=round(headings[k], 4), geo_gain_360_bits=round(g, 3),
                             geo_gain_bits=round(g_heading[k], 3), heading_turn_deg=round(math.degrees(turn[k])),
                             heading_utilities=[round(u, 4) for u in u_heading])
            s = s_heading[k]
            # 2026-12-14 WangZX: lifecycle P3 L2 -- which visible objects the chosen heading actually sees
            if view_heads:
                for row in candidate.get("visible_objects") or []:
                    row["in_view"] = k in view_heads.get(row.get("object_id"), ())
        semantic_gain = s + room_gain
        candidate["sem_gain"] = round(semantic_gain, 4)
        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Renamed from lost_sem_gain: with the anchor scorer this value is not a LOST score, which the old
        #         name suggested. scorer_sem_gain = the scorer's own S (before the SUN room term); sem_scorer says
        #         which scorer produced it (lost | anchor | decoupled).
        # *****
        candidate["scorer_sem_gain"] = round(s, 4)
        if not use_sem:
            candidate["sem_scorer"] = "none"
        elif not hasattr(semantic, "score_viewpoint"):
            candidate["sem_scorer"] = "lost"
        elif getattr(semantic, "where", None) is not None and getattr(semantic, "s_mode", None) == "decoupled":
            candidate["sem_scorer"] = "decoupled"
        else:
            candidate["sem_scorer"] = "anchor"
        g_used = g_heading[k] if fov_mode else g
        candidate["utility"] = round(utility(g_used, semantic_gain, d, reachable, p), 4)
        out.append(candidate)
    out.sort(key=lambda c: c["utility"], reverse=True)
    for rank, c in enumerate(out):
        c["rank"] = rank
    return {"candidates": out, "best_id": out[0]["id"] if out else None,
            "compute_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "frontier_stamp": frontier_payload.get("stamp"),
            "heading_mode": "fov" if fov_mode else "scan360",
            "weights": {"w_geo": p["w_geo"], "w_sem": p["w_sem"],
                        "room_min_target_samples": p.get("room_min_target_samples", 30)}}
