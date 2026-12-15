# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: Lifecycle P2 -- route-aware Hybrid. The router answers "which candidate first" and the hybrid executor
#         still answers "how to get there". One coarse cost grid is shared by both, so a path that is cheap for the
#         router is also the path Nav2 / the grid planner will take: known free costs 1, unknown costs
#         unknown_cost (kappa), obstacles are blocked. geodesic_distance gives distance fields; plan_route solves
#         the RPT* ordering (xi = sum_k q_k * c_k, q_k = probability of still searching after vertex k) over at
#         most max_vertices vertices by subset DP; anchor_viewpoints samples the viewpoints that look at one
#         uncovered carrier even while frontiers are still left. Pure Python (numpy only), no ROS imports.
# *****

from __future__ import annotations

import heapq
import math

import numpy as np

# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: Ablation switches (task.objectnav.route in config/graphapi.yaml). mode "greedy" is the pre-P2 behaviour.
# *****
ROUTE_DEFAULTS = {
    "mode": "rpt",              # rpt | greedy (greedy = no routing, plain utility ranking)
    "coarse_res_m": 0.3,        # cost grid resolution: 0.3 m keeps K+2 Dijkstra runs at tens of ms
    "unknown_cost": 1.75,       # cost multiplier of a cell that was never observed
    "max_vertices": 8,          # subset DP is 2^K * K^2; 8 costs ~1 ms, 10 ~6 ms, 12 ~34 ms
    "free_thresh": 25,          # occupancy at or below this is free
    "occ_thresh": 65,           # occupancy at or above this is an obstacle (a block with one is blocked)
    "hysteresis": 0.9,          # switch only if the new route is at least this much cheaper
    "anchor_viewpoints": 3,     # uncovered carriers that get a viewpoint while frontiers still exist
    "anchor_view_m": 1.2,       # stand-off distance of such a viewpoint
    "anchor_cover_max": 0.8,    # a carrier counts as uncovered below this coverage
    "anchor_min_p": 0.02,       # skip carriers whose posterior is below this
    # 2026-12-10 WangZX: decision-layer fusion (S stays purely semantic, G purely geometric):
    #   p(v) = 1 - (1 - p_sem)(1 - geo_weight * p_geo), p_sem = S, p_geo = G / max G over the candidates;
    #   the K vertices are the K best by utility (w_geo*G + w_sem*S, distance-discounted), not the K nearest
    "geo_weight": 0.5,
    # 2026-12-14 WangZX: p_model elements = q from the belief elements with views deduplicated (see
    #   ElementCover); fused = the 12-10 heuristic 1 - (1 - S)(1 - geo_weight * G / max G), kept for ablation
    "p_model": "elements",
}


def route_params(cfg=None):
    """Merge a config block over ROUTE_DEFAULTS."""
    out = dict(ROUTE_DEFAULTS)
    for key, value in (cfg or {}).items():
        if value is not None and key in out:
            out[key] = value
    out["mode"] = str(out["mode"]).lower()
    out["coarse_res_m"] = max(0.05, float(out["coarse_res_m"]))
    out["unknown_cost"] = max(1.0, float(out["unknown_cost"]))
    out["max_vertices"] = max(1, int(out["max_vertices"]))
    out["hysteresis"] = min(1.0, max(0.0, float(out["hysteresis"])))
    out["anchor_viewpoints"] = max(0, int(out["anchor_viewpoints"]))
    out["anchor_view_m"] = max(0.3, float(out["anchor_view_m"]))
    out["geo_weight"] = min(1.0, max(0.0, float(out["geo_weight"])))
    out["p_model"] = str(out["p_model"]).lower()
    return out


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Remaining-probability model of RPT* without double counting. The design doc / diagram wrote
#         q_k = 1 - sum_{i<=k} p(v_i), which counts overlapping views twice and can go negative (two identical
#         views of 0.6 each -> -0.2); the 12-10 code used prod(1 - p_i), never negative but still independent
#         (0.16 for two identical views, where a second identical look adds nothing and the truth is 0.4).
#         Here q is computed on the belief's ELEMENTS (carrier instances, room residuals, unexplored space behind
#         each frontier), each with its posterior mass m_e:
#             q(S) = sum_e m_e * prod_{distinct views g in S} (1 - d_{g,e})
#         Views in the same (0.5 m cell, 30 deg heading bin) are ONE look (max d per element), the rule
#         WhereBelief.observe already applies to coverage. Mass not reachable by any candidate stays in q, so
#         q(empty) = 1, q never increases and never drops below 0; p(v) = 1 - q({v}) = sum_e m_e d_{v,e}.
#         q depends only on the SET visited, so the subset DP is unchanged.
# *****
class ElementCover:
    """q(set of vertices) from element masses and per-vertex detection probabilities."""

    def __init__(self, mass, views):
        """mass: {element: m}; views: per vertex index, (view_key, {element: d})."""
        total = sum(max(0.0, float(m)) for m in mass.values())
        scale = 1.0 / total if total > 1.0 else 1.0       # masses never exceed 1 in total
        self.mass = {e: max(0.0, float(m)) * scale for e, m in mass.items()}
        self.rest = max(0.0, 1.0 - sum(self.mass.values()))
        self.views = views
        self._memo = {}

    def q(self, indices):
        key = frozenset(indices)
        if key in self._memo:
            return self._memo[key]
        looks = {}                                         # view_key -> {element: max d}
        for i in key:
            view_key, cover = self.views[i]
            merged = looks.setdefault(view_key, {})
            for e, d in cover.items():
                merged[e] = max(merged.get(e, 0.0), min(1.0, max(0.0, float(d))))
        value = self.rest
        for e, m in self.mass.items():
            miss = 1.0
            for cover in looks.values():
                d = cover.get(e)
                if d:
                    miss *= (1.0 - d)
            value += m * miss
        value = max(0.0, min(1.0, value))
        self._memo[key] = value
        return value

    def p(self, i):
        return 1.0 - self.q([i])


def fused_probability(candidates, geo_weight=0.5):
    """p(v) per candidate id for the router: semantic S and geometric G fused at the decision layer only.

    p_sem = sem_gain (S, no geometry inside), p_geo = geo_gain_bits / max over the candidates (relative unknown
    revealed), p = 1 - (1 - p_sem)(1 - geo_weight * p_geo). Either source alone can make a vertex worth visiting.
    """
    gmax = max((float(c.get("geo_gain_bits") or 0.0) for c in candidates or []), default=0.0)
    out = {}
    for c in candidates or []:
        p_sem = min(1.0, max(0.0, float(c.get("sem_gain") or 0.0)))
        p_geo = min(1.0, max(0.0, float(c.get("geo_gain_bits") or 0.0) / gmax)) if gmax > 1e-9 else 0.0
        out[str(c.get("id"))] = 1.0 - (1.0 - p_sem) * (1.0 - float(geo_weight) * p_geo)
    return out


class CoarseGrid:
    """Downsampled cost grid: free / unknown / blocked cells in one frame shared by router and executor."""

    def __init__(self, data, info, params=None):
        p = route_params(params)
        self.params = p
        self.resolution = float(getattr(info, "resolution", 0.05) or 0.05)
        self.origin_x = float(getattr(info, "origin_x", 0.0) or 0.0)
        self.origin_y = float(getattr(info, "origin_y", 0.0) or 0.0)
        self.factor = max(1, int(round(float(p["coarse_res_m"]) / self.resolution)))
        arr = np.asarray(data, dtype=np.int16)
        if arr.ndim != 2 or arr.size == 0:
            raise ValueError("cost grid must be a non-empty 2-D array")
        rows = (arr.shape[0] // self.factor) * self.factor
        cols = (arr.shape[1] // self.factor) * self.factor
        if rows == 0 or cols == 0:
            raise ValueError("cost grid smaller than one coarse cell")
        blocks = arr[:rows, :cols].reshape(rows // self.factor, self.factor,
                                           cols // self.factor, self.factor)
        self.occupied = (blocks >= int(p["occ_thresh"])).any(axis=(1, 3))
        known = (blocks >= 0).any(axis=(1, 3))
        self.unknown = ~known
        self.free = known & ~self.occupied
        self.res_m = self.resolution * self.factor
        self.shape = self.free.shape

    def cell(self, x, y):
        """World point -> (row, col), or None outside the grid."""
        col = int(math.floor((float(x) - self.origin_x) / self.res_m))
        row = int(math.floor((float(y) - self.origin_y) / self.res_m))
        if 0 <= row < self.shape[0] and 0 <= col < self.shape[1]:
            return row, col
        return None

    def xy(self, row, col):
        """Cell centre in world coordinates."""
        x = self.origin_x + (col + 0.5) * self.res_m
        y = self.origin_y + (row + 0.5) * self.res_m
        return (x, y)

    def passable(self, row, col):
        return not bool(self.occupied[row, col])

    def nearest_passable(self, row, col, radius=3):
        """Snap a cell to the closest passable one inside a small window (robot on a boundary cell)."""
        if not bool(self.occupied[row, col]):
            return row, col
        best, best_d = None, None
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                r, c = row + dr, col + dc
                if not (0 <= r < self.shape[0] and 0 <= c < self.shape[1]):
                    continue
                if self.occupied[r, c]:
                    continue
                d = dr * dr + dc * dc
                if best_d is None or d < best_d:
                    best, best_d = (r, c), d
        return best


def _step_costs():
    """8-connected neighbour offsets with their edge cost multiplier."""
    return [
        (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
    ]


def distance_field(cg, start_xy, unknown_cost=None, blocked_unknown=False, parents=False):
    """Dijkstra on the coarse grid. Returns the cost array (inf where unreachable).

    parents=True returns (dist, parent) as well, where parent holds the index of the reverse step of the
    cheapest path into a cell (-1 for the start and for unreachable cells); trace_path turns that into a
    polyline, which is what the BEV draws as the full planned route.
    """
    p = cg.params
    kappa = float(p["unknown_cost"] if unknown_cost is None else unknown_cost)
    # float64: a float32 field truncates the popped cost and d > dist[r, c] then rejects the entry as stale,
    # which silently drops whole regions behind an obstacle.
    dist = np.full(cg.shape, np.inf, dtype=np.float64)
    rc = cg.cell(*start_xy[:2])
    if rc is None:
        return dist
    rc = cg.nearest_passable(*rc)
    if rc is None:
        return dist
    if blocked_unknown and bool(cg.unknown[rc]):
        return dist
    rows, cols = cg.shape
    dist[rc] = 0.0
    parent = np.full(cg.shape, -1, dtype=np.int8) if parents else None
    heap = [(0.0, rc[0], rc[1])]
    steps = _step_costs()
    occupied, unknown = cg.occupied, cg.unknown
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c] + 1e-9:
            continue
        for index, (dr, dc, mult) in enumerate(steps):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols) or occupied[nr, nc]:
                continue
            if blocked_unknown and unknown[nr, nc]:
                continue
            step = cg.res_m * mult
            if unknown[nr, nc]:
                # entering an unobserved cell is uncertain: pay kappa for the risk of a detour
                step *= kappa
            nd = d + step
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                if parent is not None:
                    parent[nr, nc] = index
                heapq.heappush(heap, (nd, nr, nc))
    return (dist, parent) if parents else dist


def trace_path(cg, parent, dist, xy):
    """Polyline (world points) of the cheapest path that ended at `xy`, from its start to `xy`."""
    rc = cg.cell(*xy[:2])
    if rc is None:
        return []
    rc = cg.nearest_passable(*rc)
    if rc is None or not math.isfinite(float(dist[rc])):
        return []
    steps = _step_costs()
    cells = [rc]
    current = rc
    guard = int(dist.size) + 4
    while parent[current] >= 0 and guard > 0:
        dr, dc, _ = steps[int(parent[current])]
        current = (current[0] - dr, current[1] - dc)
        cells.append(current)
        guard -= 1
    cells.reverse()
    return [[round(x, 2), round(y, 2)] for x, y in (cg.xy(r, c) for r, c in cells)]


def cell_cost(dist, cg, xy):
    """Cost at a world point; inf when outside the grid or unreachable."""
    rc = cg.cell(*xy[:2])
    if rc is None:
        return math.inf
    value = float(dist[rc])
    return value


def _at(cg, dist, xy):
    rc = cg.cell(*xy[:2])
    if rc is None:
        return None
    rc = cg.nearest_passable(*rc)
    if rc is None:
        return None
    value = float(dist[rc])
    return None if not math.isfinite(value) else value


VIEW_SOURCES = frozenset({"anchor"})        # candidates that reveal no unknown space of their own


def belief_elements(candidates, where, lifecycle):
    """Element masses and per-candidate covers for ElementCover, from a WhereBelief (duck-typed).

    Elements: "i:<key>" carrier instance (mass P_t, d = alpha * pd(distance) for a visible carrier),
              "r:<room>" room residual (mass of the room residual, d = the room coverage of being there),
              "f:<id>"   unexplored space behind one frontier (the unexplored mass split by geometric gain:
                         this is the decision layer, S itself stays free of geometry; d = alpha).
    Returns (mass, cover_of) where cover_of(candidate) -> (view_key, {element: d}).
    """
    from hylr_belief import detection_probability, lifecycle_params
    lp = lifecycle_params(lifecycle)
    alpha = float(lp["alpha_detect"])
    room_d = float(lp["room_coverage_region"] if getattr(where, "region_mode", False)
                   else lp["room_coverage_residual"])
    cell, hdeg = float(lp["view_cell_m"]), float(lp["view_heading_deg"])
    mass = {f"i:{k}": float(v) for k, v in (getattr(where, "post_instance", {}) or {}).items() if v > 0}
    mass.update({f"r:{k}": float(v) for k, v in (getattr(where, "post_room", {}) or {}).items() if v > 0})
    frontiers = [c for c in candidates or [] if c.get("source") not in VIEW_SOURCES]
    g_total = sum(max(0.0, float(c.get("geo_gain_bits") or 0.0)) for c in frontiers)
    unexplored = float(getattr(where, "unexplored", 0.0) or 0.0)
    for c in frontiers:
        g = max(0.0, float(c.get("geo_gain_bits") or 0.0))
        if g_total > 1e-9 and g > 0.0:
            mass[f"f:{c.get('id')}"] = unexplored * g / g_total

    def cover_of(c):
        vp = c.get("viewpoint") or (0.0, 0.0)
        yaw = c.get("best_yaw")
        view_key = (round(float(vp[0]) / cell), round(float(vp[1]) / cell),
                    round(math.degrees(float(yaw)) / hdeg) if yaw is not None else "scan")
        cover = {}
        for row in c.get("visible_objects") or []:
            carrier = row.get("carrier")
            if not carrier or row.get("in_view") is False:     # fov: outside the chosen heading
                continue
            inst = where.instance_of(row, carrier) if hasattr(where, "instance_of") else None
            if inst is None:
                continue
            d = alpha * detection_probability(row.get("distance_m"), lp)
            key = f"i:{inst['key']}"
            cover[key] = max(cover.get(key, 0.0), d)
        if c.get("room_id"):
            cover[f"r:{c['room_id']}"] = room_d
        if c.get("source") not in VIEW_SOURCES:
            cover[f"f:{c.get('id')}"] = alpha
        return view_key, cover

    return mass, cover_of


def plan_route(candidates, cg, start_xy, params=None, p_of=None, cover_of=None, mass=None):
    """Order the candidate vertices by expected detection cost (RPT*).

    candidates: dicts with "id", "viewpoint", "reachable", "sem_gain".
    p_of: optional callable(candidate) -> probability of detecting the target there.
    Returns {"order": [ids], "xi": [floats], "first": id | None, "per_first": {id: xi},
             "unknown_frac": {id: frac}, "distances": [m], "vertices": n}.
    """
    p = route_params(params)
    limit = int(p["max_vertices"])
    pool = []
    seen = set()
    for c in candidates or []:
        vp = c.get("viewpoint") or []
        if len(vp) < 2 or c.get("reachable") is False:
            continue
        key = (round(float(vp[0]), 1), round(float(vp[1]), 1))
        if key in seen:
            continue
        seen.add(key)
        pool.append(c)
    if not pool:
        return {"order": [], "xi": [], "first": None, "per_first": {}, "unknown_frac": {},
                "distances": [], "vertices": 0, "path": [], "waypoints": []}

    start, start_parent = distance_field(cg, start_xy, parents=True)
    scored = []
    for c in pool:
        d0 = _at(cg, start, c["viewpoint"])
        if d0 is None:
            continue
        scored.append((d0, c))
    if not scored:
        return {"order": [], "xi": [], "first": None, "per_first": {}, "unknown_frac": {},
                "distances": [], "vertices": 0, "path": [], "waypoints": []}
    # 2026-12-10 WangZX: keep the K best by utility (geometric + semantic, distance-discounted); distance only
    # breaks ties. The K nearest used to drop a far frontier that reveals a whole room.
    scored.sort(key=lambda item: (-float(item[1].get("utility", 0.0) or 0.0), item[0]))
    scored = scored[:limit]
    ids = [str(c["id"]) for _, c in scored]
    d0 = [d for d, _ in scored]
    prob = []
    for _, c in scored:
        value = p_of(c) if p_of is not None else float(c.get("sem_gain", 0.0) or 0.0)
        prob.append(min(0.95, max(0.02, float(value))))
    # 2026-12-14 WangZX: element model (ElementCover) when the caller supplies covers and masses
    elements = None
    if cover_of is not None and mass is not None:
        elements = ElementCover(mass, [cover_of(c) for _, c in scored])
        prob = [elements.p(i) for i in range(len(scored))]

    # pairwise geodesic costs between the kept vertices (K Dijkstra runs on the coarse grid), kept with their
    # parent arrays so the planned order can be drawn as one continuous route in the BEV
    pairs = [distance_field(cg, c["viewpoint"], parents=True) for _, c in scored]
    fields = [pair[0] for pair in pairs]
    k = len(scored)
    cost = [[math.inf] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            if i == j:
                cost[i][j] = 0.0
                continue
            value = _at(cg, fields[i], scored[j][1]["viewpoint"])
            cost[i][j] = math.inf if value is None else value

    # unknown fraction of the first leg (how much of it runs through unobserved space)
    known = distance_field(cg, start_xy, unknown_cost=1.0, blocked_unknown=True)
    unknown_frac = {}
    for idx, (_, c) in enumerate(scored):
        full = d0[idx]
        straight = _at(cg, known, c["viewpoint"])
        if full <= 1e-6:
            unknown_frac[ids[idx]] = 0.0
        elif straight is None:
            unknown_frac[ids[idx]] = 1.0
        else:
            unknown_frac[ids[idx]] = round(max(0.0, min(1.0, 1.0 - straight / full)), 3)

    per_first = {}
    order_of = {}
    for first in range(k):
        xi, order = _expected_cost(prob, cost, d0, first, q_fn=elements.q if elements is not None else None)
        per_first[ids[first]] = xi
        order_of[ids[first]] = [ids[i] for i in order]
    if not per_first:
        return {"order": [], "xi": [], "first": None, "per_first": {}, "unknown_frac": {},
                "distances": [], "vertices": 0, "path": [], "waypoints": []}
    ranked = sorted(per_first, key=lambda vid: per_first[vid])
    order = order_of[ranked[0]]
    index = {str(c["id"]): i for i, (_, c) in enumerate(scored)}
    waypoints = [[round(float(scored[index[cid]][1]["viewpoint"][0]), 2),
                  round(float(scored[index[cid]][1]["viewpoint"][1]), 2)] for cid in order]
    # one polyline through the whole order: robot -> v1 from the start field, then each leg from the field of its
    # own start vertex (the router's own cost model, not the executor's)
    path = trace_path(cg, start_parent, start, waypoints[0]) if waypoints else []
    for a, b in zip(order, order[1:]):
        leg_field, leg_parent = pairs[index[a]]
        leg = trace_path(cg, leg_parent, leg_field, scored[index[b]][1]["viewpoint"])
        path.extend(leg[1:] if path and leg else leg)
    return {"order": order, "xi": [round(per_first[v], 3) for v in ranked],
            "first": ranked[0], "per_first": {v: round(per_first[v], 3) for v in ranked},
            "unknown_frac": unknown_frac, "distances": [round(d, 2) for d in d0],
            "vertices": k, "path": path, "waypoints": waypoints,
            "p": {ids[i]: round(prob[i], 4) for i in range(k)},
            "p_model": "elements" if elements is not None else "independent"}


def _expected_cost(prob, cost, d0, first, q_fn=None):
    """Best order starting at `first` and its expected cost xi = d0[first] + sum_k q_k * c_k.

    q_fn(indices) -> remaining probability after visiting that set (ElementCover.q); None = independent
    vertices, q = prod(1 - p_i).
    """
    k = len(prob)
    if k == 1:
        return d0[first], [first]
    others = [i for i in range(k) if i != first]
    n = len(others)
    full = (1 << n) - 1
    memo = {}
    pick = {}

    def q_of(mask):
        if q_fn is not None:
            return q_fn([first] + [idx for bit, idx in enumerate(others) if mask & (1 << bit)])
        value = 1.0 - prob[first]
        for bit, idx in enumerate(others):
            if mask & (1 << bit):
                value *= (1.0 - prob[idx])
        return value

    def best(mask, last):
        """Cheapest cost of a path that started at `first`, visited `mask` (others) and ends at `last`."""
        key = (mask, last)
        if key in memo:
            return memo[key]
        if mask == 0:
            memo[key] = d0[first] if last == first else math.inf
            return memo[key]
        if last == first:
            memo[key] = math.inf
            return math.inf
        prev_mask = mask & ~(1 << others.index(last))
        # iterate every possible predecessor of `last` inside prev_mask (or the start vertex)
        value = math.inf
        arg = None
        q = q_of(prev_mask)
        candidate_prev = [first] + [idx for bit, idx in enumerate(others) if prev_mask & (1 << bit)]
        for prev in candidate_prev:
            sub = best(prev_mask, prev)
            if not math.isfinite(sub):
                continue
            step = sub + q * cost[prev][last]
            if step < value:
                value, arg = step, prev
        memo[key] = value
        if arg is not None:
            pick[key] = arg
        return value

    best_xi, best_last = math.inf, None
    for last in others:
        value = best(full, last)
        if value < best_xi:
            best_xi, best_last = value, last
    if best_last is None:
        return math.inf, [first]
    order = [best_last]
    mask, last = full, best_last
    while True:
        prev = pick.get((mask, last))
        if prev is None or prev == first:
            break
        order.append(prev)
        mask &= ~(1 << others.index(last))
        last = prev
    order.append(first)
    order.reverse()
    return best_xi, order



def anchor_viewpoints(cg, anchor_xy, params=None, headings=12):
    """Passable coarse cells at the stand-off distance around one carrier, ordered by distance to it."""
    p = route_params(params)
    radius = float(p["anchor_view_m"])
    out = []
    for k in range(int(headings)):
        angle = 2.0 * math.pi * k / max(1, int(headings))
        x = float(anchor_xy[0]) + radius * math.cos(angle)
        y = float(anchor_xy[1]) + radius * math.sin(angle)
        rc = cg.cell(x, y)
        if rc is None:
            continue
        rc = cg.nearest_passable(*rc)
        if rc is None:
            continue
        x, y = cg.xy(*rc)
        out.append((round(x, 2), round(y, 2)))
    seen = set()
    unique = []
    for point in out:
        if point in seen:
            continue
        seen.add(point)
        unique.append(point)
    return unique


def should_switch(current_xi, best_xi, hysteresis=0.9):
    """Hysteresis on the expected route cost: switch only for a material improvement."""
    if best_xi is None:
        return False
    if current_xi is None:
        return True
    if not math.isfinite(current_xi):
        return True
    if not math.isfinite(best_xi):
        return False
    return float(best_xi) <= float(hysteresis) * float(current_xi)
