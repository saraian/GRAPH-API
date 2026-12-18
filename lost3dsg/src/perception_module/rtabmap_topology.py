"""Small route planner over RTAB-Map's optimized pose graph.

Only sequential/merged-neighbor constraints are treated as traversable edges.
Loop-closure constraints improve localization but are not assumed to be safe
motion corridors (a spatially close loop can be across a wall).
"""

import heapq
import math


TRAVERSABLE_LINK_TYPES = {0, 6}  # RTAB-Map kNeighbor, kNeighborMerged


def snapshot_from_msg(msg):
    poses = {}
    for node_id, pose in zip(msg.poses_id, msg.poses):
        node_id = int(node_id)
        if node_id <= 0:
            continue
        p = pose.position
        poses[node_id] = (float(p.x), float(p.y))

    links = []
    for link in msg.links:
        if int(link.type) not in TRAVERSABLE_LINK_TYPES:
            continue
        a, b = int(link.from_id), int(link.to_id)
        if a in poses and b in poses and a != b:
            links.append((a, b))
    return {"poses": poses, "links": links}


def route(graph, start_xy, goal_xy, start_snap_m=1.0, goal_snap_m=0.8):
    """Return graph-node waypoints to a nearby goal node, or None if disconnected.

    The final frontier is appended only when close to a graph node. Otherwise the
    last node is a staging point and the caller must mark the route partial so it
    can scan/update the map before trying the frontier again.
    """
    poses = (graph or {}).get("poses") or {}
    links = (graph or {}).get("links") or []
    if not poses or not links:
        return None

    def nearest(point):
        node_id, xy = min(poses.items(), key=lambda item: math.dist(item[1], point))
        return node_id, math.dist(xy, point)

    start_id, start_gap = nearest(start_xy)
    goal_id, goal_gap = nearest(goal_xy)
    if start_gap > float(start_snap_m) or goal_gap > max(float(goal_snap_m), float(start_snap_m)):
        return None

    adj = {node_id: {} for node_id in poses}
    for a, b in links:
        d = math.dist(poses[a], poses[b])
        if d <= 1e-4:
            continue
        adj[a][b] = min(adj[a].get(b, math.inf), d)
        adj[b][a] = min(adj[b].get(a, math.inf), d)

    costs = {start_id: 0.0}
    prev = {}
    queue = [(0.0, start_id)]
    while queue:
        cost, node_id = heapq.heappop(queue)
        if cost != costs.get(node_id):
            continue
        if node_id == goal_id:
            break
        for nxt, edge_cost in adj[node_id].items():
            new_cost = cost + edge_cost
            if new_cost < costs.get(nxt, math.inf):
                costs[nxt] = new_cost
                prev[nxt] = node_id
                heapq.heappush(queue, (new_cost, nxt))
    if goal_id not in costs:
        return None

    ids = [goal_id]
    while ids[-1] != start_id:
        ids.append(prev[ids[-1]])
    ids.reverse()
    partial = goal_gap > float(goal_snap_m)
    points = [poses[node_id] for node_id in ids[1:]]
    if not points:
        points = [poses[goal_id]]
    if not partial:
        points.append((float(goal_xy[0]), float(goal_xy[1])))
    # Consecutive graph nodes can coincide after graph optimization.
    compact = []
    for point in points:
        if not compact or math.dist(compact[-1], point) > 0.05:
            compact.append(point)
    if not compact:
        compact = [poses[goal_id]]
    length = math.dist(start_xy, compact[0]) + sum(
        math.dist(a, b) for a, b in zip(compact, compact[1:]))
    return {"points": [[round(x, 3), round(y, 3)] for x, y in compact],
            "length_m": length, "partial": partial, "start_gap_m": start_gap,
            "goal_gap_m": goal_gap, "node_count": len(ids)}


def next_viewpoint(graph, start_xy, visited_xy=(), start_snap_m=1.0,
                   min_separation_m=0.8):
    """Pick a connected, previously unscanned pose-graph node for a fallback sweep."""
    poses = (graph or {}).get("poses") or {}
    links = (graph or {}).get("links") or []
    if not poses or not links:
        return None
    # *****
    # Date: 2026-12-18
    # Editor: WangZX
    # Remark: start_gap is the distance to the nearest pose. It used to be that pose's (x, y) tuple, so the
    #         comparison raised TypeError whenever this pose-graph fallback was reached (no frontier, no sampled
    #         viewpoint): info gain failed on every tick and the robot stood still (hm3d_00847 ep 3040).
    # *****
    start_id, start_pose = min(poses.items(), key=lambda item: math.dist(item[1], start_xy))
    start_gap = math.dist(start_pose, start_xy)
    if start_gap > float(start_snap_m):
        return None

    adj = {node_id: {} for node_id in poses}
    for a, b in links:
        if a not in poses or b not in poses or a == b:
            continue
        edge_cost = math.dist(poses[a], poses[b])
        if edge_cost <= 1e-4:
            continue
        adj[a][b] = min(adj[a].get(b, math.inf), edge_cost)
        adj[b][a] = min(adj[b].get(a, math.inf), edge_cost)

    costs = {start_id: 0.0}
    queue = [(0.0, start_id)]
    while queue:
        cost, node_id = heapq.heappop(queue)
        if cost != costs.get(node_id):
            continue
        for nxt, edge_cost in adj[node_id].items():
            new_cost = cost + edge_cost
            if new_cost < costs.get(nxt, math.inf):
                costs[nxt] = new_cost
                heapq.heappush(queue, (new_cost, nxt))

    visited = [tuple(map(float, p[:2])) for p in (visited_xy or []) if len(p) >= 2]
    candidates = []
    for node_id, path_cost in costs.items():
        point = poses[node_id]
        from_robot = math.dist(point, start_xy)
        if from_robot < 0.45:
            continue
        novelty = min((math.dist(point, old) for old in visited), default=2.0)
        if novelty < float(min_separation_m):
            continue
        # Prefer less recently observed regions while avoiding a needlessly long transit.
        score = novelty - 0.12 * path_cost
        candidates.append((score, -path_cost, node_id, point, novelty, path_cost))
    if not candidates:
        return None
    _, _, node_id, point, novelty, path_cost = max(candidates)
    return {"node_id": int(node_id), "point": point, "novelty_m": novelty,
            "path_m": path_cost}


def viewpoint_candidates(graph, start_xy, start_snap_m=1.0,
                         min_separation_m=0.8, max_candidates=12):
    """Return reachable, spatially distinct pose-graph viewpoints for gain scoring."""
    poses = (graph or {}).get("poses") or {}
    links = (graph or {}).get("links") or []
    if not poses or not links:
        return []
    # *****
    # Date: 2026-12-18
    # Editor: WangZX
    # Remark: start_gap is the distance to the nearest pose. It used to be that pose's (x, y) tuple, so the
    #         comparison raised TypeError whenever this pose-graph fallback was reached (no frontier, no sampled
    #         viewpoint): info gain failed on every tick and the robot stood still (hm3d_00847 ep 3040).
    # *****
    start_id, start_pose = min(poses.items(), key=lambda item: math.dist(item[1], start_xy))
    start_gap = math.dist(start_pose, start_xy)
    if start_gap > float(start_snap_m):
        return []
    adj = {node_id: {} for node_id in poses}
    for a, b in links:
        if a not in poses or b not in poses or a == b:
            continue
        distance = math.dist(poses[a], poses[b])
        if distance > 1e-4:
            adj[a][b] = min(adj[a].get(b, math.inf), distance)
            adj[b][a] = min(adj[b].get(a, math.inf), distance)
    costs, queue = {start_id: 0.0}, [(0.0, start_id)]
    while queue:
        cost, node_id = heapq.heappop(queue)
        if cost != costs.get(node_id):
            continue
        for nxt, edge_cost in adj[node_id].items():
            new_cost = cost + edge_cost
            if new_cost < costs.get(nxt, math.inf):
                costs[nxt] = new_cost
                heapq.heappush(queue, (new_cost, nxt))
    ranked = sorted(((cost, node_id, poses[node_id]) for node_id, cost in costs.items()),
                    key=lambda row: (row[0], row[1]))
    selected = []
    for path_cost, node_id, point in ranked:
        if math.dist(point, start_xy) < float(min_separation_m):
            continue
        if any(math.dist(point, row["viewpoint"]) < float(min_separation_m)
               for row in selected):
            continue
        selected.append({"id": 100000 + int(node_id), "node_id": int(node_id),
                         "viewpoint": [float(point[0]), float(point[1])],
                         "reachable": True, "path_dist_m": float(path_cost),
                         "source": "pose_graph_view"})
        if len(selected) >= max(1, int(max_candidates)):
            break
    return selected
