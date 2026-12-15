"""OVON benchmark episodes as runs of this pipeline, and the OVON metrics that score them.

The benchmark (naokiyokoyama/ovon) is a habitat-lab training/eval framework, so its runner cannot
drive this stack. What transfers is the part that makes a number comparable: the episode files
(where an episode starts, what it asks for, where its goal is) and the metric definitions from
habitat-lab v0.2.3 (habitat/tasks/nav/nav.py):

    success  = 1 iff distance_to_goal < success_distance        (objectnav default 1.0 m)
    spl      = success * d0 / max(d0, travelled)
    soft_spl = max(0, 1 - dt / d0) * d0 / max(d0, travelled)

`d0` comes from the episode's own `info.geodesic_distance` when the file carries it, because that
is the number habitat divides by; `dt` and `travelled` are computed here from the run's poses.
`travelled` is the sum of Euclidean steps, exactly as habitat accumulates it, and `dt` is the
Euclidean distance to the nearest goal point -- habitat uses a geodesic for that one, so a goal
behind a wall reads closer here. Every result records `d0_source` and `distance=euclidean` so a
reader knows which number they are looking at.

HOW THE FILES ARE LAID OUT (nyokoyama/hm3d_ovon):
    hm3d/val_seen/content/<scene>.json.gz      the episodes, per scene
    hm3d/val_seen/val_seen.json.gz             the split index: goals_by_category, episodes EMPTY
    hm3d/val_unseen/...                        the same for val_unseen

An episode's `goals` list is empty in these files: the goals are deduplicated into the file's
`goals_by_category`, keyed "<scene>.basis.glb_<category>", and resolved here.
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

# habitat's objectnav task default. An episode may override it in `info.success_distance`.
DEFAULT_SUCCESS_DISTANCE_M = 1.0
# The splits that use this machine's HM3D v0.2 copy. `train` is 156 MB of episodes for scenes
# that are not on disk here, so it is never loaded unless it is named explicitly.
DEFAULT_SPLITS = ("val_seen", "val_unseen")


def _open(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(str(path), "rt")
    return open(str(path), "r")


def _read(path):
    with _open(path) as fh:
        return json.load(fh)


def _split_dirs(root, splits=None):
    """-> the split directories under an episodes root; val only unless told otherwise."""
    root = Path(root)
    # The CLI passes "val_seen,val_unseen"; iterating a string would split it into characters.
    names = splits.split(",") if isinstance(splits, str) else (splits or DEFAULT_SPLITS)
    wanted = [str(s).strip() for s in names if str(s).strip()]
    dirs = []
    for name in wanted:
        candidate = root / name if (root / name).is_dir() else root
        if candidate.is_dir():
            dirs.append(candidate)
    return dirs


def load_episodes(path, splits=None):
    """-> normalised episodes from a split file, a split directory, or the episodes root.

    A directory is read through its `content/` folder (one file per scene). A split index whose
    `episodes` list is empty is read the same way, from the `content/` beside it.
    """
    path = Path(path)
    if path.is_dir():
        out = []
        for directory in _split_dirs(path, splits):
            out.extend(_load_split_dir(directory))
        return out
    return _load_file(path)


def _load_split_dir(directory):
    directory = Path(directory)
    content = directory / "content"
    source = content if content.is_dir() else directory
    out = []
    for path in sorted(source.glob("*.json.gz")) + sorted(source.glob("*.json")):
        out.extend(_load_file(path))
    return out


def _load_file(path):
    doc = _read(path)
    episodes = doc.get("episodes") if isinstance(doc, dict) else doc
    goals_by_category = (doc.get("goals_by_category") or {}) if isinstance(doc, dict) else {}
    if not isinstance(episodes, list):
        raise ValueError(f"{path}: no episode list (expected {{'episodes': [...]}} or a list)")
    if not episodes:
        # The split index holds goals but no episodes; they live in content/ beside it.
        content = Path(path).parent / "content"
        if content.is_dir():
            return _load_split_dir(Path(path).parent)
        return []
    # 2026-12-15 WangZX: the per-scene content file and split, for the OVON protocol launch (--ovon-episodes)
    out = [normalise(ep, index, goals_by_category) for index, ep in enumerate(episodes)]
    for e in out:
        e["source"] = str(Path(path).resolve())
        e["split"] = Path(path).parent.parent.name if Path(path).parent.name == "content" else None
    return out


def scene_name(scene_id):
    """Habitat scene path -> this pipeline's --scene name.

    "hm3d/val//00877-4ok3usBNeis/4ok3usBNeis.basis.glb" -> "hm3d_00877", which run_sim.sh
    resolves under HM3D_ROOT (or its val/ train/ minival/ folders) by scene number.
    """
    text = str(scene_id or "").replace("\\", "/").rstrip("/")
    parts = text.split("/")
    stem = parts[-2] if parts[-1].endswith(".glb") and len(parts) > 1 else parts[-1]
    if stem.startswith("hm3d_"):
        return stem
    number = stem.split("-", 1)[0]
    if number.isdigit():
        return "hm3d_" + number
    raise ValueError(f"cannot derive an HM3D scene number from scene_id {scene_id!r}")


def _positions_from_goals(goals):
    """Every position that counts as the goal: the goal itself and its view points."""
    out = []
    for goal in goals or []:
        if not isinstance(goal, dict):
            continue
        position = goal.get("position")
        if isinstance(position, (list, tuple)) and len(position) >= 2:
            out.append([float(position[0]), float(position[1]),
                        float(position[2]) if len(position) > 2 else 0.0])
        for view_point in goal.get("view_points") or []:
            state = (view_point or {}).get("agent_state") or {}
            point = state.get("position") or view_point.get("position")
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                out.append([float(point[0]), float(point[1]),
                            float(point[2]) if len(point) > 2 else 0.0])
    return out


# *****
# Date: 2026-12-03
# Editor: WangZX
# Remark: The goal objects' own centres (no view points), habitat frame, each with `same_floor`: the object has a
#         view point (an agent position on the navmesh, so at floor level) within SAME_FLOOR_TOL_M of the start
#         height; an object without view points is judged by its centre, 0.5 m below to 2.5 m above the start.
#         Used for the same-floor episode filter and the BEV ground-truth overlay.
# *****
SAME_FLOOR_TOL_M = 0.5


def _goal_objects(ep, goals_by_category=None, start_y=None):
    goals = [g for g in (ep.get("goals") or []) if isinstance(g, dict)]
    if not goals:
        scene = Path(str(ep.get("scene_id") or "")).name
        category = str(ep.get("object_category") or "")
        goals = (goals_by_category or {}).get(f"{scene}_{category}") or []
    out = []
    for goal in goals:
        position = goal.get("position") if isinstance(goal, dict) else None
        if not (isinstance(position, (list, tuple)) and len(position) >= 3):
            continue
        same, views = None, []
        for view_point in goal.get("view_points") or []:
            state = (view_point or {}).get("agent_state") or {}
            point = state.get("position") or (view_point or {}).get("position")
            if isinstance(point, (list, tuple)) and len(point) >= 3:
                views.append([float(v) for v in point[:3]])
        if start_y is not None:
            same = (any(abs(v[1] - start_y) <= SAME_FLOOR_TOL_M for v in views) if views
                    else -SAME_FLOOR_TOL_M <= float(position[1]) - start_y <= 2.5)
        # 2026-12-03 WangZX: one view point (on the start's storey when there is one) for the BEV hover image
        near = [v for v in views if start_y is None or abs(v[1] - start_y) <= SAME_FLOOR_TOL_M] or views
        view = min(near, key=lambda v: math.dist(v, position[:3])) if near else None
        out.append({"position": [float(v) for v in position[:3]], "same_floor": same, "view": view})
    return out


def same_floor(episode):
    """True when at least one goal object of the episode is on the start's storey (see _goal_objects)."""
    return any(o.get("same_floor") for o in episode.get("goal_objects") or [])


def _goal_positions(ep, goals_by_category=None):
    goals = _positions_from_goals(ep.get("goals"))
    if goals:
        return goals
    # The deduplicated form: "<scene>.basis.glb_<category>" -> [goal, ...]
    scene = Path(str(ep.get("scene_id") or "")).name
    category = str(ep.get("object_category") or "")
    key = f"{scene}_{category}" if scene and category else ""
    if key and goals_by_category and key in goals_by_category:
        return _positions_from_goals(goals_by_category[key])
    return []


def _target_category(ep):
    if ep.get("object_category"):
        return str(ep["object_category"]).strip()
    for goal in ep.get("goals") or []:
        if isinstance(goal, dict) and goal.get("object_category"):
            return str(goal["object_category"]).strip()
    return ""


def normalise(ep, index=0, goals_by_category=None):
    """One raw episode -> the fields this pipeline and the metrics need."""
    goals = _goal_positions(ep, goals_by_category)
    start = ep.get("start_position") or ep.get("position")
    if not isinstance(start, (list, tuple)) or len(start) < 3:
        raise ValueError(f"episode {ep.get('episode_id', index)}: no start_position")
    info = ep.get("info") or {}
    distance = info.get("success_distance", ep.get("success_distance", DEFAULT_SUCCESS_DISTANCE_M))
    # habitat divides SPL by its own geodesic start-goal distance; keep it when the file has it.
    d0 = info.get("geodesic_distance")
    d0_source = "info.geodesic_distance"
    if not isinstance(d0, (int, float)):
        d0 = info.get("euclidean_distance")
        d0_source = "info.euclidean_distance"
    if not isinstance(d0, (int, float)):
        d0, d0_source = None, "computed"
    return {
        "episode_id": str(ep.get("episode_id") or f"episode_{index}"),
        "scene": scene_name(ep.get("scene_id")),
        "scene_id": ep.get("scene_id"),
        "start": [float(v) for v in start[:3]],
        "start_rotation": [float(v) for v in (ep.get("start_rotation") or [0.0, 0.0, 0.0, 1.0])],
        "target": _target_category(ep),
        "goals": goals,
        # 2026-12-03 WangZX: goal object centres + same-floor flag (episode filter, BEV display only)
        "goal_objects": _goal_objects(ep, goals_by_category, float(start[1])),
        "d0_hint": float(d0) if isinstance(d0, (int, float)) else None,
        "d0_source": d0_source,
        "success_distance": float(distance),
    }


def _distance(a, b):
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a[:3], b[:3])))


def _nearest(point, goals):
    if not goals:
        return None
    return min(_distance(point, goal) for goal in goals)


def travelled(points):
    """Sum of Euclidean steps, the same accumulation habitat's SPL uses."""
    total = 0.0
    for a, b in zip(points, points[1:]):
        total += _distance(a, b)
    return total


def score_episode(episode, poses, success_distance=None):
    """-> the OVON metrics for one run of one episode.

    `poses` is the run's path in habitat coordinates, oldest first (frame_poses.jsonl). The last
    pose decides success, exactly as habitat's measure reads the current state.
    """
    goals = episode.get("goals") or []
    limit = float(episode.get("success_distance") if success_distance is None else success_distance)
    path = travelled(poses)
    dt = _nearest(poses[-1], goals) if poses else None
    if dt is None:
        # No goal annotation: success and SPL are undefined, not zero. Saying so beats a 0 that
        # reads as a failed run.
        return {"success": None, "spl": None, "soft_spl": None, "dtg_m": None, "d0_m": None,
                "path_m": round(path, 3), "poses": len(poses),
                "reason": "episode has no goal position"}
    d0 = episode.get("d0_hint")
    source = episode.get("d0_source") or "computed"
    if not isinstance(d0, (int, float)):
        d0, source = _nearest(episode["start"], goals), "computed"
    success = 1.0 if dt < limit else 0.0
    denom = max(d0, path)
    spl = success * (d0 / denom) if denom > 0 else success
    soft = max(0.0, 1.0 - dt / d0) * (d0 / denom) if d0 > 0 and denom > 0 else 0.0
    return {"success": success, "spl": round(spl, 4), "soft_spl": round(soft, 4),
            "dtg_m": round(dt, 3), "d0_m": round(d0, 3), "d0_source": source,
            "path_m": round(path, 3), "poses": len(poses), "success_distance_m": limit}


def ros_to_habitat(x, y, z):
    """ROS map frame (z up) -> habitat frame (y up); the inverse of the feed's
    habitat_pose_to_ros, which maps habitat (hx, hy, hz) to ROS (-hz, -hx, hy)."""
    return [-float(y), float(z), -float(x)]


def read_poses(bundle):
    """-> [[x, y, z], ...] in HABITAT coordinates from a bundle's frame_poses.jsonl, oldest first.

    frame_poses.jsonl is written in the ROS map frame (z up), and its `z` is the CAMERA height;
    `base_z` is the floor the robot stands on. The episode's start and goals are habitat
    coordinates at floor level (view points are agent positions on the navmesh), so each pose is
    converted back and placed at base_z. Scoring the raw ROS numbers against habitat goals mixes
    two frames and gives distances that mean nothing.
    """
    path = Path(bundle) / "frame_poses.jsonl"
    poses = []
    if not path.is_file():
        return poses
    with path.open() as fh:
        for line in fh:
            try:
                row = json.loads(line)
                height = row.get("base_z", row["z"])
                poses.append(ros_to_habitat(row["x"], row["y"], height))
            except (ValueError, KeyError, TypeError):
                continue
    return poses


def schedule_for(episode, height=None, scan_deg=360.0, turn_step_deg=10.0):
    """-> a FEED_SCHEDULE document that walks this episode's start and returns to its goal.

    The schedule is ONE STOREY and the feed picks the storey nearest the spawn. This is the
    Building-mode route (a blind drive start -> goal with a full scan at each end), NOT how OVON
    measures ObjectNav: in ObjectNav mode the feed has no schedule at all and the exploration
    controller chooses where to go. Use it when the question is what the pipeline builds while
    driving a known route, not whether its policy finds the object.
    """
    if not episode["goals"]:
        raise ValueError(f"episode {episode['episode_id']}: no goal, nothing to drive to")
    goal = episode["goals"][0]
    start = episode["start"]
    level = float(height if height is not None else goal[1])
    trajectory = [
        {"xyz": [float(start[0]), level, float(start[2])], "scan_deg": scan_deg, "stop": 0, "leg": None},
        {"xyz": [float(goal[0]), level, float(goal[2])], "scan_deg": scan_deg, "stop": 1, "leg": None},
    ]
    return {
        "scene_id": episode["scene"],
        "episode_id": episode["episode_id"],
        "schedule": [{
            "height": level,
            "trajectory": trajectory,
            "scan_plan": {"mode": "stepped", "hold_frames": 1, "tilts_deg": [0.0],
                          "turn_step_deg": float(turn_step_deg)},
            "episode_target": episode["target"],
        }],
    }


def plan_for(episode):
    """-> the run plan: what the runner needs to start and to score this episode."""
    return {
        "episode_id": episode["episode_id"],
        "scene": episode["scene"],
        "target": episode["target"],
        "spawn": episode["start"],
        "spawn_rotation": episode["start_rotation"],
        "goals": episode["goals"],
        "d0_hint": episode.get("d0_hint"),
        "d0_source": episode.get("d0_source"),
        "success_distance": episode["success_distance"],
    }


def scenes_missing(episodes, hm3d_root):
    """-> sorted scene names no on-disk HM3D copy provides, and the scene directories present."""
    root = Path(hm3d_root)
    present = set()
    if root.is_dir():
        for split in (root, root / "val", root / "train", root / "minival"):
            if split.is_dir():
                present.update(p.name for p in split.iterdir() if p.is_dir())
    wanted = sorted({(e["scene"], str(e.get("scene_id") or "")) for e in episodes})
    missing = [(name, scene_id) for name, scene_id in wanted
               if not any(d.startswith(name.replace("hm3d_", "") + "-") for d in present)]
    return missing, present
