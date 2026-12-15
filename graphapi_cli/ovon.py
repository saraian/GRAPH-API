"""Read HM3D-OVON episodes and score GRAPH-API ObjectNav runs."""

import gzip
import json
import math
from pathlib import Path
import re


MAX_ACTIONS = 500
FORWARD_STEP_M = 0.25
TURN_STEP_DEG = 30
SUCCESS_DISTANCE_M = 0.25
COMPARISON_BASELINES = {
    "dagger": "DAgRL",
    "vlfm": "VLFM",
    "dagrl-od": "DAgRL+OD",
}
DAGRL_OD_UPDATED = Path("dagrl-od/updated")
DAGRL_OD_DEPTH_MATCHED = DAGRL_OD_UPDATED / "depth-0.5-5"
DAGRL_OD_OUTPUTS = (DAGRL_OD_DEPTH_MATCHED, DAGRL_OD_UPDATED, Path("dagrl-od"))
_BUNDLE_TIMESTAMP = re.compile(r"([0-9]{8}_[0-9]{6})_(?:[a-f0-9]+_([0-9]{9})_)?")


def _vector(values, size):
    if len(values) != size or not all(math.isfinite(value) for value in values):
        raise ValueError(f"expected {size} finite coordinates")
    return values


def load_episode(path, episode_id):
    episode_id = str(episode_id)
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            data = json.load(stream)
        matches = [row for row in data["episodes"] if str(row["episode_id"]) == episode_id]
        if len(matches) != 1:
            raise ValueError(f"expected one match for episode {episode_id!r}, found {len(matches)}; "
                             "use the scene JSON.gz from the split's content directory")
        row = matches[0]
        mesh = Path(row["scene_id"])
        match = re.fullmatch(r"([0-9]{5})-([A-Za-z0-9]+)", mesh.parent.name)
        if not match or mesh.name != f"{match[2]}.basis.glb":
            raise ValueError(f"invalid HM3D scene path {row['scene_id']!r}")
        category = row["object_category"]
        if not isinstance(category, str) or not category.strip():
            raise ValueError("missing object category")
        position = _vector(row["start_position"], 3)
        rotation = _vector(row["start_rotation"], 4)
        norm = math.hypot(*rotation)
        if not math.isclose(norm, 1.0, abs_tol=1e-4):
            raise ValueError("start_rotation is not a unit quaternion")
        groups = data.get("goals_by_category", {})
        goals = list(row.get("goals") or groups[f"{mesh.name}_{category}"])
        for child in row.get("children_object_categories") or ():
            goals.extend(groups.get(f"{mesh.name}_{child}", ()))
        viewpoints = [
            _vector(viewpoint["agent_state"]["position"], 3)
            for goal in goals for viewpoint in goal["view_points"]
        ]
        if not viewpoints:
            raise ValueError("episode has no goal viewpoints")
        objects, views = [], []
        for goal in goals:
            if goal.get("position") is None:
                continue
            centre = _vector(goal["position"], 3)
            same_floor = [vp["agent_state"]["position"] for vp in goal["view_points"]
                          if abs(vp["agent_state"]["position"][1] - position[1]) <= 0.5]
            if same_floor:
                objects.append(centre)
                views.append(min(same_floor, key=lambda point: math.dist(centre, point)))
    except (OSError, EOFError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return {
        "source": str(path), "episode_id": episode_id, "scene": f"hm3d_{match[1]}",
        "scene_id": row["scene_id"], "target": category, "start_position": position,
        "start_rotation": [value / norm for value in rotation], "viewpoints": viewpoints,
        "ground_truth": {"category": category, "objects": objects, "views": views},
    }


def score_episode(episode, start_distance, final_distance, path_length, actions, termination):
    stopped = termination == "stop"
    success = stopped and final_distance < SUCCESS_DISTANCE_M
    return {
        "protocol": "graphapi_ovon_primitive",
        **{key: episode[key] for key in ("source", "episode_id", "scene", "scene_id", "target",
                                         "start_position", "start_rotation")},
        "termination": termination, "stop_called": stopped, "actions": actions,
        "action_budget": MAX_ACTIONS, "forward_step_m": FORWARD_STEP_M,
        "turn_step_deg": TURN_STEP_DEG,
        "success_distance_m": SUCCESS_DISTANCE_M,
        "success": int(success),
        "spl": (start_distance / max(path_length, start_distance)
                if success and max(path_length, start_distance) > 0 else float(success)),
        "shortest_path_m": start_distance,
        "distance_to_goal_m": final_distance if math.isfinite(final_distance) else None,
        "path_length_m": path_length,
    }


def metrics_by_recency(results):
    runs = []
    for path in results.glob("*/ovon_metrics.json"):
        bundle = path.parent
        stamp = _BUNDLE_TIMESTAMP.match(bundle.name)
        if stamp and not bundle.is_symlink() and path.is_file():
            timestamp, nanoseconds = stamp.groups()
            runs.append((timestamp, nanoseconds or "", bundle.name, path))
    runs.sort(reverse=True)
    return [path for _, _, _, path in runs]


def latest_metrics(results, count):
    if count < 1:
        raise ValueError("OVON run count must be a positive integer")
    runs = metrics_by_recency(results)
    if len(runs) < count:
        raise ValueError(f"requested {count} OVON runs, but found {len(runs)} with metrics in {results}")
    return runs[:count]


def _read_json_if_available(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _trajectory(points):
    route = []
    for point in points:
        try:
            point = [round(value, 3) for value in _vector(point, 3)]
        except (TypeError, ValueError):
            continue
        if not route or route[-1] != point:
            route.append(point)
    return route


def comparison_paths(results, episode):
    """Collect recorded routes for the same split, scene and episode for the BEV."""
    source = Path(episode["source"])
    split = source.parent.parent.name
    identity = (Path(episode["scene_id"]).parent.name, str(episode["episode_id"]), episode["target"])
    routes = []
    comparison_root = results / "ovon-comparison"
    comparison = comparison_root / split
    manifest = _read_json_if_available(comparison / "manifest.json")
    standard = [comparison, comparison / "matched"] if isinstance(manifest, dict) and manifest.get("split") == split else []
    recent = sorted((comparison_root / "recent" / split).glob("*"))
    if not standard and not recent:
        return routes
    for method, label in COMPARISON_BASELINES.items():
        outputs = [batch / method for batch in standard]
        if method == "dagger":
            outputs.extend(batch / "dagrl" for batch in standard)
        if method == "dagrl-od":
            updated = [base / version for version in DAGRL_OD_OUTPUTS[:-1]
                       for base in recent + standard]
            outputs = [output for output in updated if (output / "episodes.json").is_file()] + outputs
        else:
            outputs = [batch / method for batch in recent] + outputs
        trace = Path("trajectories") / identity[0] / f"{identity[1]}.json"
        files = [output / name for name in (trace, "episodes.json") for output in outputs]
        points = _comparison_trajectory(files, identity, split)
        if points:
            routes.append({"id": method, "label": label, "points": points})
    return routes


def comparison_paths_for_bundle(bundle):
    """Resolve routes for saved runs that predate the BEV trajectory export."""
    for name in ("ovon_episode.json", "ovon_metrics.json"):
        episode = _read_json_if_available(bundle / name)
        if isinstance(episode, dict) and all(episode.get(key) for key in ("source", "scene_id", "episode_id", "target")):
            return comparison_paths(bundle.parent, episode)
    return []


def _comparison_trajectory(files, identity, split):
    for path in files:
        rows = _read_json_if_available(path)
        if isinstance(rows, dict):
            rows = [rows] if "scene_id" in rows else rows.values()
        elif not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            key = (Path(row.get("scene_id") or "").parent.name, str(row.get("episode_id")), row.get("target"))
            if key != identity or row.get("split", split) != split:
                continue
            raw = row.get("trajectory_ros")
            points = _trajectory(raw) if isinstance(raw, list) else []
            if points:
                return points
    return []


def summarize(paths, *, allow_repeated_episodes=False):
    scores = [json.loads(path.read_text()) for path in paths]
    ids = set()
    for score in scores:
        if score["protocol"] != "graphapi_ovon_primitive":
            raise ValueError("expected GRAPH-API OVON metrics")
        if allow_repeated_episodes:
            continue
        identity = (Path(score["source"]).parent.parent.name, score["scene_id"], score["episode_id"])
        if identity in ids:
            raise ValueError(f"duplicate episode {identity}; summarize one experiment at a time")
        ids.add(identity)
    return {
        "episodes": len(scores),
        "success_rate": sum(score["success"] for score in scores) / len(scores),
        "spl": sum(score["spl"] for score in scores) / len(scores),
        "wall_timeouts": sum(score["termination"] == "wall_timeout" for score in scores),
    }
