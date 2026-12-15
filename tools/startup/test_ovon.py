import ast
import gzip
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import pytest

from graphapi_cli.cli import main
from graphapi_cli.ovon import comparison_paths, comparison_paths_for_bundle, load_episode, score_episode, summarize
from tools.baselines import ovon_compare
from tools.baselines import ovon_object_detector
from tools.baselines.ovon_record import record_trajectories
from tools.baselines.run_ovon_vlfm import import_results


def test_ovon_reference_path_reuses_scoring_query_and_reaches_bev(tmp_path):
    root = Path(__file__).resolve().parents[2] / "lost3dsg"
    episode = {"episode_id": "12", "viewpoints": [[4, 0, 0], [1, 0, 1]]}
    scope = {
        "habitat_sim": SimpleNamespace(MultiGoalShortestPath=SimpleNamespace),
        "np": np, "json": json, "math": math, "OVON_EPISODE": episode, "STATS_DIR": tmp_path,
        "_active_output_dir": lambda: tmp_path,
    }
    for path, names in [
        (root / "test/habitat_feed_host.py", {"ovon_goal_path", "save_ovon_reference_path", "habitat_pose_to_ros"}),
        (root / "src/perception_module/graph_api_bridge.py",
         {"_attach_ovon_reference_path", "_attach_ovon_comparison_paths"}),
    ]:
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)

    def find_path(query):
        np.testing.assert_array_equal(query.requested_start, [0, 0, 0])
        np.testing.assert_array_equal(query.requested_ends, episode["viewpoints"])
        query.points = [[0, 0, 0], [1, 0, 0], [1, 0, 1]]
        query.geodesic_distance = 2.0
        return True

    payload = {}
    scope["_attach_ovon_reference_path"](payload)
    scope["_attach_ovon_comparison_paths"](payload)
    assert payload == {}
    path = scope["ovon_goal_path"](SimpleNamespace(find_path=find_path), [0, 0, 0])
    scope["save_ovon_reference_path"](path)
    scope["_attach_ovon_reference_path"](payload)
    assert payload["ovon_reference_path"] == {
        "episode_id": "12", "distance_m": 2.0, "points": [[0, 0, 0], [0, -1, 0], [-1, -1, 0]],
    }
    routes = [{"id": "dagger", "label": "DAgRL", "points": [[0, 0, 0], [0, -1, 0]]}]
    (tmp_path / "ovon_comparison_paths.json").write_text(json.dumps(routes))
    scope["_attach_ovon_comparison_paths"](payload)
    assert payload["ovon_comparison_paths"] == routes


def test_comparison_paths_match_split_scene_episode_and_target(tmp_path):
    source = "/data/val_unseen/content/4ok3usBNeis.json.gz"
    episode = {"source": source, "episode_id": "12", "target": "bench",
               "scene_id": "hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb"}
    comparison = tmp_path / "ovon-comparison" / "val_unseen"
    baseline = comparison / "dagrl" / "episodes.json"
    baseline.parent.mkdir(parents=True)
    (comparison / "manifest.json").write_text(json.dumps({"split": "val_unseen"}))
    baseline.write_text(json.dumps([
        dict(episode, split="val_seen", trajectory_ros=[[0, 0, 0], [1, 1, 0]]),
        dict(episode, scene_id="hm3d/val/00821-eF36g7L6Z9M/eF36g7L6Z9M.basis.glb",
             trajectory_ros=[[0, 0, 0], [1, 0, 0]]),
        dict(episode, trajectory_ros=[[0, 0, 0], [0.25, 0, 0]]),
    ]))
    routes = comparison_paths(tmp_path, episode)
    assert [(route["id"], route["label"], route["points"]) for route in routes] == [
        ("dagger", "DAgRL", [[0, 0, 0], [0.25, 0, 0]]),
    ]
    assert comparison_paths(tmp_path, dict(episode, episode_id="13")) == []
    historical_bundle = tmp_path / "historical-run"
    historical_bundle.mkdir()
    (historical_bundle / "ovon_metrics.json").write_text(json.dumps(episode))
    assert comparison_paths_for_bundle(historical_bundle) == routes
    (historical_bundle / "ovon_metrics.json").write_text(json.dumps(dict(episode, source=source.replace("val_unseen", "val_seen"))))
    assert comparison_paths_for_bundle(historical_bundle) == []


def test_dagrl_od_records_the_handoff_and_final_outcome(tmp_path, monkeypatch):
    decisions = iter((
        {"decision": "explore", "detections": 1},
        {"decision": "2", "detections": 1, "target_xy_episodic_m": [2, 1]},
        {"decision": "explore", "detections": 0},
        {"decision": "0", "detections": 1, "target_xy_episodic_m": [3, 1]},
        {"decision": "explore", "detections": 0},
    ))
    requests = []

    def request(socket, kind, **frame):
        requests.append((socket, kind, frame))
        return next(decisions)

    class Env:
        sim = SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=(1, 2, 3)))
        current_episode = SimpleNamespace(object_category="chair", episode_id="12",
                                          scene_id="hm3d/val/00877-scene/scene.basis.glb")
        task = SimpleNamespace(actions=("stop", "move_forward", "turn_left", "turn_right"))

        def reset(self):
            self.actions = []
            self.task.is_stop_called = self.episode_over = False
            return self.frame(0)

        def step(self, action):
            self.actions.append(action)
            self.task.is_stop_called = self.episode_over = action == "stop"
            return self.frame(len(self.actions))

        def frame(self, index):
            return dict(rgb=index, depth=index, gps=[index, 0], compass=index)

        def get_metrics(self):
            return {"success": 0, "spl": 0, "distance_to_goal": 4.5 - len(self.actions)}

    class Explorer:
        def act(self, observations, hidden, prev_actions, masks):
            return prev_actions[0]

    class Actions(list):
        def fill_(self, action):
            self[0] = action

    monkeypatch.setattr(ovon_object_detector, "request", request)
    monkeypatch.setattr(ovon_object_detector, "camera_rotation", lambda sim: np.eye(3))
    ovon_object_detector.switch_actions(Env, Explorer, "socket", "camera")
    record_trajectories(Env, tmp_path, "val_unseen", object_detector=True)
    env = Env()
    env.reset()
    explorer = Explorer()
    for action in (1, 1):
        env.step(action)
    assert explorer.act(None, None, Actions([1]), None) == 2
    env.step(3)
    assert explorer.act(None, None, Actions([3]), None) == 3
    env.step(3)
    assert env.actions == [1, "turn_left", 3, "stop"]
    row = ovon_compare.read_json(tmp_path / "00877-scene/12.json")
    assert row["diagnostics"] == {
        "actions": 4, "detector_frames": 4, "frames_with_target_detection": 3,
        "first_detection_action": 1,
        "handoff": {"action": 2, "target_xy_episodic_m": [2, 1],
                    "agent_xy_episodic_m": [1, 0], "distance_to_goal_m": 3.5},
        "pointnav_goals": [
            {"action": 2, "target_xy_episodic_m": [2, 1]},
            {"action": 3, "target_xy_episodic_m": None},
            {"action": 4, "target_xy_episodic_m": [3, 1]},
        ],
        "final_distance_to_goal_m": 0.5, "stop_called": True,
    }
    env.reset()
    env.current_episode = SimpleNamespace(object_category="lamp")
    assert explorer.act(None, None, Actions([2]), None) == 2
    env.step(3)
    assert env.actions == [3]
    assert env._ovon_od_diagnostics["handoff"] is None
    assert [(frame["reset"], frame["target"], frame["rgb"]) for _, _, frame in requests] == [
        (True, "chair", 0), (False, "chair", 1), (False, "chair", 2), (False, "chair", 3),
        (True, "lamp", 0),
    ]


def test_dagrl_od_prefers_the_latest_completed_variant(tmp_path):
    comparison = tmp_path / "ovon-comparison/val_unseen"
    matched = comparison / "matched"
    original = matched / "dagrl-od"
    updated = matched / "dagrl-od/updated"
    calibrated = updated / "depth-0.5-5"
    episode = {"scene_id": "hm3d/val/00877-scene/scene.basis.glb", "episode_id": "12",
               "target": "chair", "source": "val_unseen/content/scene.json.gz"}
    ovon_compare.write_json(comparison / "manifest.json", {"split": "val_unseen"})
    ovon_compare.write_json(original / "episodes.json", [
        dict(episode, trajectory_ros=[[0, 0, 0], [1, 0, 0]]),
    ])
    ovon_compare.write_json(updated / "trajectories/00877-scene/12.json",
                            dict(episode, trajectory_ros=[[0, 0, 0], [2, 0, 0]]))
    ovon_compare.write_json(calibrated / "trajectories/00877-scene/12.json",
                            dict(episode, trajectory_ros=[[0, 0, 0], [3, 0, 0]]))
    assert ovon_compare.baseline_results_path(matched, "dagrl-od") == original / "episodes.json"
    assert comparison_paths(tmp_path, episode)[0]["points"][-1] == [1, 0, 0]
    ovon_compare.write_json(updated / "episodes.json", [episode])
    assert ovon_compare.baseline_results_path(matched, "dagrl-od") == updated / "episodes.json"
    assert comparison_paths(tmp_path, episode)[0]["points"][-1] == [2, 0, 0]
    ovon_compare.write_json(calibrated / "episodes.json", [episode])
    assert ovon_compare.baseline_results_path(matched, "dagrl-od") == calibrated / "episodes.json"
    assert comparison_paths(tmp_path, episode)[0]["points"][-1] == [3, 0, 0]


def test_full_ovon_split_stages_original_dataset_files(tmp_path, monkeypatch):
    monkeypatch.setattr(ovon_compare, "ROOT", tmp_path)
    content = tmp_path / "habitat/datasets/ovon/hm3d/val_unseen/content"
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    (scenes / "hm3d_annotated_val_basis.scene_dataset_config.json").write_text("{}")
    for folder, scene in (("00877-keyA", "keyA"), ("00894-keyB", "keyB")):
        (scenes / folder).mkdir()
        for extension in ("glb", "navmesh"):
            (scenes / folder / f"{scene}.basis.{extension}").touch()
        ovon_compare.write_json(content / f"{scene}.json.gz", {"episodes": [
            {"scene_id": f"hm3d/val/{folder}/{scene}.basis.glb",
             "episode_id": str(number), "object_category": "bench"} for number in (1, 2)]})
    output = tmp_path / "comparison"
    ovon_compare.prepare(output, "val_unseen", [], scenes)
    staged = output / "dataset/hm3d/val_unseen/content"
    assert {path.resolve() for path in staged.glob("*.json.gz")} == set(content.glob("*.json.gz"))
    assert len(ovon_compare.read_json(output / "manifest.json")["episodes"]) == 4


def test_dagger_records_actual_simulator_path_before_next_reset(tmp_path):
    class Env:
        def __init__(self):
            self.sim = SimpleNamespace(get_agent_state=lambda: SimpleNamespace(position=self.position))

        def reset(self):
            self.position = (1, 2, 3)
            self.episode_over = False
            return {"rgb": "original observation"}

        def step(self, action):
            if action == "advance":
                self.position = (1.25, 2, 3)
            self.episode_over = action == "stop"
            return {"rgb": action}

        def get_metrics(self):
            return {"success": 1, "spl": 0.75}

    scene_id = "hm3d/val/00877-4ok3usBNeis/4ok3usBNeis.basis.glb"
    comparison = tmp_path / "ovon-comparison/val_unseen"
    output = comparison / "matched/dagger/trajectories"
    ovon_compare.write_json(comparison / "manifest.json", {"split": "val_unseen"})
    record_trajectories(Env, output, "val_unseen")
    env = Env()
    env.current_episode = SimpleNamespace(scene_id=scene_id, episode_id="12", object_category="bench")
    assert env.reset() == {"rgb": "original observation"}
    assert env.step("advance") == {"rgb": "advance"}
    assert not output.exists()
    assert env.step("stop") == {"rgb": "stop"}
    result = ovon_compare.read_json(output / "00877-4ok3usBNeis/12.json")
    assert (result["success"], result["spl"]) == (1, 0.75)
    env.current_episode.episode_id = "13"
    env.reset()
    assert comparison_paths(tmp_path, {
        "scene_id": scene_id, "episode_id": "12", "target": "bench",
        "source": "val_unseen/content/4ok3usBNeis.json.gz",
    }) == [{"id": "dagger", "label": "DAgRL", "points": [[-3, -1, 2], [-3, -1.25, 2]]}]


def test_vlfm_import_reports_metrics_and_draws_the_matched_trajectory(tmp_path):
    scene_id = "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb"
    episode = {"scene_id": scene_id, "episode_id": "119", "target": "nightstand"}
    manifest = {"split": "val_unseen", "episodes": [episode]}
    comparison = tmp_path / "ovon-comparison/val_unseen"
    ovon_compare.write_json(comparison / "manifest.json", manifest)
    output = comparison / "matched/vlfm"
    logs = tmp_path / "logs"
    ovon_compare.write_json(logs / "stats_0.json", {"per_episode": {
        f"/assets/{scene_id}|119": {"target": "nightstand", "success": 1, "spl": 0.6},
    }})
    ovon_compare.write_json(logs / "trajectories/TEEsavR23oF_119.json", {
        "scene": f"/assets/{scene_id}", "episode_id": "119",
        "traj": [[1, 3, 0, 0, 0, 2], [1, 4, 0, 0, 1, 2.5]],
    })

    import_results(manifest, logs, output)

    key = ovon_compare.episode_key(episode)
    assert ovon_compare.baseline_scores(output / "episodes.json", {key: episode}) == {key: (1, 0.6)}
    assert comparison_paths(tmp_path, {**episode, "source": "val_unseen/content/TEEsavR23oF.json.gz"}) == [
        {"id": "vlfm", "label": "VLFM", "points": [[-3, -1, 2], [-4, -1, 2.5]]},
    ]


def test_ovon_reads_scene_episode_and_child_viewpoints(tmp_path):
    source = tmp_path / "scene.json.gz"

    def goal(x):
        return [{"position": [x, 1, 0], "view_points": [{"agent_state": {"position": [x, 0, 0]}}]}]

    episode = {
        "episode_id": "12", "scene_id": "hm3d/val//00877-4ok3usBNeis/4ok3usBNeis.basis.glb",
        "object_category": "seat", "children_object_categories": ["chair", "sofa"],
        "start_position": [0, 0, 0], "start_rotation": [0, 0, 0, 1], "goals": [],
    }
    with gzip.open(source, "wt") as stream:
        json.dump({"episodes": [episode], "goals_by_category": {
            "4ok3usBNeis.basis.glb_seat": goal(1),
            "4ok3usBNeis.basis.glb_chair": goal(2),
        }}, stream)

    loaded = load_episode(source, "12")
    assert loaded["scene"] == "hm3d_00877"
    assert loaded["target"] == "seat"
    assert loaded["start_rotation"] == [0, 0, 0, 1]
    assert loaded["viewpoints"] == [[1, 0, 0], [2, 0, 0]]
    assert loaded["ground_truth"] == {
        "category": "seat", "objects": [[1, 1, 0], [2, 1, 0]], "views": [[1, 0, 0], [2, 0, 0]],
    }
    with pytest.raises(ValueError, match="found 0"):
        load_episode(source, "13")


def test_ovon_cli_selects_primitive_objectnav_and_pairs_episode_arguments(tmp_path, monkeypatch, capsys):
    from graphapi_cli import launch

    captured = {}

    def fake_start(root, request, **_):
        captured.update(request)
        return {"returncode": 0}

    monkeypatch.setattr(launch, "start", fake_start)
    source = str(tmp_path / "scene.json.gz")
    assert main(["run", "sim", "--ovon-episodes", source, "--episode-id", "0"]) == 0
    assert captured["task"] == "ObjectNav"
    assert captured["executor"] == "primitive"
    assert captured["ovon_episodes"] == source
    assert captured["episode_id"] == "0"
    assert main(["run", "sim", "--ovon-episodes", source]) == 2
    assert "--ovon-episodes requires --episode-id" in capsys.readouterr().err
    assert main(["run", "sim", "--episode-id", "0"]) == 2
    assert "--episode-id requires --ovon-episodes" in capsys.readouterr().err


def test_ovon_spl_requires_stop_inside_goal_region(tmp_path):
    episode = {key: None for key in ("scene", "scene_id", "target", "start_position", "start_rotation")}
    episode.update(source="val_seen/content/scene.json.gz", episode_id="1")
    success = score_episode(episode, 2.0, 0.24, 4.0, 20, "stop")
    too_far = score_episode(episode, 2.0, 0.25, 4.0, 20, "stop")
    exhausted = score_episode(dict(episode, episode_id="2"), 2.0, 0.24, 4.0, 500, "action_budget")
    assert (success["success"], success["spl"]) == (1, 0.5)
    assert success["forward_step_m"] == 0.25
    assert success["turn_step_deg"] == 30
    assert success["action_budget"] == 500
    assert (too_far["success"], too_far["spl"]) == (0, 0.0)
    assert (exhausted["success"], exhausted["spl"]) == (0, 0.0)
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for path, score in zip(paths, [success, exhausted]):
        path.write_text(json.dumps(score))
    assert summarize(paths) == {"episodes": 2, "success_rate": 0.5, "spl": 0.25, "wall_timeouts": 0}
    with pytest.raises(ValueError, match="duplicate episode"):
        summarize(paths[:1] * 2)


def test_ovon_summary_selects_latest_scored_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("WORKSPACE_ROOT", str(tmp_path))
    results = tmp_path / "results"
    first = "20261201_101500_f000000000_100000000_hm3d_00877"
    second = "20261201_101500_a000000000_200000000_hm3d_00877"
    third = "20261201_101501_b000000000_300000000_hm3d_00877"
    for bundle, success in [(third, 1), (first, 1), (second, 0)]:
        folder = results / bundle
        folder.mkdir(parents=True)
        (folder / "ovon_metrics.json").write_text(json.dumps({
            "protocol": "graphapi_ovon_primitive", "source": "val_seen/content/scene.json.gz",
            "scene_id": "hm3d_00877", "episode_id": "1", "success": success,
            "spl": 0.5 * success, "termination": "stop",
        }))
    (results / "20261201_101502_hm3d_00877").mkdir()
    (results / "20261201_101503_hm3d_00877").symlink_to(results / third)

    assert main(["ovon-summary", "2"]) == 0
    assert json.loads(capsys.readouterr().out) == {
        "episodes": 2, "success_rate": 0.5, "spl": 0.25, "wall_timeouts": 0,
        "runs": [third, second],
    }

    assert main(["ovon-summary", "4"]) == 2
    assert "found 3 with metrics" in capsys.readouterr().err
    assert main(["ovon-summary", "0"]) == 2
    assert "positive integer" in capsys.readouterr().err


def test_comparison_last_reports_only_recent_runs_and_counts_repeats(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    monkeypatch.setattr(ovon_compare, "RESULTS", results)
    comparison = tmp_path / "comparison"
    episode = {"scene_id": "hm3d/val/00800-TEEsavR23oF/TEEsavR23oF.basis.glb",
               "episode_id": "119", "target": "nightstand"}
    ovon_compare.write_json(comparison / "manifest.json", {"split": "val_unseen", "episodes": [episode]})
    ovon_compare.write_json(comparison / "dagger/episodes.json", [dict(episode, success=1, spl=0.4)])

    def save(second, split, success):
        run = f"20261201_1015{second:02d}_hm3d_00800"
        row = dict(episode, source=f"{split}/content/TEEsavR23oF.json.gz", success=success, spl=0.6 * success)
        ovon_compare.write_json(results / run / "ovon_metrics.json", row)
        return run

    older = save(1, "val_unseen", 1)
    first = save(2, "val_unseen", 1)
    second = save(3, "val_unseen", 0)
    outside = save(4, "val_seen", 1)
    ovon_compare.report(comparison, [], last=2)
    report = capsys.readouterr().out
    assert "| DAgRL | 2/2 | 50.0 | 30.00 | 100.0 | 40.00 |" in report
    assert report.index(second) < report.index(first)
    assert older not in report and outside not in report

    ovon_compare.report(comparison, [], last=4, summary_only=True)
    report = capsys.readouterr().out
    assert "Requested 4 runs. Found 3 scored runs in this comparison selection." in report
    assert "| DAgRL | 3/3 | 66.7 | 40.00 | 100.0 | 40.00 |" in report


def test_recent_comparison_evaluates_missing_episodes_across_splits(tmp_path, monkeypatch, capsys):
    results = tmp_path / "results"
    root = results / "ovon-comparison"
    recent = root / "recent"
    monkeypatch.setattr(ovon_compare, "RESULTS", results)
    monkeypatch.setattr(ovon_compare, "ROOT", tmp_path)
    scenes = tmp_path / "scenes"
    scene_key = "TEEsavR23oF"
    scene = f"00800-{scene_key}"
    scene_id = f"hm3d/val/{scene}/{scene_key}.basis.glb"
    episode = {"scene_id": scene_id, "episode_id": "119", "target": "nightstand"}
    for asset in (f"{scene}/{scene_key}.basis.glb", f"{scene}/{scene_key}.basis.navmesh",
                  "hm3d_annotated_val_basis.scene_dataset_config.json"):
        path = scenes / asset
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    for index, split in enumerate(("val_unseen", "val_seen", "val_seen")):
        source = tmp_path / f"habitat/datasets/ovon/hm3d/{split}/content/{scene_key}.json.gz"
        ovon_compare.write_json(source, {"episodes": [dict(episode, object_category="nightstand")]})
        row = dict(episode, source=str(source), success=index % 2, spl=0.5 * (index % 2))
        ovon_compare.write_json(results / f"20261201_10150{index}_hm3d_00800/ovon_metrics.json", row)
    for method in ovon_compare.METHODS:
        folder = ovon_compare.DAGRL_OD_DEPTH_MATCHED if method == "dagrl-od" else Path(method)
        ovon_compare.write_json(root / "val_unseen/matched" / folder / "episodes.json",
                                [dict(episode, success=1, spl=0.6)])

    calls = []

    def run_baseline(command, **_):
        switch = command.index("--directory")
        selection = Path(command[switch + 1])
        manifest = ovon_compare.read_json(selection / "manifest.json")
        assert manifest["split"] == "val_seen"
        assert manifest["episodes"] == [episode]
        if "--object-detector" in command:
            method = ovon_compare.DAGRL_OD_DEPTH_MATCHED
        elif "tools.baselines.run_ovon_vlfm" in command:
            assert (selection / "dagger/siglip.pkl").is_file()
            method = Path("vlfm")
        else:
            method = Path("dagger")
            (selection / method).mkdir(exist_ok=True)
            (selection / method / "siglip.pkl").touch()
        calls.append(method)
        ovon_compare.write_json(selection / method / "episodes.json",
                                [dict(episode, success=1, spl=0.3, trajectory_ros=[[0, 0, 0], [1, 0, 0]])])

    monkeypatch.setattr(ovon_compare.subprocess, "run", run_baseline)
    ovon_compare.compare_recent(recent, 3, scenes, dry_run=True)
    assert not calls and not recent.exists()
    capsys.readouterr()

    ovon_compare.compare_recent(recent, 3, scenes)
    report = capsys.readouterr().out
    assert calls == [Path("dagger"), Path("vlfm"), ovon_compare.DAGRL_OD_DEPTH_MATCHED]
    assert "Latest 3 GRAPH-API runs · 2 distinct episodes" in report
    assert "| DAgRL | 3/3 | 33.3 | 16.67 | 100.0 | 40.00 |" in report
    paths = comparison_paths(results, dict(episode, source=f"val_seen/content/{scene_key}.json.gz"))
    assert [path["label"] for path in paths] == ["DAgRL", "VLFM", "DAgRL+OD"]
    ovon_compare.compare_recent(recent, 3, scenes)
    assert len(calls) == 3
