"""Tests for the OVON episode converter and its metric definitions.

The metric cases are the arithmetic habitat-lab v0.2.3 performs (habitat/tasks/nav/nav.py):
success = distance_to_goal < success_distance; spl = success * d0 / max(d0, travelled);
soft_spl = max(0, 1 - dt/d0) * d0 / max(d0, travelled).
"""
import gzip
import json
import tempfile
import unittest
from pathlib import Path

from tools.ovon import episodes as ep


def _episode(**over):
    data = {
        "episode_id": "ep1",
        "scene_id": "/data/scene_datasets/hm3d/val/00802-wcojb4TFT35/00802-wcojb4TFT35.basis.glb",
        "start_position": [0.0, 1.5, 0.0],
        "start_rotation": [0.0, 0.0, 0.0, 1.0],
        "object_category": "chair",
        "goals": [{"position": [10.0, 1.5, 0.0], "object_category": "chair"}],
    }
    data.update(over)
    return data


class SceneNameTest(unittest.TestCase):
    def test_habitat_path_becomes_a_scene_name(self):
        self.assertEqual(
            ep.scene_name("/data/scene_datasets/hm3d/val/00802-wcojb4TFT35/00802-wcojb4TFT35.basis.glb"),
            "hm3d_00802")

    def test_existing_name_is_kept(self):
        self.assertEqual(ep.scene_name("hm3d_00861"), "hm3d_00861")

    def test_unknown_name_raises(self):
        with self.assertRaises(ValueError):
            ep.scene_name("something-else")


class NormaliseTest(unittest.TestCase):
    def test_fields_come_through(self):
        record = ep.normalise(_episode(), 0)
        self.assertEqual(record["episode_id"], "ep1")
        self.assertEqual(record["scene"], "hm3d_00802")
        self.assertEqual(record["target"], "chair")
        self.assertEqual(record["start"], [0.0, 1.5, 0.0])
        self.assertEqual(record["goals"], [[10.0, 1.5, 0.0]])
        self.assertEqual(record["success_distance"], 1.0)

    def test_view_points_count_as_goals(self):
        record = ep.normalise(_episode(goals=[{
            "position": [10.0, 1.5, 0.0],
            "view_points": [{"agent_state": {"position": [9.0, 1.5, 1.0]}}],
        }]), 0)
        self.assertIn([9.0, 1.5, 1.0], record["goals"])
        self.assertEqual(len(record["goals"]), 2)

    def test_success_distance_can_be_overridden(self):
        record = ep.normalise(_episode(info={"success_distance": 0.5}), 0)
        self.assertEqual(record["success_distance"], 0.5)

    def test_missing_start_raises(self):
        with self.assertRaises(ValueError):
            ep.normalise({"episode_id": "x", "scene_id": "hm3d_00861"}, 0)


class LoaderTest(unittest.TestCase):
    def _write(self, payload, suffix):
        handle = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        with handle:
            pass
        path = Path(handle.name)
        text = json.dumps(payload)
        if suffix.endswith(".gz"):
            with gzip.open(str(path), "wt") as fh:
                fh.write(text)
        else:
            path.write_text(text)
        return path

    def test_dict_form(self):
        path = self._write({"episodes": [_episode()]}, ".json")
        self.assertEqual(len(ep.load_episodes(path)), 1)

    def test_list_form(self):
        path = self._write([_episode()], ".json")
        self.assertEqual(len(ep.load_episodes(path)), 1)

    def test_gzip(self):
        path = self._write({"episodes": [_episode()]}, ".json.gz")
        self.assertEqual(ep.load_episodes(path)[0]["episode_id"], "ep1")


class ScoreTest(unittest.TestCase):
    def setUp(self):
        self.episode = ep.normalise(_episode(), 0)    # start (0,1.5,0) -> goal (10,1.5,0)

    def test_success_at_the_goal(self):
        result = ep.score_episode(self.episode, [[0, 1.5, 0], [10, 1.5, 0]])
        self.assertEqual(result["success"], 1.0)
        self.assertAlmostEqual(result["spl"], 1.0, places=4)
        self.assertAlmostEqual(result["soft_spl"], 1.0, places=4)
        self.assertAlmostEqual(result["path_m"], 10.0, places=3)

    def test_success_just_inside_the_radius(self):
        result = ep.score_episode(self.episode, [[0, 1.5, 0], [9.2, 1.5, 0]])
        self.assertEqual(result["success"], 1.0)
        self.assertAlmostEqual(result["dtg_m"], 0.8, places=3)

    def test_failure_outside_the_radius_keeps_a_soft_score(self):
        # 11.5 m: 1.5 m from the goal, outside the 1.0 m radius
        result = ep.score_episode(self.episode, [[0, 1.5, 0], [11.5, 1.5, 0]])
        self.assertEqual(result["success"], 0.0)
        self.assertEqual(result["spl"], 0.0)
        # soft success (1 - 1.5/10) times the efficiency 10/11.5
        self.assertAlmostEqual(result["soft_spl"], round(0.85 * 10.0 / 11.5, 4), places=4)

    def test_detour_costs_efficiency(self):
        poses = [[0, 1.5, 0], [0, 1.5, 5], [10, 1.5, 5], [10, 1.5, 0]]
        result = ep.score_episode(self.episode, poses)
        self.assertEqual(result["success"], 1.0)
        self.assertAlmostEqual(result["path_m"], 20.0, places=3)
        self.assertAlmostEqual(result["spl"], 0.5, places=4)

    def test_halfway_has_no_success_but_half_soft(self):
        result = ep.score_episode(self.episode, [[0, 1.5, 0], [5, 1.5, 0]])
        self.assertEqual(result["success"], 0.0)
        self.assertAlmostEqual(result["soft_spl"], 0.5, places=4)

    def test_no_goal_is_undefined_not_zero(self):
        episode = ep.normalise(_episode(goals=[]), 0)
        result = ep.score_episode(episode, [[0, 1.5, 0]])
        self.assertIsNone(result["success"])
        self.assertIsNone(result["spl"])
        self.assertIn("no goal", result["reason"])

    def test_nearest_of_several_goals_counts(self):
        episode = ep.normalise(_episode(goals=[{"position": [10, 1.5, 0]},
                                              {"position": [2, 1.5, 0]}]), 0)
        result = ep.score_episode(episode, [[0, 1.5, 0], [1.5, 1.5, 0]])
        self.assertEqual(result["success"], 1.0)
        self.assertAlmostEqual(result["d0_m"], 2.0, places=3)


class GoalsByCategoryTest(unittest.TestCase):
    """The real OVON split files keep goals in goals_by_category, not in the episode."""

    def test_goal_is_resolved_from_the_category_table(self):
        ep_raw = _episode(goals=[], object_category="chair",
                          scene_id="hm3d/val//00877-4ok3usBNeis/4ok3usBNeis.basis.glb")
        table = {"4ok3usBNeis.basis.glb_chair": [
            {"object_category": "chair", "position": [12.0, 1.5, 0.0],
             "view_points": [{"agent_state": {"position": [11.0, 1.5, 0.5]}}]}]}
        record = ep.normalise(ep_raw, 0, table)
        self.assertEqual(record["scene"], "hm3d_00877")
        self.assertIn([12.0, 1.5, 0.0], record["goals"])
        self.assertIn([11.0, 1.5, 0.5], record["goals"])

    def test_info_distances_become_the_d0_hint(self):
        record = ep.normalise(_episode(info={"geodesic_distance": 7.25,
                                             "euclidean_distance": 7.0}), 0)
        self.assertAlmostEqual(record["d0_hint"], 7.25)
        self.assertEqual(record["d0_source"], "info.geodesic_distance")

    def test_d0_uses_the_hint_in_the_score(self):
        record = ep.normalise(_episode(info={"geodesic_distance": 20.0}), 0)   # 20, though straight-line is 10
        result = ep.score_episode(record, [[0, 1.5, 0], [10, 1.5, 0]])
        self.assertAlmostEqual(result["d0_m"], 20.0, places=3)
        self.assertAlmostEqual(result["spl"], 20.0 / 20.0, places=4)
        self.assertEqual(result["d0_source"], "info.geodesic_distance")


class SplitDirectoryTest(unittest.TestCase):
    def test_split_directory_is_read_through_content(self):
        root = Path(tempfile.mkdtemp())
        content = root / "val_seen" / "content"
        content.mkdir(parents=True)
        (root / "val_seen" / "val_seen.json.gz").write_bytes(b"")
        payload = {"episodes": [_episode(episode_id="a")],
                   "goals_by_category": {"baseline.basis.glb_chair": [{"position": [10.0, 1.5, 0.0]}]}}
        with gzip.open(str(content / "sceneA.json.gz"), "wt") as fh:
            fh.write(json.dumps(payload))
        (root / "train").mkdir()
        self.assertEqual([e["episode_id"] for e in ep.load_episodes(root)], ["a"])

    def test_an_empty_split_index_reads_its_content_folder(self):
        root = Path(tempfile.mkdtemp())
        content = root / "content"
        content.mkdir()
        with gzip.open(str(content / "sceneA.json.gz"), "wt") as fh:
            fh.write(json.dumps({"episodes": [_episode(episode_id="b")]}))
        with gzip.open(str(root / "split.json.gz"), "wt") as fh:
            fh.write(json.dumps({"episodes": [], "goals_by_category": {}}))
        self.assertEqual([e["episode_id"] for e in ep.load_episodes(root / "split.json.gz")], ["b"])

    def test_missing_scene_is_reported(self):
        hm3d = Path(tempfile.mkdtemp())
        (hm3d / "val" / "00802-wcojb4TFT35").mkdir(parents=True)
        episodes = [ep.normalise(_episode(), 0), ep.normalise(_episode(
            episode_id="gone",
            scene_id="hm3d/val//99999-xxxx/xxxx.basis.glb"), 0)]
        missing, _present = ep.scenes_missing(episodes, hm3d)
        self.assertEqual([name for name, _ in missing], ["hm3d_99999"])


class PoseFrameTest(unittest.TestCase):
    """frame_poses.jsonl is ROS (z up, camera height in z, floor in base_z); goals are habitat."""

    def test_ros_row_is_converted_back_to_habitat_at_floor_level(self):
        bundle = Path(tempfile.mkdtemp())
        # habitat spawn (-9.69624, -1.59289, 1.75493) as the feed wrote it in the ROS frame
        row = {"x": -1.754930, "y": 9.696240, "z": -0.092887, "base_z": -1.592887}
        (bundle / "frame_poses.jsonl").write_text(json.dumps(row) + "\n")
        pose = ep.read_poses(bundle)[0]
        for got, want in zip(pose, [-9.69624, -1.592887, 1.75493]):
            self.assertAlmostEqual(got, want, places=4)

    def test_round_trip_matches_the_feed_convention(self):
        hx, hy, hz = 2.0, 0.1, -3.0
        ros = [-hz, -hx, hy]                       # habitat_pose_to_ros
        self.assertEqual(ep.ros_to_habitat(*ros), [hx, hy, hz])


class ScheduleTest(unittest.TestCase):
    def test_schedule_is_one_storey_start_to_goal(self):
        record = ep.normalise(_episode(), 0)
        doc = ep.schedule_for(record)
        self.assertEqual(len(doc["schedule"]), 1)
        storey = doc["schedule"][0]
        self.assertEqual([p["xyz"] for p in storey["trajectory"]],
                         [[0.0, 1.5, 0.0], [10.0, 1.5, 0.0]])
        self.assertIn("scan_plan", storey)
        self.assertEqual(storey["height"], 1.5)

    def test_schedule_without_goal_raises(self):
        with self.assertRaises(ValueError):
            ep.schedule_for(ep.normalise(_episode(goals=[]), 0))


if __name__ == "__main__":
    unittest.main()


class ExecutorTest(unittest.TestCase):
    """2026-12-02 WangZX: --executor is passed to ./graphapi run sim only when given."""

    def test_executor_passthrough(self):
        from tools.ovon import run_episodes as rx
        record = ep.normalise(_episode(), 0)
        cmd = rx.command_for(record, "objectnav", None, "", "primitive")
        self.assertEqual(cmd[cmd.index("--executor") + 1], "primitive")
        self.assertNotIn("--executor", rx.command_for(record, "objectnav", None, ""))


# 2026-12-03 WangZX: goal object centres for the BEV ground-truth overlay, passed to the feed only
def test_goal_objects_and_gt_env():
    import json as _json
    from tools.ovon import episodes as ep_mod
    from tools.ovon import run_episodes as run_mod
    raw = {"episode_id": 1, "scene_id": "hm3d/val/00800-x/x.basis.glb", "start_position": [0, 0, 0],
           "object_category": "bed",
           "goals": [{"position": [1.0, 0.5, 2.0], "view_points": [{"agent_state": {"position": [1, 0, 1]}}]}]}
    e = ep_mod.normalise(raw)
    assert e["goal_objects"] == [{"position": [1.0, 0.5, 2.0], "same_floor": True, "view": [1.0, 0.0, 1.0]}]
    assert len(e["goals"]) == 2
    env = run_mod.spawn_env(e)
    assert _json.loads(env["FEED_GT_TARGETS"]) == {"category": "bed", "objects": [[1.0, 0.5, 2.0]],
                                                   "views": [[1.0, 0.0, 1.0]]}


# 2026-12-03 WangZX: same-floor filter -- an episode counts when one goal object has a view point at the start height
def test_same_floor_episode_filter():
    from tools.ovon import episodes as ep_mod
    from tools.ovon import run_episodes as run_mod

    def ep(view_y, centre_y=None):
        goal = {"position": [1.0, centre_y if centre_y is not None else view_y + 0.5, 2.0]}
        if centre_y is None:
            goal["view_points"] = [{"agent_state": {"position": [1.0, view_y, 1.0]}}]
        return ep_mod.normalise({"episode_id": 1, "scene_id": "hm3d/val/00800-x/x.basis.glb",
                                 "start_position": [0.0, 0.1, 0.0], "object_category": "bed", "goals": [goal]})
    assert ep_mod.same_floor(ep(0.2)) and not ep_mod.same_floor(ep(3.1))
    assert ep_mod.same_floor(ep(None, centre_y=1.2)) and not ep_mod.same_floor(ep(None, centre_y=-2.5))
    assert "FEED_GT_TARGETS" not in run_mod.spawn_env(ep(3.1))              # nothing on this storey to show



# 2026-12-03 WangZX: wait for the GPU before a launch; a launch refused as busy is retried
def test_runner_waits_for_the_gpu_and_retries_a_refused_launch(tmp_path, monkeypatch):
    from tools.ovon import run_episodes as run_mod
    states = [["op1 hm3d_00800 DRAINING"], []]
    monkeypatch.setattr(run_mod, "running_sims", lambda: states.pop(0) if len(states) > 1 else states[0])
    assert run_mod.wait_for_free_gpu(60, sleep=lambda s: None) == []
    monkeypatch.setattr(run_mod, "running_sims", lambda: ["op9 hm3d_00337 RUNNING"])
    assert run_mod.wait_for_free_gpu(0, sleep=lambda s: None) == ["op9 hm3d_00337 RUNNING"]

    episode = {"episode_id": "7", "scene": "hm3d_00802", "target": "window", "start": [0.0, 0.0, 0.0],
               "start_rotation": [0, 0, 0, 1], "goal_objects": []}
    calls = []

    def fake_run(command, env=None, cwd=None, stdout=None, stderr=None, timeout=None):
        calls.append(1)
        if len(calls) == 1:
            stdout.write("graphapi: requested GPU/robot/resource is owned by another GRAPH-API operation\n")
            stdout.flush()
            return type("P", (), {"returncode": 2})()
        return type("P", (), {"returncode": 0})()
    monkeypatch.setattr(run_mod, "running_sims", lambda: [])
    monkeypatch.setattr(run_mod.subprocess, "run", fake_run)
    run = run_mod._run_once(episode, "objectnav", tmp_path, 1, "", 30, busy_wait_s=0)
    assert len(calls) == 2 and run["exit_code"] == 0 and run["note"] is None

    monkeypatch.setattr(run_mod, "running_sims", lambda: ["op9 hm3d_00337 RUNNING"])
    run = run_mod._run_once(episode, "objectnav", tmp_path, 2, "", 30, busy_wait_s=0)
    assert run["exit_code"] is None and run["note"].startswith("not started: GPU busy")
