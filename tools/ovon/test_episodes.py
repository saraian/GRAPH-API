"""Tests for the OVON episode converter and its metric definitions.

The metric cases are the arithmetic habitat-lab v0.2.3 performs (habitat/tasks/nav/nav.py):
success = distance_to_goal < success_distance; spl = success * d0 / max(d0, travelled);
soft_spl = max(0, 1 - dt/d0) * d0 / max(d0, travelled).
"""
import gzip
import json
import tempfile
import types
import unittest
from pathlib import Path

from tools.ovon import episodes as ep
from tools.ovon import run_episodes  # noqa: E402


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

    def fake_launch(command, env, cwd, stdout, timeout, scene=None, started=None):   # 2026-12-14 WangZX: launch
        calls.append(1)
        if len(calls) == 1:
            stdout.write("graphapi: requested GPU/robot/resource is owned by another GRAPH-API operation\n")
            stdout.flush()
            return type("P", (), {"returncode": 2})()
        return type("P", (), {"returncode": 0})()
    monkeypatch.setattr(run_mod, "running_sims", lambda: [])
    monkeypatch.setattr(run_mod, "launch", fake_launch)
    run = run_mod._run_once(episode, "objectnav", tmp_path, 1, "", 30, busy_wait_s=0)
    assert len(calls) == 2 and run["exit_code"] == 0 and run["note"] is None

    monkeypatch.setattr(run_mod, "running_sims", lambda: ["op9 hm3d_00337 RUNNING"])
    run = run_mod._run_once(episode, "objectnav", tmp_path, 2, "", 30, busy_wait_s=0)
    assert run["exit_code"] is None and run["note"].startswith("not started: GPU busy")


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Orphaned sims (a FAILED operation whose containers still hold the GPU) count as busy; one left by a
#         dashboard sweep that is gone is stopped. An interrupted sweep forwards one SIGINT to its launcher.
# *****
def _fake_docker(rows, live, running_actors=(), stops=None):
    def fake_run(cmd, **kw):
        out = ""
        if cmd[1:3] == ["status", "--all"]:
            out = json.dumps(rows)
        elif cmd[:2] == ["docker", "ps"]:
            out = "\n".join(live)
        elif cmd[:2] == ["docker", "inspect"]:
            out = "true" if cmd[-1] in running_actors else "false"
        elif cmd[1:2] == ["stop"] and stops is not None:
            stops.append(cmd[2])
        return type("R", (), {"returncode": 0, "stdout": out, "stderr": ""})()
    return fake_run


def test_orphaned_sims_count_as_busy_and_sweep_orphans_are_stopped(monkeypatch):
    from tools.ovon import run_episodes as run_mod
    rows = [{"operation_id": "opA", "mode": "sim", "state": "FAILED", "scene": "hm3d_00820",
             "actor": "graphapi-ovon-sweep-old"},
            {"operation_id": "opB", "mode": "sim", "state": "FAILED", "scene": "hm3d_00821",
             "actor": "graphapi-cli-1000-7"},
            {"operation_id": "opC", "mode": "sim", "state": "COMPLETED", "scene": "hm3d_00822", "actor": ""},
            {"operation_id": "opD", "mode": "sim", "state": "RUNNING", "scene": "hm3d_00823", "actor": ""},
            {"operation_id": "opE", "mode": "dashboard", "state": "FAILED", "scene": None, "actor": ""}]
    live = ["opA", "opB", "opD", "opE"]
    monkeypatch.setattr(run_mod.subprocess, "run", _fake_docker(rows, live))
    ops = {op["id"]: op for op in run_mod.sim_operations()}
    assert set(ops) == {"opA", "opB", "opD"}                    # opC has no containers, opE is no sim
    assert ops["opA"]["orphan"] and ops["opB"]["orphan"] and not ops["opD"]["orphan"]

    stops = []
    monkeypatch.setattr(run_mod.subprocess, "run", _fake_docker(rows, live, stops=stops))
    busy = run_mod.running_sims()
    assert stops == ["opA"]                       # its sweep is gone; opB's owner is not a sweep: reported only
    assert any(b.startswith("opB hm3d_00821 ORPHANED(FAILED): ./graphapi stop opB") for b in busy)
    assert any(b == "opD hm3d_00823 RUNNING" for b in busy)

    stops.clear()                                 # a sweep that still runs keeps its orphan (it will stop it)
    monkeypatch.setattr(run_mod.subprocess, "run",
                        _fake_docker(rows, live, running_actors=("graphapi-ovon-sweep-old",), stops=stops))
    run_mod.running_sims()
    assert stops == []
    stops.clear()
    assert run_mod.stop_scene_operations("hm3d_00821") == 1 and stops == ["opB"]


def test_an_interrupted_sweep_lets_the_launcher_stop_its_sim(monkeypatch, tmp_path):
    import io
    import signal as sig
    from tools.ovon import run_episodes as run_mod
    seen = {}

    class FakeProc:
        returncode = None

        def __init__(self, *a, **kw):
            seen["session"] = kw.get("start_new_session")
            self.waits = 0

        def wait(self, timeout=None):
            self.waits += 1
            if self.waits == 1:
                raise KeyboardInterrupt
            self.returncode = 130
            seen["grace"] = timeout
            return 130

        def send_signal(self, s):
            seen["signal"] = s

        def kill(self):
            seen["killed"] = True
    monkeypatch.setattr(run_mod.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(run_mod, "stop_scene_operations", lambda scene, before=None: seen.setdefault("stop", scene) and 1)
    out = io.StringIO()
    try:
        run_mod.launch(["graphapi", "run", "sim"], {}, str(tmp_path), out, 60, scene="hm3d_00820", started=0.0)
    except KeyboardInterrupt:
        seen["raised"] = True
    assert seen == {"session": True, "signal": sig.SIGINT, "grace": run_mod.STOP_GRACE_S,
                    "stop": "hm3d_00820", "raised": True}
    assert "sweep interrupted" in out.getvalue()


# *****
# Date: 2026-12-10
# Editor: WangZX
# Remark: HyLR lifecycle P0 -- the runner's named memory snapshot: seeded once from the shared online layer,
#         continued afterwards, startable empty, and frozen on request.
# *****
class MemorySnapshotTest(unittest.TestCase):
    def _workspace(self, tmp):
        ws = Path(tmp)
        (ws / "ws" / "anchor_cache").mkdir(parents=True)
        (ws / "ws" / "anchor_cache" / "online.json").write_text('{"templates": {"bed": {}}}')
        return ws

    def _args(self, **over):
        base = {"memory": "sweepA", "memory_fresh": False, "memory_freeze": False}
        base.update(over)
        return types.SimpleNamespace(**base)

    def test_default_uses_the_shared_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            memory, env = run_episodes._prepare_memory(self._args(memory="default"), ws)
            self.assertEqual(env, {})
            self.assertIsNone(memory["name"])
            self.assertEqual(memory["container_dir"], "/ws/anchor_cache")
            self.assertNotEqual(memory["fingerprint"], "empty")

    def test_named_snapshot_is_seeded_once_and_then_continued(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            memory, env = run_episodes._prepare_memory(self._args(), ws)
            self.assertEqual(env["GRAPH_API_MEMORY_DIR"], "/ws/memory/sweepA")
            seeded = ws / "ws" / "memory" / "sweepA" / "online.json"
            self.assertTrue(seeded.exists())
            self.assertEqual(json.loads(seeded.read_text()), {"templates": {"bed": {}}})
            seeded.write_text('{"templates": {"bed": {}, "chair": {}}}')     # the sweep writes
            memory2, _ = run_episodes._prepare_memory(self._args(), ws)
            self.assertEqual(json.loads(seeded.read_text()), {"templates": {"bed": {}, "chair": {}}})
            self.assertNotEqual(memory["fingerprint"], memory2["fingerprint"])

    def test_fresh_snapshot_starts_empty_and_freeze_disables_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            run_episodes._prepare_memory(self._args(), ws)
            memory, env = run_episodes._prepare_memory(self._args(memory_fresh=True, memory_freeze=True), ws)
            self.assertFalse((ws / "ws" / "memory" / "sweepA" / "online.json").exists())
            self.assertEqual(memory["fingerprint"], "empty")
            self.assertEqual(env["GRAPH_API_MEMORY_WRITE"], "0")
            self.assertTrue(memory["frozen"])

    def test_unsafe_names_are_sanitised(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self._workspace(tmp)
            _, env = run_episodes._prepare_memory(self._args(memory="../etc/passwd"), ws)
            self.assertEqual(env["GRAPH_API_MEMORY_DIR"], "/ws/memory/.._etc_passwd")


# 2026-12-14 WangZX: --sample draws distinct scenes at random, reproducibly per seed
class SampleTest(unittest.TestCase):
    EPISODES = [{"scene": f"hm3d_{i:05d}", "episode_id": str(j)} for i in range(12) for j in range(3)]

    def test_distinct_scenes(self):
        got = run_episodes.sample_episodes(self.EPISODES, 5, 7)
        self.assertEqual(len(got), 5)
        self.assertEqual(len({e["scene"] for e in got}), 5)

    def test_same_seed_same_draw(self):
        a = run_episodes.sample_episodes(self.EPISODES, 5, 42)
        b = run_episodes.sample_episodes(self.EPISODES, 5, 42)
        self.assertEqual(a, b)

    def test_other_seeds_differ(self):
        draws = {tuple(e["scene"] for e in run_episodes.sample_episodes(self.EPISODES, 5, seed))
                 for seed in range(10)}
        self.assertGreater(len(draws), 1)

    def test_more_than_available(self):
        got = run_episodes.sample_episodes(self.EPISODES, 50, 1)
        self.assertEqual(len(got), 12)


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Evaluation protocol switch (hybrid | ovon) and the boxer_and_merge_patch detection options.
# *****
class ProtocolAndDetectionTest(unittest.TestCase):
    def _ep(self, source="/d/val_unseen/content/4ok3usBNeis.json.gz"):
        e = ep.normalise(_episode(), 0)
        e["source"] = source
        return e

    def _args(self, **over):
        a = dict(detector="", focus_confirmation=False, boxer_frame_timeout=None, frame_queue_max=0,
                 observe_wait="", frontend="")     # 2026-12-16/18 WangZX: observe wait, perception frontend
        a.update(over)
        return types.SimpleNamespace(**a)

    def test_hybrid_command_is_unchanged(self):
        cmd = run_episodes.command_for(self._ep(), "objectnav", None, "", "hybrid")
        self.assertEqual(cmd[1:], ["run", "sim", "--scene", "hm3d_00802", "--no-record",
                                   "--task", "ObjectNav", "--target", "chair", "--executor", "hybrid"])

    def test_ovon_command_uses_the_episode_file_and_no_scene_or_executor(self):
        cmd = run_episodes.command_for(self._ep(), "objectnav", None, "/c/run.yaml", "hybrid", "ovon")
        self.assertEqual(cmd[1:], ["run", "sim", "--no-record", "--ovon-episodes",
                                   "/d/val_unseen/content/4ok3usBNeis.json.gz", "--episode-id", "ep1",
                                   "--config", "/c/run.yaml"])
        with self.assertRaises(ValueError):
            run_episodes.command_for(self._ep(source=None), "objectnav", None, "", "", "ovon")

    def test_ovon_env_leaves_spawn_and_ground_truth_to_the_launch(self):
        env = run_episodes.spawn_env(self._ep(), {"FRAME_QUEUE_MAX": 2}, "ovon")
        self.assertFalse([k for k in env if k.startswith("FEED_SPAWN_")])
        self.assertNotIn("FEED_GT_TARGETS", env)
        self.assertEqual(env["FRAME_QUEUE_MAX"], "2")
        self.assertIn("FEED_SPAWN_XYZ", run_episodes.spawn_env(self._ep()))

    def test_detection_overrides(self):
        self.assertEqual(run_episodes.detection_overrides(self._args()), {})
        ov = run_episodes.detection_overrides(self._args(detector="boxer", focus_confirmation=True,
                                                         frame_queue_max=2))
        self.assertEqual(ov["perception"], {"detector": "boxer", "frame_queue_max": 2})
        self.assertEqual(ov["task"]["objectnav"], {"focus_confirmation": True, "parallel_confirmation": True})
        self.assertEqual(ov["vlm"], {"boxer_frame_timeout_s": 20.0})
        self.assertNotIn("vlm", run_episodes.detection_overrides(self._args(detector="vlm")))

    # 2026-12-18 WangZX: --frontend vlm | boxer | task -> detector, focus confirmation, task-driven 3DSG
    def test_frontend_options(self):
        a = self._args(frontend="task")
        self.assertIsNone(run_episodes.apply_frontend(a))
        self.assertEqual((a.detector, a.focus_confirmation), ("vlm", False))
        ov = run_episodes.detection_overrides(a)
        self.assertEqual(ov["task"]["objectnav"]["task_driven_3dsg"], {"enabled": True, "geometry": "boxernet"})
        self.assertEqual(ov["perception"], {"detector": "vlm"})
        a = self._args(frontend="boxer")
        self.assertIsNone(run_episodes.apply_frontend(a))
        self.assertEqual((a.detector, a.focus_confirmation), ("boxer", True))
        ov = run_episodes.detection_overrides(a)
        self.assertEqual(ov["task"]["objectnav"]["task_driven_3dsg"], {"enabled": False})
        self.assertTrue(ov["task"]["objectnav"]["focus_confirmation"])
        a = self._args(frontend="vlm")
        self.assertIsNone(run_episodes.apply_frontend(a))
        ov = run_episodes.detection_overrides(a)
        self.assertEqual((a.detector, ov["task"]["objectnav"]["task_driven_3dsg"]), ("vlm", {"enabled": False}))
        self.assertIn("contradicts", run_episodes.apply_frontend(self._args(frontend="task", detector="boxer")))
        self.assertIsNone(run_episodes.apply_frontend(self._args()))          # no frontend: nothing changes

    # 2026-12-16 WangZX: --observe-wait on | off sets only task.objectnav.observe_wait.enabled
    def test_observe_wait_override(self):
        self.assertEqual(run_episodes.detection_overrides(self._args(observe_wait="off")),
                         {"task": {"objectnav": {"observe_wait": {"enabled": False}}}})
        self.assertEqual(run_episodes.detection_overrides(self._args(observe_wait="on"))
                         ["task"]["objectnav"]["observe_wait"], {"enabled": True})

    def test_derived_config_keeps_the_base_and_merges_deeply(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "base.yaml"
            base.write_text("perception: {detector: vlm, score_threshold: 0.15}\n"
                            "task: {objectnav: {heading_mode: fov}}\n")
            path = run_episodes.derived_config(str(base), {"perception": {"detector": "boxer"}}, tmp)
            import yaml
            cfg = yaml.safe_load(path.read_text())
            self.assertEqual(cfg["perception"], {"detector": "boxer", "score_threshold": 0.15})
            self.assertEqual(cfg["task"]["objectnav"]["heading_mode"], "fov")

    def test_ovon_score_reads_the_feed_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(run_episodes.ovon_score(tmp))
            (Path(tmp) / "ovon_metrics.json").write_text(json.dumps(
                {"success": 1, "spl": 0.42, "distance_to_goal_m": 0.1, "shortest_path_m": 3.0,
                 "path_length_m": 7.1, "termination": "stop", "stop_called": True, "actions": 87,
                 "success_distance_m": 0.25}))
            s = run_episodes.ovon_score(tmp)
            self.assertEqual((s["success"], s["spl"], s["termination"], s["actions"]), (1.0, 0.42, "stop", 87))

    def test_boxer_checkpoint_check(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("BOXER_CHECKPOINT_DIR")
            os.environ["BOXER_CHECKPOINT_DIR"] = tmp
            try:
                self.assertEqual(len(run_episodes.boxer_missing()), 3)
                for name in run_episodes.BOXER_CHECKPOINTS:
                    (Path(tmp) / name).write_bytes(b"x")
                self.assertEqual(run_episodes.boxer_missing(), [])
            finally:
                if old is None:
                    os.environ.pop("BOXER_CHECKPOINT_DIR", None)
                else:
                    os.environ["BOXER_CHECKPOINT_DIR"] = old

    def test_loaded_episodes_know_their_content_file_and_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            content = Path(tmp) / "val_unseen" / "content"
            content.mkdir(parents=True)
            path = content / "wcojb4TFT35.json.gz"
            with gzip.open(path, "wt") as fh:
                json.dump({"episodes": [_episode()]}, fh)
            (e,) = ep.load_episodes(path)
            self.assertEqual((e["source"], e["split"]), (str(path.resolve()), "val_unseen"))


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: --benchmark: the manifest of a comparison set gives the split and the episodes (manifest order), the
#         report puts our per-episode mean over repeats beside the baselines of the set, and the option is refused
#         outside the OVON protocol or together with a random draw.
# *****
class BenchmarkTest(unittest.TestCase):
    MANIFEST = {"split": "val_unseen", "episodes": [
        {"scene_id": "hm3d/val//00815-h1zeeAwLh9Z/h1zeeAwLh9Z.basis.glb", "episode_id": "4745", "target": "stair"},
        {"scene_id": "hm3d/val//00847-bCPU9suPUw9/bCPU9suPUw9.basis.glb", "episode_id": "3040", "target": "rug"}]}

    def _set(self, tmp):
        directory = Path(tmp) / "pilot"
        (directory / "dagger").mkdir(parents=True)
        (directory / "manifest.json").write_text(json.dumps(self.MANIFEST))
        rows = [dict(row, success=1.0 if row["episode_id"] == "4745" else 0.0,
                     spl=0.6 if row["episode_id"] == "4745" else 0.0) for row in self.MANIFEST["episodes"]]
        (directory / "dagger" / "episodes.json").write_text(json.dumps(rows))
        return directory

    def test_manifest_gives_split_and_episode_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            bench = run_episodes.load_benchmark(self._set(tmp))
        self.assertEqual(bench["split"], "val_unseen")
        self.assertEqual(bench["tokens"], ["hm3d_00815:4745", "hm3d_00847:3040"])
        self.assertEqual(bench["keys"][("hm3d_00847", "3040")], ("00847-bCPU9suPUw9", "3040"))

    def test_report_averages_our_repeats_beside_the_baselines(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = self._set(tmp)
            bench = run_episodes.load_benchmark(directory)
            rows = [{"scene": "hm3d_00815", "episode_id": "4745", "success": 1.0, "spl": 0.8},
                    {"scene": "hm3d_00815", "episode_id": "4745", "success": 0.0, "spl": 0.0},
                    {"scene": "hm3d_00847", "episode_id": "3040", "success": None, "spl": None}]
            text = run_episodes.benchmark_report(directory, bench, rows, list(bench["cohort"]))
        line = next(row for row in text.splitlines() if row.startswith("| 00815 |"))
        self.assertIn("| 50.0 | 40.00 | 100.0 | 60.00 |", line)       # ours mean of 2 repeats, then DAgRL
        self.assertTrue(line.endswith("| 2/2 |"))
        self.assertIn("| DAgRL | 1/2 | 50.0 | 40.00 | 100.0 | 60.00 |", text)
        self.assertIn("No results in this set for: VLFM, DAgRL+OD.", text)

    def test_benchmark_needs_ovon_and_no_random_draw(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = str(self._set(tmp))
            base = ["run", "--episodes", tmp, "--benchmark", directory, "--dry-run", "--out", tmp]
            self.assertEqual(run_episodes.main(base), 2)                               # hybrid protocol
            self.assertEqual(run_episodes.main(base + ["--protocol", "ovon", "--sample", "3"]), 2)
            self.assertEqual(run_episodes.main(base + ["--protocol", "ovon", "--seed", "5"]), 2)
            self.assertEqual(run_episodes.main(["run", "--episodes", tmp, "--benchmark", tmp + "/missing",
                                                "--protocol", "ovon", "--dry-run", "--out", tmp]), 2)


class LaunchInterruptTest(unittest.TestCase):
    # 2026-12-18 WangZX: while the sweep stops its sim after a SIGINT, further SIGINTs are ignored
    def test_second_sigint_does_not_abort_the_cleanup(self):
        import os
        import signal
        seen = {}

        def stop(scene, before=None):
            os.kill(os.getpid(), signal.SIGINT)          # a second STOP SWEEP during the cleanup
            seen["handler"] = signal.getsignal(signal.SIGINT)
            return 1

        real_stop, real_grace = run_episodes.stop_scene_operations, run_episodes.STOP_GRACE_S
        run_episodes.stop_scene_operations, run_episodes.STOP_GRACE_S = stop, 5.0
        try:
            with tempfile.TemporaryFile("w+") as out:
                import threading
                threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
                with self.assertRaises(KeyboardInterrupt):
                    run_episodes.launch(["sleep", "30"], None, None, out, 60, scene="hm3d_00815")
                out.seek(0)
                log = out.read()
        finally:
            run_episodes.stop_scene_operations, run_episodes.STOP_GRACE_S = real_stop, real_grace
        self.assertIs(seen["handler"], signal.SIG_IGN)
        self.assertIn("1 hm3d_00815 operation(s) stopped after it", log)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)


class SettleTest(unittest.TestCase):
    # 2026-12-18 WangZX: OVON runs end FEED_TOUR_END_SETTLE_S after STOP (default OVON_SETTLE_S), hybrid keeps the config
    def _dry(self, *extra):
        import contextlib
        import io
        with tempfile.TemporaryDirectory() as tmp:
            content = Path(tmp) / "val_unseen" / "content"
            content.mkdir(parents=True)
            with gzip.open(content / "4ok3usBNeis.json.gz", "wt") as fh:
                json.dump({"episodes": [_episode()]}, fh)
            seen = {}
            real = run_episodes.spawn_env
            run_episodes.spawn_env = lambda ep, extra=None, protocol="hybrid": seen.update(extra or {}) or real(
                ep, extra, protocol)
            real_report = run_episodes.report_scenes
            run_episodes.report_scenes = lambda episodes, root, local=None: (episodes, [])
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run_episodes.main(["run", "--episodes", tmp, "--splits", "val_unseen", "--repeats", "1",
                                       "--all-floors", "--dry-run", "--out", tmp + "/out", *extra])
            finally:
                run_episodes.spawn_env, run_episodes.report_scenes = real, real_report
            return seen

    def test_ovon_defaults_to_a_short_settle_and_hybrid_keeps_the_config(self):
        self.assertEqual(self._dry("--protocol", "ovon")["FEED_TOUR_END_SETTLE_S"], "10")
        self.assertNotIn("FEED_TOUR_END_SETTLE_S", self._dry())
        self.assertEqual(self._dry("--settle", "45")["FEED_TOUR_END_SETTLE_S"], "45")


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: tools.ovon.publish -- light files only, machine paths stripped, scene keys kept.
# *****
class PublishTest(unittest.TestCase):
    def test_set_keeps_light_files_and_strips_paths(self):
        from tools.ovon import publish
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src" / "s1", Path(tmp) / "dst"
            (src / "dagger" / "trajectories" / "00815-h1z").mkdir(parents=True)
            (src / "scenes").mkdir()
            (src / "vlfm" / "run-abc").mkdir(parents=True)
            (src / "manifest.json").write_text(json.dumps({"split": "val_unseen", "episodes": [
                {"scene_id": "hm3d/val/00815-h1z/h1z.basis.glb", "episode_id": "1", "target": "bed"}]}))
            (src / "dagger" / "episodes.json").write_text(json.dumps([{
                "scene_id": "/home/u/x/results/ovon-comparison/s1/scenes/hm3d/val//00815-h1z/h1z.basis.glb",
                "episode_id": "1", "target": "bed", "success": 1, "spl": 0.5}]))
            (src / "dagger" / "trajectories" / "00815-h1z" / "1.json").write_text(json.dumps({"points": [[0, 0, 0]]}))
            (src / "dagger" / "siglip.pkl").write_bytes(b"x")
            (src / "vlfm" / "run-abc" / "compose.override.json").write_text("{}")
            (src / "report.md").write_text("see /home/u/x/results/a.md")
            out, n = publish.publish_set("s1", Path(tmp) / "src", dst)
            files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
            self.assertEqual(files, ["dagger/episodes.json", "dagger/trajectories/00815-h1z/1.json",
                                     "manifest.json"])                       # no reports by default
            out, n = publish.publish_set("s1", Path(tmp) / "src", dst, reports=True)
            row = json.loads((out / "dagger" / "episodes.json").read_text())[0]
            self.assertEqual(row["scene_id"], "hm3d/val/00815-h1z/h1z.basis.glb")
            self.assertNotIn("/home/", (out / "report.md").read_text())

    def test_run_keeps_bundle_names_only(self):
        from tools.ovon import publish
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "src" / "r1"
            src.mkdir(parents=True)
            (src / "results.json").write_text(json.dumps({
                "meta": {"episodes_file": "/home/u/ovon/hm3d", "protocol": "ovon"},
                "rows": [{"scene": "hm3d_00815", "episode_id": "1", "success": 1.0, "spl": 0.4,
                          "bundle": "/home/u/ws/results/20261217_x_hm3d_00815", "duration_s": 10.0}],
                "aggregate": {"scored_runs": 1, "success_rate": 1.0, "spl_mean": 0.4}}))
            out, n = publish.publish_run("r1", None, Path(tmp) / "src", Path(tmp) / "dst")
            doc = json.loads((out / "results.json").read_text())
            self.assertEqual(n, 1)
            self.assertEqual(doc["rows"][0]["bundle"], "20261217_x_hm3d_00815")
            self.assertNotIn("/home/", (out / "results.json").read_text())
