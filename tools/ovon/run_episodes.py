"""Run OVON benchmark episodes through this pipeline and save their OVON metrics.

    # 0. the episodes, downloaded from huggingface.co/datasets/nyokoyama/hm3d_ovon (hm3d.tar.gz,
    #    unpacked so that hm3d/ sits directly under .../data/datasets/ovon/). Only the val splits
    #    are used: the train split names scenes this machine does not have.

    # 1. look at what the episode file contains (no run)
    python3 -m tools.ovon.run_episodes convert \
        --episodes /home/wzx/HyLR/ovon/data/datasets/ovon/hm3d --out results/ovon/val

    # 2. run every episode 5 times (the default) and score each run
    python3 -m tools.ovon.run_episodes run \
        --episodes /home/wzx/HyLR/ovon/data/datasets/ovon/hm3d --out results/ovon/val --limit 5

    --splits defaults to "val_seen,val_unseen"; naming train is possible but those episodes
    cannot run here. Episodes whose scene is not under HM3D_ROOT are dropped with a warning.

    # 3. re-score a bundle that already exists
    python3 -m tools.ovon.run_episodes score --episodes episodes.json.gz --bundle results/<run> \
        --episode <episode_id>

WHAT IT WRITES
    <out>/plans/<episode_id>.json            where the episode starts, what it asks for, its goals
    <out>/schedules/<episode_id>.schedule.json   FEED_SCHEDULE for --mode schedule
    <out>/runs/<episode_id>/<n>.log          the run's own log
    <out>/results.json                       every repeat's metrics plus the aggregate
    <out>/summary.txt                        the aggregate, in a form a reader can paste

TWO MODES, and they measure different things:
    objectnav (default)  --task ObjectNav --target CATEGORY: the exploration controller searches
                         on its own. This is what the OVON numbers are about.
    schedule             --task Building --tour-schedule: a blind drive from the episode start to
                         its goal. Use it to measure what the pipeline builds along a known route,
                         never as a navigation result.

The spawn comes from the episode: FEED_SPAWN_XYZ / FEED_SPAWN_ROT_Q pin the agent where the file
says it starts, and the feed snaps the point to the navmesh and says by how much.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import episodes as ep_mod

DEFAULT_SPLITS = ",".join(ep_mod.DEFAULT_SPLITS)   # val_seen,val_unseen: train is not on this disk

ROOT = Path(__file__).resolve().parents[2]          # .../GRAPH-API
MODES = ("objectnav", "schedule")


def _stamp():
    return time.strftime("%Y%m%d_%H%M%S", time.localtime())


def _workspace(root, local_yaml=None):
    """-> the run workspace, from config/local.yaml when it names one."""
    try:
        import yaml        # the CLI image has it; the host may not
    except ImportError:
        return root / "graphapi_workspace"
    path = Path(local_yaml) if local_yaml else root / "config" / "local.yaml"
    try:
        data = yaml.safe_load(path.read_text()) or {}
        value = (data.get("paths") or {}).get("workspace")
    except (OSError, ValueError, AttributeError):
        return root / "graphapi_workspace"
    if not value:
        return root / "graphapi_workspace"
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _bundle_roots(root, workspace):
    """Every directory a finished run's bundle has been seen to land in."""
    # run_sim.sh puts the bundle at RESULTS_DIR/$RUN_ID, and the workspace's own results/ is
    # woven through to the container as /ws/results; the other two cover older layouts.
    return [workspace / "results", workspace / "ws" / "output", workspace / "output",
            root / "results"]


def find_bundle(roots, since, scene=None):
    """-> (bundle, mtime) of this run's bundle, or (None, None).

    The bundle's run id carries the scene it ran (`..._hm3d_00337`), so a run of hm3d_00861 can
    never be scored from a hm3d_00337 bundle that happened to be written nearby in time. Before
    this check a failed run was scored from a leftover bundle of another scene, and the numbers
    looked like a real, very bad result instead of the failed launch it was.
    """
    best, best_mtime = None, None
    for base in roots:
        if not base.is_dir():
            continue
        for candidate in base.rglob("frame_poses.jsonl"):
            try:
                modified = candidate.stat().st_mtime
            except OSError:
                continue
            # A pose file written before this run started belongs to a previous run. The minute
            # of slack covers a bundle created just before the command was issued.
            if modified < since - 5:
                continue
            if scene and scene not in candidate.parent.name:
                continue
            if best_mtime is None or modified > best_mtime:
                best, best_mtime = candidate.parent, modified
    return best, best_mtime


def _hm3d_root(root, local_yaml=None):
    """-> the HM3D root the pipeline resolves --scene against (env first, then local.yaml)."""
    value = os.environ.get("HM3D_ROOT", "").strip()
    if value:
        return Path(value)
    try:
        import yaml
    except ImportError:
        return None
    path = Path(local_yaml) if local_yaml else root / "config" / "local.yaml"
    try:
        data = yaml.safe_load(path.read_text()) or {}
        value = (data.get("paths") or {}).get("dataset")
    except (OSError, ValueError, AttributeError):
        return None
    if not value:
        return None
    path = Path(str(value)).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def report_scenes(episodes, root, local_yaml=None):
    """-> (kept, missing). An episode whose scene is not on disk cannot run at all."""
    hm3d = _hm3d_root(root, local_yaml)
    if hm3d is None:
        print("!! HM3D_ROOT is unknown (no HM3D_ROOT, no paths.dataset); scene check skipped",
              file=sys.stderr)
        return episodes, []
    missing, present = ep_mod.scenes_missing(episodes, hm3d)
    if missing:
        names = {name for name, _ in missing}
        print(f"!! {len(names)} scene(s) in the episode file are not under {hm3d}: "
              + ", ".join(sorted(names)[:8]) + (" ..." if len(names) > 8 else ""), file=sys.stderr)
        kept = [e for e in episodes if e["scene"] not in names]
    else:
        kept = episodes
        print(f"scenes: {len(present)} on disk, all {len({e['scene'] for e in episodes})} "
              f"episode scene(s) found")
    return kept, missing


def _scene_arg(text):
    text = str(text).strip()
    return text if text.startswith("hm3d_") else "hm3d_" + text


def _select_episodes(episodes, wanted):
    """--episode accepts "499" or "hm3d_00861:499".

    Episode ids are NOT unique across the OVON val set (4379 distinct ids over 6000 episodes), so
    a bare id picks every scene that uses it. Say so rather than silently running more runs than
    the caller asked for; "scene:id" is the unambiguous form.
    """
    picked = []
    for token in wanted:
        text = str(token).strip()
        if ":" in text:
            scene, episode_id = text.split(":", 1)
            scene = _scene_arg(scene)
            match = [e for e in episodes
                     if e["scene"] == scene and e["episode_id"] == episode_id]
        else:
            match = [e for e in episodes if e["episode_id"] == text]
            if len(match) > 1:
                print(f"!! episode id {text} exists in {len(match)} scenes ("
                      + ", ".join(sorted({e['scene'] for e in match}))
                      + "); use scene:id to pick one", file=sys.stderr)
        if not match:
            print(f"!! no episode matches {text!r}", file=sys.stderr)
        picked.extend(match)
    return picked


def write_plan(episode, out):
    plans = out / "plans"
    plans.mkdir(parents=True, exist_ok=True)
    path = plans / f"{_safe(episode['episode_id'])}.json"
    path.write_text(json.dumps(ep_mod.plan_for(episode), indent=2))
    return path


def write_schedule(episode, out):
    schedules = out / "schedules"
    schedules.mkdir(parents=True, exist_ok=True)
    path = schedules / f"{_safe(episode['episode_id'])}.schedule.json"
    path.write_text(json.dumps(ep_mod.schedule_for(episode), indent=2))
    return path


def _safe(name):
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(name))


def command_for(episode, mode, schedule_path, config, executor=""):
    cmd = [str(ROOT / "graphapi"), "run", "sim", "--scene", episode["scene"], "--no-record"]
    if config:
        cmd += ["--config", str(config)]
    if mode == "schedule":
        cmd += ["--task", "Building", "--tour-schedule", str(schedule_path)]
    else:
        cmd += ["--task", "ObjectNav"]
        if episode["target"]:
            cmd += ["--target", episode["target"]]
        # 2026-12-02 WangZX: nav2 (default since the Sara merge) | primitive | navmesh; '' = config value
        if executor:
            cmd += ["--executor", executor]
    return cmd


def spawn_env(episode):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FEED_SPAWN_")}
    env["FEED_SPAWN_XYZ"] = ",".join(f"{v:.6f}" for v in episode["start"])
    rotation = episode.get("start_rotation") or []
    if len(rotation) == 4:
        env["FEED_SPAWN_ROT_Q"] = ",".join(f"{float(v):.6f}" for v in rotation)
    # *****
    # Date: 2026-12-03
    # Editor: WangZX
    # Remark: Ground-truth goal objects of the episode for the BEV overlay ONLY. The feed serves them on its own
    #         /gt_targets endpoint, which only the bridge's /bev_data reads; no ROS topic or node sees them.
    # *****
    env.pop("FEED_GT_TARGETS", None)
    # same-floor goal objects only (2026-12-03 WangZX): the other storeys are out of scope for now
    kept = [o for o in episode.get("goal_objects") or [] if o.get("same_floor") is not False]
    if kept:
        env["FEED_GT_TARGETS"] = json.dumps({
            "category": episode.get("target"),
            "objects": [[round(v, 3) for v in o["position"]] for o in kept],
            # view point per object (habitat frame) the hover image is rendered from; null = feed picks one
            "views": [[round(v, 3) for v in o["view"]] if o.get("view") else None for o in kept]})
    return env


def aggregate(rows):
    def mean(values):
        values = [v for v in values if isinstance(v, (int, float))]
        return round(sum(values) / len(values), 4) if values else None

    scored = [r for r in rows if r.get("success") is not None]
    return {
        "episodes": len({r["episode_id"] for r in rows}),
        "runs": len(rows),
        "scored_runs": len(scored),
        "success_rate": mean([r["success"] for r in scored]),
        "spl_mean": mean([r["spl"] for r in scored]),
        "soft_spl_mean": mean([r["soft_spl"] for r in scored]),
        "dtg_mean_m": mean([r["dtg_m"] for r in scored]),
        "path_mean_m": mean([r["path_m"] for r in rows]),
    }


def write_results(out, meta, rows):
    payload = dict(meta)
    payload["rows"] = rows
    payload["aggregate"] = aggregate(rows)
    (out / "results.json").write_text(json.dumps(payload, indent=2))
    lines = [f"OVON episodes: {meta['episodes_file']}", f"mode: {meta['mode']}",
             f"repeats: {meta['repeats']}", ""]
    agg = payload["aggregate"]
    lines.append(f"episodes {agg['episodes']}  runs {agg['runs']}  scored {agg['scored_runs']}")
    for key in ("success_rate", "spl_mean", "soft_spl_mean", "dtg_mean_m", "path_mean_m"):
        value = agg.get(key)
        lines.append(f"  {key:16s} {'—' if value is None else value}")
    per_episode = {}
    for row in rows:
        per_episode.setdefault(row["episode_id"], []).append(row)
    lines.append("")
    for episode_id in sorted(per_episode):
        rows_e = per_episode[episode_id]
        succ = [r["success"] for r in rows_e if r.get("success") is not None]
        spl = [r["spl"] for r in rows_e if r.get("spl") is not None]
        lines.append(f"{episode_id}: success {sum(succ)}/{len(succ) if succ else 0}"
                     + (f", mean SPL {sum(spl)/len(spl):.3f}" if spl else ""))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    return payload


def cmd_convert(args):
    episodes = ep_mod.load_episodes(args.episodes, args.splits)
    episodes, _missing = report_scenes(episodes, ROOT, args.local)
    if args.limit:
        episodes = episodes[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for episode in episodes:
        write_plan(episode, out)
        write_schedule(episode, out)
        goals = len(episode["goals"])
        print(f"{episode['episode_id']}: scene {episode['scene']} target {episode['target']!r} "
              f"goals {goals} start {episode['start']}")
    print(f"\n{len(episodes)} episode(s) written to {out}/plans and {out}/schedules")
    return 0


def cmd_score(args):
    # Ids repeat across scenes, so "scene:id" picks one; a bare id must match exactly one.
    matches = _select_episodes(ep_mod.load_episodes(args.episodes, args.splits), [args.episode])
    if len(matches) != 1:
        print(f"!! {args.episode!r} matches {len(matches)} episodes; use scene:id, "
              f"e.g. hm3d_00861:499", file=sys.stderr)
        return 2
    episode = matches[0]
    poses = ep_mod.read_poses(args.bundle)
    result = ep_mod.score_episode(episode, poses)
    print(json.dumps(result, indent=2))
    return 0


def end_reason(bundle):
    """-> how the feed ended the task (task_complete / task_failed / task_timeout), or None."""
    if not bundle:
        return None
    try:
        return json.loads((Path(bundle) / "feed_stats.json").read_text()).get("ended_reason")
    except (OSError, ValueError, AttributeError):
        return None


def stop_scene_operations(scene, before=None):
    """-> stop every RUNNING sim operation for `scene` and return how many were stopped.

    `graphapi status` prints OPERATION / MODE / STATE / INPUT, one row per operation. Only rows
    that are a sim of this scene are touched; a dashboard or another scene is left alone.
    """
    try:
        status = subprocess.run([str(ROOT / "graphapi"), "status"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return 0
    stopped = 0
    for line in (status.stdout or "").splitlines()[1:]:
        parts = line.split()
        if len(parts) < 4 or parts[1] != "sim" or parts[3] != scene:
            continue
        if parts[2] not in ("RUNNING", "DRAINING"):
            continue
        try:
            subprocess.run([str(ROOT / "graphapi"), "stop", parts[0]], cwd=str(ROOT),
                           capture_output=True, timeout=120)
            stopped += 1
        except (OSError, subprocess.SubprocessError):
            pass
    return stopped


# *****
# Date: 2026-12-03
# Editor: WangZX
# Remark: Wait for the GPU before each launch. `graphapi stop` returns before the stopped sim has released its
#         lease, so the episode after a timed-out one was refused ("resource is owned by another GRAPH-API
#         operation", exit 2 in ~1 s) -- three episodes in a row on 2026-12-03 never started. The runner now
#         waits until no sim operation is listed (any scene: one GPU), and a launch refused for that reason is
#         retried after another wait. A sim that stays up longer than busy_wait_s (someone else's run) makes the
#         episode "not started: GPU busy" rather than a failed search.
# *****
BUSY_MARK = "owned by another GRAPH-API operation"
LAUNCH_RETRIES = 3


def running_sims():
    """-> ["<operation> <scene> <state>", ...] for every sim operation `graphapi status` lists as active."""
    try:
        status = subprocess.run([str(ROOT / "graphapi"), "status"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in (status.stdout or "").splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 4 and parts[1] == "sim" and parts[2] in ("PREPARING", "RUNNING", "DRAINING"):
            out.append(f"{parts[0]} {parts[3]} {parts[2]}")
    return out


def wait_for_free_gpu(limit_s, poll_s=5.0, sleep=time.sleep):
    """-> [] once no sim operation is active, else the ones still active after limit_s."""
    deadline = time.monotonic() + max(0.0, float(limit_s))
    while True:
        busy = running_sims()
        if not busy or time.monotonic() >= deadline:
            return busy
        sleep(poll_s)


def _run_once(episode, mode, out, repeat, config, timeout, executor="", busy_wait_s=180.0):
    schedule = write_schedule(episode, out) if mode == "schedule" else None
    command = command_for(episode, mode, schedule, config, executor)
    log_dir = out / "runs" / _safe(episode["episode_id"])
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{repeat}.log"
    started = time.time()
    exit_code, note = None, None
    busy = wait_for_free_gpu(busy_wait_s)
    if busy:
        log.write_text(" ".join(command) + "\n" + f"not started: GPU busy after {busy_wait_s:.0f}s: {busy}\n")
        return {"exit_code": None, "note": f"not started: GPU busy ({', '.join(busy)})", "log": str(log),
                "started": started, "duration_s": round(time.time() - started, 1)}
    with log.open("w") as fh:
        fh.write(" ".join(command) + "\n")
        try:
            for attempt in range(1, LAUNCH_RETRIES + 1):
                started = time.time()
                mark = fh.tell()
                proc = subprocess.run(command, env=spawn_env(episode), cwd=str(ROOT),
                                      stdout=fh, stderr=subprocess.STDOUT, timeout=timeout)
                exit_code = proc.returncode
                fh.flush()
                with log.open() as tail:
                    tail.seek(mark)
                    refused = BUSY_MARK in tail.read()
                if exit_code == 0 or not refused or attempt == LAUNCH_RETRIES:
                    if refused:
                        note = f"not started: GPU still busy after {attempt} launch attempts"
                    break
                fh.write(f"\n>>> launch refused (GPU busy), waiting and retrying ({attempt}/{LAUNCH_RETRIES})\n")
                fh.flush()
                wait_for_free_gpu(busy_wait_s)
        except subprocess.TimeoutExpired:
            note = f"timeout after {timeout}s"
            # Killing this process does NOT stop the sim container it started; the container keeps
            # GPU:0 and every following episode is then refused with "resource is owned by another
            # GRAPH-API operation". Stop the operation by name, and say whether that worked.
            stopped = stop_scene_operations(episode["scene"], before=started)
            note += f"; stopped {stopped} operation(s)"
            left = wait_for_free_gpu(busy_wait_s)   # 2026-12-03 WangZX: released before the next episode
            if left:
                note += f"; still active after {busy_wait_s:.0f}s: {left}"
        except OSError as exc:
            note = f"{type(exc).__name__}: {exc}"
    return {"exit_code": exit_code, "note": note, "log": str(log),
            "started": started, "duration_s": round(time.time() - started, 1)}


def cmd_run(args):
    episodes = ep_mod.load_episodes(args.episodes, args.splits)
    episodes, _missing = report_scenes(episodes, ROOT, args.local)
    if args.scenes:
        wanted = {_scene_arg(s) for s in args.scenes.split(",") if s.strip()}
        episodes = [e for e in episodes if e["scene"] in wanted]
    if args.episode:
        episodes = _select_episodes(episodes, args.episode)
    # *****
    # Date: 2026-12-03
    # Editor: WangZX
    # Remark: Same-floor episodes only (default): the pipeline runs on the start's storey, so an episode whose
    #         every goal object is on another storey cannot be solved. --all-floors keeps them. Applied before
    #         --one-per-scene, so a scene contributes its first same-floor episode.
    # *****
    if not args.all_floors:
        before = len(episodes)
        episodes = [e for e in episodes if ep_mod.same_floor(e)]
        if before != len(episodes):
            print(f"same-floor episodes only: {before - len(episodes)} of {before} skipped "
                  f"(every goal object on another storey; --all-floors keeps them)")
    if args.one_per_scene:
        first = {}
        for episode in episodes:
            first.setdefault(episode["scene"], episode)
        episodes = [first[name] for name in sorted(first)]
    if args.limit:
        episodes = episodes[:args.limit]
    if not episodes:
        print("!! no episodes selected", file=sys.stderr)
        return 2
    out = Path(args.out or (ROOT / "results" / "ovon" / _stamp()))
    out.mkdir(parents=True, exist_ok=True)
    workspace = _workspace(ROOT, args.local)
    roots = _bundle_roots(ROOT, workspace)
    meta = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "episodes_file": str(Path(args.episodes).resolve()),
            "mode": args.mode, "repeats": args.repeats, "splits": args.splits,
            "executor": args.executor or "config default",
            "floors": "all" if args.all_floors else "same floor as the start only",   # 2026-12-03 WangZX
            "distance": "euclidean", "d0": "episode geodesic_distance when present",
            "bundle_roots": [str(r) for r in roots]}
    rows = []
    total = len(episodes) * args.repeats
    done = 0
    for episode in episodes:
        write_plan(episode, out)
        if args.mode == "schedule":
            write_schedule(episode, out)
        for repeat in range(1, args.repeats + 1):
            done += 1
            if args.dry_run:
                command = command_for(episode, args.mode,
                                      (out / "schedules" / f"{_safe(episode['episode_id'])}.schedule.json"),
                                      args.config, args.executor)
                print(f"[{done}/{total}] DRY RUN: " + " ".join(command)
                      + f"  (FEED_SPAWN_XYZ={spawn_env(episode)['FEED_SPAWN_XYZ']})")
                continue
            print(f"[{done}/{total}] {episode['episode_id']} run {repeat}/{args.repeats} ...",
                  flush=True)
            run = _run_once(episode, args.mode, out, repeat, args.config, args.timeout, args.executor,
                            args.busy_wait)
            # A run that was stopped or timed out still walked a path and is scored from it; only a
            # launch that left no bundle of this scene (stale lease, missing scene, no key) is
            # "did not start". Scoring that one would report a failed START as a failed SEARCH.
            bundle, _ = find_bundle(roots, run["started"], episode["scene"])
            poses = ep_mod.read_poses(bundle) if bundle else []
            if not poses:
                score = {"success": None, "spl": None, "soft_spl": None, "dtg_m": None,
                         "d0_m": None, "path_m": None, "poses": 0,
                         "reason": (run["note"] if str(run.get("note") or "").startswith("not started")
                                    else f"run did not start (exit {run['exit_code']}, no trajectory)")}
            else:
                score = ep_mod.score_episode(episode, poses)
            row_end = end_reason(bundle)
            row = {"episode_id": episode["episode_id"], "scene": episode["scene"],
                   "target": episode["target"], "repeat": repeat,
                   "bundle": str(bundle) if bundle else None,
                   "exit_code": run["exit_code"], "note": run["note"], "end_reason": row_end,
                   "duration_s": run["duration_s"]}
            row.update(score)
            rows.append(row)
            payload = write_results(out, meta, rows)
            agg = payload["aggregate"]
            print(f"      {score.get('reason', '')} success={score.get('success')} spl={score.get('spl')} "
                  f"dtg={score.get('dtg_m')} path={score.get('path_m')} "
                  f"| mean so far success={agg['success_rate']} spl={agg['spl_mean']}", flush=True)
    if args.dry_run:
        return 0
    payload = write_results(out, meta, rows)
    print(f"\nwrote {out / 'results.json'}")
    print((out / "summary.txt").read_text())
    return 0 if payload["aggregate"]["scored_runs"] else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run_episodes", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    convert = sub.add_parser("convert", help="write per-episode plans and schedules, run nothing")
    convert.add_argument("--episodes", required=True)
    convert.add_argument("--splits", default=DEFAULT_SPLITS)
    convert.add_argument("--local", default="", help="alternate config/local.yaml")
    convert.add_argument("--out", required=True)
    convert.add_argument("--limit", type=int, default=0)
    convert.set_defaults(func=cmd_convert)

    run = sub.add_parser("run", help="run each episode --repeats times and score every run")
    run.add_argument("--episodes", required=True)
    run.add_argument("--splits", default=DEFAULT_SPLITS)
    run.add_argument("--out", default="")
    run.add_argument("--repeats", type=int, default=5)
    run.add_argument("--mode", choices=MODES, default="objectnav")
    run.add_argument("--episode", action="append", default=[],
                     help='episode id, or "hm3d_00861:499" when the id is shared by scenes')
    run.add_argument("--scenes", default="", help="comma-separated scene list, e.g. 00861,00800")
    run.add_argument("--one-per-scene", action="store_true",
                     help="take the first episode of every selected scene (one object per scene)")
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--busy-wait", type=float, default=180.0,
                     help="seconds to wait for a running sim (any scene) to release the GPU before a launch")
    run.add_argument("--timeout", type=int, default=1200,
                     help="seconds per run; a timed-out run is killed and scored as it stands")
    run.add_argument("--config", default="", help="run config to pass to --config")
    run.add_argument("--executor", default="", choices=("", "hybrid", "nav2", "primitive", "navmesh"),
                     help="ObjectNav motion executor; empty = task.executor of the config (hybrid)")
    run.add_argument("--local", default="", help="alternate config/local.yaml")
    run.add_argument("--all-floors", action="store_true",
                     help="also run episodes whose goal objects are all on another storey (default: skipped)")
    run.add_argument("--dry-run", action="store_true")
    run.set_defaults(func=cmd_run)

    score = sub.add_parser("score", help="re-score one existing bundle")
    score.add_argument("--episodes", required=True)
    score.add_argument("--splits", default=DEFAULT_SPLITS)
    score.add_argument("--bundle", required=True)
    score.add_argument("--episode", required=True)
    score.set_defaults(func=cmd_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
