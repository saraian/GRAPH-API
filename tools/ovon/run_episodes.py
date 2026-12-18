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
import signal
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


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: --sample N: N distinct scenes drawn at random, one random episode in each, so successive sweeps do not
#         keep testing the same five scenes. The seed is printed and stored in results.json (meta.sample); the
#         same --seed reproduces the draw. Applied after the same-floor filter.
# *****
def sample_episodes(episodes, n, seed):
    """Pick n distinct scenes at random (seeded) and one random episode per scene."""
    import random
    rng = random.Random(int(seed))
    by_scene = {}
    for episode in episodes:
        by_scene.setdefault(episode["scene"], []).append(episode)
    scenes = sorted(by_scene)
    picked = rng.sample(scenes, min(int(n), len(scenes)))
    return [rng.choice(by_scene[name]) for name in picked]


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


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: --benchmark DIR: run the episodes of a baseline comparison set (results/ovon-comparison/<name>, made by
#         tools.baselines.ovon_compare prepare) under the OVON protocol, in manifest order (--limit N = its first
#         N), so the numbers can sit next to DAgRL / VLFM / DAgRL+OD on exactly the same episodes. The set fixes
#         the split and the episodes: --sample / --seed / --episode / --scenes / --one-per-scene are refused and
#         the same-floor filter is not applied (the baselines ran every episode of the set). After every run
#         <out>/benchmark_report.md is rewritten: ours = per-episode mean over the scored repeats, baselines from
#         <DIR>/<method>/episodes.json (a method without results shows as "-").
# *****
def benchmark_dir(text):
    path = Path(text)
    return path if path.is_absolute() else ROOT / path


def load_benchmark(directory):
    """-> {split, tokens ["hm3d_00815:4745", ...], keys {(scene, id): manifest key}, cohort} of a comparison set."""
    manifest = json.loads((Path(directory) / "manifest.json").read_text())
    tokens, keys, cohort = [], {}, {}
    for row in manifest["episodes"]:
        key = (Path(row["scene_id"]).parent.name, str(row["episode_id"]))
        scene = _scene_arg(key[0].split("-", 1)[0])
        tokens.append(f"{scene}:{key[1]}")
        keys[(scene, key[1])] = key
        cohort[key] = row
    return {"split": manifest["split"], "tokens": tokens, "keys": keys, "cohort": cohort}


def benchmark_report(directory, bench, rows, selected):
    """Markdown: our per-episode SR / SPL (mean over scored repeats) beside the baselines of the set."""
    from tools.baselines import ovon_compare as oc
    cohort = bench["cohort"]
    baselines = {}
    for method, label in oc.METHODS.items():
        try:
            baselines[label] = oc.baseline_scores(oc.baseline_results_path(Path(directory), method), cohort)
        except (OSError, ValueError) as exc:
            print(f"!! benchmark: {label} results unreadable ({exc})", file=sys.stderr)
            baselines[label] = {}
    ours, runs = {}, {}
    for row in rows:
        key = bench["keys"].get((row["scene"], str(row["episode_id"])))
        runs.setdefault(key, [0, 0])
        runs[key][1] += 1
        if row.get("success") is not None and row.get("spl") is not None:
            runs[key][0] += 1
            ours.setdefault(key, []).append((float(row["success"]), float(row["spl"])))
    ours = {key: oc.mean_scores(values) for key, values in ours.items()}
    systems = ["Ours", *baselines]
    lines = [f"**OVON benchmark {Path(directory).name} ({bench['split']}) - {len(selected)} episodes - "
             "SR and SPL on a 0-100 scale; ours = mean over scored repeats**", "",
             "| Scene | Episode ID | Target | " + " | ".join(f"{s} SR | {s} SPL" for s in systems)
             + " | Ours scored/runs |",
             "|---|---:|---|" + "---:|" * (2 * len(systems)) + "---:|"]
    for key in selected:
        cells = [oc.cells(ours.get(key)), *(oc.cells(scores.get(key)) for scores in baselines.values())]
        scored, total = runs.get(key, (0, 0))
        lines.append(f"| {key[0].split('-')[0]} | {key[1]} | {cohort[key]['target']} | " + " | ".join(cells)
                     + f" | {scored}/{total} |")
    lines += ["", "| Baseline | Matched episodes | Ours SR | Ours SPL | Baseline SR | Baseline SPL |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, scores in baselines.items():
        pairs = [(ours[key], scores[key]) for key in selected if key in ours and key in scores]
        means = (" | ".join(oc.cells(oc.mean_scores(series)) for series in zip(*pairs)) if pairs
                 else "- | - | - | -")
        lines.append(f"| {label} | {len(pairs)}/{len(selected)} | {means} |")
    missing = [label for label, scores in baselines.items() if not scores]
    if missing:
        lines += ["", "No results in this set for: " + ", ".join(missing) + "."]
    return "\n".join(lines).replace("—", "-") + "\n"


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


# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Evaluation protocol (--protocol). "hybrid": this runner's own launch (--scene / --target, FEED_SPAWN_*,
#         FEED_GT_TARGETS) and scoring (Euclidean distance, 1.0 m, no STOP), with the configured executor.
#         "ovon": the HM3D-OVON protocol of graphapi_cli/ovon.py (boxer_and_merge_patch 241a569): the launch is
#         `graphapi run sim --ovon-episodes <content file> --episode-id <id>`, which takes the scene, target,
#         spawn and ground truth from the episode and runs the primitive executor with discrete actions; the
#         feed scores STOP within 0.25 m of a goal viewpoint under a 500-action budget into ovon_metrics.json.
#         The feed side of that protocol is not in the repository yet, so a run without ovon_metrics.json is
#         recorded as not scored instead of as a failure.
# *****
PROTOCOLS = ("hybrid", "ovon")
OVON_SETTLE_S = 10.0                  # 2026-12-18 WangZX: tour-end settle under OVON (see cmd_run)

# *****
# Date: 2026-12-15
# Editor: WangZX
# Remark: Detection options of boxer_and_merge_patch (241a569): --detector (vlm | boxer), --focus-confirmation
#         (with parallel_confirmation), --boxer-frame-timeout, --frame-queue-max. They are merged over the base
#         run config into <out>/configs/run.yaml, which goes to `graphapi run sim --config`; config/local.yaml
#         overrides (VLM endpoint, key) are still merged on top by the launcher. No option given -> no derived
#         config and the command is exactly what it was. BOXER_CHECKPOINTS = boxer_worker._initialize's list.
# *****
BOXER_CHECKPOINTS = ("boxernet_hw960in2x6d768-c88128f8.ckpt",
                     "dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
                     "owlv2-base-patch16-ensemble.pt")


# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: --frontend picks the whole perception frontend in one choice:
#         vlm   = whole-scene VLM boxes + VitSAM on every frame (the original pipeline, task-driven 3DSG off);
#         boxer = Sara's Boxer (generic OWLv2 + BoxerNet + per-frame VLM semantics, focus confirmation on);
#         task  = ours, ObjectNav task-driven OWLv2 (task vocabulary) + BoxerNet 3D boxes, VLM for confirmation only.
#         apply_frontend sets --detector / --focus-confirmation to match and refuses a contradicting --detector.
# *****
FRONTENDS = ("vlm", "boxer", "task")
FRONTEND_NAMES = {"vlm": "full VLM (whole-scene VLM + VitSAM)",
                  "boxer": "Boxer: generic OWLv2 + BoxerNet 3D boxes + per-frame VLM labels",
                  "task": "task-driven OWLv2 + BoxerNet 3D boxes (VLM confirms the target only)"}


def apply_frontend(args):
    """Align --detector / --focus-confirmation with --frontend; -> None, or why the options contradict."""
    frontend = getattr(args, "frontend", "") or ""
    if not frontend:
        return None
    detector = "boxer" if frontend == "boxer" else "vlm"
    if args.detector and args.detector != detector:
        return f"--frontend {frontend} contradicts --detector {args.detector}"
    args.detector = detector
    if frontend == "boxer":
        args.focus_confirmation = True
    return None


def detection_overrides(args):
    """-> the config overrides the detection options ask for ({} when none is given)."""
    ov = {}
    frontend = getattr(args, "frontend", "") or ""
    if frontend:                          # 2026-12-18 WangZX: task-driven 3DSG only for the "task" frontend
        td = {"enabled": frontend == "task"}
        if frontend == "task":
            td["geometry"] = "boxernet"
        ov.setdefault("task", {}).setdefault("objectnav", {})["task_driven_3dsg"] = td
    if args.detector:
        ov.setdefault("perception", {})["detector"] = args.detector
    if args.frame_queue_max:
        ov.setdefault("perception", {})["frame_queue_max"] = int(args.frame_queue_max)
    if args.focus_confirmation:
        ov.setdefault("task", {}).setdefault("objectnav", {}).update(focus_confirmation=True,
                                                                    parallel_confirmation=True)
    if args.observe_wait:                 # 2026-12-16 WangZX: on | off; empty = the config value
        ov.setdefault("task", {}).setdefault("objectnav", {})["observe_wait"] = {
            "enabled": args.observe_wait == "on"}
    timeout = args.boxer_frame_timeout
    if timeout is None and args.detector == "boxer":
        timeout = 20.0                    # the OVON launch's default (graphapi_cli/launch.py)
    if timeout is not None:
        ov.setdefault("vlm", {})["boxer_frame_timeout_s"] = float(timeout)
    return ov


def _deep_merge(base, extra):
    out = dict(base)
    for key, value in extra.items():
        out[key] = _deep_merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) \
            else value
    return out


def derived_config(base, overrides, out):
    """Write <out>/configs/run.yaml = base run config + overrides; -> its path."""
    import yaml        # the CLI image has it; the host may not
    path = Path(base) if base else ROOT / "config" / "graphapi.yaml"
    cfg = yaml.safe_load(path.read_text()) or {}
    target = Path(out) / "configs" / "run.yaml"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# generated by tools/ovon/run_episodes.py from " + str(path) + "\n"
                      + yaml.safe_dump(_deep_merge(cfg, overrides), sort_keys=False, allow_unicode=True))
    return target


def boxer_missing(root=ROOT):
    """-> the Boxer checkpoints missing from models/boxer/ckpts (or $BOXER_CHECKPOINT_DIR)."""
    ckpts = Path(os.environ.get("BOXER_CHECKPOINT_DIR") or Path(root) / "models" / "boxer" / "ckpts")
    return [name for name in BOXER_CHECKPOINTS if not (ckpts / name).is_file()]


def command_for(episode, mode, schedule_path, config, executor="", protocol="hybrid"):
    if protocol == "ovon" and mode != "schedule":
        if not episode.get("source"):
            raise ValueError(f"episode {episode['episode_id']}: no per-scene content file for --ovon-episodes")
        cmd = [str(ROOT / "graphapi"), "run", "sim", "--no-record",
               "--ovon-episodes", str(episode["source"]), "--episode-id", str(episode["episode_id"])]
        if config:
            cmd += ["--config", str(config)]
        return cmd                       # the OVON launch fixes the executor (primitive) itself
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


def spawn_env(episode, extra=None, protocol="hybrid"):
    env = {k: v for k, v in os.environ.items() if not k.startswith("FEED_SPAWN_")}
    # *****
    # Date: 2026-12-10
    # Editor: WangZX
    # Remark: HyLR lifecycle P0 -- the long-term memory of the sweep: GRAPH_API_MEMORY_DIR (the named snapshot,
    #         see cmd_run --memory) and GRAPH_API_MEMORY_WRITE=0 (--memory-freeze, ablation w/o cross-episode
    #         memory). Both are read by hylr_memory.py inside the container.
    # *****
    for key, value in (extra or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = str(value)
    if protocol == "ovon":               # 2026-12-15 WangZX: spawn and ground truth come from the OVON launch
        env.pop("FEED_GT_TARGETS", None)
        return env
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


def _fingerprint(path):
    """Short content hash of the memory layer, so two sweeps of the same name are comparable."""
    import hashlib
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
    except OSError:
        return "empty"


def _prepare_memory(args, workspace):
    """Lifecycle P0: the sweep's named long-term memory and the env its runs get.

    The snapshot lives in the workspace (/ws inside the container, mounted from the host), not under the
    results directory, because the container mounts the workspace and the run config points there. The first
    sweep under a name starts from a copy of the shared memory (<ws>/anchor_cache/online.json, the location
    used before 2026-12-10); later sweeps of that name continue it. --memory-fresh starts it empty.
    Returns (record for results.json, env extra).
    """
    name = str(getattr(args, "memory", "") or "").strip()
    frozen = bool(getattr(args, "memory_freeze", False))
    env = {"GRAPH_API_MEMORY_WRITE": "0"} if frozen else {}
    shared = workspace / "ws" / "anchor_cache" / "online.json"
    if not name or name == "default":
        return ({"name": None, "dir": str(shared.parent), "container_dir": "/ws/anchor_cache",
                 "where": "shared /ws/anchor_cache (no snapshot)", "frozen": frozen,
                 "fingerprint": _fingerprint(shared)}, env)
    host = workspace / "ws" / "memory" / _safe(name)
    host.mkdir(parents=True, exist_ok=True)
    if getattr(args, "memory_fresh", False):
        for old in host.glob("*.json"):
            old.unlink()
    elif not (host / "online.json").exists() and shared.exists():
        shutil.copy2(shared, host / "online.json")
    env["GRAPH_API_MEMORY_DIR"] = "/ws/memory/" + _safe(name)
    return ({"name": name, "dir": str(host), "container_dir": env["GRAPH_API_MEMORY_DIR"],
             "where": "named snapshot " + _safe(name), "frozen": frozen, "seeded_from": str(shared)
             if (host / "online.json").exists() else None,
             "fingerprint": _fingerprint(host / "online.json")}, env)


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


def write_benchmark_report(out, directory, bench, rows, selected):
    """Rewrite <out>/benchmark_report.md; -> its text, or "" when it could not be built (the sweep goes on)."""
    try:
        text = benchmark_report(benchmark_dir(directory), bench, rows, selected)
    except Exception as exc:              # a report error must not stop the sweep
        print(f"!! benchmark report not written: {exc}", file=sys.stderr)
        return ""
    (Path(out) / "benchmark_report.md").write_text(text)
    return text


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


def ovon_score(bundle):
    """-> this runner's score fields from the bundle's ovon_metrics.json (OVON protocol), or None.
    2026-12-15 WangZX: the feed writes the file with graphapi_cli.ovon.score_episode."""
    try:
        m = json.loads((Path(bundle) / "ovon_metrics.json").read_text())
    except (OSError, ValueError, TypeError):
        return None
    return {"success": float(m.get("success", 0)), "spl": m.get("spl"), "soft_spl": None,
            "dtg_m": m.get("distance_to_goal_m"), "d0_m": m.get("shortest_path_m"),
            "path_m": m.get("path_length_m"), "termination": m.get("termination"),
            "stop_called": m.get("stop_called"), "actions": m.get("actions"),
            "success_distance_m": m.get("success_distance_m")}


def end_reason(bundle):
    """-> how the feed ended the task (task_complete / task_failed / task_timeout), or None."""
    if not bundle:
        return None
    try:
        return json.loads((Path(bundle) / "feed_stats.json").read_text()).get("ended_reason")
    except (OSError, ValueError, AttributeError):
        return None


def stop_scene_operations(scene, before=None):
    """-> stop every sim operation for `scene` that is active or orphaned and return how many were stopped.

    Only sim operations of this scene are touched; a dashboard or another scene is left alone.
    2026-12-14 WangZX: orphans too (see sim_operations) -- a supervisor killed with the sweep leaves a FAILED
    operation whose containers keep the GPU, and `graphapi stop` is what removes them.
    """
    stopped = 0
    for op in sim_operations():
        if op["scene"] != scene or not (op["state"] in ("RUNNING", "DRAINING") or op["orphan"]):
            continue
        try:
            subprocess.run([str(ROOT / "graphapi"), "stop", op["id"]], cwd=str(ROOT),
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


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Orphaned sims. Stopping a sweep (SIGINT to its container) made subprocess.run SIGKILL the child
#         `graphapi run sim` 0.25 s later: the supervisor died before it stopped its sim, the operation turned
#         FAILED, and its containers kept the GPU lease. `graphapi status` lists active operations only, so the
#         next sweep saw a free GPU and had all five launches refused within seconds. Now the child runs in its
#         own session and gets ONE SIGINT with STOP_GRACE_S to stop its sim (graphapi stop after that), and an
#         orphan -- a sim operation that is not active but still has containers -- counts as busy. An orphan
#         left by a dashboard sweep that is no longer running is stopped; any other is reported with the
#         command that stops it.
# *****
ACTIVE_STATES = ("PREPARING", "RUNNING", "DRAINING")
SWEEP_ACTOR_PREFIX = "graphapi-ovon-sweep-"
STOP_GRACE_S = 180.0


def live_operations():
    """-> ids of the GRAPH-API operations that still have a running container (docker label)."""
    try:
        out = subprocess.run(["docker", "ps", "--filter", "label=graphapi.operation",
                              "--format", '{{.Label "graphapi.operation"}}'],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {line.strip() for line in (out.stdout or "").splitlines() if line.strip()}


def sim_operations():
    """-> [{id, scene, state, actor, orphan}] for every sim operation that is active or orphaned."""
    try:
        status = subprocess.run([str(ROOT / "graphapi"), "status", "--all", "--json"], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=60)
        rows = json.loads(status.stdout or "[]")
    except (OSError, subprocess.SubprocessError, ValueError):
        return []
    live = None
    out = []
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or row.get("mode") != "sim":
            continue
        state = str(row.get("state") or "")
        orphan = False
        if state not in ACTIVE_STATES:
            live = live_operations() if live is None else live
            orphan = row.get("operation_id") in live
            if not orphan:
                continue
        out.append({"id": row.get("operation_id"), "scene": row.get("scene"), "state": state,
                    "actor": row.get("actor") or "", "orphan": orphan})
    return out


def _container_running(name):
    try:
        out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", name],
                             capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == "true"


def clear_sweep_orphans(ops, log=print):
    """Stop the orphans whose supervisor was a dashboard sweep that no longer runs; -> the ids stopped."""
    stopped = []
    for op in ops:
        if not op["orphan"] or not op["actor"].startswith(SWEEP_ACTOR_PREFIX) or _container_running(op["actor"]):
            continue
        try:
            subprocess.run([str(ROOT / "graphapi"), "stop", op["id"]], cwd=str(ROOT),
                           capture_output=True, timeout=120)
        except (OSError, subprocess.SubprocessError):
            continue
        stopped.append(op["id"])
        log(f"stopped orphaned sim {op['id']} ({op['scene']}, {op['state']}): its sweep {op['actor']} "
            "is gone and its containers still held the GPU", flush=True)
    return stopped


def running_sims():
    """-> ["<operation> <scene> <state>", ...] for every sim operation that holds the GPU: the active ones and
    the orphans (state shown as ORPHANED(<state>), with the command that stops one). 2026-12-14 WangZX."""
    ops = sim_operations()
    if clear_sweep_orphans(ops):
        ops = sim_operations()
    return [f"{op['id']} {op['scene']} " + (f"ORPHANED({op['state']}): ./graphapi stop {op['id']}"
                                            if op["orphan"] else op["state"]) for op in ops]


def launch(command, env, cwd, out, timeout, scene=None, started=None):
    """subprocess.run for one sim launch, except when the sweep is interrupted (Ctrl-C, or SIGINT from the
    dashboard's STOP SWEEP): the child gets one SIGINT and STOP_GRACE_S to stop its own sim, then the scene's
    sim operations are stopped, and KeyboardInterrupt is raised again. 2026-12-14 WangZX."""
    proc = subprocess.Popen(command, env=env, cwd=cwd, stdout=out, stderr=subprocess.STDOUT,
                            start_new_session=True)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    except KeyboardInterrupt:
        # *****
        # Date: 2026-12-18
        # Editor: WangZX
        # Remark: Further SIGINTs (STOP SWEEP clicked again, Ctrl-C twice) are ignored until the sim is stopped:
        #         a second one used to kill the launcher early and a third one aborted stop_scene_operations,
        #         so the sweep exited and left its sim holding the GPU (seen 2026-12-18, sweep ..._150013).
        # *****
        previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            out.write(f"\n>>> sweep interrupted: SIGINT to the launcher, up to {STOP_GRACE_S:.0f} s to stop its sim"
                      " (further SIGINTs are ignored until it is stopped)\n")
            out.flush()
            try:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=STOP_GRACE_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            if scene:
                stopped = stop_scene_operations(scene, before=started)
                out.write(f">>> launcher exit {proc.returncode}; {stopped} {scene} operation(s) stopped after it\n")
                out.flush()
        finally:
            signal.signal(signal.SIGINT, previous)
        raise
    return proc


def wait_for_free_gpu(limit_s, poll_s=5.0, sleep=time.sleep):
    """-> [] once no sim operation is active, else the ones still active after limit_s."""
    deadline = time.monotonic() + max(0.0, float(limit_s))
    while True:
        busy = running_sims()
        if not busy or time.monotonic() >= deadline:
            return busy
        sleep(poll_s)


def _run_once(episode, mode, out, repeat, config, timeout, executor="", busy_wait_s=180.0, env_extra=None,
              protocol="hybrid"):
    schedule = write_schedule(episode, out) if mode == "schedule" else None
    command = command_for(episode, mode, schedule, config, executor, protocol)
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
                proc = launch(command, spawn_env(episode, env_extra, protocol), str(ROOT), fh, timeout,
                              scene=episode["scene"], started=started)     # 2026-12-14 WangZX: see launch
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
    bench = None
    if getattr(args, "benchmark", ""):    # 2026-12-18 WangZX: comparison set fixes split and episodes
        why = ("--benchmark needs --protocol ovon" if args.protocol != "ovon" else
               "--benchmark cannot be combined with --sample / --seed / --episode / --scenes / --one-per-scene"
               if (args.sample or args.seed is not None or args.episode or args.scenes or args.one_per_scene)
               else "")
        if not why:
            try:
                bench = load_benchmark(benchmark_dir(args.benchmark))
            except (OSError, ValueError, KeyError) as exc:
                why = f"--benchmark {args.benchmark}: no readable manifest.json ({exc})"
        if why:
            print("!! " + why, file=sys.stderr)
            return 2
        args.splits, args.episode, args.all_floors = bench["split"], list(bench["tokens"]), True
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
    sample = None
    if args.sample:
        if args.scenes or args.episode or args.limit or args.one_per_scene:
            print("!! --sample cannot be combined with --scenes / --episode / --limit / --one-per-scene",
                  file=sys.stderr)
            return 2
        seed = args.seed if args.seed is not None else int(time.time() * 1000) % 1000003
        episodes = sample_episodes(episodes, args.sample, seed)
        sample = {"n": args.sample, "seed": seed, "scenes": [e["scene"] for e in episodes],
                  "episodes": [f"{e['scene']}:{e['episode_id']}" for e in episodes]}
        print(f"sample: seed {seed} -> " + ", ".join(sample["episodes"])
              + f"  (repeat this draw with --seed {seed})")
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
    selected = []
    if bench:                             # 2026-12-18 WangZX: the comparison keys of the episodes that run
        selected = [bench["keys"][(e["scene"], str(e["episode_id"]))] for e in episodes]
        lost = len(bench["tokens"][:args.limit or None]) - len(selected)
        print(f"benchmark: {Path(args.benchmark).name} ({bench['split']}) -> "
              + ", ".join(f"{e['scene']}:{e['episode_id']}" for e in episodes)
              + (f"  ({lost} of the set not found on this machine)" if lost > 0 else ""))
    out = Path(args.out or (ROOT / "results" / "ovon" / _stamp()))
    out.mkdir(parents=True, exist_ok=True)
    # 2026-12-15 WangZX: detection options (derived run config) and the evaluation protocol
    why = apply_frontend(args)            # 2026-12-18 WangZX: --frontend vlm | boxer | task
    if why:
        print("!! " + why, file=sys.stderr)
        return 2
    if (args.detector == "boxer" or args.frontend == "task") and boxer_missing():
        print(f"!! --{'frontend task' if args.frontend == 'task' else 'detector boxer'}: missing checkpoints "
              + ", ".join(boxer_missing())
              + " -- run `git submodule update --init third_party/boxer`, "
              "`bash tools/download_boxer_checkpoints.sh` and `./graphapi setup sim --rebuild` first",
              file=sys.stderr)
        return 2
    # *****
    # Date: 2026-12-16
    # Editor: WangZX
    # Remark: The exploration controller now publishes confirmation_view_stamp at verify views. Focus
    #         confirmation needs the perception frame queue, so it defaults --frame-queue-max to 2 (the OVON
    #         launch's value); the target-focused parallel VLM call is Boxer-only, queue priority works for both.
    # *****
    if args.focus_confirmation:
        if not args.frame_queue_max:
            args.frame_queue_max = 2
        print("note: --focus-confirmation: frame queue " + str(args.frame_queue_max) + "; confirmation frames "
              "jump the queue at verify views" + ("" if args.detector == "boxer" else
              " (target-focused parallel VLM call needs --detector boxer)"))
    overrides = detection_overrides(args)
    config = str(derived_config(args.config, overrides, out)) if overrides else args.config
    if args.protocol == "ovon":
        print("protocol: ovon (primitive executor, discrete actions, STOP within 0.25 m, 500 actions); "
              "runs without ovon_metrics.json are not scored")
    # 2026-12-10 WangZX: lifecycle P0 -- resolve this sweep's long-term memory (see the argparse remark)
    workspace = _workspace(ROOT, args.local)
    memory, env_extra = _prepare_memory(args, workspace)
    if args.frame_queue_max:              # 2026-12-15 WangZX: the perception queue reads FRAME_QUEUE_MAX too
        env_extra = dict(env_extra or {}, FRAME_QUEUE_MAX=int(args.frame_queue_max))
    # *****
    # Date: 2026-12-18
    # Editor: WangZX
    # Remark: Tour-end settle (FEED_TOUR_END_SETTLE_S, the feed's wait after the episode ends; 90 s by config). It
    #         only lets the object manager finish its last merges for the saved map. Under the OVON protocol the
    #         score is final at STOP, so it defaults to OVON_SETTLE_S there; --settle S sets it for any protocol.
    # *****
    settle = args.settle if args.settle is not None else (OVON_SETTLE_S if args.protocol == "ovon" else None)
    if settle is not None:
        env_extra = dict(env_extra or {}, FEED_TOUR_END_SETTLE_S=f"{float(settle):g}")
    print(f"memory: {memory['where']}"
          + (f" (snapshot {memory['name']}, fingerprint {memory['fingerprint']})" if memory["name"] else "")
          + (" [frozen: no write-back]" if memory["frozen"] else ""))
    roots = _bundle_roots(ROOT, workspace)
    meta = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
            "episodes_file": str(Path(args.episodes).resolve()),
            "mode": args.mode, "repeats": args.repeats, "splits": args.splits,
            "executor": ("primitive (OVON launch)" if args.protocol == "ovon"
                         else args.executor or "config default"),
            # 2026-12-15 WangZX: evaluation protocol and detection options
            "protocol": args.protocol,
            "detection": {"frontend": (FRONTEND_NAMES[args.frontend] if args.frontend   # 2026-12-18 WangZX
                                       else "config default"),
                          "detector": args.detector or "config default (vlm)",
                          "focus_confirmation": bool(args.focus_confirmation),
                          "frame_queue_max": args.frame_queue_max or None,
                          "observe_wait": args.observe_wait or "config default",
                          "overrides": overrides, "config": config or "config/graphapi.yaml"},
            "tour_end_settle_s": settle if settle is not None else "config default (90)",   # 2026-12-18 WangZX
            "floors": "all" if args.all_floors else "same floor as the start only",   # 2026-12-03 WangZX
            "distance": ("geodesic to goal viewpoints, STOP required (ovon_metrics.json)" if args.protocol == "ovon"
                         else "euclidean"),
            "d0": "episode geodesic_distance when present",
            "bundle_roots": [str(r) for r in roots],
            "memory": memory,
            "sample": sample,                                     # 2026-12-14 WangZX: --sample draw
            # 2026-12-18 WangZX: --benchmark comparison set
            "benchmark": ({"directory": str(benchmark_dir(args.benchmark)), "split": bench["split"],
                           "episodes": [f"{e['scene']}:{e['episode_id']}" for e in episodes],
                           "report": str(out / "benchmark_report.md")} if bench else None)}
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
                                      config, args.executor, args.protocol)
                env = spawn_env(episode, env_extra, args.protocol)
                print(f"[{done}/{total}] DRY RUN: " + " ".join(command)
                      + (f"  (FEED_SPAWN_XYZ={env['FEED_SPAWN_XYZ']})" if "FEED_SPAWN_XYZ" in env else ""))
                continue
            print(f"[{done}/{total}] {episode['episode_id']} run {repeat}/{args.repeats} ...",
                  flush=True)
            run = _run_once(episode, args.mode, out, repeat, config, args.timeout, args.executor,
                            args.busy_wait, env_extra, args.protocol)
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
            elif args.protocol == "ovon":
                # 2026-12-15 WangZX: OVON protocol -- the feed's own scoring, nothing recomputed here
                score = ovon_score(bundle) or {
                    "success": None, "spl": None, "soft_spl": None, "dtg_m": None, "d0_m": None,
                    "path_m": None, "poses": len(poses),
                    # 2026-12-16 WangZX: the feed scores OVON since 4f7524d; no file = the run ended before that
                    "reason": "not scored: no ovon_metrics.json (the run ended before the feed scored it, "
                              "e.g. stopped by hand or crashed)"}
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
            if bench:
                write_benchmark_report(out, args.benchmark, bench, rows, selected)
            agg = payload["aggregate"]
            print(f"      {score.get('reason', '')} success={score.get('success')} spl={score.get('spl')} "
                  f"dtg={score.get('dtg_m')} path={score.get('path_m')} "
                  f"| mean so far success={agg['success_rate']} spl={agg['spl_mean']}", flush=True)
    if args.dry_run:
        return 0
    payload = write_results(out, meta, rows)
    print(f"\nwrote {out / 'results.json'}")
    print((out / "summary.txt").read_text())
    if bench:
        report = write_benchmark_report(out, args.benchmark, bench, rows, selected)
        if report:
            print(f"wrote {out / 'benchmark_report.md'}\n\n" + report)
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
    # 2026-12-14 WangZX: random scene draw (see sample_episodes)
    run.add_argument("--sample", type=int, default=0,
                     help="run N randomly drawn distinct scenes, one random same-floor episode each")
    run.add_argument("--seed", type=int, default=None,
                     help="seed of the --sample draw (default: time based, printed and stored in results.json)")
    run.add_argument("--busy-wait", type=float, default=180.0,
                     help="seconds to wait for a running sim (any scene) to release the GPU before a launch")
    run.add_argument("--timeout", type=int, default=1200,
                     help="seconds per run; a timed-out run is killed and scored as it stands")
    run.add_argument("--config", default="", help="run config to pass to --config")
    run.add_argument("--executor", default="", choices=("", "hybrid", "nav2", "primitive", "navmesh"),
                     help="ObjectNav motion executor; empty = task.executor of the config (hybrid)")
    run.add_argument("--local", default="", help="alternate config/local.yaml")
    # 2026-12-15 WangZX: evaluation protocol and the detection options of boxer_and_merge_patch (see PROTOCOLS)
    run.add_argument("--protocol", choices=PROTOCOLS, default="hybrid",
                     help="hybrid: this runner's launch and scoring (configured executor, 1.0 m, no STOP); "
                          "ovon: the HM3D-OVON protocol (primitive executor, STOP within 0.25 m, 500 actions, "
                          "scored by the feed into ovon_metrics.json)")
    run.add_argument("--frontend", choices=FRONTENDS, default="",
                     help="perception frontend: vlm (whole-scene VLM + VitSAM), boxer (generic OWLv2 + BoxerNet + "
                          "per-frame VLM), task (task-driven OWLv2 + BoxerNet); empty = the config value")
    run.add_argument("--detector", choices=("vlm", "boxer"), default="",
                     help="perception detector; empty = the config value (vlm)")
    run.add_argument("--focus-confirmation", action="store_true",
                     help="target-focused confirmation view, parallel to the exploration VLM (boxer only)")
    run.add_argument("--boxer-frame-timeout", type=float, default=None, metavar="S",
                     help="VLM budget per boxer frame, retries included (default 20 with --detector boxer)")
    run.add_argument("--frame-queue-max", type=int, default=0, metavar="N",
                     help="perception frame queue depth (FRAME_QUEUE_MAX); 0 = the config value")
    # 2026-12-16 WangZX: task.objectnav.observe_wait (wait at each stop for perception and the ranking)
    run.add_argument("--observe-wait", choices=("on", "off"), default="",
                     help="wait at each stop until perception has processed its frames; empty = the config value")
    run.add_argument("--settle", type=float, default=None, metavar="S",
                     help="tour-end settle after the episode ends (FEED_TOUR_END_SETTLE_S); default "
                          f"{OVON_SETTLE_S:g} s with --protocol ovon (score final at STOP), else the config (90 s)")
    # 2026-12-18 WangZX: baseline comparison set (see load_benchmark)
    run.add_argument("--benchmark", default="", metavar="DIR",
                     help="run the episodes of a comparison set (results/ovon-comparison/<name>, manifest order; "
                          "--limit N = its first N) under --protocol ovon and write benchmark_report.md next to "
                          "DAgRL / VLFM / DAgRL+OD")
    run.add_argument("--all-floors", action="store_true",
                     help="also run episodes whose goal objects are all on another storey (default: skipped)")
    # *****
    # Date: 2026-12-10
    # Editor: WangZX
    # Remark: HyLR lifecycle P0 -- the sweep's long-term memory (semantic prior + instance / recovery memories
    #         once P3/P4 land). --memory NAME: the sweep reads and writes <out>/memory/NAME; created on the
    #         first use from the container's default memory dir (/ws/anchor_cache) so a sweep starts from a
    #         known, named snapshot and every later sweep is reproducible. --memory-fresh starts it empty.
    #         --memory-freeze writes nothing (ablation "w/o cross-episode memory"). The previous behaviour
    #         (every run sharing /ws/anchor_cache) is --memory default.
    # *****
    run.add_argument("--memory", default="default",
                     help="named long-term memory snapshot of this sweep, under <out>/memory/NAME "
                          "(default: the shared /ws/anchor_cache, i.e. no snapshot)")
    run.add_argument("--memory-fresh", action="store_true",
                     help="start the named snapshot empty instead of copying the default memory into it")
    run.add_argument("--memory-freeze", action="store_true",
                     help="no long-term write-back during this sweep (ablation w/o cross-episode memory)")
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
