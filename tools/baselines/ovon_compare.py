"""Prepare matching OVON episodes and compare per-episode navigation scores."""

import argparse
from collections import defaultdict
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

from graphapi_cli.ovon import DAGRL_OD_DEPTH_MATCHED, DAGRL_OD_OUTPUTS, DAGRL_OD_UPDATED, latest_metrics, metrics_by_recency

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
METHODS = {
    "dagger": "DAgRL",
    "vlfm": "VLFM",
    "dagrl-od": "DAgRL+OD",
}
VALIDATION_SPLITS = ("val_unseen", "val_seen", "val_seen_synonyms")


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", encoding="utf-8") as stream:
        json.dump(data, stream, indent=None if path.suffix == ".gz" else 2)
        stream.write("\n")


def episode_key(row):
    return Path(row["scene_id"]).parent.name, str(row["episode_id"])


def prepare(directory, split, pairs, scenes):
    content = ROOT / "habitat/datasets/ovon/hm3d" / split / "content"
    by_scene = defaultdict(list)
    for pair in pairs:
        scene, separator, episode = pair.partition(":")
        if not (separator and scene.isalnum() and episode.isdecimal()):
            raise ValueError(f"expected scene key:episode ID, got {pair!r}")
        if episode in by_scene[scene]:
            raise ValueError(f"duplicate episode {pair}")
        by_scene[scene].append(episode)

    source_files = ([content / f"{scene}.json.gz" for scene in by_scene]
                    if pairs else sorted(content.glob("*.json.gz")))
    if not source_files:
        raise ValueError(f"no OVON scene files in {content}")
    cohort, subsets = {}, {}
    config = scenes / "hm3d_annotated_val_basis.scene_dataset_config.json"
    if not config.is_file():
        raise ValueError(f"missing HM3D validation scene config: {config}")
    for path in source_files:
        scene = path.name.removesuffix(".json.gz")
        doc = read_json(path)
        rows = {str(row["episode_id"]): row for row in doc["episodes"]}
        ids = by_scene[scene] if pairs else rows
        for episode_id in ids:
            row = rows.get(episode_id)
            if row is None:
                raise ValueError(f"episode {scene}:{episode_id} is absent from {split}")
            folder, eid = episode_key(row)
            mesh = scenes / folder / Path(row["scene_id"]).name
            for asset in (mesh, mesh.with_suffix(".navmesh")):
                if not asset.is_file():
                    raise ValueError(f"missing HM3D scene asset: {asset}")
            cohort[f"{scene}:{eid}"] = {
                "scene_id": row["scene_id"], "episode_id": eid, "target": row["object_category"],
            }
        subsets[scene] = dict(doc, episodes=[rows[eid] for eid in ids]) if pairs else path

    episodes = [cohort[pair] for pair in pairs] if pairs else sorted(
        cohort.values(), key=lambda row: (episode_key(row)[0], int(row["episode_id"])))
    manifest = {"split": split, "episodes": episodes}
    manifest_path = directory / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError(f"{manifest_path} already contains a different selection; choose another --directory")
    val = directory / "scenes/hm3d/val"
    val.parent.mkdir(parents=True, exist_ok=True)
    if not val.exists():
        val.symlink_to(scenes, target_is_directory=True)
    if val.resolve() != scenes:
        raise ValueError(f"{val} already points to a different scene directory")
    dataset = directory / "dataset/hm3d" / split
    write_json(dataset / f"{split}.json.gz", {"episodes": [], "goals_by_category": {}})
    for scene, doc in subsets.items():
        destination = dataset / "content" / f"{scene}.json.gz"
        if pairs:
            write_json(destination, doc)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                destination.symlink_to(doc)
            if destination.resolve() != doc.resolve():
                raise ValueError(f"{destination} already points to different episode data")
    write_json(manifest_path, manifest)
    print(f"{split} · {len(subsets)} scenes · {len(cohort)} episodes · {manifest_path}")


def metrics(row, episode):
    if row["target"] != episode["target"]:
        raise ValueError(f"target mismatch for {episode_key(row)}")
    success, spl = float(row["success"]), float(row["spl"])
    if success not in (0, 1) or not math.isfinite(spl) or not 0 <= spl <= success:
        raise ValueError(f"invalid Success/SPL for {episode_key(row)}")
    return success, spl


def graph_scores(split, cohort, paths):
    scores, runs = {}, {}
    files = paths or (p for bundle in sorted(RESULTS.glob("20*"), reverse=True)
                      if not bundle.is_symlink() and (p := bundle / "ovon_metrics.json").is_file())
    for path in files:
        row = read_json(path)
        key = episode_key(row)
        if Path(row["source"]).parent.parent.name != split or key not in cohort:
            if paths:
                raise ValueError(f"{path} is outside the comparison selection")
            continue
        if key in scores:
            if paths:
                raise ValueError(f"multiple GRAPH-API results for {key}")
            continue
        scores[key] = metrics(row, cohort[key])
        runs[key] = path.parent.name
    return scores, runs


def prepare_matched(directory, split, scenes):
    manifest = read_json(directory / "manifest.json")
    if manifest["split"] != split:
        raise ValueError(f"{directory} contains {manifest['split']}, expected {split}")
    cohort = {episode_key(row): row for row in manifest["episodes"]}
    scores, _ = graph_scores(split, cohort, [])
    if not scores:
        raise ValueError(f"no saved GRAPH-API metrics for {split}")
    pairs = [f"{scene.split('-', 1)[1]}:{eid}" for scene, eid in cohort if (scene, eid) in scores]
    prepare(directory / "matched", split, pairs, scenes)


def baseline_scores(path, cohort, *, subset=False):
    if not path.is_file():
        return {}
    rows = read_json(path)
    scores = {}
    for row in rows.values() if isinstance(rows, dict) else rows:
        key = episode_key(row)
        if subset and key not in cohort:
            continue
        if key not in cohort or key in scores:
            raise ValueError(f"{path} contains an unselected or repeated episode {key}")
        scores[key] = metrics(row, cohort[key])
    return scores


def mean_scores(scores):
    return tuple(sum(values) / len(values) for values in zip(*scores))


def cells(score):
    return "— | —" if score is None else f"{100 * score[0]:.1f} | {100 * score[1]:.2f}"


def baseline_results_path(directory, method):
    path = directory / method / "episodes.json"
    if method == "dagrl-od":
        candidates = [directory / output / "episodes.json" for output in DAGRL_OD_OUTPUTS]
        return next((candidate for candidate in candidates if candidate.is_file()), path)
    legacy = directory / "dagrl/episodes.json"
    return legacy if method == "dagger" and not path.is_file() and legacy.is_file() else path


def report(directory, paths, summary_only=False, *, last=None):
    manifest = read_json(directory / "manifest.json")
    cohort = {episode_key(row): row for row in manifest["episodes"]}
    split = manifest["split"]
    if last is None:
        graph, runs = graph_scores(split, cohort, paths)
        rows = [(key, graph.get(key), runs.get(key, "—")) for key in cohort]
        total, unit = len(cohort), "Episodes"
        print(f"**{split} · {total} episodes · SR and SPL on a 0–100 scale**\n")
        print(f"GRAPH-API results available for {len(graph)}/{total} episodes.\n")
    else:
        if paths:
            raise ValueError("--last cannot be combined with explicit GRAPH-API metrics files")
        if last < 1:
            raise ValueError("--last must be a positive integer")
        rows = []
        for path in metrics_by_recency(RESULTS):
            row = read_json(path)
            key = episode_key(row)
            if Path(row["source"]).parent.parent.name == split and key in cohort:
                rows.append((key, metrics(row, cohort[key]), path.parent.name))
                if len(rows) == last:
                    break
        total, unit = len(rows), "Runs"
        print(f"**{split} · Latest {total} GRAPH-API runs · SR and SPL on a 0–100 scale**\n")
        if total < last:
            print(f"Requested {last} runs. Found {total} scored runs in this comparison selection.\n")
    baselines = {label: baseline_scores(baseline_results_path(directory, method), cohort)
                 for method, label in METHODS.items()}
    print_comparison(rows, cohort, baselines, total, unit, summary_only)
    if baselines["DAgRL"]:
        print("\nDAgRL uses the public OVON checkpoint. PPO fine-tuning is unverified.")
    if baselines["DAgRL+OD"]:
        used = baseline_results_path(directory, "dagrl-od").parent.relative_to(directory)
        strategy = {
            DAGRL_OD_DEPTH_MATCHED: "updated target, depth normalized over 0.5–5 m",
            DAGRL_OD_UPDATED: "updated target, depth normalized over 0–10 m",
        }.get(used, "fixed target at handoff")
        print(f"\nDAgRL+OD is a reproduction using the public OVON checkpoint and RTNav's OWLv2 and PointNav ({strategy}).")


def print_comparison(rows, cohort, baselines, total, unit, summary_only, show_split=False):
    if not summary_only:
        systems = ["GRAPH-API", *baselines]
        headers = [f"{name} {metric}" for name in systems for metric in ("SR", "SPL")]
        print(("| Split " if show_split else "") + "| Scene | Episode ID | Target | "
              + " | ".join(headers) + " | GRAPH-API Run ID |")
        print(("|---" if show_split else "") + "|---|---:|---|" + "---:|" * len(headers) + "---|")
        for key, score, run in rows:
            results = " | ".join([cells(score), *(cells(scores.get(key)) for scores in baselines.values())])
            print((f"| {key[2]} " if show_split else "")
                  + f"| {key[0].split('-')[0]} | {key[1]} | {cohort[key]['target']} | {results} | {run} |")

    print(f"\n| Baseline | Matched {unit} | GRAPH-API SR | GRAPH-API SPL | Baseline SR | Baseline SPL |")
    print("|---|---:|---:|---:|---:|---:|")
    for name, scores in baselines.items():
        pairs = [(score, scores[key]) for key, score, _ in rows if score is not None and key in scores]
        means = " | ".join(cells(mean_scores(series)) for series in zip(*pairs)) if pairs else "— | — | — | —"
        print(f"| {name} | {len(pairs)}/{total} | {means} |")


def compare_recent(directory, count, scenes, *, dry_run=False, summary_only=False, methods=None):
    methods = tuple(methods or METHODS)
    rows, cohort = [], {}
    by_split = defaultdict(dict)
    for path in latest_metrics(RESULTS, count):
        run = read_json(path)
        split = Path(run["source"]).parent.parent.name
        if split not in VALIDATION_SPLITS:
            raise ValueError(f"{path}: unsupported OVON validation split {split!r}")
        key = episode_key(run)
        episode = by_split[split].setdefault(key, run)
        report_key = (*key, split)
        cohort[report_key] = episode
        rows.append((report_key, metrics(run, episode), path.parent.name))
        if dry_run:
            print(f"{path.parent.name} · {split} · {key[0]}:{key[1]} · {run['target']}")

    baselines = {METHODS[method]: {} for method in methods}
    comparison_root = RESULTS / "ovon-comparison"
    dagger = ROOT / "tools/baselines/run_ovon_dagrl.sh"
    for split, episodes in by_split.items():
        existing = comparison_root / split
        saved = (*sorted((directory / split).glob("*")), existing / "matched", existing)
        for method in methods:
            label = METHODS[method]
            scores = {}
            for candidate in saved:
                # The recent comparison uses a single DAgRL+OD configuration across splits.
                output = (candidate / DAGRL_OD_DEPTH_MATCHED / "episodes.json" if method == "dagrl-od"
                          else baseline_results_path(candidate, method))
                scores.update({key: score for key, score in baseline_scores(output, episodes, subset=True).items()
                               if key not in scores})
            needed = {key: episodes[key] for key in sorted(episodes.keys() - scores.keys())}
            print(f"{split} · {label} · {len(scores)} saved, {len(needed)} to evaluate", flush=True)
            if needed:
                pairs = [f"{scene.split('-', 1)[1]}:{eid}" for scene, eid in needed]
                digest = hashlib.sha256("\n".join(pairs).encode()).hexdigest()[:16]
                selection = directory / split / digest
                if dry_run:
                    continue
                prepare(selection, split, pairs, scenes)
                prepared = {episode_key(row): row for row in read_json(selection / "manifest.json")["episodes"]}
                if prepared.keys() != needed.keys():
                    raise ValueError(f"{selection}: the prepared OVON episodes do not match the recorded runs")
                for key, episode in prepared.items():
                    metrics(needed[key], episode)
                command = [str(dagger), "--directory", str(selection)]
                if method == "vlfm":
                    if not (selection / "dagger/siglip.pkl").is_file():
                        subprocess.run([*command, "--cache-only"], cwd=ROOT, check=True)
                    command = [sys.executable, "-m", "tools.baselines.run_ovon_vlfm", "--directory", str(selection)]
                elif method == "dagrl-od":
                    command.append("--object-detector")
                subprocess.run(command, cwd=ROOT, check=True)
                produced = baseline_scores(baseline_results_path(selection, method), needed)
                if produced.keys() != needed.keys():
                    raise ValueError(f"{selection}: {label} did not score every requested episode")
                scores.update(produced)
            baselines[label].update({(*key, split): score for key, score in scores.items()})

    if not dry_run:
        print(f"\n**Latest {count} GRAPH-API runs · {len(cohort)} distinct episodes · SR and SPL on a 0–100 scale**\n")
        print_comparison(rows, cohort, baselines, count, "Runs", summary_only, show_split=True)


def report_diagnostics(directory):
    original = directory / "dagrl-od/diagnostics/episodes.json"
    candidates = [directory / version / path for version in DAGRL_OD_OUTPUTS[:-1]
                  for path in ("diagnostics/episodes.json", "episodes.json")]
    rows = read_json(next((path for path in candidates if path.is_file()), original))
    print("| Scene | Episode ID | Target | First detection action | PointNav handoff action | Goal changes | Final goal distance (m) | STOP | Success |")
    print("|---|---:|---|---:|---:|---:|---:|---|---|")
    for row in rows:
        stats = row["diagnostics"]
        handoff = stats["handoff"]
        distance = stats["final_distance_to_goal_m"]
        changes = max(0, len(stats["pointnav_goals"]) - 1) if "pointnav_goals" in stats else "—"
        print(f"| {episode_key(row)[0].split('-')[0]} | {row['episode_id']} | {row['target']} "
              f"| {stats['first_detection_action'] or '—'} | {handoff['action'] if handoff else '—'} "
              f"| {changes} | {'—' if distance is None else f'{distance:.2f}'} "
              f"| {'yes' if stats['stop_called'] else 'no'} | {'yes' if row['success'] else 'no'} |")
    print(f"\nPointNav handoffs: {sum(row['diagnostics']['handoff'] is not None for row in rows)}/{len(rows)}.")


def run_dagger(directory, upstream, checkpoint, python, dry_run, check=False, detector_socket=None,
               diagnostics=False, cache_only=False):
    manifest = read_json(directory / "manifest.json")
    split = manifest["split"]
    method = "dagrl-od" if detector_socket else "dagger"
    output = directory / (DAGRL_OD_DEPTH_MATCHED if detector_socket else Path(method))
    if diagnostics:
        if not detector_socket:
            raise ValueError("--diagnostics requires a detector socket")
        output /= "diagnostics"
    scores = output / "episodes.json"
    trajectories = output / "trajectories"
    cache = directory / "dagger/siglip.pkl"
    legacy_cache = directory / "dagrl/siglip.pkl"
    if not cache.is_file() and legacy_cache.is_file():
        cache = legacy_cache
    dataset = directory / "dataset/hm3d" / split / f"{split}.json.gz"
    scene_config = directory / "scenes/hm3d/val/hm3d_annotated_val_basis.scene_dataset_config.json"
    config = upstream / "config/experiments/transformer_rl_finetune.yaml"
    for path in (dataset, scene_config, config, checkpoint):
        if not path.is_file():
            raise ValueError(f"missing DAgger input: {path}")
    existing_scores = scores if detector_socket else baseline_results_path(directory, method)
    if existing_scores.is_file() and not (dry_run or check or cache_only):
        raise ValueError(f"{existing_scores} already exists; preserve the result before rerunning")
    command = [
        python, str(Path(__file__).resolve().with_name("ovon_record.py")),
        "--output", str(trajectories), "--split", split,
        *(["--check"] if check else []),
        *(["--frames", str(output / "frames")] if diagnostics else []),
        *(["--detector-socket", detector_socket] if detector_socket else []),
        "ovon.run", "--run-type", "eval", "--exp-config", str(config),
        "--checkpoint-config", "--single-env",
        f"habitat_baselines.eval_ckpt_path_dir={checkpoint}",
        f"habitat_baselines.eval.split={split}", f"habitat.dataset.split={split}",
        "habitat_baselines.eval.evals_per_ep=1",
        f"habitat_baselines.test_episode_count={len(manifest['episodes'])}",
        f"habitat_baselines.log_file={output / 'eval.log'}",
        f"habitat_baselines.tensorboard_dir={output / 'tb'}",
        f"habitat_baselines.checkpoint_folder={output}",
        f"habitat.dataset.data_path={dataset}",
        f"habitat.dataset.scenes_dir={directory / 'scenes'}",
        f"habitat.simulator.scene_dataset={scene_config}",
        f"habitat.task.lab_sensors.clip_objectgoal_sensor.cache={cache}",
    ]
    env = dict(os.environ, TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1")
    env.pop("OVON_EPISODES_JSON", None)
    if dry_run:
        print(f"cd {shlex.quote(str(upstream))}")
        print(f"TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 {shlex.join(command)}")
        return
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.is_file():
        build_cache = (
            "import json, sys; "
            "from ovon.utils.cache_clip_embeddings import cache_embeddings_siglip; "
            "cache_embeddings_siglip(json.loads(sys.argv[1]), sys.argv[2])"
        )
        targets = sorted({row["target"] for row in manifest["episodes"]})
        with tempfile.TemporaryDirectory(dir=cache.parent) as temp:
            pending = Path(temp) / cache.name
            subprocess.run([python, "-c", build_cache, json.dumps(targets), str(pending)],
                           env=env, cwd=upstream, check=True)
            pending.replace(cache)
    if cache_only:
        return
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, env=env, cwd=upstream, check=True)
    if check:
        return
    cohort = {episode_key(row): row for row in manifest["episodes"]}
    rows = []
    for (scene, eid), episode in cohort.items():
        recorded = read_json(trajectories / scene / f"{eid}.json")
        if (recorded["split"] != split or episode_key(recorded) != (scene, eid)
                or recorded["target"] != episode["target"] or not recorded.get("trajectory_ros")):
            raise ValueError(f"invalid {METHODS[method]} trajectory for {scene}/{eid}")
        metrics(recorded, episode)
        row = {key: recorded[key] for key in ("scene_id", "episode_id", "target", "success", "spl")}
        if detector_socket:
            row["diagnostics"] = recorded["diagnostics"]
        rows.append(row)
    with tempfile.TemporaryDirectory(dir=output) as pending:
        completed = Path(pending) / scores.name
        write_json(completed, rows)
        completed.replace(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("--split", choices=VALIDATION_SPLITS, default="val_unseen")
    setup.add_argument("--scenes", type=Path, default=ROOT / "habitat/hm3d-val-habitat-v0.2")
    setup.add_argument("--matched-graphapi", action="store_true", help="prepare episodes with saved GRAPH-API metrics")
    setup.add_argument("pairs", nargs="*", metavar="SCENE_KEY:EPISODE_ID")
    compare = commands.add_parser("report")
    compare.add_argument("graph_metrics", type=Path, nargs="*")
    compare.add_argument("--last", type=int, metavar="N",
                         help="compare the last N scored GRAPH-API runs in this selection, including reruns")
    compare.add_argument("--summary-only", action="store_true")
    recent = commands.add_parser("recent", help="evaluate baselines on the episodes from the last N GRAPH-API runs")
    recent.add_argument("count", type=int, metavar="N")
    recent.add_argument("--scenes", type=Path, default=ROOT / "habitat/hm3d-val-habitat-v0.2")
    recent.add_argument("--dry-run", action="store_true", help="show the run selection and baseline work without evaluating")
    recent.add_argument("--summary-only", action="store_true")
    recent.add_argument("--baselines", nargs="+", choices=tuple(METHODS), metavar="BASELINE",
                        help="evaluate only these baselines (default: all)")
    commands.add_parser("diagnostics", help="show per-episode DAgRL+OD handoff and outcome")
    dagger = commands.add_parser("dagrl", aliases=["dagger"], help="evaluate the public OVON DAgRL checkpoint")
    dagger.add_argument("--upstream", type=Path, required=True)
    dagger.add_argument("--checkpoint", type=Path, required=True)
    dagger.add_argument("--python", default=sys.executable)
    dagger.add_argument("--detector-socket", help="evaluate DAgRL+OD using the model service at this socket")
    dagger.add_argument("--diagnostics", action="store_true", help="save a separate DAgRL+OD diagnostics run")
    mode = dagger.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--cache-only", action="store_true", help="prepare text embeddings without evaluating episodes")
    args = parser.parse_args()
    directory = args.directory or RESULTS / "ovon-comparison" / getattr(args, "split", "val_unseen")
    try:
        if args.command == "prepare":
            if args.matched_graphapi:
                if args.pairs:
                    raise ValueError("specify either --matched-graphapi or explicit episodes")
                prepare_matched(directory, args.split, args.scenes.resolve())
            else:
                prepare(directory, args.split, args.pairs, args.scenes.resolve())
        elif args.command == "report":
            report(directory, args.graph_metrics, args.summary_only, last=args.last)
        elif args.command == "recent":
            directory = (args.directory or RESULTS / "ovon-comparison" / "recent").resolve()
            if args.dry_run:
                compare_recent(directory, args.count, args.scenes.resolve(), dry_run=True, methods=args.baselines)
            else:
                directory.mkdir(parents=True, exist_ok=True)
                with (directory / ".run.lock").open("a") as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError as exc:
                        raise ValueError(f"a recent comparison is already running in {directory}") from exc
                    compare_recent(directory, args.count, args.scenes.resolve(), summary_only=args.summary_only,
                                   methods=args.baselines)
        elif args.command == "diagnostics":
            report_diagnostics(directory)
        else:
            run_dagger(directory.resolve(), args.upstream.resolve(), args.checkpoint.resolve(),
                      args.python, args.dry_run, args.check, args.detector_socket, args.diagnostics, args.cache_only)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"ovon-compare: {exc}\n")


if __name__ == "__main__":
    main()
