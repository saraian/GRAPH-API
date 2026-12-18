#!/usr/bin/env python3
# *****
# Date: 2026-12-18
# Editor: WangZX
# Remark: Publish OVON results into the tracked benchmarks/ directory, so collaborators see them in the dashboard
#         after a pull. results/ is never tracked (run output, ~GB); this copies only the light files and strips
#         machine paths:
#           set NAME  results/ovon-comparison/NAME -> benchmarks/ovon-comparison/NAME
#                     manifest.json, <method>/.../episodes.json, trajectories/*.json (no scenes / dataset
#                     symlinks, runtime, logs, compose files, caches, and no *.md reports unless --reports: a set
#                     folder also collects interim experiment reports); scene_id -> hm3d/val/<folder>/<file>
#           run NAME  results/ovon/NAME -> benchmarks/ovon-runs/NAME
#                     results.json + summary.txt; each row keeps the bundle NAME only and gets its wall-time
#                     phases and prior mode precomputed (the bundles stay on this machine)
# *****
"""Publish OVON comparison sets and runs into the tracked benchmarks/ directory.

    python3 -m tools.ovon.publish set eight [--reports]
    python3 -m tools.ovon.publish run NAME [--as NAME]
"""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SETS_SRC, RUNS_SRC = ROOT / "results" / "ovon-comparison", ROOT / "results" / "ovon"
SETS_DST, RUNS_DST = ROOT / "benchmarks" / "ovon-comparison", ROOT / "benchmarks" / "ovon-runs"
NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")
SKIP_PARTS = {"scenes", "dataset", "runtime", "runlogs", "tb", "pip-cache"}
SKIP_NAMES = {"compose.override.json", "compose.yaml", "siglip.pkl"}


def _scene_id(value):
    """'/any/prefix/hm3d/val//00873-bxsVRursffK/bxsVRursffK.basis.glb' -> 'hm3d/val/00873-.../....basis.glb'."""
    parts = [p for p in str(value).split("/") if p]
    return "hm3d/val/" + "/".join(parts[-2:]) if len(parts) >= 2 else str(value)


def _strip(obj):
    """Machine paths out of a JSON document: scene_id keeps its last two parts, other absolute paths their name."""
    if isinstance(obj, dict):
        return {k: (_scene_id(v) if k == "scene_id" and isinstance(v, str) and "/" in v else _strip(v))
                for k, v in obj.items()}
    if isinstance(obj, list):
        return [_strip(v) for v in obj]
    if isinstance(obj, str) and obj.startswith("/home/"):
        return Path(obj).name
    return obj


def _write_json(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n")


def publish_set(name, src_root=SETS_SRC, dst_root=SETS_DST, reports=False):
    src, dst = Path(src_root) / name, Path(dst_root) / name
    if not (src / "manifest.json").is_file():
        raise ValueError(f"{src}: no manifest.json (prepare the set with tools.baselines.ovon_compare first)")
    if dst.exists():
        shutil.rmtree(dst)
    copied = 0
    for path in sorted(src.rglob("*")):
        rel = path.relative_to(src)
        if (path.is_symlink() or not path.is_file() or SKIP_PARTS.intersection(rel.parts)
                or path.name in SKIP_NAMES or path.suffix not in ((".json", ".md") if reports else (".json",))):
            continue
        if any(part.startswith("run-") for part in rel.parts):       # VLFM per-run compose / logs
            continue
        target = dst / rel
        if path.suffix == ".json":
            _write_json(target, _strip(json.loads(path.read_text())))
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(re.sub(r"/home/[^\s)\]]*/", "", path.read_text()))
        copied += 1
    return dst, copied


def publish_run(name, as_name=None, src_root=RUNS_SRC, dst_root=RUNS_DST):
    src, dst = Path(src_root) / name, Path(dst_root) / (as_name or name)
    doc = json.loads((src / "results.json").read_text())
    sys.path.insert(0, str(ROOT / "lost3dsg" / "dashboard"))
    try:
        from replay_server import _prior_mode, run_phases
    except Exception:                     # dashboard deps missing: publish without the extras
        _prior_mode = run_phases = None
    for row in doc.get("rows") or []:
        bundle = row.get("bundle")
        if bundle and run_phases is not None:
            row.setdefault("phases", run_phases(bundle, row.get("duration_s")))
            row.setdefault("prior", _prior_mode(bundle))
        if bundle:
            row["bundle"] = Path(bundle).name
    doc = _strip(doc)
    doc.setdefault("meta", {})
    if isinstance(doc.get("meta"), dict):
        doc["meta"]["published_from"] = f"results/ovon/{name}"
    if dst.exists():
        shutil.rmtree(dst)
    _write_json(dst / "results.json", doc)
    if (src / "summary.txt").is_file():
        (dst / "summary.txt").write_text(re.sub(r"/home/[^\s]*/", "", (src / "summary.txt").read_text()))
    return dst, len(doc.get("rows") or [])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="kind", required=True)
    s = sub.add_parser("set", help="results/ovon-comparison/NAME -> benchmarks/ovon-comparison/NAME")
    s.add_argument("name")
    s.add_argument("--reports", action="store_true", help="also copy the set's *.md reports (default: no)")
    r = sub.add_parser("run", help="results/ovon/NAME -> benchmarks/ovon-runs/NAME")
    r.add_argument("name")
    r.add_argument("--as", dest="as_name", default=None, help="published name (default: the same)")
    args = ap.parse_args(argv)
    for value in (args.name, getattr(args, "as_name", None)):
        if value is not None and not NAME.fullmatch(value):
            ap.error(f"invalid name {value!r}: letters, digits, '_', '.', '-'")
    if args.kind == "set":
        dst, n = publish_set(args.name, reports=args.reports)
        print(f"{dst.relative_to(ROOT)}: {n} files")
    else:
        dst, n = publish_run(args.name, args.as_name)
        print(f"{dst.relative_to(ROOT)}: results.json with {n} runs")
    leftover = [str(p.relative_to(ROOT)) for p in dst.rglob("*") if p.is_file() and "/home/" in p.read_text()]
    if leftover:
        print("!! machine paths remain in: " + ", ".join(leftover), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
