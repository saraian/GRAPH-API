#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: Offline build of the HyLR anchor template cache (design spec "Offline build"): Prompt A x K per
#         category -> validation -> post-processing -> templates.json + raw replies + build_report.json, and
#         the evaluation-only support statistics on the HM3D train split (--stats). Runs in the sim image with
#         network access and the repository mounted read-write.
# *****
"""Build the anchor template cache.

  docker run --rm --user 1000:1000 -e HOME=/tmp -e OPENAI_API_KEY -e REGOLO_API_KEY -e OPENROUTER_API_KEY \\
    -e GRAPH_API_CONFIG=/g/config/graphapi.yaml -v $PWD:/g -w /g/lost3dsg \\
    --entrypoint python3 graphapi-sim:latest test/build_anchor_cache.py [--labels chair,vase] [--k 5]

Raw replies already on disk for an unchanged prompt are reused, so a re-run only calls the LLM for what
is missing. --labels with an existing templates.json replaces those entries and keeps the others.

  ... test/build_anchor_cache.py --stats /data/hm3d/train [--infer-rooms]

reads HM3D train scenes (never val / minival / example: refused) and writes support statistics into
build_report.json for evaluation only; templates are not changed (spec step 6, first version).
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src" / "perception_module"))

import anchor_template as at  # noqa: E402
from anchor_cache import build_template, labels_pool  # noqa: E402

DEFAULT_OUT = HERE.parent / "src" / "perception_module" / "data" / "anchor_cache" / "v1"


def _embed_fn():
    try:
        from nlp_utils import world2vec
        st = getattr(world2vec, "st_model", None)
        return (lambda texts: st.encode(list(texts))) if st is not None else None
    except Exception as exc:          # noqa: BLE001 - confusable candidates are optional
        print(f"[HyLR][BUILD] MiniLM unavailable ({type(exc).__name__}: {exc}); no confusable candidates")
        return None


def build(args):
    from llm_utils import llm_call, llm_settings
    vocab = at.load_vocab()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = [x.strip() for x in (args.labels or ",".join(vocab["objectnav_default_targets"])).split(",")
              if x.strip()]
    s = llm_settings()
    print(f"[HyLR][BUILD] {len(labels)} categories x K={args.k} | model {s['model']} "
          f"({'same as vlm' if s['same_as_vlm'] else 'llm section'}) -> {out}")
    tpath, rpath = out / "templates.json", out / "build_report.json"
    templates = (json.loads(tpath.read_text()).get("templates", {}) if tpath.exists() else {})
    report = json.loads(rpath.read_text()) if rpath.exists() else {}
    rows = {r["label"]: r for r in report.get("categories", [])}
    embed = _embed_fn()
    pool = labels_pool(templates, vocab=vocab)
    for label in labels:
        tmpl, row = build_template(label, args.k, lambda sy, us, t: llm_call(sy, us, temperature=t),
                                   out / "raw", embed_fn=embed, pool=pool, temperature=args.temperature,
                                   vocab=vocab, generator=s["model"])
        rows[label] = row
        if tmpl is not None:
            templates[tmpl["key"]["norm_key"]] = tmpl
        _write(tpath, rpath, templates, report, rows, s, args)     # after every category: an interrupted
    _write(tpath, rpath, templates, report, rows, s, args)         # build keeps what it finished
    print(f"[HyLR][BUILD] {len(templates)} templates -> {tpath}; review: {report['review'] or 'none'}")
    return 0


def _write(tpath, rpath, templates, report, rows, s, args):
    tpath.write_text(json.dumps({"version": "1.0", "prompt_version": at.PROMPT_VERSIONS["A"],
                                 "generated": datetime.now().isoformat(timespec="seconds"),
                                 "templates": templates}, indent=1, ensure_ascii=False))
    report.update(categories=sorted(rows.values(), key=lambda r: r["label"]),
                  review=[r["label"] for r in rows.values() if r.get("review") or not r.get("samples")],
                  generated=datetime.now().isoformat(timespec="seconds"), model=s["model"], k=args.k)
    rpath.write_text(json.dumps(report, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------
# Support statistics (evaluation only)
# ------------------------------------------------------------------------------------------------
ROOM_RULES = [("bed", "bedroom"), ("toilet", "bathroom"), ("bathtub", "bathroom"), ("shower", "bathroom"),
              ("stove", "kitchen"), ("oven", "kitchen"), ("refrigerator", "kitchen"), ("washing machine",
              "laundry_room"), ("dining table", "dining_room"), ("sofa", "living_room"), ("couch", "living_room"),
              ("desk", "office")]


def infer_room(categories):
    """Room type of an HM3D region from its objects (HM3D labels regions by id only). First rule wins."""
    names = {at.norm_text(c) for c in categories}
    for key, room in ROOM_RULES:
        if any(key == n or n.endswith(" " + key) for n in names):
            return room
    return None


def scene_objects(scene_glb, dataset_config):
    """[(category, region_id, (min_xyz, max_xyz) z-up)] from the semantic scene of one HM3D scene."""
    import habitat_sim
    cfg = habitat_sim.SimulatorConfiguration()
    cfg.scene_id = str(scene_glb)
    cfg.scene_dataset_config_file = str(dataset_config)
    cfg.load_semantic_mesh = True
    cfg.create_renderer = False
    agent = habitat_sim.agent.AgentConfiguration()
    sim = habitat_sim.Simulator(habitat_sim.Configuration(cfg, [agent]))
    try:
        objs = []
        for o in sim.semantic_scene.objects:
            if o is None or o.category is None:
                continue
            c, sz = o.aabb.center, o.aabb.sizes
            lo = (c[0] - sz[0] / 2, -(c[2] + sz[2] / 2), c[1] - sz[1] / 2)     # habitat y-up -> z-up
            hi = (c[0] + sz[0] / 2, -(c[2] - sz[2] / 2), c[1] + sz[1] / 2)
            rid = o.region.id if o.region is not None else None
            objs.append((o.category.name(), rid, (lo, hi)))
        return objs
    finally:
        sim.close()


def stats(args):
    root = Path(args.stats).resolve()
    if at.is_eval_split(root) and not args.smoke:
        print(f"!! {root} names an evaluation split; statistics read the train split only (leakage).")
        return 2
    configs = sorted(root.rglob("*.scene_dataset_config.json"))
    dataset_config = next((c for c in configs if "annotated" in c.name), configs[0] if configs else None)
    if dataset_config is None:
        print(f"!! no *.scene_dataset_config.json under {root}")
        return 2
    scenes = sorted(p for p in root.rglob("*.semantic.glb"))[: args.max_scenes or None]
    vocab = at.load_vocab()
    support, room_co, n_obj, failed = defaultdict(Counter), defaultdict(Counter), Counter(), []
    t0 = time.perf_counter()
    for sem in scenes:
        glb = sem.with_name(sem.name.replace(".semantic.glb", ".basis.glb"))
        try:
            objs = scene_objects(glb, dataset_config)
        except Exception as exc:          # noqa: BLE001 - one broken scene is recorded, not fatal
            failed.append(f"{sem.parent.name}: {type(exc).__name__}: {exc}")
            continue
        regions = defaultdict(list)
        for cat, rid, _ in objs:
            regions[rid].append(cat)
        rtype = {rid: infer_room(cats) for rid, cats in regions.items()} if args.infer_rooms else {}
        carriers = [(at.bind_carrier(c, vocab), box) for c, _, box in objs]
        for cat, rid, box in objs:
            t = at.norm_text(cat)
            n_obj[t] += 1
            for car, cbox in carriers:
                if car and car != t.replace(" ", "_") and box is not cbox and at.supports(box, cbox):
                    support[t][car] += 1
            if args.infer_rooms and rtype.get(rid):
                room_co[t][rtype[rid]] += 1
        print(f"[HyLR][STATS] {sem.parent.name}: {len(objs)} objects")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rpath = out / ("support_stats_SMOKE.json" if args.smoke else "build_report.json")
    report = json.loads(rpath.read_text()) if rpath.exists() and not args.smoke else {}
    report["support_stats"] = {
        "note": "evaluation only, templates unchanged (spec step 6). Support = target bottom within 5 cm of "
                "a carrier top with overlapping footprints. Room types are inferred from region objects "
                "(HM3D has no room labels) and are NOT mixed into region_prior.",
        "split_root": str(root), "smoke": bool(args.smoke), "scenes": len(scenes), "failed": failed,
        "seconds": round(time.perf_counter() - t0, 1),
        "objects": dict(n_obj.most_common()),
        "p_carrier_given_target": {t: {c: round(n / n_obj[t], 4) for c, n in cs.most_common(8)}
                                   for t, cs in support.items() if n_obj[t] >= 5},
        "room_cooccurrence_inferred": {t: dict(cs.most_common()) for t, cs in room_co.items()},
    }
    rpath.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"[HyLR][STATS] {len(scenes)} scenes, {sum(n_obj.values())} objects, {len(failed)} failed -> {rpath}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", help="comma-separated categories (default: the 6 standard ObjectNav ones)")
    ap.add_argument("--k", type=int, default=5, help="Prompt-A samples per category (default 5)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--stats", metavar="HM3D_TRAIN_ROOT", help="support statistics instead of building")
    ap.add_argument("--infer-rooms", action="store_true", help="also count object-room co-occurrence "
                    "with room types inferred from region objects (report only)")
    ap.add_argument("--max-scenes", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="allow any split; write support_stats_SMOKE.json "
                    "only (to check the habitat code path, never for the cache)")
    args = ap.parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return stats(args) if args.stats else build(args)


if __name__ == "__main__":
    sys.exit(main())
