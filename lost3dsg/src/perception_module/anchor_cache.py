#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: HyLR anchor template cache, the I/O part: the two cache layers (offline templates.json shipped in the
#         repository, read-only in the container; online layer written back after a mode-L miss under
#         /ws/anchor_cache, which persists across runs), the offline build of one category (Prompt A x K) and
#         the online initialisation of an ObjectNav episode (mode T on a hit, mode L = one Prompt-B call on a
#         miss, fallback on failure). LLM and embedding functions are injected, so tests run offline.
# *****
"""Anchor template cache: build and online initialisation.

Online, per episode (spec "Online use"):
  label -> lookup (exact, alias, embedding neighbour)
     hit  -> mode T: hypotheses from the template, 0 LLM calls
     miss -> mode L (if online_llm): wait for the initial 360-degree scan, scene snapshot, one Prompt-B
             call; the template part is post-processed and written to the online layer, the hypotheses
             part is clipped by the System 1 rules
     failure / online_llm off -> fallback: nearest template even below the threshold, else a generic prior
"""

import copy
import json
import os
import time
from pathlib import Path

import anchor_template as at

HERE = Path(__file__).resolve().parent
DEFAULT_OFFLINE = HERE / "data" / "anchor_cache" / "v1" / "templates.json"
DEFAULT_ONLINE = Path("/ws/anchor_cache/online.json")


# ------------------------------------------------------------------------------------------------
# Cache layers
# ------------------------------------------------------------------------------------------------
class AnchorCache:
    def __init__(self, offline_path=None, online_path=None):
        self.offline_path = Path(offline_path or DEFAULT_OFFLINE)
        self.online_path = Path(online_path or DEFAULT_ONLINE)

    @staticmethod
    def _read(path):
        try:
            with open(path) as fh:
                data = json.load(fh)
            return data.get("templates", data) if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}

    def load(self):
        """{norm_key: template}; an offline entry wins over an online one with the same key, except a
        learned copy of that same offline template (see record_success)."""
        online = self._read(self.online_path)
        merged = dict(online)
        for key, tmpl in self._read(self.offline_path).items():
            if self._learned_copy_of(online.get(key), tmpl):
                continue
            merged[key] = tmpl
        return merged

    # *****
    # Date: 2026-11-27
    # Editor: WangZX
    # Remark: Experience write-back. The offline templates.json is reinstalled on every run (read-only in
    #         practice), so an updated offline template is written WHOLE into online.json, marked
    #         origin_base "offline" with base_created = the offline template's creation date. load() prefers
    #         that learned copy while the offline template is the one it was learned from; a rebuilt offline
    #         template (newer created date) wins again. Online templates are updated in place.
    # *****
    @staticmethod
    def _learned_copy_of(online_tmpl, offline_tmpl):
        prov = (online_tmpl or {}).get("provenance") or {}
        if prov.get("origin_base") != "offline" or not prov.get("experience"):
            return False
        return str(prov.get("base_created") or "") >= str((offline_tmpl.get("provenance") or {}).get("created") or "")

    def record_success(self, label, evidence, n0_offline=None, n0_online=None, log=print):
        """Update the template of `label` (exact or alias key only) with one successful episode and write it
        to the online layer. Returns (template | None, notes)."""
        templates = self.load()
        tmpl, how, _ = at.lookup(templates, label, embed_fn=None)
        if tmpl is None:
            log(f"[HyLR][LEARN] {label}: no template under this name; nothing written")
            return None, ["no template"]
        prov = tmpl.get("provenance") or {}
        from_offline = prov.get("origin") == "offline" or prov.get("origin_base") == "offline"
        n0 = (n0_offline if n0_offline is not None else at.LEARN_N0["offline"]) if from_offline else \
             (n0_online if n0_online is not None else at.LEARN_N0["online"])
        new, notes = at.apply_success(tmpl, evidence, n0)
        if from_offline:
            p = new["provenance"]
            p["base_created"] = p.get("base_created") or prov.get("created")
            p["origin_base"] = "offline"
        path = self.write_online(new)
        exp = new["provenance"]["experience"]
        log(f"[HyLR][LEARN] {new['key']['label']} ({how}) room={evidence.get('room_type')} "
            f"carrier={evidence.get('rel')} {evidence.get('carrier')} size={evidence.get('size_class')} "
            f"-> episodes {exp['episodes']} (n0 {exp['n0']}) mode={new.get('anchor_mode')} -> {path}"
            + (f" | {'; '.join(notes)}" if notes else ""))
        return new, notes

    def write_online(self, template):
        data = self._read(self.online_path)
        data[template["key"]["norm_key"]] = template
        self.online_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.online_path.with_suffix(".tmp")
        with open(tmp, "w") as fh:
            json.dump({"version": "1.0", "templates": data}, fh, indent=1, ensure_ascii=False)
        os.replace(tmp, self.online_path)
        return self.online_path


def labels_pool(templates=None, extra=(), vocab=None):
    """Detector-side vocabulary for confusable candidates: carriers, their synonyms, alias seeds, cached
    template labels and aliases, plus whatever labels the caller has seen (scene graph)."""
    v = vocab or at.load_vocab()
    pool = set(v["carriers"]) | set(v["carrier_synonyms"])
    for xs in v["target_alias_seeds"].values():
        pool |= set(xs)
    pool |= set(v["target_alias_seeds"])
    for t in (templates or {}).values():
        pool.add(t["key"]["label"])
        pool |= set(t["key"].get("aliases") or [])
    pool |= {at.norm_text(x) for x in extra if at.norm_text(x)}
    pool -= set(v["geometric_carriers"])
    return sorted(x.replace("_", " ") for x in pool)


# ------------------------------------------------------------------------------------------------
# Prompts
# ------------------------------------------------------------------------------------------------
def _schema(name):
    return (at.PROMPT_DIR / name).read_text().strip()


def prompt_a(label, found, aliases, confusables, vocab=None):
    v = vocab or at.load_vocab()
    f = found["feasible"]
    values = {"label": label, "aliases": aliases or [], "size_class": found["size_class"],
              "size_env_m": found["size_env_m"], "anchor_mode_hint": found["anchor_mode_hint"],
              "feasible_on": f["on"], "feasible_in": f["in"], "feasible_under": f["under"],
              "feasible_next_to": f["next_to"], "feasible_attached_to": f["attached_to"],
              "confusable_candidates": confusables, "room_types": v["room_types"],
              "reply_schema": _schema("anchor_A_reply_schema.json")}
    return at.load_prompt("anchor_A_system.txt"), at.load_prompt("anchor_A_user.txt", values)


def prompt_b(label, found, aliases, confusables, snapshot, vocab=None):
    v = vocab or at.load_vocab()
    values = {"label": label, "aliases": aliases or [], "size_class": found["size_class"],
              "size_env_m": found["size_env_m"], "anchor_mode_hint": found["anchor_mode_hint"],
              "feasible_carriers_json": found["feasible"], "confusable_candidates": confusables,
              "room_types": v["room_types"],
              "scene_json": json.dumps(snapshot or {}, ensure_ascii=False),
              "constraints_json": json.dumps({k: at.B_CONSTRAINTS[k] for k in
                                              ("max_delta_region", "max_new_anchors", "max_new_anchor_p")}),
              "reply_schema": _schema("anchor_B_reply_schema.json")}
    return at.load_prompt("anchor_B_system.txt"), at.load_prompt("anchor_B_user.txt", values)


def _seed_aliases(label, vocab):
    return list(vocab["target_alias_seeds"].get(at.norm_text(label).replace(" ", "_"), []))


# ------------------------------------------------------------------------------------------------
# Offline build of one category (Prompt A x K)
# ------------------------------------------------------------------------------------------------
def build_template(label, k, llm_fn, raw_dir, embed_fn=None, pool=None, temperature=0.7, vocab=None,
                   generator=None, log=print):
    """K Prompt-A samples (raw replies reused when already on disk) -> post-processed template.
    Returns (template | None, report row)."""
    v = vocab or at.load_vocab()
    seeds = _seed_aliases(label, v)
    found = at.found_priors(label, seeds, v)
    found["confusable_candidates"] = at.confusable_candidates(label, pool or labels_pool(vocab=v), embed_fn,
                                                              exclude=seeds)
    system, user = prompt_a(label, found, seeds, found["confusable_candidates"], v)
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    samples, failures, calls, t0 = [], [], 0, time.perf_counter()
    for i in range(k):
        path = raw_dir / f"{at.norm_key(label)}_{i}.json"
        rec = json.loads(path.read_text()) if path.exists() else None
        if rec is None or rec.get("user") != user:
            try:
                text, meta = llm_fn(system, user, temperature)
                calls += 1
            except Exception as exc:       # noqa: BLE001 - one failed sample is recorded, not fatal
                failures.append(f"sample {i}: {type(exc).__name__}: {exc}")
                continue
            rec = {"system": system, "user": user, "reply": text, "meta": meta}
            path.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        try:
            clean, notes = at.validate_template_reply(at.parse_json_reply(rec["reply"]), v)
            samples.append(clean)
            if notes:
                failures.extend(f"sample {i}: {n}" for n in notes)
        except (ValueError, KeyError) as exc:
            failures.append(f"sample {i}: invalid reply: {exc}")
    row = {"label": label, "samples": len(samples), "llm_calls": calls, "failures": failures,
           "latency_s": round(time.perf_counter() - t0, 1)}
    if not samples:
        log(f"[HyLR][BUILD] {label}: FAILED ({len(failures)} problems)")
        return None, row
    tmpl = at.postprocess(label, samples, found, v, generator=generator,
                          prompt_version=at.PROMPT_VERSIONS["A"], origin="offline", aliases_seed=seeds)
    row.update(agreement=tmpl["provenance"]["agreement"], anchor_mode=tmpl["anchor_mode"],
               pruned=len(tmpl["provenance"]["pruned"]), review=(tmpl["provenance"]["agreement"] or 0) < 0.6)
    log(f"[HyLR][BUILD] {label}: K={len(samples)} calls={calls} agreement={row['agreement']} "
        f"mode={tmpl['anchor_mode']} pruned={row['pruned']}{' REVIEW' if row['review'] else ''}")
    return tmpl, row


# ------------------------------------------------------------------------------------------------
# Ontology aligner seam (FOUND): reserved, nothing in this repository implements it
# ------------------------------------------------------------------------------------------------
def load_aligner(spec):
    """'module:Class' -> instance with align(label) -> {class_iri, label, aliases, ancestors, align_score};
    '' -> None. Same 'module:Class' form as the hooks section."""
    if not spec:
        return None
    import importlib
    mod, _, cls = str(spec).partition(":")
    return getattr(importlib.import_module(mod), cls)()


# ------------------------------------------------------------------------------------------------
# Online initialisation (mode T / mode L / fallback)
# ------------------------------------------------------------------------------------------------
def init_target(label, cache, llm_fn=None, embed_fn=None, online_llm=True, nn_threshold=0.80,
                wait_scan=None, snapshot_fn=None, out_dir=None, log=print, vocab=None, scene_labels=(),
                aligner=None, compat=None, sun_min_samples=30, defer_l=False):
    """Returns the episode's initialisation: {mode, how, score, template, hypotheses, llm_calls, ...}.

    2026-12-02 WangZX: `compat` (FOUND SUN RGB-D table, {class: {scene: count}}) replaces the room prior b0
    whenever the target (or its aligned class / aliases) has >= sun_min_samples home-scene captures; a
    region-mode target with such support needs no LLM on a cache miss (mode S).

    2026-12-14 WangZX: defer_l -- a cache miss that would go to mode L returns the fallback at once, with
    res["resume_l"]: a callable that runs mode L (scan wait, Prompt B, write-back) and returns the full mode-L
    result, or raises. The caller runs it in the background and swaps the result in when it arrives."""
    v = vocab or at.load_vocab()
    t0 = time.perf_counter()
    templates = cache.load()
    log(f"[HyLR][TASK] target={label!r}")
    aligned = None
    if aligner is not None:
        try:
            aligned = aligner.align(label) or None
        except Exception as exc:          # noqa: BLE001 - an aligner failure falls back to the label key
            log(f"[HyLR][ALIGN] aligner failed ({type(exc).__name__}: {exc}); label key used")
    if aligned:
        log(f"[HyLR][ALIGN] {label!r} -> {aligned.get('label') or aligned.get('class_iri')} "
            f"(score {aligned.get('align_score')})")
    # 2026-12-02 WangZX: FOUND's size database as an extra envelope source (see anchor_template._envelope)
    if aligner is not None and callable(getattr(aligner, "envelope", None)):
        at.register_envelope_source(aligner.envelope)
    else:
        log(f"[HyLR][ALIGN] {label!r} -> {at.norm_key(label)} (no ontology aligner: label key)")
    tmpl, how, score = at.lookup(templates, label, embed_fn, nn_threshold)
    if tmpl is None and aligned:
        for name in [aligned.get("label")] + list(aligned.get("aliases") or []):
            if name:
                t2, h2, _ = at.lookup(templates, name, None)
                if t2 is not None:
                    tmpl, how, score = t2, f"aligned-{h2}", aligned.get("align_score")
                    break
    res = {"label": label, "how": how, "score": score, "llm_calls": 0, "adjustments": [], "reason": None}
    names = [label] + ([aligned.get("label")] + list(aligned.get("aliases") or []) if aligned else [])
    # 2026-12-02 WangZX: size lookups also use the aligned names and FOUND's same-concept envelope keys
    size_aliases = [n for n in names[1:] + list((aligned or {}).get("envelope_keys") or []) if n]
    sun_prior, sun_ev = at.sun_region_prior(names, compat, v, sun_min_samples) if compat else (None, None)
    if tmpl is not None:
        log(f"[HyLR][TEMPLATE] hit={how} score={score} agreement={tmpl['provenance'].get('agreement')} "
            f"origin={tmpl['provenance'].get('origin')}")
        res.update(mode="T", template=tmpl, hypotheses=at.hypotheses_from_template(tmpl))
    elif sun_prior is not None and at.found_priors(label, size_aliases, v).get("anchor_mode_hint") == "region":
        # 2026-12-02 WangZX: a large target is scored by its room alone, and SUN RGB-D supplies that prior
        log(f"[HyLR][TEMPLATE] miss, region-mode target with SUN RGB-D support -> mode S (no LLM)")
        res.update(mode="S", template=at.generic_prior(label, v, reason="sunrgbd"), hypotheses=[])
    elif online_llm and llm_fn is not None and defer_l:
        # *****
        # Date: 2026-12-14
        # Editor: WangZX
        # Remark: Deferred mode L: the episode starts on the fallback prior; mode L runs later via resume_l
        #         (same steps and post-processing as the blocking path, its own init_L.json).
        # *****
        log(f"[HyLR][TEMPLATE] miss: exact x | alias x | nn({score}) < {nn_threshold} x -> mode L "
            f"(deferred: fallback first, Prompt B in the background)")
        res.update(_fallback(label, templates, embed_fn, v, "mode L pending (Prompt B in the background)"))
        res["deferred_l"] = True
        base = {"label": label, "how": how, "score": score, "adjustments": [], "reason": None}

        def resume_l():
            t1 = time.perf_counter()
            out = dict(base, timing={})
            out.update(_mode_l(label, cache, llm_fn, embed_fn, wait_scan, snapshot_fn, out_dir, log, v,
                               templates, scene_labels, out["timing"], size_aliases))
            out["mode"], out["deferred_l"] = "L", True
            _apply_sun_prior(out, sun_prior, sun_ev, log)
            return _finish(out, t1, out_dir, log, "init_L.json")
    elif online_llm and llm_fn is not None:
        log(f"[HyLR][TEMPLATE] miss: exact x | alias x | nn({score}) < {nn_threshold} x -> mode L")
        timing = res["timing"] = {}     # 2026-11-26 WangZX: mode L timing, kept on failure too
        try:
            res.update(_mode_l(label, cache, llm_fn, embed_fn, wait_scan, snapshot_fn, out_dir, log, v,
                               templates, scene_labels, timing, size_aliases))
            res["mode"] = "L"
        except Exception as exc:          # noqa: BLE001 - the episode still starts (spec fallback)
            res.update(_fallback(label, templates, embed_fn, v, f"{type(exc).__name__}: {exc}"))
            log(f"[HyLR][INIT] fallback={res['reason']}")
    else:
        res.update(_fallback(label, templates, embed_fn, v,
                             "online LLM disabled (System 1 only)" if not online_llm else "no LLM function"))
        log(f"[HyLR][INIT] fallback={res['reason']}")
    # *****
    # Date: 2026-12-02
    # Editor: WangZX
    # Remark: b0 from SUN RGB-D where it is supported (see anchor_template.sun_region_prior); the cached
    #         template is copied, never changed, so the write-back keeps the LLM prior it was built with.
    # *****
    _apply_sun_prior(res, sun_prior, sun_ev, log)
    res = _finish(res, t0, out_dir, log, "init.json")
    if res.get("deferred_l"):
        res["resume_l"] = resume_l      # 2026-12-14 WangZX: attached after init.json is written
    return res


# 2026-12-14 WangZX: the end of init_target as functions, shared with the deferred mode L (resume_l)
def _apply_sun_prior(res, sun_prior, sun_ev, log):
    if sun_prior is not None and res.get("template") is not None:
        tmpl = copy.deepcopy(res["template"])
        tmpl["region_prior"] = sun_prior
        tmpl.setdefault("provenance", {})["region_prior_mix"] = {"llm": 0.0, "found_room": 1.0, "data": 0.0}
        hyps = (at.apply_region_prior(tmpl, res.get("hypotheses"), sun_prior) if res.get("mode") == "L"
                else at.hypotheses_from_template(tmpl))
        res.update(template=tmpl, hypotheses=hyps, b0_source="sunrgbd", sun_prior=sun_ev)
        log(f"[HyLR][PRIOR] b0 from SUN RGB-D class {sun_ev['sunrgbd_class']!r} "
            f"({sun_ev['home_samples']} home captures of {sun_ev['all_samples']})")
    else:
        res["b0_source"] = "template"


def _finish(res, t0, out_dir, log, name):
    res["latency_s"] = round(time.perf_counter() - t0, 2)
    hyps = res["hypotheses"]
    log(f"[HyLR][INIT] mode={res['mode']} | {len(hyps)} hypotheses | LLM calls: {res['llm_calls']}")
    lead = hyps[0] if hyps else None
    if lead:
        log(f"[HyLR][STATE] {lead['hid']} {lead['region_type']} b0={lead['b0']} proposed -> active")
    if out_dir:
        d = Path(out_dir) / "anchor"
        d.mkdir(parents=True, exist_ok=True)
        (d / name).write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    return res


def _fallback(label, templates, embed_fn, vocab, reason):
    """Nearest template even below the threshold, else the generic prior."""
    tmpl, _, score = at.lookup(templates, label, embed_fn, threshold=-1.0) if templates and embed_fn else (None, "", None)
    if tmpl is not None:
        return {"mode": "fallback", "reason": f"{reason}; nearest template {tmpl['key']['label']} ({score})",
                "template": tmpl, "hypotheses": at.hypotheses_from_template(tmpl)}
    gen = at.generic_prior(label, vocab)
    return {"mode": "fallback", "reason": f"{reason}; generic prior", "template": gen,
            "hypotheses": at.hypotheses_from_template(gen)}


def _mode_l(label, cache, llm_fn, embed_fn, wait_scan, snapshot_fn, out_dir, log, v, templates, scene_labels,
            timing=None, size_aliases=()):
    # *****
    # Date: 2026-11-26
    # Editor: WangZX
    # Remark: Mode L timing (dashboard COMPUTATION panel): scan wait, Prompt B wall time, post-processing.
    #         Written into `timing` as each step ends, so a failed call still reports what it took.
    # *****
    timing = {} if timing is None else timing
    t_scan = time.perf_counter()
    if wait_scan is not None:
        wait_scan()
    timing["scan_wait_s"] = round(time.perf_counter() - t_scan, 2)
    snapshot = (snapshot_fn() if snapshot_fn else None) or {}
    seeds = _seed_aliases(label, v)
    found = at.found_priors(label, seeds + [n for n in size_aliases if n not in seeds], v)
    found["confusable_candidates"] = at.confusable_candidates(
        label, labels_pool(templates, scene_labels, v), embed_fn, exclude=seeds)
    system, user = prompt_b(label, found, seeds, found["confusable_candidates"], snapshot, v)
    log(f"[HyLR][FOUND] size_class={found['size_class']} n={found['size_support_n']} | feasible on: "
        f"{len(found['feasible']['on'])} carriers | pruned: {len(found['pruned'])}")
    # 2026-11-25 WangZX: say when Prompt B goes out -- the call can take tens of seconds
    log(f"[HyLR][LLM] Prompt B sent (snapshot: {len(snapshot.get('rooms') or [])} rooms, "
        f"{len(snapshot.get('carriers') or [])} carriers)")
    # 2026-11-25 WangZX: the request is on disk before the call, so a timed-out call leaves its prompt behind
    d = None
    if out_dir:
        d = Path(out_dir) / "anchor" / "llm"
        d.mkdir(parents=True, exist_ok=True)
        (d / f"B_{at.norm_key(label)}.json").write_text(
            json.dumps({"system": system, "user": user, "reply": None, "sent": time.time()}, indent=1,
                       ensure_ascii=False))
    t_llm = time.perf_counter()
    try:
        text, meta = llm_fn(system, user, 0.2)
    finally:
        timing["llm_s"] = round(time.perf_counter() - t_llm, 2)
    t_post = time.perf_counter()
    if d is not None:
        (d / f"B_{at.norm_key(label)}.json").write_text(
            json.dumps({"system": system, "user": user, "reply": text, "meta": meta}, indent=1, ensure_ascii=False))
    log(f"[HyLR][LLM] Prompt B {meta.get('latency_s')}s -> {d / ('B_' + at.norm_key(label) + '.json') if d else '-'}")
    reply = at.parse_json_reply(text)
    clean, notes = at.validate_template_reply(reply.get("template") or reply, v)
    tmpl = at.postprocess(label, [clean], found, v, generator=meta.get("model"),
                          prompt_version=at.PROMPT_VERSIONS["B"], origin="online", aliases_seed=seeds)
    path = cache.write_online(tmpl)
    log(f"[HyLR][TEMPLATE] cached class={tmpl['key']['label']} origin=online -> {path}")
    rooms = [r.get("id") for r in snapshot.get("rooms") or [] if isinstance(r, dict)]
    if snapshot and reply.get("hypotheses"):
        hyps, hnotes = at.process_hypotheses_b(reply["hypotheses"], tmpl, found, rooms, v)
        notes += hnotes
    else:
        hyps = at.hypotheses_from_template(tmpl)
    timing["post_s"] = round(time.perf_counter() - t_post, 2)
    return {"template": tmpl, "hypotheses": hyps, "llm_calls": 1, "notes": notes,
            "adjustments": reply.get("adjustments") or [], "snapshot": snapshot}
