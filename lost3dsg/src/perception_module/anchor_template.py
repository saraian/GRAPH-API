#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: HyLR anchor template cache, the pure part (no ROS, no network): fixed vocabularies, the measured
#         size priors that stand in for FOUND (envelopes.json, no ontology aligner in this repository),
#         prompt loading, reply validation, the offline post-processing of K Prompt-A samples, the System 1
#         rules applied to a Prompt-B reply, initial hypotheses, cache lookup and the anchor score used by the
#         ObjectNav semantic gain. Design: HyLR_Anchor_Template_Cache_Design_Spec (2026-11-19).
# *****
"""HyLR anchor template cache: pure functions.

A template is one structured prior per target category:
  region_prior  P(room type | target), sums to 1 and has other_region >= 0.05
  anchors       per room type, p(anchor | target, room type) of up to 6 items plus other >= 0.10
  confirmation  visible attributes and confusable classes with a distinguishing cue
  dynamics, physical, key, provenance

Deviations from the spec in v1, recorded in every template's provenance:
  * no FOUND ontology aligner: the key is envelope_size.norm_key(label), class_iri / ancestors are empty
    and aliases come from the LLM (plus a small seed table for the standard ObjectNav categories);
  * the size envelope, relation feasibility and carrier area come from data/envelopes.json;
  * no room compatibility prior and no data statistics: region_prior_mix is {"llm": 1, "found_room": 0,
    "data": 0}.
"""

import json
import math
import re
from collections import Counter
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
VOCAB_PATH = HERE / "data" / "anchor_vocab.json"
PROMPT_DIR = HERE / "prompts"
PROMPT_VERSIONS = {"A": "A-1.0", "B": "B-1.1"}   # 2026-12-14 WangZX: B-1.1 = minified JSON reply

REGION_FLOOR = 0.05          # other_region >= this
OTHER_FLOOR = 0.10           # per-room "other" >= this
MIN_ANCHOR_P = 0.03          # anchors below this are merged into other
MAX_ANCHORS = 6              # per room
HYP_MIN_PRIOR = 0.05         # a room type with region_prior below this has no hypothesis of its own
KAPPA_IN = 0.8               # interior / outer box ratio of a container
MIN_SUPPORT_N = 4            # FOUND's minimum support: fewer samples, no pruning
B_CONSTRAINTS = {"max_delta_region": 0.15, "max_new_anchors": 2, "max_new_anchor_p": 0.10,
                 "template_anchor_floor": 0.02}

_VOCAB = {}


# ------------------------------------------------------------------------------------------------
# Vocabularies and normalisation
# ------------------------------------------------------------------------------------------------
def load_vocab(path=None):
    p = str(path or VOCAB_PATH)
    if p not in _VOCAB:
        with open(p) as fh:
            _VOCAB[p] = json.load(fh)
    return _VOCAB[p]


def norm_text(text):
    """'Coffee_Table#2' -> 'coffee table'."""
    s = str(text or "").split("#", 1)[0].lower()
    s = re.sub(r"[_\-/]+", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def norm_key(text):
    """Cache key: the same folding as envelope_size.norm_key ('Picture Frame' == 'picture_frame')."""
    s = re.sub(r"[#_]", " ", str(text or "").lower())
    s = re.sub(r"\d+", " ", s)
    return "".join(ch for ch in s if ch.isalnum())


def room_type(semantic_label, vocab=None):
    """Free-text room name of room_manager -> fixed room type, or None when unknown."""
    v = vocab or load_vocab()
    t = norm_text(semantic_label)
    if t in v["unknown_room_labels"] or t.replace(" ", "") in v["unknown_room_labels"]:
        return None
    if t.replace(" ", "_") in v["room_types"]:
        return t.replace(" ", "_")
    if t in v["room_synonyms"]:
        return v["room_synonyms"][t]
    for kw, rt in v["room_keywords"]:
        if kw in t:
            return rt
    return "other_region"


def bind_carrier(label, vocab=None):
    """Detector label -> carrier of the fixed vocabulary, or None. Longest matching suffix wins, so
    'wooden coffee table' binds to coffee_table and 'white shelving unit' to shelf."""
    v = vocab or load_vocab()
    words = norm_text(label).split()
    carriers = set(v["carriers"])
    for i in range(len(words)):
        t = " ".join(words[i:])
        if t in v["carrier_synonyms"]:
            return v["carrier_synonyms"][t]
        if t.replace(" ", "_") in carriers:
            return t.replace(" ", "_")
    return None


# ------------------------------------------------------------------------------------------------
# Measured size priors (the FOUND part available here)
# ------------------------------------------------------------------------------------------------
# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: Extra envelope sources after data/envelopes.json: callables name -> envelope dict | None, registered
#         by the anchor cache when FOUND is mounted (FoundAnchorAligner.envelope, FOUND's DimensionDB over
#         envelopes.ttl + envelopes_ext.ttl). On the 128 OVON val categories the local file plus the aligned
#         names finds 59 envelopes, FOUND's database 72 (towel, book, washing machine, printer, radiator, ...).
# *****
_ENVELOPE_SOURCES = []


def register_envelope_source(fn):
    if callable(fn) and fn not in _ENVELOPE_SOURCES:
        _ENVELOPE_SOURCES.append(fn)


def clear_envelope_sources():
    del _ENVELOPE_SOURCES[:]


def _valid_env(env):
    return env if env and all(k in env for k in ("small", "mid", "large")) else None


def _envelope(name, vocab):
    import envelope_size
    cands = [c for c in (vocab.get("envelope_keys", {}).get(norm_text(name)),
                         vocab.get("envelope_keys", {}).get(name), name, norm_text(name)) if c]
    for cand in cands:
        env = _valid_env(envelope_size.envelope(cand))
        if env:
            return env
    for source in _ENVELOPE_SOURCES:
        for cand in cands:
            try:
                env = _valid_env(source(cand))
            except Exception:                   # noqa: BLE001 - an extra source never breaks the prior
                env = None
            if env:
                return env
    return None


def _sorted_bounds(env):
    lo = sorted(float(env[k][0]) for k in ("small", "mid", "large"))
    hi = sorted(float(env[k][1]) for k in ("small", "mid", "large"))
    return lo, hi


def size_class(env):
    if env is None:
        return None
    top = _sorted_bounds(env)[1][2]
    return "small" if top < 0.5 else ("medium" if top < 1.2 else "large")


def relation_feasible(rel, target_env, carrier_env):
    """Spec rule, conservative: prune only what even the smallest target cannot do with the largest
    carrier. Returns (feasible, reason)."""
    if rel not in ("on", "in"):
        return True, "not pruned in v1"
    if target_env is None or carrier_env is None:
        return True, "no envelope"
    if min(int(target_env.get("n", 0)), int(carrier_env.get("n", 0))) < MIN_SUPPORT_N:
        return True, "too few samples"
    t, _ = _sorted_bounds(target_env)
    _, c = _sorted_bounds(carrier_env)
    if rel == "on":
        ok = t[0] <= c[1] and t[1] <= c[2]
        return ok, "" if ok else f"feasibility: target {t} does not fit on carrier {c}"
    ok = all(t[i] <= KAPPA_IN * c[i] for i in range(3))
    return ok, "" if ok else f"feasibility: target {t} too large for the interior of {c}"


def carrier_area(carrier, vocab=None):
    """Top-surface area prior A = lambda * c2 * c3 (axis midpoints); None for floor / wall / no envelope."""
    v = vocab or load_vocab()
    if carrier in v["geometric_carriers"]:
        return None
    env = _envelope(carrier, v)
    if env is None:
        return None
    lo, hi = _sorted_bounds(env)
    mid = [(lo[i] + hi[i]) / 2.0 for i in range(3)]
    return round(float(v["carrier_area_factor"].get(carrier, 1)) * mid[1] * mid[2], 3)


def found_priors(label, aliases=(), vocab=None):
    """Size class, anchor-mode hint, feasible carriers per relation, pruned pairs and carrier areas."""
    v = vocab or load_vocab()
    names = [label] + list(aliases) + list(v["target_alias_seeds"].get(norm_text(label).replace(" ", "_"), []))
    env = next((e for e in (_envelope(n, v) for n in names) if e is not None), None)
    sc = size_class(env)
    feasible = {rel: [] for rel in v["relations"]}
    pruned = []
    # 2026-11-25 WangZX: relation_carriers (vocabulary) limits which carriers a relation can use at all,
    # then the size check prunes the physically impossible ones among them.
    for carrier in v["carriers"]:
        if carrier in v["geometric_carriers"]:
            allowed = {"floor": ("on", "next_to"), "wall": ("attached_to", "next_to")}[carrier]
            for rel in allowed:
                feasible[rel].append(carrier)
            continue
        cenv = _envelope(carrier, v)
        for rel in v["relations"]:
            allowed_carriers = (v.get("relation_carriers") or {}).get(rel)
            if allowed_carriers is not None and carrier not in allowed_carriers:
                continue                       # relation meaningless for this carrier (not a size verdict)
            ok, why = relation_feasible(rel, env, cenv)
            if ok:
                feasible[rel].append(carrier)
            else:
                pruned.append({"rel": rel, "carrier": carrier, "reason": why})
    out = {"label": label, "size_class": sc,
           "anchor_mode_hint": "region" if sc == "large" else "surface",
           "size_env_m": None, "size_support_n": None,
           "feasible": feasible, "pruned": pruned,
           "area": {c: carrier_area(c, v) for c in v["carriers"]}}
    if env is not None:
        lo, hi = _sorted_bounds(env)
        out["size_env_m"] = {"sorted_lo": [round(x, 3) for x in lo], "sorted_hi": [round(x, 3) for x in hi]}
        out["size_support_n"] = int(env.get("n", 0))
    return out


def confusable_candidates(label, labels, embed_fn, k=5, min_sim=0.45, exclude=()):
    """The k labels of `labels` nearest to `label` by embedding cosine (MiniLM), for the LLM to pick from."""
    if embed_fn is None or not labels:
        return []
    skip = {norm_key(label)} | {norm_key(x) for x in exclude}
    pool = sorted({norm_text(x) for x in labels if norm_key(x) not in skip and norm_text(x)})
    if not pool:
        return []
    vecs = embed_fn([norm_text(label)] + pool)
    q = vecs[0]
    sims = [_cos(q, vecs[i + 1]) for i in range(len(pool))]
    ranked = sorted(zip(pool, sims), key=lambda t: -t[1])
    return [name for name, s in ranked[:k] if s >= min_sim]


def _cos(a, b):
    num = sum(float(x) * float(y) for x, y in zip(a, b))
    den = math.sqrt(sum(float(x) ** 2 for x in a)) * math.sqrt(sum(float(y) ** 2 for y in b))
    return num / den if den > 0 else 0.0


# ------------------------------------------------------------------------------------------------
# Prompts
# ------------------------------------------------------------------------------------------------
def load_prompt(name, values=None, prompt_dir=None):
    """Read prompts/<name>; drop whole lines starting with '#' (fields kept for a future FOUND aligner);
    fill {{key}} placeholders. A placeholder left unfilled is an error, not a silent gap."""
    text = (Path(prompt_dir or PROMPT_DIR) / name).read_text()
    lines = [ln for ln in text.splitlines() if not ln.lstrip().startswith("#")]
    text = "\n".join(lines).strip() + "\n"
    for key, val in (values or {}).items():
        rep = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        text = text.replace("{{" + key + "}}", rep)
    left = re.findall(r"\{\{([a-zA-Z0-9_]+)\}\}", text)
    if left:
        raise KeyError(f"prompt {name}: unfilled placeholders {sorted(set(left))}")
    return text


def parse_json_reply(raw):
    """The reply's JSON object; tolerates a ```json fence around it."""
    s = str(raw or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return json.loads(m.group(0))


# ------------------------------------------------------------------------------------------------
# Reply validation
# ------------------------------------------------------------------------------------------------
def _num(x, default=0.0):
    try:
        f = float(x)
        return f if math.isfinite(f) and f >= 0 else default
    except (TypeError, ValueError):
        return default


def validate_template_reply(reply, vocab=None):
    """Clean one template-shaped reply (Prompt A, or the template part of Prompt B).
    Returns (clean, notes). Raises ValueError when nothing usable is left."""
    v = vocab or load_vocab()
    if not isinstance(reply, dict):
        raise ValueError("reply is not a JSON object")
    notes = []
    rooms = set(v["room_types"])
    mode = str(reply.get("anchor_mode") or "").strip()
    if mode not in v["anchor_modes"]:
        notes.append(f"anchor_mode {mode!r} not in vocabulary")
        mode = None
    region = {}
    for r, p in (reply.get("region_prior") or {}).items():
        rt = r if r in rooms else room_type(r, v)
        if rt is None or rt not in rooms:
            notes.append(f"room {r!r} -> other_region")
            rt = "other_region"
        region[rt] = region.get(rt, 0.0) + _num(p)
    if sum(region.values()) <= 0:
        raise ValueError("region_prior is empty")
    anchors = {}
    for r, block in (reply.get("anchors") or {}).items():
        rt = r if r in rooms else room_type(r, v)
        if rt not in rooms or not isinstance(block, dict):
            notes.append(f"anchors for room {r!r} dropped")
            continue
        items = []
        for it in block.get("items") or []:
            if not isinstance(it, dict):
                continue
            rel = str(it.get("rel") or "").strip()
            carrier = it.get("carrier")
            c = carrier if carrier in v["carriers"] else bind_carrier(carrier, v)
            if rel not in v["relations"] or c is None:
                notes.append(f"anchor {rel!r}/{carrier!r} not in vocabulary")
                continue
            items.append({"rel": rel, "carrier": c, "p": _num(it.get("p"))})
        anchors[rt] = {"items": items, "other": _num(block.get("other"))}
    conf = reply.get("confirmation") or {}
    attrs = [str(a).strip() for a in (conf.get("attributes") or []) if str(a).strip()]
    confus = []
    for c in conf.get("confusables") or []:
        if isinstance(c, dict) and str(c.get("class") or "").strip():
            confus.append({"class": norm_text(c["class"]), "cue": str(c.get("cue") or "").strip()})
    mov = str(reply.get("movability") or "").strip()
    if mov not in v["movability"]:
        mov = None
    aliases = [norm_text(a) for a in (reply.get("aliases") or []) if norm_text(a)]
    return ({"anchor_mode": mode, "region_prior": region, "anchors": anchors, "attributes": attrs,
             "confusables": confus, "movability": mov, "aliases": aliases}, notes)


# ------------------------------------------------------------------------------------------------
# Offline post-processing (spec step 5)
# ------------------------------------------------------------------------------------------------
def _normalise_region(region, rooms):
    total = sum(region.get(r, 0.0) for r in rooms)
    if total <= 0:
        out = {r: 1.0 / len(rooms) for r in rooms}
    else:
        out = {r: region.get(r, 0.0) / total for r in rooms}
    if out.get("other_region", 0.0) < REGION_FLOOR:
        rest = sum(p for r, p in out.items() if r != "other_region")
        scale = (1.0 - REGION_FLOOR) / rest if rest > 0 else 0.0
        out = {r: (p * scale if r != "other_region" else REGION_FLOOR) for r, p in out.items()}
    return {r: round(p, 4) for r, p in out.items() if p > 0}


def _finish_room(items, min_p=MIN_ANCHOR_P):
    """Merge < min_p and beyond MAX_ANCHORS into other, then enforce other >= OTHER_FLOOR."""
    items = sorted(items, key=lambda it: -it["p"])
    keep = [it for it in items if it["p"] >= min_p - 1e-12][:MAX_ANCHORS]
    total = sum(it["p"] for it in keep)
    if total > 1.0 - OTHER_FLOOR:
        scale = (1.0 - OTHER_FLOOR) / total
        for it in keep:
            it["p"] *= scale
        total = 1.0 - OTHER_FLOOR
    for it in keep:
        it["p"] = round(it["p"], 4)
    return keep, round(max(OTHER_FLOOR, 1.0 - sum(it["p"] for it in keep)), 4)


def _anchor_item(room, rel, carrier, p, found, vocab):
    return {"id": f"{vocab['room_abbrev'][room]}.{rel}.{carrier}", "rel": rel, "carrier": carrier, "p": p,
            "observable": not (rel == "in" and carrier in vocab["closed_containers"]),
            "feasible": True, "carrier_top_area_m2": (found.get("area") or {}).get(carrier)}


def postprocess(label, samples, found, vocab=None, generator=None, prompt_version=None, origin="offline",
                aliases_seed=()):
    """K validated samples -> one template (mean, agreement, presence, feasibility, floors, ids)."""
    v = vocab or load_vocab()
    if not samples:
        raise ValueError("no valid samples")
    K = len(samples)
    rooms = v["room_types"]
    region = {r: sum(s["region_prior"].get(r, 0.0) / max(sum(s["region_prior"].values()), 1e-9)
                     for s in samples) / K for r in rooms}
    region = _normalise_region(region, rooms)
    modes = Counter(s["anchor_mode"] for s in samples if s["anchor_mode"])
    mode = modes.most_common(1)[0][0] if modes else found.get("anchor_mode_hint") or "surface"
    feasible = {(rel, c) for rel, cs in (found.get("feasible") or {}).items() for c in cs}
    pruned, merged, anchors, stds = [], [], {}, []
    if mode != "region":
        for room in rooms:
            if room == "other_region" or region.get(room, 0.0) < HYP_MIN_PRIOR:
                continue
            per = {}
            for k, s in enumerate(samples):
                for it in (s["anchors"].get(room) or {}).get("items") or []:
                    per.setdefault((it["rel"], it["carrier"]), [0.0] * K)[k] += it["p"]
            items = []
            for (rel, c), ps in per.items():
                mean = sum(ps) / K
                stds.append(math.sqrt(sum((x - mean) ** 2 for x in ps) / K))
                aid = f"{v['room_abbrev'][room]}.{rel}.{c}"
                if sum(1 for x in ps if x > 0) < K / 2.0:
                    merged.append({"anchor": aid, "reason": f"present in fewer than {K}/2 samples"})
                    continue
                if feasible and (rel, c) not in feasible:
                    pruned.append({"anchor": aid, "reason": next(
                        (p["reason"] for p in found.get("pruned", []) if p["rel"] == rel and p["carrier"] == c),
                        "feasibility")})
                    continue
                items.append(_anchor_item(room, rel, c, mean, found, v))
            keep, other = _finish_room(items)
            anchors[room] = {"items": keep, "other": other}
    agreement = None
    if K > 1:
        if not stds:
            stds = [math.sqrt(sum((s["region_prior"].get(r, 0.0) / max(sum(s["region_prior"].values()), 1e-9)
                                   - region.get(r, 0.0)) ** 2 for s in samples) / K) for r in rooms]
        agreement = round(max(0.0, min(1.0, 1.0 - sum(stds) / len(stds))), 3)
    attrs = [a for a, _ in Counter(a.lower() for s in samples for a in s["attributes"]).most_common(5)]
    confus, seen = [], set()
    cand = {norm_text(c) for c in found.get("confusable_candidates") or []}
    for s in samples:
        for c in s["confusables"]:
            if c["class"] not in seen and norm_key(c["class"]) != norm_key(label):
                seen.add(c["class"])
                confus.append({"class": c["class"], "source": "candidate" if c["class"] in cand else "llm",
                               "cue": c["cue"]})
    alias_count = Counter(a for s in samples for a in s["aliases"])
    for a in aliases_seed:
        alias_count[norm_text(a)] += K
    aliases = [a for a, _ in alias_count.most_common() if norm_key(a) != norm_key(label)][:6]
    movs = Counter(s["movability"] for s in samples if s["movability"])
    mov = movs.most_common(1)[0][0] if movs else "semi"
    return {
        "schema_version": "1.0",
        "key": {"class_iri": None, "label": norm_text(label), "norm_key": norm_key(label), "aliases": aliases,
                "ancestors": [], "align_score": None},
        "physical": {"size_env_m": found.get("size_env_m"), "size_support_n": found.get("size_support_n"),
                     "size_class": found.get("size_class"), "materials_seen": []},
        "anchor_mode": mode,
        "region_prior": region,
        "anchors": anchors,
        "confirmation": {"attributes": attrs, "confusables": confus[:5]},
        "dynamics": {"movability": mov, "tau_days": v["tau_days"][mov]},
        "provenance": {"generator": generator, "prompt_version": prompt_version, "n_samples": K,
                       "agreement": agreement, "region_prior_mix": {"llm": 1.0, "found_room": 0.0, "data": 0.0},
                       "pruned": pruned, "merged": merged,
                       "found": "envelopes.json only (no ontology aligner, no room prior)",
                       "created": date.today().isoformat(), "origin": origin},
    }


def generic_prior(label, vocab=None, reason="fallback"):
    """Room types uniform (no room compatibility prior available), every anchor mass in other."""
    v = vocab or load_vocab()
    rooms = v["room_types"]
    region = _normalise_region({r: (0.0 if r == "other_region" else 1.0) for r in rooms}, rooms)
    return {"schema_version": "1.0",
            "key": {"class_iri": None, "label": norm_text(label), "norm_key": norm_key(label), "aliases": [],
                    "ancestors": [], "align_score": None},
            "physical": {"size_env_m": None, "size_support_n": None, "size_class": None, "materials_seen": []},
            "anchor_mode": "region", "region_prior": region, "anchors": {},
            "confirmation": {"attributes": [], "confusables": []},
            "dynamics": {"movability": "semi", "tau_days": v["tau_days"]["semi"]},
            "provenance": {"generator": None, "prompt_version": None, "n_samples": 0, "agreement": None,
                           "region_prior_mix": {"llm": 0.0, "found_room": 0.0, "data": 0.0}, "pruned": [],
                           "merged": [], "created": date.today().isoformat(), "origin": reason}}


# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: FOUND's SUN RGB-D compat table as the room prior b0 (task.objectnav.anchor.sun_prior). For the first
#         of the given class names whose home-scene support is >= min_samples, P(room type | class) replaces
#         the template's region_prior. SUN scene types are mapped to this vocabulary by anchor_vocab.json
#         sun_room_map; scenes with no home room type there (classroom, conference room, ...) are left out of
#         the count, otherwise "chair" (6825 of its ~10k captures in classrooms) would put almost all of its
#         mass on other_region in a house. other_region keeps the REGION_FLOOR. Below the support threshold
#         the template's own (LLM) prior stays.
# *****
def _sun_key(value):
    """Same key normalisation as info_gain.SUNRGBDRoomPrior (case, digits, '#', '_' and '-')."""
    return re.sub(r"\s+", " ", re.sub(r"[#_\-]+", " ", re.sub(r"\d+", " ", str(value or "").casefold()))).strip()


def sun_region_prior(names, compat, vocab=None, min_samples=30):
    """-> (region_prior over this vocabulary, evidence) for the first supported name, else (None, None)."""
    v = vocab or load_vocab()
    rooms = v["room_types"]
    room_map = {_sun_key(k): r for k, r in (v.get("sun_room_map") or {}).items()
                if not str(k).startswith("_") and r in rooms}
    table = {_sun_key(k): c for k, c in (compat or {}).items()}
    seen = set()
    for name in names or ():
        key = _sun_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        counts = table.get(key)
        if not isinstance(counts, dict):
            continue
        home, every = {}, 0
        for scene, n in counts.items():
            n = max(0, int(n))
            every += n
            room = room_map.get(_sun_key(scene))
            if room:
                home[room] = home.get(room, 0) + n
        total = sum(home.values())
        if total < int(min_samples):
            continue
        prior = _normalise_region({r: home.get(r, 0) / total for r in rooms}, rooms)
        return prior, {"source": "SUN RGB-D", "sunrgbd_class": key, "home_samples": total,
                       "all_samples": every, "min_samples": int(min_samples)}
    return None, None


def apply_region_prior(template, hyps, prior):
    """Hypotheses with b0 taken from `prior`: existing ones (e.g. Prompt B's, with their room instances) keep
    their anchors; a room type the prior supports but no hypothesis covers gets one from the template."""
    region_mode = template.get("anchor_mode") == "region"
    out = [dict(h, b0=float(prior.get(h["region_type"], 0.0))) for h in hyps or []]
    have = {h["region_type"] for h in out}
    for room, p in prior.items():
        if room in have or room == "other_region" or p < HYP_MIN_PRIOR:
            continue
        items, other = ([], 1.0) if region_mode else _hyp_anchors((template.get("anchors") or {}).get(room))
        out.append({"region_type": room, "room_instances": [], "b0": p, "anchors": items, "other": other})
    if "other_region" not in have:
        out.append({"region_type": "other_region", "room_instances": [],
                    "b0": max(float(prior.get("other_region", 0.0)), REGION_FLOOR), "anchors": [], "other": 1.0})
    out = [h for h in out if h["b0"] > 0 or h["region_type"] == "other_region"]
    return _norm_hyps(out)


# ------------------------------------------------------------------------------------------------
# Hypotheses
# ------------------------------------------------------------------------------------------------
def _norm_hyps(hyps):
    total = sum(h["b0"] for h in hyps)
    for h in hyps:
        h["b0"] = round(h["b0"] / total, 4) if total > 0 else round(1.0 / len(hyps), 4)
    hyps.sort(key=lambda h: (h["region_type"] == "other_region", -h["b0"]))
    for i, h in enumerate(hyps):
        h["hid"] = "h_other" if h["region_type"] == "other_region" else f"h{i + 1}"
    return hyps


def _hyp_anchors(block):
    """Observable anchors kept; unobservable ones merged into other (they could never be exhausted)."""
    items, other = [], float((block or {}).get("other", 1.0))
    for it in (block or {}).get("items") or []:
        if it.get("observable", True):
            items.append({"id": it["id"], "rel": it["rel"], "carrier": it["carrier"], "p": it["p"]})
        else:
            other += it["p"]
    return items, round(other, 4)


def hypotheses_from_template(template):
    """Mode T: one hypothesis per room type with region_prior >= 0.05, the rest in other_region."""
    hyps, other_b0 = [], 0.0
    region_mode = template.get("anchor_mode") == "region"
    for room, p in (template.get("region_prior") or {}).items():
        if room == "other_region" or p < HYP_MIN_PRIOR:
            other_b0 += p
            continue
        items, other = ([], 1.0) if region_mode else _hyp_anchors(template["anchors"].get(room))
        hyps.append({"region_type": room, "room_instances": [], "b0": p, "anchors": items, "other": other})
    hyps.append({"region_type": "other_region", "room_instances": [], "b0": max(other_b0, REGION_FLOOR),
                 "anchors": [], "other": 1.0})
    return _norm_hyps(hyps)


def process_hypotheses_b(reply_hyps, template, found, snapshot_room_ids=(), vocab=None, constraints=None):
    """Spec System 1 rules 3-6 for the hypotheses part of a Prompt-B reply, clipped against the processed
    template. An empty or unusable part gives the template's own hypotheses. Returns (hyps, notes)."""
    v = vocab or load_vocab()
    c = dict(B_CONSTRAINTS, **(constraints or {}))
    base = {h["region_type"]: h for h in hypotheses_from_template(template)}
    if not reply_hyps:
        return list(base.values()), []
    notes, out = [], {}
    feasible = {(rel, x) for rel, xs in (found.get("feasible") or {}).items() for x in xs}
    known_rooms = set(snapshot_room_ids or ())
    for h in reply_hyps:
        if not isinstance(h, dict):
            continue
        rt = h.get("region_type")
        rt = rt if rt in v["room_types"] else room_type(rt, v)
        if rt is None or rt not in v["room_types"] or rt in out:
            notes.append(f"hypothesis {h.get('region_type')!r} dropped")
            continue
        b = base.get(rt)
        b_t = b["b0"] if b else 0.0
        b0 = min(max(_num(h.get("b0")), b_t - c["max_delta_region"]), b_t + c["max_delta_region"])
        tmpl = {(a["rel"], a["carrier"]): a for a in (b["anchors"] if b else [])}
        items, new = [], []
        given = {}
        for a in h.get("anchors") or []:
            if not isinstance(a, dict):
                continue
            car = a.get("carrier") if a.get("carrier") in v["carriers"] else bind_carrier(a.get("carrier"), v)
            if a.get("rel") in v["relations"] and car:
                given[(a["rel"], car)] = _num(a.get("p"))
        for key, a in tmpl.items():
            items.append(dict(a, p=max(given.get(key, a["p"]), c["template_anchor_floor"])))
        for key, p in sorted(given.items(), key=lambda kv: -kv[1]):
            if key in tmpl:
                continue
            if feasible and key not in feasible:
                notes.append(f"new anchor {key} infeasible, dropped")
                continue
            if len(new) >= c["max_new_anchors"]:
                notes.append(f"new anchor {key} over the limit, dropped")
                continue
            new.append({"id": f"{v['room_abbrev'][rt]}.{key[0]}.{key[1]}", "rel": key[0], "carrier": key[1],
                        "p": min(p, c["max_new_anchor_p"])})
        # template anchors are kept at >= template_anchor_floor (0.02), below the offline 0.03 merge rule
        keep, other = (_finish_room(items + new, c["template_anchor_floor"]) if rt != "other_region"
                       else ([], 1.0))
        out[rt] = {"region_type": rt, "b0": b0, "anchors": keep, "other": other,
                   "room_instances": [r for r in (h.get("room_instances") or []) if r in known_rooms]}
    for rt, b in base.items():
        out.setdefault(rt, dict(b))
    if out["other_region"]["b0"] < REGION_FLOOR:
        out["other_region"]["b0"] = REGION_FLOOR
    return _norm_hyps(list(out.values())), notes


# ------------------------------------------------------------------------------------------------
# Cache lookup
# ------------------------------------------------------------------------------------------------
def lookup(templates, label, embed_fn=None, threshold=0.80):
    """exact -> alias -> embedding nearest neighbour. Returns (template | None, how, score)."""
    k = norm_key(label)
    if not templates:
        return None, "miss", None
    if k in templates:
        return templates[k], "exact", 1.0
    for t in templates.values():
        if k in {norm_key(a) for a in (t.get("key") or {}).get("aliases") or []}:
            return t, "alias", 1.0
    if embed_fn is not None:
        keys = list(templates)
        labels = [(templates[x].get("key") or {}).get("label") or x for x in keys]
        vecs = embed_fn([norm_text(label)] + labels)
        sims = [_cos(vecs[0], vecs[i + 1]) for i in range(len(keys))]
        best = max(range(len(keys)), key=lambda i: sims[i])
        if sims[best] >= threshold:
            return templates[keys[best]], "nn", round(sims[best], 3)
        return None, "miss", round(sims[best], 3)
    return None, "miss", None


# ------------------------------------------------------------------------------------------------
# Anchor score (ObjectNav semantic gain)
# ------------------------------------------------------------------------------------------------
def anchor_probability(carrier, room, hypotheses, rooms_of_type=None):
    """P(target is at an anchor with this carrier, in this room).

    Room type known: b0(h_r) * sum_rel p(carrier | h_r), shared equally by the known rooms of that type.
    Room type unknown: marginal sum_h b0(h) * p(carrier | h). Unbound carrier: 0."""
    if not carrier:
        return 0.0
    rooms_of_type = rooms_of_type or {}

    def p_in(h):
        return sum(a["p"] for a in h.get("anchors") or [] if a["carrier"] == carrier)

    if room is not None:
        h = next((x for x in hypotheses if x["region_type"] == room), None)
        if h is None:
            return 0.0
        return h["b0"] * p_in(h) / max(1, int(rooms_of_type.get(room, 1)))
    return sum(h["b0"] * p_in(h) for h in hypotheses)


# ------------------------------------------------------------------------------------------------
# Support statistics (spec step 6, evaluation only)
# ------------------------------------------------------------------------------------------------
def supports(target_box, carrier_box, tol_m=0.05):
    """Target rests on the carrier: its bottom within tol of the carrier top and the footprints overlap.
    Boxes are (min_xyz, max_xyz) with z up."""
    (tmin, tmax), (cmin, cmax) = target_box, carrier_box
    if abs(tmin[2] - cmax[2]) > tol_m:
        return False
    return tmin[0] < cmax[0] and tmax[0] > cmin[0] and tmin[1] < cmax[1] and tmax[1] > cmin[1]


# ------------------------------------------------------------------------------------------------
# Experience write-back (task success)
# ------------------------------------------------------------------------------------------------
# *****
# Date: 2026-11-27
# Editor: WangZX
# Remark: Templates are updated from confirmed experience instead of staying as the LLM wrote them. Evidence
#         is taken only from a successful ObjectNav episode (target reached, task_done accepted): the room type
#         the target stood in, the carrier it rested on and its measured size class. The update is a Dirichlet
#         pseudo-count step with prior strength N = n0 + episodes so far (n0: 10 for an offline K=5 template,
#         3 for a single-sample online one): b0'(h) = (N b0(h) + [h = found room]) / (N + 1), and the same for
#         p(carrier | found room). A "region" template whose target proved small or medium and rested on a
#         carrier becomes "surface" (anchors of the other rooms still empty: provenance.needs_refresh). The
#         first update keeps the original distributions in provenance.base for rollback; every episode is
#         listed in provenance.experience.runs. Positive evidence only (first version).
# *****
LEARN_N0 = {"offline": 10.0, "online": 3.0}
LEARN_MAX_RUNS = 50


def _box_tuple(b):
    return ((float(b["x_min"]), float(b["y_min"]), float(b["z_min"])),
            (float(b["x_max"]), float(b["y_max"]), float(b["z_max"])))


def observed_size_class(bbox):
    """Size class of one measured box (bbox dict, z up), with the thresholds of size_class."""
    try:
        lo, hi = _box_tuple(bbox)
    except (KeyError, TypeError, ValueError):
        return None
    top = max(hi[i] - lo[i] for i in range(3))
    return "small" if top < 0.5 else ("medium" if top < 1.2 else "large")


def support_carrier(target, objects, vocab=None, above_tol_m=0.10):
    """(carrier | None, supporter object_id | None, supporter label | None) for the target object.

    A supporter is another scene-graph object whose footprint contains the target's centre and whose height
    range holds the target's bottom (carrier z_min < target z_min <= carrier z_max + above_tol_m). The
    strict top-surface test of supports() is not used: a bed's box top is its headboard, not its mattress.
    Among supporters the one with the smallest footprint (most specific) wins."""
    v = vocab or load_vocab()
    try:
        (tlo, thi) = _box_tuple(target["bbox"])
    except (KeyError, TypeError, ValueError):
        return None, None, None
    cx, cy = (tlo[0] + thi[0]) / 2.0, (tlo[1] + thi[1]) / 2.0
    best = None
    for o in objects or []:
        if not isinstance(o, dict) or o.get("object_id") == target.get("object_id"):
            continue
        try:
            lo, hi = _box_tuple(o["bbox"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (lo[0] <= cx <= hi[0] and lo[1] <= cy <= hi[1] and lo[2] < tlo[2] <= hi[2] + above_tol_m):
            continue
        area = (hi[0] - lo[0]) * (hi[1] - lo[1])
        if best is None or area < best[0]:
            best = (area, o)
    if best is None:
        return None, None, None
    label = str(best[1].get("label") or "").split("#", 1)[0].strip()
    return bind_carrier(label, v), best[1].get("object_id"), label


def apply_success(template, evidence, n0, vocab=None, when=None):
    """Template updated by one successful episode. evidence: {room_type, rel, carrier, size_class, run}.
    Returns (new template, notes); the input template is not modified."""
    import copy
    from datetime import datetime
    v = vocab or load_vocab()
    t = copy.deepcopy(template)
    prov = t.setdefault("provenance", {})
    exp = prov.get("experience") or {"episodes": 0, "n0": float(n0), "runs": []}
    if "base" not in prov:
        prov["base"] = {"region_prior": copy.deepcopy(t.get("region_prior")),
                        "anchors": copy.deepcopy(t.get("anchors")), "anchor_mode": t.get("anchor_mode")}
    N = float(exp["n0"]) + int(exp["episodes"])
    rooms = v["room_types"]
    h, c = evidence.get("room_type"), evidence.get("carrier")
    rel = evidence.get("rel") or "on"
    notes = []
    if h in rooms:
        region = {r: (N * float((t.get("region_prior") or {}).get(r, 0.0)) + (1.0 if r == h else 0.0)) / (N + 1.0)
                  for r in rooms}
        t["region_prior"] = _normalise_region(region, rooms)
    else:
        notes.append("room type unknown: region_prior unchanged")
    if (t.get("anchor_mode") == "region" and evidence.get("size_class") in ("small", "medium") and c):
        t["anchor_mode"] = "surface"
        t["anchors"] = t.get("anchors") or {}
        prov["needs_refresh"] = True
        notes.append(f"anchor_mode region -> surface ({evidence.get('size_class')} target on {c})")
    if t.get("anchor_mode") != "region" and h in rooms and c:
        blk = (t.get("anchors") or {}).get(h) or {"items": [], "other": 1.0}
        items = [dict(it, p=N * float(it["p"]) / (N + 1.0)) for it in blk.get("items") or []]
        hit = next((it for it in items if it["rel"] == rel and it["carrier"] == c), None)
        if hit is not None:
            hit["p"] += 1.0 / (N + 1.0)
        else:
            items.append(_anchor_item(h, rel, c, 1.0 / (N + 1.0), {}, v))
        keep, other = _finish_room(items)
        t.setdefault("anchors", {})[h] = {"items": keep, "other": other}
    elif t.get("anchor_mode") != "region" and not c:
        notes.append("no carrier under the target: anchors unchanged")
    exp["episodes"] = int(exp["episodes"]) + 1
    stamp = when or datetime.now().isoformat(timespec="seconds")
    exp["runs"] = (exp.get("runs") or []) + [{"run": evidence.get("run"), "room": h, "rel": rel, "carrier": c,
                                              "size": evidence.get("size_class"), "time": stamp}]
    exp["runs"] = exp["runs"][-LEARN_MAX_RUNS:]
    prov["experience"] = exp
    prov["updated"] = stamp
    return t, notes


EVAL_SPLIT_WORDS = ("val", "minival", "example", "test")


def is_eval_split(path):
    """True when a dataset path names an evaluation split; statistics must never read those."""
    parts = [p.lower() for p in Path(path).resolve().parts]
    return any(w == p or p.startswith(w + "_") or p.endswith("_" + w) or f"-{w}" in p or f"{w}-" in p
               for p in parts for w in EVAL_SPLIT_WORDS) or any("hm3d_example" in p for p in parts)
