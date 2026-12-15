#!/usr/bin/env python3
# *****
# Date: 2026-11-25
# Editor: WangZX
# Remark: Unit tests of the HyLR anchor template cache (anchor_template.py, anchor_cache.py, AnchorGain).
#         LLM and embedding functions are fakes: nothing here touches the network.
# *****
import copy
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "perception_module"))

import anchor_cache as ac  # noqa: E402
import anchor_template as at  # noqa: E402
from info_gain import AnchorGain  # noqa: E402

V = at.load_vocab()
SCHEMA_A = json.loads((at.PROMPT_DIR / "anchor_A_reply_schema.json").read_text())
SCHEMA_B = json.loads((at.PROMPT_DIR / "anchor_B_reply_schema.json").read_text())


def env(lo, hi, n=50):
    return {"small": [lo[0], hi[0]], "mid": [lo[1], hi[1]], "large": [lo[2], hi[2]], "n": n}


def sample(region, anchors, mode="surface", aliases=("flower vase",)):
    reply = {"anchor_mode": mode, "region_prior": region, "aliases": list(aliases), "movability": "semi",
             "anchors": {r: {"items": [{"rel": rel, "carrier": c, "p": p} for rel, c, p in its], "other": 0.2}
                         for r, its in anchors.items()},
             "confirmation": {"attributes": ["open top"], "confusables": [{"class": "jar", "cue": "lid"}]}}
    return at.validate_template_reply(reply, V)[0]


FOUND = {"size_class": "small", "anchor_mode_hint": "surface", "size_env_m": None, "size_support_n": None,
         "feasible": {"on": ["coffee_table", "shelf", "table", "floor"], "in": ["cabinet"], "under": [],
                      "next_to": [], "attached_to": []},
         "pruned": [{"rel": "on", "carrier": "sofa", "reason": "feasibility: test"}], "area": {"shelf": 0.5}}


# --- vocabulary mapping --------------------------------------------------------------------------
@pytest.mark.parametrize("name,expected", [
    ("Walk-in closet", "closet"), ("UnknownRoom", None), ("undetermined", None), ("Library", "office"),
    ("Open-plan kitchen and living room", "kitchen"), ("foyer", "entryway"), ("Living room", "living_room"),
    ("Laundry room", "laundry_room"), ("ballroom", "other_region")])
def test_room_type_mapping(name, expected):
    assert at.room_type(name, V) == expected


@pytest.mark.parametrize("label,expected", [
    ("shelving unit", "shelf"), ("wooden coffee table#2", "coffee_table"), ("countertop", "counter"),
    ("bedside table", "nightstand"), ("Dining Table", "dining_table"), ("pillow", None), ("couch", "sofa")])
def test_bind_carrier(label, expected):
    assert at.bind_carrier(label, V) == expected


# --- measured priors -----------------------------------------------------------------------------
def test_relation_feasibility_follows_the_spec_rules():
    vase = env((0.09, 0.09, 0.12), (0.26, 0.32, 0.99))
    drawer = env((0.05, 0.10, 0.15), (0.08, 0.30, 0.40))
    assert at.relation_feasible("in", vase, drawer)[0] is False          # vase too tall for the interior
    table = env((0.4, 0.6, 0.7), (0.8, 1.2, 2.0))
    assert at.relation_feasible("on", vase, table)[0] is True
    sofa = env((0.9, 0.9, 1.5), (1.0, 1.2, 2.6))
    nightstand = env((0.4, 0.4, 0.5), (0.55, 0.7, 0.8))
    assert at.relation_feasible("on", sofa, nightstand)[0] is False
    assert at.relation_feasible("on", sofa, env((0.4, 0.4, 0.5), (0.5, 0.7, 0.8), n=2))[0] is True  # n < 4
    assert at.relation_feasible("next_to", sofa, nightstand)[0] is True   # not pruned in v1


def test_found_priors_from_envelopes():
    f = at.found_priors("sofa", (), V)
    assert f["size_class"] == "large" and f["anchor_mode_hint"] == "region"
    assert "floor" in f["feasible"]["on"] and "floor" not in f["feasible"]["in"]
    assert "wall" in f["feasible"]["attached_to"]
    assert f["area"]["floor"] is None


# --- prompts -------------------------------------------------------------------------------------
def test_prompt_comment_lines_are_dropped_and_placeholders_checked(tmp_path):
    (tmp_path / "p.txt").write_text("# kept for FOUND: {{ancestors}}\nlabel: {{label}}\n#  rooms: {{x}}\nend\n")
    assert at.load_prompt("p.txt", {"label": "vase"}, tmp_path) == "label: vase\nend\n"
    with pytest.raises(KeyError):
        at.load_prompt("p.txt", {}, tmp_path)
    f = dict(at.found_priors("vase", (), V), confusable_candidates=["jar"])
    system, user = ac.prompt_a("vase", f, ["flower vase"], ["jar"], V)
    assert "ontology ancestors" not in user and "materials seen" not in user and "{{" not in user
    assert '"aliases"' in user and "jar" in user and "Rules:" in system


# --- post-processing -----------------------------------------------------------------------------
def test_postprocess_mean_presence_feasibility_and_floors():
    region = {"living_room": 0.5, "bedroom": 0.3, "other_region": 0.0, "bathroom": 0.2}
    s1 = sample(region, {"living_room": [("on", "coffee_table", 0.5), ("on", "shelf", 0.3), ("on", "sofa", 0.2)]})
    s2 = sample(region, {"living_room": [("on", "coffee_table", 0.6), ("on", "shelf", 0.2), ("on", "sofa", 0.2)]})
    s3 = sample(region, {"living_room": [("on", "coffee_table", 0.4), ("in", "cabinet", 0.4)]})
    t = at.postprocess("vase", [s1, s2, s3], FOUND, V, generator="fake", prompt_version="A-1.0")
    assert t["region_prior"]["other_region"] == pytest.approx(0.05, abs=1e-4)
    assert sum(t["region_prior"].values()) == pytest.approx(1.0, abs=1e-3)
    lr = t["anchors"]["living_room"]
    ids = [it["id"] for it in lr["items"]]
    assert "lr.on.coffee_table" in ids and "lr.on.shelf" in ids
    assert "lr.in.cabinet" not in ids                                    # present in 1 of 3 samples
    assert all("sofa" not in i for i in ids)                              # infeasible -> pruned
    assert any(p["anchor"] == "lr.on.sofa" for p in t["provenance"]["pruned"])
    assert lr["other"] >= 0.10 and sum(it["p"] for it in lr["items"]) + lr["other"] == pytest.approx(1, abs=1e-3)
    assert 0 <= t["provenance"]["agreement"] <= 1 and t["provenance"]["n_samples"] == 3
    assert t["key"]["aliases"] == ["flower vase"] and t["confirmation"]["confusables"][0]["class"] == "jar"
    assert t["dynamics"]["tau_days"] == 30 and t["provenance"]["region_prior_mix"]["data"] == 0.0
    assert all(it["observable"] for it in lr["items"])


def test_postprocess_caps_anchors_and_region_mode():
    items = [("on", c, 0.15) for c in ["table", "shelf", "coffee_table", "floor", "desk", "bed", "counter"]]
    found = dict(FOUND, feasible={"on": [c for _, c, _ in items]})
    t = at.postprocess("cup", [sample({"kitchen": 1.0}, {"kitchen": items})], found, V)
    k = t["anchors"]["kitchen"]
    assert len(k["items"]) == 6 and k["other"] == pytest.approx(0.10, abs=1e-3)
    big = at.postprocess("bed", [sample({"bedroom": 0.9}, {"bedroom": items}, mode="region")], found, V)
    assert big["anchors"] == {} and big["anchor_mode"] == "region"


# --- hypotheses ----------------------------------------------------------------------------------
def _vase_template():
    region = {"living_room": 0.6, "bedroom": 0.3, "garage": 0.02, "other_region": 0.08}
    s = sample(region, {"living_room": [("on", "coffee_table", 0.4), ("in", "cabinet", 0.3)],
                        "bedroom": [("on", "shelf", 0.5)]})
    return at.postprocess("vase", [s], FOUND, V)


def test_hypotheses_from_template():
    hyps = at.hypotheses_from_template(_vase_template())
    assert sum(h["b0"] for h in hyps) == pytest.approx(1.0, abs=1e-3)
    assert hyps[0]["region_type"] == "living_room" and hyps[-1]["hid"] == "h_other"
    lr = hyps[0]
    assert [a["carrier"] for a in lr["anchors"]] == ["coffee_table"]     # cabinet interior is unobservable
    assert lr["other"] >= 0.3
    assert not any(h["region_type"] == "garage" for h in hyps)            # prior < 0.05 -> other_region


def test_prompt_b_hypotheses_are_clipped_by_system1_rules():
    tmpl = _vase_template()
    base = {h["region_type"]: h["b0"] for h in at.hypotheses_from_template(tmpl)}
    reply = [{"region_type": "living_room", "b0": 0.99, "room_instances": ["room_1", "room_9"],
              "anchors": [{"rel": "on", "carrier": "coffee_table", "p": 0.0},
                          {"rel": "on", "carrier": "table", "p": 0.5},
                          {"rel": "on", "carrier": "floor", "p": 0.4},
                          {"rel": "on", "carrier": "shelf", "p": 0.3},
                          {"rel": "on", "carrier": "sofa", "p": 0.3}]}]
    hyps, notes = at.process_hypotheses_b(reply, tmpl, FOUND, ["room_1"], V)
    lr = next(h for h in hyps if h["region_type"] == "living_room")
    assert lr["room_instances"] == ["room_1"]
    ps = {a["carrier"]: a["p"] for a in lr["anchors"]}
    assert ps["coffee_table"] >= 0.02                                       # template anchor floor
    new = [c for c in ps if c != "coffee_table"]
    assert len(new) <= 2 and all(ps[c] <= 0.10 + 1e-9 for c in new)
    assert "sofa" not in ps and any("infeasible" in n for n in notes)
    raw_b0 = min(0.99, base["living_room"] + 0.15)
    assert lr["b0"] <= raw_b0 + 1e-6
    assert sum(h["b0"] for h in hyps) == pytest.approx(1.0, abs=1e-3)
    assert at.process_hypotheses_b([], tmpl, FOUND)[0][0]["region_type"] == "living_room"


# --- lookup --------------------------------------------------------------------------------------
def fake_embed(texts):
    table = {"vase": (1, 0, 0), "flower vase": (0.98, 0.1, 0), "urn": (0.9, 0.3, 0), "humidifier": (0, 1, 0),
             "jar": (0.7, 0.7, 0), "television": (0, 0, 1)}
    return [table.get(at.norm_text(t), (0.1, 0.1, 0.1)) for t in texts]


def test_lookup_exact_alias_nn_miss():
    cache = {"vase": _vase_template()}
    assert at.lookup(cache, "Vase")[1] == "exact"
    assert at.lookup(cache, "flower_vase")[1] == "alias"
    t, how, score = at.lookup(cache, "urn", fake_embed, 0.80)
    assert how == "nn" and t is cache["vase"] and score >= 0.8
    assert at.lookup(cache, "humidifier", fake_embed, 0.80)[1] == "miss"
    assert at.lookup({}, "vase")[1] == "miss"


def test_confusable_candidates_by_embedding():
    got = at.confusable_candidates("vase", ["jar", "television", "flower vase", "urn"], fake_embed,
                                   exclude=["flower vase"])
    assert got[:2] == ["urn", "jar"] and "television" not in got


# --- online initialisation -----------------------------------------------------------------------
def test_init_mode_t_makes_no_llm_call(tmp_path):
    off = tmp_path / "templates.json"
    off.write_text(json.dumps({"templates": {"vase": _vase_template()}}))
    cache = ac.AnchorCache(off, tmp_path / "online.json")
    calls = []
    res = ac.init_target("vase", cache, llm_fn=lambda *a: calls.append(a), out_dir=tmp_path, log=lambda m: None)
    assert res["mode"] == "T" and res["how"] == "exact" and res["llm_calls"] == 0 and not calls
    assert (tmp_path / "anchor" / "init.json").exists()


def test_init_mode_l_writes_back_then_hits(tmp_path):
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "ws" / "online.json")
    reply = copy.deepcopy(SCHEMA_B)

    def llm(system, user, temp):
        assert temp == 0.2 and "SCENE SNAPSHOT" in user
        return json.dumps(reply), {"model": "fake", "latency_s": 0.1}

    snap = {"rooms": [{"id": "room_1", "type": "living_room"}], "carriers": ["sofa"], "openings": []}
    waited = []
    res = ac.init_target("humidifier", cache, llm_fn=llm, wait_scan=lambda: waited.append(1),
                         snapshot_fn=lambda: snap, out_dir=tmp_path, log=lambda m: None)
    assert res["mode"] == "L" and res["llm_calls"] == 1 and waited
    assert res["template"]["provenance"]["origin"] == "online" and res["template"]["provenance"]["n_samples"] == 1
    assert sum(h["b0"] for h in res["hypotheses"]) == pytest.approx(1.0, abs=1e-3)
    assert (tmp_path / "anchor" / "llm" / "B_humidifier.json").exists()
    again = ac.init_target("humidifier", cache, llm_fn=None, log=lambda m: None)
    assert again["mode"] == "T" and again["how"] == "exact"


def test_init_fallbacks(tmp_path):
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "online.json")

    def broken(*a):
        raise TimeoutError("slow")

    res = ac.init_target("humidifier", cache, llm_fn=broken, log=lambda m: None)
    assert res["mode"] == "fallback" and "TimeoutError" in res["reason"] and "generic" in res["reason"]
    assert sum(h["b0"] for h in res["hypotheses"]) == pytest.approx(1.0, abs=1e-3)
    off = tmp_path / "templates.json"
    off.write_text(json.dumps({"templates": {"vase": _vase_template()}}))
    res = ac.init_target("humidifier", ac.AnchorCache(off, tmp_path / "online.json"), llm_fn=broken,
                         online_llm=False, embed_fn=fake_embed, log=lambda m: None)
    assert res["mode"] == "fallback" and "System 1 only" in res["reason"] and "nearest template" in res["reason"]


def test_offline_build_reuses_raw_replies(tmp_path):
    calls = []

    def llm(system, user, temp):
        calls.append(temp)
        return json.dumps(SCHEMA_A), {"model": "fake"}

    t1, row = ac.build_template("vase", 3, llm, tmp_path / "raw", log=lambda m: None)
    assert len(calls) == 3 and row["samples"] == 3 and t1["provenance"]["n_samples"] == 3
    assert t1["provenance"]["agreement"] == 1.0                           # identical samples
    t2, row2 = ac.build_template("vase", 3, llm, tmp_path / "raw", log=lambda m: None)
    assert len(calls) == 3 and row2["llm_calls"] == 0 and t2["region_prior"] == t1["region_prior"]


# --- anchor score --------------------------------------------------------------------------------
class FakeLost:
    def score_visible_objects(self, visible, context=None):
        rows = []
        for r in visible:
            lab = r["_node"]["label"]
            sim = 1.0 if lab == "chair" else (0.9 if lab == "armchair" else 0.3)
            rows.append({"object_id": r["_node"]["object_id"], "label": lab, "lost_similarity": sim,
                         "label_similarity": sim})
        return max([x["lost_similarity"] for x in rows] or [0.0]), rows


def _node(oid, label, room):
    return {"_node": {"object_id": oid, "label": label, "room_id": room, "bbox": {}}, "distance_m": 1.0}


CHAIR_HYPS = [{"hid": "h1", "region_type": "dining_room", "b0": 0.5,
               "anchors": [{"id": "dr.next_to.dining_table", "rel": "next_to", "carrier": "dining_table", "p": 0.6}],
               "other": 0.4},
              {"hid": "h2", "region_type": "office", "b0": 0.3,
               "anchors": [{"id": "of.next_to.desk", "rel": "next_to", "carrier": "desk", "p": 0.7}], "other": 0.3},
              {"hid": "h_other", "region_type": "other_region", "b0": 0.2, "anchors": [], "other": 1.0}]


def test_anchor_gain_scores_carriers_not_label_similarity():
    g = AnchorGain(FakeLost(), CHAIR_HYPS)
    g.set_rooms({"room_1": "Dining room", "room_2": "Bedroom"})
    s_table, rows = g.score_visible_objects([_node("a", "dining table", "room_1")])
    s_pillow, _ = g.score_visible_objects([_node("b", "pillow", "room_1")])
    assert s_table == pytest.approx(0.30) and s_pillow == 0.0 and rows[0]["carrier"] == "dining_table"
    s_unknown, _ = g.score_visible_objects([_node("c", "desk", "room_x")])
    assert s_unknown == pytest.approx(0.3 * 0.7)                           # unclassified room: marginal
    s_wrong_room, _ = g.score_visible_objects([_node("d", "desk", "room_2")])
    assert s_wrong_room == 0.0                                            # bedroom has no chair hypothesis
    g.checked.add("a")
    assert g.score_visible_objects([_node("a", "dining table", "room_1")])[0] == 0.0
    assert g.score_visible_objects([_node("e", "chair", "room_2")])[0] == 1.0    # target itself
    assert g.score_visible_objects([_node("a", "dining table", "room_1"),
                                    _node("f", "desk", "room_x")])[0] == pytest.approx(0.21)


def test_anchor_gain_two_rooms_of_one_type_share_b0():
    g = AnchorGain(FakeLost(), CHAIR_HYPS)
    g.set_rooms({"r1": "dining room", "r2": "Dining Room"})
    assert g.score_visible_objects([_node("a", "dining table", "r1")])[0] == pytest.approx(0.15)


def test_aliases_raise_label_similarity():
    g = AnchorGain(FakeLost(), CHAIR_HYPS, aliases=["seat"])
    ctx = {"semantic_similarity": lambda m, a, b: 0.95 if (a, b) == ("seat", "stool") else 0.1,
           "embedding_model": object()}
    assert g.label_similarity("stool", ctx, 0.3) == 0.95
    assert g.label_similarity("lamp", ctx, 0.3) == 0.3


# --- statistics ----------------------------------------------------------------------------------
def test_support_geometry_and_split_guard():
    table = ((0, 0, 0), (1, 1, 0.75))
    assert at.supports(((0.2, 0.2, 0.76), (0.4, 0.4, 1.0)), table)
    assert not at.supports(((0.2, 0.2, 0.90), (0.4, 0.4, 1.0)), table)     # floating 15 cm above
    assert not at.supports(((2.0, 2.0, 0.75), (2.2, 2.2, 1.0)), table)     # beside, not on
    assert at.is_eval_split("/data/hm3d/versioned_data/hm3d-0.2/hm3d/val")
    assert at.is_eval_split("/g/datasets/hm3d_example")
    assert at.is_eval_split("/data/hm3d-val-habitat")
    assert not at.is_eval_split("/data/hm3d/versioned_data/hm3d-0.2/hm3d/train")


def test_region_mode_scores_rooms_and_skips_rooms_visited():
    hyps = [{"hid": "h1", "region_type": "dining_room", "b0": 0.4, "anchors": [], "other": 1.0},
            {"hid": "h2", "region_type": "bedroom", "b0": 0.2, "anchors": [], "other": 1.0},
            {"hid": "h_other", "region_type": "other_region", "b0": 0.4, "anchors": [], "other": 1.0}]
    g = AnchorGain(FakeLost(), hyps, anchor_mode="region")
    g.set_rooms({"r1": "Dining room", "r2": "bedroom", "r3": "UnknownRoom"})
    two_in_r1 = [_node("a", "dining table", "r1"), _node("b", "lamp", "r1")]
    assert g.score_visible_objects(two_in_r1)[0] == pytest.approx(0.4)          # one room counted once
    assert g.score_visible_objects([_node("c", "lamp", "r3")])[0] == pytest.approx(0.3)   # mean b0
    assert g.score_visible_objects(two_in_r1 + [_node("d", "rug", "r2")])[0] == pytest.approx(0.6)
    g.checked_rooms.add("r1")
    assert g.score_visible_objects(two_in_r1)[0] == 0.0


def _box_node(oid, label, x, y, room_id="room_robot"):
    return {"_node": {"object_id": oid, "label": label, "room_id": room_id,
                      "bbox": {"x_min": x - 0.2, "x_max": x + 0.2, "y_min": y - 0.2, "y_max": y + 0.2}}}


def test_region_mode_uses_room_polygons_and_frontier_viewpoint():
    hyps = [{"hid": "h1", "region_type": "dining_room", "b0": 0.4, "anchors": [], "other": 1.0},
            {"hid": "h2", "region_type": "bedroom", "b0": 0.2, "anchors": [], "other": 1.0},
            {"hid": "h_other", "region_type": "other_region", "b0": 0.4, "anchors": [], "other": 1.0}]
    g = AnchorGain(FakeLost(), hyps, anchor_mode="region")
    sq = lambda x0, y0: [[x0, y0], [x0 + 4, y0], [x0 + 4, y0 + 4], [x0, y0 + 4]]
    g.set_rooms({"r1": "bedroom", "r2": "Dining room"}, {"r1": sq(0, 0), "r2": sq(4, 0)})
    g.checked_rooms.add("r1")                                  # the robot is / was in r1
    # every object carries room_id of the robot's room; geometry puts the table in r2
    table_in_r2 = _box_node("t", "dining table", 6.0, 2.0, room_id="r1")
    # every frontier gets the unexplored prior: mean b0 of unchecked types = dining 0.4 (bedroom checked)
    s, rows = g.score_viewpoint((2.0, 2.0), [table_in_r2])
    assert rows[0]["room_id"] == "r2" and s == pytest.approx(0.8)   # unexplored + looks into r2
    assert g.score_viewpoint((2.0, 2.0), [])[0] == pytest.approx(0.4)    # in checked r1: unexplored only
    assert g.score_viewpoint((9.0, 2.0), [])[0] == pytest.approx(0.4)    # outside every room
    assert g.score_viewpoint((6.0, 2.0), [table_in_r2])[0] == pytest.approx(0.8)   # in r2, r2 counted once
    g.checked_rooms.add("r2")
    assert g.score_viewpoint((6.0, 2.0), [table_in_r2])[0] == 0.0       # every type checked
    assert g.score_viewpoint((2.0, 2.0), [_box_node("c", "chair", 6.0, 2.0)])[0] == 1.0


def test_surface_mode_room_type_from_polygon():
    g = AnchorGain(FakeLost(), CHAIR_HYPS)
    g.set_rooms({"r1": "Bedroom", "r2": "dining room"}, {"r2": [[0, 0], [4, 0], [4, 4], [0, 4]]})
    s, rows = g.score_viewpoint((10.0, 10.0), [_box_node("a", "dining table", 1.0, 1.0, room_id="r1")])
    assert rows[0]["room_type"] == "dining_room" and s == pytest.approx(0.30)


# *****
# Date: 2026-11-27
# Editor: WangZX
# Remark: Experience write-back on task success (apply_success, support_carrier, observed_size_class,
#         AnchorCache.record_success and the load precedence of a learned offline template).
# *****
def _box(x0, y0, z0, x1, y1, z1):
    return {"x_min": x0, "y_min": y0, "z_min": z0, "x_max": x1, "y_max": y1, "z_max": z1}


def _pillow_region():
    t = copy.deepcopy(_vase_template())
    t["key"]["label"], t["key"]["norm_key"] = "pillow", "pillow"
    t["anchor_mode"], t["anchors"] = "region", {}
    t["region_prior"] = {"living_room": 0.3, "bedroom": 0.55, "other_region": 0.15}
    t["provenance"]["origin"] = "online"
    return t


def test_apply_success_moves_room_and_carrier_by_one_pseudo_count():
    base = _vase_template()
    snap = copy.deepcopy(base)
    b0 = base["region_prior"]["living_room"]
    p0 = next(i["p"] for i in base["anchors"]["living_room"]["items"] if i["carrier"] == "coffee_table")
    new, notes = at.apply_success(base, {"room_type": "living_room", "rel": "on", "carrier": "coffee_table",
                                         "size_class": "small", "run": "r1"}, n0=10)
    assert base == snap                                                    # input untouched
    assert new["region_prior"]["living_room"] == pytest.approx((10 * b0 + 1) / 11, abs=2e-3)
    p1 = next(i["p"] for i in new["anchors"]["living_room"]["items"] if i["carrier"] == "coffee_table")
    assert p1 > p0
    prov = new["provenance"]
    assert prov["experience"]["episodes"] == 1 and prov["experience"]["runs"][0]["run"] == "r1"
    assert prov["base"]["region_prior"] == snap["region_prior"] and not notes
    # the second episode uses N = n0 + 1 and keeps the first base snapshot
    new2, _ = at.apply_success(new, {"room_type": "bedroom", "rel": "on", "carrier": "nightstand",
                                     "size_class": "small", "run": "r2"}, n0=99)
    assert new2["provenance"]["experience"]["episodes"] == 2 and new2["provenance"]["experience"]["n0"] == 10
    assert any(i["carrier"] == "nightstand" for i in new2["anchors"]["bedroom"]["items"])    # new carrier
    assert new2["provenance"]["base"] == prov["base"]


def test_apply_success_turns_a_small_region_target_into_surface():
    new, notes = at.apply_success(_pillow_region(), {"room_type": "bedroom", "rel": "on", "carrier": "bed",
                                                     "size_class": "small", "run": "r"}, n0=3)
    assert new["anchor_mode"] == "surface" and new["provenance"]["needs_refresh"]
    assert new["region_prior"]["bedroom"] == pytest.approx((3 * 0.55 + 1) / 4, abs=2e-3)
    items = new["anchors"]["bedroom"]["items"]
    assert [(i["rel"], i["carrier"]) for i in items] == [("on", "bed")] and items[0]["p"] == pytest.approx(0.25)
    assert any("region -> surface" in n for n in notes)
    # a large region target stays region; an unknown room changes nothing but the episode count
    big, _ = at.apply_success(_pillow_region(), {"room_type": None, "carrier": "floor", "size_class": "large"}, 3)
    assert big["anchor_mode"] == "region" and big["region_prior"] == _pillow_region()["region_prior"]
    assert big["provenance"]["experience"]["episodes"] == 1


def test_support_carrier_and_observed_size():
    pillow = {"object_id": "p", "label": "pillow", "bbox": _box(1.0, 1.0, 0.55, 1.45, 1.4, 0.7)}
    bed = {"object_id": "b", "label": "bed#1", "bbox": _box(0.0, 0.0, 0.0, 2.0, 2.2, 1.1)}    # headboard top
    rug = {"object_id": "r", "label": "rug", "bbox": _box(-1, -1, 0.0, 3, 3, 0.02)}
    lamp = {"object_id": "l", "label": "lamp", "bbox": _box(5, 5, 0.0, 5.3, 5.3, 1.5)}
    assert at.support_carrier(pillow, [bed, rug, lamp, pillow], V) == ("bed", "b", "bed")
    assert at.support_carrier(pillow, [rug, lamp], V) == (None, None, None)
    assert at.observed_size_class(pillow["bbox"]) == "small"
    assert at.observed_size_class(bed["bbox"]) == "large"
    assert at.observed_size_class({}) is None


def test_record_success_writes_online_and_learned_offline_copy_wins(tmp_path):
    off, on = tmp_path / "templates.json", tmp_path / "online.json"
    vase = _vase_template()
    vase["provenance"]["created"] = "2026-11-25"
    off.write_text(json.dumps({"templates": {"vase": vase}}))
    cache = ac.AnchorCache(off, on)
    logs = []
    ev = {"room_type": "living_room", "rel": "on", "carrier": "shelf", "size_class": "small", "run": "r1"}
    new, _ = cache.record_success("vase", ev, log=logs.append)
    assert json.loads(off.read_text())["templates"]["vase"] == vase      # offline file never rewritten
    stored = json.loads(on.read_text())["templates"]["vase"]
    assert stored["provenance"]["origin_base"] == "offline" and stored["provenance"]["base_created"] == "2026-11-25"
    assert stored["provenance"]["experience"]["n0"] == 10
    assert cache.load()["vase"]["provenance"]["experience"]["episodes"] == 1      # learned copy wins
    assert any("[HyLR][LEARN] vase" in m for m in logs)
    # a rebuilt offline template (newer) wins again over the copy learned from the old one
    vase2 = copy.deepcopy(vase)
    vase2["provenance"]["created"] = "2026-12-01"
    off.write_text(json.dumps({"templates": {"vase": vase2}}))
    assert "experience" not in ac.AnchorCache(off, on).load()["vase"]["provenance"]
    # an online template is updated in place with n0 = 3; an unknown label writes nothing
    on.write_text(json.dumps({"templates": {"pillow": _pillow_region()}}))
    p, _ = ac.AnchorCache(off, on).record_success(
        "pillow", {"room_type": "bedroom", "carrier": "bed", "size_class": "small", "run": "r2"}, log=logs.append)
    assert p["provenance"]["experience"]["n0"] == 3 and "origin_base" not in p["provenance"]
    assert ac.AnchorCache(off, on).record_success("toaster", ev, log=logs.append) == (None, ["no template"])


# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: FOUND fusion: SUN RGB-D room prior as b0 (anchor_template.sun_region_prior / apply_region_prior,
#         anchor_cache.init_target compat=...) and the FOUND aligner adapter (found_anchor_aligner.py).
# *****
COMPAT = {
    "vase": {"living room": 30, "dining room": 10, "classroom": 500},     # 40 home captures
    "chair": {"classroom": 6825, "office": 1319, "living room": 453, "bedroom": 392},
    "rare thing": {"living room": 3},
    "bed": {"bedroom": 900, "hotel room": 100},
}


def test_sun_prior_replaces_with_home_scenes_only():
    prior, ev = at.sun_region_prior(["vase"], COMPAT, V, 30)
    assert ev["home_samples"] == 40 and ev["all_samples"] == 540
    assert prior["living_room"] > prior["dining_room"] > 0
    assert prior["other_region"] == pytest.approx(at.REGION_FLOOR)      # classroom is not a home room
    assert sum(prior.values()) == pytest.approx(1.0, abs=1e-3)


def test_sun_prior_below_support_is_none_and_next_name_is_tried():
    assert at.sun_region_prior(["rare thing"], COMPAT, V, 30) == (None, None)
    prior, ev = at.sun_region_prior(["rare thing", "chair"], COMPAT, V, 30)
    assert ev["sunrgbd_class"] == "chair" and prior["office"] > prior["living_room"]


def test_apply_region_prior_keeps_existing_hypotheses_and_adds_missing_rooms():
    tmpl = _vase_template()
    hyps = [{"region_type": "living_room", "room_instances": ["r1"], "b0": 0.9,
             "anchors": [{"id": "a", "rel": "on", "carrier": "table", "p": 1.0}], "other": 0.0},
            {"region_type": "other_region", "room_instances": [], "b0": 0.1, "anchors": [], "other": 1.0}]
    prior, _ = at.sun_region_prior(["vase"], COMPAT, V, 30)
    out = at.apply_region_prior(tmpl, hyps, prior)
    by = {h["region_type"]: h for h in out}
    assert by["living_room"]["room_instances"] == ["r1"] and "dining_room" in by
    assert sum(h["b0"] for h in out) == pytest.approx(1.0, abs=1e-3)


def test_init_mode_t_takes_sun_b0_without_touching_the_cache(tmp_path):
    off = tmp_path / "templates.json"
    off.write_text(json.dumps({"templates": {"vase": _vase_template()}}))
    cache = ac.AnchorCache(off, tmp_path / "online.json")
    res = ac.init_target("vase", cache, compat=COMPAT, log=lambda m: None)
    assert res["mode"] == "T" and res["b0_source"] == "sunrgbd"
    assert res["template"]["provenance"]["region_prior_mix"]["found_room"] == 1.0
    assert json.loads(off.read_text())["templates"]["vase"]["region_prior"] == _vase_template()["region_prior"]
    res2 = ac.init_target("vase", cache, log=lambda m: None)                # no table: template prior
    assert res2["b0_source"] == "template"


def test_init_region_target_with_sun_support_needs_no_llm(tmp_path, monkeypatch):
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "online.json")
    monkeypatch.setattr(at, "found_priors", lambda label, aliases=(), vocab=None: {"anchor_mode_hint": "region"})
    calls = []
    res = ac.init_target("bed", cache, llm_fn=lambda *a: calls.append(a), compat=COMPAT, log=lambda m: None)
    assert res["mode"] == "S" and not calls and res["llm_calls"] == 0
    assert res["hypotheses"][0]["region_type"] == "bedroom"


def test_found_anchor_aligner_maps_found_alignment():
    import types
    import found_anchor_aligner as faa
    calls = []

    class Inner:
        def align(self, label):
            calls.append(label)
            if label == "banana":
                return types.SimpleNamespace(aligned=None, score=0.83, evidence="gap", iri=None)
            return types.SimpleNamespace(aligned="DesignedChair", score=0.9, evidence="kg", iri="x#DesignedChair")

        def envelope_candidates(self, cls):
            return ["designedchair", "chair"]

    a = faa.FoundAnchorAligner(Inner())
    out = a.align("office chair")
    assert out["label"] == "designed chair" and "chair" in out["aliases"] and out["align_score"] == 0.9
    assert a.align("banana") is None
    a.align("office chair")
    assert calls.count("office chair") == 1                                # cached


# *****
# Date: 2026-12-02
# Editor: WangZX
# Remark: FOUND size database as an extra envelope source, aligned names in the size lookup, and the
#         disjointness verdict of FoundAnchorAligner.
# *****
def test_extra_envelope_source_fills_an_unknown_label():
    at.clear_envelope_sources()
    try:
        assert at.found_priors("zorbulator", [], V)["size_class"] is None
        at.register_envelope_source(lambda name: env((0.5, 0.6, 1.5), (0.8, 0.9, 2.0), n=40)
                                    if name == "zorbulator" else None)
        at.register_envelope_source(lambda name: 1 / 0)                       # a broken source is skipped
        f = at.found_priors("zorbulator", [], V)
        assert f["size_class"] == "large" and f["anchor_mode_hint"] == "region" and f["size_support_n"] == 40
    finally:
        at.clear_envelope_sources()


def test_init_uses_aligned_names_and_envelope_keys_for_the_size(tmp_path, monkeypatch):
    import types
    seen = []
    real = at.found_priors

    def spy(label, aliases=(), vocab=None):
        seen.append(list(aliases))
        return real(label, aliases, vocab)

    monkeypatch.setattr(at, "found_priors", spy)
    aligner = types.SimpleNamespace(
        align=lambda label: {"label": "sofa", "aliases": ["settee"], "envelope_keys": ["sofa_bed"],
                             "align_score": 0.9},
        envelope=lambda name: None)
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "online.json")
    try:
        ac.init_target("couch", cache, compat=dict(COMPAT, sofa={"living room": 400}), aligner=aligner,
                       log=lambda m: None, online_llm=False)
    finally:
        at.clear_envelope_sources()
    assert any({"sofa", "settee", "sofa_bed"} <= set(a) for a in seen)


def test_found_anchor_aligner_disjoint_verdicts():
    import types
    import found_anchor_aligner as faa
    classes = {"bed": "Bed", "sofa": "Sofa", "couch": "Sofa", "banana": None, "thing": "Thing"}

    class Inner:
        def align(self, label):
            return types.SimpleNamespace(aligned=classes.get(label), score=0.9, evidence="", iri=None)

        def disjoint(self, a, b):
            if "Thing" in (a, b):
                raise KeyError(a)
            return {a, b} == {"Bed", "Sofa"}

    a = faa.FoundAnchorAligner(Inner())
    assert a.disjoint("bed", "sofa")[0] is True
    assert a.disjoint("couch", "sofa")[0] is False                            # same class
    assert a.disjoint("banana", "sofa")[0] is None                            # not aligned: no verdict
    assert a.disjoint("thing", "sofa")[0] is None                             # unknown to the index
    assert faa.FoundAnchorAligner(types.SimpleNamespace(align=Inner().align)).disjoint("bed", "sofa")[0] is None


# 2026-12-02 WangZX: confusability groups (FOUND's retired extension) as a second disjointness source
def test_found_anchor_aligner_confusability_groups(tmp_path, monkeypatch):
    import types
    rdflib = pytest.importorskip("rdflib")
    import found_anchor_aligner as faa
    ex = "http://example.org/o#"
    ttl = tmp_path / "groups.ttl"
    ttl.write_text(f"""@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix x: <{ex}> .
[] a owl:AllDisjointClasses ; owl:members ( x:Bed [ a owl:Class ; owl:unionOf ( x:Chair x:Sofa ) ] ) .
""")
    monkeypatch.setenv("FOUND_CONFUSABILITY_GROUPS", str(ttl))
    g = rdflib.Graph()
    E = rdflib.Namespace(ex)
    for c in ("Bed", "Chair", "Sofa", "Furniture", "Lamp"):
        g.add((E[c], rdflib.RDF.type, rdflib.OWL.Class))
    g.add((E.Armchair, rdflib.RDFS.subClassOf, E.Chair))
    classes = {"bed": "Bed", "armchair": "Armchair", "sofa": "Sofa", "lamp": "Lamp"}

    class Inner:
        _g, _rdflib = g, rdflib

        def align(self, label):
            c = classes.get(label)
            return types.SimpleNamespace(aligned=c, iri=ex + c if c else None, score=0.9, evidence="")

        def disjoint(self, a, b):
            return False                                                       # the stitched index knows nothing

    a = faa.FoundAnchorAligner(Inner())
    assert len(a.confusability_groups()) == 2
    assert a.disjoint("bed", "sofa")[0] is True                               # across groups
    assert a.disjoint("armchair", "sofa")[0] is False                         # one group, via subClassOf
    assert a.disjoint("lamp", "bed")[0] is False                              # lamp in no group: index answer



# 2026-12-03 WangZX: same_group -- one shared confusability group (subclasses included) -> True
def test_found_anchor_aligner_same_group(tmp_path, monkeypatch):
    import types
    rdflib = pytest.importorskip("rdflib")
    import found_anchor_aligner as faa
    ex = "http://example.org/o#"
    ttl = tmp_path / "groups.ttl"
    ttl.write_text(f"""@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix x: <{ex}> .
[] a owl:AllDisjointClasses ; owl:members ( x:Bed [ a owl:Class ; owl:unionOf ( x:Cupboard x:Dresser ) ] ) .
""")
    monkeypatch.setenv("FOUND_CONFUSABILITY_GROUPS", str(ttl))
    g = rdflib.Graph()
    E = rdflib.Namespace(ex)
    for c in ("Bed", "Cupboard", "Dresser", "Lamp"):
        g.add((E[c], rdflib.RDF.type, rdflib.OWL.Class))
    g.add((E.Wardrobe, rdflib.RDFS.subClassOf, E.Cupboard))
    classes = {"wardrobe": "Wardrobe", "dresser": "Dresser", "bed": "Bed", "lamp": "Lamp", "couch": None}

    class Inner:
        _g, _rdflib = g, rdflib

        def align(self, label):
            c = classes.get(label)
            return types.SimpleNamespace(aligned=c, iri=ex + c if c else None, score=0.9, evidence="")

    a = faa.FoundAnchorAligner(Inner())
    assert a.same_group("dresser", "wardrobe")[0] is True                    # Wardrobe < Cupboard, one group
    assert a.same_group("bed", "wardrobe")[0] is False                       # both grouped, no shared group
    assert a.same_group("lamp", "wardrobe")[0] is None                       # lamp in no group
    assert a.same_group("couch", "wardrobe")[0] is None                      # not aligned


# *****
# Date: 2026-12-14
# Editor: WangZX
# Remark: Deferred mode L (init_target defer_l): the fallback is returned at once without an LLM call;
#         resume_l runs mode L later with the same post-processing and write-back, or raises.
# *****
def test_init_deferred_mode_l_resumes_later(tmp_path):
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "ws" / "online.json")
    calls = []

    def llm(system, user, temp):
        calls.append(1)
        return json.dumps(copy.deepcopy(SCHEMA_B)), {"model": "fake", "latency_s": 0.1}

    snap = {"rooms": [{"id": "room_1", "type": "living_room"}], "carriers": ["sofa"], "openings": []}
    res = ac.init_target("humidifier", cache, llm_fn=llm, snapshot_fn=lambda: snap, out_dir=tmp_path,
                         log=lambda m: None, defer_l=True)
    assert res["mode"] == "fallback" and "pending" in res["reason"] and not calls
    assert callable(res["resume_l"]) and (tmp_path / "anchor" / "init.json").exists()
    late = res["resume_l"]()
    assert late["mode"] == "L" and late["llm_calls"] == 1 and calls == [1] and late["deferred_l"]
    assert sum(h["b0"] for h in late["hypotheses"]) == pytest.approx(1.0, abs=1e-3)
    assert "llm_s" in late["timing"] and (tmp_path / "anchor" / "init_L.json").exists()
    assert ac.init_target("humidifier", cache, llm_fn=None, log=lambda m: None)["mode"] == "T"


def test_init_deferred_mode_l_failure_raises_and_hit_is_not_deferred(tmp_path):
    cache = ac.AnchorCache(tmp_path / "none.json", tmp_path / "online.json")

    def broken(*a):
        raise TimeoutError("slow")

    res = ac.init_target("humidifier", cache, llm_fn=broken, log=lambda m: None, defer_l=True)
    with pytest.raises(TimeoutError):
        res["resume_l"]()
    off = tmp_path / "templates.json"
    off.write_text(json.dumps({"templates": {"vase": _vase_template()}}))
    hit = ac.init_target("vase", ac.AnchorCache(off, tmp_path / "online.json"), llm_fn=broken,
                         log=lambda m: None, defer_l=True)
    assert hit["mode"] == "T" and "resume_l" not in hit
