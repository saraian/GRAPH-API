# Anchor Template ver1: core changes after integrating the navigation update and FOUND

Branch `feature/exploration-objectnav`. This document covers the changes from `c3d5028` (WIP checkpoint) to
`a983637`: the integration of the upstream commit `fbdb3d0` (info gain and navigation update) and every commit after it.

Line numbers refer to `a983637`. They drift as the code changes; the function names are the stable reference.

---

## 0. One ObjectNav episode at a glance

```
initial 360° scan in place
  └─ anchor initialisation (anchor_cache.init_target)
       FOUND aligns the target name → template hit (T) / LLM-generated (L) / SUN prior as template (S) / fallback
       b0 (room prior) replaced by SUN RGB-D statistics where they exist
  └─ loop (fast system, synchronous)
       frontiers / viewpoints → info_gain scoring (geometric CRMI + semantic AnchorGain; per heading in fov mode)
       → controller picks a candidate (choose_candidate) → hybrid executor drives each segment (Nav2 / grid planner)
       → on arrival: turn to the best heading and dwell → next goal pre-selected during the dwell
       → every tick: "target found?" check (interrupts the current goto and approaches the object)
  └─ slow system (asynchronous VLM judge; gates "found" only, never writes into the 3DSG)
       ordinary match: VLM multiple choice (target vs confusable classes)
       same-group candidate: FOUND confusability group + VLM yes/no
  └─ end: arrival at the stand-off → task_done; or frontiers/viewpoints exhausted → abort (task_failed)
```

---

## 1. Integration of the navigation and info gain update (`ef20560`, merges `fbdb3d0`)

`fbdb3d0` brought the Nav2 navigation chain and a set of info gain extensions. The integration keeps the anchor mode as
the backbone and both sides' functionality; conflicts were resolved block by block.

| Part | Kept after the integration |
|---|---|
| Navigation (from `fbdb3d0`) | Nav2 executor, RTAB-Map pose-graph retries, supplementary viewpoints (V points, `sample_viewpoint_candidates`), mid-travel retargeting (`retarget_frontier`), backtrack recovery, SUN RGB-D room prior (`SUNRGBDRoomPrior`), ontology alignment cache (`cached_ontology_alignment`), re-observation-on-arrival rule |
| ObjectNav backbone | anchor mode (AnchorGain), `w_sem` weight, target pursuit / direct pursuit, `hold_for_anchor`, give-up, template write-back on success |

Integration notes:
- `info_gain.evaluate_candidates`: the additive SUN room term applies only when the scorer has no `score_viewpoint`
  (anchor off). With the anchor on, the room information is already in b0, so it is not counted twice.
- `info_gain_node.on_status_learn`: formerly `on_exploration_status`; a callback of the same name added by the merge
  shadowed it, so the template write-back never ran. Renamed.
- The "target must be re-observed after arrival" rule can rarely be met with a remote VLM at ~20 s per frame. It is now
  the switch `objectnav.arrival_reobserve`, off by default (see §5.5).

---

## 2. Information gain (candidate utility)

The utility U of a candidate (frontier or V point) is computed by `info_gain.evaluate_candidates` (L1060); the products
and discounts are in `utility()` (L1053):

```
U = [ w_geo · G  +  w_sem · (S + R) ] · e^(−λ·d) · f_reach
```

| Symbol | Meaning | Current value |
|---|---|---|
| G | geometric information gain (bits) | §2.1 |
| S | semantic gain (0–1) | §2.2 |
| R | SUN RGB-D room bonus (`SUNRGBDRoomPrior.score`) | 0 while the anchor is on |
| w_geo / w_sem | weights | 1.0 / 2.5 (w_sem = 0 in Exploration or without a target) |
| d | distance: path length when reachable, else straight line (`candidate_distance`) | |
| λ | distance decay | 0.25 /m |
| f_reach | discount for a candidate not yet reachable through known free space | 0.5 |

### 2.1 G: geometric gain (CRMI)
`GeometricGain.evaluate` (L277): a virtual scan of 180 beams up to 4 m at the candidate; the belief map is pooled to
0.2 m cells, each a 10-bin occupancy distribution. A beam sensor model gives the mutual information of every cell a
beam crosses; each cell is counted once. More unknown space → larger G; known cells contribute little.

### 2.2 S: semantic gain
**Anchor ready** (`AnchorGain.score_viewpoint`, L557):
- Region mode (large targets, scored by room): `S = unexplored prior + own-room probability + probability of other
  rooms in view` (each room once). Unexplored prior = mean b0 of the room types not checked yet; own-room probability
  = b0(room type) ÷ number of rooms of that type; a checked room scores 0.
- Surface mode (small targets, scored by carrier): `S = Σ over unchecked carriers in view of
  b0(room type) · p(carrier | room)`.
- Target recognised in view → S = 1; S is capped at 1.
- b0: SUN RGB-D statistics where the class has enough samples, else the template prior; p(carrier | room) from the
  template.
- Visibility: `objects_in_camera_view` (L710), a camera model (4 m, horizontal/vertical FOV) with occlusion by map walls
  and other objects' boxes.
- Recognising the target: LOST similarity (`SemanticGain.score_visible_objects`), label similarity ≥ 0.75.

**Anchor not ready / failed / off**: S falls back to LOST (the best LOST similarity of the visible objects), and R applies.

### 2.3 Per-heading utility in heading mode
Each of 12 headings (`heading_angles`, every 30°) is scored on its own: G_k sums only the beams inside the camera's 90°
horizontal FOV (about 1/4 of the 360° total), S_k counts only the objects visible from heading k (the room part of
region mode does not depend on the heading).

```
U_k = [G_k + 2.5·S_k] · e^(−0.25 d) · f_reach
k*  = argmax_k  U_k · (1 − 0.3 · turn_k / 180°)    ← turn cost, used only to choose the heading
U   = U_k*                                          ← the candidate's utility carries no turn cost
```
turn_k is the deviation from the arrival direction (robot → candidate).

### 2.4 Magnitudes and selection
- G: about 2–3 bits over 360°, about 0.5–1 bit per heading; w_sem·S at most 2.5. A semantic score above ~0.3 already
  matches the geometric term, and a candidate that sees the target (S = 1) almost always ranks first.
- Controller `choose_candidate` (L75): reachable through known free space first, then by U; skips candidates with
  U ≤ 0 (V points included), blacklisted points and points already reached (within 0.5 m). The hybrid executor may
  pick a frontier that is not reachable yet (its U already carries the 0.5 factor).

---

## 3. FOUND in the anchor mode

FOUND (branch `dev/ontology_materialization`) is mounted through the `EXT_*` settings of `config/local.yaml`. Without
FOUND every feature below falls back to the previous behaviour.

### 3.1 Ontology aligner — `lost3dsg/src/perception_module/found_anchor_aligner.py`

`FoundAnchorAligner` wraps FOUND's `found.kg_align.KGAlignerAdapter` and shares the instance info_gain_node loads for
the semantic gain.

| Function | Purpose |
|---|---|
| `align(label)` (L235) | target name → `{class_iri, label, aliases, ancestors, envelope_keys, align_score}`; None when FOUND abstains. The readable name is the class's `rdfs:label` (Wikidata local names are Q ids); superclass names are dropped from the aliases (so "furniture" cannot match another object) |
| `aligned_class(label)` (L72) | label → aligned class local name (cached) |
| `envelope(name)` (L60) | size distribution from FOUND's `DimensionDB`, an extra size source for the anchor |
| `confusability_groups()` (L96) | the 33 confusability groups of FOUND's retired extension `data/ontology/retired/found_home_ext.ttl`, mapped to the loaded ontology through `found.stitch.NAMES` (FOUND is not modified) |
| `disjoint(a, b)` (L175) | whether two classes are disjoint: FOUND's ontology first, then the groups (both grouped, no shared group → disjoint) |
| `same_group(a, b)` (L164) | whether two classes share a confusability group (subClassOf inherited); used by the same-group candidates (§3.5) |

### 3.2 Modes T / L / S and the SUN RGB-D b0 — `anchor_cache.py`, `anchor_template.py`

| Function | Purpose |
|---|---|
| `anchor_cache.init_target` (L232) | anchor initialisation: align → template lookup (aligned name and aliases included) → T / S / L / fallback → b0 replaced where SUN supports it → `anchor/init.json` |
| `anchor_cache._mode_l` (L334) | mode L: Prompt B after the initial scan |
| `anchor_template.sun_region_prior` (L498) | room distribution from FOUND's SUN RGB-D compat table (home scenes only, mapped to the anchor room vocabulary by `sun_room_map` in `data/anchor_vocab.json`); returned only with ≥ `room_min_target_samples` (30) samples |
| `anchor_template.apply_region_prior` (L530) | in mode L, applies the SUN prior to the LLM's hypotheses |

Modes:

| Mode | Condition | LLM calls |
|---|---|---|
| T | template cache hit (exact / alias / FOUND-aligned name) | 0 |
| S (new) | miss, but a large (region-mode) target with enough SUN samples | 0 |
| L | miss, Prompt B online | 1 |
| fallback | generation failed or online LLM disabled | 0 |

`b0_source: sunrgbd | template` in `init.json` records where b0 came from.

### 3.3 FOUND size database — `anchor_template.py`

| Function | Purpose |
|---|---|
| `register_envelope_source(fn)` (L123) | registers an extra size source (`init_target` registers `FoundAnchorAligner.envelope`) |
| `_envelope(name, vocab)` (L136) | local `data/envelopes.json` first, then the extra sources |
| `found_priors(label, aliases, vocab)` (L199) | size class, anchor-mode hint, relation feasibility; now with the aligned names and FOUND's same-concept keys |

Effect: of the 128 OVON val categories, 72 now have a size envelope (59 before).

### 3.4 Disjointness veto — `info_gain_node.disjoint_veto` (L658)

Before the "found" decision, a detection whose class is disjoint with the target's (a sofa when looking for a bed, a
sink when looking for a toilet) is dropped without a VLM call. Setting `objectnav.disjoint_veto: true`.

### 3.5 Same-group candidates + VLM judge (fast / slow systems)

Motivation: in 00800 the HM3D "wardrobe" was named "dresser" by the perception VLM (label similarity 0.71 < 0.75) and
never became a candidate.

| Function (`info_gain_node.py`) | Purpose |
|---|---|
| `found_aligner()` (L678) | the shared `FoundAnchorAligner` |
| `in_target_group(row)` (L699) | whether a detection is in the target's group (FOUND) |
| `judge_group(row)` / `_judge_group_worker` (L713 / L723) | worker thread: VLM yes/no on the object's crop, "Could this object reasonably be called a <target>?", once per object, cached |
| `confirm_target` / `_confirm_worker` (L759 / L776) | the existing VLM multiple choice (target vs the template's confusable classes); the log now carries the latency |

Rule: label similarity ≥ `group_label_threshold` (0.6) and the same FOUND group → same-group candidate; accepted only
on an explicit **yes** (a failed call does not accept). The verdict gates "found" only and is **not written into the
3DSG**. Measured 2.9–7.3 s per judgement; navigation never waits for it.

---

## 4. Hybrid executor (default; replaces the nav2 / primitive choice)

Motivation: Nav2 only picked frontiers reachable through known free space, and its global planner cannot cross unknown
space, so distant frontiers were all skipped and the robot cycled between V points of rooms it had explored.

| Function | File | Purpose |
|---|---|---|
| `choose_driver` (L502) | `exploration_controller_node.py` | per goto segment: reachable on the mapped floor → Nav2; goal on the unknown side, a pose-graph retry, or Nav2 not ready → grid planner (partial path + scan at the edge + replan) |
| `known_costmap` / `reachable_on_map` (L476 / L494) | same | a trial plan on a costmap of known space only |
| `nav2_failed` (L525) | same | a Nav2 failure (status 6) hands the same goto to the grid planner instead of ending it |
| `follow_active_goal` (L438) | same | forwards to the chosen driver: Nav2 goal / grid path |
| `Nav2Follower(on_failure=...)` | `nav2_follower.py` | asks the controller to take over before reporting a failure to the feed |
| `TaskExecutor._travel_hybrid` (L2547) | `lost3dsg/test/habitat_feed_host.py` | switches between Nav2 velocity control and primitive actions by the `mode` field of `/goto_path` |

Mid-travel retargeting (`retarget_frontier`) applies to Nav2 segments only. Setting
`task.executor: hybrid | nav2 | primitive | navmesh`, CLI `--executor`.

---

## 5. ObjectNav search strategy

### 5.1 Viewpoints need utility above the threshold
`choose_candidate(..., exempt_sources=())` (controller L75, `VIEWPOINT_SOURCES` L72): V points are no longer
pickable regardless of utility. Setting `exploration.auto.viewpoints_need_utility: true`.

### 5.2 Event-based give-up (no 60 s timer)
`give_up_if_exhausted` (L1188), helpers `may_give_up` / `scanned_here`: when ① the ranking was computed after the last
goto ended, ② the robot has scanned in place at this spot, and ③ (nav2 / hybrid) the viewpoint request has been
answered, and still nothing is selectable → `act=abort` at once (`task_failed`). No backtracks before giving up
(except with strict nav2, `recover_nav2(backtrack=...)` L1271). Setting `objectnav.give_up_when_exhausted: true`.

### 5.3 Heading mode (turn to the best heading on arrival instead of a 360° scan)

| Function | File | Purpose |
|---|---|---|
| `heading_angles(n)` (L93) | `info_gain.py` | 12 candidate headings (every 30°) |
| `GeometricGain.evaluate(viewpoint, headings, hfov)` (L277) | `info_gain.py` | each cell's information goes to its best beam; beams within the camera's horizontal FOV are summed per heading; the 360° total is unchanged |
| `objects_in_camera_view(..., headings=...)` (L710) | `info_gain.py` | the headings each object is visible from; occlusion test hoisted out of the heading loop |
| `evaluate_candidates` (L1060) | `info_gain.py` | per-heading utility in fov mode; outputs `best_yaw`, `heading_utilities`, `heading_turn_deg`; turn cost `utility × (1 − cost × turn/180°)` in the heading choice |
| `update_checked` / `robot_yaw` (L626 / L834) | `info_gain_node.py` | only carriers in view at the current heading count as checked |
| `goto_candidate` / `send_goto(yaw, dwell)` (L1281 / L1289) | controller | a candidate goto carries the best heading and the dwell; the status publishes `target_yaw` |
| pre-selection during the dwell | controller `auto_step` (L1076) | a ranking received `heading_settle_s` after arrival counts as fresh, so the next goto leaves as the dwell ends |
| `heading_action` (L115) | `path_follower.py` | the short-way turn (left / right) from the deviation |
| turn + dwell in the scan phase | `habitat_feed_host.py` L2675 | logs the heading deviation on arrival, turns to the heading, then holds still; partial-path recovery scans stay 360° |

The initial scan, scans in place and object approaches stay 360°; Exploration is unaffected.
Settings: `heading_mode: fov | scan360`, `heading_dwell_frames: 6`, `heading_turn_cost: 0.3`,
`heading_preselect: true`, `heading_settle_s: 0.5`.

### 5.4 Interrupt on target found
Every tick the controller runs `object_step` (L979) first: an accepted match → `start_approach` (L924) sends a goto that
replaces the frontier goto; when unreachable, `start_pursuit` / `start_direct_pursuit` (L807 / L791). A failed
confirmation or approach → back to normal candidate selection (a new round).

### 5.5 Arrival and "found" rules
- Arrival: `arrival_reobserve: false` (default) = reaching the stand-off with the geometric checks passed ends the task
  with `task_done` (the pre-integration rule).
- Found: with the switch off, `found` = the nearest accepted match; with it on, a detection younger than 20 s is
  required (freshness rule). This also restored the BEV target box.

---

## 6. GUI / visualisation

| Feature | Where | Notes |
|---|---|---|
| KEY EVENTS log view | `viewer.html` `KEY_LOG_RULES` / `keyLogLine` (L2437 / L2446) | ObjectNav default: key events only, "HH:MM:SS SOURCE message"; the raw per-node filters remain |
| Key lines kept past truncation | `graph_api_bridge.py` `_LAUNCH_KEY` / `LAUNCH_KEY_LINES` (L2841) | up to 400 extra key lines |
| ★ GOAL / TARGET FOUND | controller `mark_target` (L911) | one log line when heading to a new target; status field `target_object` |
| 3DSG target ring | `viewer.html` `markObjectNavTargetNode` / `OBJECTNAV_RING` (L2578 / L2577) | hollow red ring; written as a style bypass (the colour passes override classes), re-applied on every BEV poll |
| BEV heading arrow | `viewer.html` | an arrow along `target_yaw` on the chosen candidate only |
| BEV ground-truth TO ring | feed `_gt_targets` / `_gt_targets_from_catalog` (L527 / L481), dashboard `_gt_targets_from_feed` (L3504), viewer `pollGtTargets` (L2555) | red dashed ring + `TO: <category>`; same-floor instances only |
| Hover for position + image | feed `gt_view` / `_gt_sensor` / `_gt_render` / `_gt_view_jpeg`, dashboard `_gt_view_from_feed`, viewer `bevGtTip` (L3555) | a dedicated 640×480 camera, detached from the per-frame sensor set and drawn on hover only (~14 ms, cached) |

**Ground-truth isolation**: ground truth travels only "OVON runner → feed (`FEED_GT_TARGETS`, `/gt_targets`,
`/gt_view`) → dashboard → browser", never through the bridge or any ROS node. Preflight probe a12
(`lost3dsg/test/preflight_gate.py`) refuses a run whose bridge names a ground-truth token.

---

## 7. OVON evaluation tools (`tools/ovon/`)

| Function | File | Purpose |
|---|---|---|
| `load_episodes` (L67) | `episodes.py` | reads val_seen / val_unseen (never train) |
| `_goal_objects` / `same_floor` (L154 / L181) | `episodes.py` | per goal instance: centre, same-floor flag (view point within 0.5 m of the start height), one view point |
| `score_episode` (L258) | `episodes.py` | success, SPL, Soft SPL, distance to goal (habitat-lab v0.2.3 formulas, Euclidean distance) |
| `spawn_env` (L225) | `run_episodes.py` | pinned spawn; same-floor ground truth for display only |
| `running_sims` / `wait_for_free_gpu` (L375 / L390) | `run_episodes.py` | waits for the GPU before a launch and for the release after a timeout |
| `_run_once` (L400) | `run_episodes.py` | one run; a launch refused as GPU-busy is retried 3 times; still busy → "not started", not scored as a failure |

Common options: `--repeats`, `--one-per-scene`, `--episode scene:id`, `--limit`, `--executor`, `--timeout`,
`--busy-wait`, `--all-floors` (by default only episodes with a goal on the start's floor run; 26 of 6000 are skipped).
Output: `<out>/results.json` (per episode), `summary.txt`, `runs/<id>/<n>.log`.

---

## 8. Settings (`config/graphapi.yaml`; the same defaults in `config.py`)

| Setting | Default | Notes |
|---|---|---|
| `task.executor` | `hybrid` | `hybrid \| nav2 \| primitive \| navmesh` |
| `task.objectnav.anchor.aligner` | `found_anchor_aligner:FoundAnchorAligner` | FOUND aligner |
| `task.objectnav.anchor.sun_prior` | `true` | SUN RGB-D replaces b0 |
| `task.objectnav.disjoint_veto` | `true` | disjointness veto |
| `task.objectnav.group_candidates` / `group_label_threshold` | `true` / `0.6` | same-group candidates + VLM judge |
| `task.objectnav.arrival_reobserve` | `false` | require re-observation after arrival |
| `task.objectnav.give_up_when_exhausted` | `true` | event-based give-up |
| `task.objectnav.heading_mode` | `fov` | `fov \| scan360` |
| `task.objectnav.heading_dwell_frames` | `6` | dwell frames at the heading |
| `task.objectnav.heading_turn_cost` | `0.3` | turn cost of the heading choice |
| `task.objectnav.heading_preselect` / `heading_settle_s` | `true` / `0.5` | next goal chosen during the dwell |
| `exploration.auto.viewpoints_need_utility` | `true` | V points need utility above the threshold |
| `hooks.filter` | `envelope_size:SizeFilter` | FOUND admission filter off by default |
