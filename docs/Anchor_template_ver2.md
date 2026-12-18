# Anchor Template ver2: OVON evaluation, hypothesis lifecycle, task-driven 3DSG

Branch `feature/exploration-objectnav`, changes after [ver1](Anchor_template_ver1.md) (`71033c1`) up to `9adba8f`.
The lifecycle (§3) and the task-driven 3DSG (§2) are not yet validated in simulation.

---

## 1. Evaluation

**Official protocol: HM3D-OVON** (`graphapi_cli/ovon.py`, feed side in `lost3dsg/test/habitat_feed_host.py`).
STOP required; success = STOP within 0.25 m geodesic of a goal viewpoint; 500 discrete actions
(forward 0.25 m, turn 30°); primitive executor. Each run writes `ovon_metrics.json` and `ovon_reference_path.json`.
Settings match the OVON configs and the DAgRL checkpoint except: GRAPH-API camera, single storey, real-time
asynchronous perception with a wall-clock limit (report these).

**Runner** `tools/ovon/run_episodes.py`

| Option | Values |
|---|---|
| `--protocol` | `ovon` (official) · `hybrid` (internal: hybrid executor, 1.0 m Euclidean, no STOP) |
| `--frontend` | `task` (ours, §2) · `boxer` · `vlm` (full VLM + VitSAM) |
| `--observe-wait` | `on` / `off` (§2) |
| `--focus-confirmation`, `--frame-queue-max`, `--boxer-frame-timeout` | detection options |
| `--sample N --seed S` | N random same-floor episodes from distinct scenes |

Options are merged over the base config into `<out>/configs/run.yaml`. The runner waits for a free GPU before each
launch and retries a launch refused as busy.

**Baselines** (`tools/baselines/`): DAgRL (public OVON checkpoint), VLFM (RTNav reproduction), DAgRL+OD.
`python3 -m tools.baselines.ovon_compare --directory <dir> prepare|report` pairs them with our runs on the same
episodes. The dashboard's multi-episode sweep exposes protocol, perception frontend and focus confirmation.

**Shared comparison set**: `benchmarks/ovon-comparison/eight` (val_unseen, 8 episodes) with the DAgRL, VLFM and
DAgRL+OD results; see §7.3.

---

## 2. Perception: task-driven 3DSG (ObjectNav only)

`task.objectnav.task_driven_3dsg`; Building and Exploration are unchanged.

| Part | Where | What |
|---|---|---|
| Local detector | `task_driven_owlv2.py` | OWLv2 with a task vocabulary (target, template aliases and carriers, landmark furniture, distractors) replaces the per-frame scene VLM |
| 3D boxes | `boxer_worker.py` (lift only), `detection_pipeline.py` | `geometry: boxernet` lifts each OWLv2 box with BoxerNet (`lift_threshold_3d` 0.5, target 0.3); `vitsam` remains selectable |
| Confirmation view | `perception_2.py`, `exploration_controller_node.py` | On a verify or pre-STOP view the frame jumps the queue; a target-focused VLM (`vlm.confirm`, cloud model) judges the proposals; verdict on `/objectnav/confirmation_result`. Pre-STOP: fail-open after `pre_stop_timeout_s`; an accepted box away from the approached object is another instance |
| Observe wait | `perception_2.py` (`/perception/status`), `info_gain_node.py`, controller | At a stop the robot waits until its frames are processed and merged into the scene graph |

The scene VLM (`vlm.*`) and the confirmation VLM (`vlm.confirm.*`) are configured separately.

---

## 3. Hypothesis lifecycle and memory (P0–P3)

`task.objectnav.lifecycle`, `task.objectnav.route`, `task.objectnav.recovery`. All "learning" is online counting
and Bayesian updating (training-free); memories are read and written at test time.

### 3.1 Architecture

Memory management is one loop: the working memory is updated by observations, anomalies are rectified from it,
and the long-term memories are recalled at the start and committed at the end of an episode.

```
             ┌──────────────────────── Memory management ─────────────────────────┐
 3DSG ─obs──▶│ M_W working memory (this episode)                                  │
             │   Where belief (room types, carrier anchors) · What belief (target)│
             │   coverage c · reject set · expectation Ê · recovery history H^R   │
             │ Long-term memories (across episodes, bounded)                      │
             │   M_S semantic   online.json      class-level anchor templates     │
             │   M_E experience experience.json  anomaly → corrective action      │
             │ Recall · Update · Monitor · Rectify · Commit                       │
             └───────────────┬──────────────────────────────────▲─────────────────┘
                     prior / hypotheses                  observations / outcomes
                             ▼                                  │
                  route (RPT*) → hybrid executor (Nav2 / grid planner)
```

| Operation | When | What |
|---|---|---|
| Recall | episode start | M_S → template (T / L / S / fallback) → initial hypotheses H0 (b0, p(carrier \| room)) |
| Update | every ranking | observations → Where / What posteriors, coverage, reject set |
| Monitor | every tick / ranking | anomaly detection on four levels (§3.5) |
| Rectify | on an anomaly | retrieve M_E, act on the lowest sufficient level, append to H^R |
| Commit | episode end / per anomaly | M_S on a confident success; M_E after each corrective action |

### 3.2 Working memory M_W

**Where belief** (`hylr_belief.WhereBelief`, `lifecycle.belief: bayes`). Single-target mixture: inside room type h the
mass is split into carrier anchors `P(a|h) = p(carrier|h) / n_rooms(h)`, a room residual and undiscovered rooms.

- Coverage of a carrier instance (matched by position, not object id) after each look:
  `c ← 1 − (1 − c)(1 − α·pd(d)·vis)`, α = 0.85, pd = 1 up to 1.8 m, 0 at 3.5 m.
- Room-type posterior: `b_t(h) ∝ b0(h)·[1 − Σ_a P(a|h)c(a) − P(other|h)c_region − P(undisc|h)c_undisc]`.
- Anchor posterior: `P_t(a) ∝ b_t(h)·P(a|h)·(1 − c(a))`.
- Undiscovered rooms of type h keep `u_h = max(0.1, (E[n_h] − n_obs(h)) / E[n_h])` (`expected_rooms`, e.g. bedroom 2).
- Evidence `Z_t` (mass before normalisation) < 0.05 means the prior is contradicted (L4, §3.5).

A searched-but-empty carrier lowers its room's weight without zeroing it, and its mass moves to the other anchors of
the room (e.g. table checked → counter's share rises from 0.3 to 0.55).

**What belief** (`hylr_belief.WhatBelief`, `lifecycle.confirm: evidence`). Log-odds per candidate (position + label):
`l(o) = l0 + Σ log LR`.

| Source | Prior / likelihood ratio |
|---|---|
| exact label (similarity ≥ 0.9) | prior 0.9 |
| passes the found thresholds | prior 0.6 |
| FOUND same-group candidate | prior 0.3 |
| re-detection (≤ 2) | 0.8 / 0.3 |
| VLM yes / no | 0.9 / 0.2 · 0.1 / 0.8 |
| disjointness veto | hard reject |

Accept at p ≥ 0.9, reject at p ≤ 0.1. With `anchor.vlm_confirm: all` no candidate is accepted without a VLM yes.

**Reject set** (`hylr_belief.RejectSet`, `lifecycle.reject_memory`). Rejected or given-up objects by 3D position
(radius 0.5 m): they no longer score S = 1 and are not approached again.

**Episode record** (`hylr_memory.EpisodeRecord`). `<run>/memory/episode_record.json`: initial hypotheses, belief
trace, candidate decisions, found object, write-back decision. For analysis and later retraction; never recalled.

### 3.3 Semantic memory M_S

Class-level anchor templates, two layers: the offline `templates.json` (Prompt A, K samples) and the online layer
`<memory dir>/online.json` (Prompt B results and learned copies).

- **Recall**: template lookup by label, alias, FOUND-aligned name or embedding (mode T); otherwise SUN RGB-D (S),
  Prompt B in the background (L) or fallback (see ver1 §3.2).
- **Commit** (`anchor_template.apply_success`, `AnchorCache.record_success`): on a success, the room type, relation,
  carrier and size of the reached object update the template as a Dirichlet pseudo-count step with prior strength
  `N = n0 + episodes` (n0 = 10 for offline templates, 3 for online ones); a small or medium target found on a carrier
  turns a region template into a surface one. The last 50 runs are kept per class.
- **Write gate**: only the agent's own confidence, never ground truth — no write-back when the target belief is
  below `learn_min_belief` (0.95) or memory writing is off.

### 3.4 Experience memory M_E

`<memory dir>/experience.json` (`hylr_rectify.ExperienceMemory`), after HIE-Plan, shared by the controller and
info_gain_node (file lock, delta merge).

- **Entry**: retrieval key e, level, anomaly type, cause, action, s / n (ρ = s / n).
- **Key** (no CLIP): geometric features (clearance, passage width, open directions, at a doorway, room-type one-hot)
  concatenated with a MiniLM embedding of the anomaly text, L2-normalised.
- **Retrieve**: top-5 by cosine within the level.
- **Choose** (`choose_action`): direct reuse when sim ≥ θ = 0.85, ρ ≥ 0.7 and n ≥ 2; otherwise the level's ladder
  with R+ actions (ρ ≥ 0.7) first and R− actions (ρ ≤ 0.3, n ≥ 2, sim ≥ θ) last. Actions already tried for this
  anomaly cluster (H^R) are skipped; only H^R and availability can exhaust a ladder.
- **Write**: after each action, s / n of the matching entry are updated or a new entry is created. An action that
  could not be judged (LLM timeout, unavailable) is not written.
- **Maintain**: entries closer than θ are merged; above 500 entries the lowest retention
  `φ = 0.6·ρ + 0.4·log(1 + n)` is pruned.

### 3.5 Monitor / Rectify

Lowest sufficient level first; L1 runs in the controller, L2–L4 in info_gain_node. Only L3 / L4 may call the LLM
(≤ 2 calls per episode); a ladder whose actions were all unavailable holds instead of escalating.

| Level | Monitor | Rectify ladder |
|---|---|---|
| L1 motion | stuck (< 0.5 m in 20 s), A-B-A-B oscillation, 2 failures within 1 m | backtrack · rotate scan · switch driver · blacklist |
| L2 viewpoint | the expected carriers were not covered after arrival (< 50 % of the predicted gain) | other viewpoint · blacklist viewpoint · known reachable point |
| L2 verify | a VLM "no" came from a border-cut or tiny crop (`hylr_verify`) | recrop · look-up view · approach view · other side |
| L2 unreachable target | a confirmed target cannot be reached | defer and retry · approach from the other side · known reachable point |
| L3 semantic | room ≥ 70 % mapped but expected carriers absent; unknown carriers present; room unclassified | drop carrier · add carrier (FOUND feasibility) · split room type · LLM re-ground (room snapshot) |
| L4 hypothesis | Z_t < 0.05; the same place revisited 3× without a change of Z_t | discount coverage · boost other_region · LLM re-instantiate (scene snapshot) |

The KEY log shows each anomaly (`[HyLR][MONITOR]`) and the chosen action with its reason (`[HyLR][RECTIFY]`).

### 3.6 Route and semantic score

- **Route** (`hylr_route.py`, `route.mode: rpt`): RPT* ordering `ξ = Σ q_k·c_k`, q_k = belief mass still unseen after
  vertex k (element model: carrier instances, room residuals, areas behind frontiers; one (0.5 m, 30°) view cell
  counted once). Exact subset DP over ≤ 8 vertices on one 0.3 m cost grid (known free 1, unknown 1.75); only the first
  stop is executed. Anchor viewpoints (1.2 m from the top uncovered carriers) join the candidates even while
  frontiers remain. A new route must lower ξ by 10 % to replace the current goal.
- **Semantic score**: S = 0.6·T + 0.4·R. T = target semantics (non-targets ramp from 0 at label similarity 0.4 to 0.5
  at 0.75); R = relevance of the classified room containing the viewpoint (or within 1 m), else the expected relevance
  of the undiscovered rooms. No geometry inside S; G is fused at the decision.

### 3.7 Memory location across sweeps

The memory directory is `GRAPH_API_MEMORY_DIR` (runner `--memory NAME` → `/ws/memory/NAME`), else
`lifecycle.memory_dir`, else the shared `/ws/anchor_cache`. `--memory-freeze` (or `lifecycle.memory_write: false`)
makes M_S and M_E read-only — the "without cross-episode memory" ablation. For reproducible sweeps, start each one
from the same named snapshot.

Designed but not yet implemented (P4): a scene-instance memory M_I (sparse records of successful episodes, recalled
as a strong prior anchor and deleted when verification fails), soft negative evidence and exponential forgetting in
M_S, and capacity maintenance for M_S.

---|---|---|
| P0 memory | `hylr_memory.py` | Memory directory per sweep (`--memory`): semantic M_S, experience M_E; write-back can be frozen |
| P1 belief | `hylr_belief.py` | Bayesian posterior over room types and carrier anchors from detection coverage (replaces hard "checked" zeroing); evidence Z_t alarm |
| P2 route | `hylr_route.py` | RPT* ordering of candidates on a shared coarse cost grid; anchor viewpoints around uncovered carriers |
| P3 verify | `hylr_verify.py` | A "no" from a border-cut or tiny crop is re-viewed (recrop → look-up → approach → other side) |
| P3 rectify | `hylr_rectify.py` | Monitor / Rectify with episodic memory M_E (HIE-Plan rules); L3/L4 may call the LLM (≤ 2 per episode) |

Semantic score S = 0.6 · target T + 0.4 · room relevance R (no geometry inside S; G is fused at the decision).

---

## 4. Target confirmation and viewing

- `anchor.vlm_confirm: all` — every target needs a VLM yes; a VLM failure stays pending and is retried.
- `anchor.size_gate: found` — FOUND size check at confirmation (severe oversize skipped, mild → VLM).
- Subtypes of the target are not used as confusables (a side table is still a table).
- Same-group judge is stricter and checks the measured size.
- Camera pitch −30° → −20°; look-up frames (+10°) after a heading dwell for high targets
  (`task.objectnav.look_up`). The target is exempt from `perception.excluded_labels`.
- Mode L (LLM template) runs in the background: the episode starts on the fallback and swaps in the template.

---

## 5. GUI

- Red TASK FAIL banner (give-up, timeout, action budget, failed STOP).
- KEY log shows lifecycle anomalies and rectify actions (RECOV lines).
- Multi-episode sweep: protocol, perception frontend, focus confirmation.

---

## 6. Configuration

The shared `config/graphapi.yaml` keeps the cloud VLM defaults. Machine-specific settings (e.g. a local
Ollama VLM, disabled doorway/window VLM) go in `config/local.yaml` under `overrides`.

| Setting | Default |
|---|---|
| `task.objectnav.task_driven_3dsg.enabled` / `geometry` | `true` / `boxernet` |
| `task.objectnav.task_driven_3dsg.focus_confirmation` | `true` |
| `task.objectnav.observe_wait.enabled` | `true` |
| `task.objectnav.lifecycle.belief` / `s_score` | `bayes` / `decoupled` |
| `task.objectnav.anchor.vlm_confirm` / `size_gate` | `all` / `found` |
| `vlm.confirm.model` | `gpt-6.3-astra` |
| `habitat.camera_pitch_deg` | `-20.0` |

Example (official protocol, ours, 5 random episodes):

```bash
python3 -m tools.ovon.run_episodes run --episodes habitat/datasets/ovon/hm3d --splits val_unseen \
  --protocol ovon --frontend task --sample 5 --repeats 1
```

---

## 7. Dashboard: multi-episode evaluation

The start page of the dashboard runs the same `tools.ovon.run_episodes` sweep as the command line.

### 7.1 Run a sweep

1. Start the dashboard: `./graphapi dashboard --mode live`, open http://127.0.0.1:8082.
   After a code update, restart the dashboard; reloading the page is not enough.
2. In **Start a new run**: **task** = `ObjectNav`, **ObjectNav test** = `multi-episode script (OVON episodes)`.
   The scene and target boxes give way to the sweep options; the SR / SPL charts appear on the right.
3. Set the options:

   | Option | Meaning |
   |---|---|
   | scenes | N distinct random scenes, one same-floor episode each (1–50). With a benchmark: the first N episodes of the set |
   | rounds per episode | repeats of each episode (1–20) |
   | seed | same seed = same scenes and episodes; **new** draws one, **last** reuses the previous sweep's, empty = random. Locked with a benchmark |
   | memory snapshot / freeze | long-term memory snapshot; freeze = read only. Empty = the shared `/ws/anchor_cache`, which grows with every sweep |
   | evaluation | `OVON standard` (official) or `hybrid` (internal) |
   | perception frontend | `task` (task-driven OWLv2 + BoxerNet) · `boxer` · `vlm` (full VLM + VitSAM) |
   | observe wait | selectable with `vlm` only; the other frontends follow the config |
   | OVON episodes | absolute path of the hm3d episode directory on this machine |

4. **LAUNCH RUN**. Progress and per-episode scores appear under the button; **STOP SWEEP** stops the sweep and its
   current episode.
5. Output: `results/ovon/dash_<stamp>/` — `results.json`, `summary.txt`, `sweep.log`, `runs/`.

### 7.2 Compare with the baselines

The **compare with benchmark** list shows every directory `results/ovon-comparison/<NAME>/` that has a
`manifest.json`. A set has to be prepared and its baselines run from the command line first:

1. **Prepare the set** (fixes the episodes). Run it in a container if the host Python is older than 3.9:

   ```bash
   python3 -m tools.baselines.ovon_compare --directory results/ovon-comparison/<NAME> prepare \
     --split val_unseen --scenes <HM3D>/val <scene key>:<episode id> ...
   ```

   The scene key is the hash after the dash of the scene folder (`00815-h1zeeAwLh9Z` → `h1zeeAwLh9Z:4745`).
   A name holds one selection; use a new name for other episodes.
2. **Run the baselines**, one at a time, with no simulation running (one GPU). Add `--check` the first time:

   ```bash
   ./tools/baselines/run_ovon_dagrl.sh --directory results/ovon-comparison/<NAME>                    # DAgRL
   ./tools/baselines/run_ovon_dagrl.sh --directory results/ovon-comparison/<NAME> --object-detector  # DAgRL+OD
   python3 -m tools.baselines.run_ovon_vlfm --directory results/ovon-comparison/<NAME>              # VLFM
   ```

3. **Reload the page.** The list is read on every page load and shows
   `NAME (split, N episodes: <methods with results>)`; a set without results shows "no baseline results yet".
4. **evaluation** = `OVON standard` → tick **compare with benchmark** → pick the set. Before the launch the charts
   preview the baselines; during the sweep ours and the baselines are cumulative over the same episodes. The output
   adds `benchmark_report.md`.

### 7.3 Share results with collaborators

`results/` is never tracked. To let others see a set or a sweep in their dashboard after a pull, publish its light
files (JSON / markdown only, machine paths stripped) into the tracked `benchmarks/` directory and commit it:

```bash
python3 -m tools.ovon.publish set eight          # results/ovon-comparison/eight -> benchmarks/ovon-comparison/eight
python3 -m tools.ovon.publish run NAME           # results/ovon/NAME            -> benchmarks/ovon-runs/NAME
```

- Published sets appear in the **compare with benchmark** list as `NAME [shared]`; a local set with the same name
  takes precedence. Published set: `eight` (8 episodes, val_unseen) with DAgRL, VLFM and DAgRL+OD. Reports are
  left out unless `--reports` is given.
- The **show** select above the charts lists saved sweeps: `[shared]` ones from `benchmarks/ovon-runs` and local
  ones from `results/ovon`. A saved sweep is drawn with the baselines of its benchmark set, or of the smallest set
  whose episodes cover all its scored runs. Hovering shows each run's score, prior and wall-time phases.
- Episode replays need the run bundles (~120 MB each) and are not shared this way.

### 7.4 Notes

- One sweep at a time, and none while a single run is active. Do not run baselines during a sweep: before each
  episode the runner waits up to 180 s for the GPU, then marks the episode "not started".
- The `task` and `boxer` frontends need `models/boxer/ckpts` (`tools/download_boxer_checkpoints.sh`) and a sim image
  built after `git submodule update --init third_party/boxer` (`./graphapi setup sim --rebuild`).
- A benchmark sweep runs every episode of the set; the same-floor filter is not applied. Prepare sets from
  same-floor episodes, or cross-floor ones will count as failures.
- `hybrid` cannot be compared with the baselines; report OVON numbers.
- For comparable sweeps use a named memory snapshot (and freeze); the shared memory changes between sweeps.
- The settings groups below the sweep box apply to single runs only.
