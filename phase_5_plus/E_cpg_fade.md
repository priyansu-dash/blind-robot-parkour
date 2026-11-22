# Segment E: gait-generator fade near obstacles

**Status:** trained 22 November. A fade of 0.6 collapses (with or without the take-off prior); a mild fade of 0.3 (E2) trains and gives the best arm, by a small margin over the control.

## 1. Goal

The policy is a residual on top of a fixed trot generator (CPG, `env._compute_cpg_action`). Near an obstacle the generator keeps trotting at 3–4.5 Hz with knee-only swing. A jump needs all four legs to push together, then a flight phase. The residual has to cancel the trot pattern first, at a cost of large actions that the posture and action penalties charge.

Segment E scales the generator down in a window around the obstacle, so the network gets direct joint control for take-off and landing. On flat ground and away from obstacles nothing changes.

## 2. Code (commit `430c2c2`)

| flag | effect |
|---|---|
| `--cpg_fade F` | generator offsets × (1 − F·w·z(x)) in obstacle episodes |
| `--cpg_fade_sched START END` | schedule weight w: 0 until update START, linear to 1 at END (default: 1 from the start) |
| `--cpg_fade_window BEFORE AFTER RAMP` | z(x) = 1 for base x in [first edge − BEFORE, last edge + AFTER], with linear ramps of RAMP m on both sides (default 0.45 0.45 0.25) |
| `--cpg_fade_types ...` | obstacle types it acts on (default all three) |

Implementation:
- `env._cpg_fade_scale()` computes the factor once per policy step (`step()` stores it as `_cpg_scale`).
- `_compute_torques()` multiplies the generator action by it, so the target becomes `default + scale·cpg + residual`. With full fade and a zero residual, the target is the default standing pose (tested).
- The schedule weight `w` comes from the runner (`runtime_values` → `env.set_runtime(cpg_fade_w=...)`, `OnPolicyRunner.ramp_weight`). It is logged as `cpg_fade_w` and stored in every checkpoint. `eval_terrain.py` and `viz_height_scan.py` replay the stored weight.
- When no runner sets `w` (e.g. a fresh environment), it is 1. The schedule only exists to make the start of training gentle.
- The ramps keep the joint targets continuous as the base moves through the window.

Tests (`test_segments_efg.py`, `TestCpgFade`):
- fade on with weight 0 replays bit-identically to fade off;
- the scale profile (before, on the ramp, inside, after) and the weight scaling;
- flat episodes and excluded types are unaffected;
- full fade gives the default pose as the target;
- the schedule function.

## 2b. Open-loop probe before training (21 November)

`probe_overrides.py` applies the fade to the segment-A winner with no retraining (seeds 30000+, 10 episodes per cell, 0.5–0.8 m/s; `logs/terrain_validation/probe_E_open_loop`):

| fade | flat L0 | hurdle L3 | hurdle L6 | step L6 | gap L3 | peak | flight |
|---|---|---|---|---|---|---|---|
| 0 (as trained) | 1.00 | 0.90 | 0.80 | 0.40 | 0.40 | 0.230 | 0.58 |
| 0.3 | 1.00 | 0.90 | 0.60 | 0.70 | 0.00 | 0.229 | 0.44 |
| 0.6 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.136 | 0.08 |
| 1.0 | 1.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.099 | 0.00 |

The trained residual relies on the generator: removing 60 % or more of it makes every obstacle fail (flat episodes are untouched, as designed). So the fade cannot be switched on at full strength. The training runs use the schedule `--cpg_fade_sched`: the fade starts at 0 and grows slowly, so the policy can take over joint control step by step.

## 3. Training (22 November)

- Base: F3 s43/299; same queue and control as segment D (`D_takeoff_prior.md` §3).
- **E1:** `--cpg_fade 0.6 --cpg_fade_sched 0 400`.
- **D+E:** E1 plus the D1 prior.
- **E2:** `--cpg_fade 0.3 --cpg_fade_sched 0 600`, added after E1 collapsed. E1 s43 and D+E s43 were skipped as replicates of a known collapse (`scripts/skip_run.sh`).

## 4. Results

**E1 collapsed** (seed 42, training log):

| update | fade weight | hurdle cross | step cross | gap cross |
|---|---|---|---|---|
| 200 | 0.50 | 0.88 | 0.78 | 0.40 |
| 300 | 0.75 | 0.78 | 0.83 | 0.17 |
| 400 | 1.00 | 0.41 | 0.30 | 0.05 |
| 799 | 1.00 | 0.05 | 0.01 | 0.00 |

D+E (seed 42) followed the same path: hurdle 0.10 and step 0.03 at update 799. The prior did not carry the policy through the fade.

**E2 trains** (seed 42 at update 799: hurdle 0.78, step 0.85 against the control's 0.62 / 0.57). Selection (seeds 30000+), mean obstacle success per run:

| arm | 0.5–0.8 m/s: s42 / s43 (worse) | level-tied: s42 / s43 (worse) | L6–9, 0.5–0.8 m/s |
|---|---|---|---|
| control | 0.677 / 0.657 (0.657) | 0.685 / 0.671 (0.671) | 0.724 / 0.712 |
| **E2** | 0.673 / 0.679 (**0.673**) | 0.676 / 0.689 (**0.676**) | **0.771 / 0.751** |
| E1 | 0.260 (s42 only) | 0.287 | |
| D+E | 0.240 (s42 only) | 0.291 | |

Means over all checkpoints, 0.5–0.8 m/s: E2 hurdle 0.831, step 0.901, gap 0.296, peak over the obstacle at L6+ 0.218 m (control 0.207 m), longest flight 0.051 s (control 0.048 s).

## 5. Problems and fixes

1. **The fade has to stay mild within this budget.** At an effective fade above about 0.45 the residual policy cannot replace the trot near obstacles: the actions needed are large (0.25 rad per action unit), and 400 updates are too few to learn a new gait. Fix: E2 with a fade of 0.3, ramped in over 600 updates.
2. **No jump yet.** E2's extra joint freedom near obstacles gives slightly better hurdles and steps (levels 6–9 up by about 0.04–0.05) and a 1 cm higher peak. There is still no flight phase (about 0.05 s).
3. **Watcher bug while skipping runs.** The first skip watcher matched its own command line (and a shell) with a broad process search. No training run was affected. The final version anchors the search to the Python training binary.

Confirmation numbers: `D_takeoff_prior.md` §6.
