# Segment E: gait-generator fade near obstacles

**Status:** code written and tested (commit `430c2c2`, merged); training follows segment D.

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

## 3. Training

(filled in after the run)

## 4. Results

(filled in after the run)

## 5. Problems and fixes

(filled in after the run)
