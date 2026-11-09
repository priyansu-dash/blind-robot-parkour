# Waypoint iteration 2: route curriculum and reward pilots

**Date:** 7 November 2026. **Branch:** `phase3-waypoint-iter2`, not committed. **Plan source:** [waypoint_iter1.md](waypoint_iter1.md) §9 B–C.

**Status: the navigation gate passed on 9 November under a reduced speed specification of 0.5–0.8 m/s (§5.2).** The passing policy is the §4 candidate `ws_random_rv1 @1400`, which was trained on 0.4–0.8 m/s and not retrained. The original 0.4–0.8 m/s task is not solved: the same policy scores 0.88 there on development seeds, and the remaining failures are timeouts at low commands (§5.1), not steering errors.

## 0. Checkpoints and warm start

Round 1 (§2) ran before the iteration-1 weights were available, so it uses **fresh initialization**. The iteration-1 weights were then placed in `a1_waypoint_v1/` at the project root, containing runs 20261025_210603, 20261025_212847 (with 3200) and 20261026_085423 (with 3800/6200/7999). It is now in `.gitignore`. The iteration-1 docs record no hashes, so these were recorded on arrival: `ckpt_003200.pt` sha256 `2ecdd50fa8893792…`, `ckpt_003800.pt` sha256 `fac040712abd6285…`. Round 3 (§4) warm-starts from 3200 with `train.py --init_from`, which loads the actor-critic weights (including the learned log-std) with a fresh optimizer at iteration 0.

## 1. What was implemented

| Item (plan §9) | Implementation |
|---|---|
| 5. Training-only route sampling | `a1_parkour_mujoco/routes.py`, `RouteSamplingConfig` (`waypoint.route`). Three goals with forward advances U(1.5, 2.2) m. Odd-indexed (middle) goals get a lateral offset of either sign, with magnitude ≤ the curriculum bound. Other goals get ±0.2 m jitter. The whole course is rotated by U(±30°). Sampling rejects goal spacing < 1 m, any required turn > 75° (the heading termination is ~90°), and path length > 0.9 × 20 s × 0.4 m/s. |
| 5. Gradual offset increase | Success-gated curriculum level ∈ [0, 1]. The middle-offset bound is 0.5 m at level 0 and 1.4 m at level 1, deliberately above the 1.2 m validation course. The level steps +0.1 when ≥ 75% of the last ≥ 50 training episodes succeed (checked every 50 updates). It is saved in and restored from checkpoints. |
| 6. Frozen validation separate from training | `eval_waypoint_iter2.py`. Fixed courses: original, mirror, left30, right30, wide_left (+1.2 m), wide_right (−1.2 m). Ten random courses come from a separate generator (seed 777, bound 1.2 m). Validation seeds are 30000+. **Seeds 50000+ are reserved for the final gate test.** |
| 7. Logging | The CSV logs, per update: outcome rates, failures by active goal, mean cross-track error, mean goal-heading error, actuator saturation fraction, fraction of steps clipped by `only_positive_rewards`, every raw reward term, and route level. Checkpoints also store the NumPy and torch RNG states as plain types, so `torch.load(weights_only=True)` still works. |
| 9–10. Revised reward arm | `--reward_version v2`: alive 3.0 → 1.5, goal velocity 1.5 → 3.0, +2 per intermediate waypoint, +5 on course completion. The bonuses are event rewards added after the clip, like the failure penalty. Iteration 1's misalignment: finishing in 12 s ≈ 44 return vs. surviving 20 s ≈ 60. Under v2: ≈ 47 vs. ≈ 30. |
| Restore | `apply_config_dict` restores nested config snapshots. Evaluate, simulate and the audit all use it, and they force route sampling off. Iteration-1 snapshots restore unchanged. |

Defaults are unchanged. With route sampling off, reset draws no extra random numbers (tested), and the zero-residual CPG gives identical episodes on the old and new code. Tests: `test_routes.py` (14 new), with the existing waypoint, viewer and audit suites still passing.

## 2. Round 1: 2×2 pilot

Arms: {fixed course, random routes} × {v1, v2}. Seed 42, 16 envs, 4,000 updates each, fresh initialization. Every 200th checkpoint was validated: 10 episodes per fixed course and 2 per random course, i.e. 80 per checkpoint, deterministic actions, no noise or pushes.

| Arm | Best checkpoint | Completion | Min family | Original | Wide ±1.2 | Final weights (3999) |
|---|---|---:|---:|---:|---:|---:|
| fixed + v1 (iteration-1 control) | 3400 | 0.66 | 0.55 | 0.80 | 0.55 | 0.41 |
| random + v1 | 600 | 0.69 | 0.60 | 0.70 | 0.60 | 0.40 |
| fixed + v2 | 600 / 1000 | 0.81 | 0.60 / 0.65 | 0.80 / 0.70 | 0.60 / 0.65 | **0.00** |
| random + v2 | 1000 | 0.81 | 0.55 | 0.90 | 0.55 | **0.00** |
| zero-residual CPG | — | 0.00 | 0.00 | 0.00 | 0.00 | — |

Findings:

1. **v2 learns faster, then collapses.** Both v2 arms reach 0.81 by update ~1,000, then fall to 0 after ~1,800. Over the same span, the fraction of training steps whose raw reward is negative (and so clipped to 0) rises from ~0.6 to ~1.0. With alive at 1.5, ordinary penalties outweigh the survival floor. Clipping then erases the dense signal and leaves only the ±event terms. **The v2 coefficients are rejected as configured.** The early peak suggests the bonuses and the stronger velocity weight help.
2. **v1 is stable but noisy.** Completion swings by up to ±0.5 between consecutive checkpoints in both v1 arms. v1 failures are concentrated at the final goal and are mostly timeouts. That matches iteration 1's diagnosis that slow survival pays.
3. **Random routes show no clear gain yet.** The route curriculum never advanced, because training success with noise, pushes and domain randomization stayed below 0.75. Random-route arms therefore trained only at level 0 (offsets ≤ 0.5 m). The success threshold is miscalibrated relative to training-time conditions.
4. **Checkpoint selection matters more than training length.** As in iteration 1, the final weights are never the best ones.
5. With 80 episodes per checkpoint and selection by maximum over 20 checkpoints, these maxima are **optimistically biased**. They are screening numbers, not gate evidence.

Artifacts: `logs/a1_waypoint_v2_{fixed,random}_rv{1,2}/`, `logs/waypoint_v2_validation/pilot_seed42/` (`summary.json`, `episodes.csv`).

## 3. Round 2: targeted fixes for the v2 collapse

Two single-factor variants on random routes, seeds 42/43: v3 (v2 with alive 3.0) and v4 (v2 without the clip), plus seed-43 replicates of the random v1/v2 arms. **These were stopped part-way and never validated**, because the root-cause analysis below showed they still contained the calf-contact bug. Their partial logs remain in `logs/a1_waypoint_v2_random_rv{1,2,3,4}_s4*`.

### 3.1 Root cause 1: ordinary stance was penalized as a body collision

`_count_penalised_contacts` counts any contact on a geom whose name contains thigh/calf/trunk/base/hip. In `assets/a1/a1.xml` the calf capsule (r = 0.01) runs to the foot centre (foot sphere r = 0.022), so its end cap touches the ground with the foot.

| Measurement | Zero-residual CPG | Policy 3200 |
|---|---:|---:|
| Calf contacts per step | 0.43 | 0.76 |
| Calf contacts with force > 0.1 N | 96% | 95% |
| Median calf contact force | 10.6 N | 12.8 N |
| Maximum distance of calf contact from foot centre (3200) | — | 0.010 m |

Under the training reward, collision was the largest term in every arm: −0.07 to −0.10 per step with v1 and −0.25 with v2. Alive was +0.06 or +0.03, and goal velocity about +0.005. Raw step reward was therefore usually negative and was clipped to 0 by `only_positive_rewards`. The same code was used for iteration 1, whose reward diagnosis (iteration-1 §6) did not examine this term.

**Fix:** `RewardConfig.collision_foot_exclusion_radius`. A calf contact within that distance of the same leg's foot centre counts as foot contact. Knee and shin strikes higher up, thigh contacts and trunk contacts stay penalized. The config default is 0.0 (legacy), so iteration-1 replay is unchanged. `train.py` sets 0.03 m unless `--legacy_collision` is given. Under 3200 with training noise, this reduces the clipped-step fraction from 0.43 to 0.13 (v1) and from 0.55 to 0.38 (v2). The remaining ~0.13 penalized contacts per step are front thighs touching the trunk and knees touching the floor, which are real contacts.

### 3.2 Root cause 2: exploration noise never decreases

The learned `log_std` of 3200 is −0.05 to +0.36 (σ ≈ 0.95–1.43, against an initial 1.0). The residual is scaled by 0.25 rad, so each joint receives about ±0.25–0.36 rad of white noise at 50 Hz. Under training conditions (stochastic actions, observation noise, pushes, domain randomization), **3200 completes its own course in 2/40 episodes and falls in 23/40**. Deterministic evaluation gives 20/20. Consequences:

- Training-time success is not a usable curriculum signal. The success-gated route curriculum (threshold 0.75) could never fire, which explains why the level stayed at 0 in round 1. A linear ramp (`--route_schedule linear`) was added.
- PPO learns from mostly-failing rollouts. This plausibly explains the large swings in validation completion between consecutive checkpoints in every arm.
- The entropy bonus (0.01) together with the weak, clipped reward signal leaves nothing to shrink σ. Entropy *rose* in the collapsed v2 arms (19.4 → 24.5).

### 3.3 Root cause 3: v2 collapse

This follows from 3.1. With alive lowered to 1.5, clipping covered ~91–99% of steps. The policy then received almost no dense signal and drifted, and the rising entropy drove more contacts and more clipping.

## 4. Round 3: warm start from 3200, with the collision fix

Six arms, seed 42, 1,500 updates each, all initialized from 3200. Every arm except `legacy` uses the collision fix. Random-route arms use a linear ramp from level 0 to 1 over 1,000 updates.

Selection (seeds 30000+, 80 episodes per checkpoint, every 200 updates) produced several 80/80 scores, but maxima over many checkpoints are optimistic. Candidates were therefore **confirmed on fresh seeds 40000+** (40 per fixed course and 8 per random course, i.e. 320 episodes per checkpoint). Seeds 50000+ remain unused.

| Checkpoint | Overall | Min family | Original | Wide ±1.2 | Random | Falls | Heading | Timeouts | Successful run time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3200 (iteration 1) | 0.75 | 0.54 | 0.82 | 0.54 | 0.81 | 0.04 | 0.06 | 0.15 | 11.2 s |
| 3800 (iteration 1) | 0.76 | 0.68 | 0.78 | 0.68 | 0.82 | 0.00 | 0.01 | 0.23 | 15.5 s |
| ws fixed v1 legacy @600 | 0.87 | 0.79 | 0.80 | 0.79 | 0.91 | 0.00 | 0.04 | 0.08 | 11.8 s |
| ws fixed v1 @1000 | 0.84 | 0.79 | 0.80 | 0.79 | 0.89 | 0.00 | 0.01 | 0.15 | 11.9 s |
| **ws random v1 @1400** | **0.88** | **0.85** | **0.88** | **0.85** | 0.88 | **0.00** | **0.00** | 0.12 | **9.8 s** |
| ws random v1 @1499 (final weights) | 0.47 | 0.33 | 0.45 | 0.33 | 0.59 | 0.00 | 0.06 | 0.47 | 13.7 s |
| ws random v1, entropy 0.001 @1200 | 0.80 | 0.74 | 0.80 | 0.74 | 0.88 | 0.00 | 0.02 | 0.18 | 12.7 s |

Selection-stage notes (seeds 30000+):
- The v2 arms with the fix no longer collapse to exactly 0. They still degrade after ~400 updates (fixed: 0.84 → 0.24; random: peak 0.84 at 1000, then 0.09). **v2 remains unstable and is not recommended.**
- The legacy-collision continuation reached 0.95 at 600 and then fell to **0.00 at 1200 and 1400**, all timeouts. This is the same "keep training, get slower" pattern iteration 1 showed with 7999.
- Lowering entropy to 0.001 did not clearly help over 1,500 updates.

Artifacts: `logs/a1_waypoint_v2_ws_*`, `logs/waypoint_v2_validation/{iter1_baselines,warmstart_seed42,confirm_seed40000}`.

## 5. Where the remaining failures come from

On the confirmation seeds, the best candidate's 39 failures are 36 timeouts at the final goal, one heading failure and one fall. They come from **8 of 40 reset seeds**; seed 40007 alone fails on all 16 courses, as it does for every policy tested. The seed fixes the domain-randomization draw and the first command:

| Seed | Failures (of 16 courses) | Motor kp factor | Added mass | Friction | First command |
|---|---:|---:|---:|---:|---:|
| 40007 | 16 | 0.81 | +2.49 kg | 1.09 | 0.40 m/s |
| 40016 | 6 | 0.83 | +1.67 kg | 1.10 | 0.53 m/s |
| 40029 | 6 | 0.92 | +0.12 kg | 1.75 | 0.53 m/s |
| 40038 | 4 | 0.81 | +2.57 kg | 1.43 | 0.45 m/s |
| Passing seeds (mean) | 0 | 0.99 | +1.52 kg | 1.16 | 0.61 m/s |

Velocity reward is capped at the commanded speed (0.4–0.8 m/s, resampled every 6 s). A ~6.1 m course at 0.4 m/s already needs about 15 s of the 20 s horizon, so a weak, heavy robot that walks below its command times out. Cross-track error in these timeouts is small (0.13 m). **This is a task-specification conflict between speed tracking and reaching all goals within 20 s, not a steering failure.** It should be resolved deliberately, for example by raising the minimum command for navigation, giving goal-reaching priority over the speed cap, or redefining the horizon. It must not be hidden by changing the evaluation.

### 5.1 Correction (9 November): low commands are under-tracked on every robot

The table above suggests the timeouts belong to weak, heavy robots. Holding the command constant shows the cause is broader: **the policy walks well below low commands regardless of the domain-randomization draw**, and weak motors only make it worse. Commands of 0.6 m/s and above do not time out at all.

Goal-directed speed of `ws_random_rv1 @1400` at a fixed command (original and wide_left courses, seeds 40000+, 80 episodes per row):

| Command | All seeds: speed | All seeds: success | 6 weak-motor seeds: speed | 6 weak-motor seeds: success |
|---:|---:|---:|---:|---:|
| 0.4 m/s | 0.21 | 14/80 | 0.10 | 0/12 |
| 0.5 m/s | 0.41 | 57/80 | 0.25 | 1/12 |
| 0.6 m/s | 0.64 | 80/80 | 0.47 | 12/12 |
| 0.7 m/s | 0.84 | 80/80 | 0.65 | 12/12 |

Consequences on the full suite (seeds 40000+, 320 episodes each; **development evidence, not a gate result**):

| Condition | ws_random_rv1 @1400 | 3200 |
|---|---:|---:|
| Standard commands 0.4–0.8 | 0.88 | 0.75 |
| Standard, with observation noise and pushes (matched commands) | 0.89 | 0.76 |
| Fixed 0.4 | 0.25 | 0.16 |
| Fixed 0.5 | 0.76 | 0.66 |
| `--cmd_range 0.5 0.8`, no retraining | 0.99 (original 40/40, suite 278/280, 2 falls, 0 timeouts) | not run |
| `--cmd_range 0.6 0.8`, no retraining | 0.99 (original 40/40, suite 278/280) | not run |

Observation noise and pushes do not reduce completion. An early robustness run scored 1.00, but only because noise draws changed the later speed commands; `--noise_push` now replays the noise-free command sequence, and the figures above use it.

Artifacts: `logs/waypoint_v2_validation/{noise_push_seed40000,spec_cmd0.5_0.8_seed40000,spec_cmd0.6_0.8_seed40000}`.

### 5.2 Final fine-tune and final gate (9 November)

**Fine-tune.** Three seeds (42, 43, 44) were warm-started from `ws_random_rv1 @1400` for 800 updates each, with routes at full difficulty and commands of 0.5–0.8 m/s. Selection on seeds 30000+ (80 episodes per checkpoint) picked three checkpoints at 0.99. On confirmation seeds 40000+ (320 episodes each, 0.5–0.8 m/s) all three scored below the parent, so **the parent was frozen and the fine-tuned weights are not used**.

| Checkpoint | Overall | Original | Route suite | Min family | Heading failures | Timeouts | Falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Parent `ws_random_rv1 @1400`** | 0.99 | 40/40 | 278/280 | 0.97 | 0 | 0 | 2 |
| finetune s42 @300 | 0.97 | 40/40 | 270/280 | 0.89 | 10 | 0 | 0 |
| finetune s43 @700 | 0.93 | 36/40 | 261/280 | 0.86 | 15 | 4 | 0 |
| finetune s42 @400 | 0.85 | 35/40 | 238/280 | 0.79 | 7 | 35 | 0 |

Validation completion again swung widely between consecutive checkpoints during fine-tuning (for example, seed 42: 0.86, 0.17, 0.99 at updates 100, 200, 300).

**Final gate.** Run once, on the frozen parent (`ckpt_001400.pt`, sha256 `c31b5821580bbe3f…`), on reserved seeds 50000+ with `--cmd_range 0.5 0.8`: 100 episodes per fixed course and 10 per random course. `check_gate.py` reports **GATE PASS** on both runs.

| Criterion | Threshold | Deterministic (`final_gate`) | Noise and pushes (`final_gate_noise_push`) |
|---|---|---:|---:|
| Original course | ≥ 0.95 | 97/100 = 0.970, CI [0.915, 0.990] | 96/100 = 0.960, CI [0.902, 0.984] |
| Route suite | ≥ 0.90 | 582/600 = 0.970, CI [0.953, 0.981] | 583/600 = 0.972, CI [0.955, 0.982] |
| Family: gentle | ≥ 0.80 | 98/100 = 0.980 | 96/100 = 0.960 |
| Family: bearing | ≥ 0.80 | 196/200 = 0.980 | 197/200 = 0.985 |
| Family: wide | ≥ 0.80 | 188/200 = 0.940 | 190/200 = 0.950 |
| Family: random | ≥ 0.80 | 100/100 = 1.000 | 100/100 = 1.000 |
| Route-suite falls | ≤ 0.02 | 4/600 = 0.007, CI [0.003, 0.017] | 6/600 = 0.010, CI [0.005, 0.022] |
| Heading failures / timeouts (reported only) | — | 10/600, 4/600 | 6/600, 5/600 |

**Limits on this result:**

- It is a pass under a reduced specification. The 0.5–0.8 m/s range was adopted after failures at low commands were observed on development seeds. The policy was trained on 0.4–0.8 m/s and evaluated on the narrower range.
- The gate compares point estimates with thresholds. The original-course interval extends below 0.95 in both runs, and the falls interval extends above 0.02 in the noise-and-push run.
- Courses share reset seeds (100 distinct seeds across 600 route-suite episodes), so the intervals are optimistic.
- It validates one frozen checkpoint from one training seed, not a repeatable training recipe. The seed 43/44 replications remain unrun, and the same run's final weights score 0.47 under 0.4–0.8 m/s (§4).
- Two throwaway checkpoints touched seeds 50000+ before this run (§6.1). Those results were discarded.

Seeds 50000+ are now spent. Any later candidate needs a new reserved seed range.

Artifacts: `logs/a1_waypoint_finetune_cmd05_s{42,43,44}/`, `logs/waypoint_v2_validation/{finetune_select,finetune_confirm,final_gate,final_gate_noise_push}`.

### 5.3 Why the minimum command was raised to 0.5 m/s, and how to remove that restriction

**Summary.** At low speed commands the policy walks too slowly to finish the course inside the 20 s episode. Raising the minimum command from 0.4 to 0.5 m/s removes those timeouts without retraining. It changes the task rather than fixing the policy, so the original 0.4–0.8 m/s task is still open.

**Evidence** (`ws_random_rv1 @1400`, command held constant, original and wide_left courses, seeds 40000+, 80 episodes per row; §5.1):

| Command | Measured goal-directed speed | Time for the 6.1 m original course | Completion |
|---:|---:|---:|---:|
| 0.4 m/s | 0.21 m/s (0.10 on weak-motor seeds) | ≈ 29 s, beyond the 20 s limit | 14/80 |
| 0.5 m/s | 0.41 m/s | ≈ 15 s | 57/80 |
| 0.6 m/s | 0.64 m/s | ≈ 10 s | 80/80 |
| 0.7 m/s | 0.84 m/s | ≈ 7 s | 80/80 |

Even perfect tracking of 0.4 m/s needs about 15 of the 20 s for the original course, leaving little margin for turns and acceleration. Every timeout under 0.4–0.8 m/s came from the low commands. With the minimum at 0.5 m/s, completion rose from 0.88 to 0.99 on development seeds, the same as with a 0.6 m/s minimum, so 0.5 was chosen as the smallest restriction that works.

**Causes, in order of confidence:**

1. **The goal-velocity reward is capped at the commanded speed** (`env.py`, `r_tracking = min(v · goal_direction, cmd)`). Walking faster than the command earns nothing, so nothing pushes the policy to make up time at low commands.
2. **The alive reward pays the same every step, whether or not the robot makes progress.** Iteration 1 found that finishing in 12 s returned about 44 while surviving 20 s returned about 60 (§1). Slow walking that survives is not penalized.
3. **The reward never refers to the 20 s limit.** A timeout ends the episode without a penalty for running out of time, and there is no bonus for finishing (under v1).
4. **The built-in gait reference shrinks at low commands (not yet tested as a cause).** `stride_scale = clip(cmd / 0.5, 0.6, 2.5)` and the gait frequency grows with the command, so at 0.4 m/s the reference gait is shorter and slower than at 0.5. Measuring the zero-residual gait's speed at each command would show how much of the shortfall comes from the reference rather than the policy.
5. **Weak motors and extra mass make it worse.** Domain randomization down to a 0.81 motor-gain factor with +2.5 kg roughly halves the speed at 0.4 m/s (§5).

**What to change to restore the 0.4–0.8 m/s task** (each needs training; evaluate under the default range, without `--cmd_range`):

| Change | Where | Expected effect | Risk |
|---|---|---|---|
| Let goal progress be rewarded above the commanded speed, for example cap at `max(cmd, required speed)` where the required speed is the remaining path length over the remaining time | `env.py` goal-velocity term | Removes the incentive to dawdle when time is short | Weakens speed tracking; must be reported as a reward change |
| Add a completion bonus and per-waypoint bonuses while keeping alive at 3.0 (the untested `v3` arm) | `--reward_version v3` | Makes finishing worth more than surviving | `v2` collapsed because alive was lowered to 1.5; `v3` has not been run with the collision fix |
| Make alive reward depend on progress (pay it only while the robot moves toward the goal) | `env.py` reward | Removes the payoff for surviving slowly | Can destabilize early training; test with a warm start |
| Scale the episode limit to the course: `T = path_length / cmd_min + margin` | `episode_length_s` or a per-course limit | Makes every command feasible by construction | Changes the task definition; must be reported |
| Sample route length with the command, so low commands get shorter courses | `routes.py` feasibility check | Training courses stay feasible at low speed | Evaluation courses are fixed, so this helps only if the policy learns to track better |
| Weight training toward low commands (sample 0.4–0.5 m/s more often) | command sampling | More practice where the policy is weakest | Slower progress at higher speeds |
| Run the `--std_cap` σ ablation | `train.py --std_cap 0.8 0.4 1000` | Less exploration noise may improve speed tracking and reduce checkpoint swings | Untested |
| Measure the zero-residual gait's speed at 0.4 m/s and widen `stride_scale` if it falls short | `env.py` gait reference | Fixes the cause if the reference itself is too slow | Changes the gait for every policy |

**Before reporting any fix:** select on seeds 30000+, confirm on 40000+, and run a new final gate on a fresh reserved range (seeds 50000+ are spent; for example 60000+, after adding it to the evaluator's reserved-seed check).

## 6. Tools added 8 November (no training run)

No training was run for these tools. Everything below is implemented and unit-tested.

| Tool | Purpose |
|---|---|
| `train.py --std_cap START END ITERS` | Action-σ cap ablation (§3.2). After every update, and at warm start, `log_std` is clamped to log(cap); the cap moves linearly from START to END. The cap never raises σ. `action_std_mean` is now logged in the CSV. |
| `train.py --cmd_range LO HI` | Specification option for §5: the commanded speed range for training. It also sets the route feasibility speed to LO. |
| `eval_waypoint_iter2.py --cmd_range LO HI` | Evaluates under the same specification change. Labels get an `@cmdLO-HI` suffix and `summary.json` records the override, so these results are never mixed with default-spec results. |
| `train.py --save_interval N` | Denser checkpoints for selection (e.g. 100). |
| `check_gate.py <eval dir> [--label …]` | Applies the iteration-1 §9 D gate (original ≥ 95/100, route suite ≥ 90/100, every family ≥ 80%, falls ≤ 2%) with Wilson intervals. It reports INSUFFICIENT-N below 100 episodes and warns on non-final seeds. On the confirmation seeds, the best candidate fails original (35/40) and suite completion (0.879), and passes every family and falls. |
| Resume fix | Checkpoints now store `route_updates`. `--resume` previously restarted the linear route ramp and would have overridden the restored level. Older checkpoints fall back to `iteration + 1`. |
| `ActorCritic(**policy_config)` | Ignores training-only keys (the σ cap), so loaders keep working. |

Tests: `test_iter2_tools.py` (16 cases, including the corrections below).

### 6.1 Corrections and additions (9 November)

| Item | Problem | Now |
|---|---|---|
| Evaluation command range | `eval_waypoint_iter2.py` inherited the checkpoint's trained range, so a policy trained with `--cmd_range` was scored under that range with no spec-change label. | The range is always 0.4–0.8 unless `--cmd_range` is passed. Results for all existing checkpoints are unchanged (the §4 confirmation reproduces exactly). |
| Evaluation labels | Several runs under one experiment name shared labels such as `exp/ckpt_000200`, and their episodes were silently merged. | Clashing checkpoints are labelled by full path. |
| `--noise_push` (new) | The gate requires noise and push tests, and the suite could not run them. | Keeps training observation noise and pushes with deterministic actions and matched speed commands. Labels get `@noise_push`. |
| `check_gate.py` | A mistyped `--label` matched nothing and exited 0, and a run missing whole families could pass. | An unmatched label exits 2, and every family (gentle, bearing, wide, random) must be present. It also reports how many distinct reset seeds the suite used, because courses share seeds and the intervals are optimistic. |
| `train.py --resume` | With `--max_iter` at or below the saved iteration, it trained nothing and reported success. | Exits with an explanation. |
| `benchmark_iter17.py` | Crashed on any iteration-2 checkpoint (old nested-config restore). | Uses `apply_config_dict`. |
| Checkpoint source hashes | `routes.py` and `height_scan.py` were not recorded. | Recorded in new checkpoints. |

Reserved-seed note: while testing the commands on 9 November, two throwaway checkpoints (three updates past the candidate) ran one episode each on five courses at seed 50000. The results were discarded and informed no selection. No other use of seeds 50000+ has occurred.

## 7. Next steps, in order (commands in [run_guide.md](../run_guide.md) §3–4)

1. **Training-seed replication (plan step 12).** Seeds 43/44 of `ws_random_rv1` and `ws_fixed_rv1` were stopped part-way and never validated; their partial logs are in `logs/a1_waypoint_v2_ws_*_s4{3,4}`. Rerun them, then select on seeds 30000+ and confirm on 40000+.
2. **σ-cap ablation:** `ws_random_rv1` + `--std_cap 0.8 0.4 1000 --save_interval 100`, compared against step 1's seeds. The hypothesis is smaller checkpoint-to-checkpoint swings and better completion. If it helps, replicate it over three seeds.
3. **Speed specification (decided 9 November): commanded speed 0.5–0.8 m/s** for fine-tuning and for the final gate, using `--cmd_range 0.5 0.8`. This is a specification change from the original 0.4–0.8 m/s and must be reported as one. §5.1 and §5.3 record why: low commands are under-tracked, and the candidate scored 0.99 under this range on development seeds before any fine-tuning. §5.3 lists the changes needed to restore the 0.4–0.8 m/s task.
4. **Final gate: done on 9 November, passed under 0.5–0.8 m/s (§5.2).** Steps 1 and 2 were not run before it and remain open as follow-up experiments.
5. **Phase 4 → 5:** see [phase4_height_scan.md](phase4_height_scan.md) §5–6. Scan-enabled warm starts now work (`--height_scan --init_from <47-dim ckpt>`).

## 8. Reproduction

```bash
python -m unittest test_routes test_waypoints test_waypoint_viewer test_height_scan test_iter2_tools   # 60 tests
python test_audit_fixes.py
python eval_waypoint_iter2.py --checkpoints <ckpt.pt> --episodes 40 --seed_base 40000 --out logs/waypoint_v2_validation/<name>
python check_gate.py logs/waypoint_v2_validation/<name>
```
