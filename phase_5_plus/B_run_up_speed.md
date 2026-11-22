# Segment B: run-up speed and flat-route regression

**Status:** done for now (22 November). Winner B0 s42/250; the speed arms are blocked by a low-command stall (section 8), fix next session.

## 1. Goal

After segment A the robot approaches every obstacle at about 0.5 m/s, the bottom of the evaluation command range. A jump over a 20 cm hurdle or a 40 cm gap needs momentum.

Measured before any training (`logs/terrain_validation/speedcheck_cmd*`, flat course, constant command, 20 episodes):
- the best policy runs 1.03 m/s at a 1.0 command and 1.25 m/s at 1.5, with flat success 1.00 at both;
- it under-tracks only low commands (0.56 m/s at 0.65);
- speed alone costs hurdle L6 success (0.90 → 0.60 at 1.0 m/s, through riser hits).

So the gait can go faster. The policy must learn to use speed at obstacles, and the plan's frequency and stride actions (§19 Phase-5.5) are not needed yet.

## 2. Code (commit `6b25acf`)

| flag | effect |
|---|---|
| `--level_cmd TOP` | obstacle episodes: command range rises with level, `[lo + f(TOP − hi)/2, hi + f(TOP − hi)]` with f = level/9; 0.5–0.8 at L0 → 0.85–1.5 at L9 for TOP = 1.5 |
| `--sprint FRAC TOP` | a fraction FRAC of flat episodes draw commands from [0.8, TOP]; they report a tracking ratio mean(min(v, cmd)/cmd) |
| `--speed_gate START STEP RATIO N` | a runner-side cap on the extended commands, starting at START m/s and raised by STEP each time the last N sprint episodes track at least RATIO. Logged (`speed_cap`, `sprint_track_ratio`), and saved for `--resume` |
| `--posture_residual_scope obstacle` | the posture residual penalty no longer applies in flat episodes, so flat episodes may use the residual freely for speed |

- Implementation: `env._set_episode_command_range()` (per episode), `runner._update_speed_gate()`. The cap reaches the workers through `set_runtime(speed_cap=...)`.
- Evaluators ignore all four by default and score every policy at 0.5–0.8 m/s. `eval_terrain.py --level_cmd` scores obstacles with the checkpoint's level-tied commands (label suffix `+lvlcmd`).
- Old checkpoints replay bit-identically (80 reference episodes). Tests: `test_speed_commands.py`.

## 3. Training

Warm start from the segment-A winner with `--privileged_critic`, 800 updates, 256 environments / 24 workers, seeds 42 and 43:

| arm | flags |
|---|---|
| B0 control | none (the segment-A setup continued for another 800 updates) |
| B1 speed | `--level_cmd 1.5 --sprint 0.2 1.5 --speed_gate 1.0 0.1 0.85 100` |
| B2 speed, free residual | B1 + `--posture_residual_scope obstacle` |

(results below)

## 4. Problem 1: the speed gate never opened

**Symptom.** In B1 and B2 (seed 42) `speed_cap` stayed at 1.0 for all 800 updates. `sprint_track_ratio` stayed at 0.56–0.60, far below the 0.85 threshold. So the extended commands never exceeded 1.0 m/s, and the arms trained a much smaller speed range than intended.

**Diagnosis** (`phase_5_plus/scripts/diag_sprint.py`; constant 1.0 m/s command, flat, 8 episodes per condition; the ratio is the gate's, mean of min(v, cmd)/cmd):

| policy | condition | whole episode | first 1 s | near a goal | rest |
|---|---|---|---|---|---|
| A winner | straight course, mean action | 0.83 | 0.52 | 0.85 | 0.90 |
| A winner | straight course, sampled action | 0.62 | 0.42 | 0.56 | 0.68 |
| A winner | random routes, mean action | 0.74 | 0.44 | 0.79 | 0.81 |
| A winner | random routes, sampled action (= the gate) | 0.58 | 0.41 | 0.52 | 0.64 |
| B1 s42/799 | straight course, mean action | 0.75 | 0.47 | 0.75 | 0.80 |
| B1 s42/799 | random routes, sampled action | 0.60 | 0.38 | 0.58 | 0.64 |

The last A-winner row reproduces the training log. Three effects push the measured ratio down, none of them about the robot's speed limit:
1. **Exploration noise (about −0.2).** The gate measured the training rollouts, where actions are sampled with σ ≈ 0.5.
2. **Acceleration from standstill (about −0.07).** Every episode starts standing, and the first second averages about 0.45.
3. **Curved routes (about −0.05 to −0.09).** Only the velocity along the direction to the active goal counts.

Even a perfect deterministic tracker scores about 0.85–0.90 on a straight course. In noisy rollouts on curved routes, about 0.6 is the ceiling. **The absolute 0.85 threshold was unreachable by construction.**

A side effect: B1 s42/799 is slower on flat ground than its parent (0.75 against 0.83 deterministic, straight course), because its sprint episodes never asked for more than 1.0 m/s.

**Fix** (commit `87ac057`, `--speed_gate_relative`; old behaviour unchanged without the flag):
- only **steady-state steps** count: after the first second, and more than 0.6 m from the active goal;
- the gate compares the sprint ratio with the same ratio of **ordinary flat episodes from the same rollouts** (`ref_track_ratio`, logged). Both share the noise and the route shapes, so those effects cancel;
- it opens when sprint / reference ≥ RATIO (0.9 in B3), i.e. "fast commands are tracked about as well as normal ones".

Tests: `test_speed_commands.TestRelativeGate` (relative rule, steady-state window, reference-episode flags).

**Higher top speed.** With a working gate there is no reason to stop at 1.5 m/s. B3 allows up to 2.0 m/s (`--level_cmd 2.0 --sprint 0.2 2.0`), and the gate decides how far the robot actually gets.

Note: the gait generator's stride stops growing at 1.25 m/s (`stride_scale = clip(cmd/0.5, 0.6, 2.5)`), and its step frequency grows with the command up to 4.5 Hz. Above about 1.25 m/s the extra speed must come from the step frequency and the policy's residual. If the gate stalls there, the stride cap is the first thing to raise (plan Phase-5.5).

**Changed run plan.** The remaining queued runs (B1 and B2 on seed 43, with the old gate) were cancelled after B0 s43, and replaced by:

| arm | flags |
|---|---|
| B3 speed to 2.0, fixed gate | `--level_cmd 2.0 --sprint 0.2 2.0 --speed_gate 1.0 0.1 0.9 100 --speed_gate_relative` (seeds 42, 43) |

Before B3 started, the E–G code and the gate fix were merged into the main branch. The merged code replayed the segment-A confirmation episodes exactly (`phase_5_plus/scripts/replay_check.py`).

## 5. Problem 2: the relative gate opened on a decaying reference

**Symptom** (B3 s42 `training_log.csv`). The cap rose 1.0 → 1.1 → 1.2 → 1.3 → 1.4 (updates 176, 317, 475, 640), with printed relative ratios of 1.19–1.52. But the absolute values show the cause:

| update | cap | sprint ratio | reference ratio | nav success (training) |
|---|---|---|---|---|
| 80 | 1.0 | 0.77 | 0.69 | 0.75 |
| 240 | 1.1 | 0.82 | 0.69 | 0.53 |
| 400 | 1.2 | 0.76 | 0.56 | 0.41 |
| 560 | 1.3 | 0.67 | 0.47 | 0.43 |
| 746 | 1.4 | 0.67 | 0.45 | 0.38 |

Sprint tracking stayed around 0.67–0.82, while ordinary-episode tracking fell from 0.69 to 0.45. The ratio rose because its denominator fell. The cap was opening because the policy got worse at ordinary speeds, which is the opposite of what the gate should measure.

**Fix** (commit `615f118`): the reference is frozen at the mean of the run's first N ordinary flat episodes, measured on the warm-start policy. It is saved in checkpoints and restored on `--resume`. Test: `TestRelativeGate.test_reference_frozen`, where a decaying reference cannot open the gate.

**Open question for the evaluation:** is the decline in ordinary tracking a real flat-ground regression (slower at 0.5–0.8 m/s), or only in the noisy training rollouts? The flat route suite and the deterministic speed check of the B3 checkpoints will answer it (section 6).

## 6. Results of B0–B3

**Selection** (seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell). Mean obstacle success over each run's checkpoints after update 0, scored at the standard 0.5–0.8 m/s (`logs/terrain_validation/B_select`) and, for the speed arms, at their own level-tied commands (`B_select_lvlcmd`):

| run | 0.5–0.8 m/s: obstacle / L6–9 | level-tied: obstacle / L6–9 | speed cap reached |
|---|---|---|---|
| B0 control s42 | 0.486 / 0.452 | – | – |
| B0 control s43 | 0.454 / 0.446 | – | – |
| B1 speed s42 | 0.399 / 0.344 | 0.485 / 0.426 | 1.0 (broken gate) |
| B2 speed + free residual s42 | 0.400 / 0.347 | 0.499 / 0.474 | 1.0 (broken gate) |
| B3 speed to 2.0 s42 | 0.397 / 0.323 | 0.513 / 0.478 | 1.4 |
| B3 speed to 2.0 s43 | 0.436 / 0.422 | **0.544 / 0.502** | 1.4 |

Update 0 of every run is the segment-A winner. It scored 0.528–0.544 across runs, which gives the noise level of a single selection checkpoint (about ±0.03).

**Confirmation** (seeds 40000+, levels 0–9, 40 episodes per cell, plus the flat route suite; `B_confirm`, `B_confirm_lvlcmd`, `logs/waypoint_v2_validation/B_flat_check`):

| policy | flat | hurdle | step | gap | obstacle | L6–9 | route | v_app H6 |
|---|---|---|---|---|---|---|---|---|
| A winner (s42/400) | 1.00 | 0.72 | 0.78 | 0.23 | 0.575 | 0.58 | 0.98 | 0.53 |
| B0 s42/250 | 1.00 | 0.73 | 0.78 | 0.28 | 0.596 | 0.53 | 1.00 | 0.60 |
| B3 s43/200 | 0.90 | 0.59 | 0.75 | 0.23 | 0.525 | 0.49 | 0.93 | 0.56 |
| B3 s43/700 | 0.55 | 0.36 | 0.44 | 0.10 | 0.300 | 0.33 | 0.55 | 0.41 |
| B3 s43/750 | 0.55 | 0.37 | 0.43 | 0.12 | 0.306 | 0.32 | 0.58 | 0.41 |
| B3 s42/600 | 0.42 | 0.38 | 0.35 | 0.13 | 0.285 | 0.30 | 0.48 | 0.47 |
| B3 s42/750 | 0.42 | 0.30 | 0.34 | 0.11 | 0.250 | 0.25 | 0.45 | 0.40 |

The same B3 checkpoints at their level-tied commands:

| policy | hurdle | step | gap | obstacle | L6–9 | v_app H6 |
|---|---|---|---|---|---|---|
| B3 s43/200 | 0.73 | 0.73 | 0.31 | 0.590 | 0.54 | 1.19 |
| B3 s43/700 | 0.72 | 0.77 | 0.26 | 0.583 | **0.78** | 0.87 |
| B3 s43/750 | 0.68 | 0.76 | 0.27 | 0.571 | 0.73 | 0.84 |
| B3 s42/600 | 0.66 | 0.70 | 0.22 | 0.527 | 0.71 | 0.82 |
| B3 s42/750 | 0.65 | 0.66 | 0.24 | 0.517 | 0.66 | 0.80 |

## 7. Problem 3: speed training made the policy stall at low commands

**Symptom.** At their own commands the late B3 checkpoints are the best obstacle policies so far (levels 6–9 up to 0.78 against 0.58, and approach speed at hurdle L6 0.8–0.9 m/s against 0.53). But at the evaluation specification of 0.5–0.8 m/s they fail:
- flat success 0.42–0.55;
- route suite 0.45–0.58.

Every failure is a **timeout**; there are no falls and no heading failures.

**Diagnosis** (`diag_sprint.py`, B3 s42/750, deterministic, seeds 40000+, 6 episodes):

| command | straight: speed, outcome | random routes: speed, outcome |
|---|---|---|
| 0.8 | 0.81 m/s, 6/6 | 0.79 m/s, 6/6 |
| 0.6 | 0.55 m/s, 6/6 | 0.51 m/s, 6/6 |
| 0.5 | **0.26 m/s, 3 timeouts** | **0.29 m/s, 3 timeouts** |

**Cause.** The level-tied range shifts *both* ends up with the level: L9 draws from 0.85–1.5 at TOP 1.5, and B3's TOP of 2.0 shifts it further. The B3 curriculum sat at levels 8–9 for most of the run, so commands near 0.5 m/s appeared only in level-0 obstacle episodes and in ordinary flat episodes (16 % of all episodes). The policy lost slow walking.

The training log showed this early: the reference tracking ratio of ordinary flat episodes fell from 0.69 to 0.45 (section 5). A first spot check at 0.65 m/s missed it, because only commands near 0.5 m/s fail.

**Fix** (commit `3644a81`, `--level_cmd_widen`): the level-tied range keeps its lower end, [lo, hi + f(TOP − hi)]. Slow commands then stay in every obstacle episode at every level. Test: `TestWidenedLevelCommands`.

**B4** (two seeds, 800 updates):
- warm start from B3 s43/700, to keep its speed skill and relearn slow walking;
- `--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.4 0.1 0.9 100 --speed_gate_relative`, where the gate starts at the 1.4 m/s that B3 reached, with the frozen reference (section 5).

## 8. B4 result and problem 4: the stall is caused by training, not by the command range

**B4 training.**
- The gate rose from 1.4 to 1.8 m/s (seed 42) and to 1.6 m/s by update 351 (seed 43).
- The frozen reference was 0.569 and 0.612. It was measured on the warm-start policy (B3 s43/700), whose slow tracking had already degraded, so the gate was lenient again. At a 1.5 m/s command the final seed-42 policy actually runs about 0.89 m/s.
- The reference tracking of ordinary flat episodes kept falling (seed 42: 0.59 → 0.39), although slow commands were now part of every obstacle episode.

**Targeted check** (seeds 40000+; route suite at 0.5–0.8 m/s, `logs/waypoint_v2_validation/B4_flat_check`; obstacles at level-tied commands, `logs/terrain_validation/B4_confirm_lvlcmd`):

| policy | hurdle | step | gap | obstacle | L6–9 | route | v_app H6 |
|---|---|---|---|---|---|---|---|
| B4 s42/400 | 0.74 | 0.83 | 0.30 | **0.625** | 0.64 | 0.84 | 0.84 |
| B4 s42/799 | 0.53 | 0.63 | 0.01 | 0.390 | 0.59 | 0.17 | 0.57 |
| B4 s43/400 | 0.77 | 0.81 | 0.20 | 0.594 | 0.79 | 0.61 | 0.64 |
| B4 s43/799 | 0.69 | 0.70 | 0.23 | 0.540 | 0.74 | 0.61 | 0.72 |

All route-suite failures are timeouts. A deterministic check of s42/799 gives 0.27 m/s at a 0.5 m/s command (3 of 6 episodes time out) and 0.89 m/s at 1.5.

**Conclusion.** Widening the command range did not stop the decline. The longer the speed training runs, the worse slow walking gets. So the command distribution is not the main cause.

**Leading hypothesis (to verify next):** the reward makes finishing a course unattractive at slow commands.
- `alive` pays 3.0 per second. The speed reward pays at most 1.5 × min(v, cmd), i.e. 0.75 per second at a 0.5 m/s command. The alive term dominates 4:1.
- Reaching the final goal ends the episode as a terminal state (`course_bonus` = 0), which ends the alive stream.
- A timeout is bootstrapped with the critic's value, as if the episode continued.
- So the return is higher for walking slowly than for finishing, most of all at low commands. More training, and a better critic (the privileged critic), exploit this further.
- This matches the long-standing note that the remaining failures are timeouts at low commands (`documentation/waypoint_iter2.md` §5.1).

**Candidate fixes for the next session** (one flag each, tested on the A winner first):
1. bootstrap the value at success, like a timeout, so finishing costs nothing;
2. a course bonus equal to the discounted value of the alive stream;
3. scale `alive` down in proportion to the command.

The B5 run then repeats B4 with the fix, warm-started from the A winner.

## 9. Decision for segment B (22 November)

| role | checkpoint | why |
|---|---|---|
| **B winner** (meets the 0.5–0.8 m/s specification) | `logs/a1_B0_ctrl_s42/20261121_231249/ckpt_000250.pt` | confirmation: obstacle 0.596 (A winner 0.575), route 1.00, flat 1.00; no speed flags |
| best speed policy so far | `logs/a1_B4_widen_s42/20261122_013901/ckpt_000400.pt` | level-tied: obstacle 0.625, L6–9 0.64, approach 0.84 m/s; route 0.84, so it does not meet the specification |

Segment B did **not** reach its goal of faster approaches with an intact route suite. It found and fixed two measurement bugs in the speed gate, and identified the reward incentive that stops speed and slow-command following from coexisting. Segment C training was not started (prepared in `C_edge_zone.md`). The next session starts with the low-command fix (B5).

## 10. B5: value bootstrap at success (22 November)

**Fix** (commit `4913c66`, `--success_bootstrap`): a successful course end is treated like a timeout for the value target. The critic's value of the final state is added instead of ending the return, so finishing no longer cuts off the per-step reward. Falls stay terminal. Implementation: `OnPolicyRunner.bootstrap_mask`. Tests: `TestSuccessBootstrap`. With the flag off, old results replay exactly (60 episodes).

**Run.** Two seeds, warm start from the segment-A winner (it still walks slowly):
- `--level_cmd 2.0 --level_cmd_widen --sprint 0.2 2.0 --speed_gate 1.0 0.1 0.9 100 --speed_gate_relative --success_bootstrap`;
- the speed cap reached 1.4 (seed 42) and 1.5 m/s (seed 43);
- the reference tracking of ordinary flat episodes held at 0.74–0.88 (B3: it fell to 0.45).

**Go/no-go check after seed 42** (`scripts/slow_check.py`, seeds 30000+): route completion 1.000, speed cap 1.4, hurdle and step L6 at level-tied commands 0.95 → PASS. The queue then continued with seed 43 and segment C.

**Confirmation** (seeds 40000+, levels 0/3/6/9, 40 episodes per cell; route suite 16 courses × 40). Results are in `logs/terrain_validation/B5C_confirm*` and `logs/waypoint_v2_validation/B5C_flat_check`. In this and the following tables, L6–9 is the mean of levels 6 and 9.

| policy | flat | hurdle | step | gap | obstacle (0.5–0.8) | L6–9 | obstacle (level-tied) | route | timeouts |
|---|---|---|---|---|---|---|---|---|---|
| A winner | 1.00 | 0.72 | 0.78 | 0.23 | 0.575 | 0.58 | – | 0.98 | 0.02 |
| B0 s42/250 | 1.00 | 0.73 | 0.78 | 0.28 | 0.596 | 0.53 | – | **1.00** | 0.00 |
| B5 s42/550 | 0.88 | 0.69 | 0.77 | 0.20 | 0.552 | 0.64 | 0.625 | 0.88 | 0.12 |
| **B5 s42/750** | 0.88 | 0.78 | 0.89 | 0.22 | 0.629 | 0.74 | **0.710** | **0.91** | 0.09 |
| B5 s43/350 | 0.88 | 0.76 | 0.78 | 0.31 | 0.617 | 0.69 | 0.648 | 0.85 | 0.15 |
| B5 s43/550 | 0.80 | 0.69 | 0.72 | 0.23 | 0.546 | 0.64 | 0.654 | 0.72 | 0.28 |

**Result.** The fix removes most of the stall: route suite 0.72–0.91, against 0.17–0.61 for B3/B4. It gives the best obstacle policies so far: B5 s42/750 reaches 0.710 at level-tied commands and 0.629 at the standard commands, with levels 6–9 at 0.74.

**Problem 5 (open): residual timeouts at slow commands.** Every route-suite failure is still a timeout (9–28 %), so B5 does not yet meet the ≥ 0.95 requirement. The quick check on seeds 30000+ (160 episodes) gave 1.00 for s42/799. The 40000+ seeds, with more weak-motor robots, expose what is left.

Next candidates, one flag each:
1. scale `alive` with the command;
2. a short fine-tune with extra weight on 0.5–0.6 m/s commands;
3. checkpoint selection that includes the route suite.

## 11. Problem 5 resolved: the bottom of the command range (22 November)

**Diagnosis** (`diag_sprint.py --per_episode`, B5 s42/750, deterministic, straight course, seeds 40000+, 20 robots):

| robots | 0.5 m/s command | 0.6 m/s command |
|---|---|---|
| weak motors (strength 0.81–0.84), 6 robots | **all 6 time out** at 0.18–0.27 m/s | all succeed at 0.39–0.54 m/s |
| the other 14 | 9 succeed | 12 succeed |

The same robots walk 0.4–0.5 m/s at a 0.6 command but only about 0.2 m/s at 0.5. That is not a physical limit: the policy chooses to dawdle at the bottom edge of its training range (0.5–0.8 m/s). Two causes:
1. **The range edge:** 0.5 m/s is the boundary of the training distribution, with the least data.
2. **The reward balance:** at 0.5 m/s the alive term (3.0/s) is four times the largest speed reward (0.75/s).

**Fixes** (both opt-in; commit `4154269`):
- **F1:** `--cmd_range 0.4 0.8` in training only, so 0.5 lies inside the range. Evaluation stays at 0.5–0.8.
- **F2:** `--alive_cmd_ref 0.8`, which scales the alive reward by min(1, cmd/0.8).
- **F3:** both.

300-update fine-tunes from B5 s42/750, seeds 42 and 43.

**Results.**

At a 0.5 m/s command, seed 42, the same 20 robots:

| arm | success | weak-motor robots |
|---|---|---|
| B5 s42/750 | 9/20 | 0/6 |
| F1 | 18/20 | 6/6 |
| F2 | 16/20 | 4/6 |
| F3 | 18/20 | 6/6 |

The range edge was the main cause; the alive balance is a smaller second effect.

**Base pick** for segments D/E (`scripts/pick_base.py`, seeds 30000+): route suite 320 episodes, plus hurdle and step L6 at level-tied commands. Every F checkpoint completed 0.99–1.00 of the route suite, so the pick was decided on obstacles: **F3 s43/299** (`logs/a1_F3_both_s43/20261122_142535/ckpt_000299.pt`; 0.90 on hurdle and step L6). On these seeds B5 also scored 1.00, so this route check does not separate the policies well. The base's route suite on the harder 40000+ seeds is in the D/E confirmation (`D_takeoff_prior.md`).
