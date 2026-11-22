# Phase 5 handoff (11 November 2026)

Read this first if you are picking up Phase 5. Background: [phase5_terrain.md](phase5_terrain.md) (§1–6 terrain port and baselines, §7 the terrain reward). Commands: [run_guide.md](../run_guide.md) §7.

## 0. Current state (13 November, read first)

**Next work: the jump plan, Phase-5.1 to Phase-5.10, is in §19; Phase-5.1 jump metrics are in §21 (commands: `run_guide.md` §8).** **Summary of all Phase 5 problems and fixes: [phase5_challenges.md](phase5_challenges.md).** Current best policy: `logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt` (§18), not yet confirmed on seeds 40000+. The numbered list below is the 12 November state.

1. **Simulator fix (§12).** Before 12 November, MuJoCo dropped contacts with raised steps and hurdles because its static bounding-volume tree went stale when the terrain boxes moved; feet sank into obstacles. `ObstacleTerrain` now disables the midphase. The 2 mm runway/landing seam at x = 2.5 m, where rear feet wedged, is also removed. **Every Phase 5 number from before this fix (§3–§11, Gate 4 included) was measured in the faulty simulation.** Gate 4 must be re-confirmed, and the baselines re-run, in the fixed simulation.
2. **Gait generator (§12).** `--swing_per_leg` gives each leg its own obstacle lift with a lift-then-reach swing. It raised ckpt_300's L3 crossing without retraining.
3. **First retrain in the fixed simulation (§13).** The run is `a1_terrain_fix_perleg_s42/s43`. The best checkpoints are early: **`logs/a1_terrain_fix_perleg_s42/20261112_183115/ckpt_000300.pt`** (0.44 mean obstacle crossing, upright posture) and s43/100. Late checkpoints degrade (lean, slow walking).
4. **Reward, observation and gait additions (§13–15).** `--posture_reward` and `--skill_obs` were trained (§15.1; best `a1_terrain_posture_s42/20261112_194726/ckpt_000400.pt`). `--posture_v2` and the hurdle-only `--front_brace` were added (§15.3). The next run is in `run_guide.md` §7.3.
5. **Open problems.** Gaps beyond level 2 (no jump behaviour); hind legs clipping the step riser at L3+; L6–L9 overall.

Sections §1–§11 are kept as the record of the earlier work.

## 1. Status in one paragraph (11 November, before the simulator fix)

The obstacle terrain (flat / hurdle / step / gap, levels 0–9), an opt-in terrain reward (`--terrain_reward`), and terrain-aware CPG swing height (`--swing_boost`) are implemented and tested. Initial 16-env training runs (§3–4, §8) degraded the parent policy because of high update noise (384 transitions/update) and selection bias (§9).

**Latest (22:45 — Gate 4 passed; 23:40 — Level 3+ physics & kinematics diagnosis):** Combining **64 parallel environments (`--num_envs 64`)** with **action-std capping (`--std_cap 1.0 0.5 1000`)**, `--swing_boost`, and `--terrain_reward --no_stall_terminate` (`a1_terrain_swing64_cap_s42`, §10) stabilizes training (reaching curriculum hurdle level 5.69, step 3.62, gap 2.39) and produces checkpoints that **beat both the Phase 4 parent and the untrained `parent_swing.pt` control on confirmation seeds `40000+`**. Best checkpoint: `logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt` — **0.483 pooled hurdle crossing** (`[0.396, 0.572]`) vs **0.308** for `parent_swing.pt` (`[0.233, 0.396]`), **0.100** for the Phase 4 parent (`[0.058, 0.167]`), and **0.042** for `zero_residual_cpg`, with **non-overlapping 95 % Wilson intervals per cell at Hurdle L0 (0.88 vs 0.28), L3 (0.28 vs 0.03), L6 (0.30 vs 0.00), and Step L0 (1.00 vs 0.75)**, while retaining **0.98** on the flat control course and **0.93** on the Phase 3 flat route suite. See §10 for full tables. However, crossing rates at Level 3+ remain low (`0.28–0.30` on Hurdle L3/L6, `0.10 / 0.00` on Step L3/L6, `0.10 / 0.00` on Gap L3/L6) and visual inspection shows the robot tripping on its hind legs or getting wedged at the obstacle face. §11 documents the four physics and kinematic root causes identified by frame-by-frame contact and MuJoCo broadphase diagnostics, along with the concrete 4-step fix plan.

## 2. What exists in the code

| Item | Where | Default |
|---|---|---|
| Terrain, level curriculum | `a1_parkour_mujoco/terrain.py`, `TerrainConfig` | `--terrain` |
| Terrain reward t1 (4 terms) | `env.py` (`_compute_reward`, `_foot_stumble`, `_check_termination`, `step`), `TerrainConfig.shaping` and the fields after it | off; `--terrain_reward` |
| Anti-stall termination | same; `--stall WINDOW_S MIN_PROGRESS_M`, `--no_stall_terminate` | 1.5 s / 0.15 m when on |
| Crossing bonus | `--cross_bonus` | 5.0 |
| Evaluation | `eval_terrain.py` (forces stall termination off, so all policies are scored alike) | seeds 30000+ |
| Tests | `test_terrain_reward.py` (8), and the earlier 78 tests plus `test_audit_fixes.py` | all pass |
| Contact fix (midphase off) and runway underlap | `terrain.py` (`ObstacleTerrain.__init__`, `apply`, `RUNWAY_UNDERLAP`) | always on (12 Nov) |
| Per-leg lift-then-reach swing | `env.py` (`_swing_lifts_per_leg`, `leg_targets` in `_compute_cpg_action`); `TerrainConfig.swing_per_leg`, `swing_leg_window`, `rear_thigh_shift` | off; `--swing_per_leg` (implies `--swing_boost`) |
| Calf hits in `feet_stumble` | `env.py` `_foot_stumble`; `TerrainConfig.stumble_calf` | off; `--stumble_calf` |
| Posture reward | `env.py` `_compute_reward` and `step`; `TerrainConfig.posture_*` | off; `--posture_reward` |
| Obstacle-skill input (5 dims, privileged) | `env.py` `_skill_vector`, `_compute_obs`, `observation_space_dim`; `TerrainConfig.skill_obs` | off; `--skill_obs` |
| Tests for the above | `test_terrain_contact.py` (9) | all pass |

The terrain reward is defined and justified in phase5_terrain.md §7. In short, the flat reward makes standing in front of an obstacle worth +7.0 (discounted), against −10 for a failed attempt. The four terms are anti-stall, the crossing bonus, relaxed posture in the obstacle zone and `feet_stumble`. With shaping off, every earlier run replays bit-identically (tested).

New training-log columns: `nav_stall_rate`, `rew_feet_stumble`, `rew_cross_bonus`, `rew_stall`.

## 3. Results (11 November)

All arms: 16 envs, `--cmd_range 0.5 0.8`, random routes at level 1.0, weights 0.25 per terrain type, 3000 updates, about 13 minutes per run with 4 runs in parallel.

### 3.1 Training behaviour

| Arm | Flags beyond §7.1 | Seeds | Outcome |
|---|---|---|---|
| `base` | none (the §7.1 recipe) | 42, 43 | Stable. Training hurdle level 2.7 (s42) and 1.3 (s43) at 3000. 0 % stalls (no rule). |
| `t1` | `--terrain_reward` | 42, 43 | **Collapsed** by about update 1500 (0 % crossing, 2 s episodes, flat fails too). 34–51 % of episodes ended as stalls: the stochastic policy often moves under 0.15 m in 1.5 s, and the constant −10 broke the value function. Stopped at 2000. |
| `t1b` | `--terrain_reward --stall 3.0 0.10` | 42 | Same collapse, later (levels 0 by update 2000). |
| `t1c` | `--terrain_reward --no_stall_terminate` | 42 | Stable, the best training curves (hurdle 1.6–2.0, step 1.4). |
| `t1c_cap` | t1c + `--std_cap 1.0 0.5 1000` | 42 | Stable. Highest training levels of any arm (hurdle 2.1, step 2.45, gap 0.9; std 0.50 at the end). |

**Conclusion 1: the anti-stall termination is harmful in its current form, at both 1.5 s and 3 s.** Keep it off (`--no_stall_terminate`), or replace it with a non-terminating penalty (§5).

### 3.2 Deterministic evaluation (selection seeds 30000+, 10 episodes per cell, cross rate)

Score = mean crossing rate over hurdle, step and gap at levels 0, 3, 6. "flatS" = success on the flat control course. **Correction (§9):** `ckpt_000000` is saved *after* the first PPO update, so it is the parent plus one update, not the parent. Identical rows across arms with the same seed come from an identical first update.

| Policy | score | flatS | hurdle L0 / L3 / L6 | step L0 / L3 / L6 | gap L0 / L3 / L6 |
|---|---|---|---|---|---|
| parent + 1 update (`*/ckpt_000000`, seed 42) | 0.189 | 1.00 | 0.40 / 0.10 / 0.00 | 0.80 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 |
| t1b @1000 | 0.278 | 1.00 | 0.40 / 0.40 / 0.00 | 0.90 / 0.00 / 0.00 | 0.70 / 0.10 / 0.00 |
| t1 s42 @1000 | 0.233 | 0.90 | 0.70 / 0.10 / 0.00 | 1.00 / 0.00 / 0.00 | 0.30 / 0.00 / 0.00 |
| base s43 @2500 | 0.189 | 1.00 | 0.30 / 0.00 / 0.10 | 0.70 / 0.00 / 0.00 | 0.60 / 0.00 / 0.00 |
| base s42 @1500 | 0.178 | 0.90 | 0.40 / 0.00 / 0.20 | 0.60 / 0.10 / 0.00 | 0.30 / 0.00 / 0.00 |
| t1c @2500 | 0.100 | 0.60 | 0.00 / 0.00 / 0.00 | 0.50 / 0.00 / 0.00 | 0.30 / 0.10 / 0.00 |
| base s42 @2500 | 0.111 | 0.50 | 0.30 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 | 0.30 / 0.00 / 0.00 |

Full tables: `logs/terrain_validation/ab_select/` and `logs/terrain_validation/t1bc_select/` (`summary.json`, `episodes.csv`).

**Conclusion 2:** with 10 episodes per cell, a 95 % Wilson interval is about ±0.3, so none of the differences above are significant. The two highest scores come from early checkpoints of runs that later collapsed. In every arm, later checkpoints score *lower* than the parent, and flat-course success drops (to 0.5–0.7). **Terrain training as configured degrades the policy's mean action.** Not confirmed on seeds 40000+, because no candidate justified it.

**Conclusion 3:** training-time crossing rises while deterministic crossing does not. The likely mechanism is exploration noise. The learned std is about 1.0–1.4 in residual units (0.25–0.35 rad per joint), large enough that random kicks sometimes clear a hurdle, but PPO does not move the mean action toward that behaviour. This mirrors Phase 3, where training success was near 0 while deterministic success was near 1 (waypoint_iter2.md).

## 4. Std-cap arm

`t1c_cap_s42`: t1c with the action std capped from 1.0 down to 0.5 over 1000 updates. It tests Conclusion 3. Results: `logs/terrain_validation/t1c_cap_select/`.

| Policy | score | flatS | hurdle L0 / L3 / L6 | step L0 / L3 / L6 | gap L0 / L3 / L6 |
|---|---|---|---|---|---|
| @0 (parent, std capped to 1.0) | 0.200 | 1.00 | 0.40 / 0.00 / 0.00 | 0.90 / 0.00 / 0.00 | 0.50 / 0.00 / 0.00 |
| @2500 (best) | 0.189 | 0.70 | 0.50 / 0.10 / 0.10 | 0.70 / 0.00 / 0.00 | 0.30 / 0.00 / 0.00 |
| @1500 | 0.144 | 0.80 | 0.50 / 0.00 / 0.00 | 0.60 / 0.00 / 0.00 | 0.20 / 0.00 / 0.00 |
| @500 | 0.067 | 0.60 | 0.00 / 0.00 / 0.00 | 0.30 / 0.00 / 0.00 | 0.30 / 0.00 / 0.00 |

**Conclusion 4: lowering the std alone does not close the gap.** Training levels rose higher than in any other arm, yet deterministic crossing stayed at the parent's level and flat success fell. The noise explanation is therefore at most partial. The remaining suspects:

- **(a)** The trot prior cannot lift the feet: 1.4–3.3 cm at 0.5 m/s, see §5.
- **(b)** Terrain episodes push the shared network away from the flat behaviour. Flat success falls in every arm.
- **(c)** 3000 updates × 384 transitions is too little data for four terrain types at once.

## 5. What to do next (in order)

> **Superseded on 12 November.** Items 1–2 below were done (swing boost §8, `--no_stall_terminate` §10). The current list is §14.4.

1. **Terrain-aware swing height in the gait generator (highest priority).** Measured with the zero-residual gait: the trot lifts the feet only **3.3 cm (front) / 1.4 cm (rear) at 0.5 m/s** (16 / 10 cm at 0.8 m/s). At low commands the prior cannot clear even a level-0 hurdle, so the residual must supply all of the lift. Raise the swing amplitude in `_compute_cpg_action` (`env.py`) as a function of the scanned obstacle height ahead. Keep it behind a flag, with flat behaviour unchanged. This is the most direct fix for hurdle and step failures.
2. **Replace the stall termination with a non-terminating penalty.** For example, a per-second penalty while progress is below threshold before the landing point. Do not terminate.
3. **Train on one obstacle type first** (tests suspects b and c) (the plan's Phase 5 advice), e.g. `--terrain_weights 0.3 0.7 0 0` (flat + hurdle), then add steps. Gaps belong in Phase 6: they need a bound or leap that a trot prior resists.
4. Always evaluate deterministically with `eval_terrain.py`. **Do not judge from training-time levels or cross rates.**
5. Before submission: the cleanup listed in the project notes (remove tool traces, neutral wording).

## 6. Commands

Run from the project root with `conda activate drone_env`.

```bash
P=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt
COMMON="--waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
  --init_from $P --max_iter 3000 --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2"

# Best configuration so far (not yet better than the parent): terrain reward without the stall rule, std cap, 3 seeds (~15 min).
# Use it as the control arm when testing the swing-height change.
for s in 42 43 44; do
  python train.py $COMMON --terrain_reward --no_stall_terminate --std_cap 1.0 0.5 1000 \
      --seed $s --experiment a1_terrain_t1c_cap_s$s &
done; wait

# Selection (seeds 30000+), every 250th checkpoint
python eval_terrain.py --runs "logs/a1_terrain_t1c_cap_s*" --every 250 --levels 0 3 6 --episodes 20 \
    --workers 20 --cmd_range 0.5 0.8 --out logs/terrain_validation/t1c_cap_select

# Confirmation (seeds 40000+) against the parent and the zero-residual gait; replace <best...> with
# the highest-scoring checkpoints from the selection summary
python eval_terrain.py --seed_base 40000 --episodes 40 --levels 0 3 6 --workers 20 --cmd_range 0.5 0.8 \
    --checkpoints $P <best1.pt> <best2.pt> --cpg_reference $P --out logs/terrain_validation/t1c_cap_confirm

# Flat no-regression check (parent: 0.99)
python eval_waypoint_iter2.py --seed_base 40000 --episodes 40 --cmd_range 0.5 0.8 --workers 16 \
    --checkpoints $P <best1.pt> --out logs/waypoint_v2_validation/t1c_cap_flat_check

# Single-type curriculum (next step 4): flat + hurdle only
python train.py $COMMON --terrain_reward --no_stall_terminate --std_cap 1.0 0.5 1000 \
    --terrain_weights 0.3 0.7 0 0 --seed 42 --experiment a1_terrain_hurdle_only_s42

# Tests
python -m unittest test_routes test_waypoints test_waypoint_viewer test_height_scan test_iter2_tools test_terrain test_terrain_reward
python test_audit_fixes.py
```

`ttop` in run_guide §7.1 prints the best checkpoints from a `summary.json`.

## 7. Pitfalls

- Do not edit `a1_parkour_mujoco/*.py` while training runs: checkpoints hash those files.
- Console `.log` files written with `> file` are block-buffered and lag by minutes. Read `training_log.csv` for live progress.
- `pkill -f "<pattern>"` also matches the shell that runs it. Use `pkill -f "[t]rain.py ..."`.
- Checkpoints from the `t1`/`t1b` runs after about 1500 updates are collapsed. Do not use them.
- Terrain levels are not saved in checkpoints. `--resume` restarts at `--terrain_initial_level`.

## 8. Update (11 November, 20:10): terrain-aware swing height

Implemented (all off by default; 88 tests pass):
- `--swing_boost`: in obstacle episodes, from 0.7 m before the obstacle until the rear feet are past it, the gait generator's swing phase adds 0.25 + 0.6 × min(1, h / 0.2) rad of thigh and calf flexion. h is the hurdle or step height; gaps count as 0.1 m. Code: `_swing_lift` and `_compute_cpg_action` in `env.py`, and `TerrainConfig.swing_*`.
- `--stall_penalty X`: a non-terminating stall penalty of X per second (use with `--no_stall_terminate`).
- Hurdle-only training: `--terrain_weights 0.3 0.7 0 0`.

**Result:** the best policy is the **parent's weights with `--swing_boost`**. The table below was measured on `logs/a1_terrain_swing_s42/*/ckpt_000000.pt`, which is parent + 1 update (§9). Re-measured with the exact parent weights (`logs/a1_terrain_parent_swing/parent_swing.pt`, the parent checkpoint carrying the swing-boost env config), the result is the same or slightly better; see §9.3.

Confirmation on seeds 40000+ (40 episodes per cell, cross rate with Wilson 95 % intervals; `logs/terrain_validation/swing_confirm/`):

| | flat success | hurdle L0 / L3 / L6 | step L0 / L3 / L6 | gap L0 / L3 / L6 |
|---|---|---|---|---|
| parent | 0.95 | 0.28 / 0.03 / 0.00 | 0.75 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 |
| **parent + swing boost** | **1.00** | **0.57 / 0.12 / 0.15** | **0.95 / 0.17 / 0.00** | **0.47 / 0.10 / 0.00** |

- It is better in every cell, and pooled over hurdle levels it is clearly so: 34/120 = 0.28 [0.21, 0.37] vs 12/120 = 0.10 [0.06, 0.17], non-overlapping. Individual cells overlap slightly, so Gate 4 is **met on the pooled hurdle comparison and not yet per cell**.
- Training on top (1500 updates; arms `swing`, `swing_pen`, `swing_hurdle`, `logs/terrain_validation/swing_select/`) again **lowered** deterministic crossing and flat success (flat success 0.3–0.7), as in §3–4.
- Within the selection run, the `swing` and `swing_hurdle` checkpoints at update 0 hold the same weights but scored 0.378 and 0.322 (10 episodes per cell). Treat 10-episode differences below about 0.1 as noise, and check whether evaluation draws depend on config fields.

**Updated next steps:**
*Superseded by §9.4.*


## 9. Why terrain training makes the policy worse (diagnosis, 11 November, 20:30)

### 9.1 Hypotheses tested

| # | Hypothesis | Test | Result | Verdict |
|---|---|---|---|---|
| H1 | The critic is wrong at the start (trained on flat returns), so the first updates damage the gait | `base` checkpoints at 0–1000 (20 episodes per cell); critic warm-up: actor frozen for 200 updates (`train.py --freeze_actor`, verified bit-identical), then `--desired_kl 0.01` for 1000 updates (`a1_terrain_warm_stage{1,2}_s42`) | The early dip happens *with* the warm-up too (flat success 1.00 → 0.35 at update 200), and the value loss still reaches 10.1 | **Not the main cause** |
| H2 | Obstacle episodes overwrite flat walking (task interference) | Terrain on, flat episodes only, `--terrain_weights 1 0 0 0`, 2 seeds × 1000 updates (`a1_terrain_flatonly_s4{2,3}`) | It degrades without any obstacle: flat success 0.30 at update 200 (s43), 0.35 at 999 (s42); s43 recovers to 1.00 at 999 | **Ruled out** |
| H3 | Noisy updates plus selection bias (below) | Evaluation reproducibility, one-update effect | Evaluation is exactly reproducible (two repeats identical). One PPO update changes hurdle L0 crossing 0.45 → 0.25 | **Supported** |

Data: `logs/terrain_validation/base_early/`, `logs/terrain_validation/diag_tests/`.

`base` s42, deterministic, seeds 30000+, 20 episodes per cell:

| update | flat success | hurdle L0 | step L0 | value loss (training log) |
|---|---|---|---|---|
| parent + 1 | 1.00 | 0.45 | 0.80 | 0.009 |
| 100 | 0.75 | 0.15 | 0.60 | 0.02 (2.4 at update 50) |
| 200 | 0.40 | 0.00 | 0.00 | 5.8 |
| 300 | 0.50 | 0.00 | 0.35 | 0.01 |
| 500 | 0.75 | 0.15 | 0.65 | 0.16 |
| 1000 | 0.95 | 0.35 | 0.75 | 2.3 |

The flat-only runs swing the same way (0.30 → 1.00 between checkpoints of one run), so the swings are not caused by obstacles.

### 9.2 Explanation

1. **Update noise.** One update uses 16 envs × 24 steps = 384 transitions, split into 4 minibatches of 96. Extreme Parkour uses about 100,000 per update (4096 envs × 24). With this little data, each update moves the mean action in a largely random direction, and the deterministic policy is sensitive to small weight changes (one update: 0.45 → 0.25). Phase 3 saw the same thing ("completion swings widely between consecutive checkpoints", waypoint_iter2.md).
2. **Selection bias.** The parent was chosen as the best of many checkpoints. Any further training samples an ordinary checkpoint from a noisy sequence, which on average scores lower. So "training makes it worse" in every arm, whatever the reward. The checkpoints that recover (flat 1.00 at s43@999, 0.95 at base@1000) show that the run is not drifting steadily downhill. It fluctuates around a lower mean.
3. The value-loss spikes (up to 5.8–10) occur in every terrain run. They are a symptom of rare large returns (falls at −10, bonuses), not the root cause, since the warm-up does not remove them.

### 9.3 Swing boost on the exact parent (seeds 40000+, 40 episodes per cell)

| | flat | hurdle L0 / L3 / L6 | step L0 / L3 / L6 | gap L0 / L3 / L6 |
|---|---|---|---|---|
| parent | 0.95 | 0.28 / 0.03 / 0.00 | 0.75 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 |
| **parent + swing boost** | 0.95 | **0.65 / 0.15 / 0.12** | **0.95 / 0.15 / 0.00** | **0.57 / 0.15 / 0.03** |

Data: `logs/terrain_validation/parent_swing_confirm/`, `logs/terrain_validation/swing_confirm/`. The gain comes from the gait change alone, with no training. This is the current best Phase 5 policy. Pooled over hurdle levels: 0.31 vs 0.10.

### 9.4 Recommendations (in order, each with the data that supports it)

1. **Reduce update noise before any further reward work.** Run 64 envs (`--num_envs 64`) with 4 parallel runs on 28 cores, or 32 envs with longer rollouts. Learning-rate or KL changes alone are not enough: `--desired_kl 0.01` did not stop the dip (§9.1, H1). *Support:* one update moves crossing by 0.2; the flat-only swings show that the noise does not depend on the task.
2. **Select checkpoints by dense evaluation.** Save every 100 updates. Evaluate every checkpoint on seeds 30000+ (20 episodes per cell), then confirm the top 3 on seeds 40000+ (40 episodes). Report against the *exact* parent, not `ckpt_000000`. *Support:* neighbouring checkpoints differ by up to 0.7 in flat success (§9.1), so a fixed final checkpoint is a random draw.
3. **Use the parent + swing boost as the starting point and the control.** Any trained arm must beat 0.31 pooled hurdle crossing on seeds 40000+. *Support:* §9.3, the only intervention that beat the parent on confirmation.
4. **Keep `--terrain_reward --no_stall_terminate` and drop both stall variants.** *Support:* the stall termination collapsed 3 of 3 runs (§3.1). The stall penalty arm showed no gain over the swing-only arm (`swing_select`).
5. **Do not use critic warm-up by default.** *Support:* §9.1, H1.
6. After recommendation 1 stabilizes training: hurdle-only curriculum, then steps, then (Phase 6) gaps.

### 9.5 Commands for recommendations 1–2 (not yet run)

```bash
P=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt
for s in 42 43 44; do
  python train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
      --terrain_reward --no_stall_terminate --swing_boost --num_envs 64 \
      --init_from $P --max_iter 1500 --seed $s --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 \
      --experiment a1_terrain_swing64_s$s &
done; wait
python eval_terrain.py --runs "logs/a1_terrain_swing64_s*" --every 100 --levels 0 3 6 --episodes 20 \
    --workers 24 --cmd_range 0.5 0.8 --out logs/terrain_validation/swing64_select
python eval_terrain.py --seed_base 40000 --episodes 40 --levels 0 3 6 --workers 24 --cmd_range 0.5 0.8 \
    --checkpoints logs/a1_terrain_parent_swing/parent_swing.pt <top3 from select> \
    --out logs/terrain_validation/swing64_confirm
```

Expect about 4× longer per update with 64 envs. Check the timing of the first 20 updates before committing to 1500.

New `train.py` flags added for the diagnosis: `--freeze_actor` (critic warm-up) and `--desired_kl`.

## 10. 64-environment training results and Gate 4 confirmation (11 November, 22:45)

### 10.1 Training behaviour (64 envs, 1500 updates, ~1.4 s/update)

Six runs were executed in parallel (`logs/a1_terrain_swing64_*`):
- `a1_terrain_swing64_s{42,43,44}` (mixed terrain, uncapped std — exact §9.5 command)
- `a1_terrain_swing64_hurdle_s{42,43}` (`--terrain_weights 0.3 0.7 0 0`, uncapped std)
- `a1_terrain_swing64_cap_s42` (mixed terrain + `--std_cap 1.0 0.5 1000`)

| Arm | Action std (iter 0 → 500 → 1499) | Training levels @500 (H / S / G) | Training levels @1499 (H / S / G) | Outcome |
|---|---|---|---|---|
| `swing64_s{42,43,44}` (no std cap) | 1.13 → 1.37–1.46 → 2.89–3.41 | 1.5–2.1 / 1.4–2.0 / 0.8–1.0 | 0.0 / 0.0 / 0.0 | **Collapsed after update 500:** without `--std_cap`, PPO's entropy bonus pushes `action_std_mean` above 2.5, destroying rollouts (`ep_rew_mean = -9.9`). |
| `swing64_hurdle_s{42,43}` (no std cap) | 1.13 → 1.37–1.44 → 2.46–3.14 | 3.5–4.3 / — / — | 0.0 / — / — | Same std blow-up after update 500. |
| **`swing64_cap_s42`** (`--std_cap 1.0 0.5 1000`) | **0.96 → 0.75 → 0.50** | **3.04 / 2.66 / 1.60** | **5.47 / 3.59 / 2.31** (peak 5.69 / 3.62 / 2.39) | **Stable throughout.** Highest curriculum levels of any run; flat success stays 0.95–1.00 across nearly all checkpoints. |

**Conclusion 5:** Both ingredients are necessary together:
1. `--num_envs 64` (1,536 transitions/update vs 384) removes the update-to-update gradient noise that degraded flat walking in 16-env runs (§4, §8).
2. `--std_cap 1.0 0.5 1000` prevents the entropy bonus from inflating `log_std` past 1.5 and collapsing the policy after update 500.

### 10.2 Selection on seeds 30000+ (every 100 updates, 20 episodes per cell)

Full data: `logs/terrain_validation/swing64_cap_select/`, `logs/terrain_validation/swing64_hurdle_select/`.
Ten of the sixteen checkpoints in `a1_terrain_swing64_cap_s42` match or beat `parent_swing.pt` (`0.311`):

| Policy | Mean score | Pooled hurdle | Hurdle L0 / L3 / L6 | Step L0 / L3 / L6 | Gap L0 / L3 / L6 | Flat success |
|---|---|---|---|---|---|---|
| **`swing64_cap_s42 @300`** | **0.383** | **0.483** | **0.85 / 0.35 / 0.25** | **1.00 / 0.30 / 0.00** | 0.60 / 0.10 / 0.00 | 0.95 |
| **`swing64_cap_s42 @400`** | **0.383** | 0.433 | 0.65 / **0.40** / 0.25 | 1.00 / 0.15 / 0.00 | **0.80 / 0.20** / 0.00 | **1.00** |
| **`swing64_cap_s42 @500`** | **0.361** | **0.483** | 0.80 / 0.30 / **0.35** | 1.00 / 0.10 / 0.00 | 0.55 / 0.15 / 0.00 | **1.00** |
| **`swing64_cap_s42 @200`** | **0.356** | 0.433 | **0.85** / 0.25 / 0.20 | 0.95 / 0.00 / 0.00 | 0.60 / **0.30** / 0.05 | **1.00** |
| `swing64_cap_s42 @900` | 0.350 | 0.433 | 0.75 / 0.20 / **0.35** | 1.00 / 0.10 / 0.00 | 0.55 / 0.20 / 0.00 | **1.00** |
| `swing64_cap_s42 @1100` | 0.333 | 0.417 | 0.70 / 0.30 / 0.25 | 0.85 / 0.20 / 0.00 | 0.70 / 0.00 / 0.00 | 0.95 |
| `parent_swing.pt` (control) | 0.311 | 0.333 | 0.60 / 0.20 / 0.20 | 1.00 / 0.20 / 0.00 | 0.50 / 0.10 / 0.00 | 1.00 |

### 10.3 Confirmation on seeds 40000+ (40 episodes per cell, Gate 4)

Full data: `logs/terrain_validation/swing64_cap_confirm/`.

| Policy | Mean cross | Flat (cross / succ) | Pooled hurdle `[95 % CI]` | Hurdle L0 / L3 / L6 | Step L0 / L3 / L6 | Gap L0 / L3 / L6 |
|---|---|---|---|---|---|---|
| **`swing64_cap_s42 @300`** | **0.364** | **0.98 / 0.98** | **0.483 `[0.396, 0.572]`** | **0.88 / 0.28 / 0.30** | **1.00** / 0.10 / 0.00 | **0.62** / 0.10 / 0.00 |
| `swing64_cap_s42 @500` | 0.331 | 0.93 / 0.85 | 0.442 `[0.356, 0.531]` | 0.72 / **0.33** / 0.28 | **1.00** / 0.10 / 0.00 | 0.53 / 0.03 / 0.00 |
| `swing64_cap_s42 @200` | 0.322 | 0.95 / 0.90 | 0.400 `[0.317, 0.489]` | 0.78 / 0.25 / 0.17 | 0.98 / 0.00 / 0.00 | 0.55 / 0.12 / 0.05 |
| `swing64_cap_s42 @400` | 0.308 | 1.00 / 1.00 | 0.300 `[0.225, 0.387]` | 0.45 / 0.20 / 0.25 | 0.88 / **0.20** / 0.00 | **0.65 / 0.15** / 0.00 |
| `parent_swing.pt` (control) | 0.308 | 0.95 / 0.95 | 0.308 `[0.233, 0.396]` | 0.65 / 0.15 / 0.12 | 0.95 / 0.15 / 0.00 | 0.57 / 0.15 / 0.03 |
| Phase 4 parent (`@700`) | 0.161 | 0.95 / 0.95 | 0.100 `[0.058, 0.167]` | 0.28 / 0.03 / 0.00 | 0.75 / 0.00 / 0.00 | 0.40 / 0.00 / 0.00 |
| `zero_residual_cpg` | 0.069 | 0.47 / 0.42 | 0.042 `[0.018, 0.094]` | 0.12 / 0.00 / 0.00 | 0.38 / 0.00 / 0.00 | 0.12 / 0.00 / 0.00 |

- **Gate 4 passed (per cell and pooled):** `a1_terrain_swing64_cap_s42/ckpt_000300.pt` has **non-overlapping 95 % Wilson intervals** against both the Phase 4 parent and `zero_residual_cpg` at:
  - **Hurdle L0 (3 cm):** `0.875 [0.739, 0.945]` vs parent `0.275 [0.161, 0.428]` vs CPG `0.125 [0.055, 0.261]`
  - **Hurdle L3 (8.7 cm):** `0.275 [0.161, 0.428]` (`@500`: `0.325 [0.201, 0.480]`) vs parent `0.025 [0.004, 0.129]` vs CPG `0.000 [0.000, 0.088]`
  - **Hurdle L6 (14.3 cm):** `0.300 [0.181, 0.454]` vs parent `0.000 [0.000, 0.088]` vs CPG `0.000 [0.000, 0.088]`
  - **Step L0 (2 cm):** `1.000 [0.912, 1.000]` vs parent `0.750 [0.598, 0.858]` vs CPG `0.375 [0.242, 0.530]`
  - **Pooled hurdle (120 episodes):** `0.483 [0.3958, 0.5719]` vs `parent_swing.pt` `0.308 [0.2327, 0.3958]` (+17.5 pp) vs parent `0.100 [0.058, 0.167]` (+38.3 pp).
- **Phase 3 flat route suite check (`logs/waypoint_v2_validation/swing64_cap_flat_check`, seeds 40000+, 0.5–0.8 m/s):**
  - `ckpt_000300.pt` achieves **0.93 overall completion** (above the 0.90 Gate 3 threshold): **0.97** on original courses, **0.99** on random routes, **0.79** on wide turns, **0.00** falls, **0.00** timeouts, **0.07** heading failures, mean completion time **8.32 s** (vs parent's 8.75 s).

### 10.4 Confirmed Phase 5 recipe

Always include **both** `--num_envs 64` and `--std_cap 1.0 0.5 1000` alongside `--terrain_reward --no_stall_terminate --swing_boost`:

```bash
P=logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt
python train.py --waypoints --random_routes --no_route_curriculum --route_level 1.0 --height_scan --terrain \
    --terrain_reward --no_stall_terminate --swing_boost --num_envs 64 --std_cap 1.0 0.5 1000 \
    --init_from $P --max_iter 1500 --seed 42 --cmd_range 0.5 0.8 --save_interval 100 --torch_threads 2 \
    --experiment a1_terrain_swing64_cap_s42
```

## 11. Root-cause diagnosis of Level 3+ failures and 4-part fix plan (11 November, 23:40)

Visual inspection and frame-by-frame contact, kinematic, and MuJoCo broadphase diagnostics on `a1_terrain_swing64_cap_s42/ckpt_000300.pt` across Hurdle L3/L6 and Step L3/L6 show why the policy still fails on most Level 3+ obstacles (hind legs tripping on the obstacle or getting wedged at the riser, and legs failing to scale clearance to the scanned obstacle height). Four root causes were identified:

### 11.1 Four root causes

1. **Bug 1 — MuJoCo static BVH culling bug (`a1_parkour_mujoco/terrain.py`, `terrain_xml` and `ObstacleTerrain.apply`):**
   - `terrain.py` line 22 assumed that mutating `model.geom_pos` at runtime without resizing boxes keeps MuJoCo's precomputed bounding volumes valid. **In MuJoCo 3.x, worldbody static BVH nodes (`model.bvh_aabb[0..6]`) are computed once at XML compile time**, when `terrain_landing` has top $z = 0.000\text{ m}$ (`bvh_aabb[6]`: $z \in [-1.10, 0.00]\text{ m}$) and `terrain_hurdle` is buried below the pit (`bvh_aabb[5]`: $z \in [-0.85, -0.55]\text{ m}$; parent node `bvh_aabb[4]` has $z_{\max} = 0.000\text{ m}$).
   - When `ObstacleTerrain.apply()` raises `terrain_landing` or `terrain_hurdle` above $z = 0$ (up to $+0.20\text{ m}$), **MuJoCo's broadphase culls all collisions with the step or hurdle whenever a foot/leg geom's AABB lies entirely above $z = 0.000\text{ m}$**.
   - *Verified trace (`step L3`, $h = 0.08\text{ m}$):* When `FL_foot` steps onto the raised platform at $z = 0.090\text{ m}$, `data.ncon` registers **zero contacts** with `terrain_landing`. The foot falls in free-fall *through* the solid step down to $z = 0.018\text{ m}$ ($8.4\text{ cm}$ inside the step), where its AABB finally touches $z = 0.000\text{ m}$ and triggers a violent $214\text{ N}$ internal penetration impulse. Expanding `model.bvh_aabb[:7]` to cover $z \in [-1.10, +0.35]\text{ m}$ immediately restores surface contact at $z = 0.080 + 0.022 = 0.102\text{ m}$ and raises the trunk from $z = 0.25\text{ m}$ to $z = 0.35\text{ m}$ on the step.

2. **Bug 2 — The $x = 2.50\text{ m}$ runway–landing seam vise trap (`a1_parkour_mujoco/terrain.py`, `SEAM_OVERLAP` and `ObstacleTerrain.apply`):**
   - `terrain_runway` ends at $x = 2.500\text{ m}$ while `terrain_landing` begins at $x = 2.498\text{ m}$ (`SEAM_OVERLAP = 0.002 m`) even when `gap == 0` (`flat`, `hurdle`, `step`).
   - *Verified trace:* When a rear foot (`RL_foot` / `RR_foot`, radius $2.2\text{ cm}$) pushes against the base of the step riser at $x \approx 2.498\text{ m}, z = 0.00\text{ m}$, the foot sphere slips off the right edge of `terrain_runway` ($x = 2.500\text{ m}$) down to $z = -0.030\text{ to }-0.052\text{ m}$ inside the vertical seam. Inside that seam, `terrain_runway` pushes with normal $[-1, 0, 0]$ and `terrain_landing` pushes with normal $[+1, 0, 0]$ — **zero upward normal force** — clamping the rear foot and calf like a vise for $500+$ steps until timeout.

3. **Bug 3 — Single-window ground-truth `_swing_lift()` instead of per-leg height-scan sensing (`a1_parkour_mujoco/env.py`, `_swing_lift`):**
   - `_swing_lift()` currently returns a **single scalar `lift` for all 4 legs** based on trunk `base_x`, and reads `self._terrain` rather than `self._height_scanner.last_terrain_z`. (In `viz_height_scan.py --terrain mixed`, `self._terrain` is `None`, so `_swing_lift()` returns `0.0` across all showcase obstacles.)
   - Because the A1 trunk is $0.37\text{ m}$ long (front hips at $\text{base\_x} + 0.183\text{ m}$, rear hips at $\text{base\_x} - 0.183\text{ m}$, rear feet at $\text{base\_x} - 0.26\text{ m}$), when $\text{base\_x} \in [2.60, 2.95]\text{ m}$:
     - The **front legs** ($x \approx 2.85\text{–}3.15\text{ m}$) are already $35\text{–}65\text{ cm}$ past the obstacle on the landing surface, yet a single `lift` forces the front legs to keep executing high-knee swings instead of standing extended on the step to lift the torso and give the rear hips clearance.

4. **Bug 4 — Rear-leg swing kinematics in `_compute_cpg_action` (`a1_parkour_mujoco/env.py`):**
   - Contact traces on Hurdle L6 and Step L3 show front legs suffer only $3\text{–}5$ obstacle contact frames per episode, whereas **rear legs (`RL_calf`, `RR_calf`, `RL_thigh`, `RR_thigh`) suffer $315\text{–}542$ obstacle contact frames**.
   - **Why:**
     1. *Trailing rear stance:* Default `base_thigh` is $0.96\text{ rad}$ for rear legs (vs $0.76\text{ rad}$ for front legs), placing rear feet $15\text{–}25\text{ cm}$ behind the rear hip with backward-pointing knees ($z_{\text{knee}} = z_{\text{hip}} - 0.20\cos(q_{\text{thigh}})$).
     2. *In-phase thigh and calf flexion (`-lift * sin(phi)` on both):*
        - In **early swing** ($\phi \in [0, 0.3\pi]$), decreasing `q_thigh` swings the shin **forward into the vertical obstacle face** before the calf has flexed enough to raise the foot.
        - As `q_thigh` passes toward $0\text{ rad}$ (vertical), the **rear knee joint drops to $z_{\text{knee}} \approx 0.068\text{ m}$ ($6.8\text{ cm}$)**, physically hooking onto any obstacle $\ge 8\text{ cm}$ (Level 3+).
        - In **late swing** ($\phi \in [0.6\pi, \pi]$), $\sin(\phi) \to 0$ retracts `q_thigh` **backward** toward $0.96\text{ rad}$ before touchdown, dropping the rear foot back on top of or behind the obstacle instead of placing it forward past the edge.

### 11.2 Concrete 4-step fix plan

1. **Fix MuJoCo broadphase BVH and eliminate the $x = 2.50\text{ m}$ seam (`a1_parkour_mujoco/terrain.py`):**
   - Update `model.bvh_aabb` whenever `ObstacleTerrain.apply()` repositions terrain geoms (covering $z \in [-1.10, +0.35]\text{ m}$) so MuJoCo never culls foot/leg contacts above $z = 0$.
   - When `gap == 0` (`flat`, `hurdle`, `step`), shift `terrain_runway` forward (e.g. $+1.0\text{ m}$ underneath `terrain_landing`) so the $z = 0$ floor is continuous under the step/hurdle face with no vertical seam edge at $x = 2.50\text{ m}$.

2. **Per-leg height-scan obstacle sensing (`lift_front`, `lift_rear`) in `a1_parkour_mujoco/env.py`:**
   - Replace single-scalar `_swing_lift()` with `_swing_lifts() -> Tuple[float, float]` driven directly from the 12×11 height scan (`self._height_scanner.last_terrain_z`, with fallback to `self._terrain` only when the scanner is off):
     - **Front window:** scan points ahead of the front feet ($x_{\text{rel}} \in [-0.05, +0.65]\text{ m}$, central $y$ columns) relative to current front-foot support height.
     - **Rear window:** scan points ahead of/around the rear feet ($x_{\text{rel}} \in [-0.50, +0.20]\text{ m}$, central $y$ columns) relative to current rear-foot support height.
   - This also enables automatic per-leg obstacle reaction in `viz_height_scan.py --terrain mixed`.

3. **Two-stage swing kinematics (lift-then-protract) and rear-leg clearance in `_compute_cpg_action` (`a1_parkour_mujoco/env.py`):**
   - **Stage 1 (early swing — lift first):** Flex the calf (`-1.50 -> -2.45 rad`) with $\sin(\phi)$ so the foot folds upward toward the hip before forward protraction.
   - **Stage 2 (mid-to-late swing — protract & place forward):** Drive thigh forward protraction with a phase-delayed profile $\frac{1 - \cos(\phi)}{2}$ ($0$ at lift-off $\phi=0$, rising after the foot is already lifted, and remaining forward at touchdown $\phi=\pi$ so the foot lands past the obstacle edge).
   - **Rear hip pitch shift & front-on-step support:** Shift rear `base_thigh` forward ($0.96 \to 0.75\text{ rad}$) when `lift_rear > 0`, and keep front legs in firm stance when front feet are on a raised surface above the rear feet so the trunk pitches/rises cleanly up the step.

4. **Extend `_foot_stumble` to calf geoms and re-train with 64 envs + std cap:**
   - Include horizontal terrain impacts on the 4 calf geoms (`FL/FR/RL/RR_calf`) in `_foot_stumble()` so the RL residual is directly penalized for shin/hock hits.
   - Re-run the 64-env + `--std_cap 1.0 0.5 1000` training recipe (§10.4) and re-evaluate on selection (`30000+`) and confirmation (`40000+`) seeds across L0, L3, L6, and L9.


## 12. Fixes from §11 (12 November)

- **Bug 1 (stale BVH): fixed and verified.** A robot dropped onto Step L3 had 0 contacts with the step and its feet sank to z ≈ 0.02–0.04 m. With `mjDSBL_MIDPHASE` set in `ObstacleTerrain.__init__` it has 12 contacts and its feet rest at z ≈ 0.10 m. The midphase is disabled rather than patching `bvh_aabb`, because the BVH array layout is internal to MuJoCo. **All Phase 5 results before this fix, Gate 4 included, were measured in the faulty simulation and must be re-run.**
- **Bug 2 (seam): fixed.** Without a gap, the runway is shifted `RUNWAY_UNDERLAP = 1.0 m` under the landing box. With a gap, the geometry is unchanged.
- **Bugs 3–4: opt-in `terrain.swing_per_leg`.** Each foot gets its own lift from the exact terrain profile ahead of it. The swing extras are a calf fold weighted early, 2·sin φ·(1−p), and a thigh reach weighted late, 2·sin φ·p. Both are zero at lift-off and touchdown. Rear stance shifts by `rear_thigh_shift = 0.15 rad` while lifting. Height-scan-driven lift is not implemented: the exact profile is used, so the gait generator gets privileged terrain information (the policy still sees only the scan).
- **`terrain.stumble_calf`:** the stumble penalty also counts calf geoms.
- Tests: `test_terrain_contact.py` (6). The 86 existing tests and `test_audit_fixes.py` pass.
- ckpt_300 in the fixed simulation, seeds 30000+, 12 episodes per cell: per-leg swing raises L3 crossing (hurdle 0.17 → 0.42, step 0.33 → 0.83, gap 0.08 → 0.25). L6–9 stay at 0–0.33. A retrain is needed; commands are in `run_guide.md` §7.1.

## 13. Retrain results, posture diagnosis, obstacle-skill input (12 November, evening)

- **Retrain (§12 recipe, s42/s43, 1500 updates):** the curriculum plateaued at roughly hurdle 4.7, step 5.2, gap 2.1 between updates 1200 and 1400. The noise-free selection eval (`logs/terrain_validation/fix_perleg_select`, 10 episodes per cell) ranks **s42/300 and s43/100 best at 0.44** mean obstacle crossing; s42/1300 scores 0.33 and s43/1300 0.15. Flat success falls to 0.0–0.7 after update 1000. Rising curriculum levels do not mean better noise-free checkpoints.
- **Posture measured on flat ground** (6 episodes, deterministic): s42/1300 has mean roll −0.31 rad and walks at 0.30 m/s for a 0.64 command; s42/300 has roll −0.01 and walks at 0.69 m/s. The roll was barely penalized: orientation weight −1, a zone scale of 0, and the `only_positive_rewards` clip.
- **Added (opt-in):** `terrain.posture_reward` and `terrain.skill_obs` (see `config.py`, `run_guide.md` §7.2). Tests: `test_terrain_contact.py` (9).
- **Tried and removed:** (a) a scripted gap jump in the gait generator: a one-shot crouch/thrust/flight sequence, then a two-stage sequence (front reach, then hind spring) with exact 2-link IK. At zero residual it crossed gap L0/L3 at 0.00 against 0.12/0.25 without it, and raised falls to as much as 0.75: the hind thrust produced vertical rather than forward impulse and pitched the trunk nose-down. (b) A longer stride over gaps (`gap_reach` 0.3–0.9 rad): no change within noise. Gap crossing beyond L2 is still unsolved; see `run_guide.md` §7.2 for the training-side approach (skill input plus gap-heavy sampling).

## 14. Detailed record of the 12 November changes

This section is the complete reference for the 12 November work. It covers what changed, why, how it was verified, and what was tried and rejected.

### 14.1 Simulator fixes (always on; change physics for every terrain run)

**(a) Stale midphase bounding volumes.**
- *Symptom:* on raised steps and hurdles the robot walked "inside" the obstacle, and hind legs got wedged.
- *Cause:* MuJoCo builds a static bounding-volume hierarchy (`model.bvh_aabb`) for the world body at compile time. `terrain_xml()` compiles every terrain box with its top at or below z = 0, and `ObstacleTerrain.apply()` then moves the boxes by writing `model.geom_pos`. The hierarchy is not updated, so the midphase culls any geom pair whose stale volumes do not overlap. Feet above z = 0 never tested against the raised step or hurdle.
- *Evidence:* a robot dropped onto Step L3 (8 cm) and settled for 1500 physics steps had 0 contacts with `terrain_landing`, and its lowest foot was at z = 0.019–0.043 m, inside the box. With the midphase disabled it had 12 contacts and its feet rested at z ≈ 0.101 m (step top 0.08 m plus foot radius).
- *Fix:* `ObstacleTerrain.__init__` sets `model.opt.disableflags |= mjDSBL_MIDPHASE`. Patching `bvh_aabb` directly was rejected because its node layout is internal to MuJoCo and may change between versions. With three terrain boxes the cost of skipping the midphase is negligible. The module docstring, which previously claimed the volumes stay valid, is corrected.
- *Tests:* `test_robot_rests_on_step` (L3/L6/L9, feet above the step top), `test_robot_rests_on_hurdle` (L9; the 0.2 m hurdle is shorter than the stance, so the test checks for contacts and that the trunk stays above the top), `test_midphase_disabled`.

**(b) Runway/landing seam.**
- *Symptom:* hind feet stuck at x ≈ 2.5 m on steps and hurdles until timeout.
- *Cause:* without a gap, `terrain_runway` ended at x = 2.500 and `terrain_landing` started at 2.498, both with vertical faces. A foot that slipped into the seam received only horizontal normals, with no upward support.
- *Fix:* when `gap == 0`, `apply()` shifts the runway by `RUNWAY_UNDERLAP = 1.0 m`, so it continues under the landing box. World-body geoms never collide with each other, so the overlap is harmless. Gap episodes are unchanged.
- *Test:* `test_runway_under_landing_without_gap`.

**Consequence:** all earlier Phase 5 numbers, including Gate 4 (§10), were measured without these fixes. Checkpoints load and run unchanged, but in different physics.

### 14.2 Gait-generator and reward options (opt-in; defaults reproduce the old behaviour)

**`terrain.swing_per_leg` (`--swing_per_leg`, implies `swing_boost`).**
- *Motivation:* the old `_swing_lift()` returns one lift for all four legs, keyed to the trunk position. Front legs therefore kept high-stepping on top of a step while the rear legs, 0.37 m behind, got the wrong timing.
- *Per-leg lift:* `_swing_lifts_per_leg()` returns a separate lift per leg (FL, FR, RL, RR). For each foot it samples the exact terrain profile at 8 points over `swing_leg_window = 0.35 m` ahead (`ObstacleTerrain.surface_height`). If the rise above the current support height exceeds 1 cm, the lift is `swing_min + swing_gain * min(1, rise / 0.2)`. A gap edge ahead counts as a 0.1 m rise. Otherwise the lift is 0.
  - *Limitation:* this uses ground truth, not the height scan, so the gait generator receives privileged terrain information. The policy itself still sees only the scan.
- *Swing shape:* with swing progress `p = phase / pi` in [0, 1] and `s = sin(phase) > 0`:
  - `thigh = base_thigh - (0.50 * stride + steer) * s - lift * 2 s p` (protraction weighted late: reach over the edge)
  - `calf = -1.50 - 0.45 * stride * s - 1.3 * lift * 2 s (1 - p)` (fold weighted early: lift the foot first)
  - Both extra terms are 0 at lift-off and touchdown, so targets stay continuous.
  - Rear legs with a positive lift also move `base_thigh` forward by `rear_thigh_shift = 0.15 rad`.
  - With `swing_per_leg` off, the old formula runs unchanged (`test_default_gait_unchanged`).
- *Effect without retraining* (ckpt_300 of `a1_terrain_swing64_cap_s42`, fixed simulation, seeds 30000+, 12 episodes per cell, crossing rate):

  | | L0 | L3 | L6 | L9 |
  |---|---|---|---|---|
  | hurdle, old swing → per-leg | 0.83 → 0.83 | 0.17 → 0.42 | 0.17 → 0.33 | 0 → 0 |
  | step | 1.00 → 1.00 | 0.33 → 0.83 | 0.08 → 0.08 | 0 → 0 |
  | gap | 0.67 → 0.33 | 0.08 → 0.25 | 0 → 0 | 0 → 0 |

**`terrain.stumble_calf` (`--stumble_calf`).** `_foot_stumble()` also checks the four calf geoms for horizontal terrain force above `stumble_ratio` times the vertical force, so the policy is penalized for shin hits on a riser, not only foot hits.

**`terrain.posture_reward` (`--posture_reward`).**
- *Motivation:* see §13. A 0.31 rad steady roll cost about 0.1 per second against an alive bonus of 3 per second. In the obstacle zone the orientation penalty is scaled to 0, and the `only_positive_rewards` clip often zeroed every penalty.
- *Terms (per second, multiplied by the policy dt):*
  - `posture_roll = -10 * roll^2` everywhere.
  - Outside the obstacle zone (and on flat episodes): the orientation penalty is multiplied by `posture_orientation_scale = 5`, and `posture_residual = -0.1 * mean(action^2)` keeps the gait close to the gait generator. The parent's walking already uses mean(a²) ≈ 1.0–1.4, so this weight is deliberately small.
- *Clip:* with `posture_unclipped = True` (the default), the posture terms are added after the `>= 0` clip, so they always apply. They are logged as `posture_roll` and `posture_residual`.
- *Tests:* `test_posture_terms`, `test_off_by_default`.

**`terrain.skill_obs` (`--skill_obs`).**
- *Motivation:* the policy must infer from the height map alone whether to climb or jump. This is the teacher policy, and the Extreme Parkour teacher also receives privileged inputs.
- *Input:* five values appended after the height scan.
  - `[walk, climb, jump]` one-hot: climb for a hurdle or step, jump for a gap. It is non-zero only inside the obstacle zone (`ObstacleTerrain.in_zone`); otherwise walk = 1.
  - The signed distance from the base to the obstacle edge, divided by 1 m and clipped to [-1, 1].
  - The obstacle size divided by 0.4 m.
- *Effect:* the observation grows from 179 to 184. `--init_from` a 179-dim checkpoint widens the first layers with zero columns, so the network starts out identical to the parent. Because the input is privileged, a deployable student policy would need to infer it from the scan.
- *Test:* `test_skill_vector`.

**Evaluation and visualization.** `eval_terrain.py --swing_per_leg` and `viz_height_scan.py --course ... --swing_per_leg` force the per-leg swing on for any checkpoint. Results are labelled `+perleg`. Posture and skill settings are restored from the checkpoint's `env_config`.

### 14.3 Tried and rejected (do not repeat without a new idea)

1. **Scripted gap jump in the gait generator.** All variants were tested with zero residual, 8 episodes per gap level (L0, L3, L6).
   - *Single crouch → hind thrust → flight sequence.* Crossing fell from 0.12 / 0.25 to 0.00 / 0.00 at L0 / L3. A trace showed the thrust drove the trunk *backwards* (vx from +0.96 to −0.4 m/s), because the front feet swung forward while still on the ground.
   - *Two stages with exact 2-link IK* (`thigh = atan2(-dx, -dz) - calf / 2`, `calf = -acos((r² - 2l²) / 2l²)`, l = 0.2 m). Stage A: front feet reach over the gap while the hind legs push. Stage B: the hind legs crouch, spring and tuck while the front legs pull. The hind push produced vertical speed up to 2 m/s with almost no forward speed and pitched the trunk nose-down; falls rose to as much as 0.75 and crossing stayed at 0.
   - A level forward lunge variant was no better.
   - The code was removed.
2. **Longer stride over gaps** (`gap_reach`, 0.3 to 0.9 rad extra late-swing protraction scaled by gap width): no change within noise. Removed.

Conclusion: an open-loop primitive cannot cross gaps with this trot prior. Gap crossing must be learned (skill input, gap-heavy sampling) or needs a closed-loop jump controller.

### 14.4 Next steps

1. **Run the `run_guide.md` §7.2 experiment.** Warm-start from s42/300 and train 800 updates with checkpoints every 50, in two arms (posture only; posture + skill input), two seeds each. Select on seeds 30000+ with `eval_terrain.py --swing_per_leg --every 50`. Do not trust training-time levels; §13 shows they rise while noise-free performance falls.
2. **Check posture on the best checkpoint:** mean roll near 0, speed close to the command, knee angle near -1.5 on flat ground. Compare against s42/300 (roll -0.01, 0.69 m/s at a 0.64 command, calf -1.74).
3. **Confirm on seeds 40000+** (40 episodes per cell) against `parent_swing.pt`, the Phase 4 parent and `zero_residual_cpg`, all re-run in the fixed simulation, with `--swing_per_leg` where relevant. This replaces the Gate 4 claim.
4. **If the hind legs still clip the step riser at L3+:** add a hind-foot clearance reward, i.e. reward hind-foot height above the scanned surface during swing in the obstacle zone.
5. **Gaps:** if the skill input does not raise gap L3+, try a gap-only curriculum (`--terrain_weights 0.2 0 0 0.8`), or relax the residual limit in the gap zone.

## 15. Posture-v2 terms and the front-leg brace (12 November, night)

### 15.1 Results of the run_guide §7.2 run
`logs/terrain_validation/posture_select` (seeds 30000+, 10 episodes per cell). Best: `a1_terrain_posture_s42/20261112_194726/ckpt_000400.pt`, 0.46 mean obstacle crossing; gap 0.6/0.2/0.1 (L0/3/6), hurdle 0.9/0.5/0.5/0.0, step 1.0/1.0/0.7/0.0. Tied at 0.46: `a1_terrain_posture_skill_s42/.../ckpt_000150.pt` (hurdle L3 0.9). The starting checkpoint scored 0.42–0.44, so the pooled gain is within noise; the clear gain is step L6 (0.2 → 0.7). Flat roll stays at about −0.01 rad; speed at a 0.64 command is 0.50 m/s (posture/400) or 0.61 (skill/150); calf angle stays at −1.74.

### 15.2 Diagnosis (posture/400, deterministic, seeds 30000+, 10 episodes per cell)
- **Tripping on the hurdle descent:** every hurdle fall ends with base x = 3.0–3.35 m and pitch +1.1 to +1.55 rad (nose-down) — the robot pitches over its front legs while the hind legs cross the hurdle (2.4–2.6 m). Falls: 3/10 at L3, 6/10 at L6. Two causes: (a) `zone_orientation_scale = 0` removes the orientation penalty in the obstacle zone, so nothing resists pitch there; (b) the front legs keep trotting, so half the time only one front foot is down while the hind legs lift. In `eval_terrain.py` tables the effect shows as hurdle crossing above success (L3 0.50 / 0.25, L6 0.55 / 0.30 on 20 episodes).
- **Step falls are different:** nose-up (pitch −1.2 to −1.5) at x = 2.3–2.5 m while climbing.
- **Lean and hind-leg posture on flat ground:** mean joint deviation from default: hip abduction FL +0.28, FR −0.06, RL +0.30, RR −0.33 (asymmetric front, splayed hind); thighs +0.2; base height 0.214 m against a 0.26 target. These come from the residual (mean residual on the hips +0.21 / +0.04 / +0.18 / −0.25 rad). No reward term covered hip abduction, and the existing height penalty sits under the `>= 0` clip.

### 15.3 Changes (opt-in)
- **Posture v2** (`--posture_v2`; `TerrainConfig.posture_hip`, `posture_height`, `posture_zone_pitch`, `zone_pitch_free`, `hind_clearance`; all 0 by default). Per second, added after the clip like the other posture terms:
  - `posture_hip = -2.0 x sum(hip_q - hip_default)^2` everywhere (as with Extreme Parkour's `hip_pos` term).
  - `posture_height = -100 x (h - 0.26)^2` outside the zone (h above the running surface).
  - `posture_zone_pitch = -5 x max(0, |pitch| - 0.25)^2` inside the zone (pitch up to 0.25 rad is free, so climbing is not discouraged).
  - `hind_clearance = +0.5 x mean over airborne hind feet of clip(foot_z - 0.022 - surface(foot_x), 0, 0.12) / 0.12` inside the zone.
- **Front-leg brace** (`--front_brace RAD`; `TerrainConfig.front_brace`, default 0; `env.py` `_front_brace_active`, applied at the end of the per-leg targets in `_compute_cpg_action`). Hurdle episodes only: while either hind leg has a positive per-leg lift and both front feet are 2 cm past the hurdle's far face, both front legs hold `thigh = 0.76 − brace, calf = −1.50` (stance, feet forward) instead of trotting. The hind legs keep their trot phase, so the robot stands on both front feet and one hind foot while the other hind foot clears.
- `eval_terrain.py` and `viz_height_scan.py --course` accept `--front_brace X`; eval labels gain `+braceX`.
- Tests: `test_terrain_contact.py` now has 12 tests (brace engaged at either trot phase on a hurdle, off on steps and by default; posture-v2 terms present in and out of the zone). 100 unit tests pass.

### 15.4 Evidence for the brace (before training with it)
- **Bare gait (zero residual), hurdle, 16 episodes per cell, success / fall:** no brace: L3 0.06 / 0.19, L5 0.00 / 0.19, L6 0.00 / 0.44. Brace 0.1: 0.06 / 0.12, 0.00 / 0.19, 0.00 / 0.31. **Brace 0.2: 0.25 / 0.06, 0.00 / 0.12, 0.00 / 0.25.** Brace 0.3: 0.19 / 0.06, 0.00 / 0.25, 0.00 / 0.31. Hence 0.2.
- **Trained policy posture/400 with the brace switched on without retraining** (20 episodes, cross / success): hurdle L3/L5/L6 0.50/0.25, 0.35/0.00, 0.55/0.30 without; 0.70/0.45, 0.40/0.25, 0.15/0.05 with 0.2. Steps (brace then also active on steps): L5/L6 0.70/0.60, 0.70/0.65 without; 0.40/0.40, 0.35/0.30 with — which is why the brace is restricted to hurdles. The policy was trained without the brace, so the next run trains with it.

### 15.5 Next
Run `run_guide.md` §7.3 (warm start from posture/400 and skill/150). Judge hurdles on success as well as crossing, and re-measure flat posture (hip deviation, roll, height, speed) with the diagnostic in §15.2.

## 16. Brace run results and the specialist test (12 November, night)

### 16.1 Results of run_guide §7.3
`logs/terrain_validation/brace_select` (seeds 30000+, 10 episodes per cell):

| checkpoint | mean crossing | hurdle cross / success | notes |
|---|---|---|---|
| `a1_terrain_brace_skill_s43/20261112_205159/ckpt_000550.pt` ("H") | 0.46 | 0.66 / 0.58 | hurdle L3/L5 0.9/0.9, step L3 1.0 |
| `a1_terrain_brace_skill_s42/20261112_205159/ckpt_000650.pt` ("E") | 0.47 | 0.60 / 0.46 | hurdle L6 0.5, step L5/L6 0.8/0.6 |
| `a1_terrain_posture_s42/.../ckpt_000400.pt` (previous best, no brace) | 0.46 | ≈0.50 / 0.25 | |

- **The brace closes most of the cross-versus-success gap on hurdles,** so fewer falls on the descent.
- **The skill-input arm leads this time.**
- **Update 750 is worse in every run** (0.33–0.45); the posture-only arm s42/750 drops to flat success 0.6. Select early.
- **Gaps** remain at ≤ 0.4 for L3 and about 0 from L5.

### 16.2 Visual inspection (H and E)
- **Steps:** H clears L6 easily; E clears it less easily.
- **Hurdles:** the front legs climb and descend smoothly. Then the hind legs, mostly the **left** hind, hit the hurdle while climbing, and the robot stalls. H gets past this at L4 and E at L3.
- **At L6:** struggling against the hurdle leads to a forward roll beyond the pitch limit, or a deflection into a sideways tilt.
- **Leftward tilt persists.** It is milder on H. The left-hind collisions plausibly follow from it, since a lean to the left lowers the left hip and with it the left hind foot's clearance.

Still to do (not yet implemented):
1. Raise hind-foot clearance on hurdles and steps, e.g. a rear-specific swing gain in `_swing_lifts_per_leg` and/or a larger `hind_clearance` weight.
2. Reduce roll further, e.g. a larger `posture_roll` and `posture_hip`, or a left/right hip symmetry term.

### 16.3 Specialist hypothesis
Hypothesis: one policy cannot learn gaps together with hurdles and steps. Test: `run_guide.md` §7.4. Two identical arms differ only in terrain weights (all obstacles `0.2 0.3 0.25 0.25` vs hurdle+step `0.2 0.4 0.4 0`), two seeds each, warm-started from H. The confound (the hurdle+step arm sees about 1.5× more hurdle and step episodes) and how to control for it are described there. Whether to split into specialist policies is a team decision.

### 16.4 Specialist test result (`logs/terrain_validation/spec_select`, seeds 30000+, 10 episodes per cell)
Metric: success on hurdle and step L3/L5/L6 pooled (60 episodes per checkpoint). Both arms start from H, which scores 0.58 (s42 seed) and 0.63 (s43 seed) at update 0.

| update | all_s42 | all_s43 | hs_s42 | hs_s43 |
|---|---|---|---|---|
| 0 | 0.58 | 0.63 | 0.58 | 0.63 |
| 250 | **0.63** | 0.33 | 0.43 | 0.35 |
| 450 | 0.30 | 0.42 | 0.75 | 0.37 |
| 500 | 0.37 | 0.57 | **0.83** | 0.25 |
| 750 | 0.03 | 0.43 | 0.12 | 0.47 |

- **The hypothesis is not supported by this run.** Averaged over all checkpoints, the arms are equal (0.41 vs 0.41). Averaged over the top 3 per seed, they are close (0.60 all vs 0.64 hurdle+step).
- Only one hurdle+step seed (s42) rose above its start, peaking at update 500 and then collapsing to 0.12. The other hurdle+step seed never beat its start.
- **The dominant effect is fine-tuning instability:** most runs fall below the warm start within 100 updates, whatever the obstacle mix.
- Gap crossing in the hurdle+step arm drops only slightly (0.10 vs 0.13 pooled). Both are near zero anyway.
- `a1_spec_hs_s42/.../ckpt_000500.pt` is the best single checkpoint seen so far: hurdle success L3/L5/L6 0.9/0.8/0.4, step 1.0/1.0/0.9, and L9 0.2/0.3. It was picked from 64 checkpoints, so it must be confirmed on seeds 40000+ before it counts.
- Next: (1) confirm hs_s42/500 against H and all_s42/250 on 40000+; (2) reduce update size so fine-tuning stops degrading the warm start (lower learning rate or a tighter KL/clip); then repeat the arm comparison with ≥ 3 seeds.

## 17. Hind-leg lift, roll and hip symmetry (12 November, late)

### 17.1 Changes (opt-in; defaults reproduce earlier behaviour)
- **`TerrainConfig.rear_lift_scale`** (`--rear_lift_scale`, default 1.0). `_swing_lifts_per_leg` multiplies the RL/RR lifts by it. The lift raises the late thigh reach and the early calf fold.
- **`TerrainConfig.rear_knee_lift`** (`--rear_knee_lift`, default 0). Adds `k × lift × sin(phase)` of thigh flexion for hind legs with a positive lift. Motivation: at high levels the per-leg calf target already passes the calf joint limit (−2.70 rad); for example, the L9 lift of 0.85 gives a target of about −3.8 rad, so only the thigh can add clearance. **Rejected by test, see 17.2; keep at 0.**
- **`TerrainConfig.posture_hip_sym`** (`--hip_sym`, default 0). Per second, `w × ((dFL + dFR)^2 + (dRL + dRR)^2)`, where d is the hip-abduction deviation from default. With this convention a mirrored splay (dL = −dR) costs nothing, which leaves splay to `posture_hip`, while a lean (both hips of a pair rotated the same way) is penalized. On flat ground, posture/400 had dFL + dFR = 0.22 (the lean) and dRL + dRR = −0.03 (symmetric splay).
- **`--hind_clearance`, `--posture_roll`:** CLI overrides of the existing weights.
- Tests: `test_terrain_contact.py` now has 15 tests (hind scale applied with a non-zero lift, knee lift changes only the hind thigh, symmetry term zero for mirrored splay and negative for a lean). 103 unit tests pass.

### 17.2 Hind-lift test (no retraining)
Policy `a1_spec_hs_s42/20261112_214940/ckpt_000500.pt`, seeds 30000+, 20 episodes per cell. Each cell shows success / fall / hind calf and thigh terrain contacts per episode.

| setting | hurdle L5 | hurdle L6 | step L6 |
|---|---|---|---|
| none | 0.80 / 0.15 / 110 | 0.35 / 0.55 / 113 | 0.75 / 0.10 / 134 |
| rear_lift_scale 1.4 | 0.75 / 0.10 / 109 | **0.55 / 0.40 / 88** | 0.55 / 0.25 / 115 |
| rear_knee_lift 0.3 | 0.70 / 0.15 / 237 | 0.50 / 0.40 / 120 | 0.25 / 0.45 / 129 |
| rear_knee_lift 0.6 | 0.80 / 0.10 / 147 | 0.50 / 0.15 / 204 | 0.50 / 0.20 / 145 |
| scale 1.4 + knee 0.3 | 0.85 / 0.10 / 99 | 0.45 / 0.35 / 145 | 0.30 / 0.30 / 104 |
| rear_thigh_shift 0.3 | 0.65 / 0.20 / 131 | 0.40 / 0.30 / 136 | 0.50 / 0.20 / 120 |

- `rear_lift_scale 1.4` is chosen: on hurdle L6 it gives the highest success, fewer falls and the fewest hind-leg hits.
- The step L6 drop is expected to recover in training, since the policy was not trained with the extra lift. If it does not, restrict the scale to hurdles, as was done for the brace.
- Knee lift **increases** hind-leg hits: protracting the thigh drives the knee into the obstacle face. Rejected.

### 17.3 Retrain
`run_guide.md` §7.5: all obstacles (no gap interference was found in §16.4), 3 seeds, warm start from hs_s42/500, `--desired_kl 0.005` against fine-tuning drift, with `--rear_lift_scale 1.4 --hind_clearance 1.0 --posture_roll -20 --hip_sym -4`.

Measurement note: diagnostic scripts that run many policy-rollout processes must call `torch.set_num_threads(1)` and set `OMP_NUM_THREADS=1` in each worker, as `eval_terrain.py` does. Without it, 18 workers on 28 cores ran about 50× slower.

## 18. All-terrain retrain with hind lift and posture terms (12–13 November)

**Runs.** `a1_hind_L4_s42/43/44` (`run_guide.md` §7.5 plus `--terrain_initial_level 4`). An earlier launch without the initial level (`a1_hind_s*`) was stopped at update 250. A fresh run restarts every type at level 0, and each environment plays a given type about once every 78 updates (24 steps per update, about 560-step episodes, type weight 0.3), so reaching level 6 took about 470 updates.

**Training levels at update 700:**
- Hurdle 6.5–7.5 and step 6.3–6.6, the highest of any run.
- Gap stays near 4, its starting level. Gap failures end inside the obstacle zone, and the curriculum only demotes when the base never reaches the obstacle.

**Selection eval** (`logs/terrain_validation/hind_L4_select`, seeds 30000+, 10 episodes per cell): success on hurdle and step L3/L5/L6, pooled.

| update | s42 | s43 | s44 |
|---|---|---|---|
| 0 | 0.75 | 0.75 | 0.77 |
| 150 | 0.78 | 0.50 | 0.60 |
| 400 | 0.32 | 0.55 | 0.42 |
| 600 | 0.70 | 0.72 | 0.80 |
| 650 | 0.57 | 0.75 | **0.85** |
| 750 | 0.48 | 0.45 | 0.60 |

Best: **`logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt`**, success by level:

| | L0 | L3 | L5 | L6 | L9 |
|---|---|---|---|---|---|
| hurdle | 1.0 | 0.9 | 0.9 | **1.0** | 0.1 |
| step | 1.0 | 0.9 | 0.9 | 0.5 | 0.2 |
| gap | 0.5 | 0.6 | 0.1 | 0.0 | 0.0 |

Flat success is 1.0. Runner-up: s44/600 (0.80).

**Flat posture** (4 episodes, deterministic), s44/650 against the warm start hs_s42/500:

| | s44/650 | hs_s42/500 |
|---|---|---|
| roll | +0.017 rad | +0.054 rad |
| base height | **0.262 m** (target 0.26) | 0.241 m |
| hip-abduction deviation FL/FR/RL/RR | −0.07 / +0.07 / +0.12 / −0.16 (pairs symmetric) | — |
| calf deviation | −0.16 to −0.30 | −0.29 to −0.49 |

The lean and crouch are largely gone.

**Caveats:**
- Every run dips below its warm start between updates 50 and 500, then recovers around 600–650.
- s44/650 was picked from 51 checkpoints, so it must be confirmed on seeds 40000+.
- Step L6 (0.5) is below the warm start's old-gait figure (0.9).

**Next:**
1. Confirm on seeds 40000+ against hs_s42/500, H and the baselines.
2. If step L6 does not hold, restrict `rear_lift_scale` to hurdles.
3. Gaps remain unsolved.

## 19. Plan for jumping at levels 6–9 (13 November, proposed, not implemented)

**Why a new approach.** At high levels (hurdle and step 20 cm, gap 40 cm) leg lift alone is not enough. The A1 must trot fast, then use that momentum to jump. Four parts of the current setup prevent that:
- **Fixed trot generator.** The CPG trots at 3 Hz and only flexes the knee. It cannot make a flight phase, because a foot that only flexes lifts itself but does not push the body up.
- **Low speeds.** Commands stay at 0.5–0.8 m/s.
- **Penalties that resist a jump.** Torque and posture penalties charge the push-off and the crouch.
- **Critic sees only the actor's inputs.**

The plan takes ideas from Extreme Parkour (Cheng et al., 2023) and from the `inter_iit/xterra_train` code base (its `docs/priors.md`, `rewards.md`, `curricula.md`, `critic.md`, `action-noise.md`). Here the robot is a standard quadruped on CPU MuJoCo, so these methods port with less work than in xterra: there are no GPU host-sync rules, no wheels, and no evaluator contract that forbids training-only inputs. The hard part is not the code. It is that PPO must discover a jump, and that is rare with 64 environments.

**Rules for every phase:**
- Every change is an opt-in `train.py` flag, so old checkpoints replay unchanged.
- One change per run. Compare against `a1_hind_L4_s44/20261112_230711/ckpt_000650.pt` with 2–3 seeds per arm, and rank an arm by its worse seed.
- Select on seeds 30000+ and confirm on 40000+. Keep 50000+ for the final gate.
- Do not edit `a1_parkour_mujoco/*.py` while training runs.

### Phase-5.1 — Baseline and jump measurements
- Training can now use all cores: `--num_workers 24 --num_envs 256 --torch_threads 4` (`run_guide.md`, "Using all CPU cores").
- Run the pending seeds-40000+ confirmation of s44/650. Compare against hs_s42/500 and the zero-residual CPG baseline in the fixed simulation; this also re-establishes Gate 4.
- Add jump metrics to `eval_terrain.py`:
  - peak base height above the obstacle top;
  - flight time with all four feet off the ground;
  - take-off distance from the edge;
  - approach speed over the last 0.5 m;
  - foot contacts within 5 cm of an edge;
  - failure point (riser hit, edge slip, gap fall).
- **Done when:** a confirmed reference table exists, and every later phase reports these metrics.

### Phase-5.2 — Privileged critic (asymmetric actor-critic)
- The critic gets inputs the actor does not:
  - obstacle type, height or width, and the signed distance to the next edge;
  - true base linear velocity;
  - the four foot contacts and the edge mask (Phase-5.3);
  - friction, mass offset and motor strength;
  - prior weight and phase (Phase-5.6);
  - curriculum level.
- `ActorCritic` takes a separate `critic_obs_dim`. When an old checkpoint is loaded, the critic's first layer gets zero columns for the new inputs, as `widen_input_state_dict` already does for the actor.
- **Why:** whether a jump succeeds depends on the distance to the edge and the speed. A critic that sees these gives much less noisy advantages (xterra `critic.md`; Pinto et al., 2018).
- **Done when:** value loss falls and level 3–6 success is no worse; ideally the dip between updates 50 and 500 (§18) gets smaller.

### Phase-5.3 — Edge penalty and obstacle-zone rewards
- **Edge penalty** (Extreme Parkour): `−Σ_i contact_i · edge_mask(p_i)`, where the mask is 1 within about 5 cm of a hurdle or step edge, from the known box geometry in `ObstacleTerrain`. This pushes take-off and landing onto flat ground.
- **Energy instead of torque in the obstacle zone** (xterra `terms/energy.py`): charge motor heating plus positive mechanical power only; braking is free.
- **Lower posture, smoothness and action-rate weights in the obstacle zone** (`in_zone`). Keep full weights on flat ground.
- **Ramp new penalties** linearly from a fraction to full weight (xterra `reward_ramp.py`).
- **Done when:** edge contacts per crossing drop and riser hits do not rise.

### Phase-5.4 — Run-up speed
- **Speed reward:** on terrain, replace speed tracking with `min(⟨v, d̂⟩, v_cmd)`, where `d̂` points to the next waypoint (Extreme Parkour; xterra speed projection `min(cmd·v, |cmd|²)`). The cap stops the policy overshooting the command.
- **Speed tied to level:** the command range rises with the obstacle level (about 0.6 m/s at L0 to 1.5–2.0 m/s at L9). Flat waypoint tasks keep 0.5–0.8.
- **Speed limit raised by test** (xterra `speed_tracking.py`): raise the command maximum only after a tracking test passes at the current maximum.
- **Flat sprint task:** about 20 % of environments, so the fast trot is learned before it is needed for jumping.
- **Done when:** flat tracking at 1.5 m/s is within 0.2 m/s, and approach speed rises at levels 6–9.

### Phase-5.5 — Gait freedom
- Two new actions change the CPG step frequency (about 2–5 Hz) and stride length (residual on the base values). A1 cannot reach 1.5 m/s at 3 Hz.
- Allow a larger joint action range in the obstacle zone. Check that `action_scale` (0.25), the clip and the 33.5 N·m torque limit permit a full knee extension.
- **Noise** (xterra `action-noise.md`):
  - fixed σ for the frequency and stride actions;
  - learned and capped σ for the joints;
  - smoothness penalties computed on the mean action, not the sampled one, because their cost grows with σ².
- **Done when:** the trot is stable at 1.5–2.0 m/s and Phase-5.4 results hold.

### Phase-5.6 — Take-off prior with a scheduled fade (APEX method)
- When the height scan sees an edge 0.3–0.5 m ahead, add a short scripted motion to the joint targets: crouch, then a knee and hip push, with the front pair leading the hind pair for hurdles and steps. Add the knee push term from xterra `sine_stroke.py`.
- **Weight schedule** (xterra `schedules.py`, `schedule_triggered.py`): weight 1 until the policy reaches the levels where the prior teaches, then a cosine fade to exactly 0 within the run. `train.py` refuses a run that ends before the weight reaches 0.
- **Search the motion first:** open-loop search on the zero-residual CPG with fixed speed, as in xterra `tools/stroke_search.py`. Training decides which motion is best; xterra found that policies drop the prior's own pattern.
- **Done when:** flight phases appear in the metrics at levels 5–7, and success holds after the weight reaches 0.
- **Note:** a scripted gap jump was tried on 12 November and removed (§0). This prior differs: it fades out and the policy learns on top of it.

### Phase-5.7 — CPG fade near obstacles
- In the obstacle zone, scale the CPG offsets down (learned or scheduled), so the network has direct joint control for take-off and landing. On flat ground the CPG and per-leg swing stay as they are.
- **Done when:** all four feet leave the ground together at levels 7–9 without loss on levels 0–6.

### Phase-5.8 — Gaps
- **Curriculum fix:** demote when the base reaches the gap but does not land beyond it. Today a fall inside the gap never demotes, so gaps stay at level 4 (§18).
- **Rewards:** progress past the far edge, and peak base height over the gap. The edge penalty from Phase-5.3 applies to both lips.
- **Done when:** gap L3 success is at least 0.8 and the gap level rises in training.

### Phase-5.9 — Adaptive terrain curriculum and scale
- Replace the fixed promote/demote rule with a per-type level distribution that widens only while success stays above a set level (xterra `doraemon.py`, DORAEMON, Tiboni et al., ICLR 2024). A trust region limits each change.
- Use more environments (256 or more over the 28 cores, or more seeds in parallel), because successful jumps are rare early in training.
- **Done when:** training levels reach 8–9 on all three types.

### Phase-5.10 — Gate
- Final selection on seeds 30000+ and confirmation on 40000+ against s44/650 and the baselines.
- Report flat control and the Phase 3 route suite as non-regression checks.
- Run `--final_test` on seeds 50000+ once.

**Order and dependencies:**
- 5.1 comes first.
- 5.2 and 5.3 are cheap and help every later phase.
- 5.4 and 5.5 must come before 5.6 and 5.7, because a jump needs run-up speed.
- 5.8 can run in parallel after 5.3.
- 5.9 and 5.10 come last.

## 20. Confirmation of s44/650 on seeds 40000+ (14 November)

`logs/terrain_validation/presentation_compare`: fixed simulator, 20 episodes per cell, levels 0–9, 0.5–0.8 m/s. Success rate pooled over levels 0–9:

| policy | flat (L0) | hurdle | step | gap |
|---|---|---|---|---|
| zero-residual CPG | 0.40 | 0.00 | 0.06 | 0.01 |
| Phase 4 parent (scan_flat/700) | 1.00 | 0.04 | 0.09 | 0.08 |
| Gate 4 (swing64_cap/300) | 1.00 | 0.16 | 0.19 | 0.13 |
| **hind_L4_s44/650** | **0.80** | **0.62** | **0.54** | **0.18** |

- Per level for s44/650: hurdle L5 0.70, L6 0.60, L8 0.55, L9 0.15; step L3 0.80, L6 0.40, L8 0.05; gap L3 0.30, L4 0.20, L5+ 0.00.
- Selection bias: the hurdle and step L3/L5/L6 cells give 0.63 here, against 0.85 on the selection seeds (§18).
- Flat regression: flat success is 0.80 (crossing 0.95), with timeouts as the failure mode.
- The Gate 4 checkpoint in the fixed simulator reaches 0.30 hurdle crossing at L0/3/6/9, against 0.48 measured before the fix.

Plots and comparison videos: `media/presentation/README.md`.

## 21. Phase-5.1: jump metrics (20 November)

**Code.** `jump_metrics.py` (evaluation only; nothing in `a1_parkour_mujoco/` changed) and its use in `eval_terrain.py`. Tests: `test_jump_metrics.py` (unit tests on synthetic step sequences, plus simulator checks of contact, flight and riser detection).

**Definitions.** Edges come from the `ObstacleTerrain` geometry: hurdle front and back faces (x = 2.4 and 2.6 m), the step edge (2.5 m), and both gap lips.
- **Approach speed:** mean forward base velocity while the base is 0.75–0.25 m before the first edge, which is about the last 0.5 m before the front feet reach it. It is also measured on flat, at the same x, as a control.
- **Peak over top:** maximum base height minus the obstacle top (hurdle or step height; 0 for gaps), while the base is within 0.3 m of the obstacle.
- **Flight:** the longest and the total stretch with no robot-terrain contact in that window. A flight counts for `fly%` only if it lasts at least 40 ms (two policy steps). Shorter stretches are contact flicker.
- **Take-off distance:** for each foot, the edge x minus its last contact x before it passes the first edge, averaged per front and per hind pair.
- **Edge touchdowns:** contact onsets within 5 cm (along x) of any edge. Onsets need at least two steps without contact first, so flicker is not double-counted.
- **Riser hits:** debounced onsets of contacts whose normal has |n_z| < 0.5: risers, hurdle sides, gap walls, and box corners.
- **Failure point:** `approach` / `obstacle` / `landing` / `after`, from the furthest base x. The cause is the first match of `gap_fall` (a foot or the base below the running surface in the trench), `riser_hit`, `edge_slip` (any edge touchdown), else the terminal (`fall`, `timeout`, `heading`).

**Smoke run** (best checkpoint, seeds 30000+, 4 episodes per cell; indicative only):

| cell | v_app | peak | fly% | to_F | to_H | edge | riser | main failure |
|---|---|---|---|---|---|---|---|---|
| hurdle L3 | 0.52 | 0.197 | 0 | 0.141 | 0.085 | 8.0 | 15.8 | riser_hit (landing) |
| hurdle L9 | 0.44 | 0.204 | 100 | 0.140 | 0.052 | 18.0 | 16.0 | riser_hit (obstacle) |
| step L9 | 0.42 | 0.201 | 50 | 0.095 | 0.026 | 8.3 | 7.3 | riser_hit (obstacle) |
| gap L6 | 0.17 | 0.246 | 75 | 0.097 | 0.129 | 4.5 | 4.0 | gap_fall (obstacle) |

These numbers already confirm what §19 predicts:
- **The robot slows down at obstacles.** Approach speed falls from 0.57 m/s on flat to 0.42–0.44 at hurdle and step L9, and to 0.11–0.17 at gap L6–L9.
- **There are no real jumps.** The base never rises more than about 0.25 m above the obstacle top, so the policy steps over rather than jumping.
- **Hind feet take off very close to the edge** (3–9 cm) and hit the riser.

Edge and riser counts are high in episodes that get stuck at the obstacle, because the robot keeps stepping into it. Compare them between policies, not as absolute values.

### 21.1 Reference table (seeds 40000+, 40 episodes per cell, levels 0–9, 0.5–0.8 m/s, fixed simulator)

`logs/terrain_validation/phase51_reference`. Pooled crossing rate (95 % Wilson interval) / success rate:

| policy | flat | hurdle | step | gap |
|---|---|---|---|---|
| **hind_L4_s44/650 (best)** | 0.97 / 0.85 | **0.80 [0.76, 0.84] / 0.69** | **0.72 [0.67, 0.76] / 0.59** | **0.27 [0.23, 0.32] / 0.23** |
| spec_hs_s42/500 (its warm start) | 1.00 / 0.90 | 0.65 / 0.54 | 0.66 / 0.59 | 0.03 / 0.03 |
| swing64_cap/300 (11 Nov Gate 4) | 1.00 / 1.00 | 0.21 / 0.17 | 0.26 / 0.23 | 0.13 / 0.12 |
| scan_flat/700 (Phase 4 parent) | 1.00 / 1.00 | 0.04 [0.02, 0.06] / 0.04 | 0.10 / 0.10 | 0.07 / 0.07 |
| zero-residual CPG | 0.55 / 0.45 | 0.01 [0.00, 0.02] / 0.00 | 0.06 / 0.05 | 0.01 / 0.01 |

**Gate 4 holds in the fixed simulator.** The best policy's hurdle interval [0.76, 0.84] lies far above both the zero-residual CPG and the Phase 4 parent. The 11 Nov Gate 4 checkpoint drops to 0.21, against 0.48 measured in the faulty simulator.

Success by level, best policy:

| | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 |
|---|---|---|---|---|---|---|---|---|---|---|
| hurdle | 0.82 | 0.82 | 0.82 | 0.82 | 0.78 | 0.80 | 0.72 | 0.68 | 0.45 | 0.17 |
| step | 0.85 | 0.82 | 0.85 | 0.85 | 0.78 | 0.68 | 0.45 | 0.30 | 0.15 | 0.20 |
| gap | 0.57 | 0.42 | 0.45 | 0.50 | 0.28 | 0.05 | 0.00 | 0.05 | 0.00 | 0.00 |

**Flat route suite** (`logs/waypoint_v2_validation/phase51_flat_check`, seeds 40000+, 40 episodes per course): best policy **0.78** completion (fall 0.03, timeout 0.18) against **0.99** for the Phase 4 parent. **This is a real regression,** almost entirely timeouts.
- To run this suite at all, `eval_waypoint_iter2.py` now appends the constant flat-ground skill input `[1, 0, 0, 0, 0]` for `--skill_obs` checkpoints. That is exactly what the environment produces away from obstacles (test in `test_iter2_tools.py`). Before this change the suite crashed on 184-input checkpoints.

### 21.2 What the jump metrics show (best policy unless stated)

1. **It slows down instead of building speed.** Approach speed is 0.51 m/s on flat (mean command 0.65), and drops with level: hurdle L0→L9 0.52→0.34, step 0.53→0.37, gap 0.50→0.14.
   - The 11 Nov checkpoint and the Phase 4 parent approach at 0.84–1.06 m/s.
   - Terrain training taught the robot to creep up to obstacles. Together with the flat-route timeouts, this makes speed the main bottleneck (Phase-5.4).
2. **There are no jumps.** Peak base height above the obstacle top *falls* with level (hurdle 0.24 → 0.17 m, step 0.25 → 0.22 m), so the body does not rise to meet higher obstacles.
   - `fly%` rises with level (hurdle L9 0.90), but those are short airborne moments while stumbling at the obstacle, not ballistic jumps. Read `fly%` together with `peak`.
3. **Hind feet take off too close to the edge**, 3–10 cm against 9–16 cm for the front feet, and riser hits are the main failure on hurdles and steps (L9: 33/33 hurdle and 32/32 step failures).
4. **Gap failures are falls into the trench at the obstacle** (L6+: 38–40 of 40). The robot walks in at 0.14–0.20 m/s.

**Next.** Phase-5.2 (privileged critic), then Phase-5.3. Given 21.2, Phase-5.4 (run-up speed) is the most important change. Every later arm must also report the flat route suite, because it is the regression check that the best policy fails.

## 22. Revised phase order (20 November)

The §19 order was written before any measurement. The Phase-5.1 reference (§21) changes it in four ways:
1. Speed is the main bottleneck, and it comes from training, not from the hardware.
2. The gait generator already scales stride (`clip(cmd/0.5, 0.6, 2.5)`) and step frequency (3 → 4.5 Hz) with the command.
3. There are no jumps yet.
4. The move to 256 environments needs a new control run anyway.

| new | from §19 | content |
|---|---|---|
| A | 5.2 + scale | New baseline at 256 environments, with and without the privileged critic (warm start s44/650) |
| B | 5.4 (trimmed) | Speed and flat regression: command range tied to obstacle level, flat sprint episodes, speed cap raised by a tracking test, `posture_residual` limited to obstacle episodes |
| C | 5.3 + gap curriculum | Edge penalty and obstacle-zone penalty relief (ramped in); separate arm: gap demotion fix |
| D | 5.6 | Take-off prior with a scheduled fade, after an open-loop search of the motion |
| E | 5.7 (+5.5 only if B fails) | Gait-generator fade in the obstacle zone; frequency and stride actions only if 1.5 m/s is not reachable by command |
| F | 5.8 rewards | Gap rewards (progress past the far lip, peak height) |
| G | 5.9 | Adaptive per-type curriculum |
| H | 5.10 | Gate (30000+ selection, 40000+ confirmation, 50000+ once) |

**Every phase reports the reference table (`eval_terrain.py` with jump metrics) and the flat route suite.** Commands: `run_guide.md` §8.2 onward.

## 23. Segments A–D implemented (20 November)

The code for segments A–D is in (commands: `run_guide.md` §8.2–8.5). Every option is opt-in. The best checkpoint replays bit-identically with all options off, checked on 400 reference episodes (seeds 40000+, all types, levels 3/6/9). There are 156 unit tests.

| segment | flags | tests |
|---|---|---|
| A | `--privileged_critic` (25 critic-only inputs; zero-column warm start) | `test_privileged_critic.py` |
| B | `--level_cmd`, `--sprint`, `--speed_gate`, `--posture_residual_scope` | `test_speed_commands.py` |
| C | `--edge_penalty` + `--penalty_ramp`, `--zone_relief`, `--zone_energy`, `--gap_demote` | `test_zone_rewards.py` |
| D | `--takeoff_prior` (7 parameters), `--prior_fade`, `--prior_types`; `search_takeoff.py` | `test_takeoff_prior.py` |

Measurements made while implementing:
- **Speed** (`speedcheck_cmd*`): the best policy runs 1.03 m/s at a 1.0 command and 1.25 m/s at 1.5, and under-tracks only low commands. Speed alone lowers hurdle L6 success (0.90 → 0.60 at 1.0 m/s).
- **Penalty sizes in the obstacle zone:** joint acceleration (−2.2e-3 per step) and action rate (−1.2e-3) dominate. Torque is −1.8e-4; positive power is 197 W on average.
- **Take-off prior, open loop:** no gain on the untrained policy. The loss is on steps, so in training the prior is restricted to hurdles and gaps (run_guide §8.5).

Run order: A → B → C → D, each warm-starting from the previous winner. I evaluate after each segment.

## 24. Segment A results (20 November)

**Training:** four runs at 256 environments with 24 workers, 800 updates each, warm start from s44/650 (`run_guide.md` §8.2). All four finished cleanly in 16–17 min.
- `a1_A0_base_s42/20261120_190522`, `a1_A0_base_s43/20261120_193822`: baseline.
- `a1_A1_priv_s42/20261120_192136`, `a1_A1_priv_s43/20261120_195442`: `--privileged_critic`.

The privileged critic's value loss over the last 50 updates was 0.34, against 0.51 for the baseline (seed 42).

**Selection** (`logs/terrain_validation/A_select`, seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell): mean obstacle success over the checkpoints after update 0, per run:

| | s42 | s43 |
|---|---|---|
| baseline | 0.46 | 0.39 (0.28 at update 600) |
| privileged critic | 0.46 | 0.46 |

The privileged critic wins on the worse seed: it keeps the policy stable, while the baseline's seed 43 sags in the middle of the run.

**Confirmation** (`logs/terrain_validation/A_confirm`, seeds 40000+, levels 0–9, 40 episodes per cell) and **flat route suite** (`logs/waypoint_v2_validation/A_flat_check`, seeds 40000+, 40 episodes per course). Both at 0.5–0.8 m/s. Obstacle success = mean over hurdle, step and gap; L6–9 = mean success over hurdle and step levels 6–9.

| policy | flat | hurdle | step | gap | obstacle success | L6–9 | route suite |
|---|---|---|---|---|---|---|---|
| s44/650 (previous best) | 0.85 | 0.69 | 0.59 | 0.23 | 0.505 | 0.40 | 0.78 |
| A0 s42/350 | 0.88 | 0.68 | 0.67 | 0.18 | 0.506 | 0.44 | 0.89 |
| A0 s42/750 | 0.85 | 0.65 | 0.74 | 0.09 | 0.492 | 0.54 | 0.86 |
| A0 s43/100 | 0.90 | 0.54 | 0.63 | 0.17 | 0.445 | 0.28 | 0.89 |
| A0 s43/750 | 0.85 | 0.65 | 0.68 | 0.13 | 0.486 | 0.54 | 0.84 |
| A1 s42/250 | 1.00 | 0.75 | 0.77 | 0.28 | **0.600** | 0.48 | **1.00** |
| **A1 s42/400 (winner)** | **1.00** | **0.77** | **0.79** | 0.21 | 0.592 | **0.62** | **0.98** |
| A1 s43/200 | 0.90 | 0.63 | 0.75 | 0.18 | 0.520 | 0.40 | 0.91 |
| A1 s43/300 | 0.88 | 0.67 | 0.72 | 0.19 | 0.525 | 0.50 | 0.84 |

**Winner: `logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt`.** Against s44/650:
- obstacle success 0.505 → 0.592;
- hurdle levels 6–9: 0.72/0.68/0.45/0.17 → 0.78/0.72/0.53/0.28;
- step levels 6–9: 0.45/0.30/0.15/0.20 → 0.85/0.70/0.65/0.42;
- flat route suite 0.78 → 0.98, so the §21.1 regression is gone.

It was chosen over A1 s42/250 for its levels 6–9 (0.62 against 0.48); 250 has slightly better gaps and route suite. Choosing between two candidates on the confirmation seeds adds a small selection bias, and the final gate (segment H) uses the reserved seeds.

**Still unchanged:**
- Approach speed is about 0.5 m/s at hurdle L6 for every policy, and peak base height over the obstacle is 0.17–0.20 m. So there is still no run-up and no jump, which is what segments B–D target.
- Gaps stay at 0.1–0.28 success.

**Next: segment B** (`run_guide.md` §8.3), warm start from the winner, with `--privileged_critic`.

## 25. Segments B–H documentation moved (22 November)

From segment B on, each segment has its own file in `phase_5_plus/` (index: `phase_5_plus/README.md`). Each file covers the code, training, results, problems found and fixes.

State on 22 November:
- **Segment B done for now.** Winner `logs/a1_B0_ctrl_s42/20261121_231249/ckpt_000250.pt`.
- Speed training works for obstacles but makes the policy stall at 0.5 m/s commands. Leading hypothesis: alive reward against a terminal course end (B document, section 8).
- The code for segments E–G (gait-generator fade, gap rewards with a foot-in-trench penalty, adaptive level windows) is merged and tested.
- Next: the B5 low-command fix, then segment C.

## 26. B5 and C results (22 November, afternoon)

Details: `phase_5_plus/B_run_up_speed.md` §10 and `phase_5_plus/C_edge_zone.md`.
- `--success_bootstrap` (value bootstrap at a successful course end) removes most of the slow-command stall: route suite 0.72–0.91, against 0.17–0.61 without it. It gives the best obstacle policies so far: B5 s42/750 reaches 0.710 at level-tied commands and levels 6–9 at 0.74.
- Residual timeouts keep every speed policy below the 0.95 route requirement.
- Segment C (edge penalty, zone relief and energy, gap demotion), run on top of B5: no reliable gain. C3 gives the best single checkpoint (standard obstacle 0.652).
- The peak base height over obstacles is unchanged at 0.17–0.21 m: no jumps yet.
- Next: close the residual slow-command gap, then segment D.

## 27. Slow-command fix, segments D and E (22 November, evening)

Details: `phase_5_plus/B_run_up_speed.md` §11, `D_takeoff_prior.md` §3–6, `E_cpg_fade.md`.
- **Slow-command stall solved.** The policy dawdled at the bottom of its training range (0.5 m/s), most of all on weak-motor robots. Training down to 0.4 m/s plus a command-scaled alive reward brings the route suite to 1.00 on the 40000+ seeds.
- **New best policy: D1 s43/700** (obstacle 0.792 against 0.575 for the A winner; hurdle 0.93, step 0.96, gap 0.49; route 1.00).
- The take-off prior itself did not help at the arm level. A gait-generator fade of 0.6 collapses; 0.3 trains.
- No jumps yet. Gaps are limited by foot placement.
- Next: segment F screening (gap terms, deeper fade).

## 28. F screening and skill switch (22 November, night)

Details: `phase_5_plus/F_gaps.md` §3–7.
- **F screening** (400-update fine-tunes): the gap terms are tied with plain continued training. Continued training starts to solve 32–40 cm gaps. A 0.5 fade breaks the policy.
- **Skill switch** (`a1_parkour_mujoco/switch_policy.py`): BEST (D1 s43/700) everywhere, except WIDE (S1 s42/200) inside zones of gaps of 20 cm and up. Best overall:
  - BEST's hurdles, steps and narrow gaps, and route suite 1.00;
  - gaps at 1.6 m/s: 0.72 / 0.82 / 0.55 / 0.42 at levels 6–9, against 0.68 / 0.40 / 0.23 / 0.20 for BEST.
  - File: `logs/a1_SW_best_wide20/spec/best_wide20.switch.json`.
- WIDE's trailing hind foot hits the far lip (5.6–6.0 riser hits per gap episode against 3.8–4.4 for BEST).

