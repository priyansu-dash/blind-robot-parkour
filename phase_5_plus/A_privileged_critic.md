# Segment A: privileged critic and a 256-environment baseline

**Status:** done (20 November). Winner: `logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt`.

## 1. Goal

The Phase-5.1 reference (handoff §21) gave two starting facts:
- the best policy (`a1_hind_L4_s44/.../ckpt_000650.pt`, "s44/650") crosses obstacles, but never jumps;
- its flat route suite completion had dropped to 0.78 (the Phase 4 parent scored 0.99).

Moving to 256 environments over 24 worker processes needed a new control run anyway. Segment A pairs that control run with the cheapest change that helps every later segment: a critic that sees more than the actor (asymmetric actor-critic, Pinto et al. 2018).

Whether a crossing succeeds depends on the distance to the edge, the true speed and the obstacle size. The actor only sees these indirectly (height scan, joint states). A critic that sees them directly should produce less noisy advantage estimates.

## 2. Code (commit `730bc35`)

| file | change |
|---|---|
| `a1_parkour_mujoco/env.py` | `critic_extra()`: 25 values for the critic only (no random draws, no side effects) |
| `a1_parkour_mujoco/vec_env.py` | carries `last_critic_extra` from every worker, plus `terminal_critic_extra` for bootstrapping at timeouts |
| `storage.py`, `ppo.py` | separate critic observations in the rollout buffer and in the value loss |
| `policy.py` | `ActorCritic(critic_obs_dim=...)`; `widen_input_state_dict` widens the critic's first layer as well |
| `runner.py` | `_critic_obs()`; runtime-settings hook (`runtime_values` → `env.set_runtime`) reused by segments B–G |
| `train.py` | `--privileged_critic` |
| `terrain.py` | `edges()` and `obstacle_top()`, shared with `jump_metrics.py` |
| `test_privileged_critic.py` | tests |

**Critic inputs** (`env.critic_extra`):

| index | value |
|---|---|
| 0–3 | terrain type one-hot (flat, hurdle, step, gap) |
| 4 | obstacle size / 0.4 m |
| 5, 6 | first and last edge x minus base x, clipped to [−1, 2] m |
| 7 | curriculum level / 9 |
| 8–10 | base linear velocity in the body frame |
| 11 | base height above the running surface − 0.26 m |
| 12–15 | foot contacts |
| 16–19 | foot edge mask (contact within 5 cm of an edge) |
| 20–22 | friction, trunk mass offset, motor strength |
| 23, 24 | take-off prior weight and phase (segment D; 0 when off) |

**Warm start without a jump in the value function.** The checkpoint's critic has 184 inputs and the new one has 209. `widen_input_state_dict` copies the old columns and sets the 25 new ones to zero, so at update 0 the value function is exactly the parent's. The test checks this on recorded observations. The actor is unchanged.

**Loading by evaluators.** `policy_config.critic_obs_dim` is stored in the checkpoint, so every evaluator loads these checkpoints without changes. Evaluation never calls the critic.

**Cost:** about 4 % per update.

## 3. Training

Four runs, each 800 updates at 256 environments / 24 workers (about 1.25 s per update, 16–17 min per run), warm start from s44/650. Commands: `run_guide.md` §8.2.

| run | flags |
|---|---|
| `a1_A0_base_s42/20261120_190522`, `a1_A0_base_s43/20261120_193822` | baseline |
| `a1_A1_priv_s42/20261120_192136`, `a1_A1_priv_s43/20261120_195442` | `--privileged_critic` |

Value loss over the last 50 updates (seed 42): 0.34 with the privileged critic, 0.51 without.

## 4. Results

**Selection** (seeds 30000+, every 50th checkpoint, levels 0/3/5/6/8/9, 10 episodes per cell; `logs/terrain_validation/A_select`). Mean obstacle success over all checkpoints after update 0:

| | s42 | s43 |
|---|---|---|
| baseline | 0.46 | 0.39 |
| privileged critic | 0.46 | 0.45 |

The privileged critic wins on the worse seed: the baseline's seed 43 sags in the middle of the run (0.28 at update 600), while the privileged critic stays stable.

**Confirmation** (seeds 40000+, levels 0–9, 40 episodes per cell, commands 0.5–0.8 m/s; `logs/terrain_validation/A_confirm`) and the **flat route suite** (seeds 40000+, 16 courses × 40 episodes; `logs/waypoint_v2_validation/A_flat_check`).

Column definitions used in every segment file:
- **obstacle**: mean success over hurdle, step and gap.
- **L6–9**: mean success over hurdle and step levels 6–9.
- **route**: flat route suite completion.
- **v_app H6, peak H6, flight H6**: at hurdle L6, the approach speed over the last 0.5 m, the peak base height over the obstacle top [m], and the fraction of episodes with a phase where all four feet are off the ground.

The table is made by `phase_5_plus/scripts/summarize.py`.

| policy | flat | hurdle | step | gap | obstacle | L6–9 | route | v_app H6 | peak H6 | flight H6 |
|---|---|---|---|---|---|---|---|---|---|---|
| s44/650 (previous best) | 0.85 | 0.69 | 0.59 | 0.23 | 0.505 | 0.39 | 0.78 | 0.45 | 0.19 | 0.68 |
| A0 s42/350 | 0.88 | 0.68 | 0.67 | 0.18 | 0.506 | 0.44 | 0.89 | 0.51 | 0.19 | 0.60 |
| A0 s42/750 | 0.85 | 0.65 | 0.74 | 0.09 | 0.492 | 0.54 | 0.86 | 0.45 | 0.20 | 0.68 |
| A0 s43/100 | 0.90 | 0.54 | 0.63 | 0.17 | 0.445 | 0.28 | 0.89 | 0.54 | 0.20 | 0.68 |
| A0 s43/750 | 0.85 | 0.65 | 0.68 | 0.13 | 0.486 | 0.54 | 0.84 | 0.53 | 0.19 | 0.80 |
| A1 s42/250 | 1.00 | 0.75 | 0.77 | 0.28 | 0.600 | 0.48 | 1.00 | 0.51 | 0.19 | 0.65 |
| **A1 s42/400 (winner)** | **1.00** | **0.77** | **0.79** | 0.21 | 0.592 | **0.62** | **0.98** | 0.53 | 0.19 | 0.68 |
| A1 s43/200 | 0.90 | 0.63 | 0.75 | 0.18 | 0.520 | 0.40 | 0.91 | 0.54 | 0.20 | 0.60 |
| A1 s43/300 | 0.88 | 0.67 | 0.72 | 0.19 | 0.525 | 0.51 | 0.84 | 0.49 | 0.19 | 0.72 |

Compared with s44/650, the winner improves:
- obstacle success: 0.505 → 0.592;
- hurdle levels 6–9: 0.72/0.68/0.45/0.17 → 0.78/0.72/0.53/0.28;
- step levels 6–9: 0.45/0.30/0.15/0.20 → 0.85/0.70/0.65/0.42;
- flat route suite: 0.78 → 0.98, so the Phase-5.1 regression is gone.

s42/400 was chosen over s42/250 for its levels 6–9 (0.62 vs 0.48); 250 has slightly better gaps and route suite. Choosing between two candidates on the confirmation seeds adds a small selection bias. The final gate (segment H) uses the reserved seeds 50000+.

## 5. Problems found

| problem | evidence | handled in |
|---|---|---|
| No run-up: approach speed at hurdle L6 is about 0.5 m/s for every policy | `v_app H6` column | segment B |
| No jump: peak base height over the obstacle top stays at 0.19–0.20 m. The "flight" rate of 0.6–0.8 is short double-support gaps of a fast trot, not a take-off | `peak H6`; `flight_max_s` in `episodes.csv` | segments C–E |
| Gaps stay at 0.1–0.28 success | `gap` column | segments C (gap demotion) and F |
| The baseline's seed 43 sagged mid-run | selection table | fixed by the privileged critic (kept in all later segments) |

No code fix was needed in segment A. The privileged critic is kept on (`--privileged_critic`) in every later segment.
