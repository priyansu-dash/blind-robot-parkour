# Phase 5: obstacle terrain and level curriculum

**Date:** 9 November 2026. **Status:** terrain and curriculum ported and tested; baselines measured; **no terrain policy trained yet**. Commands: [run_guide.md](../run_guide.md) §7.

## 1. Source

The terrain and curriculum come from the team's `ppo` branch (`src/envs/quadruped_env.py`, `assets/scenes/parkour_*.xml`, last commit 23 October), which follows the Extreme Parkour terrain generator (Cheng et al., ICRA 2024). That branch reports a 10 cm gap crossed in 3/5 runs and no jumping after mixed training; its 21–23 October fixes were never followed by a training result. Its lessons that carry over:

- Start obstacles at stride height or width (2–5 cm), and widen or raise them with a curriculum.
- Do not end episodes on body contact with an obstacle; penalize it instead, so the robot can scramble.
- Training gaps alone is an exploration trap, because a failed attempt ends the episode. Mix gaps with hurdles and steps, where the floor is solid.
- Reward that can be collected while standing still (their yaw term, our alive term) produces a "stop before the obstacle" optimum.

## 2. What was ported

| Item | `ppo` branch | Here |
|---|---|---|
| Terrain types | flat, hurdle, step, gap | same |
| Sizes per level 0 → 9 | hurdle 3 → 20 cm, step 2 → 20 cm, gap 5 → 40 cm | same formulas (`TerrainConfig`) |
| Obstacle position | hurdle 2.40–2.60 m, step and gap from 2.50 m, 2.5 m runway | same (`obstacle_x = 2.5`) |
| Level rule | up if the base passed 3.2 m; down if it stayed below 2.3 m | same, per obstacle type |
| Type assignment | fixed per environment (env i gets type i mod 4) | sampled per episode by weight (default 0.25 each); each environment keeps a level per type |
| Pit | 0.5 m deep | same |
| Course | 18 m, goals at 1.8, 3.2, 6, 10, 14, 18 m | goals at 1.8, 3.2, 5.5 m, so a course fits the 20 s episode at 0.5 m/s; flat episodes keep the random routes |
| Terrain sensing | analytic height lookup | the Phase 4 ray-cast scan, unchanged (same 12 × 11 grid and formula) |

Implementation: `a1_parkour_mujoco/terrain.py` (geometry, level rule), `TerrainConfig` in `config.py`, and hooks in `env.py` that only run with `terrain.enabled`. The robot XML's floor plane is lowered to the pit depth, and runway, landing and hurdle boxes are added. Changing terrain only moves boxes, so MuJoCo's bounding volumes stay valid. An analytic `surface_height(x)` matches ray casts exactly at every level of every type (tested).

**Not ported (reward and observation changes, deferred to the reward stage):** zero orientation penalty and halved vertical-velocity penalty past the approach, `feet_edge` (from level 4) and `feet_stumble` penalties, collision penalty without termination on trunk contact, gating the yaw reward by forward progress, the anti-stall termination (below 0.15 m/s for 1 s before the obstacle), the four-value trot clock, foot-contact observations, and their pit-depth fall rule (base below −0.15 m). The observation is unchanged (179 inputs with the scan), so Phase 4 checkpoints warm-start directly.

## 3. Changes needed for terrain to be correct

Two existing terms measured height from the world origin, which is wrong on raised terrain. With terrain enabled only:

- **Base-height reward** uses height above the running surface under the base (a gap counts as surface level). Without this, standing on a 20 cm step was penalized as standing 20 cm too high.
- **Fall check** additionally fails when the base is less than `height_min` (0.15 m) above the lowest surface from 0.45 m behind to 0.25 m ahead of the base. The absolute check still applies, so falling into a gap is a fall. A narrower window (±0.25 m) turned 10 of 20 step-climbing attempts into false falls, because the rear feet are still on the low ground; it was widened before any training.

With terrain disabled, behaviour is unchanged: the Phase 3 and Phase 4 confirmation results reproduce exactly, and all earlier tests pass.

## 4. Baseline before terrain training (seeds 30000+, 20 episodes per cell, 0.5–0.8 m/s)

Cross = base got past the landing point (3.2 m). Success = all three goals. Format: cross / success.

| Policy | flat | hurdle L0 (3 cm) | hurdle L3 | hurdle L9 (20 cm) | step L0 (2 cm) | step L3 | step L9 | gap L0 (5 cm) | gap L3 | gap L9 (40 cm) |
|---|---|---|---|---|---|---|---|---|---|---|
| Phase 4 scan `@700` | 1.00 / 1.00 | 0.45 / 0.45 | 0.05 | 0.05 | 0.95 / 0.95 | 0.00 | 0.00 | 0.50 / 0.50 | 0.10 | 0.00 |
| Phase 3 `@1400` (no scan) | 0.95 / 0.95 | 0.40 / 0.40 | 0.05 | 0.00 | 0.80 / 0.80 | 0.00 | 0.00 | 0.60 / 0.60 | 0.00 | 0.00 |
| Zero-residual gait | 0.60 / 0.35 | 0.00 | 0.00 | 0.00 | 0.20 / 0.05 | 0.00 | 0.00 | 0.10 / 0.10 | 0.05 | 0.00 |

How the flat-ground policies fail: on hurdles they **time out stuck at the obstacle** (median furthest point 2.9 m at 3 cm, 2.4 m at 20 cm); on steps from level 3 they time out in front of the step; on gaps from level 3 they **fall in** (17–20 of 20). They have never seen terrain, so the scan's zero-initialized weights are still close to zero. Artifacts: `logs/terrain_validation/baseline_seed30000/`.

## 5. Validation plan

1. Train from the Phase 4 scan checkpoint with `--terrain` (three seeds; run_guide §7).
2. Select on seeds 30000+ by mean crossing rate over hurdle, step and gap at levels 0, 3, 6, 9.
3. Confirm on seeds 40000+ (40 episodes per cell) next to the parent and the zero-residual gait. **Plan Gate 4:** cross a simple obstacle more often than the untrained baseline; the claim needs non-overlapping Wilson intervals at the reported level.
4. Check flat navigation did not regress: the Phase 3 route suite on seeds 40000+ under 0.5–0.8 m/s, against the parent's 0.99.

## 6. Known limitations

- Terrain levels live in the environment workers and are not saved in checkpoints. `--resume` restarts every type at `--terrain_initial_level`.
- Courses are straight along +x and obstacles span the full width, so obstacle episodes do not exercise steering; flat episodes keep the random routes for that.
- The reward is unchanged apart from §3. The flat-ground reward pays for survival (alive 3.0 per second) and caps progress at the commanded speed (waypoint_iter2.md §5.3), which matches the "stop before the obstacle" failure the `ppo` branch reported. Expect timeouts at obstacles to be the main failure; this is the starting point for the reward session.

## 7. Terrain reward t1 (11 November 2026)

**What changed, in one line:** an opt-in reward and termination layer for obstacle episodes (`train.py --terrain_reward`, `TerrainConfig.shaping`). The network, the observation (179 inputs), PPO and the curriculum are unchanged.

### 7.1 Why the flat-ground reward cannot learn obstacles

The baseline in §4 shows the failure: policies **stop in front of hurdles and steps and time out**. The reward explains it. Per policy step (dt = 0.02 s), the v1 reward pays

| Behaviour | alive | yaw | progress (`tracking_goal_vel`) | per step |
|---|---|---|---|---|
| standing still facing the goal | 3.0 × dt | 0.5 × dt | 0 | **0.070** |
| walking at 0.65 m/s | 3.0 × dt | 0.5 × dt | 1.5 × 0.65 × dt | 0.090 |

`only_positive_rewards` clips every step at 0, so posture and collision penalties can never make standing worse than zero. With γ = 0.99, the discounted value of standing in front of an obstacle forever is 0.070 / (1 − γ) = **+7.0**. A failed attempt (fall) is worth **−10**. So for a policy that does not yet know how to cross, stopping is the optimal choice, and exploration near the obstacle is punished. The `ppo` branch reported the same "stop before the obstacle" optimum.

### 7.2 The four changes

All four act **only in obstacle episodes** (`hurdle`, `step`, `gap`). Flat episodes, and every run without `--terrain_reward`, are bit-identical to before (tested).

| # | Change | Definition | Default | Reason |
|---|---|---|---|---|
| 1 | **Anti-stall termination** | Before the landing point (x < 3.2 m), the episode ends as a failure, with the same −10 as a fall, when the furthest x reached has advanced less than `stall_min_progress` = 0.15 m over the last `stall_window_s` = 1.5 s. | on | Removes the +7.0 "stand forever" option. Standing now ends in 1.5 s with −10 (discounted value ≈ **−1.0**), so trying to cross is never worse than stalling. |
| 2 | **Crossing bonus** | +`cross_bonus` = 5.0, once per episode, when the base first passes the landing point (3.2 m). Added after the positive-reward clip, like the waypoint bonuses. | 5.0 | A direct signal for the event we measure. 1 s ahead it is worth 5 × 0.99⁵⁰ ≈ 3.0, about 35 steps of walking reward. |
| 3 | **Relaxed posture in the obstacle zone** | For 1.9 m ≤ x ≤ 3.2 m (`zone_before` = 0.6 m before the obstacle to the landing point), the orientation penalty is multiplied by 0 and the vertical-velocity penalty by 0.5. | 0.0 / 0.5 | Climbing and clearing need pitch and vertical speed. Extreme Parkour sets the orientation penalty to zero on parkour terrain. |
| 4 | **`feet_stumble`** | −1.0 per second while any foot pushes on terrain with horizontal force > 4 × vertical force (the foot is hitting a vertical face). Uses `mj_contactForce`, summed over each foot's terrain contacts. | −1.0 | Extreme Parkour's term. It teaches the policy to lift its feet over hurdle and step faces instead of kicking them. |

Evaluation (`eval_terrain.py`) turns the stall termination **off**, so every policy, including the parent and the zero-residual gait, is scored to the full 20 s time limit with the same rules. The other three terms only change rewards, not dynamics, so they do not affect deterministic evaluation.

Outcomes now include `stall`. Training logs have new columns: `nav_stall_rate`, `rew_feet_stumble`, `rew_cross_bonus` and `rew_stall`.

### 7.3 What was considered and not changed

- **Architecture.** Not changed. The 132 scan inputs already reach both actor and critic through the widened first layer (zero-initialized, so training starts exactly at the parent's behaviour). The residual action range (clip 4.8 × 0.25 rad = 1.2 rad per joint) is enough to lift feet over 20 cm. The baseline failure is explained by the reward (§7.1), not by capacity, and the A/B below changes only the reward. Revisit if a trained policy plateaus with the reward fixed.
- **Alive weight.** Not lowered. Lowering it destabilized flat navigation in Phase 3 (the v2 reward, `waypoint_iter2.md`). The stall rule removes the problem only where it occurs.
- **Collision termination.** Body contact with an obstacle already does not end the episode (only height, roll and pitch do). The collision penalty stays as it is.
- **Not ported yet** (candidates for Phase 6): `feet_edge`, yaw reward gated by progress, the four-value trot clock, foot-contact observations.

### 7.4 Known limits of the stall rule

- It uses the furthest x reached, so backing up to retry does not count as progress. A retry must re-advance within 1.5 s.
- 0.15 m in 1.5 s is a mean of 0.1 m/s. The slowest command (0.5 m/s) covers 0.75 m in that time, a 5× margin for ordinary walking.

### 7.5 Tests

`test_terrain_reward.py` (8 tests):
- Shaping off is identical to the unshaped environment, even with changed shaping parameters.
- Flat episodes are unaffected.
- A gait stuck at a 20 cm hurdle ends as `stall` with −10, and runs on when the rule is disabled.
- Steady walking never stalls, and nothing stalls after crossing.
- The crossing bonus is paid exactly once.
- Orientation is zeroed only inside the zone.
- `feet_stumble` fires against a hurdle face and never on flat ground.

The earlier 78 tests and `test_audit_fixes.py` still pass.

### 7.6 Results

Initial 16-environment runs degraded the parent policy because of high update noise and the anti-stall termination collapsing training. Combining `--num_envs 64`, `--std_cap 1.0 0.5 1000`, `--swing_boost`, and `--terrain_reward --no_stall_terminate` (`a1_terrain_swing64_cap_s42/ckpt_000300.pt`) **passes Phase 5 Gate 4 per cell (Hurdle L0, L3, L6; Step L0) and pooled (0.483 vs 0.308 for `parent_swing.pt` and 0.100 for the Phase 4 parent)** on confirmation seeds `40000+`, while retaining **0.93** on the Phase 3 flat route suite. Full results, diagnosis and commands: [phase5_handoff.md](phase5_handoff.md).

## 8. Note added 12 November: simulator fix

The results in this document were measured before a contact bug was fixed. MuJoCo's static midphase volumes did not follow the moved terrain boxes, so feet sank into raised steps and hurdles, and a 2 mm runway/landing seam trapped hind feet. `ObstacleTerrain` now disables the midphase and slides the runway under the landing box when there is no gap. Baselines here should be re-run before they are compared with later results. Details: [phase5_handoff.md](phase5_handoff.md) §12 and §14.1.
