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

**Not ported (reward and observation changes, for the reward session):** zero orientation penalty and halved vertical-velocity penalty past the approach, `feet_edge` (from level 4) and `feet_stumble` penalties, collision penalty without termination on trunk contact, gating the yaw reward by forward progress, the anti-stall termination (below 0.15 m/s for 1 s before the obstacle), the four-value trot clock, foot-contact observations, and their pit-depth fall rule (base below −0.15 m). The observation is unchanged (179 inputs with the scan), so Phase 4 checkpoints warm-start directly.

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
