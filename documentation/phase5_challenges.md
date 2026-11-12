# Phase 5: challenges and how they were solved (11–13 November 2026)

This document summarizes the Phase 5 obstacle work as a sequence of problems, what caused each, how it was diagnosed, and what fixed it. It covers the hurdle, step and gap terrain on the A1 residual-PPO teacher policy. Every result quoted is a noise-free evaluation with `eval_terrain.py` on held-out seeds, 0.5–0.8 m/s commands (the Phase 3 specification). Full detail, tables and commands are in [phase5_handoff.md](phase5_handoff.md) (§10–18) and [run_guide.md](../run_guide.md) §7.

## Final state

**Best policy:** `logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt`, with 184 inputs: proprioception, the height scan and a 5-value obstacle-skill input. It is in the checkpoint archive `a1_parkour_checkpoints_2026-11-13.zip`.

Success rate, selection seeds 30000+, 10 episodes per cell:

| | L0 | L3 | L5 | L6 | L9 |
|---|---|---|---|---|---|
| hurdle (3 → 20 cm) | 1.0 | 0.9 | 0.9 | **1.0** | 0.1 |
| step (2 → 20 cm) | 1.0 | 0.9 | 0.9 | 0.5 | 0.2 |
| gap (5 → 40 cm) | 0.5 | 0.6 | 0.1 | 0.0 | 0.0 |

Flat-course success is 1.0. On flat ground the robot walks upright: roll 0.017 rad, base height 0.262 m against a 0.26 m target, and symmetric hips.

This checkpoint was selected from 51 candidates and still needs confirmation on seeds 40000+ (command in [run_guide.md](../run_guide.md) §7.5 and in handoff §18).

**Videos** (local, `media/`, git-ignored and shared separately): `phase5_hurdle_L6.mp4`, `phase5_step_L5.mp4`, `phase5_gap_L3.mp4`, `phase5_gap_L4.mp4`, `phase5_flat_L0.mp4`. All are from the best policy at seed 0, and all five episodes reach the final goal.

How results progressed (pooled success or crossing on hurdle and step L3–L6, approximate):

| stage | hurdle L6 | step L6 | note |
|---|---|---|---|
| Phase 4 parent (flat-trained) | 0.00 | 0.00 | before terrain training |
| Gate 4 checkpoint, 11 Nov | 0.30 | — | measured in the faulty simulator (challenge 1) |
| + simulator fix, per-leg swing (12 Nov) | 0.33 | 0.08 | no retraining |
| + retraining in the fixed simulator | 0.6 | 0.2 | |
| + posture reward | 0.5 | 0.7 | |
| + front-leg brace, skill input | 0.5 | 0.6 | descent falls much reduced |
| + hind lift, roll and hip symmetry, level-4 start | **1.0** | 0.5 | current best |

## Challenge 1: feet passed through raised obstacles (simulator bug)

- **Symptom.** On steps and hurdles the robot looked as if it walked *into* the obstacle. Hind legs became wedged and episodes timed out.
- **Diagnosis.** A robot dropped onto an 8 cm step had **zero** contacts with it; its feet settled 4–6 cm inside the box.
  - MuJoCo builds a static bounding-volume tree for world geometry at compile time. The terrain boxes were compiled with their tops at or below z = 0, then moved at run time by writing `model.geom_pos`.
  - The tree was never updated, so the midphase culled every foot-to-obstacle pair above z = 0.
- **Fix.** `ObstacleTerrain` disables the midphase (`mjDSBL_MIDPHASE`). With three terrain boxes the cost is negligible. After the fix the feet rest on the step top, with 12 contacts.
- **Second bug in the same place.** The runway and landing boxes met in a 2 mm vertical seam at x = 2.5 m. A hind foot that slipped into it was clamped between two side faces, with no upward support. Without a gap, the runway now extends 1 m under the landing box.
- **Consequence.** Every Phase 5 result before 12 November, including Gate 4, was measured in the faulty simulator and must be re-confirmed. Regression tests: `test_terrain_contact.py`.

## Challenge 2: one swing height for all four legs

- **Symptom.** The front legs kept high-stepping on top of a step, while the hind legs, 0.37 m behind, hit the riser.
- **Cause.** The gait generator computed one obstacle lift from the trunk position and applied it to all legs.
- **Fix** (`--swing_per_leg`).
  - Each leg gets its own lift from the terrain profile 0.35 m ahead of its own foot.
  - The swing is reshaped so the calf folds early (lift first) and the thigh reaches late (place the foot beyond the edge). Both extra terms are zero at lift-off and touchdown, so the joint targets stay continuous.
- **Result, without retraining.** Step L3 success 0.33 → 0.83, hurdle L3 0.17 → 0.42.

## Challenge 3: training made the policy worse while the curriculum level rose

- **Symptom.** Training-time curriculum levels kept climbing, but noise-free evaluation of later checkpoints got worse.
  - At update 1300 the robot leaned 0.31 rad (18°) to the left and walked at 0.30 m/s against a 0.64 m/s command.
  - The best checkpoints were early ones, around update 100–300.
- **Causes.**
  1. Training-time levels are measured with exploration noise and do not track the deterministic policy.
  2. Fine-tuning drifts away from the warm start.
  3. Posture was barely penalized: the orientation weight was −1, the obstacle zone scaled it to 0, and the `only_positive_rewards` clip often removed every penalty.
- **Fixes.**
  - Always select checkpoints with `eval_terrain.py` every 50 updates; never by training levels.
  - Shorter runs (800 updates) warm-started from the best checkpoint.
  - Smaller PPO steps (`--desired_kl 0.005`).
  - A posture reward whose terms are added after the clip (`--posture_reward`, challenge 5).

## Challenge 4: tripping forward when coming down off a hurdle

- **Symptom.** The robot climbed the hurdle with its front legs and descended smoothly, then pitched over forward while the hind legs crossed.
  - All hurdle falls ended at base x = 3.0–3.35 m with pitch +1.1 to +1.55 rad.
  - In the eval tables, hurdle crossing was far above success (L3 0.50 vs 0.25).
- **Causes.** The pitch penalty was switched off inside the obstacle zone. The front legs kept trotting, so only one front foot supported the body while the hind legs lifted.
- **Fix.**
  - `--front_brace 0.2`, hurdles only: while a hind leg lifts over the hurdle and both front feet are past it, the front legs stop trotting and hold a braced stance with the feet 0.2 rad forward. The robot stands on both front feet and one hind foot while the other hind foot clears.
  - An in-zone pitch penalty, with the first 0.25 rad free so climbing is not discouraged (`--posture_v2`).
- **Result.** On the bare gait, falls at hurdle L6 dropped from 0.44 to 0.25. After training with the brace, hurdle success came close to hurdle crossing (0.58 vs 0.66).
- **Why hurdles only.** On steps, an untrained policy with the brace scored lower.

## Challenge 5: lean to the left, splayed hind legs and a crouched gait

- **Symptom.** A persistent small lean to the left, odd-looking hind legs and bent knees.
- **Diagnosis** (mean joint deviation on flat ground).
  - The front hips were asymmetric (+0.28 vs −0.06 rad), which produces the lean.
  - The hind hips were splayed (+0.30 / −0.33).
  - The base height was 0.214 m against a 0.26 m target.
  - No reward term covered hip abduction, and the height penalty sat under the clip.
- **Fix** (`--posture_v2`, `--hip_sym`, `--posture_roll`).
  - A hip-abduction penalty.
  - A left/right symmetry penalty, `(dL + dR)^2` per pair. It is zero for a mirrored splay and positive for a lean.
  - A body-height penalty outside the zone.
  - A roll penalty raised to −20.
- **Result.** Roll 0.017 rad, height 0.262 m, symmetric hip pairs.

## Challenge 6: hind legs hitting the hurdle and step while climbing

- **Symptom.** After the front legs crossed, a hind leg (mostly the left, on the leaning side) hit the obstacle. The robot stalled, or at L6 rolled forward or sideways.
- **Diagnosis.**
  - Hind calf and thigh obstacle contacts were 100–400 per episode, against 3–5 for the front legs.
  - At high levels the hind calf target already exceeded the joint limit (−3.8 rad commanded against a −2.70 rad limit), so extra calf fold could not add clearance.
- **Options tested on the trained policy before retraining** (handoff §17.2):
  - A stronger hind lift (`rear_lift_scale 1.4`): hurdle L6 success 0.35 → 0.55, hind contacts 113 → 88.
  - Raising the knee with extra thigh flexion *doubled* the hind contacts, because it drives the knee into the obstacle face. Rejected.
- **Fix.** `--rear_lift_scale 1.4`, a hind-clearance reward of 1.0 inside the obstacle zone, and calf contacts counted in the stumble penalty (`--stumble_calf`).
- **Result.** Hurdle L6 success **1.0** (from 0.4 for the warm start). Step L6 is 0.5, against 0.9 for the warm start with the old gait; see the open problems.

## Challenge 7: the curriculum looked stuck below level 1

- **Symptom.** Early in a run the levels stayed below 1, even though the cross rate was 0.92–1.0.
- **Cause.** Levels reset to 0 at the start of every run (they are not stored in checkpoints), and an environment can be promoted only once per finished episode of that type.
  - With 24 steps per update and about 560-step episodes, each environment plays a given obstacle type about once every 78 updates.
  - Reaching level 6 therefore took about 470 of the 800 updates.
- **Fix.** `--terrain_initial_level 4`. Training then reached hurdle levels 6.5–7.5 and step levels 6.3–6.6, the highest of any run.

## Challenge 8: obstacle type had to be inferred from the height map

- **Idea.** Give the teacher an explicit "which skill" signal, as privileged teacher policies do.
- **Fix** (`--skill_obs`). Five extra inputs: a one-hot [walk, climb, jump] that is active only near an obstacle, the distance to the edge, and the obstacle size.
  - Warm starts widen the network with zero weights, so the policy starts out unchanged.
- **Result.** In the brace run, the skill-input arm produced the best checkpoints. A deployable student policy would have to infer these inputs from the scan.

## Challenge 9: gaps (not solved)

- **Tried and rejected** (handoff §14.3):
  - A scripted jump in the gait generator: crouch, thrust, flight; then a two-stage front-reach and hind-spring version with exact leg inverse kinematics. It drove the trunk upward or backward, raised falls to as much as 0.75 and crossed nothing.
  - A longer stride over the gap: no effect.
- **Specialist test** (handoff §16.4). Training without gaps did not improve hurdles and steps once seed variance was accounted for, so there is no evidence that gaps interfere and all obstacles are trained together.
- **Current gap success:** 0.5–0.6 at L0/L3, 0.1 at L5, 0 from L6.
- **Next options:** a closed-loop jump controller, a gap-only curriculum, or a larger residual range in the gap zone.

## Open problems

1. **Confirmation.** Confirm the best checkpoint on seeds 40000+ against the warm start and baselines, all re-run in the fixed simulator. This replaces the 11 November Gate 4 claim.
2. **Step L6.** Step L6 is 0.5. If the stronger hind lift is responsible, restrict it to hurdles, as was done for the brace.
3. **Gaps from level 5 up,** and every obstacle type at level 9.

## Replication

1. Unzip `a1_parkour_checkpoints_2026-11-13.zip` in the project root. The archive keeps the `logs/...` paths.
2. Use the `drone_env` Python environment.
3. Tests: `python -m unittest test_routes test_waypoints test_waypoint_viewer test_height_scan test_iter2_tools test_terrain test_terrain_reward test_terrain_contact` (103 tests) and `python test_audit_fixes.py`.
4. Watch the best policy:
   `python viz_height_scan.py --checkpoint logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt --course hurdle --level 6 --swing_per_leg`
   - Use `--course step|gap|flat`, `--level 0..9`, `--seed N`, or `--record out.mp4`.
5. Reproduce the training chain with `run_guide.md` §7.1 → §7.2 → §7.3 → §7.4 → §7.5. The final run's command, with `--terrain_initial_level 4`, is in handoff §18.
6. **Running parallel rollout scripts:** call `torch.set_num_threads(1)` and set `OMP_NUM_THREADS=1` in each worker. Otherwise many workers on one machine slow each other down severely.
