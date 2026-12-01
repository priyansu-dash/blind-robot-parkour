# Documentation — Extreme Parkour MuJoCo

## Current status — final (23 November 2026)

**Final policy:** `logs/a1_K1_hind5/20261123_173024/ckpt_001000.pt` (184 inputs). Final gate on reserved seeds 50000+ (now spent): obstacle success **0.938**, levels 6–9 **0.96**, flat route suite **1.00** at 0.5–0.8 m/s commands; **0.971** at 1.6 m/s. See [../phase_5_plus/H_gate.md](../phase_5_plus/H_gate.md) and [../phase_5_plus/README.md](../phase_5_plus/README.md) for segments A–H (privileged critic, run-up speed, success bootstrap, adaptive levels, gap terms, hind-leg scrape fix). The policy crosses hurdles, steps and gaps by stepping; no ballistic jump emerged (peak base rise about 0.21 m). Phase 3 still holds under 0.5–0.8 m/s only; later training with `--cmd_range 0.4 0.8 --alive_cmd_ref 0.8` restored route completion at 0.4–0.8 m/s commands (1.00 on 40000+).

## Status — 9 November 2026

**Phase 3 iteration 2** passed the navigation gate on reserved seeds **under a reduced speed specification of 0.5–0.8 m/s**: 0.970 on the original course and 0.970 on the route suite, with 0.960 and 0.972 under observation noise and pushes. The original 0.4–0.8 m/s task is not solved (0.88 on development seeds). See [waypoint_iter2.md](waypoint_iter2.md) §5.2. Two training bugs were found and fixed:
1. Calf end-cap ground contact was being penalized as a body collision, which made it the dominant reward term in every run, iteration 1 included.
2. The learned action noise never shrinks (σ ≈ 1.0–1.4).

The best candidate, warm-started from 3200 and trained on random routes, completes **0.88** of fresh-seed episodes (3200: 0.75), with no falls. The remaining failures are timeouts at low commanded speeds: the policy walks well below 0.4–0.5 m/s commands on every robot, and weak motors make it worse. Under a 0.5–0.8 m/s command range, the same policy completes 0.99 on development seeds, so 0.5–0.8 m/s was adopted as the specification for fine-tuning and the final gate (waypoint_iter2.md §5.1, §7). Fine-tuning under that range did not beat the candidate, so the candidate itself was frozen and tested. **Phase 4** (terrain height scan) is implemented, tested and merged, opt-in and off by default; see [phase4_height_scan.md](phase4_height_scan.md). A scan-enabled policy trained on flat ground matches the Phase 3 policy (0.99 on development seeds under 0.5–0.8 m/s), so adding the scan caused no regression.

Earlier history: [audit](project_audit_2026-10-23.md), [training readiness](training_readiness_2026-10-23.md), [waypoint iteration 1 review](waypoint_iter1.md).

Commands for the Phase 3 iteration 2 and Phase 4 work: [run_guide.md](../run_guide.md).

This folder contains detailed transition logs and research documentation for each experimental phase of the Extreme Parkour MuJoCo teacher policy project.

---

## Files

| File | Covers | Key Outcome |
|------|--------|-------------|
| [`transition_iter6.md`](transition_iter6.md) | Iterations 1–6 | Physics setup → First clean walk |
| [`transition_iter7.md`](transition_iter7.md) | Iteration 7 | Hip-abduction steering FAILURE & diagnosis |
| [`transition_iter8.md`](transition_iter8.md) | Iteration 8 + Roadmap | Sagittal trot SUCCESS + speed roadmap |
| [`transition_iter9.md`](transition_iter9.md) | Iteration 9 & 10 | 3000-iter curriculum run analysis + "Policy Suicide" diagnosis |
| [`transition_iter10.md`](transition_iter10.md) | Iteration 10 & 11 | Suicide bug elimination, 4000-iter run results & curriculum stalling resolution |
| [`transition_iter12.md`](transition_iter12.md) | Iteration 12 | Action divergence post-mortem: unconstrained output layer explosion to ±223 |
| [`transition_iter13.md`](transition_iter13.md) | Iteration 13 | Full system post-mortem (8 root causes) + 5-fix plan for V4 |
| [`transition_iter14.md`](transition_iter14.md) | Iteration 14 | V4 4,000-iter results: 0% physical collapse, [0.4, 2.0] m/s curriculum complete |
| [`transition_iter15.md`](transition_iter15.md) | Iteration 15 | V4 8,000-iter convergence: 80% full survival, +76.1 peak rew, laser-straight yaw |
| [`transition_iter16.md`](transition_iter16.md) | Iteration 16 | 16,000-iter benchmark & champion selection: Phase 0/1 officially complete |
| [`transition_iter17.md`](transition_iter17.md) | Iteration 17 | Breakthrough speed uncapping: dynamic frequency, residual uncoupling, 1.47 m/s peak |
| [`transition_iter18.md`](transition_iter18.md) | Iteration 18 | System-wide audit fixes: PPO ratio, GAE boundary mask, continuous phase, noise scaling |
| [`waypoint_iter1.md`](waypoint_iter1.md) | Phase 3 Iteration 1 | Waypoint navigation: Cheng et al. inner-product reward, 47-dim obs, 100% completion champion (`ckpt_003200.pt`) |
| [`waypoint_iter2.md`](waypoint_iter2.md) | Phase 3 Iteration 2 | Calf-contact collision bug + non-shrinking action std diagnosed; warm-started random-route candidate 0.88 on fresh seeds (3200: 0.75); gate passed under reduced 0.5–0.8 m/s specification (0.97) |
| [`phase5_challenges.md`](phase5_challenges.md) | Phase 5 | **Summary**: each Phase 5 problem, its cause, the fix and the result; final numbers; replication |
| [`phase5_handoff.md`](phase5_handoff.md) | Phase 5 | Current state (§0), training results, simulator fix, gait/reward/observation options and rejected attempts (§12–14) |
| [`phase5_terrain.md`](phase5_terrain.md) | Phase 5 | Obstacle terrain (hurdle, step, gap) with a 10-level curriculum ported from the `ppo` branch; baselines; validation plan |
| [`phase4_height_scan.md`](phase4_height_scan.md) | Phase 4 | Opt-in yaw-aligned 12×11 ray height grid (132 dims), 15 unit tests, 0.18 ms/scan; default 46/47-dim contracts byte-identical; flat-ground scan policy matches the Phase 3 policy (0.99) |

---

## Quick Timeline

```
Iter 1   →  Physics smoke test (gravity, joints)
Iter 2   →  First CPG trot — open loop, severe yaw drift
Iter 3   →  First PPO policy — not converged, jittery
Iter 4   →  CPG + yaw feedback ✅ FIRST CLEAN WALK
Iter 5   →  PPO with anti-zigzag rewards — still worse than CPG
Iter 6   →  Rear camera experiment — optical illusion (not a real failure)
Iter 7   →  Hip abduction steering ❌ FAILURE — roll/yaw coupling, limit cycles
Iter 8   →  Sagittal differential stride ✅ STABLE TROT @ ~0.35 m/s
Iter 9   →  Level A training (16 envs + curriculum) — Iter 200 reached 0.42 m/s
Iter 10  →  Policy suicide collapse diagnosed (-1.5 rew > -70.6 rew)
Iter 11  →  Reward rebalancing applied: Iter 400 stable walk (+1.63m in 6s), positive rew (+49.0)
Iter 12  →  Action divergence diagnosed: linear actor exploded to ±223, saturating joints
Iter 13  →  Full post-mortem: 8 root causes identified. V4 architecture & physics fixes deployed.
Iter 14  →  V4 training complete: 0% physical collapse, full [0.4, 2.0] m/s curriculum unlocked!
Iter 15  →  V4 8,000-iter convergence: 80% 1,000-step survival, +76.1 peak rew, laser-straight yaw!
Iter 16  →  16,000-iter benchmark: ckpt 7999 (precision) & ckpt 10000 (speed) crowned champions!
Iter 17  →  Speed uncapping: dynamic cadence + residual decoupling (peaks at 1.47 m/s)
Iter 18  →  Audited RL mathematical integrity: GAE mask, PPO ratio == 1.0, continuous phase sync
Phase 3  →  Waypoint tracking & navigation: 47-dim obs, interactive dual-view viewer, ckpt 3200 (100% completion)
P3 it2   →  Route sampling + frozen validation suite; calf-contact collision bug + non-shrinking action std found;
            warm-started random-route candidate 0.88 on fresh seeds; gate passed under reduced 0.5–0.8 m/s spec (0.97)
Phase 4  →  Opt-in yaw-aligned 12x11 ray height scan (132 dims), 15 tests, 0.18 ms/scan; flat-ground scan policy, no regression (0.99)
Phase 5  →  Obstacle terrain + curriculum; Gate 4 passed 11 Nov (pre-fix simulation, to be re-confirmed); 12 Nov contact fix, per-leg swing, posture reward, skill input
```

---

## Key Research Papers Referenced

| Paper | Used In |
|-------|---------|
| Raibert (1986) *Legged Robots that Balance* | Iters 4, 7, 8 |
| Rudin et al. (2022) *Learning to Walk in Minutes* | Iters 3, 5, 7, 8 + Roadmap |
| Margolis & Agrawal (2023) *Walk These Ways* | Iters 2, 4, 7, 8 + Roadmap |
| Cheng et al. (2024) *Extreme Parkour* | Iters 3, 7, Phase 3 Waypoints |
| Todorov et al. (2012) *MuJoCo* | Iter 1 |
| Schulman et al. (2017) *PPO* | Iter 3 |

---

## Git Checkpoints

```bash
git tag iteration-7-baseline                      # commit 35161cc - before hip-abduction experiment
git tag checkpoint-it8-sagittal-trot             # commit 3e7ea28 - stable sagittal trot
git tag checkpoint-it14-v4-evaluation-complete   # commit 084499c - V4 4k results
git tag checkpoint-it15-v4-8000-iter-complete    # commit d78d405 - V4 8k convergence
git tag checkpoint-it16-16k-benchmark-complete   # Iteration 16 - 16k benchmark & champion selection

# To roll back:
git checkout <tag-name>
```

---

## Phase Status & Next Immediate Steps

* **Phase 0 (Physics & Joint Calibration):** 100% COMPLETE
* **Phase 1 (Flat-Ground Locomotion Baseline):** 100% COMPLETE — Audited, mathematically verified, and benchmarked (Iteration 18).
* **Phase 3 (Waypoint Tracking):** gate passed on 9 November under a reduced 0.5–0.8 m/s specification. See [waypoint_iter2.md](waypoint_iter2.md) §5.2 and [run_guide.md](../run_guide.md).
  * **Iteration-1 baselines** (now at `a1_waypoint_v1/` in the project root, git-ignored): `ckpt_003200.pt` scores 0.75 overall and 0.54 on wide turns on confirmation seeds 40000+; `ckpt_003800.pt` scores 0.76.
  * **Frozen iteration-2 policy:** `logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt`. On confirmation seeds 40000+ under 0.4–0.8 m/s it scores 0.88 overall and at least 0.85 in every family, with no falls. On reserved seeds 50000+ under 0.5–0.8 m/s it scores 0.97.
  * **Open follow-ups** (commands in [run_guide.md](../run_guide.md) §3): the stopped seed 43/44 replications and the `--std_cap` σ ablation. Seeds 50000+ are spent, so a later candidate needs a new reserved range.
* **Phase 4 (Terrain Height Scan):** sensor complete and tested. `train.py --height_scan` with automatic 47→179 widening is verified bit-identical to the parent policy. Flat-ground scan training done 9 Nov: `logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt` scores 0.99 on seeds 40000+ under 0.5–0.8 m/s, matching the parent (phase4_height_scan.md §7).
* **Phase 5 (Obstacles):** in progress. Read [phase5_handoff.md](phase5_handoff.md) §0 first.
  * 11 Nov: Gate 4 passed with 64 envs, the std cap, swing boost and the terrain reward (§10).
  * 12 Nov: a simulator bug was found and fixed. Stale MuJoCo midphase volumes let feet sink into raised steps and hurdles, and a runway seam trapped hind feet. Every earlier Phase 5 result was measured with the bug, so Gate 4 must be re-confirmed.
  * Added opt-in: per-leg lift-then-reach swing (`--swing_per_leg`), calf stumble (`--stumble_calf`), posture reward (`--posture_reward`) and a privileged obstacle-skill input (`--skill_obs`); see §12–14.
  * The first fixed-simulation retrain is best at `logs/a1_terrain_fix_perleg_s42/20261112_183115/ckpt_000300.pt` (0.44 mean crossing); later checkpoints lean and slow down.
  * Later on 12 Nov: posture run best at `a1_terrain_posture_s42/20261112_194726/ckpt_000400.pt` (0.46; step L6 0.7). Diagnosed forward pitch-over on the hurdle descent and hip-abduction splay/lean; added `--posture_v2` and a hurdle-only front-leg brace (`--front_brace`), see handoff §15.
  * Brace run: best `a1_terrain_brace_skill_s43/20261112_205159/ckpt_000550.pt` (hurdle cross/success 0.66/0.58; steps to L6). Open: hind-leg clearance and left tilt on hurdles, gaps. Specialist test (all obstacles vs hurdle+step only): no gap interference found (handoff §16.4). Hind-lift scale, roll and hip-symmetry terms added (§17); all-terrain retrain in [run_guide.md](../run_guide.md) §7.5; best `a1_hind_L4_s44/.../ckpt_000650.pt` (hurdle L6 1.0, step L6 0.5; handoff §18).
* **Known limitation:** the Phase 3 result holds for 0.5–0.8 m/s commands only. Why the minimum was raised, and what to change to restore 0.4–0.8 m/s, is in [waypoint_iter2.md](waypoint_iter2.md) §5.3.

---

## Checkpoints

Weights are not in Git (`logs/` and `a1_waypoint_v1/` are ignored). They are distributed as a separate archive; unzip it in the project root so the paths below resolve.

| Checkpoint | Role |
|---|---|
| `a1_waypoint_v1/20261025_212847/ckpt_003200.pt` | Iteration-1 baseline; warm-start source for iteration 2 |
| `a1_waypoint_v1/20261026_085423/ckpt_003800.pt` | Iteration-1 wide-turn alternative |
| `logs/a1_waypoint_v2_ws_random_rv1/20261107_202740/ckpt_001400.pt` | **Phase 3 policy** (passed the gate under 0.5–0.8 m/s) |
| `logs/a1_waypoint_scan_flat_s42/20261109_211615/ckpt_000700.pt` | **Phase 4 policy** with the height scan (179 inputs); starting point for Phase 5 |
| `logs/a1_terrain_swing64_cap_s42/20261111_213205/ckpt_000300.pt` | Phase 5 Gate 4 checkpoint (11 Nov; scored in the pre-fix simulation) |
| `logs/a1_terrain_fix_perleg_s42/20261112_183115/ckpt_000300.pt` | First Phase 5 policy trained in the fixed simulation (179 inputs) |
| `logs/a1_spec_hs_s42/20261112_214940/ckpt_000500.pt` | Warm start of the final run (184 inputs) |
| `logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt` | Best Phase 5 policy before segments A–H (184 inputs): hurdle L6 1.0, step L5/L6 0.9/0.5; see [phase5_challenges.md](phase5_challenges.md) |
| `logs/a1_O2_gap27_adapt/20261123_072255/ckpt_008000.pt` | Adaptive levels + gap terms (obstacle 0.904 on 40000+) |
| `logs/a1_H2_stumble_clear/20261123_150152/ckpt_002500.pt` | Hind-leg scrape fix (obstacle 0.950 on 40000+) |
| `logs/a1_K1_hind5/20261123_173024/ckpt_001000.pt` | **Final policy** (final gate 0.938 / route 1.00) |

## Working notes (easy to get wrong)

- Use the `drone_env` conda environment (MuJoCo 3.16, torch); the system Python has neither. With `--torch_threads 2`, one PPO update takes about 0.3 s (16 envs), so several runs can share a 28-core machine.
- Tests: `python -m unittest test_routes test_waypoints test_waypoint_viewer test_height_scan test_iter2_tools test_terrain test_terrain_reward test_terrain_contact test_vec_env test_jump_metrics` and `python test_audit_fixes.py`.
- `train.py` turns the calf-contact collision fix on by default (`reward.collision_foot_exclusion_radius = 0.03`). The config default stays 0.0 so iteration-1 runs replay unchanged; `--legacy_collision` restores the old behaviour.
- The learned action σ stays at about 1.0–1.4, so training-time success is near zero even for good policies (3200: 2/40 stochastic against 20/20 deterministic). Never select or gate on training success; use `eval_waypoint_iter2.py`.
- Validation completion swings widely between consecutive checkpoints, and the final checkpoint is rarely the best. Select on seeds 30000+, confirm on 40000+. Seeds 50000+ were reserved for the final gate and are now spent.
- The evaluator scores at 0.4–0.8 m/s unless `--cmd_range` is passed. Any other range is a specification change and must be reported as one; labels get an `@cmdLO-HI` suffix.
- `--noise_push` replays the noise-free speed commands on purpose; without that, noise draws change later commands and the comparison is invalid.
- The `v2` reward is unstable. `v1` with random routes, a linear route ramp and a warm start from 3200 is the best configuration so far.
- Restore a checkpoint's `env_config` only with `apply_config_dict` (`config.py`), because configs are nested, and force `waypoint.route.enabled = False` for evaluation.
- Do not edit `a1_parkour_mujoco/*.py` while training runs: checkpoints record hashes of those files when saved.
- `--terrain` checkpoints restore with terrain on. `eval_waypoint_iter2.py` and `simulate.py` force it off (flat suite and viewer); use `eval_terrain.py` and `viz_height_scan.py --course` for obstacles.
- Each run's `ckpt_000000` is saved after the first update, so it is close to, but not identical with, a warm-start parent.
- Training with `--num_workers 24 --num_envs 256 --torch_threads 4` uses all 28 cores (about 3.0 s per update, 3.1 GB). Keep training under 10 GB of RAM.
- Laptop runs: wrap unattended training in `systemd-inhibit` so the machine does not suspend.
