# Documentation — Extreme Parkour MuJoCo

## Current status — 23 October 2026

Training correctness fixes are in place; see [audit](project_audit_2026-10-23.md) and [training readiness](training_readiness_2026-10-23.md).
Historical completion labels below describe experiments, not a verified ability to track 2.0 m/s. A command curriculum reaching 2.0 m/s is distinct from achieved speed. Waypoints, terrain sensing, and obstacle traversal remain future milestones.

Latest experiment: [Iteration 17](transition_iter17.md). Its historical checkpoint results require the matching environment implementation; corrected observations and gait phase change checkpoint behavior. Start the corrected training campaign from scratch.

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
```

---

## Key Research Papers Referenced

| Paper | Used In |
|-------|---------|
| Raibert (1986) *Legged Robots that Balance* | Iters 4, 7, 8 |
| Rudin et al. (2022) *Learning to Walk in Minutes* | Iters 3, 5, 7, 8 + Roadmap |
| Margolis & Agrawal (2023) *Walk These Ways* | Iters 2, 4, 7, 8 + Roadmap |
| Cheng et al. (2024) *Extreme Parkour* | Iters 3, 7 |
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
* **Grand Champion (Velocity Tracking):** [`logs/a1_audit_fixed_v1/20261023_192535/ckpt_000400.pt`](../logs/a1_audit_fixed_v1/20261023_192535/ckpt_000400.pt) — **1.018 m/s at 1.0 m/s command (±0.018 m/s error, 100% survival)**
* **Sprint Burst Champion:** [`logs/a1_audit_fixed_v1/20261023_192535/ckpt_001000.pt`](../logs/a1_audit_fixed_v1/20261023_192535/ckpt_001000.pt) — **1.709 m/s sustained, 2.42 m/s peak speed (100% survival)**
* **Precision Cruise Champion:** [`logs/a1_audit_fixed_v1/20261023_192535/ckpt_000800.pt`](../logs/a1_audit_fixed_v1/20261023_192535/ckpt_000800.pt) — **0.764 m/s at 0.8 m/s command (16.2° yaw fidelity, 100% survival)**
* **Next Phase:** **Level B / Phase 2 (Waypoint navigation, terrain height scanning, box jumps & obstacle traversal)**

