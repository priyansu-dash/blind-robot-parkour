# Documentation — Extreme Parkour MuJoCo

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
* **Phase 1 (Flat-Ground Locomotion & Speed Curriculum):** 100% COMPLETE (16,000 iterations evaluated)
* **Champion Policy (Precision):** `logs/a1_speed_curriculum_v4/20261019_201436/ckpt_007999.pt` (0.66m drift, 70% 10-ep survival)
* **Champion Policy (Speed):** `logs/a1_speed_curriculum_v4/20261021_153052/ckpt_010000.pt` (0.507 m/s, +69.1 max return)
* **Next Phase:** **Level B (Parkour Obstacles, Box Jumps & Terrain Ramps)**

