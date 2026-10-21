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
git tag iteration-7-baseline     # commit 35161cc — before hip-abduction experiment
git tag checkpoint-it8-sagittal-trot  # commit 3e7ea28 — stable sagittal trot

# To roll back:
git checkout <tag-name>
```

---

## Next Immediate Steps (V4)

See [`transition_iter13.md`](transition_iter13.md) for the full 5-fix plan.

1. **Fix 1:** Add `tanh × 2.0` squashing to actor output in `policy.py` (unbounded divergence fix)
2. **Fix 2:** Add `action_magnitude` penalty `−0.01 × ||a||²` in `env.py` / `config.py`
3. **Fix 3:** Add `weight_decay=1e-4` to Adam optimizer in `ppo.py`
4. **Fix 4:** Recalibrate curriculum threshold to `0.18` and alive threshold to `15%` in `config.py`/`runner.py`
5. **Fix 5:** Reduce `residual_scale` from `0.4` → `0.25` to protect CPG
6. **Run V4:** `python train.py --num_envs 16 --max_iter 4000 --experiment a1_speed_curriculum_v4`
