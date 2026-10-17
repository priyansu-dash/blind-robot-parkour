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

---

## Quick Timeline

```
Iter 1  →  Physics smoke test (gravity, joints)
Iter 2  →  First CPG trot — open loop, severe yaw drift
Iter 3  →  First PPO policy — not converged, jittery
Iter 4  →  CPG + yaw feedback ✅ FIRST CLEAN WALK
Iter 5  →  PPO with anti-zigzag rewards — still worse than CPG
Iter 6  →  Rear camera experiment — optical illusion (not a real failure)
Iter 7  →  Hip abduction steering ❌ FAILURE — roll/yaw coupling, limit cycles
Iter 8  →  Sagittal differential stride ✅ STABLE TROT @ ~0.35 m/s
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

## Next Immediate Steps

1. **Increase CPG frequency** from 2.5 Hz → 3.0–3.5 Hz for immediate speed gain
2. **Implement Gaussian velocity tracking reward** in `config.py`
3. **Add velocity curriculum** to `train.py`
4. **Parallelize environments** for faster PPO training

See [`transition_iter8.md`](transition_iter8.md) for the full research roadmap.
