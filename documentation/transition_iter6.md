# Transition Log — Iterations 1–6
## Extreme Parkour MuJoCo — Teacher Policy Development

> **Purpose:** Comprehensive record of every experiment from the very beginning (MuJoCo physics smoke test) up to the first stable walking demonstration. Each entry documents what was attempted, why (with research backing), what happened, and what was learned.

---

## Overview Table

| Iter | Date | Focus | Outcome |
|------|------|-------|---------|
| 1 | 11-Oct-2026 | MuJoCo physics smoke test | Robot dropped, verified gravity/joints |
| 2 | 12-Oct-2026 | First CPG trot (no stabilization) | Forward motion, severe yaw drift |
| 3 | 12-Oct-2026 | First PPO trained policy | Forward progress, jittery oscillations |
| 4 | 12-Oct-2026 | CPG + closed-loop yaw stabilization | ✅ Clean straight-line walking! |
| 5 | 12-Oct-2026 | Retrained PPO with anti-zigzag reward | Forward walk, still more erratic than CPG |
| 6 | 14-Oct-2026 | Camera angle experiment (rear chase cam) | Optical illusion — looked like backward motion |

---

## Iteration 1 — MuJoCo Physics Smoke Test
**Date:** 11-Oct-2026 21:55 IST
**GIF:** [`iteration-1.gif`](../media/iteration-1.gif) (7.2 MB — short clip)

### What Was Done
- Loaded the Unitree A1 MuJoCo XML model (`assets/a1/a1.xml`)
- Dropped the robot from height `z = 0.42 m` onto a flat ground plane
- No control actions applied — purely passive physics
- Verified collision geometry, gravity, joint limits, and freejoint base

### Why This Was Done
Before implementing any controller, you must verify the physics simulation itself is correctly configured. This follows the standard simulation-first validation approach recommended by Todorov et al. (MuJoCo paper, 2012) and Tan et al. ("Sim-to-Real: Learning Agile Locomotion for Quadruped Robots", 2018) — a bad physics model makes everything downstream wrong.

### What Happened
- ✅ Robot fell under gravity correctly
- ✅ Joints constrained correctly (no interpenetration)
- ✅ Freejoint base (6 DOF) functional
- ❌ **Critical Bug Found:** Drop height of `0.42 m` was too high — robot landed with high kinetic energy, causing erratic spin shocks from impact
- This drop-height bug was carried forward and only fixed in Iteration 8 (reset height corrected to `0.27 m`)

### Key Learnings
- MuJoCo physics simulation works correctly for the A1 model
- Reset height must match the nominal standing height (`0.27 m` for A1), not an arbitrary "safe" height
- High-energy drops introduce angular velocity spikes that persist and contaminate controller state

### Research References
- Todorov, E., Erez, T., & Tassa, Y. (2012). **MuJoCo: A physics engine for model-based control.** IROS 2012.
- Tan, J., et al. (2018). **Sim-to-Real: Learning Agile Locomotion for Quadruped Robots.** RSS 2018.

---

## Iteration 2 — First CPG Trot (No Stabilization)
**Date:** 12-Oct-2026 21:38 IST
**GIF:** [`iteration-2.gif`](../media/iteration-2.gif) (14.7 MB)

### What Was Done
- Implemented a Central Pattern Generator (CPG) trot controller in `simulate.py`
- CPG generates sinusoidal joint targets for the 12 actuated DOFs at **2.5 Hz** gait frequency
- Diagonal legs (FL+RR, FR+RL) swing in antiphase — standard biological trotting pattern
- No heading or yaw correction applied — **pure open-loop CPG**

### Why This Was Done
CPGs are a well-established way to generate rhythmic locomotion primitives without learning from scratch. They are widely used in both biological motor control (Ijspeert, 2008) and in RL-based locomotion as pre-structured action priors (Iscen et al., 2018).

The motivation was to establish a motor primitive baseline *before* training a neural network policy — an approach used in Walk These Ways (Margolis & Agrawal, 2023) where CPG parameters are part of the policy output.

### What Happened
- ✅ Robot moved forward for the first time
- ❌ **Severe yaw drift:** Without any yaw correction, asymmetric ground friction caused zig-zagging
- ❌ Robot frequently walked out of the fixed camera frame
- ❌ No heading maintained — motion was non-purposeful
- Speed: ~0.15–0.20 m/s (very slow)

### Failure Analysis
Open-loop CPG with no feedback is equivalent to a blind walker — any tiny asymmetry in the simulation (friction, joint limits, floating-point precision) compounds over time into complete heading loss. This is the same reason real animals have vestibular systems and proprioception feeding back into their CPG rhythm.

### Key Learnings
- Pure open-loop CPG is unstable for heading over any significant duration
- Need closed-loop heading feedback (yaw error → differential stride correction)
- Fixed camera is problematic — robot walks out of frame immediately

### Research References
- Ijspeert, A.J. (2008). **Central pattern generators for locomotion control in animals and robots.** Neural Networks.
- Iscen, A., et al. (2018). **Policies modulating trajectory generators.** CoRL 2018.
- Margolis, G., & Agrawal, P. (2023). **Walk These Ways: Tuning Robot Walking to Generalise.** CoRL 2023.

---

## Iteration 3 — First PPO Trained Policy
**Date:** 12-Oct-2026 22:16 IST
**GIF:** [`iteration-3.gif`](../media/iteration-3.gif) (14.8 MB)

### What Was Done
- Trained first PPO policy using `train.py`
- Architecture: MLP actor-critic with hidden layers `(512, 256, 128)` + ELU activations
- Observation: 43-dim proprioceptive vector `[ang_vel, gravity, dof_pos, dof_vel, last_action, cmd_vel_x]`
- Reward: forward velocity tracking + small regularization penalties
- ~2000 PPO iterations (short training run)

### Why This Was Done
Following the ETH Legged Gym approach (Rudin et al., 2022), the teacher policy for flat-ground locomotion is trained using standard PPO with proprioceptive observations only. This mirrors the Extreme Parkour (Cheng et al., 2024) Phase 1 flat-ground teacher design.

### What Happened
- ✅ Robot did move forward — RL policy learned *something*
- ❌ Gait was very jittery: rapid joint oscillations, unsmooth transitions
- ❌ Yaw oscillations persisted (zig-zagging)
- ❌ Falls occurred frequently (< 10s per episode)
- ❌ Not meaningfully better than open-loop CPG baseline

### Failure Analysis
2000 PPO iterations is massively insufficient. ETH Legged Gym (Rudin 2022) trains for ~4,000–15,000 iterations with **4096 parallel environments**. With a single MuJoCo environment, even 15,000 iterations yields only ~2400 seconds of simulated experience vs. ETH's ~2,000,000 seconds — a 1000× deficit. The policy had not converged at all.

Additionally, the reward function did not yet include the anti-zigzag yaw penalties.

### Key Learnings
- Short training runs produce jittery, non-convergent policies
- Need either: (a) much more training, or (b) a better-structured CPG baseline with feedback
- PPO convergence requires dense rewards — sparse velocity-tracking alone is insufficient
- For a single-env setup, reward shaping must compensate for lack of parallel diversity

### Research References
- Rudin, N., et al. (2022). **Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.** CoRL 2022.
- Cheng, X., et al. (2024). **Extreme Parkour with Legged Robots.** ICRA 2024.
- Schulman, J., et al. (2017). **Proximal Policy Optimization Algorithms.** arXiv:1707.06347.

---

## Iteration 4 — CPG + Closed-Loop Yaw Stabilization ✅ FIRST SUCCESS
**Date:** 12-Oct-2026 22:54 IST
**GIF:** [`iteration-4.gif`](../media/iteration-4.gif) (15.0 MB) — **THE FIRST CLEAN WALK**

### What Was Done
- Added closed-loop heading stabilization to the CPG controller
- `delta_yaw` = current yaw − target yaw (0 = forward along +X axis)
- Differential stride amplitude:
  - Left legs: `swing_amp += k * delta_yaw`
  - Right legs: `swing_amp -= k * delta_yaw`
- Gain `k = 0.15` — tuned empirically
- Hip abduction joints left **symmetric** — no lateral steering attempted

### Why This Was Done
Raibert (1986) established the foundational principle that turning in dynamic hoppers/runners is achieved via **differential fore-aft foot placement** — moving one side's foot further forward vs. the other creates a yaw torque without destabilizing the roll axis. This sagittal-plane differential approach is the correct mechanism for CPG-based heading control.

Walk These Ways (Margolis 2023) implements this via parameterized gait offsets: left/right stride length differential creates natural turning without affecting the lateral (roll-axis) balance.

### What Happened
- ✅ **CLEAN, STABLE, STRAIGHT-LINE WALKING**
- ✅ Robot maintained heading within ±5° for the full 10s episode
- ✅ Zero roll flaring, zero direction hunting
- ✅ Steady posture, no falling
- Speed: ~0.22–0.25 m/s
- **This became the definitive baseline for all subsequent work**

### Why It Worked
The sagittal differential corrects heading error using the same mechanism that creates natural animal turning (asymmetric gait), while preserving hip abduction symmetry that stabilizes the roll axis. The feedback loop (yaw error → stride differential) closes the open-loop CPG into a simple proportional heading controller.

### Key Learnings
- Sagittal-plane differential is the correct way to implement CPG-based heading control
- Hip abduction joints must be kept symmetric for roll stability
- Even simple proportional feedback dramatically improves heading consistency
- This is the solid motor primitive that all future RL policies should be seeded from

### Research References
- Raibert, M.H. (1986). **Legged Robots that Balance.** MIT Press. *(Foundational — differential footfall for turning)*
- Margolis, G., & Agrawal, P. (2023). **Walk These Ways.** CoRL 2023. *(Differential stride as gait parameter)*

---

## Iteration 5 — Retrained PPO with Anti-Zigzag Rewards
**Date:** 12-Oct-2026 22:59 IST
**GIF:** [`iteration-5.gif`](../media/iteration-5.gif) (14.7 MB)

### What Was Done
Retrained PPO policy with improved reward function:

| Reward Term | Scale | Purpose |
|-------------|-------|---------|
| `tracking_goal_vel` | +1.5 | Forward speed tracking |
| `ang_vel_z` penalty | −0.05 | Suppress yaw oscillations |
| `lin_vel_y` penalty | −0.5 | Suppress lateral drift |
| `dof_acc` penalty | −2.5e-7 | Smooth joint transitions |
| `action_rate` penalty | −0.05 | Smooth action sequence |

Training: ~5000 PPO iterations

### Why This Was Done
Rudin et al. (2022) showed that carefully shaped reward functions that penalize oscillatory behaviors are essential for learning smooth, stable gaits. The specific penalties mirror those in the ETH Legged Gym `a1_flat` config. The hypothesis was that the yaw penalty would force the PPO policy to naturally learn to walk straight.

### What Happened
- ✅ Forward walking with improved heading vs. iteration 3
- ❌ More erratic foot contact patterns than pure CPG
- ❌ Occasional stumbles and brief falls
- ❌ Speed slightly lower than CPG baseline (~0.18 m/s)
- ❌ Not clearly better than iteration 4

### Failure Analysis
The RL policy still hadn't converged to a smooth gait. The PPO policy also tended to find local optima: shuffling feet minimally to avoid the yaw penalty rather than learning a proper trot.

More fundamentally: the comparison is unfair. The CPG baseline (iter 4) encodes decades of biomechanics knowledge (Raibert, 1986; Ijspeert, 2008) while the RL policy is trying to discover those principles from scratch in ~2400s of experience.

### Key Learnings
- PPO alone, without better training infrastructure, underperforms hand-engineered CPG+feedback
- Motivates the **Walk These Ways hybrid approach**: use CPG as a structured prior with RL residuals on top
- Sample efficiency is the bottleneck for single-environment RL

### Research References
- Rudin, N., et al. (2022). **Learning to Walk in Minutes.** CoRL 2022.
- Margolis, G., & Agrawal, P. (2023). **Walk These Ways.** CoRL 2023.

---

## Iteration 6 — Camera Angle Experiment (Rear Chase Cam)
**Date:** 14-Oct-2026 22:27 IST
**GIF:** [`iteration-6.gif`](../media/iteration-6.gif) (9.6 MB)

### What Was Done
- Experiment with camera perspective in `simulate.py`
- Changed from front/side view to **rear chase camera** (azimuth = 20°, elevation = −20°)
- Tested whether the rear view gives better visibility of foot contact patterns
- Robot controller **unchanged** from iteration 4 (stable CPG baseline)

### What Happened
- ✅ Robot walking behavior itself was identical to iteration 4
- ❌ **Optical illusion:** The rear hip joint cylinders (visible prominently from behind) appeared to move backward relative to the robot body — making it look like the robot was walking backward
- ❌ Fixed camera — robot still drifted out of frame

### Failure Analysis
This was a camera/visualization experiment, not a controller experiment. The robot was walking correctly forward. The "backward motion" appearance was purely an artifact of the rear-view perspective combined with the prominent visual of rotating rear hip cylinders.

### Key Learnings
- Rear chase cam creates misleading visual artifacts for quadruped hip geometry
- Front-angled (3/4 view, azimuth ~135°) or side view are better for observing actual locomotion quality
- **Critical need: a follow camera** that tracks the robot position (`lookat = robot XY position`) — discovered this issue clearly here
- Follow camera was implemented in iteration 7

### Next Steps Identified from This Iteration
- Fix camera to follow the robot (`viewer.cam.lookat = robot_pos`)
- Switch back to front-side 3/4 view
- Begin research into active steering mechanisms for speed improvement
- Set up Git checkpointing for reliable rollback

---

*Next: See [`transition_iter7.md`](transition_iter7.md) for the global hip-abduction steering failure and research-grounded diagnosis.*
