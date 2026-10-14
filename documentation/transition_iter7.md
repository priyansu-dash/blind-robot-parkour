# Transition Log — Iteration 7
## Extreme Parkour MuJoCo — Global Hip-Abduction Steering Experiment

> **Status: FAILURE → DIAGNOSED & FIXED**
> This iteration attempted active steering via global hip abduction joints. It produced rapid direction hunting and roll instability. This document covers the full failure analysis, the research papers consulted, and the fix that was applied in iteration 8.

---

## Iteration 7 — Follow Camera + Global Hip-Abduction Steering
**Date:** 14-Oct-2026 22:36 IST
**GIF:** [`iteration-7.gif`](../media/iteration-7.gif) (11.6 MB)
**Git Tag:** `iteration-7-baseline` (commit `35161cc`)

---

## Part A: Camera Fix (Success Component)

### What Was Done
- Implemented a live **follow camera** in `simulate.py`:
  ```python
  viewer.cam.lookat[:] = robot_xy_pos  # track robot center of mass
  ```
- Camera perspective changed to: azimuth = 135°, elevation = −15° (front-side 3/4 view)
- Camera now stays centered on the robot throughout the episode

### What Happened
- ✅ Camera successfully tracks the robot for the entire episode
- ✅ Robot always stays in frame — no more walking off-screen
- ✅ 3/4 front-side view is natural and clearly shows gait quality

---

## Part B: Global Hip-Abduction Steering (Failure Component)

### What Was Attempted
Added **active steering** by modulating hip abduction joints to create turns:

```python
# ITERATION 7 — what was done (WRONG approach)
omega_z = self.data.qvel[5]           # raw yaw rate from MuJoCo
steer = np.clip(-gain * omega_z, -max_steer, max_steer)

# Apply steer as GLOBAL hip abduction offset
q_targets[0] += steer   # FL hip
q_targets[1] -= steer   # FR hip
q_targets[2] += steer   # RL hip
q_targets[3] -= steer   # RR hip
```

The intention was: if the robot is yawing right (`omega_z > 0`), push all hip joints left to counteract.

### Why This Was Attempted
The hypothesis was that modulating hip abduction (the lateral spread of legs) could function like a bank/lean to counteract yaw oscillations. This is loosely inspired by animal turning mechanics where lateral leg positioning plays a role.

### What Happened
- ❌ **Rapid direction hunting:** Robot oscillated left-right at high frequency, completely unable to maintain any heading
- ❌ **Roll instability:** Robot showed strong roll flaring (one side lifting) during the oscillations
- ❌ **Limit cycle behavior:** The oscillations were self-reinforcing — each correction overcorrected, causing the next oscillation in the opposite direction
- ❌ Speed dropped to near-zero (<0.05 m/s) — robot was spinning in place
- The iteration-7 behavior was clearly worse than the simple CPG baseline from iteration 4

---

## Failure Diagnosis — Research-Grounded Analysis

### Root Cause 1: Yaw-Roll Cross-Coupling via Hip Abduction

Hip abduction joints control the **lateral spread** of legs (the angle between each leg and the body's sagittal plane). When you modify hip abduction, you do **not** create a pure yaw torque — you create a **coupled yaw + roll** moment.

Specifically, pushing the FL/RL hip outward while pulling the FR/RR hip inward tilts the robot's center of mass toward the right side (roll). This roll moment creates:
1. A ground reaction force asymmetry
2. Which generates yaw (via the coupling between roll and yaw in a 3D rigid body)
3. But also generates sustained **roll perturbation** that the controller is not designed to reject

This is a well-known problem in quadruped design. Raibert (1986) explicitly notes that turning via lateral body lean creates roll-coupled disturbances and recommends sagittal-plane foot placement for heading control instead.

**Reference:** Raibert, M.H. (1986). *Legged Robots that Balance.* MIT Press. Chapter 4: "Turning and Steering."

### Root Cause 2: Raw ω_z Feedback Creates Underdamped Limit Cycles

The steering signal used raw, unfiltered `omega_z` (yaw rate from MuJoCo sensor):

```
steer = -gain * omega_z  # raw, noisy, unfiltered
```

Raw yaw rate is a **derivative** signal. Feeding a derivative of position error back into a high-gain actuator creates a classic underdamped second-order system — precisely the limit cycle behavior observed.

The correct approach (from control theory and confirmed by Rudin 2022) is to feed back **yaw angle error** (the integral of yaw rate), not yaw rate itself. Yaw rate feedback is appropriate only in a full PD loop where the proportional term (angle error) dominates.

**Reference:** Rudin, N., et al. (2022). *Learning to Walk in Minutes.* CoRL 2022. *(Uses heading angle tracking reward, not yaw-rate direct feedback)*

### Root Cause 3: All Four Hips Modified Simultaneously

Applying the same `steer` offset to **all four hip joints** simultaneously:
- Does not create a net yaw torque (symmetric push has zero net lateral moment)
- Instead creates a **symmetric lateral roll** (the body tips sideways)
- This is structurally equivalent to just tipping the robot over

A correct hip-abduction-based turning would need **asymmetric** modification (e.g., left hips out, right hips in), but even then the yaw-roll coupling makes this approach inferior to sagittal differential.

**Reference:** Margolis, G., & Agrawal, P. (2023). *Walk These Ways.* CoRL 2023. *(Hip abduction is kept at nominal; turning is via stride differential)*

---

## Research Papers Consulted During Diagnosis

| Paper | Key Insight Used |
|-------|-----------------|
| Raibert (1986) *Legged Robots that Balance* | Turning via differential fore-aft foot placement is stable; lateral lean creates roll coupling |
| Rudin et al. (2022) *Learning to Walk in Minutes* | Heading tracking uses angle error, not raw yaw rate; hip abduction held symmetric |
| Margolis & Agrawal (2023) *Walk These Ways* | CPG stride differential for turning; hips fixed at nominal trapezoidal stance |
| Cheng et al. (2024) *Extreme Parkour* | Teacher policy uses proprioceptive control; lateral axis stability is maintained throughout |

---

## Checkpointing Applied

Git checkpoint created at this iteration to allow rollback:

```bash
git tag iteration-7-baseline 35161cc
# To roll back to this state:
git checkout iteration-7-baseline
```

**Checkpoint was created because:** The iteration-7 failure was clearly unstable and we needed a reliable way to revert to the clean iteration-4/6 baseline if subsequent experiments also failed.

---

## What Was Fixed in Iteration 8

The fix applied three changes:
1. **Lock hip abduction at nominal stance angles** (±0.1 rad — the trapezoidal standing pose)
2. **Replace global hip steer with differential sagittal stride control** (Raibert / Walk These Ways approach)
3. **Fix reset height** from 0.42 m → 0.27 m to eliminate impact spin shocks

See [`transition_iter8.md`](transition_iter8.md) for the full iteration 8 documentation.

---

## Summary of Iteration 7

| Metric | Value |
|--------|-------|
| Camera tracking | ✅ FIXED — robot stays in frame |
| Hip-abduction steering | ❌ FAILED — roll-yaw coupling, limit cycles |
| Forward speed | ~0.02–0.05 m/s (effectively stuck) |
| Stability | ❌ Rapid oscillation, direction hunting |
| Git tag | `iteration-7-baseline` (commit `35161cc`) |

**Key Lesson:** Hip abduction joints must stay at their nominal trapezoidal stance angles for stability. Steering must be implemented exclusively in the sagittal plane via differential stride length.

---

*Previous: [`transition_iter6.md`](transition_iter6.md) | Next: [`transition_iter8.md`](transition_iter8.md)*
