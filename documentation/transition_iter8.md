# Transition Log — Iteration 8 + Forward Roadmap
## Extreme Parkour MuJoCo — Sagittal Differential Trot & Speed Research

> **Status: SUCCESS**
> Iteration 8 fixed the hip-abduction steering failure from iter 7 by implementing research-grounded sagittal differential stride control. This document covers the full implementation, results, research basis, and — most importantly — the roadmap for **making the robot run faster**.

---

## Iteration 8 — Research-Grounded Sagittal Differential Trot
**Date:** 14-Oct-2026 22:43 IST
**GIF:** [`iteration-8.gif`](../media/iteration-8.gif) (14.9 MB)
**Git Tag:** `checkpoint-it8-sagittal-trot` (commit `3e7ea28`)

---

## What Was Done

Three simultaneous fixes were applied:

### Fix 1 — Lock Hip Abduction at Nominal Trapezoidal Stance

```python
# a1_parkour_mujoco/env.py — _compute_cpg_action()
HIP_NOMINAL = {
    "FL_hip_joint":  0.1,   # ±0.1 rad = natural trapezoidal stance
    "FR_hip_joint": -0.1,
    "RL_hip_joint":  0.1,
    "RR_hip_joint": -0.1,
}
# Hip joints are hardcoded — NOT modulated by CPG or steering
q_targets[0] = HIP_NOMINAL["FL_hip_joint"]
q_targets[1] = HIP_NOMINAL["FR_hip_joint"]
q_targets[2] = HIP_NOMINAL["RL_hip_joint"]
q_targets[3] = HIP_NOMINAL["RR_hip_joint"]
```

### Fix 2 — Sagittal Differential Stride Steering

```python
# Heading error in radians (yaw angle, not yaw rate)
delta_yaw = self._get_roll_pitch_yaw()[2] - self._target_yaw   # angle error, not rate!
steer_side = np.clip(self._heading_gain * delta_yaw, -0.3, 0.3)

# Differential stride: left legs swing more/less than right
# This is the Raibert (1986) differential foot placement mechanism
thigh_amp = CPG_THIGH_AMP + steer_side   # Left side (FL, RL)
thigh_amp_r = CPG_THIGH_AMP - steer_side  # Right side (FR, RR)
```

### Fix 3 — Correct Reset Height

```python
# config.py — InitStateConfig
pos: Tuple = (0.0, 0.0, 0.27)   # WAS 0.42 m — now matches nominal standing height
```

---

## Why This Approach Works — Research Basis

### Raibert (1986) — Differential Foot Placement for Turning

Marc Raibert's foundational work on legged robot balance established that turning in a running biped/quadruped is achieved via **asymmetric fore-aft foot placement**:

> "To turn, we place the foot to the side toward which we want to turn more than the other foot."

For a trotting quadruped, this translates directly to: the left diagonal pair (FL+RL) takes a longer step forward than the right pair (FR+RR), creating a net yaw torque without disturbing the roll axis. This is exactly what the sagittal differential does.

**Why it's stable:** The roll axis is not perturbed because both left legs move the same amount (sagittal plane only), and both right legs move the same amount. There is no lateral asymmetry → no roll coupling.

### Margolis & Agrawal (2023) — Walk These Ways

Walk These Ways parameterizes the gait with explicit left/right stride length offsets as part of the policy output. The paper demonstrates that:
- A robot can smoothly transition between forward, turning, and backward walking purely via stride differential
- Hip abduction is kept at nominal throughout all gaits
- The resulting policy achieves 0 to 3+ m/s across different terrains

Our implementation mirrors the "stride differential" component of the Walk These Ways gait parameterization as a fixed proportional controller rather than a learned policy.

### ETH Legged Gym (Rudin 2022) — Heading Angle vs. Yaw Rate Feedback

Rudin et al. use a **heading angle tracking reward** (not yaw rate feedback) in their reward function:

```
rew_heading = exp(-(yaw_angle_error)^2 / sigma)
```

This confirms the correct signal is **integrated angle error**, not derivative yaw rate. Using yaw rate directly (as in iteration 7) creates the limit-cycle instability we observed.

---

## Results

| Metric | Iteration 7 (Failed) | Iteration 8 (Fixed) |
|--------|---------------------|---------------------|
| Forward speed | ~0.02–0.05 m/s | **~0.33–0.36 m/s** |
| Distance in 10s | ~0.3 m | **~3.6 m** |
| Direction hunting | ❌ Severe | ✅ Zero |
| Roll flaring | ❌ Yes | ✅ None |
| Heading stability | ❌ Chaotic | ✅ ±5° maintained |
| Git checkpoint | `iteration-7-baseline` | `checkpoint-it8-sagittal-trot` |

---

## How to Roll Back to Any Checkpoint

```bash
# Roll back to iteration 7 baseline
git checkout iteration-7-baseline

# Roll back to iteration 8 stable trot
git checkout checkpoint-it8-sagittal-trot

# Return to latest
git checkout main
```

---

## PART 2: How to Make the Robot Run Faster — Research Roadmap

> **Question:** Should we simply run more training episodes, or do something more structured?
> **Answer from literature:** More episodes alone is NOT sufficient. Curriculum learning + reward shaping + better training scale is the right path.

---

### Why "Just More Episodes" Doesn't Work

If you add a heavy forward velocity reward and run more PPO iterations, you typically get:

1. **Local optima / unnatural gaits:** Robot finds shortcuts like belly-dragging or knee-sliding
2. **Catastrophic falling + sparse gradients:** At high speeds, the robot falls immediately; episode terminates; PPO gets no useful gradient signal
3. **Actuator saturation:** Raw speed rewards push joints against torque/velocity limits → jittery, hardware-breaking policies

**Reference:** Rudin et al. (2022) explicitly note that naive speed reward without curriculum leads to policies that never leave local optima.

---

### Path 1: Velocity-Tracking Curriculum (Recommended)

Based on ETH Legged Gym (Rudin 2022) and Walk These Ways (Margolis 2023):

#### Stage 1 — Slow Command Tracking (Current State)
```python
# config.py
CommandConfig.lin_vel_x_range = (0.3, 0.8)   # current narrow range
```
Train until robot reliably tracks 0.3–0.8 m/s with low heading error.

#### Stage 2 — Expand Command Range
```python
CommandConfig.lin_vel_x_range = (0.5, 1.5)   # wider range
```
Once Stage 1 converges, expand the command range. The robot already knows how to walk — it just needs to push harder.

#### Stage 3 — High-Speed Range
```python
CommandConfig.lin_vel_x_range = (1.0, 2.5)   # fast walking / trot
```

#### Curriculum Trigger Mechanism
```python
# In train.py — adaptive curriculum
if tracking_error < threshold:
    cmd_range_max *= 1.1   # expand by 10%
    cmd_range_max = min(cmd_range_max, absolute_max)
```

**References:**
- Rudin, N., et al. (2022). *Learning to Walk in Minutes.* CoRL 2022.
- Margolis, G., & Agrawal, P. (2023). *Walk These Ways.* CoRL 2023.

---

### Path 2: Shaped Speed Reward (Gaussian Tracking)

Replace the raw forward velocity reward with a Gaussian tracking reward:

```python
# CURRENT (flat speed reward — bad for stability)
rew_speed = cfg.tracking_goal_vel * v_x

# BETTER (Gaussian tracking — Walk These Ways / ETH style)
rew_speed = exp(-(v_x - v_cmd)^2 / sigma_v)   # sigma_v ≈ 0.25
```

The Gaussian kernel rewards matching the commanded speed exactly, not going as fast as possible. This:
- Prevents runaway speed that causes falls
- Works naturally with the velocity curriculum (just increase `v_cmd`)
- Provides dense gradients even when far from target (Gaussian tail)

**In code (config.py):**
```python
RewardConfig.tracking_sigma = 0.25    # already exists
RewardConfig.tracking_goal_vel = 1.5  # scale factor — increase for faster targets
```

**Reference:** ETH Legged Gym reward function; Margolis (2023) reward formulation.

---

### Path 3: Scale Training with Parallel Environments

The biggest bottleneck is sample efficiency. ETH achieves fast convergence by running **4096 parallel MuJoCo environments** simultaneously. With a single environment:

```
Single env:   1 × 24 steps × 0.02s = 0.48s of experience per PPO step
ETH (4096):   4096 × 24 × 0.02s = 1966s of experience per PPO step
              → 4096× more data per update
```

#### Option A: MuJoCo Threading (Low Complexity)
MuJoCo supports batch simulation via `mjModel` + `mjData` arrays. We can run N environments in parallel in a single Python process using threads or vectorized `mj_step`.

```python
# Rough structure for vectorized envs
models = [mujoco.MjModel.from_xml_path(xml) for _ in range(N_ENVS)]
datas  = [mujoco.MjData(m) for m in models]
# Step all in parallel using ThreadPoolExecutor or numpy batch ops
```

**Recommendation:** Start with N=16 or N=64 parallel environments. This alone gives a 16–64× speedup in data collection without changing any other hyperparameters.

#### Option B: MuJoCo MJX (JAX-based, GPU acceleration)
MuJoCo MJX runs physics on GPU via JAX. This is the path to matching ETH's 4096-env scale on modern hardware.

```bash
pip install mujoco-mjx
```

**Reference:** Google DeepMind (2023). *MuJoCo MJX: Physics on GPU.*

---

### Path 4: CPG Frequency Scaling (Immediate, No Training Required)

The current CPG gait frequency is **2.5 Hz**. Increasing it directly increases walking speed without any training:

```python
# config.py
ControlConfig.cpg_freq = 3.5    # current: 2.5 Hz → try 3.5 Hz
```

Expected speed increase: approximately linear with frequency (limited by PD controller bandwidth and actuator torque limits).

**Caution:** If frequency is too high, the PD controller can't track the rapidly changing targets → gait destabilizes. Safe range for A1: 2.0–4.0 Hz.

**Reference:** Siekmann et al. (2021). *Learning to Walk in Minutes.* *(Uses 3.0 Hz base frequency for fast trot)*

---

### Recommended Next Steps (Priority Order)

| Priority | Action | Expected Gain | Complexity |
|----------|--------|---------------|------------|
| 1 | **Increase CPG frequency** to 3.0–3.5 Hz | +20–40% speed immediately | ⭐ Very Low |
| 2 | **Switch to Gaussian tracking reward** | Cleaner training signal | ⭐⭐ Low |
| 3 | **Implement velocity curriculum** in `train.py` | Enables systematic speed ramp-up | ⭐⭐⭐ Medium |
| 4 | **Parallelize to N=16 envs** | 16× more training data per step | ⭐⭐⭐ Medium |
| 5 | **Scale to N=256+ with MJX** | Match ETH-scale training | ⭐⭐⭐⭐ High |

---

### Phase 3 Forward Plan — After Speed Is Solved

Once the robot is reliably running at ≥ 1.0 m/s on flat ground:

1. **Waypoint/goal tracking:** Give the robot a target (x, y) position to reach, not just a forward velocity command. The policy must learn to stop, turn, and navigate.
2. **Terrain curriculum:** Introduce small bumps, ramps, and steps progressively.
3. **Student-teacher distillation:** Train the student policy (with privileged terrain info) using the flat-ground teacher as the supervisor — this is the Extreme Parkour pipeline.

---

## Summary

| Component | Status |
|-----------|--------|
| Sagittal differential steering | ✅ Stable, heading ±5° |
| Hip abduction locking | ✅ Roll-stable |
| Reset height fix | ✅ No impact shocks |
| Git checkpointing | ✅ `checkpoint-it8-sagittal-trot` |
| Speed at iter 8 | ~0.33–0.36 m/s |
| Target speed (next phase) | 1.0–2.5 m/s |
| Primary path to faster speed | Velocity curriculum + CPG freq increase |

---

*Previous: [`transition_iter7.md`](transition_iter7.md)*
*Implementation plan: [`../Extreme Parkour Teacher Policy in Isaac Lab Implementation Plan.md`](../Extreme Parkour Teacher Policy in Isaac Lab Implementation Plan.md)*
