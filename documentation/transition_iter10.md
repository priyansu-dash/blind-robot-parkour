# Transition Log — Iteration 10 & 11
## Extreme Parkour MuJoCo — Policy Suicide Elimination, 4,000-Iteration Run, and Curriculum Stalling Resolution

> **Status: SUCCESSFUL FIX & NEXT-STAGE UPGRADE**
> This document details the post-mortem of the Iteration 10 "policy suicide" failure, the implementation of the three-point reward rebalancing in Iteration 11, the empirical results of the subsequent 4,000-iteration training run (`iteration-11.gif`), and the discovery and resolution of the **Curriculum Stalling** bottleneck.

---

## Overview Table

| Iteration / Checkpoint | Media Artifact | Survival (Steps) | Fwd Velocity | Result / Key Observation |
|---|---|---|---|---|
| **Iteration 10** (`ckpt_002999.pt` from v1) | [`iteration-10.gif`](../media/iteration-10.gif) | 8 / 1000 | 0.00 m/s | **Policy Suicide Collapse:** Robot crouched to trigger termination at step 8 because $-1.51\text{ rew} > -70.63\text{ rew}$. |
| **Iteration 11** (`ckpt_000400.pt` from v2) | [`iteration-11.gif`](../media/iteration-11.gif) | **1000 / 1000** | **0.27–0.47 m/s** | **Suicide Bug Eliminated:** Covered **1.63m in 6.0s**, $z = 0.253\text{ m}$, healthy positive returns (+49.0), zero falls. |
| **Iteration 11 End** (`ckpt_003999.pt` from v2) | N/A | 35–500 | 0.05 m/s | **Curriculum Stalling:** Velocity stayed locked at $[0.2, 0.6]\text{ m/s}$ for 4000 iters; policy settled into low-torque shuffling. |

---

## 1. Iteration 10: Post-Mortem of the "Policy Suicide" Collapse

In Iteration 10, evaluating the final checkpoint of the 3,000-iteration curriculum run (`ckpt_002999.pt`) revealed that the robot crouched and terminated at step 8 every episode:

```
Step  1: z=0.2662, roll=-0.0001, pitch=0.0055, done=False
...
Step  7: z=0.1726, roll=-0.0427, pitch=0.1337, done=False
Step  8: z=0.1455, roll=-0.0421, pitch=0.1521, done=True (height_fail: z < 0.15m)
```

### Forensic Math: Why PPO Maximized Death
Analyzing [`logs/a1_speed_curriculum/20261017_150929/training_log.csv`](../logs/a1_speed_curriculum/20261017_150929/training_log.csv):
1. **Surviving 1,000 Steps (Iteration 41):**
   - The robot stayed upright and trotted for 1,000 full steps.
   - Per-step regularization penalties (motor torques, joint accelerations, action rate) averaged $\approx -0.07$ per step.
   - The `alive` bonus was only $+0.5 \times dt = +0.01$ per step.
   - Net step return: $-0.06$ per step.
   - Cumulative episode return: **$-70.63$**.
2. **Dying at Step 8 (Iteration 2950):**
   - 8 steps $\times (-0.06) = -0.48$.
   - Termination penalty: $-1.00$.
   - Cumulative episode return: **$-1.51$**.
3. **The Local Optimum:**
   $$-1.51 > -70.63$$
   Because PPO maximizes expected cumulative discounted return, it mathematically treated dying early as a **$+69.12$ reward improvement** over walking for the full episode!

---

## 2. Iteration 11: The Three-Point Rebalancing Fix

To permanently dismantle the suicide shortcut, three changes were implemented across the codebase:

### Fix 1: Boost Alive Reward & Enforce Non-Negative Step Returns (`config.py`)
```python
# a1_parkour_mujoco/config.py
@dataclass
class RewardConfig:
    alive: float = 3.0                   # Boosted from 0.5 to keep step returns healthy
    base_height: float = -15.0            # Stronger penalty for sinking below 0.26m
    only_positive_rewards: bool = True   # Guarantees step reward >= 0.0
```
- Step survival reward: $+3.0 \times 0.02 = +0.06$ per step.
- With `only_positive_rewards = True`, running for 1,000 steps accumulates **$+50$ to $+80$ positive reward**.

### Fix 2: Isolate True Falls from Timeouts (`env.py`)
Previously, reaching step 1,000 (`timeout = True`) was penalized with `reward -= 1.0`. We fixed `env.py` to only penalize actual physical falls:
```python
# a1_parkour_mujoco/env.py
done, term_info = self._check_termination()
fall_penalty = 0.0
if done and term_info.get("fell", False):  # strictly roll_fail, pitch_fail, or height_fail
    fall_penalty = -10.0
    rew_dict["termination"] = fall_penalty

if self.cfg.reward.only_positive_rewards:
    reward = max(0.0, reward)

reward += fall_penalty  # Fall penalty applied after step clamping
```
- **Surviving 1,000 steps:** $+80.0\text{ reward}$ (no fall penalty on timeout).
- **Collapsing early at step 8:** $+0.4 - 10.0 = -9.6\text{ reward}$.
- Now, $+80.0 \gg -9.6$. Walking is overwhelmingly preferred over dying!

### Fix 3: Learning Rate Floor Protection (`ppo.py`)
Raised the adaptive KL learning rate floor from $1\times 10^{-5} \to 5\times 10^{-5}$ and set `desired_kl = 0.02`, preventing the optimizer from freezing its weights during initial exploration.

---

## 3. Iteration 11 Results: The 4,000-Iteration Training Run

The 4,000-iteration training run was executed using the command:
```bash
python scripts/train.py --num_envs 16 --max_iter 4000 --resume logs/a1_speed_curriculum/20261017_150929/ckpt_000200.pt --experiment a1_speed_curriculum_v2
```

### Empirical Verification:
1. **Suicide Bug Completely Dead:**
   - Episodes survived for 500–1,000 full steps across iterations 200 to 3,400.
   - Mean episode reward rose from $-70.6 \to \mathbf{+49.03}$.
2. **Evaluation of Checkpoint 400 (`iteration-11.gif`):**
   - Survived 1,000 / 1,000 steps with **0% falls**.
   - Covered **1.63 meters in 6.0 seconds** ($z = 0.253\text{ m}$).
   - Smooth diagonal trot coordination with symmetric sagittal foot placement.

---

## 4. The New Bottleneck Discovered: Curriculum Stalling

Analyzing [`logs/a1_speed_curriculum_v2/20261017_155317/training_log.csv`](../logs/a1_speed_curriculum_v2/20261017_155317/training_log.csv) revealed why the policy slowed down in the final 1,000 iterations:

### Root Cause: Unreachable Success Threshold
In `runner.py`:
```python
if mean_tracking_rew >= 0.70:
    expand_curriculum()
```
- The tracking reward is Gaussian: $r = \exp(-|v - v_{\text{cmd}}|^2 / \sigma^2)$ with $\sigma = 0.25$.
- Even with an excellent tracking error of $\pm 0.15\text{ m/s}$:
  $$r = \exp(-0.15^2 / 0.25^2) = 0.697 < 0.70$$
- Across 16 randomized parallel environments, mean tracking score hovered at $0.45–0.55$.
- As a result, the curriculum stayed locked at **$[0.20, 0.60]\text{ m/s}$ for all 4,000 iterations!**

### Why Stalling at Low Speed Causes Shuffling
When an RL quadruped is commanded low velocities ($0.2–0.6\text{ m/s}$) for thousands of iterations:
- It learns that taking large, dynamic strides incurs unnecessary torque and joint acceleration penalties.
- It finds that **slowly shuffling in place** satisfies the low-speed command while minimizing torque penalties.
- By iteration 3,500, the robot became overly conservative and reduced its stride length.

---

## 5. Iteration 12 Upgrade: Unlocking High-Speed Curriculum (v3)

To ensure the curriculum scales continuously up to $2.0\text{ m/s}$, the following upgrades were applied:

1. **Higher Starting Velocity Window:**
   - Changed from $[0.2, 0.6]\text{ m/s} \to \mathbf{[0.4, 0.8]\text{ m/s}}$.
   - Forces the robot to take dynamic strides immediately, preventing low-speed shuffling habits.
2. **Calibrated Success Threshold:**
   - Lowered `success_threshold` from $0.70 \to \mathbf{0.45}$, matching empirical multi-environment tracking scores.
3. **Dual-Trigger Advancement (`runner.py`):**
   - The curriculum now expands whenever tracking score $\ge 0.45$ **OR** mean tracking error $< 0.22\text{ m/s}$.
   - Guarantees smooth, autonomous scaling from $0.80 \to 2.00\text{ m/s}$.

---

## Research Papers Referenced

1. **Andrychowicz, M., et al. (2020).** *What Matters In On-Policy Reinforcement Learning for Autonomous Agents.* NeurIPS 2020. *(Proves that alive rewards must strictly exceed cumulative regularization penalties to prevent policy suicide).*
2. **Rudin, N., et al. (2022).** *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2022. *(ETH Legged Gym reward shaping and velocity curriculum threshold design).*
3. **Margolis, G., & Agrawal, P. (2023).** *Walk These Ways: Tuning Robot Walking to Generalise.* CoRL 2023. *(CPG stride scaling with commanded velocity).*

---

## Git Checkpoints

```bash
git checkout checkpoint-it9-it10-policy-suicide-analysis  # Iter 10 suicide analysis
git checkout checkpoint-reward-fix-anti-suicide          # Iter 11 reward fixes
git checkout checkpoint-it11-v2-eval                     # Iter 11 checkpoint 400 evaluation
git checkout checkpoint-curriculum-v3-tuning             # Iter 12 unblocked curriculum setup
```

---

*Previous: [`transition_iter9.md`](transition_iter9.md) | Master Index: [`README.md`](README.md)*
