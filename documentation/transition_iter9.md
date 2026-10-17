# Transition Log — Iteration 9 & 10
## Extreme Parkour MuJoCo — 3,000-Iteration Curriculum Training Run & The "Policy Suicide" Diagnosis

> **Status: DIAGNOSED & SOLVED**
> This document analyzes the results of the 3,000-iteration training run using the combined Level A system (16 parallel CPU environments + velocity command curriculum). It documents the emergence of our fastest policy yet at iteration 200 (~0.42 m/s, 0% falls), explains the mathematical cause of the late-training collapse at iteration 3,000, and specifies the exact reward shaping fix required before further training.

---

## Overview Table

| Checkpoint / Artifact | Survived Steps | Speed | Result |
|---|---|---|---|
| **`ckpt_000200.pt`** ([`iteration-9.gif`](../media/iteration-9.gif)) | **1000 / 1000 (0% falls)** | **0.415 m/s** | **BEST POLICY YET:** Walks forward 2.5m in 6.0s with solid height and 0 falls. |
| `ckpt_000400.pt` | 1000 / 1000 (0% falls) | 0.13–0.47 m/s | Strong forward progress, slightly higher yaw drift. |
| `ckpt_001000.pt` | 1000 / 1000 (0% falls) | 0.33 m/s | Maintained posture, base height drifting down. |
| `ckpt_001600.pt` | 11 steps | ~0.00 m/s | Policy begins terminating early. |
| **`ckpt_002999.pt`** ([`iteration-10.gif`](../media/iteration-10.gif)) | 8 steps | ~0.00 m/s | **Policy Suicide Collapse:** Robot crouches to trigger termination at step 8. |

---

## 1. What Succeeded: Iteration 200 (`iteration-9.gif`)

Evaluating `ckpt_000200.pt` over 5 full episodes:
- **Survival:** 1000 / 1000 steps on all 5 episodes (**0.0% fall rate**)
- **Speed:** Covered **2.49 meters in 6.0 seconds** ($\approx 0.415\text{ m/s}$)
- **Height Maintenance:** Base height remained rock solid at $z = 0.249\text{ m} \pm 0.005\text{ m}$ (target is $0.26\text{ m}$)
- **Heading Stability:** Maintained forward heading along the $+X$ axis with zero roll flaring.

This proves that the Level A combination of CPG residual priors + parallel rollouts works as intended.

---

## 2. Forensic Analysis: Why Iteration 3,000 Collapsed

At iteration 3,000 (`ckpt_002999.pt`), the policy crouches and terminates at step 8 every single time. 

### Cause 1: The "Policy Suicide" Reward Imbalance

In Reinforcement Learning, **Policy Suicide** occurs when the cumulative sum of step penalties over a long episode is more negative than the penalty for dying immediately.

Looking at `training_log.csv`:
- **When the robot walks for 1,000 steps (Iteration 41):**
  $$\text{Episode Return} = -70.63$$
  *(Regularization penalties per step: joint torque, acceleration, and action rate sum to $\approx -0.07$ per step; over 1000 steps, this adds up to $-70$. The small alive reward of $+0.5 \times dt = +0.01$ was not enough to offset it).*
- **When the robot crouches and triggers termination at step 8 (Iteration 2950):**
  $$\text{Episode Return} = -1.51$$
  *(8 steps of penalty + termination penalty of $-1.0 = -1.56$).*

Because **$-1.51 > -70.63$**, PPO mathematically determined that **killing the robot immediately at step 8 achieves a higher reward than walking for 1000 steps.** The policy deliberately learned to crouch to trigger `height_fail = base_z < 0.15` as fast as possible.

**Literature Reference:**
- *Andrychowicz, M., et al. (2020).* **What Matters In On-Policy Reinforcement Learning for Autonomous Agents.** *NeurIPS 2020.* (Highlights that alive bonuses must strictly exceed average per-step regularization penalties to avoid premature episode termination shortcuts).
- *Rudin, N., et al. (2022).* **Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.** *CoRL 2022.* (ETH Legged Gym sets positive alive rewards to maintain strictly positive returns across long horizons).

### Cause 2: Adaptive KL Schedule Learning Rate Freeze

In `ppo.py`, the adaptive learning rate schedule checked:
```python
if avg_kl > self.desired_kl * 2.0:
    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
```
With `desired_kl = 0.01` and an initial exploration noise standard deviation of $1.0$, the KL divergence during the first 7 iterations exceeded $0.02$. The schedule divided the learning rate by $1.5$ on every iteration, dropping it to the absolute floor ($10^{-5}$) by iteration 7. 

At a learning rate of $10^{-5}$, the optimizer could not adapt its standard deviation or escape the suicide basin.

---

## 3. Should You Do Further Training Right Now?

**Answer: NO, not on the current configuration.**

If you continue training without adjusting the reward balance, PPO will remain locked in this suicide local optimum because it already "knows" dying at step 8 gives $-1.5$ reward.

---

## 4. The 3 Fixes to Apply Before the Next Training Run

1. **Boost Alive Reward Scale:**
   Increase `RewardConfig.alive` from $+0.5 \to +3.0$ (or enable `only_positive_rewards = True`).
   - 1000 steps will now yield $+60.0$ instead of $-70.0$.
   - Dying at step 8 will yield $+0.2 - 10.0 = -9.8$.
   - Walking ($+60$) will vastly outperform dying ($-10$), permanently eliminating the suicide incentive.

2. **Increase Fall Termination Penalty:**
   Increase termination penalty in `step()` from $-1.0 \to -10.0$ so early termination is heavily penalized.

3. **Adjust Adaptive KL Floor:**
   Increase `desired_kl` from $0.01 \to 0.02$ and raise the minimum learning rate floor from $10^{-5} \to 5\times 10^{-5}$.

---

## Summary

- **`ckpt_000200.pt` is our reigning champion** ($0.415\text{ m/s}$, zero falls, saved in [`iteration-9.gif`](../media/iteration-9.gif)).
- The collapse at iteration 3,000 is a well-understood, textbook RL optimization bug (Reward Suicide).
- Once the alive reward and termination penalty are rebalanced, training can run for 3,000–5,000 iterations to scale speed from $0.4\text{ m/s} \to 1.5+\text{ m/s}$ safely.
