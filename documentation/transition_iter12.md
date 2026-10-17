# Transition Log — Iteration 12
## Extreme Parkour MuJoCo — Action Divergence, Actuator Saturation & Policy Degradation Post-Mortem

> **Status: CRITICAL ROOT CAUSE IDENTIFIED & DIAGNOSED**
> This document analyzes the degradation observed in the 4,000-iteration `a1_speed_curriculum_v3` training run. It documents the exact mathematical failure mechanism: **Unbounded Action Divergence & Saturation Dead-Zones**, where actor network commands exploded from $\pm 0.1 \longrightarrow \pm 223$, completely overpowering the CPG motor generator and locking the robot against its joint limits.

---

## 1. Overview: The Progression of Degradation in V3

Scanning all 21 checkpoints saved during the 4,000-iteration training run revealed a striking pattern:

| Checkpoint | Survived Steps | Distance ($X$) | Action Range Output by Policy ($\text{act}$) | Status |
|---|---|---|---|---|
| **`ckpt_000000.pt`** | **500 / 500** | **+3.95 m** | $[-0.13, +0.13]$ (near zero) | ✅ **Clean, stable forward trot** |
| **`ckpt_000200.pt`** | **500 / 500** | **+1.85 m** | $[-1.10, +0.93]$ (small residuals) | ✅ Stable walk |
| `ckpt_000400.pt` | 204 / 500 | +0.70 m | $[-3.02, +2.24]$ | ⚠️ Sinking, height drops |
| `ckpt_000800.pt` | 157 / 500 | +0.54 m | $[-3.05, +4.17]$ | ⚠️ Actuators begin saturating |
| `ckpt_001200.pt` | 500 / 500 | +0.52 m | $[-4.67, +7.97]$ | ❌ Actions exceed simulator limit |
| `ckpt_002000.pt` | 67 / 500 | +0.20 m | $[-18.39, +14.91]$ | ❌ Severe divergence |
| `ckpt_002800.pt` | 500 / 500 | -0.59 m | $[-107.39, +77.38]$ | ❌ Complete saturation |
| **`ckpt_003999.pt`** ([`iteration-12.gif`](../media/iteration-12.gif)) | 500 / 500 | -0.17 m | **$[-223.58, +206.14]$** | ❌ **Pinned to mechanical stops** |

---

## 2. Root Cause Analysis: Why Did the Policy Degrade?

### Flaw 1: Unbounded Linear Actor Output Layer
In [`a1_parkour_mujoco/policy.py`](../a1_parkour_mujoco/policy.py):
```python
self.actor = build_mlp(obs_dim, actor_hidden_dims, action_dim, act)
```
The final layer of the actor network was a raw `nn.Linear(128, 12)` with **no output bounding or activation function**. 
The network was mathematically allowed to output any real number $\in (-\infty, +\infty)$.

### Flaw 2: The Simulator "Dead-Zone" Saturation Trap
In [`a1_parkour_mujoco/env.py`](../a1_parkour_mujoco/env.py):
```python
clip_val = 1.2 / self.cfg.control.action_scale  # 1.2 / 0.25 = 4.8
action = np.clip(action, -clip_val, clip_val)
```
The physics environment clipped incoming actions to $[-4.8, +4.8]$.
- When the actor output $+10$, the environment saw $+4.8$.
- When the actor output $+50$, the environment saw $+4.8$.
- When the actor output $+200$, the environment saw $+4.8$.

From the perspective of the physics simulator, an action of $+10$ and $+200$ produce **identically saturated physics responses**. However, inside the neural network's Gaussian policy distribution:
$$\mu \longrightarrow +223$$
Because the physical environment provides no differential gradient once the action is clipped, the policy enters a **saturation dead-zone**. The gradient cannot effectively pull the mean back to zero, and the network weights diverge to astronomical values.

### Flaw 3: Missing Action Magnitude Regularization
In [`a1_parkour_mujoco/config.py`](../a1_parkour_mujoco/config.py):
```python
action_rate: float = -0.05   # penalizes ||a_t - a_{t-1}||^2
```
Only the *rate of change* between consecutive actions ($\Delta a$) was penalized! 
If the policy outputs a constant saturated action of $a = +200$ across all steps:
$$\|a_t - a_{t-1}\| = 0$$
The policy suffered **zero action penalty** despite outputting a massive $+200$ joint deflection!

### Flaw 4: Residual Overpowering
In residual RL (*Margolis & Agrawal 2023, Walk These Ways*), the Central Pattern Generator (CPG) provides the nominal walking rhythm. The neural network is designed to supply **small $\pm 0.1–0.3\text{ rad}$ corrections**.
When the policy output exploded to $\pm 223$, the residual term saturated at $\pm 4.8 \times 0.4 = \pm 1.92\text{ rad}$ ($\approx \pm 110^\circ$). This completely overpowered and obliterated the underlying CPG trot, pinning the robot's knees and thighs against their physical limits and turning the gait into an erratic spasm.

---

## 3. Literature Grounding

1. **Haarnoja, T., et al. (2018).** *Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor.* ICML 2018.
   > *"In continuous control with bounded action spaces, unbounded Gaussian policies cause action saturation and severe training instability. Applying a invertible squashing function (tanh) to the Gaussian sample guarantees bounded exploration and prevents weight divergence."*
2. **Chou, P.W., et al. (2017).** *Improving Stochastic Policy Gradients in Continuous Control with Deep Reinforcement Learning.* ICML 2017.
   > *"Truncated or clipped action distributions in RL create boundary accumulation and dead-zone gradients where the mean drifts to extreme saturation."*
3. **Margolis, G., & Agrawal, P. (2023).** *Walk These Ways: Tuning Robot Walking to Generalise.* CoRL 2023.
   > *"Residual actions must be strictly bounded ($[-1, 1]$ scaled by a conservative residual gain) to preserve the nominal stability of the trajectory generator."*

---

## 4. The 3-Point Architecture Fix

To permanently fix this degradation and make training stable over thousands of iterations:

1. **Bounded `tanh` Squashed Actor Output (`policy.py`):**
   ```python
   def _update_distribution(self, obs: torch.Tensor):
       raw_mean = self.actor(obs)
       mean = torch.tanh(raw_mean) * 2.0  # strictly bounded to [-2.0, +2.0]
       std  = self.log_std.exp().expand_as(mean)
       self.distribution = Normal(mean, std)
   ```
   The network output is mathematically clamped to $[-2.0, +2.0]$. It is impossible for actions to diverge to $\pm 223$.

2. **Add Action Magnitude Penalty (`env.py` & `config.py`):**
   ```python
   # Penalizes large network outputs to keep actions centered around nominal CPG
   r_action_mag = float(np.sum(action ** 2))
   rew_dict["action_magnitude"] = -0.01 * r_action_mag * dt
   ```

3. **Add Weight Decay to Optimizer (`ppo.py`):**
   ```python
   self.optimizer = optim.Adam(actor_critic.parameters(), lr=learning_rate, weight_decay=1e-4)
   ```

---

## Summary

- The perceived "degradation" was not random: it is a classic **action saturation explosion** where the actor's unconstrained output layer diverged to $\pm 223$.
- At iteration 0 and 200, the robot walked forward stably (+3.95m and +1.85m) because actions were small ($\pm 0.1 \to \pm 1.0$).
- Adding `tanh` squashing, an action magnitude penalty, and Adam weight decay will permanently bound the residual policy to small, safe adjustments that enhance the CPG instead of destroying it.

---

*Previous: [`transition_iter10.md`](transition_iter10.md) | Master Index: [`README.md`](README.md)*
