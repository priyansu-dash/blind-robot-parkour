"""
ppo.py
──────
Proximal Policy Optimisation trainer.

Closely mirrors rsl_rl/algorithms/ppo.py from the extreme-parkour
codebase.  Simplified for Phase 0-2 (no estimator, no depth encoder,
no DAgger loop, no wandb requirement).

The update() method:
  1. Iterates over mini-batches from RolloutStorage.
  2. Computes PPO surrogate loss + value loss + entropy bonus.
  3. Applies adaptive KL learning-rate schedule (same as original).
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, Optional

from .policy import ActorCritic
from .storage import RolloutStorage


class PPO:
    """
    PPO algorithm for the teacher policy.

    Parameters match rsl_rl's PPO constructor where possible so that
    hyper-parameter configs can be shared.
    """

    def __init__(
        self,
        actor_critic: ActorCritic,
        clip_param: float           = 0.2,
        num_learning_epochs: int    = 5,
        num_mini_batches: int       = 4,
        value_loss_coef: float      = 1.0,
        entropy_coef: float         = 0.01,
        learning_rate: float        = 2e-4,
        weight_decay: float         = 1e-4,
        max_grad_norm: float        = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str               = "adaptive",
        desired_kl: float           = 0.01,
        gamma: float                = 0.99,
        lam: float                  = 0.95,
        device: str                 = "cpu",
    ):
        self.device = device

        self.actor_critic         = actor_critic.to(device)
        self.optimizer            = optim.Adam(
            actor_critic.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.learning_rate        = learning_rate
        self.clip_param           = clip_param
        self.num_learning_epochs  = num_learning_epochs
        self.num_mini_batches     = num_mini_batches
        self.value_loss_coef      = value_loss_coef
        self.entropy_coef         = entropy_coef
        self.max_grad_norm        = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.schedule             = schedule
        self.desired_kl           = desired_kl
        self.gamma                = gamma
        self.lam                  = lam

        self.storage: RolloutStorage = None  # set via init_storage()
        self.iter                 = 0

    # ------------------------------------------------------------------

    def init_storage(
        self,
        num_envs: int,
        num_steps_per_env: int,
        obs_dim: int,
        action_dim: int,
        critic_obs_dim: int = 0,
    ):
        self.storage = RolloutStorage(
            num_envs, num_steps_per_env, obs_dim, action_dim, self.device,
            critic_obs_dim=critic_obs_dim,
        )

    def act(
        self,
        obs: torch.Tensor,
        critic_obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Sample action, record transition fields, return action tensor.
        Call this once per environment step during collection.
        """
        with torch.no_grad():
            action    = self.actor_critic.act(obs)
            value     = self.actor_critic.evaluate(critic_obs).squeeze(-1)
            log_prob  = self.actor_critic.get_actions_log_prob(action)
            action_mu  = self.actor_critic.action_mean
            action_sig = self.actor_critic.action_std

        self._last = dict(
            action=action, value=value, log_prob=log_prob,
            action_mu=action_mu, action_sig=action_sig,
        )
        return action

    def record_transition(
        self,
        obs: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        timeout: torch.Tensor,
        terminal_values: Optional[torch.Tensor] = None,
        critic_obs: Optional[torch.Tensor] = None,
    ):
        """
        Store the transition in the rollout buffer.
        obs : the pre-action observation at which action and value were computed (s_t).
        terminal_values : V(s_{t+1}) for environments that timed out.
        """
        last = self._last
        if terminal_values is not None:
            reward_boosted = reward + self.gamma * terminal_values * timeout.float()
        else:
            reward_boosted = reward

        self.storage.add_transition(
            obs         = obs,
            action      = last["action"],
            reward      = reward_boosted,
            done        = done,
            log_prob    = last["log_prob"],
            value       = last["value"],
            action_mu   = last["action_mu"],
            action_sig  = last["action_sig"],
            critic_obs  = critic_obs,
        )

    def compute_returns(self, last_obs: torch.Tensor):
        """
        Compute GAE returns.  Call at the end of each rollout.
        """
        with torch.no_grad():
            last_value = self.actor_critic.evaluate(last_obs).squeeze(-1)
        self.storage.compute_returns(last_value, self.gamma, self.lam)

    def update(self) -> dict:
        """
        PPO update over all mini-batches and epochs.
        Returns a dict of mean loss values for logging.
        """
        mean_value_loss     = 0.0
        mean_surrogate_loss = 0.0
        mean_entropy        = 0.0
        mean_kl             = 0.0
        n_updates           = 0

        for batch in self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        ):
            (
                obs_b, critic_obs_b, actions_b,
                target_values_b, advantages_b, returns_b,
                old_log_probs_b, old_mu_b, old_sigma_b,
                _hid, _masks,
            ) = batch

            # Forward pass
            self.actor_critic.act(obs_b)
            log_probs_b = self.actor_critic.get_actions_log_prob(actions_b)
            value_b     = self.actor_critic.evaluate(critic_obs_b).squeeze(-1)
            mu_b        = self.actor_critic.action_mean
            sigma_b     = self.actor_critic.action_std
            entropy_b   = self.actor_critic.entropy

            # Compute KL divergence for monitoring
            if self.schedule == "adaptive" and self.desired_kl is not None:
                with torch.no_grad():
                    kl = torch.sum(
                        torch.log(sigma_b / (old_sigma_b + 1e-5) + 1e-5)
                        + (old_sigma_b.pow(2) + (old_mu_b - mu_b).pow(2))
                          / (2.0 * sigma_b.pow(2))
                        - 0.5,
                        dim=-1,
                    )
                    mean_kl += kl.mean().item()

            # Surrogate (PPO-clip) loss
            ratio          = torch.exp(log_probs_b - old_log_probs_b)
            surrogate      = -advantages_b * ratio
            surrogate_clip = -advantages_b * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clip).mean()

            # Value loss
            if self.use_clipped_value_loss:
                value_clip  = target_values_b + (value_b - target_values_b).clamp(
                    -self.clip_param, self.clip_param
                )
                value_loss  = torch.max(
                    (value_b - returns_b).pow(2),
                    (value_clip - returns_b).pow(2),
                ).mean()
            else:
                value_loss  = (returns_b - value_b).pow(2).mean()

            # Total loss
            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_b.mean()
            )
            # Anchor: keep the action mean close to a frozen reference policy on selected states
            # (e.g. gap zones), so that other skills can change without moving these ones.
            anchor = getattr(self, "anchor_policy", None)
            if anchor is not None and self.anchor_coef > 0.0:
                mask = self.anchor_mask(obs_b)
                if bool(mask.any()):
                    with torch.no_grad():
                        ref = anchor.act_inference(obs_b[mask])
                    anchor_loss = (mu_b[mask] - ref).pow(2).sum(dim=-1).mean()
                    loss = loss + self.anchor_coef * anchor_loss
                    self.last_anchor_loss = float(anchor_loss.item())

            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                self.actor_critic.parameters(), self.max_grad_norm
            )
            self.optimizer.step()

            mean_value_loss     += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy        += entropy_b.mean().item()
            n_updates           += 1

        n = max(1, n_updates)
        # Adaptive KL learning-rate schedule — update ONCE per iteration
        if self.schedule == "adaptive" and self.desired_kl is not None:
            avg_kl = mean_kl / n
            if avg_kl > self.desired_kl * 2.0:
                self.learning_rate = max(5e-5, self.learning_rate / 1.5)
            elif 0.0 < avg_kl < self.desired_kl / 2.0:
                self.learning_rate = min(1e-2, self.learning_rate * 1.5)
            for pg in self.optimizer.param_groups:
                pg["lr"] = self.learning_rate

        self.storage.clear()
        self.iter += 1

        return {
            "value_loss":     mean_value_loss     / n,
            "surrogate_loss": mean_surrogate_loss / n,
            "entropy":        mean_entropy        / n,
            "learning_rate":  self.learning_rate,
        }
