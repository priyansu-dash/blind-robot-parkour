"""
storage.py
──────────
Rollout buffer for on-policy PPO.

Mirrors rsl_rl/storage/rollout_storage.py but without Isaac Gym tensor
gymnastics.  Everything is plain PyTorch.

Stored per transition:
  obs, actions, rewards, dones, log_probs, values, action_mean, action_std

After collection, compute_returns() fills advantages and returns using
Generalised Advantage Estimation (GAE).
"""

from typing import Generator, Tuple
import torch


class RolloutStorage:
    """
    On-policy rollout buffer.

    Parameters
    ----------
    num_envs : int
    num_steps : int         Number of policy steps to collect before update.
    obs_dim : int
    action_dim : int
    device : str
    """

    def __init__(
        self,
        num_envs: int,
        num_steps: int,
        obs_dim: int,
        action_dim: int,
        device: str = "cpu",
        critic_obs_dim: int = 0,
    ):
        self.num_envs   = num_envs
        self.num_steps  = num_steps
        self.obs_dim    = obs_dim
        self.action_dim = action_dim
        self.device     = device
        self.step       = 0

        # Pre-allocate tensors
        N, T = num_envs, num_steps
        self.obs        = torch.zeros(T, N, obs_dim,    device=device)
        # Privileged critic: separate critic inputs (actor obs + training-only values).
        self.critic_obs = (torch.zeros(T, N, critic_obs_dim, device=device)
                           if critic_obs_dim else None)
        self.actions    = torch.zeros(T, N, action_dim, device=device)
        self.rewards    = torch.zeros(T, N,              device=device)
        self.dones      = torch.zeros(T, N,              device=device, dtype=torch.bool)
        self.log_probs  = torch.zeros(T, N,              device=device)
        self.values     = torch.zeros(T, N,              device=device)
        self.action_mu  = torch.zeros(T, N, action_dim, device=device)
        self.action_sig = torch.zeros(T, N, action_dim, device=device)

        # Filled after compute_returns
        self.advantages = torch.zeros(T, N, device=device)
        self.returns    = torch.zeros(T, N, device=device)

    def add_transition(
        self,
        obs: torch.Tensor,        # (N, obs_dim)
        action: torch.Tensor,     # (N, action_dim)
        reward: torch.Tensor,     # (N,)
        done: torch.Tensor,       # (N,) bool
        log_prob: torch.Tensor,   # (N,)
        value: torch.Tensor,      # (N,)
        action_mu: torch.Tensor,  # (N, action_dim)
        action_sig: torch.Tensor, # (N, action_dim)
        critic_obs: torch.Tensor = None,  # (N, critic_obs_dim), privileged critic only
    ):
        t = self.step
        self.obs[t]        = obs
        if self.critic_obs is not None:
            self.critic_obs[t] = critic_obs
        self.actions[t]    = action
        self.rewards[t]    = reward
        self.dones[t]      = done
        self.log_probs[t]  = log_prob
        self.values[t]     = value
        self.action_mu[t]  = action_mu
        self.action_sig[t] = action_sig
        self.step          = (self.step + 1) % self.num_steps

    def compute_returns(
        self,
        last_value: torch.Tensor,  # (N,)
        gamma: float,
        lam: float,
    ):
        """
        GAE-lambda advantage and return computation.
        Matches rsl_rl/storage/rollout_storage.py compute_returns().
        """
        advantage = torch.zeros_like(last_value)
        for t in reversed(range(self.num_steps)):
            next_non_terminal = (~self.dones[t]).float()
            if t == self.num_steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]
            # TD error
            delta = (
                self.rewards[t]
                + gamma * next_value * next_non_terminal
                - self.values[t]
            )
            advantage = delta + gamma * lam * next_non_terminal * advantage
            self.advantages[t] = advantage
        self.returns = self.advantages + self.values

    def mini_batch_generator(
        self,
        num_mini_batches: int,
        num_epochs: int,
    ) -> Generator:
        """
        Yields random minibatches for PPO updates.
        Returns a tuple identical to rsl_rl's generator:
          (obs, critic_obs, actions, target_values, advantages, returns,
           old_log_probs, old_mu, old_sigma, hidden_states, masks)
        hidden_states and masks are None (not recurrent).
        """
        T, N = self.num_steps, self.num_envs
        total = T * N
        mini_batch_size = total // num_mini_batches

        # Flatten time × env
        obs_flat       = self.obs.view(total, -1)
        cobs_flat      = obs_flat if self.critic_obs is None else self.critic_obs.view(total, -1)
        acts_flat      = self.actions.view(total, -1)
        log_probs_flat = self.log_probs.view(total)
        vals_flat      = self.values.view(total)
        adv_flat       = self.advantages.view(total)
        ret_flat       = self.returns.view(total)
        mu_flat        = self.action_mu.view(total, -1)
        sig_flat       = self.action_sig.view(total, -1)

        # Normalise advantages
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        for _ in range(num_epochs):
            indices = torch.randperm(total, device=self.device)
            for start in range(0, total, mini_batch_size):
                idx = indices[start: start + mini_batch_size]
                yield (
                    obs_flat[idx],         # obs
                    cobs_flat[idx],        # critic_obs (= obs unless the critic is privileged)
                    acts_flat[idx],        # actions
                    vals_flat[idx],        # target_values
                    adv_flat[idx],         # advantages
                    ret_flat[idx],         # returns
                    log_probs_flat[idx],   # old_log_probs
                    mu_flat[idx],          # old_mu
                    sig_flat[idx],         # old_sigma
                    None,                  # hidden_states (recurrent)
                    None,                  # masks
                )

    def clear(self):
        self.step = 0
