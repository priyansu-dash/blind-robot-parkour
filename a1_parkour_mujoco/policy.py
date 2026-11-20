"""
policy.py
─────────
ActorCritic neural network for the teacher policy.

Architecture mirrors rsl_rl/modules/actor_critic.py from the
extreme-parkour codebase, simplified for Phase 0-2 (no scan encoder,
no privileged latent encoder, no history encoder):

  Actor:  MLP(obs_dim) → action_dim
  Critic: MLP(obs_dim) → 1

Both use the same MLP depth (512, 256, 128) and ELU activations.
A diagonal Gaussian distribution over actions is used (learnable std).

This module is framework-agnostic: it depends only on PyTorch.
"""

import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Tuple


# ---------------------------------------------------------------------------
# Activation lookup (same as get_activation in the original code)
# ---------------------------------------------------------------------------

def get_activation(name: str) -> nn.Module:
    acts = {
        "elu":     nn.ELU(),
        "relu":    nn.ReLU(),
        "selu":    nn.SELU(),
        "lrelu":   nn.LeakyReLU(),
        "tanh":    nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
    }
    if name not in acts:
        raise ValueError(f"Unknown activation '{name}'. Choose from {list(acts)}")
    return acts[name]


# ---------------------------------------------------------------------------
# MLP builder
# ---------------------------------------------------------------------------

def build_mlp(
    input_dim: int,
    hidden_dims: Tuple[int, ...],
    output_dim: int,
    activation: nn.Module,
    output_activation: nn.Module = None,
) -> nn.Sequential:
    layers = []
    in_dim = input_dim
    for h in hidden_dims:
        layers += [nn.Linear(in_dim, h), activation]
        in_dim = h
    layers.append(nn.Linear(in_dim, output_dim))
    if output_activation is not None:
        layers.append(output_activation)
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Actor-Critic
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Teacher-policy actor–critic for Phase 0-2.

    The actor outputs the *mean* of a Gaussian.  The standard deviation
    is a learned parameter (not input-conditioned), matching the
    original ActorCriticRMA.
    """

    is_recurrent = False  # compatibility flag used by the runner

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        actor_hidden_dims: Tuple[int, ...] = (512, 256, 128),
        critic_hidden_dims: Tuple[int, ...] = (512, 256, 128),
        activation: str = "elu",
        init_noise_std: float = 1.0,
        critic_obs_dim: int = 0,
        **training_only_config,
    ):
        # Saved checkpoints store the whole PolicyConfig (including training-only fields such as
        # the std cap) and loaders pass it as **policy_config; those extra keys are ignored here.
        super().__init__()
        act = get_activation(activation)

        self.actor  = build_mlp(obs_dim, actor_hidden_dims,  action_dim, act)
        # Privileged critic: its input is the actor observation followed by training-only values.
        self.critic = build_mlp(int(critic_obs_dim) or obs_dim, critic_hidden_dims, 1, act)

        # Learnable log-std (one per action dim)
        self.log_std = nn.Parameter(
            torch.log(torch.ones(action_dim) * init_noise_std)
        )
        self.distribution: Normal = None
        Normal.set_default_validate_args = False

    # ------------------------------------------------------------------
    # Properties matching the original ActorCriticRMA interface
    # ------------------------------------------------------------------

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    # ------------------------------------------------------------------

    def _update_distribution(self, obs: torch.Tensor):
        raw = self.actor(obs)
        mean = torch.tanh(raw) * 2.0
        std  = self.log_std.exp().expand_as(mean)
        self.distribution = Normal(mean, std)

    def act(self, obs: torch.Tensor, **kwargs) -> torch.Tensor:
        """Sample an action from the current Gaussian policy."""
        self._update_distribution(obs)
        return self.distribution.sample()

    def act_inference(self, obs: torch.Tensor, **kwargs) -> torch.Tensor:
        """Return the deterministic action mean (for evaluation)."""
        return torch.tanh(self.actor(obs)) * 2.0

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def evaluate(self, obs: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.critic(obs)

    def reset(self, dones=None):
        """No-op (only needed for recurrent policies)."""
        pass


# ---------------------------------------------------------------------------
# Phase 4: function-preserving input widening (47 -> 47 + scan)
# ---------------------------------------------------------------------------

def widen_input_state_dict(old_state: dict, model: "ActorCritic") -> dict:
    """Adapt a checkpoint state dict to a model with more observation inputs.

    New observation entries must be APPENDED after the old ones (the height scan is appended
    last). The first Linear layer of the actor and of the critic keep their old columns, and the
    new columns are zero, so at initialization the widened network computes exactly the old
    function regardless of the new inputs. Every other tensor must match in shape.
    """
    target = model.state_dict()
    out = {}
    for key, new_t in target.items():
        if key not in old_state:
            raise KeyError(f"checkpoint lacks '{key}'")
        old_t = old_state[key]
        if old_t.shape == new_t.shape:
            out[key] = old_t.clone()
        elif (key in ("actor.0.weight", "critic.0.weight") and old_t.dim() == 2
              and old_t.shape[0] == new_t.shape[0] and old_t.shape[1] < new_t.shape[1]):
            widened = torch.zeros_like(new_t)
            widened[:, :old_t.shape[1]] = old_t
            out[key] = widened
        else:
            raise ValueError(f"cannot adapt '{key}': {tuple(old_t.shape)} -> {tuple(new_t.shape)}")
    return out
