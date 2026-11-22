"""Skill switch: run one of two trained policies depending on the obstacle-skill input.

A switch is described by a JSON file whose name ends in ".switch.json":

    {"default": "<checkpoint for walking, hurdles and steps>",
     "gap":     "<checkpoint used while the 'jump' skill flag is set>",
     "gap_min_size": 0.2}      # optional [m]: use the gap policy only for gaps at least this wide

Both checkpoints must have the same observation layout (--skill_obs). The skill input is the last
five observation values [walk, climb, jump, edge distance, obstacle size]; the jump flag is set
inside the obstacle zone of a gap episode (env._skill_vector). Outside it the default policy acts.
The environment configuration is taken from the default checkpoint.

Evaluators and the viewer accept a switch file wherever they accept a checkpoint:
resolve_checkpoint() gives the checkpoint for the configuration, build_policy() the actor.
"""
import json

import torch

from .policy import ActorCritic, widen_input_state_dict

JUMP_INDEX = -3          # [walk, climb, jump, dist, size] are the last five inputs
SIZE_INDEX = -1          # obstacle size / 0.4 m


def is_switch(path: str) -> bool:
    return str(path).endswith(".switch.json")


def read_spec(path: str) -> dict:
    with open(path) as f:
        spec = json.load(f)
    if not {"default", "gap"} <= set(spec):
        raise ValueError(f"{path}: a switch needs 'default' and 'gap' checkpoints")
    return spec


def resolve_checkpoint(path: str) -> str:
    """Checkpoint whose env_config and policy_config describe the policy at `path`."""
    return read_spec(path)["default"] if is_switch(path) else path


def _load_actor(ckpt_path: str, obs_dim: int, act_dim: int, widen: bool) -> ActorCritic:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    policy = ActorCritic(obs_dim, act_dim, **ckpt["policy_config"])
    state = widen_input_state_dict(ckpt["actor_critic"], policy) if widen else ckpt["actor_critic"]
    policy.load_state_dict(state)
    policy.eval()
    return policy


class SwitchPolicy:
    """act_inference(obs) of the gap policy where the jump flag is set, else of the default."""

    def __init__(self, default: ActorCritic, gap: ActorCritic, gap_min_size: float = 0.0):
        self.default, self.gap = default, gap
        self.min_size_input = float(gap_min_size) / 0.4

    @torch.no_grad()
    def act_inference(self, obs: torch.Tensor) -> torch.Tensor:
        use_gap = obs[:, JUMP_INDEX] > 0.5
        if self.min_size_input > 0.0:
            use_gap &= obs[:, SIZE_INDEX] >= self.min_size_input - 1e-6
        out = self.default.act_inference(obs)
        if bool(use_gap.any()):
            out[use_gap] = self.gap.act_inference(obs[use_gap])
        return out

    def eval(self):
        return self


def build_policy(path: str, obs_dim: int, act_dim: int, widen: bool = False):
    """Actor for a checkpoint or a switch file (anything with act_inference)."""
    if not is_switch(path):
        return _load_actor(path, obs_dim, act_dim, widen)
    spec = read_spec(path)
    return SwitchPolicy(_load_actor(spec["default"], obs_dim, act_dim, widen),
                        _load_actor(spec["gap"], obs_dim, act_dim, widen),
                        float(spec.get("gap_min_size", 0.0)))
