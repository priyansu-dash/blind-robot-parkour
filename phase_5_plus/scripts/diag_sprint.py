"""Why does the segment-B speed gate never open? Decompose the sprint tracking ratio.

Runs flat episodes at a constant command and computes the gate's ratio, mean(min(v, cmd) / cmd)
with v the velocity along the direction to the active goal, in several conditions:
  course    random routes (as in training) or a straight 3-goal course
  actions   deterministic (mean) or sampled with the checkpoint's action std (as in training)
and splits the steps into: the first second, within 0.6 m of the active goal, and the rest.

    python phase_5_plus/scripts/diag_sprint.py --checkpoint <ckpt> [--cmd 1.0] [--episodes 10]
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict  # noqa: E402
from a1_parkour_mujoco.env import A1FlatEnv  # noqa: E402
from a1_parkour_mujoco.policy import ActorCritic  # noqa: E402


def make(ckpt, course, cmd):
    cfg = apply_config_dict(A1EnvConfig(), ckpt["env_config"])
    cfg.terrain.fixed_type, cfg.terrain.fixed_level = "flat", 0
    cfg.command.lin_vel_x_range = (cmd, cmd)
    cfg.command.level_top = 0.0
    cfg.command.sprint_frac = 0.0
    cfg.command.speed_gate_start = 0.0
    cfg.waypoint.route.enabled = course == "random"
    if course == "straight":            # terrain stays on (flat), so the skill inputs remain
        cfg.waypoint.points = ((2.0, 0.0), (4.0, 0.0), (6.0, 0.0))
    return A1FlatEnv(cfg)


def run(ckpt, course, stochastic, cmd, episodes, seed):
    env = make(ckpt, course, cmd)
    pol = ActorCritic(env.observation_space_dim, env.action_space_dim, **ckpt["policy_config"])
    pol.load_state_dict(ckpt["actor_critic"])
    pol.eval()
    std = float(pol.log_std.exp().mean())
    parts = {"first_1s": [], "near_goal": [], "rest": []}
    allr, outcomes, speeds = [], [], []
    for ep in range(episodes):
        np.random.seed(seed + ep)
        torch.manual_seed(seed + ep)
        obs = env.reset()
        for k in range(10_000):
            with torch.no_grad():
                o = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                mean = pol.actor(o)
                a = mean + pol.log_std.exp() * torch.randn_like(mean) if stochastic else mean
            near = env._goal_distance() < 0.6
            obs, _, done, info = env.step(a.squeeze(0).numpy())
            r = min(info["fwd_vel"], info["cmd_vel_x"]) / info["cmd_vel_x"]
            allr.append(r)
            speeds.append(info["fwd_vel"])
            key = "first_1s" if k * env.policy_dt < 1.0 else "near_goal" if near else "rest"
            parts[key].append(r)
            if done:
                outcomes.append("success" if info["success"] else "fall" if info.get("fell") else
                                "heading" if info.get("yaw_fail") else "timeout")
                break
    n = len(allr)
    out = f"{course:8s} {'sampled' if stochastic else 'mean':7s} ratio {np.mean(allr):.3f}  v {np.mean(speeds):.2f}  "
    out += "  ".join(f"{k} {np.mean(v):.2f} ({len(v) / n:.0%})" for k, v in parts.items() if v)
    out += f"  std {std:.2f}  outcomes " + ",".join(f"{o}:{outcomes.count(o)}" for o in sorted(set(outcomes)))
    print(out, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--cmd", type=float, default=1.0)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=30000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    print(a.checkpoint, "cmd", a.cmd)
    for course in ("straight", "random"):
        for stochastic in (False, True):
            run(ckpt, course, stochastic, a.cmd, a.episodes, a.seed)


if __name__ == "__main__":
    main()
