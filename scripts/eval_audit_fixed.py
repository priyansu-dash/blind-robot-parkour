#!/usr/bin/env python3
"""
eval_audit_fixed.py
───────────────────
Systematic evaluation of audit-fixed checkpoints across target speeds.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root

import os
import math
import numpy as np
import torch
from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic

def evaluate_checkpoint(ckpt_path: str, cmd_vel: float, num_episodes: int = 5, max_steps: int = 1000):
    env_cfg = A1EnvConfig()
    env_cfg.obs.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.command.lin_vel_x_range = (cmd_vel, cmd_vel)

    env = A1FlatEnv(cfg=env_cfg, render=False)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    actor_critic = ActorCritic(
        obs_dim=env.observation_space_dim,
        action_dim=env.action_space_dim,
    ).to("cpu")
    actor_critic.load_state_dict(ckpt["actor_critic"])
    actor_critic.eval()

    ep_rewards = []
    ep_lengths = []
    fwd_speeds = []
    peak_speeds = []
    lat_devs = []
    max_yaws = []
    falls = 0
    yaw_fails = 0
    survivals = 0

    for ep in range(num_episodes):
        obs = env.reset()
        total_rew = 0.0
        steps = 0
        speed_buf = []
        y_buf = []
        yaw_buf = []

        for step in range(max_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action = actor_critic.act_inference(obs_t).squeeze(0).cpu().numpy()

            obs, rew, done, info = env.step(action)
            total_rew += rew
            steps += 1

            roll, pitch, yaw = env._get_roll_pitch_yaw()
            base_pos = env._get_base_pos()
            lin_vel = env._get_base_lin_vel_world()
            fwd = math.cos(yaw) * lin_vel[0] + math.sin(yaw) * lin_vel[1]

            speed_buf.append(fwd)
            y_buf.append(abs(base_pos[1]))
            yaw_buf.append(abs(math.degrees(yaw)))

            if done:
                if info.get("fell", False):
                    falls += 1
                elif info.get("yaw_fail", False):
                    yaw_fails += 1
                break

        if steps >= max_steps:
            survivals += 1

        ep_rewards.append(total_rew)
        ep_lengths.append(steps)
        if len(speed_buf) > 0:
            fwd_speeds.append(float(np.mean(speed_buf)))
            peak_speeds.append(float(np.max(speed_buf)))
            lat_devs.append(float(np.max(y_buf)))
            max_yaws.append(float(np.max(yaw_buf)))

    env.close()

    return {
        "mean_speed": float(np.mean(fwd_speeds)) if fwd_speeds else 0.0,
        "peak_instant_speed": float(np.max(peak_speeds)) if peak_speeds else 0.0,
        "tracking_error": float(abs(np.mean(fwd_speeds) - cmd_vel)) if fwd_speeds else 0.0,
        "mean_return": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
        "mean_len": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
        "survival_rate": survivals / num_episodes,
        "fall_rate": falls / num_episodes,
        "yaw_fail_rate": yaw_fails / num_episodes,
        "lat_dev": float(np.mean(lat_devs)) if lat_devs else 0.0,
        "yaw_dev": float(np.mean(max_yaws)) if max_yaws else 0.0,
    }


if __name__ == "__main__":
    run_dir = "logs/a1_audit_fixed_v1/20261023_192535"
    checkpoints = [
        ("ckpt_000400 (Iter 400)", f"{run_dir}/ckpt_000400.pt"),
        ("ckpt_000600 (Iter 600)", f"{run_dir}/ckpt_000600.pt"),
        ("ckpt_000800 (Iter 800)", f"{run_dir}/ckpt_000800.pt"),
        ("ckpt_001000 (Iter 1000)", f"{run_dir}/ckpt_001000.pt"),
    ]

    speeds = [0.5, 0.8, 1.0, 1.2]

    header = f"{'Checkpoint':<24} | {'v_cmd':<5} | {'Speed Achieved':<14} | {'Peak Spd':<8} | {'Trk Err':<7} | {'Surv':<5} | {'Return':<7} | {'LatDev':<6} | {'YawDev'}"
    print(header)
    print("-" * 105)

    for name, path in checkpoints:
        if not os.path.exists(path):
            continue
        for v in speeds:
            res = evaluate_checkpoint(path, cmd_vel=v, num_episodes=5, max_steps=1000)
            line = f"{name:<24} | {v:<5.1f} | {res['mean_speed']:>6.3f} m/s     | {res['peak_instant_speed']:>6.2f}m/s | {res['tracking_error']:>6.3f}  | {res['survival_rate']*100:>3.0f}% | {res['mean_return']:>7.1f} | {res['lat_dev']:>5.2f}m | {res['yaw_dev']:>5.1f}°"
            print(line, flush=True)
