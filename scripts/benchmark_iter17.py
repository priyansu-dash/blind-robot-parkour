#!/usr/bin/env python3
"""
benchmark_iter17.py
───────────────────
Empirical evaluation of Iteration 17 checkpoints across multiple commanded velocities.
Compares achieved forward speed, tracking error, survival rate, and heading drift.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root

import os
import glob
import math
import json
import numpy as np
import torch
from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic

def eval_checkpoint_at_speed(ckpt_path: str, cmd_vel: float, num_episodes: int = 3, max_steps: int = 500, seed: int = 42):
    if num_episodes < 1 or max_steps < 1:
        raise ValueError("Episode count and horizon must be positive")
    np.random.seed(seed)
    torch.manual_seed(seed)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    env_cfg = A1EnvConfig()
    apply_config_dict(env_cfg, ckpt.get("env_config", {}))
    env_cfg.waypoint.route.enabled = False   # route sampling is training-only
    env_cfg.obs.add_noise = False
    env_cfg.domain_rand.push_robots = False
    env_cfg.command.lin_vel_x_range = (cmd_vel, cmd_vel)

    env = A1FlatEnv(cfg=env_cfg, render=False)

    actor_critic = ActorCritic(
        obs_dim=env.observation_space_dim,
        action_dim=env.action_space_dim,
        **{k: v for k, v in ckpt.get("policy_config", {}).items()
           if k in ("actor_hidden_dims", "critic_hidden_dims", "activation", "init_noise_std")},
    ).to("cpu")
    actor_critic.load_state_dict(ckpt["actor_critic"])
    actor_critic.eval()

    fwd_speeds = []
    lat_devs = []
    max_yaws = []
    ep_lengths = []
    ep_returns = []
    survivals = 0
    peak_speeds = []
    tracking_errors = []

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
                break

        ep_returns.append(total_rew)
        ep_lengths.append(steps)
        if steps >= max_steps and not (info.get("fell", False) or info.get("yaw_fail", False)):
            survivals += 1
        if len(speed_buf) > 0:
            peak_speeds.append(float(np.max(speed_buf)))
            tracking_errors.extend(abs(v - cmd_vel) for v in speed_buf)
            fwd_speeds.append(float(np.mean(speed_buf)))
            lat_devs.append(float(np.max(y_buf)))
            max_yaws.append(float(np.max(yaw_buf)))

    env.close()

    return {
        "mean_speed": float(np.mean(fwd_speeds)) if fwd_speeds else 0.0,
        "max_episode_mean_speed": float(np.max(fwd_speeds)) if fwd_speeds else 0.0,
        "peak_speed": float(np.max(peak_speeds)) if peak_speeds else 0.0,
        "tracking_mae": float(np.mean(tracking_errors)) if tracking_errors else 0.0,
        "seed": seed,
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "environment_version": ckpt.get("environment_version", "legacy_unspecified"),
        "mean_return": float(np.mean(ep_returns)) if ep_returns else 0.0,
        "mean_len": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
        "survival_rate": survivals / num_episodes,
        "lat_dev": float(np.mean(lat_devs)) if lat_devs else 0.0,
        "yaw_dev": float(np.mean(max_yaws)) if max_yaws else 0.0,
    }

if __name__ == "__main__":
    v5_dir = "logs/a1_speed_v5_uncapped/20261022_175743"
    old_champion = "logs/a1_speed_curriculum_v4/20261021_153052/ckpt_010000.pt"

    test_ckpts = [
        ("Iter 16 Champ (ckpt_010000)", old_champion),
        ("Iter 600", f"{v5_dir}/ckpt_000600.pt"),
        ("Iter 1000", f"{v5_dir}/ckpt_001000.pt"),
        ("Iter 2000", f"{v5_dir}/ckpt_002000.pt"),
        ("Iter 4000", f"{v5_dir}/ckpt_004000.pt"),
        ("Iter 5600", f"{v5_dir}/ckpt_005600.pt"),
        ("Iter 6000", f"{v5_dir}/ckpt_006000.pt"),
        ("Iter 7000", f"{v5_dir}/ckpt_007000.pt"),
        ("Iter 7600", f"{v5_dir}/ckpt_007600.pt"),
        ("Iter 7999 (Final)", f"{v5_dir}/ckpt_007999.pt"),
    ]

    target_speeds = [0.5, 1.0, 1.5, 2.0]

    header = f"{'Checkpoint':<28} | {'v_cmd':<5} | {'Speed Achieved':<14} | {'Trk Err':<8} | {'Surv':<5} | {'Return':<7} | {'LatDev':<6} | {'YawDev'}"
    print(header, flush=True)
    print("-" * 100, flush=True)

    results = []
    for name, path in test_ckpts:
        if not os.path.exists(path):
            continue
        for v in target_speeds:
            res = eval_checkpoint_at_speed(path, cmd_vel=v, num_episodes=3, max_steps=500)
            err = res['tracking_mae']
            line = f"{name:<28} | {v:<5.1f} | {res['mean_speed']:>6.3f} m/s     | {err:>6.3f} | {res['survival_rate']*100:>3.0f}% | {res['mean_return']:>7.1f} | {res['lat_dev']:>5.2f}m | {res['yaw_dev']:>5.1f}°"
            print(line, flush=True)
            results.append({
                "name": name,
                "v_cmd": v,
                **res
            })

    with open("benchmark_iter17_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Done! Saved results to benchmark_iter17_results.json", flush=True)
