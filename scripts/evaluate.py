#!/usr/bin/env python3
"""
evaluate.py
───────────
Evaluate a trained checkpoint.

Usage:
    python scripts/evaluate.py --checkpoint logs/a1_flat_walk/<timestamp>/latest.pt
                       [--num_episodes 50]
                       [--render]
                       [--model_path assets/a1/a1.xml]

Reports:
  - Mean / std episode reward
  - Mean / std episode length
  - Fall rate (fraction of episodes that terminated by falling)
  - Mean forward speed achieved

Mirrors legged_gym/scripts/evaluate.py but for MuJoCo / CPU.
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root

import argparse
import os
import json
import random
import numpy as np
import torch
from typing import List


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate A1 teacher policy")
    p.add_argument("--checkpoint",   required=True,
                   help="Path to checkpoint .pt file")
    p.add_argument("--num_episodes", type=int, default=50)
    p.add_argument("--render",       action="store_true")
    p.add_argument("--model_path",   default="assets/a1/a1.xml")
    p.add_argument("--device",       default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", help="Save summary, settings, and per-episode results as JSON")
    p.add_argument("--cmd_vel",      type=float, default=None,
                   help="Fixed commanded forward velocity in m/s (e.g. 1.0 or 1.5)")
    p.add_argument("--cmd_vel_range", type=float, nargs=2, default=None,
                   metavar=("MIN", "MAX"),
                   help="Commanded forward velocity range [min, max]")
    return p.parse_args()


def evaluate(args):
    from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic

    seed = getattr(args, "seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.num_episodes < 1:
        raise ValueError("num_episodes must be positive")

    # Load checkpoint first to restore any trained curriculum parameters
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    print(f"Loaded checkpoint from iteration {ckpt.get('iteration', '?')}")

    # Build environment (single instance for evaluation)
    env_cfg = A1EnvConfig()
    if "env_config" in ckpt:
        from a1_parkour_mujoco.config import apply_config_dict
        apply_config_dict(env_cfg, ckpt["env_config"])
        env_cfg.waypoint.route.enabled = False   # route sampling is training-only
    else:
        print("Legacy checkpoint: using current environment defaults; historical results may differ.")
    env_cfg.model_path = args.model_path
    env_cfg.obs.add_noise = False        # no noise at eval time
    env_cfg.domain_rand.push_robots = False   # no pushes

    if args.cmd_vel is not None:
        env_cfg.command.lin_vel_x_range = (args.cmd_vel, args.cmd_vel)
        print(f"Commanded velocity fixed to: {args.cmd_vel:.2f} m/s")
    elif args.cmd_vel_range is not None:
        env_cfg.command.lin_vel_x_range = (args.cmd_vel_range[0], args.cmd_vel_range[1])
        print(f"Commanded velocity range: [{args.cmd_vel_range[0]:.2f}, {args.cmd_vel_range[1]:.2f}] m/s")
    elif "current_vel_max" in ckpt:
        ckpt_min = float(ckpt.get("current_vel_min", env_cfg.command.lin_vel_x_range[0]))
        ckpt_max = float(ckpt.get("current_vel_max", env_cfg.command.lin_vel_x_range[1]))
        env_cfg.command.lin_vel_x_range = (ckpt_min, ckpt_max)
        print(f"Restored trained velocity range from checkpoint: [{ckpt_min:.2f}, {ckpt_max:.2f}] m/s")

    env = A1FlatEnv(cfg=env_cfg, render=args.render)

    actor_critic = ActorCritic(
        obs_dim    = env.observation_space_dim,
        action_dim = env.action_space_dim,
        **{k: v for k, v in ckpt.get("policy_config", {}).items()
           if k in ("actor_hidden_dims", "critic_hidden_dims", "activation", "init_noise_std")},
    ).to(args.device)
    actor_critic.load_state_dict(ckpt["actor_critic"])
    actor_critic.eval()

    # Collect episodes
    ep_rewards: List[float] = []
    ep_lengths: List[int]   = []
    fall_count              = 0
    yaw_fail_count          = 0
    fwd_speeds: List[float] = []
    lat_devs: List[float]   = []
    max_yaws: List[float]   = []
    episode_results = []

    for ep in range(args.num_episodes):
        obs = env.reset()
        total_rew   = 0.0
        steps       = 0
        fell        = False
        yaw_fail    = False
        speed_buf   = []
        y_buf       = []
        yaw_buf     = []
        error_buf = []

        while True:
            obs_t  = torch.tensor(obs, dtype=torch.float32, device=args.device).unsqueeze(0)
            with torch.no_grad():
                action = actor_critic.act_inference(obs_t).squeeze(0).cpu().numpy()

            obs, rew, done, info = env.step(action)
            total_rew += rew
            steps     += 1

            # forward speed proxy & heading metrics
            roll, pitch, yaw = env._get_roll_pitch_yaw()
            base_pos = env._get_base_pos()
            lin_vel = env._get_base_lin_vel_world()
            import math
            fwd = info["fwd_vel"]
            speed_buf.append(fwd)
            error_buf.append(fwd - info["cmd_vel_x"])
            y_buf.append(abs(base_pos[1]))
            yaw_buf.append(abs(math.degrees(yaw)))

            if args.render:
                img = env.render()

            if done:
                fell = info.get("fell", False)
                yaw_fail = info.get("yaw_fail", False)
                break

        ep_rewards.append(total_rew)
        ep_lengths.append(steps)
        fwd_speeds.append(float(np.mean(speed_buf)))
        lat_devs.append(float(np.max(y_buf)))
        max_yaws.append(float(np.max(yaw_buf)))
        if fell:
            fall_count += 1
        elif yaw_fail:
            yaw_fail_count += 1

        completed = bool(info.get("success", False) if env_cfg.waypoint.enabled else info.get("timeout", False))
        status_str = ('FALL' if fell else 'YAW_FAIL' if yaw_fail else
                      'SUCCESS' if env_cfg.waypoint.enabled and completed else
                      'TIMEOUT' if env_cfg.waypoint.enabled else 'OK')
        episode_results.append({
            "episode": ep + 1, "return": float(total_rew), "steps": steps,
            "mean_speed": float(np.mean(speed_buf)), "peak_speed": float(np.max(speed_buf)),
            "tracking_mae": float(np.mean(np.abs(error_buf))),
            "tracking_rmse": float(np.sqrt(np.mean(np.square(error_buf)))),
            "completed": completed,
            "waypoints_reached": info.get("waypoints_reached", 0),
            "fell": bool(fell), "yaw_fail": bool(yaw_fail),
            "max_lateral_deviation": lat_devs[-1], "max_yaw_degrees": max_yaws[-1],
        })
        print(f"  Episode {ep+1:3d}: rew={total_rew:+7.2f}  "
              f"steps={steps:4d}  fwd={fwd_speeds[-1]:.2f}m/s  "
              f"max|y|={lat_devs[-1]:.3f}m  max|yaw|={max_yaws[-1]:.1f}°  "
              f"{status_str}")

    # Summary
    print("\n" + "=" * 50)
    print("Evaluation summary")
    print("=" * 50)
    print(f"  Episodes        : {args.num_episodes}")
    if env_cfg.waypoint.enabled:
        completed_count = sum(e["completed"] for e in episode_results)
        print(f"  Course completed: {completed_count}/{args.num_episodes}")
        print(f"  Waypoints mean  : {np.mean([e['waypoints_reached'] for e in episode_results]):.2f}/{len(env_cfg.waypoint.points)}")
    print(f"  Reward mean/std : {np.mean(ep_rewards):.3f} +/- {np.std(ep_rewards):.3f}")
    print(f"  Length mean/std : {np.mean(ep_lengths):.1f} +/- {np.std(ep_lengths):.1f}")
    print(f"  Fall rate       : {fall_count}/{args.num_episodes} "
          f"({100*fall_count/args.num_episodes:.1f}%)")
    print(f"  Yaw fail rate   : {yaw_fail_count}/{args.num_episodes} "
          f"({100*yaw_fail_count/args.num_episodes:.1f}%)")
    print(f"  Fwd speed mean  : {np.mean(fwd_speeds):.3f} m/s")
    print(f"  Max |y| dev mean: {np.mean(lat_devs):.4f} m (max: {np.max(lat_devs):.4f} m)")
    print(f"  Max |yaw| mean  : {np.mean(max_yaws):.2f}° (max: {np.max(max_yaws):.2f}°)")
    print("=" * 50)

    env.close()
    result = {
        "reward_mean": np.mean(ep_rewards),
        "reward_std":  np.std(ep_rewards),
        "length_mean": np.mean(ep_lengths),
        "fall_rate":   fall_count / args.num_episodes,
        "yaw_fail_rate": yaw_fail_count / args.num_episodes,
        "speed_mean":  np.mean(fwd_speeds),
        "lat_dev_mean": np.mean(lat_devs),
        "max_yaw_mean": np.mean(max_yaws),
        "completion_rate": float(np.mean([e["completed"] for e in episode_results])),
        "tracking_mae": float(np.mean([e["tracking_mae"] for e in episode_results])),
        "seed": seed,
        "checkpoint": args.checkpoint,
        "environment_version": ckpt.get("environment_version", "legacy_unspecified"),
        "episodes": episode_results,
    }
    if getattr(args, "output", None):
        import dataclasses
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump({"summary": result, "env_config": dataclasses.asdict(env_cfg)}, f, indent=2)
    return result


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
