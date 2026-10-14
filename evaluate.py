#!/usr/bin/env python3
"""
evaluate.py
───────────
Evaluate a trained checkpoint.

Usage:
    python evaluate.py --checkpoint logs/a1_flat_walk/<timestamp>/latest.pt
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

import argparse
import os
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
    return p.parse_args()


def evaluate(args):
    from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.policy import ActorCritic

    # Build environment (single instance for evaluation)
    env_cfg = A1EnvConfig()
    env_cfg.model_path = args.model_path
    env_cfg.obs.add_noise = False        # no noise at eval time
    env_cfg.domain_rand.push_robots = False   # no pushes

    env = A1FlatEnv(cfg=env_cfg, render=args.render)

    # Load checkpoint
    ckpt = torch.load(args.checkpoint, map_location=args.device)
    print(f"Loaded checkpoint from iteration {ckpt.get('iteration', '?')}")

    actor_critic = ActorCritic(
        obs_dim    = env.observation_space_dim,
        action_dim = env.action_space_dim,
    ).to(args.device)
    actor_critic.load_state_dict(ckpt["actor_critic"])
    actor_critic.eval()

    # Collect episodes
    ep_rewards: List[float] = []
    ep_lengths: List[int]   = []
    fall_count              = 0
    fwd_speeds: List[float] = []
    lat_devs: List[float]   = []
    max_yaws: List[float]   = []

    for ep in range(args.num_episodes):
        obs = env.reset()
        total_rew   = 0.0
        steps       = 0
        fell        = False
        speed_buf   = []
        y_buf       = []
        yaw_buf     = []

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
            fwd = math.cos(yaw) * lin_vel[0] + math.sin(yaw) * lin_vel[1]
            speed_buf.append(fwd)
            y_buf.append(abs(base_pos[1]))
            yaw_buf.append(abs(math.degrees(yaw)))

            if args.render:
                img = env.render()

            if done:
                fell = info.get("fell", False)
                break

        ep_rewards.append(total_rew)
        ep_lengths.append(steps)
        fwd_speeds.append(float(np.mean(speed_buf)))
        lat_devs.append(float(np.max(y_buf)))
        max_yaws.append(float(np.max(yaw_buf)))
        if fell:
            fall_count += 1

        print(f"  Episode {ep+1:3d}: rew={total_rew:+7.2f}  "
              f"steps={steps:4d}  fwd={fwd_speeds[-1]:.2f}m/s  "
              f"max|y|={lat_devs[-1]:.3f}m  max|yaw|={max_yaws[-1]:.1f}°  "
              f"{'FALL' if fell else 'OK'}")

    # Summary
    print("\n" + "=" * 50)
    print("Evaluation summary")
    print("=" * 50)
    print(f"  Episodes        : {args.num_episodes}")
    print(f"  Reward mean/std : {np.mean(ep_rewards):.3f} +/- {np.std(ep_rewards):.3f}")
    print(f"  Length mean/std : {np.mean(ep_lengths):.1f} +/- {np.std(ep_lengths):.1f}")
    print(f"  Fall rate       : {fall_count}/{args.num_episodes} "
          f"({100*fall_count/args.num_episodes:.1f}%)")
    print(f"  Fwd speed mean  : {np.mean(fwd_speeds):.3f} m/s")
    print(f"  Max |y| dev mean: {np.mean(lat_devs):.4f} m (max: {np.max(lat_devs):.4f} m)")
    print(f"  Max |yaw| mean  : {np.mean(max_yaws):.2f}° (max: {np.max(max_yaws):.2f}°)")
    print("=" * 50)

    env.close()
    return {
        "reward_mean": np.mean(ep_rewards),
        "reward_std":  np.std(ep_rewards),
        "length_mean": np.mean(ep_lengths),
        "fall_rate":   fall_count / args.num_episodes,
        "speed_mean":  np.mean(fwd_speeds),
        "lat_dev_mean": np.mean(lat_devs),
        "max_yaw_mean": np.mean(max_yaws),
    }


if __name__ == "__main__":
    args = parse_args()
    evaluate(args)
