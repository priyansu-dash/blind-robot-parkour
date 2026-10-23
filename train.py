#!/usr/bin/env python3
"""
train.py
────────
Entry point for teacher-policy training.

Usage:
    python train.py [options]

Options:
    --num_envs INT      Number of parallel environments  (default: 8)
    --max_iter INT      Maximum PPO iterations            (default: 15000)
    --device STR        "cpu" or "cuda"                   (default: cpu)
    --seed INT          Random seed                       (default: 42)
    --resume PATH       Resume training from checkpoint
    --experiment STR    Experiment name for logging       (default: a1_flat_walk)
    --model_path STR    Path to A1 MuJoCo XML
    --debug             Quick smoke-test (64 envs, 100 iters)
    --no_dr             Disable domain randomisation

Mirrors the interface of legged_gym/scripts/train.py but without Isaac Gym.
"""

import argparse
import os
import random
import numpy as np
import torch


def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="A1 Flat-Ground Teacher Policy Training")
    p.add_argument("--num_envs",   type=int,   default=16)
    p.add_argument("--max_iter",   type=int,   default=15000)
    p.add_argument("--device",     type=str,   default="cpu")
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--resume",     type=str,   default=None)
    p.add_argument("--experiment", type=str,   default="a1_flat_walk")
    p.add_argument("--model_path", type=str,   default="assets/a1/a1.xml")
    p.add_argument("--log_dir",    type=str,   default="logs")
    p.add_argument("--debug",          action="store_true")
    p.add_argument("--no_dr",          action="store_true",
                   help="Disable domain randomisation")
    p.add_argument("--no_curriculum",  action="store_true",
                   help="Disable velocity command curriculum")
    p.add_argument("--target_vel",     type=float, default=2.0,
                   help="Maximum target velocity for curriculum (default: 2.0 m/s)")
    p.add_argument("--cpg_freq",       type=float, default=3.0,
                   help="Nominal CPG stepping frequency in Hz (default: 3.0)")
    p.add_argument("--waypoints", action="store_true", help="Train the Phase 3 waypoint course")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train(args: argparse.Namespace):
    # ------------------------------------------------------------------
    # Lazy import (so this file can be imported without torch/mujoco)
    # ------------------------------------------------------------------
    from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig, PPOConfig
    from a1_parkour_mujoco.vec_env import VecA1FlatEnv
    from a1_parkour_mujoco.runner import OnPolicyRunner

    set_seed(args.seed)

    # ------------------------------------------------------------------
    # Build configs
    # ------------------------------------------------------------------
    env_cfg = A1EnvConfig()
    env_cfg.model_path = args.model_path
    env_cfg.waypoint.enabled = args.waypoints
    if args.waypoints:
        env_cfg.curriculum.enabled = False
    env_cfg.control.cpg_freq = args.cpg_freq
    env_cfg.obs.gait_freq = args.cpg_freq

    if args.no_curriculum:
        env_cfg.curriculum.enabled = False
    else:
        env_cfg.curriculum.target_vel_x_max = args.target_vel

    if args.no_dr:
        env_cfg.domain_rand.randomize_friction       = False
        env_cfg.domain_rand.randomize_base_mass      = False
        env_cfg.domain_rand.push_robots              = False
        env_cfg.domain_rand.randomize_motor_strength = False

    if args.debug:
        print("[DEBUG mode] Using 4 envs and 100 iterations.")
        args.num_envs = 4
        args.max_iter = 100

    train_cfg = TrainConfig(
        seed   = args.seed,
        device = args.device,
        log_dir= args.log_dir,
    )
    train_cfg.ppo.experiment_name = args.experiment
    train_cfg.ppo.max_iterations  = args.max_iter

    # ------------------------------------------------------------------
    # Build vectorised environment
    # ------------------------------------------------------------------
    print(f"Creating {args.num_envs} parallel environments ...")
    vec_env = VecA1FlatEnv(num_envs=args.num_envs, cfg=env_cfg)
    print(f"  obs_dim    = {vec_env.obs_dim}")
    print(f"  action_dim = {vec_env.action_dim}")

    # ------------------------------------------------------------------
    # Build runner
    # ------------------------------------------------------------------
    runner = OnPolicyRunner(
        env       = vec_env,
        env_cfg   = env_cfg,
        train_cfg = train_cfg,
        device    = args.device,
        log_dir   = args.log_dir,
    )

    if args.resume:
        runner.load_checkpoint(args.resume)

    # ------------------------------------------------------------------
    # Train
    # ------------------------------------------------------------------
    try:
        runner.learn(max_iterations=args.max_iter)
    finally:
        vec_env.close()


if __name__ == "__main__":
    args = get_args()
    train(args)
