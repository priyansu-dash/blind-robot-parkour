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
    # Phase 3 iteration 2
    p.add_argument("--random_routes", action="store_true",
                   help="Training-only route sampling with success-gated offset curriculum")
    p.add_argument("--no_route_curriculum", action="store_true",
                   help="With --random_routes, sample at --route_level throughout")
    p.add_argument("--route_level", type=float, default=0.0, help="Initial route-curriculum level [0, 1]")
    p.add_argument("--route_schedule", choices=("success", "linear"), default="success")
    p.add_argument("--route_ramp_iters", type=int, default=1000)
    p.add_argument("--entropy_coef", type=float, default=None, help="Override PPO entropy coefficient (default 0.01)")
    p.add_argument("--reward_version", choices=("v1", "v2", "v3", "v4"), default="v1",
                   help="v1 = iteration-1 weights; v2 = rebalanced survival + waypoint/course bonuses; "
                        "v3 = v2 with alive 3.0; v4 = v2 without the positive-reward clip")
    p.add_argument("--init_from", type=str, default=None,
                   help="Warm start: load actor-critic weights only (fresh optimizer, iteration 0)")
    p.add_argument("--torch_threads", type=int, default=0, help="torch.set_num_threads (0 = default)")
    p.add_argument("--cmd_range", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="Commanded speed range [m/s] (default 0.4 0.8). Also sets the route feasibility speed to LO.")
    p.add_argument("--std_cap", type=float, nargs=3, default=None, metavar=("START", "END", "ITERS"),
                   help="Cap the action std, moving linearly from START to END over ITERS updates (ablation)")
    p.add_argument("--save_interval", type=int, default=None, help="Checkpoint every N updates (default 200)")
    # Phase 4
    p.add_argument("--height_scan", action="store_true",
                   help="Append the 132-point terrain height scan to the observation (47 -> 179 with --waypoints)")
    p.add_argument("--height_scan_update_every", type=int, default=1, help="Scan refresh period in policy steps")
    p.add_argument("--terrain", action="store_true",
                   help="Phase 5: obstacle terrain (flat/hurdle/step/gap) with a per-type level curriculum")
    p.add_argument("--terrain_weights", type=float, nargs=4, default=None, metavar=("FLAT", "HURDLE", "STEP", "GAP"),
                   help="Per-episode terrain sampling weights (default 0.25 each)")
    p.add_argument("--terrain_initial_level", type=int, default=0, help="Starting level 0-9 for every obstacle type")
    p.add_argument("--terrain_fixed_level", type=int, default=-1,
                   help="Keep every obstacle at this level (disables the terrain curriculum)")
    p.add_argument("--legacy_collision", action="store_true",
                   help="Count calf end-cap ground contact as collision (pre-iteration-2 behaviour)")
    return p.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_reward_v2(reward_cfg):
    """Iteration-2 revised navigation reward (one factor in the 2x2 pilot).

    Iteration 1 measured alive = 36.3 vs goal-velocity = 7.9 per successful episode, and a
    slow non-finishing policy out-scored a finishing one (waypoint_iter1.md section 6).
    Per second at ~0.55 m/s: v1 gives alive 3.0 vs velocity 0.83; v2 gives alive 1.5 vs 1.65.
    Rough episode totals under v2: finish in 12 s ~ 18 + 20 + 9 (bonuses) = 47, versus ~30 for
    surviving 20 s without finishing (v1: 44 vs 60, the measured misalignment).
    alive=1.0 was tried first: early-training reward clipping rose from ~30-48 % (v1) to
    ~57-87 % of steps, so 1.5 is the calibrated compromise.
    Waypoint/course bonuses are event rewards applied after the positive-reward clip, so a
    goal ~4 s ahead (gamma**200 ~ 0.13) still contributes a few per-step rewards' worth.
    """
    reward_cfg.alive = 1.5
    # Pilot result (seed 42, 4,000 updates): v2 reached 0.81 validation completion by update
    # 1,000 on both route arms, then collapsed to 0 as the fraction of steps clipped to zero
    # by only_positive_rewards rose to ~1.0. v3 and v4 each remove one cause of that collapse.
    reward_cfg.tracking_goal_vel = 3.0
    reward_cfg.waypoint_bonus = 2.0
    reward_cfg.course_bonus = 5.0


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
    if args.random_routes:
        if not args.waypoints:
            raise SystemExit("--random_routes requires --waypoints")
        env_cfg.waypoint.route.enabled = True
        env_cfg.waypoint.route.curriculum = not args.no_route_curriculum
        env_cfg.waypoint.route.initial_level = args.route_level
        env_cfg.waypoint.route.schedule = args.route_schedule
        env_cfg.waypoint.route.ramp_iters = args.route_ramp_iters
    if args.cmd_range is not None:
        lo, hi = sorted(args.cmd_range)
        if lo <= 0:
            raise SystemExit("--cmd_range needs positive speeds")
        env_cfg.command.lin_vel_x_range = (lo, hi)
        env_cfg.curriculum.initial_vel_x_range = (lo, hi)
        env_cfg.waypoint.route.feasible_speed = lo
    if args.terrain:
        if not args.waypoints:
            raise SystemExit("--terrain requires --waypoints")
        env_cfg.terrain.enabled = True
        if args.terrain_weights is not None:
            env_cfg.terrain.weights = tuple(args.terrain_weights)
        env_cfg.terrain.initial_level = args.terrain_initial_level
        env_cfg.terrain.fixed_level = args.terrain_fixed_level
        from a1_parkour_mujoco.terrain import validate as validate_terrain
        try:
            validate_terrain(env_cfg.terrain)
        except ValueError as e:
            raise SystemExit(f"terrain: {e}")
        if not args.height_scan:
            print("[train] WARNING: --terrain without --height_scan trains a blind policy")
    if args.height_scan:
        env_cfg.height_scan.enabled = True
        env_cfg.height_scan.update_every = args.height_scan_update_every
    if not args.legacy_collision:
        env_cfg.reward.collision_foot_exclusion_radius = 0.03
    if args.reward_version in ("v2", "v3", "v4"):
        apply_reward_v2(env_cfg.reward)
    if args.reward_version == "v3":
        env_cfg.reward.alive = 3.0
    if args.reward_version == "v4":
        env_cfg.reward.only_positive_rewards = False
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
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
    if args.entropy_coef is not None:
        train_cfg.ppo.entropy_coef = args.entropy_coef
    if args.save_interval is not None:
        train_cfg.ppo.save_interval = args.save_interval
    if args.std_cap is not None:
        start, end, iters = args.std_cap
        if start <= 0 or end <= 0 or iters < 1:
            raise SystemExit("--std_cap needs START > 0, END > 0, ITERS >= 1")
        train_cfg.policy.std_cap_start, train_cfg.policy.std_cap_end = start, end
        train_cfg.policy.std_cap_iters = int(iters)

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

    if args.resume and args.init_from:
        raise SystemExit("Use either --resume or --init_from, not both")
    if args.resume:
        runner.load_checkpoint(args.resume)
        if runner.current_iter >= args.max_iter:
            vec_env.close()
            raise SystemExit(f"--max_iter is the total update count: this checkpoint resumes at update "
                             f"{runner.current_iter}, so --max_iter {args.max_iter} would train nothing. "
                             f"Use a larger value, or --init_from to start a new run from these weights.")
    if args.init_from:
        runner.init_weights_from(args.init_from)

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
