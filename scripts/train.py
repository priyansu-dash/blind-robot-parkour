#!/usr/bin/env python3
"""
train.py
────────
Entry point for teacher-policy training.

Usage:
    python scripts/train.py [options]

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
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root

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
    p.add_argument("--num_workers", type=int, default=1,
                   help="worker processes that step the environments (1 = all in the main process, "
                        "unchanged behaviour). Each worker holds num_envs/num_workers environments.")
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
    p.add_argument("--terrain_reward", action="store_true",
                   help="Phase 5 terrain reward t1: anti-stall termination, crossing bonus, relaxed posture "
                        "penalties in the obstacle zone, feet_stumble (documentation/phase5_terrain.md section 7)")
    p.add_argument("--cross_bonus", type=float, default=None, help="Terrain reward: crossing bonus (default 5.0)")
    p.add_argument("--stall", type=float, nargs=2, default=None, metavar=("WINDOW_S", "MIN_PROGRESS_M"),
                   help="Terrain reward: stall window [s] and minimum progress [m] (default 1.5 0.15)")
    p.add_argument("--stall_penalty", type=float, default=None,
                   help="Non-terminating stall penalty per second (use with --no_stall_terminate)")
    p.add_argument("--swing_boost", action="store_true",
                   help="Terrain-aware swing height in the gait generator (obstacle episodes only)")
    p.add_argument("--swing_per_leg", action="store_true",
                   help="With --swing_boost: per-leg lift with lift-then-reach swing (terrain.swing_per_leg)")
    p.add_argument("--stumble_calf", action="store_true",
                   help="Terrain reward: also penalize calf (shin) hits on vertical faces")
    p.add_argument("--posture_reward", action="store_true",
                   help="Terrain: roll penalty, stronger orientation and residual penalties off the obstacle zone")
    p.add_argument("--posture_v2", action="store_true",
                   help="With --posture_reward: hip-abduction, body-height, in-zone pitch and hind-clearance terms")
    p.add_argument("--front_brace", type=float, default=None,
                   help="With --swing_per_leg: front legs hold a braced stance (rad forward) while hinds clear")
    p.add_argument("--rear_lift_scale", type=float, default=None,
                   help="With --swing_per_leg: multiply the hind legs' per-leg lift (default 1.0)")
    p.add_argument("--rear_knee_lift", type=float, default=None,
                   help="With --swing_per_leg: in-phase hind thigh flexion per unit lift (default 0)")
    p.add_argument("--hind_clearance", type=float, default=None,
                   help="Override the in-zone hind-foot clearance reward weight (--posture_v2 sets 0.5)")
    p.add_argument("--posture_roll", type=float, default=None,
                   help="Override the roll penalty weight (default -10)")
    p.add_argument("--hip_sym", type=float, default=None,
                   help="Left/right hip-abduction symmetry penalty weight (e.g. -4; default off)")
    p.add_argument("--skill_obs", action="store_true",
                   help="Terrain: append the privileged obstacle-skill vector (walk/climb/jump, distance, size)")
    p.add_argument("--privileged_critic", action="store_true",
                   help="Segment A: the critic also sees training-only state (terrain, edge distances, true "
                        "velocity, contacts, randomization); a warm-start critic is widened with zero columns")
    p.add_argument("--level_cmd", type=float, default=None, metavar="TOP",
                   help="Segment B: obstacle-episode command range rises with level, up to TOP m/s at the "
                        "top level (e.g. 1.5; lower end rises half as much)")
    p.add_argument("--sprint", type=float, nargs=2, default=None, metavar=("FRAC", "TOP"),
                   help="Segment B: fraction FRAC of flat episodes draw commands from [cmd_hi, TOP]")
    p.add_argument("--speed_gate", type=float, nargs=4, default=None, metavar=("START", "STEP", "RATIO", "EPISODES"),
                   help="Segment B: cap the extended commands at START m/s; raise by STEP when the last "
                        "EPISODES sprint episodes track at least RATIO of their command (needs --sprint)")
    p.add_argument("--level_cmd_widen", action="store_true",
                   help="Level-tied commands keep the lower end of --cmd_range: [lo, hi + f(TOP - hi)]")
    p.add_argument("--speed_gate_relative", action="store_true",
                   help="Speed gate fix: steady-state steps only, RATIO relative to ordinary flat episodes "
                        "(e.g. --speed_gate 1.0 0.1 0.9 100 --speed_gate_relative)")
    p.add_argument("--posture_residual_scope", choices=("all", "obstacle"), default=None,
                   help="Segment B: apply the posture residual penalty in all episodes (default) or only "
                        "in obstacle episodes")
    p.add_argument("--edge_penalty", type=float, default=None,
                   help="Segment C: per-second penalty per foot in contact within 5 cm of an obstacle edge "
                        "(negative, e.g. -1.0; Extreme Parkour feet_edge)")
    p.add_argument("--penalty_ramp", type=int, default=None, metavar="ITERS",
                   help="Segment C: ramp the edge penalty from 0.2 to 1.0 of its weight over ITERS updates")
    p.add_argument("--zone_relief", type=float, default=None,
                   help="Segment C: multiply torque, joint-acceleration, action-rate and action-magnitude "
                        "penalties by this factor inside the obstacle zone (e.g. 0.3)")
    p.add_argument("--zone_energy", type=float, default=None,
                   help="Segment C: per-second weight on positive mechanical power in the obstacle zone "
                        "(negative; write --zone_energy=-5e-5, which matches the torque cost of the current gait)")
    p.add_argument("--gap_demote", action="store_true",
                   help="Segment C: demote a gap episode that reached the gap but did not land beyond it")
    p.add_argument("--takeoff_prior", type=float, nargs=7, default=None,
                   metavar=("LEAD", "DUR", "HIND_DELAY", "CROUCH", "PUSH_F", "PUSH_H", "HIP"),
                   help="Segment D: scripted take-off motion added to the joint targets near an obstacle "
                        "(see TerrainConfig.takeoff_prior); needs --prior_fade")
    p.add_argument("--prior_fade", type=int, nargs=2, default=None, metavar=("START", "END"),
                   help="Segment D: prior weight 1 until START updates, cosine fade to 0 at END (< --max_iter)")
    p.add_argument("--prior_types", nargs="+", choices=("hurdle", "step", "gap"), default=None,
                   help="Segment D: obstacle types the take-off prior acts on (default all three)")
    p.add_argument("--cpg_fade", type=float, default=None, metavar="F",
                   help="Segment E: near obstacles, multiply the gait-generator offsets by 1 - F (0 < F <= 1)")
    p.add_argument("--cpg_fade_sched", type=int, nargs=2, default=None, metavar=("START", "END"),
                   help="Segment E: fade weight 0 until START updates, linear to 1 at END (default: full from the start)")
    p.add_argument("--cpg_fade_types", nargs="+", choices=("hurdle", "step", "gap"), default=None,
                   help="Segment E: obstacle types the fade acts on (default all three)")
    p.add_argument("--cpg_fade_window", type=float, nargs=3, default=None, metavar=("BEFORE", "AFTER", "RAMP"),
                   help="Segment E: full fade from BEFORE m ahead of the first edge to AFTER m past the last, "
                        "linear ramps of RAMP m (default 0.45 0.45 0.25)")
    p.add_argument("--gap_land_bonus", type=float, default=None,
                   help="Segment F: one-off reward when a front foot first lands beyond the far gap lip")
    p.add_argument("--gap_height", type=float, nargs=2, default=None, metavar=("W", "REF"),
                   help="Segment F: per-second reward W x clip((base height - REF) / 0.1, 0, 1) over the gap")
    p.add_argument("--gap_foot", type=float, default=None,
                   help="Segment F: per-second penalty per foot below the surface inside the gap (negative, e.g. -2)")
    p.add_argument("--adaptive_levels", type=float, nargs=4, default=None, metavar=("UP", "DOWN", "MIN_N", "COOLDOWN"),
                   help="Segment G: per-type level windows set by the runner (e.g. 0.65 0.3 20 10)")
    p.add_argument("--feet_stumble", type=float, nargs=2, default=None, metavar=("W", "RATIO"),
                   help="terrain feet_stumble weight (default -1.0) and horizontal/vertical force ratio (default 4.0)")
    p.add_argument("--hind_contact", type=float, default=None, metavar="W",
                   help="penalty per second per hind thigh/calf/foot touching a hurdle or step face (negative)")
    p.add_argument("--gap_anchor", nargs=2, default=None, metavar=("CKPT", "COEF"),
                   help="keep the action mean close to CKPT on gap-zone states (MSE x COEF in the PPO loss)")
    p.add_argument("--no_stall_terminate", action="store_true",
                   help="Terrain reward without the anti-stall termination (ablation)")
    p.add_argument("--freeze_actor", action="store_true",
                   help="Critic warm-up: train only the value function (actor and action std frozen)")
    p.add_argument("--alive_cmd_ref", type=float, default=None, metavar="REF",
                   help="Slow-command fix: alive reward x min(1, cmd / REF) (e.g. 0.8)")
    p.add_argument("--success_bootstrap", action="store_true",
                   help="B5: bootstrap the value at a successful course end like at a timeout (no reward "
                        "for walking slowly to stretch the episode)")
    p.add_argument("--desired_kl", type=float, default=None, help="Override the adaptive-LR KL target (default 0.02)")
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
        env_cfg.terrain.shaping = bool(args.terrain_reward)
        if args.cross_bonus is not None:
            env_cfg.terrain.cross_bonus = args.cross_bonus
        if args.stall is not None:
            env_cfg.terrain.stall_window_s, env_cfg.terrain.stall_min_progress = args.stall
        if args.stall_penalty is not None:
            env_cfg.terrain.stall_penalty = args.stall_penalty
        env_cfg.terrain.swing_boost = bool(args.swing_boost or args.swing_per_leg)
        env_cfg.terrain.swing_per_leg = bool(args.swing_per_leg)
        env_cfg.terrain.stumble_calf = bool(args.stumble_calf)
        env_cfg.terrain.posture_reward = bool(args.posture_reward)
        env_cfg.terrain.skill_obs = bool(args.skill_obs)
        if args.posture_v2:
            env_cfg.terrain.posture_reward = True
            env_cfg.terrain.posture_hip = -2.0
            env_cfg.terrain.posture_height = -100.0
            env_cfg.terrain.posture_zone_pitch = -5.0
            env_cfg.terrain.hind_clearance = 0.5
        if args.front_brace is not None:
            env_cfg.terrain.front_brace = float(args.front_brace)
        for flag, field in (("rear_lift_scale", "rear_lift_scale"), ("rear_knee_lift", "rear_knee_lift"),
                            ("hind_clearance", "hind_clearance"), ("posture_roll", "posture_roll"),
                            ("hip_sym", "posture_hip_sym")):
            if getattr(args, flag) is not None:
                setattr(env_cfg.terrain, field, float(getattr(args, flag)))
        if args.no_stall_terminate:
            env_cfg.terrain.stall_terminate = False
        if args.feet_stumble is not None:
            w, ratio = args.feet_stumble
            if w > 0 or ratio <= 0:
                raise SystemExit("--feet_stumble needs W <= 0 and RATIO > 0")
            env_cfg.terrain.feet_stumble, env_cfg.terrain.stumble_ratio = float(w), float(ratio)
    elif args.terrain_reward:
        raise SystemExit("--terrain_reward requires --terrain")
    if args.privileged_critic:
        env_cfg.obs.privileged_critic = True
    if args.level_cmd is not None:
        if not args.terrain or args.level_cmd <= env_cfg.command.lin_vel_x_range[1]:
            raise SystemExit("--level_cmd needs --terrain and TOP above the command maximum")
        env_cfg.command.level_top = float(args.level_cmd)
        env_cfg.command.level_cmd_widen = bool(args.level_cmd_widen)
    if args.sprint is not None:
        frac, top = args.sprint
        if not 0 < frac < 1 or top <= env_cfg.command.lin_vel_x_range[1]:
            raise SystemExit("--sprint needs 0 < FRAC < 1 and TOP above the command maximum")
        env_cfg.command.sprint_frac, env_cfg.command.sprint_top = float(frac), float(top)
    if args.speed_gate is not None:
        if args.sprint is None:
            raise SystemExit("--speed_gate needs --sprint (the tracking test runs on sprint episodes)")
        start, step, ratio, episodes = args.speed_gate
        if start <= env_cfg.command.lin_vel_x_range[1] or step <= 0 or not 0 < ratio <= 1 or episodes < 1:
            raise SystemExit("--speed_gate needs START above the command maximum, STEP > 0, 0 < RATIO <= 1")
        c = env_cfg.command
        c.speed_gate_start, c.speed_gate_step = float(start), float(step)
        c.speed_gate_ratio, c.speed_gate_episodes = float(ratio), int(episodes)
        c.speed_gate_relative = bool(args.speed_gate_relative)
    if args.level_cmd_widen and args.level_cmd is None:
        raise SystemExit("--level_cmd_widen needs --level_cmd")
    if args.speed_gate_relative and args.speed_gate is None:
        raise SystemExit("--speed_gate_relative needs --speed_gate")
    if args.posture_residual_scope is not None:
        env_cfg.terrain.posture_residual_scope = args.posture_residual_scope
    seg_c = (args.edge_penalty, args.penalty_ramp, args.zone_relief, args.zone_energy)
    if (any(v is not None for v in seg_c) or args.gap_demote) and not args.terrain:
        raise SystemExit("segment C flags need --terrain")
    if args.edge_penalty is not None:
        if args.edge_penalty > 0:
            raise SystemExit("--edge_penalty is a penalty: pass a negative weight")
        env_cfg.terrain.edge_penalty = float(args.edge_penalty)
    if args.penalty_ramp is not None:
        if args.edge_penalty is None or args.penalty_ramp < 1:
            raise SystemExit("--penalty_ramp needs --edge_penalty and ITERS >= 1")
        env_cfg.terrain.penalty_ramp_iters = int(args.penalty_ramp)
    if args.zone_relief is not None:
        if not 0 <= args.zone_relief <= 1:
            raise SystemExit("--zone_relief must lie in [0, 1]")
        env_cfg.terrain.zone_relief = float(args.zone_relief)
    if args.zone_energy is not None:
        if args.zone_energy > 0:
            raise SystemExit("--zone_energy is a penalty: pass a negative weight")
        env_cfg.terrain.zone_energy = float(args.zone_energy)
    env_cfg.terrain.gap_demote = bool(args.gap_demote)
    if (args.takeoff_prior is None) != (args.prior_fade is None):
        raise SystemExit("--takeoff_prior and --prior_fade go together")
    if args.takeoff_prior is not None:
        if not args.terrain:
            raise SystemExit("--takeoff_prior needs --terrain")
        lead, dur, delay, crouch, push_f, push_h, hip = args.takeoff_prior
        start, end = args.prior_fade
        if not 0 <= start < end:
            raise SystemExit("--prior_fade needs 0 <= START < END")
        if end >= args.max_iter:
            raise SystemExit(f"--prior_fade END ({end}) must be below --max_iter ({args.max_iter}): the run must "
                             "finish with the prior weight at 0, so the final policy does not depend on it")
        if lead <= 0 or dur <= 0 or delay < 0:
            raise SystemExit("--takeoff_prior needs LEAD > 0, DUR > 0, HIND_DELAY >= 0")
        t = env_cfg.terrain
        t.takeoff_prior = True
        t.prior_lead, t.prior_duration, t.prior_hind_delay = float(lead), float(dur), float(delay)
        t.prior_crouch, t.prior_push_front, t.prior_push_hind, t.prior_hip = map(float, (crouch, push_f, push_h, hip))
        t.prior_fade = (int(start), int(end))
        if args.prior_types is not None:
            t.prior_types = tuple(args.prior_types)
    elif args.prior_types is not None:
        raise SystemExit("--prior_types needs --takeoff_prior")
    seg_efg = (args.cpg_fade, args.gap_land_bonus, args.gap_height, args.gap_foot, args.adaptive_levels)
    if any(v is not None for v in seg_efg) and not args.terrain:
        raise SystemExit("segment E-G flags need --terrain")
    t = env_cfg.terrain
    if args.cpg_fade is not None:
        if not 0.0 < args.cpg_fade <= 1.0:
            raise SystemExit("--cpg_fade must lie in (0, 1]")
        t.cpg_fade = float(args.cpg_fade)
        if args.cpg_fade_sched is not None:
            start, end = args.cpg_fade_sched
            if not 0 <= start < end:
                raise SystemExit("--cpg_fade_sched needs 0 <= START < END")
            t.cpg_fade_sched = (int(start), int(end))
        if args.cpg_fade_types is not None:
            t.cpg_fade_types = tuple(args.cpg_fade_types)
        if args.cpg_fade_window is not None:
            t.cpg_fade_before, t.cpg_fade_after, t.cpg_fade_ramp = map(float, args.cpg_fade_window)
    elif any(v is not None for v in (args.cpg_fade_sched, args.cpg_fade_types, args.cpg_fade_window)):
        raise SystemExit("--cpg_fade_sched/_types/_window need --cpg_fade")
    if args.gap_land_bonus is not None:
        t.gap_land_bonus = float(args.gap_land_bonus)
    if args.gap_foot is not None:
        if args.gap_foot > 0:
            raise SystemExit("--gap_foot is a penalty: pass a negative weight")
        t.gap_foot = float(args.gap_foot)
    if args.gap_height is not None:
        t.gap_height, t.gap_height_ref = map(float, args.gap_height)
    if args.adaptive_levels is not None:
        up, down, min_n, cooldown = args.adaptive_levels
        if not 0 <= down < up <= 1 or min_n < 1 or cooldown < 0:
            raise SystemExit("--adaptive_levels needs 0 <= DOWN < UP <= 1, MIN_N >= 1, COOLDOWN >= 0")
        t.adaptive_levels = True
        t.adaptive_up, t.adaptive_down = float(up), float(down)
        t.adaptive_min_n, t.adaptive_cooldown = int(min_n), int(cooldown)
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
    if args.desired_kl is not None:
        train_cfg.ppo.desired_kl = args.desired_kl
    train_cfg.ppo.success_bootstrap = bool(args.success_bootstrap)
    if args.hind_contact is not None:
        if args.hind_contact > 0 or not args.terrain:
            raise SystemExit("--hind_contact needs --terrain and a negative weight")
        env_cfg.terrain.hind_contact = float(args.hind_contact)
    if args.gap_anchor is not None:
        if not args.skill_obs:
            raise SystemExit("--gap_anchor needs --skill_obs (the gap zone is read from the skill input)")
        train_cfg.ppo.anchor_checkpoint, train_cfg.ppo.anchor_coef = args.gap_anchor[0], float(args.gap_anchor[1])
    if args.alive_cmd_ref is not None:
        if args.alive_cmd_ref <= 0:
            raise SystemExit("--alive_cmd_ref must be > 0")
        env_cfg.reward.alive_cmd_ref = float(args.alive_cmd_ref)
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
    vec_env = VecA1FlatEnv(num_envs=args.num_envs, cfg=env_cfg,
                           num_workers=args.num_workers, seed=args.seed)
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

    if args.freeze_actor:
        # Parameters without gradients are skipped by Adam (including weight decay), so the
        # policy stays exactly the loaded one while the critic trains.
        for prm in list(runner.actor_critic.actor.parameters()) + [runner.actor_critic.log_std]:
            prm.requires_grad_(False)
        print("  [OK] Actor and action std frozen (critic warm-up)")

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
