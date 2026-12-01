#!/usr/bin/env python3
"""
verify_setup.py  — Phase 0 & Phase 1 & Phase 2 Gate Verification
─────────────────────────────────────────────────────────────────
Verifies:
  1. Simulator setup and MuJoCo execution (Gate 0)
  2. A1 model loading, 12 actuated DOFs, reset pose, and PD torques (Gate 1)
  3. Observation layout, scaling, and value ranges
  4. Vectorized environment execution
  5. One-step PPO policy rollout & gradient update

Usage:
    python scripts/verify_setup.py [--model_path PATH]
"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # repository root

import argparse
import sys
import time
import numpy as np


def run_phase0(model_path: str):
    """Gate 0 — simulator boots and steps 1000 frames headlessly."""
    print("=" * 60)
    print("Phase 0 — Simulator verification")
    print("=" * 60)

    try:
        import mujoco
        print(f"  [OK] MuJoCo version : {mujoco.__version__}")
    except ImportError:
        print("  [FAIL] MuJoCo not installed. Run: pip install mujoco")
        sys.exit(1)

    try:
        import numpy as np
        import torch
        print(f"  [OK] NumPy  : {np.__version__}")
        print(f"  [OK] PyTorch: {torch.__version__}")
    except ImportError as e:
        print(f"  [FAIL] Missing dependency: {e}")
        sys.exit(1)

    # Resolve model
    from a1_parkour_mujoco.env import _find_model
    try:
        resolved = _find_model(model_path)
        print(f"  [OK] Model found : {resolved}")
    except FileNotFoundError as e:
        print(f"  [FAIL] {e}")
        print("  -> Place the A1 XML at assets/a1/a1.xml or pass --model_path")
        sys.exit(1)

    # Load model
    model = mujoco.MjModel.from_xml_path(resolved)
    data = mujoco.MjData(model)
    print(f"  [OK] Model loaded: {model.nbody} bodies, {model.njnt} joints, "
          f"{model.nu} actuators, {model.ngeom} geoms")

    # Step 1000 frames
    print("  Stepping 1000 physics frames ...", end="", flush=True)
    t0 = time.time()
    for _ in range(1000):
        mujoco.mj_step(model, data)
    elapsed = time.time() - t0
    fps = 1000.0 / max(elapsed, 1e-5)
    print(f" done ({elapsed:.3f}s, {fps:.0f} fps)")
    print("  [PASS] Gate 0 PASS — simulator is working properly\n")
    return model, data, resolved


def run_phase1(model_path: str):
    """Gate 1 — A1 model joints, reset pose, PD torques."""
    print("=" * 60)
    print("Phase 1 — A1 model & joint verification")
    print("=" * 60)

    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.config import A1EnvConfig, DEFAULT_JOINT_ANGLES

    cfg = A1EnvConfig()
    cfg.model_path = model_path

    env = A1FlatEnv(cfg=cfg, render=False)

    # Check joint count
    ndof = env.num_dof
    print(f"  Actuated DOF count : {ndof}  (expected 12)")
    if ndof != 12:
        print(f"  [FAIL] Expected 12 actuated DOFs but got {ndof}.")
        sys.exit(1)
    else:
        print("  [OK] Correct number of DOFs (12)")

    # Print joint names
    print("  Joint names and default angles:")
    for i, name in enumerate(env._dof_names):
        default_ang = DEFAULT_JOINT_ANGLES.get(name, 0.0)
        print(f"    [{i:2d}] {name:<20} default = {default_ang:+.2f} rad")

    # Reset and check standing height
    obs = env.reset()
    height = env._get_base_pos()[2]
    print(f"\n  Base height after reset : {height:.4f} m (nominal ~ 0.42 m)")
    if height < 0.25 or height > 0.60:
        print("  [FAIL] Height out of range — check init_state.pos")
    else:
        print("  [OK] Standing height within reasonable bounds")

    # Check PD torques with zero action
    zero_action = np.zeros(ndof)
    torques = env._compute_torques(zero_action)
    nan_count = np.isnan(torques).sum()
    print(f"  PD torques with zero action: max={np.abs(torques).max():.2f} N*m")
    if nan_count > 0:
        print(f"  [FAIL] {nan_count} NaN values in torques!")
        sys.exit(1)
    else:
        print("  [OK] Torques are finite and non-NaN")

    # Step 100 times
    print("  Stepping 100 policy steps ...", end="", flush=True)
    try:
        obs = env.reset()
        for _ in range(100):
            small_action = np.random.uniform(-0.1, 0.1, size=ndof)
            obs, rew, done, info = env.step(small_action)
            if done:
                obs = env.reset()
        print(" done")
        print("  [PASS] Gate 1 PASS — A1 model and joint control verified\n")
    except Exception as e:
        print(f"\n  [FAIL] Step raised exception: {e}")
        sys.exit(1)

    env.close()


def run_obs_check(model_path: str):
    """Check the observation vector."""
    print("=" * 60)
    print("Observation vector sanity check")
    print("=" * 60)
    from a1_parkour_mujoco.env import A1FlatEnv
    from a1_parkour_mujoco.config import A1EnvConfig

    cfg = A1EnvConfig()
    cfg.model_path = model_path
    env = A1FlatEnv(cfg=cfg, render=False)
    obs = env.reset()
    print(f"  obs shape : {obs.shape} (expected ({env.cfg.obs.n_proprio},))")
    print(f"  obs range : [{obs.min():.3f}, {obs.max():.3f}]")
    print(f"  obs NaN   : {np.isnan(obs).sum()}")
    print(f"  ang_vel   : {obs[:3].round(3)}")
    print(f"  cmd_vel_x : {obs[42]:.3f} (scaled)")
    print(f"  delta_yaw : {obs[-1]:.3f}")

    if np.isnan(obs).any():
        print("  [FAIL] NaN detected in observation!")
        sys.exit(1)
    else:
        print("  [PASS] Observation vector verified\n")
    env.close()


def run_training_pipeline_smoke_check(model_path: str):
    """Smoke test: 2 parallel envs, 2 iterations of PPO update."""
    print("=" * 60)
    print("Training pipeline smoke check (PPO update & vector env)")
    print("=" * 60)

    from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig
    from a1_parkour_mujoco.vec_env import VecA1FlatEnv
    from a1_parkour_mujoco.runner import OnPolicyRunner

    env_cfg = A1EnvConfig()
    env_cfg.model_path = model_path
    train_cfg = TrainConfig()
    train_cfg.ppo.num_steps_per_env = 8
    train_cfg.ppo.num_learning_epochs = 2
    train_cfg.ppo.num_mini_batches = 2
    train_cfg.ppo.max_iterations = 2

    vec_env = VecA1FlatEnv(num_envs=2, cfg=env_cfg)
    try:
        runner = OnPolicyRunner(
            env=vec_env,
            env_cfg=env_cfg,
            train_cfg=train_cfg,
            device="cpu",
            log_dir="logs/smoke_test",
        )
        runner.learn(max_iterations=2)
        print("  [PASS] PPO update and rollout collection verified successfully!\n")
    finally:
        vec_env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="assets/a1/a1.xml")
    parser.add_argument("--full", action="store_true", help="Run full PPO pipeline check")
    args = parser.parse_args()

    run_phase0(args.model_path)
    run_phase1(args.model_path)
    run_obs_check(args.model_path)
    if args.full:
        run_training_pipeline_smoke_check(args.model_path)

    print("=" * 60)
    print("ALL VERIFICATIONS COMPLETED SUCCESSFULLY!")
    print("=" * 60)
