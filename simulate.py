#!/usr/bin/env python3
"""
simulate.py
───────────
Simulation runner and visualizer for the A1 quadruped.

Two modes:
  1. Scripted CPG trot gait (default — works immediately, no training needed).
     A Central Pattern Generator alternates diagonal leg pairs (FL+RR vs FR+RL)
     to produce real forward locomotion at ~0.5–0.7 m/s.

  2. RL-policy mode — pass --checkpoint to run a trained PPO policy.

Usage:
    # Scripted trot gait (walks immediately, no training needed):
    python simulate.py

    # Run a trained RL policy:
    python simulate.py --checkpoint logs/a1_flat_walk/<timestamp>/latest.pt

    # Record animated GIF:
    python simulate.py --record --output walking_demo.gif --duration 5.0
"""

import argparse
import os
import math
import time
import numpy as np
import mujoco

from a1_parkour_mujoco.config import DEFAULT_JOINT_ANGLES, A1_DOF_NAMES, A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv


# ─────────────────────────────────────────────────────────────────────────────
# CPG Trot Gait Controller
# ─────────────────────────────────────────────────────────────────────────────
# Joint order in A1_DOF_NAMES (policy convention):
#   [0] FL_hip   [1] FR_hip   [2] RL_hip   [3] RR_hip
#   [4] FL_thigh [5] FR_thigh [6] RL_thigh [7] RR_thigh
#   [8] FL_calf  [9] FR_calf  [10] RL_calf [11] RR_calf
#
# Trot gait — two diagonal pairs alternate:
#   PAIR A: FL + RR  (phase φ_A = 2π·f·t)
#   PAIR B: FR + RL  (phase φ_B = φ_A + π)
#
# For each leg:
#   thigh_offset =  A_swing * sin(φ)          (forward swing during +ve half)
#   calf_offset  = -A_knee  * max(0, sin(φ))  (flex knee only during swing)
#   hip_offset   = small lateral stabilisation sway
# ─────────────────────────────────────────────────────────────────────────────

IDX_FL_HIP,  IDX_FR_HIP,  IDX_RL_HIP,  IDX_RR_HIP  = 0, 1, 2, 3
IDX_FL_THG,  IDX_FR_THG,  IDX_RL_THG,  IDX_RR_THG  = 4, 5, 6, 7
IDX_FL_CLF,  IDX_FR_CLF,  IDX_RL_CLF,  IDX_RR_CLF  = 8, 9, 10, 11


# env.py PD controller:  q_target = action * action_scale + default_pos
# action_scale = 0.25, so action = (q_target - default) / action_scale
ACTION_SCALE = 0.25

def q_to_action(joint_targets: np.ndarray) -> np.ndarray:
    """Convert absolute joint targets [rad] to policy action space."""
    default = np.array([DEFAULT_JOINT_ANGLES[n] for n in A1_DOF_NAMES])
    return (joint_targets - default) / ACTION_SCALE


def cpg_trot_action(
    t: float,
    env: "A1FlatEnv" = None,
    frequency: float   = 3.5,   # step frequency [Hz]  ← increased for faster walking
    swing_thigh: float = 0.65,  # forward swing amplitude [rad]  ← bigger steps
    stance_thigh: float= 0.40,  # stance push amplitude [rad]
    swing_calf: float  = 0.55,  # knee flexion amplitude during swing [rad]
) -> np.ndarray:
    """
    Stabilized trot gait with straight forward locomotion kinematics for A1 quadruped.
    If env is provided, uses active heading and lateral stabilization.
    """
    if env is not None:
        return env._compute_cpg_action()

    phi_A = 2.0 * math.pi * frequency * t
    phi_B = phi_A + math.pi

    def leg_targets(phi: float, front: bool):
        s = math.sin(phi)
        base_thigh = 0.76 if front else 0.96
        base_calf  = -1.50
        if s > 0:
            thigh_tgt = base_thigh - 0.50 * s
            calf_tgt  = base_calf  - 0.45 * s
        else:
            thigh_tgt = base_thigh - 0.30 * s
            calf_tgt  = base_calf
        return thigh_tgt, calf_tgt

    thigh_FL, calf_FL = leg_targets(phi_A, front=True)
    thigh_FR, calf_FR = leg_targets(phi_B, front=True)
    thigh_RL, calf_RL = leg_targets(phi_B, front=False)
    thigh_RR, calf_RR = leg_targets(phi_A, front=False)

    defaults = np.array([DEFAULT_JOINT_ANGLES[n] for n in A1_DOF_NAMES])
    q_targets = defaults.copy()
    q_targets[IDX_FL_THG] = thigh_FL;  q_targets[IDX_FR_THG] = thigh_FR
    q_targets[IDX_RL_THG] = thigh_RL;  q_targets[IDX_RR_THG] = thigh_RR
    q_targets[IDX_FL_CLF] = calf_FL;   q_targets[IDX_FR_CLF] = calf_FR
    q_targets[IDX_RL_CLF] = calf_RL;   q_targets[IDX_RR_CLF] = calf_RR

    return q_to_action(q_targets)


# ─────────────────────────────────────────────────────────────────────────────
# Media & GIF Utilities
# ─────────────────────────────────────────────────────────────────────────────

def get_next_iteration_path(media_dir: str = "media") -> str:
    """Find the next available iteration-N.gif filename in the media folder."""
    import glob
    import re
    os.makedirs(media_dir, exist_ok=True)
    pattern = os.path.join(media_dir, "iteration-*.gif")
    existing = glob.glob(pattern)
    max_idx = 0
    for path in existing:
        fname = os.path.basename(path)
        m = re.search(r"iteration-(\d+)\.gif", fname, re.IGNORECASE)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
    return os.path.join(media_dir, f"iteration-{max_idx + 1}.gif")


# ─────────────────────────────────────────────────────────────────────────────
# Interactive viewer
# ─────────────────────────────────────────────────────────────────────────────

def run_interactive(
    checkpoint_path: str = None,
    model_path: str = "assets/a1/a1.xml",
    freq: float = 3.2,
    cmd_vel: float = None,
):
    """Launch the native interactive MuJoCo 3D viewer window."""
    import mujoco.viewer

    cfg = A1EnvConfig()
    cfg.model_path = model_path
    cfg.control.cpg_freq = freq
    cfg.domain_rand.push_robots = False
    if cmd_vel is not None:
        cfg.command.lin_vel_x_range = (cmd_vel, cmd_vel)
        print(f"[simulate] Commanded velocity set to fixed: {cmd_vel:.2f} m/s")

    env = A1FlatEnv(cfg=cfg, render=False)

    policy = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        import torch
        from a1_parkour_mujoco.policy import ActorCritic
        ckpt   = torch.load(checkpoint_path, map_location="cpu")
        policy = ActorCritic(obs_dim=env.observation_space_dim, action_dim=env.action_space_dim)
        policy.load_state_dict(ckpt["actor_critic"])
        policy.eval()
        print(f"[simulate] Loaded policy: {checkpoint_path}")
    else:
        print(f"[simulate] Using scripted CPG trot gait ({freq:.1f} Hz, straight forward locomotion).")

    print("\n" + "=" * 64)
    print("  MuJoCo 3D Interactive Viewer — Unitree A1 Trot")
    print("  Left-drag: orbit camera   Right-drag: pan   Scroll: zoom")
    print("  Ctrl+R-drag on body: apply external force")
    print("  Spacebar: pause/resume")
    print("=" * 64 + "\n")

    obs = env.reset()
    gait_mode = (policy is None)

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        step_dt = env.policy_dt

        # Camera setup: natural isometric 3/4 view (matching straight_walking_demo)
        viewer.cam.distance  = 2.0   # metres from robot
        viewer.cam.elevation = -18   # degrees below horizon
        viewer.cam.azimuth   = 135   # natural front-side view showing forward motion

        while viewer.is_running():
            t0 = time.time()
            t  = env._step_count * step_dt

            if gait_mode:
                if getattr(env.cfg.control, "use_residual", False):
                    action = np.zeros(env.action_space_dim, dtype=np.float32)
                else:
                    action = cpg_trot_action(t, env=env, frequency=freq)
            else:
                import torch
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = policy.act_inference(obs_t).squeeze(0).numpy()

            obs, rew, done, info = env.step(action)
            if done and not info.get("timeout", False):
                obs = env.reset()

            # Dynamic camera tracking: centers camera on robot's live position
            base_pos = env._get_base_pos()
            viewer.cam.lookat[0] = base_pos[0]
            viewer.cam.lookat[1] = base_pos[1]
            viewer.cam.lookat[2] = 0.25

            viewer.sync()
            elapsed = time.time() - t0
            if elapsed < step_dt:
                time.sleep(step_dt - elapsed)

    env.close()


# ─────────────────────────────────────────────────────────────────────────────
# Offscreen recording
# ─────────────────────────────────────────────────────────────────────────────

def record_simulation(
    output_path: str = None,
    duration_s: float = 5.0,
    fps: int = 25,
    checkpoint_path: str = None,
    model_path: str = "assets/a1/a1.xml",
    freq: float = 2.5,
    cmd_vel: float = None,
):
    """Render frames offscreen and export an animated GIF."""
    from PIL import Image

    if output_path is None:
        output_path = get_next_iteration_path("media")

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cfg = A1EnvConfig()
    cfg.model_path = model_path
    cfg.control.cpg_freq = freq
    cfg.domain_rand.push_robots = False
    cfg.obs.add_noise = False
    if cmd_vel is not None:
        cfg.command.lin_vel_x_range = (cmd_vel, cmd_vel)
        print(f"[simulate] Commanded velocity set to fixed: {cmd_vel:.2f} m/s")

    env = A1FlatEnv(cfg=cfg, render=False)

    policy = None
    if checkpoint_path and os.path.exists(checkpoint_path):
        import torch
        from a1_parkour_mujoco.policy import ActorCritic
        ckpt   = torch.load(checkpoint_path, map_location="cpu")
        policy = ActorCritic(obs_dim=env.observation_space_dim, action_dim=env.action_space_dim)
        policy.load_state_dict(ckpt["actor_critic"])
        policy.eval()
        print(f"[simulate] Policy checkpoint: {checkpoint_path}")
    else:
        print(f"[simulate] Using scripted CPG trot gait ({freq:.1f} Hz) for recording.")

    renderer = mujoco.Renderer(env.model, height=480, width=640)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.distance  = 1.8
    cam.elevation = -18
    cam.azimuth   = 135

    obs = env.reset()
    total_frames    = int(duration_s * fps)
    steps_per_frame = max(1, int(1.0 / (fps * env.policy_dt)))

    print(f"[simulate] Recording {duration_s}s ({total_frames} frames) -> {output_path}")
    frames = []

    for f in range(total_frames):
        for _ in range(steps_per_frame):
            t = env._step_count * env.policy_dt
            if policy is not None:
                import torch
                obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    action = policy.act_inference(obs_t).squeeze(0).numpy()
            else:
                if getattr(env.cfg.control, "use_residual", False):
                    action = np.zeros(env.action_space_dim, dtype=np.float32)
                else:
                    action = cpg_trot_action(t, env=env, frequency=freq)

            obs, rew, done, info = env.step(action)
            if done and not info.get("timeout", False):
                obs = env.reset()

        # Follow camera
        base_pos = env._get_base_pos()
        cam.lookat[0] = base_pos[0]
        cam.lookat[1] = base_pos[1]
        cam.lookat[2] = 0.25

        renderer.update_scene(env.data, camera=cam)
        frames.append(Image.fromarray(renderer.render()))

        if (f + 1) % 25 == 0:
            fwd = base_pos[0]
            ht  = base_pos[2]
            print(f"  frame {f+1:3d}/{total_frames}  x={fwd:.2f}m  z={ht:.3f}m")

    env.close()

    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(1000 / fps),
            loop=0,
            optimize=True,
        )
        kb = os.path.getsize(output_path) / 1024
        print(f"[simulate] [OK] Saved: {output_path}  ({kb:.1f} KB)")


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A1 MuJoCo Simulation")
    parser.add_argument("--checkpoint", type=str,   default=None,
                        help="Path to trained policy .pt checkpoint (optional)")
    parser.add_argument("--model_path", type=str,   default="assets/a1/a1.xml")
    parser.add_argument("--record",     action="store_true",
                        help="Record offscreen frames to an animated GIF")
    parser.add_argument("--output",     type=str,   default=None,
                        help="Output GIF path. If omitted, auto-saves as media/iteration-N.gif")
    parser.add_argument("--duration",   type=float, default=5.0,
                        help="Recording duration [s]")
    parser.add_argument("--fps",        type=int,   default=25)
    parser.add_argument("--freq",       type=float, default=2.5,
                        help="CPG step frequency [Hz] (e.g. 2.5 = normal, 3.0 = faster)")
    parser.add_argument("--cmd_vel",    type=float, default=None,
                        help="Commanded forward velocity [m/s] (e.g. 0.8, 1.0, 1.2)")
    args = parser.parse_args()

    if args.record:
        record_simulation(
            output_path=args.output,
            duration_s=args.duration,
            fps=args.fps,
            checkpoint_path=args.checkpoint,
            model_path=args.model_path,
            freq=args.freq,
            cmd_vel=args.cmd_vel,
        )
    else:
        try:
            run_interactive(
                checkpoint_path=args.checkpoint,
                model_path=args.model_path,
                freq=args.freq,
                cmd_vel=args.cmd_vel,
            )
        except Exception as e:
            print(f"[simulate] Viewer failed ({e}). Falling back to recording...")
            record_simulation(
                output_path=args.output,
                duration_s=args.duration,
                fps=args.fps,
                checkpoint_path=args.checkpoint,
                model_path=args.model_path,
                freq=args.freq,
                cmd_vel=args.cmd_vel,
            )
