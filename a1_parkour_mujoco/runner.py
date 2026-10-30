"""
runner.py
─────────
On-policy training runner — the equivalent of rsl_rl's OnPolicyRunner.

Responsibilities:
  1. Collect rollouts from the vectorised environment.
  2. Call PPO.update() to improve the policy.
  3. Log training metrics to stdout and to a CSV file.
  4. Save checkpoints (policy weights + training state).
  5. Support resuming from a checkpoint.

Usage (from train.py):
    runner = OnPolicyRunner(vec_env, cfg, train_cfg, device)
    runner.learn(max_iterations)
"""

import os
import time
import csv
import json
from datetime import datetime
from typing import Optional

import numpy as np
import torch

from .config import A1EnvConfig, TrainConfig
from .policy import ActorCritic
from .ppo import PPO
from .vec_env import VecA1FlatEnv


class OnPolicyRunner:
    """
    Training runner for the teacher policy.

    Parameters
    ----------
    env : VecA1FlatEnv
    env_cfg : A1EnvConfig
    train_cfg : TrainConfig
    device : str
    log_dir : str
    """

    def __init__(
        self,
        env: VecA1FlatEnv,
        env_cfg: A1EnvConfig,
        train_cfg: TrainConfig,
        device: str  = "cpu",
        log_dir: str = "logs",
    ):
        self.env       = env
        self.env_cfg   = env_cfg
        self.cfg       = train_cfg
        self.device    = device

        # Build log directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = os.path.join(
            log_dir,
            train_cfg.ppo.experiment_name,
            timestamp,
        )
        os.makedirs(self.log_dir, exist_ok=True)
        self._save_configs()

        # Build actor-critic
        self.actor_critic = ActorCritic(
            obs_dim            = env.obs_dim,
            action_dim         = env.action_dim,
            actor_hidden_dims  = train_cfg.policy.actor_hidden_dims,
            critic_hidden_dims = train_cfg.policy.critic_hidden_dims,
            activation         = train_cfg.policy.activation,
            init_noise_std     = train_cfg.policy.init_noise_std,
        ).to(device)

        # Build PPO
        ppo_cfg = train_cfg.ppo
        self.ppo = PPO(
            actor_critic          = self.actor_critic,
            clip_param            = ppo_cfg.clip_param,
            num_learning_epochs   = ppo_cfg.num_learning_epochs,
            num_mini_batches      = ppo_cfg.num_mini_batches,
            value_loss_coef       = ppo_cfg.value_loss_coef,
            entropy_coef          = ppo_cfg.entropy_coef,
            learning_rate         = ppo_cfg.learning_rate,
            weight_decay          = getattr(ppo_cfg, "weight_decay", 1e-4),
            max_grad_norm         = ppo_cfg.max_grad_norm,
            use_clipped_value_loss= ppo_cfg.use_clipped_value_loss,
            schedule              = ppo_cfg.schedule,
            desired_kl            = ppo_cfg.desired_kl,
            gamma                 = ppo_cfg.gamma,
            lam                   = ppo_cfg.lam,
            device                = device,
        )
        self.ppo.init_storage(
            num_envs         = env.num_envs,
            num_steps_per_env= ppo_cfg.num_steps_per_env,
            obs_dim          = env.obs_dim,
            action_dim       = env.action_dim,
        )

        # CSV log
        self._csv_path = os.path.join(self.log_dir, "training_log.csv")
        self._csv_headers_written = False

        self.current_iter = 0

        # Curriculum state (Path 1)
        self.curriculum_cfg = getattr(self.env_cfg, "curriculum", None)
        self.curriculum_enabled = (
            self.curriculum_cfg.enabled if self.curriculum_cfg is not None else False
        )
        if self.curriculum_enabled:
            self.current_vel_min = float(self.curriculum_cfg.initial_vel_x_range[0])
            self.current_vel_max = float(self.curriculum_cfg.initial_vel_x_range[1])
            self.target_vel_max  = float(self.curriculum_cfg.target_vel_x_max)
            self.env.set_command_range(self.current_vel_min, self.current_vel_max)
        else:
            self.current_vel_min, self.current_vel_max = self.env_cfg.command.lin_vel_x_range
            self.target_vel_max = self.current_vel_max

        self.tracking_errors_recent: list = []
        self.tracking_rews_recent: list = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def learn(self, max_iterations: Optional[int] = None):
        """Main training loop."""
        if max_iterations is None:
            max_iterations = self.cfg.ppo.max_iterations

        obs_np = self.env.reset()
        obs    = torch.tensor(obs_np, dtype=torch.float32, device=self.device)

        print(f"\n{'='*60}")
        print(f" Training: {self.cfg.ppo.experiment_name}")
        print(f" log_dir : {self.log_dir}")
        print(f" device  : {self.device}")
        print(f" envs    : {self.env.num_envs}")
        print(f" max_iter: {max_iterations}")
        if self.curriculum_enabled:
            print(f" curric  : [{self.current_vel_min:.2f}, {self.current_vel_max:.2f}] -> {self.target_vel_max:.2f} m/s (step={self.curriculum_cfg.vel_step} m/s)")
        print(f"{'='*60}\n")

        start_time = time.time()
        ep_rew_buf  = torch.zeros(self.env.num_envs, device=self.device)
        ep_len_buf  = torch.zeros(self.env.num_envs, device=self.device, dtype=torch.long)
        ep_rews_completed: list = []
        ep_lens_completed: list = []
        ep_outcomes_completed: list = []
        ep_waypoints_completed: list = []

        for iteration in range(self.current_iter, max_iterations):
            iter_start = time.time()

            # ── Collect rollout ──────────────────────────────────────
            self.actor_critic.eval()
            rollout_rew_sum = 0.0
            for step in range(self.cfg.ppo.num_steps_per_env):
                actions = self.ppo.act(obs, obs)          # teacher: obs == critic_obs
                actions_np = actions.cpu().numpy()

                obs_np, rew_np, done_np, infos = self.env.step(actions_np)

                obs_next = torch.tensor(obs_np, dtype=torch.float32, device=self.device)
                rew      = torch.tensor(rew_np, dtype=torch.float32, device=self.device)
                done     = torch.tensor(done_np, dtype=torch.bool,   device=self.device)
                timeout  = torch.tensor(
                    [info.get("timeout", False) for info in infos],
                    dtype=torch.bool, device=self.device,
                )

                terminal_values = None
                if timeout.any():
                    terminal_values = torch.zeros(self.env.num_envs, device=self.device)
                    timeout_indices = timeout.nonzero(as_tuple=False).flatten()
                    terminal_obs_list = []
                    for idx in timeout_indices:
                        t_obs = infos[idx.item()].get("terminal_observation", None)
                        if t_obs is None:
                            t_obs = obs_np[idx.item()]
                        terminal_obs_list.append(t_obs)
                    t_obs_tensor = torch.tensor(
                        np.stack(terminal_obs_list, axis=0),
                        dtype=torch.float32, device=self.device,
                    )
                    with torch.no_grad():
                        t_vals = self.actor_critic.evaluate(t_obs_tensor).squeeze(-1)
                    terminal_values[timeout_indices] = t_vals

                self.ppo.record_transition(obs, rew, done, timeout, terminal_values)

                ep_rew_buf += rew
                ep_len_buf += 1
                rollout_rew_sum += rew.sum().item()

                # Collect tracking metrics from infos for curriculum
                for info in infos:
                    if "tracking_error" in info:
                        self.tracking_errors_recent.append(info["tracking_error"])
                    if "tracking_rew" in info:
                        self.tracking_rews_recent.append(info["tracking_rew"])
                if len(self.tracking_rews_recent) > 1000:
                    self.tracking_rews_recent = self.tracking_rews_recent[-1000:]
                    self.tracking_errors_recent = self.tracking_errors_recent[-1000:]

                # Log completed episodes
                done_ids = done.nonzero(as_tuple=False).flatten()
                if len(done_ids) > 0:
                    ep_rews_completed.extend(ep_rew_buf[done_ids].cpu().tolist())
                    ep_lens_completed.extend(ep_len_buf[done_ids].cpu().tolist())
                    for idx in done_ids.cpu().tolist():
                        info = infos[idx]
                        outcome = ('fall' if info.get('fell', False) else
                                   'heading' if info.get('yaw_fail', False) else
                                   'success' if info.get('success', False) else 'timeout')
                        ep_outcomes_completed.append(outcome)
                        ep_waypoints_completed.append(info.get('waypoints_reached', 0))
                    ep_rew_buf[done_ids] = 0.0
                    ep_len_buf[done_ids] = 0

                obs = obs_next

            # ── Compute returns and update ───────────────────────────
            self.ppo.compute_returns(obs)
            self.actor_critic.train()
            loss_info = self.ppo.update()

            # ── Curriculum update (Path 1) ───────────────────────────
            mean_tracking_rew = (
                float(np.mean(self.tracking_rews_recent[-400:]))
                if self.tracking_rews_recent else 0.0
            )
            mean_tracking_err = (
                float(np.mean(self.tracking_errors_recent[-400:]))
                if self.tracking_errors_recent else 0.0
            )

            if (
                self.curriculum_enabled
                and iteration > 0
                and iteration % self.curriculum_cfg.update_interval_iters == 0
                and self.current_vel_max < self.target_vel_max
            ):
                ep_len_cur = float(np.mean(ep_lens_completed[-50:])) if ep_lens_completed else 0.0
                if (
                    mean_tracking_rew >= self.curriculum_cfg.success_threshold
                    or (mean_tracking_err > 0 and mean_tracking_err < 0.22)
                ) and (
                    ep_len_cur > 0.15 * self.env_cfg.max_episode_steps or len(ep_lens_completed) == 0
                ):
                    old_max = self.current_vel_max
                    self.current_vel_max = round(
                        min(self.target_vel_max, self.current_vel_max + self.curriculum_cfg.vel_step), 3
                    )
                    self.env.set_command_range(self.current_vel_min, self.current_vel_max)
                    print(
                        f"\n>>> [CURRICULUM ADVANCE @ iter {iteration}] "
                        f"Target velocity range expanded: [{self.current_vel_min:.2f}, {old_max:.2f}] -> [{self.current_vel_min:.2f}, {self.current_vel_max:.2f}] m/s "
                        f"(Score: {mean_tracking_rew:.2f}, Err: {mean_tracking_err:.2f} m/s)\n"
                    )

            # ── Logging ─────────────────────────────────────────────
            iter_time = time.time() - iter_start
            elapsed   = time.time() - start_time
            step_rew_mean = rollout_rew_sum / (self.cfg.ppo.num_steps_per_env * self.env.num_envs)

            log_row = {
                "iteration":         iteration,
                "elapsed_s":         round(elapsed, 1),
                "cmd_vel_min":       round(self.current_vel_min, 2),
                "cmd_vel_max":       round(self.current_vel_max, 2),
                "tracking_rew_mean": round(mean_tracking_rew, 4),
                "tracking_err_m_s":  round(mean_tracking_err, 4),
                "value_loss":        round(loss_info["value_loss"],     5),
                "surrogate_loss":    round(loss_info["surrogate_loss"], 5),
                "entropy":           round(loss_info["entropy"],        5),
                "learning_rate":     loss_info["learning_rate"],
                "step_rew_mean":     round(step_rew_mean, 5),
                "ep_rew_mean":       round(float(np.mean(ep_rews_completed[-100:])), 4)
                                     if ep_rews_completed else round(step_rew_mean * 100, 3),
                "ep_len_mean":       round(float(np.mean(ep_lens_completed[-100:])), 1)
                                     if ep_lens_completed else 0.0,
                "iter_time_s":       round(iter_time, 3),
            }
            if self.env_cfg.waypoint.enabled:
                recent = ep_outcomes_completed[-100:]
                log_row['nav_episodes_recent'] = len(recent)
                for outcome in ('success', 'fall', 'heading', 'timeout'):
                    log_row[f'nav_{outcome}_rate'] = (
                        round(recent.count(outcome) / len(recent), 4) if recent else None)
                log_row['nav_waypoints_mean'] = (
                    round(float(np.mean(ep_waypoints_completed[-100:])), 3) if recent else None)

            self._write_csv(log_row)

            if iteration % 10 == 0:
                print(
                    f"[{iteration:5d}/{max_iterations}] "
                    f"vel=[{self.current_vel_min:.1f},{self.current_vel_max:.1f}] "
                    f"rew={log_row['ep_rew_mean']:+7.3f} "
                    f"(step={step_rew_mean:+.3f})  "
                    f"trk_err={mean_tracking_err:.2f}m/s  "
                    f"len={log_row['ep_len_mean']:5.1f}  "
                    f"vl={log_row['value_loss']:.4f}  "
                    f"sl={log_row['surrogate_loss']:.4f}  "
                    f"[{iter_time:.2f}s]"
                )

            # ── Checkpoint ──────────────────────────────────────────
            if iteration % self.cfg.ppo.save_interval == 0 or iteration == max_iterations - 1:
                self.save_checkpoint(iteration)

        print(f"\nTraining complete. Logs: {self.log_dir}")

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def save_checkpoint(self, iteration: int):
        import dataclasses
        import hashlib
        from pathlib import Path
        sources = ('config.py', 'env.py', 'policy.py', 'ppo.py', 'storage.py', 'runner.py', 'vec_env.py')
        source_hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                         for name in sources}
        ckpt = {
            "environment_version": "applied_torque_cost_v2",
            "source_sha256": source_hashes,
            "env_config": dataclasses.asdict(self.env_cfg),
            "policy_config": dataclasses.asdict(self.cfg.policy),
            "iteration":       iteration,
            "actor_critic":    self.actor_critic.state_dict(),
            "optimizer":       self.ppo.optimizer.state_dict(),
            "learning_rate":   self.ppo.learning_rate,
            "current_vel_min": self.current_vel_min,
            "current_vel_max": self.current_vel_max,
        }
        path = os.path.join(self.log_dir, f"ckpt_{iteration:06d}.pt")
        torch.save(ckpt, path)
        # Also keep a "latest" symlink (or overwrite)
        latest = os.path.join(self.log_dir, "latest.pt")
        torch.save(ckpt, latest)
        print(f"  [OK] Checkpoint saved -> {path}")

    def load_checkpoint(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor_critic.load_state_dict(ckpt["actor_critic"])
        self.ppo.optimizer.load_state_dict(ckpt["optimizer"])
        self.ppo.learning_rate = ckpt.get("learning_rate", self.cfg.ppo.learning_rate)
        self.current_iter      = ckpt.get("iteration", 0) + 1
        if "current_vel_max" in ckpt and self.curriculum_enabled:
            self.current_vel_max = ckpt["current_vel_max"]
            self.current_vel_min = ckpt.get("current_vel_min", self.current_vel_min)
            self.env.set_command_range(self.current_vel_min, self.current_vel_max)
            print(f"  [OK] Restored curriculum velocity range: [{self.current_vel_min:.2f}, {self.current_vel_max:.2f}] m/s")
        print(f"  [OK] Resumed from {path} (iter {self.current_iter})")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _save_configs(self):
        """Save JSON representations of the configs for reproducibility."""
        import dataclasses
        def dc_to_dict(obj):
            if dataclasses.is_dataclass(obj):
                return {k: dc_to_dict(v) for k, v in dataclasses.asdict(obj).items()}
            return obj

        cfg_path = os.path.join(self.log_dir, "config.json")
        with open(cfg_path, "w") as f:
            json.dump(
                {
                    "env": dc_to_dict(self.env_cfg),
                    "train": dc_to_dict(self.cfg),
                },
                f, indent=2, default=str,
            )

    def _write_csv(self, row: dict):
        mode = "a"
        with open(self._csv_path, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not self._csv_headers_written:
                writer.writeheader()
                self._csv_headers_written = True
            writer.writerow(row)
