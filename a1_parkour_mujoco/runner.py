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
        print(f"{'='*60}\n")

        start_time = time.time()
        ep_rew_buf  = torch.zeros(self.env.num_envs, device=self.device)
        ep_len_buf  = torch.zeros(self.env.num_envs, device=self.device, dtype=torch.long)
        ep_rews_completed: list = []
        ep_lens_completed: list = []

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

                self.ppo.record_transition(obs_next, rew, done, timeout)

                ep_rew_buf += rew
                ep_len_buf += 1
                rollout_rew_sum += rew.sum().item()

                # Log completed episodes
                done_ids = done.nonzero(as_tuple=False).flatten()
                if len(done_ids) > 0:
                    ep_rews_completed.extend(ep_rew_buf[done_ids].cpu().tolist())
                    ep_lens_completed.extend(ep_len_buf[done_ids].cpu().tolist())
                    ep_rew_buf[done_ids] = 0.0
                    ep_len_buf[done_ids] = 0

                obs = obs_next

            # ── Compute returns and update ───────────────────────────
            self.ppo.compute_returns(obs)
            self.actor_critic.train()
            loss_info = self.ppo.update()

            # ── Logging ─────────────────────────────────────────────
            iter_time = time.time() - iter_start
            elapsed   = time.time() - start_time
            step_rew_mean = rollout_rew_sum / (self.cfg.ppo.num_steps_per_env * self.env.num_envs)

            log_row = {
                "iteration":     iteration,
                "elapsed_s":     round(elapsed, 1),
                "value_loss":    round(loss_info["value_loss"],     5),
                "surrogate_loss":round(loss_info["surrogate_loss"], 5),
                "entropy":       round(loss_info["entropy"],        5),
                "learning_rate": loss_info["learning_rate"],
                "step_rew_mean": round(step_rew_mean, 5),
                "ep_rew_mean":   round(float(np.mean(ep_rews_completed[-100:])), 4)
                                 if ep_rews_completed else round(step_rew_mean * 100, 3),
                "ep_len_mean":   round(float(np.mean(ep_lens_completed[-100:])), 1)
                                 if ep_lens_completed else 0.0,
                "iter_time_s":   round(iter_time, 3),
            }

            self._write_csv(log_row)

            if iteration % 10 == 0:
                print(
                    f"[{iteration:5d}/{max_iterations}] "
                    f"rew={log_row['ep_rew_mean']:+7.3f} "
                    f"(step={step_rew_mean:+.3f})  "
                    f"len={log_row['ep_len_mean']:6.1f}  "
                    f"vl={log_row['value_loss']:.4f}  "
                    f"sl={log_row['surrogate_loss']:.4f}  "
                    f"lr={log_row['learning_rate']:.2e}  "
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
        ckpt = {
            "iteration":    iteration,
            "actor_critic": self.actor_critic.state_dict(),
            "optimizer":    self.ppo.optimizer.state_dict(),
            "learning_rate":self.ppo.learning_rate,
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
