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
from .policy import ActorCritic, widen_input_state_dict
from .ppo import PPO
from .vec_env import VecA1FlatEnv



class AdaptiveLevels:
    """Segment G: per-type level windows that widen only while success holds.

    Simplified from DORAEMON (Tiboni et al., 2024): for each obstacle type the runner keeps a top
    level; environments draw levels from a window under it (terrain.sample_window_level). The top
    rises by one when the cross rate of recent episodes at the top level reaches `up`, drops by one
    below `down`, needs `min_n` episodes at that level for a decision, and changes at most once per
    `cooldown` updates (trust region). Episodes are counted from the last change on.
    """

    TYPES = ("hurdle", "step", "gap")

    def __init__(self, tcfg):
        start = int(tcfg.initial_level)
        self.top = {k: start for k in self.TYPES}
        self.max_level = int(tcfg.num_levels) - 1
        self.up, self.down = float(tcfg.adaptive_up), float(tcfg.adaptive_down)
        self.min_n, self.cooldown = int(tcfg.adaptive_min_n), int(tcfg.adaptive_cooldown)
        self.rows = {k: [] for k in self.TYPES}            # crossed flags at the top level
        self.last_change = {k: -10 ** 9 for k in self.TYPES}

    def runtime(self) -> dict:
        return {f"lvl_top_{k}": float(v) for k, v in self.top.items()}

    def add(self, kind: str, level: int, crossed: bool):
        if kind in self.top and level == self.top[kind]:
            self.rows[kind].append(bool(crossed))

    def update(self, iteration: int) -> list:
        """Apply the rule; returns [(type, old, new)] for the types that changed."""
        changes = []
        for k in self.TYPES:
            rows = self.rows[k]
            if len(rows) < self.min_n or iteration - self.last_change[k] < self.cooldown:
                continue
            rate = sum(rows) / len(rows)
            old = self.top[k]
            if rate >= self.up and old < self.max_level:
                self.top[k] = old + 1
            elif rate < self.down and old > 0:
                self.top[k] = old - 1
            else:
                if len(rows) > 4 * self.min_n:       # keep a sliding window
                    del rows[: len(rows) - 4 * self.min_n]
                continue
            self.rows[k] = []
            self.last_change[k] = iteration
            changes.append((k, old, self.top[k]))
        return changes

    def state(self) -> dict:
        return {"top": dict(self.top)}

    def load(self, state: dict):
        self.top.update({k: int(v) for k, v in state.get("top", {}).items()})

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

        # Build actor-critic. With the privileged critic the critic input is the actor observation
        # followed by env.critic_extra_dim training-only values (recorded in the policy config).
        self.priv_dim = int(getattr(env, "critic_extra_dim", 0) or 0)
        train_cfg.policy.critic_obs_dim = env.obs_dim + self.priv_dim if self.priv_dim else 0
        self.actor_critic = ActorCritic(
            obs_dim            = env.obs_dim,
            action_dim         = env.action_dim,
            actor_hidden_dims  = train_cfg.policy.actor_hidden_dims,
            critic_hidden_dims = train_cfg.policy.critic_hidden_dims,
            activation         = train_cfg.policy.activation,
            init_noise_std     = train_cfg.policy.init_noise_std,
            critic_obs_dim     = train_cfg.policy.critic_obs_dim,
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
        self.ppo.anchor_policy, self.ppo.anchor_coef = None, 0.0
        anchor_path = getattr(ppo_cfg, "anchor_checkpoint", "")
        if anchor_path and float(getattr(ppo_cfg, "anchor_coef", 0.0)) > 0.0:
            from .switch_policy import build_policy, JUMP_INDEX
            self.ppo.anchor_policy = build_policy(anchor_path, env.obs_dim, env.action_dim)
            self.ppo.anchor_coef = float(ppo_cfg.anchor_coef)
            self.ppo.anchor_mask = lambda o: o[:, JUMP_INDEX] > 0.5      # gap zones (skill jump flag)
            print(f"  [OK] Gap anchor: {anchor_path} (coef {self.ppo.anchor_coef})")
        self.ppo.init_storage(
            num_envs         = env.num_envs,
            num_steps_per_env= ppo_cfg.num_steps_per_env,
            obs_dim          = env.obs_dim,
            action_dim       = env.action_dim,
            critic_obs_dim   = train_cfg.policy.critic_obs_dim,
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

        # Phase 3 iteration 2: success-gated route curriculum.
        self.route_cfg = self.env_cfg.waypoint.route
        self.route_curriculum = bool(self.env_cfg.waypoint.enabled and self.route_cfg.enabled
                                     and self.route_cfg.curriculum)
        self.route_level = float(self.route_cfg.initial_level)
        self.route_updates = 0          # PPO updates of this run (linear route ramp, std cap); saved
        if self.env_cfg.waypoint.enabled and self.route_cfg.enabled:
            self.env.set_route_level(self.route_level)

        # Segment B: speed cap raised by a sprint tracking test.
        cc = self.env_cfg.command
        self.speed_gate_on = float(getattr(cc, "speed_gate_start", 0.0)) > 0.0
        self.speed_cap = float(cc.speed_gate_start) if self.speed_gate_on else 0.0
        self.speed_cap_max = max(float(getattr(cc, "level_top", 0.0)), float(getattr(cc, "sprint_top", 0.0)))
        self.sprint_ratios: list = []
        self.ref_ratios: list = []
        self.ref_baseline = None
        # Segment G: adaptive per-type level windows.
        self.adaptive = (AdaptiveLevels(self.env_cfg.terrain)
                         if getattr(self.env_cfg.terrain, "adaptive_levels", False) else None)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _critic_obs(self, obs: torch.Tensor) -> torch.Tensor:
        """Critic input for the current states: obs, plus the privileged values when enabled."""
        if not self.priv_dim:
            return obs
        extra = torch.tensor(self.env.last_critic_extra, dtype=torch.float32, device=self.device)
        return torch.cat([obs, extra], dim=1)

    def learn(self, max_iterations: Optional[int] = None):
        """Main training loop."""
        if max_iterations is None:
            max_iterations = self.cfg.ppo.max_iterations

        self._push_runtime()
        obs_np = self.env.reset()
        obs    = torch.tensor(obs_np, dtype=torch.float32, device=self.device)
        cobs   = self._critic_obs(obs)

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
        ep_terrain_completed: list = []      # (type, level, crossed) per finished obstacle episode
        ep_outcomes_since_route_change: list = []
        diag_keys = ("cross_track_error", "goal_heading_error", "torque_saturation", "reward_clipped")

        for iteration in range(self.current_iter, max_iterations):
            iter_start = time.time()

            # ── Collect rollout ──────────────────────────────────────
            if iteration > self.current_iter:
                self._push_runtime()
            self.actor_critic.eval()
            rollout_rew_sum = 0.0
            term_sums: dict = {}
            diag_sums = {k: 0.0 for k in diag_keys}
            failure_goals: list = []
            for step in range(self.cfg.ppo.num_steps_per_env):
                actions = self.ppo.act(obs, cobs)         # cobs is obs unless the critic is privileged
                actions_np = actions.cpu().numpy()

                obs_np, rew_np, done_np, infos = self.env.step(actions_np)

                obs_next = torch.tensor(obs_np, dtype=torch.float32, device=self.device)
                cobs_next = self._critic_obs(obs_next)
                rew      = torch.tensor(rew_np, dtype=torch.float32, device=self.device)
                done     = torch.tensor(done_np, dtype=torch.bool,   device=self.device)
                timeout  = torch.tensor(
                    self.bootstrap_mask(infos, bool(getattr(self.cfg.ppo, "success_bootstrap", False))),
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
                        if self.priv_dim:
                            t_obs = np.concatenate([t_obs, infos[idx.item()]["terminal_critic_extra"]])
                        terminal_obs_list.append(t_obs)
                    t_obs_tensor = torch.tensor(
                        np.stack(terminal_obs_list, axis=0),
                        dtype=torch.float32, device=self.device,
                    )
                    with torch.no_grad():
                        t_vals = self.actor_critic.evaluate(t_obs_tensor).squeeze(-1)
                    terminal_values[timeout_indices] = t_vals

                self.ppo.record_transition(obs, rew, done, timeout, terminal_values,
                                           critic_obs=cobs if self.priv_dim else None)

                ep_rew_buf += rew
                ep_len_buf += 1
                rollout_rew_sum += rew.sum().item()

                for info in infos:
                    for key, value in info.get("reward_breakdown", {}).items():
                        term_sums[key] = term_sums.get(key, 0.0) + float(value)
                    for key in diag_keys:
                        diag_sums[key] += float(info.get(key, 0.0))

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
                                   'stall' if info.get('stalled', False) else
                                   'success' if info.get('success', False) else 'timeout')
                        ep_outcomes_completed.append(outcome)
                        ep_outcomes_since_route_change.append(outcome)
                        ep_waypoints_completed.append(info.get('waypoints_reached', 0))
                        if 'sprint_track_ratio' in info:
                            self.sprint_ratios.append(float(info['sprint_track_ratio']))
                            self.sprint_ratios = self.sprint_ratios[-1000:]
                        if 'ref_track_ratio' in info:
                            self.ref_ratios.append(float(info['ref_track_ratio']))
                            self.ref_ratios = self.ref_ratios[-1000:]
                        if 'terrain_type' in info:
                            ep_terrain_completed.append((info['terrain_type'], int(info['terrain_level']),
                                                         bool(info['terrain_crossed'])))
                            if self.adaptive is not None:
                                self.adaptive.add(info['terrain_type'], int(info['terrain_level']),
                                                  bool(info['terrain_crossed']))
                        if outcome != 'success':
                            failure_goals.append(int(info.get('active_goal', 0)))
                    ep_rew_buf[done_ids] = 0.0
                    ep_len_buf[done_ids] = 0

                obs, cobs = obs_next, cobs_next

            # ── Compute returns and update ───────────────────────────
            self.ppo.compute_returns(cobs)
            self.actor_critic.train()
            loss_info = self.ppo.update()
            self._apply_std_cap(self.route_updates + 1)
            self._update_speed_gate(iteration)
            if self.adaptive is not None:
                for kind, old, new in self.adaptive.update(iteration):
                    print(f"\n>>> [LEVELS @ iter {iteration}] {kind} top level {old} -> {new}\n")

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

            # ── Route curriculum (Phase 3 iteration 2) ───────────────
            self.route_updates += 1
            if self.route_curriculum and getattr(self.route_cfg, "schedule", "success") == "linear":
                frac = min(1.0, self.route_updates / max(1, self.route_cfg.ramp_iters))
                level = round(self.route_cfg.initial_level + (1.0 - self.route_cfg.initial_level) * frac, 4)
                if level != self.route_level:
                    self.route_level = level
                    self.env.set_route_level(level)
            elif (self.route_curriculum and iteration > 0
                    and iteration % self.route_cfg.update_interval_iters == 0
                    and self.route_level < 1.0):
                recent = ep_outcomes_since_route_change[-100:]
                if len(recent) >= self.route_cfg.min_episodes:
                    rate = recent.count('success') / len(recent)
                    if rate >= self.route_cfg.success_threshold:
                        old_level = self.route_level
                        self.route_level = round(min(1.0, self.route_level + self.route_cfg.level_step), 4)
                        self.env.set_route_level(self.route_level)
                        ep_outcomes_since_route_change = []
                        print(f"\n>>> [ROUTE CURRICULUM @ iter {iteration}] level {old_level:.2f} -> "
                              f"{self.route_level:.2f} (recent success {rate:.2f})\n")

            # ── Logging ─────────────────────────────────────────────
            iter_time = time.time() - iter_start
            elapsed   = time.time() - start_time
            step_rew_mean = rollout_rew_sum / (self.cfg.ppo.num_steps_per_env * self.env.num_envs)

            log_row = {
                "iteration":         iteration,
                "action_std_mean":   round(float(self.actor_critic.log_std.exp().mean()), 4),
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
                for outcome in ('success', 'fall', 'heading', 'stall', 'timeout'):
                    log_row[f'nav_{outcome}_rate'] = (
                        round(recent.count(outcome) / len(recent), 4) if recent else None)
                log_row['nav_waypoints_mean'] = (
                    round(float(np.mean(ep_waypoints_completed[-100:])), 3) if recent else None)
                log_row['route_level'] = self.route_level if self.route_cfg.enabled else None
                n_goals = len(self.env_cfg.waypoint.points)
                for goal in range(n_goals):
                    log_row[f'fail_at_goal{goal}'] = failure_goals.count(goal)
                transitions = self.cfg.ppo.num_steps_per_env * self.env.num_envs
                for key in diag_keys:
                    log_row[f'mean_{key}'] = round(diag_sums[key] / transitions, 5)
                for key in self.env.reward_term_names():
                    log_row[f'rew_{key}'] = round(term_sums.get(key, 0.0) / transitions, 6)
            if getattr(getattr(self.env_cfg, "terrain", None), "enabled", False):
                # Last 100 finished episodes of each obstacle type: level at that episode and
                # the fraction that got past the landing point.
                ep_terrain_completed = ep_terrain_completed[-2000:]
                for kind in ("hurdle", "step", "gap"):
                    rows = [r for r in ep_terrain_completed if r[0] == kind][-100:]
                    log_row[f'terrain_{kind}_level'] = round(float(np.mean([r[1] for r in rows])), 2) if rows else None
                    log_row[f'terrain_{kind}_cross_rate'] = round(float(np.mean([r[2] for r in rows])), 3) if rows else None

            if getattr(self.env_cfg.terrain, "takeoff_prior", False):
                log_row['prior_weight'] = round(self.prior_weight(self.route_updates - 1,
                                                                  *self.env_cfg.terrain.prior_fade), 4)
            if float(getattr(self.env_cfg.terrain, "cpg_fade", 0.0)) > 0.0:
                log_row['cpg_fade_w'] = self.ramp_weight(self.route_updates - 1, *self.env_cfg.terrain.cpg_fade_sched)
            if self.adaptive is not None:
                for kind, top in self.adaptive.top.items():
                    log_row[f'terrain_{kind}_top'] = top
            if self.speed_gate_on or getattr(self.env_cfg.command, "sprint_frac", 0.0) > 0:
                log_row['speed_cap'] = self.speed_cap
                log_row['sprint_track_ratio'] = (round(float(np.mean(self.sprint_ratios[-100:])), 4)
                                                 if self.sprint_ratios else None)
                if getattr(self.env_cfg.command, "speed_gate_relative", False):
                    log_row['ref_track_ratio'] = (round(float(np.mean(self.ref_ratios[-100:])), 4)
                                                  if self.ref_ratios else None)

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
                if log_row.get('terrain_hurdle_level') is not None or log_row.get('terrain_gap_level') is not None:
                    print("        terrain level / cross rate: " + "  ".join(
                        f"{k} {log_row[f'terrain_{k}_level']}/{log_row[f'terrain_{k}_cross_rate']}"
                        for k in ("hurdle", "step", "gap")))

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
        sources = ('config.py', 'env.py', 'policy.py', 'ppo.py', 'storage.py', 'runner.py', 'vec_env.py',
                   'routes.py', 'height_scan.py', 'terrain.py')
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
            "route_level":     self.route_level,
            "route_updates":   self.route_updates,
            "speed_cap":       self.speed_cap,
            "ref_baseline":    getattr(self, "ref_baseline", None),
            # Prior weight in effect for this checkpoint's last update (evaluators replay it).
            "prior_weight":    (self.prior_weight(max(0, self.route_updates - 1), *self.env_cfg.terrain.prior_fade)
                                if getattr(self.env_cfg.terrain, "takeoff_prior", False) else None),
            # Segment E: fade weight in effect (evaluators replay it); segment G: level tops.
            "cpg_fade_w":      (self.ramp_weight(max(0, self.route_updates - 1), *self.env_cfg.terrain.cpg_fade_sched)
                                if float(getattr(self.env_cfg.terrain, "cpg_fade", 0.0)) > 0.0 else None),
            "adaptive_levels": self.adaptive.state() if self.adaptive is not None else None,
            "rng_state": {
                # Plain Python types so torch.load(weights_only=True) still works.
                "numpy": [v.tolist() if isinstance(v, np.ndarray) else v for v in np.random.get_state()],
                "torch": torch.get_rng_state(),
            },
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
        # Older checkpoints lack the counter; their runs started at iteration 0, so updates = iteration + 1.
        self.route_updates = int(ckpt.get("route_updates", ckpt.get("iteration", -1) + 1))
        if "route_level" in ckpt and self.env_cfg.waypoint.route.enabled:
            self.route_level = float(ckpt["route_level"])
            self.env.set_route_level(self.route_level)
            print(f"  [OK] Restored route-curriculum level {self.route_level:.2f}")
        if self.adaptive is not None and ckpt.get("adaptive_levels"):
            self.adaptive.load(ckpt["adaptive_levels"])
            print(f"  [OK] Restored adaptive level tops {self.adaptive.top}")
        if self.speed_gate_on and "speed_cap" in ckpt:
            self.speed_cap = float(ckpt["speed_cap"])
            if ckpt.get("ref_baseline") is not None:
                self.ref_baseline = float(ckpt["ref_baseline"])
            print(f"  [OK] Restored speed cap {self.speed_cap:.2f} m/s")
        if "rng_state" in ckpt:
            name, keys, pos, has_gauss, cached = ckpt["rng_state"]["numpy"]
            np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))
            torch.set_rng_state(ckpt["rng_state"]["torch"])
        print(f"  [OK] Resumed from {path} (iter {self.current_iter})")

    def init_weights_from(self, path: str):
        """Warm start: copy actor-critic weights only. Fresh optimizer, iteration 0, own seed/RNG.

        If this run has more observation inputs than the checkpoint (Phase 4 height scan appended
        last), the first actor/critic layers are widened with zero columns, so the initial policy
        and value function are exactly the checkpoint's.
        """
        ckpt = torch.load(path, map_location=self.device)
        state = ckpt["actor_critic"]
        old_in = state["actor.0.weight"].shape[1]
        old_cin = state["critic.0.weight"].shape[1]
        new_cin = self.actor_critic.critic[0].weight.shape[1]
        if old_in != self.env.obs_dim or old_cin != new_cin:
            state = widen_input_state_dict(state, self.actor_critic)
            print(f"  [OK] Widened input layers: actor {old_in} -> {self.env.obs_dim}, "
                  f"critic {old_cin} -> {new_cin} (new columns zero)")
        self.actor_critic.load_state_dict(state)
        self._apply_std_cap(0)
        print(f"  [OK] Initialised actor-critic weights from {path} (fresh optimizer, iter 0)")

    def runtime_values(self) -> dict:
        """Trainer-side values pushed to the environments before every rollout (segments B-D)."""
        values = {}
        if self.speed_gate_on:
            values["speed_cap"] = self.speed_cap
        if getattr(self.env_cfg.terrain, "takeoff_prior", False):
            values["prior_weight"] = self.prior_weight(self.route_updates, *self.env_cfg.terrain.prior_fade)
        tcfg = self.env_cfg.terrain
        if float(getattr(tcfg, "cpg_fade", 0.0)) > 0.0:
            values["cpg_fade_w"] = self.ramp_weight(self.route_updates, *tcfg.cpg_fade_sched)
        if getattr(self, "adaptive", None) is not None:
            values.update(self.adaptive.runtime())
        ramp_iters = int(getattr(self.env_cfg.terrain, "penalty_ramp_iters", 0))
        if ramp_iters > 0:
            values["penalty_ramp"] = self.penalty_ramp(self.route_updates, ramp_iters)
        return values

    @staticmethod
    def prior_weight(updates: int, start: int, end: int) -> float:
        """Take-off prior weight: 1 until `start` updates of this run, cosine fade to exactly 0 at `end`."""
        import math
        if updates <= start:
            return 1.0
        if updates >= end:
            return 0.0
        return 0.5 * (1.0 + math.cos(math.pi * (updates - start) / (end - start)))

    @staticmethod
    def bootstrap_mask(infos, success_bootstrap: bool = False) -> list:
        """Environments whose value is bootstrapped at the end of this step: timeouts, plus
        successful course ends when success_bootstrap is on (B5). Falls stay terminal."""
        return [bool(info.get("timeout", False))
                or (success_bootstrap and bool(info.get("success", False)) and not info.get("fell", False))
                for info in infos]

    @staticmethod
    def ramp_weight(updates: int, start: int, end: int) -> float:
        """Segment E schedule: 0 until `start` updates, linear to 1 at `end` (1 if end <= start)."""
        if end <= start:
            return 1.0
        return round(min(1.0, max(0.0, (updates - start) / (end - start))), 4)

    @staticmethod
    def penalty_ramp(updates: int, ramp_iters: int) -> float:
        """Weight factor of new penalties: 0.2 at the first update of the run, 1.0 after ramp_iters."""
        return round(min(1.0, 0.2 + 0.8 * updates / max(1, ramp_iters)), 4)

    def _update_speed_gate(self, iteration: int):
        """Raise the speed cap once the last N sprint episodes tracked their command well enough."""
        cc = self.env_cfg.command
        n = int(cc.speed_gate_episodes)
        if not self.speed_gate_on or len(self.sprint_ratios) < n or self.speed_cap >= self.speed_cap_max:
            return
        ratio = float(np.mean(self.sprint_ratios[-n:]))
        if getattr(cc, "speed_gate_relative", False):
            # The reference is frozen at the mean of the run's first N ordinary flat episodes: a
            # moving reference let a decline in ordinary tracking open the gate (B3, 22 Nov).
            if getattr(self, "ref_baseline", None) is None:
                refs = getattr(self, "ref_ratios", [])
                if len(refs) < n:
                    return
                self.ref_baseline = float(np.mean(refs[:n]))
                print(f"\n>>> [SPEED GATE] reference tracking frozen at {self.ref_baseline:.3f}\n")
            ratio = ratio / max(1e-6, self.ref_baseline)
        if ratio >= float(cc.speed_gate_ratio):
            old = self.speed_cap
            self.speed_cap = round(min(self.speed_cap_max, self.speed_cap + float(cc.speed_gate_step)), 3)
            self.sprint_ratios = []
            print(f"\n>>> [SPEED GATE @ iter {iteration}] sprint tracking {ratio:.2f} -> "
                  f"speed cap {old:.2f} -> {self.speed_cap:.2f} m/s\n")

    def _push_runtime(self):
        values = self.runtime_values()
        if values and hasattr(self.env, "set_runtime"):
            self.env.set_runtime(**values)

    def std_cap(self, updates: int) -> float:
        """Current action-std cap (0.0 = disabled)."""
        pc = self.cfg.policy
        start, end = float(getattr(pc, "std_cap_start", 0.0)), float(getattr(pc, "std_cap_end", 0.0))
        if start <= 0.0 and end <= 0.0:
            return 0.0
        frac = min(1.0, updates / max(1, int(getattr(pc, "std_cap_iters", 1000))))
        return start + (end - start) * frac

    def _apply_std_cap(self, updates: int):
        cap = self.std_cap(updates)
        if cap > 0.0:
            with torch.no_grad():
                self.actor_critic.log_std.clamp_(max=float(np.log(cap)))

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
