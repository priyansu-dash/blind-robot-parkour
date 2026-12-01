"""Segment D: take-off prior (trigger, motion, weight, fade schedule, critic slots, training)."""
import glob
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.runner import OnPolicyRunner

BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"


def make_env(kind="hurdle", level=6, prior=True, **terrain):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.terrain.fixed_type, cfg.terrain.fixed_level = kind, level
    cfg.waypoint.points = cfg.terrain.goals
    cfg.terrain.takeoff_prior = prior
    cfg.obs.privileged_critic = True
    cfg.command.lin_vel_x_range = (1.0, 1.0)
    for k, v in terrain.items():
        setattr(cfg.terrain, k, v)
    return A1FlatEnv(cfg)


def rollout(env, steps=150, seed=0):
    np.random.seed(seed)
    obs = [env.reset()]
    for _ in range(steps):
        o, _, done, _ = env.step(np.zeros(12))
        obs.append(o)
        if done:
            break
    return np.array(obs)


class TestPriorMotion(unittest.TestCase):
    def test_weight_zero_equals_no_prior(self):
        off = rollout(make_env(prior=False))
        env = make_env(prior=True)
        env.set_runtime(prior_weight=0.0)
        on0 = rollout(env)
        np.testing.assert_array_equal(off, on0)

    def test_triggers_and_changes_motion(self):
        env = make_env(prior=True)
        env.set_runtime(prior_weight=1.0)
        np.random.seed(0)
        env.reset()
        triggered_at, offsets = None, []
        for k in range(300):
            env.step(np.zeros(12))
            if env._prior_t0 is not None and triggered_at is None:
                triggered_at = k
                front_x = np.mean([env.data.geom_xpos[g][0] for g in env._ordered_foot_geom_ids[:2]])
                self.assertGreaterEqual(front_x, 2.4 - env.cfg.terrain.prior_lead - 0.05)
            if env._prior_offset is not None:
                offsets.append(env._prior_offset.copy())
        self.assertIsNotNone(triggered_at, "the zero-action gait should reach the hurdle")
        offsets = np.array(offsets)
        self.assertTrue(np.any(offsets[:, 8:] < 0), "crouch flexes the calves")
        self.assertTrue(np.any(offsets[:, 8:] > 0), "push extends the calves")
        self.assertTrue(np.all(offsets[:, :4] == 0), "hip abduction is untouched")
        # one-shot: the motion is over after duration + hind delay
        tc = env.cfg.terrain
        n_active = int(np.sum(np.any(offsets != 0, axis=1)))
        self.assertLessEqual(n_active, int(round((tc.prior_duration + tc.prior_hind_delay) / env.policy_dt)) + 1)

    def test_hind_legs_follow_front(self):
        env = make_env(prior=True, prior_hind_delay=0.1)
        env.set_runtime(prior_weight=1.0)
        np.random.seed(0)
        env.reset()
        first = {}
        for k in range(300):
            env.step(np.zeros(12))
            off = env._prior_offset
            if off is not None:
                for leg in range(4):
                    if off[8 + leg] != 0 and leg not in first:
                        first[leg] = k
        self.assertEqual(first[0], first[1])
        self.assertGreater(first[2], first[0])

    def test_flat_never_triggers(self):
        env = make_env("flat", 0, prior=True)
        env.set_runtime(prior_weight=1.0)
        rollout(env, 200)
        self.assertIsNone(env._prior_t0)

    def test_prior_types(self):
        env = make_env("step", 6, prior=True, prior_types=("hurdle", "gap"))
        env.set_runtime(prior_weight=1.0)
        np.random.seed(0)
        env.reset()
        for _ in range(300):
            env.step(np.zeros(12))
            self.assertFalse(np.any(env._prior_offset))

    def test_critic_slots(self):
        env = make_env(prior=True)
        env.set_runtime(prior_weight=0.7)
        np.random.seed(0)
        env.reset()
        self.assertAlmostEqual(float(env.critic_extra()[23]), 0.7, places=6)
        phases = []
        for _ in range(300):
            env.step(np.zeros(12))
            phases.append(float(env.critic_extra()[24]))
        self.assertGreater(max(phases), 0.5)
        self.assertEqual(phases[-1], 0.0)


class TestSchedule(unittest.TestCase):
    def test_fade(self):
        w = OnPolicyRunner.prior_weight
        self.assertEqual(w(0, 100, 300), 1.0)
        self.assertEqual(w(100, 100, 300), 1.0)
        self.assertAlmostEqual(w(200, 100, 300), 0.5)
        self.assertEqual(w(300, 100, 300), 0.0)
        self.assertEqual(w(900, 100, 300), 0.0)


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestTraining(unittest.TestCase):
    BASE = ["--waypoints", "--random_routes", "--no_route_curriculum", "--route_level", "1.0", "--height_scan",
            "--terrain", "--terrain_reward", "--no_stall_terminate", "--swing_per_leg", "--stumble_calf",
            "--posture_reward", "--posture_v2", "--front_brace", "0.2", "--skill_obs", "--rear_lift_scale", "1.4",
            "--privileged_critic", "--init_from", BEST, "--num_envs", "4", "--num_workers", "2",
            "--cmd_range", "0.5", "0.8", "--seed", "1", "--experiment", "smoke"]

    def run_train(self, extra, tmp):
        return subprocess.run([sys.executable, "scripts/train.py", *self.BASE, "--log_dir", tmp, *extra],
                              capture_output=True, text=True, timeout=600)

    def test_refuses_fade_past_run_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_train(["--takeoff_prior", "0.25", "0.3", "0.15", "0.3", "0.6", "0.6", "0.2",
                                  "--prior_fade", "1", "5", "--max_iter", "3"], tmp)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("must be below --max_iter", out.stdout + out.stderr)

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.run_train(["--takeoff_prior", "0.25", "0.3", "0.15", "0.3", "0.6", "0.6", "0.2",
                                  "--prior_fade", "1", "2", "--max_iter", "3"], tmp)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            run = sorted(glob.glob(os.path.join(tmp, "smoke", "*")))[0]
            ck0 = torch.load(os.path.join(run, "ckpt_000000.pt"), map_location="cpu", weights_only=False)
            ck2 = torch.load(os.path.join(run, "ckpt_000002.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(ck0["prior_weight"], 1.0)
            self.assertEqual(ck2["prior_weight"], 0.0)
            self.assertTrue(ck2["env_config"]["terrain"]["takeoff_prior"])
            with open(os.path.join(run, "training_log.csv")) as f:
                self.assertIn("prior_weight", f.readline())


if __name__ == "__main__":
    unittest.main()
