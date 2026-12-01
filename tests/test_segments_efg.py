"""Segments E-G: gait-generator fade, gap rewards, adaptive level windows."""
import glob
import os
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.runner import AdaptiveLevels, OnPolicyRunner
from a1_parkour_mujoco.terrain import sample_window_level

BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"


def make_env(kind="hurdle", level=6, fixed=True, **terrain):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.terrain.shaping = True
    if fixed:
        cfg.terrain.fixed_type, cfg.terrain.fixed_level = kind, level
    cfg.waypoint.points = cfg.terrain.goals
    cfg.command.lin_vel_x_range = (0.8, 0.8)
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


class TestCpgFade(unittest.TestCase):
    def test_off_and_weight_zero_replay_unchanged(self):
        off = rollout(make_env())
        env = make_env(cpg_fade=1.0)
        env.set_runtime(cpg_fade_w=0.0)
        np.testing.assert_array_equal(off, rollout(env))

    def test_scale_profile(self):
        env = make_env(cpg_fade=0.8, cpg_fade_before=0.4, cpg_fade_after=0.4, cpg_fade_ramp=0.2)
        np.random.seed(0)
        env.reset()
        first, last = env._terrain.edges()[0], env._terrain.edges()[-1]
        def scale_at(x):
            env.data.qpos[0] = x
            return env._cpg_fade_scale()
        self.assertEqual(scale_at(0.0), 1.0)                      # far before
        self.assertAlmostEqual(scale_at(first - 0.5), 0.6, 6)      # half way up the ramp: 1 - 0.8 * 0.5
        self.assertAlmostEqual(scale_at(first), 0.2, 6)            # full fade
        self.assertAlmostEqual(scale_at(last + 0.4), 0.2, 6)
        self.assertEqual(scale_at(last + 0.7), 1.0)                # past the ramp
        env.set_runtime(cpg_fade_w=0.5)
        self.assertAlmostEqual(scale_at(first), 0.6, 6)

    def test_flat_and_types(self):
        env = make_env(kind="flat", level=0, cpg_fade=1.0)
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.5
        self.assertEqual(env._cpg_fade_scale(), 1.0)
        env = make_env(kind="step", cpg_fade=1.0, cpg_fade_types=("hurdle",))
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.5
        self.assertEqual(env._cpg_fade_scale(), 1.0)

    def test_fade_changes_targets(self):
        env = make_env(cpg_fade=1.0)
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.4
        env._cpg_scale = env._cpg_fade_scale()
        self.assertEqual(env._cpg_scale, 0.0)
        q = env._get_dof_pos()
        tau = env._compute_torques(np.zeros(12))
        # Zero residual, full fade: target is the default pose.
        expect = env._motor_kp * (env._default_dof_pos - q) - env._motor_kd * env._get_dof_vel()
        np.testing.assert_allclose(tau, expect, atol=1e-9)

    def test_ramp_weight(self):
        self.assertEqual(OnPolicyRunner.ramp_weight(5, 0, 0), 1.0)
        self.assertEqual(OnPolicyRunner.ramp_weight(0, 10, 20), 0.0)
        self.assertEqual(OnPolicyRunner.ramp_weight(15, 10, 20), 0.5)
        self.assertEqual(OnPolicyRunner.ramp_weight(30, 10, 20), 1.0)


class TestGapRewards(unittest.TestCase):
    def test_off_replays_unchanged(self):
        a = rollout(make_env(kind="gap", level=3))
        b = rollout(make_env(kind="gap", level=3, gap_land_bonus=0.0, gap_height=0.0))
        np.testing.assert_array_equal(a, b)

    def test_land_bonus_once(self):
        env = make_env(kind="gap", level=3, gap_land_bonus=2.0)
        np.random.seed(0)
        env.reset()
        far = env._terrain.edges()[-1]
        env.data.qpos[0] = far + 0.35          # stand past the far lip
        paid = []
        for _ in range(40):
            _, _, done, info = env.step(np.zeros(12))
            paid.append(info["reward_breakdown"].get("gap_land_bonus", 0.0))
            if done:
                break
        self.assertEqual(sum(1 for p in paid if p), 1)
        self.assertEqual(max(paid), 2.0)

    def test_height_reward(self):
        env = make_env(kind="gap", level=3, gap_height=1.0, gap_height_ref=0.2)
        np.random.seed(0)
        env.reset()
        near = env._terrain.edges()[0]
        env.data.qpos[0] = near - 0.1
        env.data.qpos[2] = 0.35
        out = env._gap_rewards()
        self.assertAlmostEqual(out["gap_height"], env.policy_dt, 6)        # clipped at 1
        env.data.qpos[0] = 0.5                                             # outside the window
        self.assertNotIn("gap_height", env._gap_rewards())

    def test_foot_penalty(self):
        env = make_env(kind="gap", level=9, gap_foot=-2.0)
        np.random.seed(0)
        env.reset()
        near, far = env._terrain.edges()
        self.assertNotIn("gap_foot", env._gap_rewards())
        env.data.qpos[0] = (near + far) / 2 + 0.1       # base over the trench: the feet drop in
        hits = 0
        for _ in range(25):
            env.step(np.zeros(12))
            hits += "gap_foot" in env._gap_rewards()
        self.assertGreater(hits, 0)

    def test_hurdle_gets_none(self):
        env = make_env(kind="hurdle", gap_land_bonus=2.0, gap_height=1.0, gap_foot=-2.0)
        np.random.seed(0)
        env.reset()
        for _ in range(30):
            _, _, _, info = env.step(np.zeros(12))
            self.assertNotIn("gap_land_bonus", info["reward_breakdown"])
            self.assertNotIn("gap_height", info["reward_breakdown"])


class TestAdaptiveLevels(unittest.TestCase):
    def test_window_distribution(self):
        rng = np.random.default_rng(0)
        c = Counter(sample_window_level(5, rng.random(), rng.random()) for _ in range(20000))
        self.assertEqual(set(c), set(range(6)))
        self.assertAlmostEqual(c[5] / 20000, 0.4 + 0.25 / 6, delta=0.02)
        self.assertAlmostEqual(c[4] / 20000, 0.175 + 0.25 / 6, delta=0.02)
        self.assertAlmostEqual(c[0] / 20000, 0.25 / 6, delta=0.01)
        self.assertEqual({sample_window_level(0, rng.random(), rng.random()) for _ in range(100)}, {0})
        self.assertEqual({sample_window_level(1, rng.random(), rng.random()) for _ in range(500)}, {0, 1})

    def tcfg(self, **kw):
        base = dict(initial_level=4, num_levels=10, adaptive_up=0.6, adaptive_down=0.3,
                    adaptive_min_n=10, adaptive_cooldown=5)
        base.update(kw)
        return SimpleNamespace(**base)

    def test_rule(self):
        a = AdaptiveLevels(self.tcfg())
        for _ in range(9):
            a.add("hurdle", 4, True)
        a.add("hurdle", 3, True)                     # other levels are not counted
        self.assertEqual(a.update(0), [])            # 9 < min_n
        a.add("hurdle", 4, True)
        self.assertEqual(a.update(1), [("hurdle", 4, 5)])
        for _ in range(10):
            a.add("hurdle", 5, False)
        self.assertEqual(a.update(3), [])            # cooldown
        self.assertEqual(a.update(6), [("hurdle", 5, 4)])
        for _ in range(10):
            a.add("step", 4, True)
            a.add("step", 4, False)                  # 0.5: hold
        self.assertEqual(a.update(20), [])
        self.assertEqual(a.runtime()["lvl_top_hurdle"], 4.0)
        b = AdaptiveLevels(self.tcfg())
        b.load(a.state())
        self.assertEqual(b.top, a.top)

    def test_env_uses_tops(self):
        env = make_env(fixed=False, adaptive_levels=True, weights=(0.0, 1.0, 0.0, 0.0))
        env.set_runtime(lvl_top_hurdle=7, lvl_top_step=1, lvl_top_gap=0)
        np.random.seed(0)
        levels = Counter()
        for _ in range(200):
            env.reset()
            self.assertEqual(env._terrain.kind, "hurdle")
            levels[env._terrain.level] += 1
        self.assertEqual(max(levels), 7)
        self.assertGreater(levels[7], 60)

    def test_without_runtime_old_rule(self):
        a = make_env(fixed=False, adaptive_levels=True)
        b = make_env(fixed=False)
        np.random.seed(3)
        la = [(a.reset(), a._terrain.kind, a._terrain.level)[1:] for _ in range(20)]
        np.random.seed(3)
        lb = [(b.reset(), b._terrain.kind, b._terrain.level)[1:] for _ in range(20)]
        self.assertEqual(la, lb)


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestTraining(unittest.TestCase):
    BASE = ["--waypoints", "--random_routes", "--no_route_curriculum", "--route_level", "1.0", "--height_scan",
            "--terrain", "--terrain_reward", "--no_stall_terminate", "--swing_per_leg", "--stumble_calf",
            "--posture_reward", "--posture_v2", "--front_brace", "0.2", "--skill_obs", "--rear_lift_scale", "1.4",
            "--privileged_critic", "--init_from", BEST, "--num_envs", "4", "--num_workers", "2",
            "--cmd_range", "0.5", "0.8", "--seed", "1", "--experiment", "smoke"]

    def test_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "scripts/train.py", *self.BASE, "--log_dir", tmp,
                                  "--cpg_fade", "0.8", "--cpg_fade_sched", "0", "2",
                                  "--gap_land_bonus", "2", "--gap_height", "1", "0.3", "--gap_foot", "-2",
                                  "--adaptive_levels", "0.65", "0.3", "1", "0", "--max_iter", "3"],
                                 capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            run = sorted(glob.glob(os.path.join(tmp, "smoke", "*")))[0]
            ck0 = torch.load(os.path.join(run, "ckpt_000000.pt"), map_location="cpu", weights_only=False)
            ck2 = torch.load(os.path.join(run, "ckpt_000002.pt"), map_location="cpu", weights_only=False)
            self.assertEqual(ck0["cpg_fade_w"], 0.0)
            self.assertEqual(ck2["cpg_fade_w"], 1.0)
            self.assertIn("hurdle", ck2["adaptive_levels"]["top"])
            t = ck2["env_config"]["terrain"]
            self.assertEqual(t["cpg_fade"], 0.8)
            self.assertTrue(t["adaptive_levels"])
            with open(os.path.join(run, "training_log.csv")) as f:
                head = f.readline()
            for col in ("cpg_fade_w", "terrain_hurdle_top", "rew_gap_land_bonus", "rew_gap_height"):
                self.assertIn(col, head)

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "scripts/train.py", *self.BASE, "--log_dir", tmp,
                                  "--cpg_fade_sched", "0", "2", "--max_iter", "1"],
                                 capture_output=True, text=True, timeout=600)
            self.assertNotEqual(out.returncode, 0)
            self.assertIn("need --cpg_fade", out.stdout + out.stderr)


if __name__ == "__main__":
    unittest.main()
