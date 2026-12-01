"""Segment B: level-tied commands, sprint episodes, speed gate, posture residual scope."""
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


def make_env(kind="flat", level=0, **command):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.terrain.fixed_type, cfg.terrain.fixed_level = kind, level
    cfg.command.lin_vel_x_range = (0.5, 0.8)
    for k, v in command.items():
        setattr(cfg.command, k, v)
    return A1FlatEnv(cfg)


class TestCommandRanges(unittest.TestCase):
    def test_off_draws_nothing_extra(self):
        env = make_env("hurdle", 9)
        np.random.seed(0)
        before = np.random.get_state()[2]
        env._set_episode_command_range()
        self.assertEqual(np.random.get_state()[2], before)
        self.assertIsNone(env._ep_cmd_range)
        for _ in range(20):
            env.reset()
            self.assertTrue(0.5 <= env._cmd_vel_x <= 0.8)

    def test_level_tied(self):
        env = make_env("hurdle", 9, level_top=1.5)
        env.reset()
        self.assertEqual(env._ep_cmd_range, (0.85, 1.5))
        env = make_env("hurdle", 0, level_top=1.5)
        env.reset()
        self.assertEqual(env._ep_cmd_range, (0.5, 0.8))
        env = make_env("flat", 0, level_top=1.5)          # flat episodes keep the base range
        env.reset()
        self.assertEqual(env._ep_cmd_range, (0.5, 0.8))
        for _ in range(30):                                # mid-episode resampling keeps the range
            env = make_env("step", 9, level_top=1.5)
            env.reset()
            env._resample_command()
            self.assertTrue(0.85 <= env._cmd_vel_x <= 1.5)

    def test_sprint_and_ratio(self):
        env = make_env("flat", 0, sprint_frac=1.0, sprint_top=1.5)
        np.random.seed(1)
        env.reset()
        self.assertTrue(env._ep_sprint)
        self.assertEqual(env._ep_cmd_range, (0.8, 1.5))
        info, done = {}, False
        for _ in range(env.max_steps):
            _, _, done, info = env.step(np.zeros(12))
            if done:
                break
        self.assertIn("sprint_track_ratio", info)
        self.assertTrue(0.0 <= info["sprint_track_ratio"] <= 1.0)
        env = make_env("hurdle", 3, sprint_frac=1.0, sprint_top=1.5)   # obstacle episodes never sprint
        env.reset()
        self.assertFalse(env._ep_sprint)

    def test_speed_cap(self):
        env = make_env("hurdle", 9, level_top=1.5)
        env.set_runtime(speed_cap=1.0)
        env.reset()
        self.assertEqual(env._ep_cmd_range, (0.85, 1.0))
        env.set_runtime(speed_cap=0.6)            # never below the base maximum
        env.reset()
        self.assertEqual(env._ep_cmd_range[1], 0.8)


class TestPostureScope(unittest.TestCase):
    def residual_terms(self, kind, scope):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.terrain.enabled = True
        cfg.terrain.fixed_type, cfg.terrain.fixed_level = kind, 0
        cfg.terrain.posture_reward = True
        cfg.terrain.posture_residual_scope = scope
        env = A1FlatEnv(cfg)
        np.random.seed(0)
        env.reset()
        _, _, _, info = env.step(np.full(12, 0.5))
        return "posture_residual" in info["reward_breakdown"]

    def test_scope(self):
        self.assertTrue(self.residual_terms("flat", "all"))
        self.assertFalse(self.residual_terms("flat", "obstacle"))
        self.assertTrue(self.residual_terms("hurdle", "obstacle"))   # base at x=0, outside the zone


class TestSpeedGate(unittest.TestCase):
    def runner(self):
        r = OnPolicyRunner.__new__(OnPolicyRunner)
        r.env_cfg = A1EnvConfig()
        c = r.env_cfg.command
        c.speed_gate_start, c.speed_gate_step, c.speed_gate_ratio, c.speed_gate_episodes = 1.0, 0.1, 0.85, 10
        r.speed_gate_on, r.speed_cap, r.speed_cap_max, r.sprint_ratios = True, 1.0, 1.5, []
        return r

    def test_raise_only_after_enough_good_episodes(self):
        r = self.runner()
        r.sprint_ratios = [0.9] * 9
        r._update_speed_gate(0)
        self.assertEqual(r.speed_cap, 1.0)
        r.sprint_ratios.append(0.9)
        r._update_speed_gate(1)
        self.assertEqual(r.speed_cap, 1.1)
        self.assertEqual(r.sprint_ratios, [])
        r.sprint_ratios = [0.7] * 10
        r._update_speed_gate(2)
        self.assertEqual(r.speed_cap, 1.1)
        self.assertEqual(r.runtime_values(), {"speed_cap": 1.1})

    def test_capped_at_top(self):
        r = self.runner()
        r.speed_cap = 1.45
        r.sprint_ratios = [1.0] * 10
        r._update_speed_gate(0)
        self.assertEqual(r.speed_cap, 1.5)


class TestAliveScale(unittest.TestCase):
    def test_scale(self):
        env = make_env()
        self.assertEqual(env._alive_scale(0.5), 1.0)              # off by default
        env.cfg.reward.alive_cmd_ref = 0.8
        self.assertAlmostEqual(env._alive_scale(0.4), 0.5)
        self.assertAlmostEqual(env._alive_scale(0.8), 1.0)
        self.assertAlmostEqual(env._alive_scale(1.5), 1.0)

    def test_reward_term(self):
        out = []
        for ref in (0.0, 1.0):
            env = make_env(lin_vel_x_range=(0.5, 0.5))
            env.cfg.reward.alive_cmd_ref = ref
            np.random.seed(0)
            env.reset()
            _, _, _, info = env.step(np.zeros(12))
            out.append(info["reward_breakdown"]["alive"])
        self.assertAlmostEqual(out[1], 0.5 * out[0], 6)


class TestSuccessBootstrap(unittest.TestCase):
    def test_mask(self):
        infos = [{"timeout": True}, {"success": True}, {"fell": True}, {}, {"success": True, "fell": True}]
        self.assertEqual(OnPolicyRunner.bootstrap_mask(infos), [True, False, False, False, False])
        self.assertEqual(OnPolicyRunner.bootstrap_mask(infos, True), [True, True, False, False, False])

    @unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
    def test_flag_reaches_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = subprocess.run([sys.executable, "scripts/train.py", "--waypoints", "--random_routes", "--no_route_curriculum",
                                  "--route_level", "1.0", "--height_scan", "--terrain", "--terrain_reward",
                                  "--skill_obs", "--swing_per_leg", "--init_from", BEST, "--num_envs", "4",
                                  "--num_workers", "2", "--max_iter", "2", "--success_bootstrap",
                                  "--experiment", "smoke", "--log_dir", tmp],
                                 capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            run = sorted(glob.glob(os.path.join(tmp, "smoke", "*")))[0]
            ck = torch.load(os.path.join(run, "ckpt_000001.pt"), map_location="cpu", weights_only=False)
            self.assertIn("success_bootstrap", open(os.path.join(run, "config.json")).read())
            self.assertIn('"success_bootstrap": true', open(os.path.join(run, "config.json")).read())


class TestWidenedLevelCommands(unittest.TestCase):
    def test_lower_end_kept(self):
        for widen, lo_expected in ((False, 0.5 + 0.5 * (1.5 - 0.8)), (True, 0.5)):
            env = make_env("hurdle", 9, level_top=1.5, level_cmd_widen=widen)
            np.random.seed(0)
            env.reset()
            lo, hi = env._ep_cmd_range
            self.assertAlmostEqual(lo, lo_expected, 6)
            self.assertAlmostEqual(hi, 1.5, 6)


class TestRelativeGate(unittest.TestCase):
    def runner(self):
        r = OnPolicyRunner.__new__(OnPolicyRunner)
        r.env_cfg = A1EnvConfig()
        c = r.env_cfg.command
        c.speed_gate_start, c.speed_gate_step, c.speed_gate_ratio, c.speed_gate_episodes = 1.0, 0.1, 0.9, 10
        c.speed_gate_relative = True
        r.speed_gate_on, r.speed_cap, r.speed_cap_max = True, 1.0, 2.0
        r.sprint_ratios, r.ref_ratios, r.ref_baseline = [], [], None
        return r

    def test_relative_to_reference(self):
        r = self.runner()
        r.sprint_ratios = [0.6] * 10
        r._update_speed_gate(0)
        self.assertEqual(r.speed_cap, 1.0)              # no reference episodes yet
        r.ref_ratios = [0.7] * 10
        r._update_speed_gate(1)                         # 0.6 / 0.7 = 0.857 < 0.9
        self.assertEqual(r.speed_cap, 1.0)
        r.sprint_ratios = [0.65] * 10                   # 0.929 >= 0.9
        r._update_speed_gate(2)
        self.assertEqual(r.speed_cap, 1.1)
        self.assertEqual(r.sprint_ratios, [])
        self.assertEqual(len(r.ref_ratios), 10)         # the reference is kept

    def test_reference_frozen(self):
        r = self.runner()
        r.ref_ratios = [0.8] * 10
        r.sprint_ratios = [0.6] * 10
        r._update_speed_gate(0)                         # 0.6 / 0.8 = 0.75: closed; baseline 0.8
        self.assertEqual(r.ref_baseline, 0.8)
        r.ref_ratios += [0.4] * 50                      # ordinary tracking decays
        r._update_speed_gate(1)
        self.assertEqual(r.speed_cap, 1.0)              # a decaying reference cannot open the gate

    def test_steady_state_steps_only(self):
        env = make_env(sprint_frac=0.5, sprint_top=1.5, speed_gate_relative=True)
        np.random.seed(0)
        env.reset()
        env._ep_sprint, env._ep_track_ref = False, True
        for _ in range(int(0.9 / env.policy_dt)):
            env.step(np.zeros(12))
        self.assertEqual(env._track_n, 0)               # first second skipped
        for _ in range(int(0.4 / env.policy_dt)):
            env.step(np.zeros(12))
        self.assertGreater(env._track_n, 0)

    def test_reference_flag(self):
        env = make_env(sprint_frac=0.5, sprint_top=1.5, speed_gate_relative=True)
        np.random.seed(1)
        flags = []
        for _ in range(40):
            env.reset()
            flags.append((env._ep_sprint, env._ep_track_ref))
        self.assertIn((True, False), flags)
        self.assertIn((False, True), flags)
        self.assertNotIn((True, True), flags)
        hurdle = make_env("hurdle", 3, sprint_frac=0.5, sprint_top=1.5, speed_gate_relative=True)
        hurdle.reset()
        self.assertFalse(hurdle._ep_track_ref)


class TestEvaluationDefaults(unittest.TestCase):
    @unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
    def test_load_turns_training_commands_off(self):
        from eval_waypoint_iter2 import _load
        import eval_waypoint_iter2
        ck = torch.load(BEST, map_location="cpu", weights_only=False)
        ck["env_config"]["command"].update(level_top=1.5, sprint_frac=0.2, sprint_top=1.5, speed_gate_start=1.0)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "c.pt")
            torch.save(ck, path)
            _, cfg = _load(path, [0.5, 0.8])
            self.assertEqual((cfg.command.level_top, cfg.command.sprint_frac, cfg.command.speed_gate_start), (0, 0, 0))
            _, cfg = _load(path, [0.5, 0.8], train_cmd=True)
            self.assertEqual((cfg.command.level_top, cfg.command.sprint_frac), (1.5, 0.0))


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestSmokeTraining(unittest.TestCase):
    def test_train_with_speed_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "scripts/train.py", "--waypoints", "--random_routes", "--no_route_curriculum",
                   "--route_level", "1.0", "--height_scan", "--terrain", "--terrain_reward",
                   "--no_stall_terminate", "--swing_per_leg", "--stumble_calf", "--posture_reward",
                   "--posture_v2", "--front_brace", "0.2", "--skill_obs", "--rear_lift_scale", "1.4",
                   "--privileged_critic", "--level_cmd", "1.5", "--sprint", "0.2", "1.5",
                   "--speed_gate", "1.0", "0.1", "0.85", "100", "--posture_residual_scope", "obstacle",
                   "--init_from", BEST, "--max_iter", "2", "--num_envs", "4", "--num_workers", "2",
                   "--cmd_range", "0.5", "0.8", "--seed", "1", "--experiment", "smoke", "--log_dir", tmp]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            path = sorted(glob.glob(os.path.join(tmp, "smoke", "*", "ckpt_000001.pt")))[0]
            ck = torch.load(path, map_location="cpu", weights_only=False)
            c = ck["env_config"]["command"]
            self.assertEqual((c["level_top"], c["sprint_frac"], c["speed_gate_start"]), (1.5, 0.2, 1.0))
            self.assertEqual(ck["speed_cap"], 1.0)
            self.assertEqual(ck["env_config"]["terrain"]["posture_residual_scope"], "obstacle")
            with open(glob.glob(os.path.join(tmp, "smoke", "*", "training_log.csv"))[0]) as f:
                log = f.readline()
            self.assertIn("speed_cap", log)


if __name__ == "__main__":
    unittest.main()
