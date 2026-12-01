"""Segment C: edge penalty (with ramp), obstacle-zone relief and energy, gap demotion."""
import glob
import os
import subprocess
import sys
import tempfile
import unittest

import mujoco
import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.runner import OnPolicyRunner

BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"


def make_env(kind="step", level=5, **terrain):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.terrain.shaping = True
    cfg.terrain.fixed_type, cfg.terrain.fixed_level = kind, level
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    for k, v in terrain.items():
        setattr(cfg.terrain, k, v)
    return A1FlatEnv(cfg)


def stand_at_edge(env):
    """Reset, then settle the robot with its front-left foot 2 cm before the step edge."""
    np.random.seed(0)
    env.reset()
    m, d = env.model, env.data
    d.qpos[2] = 0.32
    for _ in range(800):
        mujoco.mj_step(m, d)
    fl = env._ordered_foot_geom_ids[0]
    d.qpos[0] += 2.5 - float(d.geom_xpos[fl][0]) - 0.02
    mujoco.mj_forward(m, d)
    for _ in range(20):
        mujoco.mj_step(m, d)


class TestEdgePenalty(unittest.TestCase):
    def step_terms(self, **terrain):
        env = make_env(**terrain)
        stand_at_edge(env)
        _, _, _, info = env.step(np.zeros(12))
        return env, info["reward_breakdown"]

    def test_off(self):
        _, terms = self.step_terms()
        self.assertNotIn("feet_edge", terms)

    def test_penalty_and_ramp(self):
        env, terms = self.step_terms(edge_penalty=-1.0)
        self.assertIn("feet_edge", terms)
        self.assertLess(terms["feet_edge"], 0.0)
        full = terms["feet_edge"]
        env2 = make_env(edge_penalty=-1.0)
        env2.set_runtime(penalty_ramp=0.5)
        stand_at_edge(env2)
        _, _, _, info = env2.step(np.zeros(12))
        self.assertAlmostEqual(info["reward_breakdown"]["feet_edge"], 0.5 * full, places=9)

    def test_ramp_schedule(self):
        self.assertEqual(OnPolicyRunner.penalty_ramp(0, 100), 0.2)
        self.assertEqual(OnPolicyRunner.penalty_ramp(50, 100), 0.6)
        self.assertEqual(OnPolicyRunner.penalty_ramp(500, 100), 1.0)


class TestZoneRelief(unittest.TestCase):
    def terms_in_zone(self, **terrain):
        env = make_env("hurdle", 3, **terrain)
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.1                     # obstacle zone: [1.9, 3.2]
        mujoco.mj_forward(env.model, env.data)
        np.random.seed(1)
        _, _, _, info = env.step(np.random.uniform(-1, 1, 12))
        return info["reward_breakdown"]

    def test_relief_scales_penalties_in_zone(self):
        base = self.terms_in_zone()
        relieved = self.terms_in_zone(zone_relief=0.3)
        for key in ("torques", "dof_acc", "action_rate", "action_magnitude"):
            self.assertAlmostEqual(relieved[key], 0.3 * base[key], places=12, msg=key)
        self.assertEqual(relieved["orientation"], base["orientation"])

    def test_energy_term(self):
        terms = self.terms_in_zone(zone_energy=-5e-5)
        self.assertIn("zone_energy", terms)
        self.assertLessEqual(terms["zone_energy"], 0.0)
        self.assertNotIn("zone_energy", self.terms_in_zone())

    def test_no_relief_outside_zone(self):
        env_a, env_b = make_env("hurdle", 3), make_env("hurdle", 3, zone_relief=0.3)
        out = []
        for env in (env_a, env_b):
            np.random.seed(0)
            env.reset()                             # base at x = 0: outside the zone
            np.random.seed(1)
            out.append(env.step(np.random.uniform(-1, 1, 12))[3]["reward_breakdown"]["torques"])
        self.assertEqual(out[0], out[1])


class TestGapDemotion(unittest.TestCase):
    def level_after(self, max_x, gap_demote):
        env = make_env("gap", 5, gap_demote=gap_demote)
        t = env._terrain
        t.cfg.fixed_level = -1                     # curriculum on
        t.cfg.curriculum = True
        t.levels["gap"] = 5
        t.apply("gap", 5)
        t._episode_open = True
        t.max_x = max_x
        t.end_episode()
        return t.levels["gap"]

    def test_rule(self):
        self.assertEqual(self.level_after(2.7, False), 5)    # in the gap: unchanged by default
        self.assertEqual(self.level_after(2.7, True), 4)     # fixed rule: demoted
        self.assertEqual(self.level_after(3.3, True), 6)     # crossed: promoted
        self.assertEqual(self.level_after(1.0, False), 4)    # never reached: demoted either way


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestSmokeTraining(unittest.TestCase):
    def test_train_with_zone_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "scripts/train.py", "--waypoints", "--random_routes", "--no_route_curriculum",
                   "--route_level", "1.0", "--height_scan", "--terrain", "--terrain_reward",
                   "--no_stall_terminate", "--swing_per_leg", "--stumble_calf", "--posture_reward",
                   "--posture_v2", "--front_brace", "0.2", "--skill_obs", "--rear_lift_scale", "1.4",
                   "--privileged_critic", "--edge_penalty", "-1.0", "--penalty_ramp", "200",
                   "--zone_relief", "0.3", "--zone_energy=-5e-5", "--gap_demote",
                   "--init_from", BEST, "--max_iter", "2", "--num_envs", "4", "--num_workers", "2",
                   "--cmd_range", "0.5", "0.8", "--seed", "1", "--experiment", "smoke", "--log_dir", tmp]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            path = sorted(glob.glob(os.path.join(tmp, "smoke", "*", "ckpt_000001.pt")))[0]
            t = torch.load(path, map_location="cpu", weights_only=False)["env_config"]["terrain"]
            self.assertEqual((t["edge_penalty"], t["penalty_ramp_iters"], t["zone_relief"], t["gap_demote"]),
                             (-1.0, 200, 0.3, True))
            with open(glob.glob(os.path.join(tmp, "smoke", "*", "training_log.csv"))[0]) as f:
                header = f.readline()
            self.assertIn("rew_feet_edge", header)
            self.assertIn("rew_zone_energy", header)


if __name__ == "__main__":
    unittest.main()
