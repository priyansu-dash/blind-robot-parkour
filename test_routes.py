"""Phase 3 iteration 2: route sampling, curriculum plumbing, v2 reward events, restore."""
import dataclasses
import math
import os
import tempfile
import unittest

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig, apply_config_dict, RouteSamplingConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.routes import (
    cross_track_error, route_is_feasible, route_max_turn, route_offset_bound, route_path_length, sample_route)


def waypoint_cfg(random_routes=False):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.waypoint.route.enabled = random_routes
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    return cfg


class RouteSamplerTests(unittest.TestCase):
    def setUp(self):
        self.rc = RouteSamplingConfig(enabled=True)

    def sample(self, seed, level):
        return sample_route(np.random.default_rng(seed), self.rc, level, np.zeros(2), 0.0, 20.0)

    def test_feasible_and_bounded(self):
        for level in (0.0, 0.5, 1.0):
            bound = route_offset_bound(self.rc, level)
            for seed in range(200):
                pts = self.sample(seed, level)
                self.assertEqual(pts.shape, (3, 2))
                self.assertTrue(np.isfinite(pts).all())
                ok, why = route_is_feasible(pts, np.zeros(2), 0.0, self.rc, 20.0)
                self.assertTrue(ok, why)
                self.assertLessEqual(route_max_turn(pts, np.zeros(2), 0.0), math.radians(75) + 1e-9)
                self.assertLessEqual(route_path_length(pts, np.zeros(2)), 7.2 + 1e-9)

    def test_middle_offset_bound_in_course_frame(self):
        rc = dataclasses.replace(self.rc, bearing_max_deg=0.0)
        for level in (0.0, 1.0):
            ys = [abs(sample_route(np.random.default_rng(s), rc, level, np.zeros(2), 0.0, 20.0)[1, 1])
                  for s in range(300)]
            self.assertLessEqual(max(ys), route_offset_bound(rc, level) + 1e-9)
        self.assertGreater(max(ys), 1.2)          # level 1 reaches beyond the 1.2 m validation course

    def test_both_sides_and_bearing_range(self):
        pts = [self.sample(s, 1.0) for s in range(300)]
        bearings = [math.degrees(math.atan2(p[0, 1], p[0, 0])) for p in pts]
        self.assertLess(min(bearings), -15)
        self.assertGreater(max(bearings), 15)

    def test_deterministic(self):
        np.testing.assert_array_equal(self.sample(7, 0.3), self.sample(7, 0.3))

    def test_start_frame(self):
        start, yaw = np.array([2., -3.]), math.radians(60)
        rc = dataclasses.replace(self.rc, bearing_max_deg=0.0, lateral_jitter=0.0)
        pts = sample_route(np.random.default_rng(0), rc, 0.0, start, yaw, 20.0)
        d = pts[0] - start
        self.assertAlmostEqual(math.atan2(d[1], d[0]), yaw, places=6)

    def test_cross_track(self):
        self.assertAlmostEqual(cross_track_error([1., .5], [0., 0.], [2., 0.]), .5)
        self.assertAlmostEqual(cross_track_error([3., 0.], [0., 0.], [2., 0.]), 1.)


class EnvRouteTests(unittest.TestCase):
    def test_default_course_unchanged(self):
        env = A1FlatEnv(waypoint_cfg(False))
        for _ in range(3):
            env.reset()
            self.assertEqual(env.cfg.waypoint.points, ((2.0, 0.0), (4.0, 0.5), (6.0, 0.0)))
        self.assertEqual(env.observation_space_dim, 47)

    def test_iteration1_rng_stream_unchanged(self):
        # Disabled route sampling must not consume random numbers at reset.
        np.random.seed(3)
        A1FlatEnv(waypoint_cfg(False))
        after_default = np.random.rand()
        np.random.seed(3)
        cfg = waypoint_cfg(False)
        cfg.waypoint.route.initial_level = 0.7   # irrelevant when disabled
        A1FlatEnv(cfg)
        self.assertEqual(after_default, np.random.rand())

    def test_reset_samples_and_level(self):
        np.random.seed(0)
        env = A1FlatEnv(waypoint_cfg(True))
        routes = set()
        for _ in range(5):
            env.reset()
            routes.add(env.cfg.waypoint.points)
            self.assertEqual(env._waypoint_index, 0)
        self.assertGreater(len(routes), 1)
        env.set_route_level(5.0)
        self.assertEqual(env._route_level, 1.0)

    def test_info_diagnostics(self):
        env = A1FlatEnv(waypoint_cfg(False))
        env.reset()
        _, _, _, info = env.step(np.zeros(12))
        for key in ("active_goal", "cross_track_error", "goal_heading_error", "reward_clipped",
                    "torque_saturation"):
            self.assertIn(key, info)
        self.assertTrue(0.0 <= info["torque_saturation"] <= 1.0)

    def test_v2_event_bonuses(self):
        cfg = waypoint_cfg(False)
        cfg.waypoint.points = ((0.05, 0.0), (0.1, 0.0))
        cfg.reward.waypoint_bonus, cfg.reward.course_bonus = 2.0, 5.0
        env = A1FlatEnv(cfg)
        env.reset()
        _, r1, done1, info1 = env.step(np.zeros(12))
        self.assertFalse(done1)
        self.assertEqual(info1["reward_breakdown"]["waypoint_bonus"], 2.0)
        self.assertGreaterEqual(r1, 2.0)
        _, r2, done2, info2 = env.step(np.zeros(12))
        self.assertTrue(done2 and info2["success"])
        self.assertEqual(info2["reward_breakdown"]["course_bonus"], 5.0)

    def test_v1_has_no_bonus(self):
        cfg = waypoint_cfg(False)
        cfg.waypoint.points = ((0.05, 0.0), (0.1, 0.0))
        env = A1FlatEnv(cfg)
        env.reset()
        _, _, _, info = env.step(np.zeros(12))
        self.assertNotIn("waypoint_bonus", info["reward_breakdown"])


class CollisionExclusionTests(unittest.TestCase):
    def count_over_walk(self, radius):
        cfg = waypoint_cfg(False)
        cfg.reward.collision_foot_exclusion_radius = radius
        np.random.seed(1)
        env = A1FlatEnv(cfg)
        env.reset()
        total = 0.0
        for _ in range(200):
            env.step(np.zeros(12))
            total += env._count_penalised_contacts()
        return total

    def test_stance_calf_contact_excluded(self):
        self.assertGreater(self.count_over_walk(0.0), 20)     # legacy: ordinary stance is penalised
        self.assertLess(self.count_over_walk(0.03), self.count_over_walk(0.0) * 0.2)

    def test_trunk_on_ground_still_penalised(self):
        cfg = waypoint_cfg(False)
        cfg.reward.collision_foot_exclusion_radius = 0.03
        env = A1FlatEnv(cfg)
        env.reset()
        env.data.qpos[2] = 0.05                                 # drop the trunk onto the floor
        import mujoco
        mujoco.mj_forward(env.model, env.data)
        self.assertGreater(env._count_penalised_contacts(), 0)


class RestoreTests(unittest.TestCase):
    def test_nested_restore_and_legacy(self):
        cfg = waypoint_cfg(True)
        cfg.waypoint.route.offset_max = 1.1
        snap = dataclasses.asdict(cfg)
        restored = apply_config_dict(A1EnvConfig(), snap)
        self.assertTrue(restored.waypoint.route.enabled)
        self.assertEqual(restored.waypoint.route.offset_max, 1.1)
        self.assertIsInstance(restored.waypoint.route, RouteSamplingConfig)
        legacy = snap.copy()
        legacy["waypoint"] = {k: v for k, v in snap["waypoint"].items() if k != "route"}
        old = apply_config_dict(A1EnvConfig(), legacy)
        self.assertFalse(old.waypoint.route.enabled)

    def test_checkpoint_weights_only_roundtrip(self):
        from a1_parkour_mujoco.runner import OnPolicyRunner
        from a1_parkour_mujoco.vec_env import VecA1FlatEnv
        cfg = waypoint_cfg(True)
        with tempfile.TemporaryDirectory() as tmp:
            venv = VecA1FlatEnv(num_envs=2, cfg=cfg)
            runner = OnPolicyRunner(venv, cfg, TrainConfig(log_dir=tmp), log_dir=tmp)
            runner.route_level = 0.4
            runner.save_checkpoint(0)
            path = os.path.join(runner.log_dir, "ckpt_000000.pt")
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["route_level"], 0.4)
            expected = np.random.rand()          # first draw after the saved RNG state
            runner2 = OnPolicyRunner(venv, cfg, TrainConfig(log_dir=tmp), log_dir=tmp)
            np.random.rand(100)
            runner2.load_checkpoint(path)
            self.assertEqual(runner2.route_level, 0.4)
            self.assertEqual(np.random.rand(), expected)
            runner2.init_weights_from(path)
            venv.close()


if __name__ == "__main__":
    unittest.main()
