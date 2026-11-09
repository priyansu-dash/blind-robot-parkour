"""Tests for the Phase 5 obstacle terrain and its level curriculum (a1_parkour_mujoco/terrain.py)."""
import dataclasses
import unittest

import mujoco
import numpy as np

from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.terrain import TERRAIN_TYPES, obstacle_size, validate


def make_env(kind=None, level=-1, scan=False, curriculum=True):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.terrain.curriculum = curriculum
    if kind:
        cfg.terrain.fixed_type = kind
    cfg.terrain.fixed_level = level
    cfg.height_scan.enabled = scan
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    np.random.seed(0)
    return A1FlatEnv(cfg)


def ray_surface(env, x, y=-1.0):
    gid = np.zeros(1, np.int32)
    d = mujoco.mj_ray(env.model, env.data, np.array([x, y, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, gid)
    return 2.0 - d


class TerrainGeometryTest(unittest.TestCase):
    def test_disabled_terrain_leaves_model_unchanged(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        env = A1FlatEnv(cfg)
        self.assertIsNone(env._terrain)
        names = {mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g) for g in range(env.model.ngeom)}
        self.assertFalse(any(n and n.startswith("terrain_") for n in names))
        self.assertEqual(env.model.ngeom, mujoco.MjModel.from_xml_path("assets/a1/a1.xml").ngeom)

    def test_sizes_match_ported_formulas(self):
        cfg = A1EnvConfig().terrain
        expected = {"hurdle": (0.03, 0.20), "step": (0.02, 0.20), "gap": (0.05, 0.40)}
        for kind, (lo, hi) in expected.items():
            self.assertAlmostEqual(obstacle_size(cfg, kind, 0), lo)
            self.assertAlmostEqual(obstacle_size(cfg, kind, 9), hi)
            self.assertAlmostEqual(obstacle_size(cfg, kind, 3), lo + (hi - lo) / 3)
        self.assertEqual(obstacle_size(cfg, "flat", 9), 0.0)

    def test_analytic_surface_matches_ray_casts(self):
        env = make_env()
        t = env._terrain
        for kind in TERRAIN_TYPES:
            for level in (0, 4, 9):
                t.apply(kind, level)
                mujoco.mj_forward(env.model, env.data)
                for x in np.linspace(-1.0, 6.0, 71):
                    self.assertAlmostEqual(ray_surface(env, x), t.surface_height(x, fill_gap=False), places=6,
                                           msg=f"{kind} L{level} x={x:.2f}")

    def test_flat_type_reads_as_flat_floor(self):
        env = make_env("flat", 0, scan=True)
        obs = env.reset()
        scan = obs[-env._height_scanner.num_points:]
        np.testing.assert_allclose(scan, scan[0], atol=1e-6)    # level ground everywhere
        self.assertAlmostEqual(ray_surface(env, 2.5), 0.0, places=6)   # runway/landing seam

    def test_scan_sees_each_obstacle(self):
        for kind, sign in (("hurdle", -1), ("step", -1), ("gap", +1)):
            env = make_env(kind, 9, scan=True)
            env.reset()
            env.data.qpos[0] = 1.8                       # obstacle 0.7 m ahead, inside the scan grid
            mujoco.mj_forward(env.model, env.data)
            env._height_scanner.reset()
            scan = env._compute_obs()[-env._height_scanner.num_points:]
            spread = scan - np.median(scan)
            self.assertGreater(sign * spread.max() if sign > 0 else -spread.min(), 0.1, kind)


class TerrainCourseTest(unittest.TestCase):
    def test_obstacle_episodes_use_the_obstacle_course(self):
        env = make_env("gap", 0)
        env.reset()
        self.assertEqual(env.cfg.waypoint.points, env.cfg.terrain.goals)

    def test_flat_episodes_keep_the_normal_course(self):
        env = make_env("flat", 0)
        env.reset()
        self.assertEqual(env.cfg.waypoint.points, A1EnvConfig().waypoint.points)

    def test_sampling_follows_weights(self):
        env = make_env()
        env.cfg.terrain.weights = (0.0, 1.0, 0.0, 1.0)
        env._terrain._probs = np.array([0.0, 0.5, 0.0, 0.5])
        kinds = {env._terrain.start_episode() for _ in range(200)}
        self.assertEqual(kinds, {"hurdle", "gap"})


class TerrainCurriculumTest(unittest.TestCase):
    def run_episode(self, terrain, max_x):
        terrain.start_episode()
        terrain.track(max_x)
        return terrain.end_episode()

    def test_level_rule(self):
        t = make_env("hurdle")._terrain
        t.end_episode()                                   # close the constructor's episode
        self.assertEqual(self.run_episode(t, 3.25), 1)    # got past the landing point (3.2 m)
        self.assertEqual(t.levels["hurdle"], 1)
        self.assertEqual(self.run_episode(t, 2.9), 0)     # reached the obstacle, did not land
        self.assertEqual(self.run_episode(t, 2.2), -1)    # never reached the obstacle (< 2.3 m)
        self.assertEqual(t.levels["hurdle"], 0)
        self.assertEqual(self.run_episode(t, 2.0), 0)     # clamped at 0
        for _ in range(12):
            self.run_episode(t, 4.0)
        self.assertEqual(t.levels["hurdle"], 9)           # clamped at the top level

    def test_fixed_level_disables_the_curriculum(self):
        t = make_env("step", 5)._terrain
        for _ in range(3):
            self.run_episode(t, 5.0)
        self.assertEqual(t.levels["step"], 5)
        self.assertEqual(t.level, 5)

    def test_flat_never_changes_level(self):
        t = make_env("flat")._terrain
        for _ in range(3):
            self.run_episode(t, 5.0)
        self.assertEqual(set(t.levels.values()), {0})

    def test_env_reset_applies_the_rule(self):
        env = make_env("gap")
        env.reset()
        env._terrain.track(3.5)
        env.reset()
        self.assertEqual(env._terrain.level, 1)
        self.assertAlmostEqual(env._terrain.gap, obstacle_size(env.cfg.terrain, "gap", 1))


class TerrainTerminationTest(unittest.TestCase):
    def test_falling_into_the_gap_is_a_fall(self):
        env = make_env("gap", 9)
        env.reset()
        env._waypoint_index = 1                           # next goal (3.2 m) ahead, not behind
        env.data.qpos[0] = 2.55                           # front feet over the 40 cm trench
        mujoco.mj_forward(env.model, env.data)
        _, _, done, info = env.step(np.zeros(12))
        for _ in range(100):
            if done:
                break
            _, _, done, info = env.step(np.zeros(12))
        self.assertTrue(done and info["fell"])

    def test_standing_on_a_step_is_not_a_fall(self):
        env = make_env("step", 9)
        env.reset()
        env.data.qpos[0] = 3.6
        env.data.qpos[2] += 0.20                          # on top of the 20 cm step
        mujoco.mj_forward(env.model, env.data)
        done, info = env._check_termination()
        self.assertFalse(info["fell"])
        self.assertAlmostEqual(env._height_above_ground(env._get_base_pos()), env.cfg.init_state.pos[2], places=6)

    def test_lying_on_a_step_is_a_fall(self):
        env = make_env("step", 9)
        env.reset()
        env.data.qpos[0] = 3.6
        env.data.qpos[2] = 0.20 + 0.10                    # body 10 cm above the step surface
        mujoco.mj_forward(env.model, env.data)
        self.assertTrue(env._check_termination()[1]["fell"])


class TerrainConfigTest(unittest.TestCase):
    def test_config_round_trip(self):
        cfg = A1EnvConfig()
        cfg.terrain.enabled = True
        cfg.terrain.weights = (0.1, 0.3, 0.3, 0.3)
        restored = apply_config_dict(A1EnvConfig(), dataclasses.asdict(cfg))
        self.assertTrue(restored.terrain.enabled)
        self.assertEqual(tuple(restored.terrain.weights), (0.1, 0.3, 0.3, 0.3))

    def test_old_snapshots_restore_with_terrain_off(self):
        snapshot = dataclasses.asdict(A1EnvConfig())
        del snapshot["terrain"]
        self.assertFalse(apply_config_dict(A1EnvConfig(), snapshot).terrain.enabled)

    def test_validation(self):
        bad = [dict(types=("flat", "ramp")), dict(weights=(1.0,)), dict(initial_level=10),
               dict(fixed_type="ramp"), dict(step_height=(0.02, 0.5))]
        for change in bad:
            cfg = dataclasses.replace(A1EnvConfig().terrain, **change)
            with self.assertRaises(ValueError, msg=str(change)):
                validate(cfg)


if __name__ == "__main__":
    unittest.main()
