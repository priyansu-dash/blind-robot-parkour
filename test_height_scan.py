"""Phase 4 height-scan sensor tests (programmatic MJCF scenes + env integration)."""

import dataclasses
import math
import unittest

import numpy as np
import mujoco
import torch

from a1_parkour_mujoco.config import A1EnvConfig, HeightScanConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.height_scan import HeightScanner
from a1_parkour_mujoco.policy import ActorCritic

FLOOR = '<geom name="floor" type="plane" size="20 20 0.1"/>'

# Robot geoms deliberately live in group 0 (like the A1 XML) and sit directly
# above grid sample locations, so a sensor without self-exclusion would see them.
ROBOT = """
<body name="trunk" pos="0 0 0.3">
  <freejoint/>
  <geom name="trunk_geom" type="box" size="0.19 0.097 0.057"/>
  <body name="leg_a" pos="0.15 0.15 0">
    <geom name="leg_a_geom" type="capsule" fromto="0 0 0 0 0 -0.27" size="0.02"/>
  </body>
  <body name="leg_b" pos="-0.15 -0.15 0">
    <geom name="leg_b_geom" type="capsule" fromto="0 0 0 0 0 -0.27" size="0.02"/>
  </body>
</body>
"""


def yaw_quat(yaw):
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def make_scene(terrain_xml, base=(0.0, 0.0, 0.3), yaw=0.0):
    xml = f"<mujoco><worldbody>{terrain_xml}{ROBOT}</worldbody></mujoco>"
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    data.qpos[:3] = base
    data.qpos[3:7] = yaw_quat(yaw)
    mujoco.mj_forward(model, data)
    trunk = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
    return model, data, trunk


def scanner_for(model, trunk, **overrides):
    return HeightScanner(model, dataclasses.replace(HeightScanConfig(enabled=True), **overrides), trunk)


class TestHeightScanner(unittest.TestCase):
    def test_shape_layout_and_flat_ground(self):
        model, data, trunk = make_scene(FLOOR)
        sc = scanner_for(model, trunk)
        h = sc.scan_from_freejoint(data)
        self.assertEqual(sc.grid_shape, (12, 11))
        self.assertEqual(h.shape, (132,))
        self.assertTrue(np.isfinite(h).all())
        np.testing.assert_allclose(h, 0.0, atol=1e-9)        # base_z 0.3 == ref_offset
        self.assertTrue(sc.last_valid.all())
        # Row-major, x slow: index = ix * ny + iy.
        np.testing.assert_allclose(sc.local_points[0], (-0.45, -0.75))
        np.testing.assert_allclose(sc.local_points[1], (-0.45, -0.60))
        np.testing.assert_allclose(sc.local_points[11], (-0.30, -0.75))
        np.testing.assert_allclose(sc.local_points[-1], (1.20, 0.75))

    def test_reference_height_follows_base(self):
        model, data, trunk = make_scene(FLOOR, base=(0.0, 0.0, 0.42))
        h = scanner_for(model, trunk).scan_from_freejoint(data)
        np.testing.assert_allclose(h, 0.12, atol=1e-9)

    def test_robot_geometry_excluded(self):
        model, data, trunk = make_scene(FLOOR)
        # Sanity: an unfiltered ray at the leg_a sample does hit the robot.
        gid = np.zeros(1, dtype=np.int32)
        d = mujoco.mj_ray(model, data, np.array([0.15, 0.15, 1.3]), np.array([0.0, 0.0, -1.0]),
                          None, 1, -1, gid)
        hit_body = model.geom_bodyid[gid[0]]
        self.assertEqual(model.body_rootid[hit_body], model.body_rootid[trunk])
        self.assertLess(d, 1.3 - 0.05)
        groups_before = model.geom_group.copy()
        sc = scanner_for(model, trunk)
        h = sc.scan_from_freejoint(data)
        np.testing.assert_allclose(h, 0.0, atol=1e-9)
        np.testing.assert_allclose(sc.last_terrain_z, 0.0, atol=1e-9)
        np.testing.assert_array_equal(model.geom_group, groups_before)   # restored

    def test_known_step(self):
        step = '<geom type="box" pos="0.75 0 0.1" size="0.25 3 0.1"/>'   # x in [0.5, 1.0], top 0.2
        model, data, trunk = make_scene(FLOOR + step)
        sc = scanner_for(model, trunk)
        h = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        xs = np.asarray(sc.cfg.x_points)
        on_step = (xs > 0.5) & (xs < 1.0)
        np.testing.assert_allclose(h[on_step], -0.2, atol=1e-9)
        np.testing.assert_allclose(h[~on_step], 0.0, atol=1e-9)

    def test_ramp(self):
        k, x0, half_len, half_t = 0.2, 0.3, 1.5, 0.05
        th = math.atan(k)
        top_center = np.array([x0 + half_len * math.cos(th), 0.0, half_len * math.sin(th)])
        n = np.array([-math.sin(th), 0.0, math.cos(th)])
        c = top_center - half_t * n
        a = -th   # rotate box x axis up onto the slope
        quat = (math.cos(a / 2), 0.0, math.sin(a / 2), 0.0)
        ramp = (f'<geom type="box" pos="{c[0]} {c[1]} {c[2]}" size="{half_len} 3 {half_t}" '
                f'quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}"/>')
        model, data, trunk = make_scene(FLOOR + ramp)
        sc = scanner_for(model, trunk)
        sc.scan_from_freejoint(data)
        tz = sc.last_terrain_z.reshape(sc.grid_shape)
        xs = np.asarray(sc.cfg.x_points)
        expected = np.where(xs > x0, k * (xs - x0), 0.0)
        np.testing.assert_allclose(tz, np.repeat(expected[:, None], tz.shape[1], axis=1), atol=1e-9)

    def test_bottomless_gap_uses_fill_value(self):
        floors = ('<geom type="box" pos="-1.5 0 -0.05" size="2.0 3 0.05"/>'     # x <= 0.5
                  '<geom type="box" pos="2.3 0 -0.05" size="1.5 3 0.05"/>')     # x >= 0.8
        model, data, trunk = make_scene(floors)
        sc = scanner_for(model, trunk)
        h = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        valid = sc.last_valid.reshape(sc.grid_shape)
        xs = np.asarray(sc.cfg.x_points)
        gap = (xs > 0.5) & (xs < 0.8)
        self.assertTrue(gap.any())
        self.assertFalse(valid[gap].any())
        np.testing.assert_allclose(h[gap], sc.miss_value)
        self.assertEqual(sc.miss_value, 1.0)
        np.testing.assert_allclose(h[~gap], 0.0, atol=1e-9)
        self.assertTrue(np.isfinite(h).all())

    def test_shallow_pit_and_clipping(self):
        floors = ('<geom type="box" pos="-1.5 0 -0.05" size="2.0 3 0.05"/>'
                  '<geom type="box" pos="2.3 0 -0.05" size="1.5 3 0.05"/>'
                  '<geom type="box" pos="0.65 0 -0.55" size="0.15 3 0.05"/>'    # pit floor at -0.5
                  '<geom type="box" pos="1.0 2.0 0.6" size="0.05 0.05 0.6"/>')  # 1.2 m pillar
        model, data, trunk = make_scene(floors)
        sc = scanner_for(model, trunk)
        h = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        xs = np.asarray(sc.cfg.x_points)
        gap = (xs > 0.5) & (xs < 0.8)
        np.testing.assert_allclose(h[gap], 0.5, atol=1e-9)
        self.assertTrue(sc.last_valid.all())
        # A tall pillar is outside the grid y-range here; move the robot so it is sampled.
        data.qpos[:2] = (1.0 - 0.9, 2.0 - 0.75)       # pillar at local (0.9, 0.75)
        mujoco.mj_forward(model, data)
        h2 = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        ix = int(np.argmin(np.abs(xs - 0.9)))
        self.assertEqual(h2[ix, -1], -1.0)             # 0.3 - 0.3 - 1.2 clipped to -1

    def test_yaw_rotation_and_translation(self):
        step = '<geom type="box" pos="2 1.75 0.1" size="3 0.25 0.1"/>'   # world y in [1.5, 2.0]
        yaw = math.pi / 2
        model, data, trunk = make_scene(FLOOR + step, base=(2.0, 1.0, 0.3), yaw=yaw)
        sc = scanner_for(model, trunk)
        pts = sc.sample_points_world(data.qpos[:3], yaw)
        k = int(np.flatnonzero((np.isclose(sc.local_points[:, 0], 0.6))
                               & (np.isclose(sc.local_points[:, 1], 0.15)))[0])
        np.testing.assert_allclose(pts[k], (2.0 - 0.15, 1.0 + 0.6), atol=1e-12)   # forward=+y, left=-x
        h = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        xs = np.asarray(sc.cfg.x_points)
        ahead = (xs > 0.5) & (xs < 1.0)     # local x in (0.5, 1.0) == world y in (1.5, 2.0)
        np.testing.assert_allclose(h[ahead], -0.2, atol=1e-9)
        np.testing.assert_allclose(h[~ahead], 0.0, atol=1e-9)
        # Same scene at yaw 0: the step is now to the robot's left, not ahead.
        data.qpos[3:7] = yaw_quat(0.0)
        mujoco.mj_forward(model, data)
        h0 = sc.scan_from_freejoint(data).reshape(sc.grid_shape)
        ys = np.asarray(sc.cfg.y_points)
        left = (ys > 0.5) & (ys < 1.0)
        np.testing.assert_allclose(h0[:, left], -0.2, atol=1e-9)
        np.testing.assert_allclose(h0[:, ~left], 0.0, atol=1e-9)

    def test_roll_pitch_do_not_tilt_grid(self):
        model, data, trunk = make_scene(FLOOR)
        pitch = 0.4
        data.qpos[3:7] = (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0)
        mujoco.mj_forward(model, data)
        h = scanner_for(model, trunk).scan_from_freejoint(data)
        np.testing.assert_allclose(h, 0.0, atol=1e-9)

    def test_update_decimation(self):
        model, data, trunk = make_scene(FLOOR)
        sc = scanner_for(model, trunk, update_every=3)
        base = np.array([0.0, 0.0, 0.3])
        first = sc.observe(data, base, 0.0, step=0)
        stale = sc.observe(data, base + [0, 0, 0.1], 0.0, step=1)
        np.testing.assert_array_equal(first, stale)
        fresh = sc.observe(data, base + [0, 0, 0.1], 0.0, step=3)
        np.testing.assert_allclose(fresh, 0.1, atol=1e-9)
        sc.reset()
        after_reset = sc.observe(data, base, 0.0, step=4)
        np.testing.assert_allclose(after_reset, 0.0, atol=1e-9)

    def test_random_poses_always_finite(self):
        floors = ('<geom type="box" pos="-1.5 0 -0.05" size="2.0 3 0.05"/>'
                  '<geom type="box" pos="0.75 0 0.1" size="0.25 3 0.1"/>')
        model, data, trunk = make_scene(floors)
        sc = scanner_for(model, trunk)
        rng = np.random.default_rng(0)
        for _ in range(50):
            data.qpos[:3] = rng.uniform([-10, -10, -1], [10, 10, 3])
            data.qpos[3:7] = yaw_quat(rng.uniform(-math.pi, math.pi))
            mujoco.mj_forward(model, data)
            h = sc.scan_from_freejoint(data)
            self.assertEqual(h.shape, (132,))
            self.assertTrue(np.isfinite(h).all())
            self.assertTrue(((h >= -1.0) & (h <= 1.0)).all())

    def test_invalid_config_rejected(self):
        model, data, trunk = make_scene(FLOOR)
        with self.assertRaises(ValueError):
            scanner_for(model, trunk, x_points=())
        with self.assertRaises(ValueError):
            scanner_for(model, trunk, clip=(1.0, -1.0))
        with self.assertRaises(ValueError):
            scanner_for(model, trunk, update_every=0)


class TestEnvIntegration(unittest.TestCase):
    def make_env(self, waypoints=False, scan=False, seed=0):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = waypoints
        cfg.height_scan.enabled = scan
        np.random.seed(seed)
        env = A1FlatEnv(cfg)
        return env, env.reset()

    def test_default_dims_unchanged(self):
        env, obs = self.make_env()
        self.assertEqual(env.observation_space_dim, 46)
        self.assertEqual(obs.shape, (46,))
        self.assertFalse(A1EnvConfig().height_scan.enabled)
        env, obs = self.make_env(waypoints=True)
        self.assertEqual(env.observation_space_dim, 47)
        self.assertEqual(obs.shape, (47,))

    def test_enabled_dims_and_prefix_identical(self):
        for wp, base_dim in ((False, 46), (True, 47)):
            runs = []
            for scan in (False, True):
                # Sequential runs under the same seed: the env draws noise from the global RNG.
                env, obs = self.make_env(waypoints=wp, scan=scan, seed=3)
                traj = [obs]
                for _ in range(25):
                    traj.append(env.step(np.zeros(12))[0])
                runs.append((env, np.stack(traj)))
            (env0, t0), (env1, t1) = runs
            self.assertEqual(env1.observation_space_dim, base_dim + 132)
            self.assertEqual(t1.shape[1], base_dim + 132)
            np.testing.assert_array_equal(t0, t1[:, :base_dim])
            self.assertTrue(np.isfinite(t1).all())
            # A1 reset at z = 0.27 on flat floor; its own legs/trunk are excluded.
            np.testing.assert_allclose(t1[0, base_dim:], 0.27 - 0.3, atol=1e-6)

    def test_legacy_checkpoint_config_restores_without_scan(self):
        # Mimic evaluate.py restoring a pre-Phase-4 checkpoint (no height_scan key).
        saved = dataclasses.asdict(A1EnvConfig())
        saved["waypoint"]["enabled"] = True
        del saved["height_scan"]
        from a1_parkour_mujoco.config import apply_config_dict
        cfg = apply_config_dict(A1EnvConfig(), saved)
        env = A1FlatEnv(cfg)
        self.assertEqual(env.observation_space_dim, 47)
        old = ActorCritic(obs_dim=47, action_dim=12)
        new = ActorCritic(obs_dim=env.observation_space_dim, action_dim=12)
        new.load_state_dict(old.state_dict())
        with torch.no_grad():
            new.act_inference(torch.as_tensor(env.reset()).unsqueeze(0))


if __name__ == "__main__":
    unittest.main()
