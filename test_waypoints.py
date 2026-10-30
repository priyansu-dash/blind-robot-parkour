import unittest
import numpy as np
from unittest.mock import patch
import mujoco
from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv


class WaypointTests(unittest.TestCase):
    def setUp(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.waypoint.points = ((2., 0.), (2., 2.))
        cfg.obs.add_noise = False
        cfg.domain_rand.push_robots = False
        self.env = A1FlatEnv(cfg)

    def tearDown(self):
        self.env.close()

    def test_observation_and_heading(self):
        e = self.env
        obs = e.reset()
        self.assertEqual(obs.shape, (47,))
        self.assertAlmostEqual(obs[-1], 2.)
        e._waypoint_index = 1
        e.data.qpos[:2] = [2., 0.]
        e.data.qpos[3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        self.assertAlmostEqual(e._heading_error(), 0.)
        self.assertFalse(e._check_termination()[1]['yaw_fail'])

    def test_world_direction_reward(self):
        e = self.env
        e._waypoint_index = 1
        e.data.qpos[:2] = [2., 0.]
        e.data.qvel[:2] = [1., 0.]
        _, terms = e._compute_reward(np.zeros(12))
        self.assertAlmostEqual(terms['tracking_goal_vel'], 0.)
        e.data.qvel[:2] = [0., -1.]
        _, terms = e._compute_reward(np.zeros(12))
        self.assertLess(terms['tracking_goal_vel'], 0.)

    def test_torque_cost_matches_applied_substep_forces(self):
        e = self.env
        physics_step = mujoco.mj_step
        squares = []
        def measured_step(model, data):
            physics_step(model, data)
            squares.append(float(np.sum(data.actuator_force[e._actuator_indices] ** 2)))
        with patch('mujoco.mj_step', side_effect=measured_step):
            _, _, _, info = e.step(np.full(12, 2.))
        measured = info['reward_breakdown']['torques'] / (e.cfg.reward.torques * e.policy_dt)
        self.assertAlmostEqual(measured, float(np.mean(squares)), places=8)
        self.assertEqual(len(squares), e.cfg.sim.decimation)
        e.reset()
        self.assertEqual(e._applied_torque_sq_mean, 0.)

    def test_overshoot_inside_radius_counts_as_arrival(self):
        e = self.env
        e.data.qpos[:2] = [2.1, 0.]
        mujoco.mj_forward(e.model, e.data)
        # Isolate task logic: the robot has passed the goal by only 10 cm.
        with patch('mujoco.mj_step'):
            _, _, done, info = e.step(np.zeros(12))
        self.assertFalse(info['yaw_fail'])
        self.assertFalse(done)
        self.assertEqual(info['waypoints_reached'], 1)

    def test_final_goal_overshoot_succeeds(self):
        e = self.env
        e._waypoint_index = 1
        e.data.qpos[:2] = [2., 2.1]
        e.data.qpos[3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        mujoco.mj_forward(e.model, e.data)
        with patch('mujoco.mj_step'):
            _, _, done, info = e.step(np.zeros(12))
        self.assertTrue(done)
        self.assertTrue(info['success'])
        self.assertFalse(info['yaw_fail'])
        self.assertFalse(info['timeout'])

    def test_fall_inside_radius_still_fails(self):
        e = self.env
        e.data.qpos[:3] = [2.1, 0., 0.1]
        mujoco.mj_forward(e.model, e.data)
        with patch('mujoco.mj_step'):
            _, reward, done, info = e.step(np.zeros(12))
        self.assertTrue(done)
        self.assertTrue(info['fell'])
        self.assertFalse(info['success'])
        self.assertEqual(info['waypoints_reached'], 0)
        self.assertEqual(info['reward_breakdown']['termination'], -10.)

    def test_advancement_success_and_reset(self):
        e = self.env
        e.data.qpos[:2] = [2., 0.]
        _, _, done, info = e.step(np.zeros(12))
        self.assertEqual(info['waypoints_reached'], 1)
        self.assertFalse(done)
        e.data.qpos[:2] = [2., 1.9]
        e.data.qpos[3:7] = [np.sqrt(.5), 0., 0., np.sqrt(.5)]
        _, _, done, info = e.step(np.zeros(12))
        self.assertTrue(done)
        self.assertTrue(info['success'])
        self.assertFalse(info['timeout'])
        e.reset()
        self.assertEqual(e._waypoint_index, 0)


if __name__ == '__main__':
    unittest.main()
