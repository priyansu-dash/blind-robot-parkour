import math
import unittest

import mujoco
import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.policy import ActorCritic
from a1_parkour_mujoco.waypoint_viewer import MapTransform, WaypointSession


class ViewerTests(unittest.TestCase):
    def setUp(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.obs.add_noise = False
        cfg.domain_rand.push_robots = False
        cfg.domain_rand.randomize_motor_strength = False
        cfg.domain_rand.randomize_friction = False
        cfg.domain_rand.randomize_base_mass = False
        architecture = {'actor_hidden_dims': (8,), 'critic_hidden_dims': (8,)}
        policy = ActorCritic(47, 12, **architecture)
        for parameter in policy.parameters():
            parameter.data.zero_()
        self.session = WaypointSession(cfg, {'actor_critic': policy.state_dict(),
                                             'policy_config': architecture})

    def tearDown(self):
        self.session.close()

    def test_map_roundtrip_and_y_direction(self):
        for w, h in [(500, 500), (800, 400), (400, 800)]:
            tr = MapTransform(w, h, [-1, 8, -3, 3])
            for point in [(0, 0), (2, .5), (-1, -2)]:
                np.testing.assert_allclose(tr.world(*tr.pixel(*point)), point, atol=1e-10)
            self.assertLess(tr.pixel(0, 1)[1], tr.pixel(0, 0)[1])

    def test_click_updates_policy_input_without_teleport(self):
        s, e = self.session, self.session.env
        before = e.data.qpos.copy()
        self.assertTrue(s.set_goal((2, 1)))
        np.testing.assert_equal(e.data.qpos, before)
        self.assertAlmostEqual(s.obs[45], math.atan2(1, 2), places=6)
        self.assertAlmostEqual(s.obs[46], math.sqrt(5), places=6)
        self.assertEqual(s.obs.shape, (47,))
        s.set_goal((4, 2), append=True)
        self.assertEqual(e.cfg.waypoint.points, ((2., 1.), (4., 2.)))
        self.assertEqual(e._waypoint_index, 0)

    def test_arrival_pauses_and_next_click_keeps_pose(self):
        s = self.session
        s.set_goal((0, 0))
        s.running = True
        s.step()
        self.assertEqual(s.outcome, 'success')
        self.assertFalse(s.running)
        before = s.env.data.qpos.copy()
        s.step()
        np.testing.assert_equal(s.env.data.qpos, before)
        s.set_goal((2, .2))
        np.testing.assert_equal(s.env.data.qpos, before)
        self.assertIsNone(s.outcome)
        self.assertEqual(s.env._episode_steps, 0)

    def test_failure_requires_explicit_reset(self):
        s, e = self.session, self.session.env
        e.data.qpos[2] = .1
        mujoco.mj_forward(e.model, e.data)
        s.running = True
        s.step()
        self.assertEqual(s.outcome, 'fell')
        elapsed = e._episode_steps
        self.assertFalse(s.set_goal((2, 1)))
        self.assertIn('Physical fall', s.status)
        s.toggle()
        self.assertIn('Physical fall', s.status)
        self.assertEqual(e._episode_steps, elapsed)
        s.reset()
        self.assertIsNone(s.outcome)
        self.assertFalse(s.running)
        self.assertEqual(e._waypoint_index, 0)

    def test_paused_and_timeout_do_not_step_again(self):
        s = self.session
        before = s.env.data.time
        s.step()
        self.assertEqual(s.env.data.time, before)
        s.env.max_steps = 1
        s.toggle()
        s.step()
        self.assertEqual(s.outcome, 'timeout')
        self.assertFalse(s.set_goal((2, 1)))
        self.assertIn('Time limit reached', s.status)
        before = s.env.data.time
        s.step()
        self.assertEqual(s.env.data.time, before)

    def test_saved_course_restores_initial_route(self):
        s = self.session
        s.set_goal((5, 1))
        s.saved_course()
        self.assertEqual(s.env.cfg.waypoint.points, s.original_points)
        self.assertEqual(s.env._waypoint_index, 0)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
