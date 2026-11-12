"""Regression tests: raised terrain must support the robot (stale-BVH fix) and the runway seam
must be gone; the per-leg swing mode must leave the default gait unchanged."""
import unittest

import mujoco
import numpy as np

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv


def make_env(**terrain):
    cfg = A1EnvConfig()
    cfg.terrain.enabled = True
    for k, v in terrain.items():
        setattr(cfg.terrain, k, v)
    return A1FlatEnv(cfg)


class TestRaisedTerrainContact(unittest.TestCase):
    def settle_on(self, kind, level, x):
        env = make_env()
        m, d, t = env.model, env.data, env._terrain
        mujoco.mj_resetData(m, d)
        t.apply(kind, level)
        top = t.surface_height(x)
        d.qpos[0] = x
        d.qpos[2] = top + 0.40
        for _ in range(1500):
            mujoco.mj_step(m, d)
        feet = [d.geom_xpos[g][2] for g in env._ordered_foot_geom_ids]
        return top, min(feet), env

    def test_robot_rests_on_step(self):
        for level in (3, 6, 9):
            top, foot_z, _ = self.settle_on("step", level, 3.2)
            self.assertGreater(foot_z, top + 0.01, f"feet sank into step L{level}")

    def test_robot_rests_on_hurdle(self):
        # The 0.2 m hurdle is shorter than the stance, so the feet straddle it; the body must
        # rest on it (contacts exist, trunk stays above the top) instead of passing through.
        top, _, env = self.settle_on("hurdle", 9, 2.5)
        hid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_GEOM, "terrain_hurdle")
        d = env.data
        n = sum(1 for c in d.contact[:d.ncon] if hid in (c.geom1, c.geom2))
        self.assertGreater(n, 0)
        self.assertGreater(d.qpos[2], top)

    def test_midphase_disabled(self):
        env = make_env()
        self.assertTrue(env.model.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE))

    def test_runway_under_landing_without_gap(self):
        env = make_env()
        t, m = env._terrain, env.model
        rid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "terrain_runway")
        for kind, level in (("flat", 0), ("step", 5), ("hurdle", 5)):
            t.apply(kind, level)
            end = m.geom_pos[rid][0] + m.geom_size[rid][0]
            self.assertGreater(end, env.cfg.terrain.obstacle_x + 0.5)
        t.apply("gap", 5)
        end = m.geom_pos[rid][0] + m.geom_size[rid][0]
        self.assertAlmostEqual(end, env.cfg.terrain.obstacle_x, places=6)


class TestPerLegSwing(unittest.TestCase):
    def test_default_gait_unchanged(self):
        a = make_env(swing_boost=True)
        b = make_env(swing_boost=True, swing_per_leg=False)
        for env in (a, b):
            np.random.seed(0)
            env.reset()
        self.assertIsNone(a._swing_lifts_per_leg())
        np.testing.assert_array_equal(a._compute_cpg_action(), b._compute_cpg_action())

    def test_rear_leg_lifts_before_step_front_on_top_does_not(self):
        env = make_env(swing_boost=True, swing_per_leg=True, fixed_type="step", fixed_level=6,
                       curriculum=False)
        np.random.seed(0)
        env.reset()
        d = env.data
        d.qpos[0] = 2.75     # front feet on the step, rear feet just before the riser
        mujoco.mj_forward(env.model, d)
        lifts = env._swing_lifts_per_leg()
        self.assertEqual(lifts[0], 0.0)
        self.assertGreater(lifts[2], 0.0)
        self.assertTrue(np.isfinite(env._compute_cpg_action()).all())


class TestSkillObsAndPosture(unittest.TestCase):
    def test_skill_vector(self):
        env = make_env(skill_obs=True, fixed_type="gap", fixed_level=3, curriculum=False)
        base = make_env(fixed_type="gap", fixed_level=3, curriculum=False)
        self.assertEqual(env.observation_space_dim, base.observation_space_dim + 5)
        np.random.seed(0)
        obs = env.reset()
        self.assertEqual(obs.shape[0], env.observation_space_dim)
        np.testing.assert_array_equal(obs[-5:], [1, 0, 0, 0, 0])      # start: walk, out of zone
        env.data.qpos[0] = env.cfg.terrain.obstacle_x - 0.3
        v = env._skill_vector()
        np.testing.assert_allclose(v, [0, 0, 1, 0.3, env._terrain.gap / 0.4])
        env._terrain.apply("step", 3)
        self.assertEqual(env._skill_vector()[1], 1.0)

    def test_posture_terms(self):
        env = make_env(shaping=True, posture_reward=True)
        np.random.seed(0)
        env.reset()
        env.step(np.ones(12))
        _, terms = env._compute_reward(np.ones(12))
        self.assertIn("posture_roll", terms)
        self.assertLess(terms["posture_residual"], 0.0)

    def test_off_by_default(self):
        env = make_env()
        np.random.seed(0)
        env.reset()
        _, terms = env._compute_reward(np.zeros(12))
        self.assertNotIn("posture_roll", terms)
        self.assertFalse(env._skill_obs_on())


class TestFrontBraceAndPostureV2(unittest.TestCase):
    def braced_env(self, kind):
        env = make_env(swing_boost=True, swing_per_leg=True, front_brace=0.2, fixed_type=kind,
                       fixed_level=6, curriculum=False)
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.8      # front feet past the hurdle (x ~ 2.96), hind feet on it (~2.55)
        mujoco.mj_forward(env.model, env.data)
        return env

    def test_brace_holds_front_stance_on_hurdle(self):
        env = self.braced_env("hurdle")
        lifts = env._swing_lifts_per_leg()
        self.assertTrue(env._front_brace_active(lifts))
        for phase in (0.1, 0.6):              # either trot phase: front targets do not swing
            env._phase = phase
            q = env._compute_cpg_action() * env.cfg.control.action_scale + env._default_dof_pos
            np.testing.assert_allclose(q[[4, 5, 8, 9]], [0.56, 0.56, -1.5, -1.5])

    def test_brace_off_on_steps_and_by_default(self):
        env = self.braced_env("step")
        self.assertFalse(env._front_brace_active(env._swing_lifts_per_leg()))
        plain = make_env(swing_boost=True, swing_per_leg=True, fixed_type="hurdle", fixed_level=6,
                         curriculum=False)
        self.assertEqual(plain.cfg.terrain.front_brace, 0.0)

    def test_posture_v2_terms(self):
        env = make_env(shaping=True, posture_reward=True, posture_hip=-2.0, posture_height=-100.0,
                       posture_zone_pitch=-5.0, hind_clearance=0.5, fixed_type="hurdle",
                       fixed_level=3, curriculum=False)
        np.random.seed(0)
        env.reset()
        env.step(np.zeros(12))
        _, terms = env._compute_reward(np.zeros(12))
        self.assertIn("posture_hip", terms)
        self.assertIn("posture_height", terms)          # start is outside the zone
        env.data.qpos[0] = 2.4
        mujoco.mj_forward(env.model, env.data)
        _, terms = env._compute_reward(np.zeros(12))
        self.assertIn("posture_zone_pitch", terms)
        self.assertGreaterEqual(terms["hind_clearance"], 0.0)


class TestHindLiftAndSymmetry(unittest.TestCase):
    def env_at(self, **kw):
        env = make_env(swing_boost=True, swing_per_leg=True, fixed_type="hurdle", fixed_level=6,
                       curriculum=False, **kw)
        np.random.seed(0)
        env.reset()
        env.data.qpos[0] = 2.45         # hind feet (~2.2 m) see the hurdle within their window
        mujoco.mj_forward(env.model, env.data)
        return env

    def test_rear_lift_scale(self):
        a, b = self.env_at(), self.env_at(rear_lift_scale=1.5)
        la, lb = a._swing_lifts_per_leg(), b._swing_lifts_per_leg()
        self.assertGreater(la[2], 0.0)
        self.assertEqual(la[:2], lb[:2])
        self.assertAlmostEqual(lb[2], 1.5 * la[2])

    def test_rear_knee_lift_raises_thigh_in_swing(self):
        a, b = self.env_at(), self.env_at(rear_knee_lift=0.5)
        for env in (a, b):
            env._phase = 0.25 + 0.5        # rear-left leg (phase B) mid-swing
        qa, qb = a._compute_cpg_action(), b._compute_cpg_action()
        self.assertLess(qb[6], qa[6])      # RL thigh flexes forward more
        np.testing.assert_array_equal(qa[[4, 5]], qb[[4, 5]])

    def test_hip_symmetry_term(self):
        env = make_env(shaping=True, posture_reward=True, posture_hip_sym=-4.0)
        np.random.seed(0)
        env.reset()
        hip = [env.model.jnt_qposadr[env.model.joint(n).id] for n in
               ("FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint")]
        d = env._default_dof_pos[:4]
        env.data.qpos[hip] = d + np.array([0.2, -0.2, 0.3, -0.3])   # mirrored splay: free
        _, t = env._compute_reward(np.zeros(12))
        self.assertAlmostEqual(t["posture_hip_sym"], 0.0)
        env.data.qpos[hip] = d + np.array([0.2, 0.2, 0.0, 0.0])     # lean: penalized
        _, t = env._compute_reward(np.zeros(12))
        self.assertLess(t["posture_hip_sym"], 0.0)


if __name__ == "__main__":
    unittest.main()
