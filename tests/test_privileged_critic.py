"""Segment A: privileged critic (cfg.obs.privileged_critic, train.py --privileged_critic)."""
import glob
import os
import subprocess
import sys
import tempfile
import unittest

import mujoco
import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig, apply_config_dict
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic, widen_input_state_dict
from a1_parkour_mujoco.vec_env import VecA1FlatEnv

BEST = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"


def terrain_cfg(privileged=True):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.terrain.enabled = True
    cfg.obs.privileged_critic = privileged
    return cfg


class TestCriticExtra(unittest.TestCase):
    def test_off_by_default(self):
        env = A1FlatEnv(A1EnvConfig())
        self.assertEqual(env.critic_extra_dim, 0)

    def test_layout_on_hurdle(self):
        cfg = terrain_cfg()
        cfg.terrain.fixed_type, cfg.terrain.fixed_level = "hurdle", 9
        env = A1FlatEnv(cfg)
        np.random.seed(0)
        env.reset()
        e = env.critic_extra()
        self.assertEqual(e.shape, (A1FlatEnv.PRIVILEGED_DIM,))
        np.testing.assert_array_equal(e[0:4], [0, 1, 0, 0])
        self.assertAlmostEqual(e[4], 0.20 / 0.4, places=5)
        self.assertAlmostEqual(e[5], 2.0, places=5)            # base at 0, first edge at 2.4 -> clipped
        self.assertAlmostEqual(e[7], 1.0, places=5)            # level 9 of 10
        self.assertAlmostEqual(e[22], env._motor_kp[0] / cfg.control.stiffness, places=5)
        self.assertEqual(e[23], 0.0)

    def test_contacts_edge_mask_and_velocity(self):
        cfg = terrain_cfg()
        env = A1FlatEnv(cfg)
        m, d, t = env.model, env.data, env._terrain
        mujoco.mj_resetData(m, d)
        t.apply("step", 5)
        d.qpos[0], d.qpos[2] = 1.0, 0.40
        for _ in range(1500):
            mujoco.mj_step(m, d)
        e = env.critic_extra()
        self.assertGreaterEqual(e[12:16].sum(), 3)              # standing: feet in contact
        self.assertEqual(e[16:20].sum(), 0)                     # 1 m from the edge
        # put the front-left foot's x within 5 cm of the step edge (move the whole robot)
        fl = env._ordered_foot_geom_ids[0]
        d.qpos[0] += 2.5 - float(d.geom_xpos[fl][0]) - 0.02
        d.qvel[0] = 0.7
        mujoco.mj_forward(m, d)
        e = env.critic_extra()
        self.assertEqual(e[16], 1.0)
        self.assertAlmostEqual(e[8], 0.7, delta=0.05)           # body-frame forward velocity

    def test_no_random_draws(self):
        env = A1FlatEnv(terrain_cfg())
        np.random.seed(3)
        env.reset()
        state = np.random.get_state()[1].copy(), np.random.get_state()[2]
        env.critic_extra()
        after = np.random.get_state()
        np.testing.assert_array_equal(state[0], after[1])
        self.assertEqual(state[1], after[2])


class TestVecTransport(unittest.TestCase):
    def check(self, vec):
        try:
            obs = vec.reset()
            self.assertEqual(vec.last_critic_extra.shape, (4, A1FlatEnv.PRIVILEGED_DIM))
            done_seen = False
            for _ in range(400):
                obs, rew, done, infos = vec.step(np.random.uniform(-3, 3, size=(4, 12)))
                self.assertEqual(vec.last_critic_extra.shape, (4, A1FlatEnv.PRIVILEGED_DIM))
                for d, info in zip(done, infos):
                    if d:
                        done_seen = True
                        self.assertEqual(info["terminal_critic_extra"].shape, (A1FlatEnv.PRIVILEGED_DIM,))
                if done_seen:
                    break
            self.assertTrue(done_seen, "random actions should make some environment fall")
        finally:
            vec.close()

    def test_in_process(self):
        np.random.seed(1)
        self.check(VecA1FlatEnv(num_envs=4, cfg=terrain_cfg()))

    def test_sharded(self):
        np.random.seed(1)
        self.check(VecA1FlatEnv(num_envs=4, cfg=terrain_cfg(), num_workers=2, seed=5))

    def test_off_gives_none(self):
        vec = VecA1FlatEnv(num_envs=2, cfg=terrain_cfg(privileged=False))
        try:
            vec.reset()
            vec.step(np.zeros((2, 12)))
            self.assertIsNone(vec.last_critic_extra)
            self.assertEqual(vec.critic_extra_dim, 0)
        finally:
            vec.close()


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestWarmStart(unittest.TestCase):
    def test_widened_critic_keeps_value_and_actor(self):
        ckpt = torch.load(BEST, map_location="cpu", weights_only=False)
        old = ActorCritic(184, 12, **{**ckpt["policy_config"], "critic_obs_dim": 0})
        old.load_state_dict(ckpt["actor_critic"])
        new = ActorCritic(184, 12, **{**ckpt["policy_config"], "critic_obs_dim": 184 + A1FlatEnv.PRIVILEGED_DIM})
        new.load_state_dict(widen_input_state_dict(ckpt["actor_critic"], new))
        obs = torch.randn(32, 184)
        extra = torch.randn(32, A1FlatEnv.PRIVILEGED_DIM)
        with torch.no_grad():
            self.assertTrue(torch.equal(old.act_inference(obs), new.act_inference(obs)))
            self.assertTrue(torch.allclose(old.evaluate(obs), new.evaluate(torch.cat([obs, extra], 1)), atol=1e-6))


@unittest.skipUnless(os.path.exists(BEST), "best checkpoint not available")
class TestSmokeTraining(unittest.TestCase):
    """Two PPO updates with the full segment-A recipe, then the checkpoint loads in evaluation."""

    def test_train_and_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, "scripts/train.py", "--waypoints", "--random_routes", "--no_route_curriculum",
                   "--route_level", "1.0", "--height_scan", "--terrain", "--terrain_reward",
                   "--no_stall_terminate", "--swing_per_leg", "--stumble_calf", "--posture_reward",
                   "--posture_v2", "--front_brace", "0.2", "--skill_obs", "--rear_lift_scale", "1.4",
                   "--hind_clearance", "1.0", "--posture_roll", "-20", "--hip_sym", "-4",
                   "--privileged_critic", "--init_from", BEST, "--max_iter", "2", "--num_envs", "4",
                   "--num_workers", "2", "--cmd_range", "0.5", "0.8", "--seed", "1",
                   "--experiment", "smoke", "--log_dir", tmp]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            self.assertEqual(out.returncode, 0, out.stdout[-2000:] + out.stderr[-2000:])
            self.assertIn("critic 184 -> 209", out.stdout)
            path = sorted(glob.glob(os.path.join(tmp, "smoke", "*", "ckpt_000001.pt")))[0]
            ck = torch.load(path, map_location="cpu", weights_only=False)
            self.assertEqual(ck["policy_config"]["critic_obs_dim"], 209)
            self.assertTrue(ck["env_config"]["obs"]["privileged_critic"])
            # Evaluation builds the actor from the saved policy config without the critic inputs.
            cfg = apply_config_dict(A1EnvConfig(), ck["env_config"])
            env = A1FlatEnv(cfg)
            pol = ActorCritic(env.observation_space_dim, env.action_space_dim, **ck["policy_config"])
            pol.load_state_dict(ck["actor_critic"])
            o = env.reset()
            a = pol.act_inference(torch.from_numpy(o).unsqueeze(0))
            self.assertTrue(torch.isfinite(a).all())


if __name__ == "__main__":
    unittest.main()
