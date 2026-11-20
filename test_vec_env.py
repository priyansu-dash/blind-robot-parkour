"""Tests for the multi-worker (sharded) vectorized environment."""
import unittest

import numpy as np

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.vec_env import VecA1FlatEnv


def rollout(num_envs, num_workers, seed, steps=30):
    env = VecA1FlatEnv(num_envs=num_envs, cfg=A1EnvConfig(), num_workers=num_workers, seed=seed)
    try:
        out = [env.reset()]
        rng = np.random.default_rng(0)
        for _ in range(steps):
            obs, rew, done, infos = env.step(rng.normal(size=(num_envs, env.action_dim)) * 0.3)
            assert obs.shape == (num_envs, env.obs_dim) and rew.shape == (num_envs,)
            assert done.shape == (num_envs,) and len(infos) == num_envs
            out.append(obs)
        env.set_command_range(0.5, 0.8)
        env.set_route_level(0.5)
        return np.stack(out)
    finally:
        env.close()


class ShardedVecEnvTest(unittest.TestCase):
    def test_same_seed_is_reproducible(self):
        a = rollout(7, 3, seed=5)
        b = rollout(7, 3, seed=5)
        np.testing.assert_array_equal(a, b)

    def test_different_seed_differs(self):
        self.assertFalse(np.array_equal(rollout(4, 2, seed=5), rollout(4, 2, seed=6)))

    def test_one_env_per_worker_matches_serial_env_seeded_alike(self):
        # Worker k is seeded with seed*1000+k; a single in-process env seeded the same way
        # must produce the same trajectory as the first worker's env.
        import a1_parkour_mujoco.env as env_mod
        np.random.seed(5 * 1000 + 0)
        e = env_mod.A1FlatEnv(cfg=A1EnvConfig())
        obs = [e.reset()]
        rng = np.random.default_rng(0)
        for _ in range(30):
            a = rng.normal(size=(2, e.action_space_dim)) * 0.3
            o, r, d, _ = e.step(a[0])
            if d:
                o = e.reset()
            obs.append(o)
        e.close()
        sharded = rollout(2, 2, seed=5)
        np.testing.assert_allclose(np.stack(obs), sharded[:, 0], rtol=0, atol=0)

    def test_more_workers_than_envs_is_clamped(self):
        env = VecA1FlatEnv(num_envs=2, cfg=A1EnvConfig(), num_workers=8, seed=1)
        try:
            self.assertEqual(env.num_workers, 2)
            self.assertEqual(env.reset().shape[0], 2)
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
