"""Hind-leg contact penalty (terrain.hind_contact) and the gap anchor (PPO anchor loss)."""
import copy
import unittest

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig, apply_config_dict
from a1_parkour_mujoco.env import A1FlatEnv

CK = "logs/a1_H2_stumble_clear/20261123_150152/ckpt_002500.pt"


def make_env(kind, level, hind=0.0):
    ck = torch.load(CK, map_location="cpu", weights_only=True)
    cfg = apply_config_dict(A1EnvConfig(), ck["env_config"])
    cfg.waypoint.route.enabled = False
    t = cfg.terrain
    t.fixed_type, t.fixed_level, t.curriculum, t.stall_terminate = kind, level, False, False
    t.hind_contact = hind
    cfg.waypoint.points = tuple(map(tuple, t.goals))
    return A1FlatEnv(copy.deepcopy(cfg))


def roll(env, steps=300, seed=0):
    from a1_parkour_mujoco.switch_policy import build_policy
    pol = build_policy(CK, env.observation_space_dim, env.action_space_dim)
    np.random.seed(seed); torch.manual_seed(seed)
    obs = env.reset()
    out = []
    for _ in range(steps):
        with torch.no_grad():
            a = pol.act_inference(torch.from_numpy(obs).float()[None])[0].numpy()
        obs, r, done, info = env.step(a)
        out.append((r, dict(env._last_rew_dict) if hasattr(env, "_last_rew_dict") else None,
                    env._hind_face_contacts()))
        if done:
            break
    return out


class TestHindContact(unittest.TestCase):
    def test_default_off(self):
        self.assertEqual(A1EnvConfig().terrain.hind_contact, 0.0)

    def test_off_is_unchanged(self):
        a = roll(make_env("step", 9, 0.0))
        b = roll(make_env("step", 9, 0.0))
        self.assertEqual([x[0] for x in a], [x[0] for x in b])

    def test_penalty_matches_contacts(self):
        """Same seed with and without the term: rewards differ by w * contacts * dt exactly."""
        e0, e1 = make_env("step", 9, 0.0), make_env("step", 9, -2.0)
        a, b = roll(e0), roll(e1)
        n = min(len(a), len(b))
        hits = sum(x[2] for x in a[:n])
        self.assertGreater(hits, 0, "the policy touches the 20 cm riser on this seed")
        for (ra, _, ca), (rb, _, cb) in zip(a[:n], b[:n]):
            self.assertEqual(ca, cb)
            self.assertAlmostEqual(rb - ra, -2.0 * cb * e1.policy_dt, places=6)

    def test_not_on_gaps(self):
        a, b = roll(make_env("gap", 9, 0.0)), roll(make_env("gap", 9, -2.0))
        self.assertEqual([x[0] for x in a], [x[0] for x in b])


class TestAnchor(unittest.TestCase):
    def test_anchor_zero_at_reference_and_masked(self):
        from a1_parkour_mujoco.policy import ActorCritic
        from a1_parkour_mujoco.switch_policy import JUMP_INDEX
        torch.manual_seed(0)
        pol = ActorCritic(184, 12)
        ref = copy.deepcopy(pol)
        obs = torch.randn(64, 184)
        obs[:, JUMP_INDEX] = 0.0
        obs[:10, JUMP_INDEX] = 1.0
        mask = obs[:, JUMP_INDEX] > 0.5
        self.assertEqual(int(mask.sum()), 10)
        pol.act(obs)
        loss0 = (pol.action_mean[mask] - ref.act_inference(obs[mask])).pow(2).sum(-1).mean()
        self.assertLess(float(loss0), 1e-10)
        with torch.no_grad():
            pol.actor[0].weight.add_(0.05)
        pol.act(obs)
        loss1 = (pol.action_mean[mask] - ref.act_inference(obs[mask])).pow(2).sum(-1).mean()
        self.assertGreater(float(loss1), 1e-4)


if __name__ == "__main__":
    unittest.main()
