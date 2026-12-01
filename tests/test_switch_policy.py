"""Skill switch: per-row selection by the jump flag, spec files, and evaluator integration."""
import json
import os
import tempfile
import unittest

import torch

from a1_parkour_mujoco.switch_policy import SwitchPolicy, build_policy, is_switch, resolve_checkpoint

A = "logs/a1_A1_priv_s42/20261120_192136/ckpt_000400.pt"
B = "logs/a1_hind_L4_s44/20261112_230711/ckpt_000650.pt"


@unittest.skipUnless(os.path.exists(A) and os.path.exists(B), "checkpoints not available")
class TestSwitch(unittest.TestCase):
    def spec(self, tmp):
        path = os.path.join(tmp, "x.switch.json")
        with open(path, "w") as f:
            json.dump({"default": A, "gap": B}, f)
        return path

    def test_resolve_and_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.spec(tmp)
            self.assertTrue(is_switch(path))
            self.assertEqual(resolve_checkpoint(path), A)
            self.assertEqual(resolve_checkpoint(A), A)
            self.assertIsInstance(build_policy(path, 184, 12), SwitchPolicy)
            self.assertNotIsInstance(build_policy(A, 184, 12), SwitchPolicy)

    def test_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = build_policy(self.spec(tmp), 184, 12)
        obs = torch.randn(4, 184)
        obs[:, -5:-2] = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]], dtype=torch.float32)
        out = p.act_inference(obs)
        for i in range(4):
            ref = (p.gap if obs[i, -3] > 0.5 else p.default).act_inference(obs[i:i + 1])[0]
            self.assertTrue(torch.allclose(out[i], ref))


@unittest.skipUnless(os.path.exists(A) and os.path.exists(B), "checkpoints not available")
class TestMinSize(unittest.TestCase):
    def test_size_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "y.switch.json")
            with open(path, "w") as f:
                json.dump({"default": A, "gap": B, "gap_min_size": 0.2}, f)
            p = build_policy(path, 184, 12)
        obs = torch.randn(2, 184)
        obs[:, -5:] = torch.tensor([[0, 0, 1, 0.3, 0.1 / 0.4], [0, 0, 1, 0.3, 0.3 / 0.4]], dtype=torch.float32)
        out = p.act_inference(obs)
        self.assertTrue(torch.allclose(out[0], p.default.act_inference(obs[:1])[0]))   # 10 cm gap: default
        self.assertTrue(torch.allclose(out[1], p.gap.act_inference(obs[1:])[0]))       # 30 cm gap: gap policy


if __name__ == "__main__":
    unittest.main()
