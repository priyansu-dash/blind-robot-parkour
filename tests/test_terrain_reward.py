"""Tests for the Phase 5 terrain reward (terrain.shaping, train.py --terrain_reward).

    python -m unittest discover -s tests -t . -v
"""
import copy
import random
import unittest

import numpy as np

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv


def make_cfg(kind, level, shaping=True, stall=True):
    cfg = A1EnvConfig()
    cfg.waypoint.enabled = True
    cfg.height_scan.enabled = True
    cfg.reward.collision_foot_exclusion_radius = 0.03
    cfg.command.lin_vel_x_range = (0.5, 0.8)
    t = cfg.terrain
    t.enabled = True
    t.fixed_type, t.fixed_level, t.curriculum = kind, level, False
    t.shaping, t.stall_terminate = shaping, stall
    cfg.obs.add_noise = False
    cfg.domain_rand.push_robots = False
    return cfg


def run(cfg, seed=0, steps=None, action=None, start_x=None):
    """Zero-residual CPG gait; returns (env, per-step infos, rewards). start_x moves the robot
    along the course after reset (the CPG gait alone drifts off heading before x = 1.5 m)."""
    import mujoco
    random.seed(seed); np.random.seed(seed)
    env = A1FlatEnv(copy.deepcopy(cfg))
    env.reset()
    if start_x is not None:
        env.data.qpos[0] = start_x
        mujoco.mj_forward(env.model, env.data)
    infos, rewards = [], []
    for _ in range(steps or env.max_steps):
        _, r, done, info = env.step(np.zeros(12) if action is None else action)
        infos.append(info); rewards.append(r)
        if done:
            break
    return env, infos, rewards


class TerrainRewardOff(unittest.TestCase):
    def test_off_is_identical_to_unshaped(self):
        """shaping=False must replay the Phase 5 baseline exactly (rewards, trajectory, outcome)."""
        for kind in ("hurdle", "gap"):
            base = make_cfg(kind, 3, shaping=False)
            _, i0, r0 = run(base, seed=7, steps=400)
            ref = copy.deepcopy(base)
            ref.terrain.cross_bonus = 99.0            # must have no effect when off
            ref.terrain.zone_orientation_scale = 5.0
            _, i1, r1 = run(ref, seed=7, steps=400)
            self.assertEqual(r0, r1)
            self.assertEqual([i["fell"] for i in i0], [i["fell"] for i in i1])
            self.assertTrue(all(i["reward_breakdown"]["feet_stumble"] == 0.0 for i in i0))
            self.assertFalse(any(i["stalled"] for i in i0))

    def test_flat_episode_unaffected(self):
        """On a flat episode the shaped and unshaped environments give identical rewards."""
        _, _, r0 = run(make_cfg("flat", 0, shaping=False), seed=3, steps=300)
        _, _, r1 = run(make_cfg("flat", 0, shaping=True), seed=3, steps=300)
        self.assertEqual(r0, r1)


class StallTermination(unittest.TestCase):
    def test_stuck_at_hurdle_terminates(self):
        """The CPG gait gets stuck at a 20 cm hurdle; with the stall rule the episode ends early
        as a stall (penalized like a fall), without it the episode runs on."""
        _, infos, rewards = run(make_cfg("hurdle", 9, stall=True), seed=1, start_x=2.0)
        last = infos[-1]
        self.assertTrue(last["stalled"], "expected a stall termination")
        self.assertFalse(last["timeout"])
        self.assertEqual(last["reward_breakdown"].get("stall"), -10.0)
        self.assertLess(len(infos), 1000)
        _, infos2, _ = run(make_cfg("hurdle", 9, stall=False), seed=1, steps=len(infos) + 50, start_x=2.0)
        self.assertFalse(any(i["stalled"] for i in infos2))

    def test_no_stall_while_walking(self):
        """Steady walking on the approach never trips the stall rule."""
        _, infos, _ = run(make_cfg("step", 0), seed=2, steps=100)   # 2 s, still before the step
        self.assertFalse(any(i["stalled"] for i in infos))

    def test_no_stall_after_crossing(self):
        env = A1FlatEnv(make_cfg("hurdle", 9))
        np.random.seed(0); env.reset()
        env.data.qpos[0] = 3.4          # already past the landing point
        import mujoco; mujoco.mj_forward(env.model, env.data)
        for _ in range(200):           # standing still past the landing point is not a stall
            _, _, done, info = env.step(np.zeros(12) - 0.0)
            self.assertFalse(info["stalled"])
            if done:
                break


class CrossBonusAndZone(unittest.TestCase):
    def test_cross_bonus_paid_once(self):
        import mujoco
        env = A1FlatEnv(make_cfg("step", 0))
        np.random.seed(0); env.reset()
        env.data.qpos[0] = 3.21; env.data.qpos[2] += 0.02   # on top of the 2 cm step, past landing
        mujoco.mj_forward(env.model, env.data)
        paid = 0
        for _ in range(50):
            _, _, done, info = env.step(np.zeros(12))
            paid += int("cross_bonus" in info["reward_breakdown"])
            if done:
                break
        self.assertEqual(paid, 1)

    def test_orientation_zeroed_in_zone_only(self):
        import mujoco
        env = A1FlatEnv(make_cfg("hurdle", 0))
        for x, expect_zero in ((1.0, False), (2.3, True)):
            np.random.seed(0); env.reset()
            env.data.qpos[0] = x
            env.data.qpos[3:7] = (np.cos(0.1), np.sin(0.1), 0.0, 0.0)   # 0.2 rad roll
            mujoco.mj_forward(env.model, env.data)
            _, _, _, info = env.step(np.zeros(12))
            o = info["reward_breakdown"]["orientation"]
            if expect_zero:
                self.assertEqual(o, 0.0)
            else:
                self.assertLess(o, 0.0)


class FeetStumble(unittest.TestCase):
    def test_stumble_fires_on_hurdle_face_not_on_flat(self):
        # flat episodes never compute the term; hurdle episodes do
        _, infos, _ = run(make_cfg("hurdle", 9, stall=False), seed=1, steps=400, start_x=2.0)
        stumbles = sum(i["reward_breakdown"]["feet_stumble"] < 0 for i in infos)
        self.assertGreater(stumbles, 0, "walking into a 20 cm hurdle must register stumbles")
        _, flat, _ = run(make_cfg("flat", 0, stall=False), seed=1, steps=400, start_x=2.0)
        self.assertEqual(sum(i["reward_breakdown"]["feet_stumble"] < 0 for i in flat), 0)


class SwingBoostAndStallPenalty(unittest.TestCase):
    def test_swing_lift_only_near_obstacle(self):
        import mujoco
        cfg = make_cfg("hurdle", 9); cfg.terrain.swing_boost = True
        env = A1FlatEnv(cfg); np.random.seed(0); env.reset()
        self.assertEqual(env._swing_lift(), 0.0)                 # x = 0: far from the hurdle
        env.data.qpos[0] = 2.0; mujoco.mj_forward(env.model, env.data)
        self.assertAlmostEqual(env._swing_lift(), 0.25 + 0.6)    # 20 cm hurdle: full gain
        off = A1FlatEnv(make_cfg("hurdle", 9)); np.random.seed(0); off.reset()
        off.data.qpos[0] = 2.0; mujoco.mj_forward(off.model, off.data)
        self.assertEqual(off._swing_lift(), 0.0)                 # flag off: unchanged gait
        flat = make_cfg("flat", 0); flat.terrain.swing_boost = True
        f = A1FlatEnv(flat); np.random.seed(0); f.reset()
        f.data.qpos[0] = 2.0; mujoco.mj_forward(f.model, f.data)
        self.assertEqual(f._swing_lift(), 0.0)                   # flat episodes: unchanged gait

    def test_stall_penalty_without_termination(self):
        cfg = make_cfg("hurdle", 9, stall=False); cfg.terrain.stall_penalty = 1.0
        _, infos, _ = run(cfg, seed=1, steps=400, start_x=2.0)
        pen = [i["reward_breakdown"].get("stall", 0.0) for i in infos]
        self.assertFalse(any(i["stalled"] for i in infos))
        self.assertTrue(any(abs(p + 0.02) < 1e-12 for p in pen), "penalty -1.0/s * 0.02 s expected")


if __name__ == "__main__":
    unittest.main()
