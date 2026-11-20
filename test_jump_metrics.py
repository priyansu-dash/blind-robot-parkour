"""Tests for the Phase-5.1 jump metrics (jump_metrics.py) and their use in eval_terrain.py."""
import math
import unittest

import mujoco
import numpy as np

from a1_parkour_mujoco.config import A1EnvConfig
from a1_parkour_mujoco.env import A1FlatEnv
from jump_metrics import JumpTracker, observe, obstacle_edges, summarize_cell, tracker_for

DT = 0.02
FLAT_FEET = dict(foot_z=[0.02] * 4, foot_contact=[True] * 4, any_contact=True, riser_contact=False)


def step(tr, x, z=0.28, vx=0.6, foot_x=None, **kw):
    args = dict(FLAT_FEET, base_x=x, base_z=z, base_vx=vx,
                foot_x=foot_x if foot_x is not None else [x + 0.18, x + 0.18, x - 0.18, x - 0.18])
    args.update(kw)
    tr.update(**args)


class TestTracker(unittest.TestCase):
    def hurdle(self):
        return JumpTracker("hurdle", [2.4, 2.6], 0.2, 3.2, 2.5, DT)

    def test_approach_speed_is_mean_in_window(self):
        tr = self.hurdle()
        step(tr, 1.0, vx=5.0)                       # outside the window
        for x, v in ((1.70, 0.4), (1.90, 0.8), (2.10, 1.2)):
            step(tr, x, vx=v)
        step(tr, 2.2, vx=9.0)                       # past the window end (edge - 0.25 = 2.15)
        self.assertAlmostEqual(tr.result("success")["approach_speed"], 0.8)

    def test_flight_and_peak(self):
        tr = self.hurdle()
        step(tr, 2.2, z=0.30)
        for i in range(5):                           # 5 airborne steps over the hurdle
            step(tr, 2.3 + 0.05 * i, z=0.45, foot_contact=[False] * 4, any_contact=False)
        step(tr, 2.6, z=0.30)
        for i in range(2):                           # second, shorter flight
            step(tr, 2.7, z=0.35, foot_contact=[False] * 4, any_contact=False)
        r = tr.result("success")
        self.assertAlmostEqual(r["flight_max_s"], 5 * DT)
        self.assertAlmostEqual(r["flight_total_s"], 7 * DT)
        self.assertAlmostEqual(r["peak_over_top"], 0.25)
        self.assertEqual(r["fail_where"], "none")
        self.assertEqual(summarize_cell([r])["flight_rate"], 1.0)
        tr = self.hurdle()
        step(tr, 2.3, foot_contact=[False] * 4, any_contact=False)    # one-step flicker only
        self.assertEqual(summarize_cell([tr.result("success")])["flight_rate"], 0.0)

    def test_flight_not_counted_outside_window(self):
        tr = self.hurdle()
        step(tr, 1.0, foot_contact=[False] * 4, any_contact=False)
        self.assertEqual(tr.result("success")["flight_max_s"], 0.0)

    def test_takeoff_distance_per_pair(self):
        tr = self.hurdle()
        # front feet last touch at 2.30 (0.10 before the 2.40 edge), then pass it in the air
        step(tr, 2.0, foot_x=[2.30, 2.30, 1.90, 1.90])
        step(tr, 2.2, foot_x=[2.50, 2.50, 2.05, 2.05], foot_contact=[False, False, True, True])
        # hind feet last touch at 2.20, then pass
        step(tr, 2.4, foot_x=[2.80, 2.80, 2.20, 2.20], foot_contact=[True, True, True, True])
        step(tr, 2.6, foot_x=[2.90, 2.90, 2.50, 2.50], foot_contact=[True, True, False, False])
        r = tr.result("success")
        self.assertAlmostEqual(r["takeoff_front_m"], 0.10)
        self.assertAlmostEqual(r["takeoff_hind_m"], 0.20)

    def test_edge_touchdowns_count_onsets(self):
        tr = self.hurdle()
        air = [False] * 4
        step(tr, 2.0, foot_x=[2.0] * 4, foot_contact=air)
        step(tr, 2.0, foot_x=[2.43, 2.0, 2.0, 2.0], foot_contact=[True, False, False, False])
        step(tr, 2.0, foot_x=[2.43, 2.0, 2.0, 2.0], foot_contact=[True, False, False, False])  # held
        step(tr, 2.0, foot_x=[2.43, 2.62, 2.0, 2.0], foot_contact=[True, True, False, False])
        self.assertEqual(tr.result("success")["edge_touchdowns"], 2)
        # one-step flicker (off for a single step) is the same touchdown
        step(tr, 2.0, foot_x=[2.43, 2.62, 2.0, 2.0], foot_contact=[False, True, False, False])
        step(tr, 2.0, foot_x=[2.43, 2.62, 2.0, 2.0], foot_contact=[True, True, False, False])
        self.assertEqual(tr.result("success")["edge_touchdowns"], 2)
        # off for two steps, then down again near the edge: a new touchdown
        for c in ([False] * 4, [False] * 4, [True, False, False, False]):
            step(tr, 2.0, foot_x=[2.43, 2.62, 2.0, 2.0], foot_contact=c)
        self.assertEqual(tr.result("success")["edge_touchdowns"], 3)

    def test_failure_classification(self):
        tr = self.hurdle()
        step(tr, 2.0, riser_contact=True)
        step(tr, 2.1, riser_contact=True)            # same contact, one hit
        r = tr.result("timeout")
        self.assertEqual(r["riser_hits"], 1)
        self.assertEqual((r["fail_where"], r["fail_cause"]), ("approach", "riser_hit"))

        tr = self.hurdle()
        step(tr, 2.5)
        self.assertEqual(tr.result("fall")["fail_where"], "obstacle")
        tr = self.hurdle()
        step(tr, 3.0)
        self.assertEqual(tr.result("fall")["fail_where"], "landing")

    def test_gap_fall(self):
        tr = JumpTracker("gap", [2.5, 2.9], 0.0, 3.2, 2.5, DT)
        step(tr, 2.4, foot_x=[2.7, 2.7, 2.2, 2.2], foot_z=[-0.2, 0.02, 0.02, 0.02])
        r = tr.result("fall")
        self.assertEqual((r["fail_where"], r["fail_cause"]), ("obstacle", "gap_fall"))

    def test_flat_has_no_obstacle_metrics(self):
        tr = JumpTracker("flat", [], 0.0, 3.2, 2.5, DT)
        step(tr, 1.9, vx=0.7)
        r = tr.result("success")
        self.assertAlmostEqual(r["approach_speed"], 0.7)
        for k in ("peak_over_top", "flight_max_s", "takeoff_front_m"):
            self.assertTrue(math.isnan(r[k]), k)
        tr.riser_hits = 2
        self.assertEqual(tr.result("timeout")["fail_cause"], "timeout")
        s = summarize_cell([r])
        self.assertIsNone(s["peak_over_top"])
        self.assertIsNone(s["flight_rate"])


class TestWithSimulator(unittest.TestCase):
    def make_env(self):
        cfg = A1EnvConfig()
        cfg.terrain.enabled = True
        return A1FlatEnv(cfg)

    def test_edges_from_geometry(self):
        env = self.make_env()
        t = env._terrain
        t.apply("hurdle", 9)
        self.assertEqual(obstacle_edges(t), ([2.4, 2.6], t.hurdle_h))
        t.apply("gap", 9)
        edges, top = obstacle_edges(t)
        self.assertAlmostEqual(edges[1] - edges[0], 0.40)
        self.assertEqual(top, 0.0)

    def test_observe_standing_and_airborne(self):
        env = self.make_env()
        m, d, t = env.model, env.data, env._terrain
        mujoco.mj_resetData(m, d)
        t.apply("step", 9)
        d.qpos[0], d.qpos[2] = 1.0, 0.40
        for _ in range(1500):
            mujoco.mj_step(m, d)
        o = observe(env)
        self.assertTrue(o["any_contact"])
        self.assertGreaterEqual(sum(o["foot_contact"]), 3)
        d.qpos[2] += 0.5                       # lift the robot clear of the ground
        mujoco.mj_forward(m, d)
        o = observe(env)
        self.assertFalse(o["any_contact"])
        self.assertFalse(any(o["foot_contact"]))

    def test_riser_contact_detected(self):
        env = self.make_env()
        m, d, t = env.model, env.data, env._terrain
        mujoco.mj_resetData(m, d)
        t.apply("step", 9)                     # 20 cm step edge at x = 2.5
        d.qpos[0], d.qpos[2] = 2.30, 0.30      # front feet pressed into the riser
        for _ in range(400):
            d.qvel[0] = 0.5
            mujoco.mj_step(m, d)
            if observe(env)["riser_contact"]:
                break
        self.assertTrue(observe(env)["riser_contact"])

    def test_episode_records(self):
        env = self.make_env()
        env.cfg.terrain.fixed_type, env.cfg.terrain.fixed_level = "hurdle", 3
        np.random.seed(0)
        env.reset()
        tr = tracker_for(env)
        for _ in range(60):
            env.step(np.zeros(12))
            tr.update(**observe(env))
        r = tr.result("timeout")
        self.assertEqual(tr.kind, "hurdle")
        self.assertIn(r["fail_where"], ("approach", "obstacle", "landing", "after"))
        self.assertTrue(all(isinstance(r[k], (int, float)) for k in ("edge_touchdowns", "riser_hits")))


if __name__ == "__main__":
    unittest.main()
