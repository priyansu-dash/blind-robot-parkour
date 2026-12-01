"""Phase 3 it2 / Phase 4 integration tools: input widening, std cap, resume counter, gate check."""
import math
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig, apply_config_dict
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic, widen_input_state_dict

CKPT_3200 = "a1_waypoint_v1/20261025_212847/ckpt_003200.pt"


def make_runner(tmp, cfg, num_envs=2, train_cfg=None):
    from a1_parkour_mujoco.runner import OnPolicyRunner
    from a1_parkour_mujoco.vec_env import VecA1FlatEnv
    venv = VecA1FlatEnv(num_envs=num_envs, cfg=cfg)
    return OnPolicyRunner(venv, cfg, train_cfg or TrainConfig(log_dir=tmp), log_dir=tmp), venv


class WidenTests(unittest.TestCase):
    def test_widened_network_computes_old_function(self):
        torch.manual_seed(0)
        old = ActorCritic(47, 12)
        new = ActorCritic(179, 12)
        new.load_state_dict(widen_input_state_dict(old.state_dict(), new))
        obs = torch.randn(64, 47)
        extra = torch.randn(64, 132) * 5.0          # arbitrary scan values must not matter
        wide = torch.cat([obs, extra], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(new.act_inference(wide), old.act_inference(obs))
            torch.testing.assert_close(new.evaluate(wide), old.evaluate(obs))
        torch.testing.assert_close(new.log_std, old.log_std)

    def test_rejects_incompatible(self):
        with self.assertRaises(ValueError):
            widen_input_state_dict(ActorCritic(47, 12, actor_hidden_dims=(64,)).state_dict(),
                                   ActorCritic(179, 12))
        with self.assertRaises(ValueError):                # narrowing is not supported
            widen_input_state_dict(ActorCritic(179, 12).state_dict(), ActorCritic(47, 12))

    def test_policy_ignores_training_only_config(self):
        ActorCritic(47, 12, std_cap_start=0.5, std_cap_end=0.3, std_cap_iters=10)

    @unittest.skipUnless(os.path.exists(CKPT_3200), "iteration-1 checkpoint not present")
    def test_widened_3200_with_scan_reproduces_3200_rollout(self):
        ck = torch.load(CKPT_3200, map_location="cpu", weights_only=True)
        trajectories = []
        for scan in (False, True):
            cfg = apply_config_dict(A1EnvConfig(), ck["env_config"])
            cfg.obs.add_noise = False
            cfg.domain_rand.push_robots = False
            cfg.height_scan.enabled = scan
            env = A1FlatEnv(cfg)
            pol = ActorCritic(env.observation_space_dim, 12, **ck["policy_config"])
            pol.load_state_dict(widen_input_state_dict(ck["actor_critic"], pol))
            pol.eval()
            np.random.seed(123)
            obs = env.reset()
            qpos = []
            for _ in range(150):
                with torch.no_grad():
                    act = pol.act_inference(torch.from_numpy(obs)[None])[0].numpy()
                obs, _, done, _ = env.step(act)
                qpos.append(env.data.qpos.copy())
                if done:
                    break
            self.assertEqual(obs.shape, (179,) if scan else (47,))
            trajectories.append(np.array(qpos))
        np.testing.assert_array_equal(trajectories[0], trajectories[1])


class RunnerToolTests(unittest.TestCase):
    def test_init_from_widens_for_height_scan(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        with tempfile.TemporaryDirectory() as tmp:
            src = ActorCritic(47, 12)
            path = os.path.join(tmp, "src.pt")
            torch.save({"actor_critic": src.state_dict()}, path)
            cfg.height_scan.enabled = True
            runner, venv = make_runner(tmp, cfg)
            self.assertEqual(venv.obs_dim, 179)
            runner.init_weights_from(path)
            w = runner.actor_critic.state_dict()["actor.0.weight"]
            self.assertTrue(torch.equal(w[:, :47], src.state_dict()["actor.0.weight"]))
            self.assertEqual(float(w[:, 47:].abs().sum()), 0.0)
            venv.close()

    def test_std_cap_schedule_and_clamp(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        tc = TrainConfig()
        tc.policy.std_cap_start, tc.policy.std_cap_end, tc.policy.std_cap_iters = 0.8, 0.4, 100
        with tempfile.TemporaryDirectory() as tmp:
            tc.log_dir = tmp
            runner, venv = make_runner(tmp, cfg, train_cfg=tc)
            self.assertAlmostEqual(runner.std_cap(0), 0.8)
            self.assertAlmostEqual(runner.std_cap(50), 0.6)
            self.assertAlmostEqual(runner.std_cap(500), 0.4)
            with torch.no_grad():
                runner.actor_critic.log_std.fill_(math.log(1.3))
            runner._apply_std_cap(100)
            self.assertTrue(torch.allclose(runner.actor_critic.log_std.exp(), torch.tensor(0.4)))
            runner._apply_std_cap(0)                     # a cap never raises the std
            self.assertTrue(torch.allclose(runner.actor_critic.log_std.exp(), torch.tensor(0.4)))
            venv.close()

    def test_std_cap_disabled_by_default(self):
        cfg = A1EnvConfig()
        with tempfile.TemporaryDirectory() as tmp:
            runner, venv = make_runner(tmp, cfg)
            self.assertEqual(runner.std_cap(10), 0.0)
            before = runner.actor_critic.log_std.detach().clone()
            runner._apply_std_cap(10)
            self.assertTrue(torch.equal(before, runner.actor_critic.log_std.detach()))
            venv.close()

    def test_resume_restores_run_update_counter(self):
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.waypoint.route.enabled = True
        cfg.waypoint.route.schedule = "linear"
        with tempfile.TemporaryDirectory() as tmp:
            runner, venv = make_runner(tmp, cfg)
            runner.route_updates = 37
            runner.save_checkpoint(36)
            path = os.path.join(runner.log_dir, "ckpt_000036.pt")
            runner2, _ = make_runner(tmp, cfg)
            runner2.load_checkpoint(path)
            self.assertEqual(runner2.route_updates, 37)
            ck = torch.load(path, weights_only=True)            # legacy checkpoint: no counter
            del ck["route_updates"]
            legacy = os.path.join(tmp, "legacy.pt")
            torch.save(ck, legacy)
            runner2.load_checkpoint(legacy)
            self.assertEqual(runner2.route_updates, 37)          # iteration 36 + 1
            venv.close()


class TrainArgsTests(unittest.TestCase):
    def test_new_flags_parse(self):
        import train
        argv = ["train.py", "--waypoints", "--height_scan", "--cmd_range", "0.8", "0.5",
                "--std_cap", "0.8", "0.4", "1000", "--save_interval", "100"]
        with mock.patch.object(sys, "argv", argv):
            args = train.get_args()
        self.assertTrue(args.height_scan)
        self.assertEqual(args.cmd_range, [0.8, 0.5])
        self.assertEqual(args.std_cap, [0.8, 0.4, 1000.0])
        self.assertEqual(args.save_interval, 100)


class GateTests(unittest.TestCase):
    def rows(self, fam, n, succ, falls=0):
        out = [dict(family=fam, terminal="success") for _ in range(succ)]
        out += [dict(family=fam, terminal="fall") for _ in range(falls)]
        out += [dict(family=fam, terminal="timeout") for _ in range(n - succ - falls)]
        return out

    def test_gate_logic(self):
        from check_gate import check
        others = self.rows("gentle", 100, 92) + self.rows("bearing", 100, 92)
        rows = self.rows("original", 100, 96) + self.rows("wide", 100, 92, 1) + self.rows("random", 100, 90) + others
        results, _ = check(rows)
        self.assertTrue(all(v == "PASS" for *_, v in results), results)
        rows = self.rows("original", 100, 96) + self.rows("wide", 100, 70) + self.rows("random", 100, 99) + others
        verdicts = {name: v for name, _, _, v in check(rows)[0]}
        self.assertEqual(verdicts["family 'wide' completion >= 0.80"], "FAIL")
        small = self.rows("original", 20, 20) + self.rows("wide", 20, 20)
        verdicts = {name: v for name, _, _, v in check(small)[0]}
        self.assertEqual(verdicts["original completion >= 0.95 (n >= 100)"], "INSUFFICIENT-N")

    def test_missing_family_fails_the_gate(self):
        from check_gate import check
        rows = self.rows("original", 100, 100) + self.rows("wide", 100, 100) + self.rows("random", 100, 100)
        verdicts = {name: v for name, _, _, v in check(rows)[0]}
        self.assertEqual(verdicts["family 'gentle' evaluated"], "FAIL")
        self.assertEqual(verdicts["family 'bearing' evaluated"], "FAIL")

    def test_unmatched_label_is_an_error(self):
        import check_gate
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "episodes.csv"), "w") as f:
                f.write("label,family,terminal,seed\nrun/ckpt_1,original,success,1\n")
            with mock.patch.object(sys, "argv", ["check_gate.py", tmp, "--label", "typo"]):
                with self.assertRaises(SystemExit) as caught:
                    check_gate.main()
        self.assertEqual(caught.exception.code, 2)


class EvalSpecTests(unittest.TestCase):
    def save_ckpt(self, tmp, cmd_range):
        import dataclasses
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.command.lin_vel_x_range = cmd_range
        path = os.path.join(tmp, "c.pt")
        torch.save({"env_config": dataclasses.asdict(cfg)}, path)
        return path

    def test_trained_command_range_does_not_leak_into_evaluation(self):
        from eval_waypoint_iter2 import _load, STANDARD_CMD_RANGE
        with tempfile.TemporaryDirectory() as tmp:
            path = self.save_ckpt(tmp, (0.5, 0.8))
            self.assertEqual(_load(path)[1].command.lin_vel_x_range, STANDARD_CMD_RANGE)
            self.assertEqual(_load(path, [0.5, 0.8])[1].command.lin_vel_x_range, (0.5, 0.8))

    def test_noise_and_pushes_only_on_request(self):
        from eval_waypoint_iter2 import _load
        with tempfile.TemporaryDirectory() as tmp:
            path = self.save_ckpt(tmp, (0.4, 0.8))
            cfg = _load(path)[1]
            self.assertFalse(cfg.obs.add_noise or cfg.domain_rand.push_robots)
            cfg = _load(path, noise_push=True)[1]
            self.assertTrue(cfg.obs.add_noise and cfg.domain_rand.push_robots)

    def test_noisy_run_replays_the_noise_free_commands(self):
        from eval_waypoint_iter2 import IsolatedCommands
        sequences = []
        for noisy in (False, True):
            cfg = A1EnvConfig()
            cfg.waypoint.enabled = True
            cfg.command.resampling_time = 0.1
            cfg.obs.add_noise = noisy
            cfg.domain_rand.push_robots = noisy
            cfg.domain_rand.push_interval_s = 0.1
            env = A1FlatEnv(cfg)
            commands = IsolatedCommands(env) if noisy else None
            sequence = []
            for seed in (1, 2):                     # the private stream must restart every episode
                np.random.seed(seed)
                if commands:
                    commands.new_episode()
                env.reset()
                sequence.append(env._cmd_vel_x)
                for _ in range(25):
                    env.step(np.zeros(12))
                    sequence.append(env._cmd_vel_x)
            sequences.append(sequence)
        self.assertEqual(sequences[0], sequences[1])
        self.assertGreater(len(set(sequences[0])), 5)

    def test_labels_stay_unique_across_runs_of_one_experiment(self):
        from eval_waypoint_iter2 import checkpoint_labels
        a = "logs/exp/20261107_204354/ckpt_000200.pt"
        b = "logs/exp/20261110_101010/ckpt_000200.pt"
        c = "logs/exp/20261110_101010/ckpt_000400.pt"
        labels = checkpoint_labels([a, b, c])
        self.assertEqual(len(set(labels.values())), 3)
        self.assertEqual(labels[c], "exp/ckpt_000400")      # short form when there is no clash


if __name__ == "__main__":
    unittest.main()


class TestFlatSkillPad(unittest.TestCase):
    """The route suite pads a skill-input policy with the constant flat-ground skill vector."""

    def test_pad_matches_env_on_flat_terrain(self):
        from eval_waypoint_iter2 import SKILL_WALK
        cfg = A1EnvConfig()
        cfg.waypoint.enabled = True
        cfg.terrain.enabled = True
        cfg.terrain.skill_obs = True
        cfg.terrain.fixed_type = "flat"
        env = A1FlatEnv(cfg)
        np.random.seed(0)
        obs = env.reset()
        for _ in range(20):
            np.testing.assert_array_equal(obs[-5:], SKILL_WALK)
            obs, _, done, _ = env.step(np.zeros(12))
            if done:
                break
        env.close()

    def test_pad_selection(self):
        from eval_waypoint_iter2 import flat_skill_pad
        cfg = A1EnvConfig()
        ck = lambda n: {"actor_critic": {"actor.0.weight": torch.zeros(4, n)}}
        self.assertIsNone(flat_skill_pad(ck(179), cfg, 179))
        cfg.terrain.skill_obs = True
        np.testing.assert_array_equal(flat_skill_pad(ck(184), cfg, 179), [1, 0, 0, 0, 0])
        with self.assertRaises(RuntimeError):
            flat_skill_pad(ck(190), cfg, 179)
