#!/usr/bin/env python3
"""
test_audit_fixes.py
───────────────────
Regression unit tests verifying all audit fixes:
1. GAE mask and returns computation (audit 3-step test case & episode boundary).
2. PPO ratio is exactly 1.0 before optimization (pre-action obs & unclipped Gaussian).
3. Action history in observation is updated after step (no 1-step stale action).
4. Continuous gait phase and observation clock synchronization without phase jump.
5. Timeout bootstrapping uses terminal value and doesn't bootstrap on physical falls.
"""
import os as _os, sys as _sys; _sys.path[:0] = [_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))] * 1 + [_os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'scripts')]

import math
import numpy as np
import torch

from a1_parkour_mujoco.config import A1EnvConfig, TrainConfig
from a1_parkour_mujoco.env import A1FlatEnv
from a1_parkour_mujoco.policy import ActorCritic
from a1_parkour_mujoco.ppo import PPO
from a1_parkour_mujoco.storage import RolloutStorage
from a1_parkour_mujoco.vec_env import VecA1FlatEnv
from a1_parkour_mujoco.runner import OnPolicyRunner


def test_gae_mask():
    print("[TEST 1] Testing GAE masking on episode boundaries...")
    # Audit reproduced case: rewards [1, 10, 100], dones [True, False, False], values [0, 0, 0], gamma=1, lam=1
    num_steps = 3
    num_envs = 1
    storage = RolloutStorage(num_envs=num_envs, num_steps=num_steps, obs_dim=4, action_dim=2, device="cpu")
    storage.rewards = torch.tensor([[1.0], [10.0], [100.0]])
    storage.dones = torch.tensor([[True], [False], [False]])
    storage.values = torch.zeros(3, 1)

    last_value = torch.zeros(1)
    storage.compute_returns(last_value=last_value, gamma=1.0, lam=1.0)

    # Correct returns: [1.0, 110.0, 100.0]
    # Broken returns were: [111.0, 110.0, 100.0]
    expected = torch.tensor([[1.0], [110.0], [100.0]])
    diff = torch.abs(storage.returns - expected).max().item()
    assert diff < 1e-5, f"GAE return mismatch! Got {storage.returns.squeeze().tolist()}, expected {expected.squeeze().tolist()}"
    print(f"  [PASS] GAE returns match exact expected: {storage.returns.squeeze().tolist()}")


def test_action_history_freshness():
    print("[TEST 2] Testing action history freshness in observation...")
    env_cfg = A1EnvConfig()
    env_cfg.obs.add_noise = False
    env = A1FlatEnv(cfg=env_cfg)
    obs0 = env.reset()

    # Initial last_act in obs should be all zeros (indices 30:42)
    assert np.allclose(obs0[30:42], 0.0), f"Initial last_act not zero: {obs0[30:42]}"

    # Execute a distinct action
    test_action = np.ones(12) * 0.123
    obs1, rew, done, info = env.step(test_action)

    # In obs1, last_act (indices 30:42) MUST be test_action (0.123), NOT 0.0!
    # (Previously it was 0.0 due to stale _last_action update)
    diff = np.abs(obs1[30:42] - 0.123).max()
    assert diff < 1e-5, f"Observation last_action is stale! Expected 0.123, got {obs1[30:42]}"
    print(f"  [PASS] Observation correctly contains fresh action: {obs1[30:33]}...")
    env.close()


def test_gait_phase_sync_and_continuity():
    print("[TEST 3] Testing gait phase synchronization and continuity on command change...")
    env_cfg = A1EnvConfig()
    env_cfg.obs.add_noise = False
    env = A1FlatEnv(cfg=env_cfg)
    env.reset()

    # Run for 10 steps
    for _ in range(10):
        obs, _, _, _ = env.step(np.zeros(12))

    # Check clock in obs matches env._phase
    sin_clock = obs[43]
    cos_clock = obs[44]
    expected_sin = math.sin(2.0 * math.pi * env._phase)
    expected_cos = math.cos(2.0 * math.pi * env._phase)
    assert abs(sin_clock - expected_sin) < 1e-4, f"Clock sin mismatch: {sin_clock} vs {expected_sin}"
    assert abs(cos_clock - expected_cos) < 1e-4, f"Clock cos mismatch: {cos_clock} vs {expected_cos}"
    print(f"  [PASS] Gait clock in observation is perfectly synchronized with env._phase")

    # Now change command speed dramatically (e.g. 0.5 -> 2.0 m/s) and step
    phase_before = env._phase
    env.set_command_range(2.0, 2.0)
    env._cmd_vel_x = 2.0
    env.step(np.zeros(12))
    phase_after = env._phase

    # The phase must advance continuously by freq * policy_dt without jumping
    expected_step = (env._effective_freq * env.policy_dt)
    actual_step = (phase_after - phase_before) % 1.0
    assert abs(actual_step - expected_step) < 1e-4, f"Phase jump detected on command change! Step: {actual_step} vs expected {expected_step}"
    print(f"  [PASS] Phase advances smoothly on velocity command jump: d_phase = {actual_step:.4f}")
    env.close()


def test_ppo_likelihood_ratio_unity():
    print("[TEST 4] Testing PPO likelihood ratio is identically 1.0 on un-updated policy...")
    env_cfg = A1EnvConfig()
    env_cfg.obs.add_noise = False
    train_cfg = TrainConfig()
    train_cfg.ppo.num_steps_per_env = 8
    train_cfg.ppo.num_learning_epochs = 1
    train_cfg.ppo.num_mini_batches = 2

    vec_env = VecA1FlatEnv(num_envs=4, cfg=env_cfg, in_process=True)
    runner = OnPolicyRunner(env=vec_env, train_cfg=train_cfg, env_cfg=env_cfg, device="cpu")

    obs = torch.tensor(vec_env.reset(), dtype=torch.float32)

    # Collect 1 rollout
    for _ in range(train_cfg.ppo.num_steps_per_env):
        actions = runner.ppo.act(obs, obs)
        obs_np, rew_np, done_np, infos = vec_env.step(actions.cpu().numpy())
        obs_next = torch.tensor(obs_np, dtype=torch.float32)
        rew = torch.tensor(rew_np, dtype=torch.float32)
        done = torch.tensor(done_np, dtype=torch.bool)
        timeout = torch.tensor([info.get("timeout", False) for info in infos], dtype=torch.bool)
        runner.ppo.record_transition(obs, rew, done, timeout)
        obs = obs_next

    # Check the importance sampling ratio before any gradient updates
    for batch in runner.ppo.storage.mini_batch_generator(train_cfg.ppo.num_mini_batches, 1):
        obs_b, _, actions_b, _, _, _, old_log_probs_b, _, _, _, _ = batch
        runner.actor_critic.act(obs_b)
        new_log_probs = runner.actor_critic.get_actions_log_prob(actions_b)
        ratio = torch.exp(new_log_probs - old_log_probs_b)
        max_ratio_err = torch.abs(ratio - 1.0).max().item()
        assert max_ratio_err < 1e-5, f"PPO ratio is not 1.0! Max error: {max_ratio_err}"

    print(f"  [PASS] PPO likelihood ratio r_t(theta) == 1.000000 across all minibatches (max dev = {max_ratio_err:.2e})")
    vec_env.close()


def test_observation_noise_scale():
    print("[TEST 5] Testing observation noise scaling...")
    env_cfg = A1EnvConfig()
    env_cfg.obs.add_noise = True
    env_cfg.obs.noise_level = 1.0
    env = A1FlatEnv(cfg=env_cfg)

    # Generate 100 observations to measure empirical std on dof_vel (indices 18:30)
    obs_list = []
    for _ in range(100):
        obs = env._compute_obs()
        obs_list.append(obs[18:30])

    obs_arr = np.array(obs_list)
    measured_std = np.std(obs_arr, axis=0).mean()
    # dof_vel_noise is 1.5 rad/s, scaled by dof_vel_scale (0.05) -> expected noise std ~ 0.075
    # (Previously it was 1.5 in obs units, which was 20x too large!)
    print(f"  Measured dof_vel noise std in observation units: {measured_std:.4f} (expected ~0.075)")
    assert measured_std < 0.20, f"Observation noise is too large! Got {measured_std}, expected ~0.075"
    print("  [PASS] Observation noise correctly scaled to physical units")
    env.close()


def test_remaining_audit_paths():
    print("[TEST 6] Command transitions, heading penalty, timeout values, CPG helper...")
    from simulate import cpg_trot_action
    cfg = A1EnvConfig()
    cfg.obs.add_noise = False
    cfg.command.lin_vel_x_range = (0.5, 0.5)
    cfg.domain_rand.push_robots = False
    env = A1FlatEnv(cfg)
    try:
        assert cpg_trot_action(0., env=env).shape == (12,)
        env._command_countdown = 1
        env.cfg.command.lin_vel_x_range = (1.5, 1.5)
        obs, _, _, info = env.step(np.zeros(12))
        assert info["cmd_vel_x"] == 0.5 and info["next_cmd_vel_x"] == 1.5
        assert np.isclose(obs[42], 3.)
        assert np.isclose(info["tracking_error"], abs(info["fwd_vel"] - 0.5))
        env.data.qpos[3:7] = [math.cos(1.), 0., 0., math.sin(1.)]
        _, _, done, info = env.step(np.zeros(12))
        assert done and info["yaw_fail"] and not info["timeout"]
        assert info["reward_breakdown"]["termination"] == -10.
    finally:
        env.close()
    ppo = PPO(ActorCritic(2, 1, actor_hidden_dims=(4,), critic_hidden_dims=(4,)), gamma=0.9)
    ppo.init_storage(2, 1, 2, 1)
    obs = torch.zeros(2, 2)
    ppo.act(obs, obs)
    ppo.record_transition(obs, torch.ones(2), torch.ones(2, dtype=torch.bool),
                          torch.tensor([True, False]), torch.tensor([7., 99.]))
    assert torch.allclose(ppo.storage.rewards[0], torch.tensor([7.3, 1.]))
    print("  [PASS] Boundary command, heading failure, and timeout checks")


def test_spawn_configuration_and_terminal_obs():
    print("[TEST 7] Spawn workers preserve custom configuration and terminal observations...")
    cfg = A1EnvConfig()
    cfg.obs.add_noise = False
    cfg.command.lin_vel_x_range = (1.23, 1.23)
    cfg.env.episode_length_s = cfg.policy_dt
    cfg.domain_rand.push_robots = False
    vec = VecA1FlatEnv(1, cfg, in_process=False)
    try:
        conn = vec._parent_conns[0]
        conn.send(("reset", None))
        assert conn.poll(30), "Worker failed to respond to reset"
        obs = conn.recv()
        assert np.isclose(obs[42], 2.46)
        conn.send(("step", np.zeros(12)))
        assert conn.poll(30), "Worker failed to respond to step"
        obs, _, done, info = conn.recv()
        assert done and info["timeout"]
        assert info["terminal_observation"].shape == (46,)
        assert np.allclose(obs[30:42], 0.)
    finally:
        vec.close()
    assert all(not process.is_alive() for process in vec._processes)
    print("  [PASS] Spawn reset, custom command, timeout, auto-reset, and shutdown")


if __name__ == "__main__":
    test_gae_mask()
    test_action_history_freshness()
    test_gait_phase_sync_and_continuity()
    test_ppo_likelihood_ratio_unity()
    test_observation_noise_scale()
    test_remaining_audit_paths()
    test_spawn_configuration_and_terminal_obs()
    print("\n" + "=" * 60)
    print("ALL AUDIT FIX REGRESSION TESTS PASSED SUCCESSFULLY!")
    print("=" * 60)
