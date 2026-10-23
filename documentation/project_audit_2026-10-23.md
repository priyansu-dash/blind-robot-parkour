# Project audit — 23 October 2026

## Verdict

The project has a working simulator, control pipeline, and a policy that makes repeatable forward progress. It is not yet a verified PPO implementation or a completed high-speed locomotion milestone. Correct training correctness issues before investing in another long run or treating the flat-ground baseline as ready for parkour.

This audit inspected the documentation folder, implementation plan, environment, policy, PPO, rollout storage, runner, vector wrapper, evaluation/benchmark scripts, model XML, and saved benchmark results. Existing uncommitted changes were present before the audit and were left intact. No training implementation was changed. The smoke test generated a separate run under logs/smoke_test.

## Confirmed high-priority issues

### 1. PPO stores the wrong observation

Location: a1_parkour_mujoco/runner.py:177 and ppo.py:126.

Actions, values, and old log probabilities are computed from obs, but record_transition receives obs_next. During optimization, the actor and critic are evaluated on that next observation. This invalidates the correspondence needed by the PPO ratio and value targets. On terminal steps the stored observation can even belong to a new episode because the vector wrapper automatically resets.

Change: store the pre-action observation alongside its action, value, and log probability. Use next observations only for subsequent decisions and value bootstrapping. Add a regression check that the likelihood ratio is one before any update, for the same stored action and state.

### 2. GAE uses the wrong episode boundary

Location: a1_parkour_mujoco/storage.py:101.

For nonfinal rollout steps, the calculation masks with dones[t + 1]. The done flag stored at t describes the transition out of state t, so the mask must use dones[t]. Current code can propagate rewards across resets and cut off valid rewards one step early.

Reproduced with rewards [1, 10, 100], done flags [true, false, false], zero values, and gamma=lambda=1: actual returns [111, 110, 100]; correct returns [1, 110, 100].

### 3. Clipped samples are scored using the wrong distribution

Location: a1_parkour_mujoco/policy.py:130 and :137.

act samples a Gaussian, clamps the sample to [-2, 2], and then PPO scores that clamped value with the ordinary Gaussian density. The executed distribution has probability mass at the boundaries; the Gaussian density is not its likelihood. Its Gaussian entropy also does not measure the entropy of executed actions. Increasing standard deviation can mostly increase saturation rather than useful exploration.

Change: use a consistently implemented transformed distribution with the correct change-of-variables likelihood, or store the original Gaussian sample/log probability and apply clipping only on the environment execution path. Do not score a clamped sample as an unclipped Gaussian sample. Choose one formulation and test its likelihood and sampling behavior before tuning entropy.

The iteration-13 documentation describes clipping at sampling time as a complete fix. That statement needs correction. These defects are plausible contributors to historical instability; the audit does not establish which caused each past collapse.

### 4. Timeout bootstrapping uses the current-state value

Location: a1_parkour_mujoco/ppo.py:124; vec_env.py:56 and :155.

Timeout rewards are augmented using last['value'], which is V(s_t), rather than V of the terminal observation reached after the action. The vector wrapper discards that terminal observation when it resets, preventing correct bootstrapping. Timeout and physical/heading failure can also both be true on the final step.

Change: preserve terminal observations in info before reset; bootstrap only genuine time-limit truncations using their terminal-state value. Do not bootstrap physical or heading failures. Keep this consistent with the corrected GAE mask.

## Environment issues

### 5. Previous-action observation is one step stale

Location: a1_parkour_mujoco/env.py:251–253.

The next observation is computed before _last_action is updated. It therefore contains the action before the action just executed. Reproduced with a first action containing 0.123 in every joint: observation entries 30:42 were all zero, rather than 0.123.

Change: compute the reward using the old action history, then update _last_action before building the returned observation. This changes the input semantics for existing checkpoints; preserve their original evaluation environment for historical comparisons.

### 6. Gait clock does not represent the actual CPG phase

Location: env.py:316 and :350–352.

The observation clock uses fixed obs.gait_freq (3 Hz), while the CPG uses a command-dependent frequency. At a 0.8 m/s command the default CPG frequency is 3.6 Hz, not 3 Hz. In addition, calculating phase as frequency times total episode time introduces a phase jump when the command changes every six seconds.

Change: maintain one phase accumulator, integrate frequency over elapsed time, and use it for both the nominal gait and observation clock. Reset phase at episode reset. The current physics substeps also reuse the policy-step time; decide explicitly whether gait targets should advance within substeps.

### 7. Multiprocessing mode drops configuration

Location: vec_env.py:70–79.

The serialization helpers transmit only model_path. Custom domain randomization, control frequency, episode length, observation settings, and command ranges silently revert to defaults in workers. The current default in-process path avoids this defect, but in_process=False is not configuration-equivalent.

Change: serialize and restore all nested configuration fields, or pass the dataclass directly if supported, and compare both modes with a deliberately nondefault configuration.

### Other implementation gaps

- SimConfig.dt and gravity are not applied to model.opt: the XML currently matches the defaults, but changing these config fields changes timing assumptions without changing actual physics.
- init_state.lin_vel and ang_vel are ignored by reset, which zeros all velocities.
- Observation noise is added after scaling, without scaling the configured physical-unit noise. In particular, joint velocity noise is 1.5 in observation units despite dof_vel_scale=0.05. Clarify the intended units before adjusting this.
- Command resampling occurs after physics but before reward computation. The boundary transition is rewarded against a command that was not the command used for its action. Move resampling after evaluating that transition and before building the next observation.
- Curriculum tracking_error uses world-X velocity, while tracking reward and evaluation use heading-projected velocity. Define the task coordinate frame once and use consistent metrics.

## Evaluation and documentation

### Repeated evaluation performed during audit

Checkpoint: logs/a1_speed_v5_uncapped/20261022_175743/ckpt_007600.pt.

Protocol: existing evaluate.py, command 0.8 m/s, 10 episodes, NumPy and PyTorch seeds 42, observation noise and pushes disabled as in evaluate.py. Mass, friction, and motor-strength randomization remained enabled. No renderer.

| Metric | Audit measurement |
|---|---:|
| Full-length completion | 9/10 |
| Mean forward speed | 0.694 m/s |
| Mean reward | 22.273 |
| Reward standard deviation | 17.176 |
| Mean episode length | 943.2 steps |
| Mean episode maximum lateral deviation | 0.6648 m |
| Mean episode maximum absolute yaw | 32.28 degrees |

The early termination was the heading limit (91.16 degrees), not evidence of a physical collapse. This confirms useful locomotion but does not reproduce the documented 10/10, 0.771 m/s result. Different random samples can explain differences; the original evaluation seed and full per-episode records are needed to reproduce its exact result. Ten successes would itself not establish a guaranteed zero failure rate.

### Benchmark limitations

- benchmark_iter17.py uses three episodes of 500 steps by default in its main sweep. The iteration-17 document contains 1,000-step, ten-episode claims and command values/checkpoints absent from that sweep. Those claims require separately saved evidence; this JSON alone does not validate them.
- The benchmark calls an episode a survival whenever steps >= max_steps, even if a failure occurs on that last step. Check failure status as well.
- max_speed is the maximum of episode-average speeds, not the maximum instantaneous velocity. Label it accordingly. Report instantaneous, episode-average, and sustained speed separately.
- abs(mean_speed - command) is not mean absolute tracking error. Opposite-signed errors can cancel. Record per-step tracking error and summarize MAE/RMSE.
- Evaluation loads current default environment/policy settings rather than the saved training configuration. The iteration-17 scaling and cadence changes make old checkpoint comparisons especially misleading. Save an environment version and code revision with each checkpoint, and evaluate historical checkpoints with their matching environment.
- Evaluation has no seed option or per-episode structured output. Add both and use identical seeds and episode lengths across checkpoints. Compare policies with a zero-residual CPG baseline under the same protocol to measure what RL contributes.
- Separate physical falls, heading failures, and timeouts in reporting: env.py currently groups heading failures into fell.

### Documentation corrections

- Advancing the command range to 2.0 m/s does not establish achieved speed of 2.0 m/s. Iterations 14 and 15 explicitly conflate these. Mark command curriculum coverage and measured tracking capability separately.
- The documentation index stops at iteration 16 despite iteration 17 being present.
- Unannealed entropy as the cause of degradation is a hypothesis, not an isolated causal result. Fix PPO correctness and distribution handling, then compare controlled runs before concluding entropy annealing alone solves it.
- Completion labels use different phase numbering from the original implementation plan. That plan puts stable walking in Phase 2, then waypoint tracking, then terrain sensing. Use one milestone definition. Waypoints, terrain sensing, and obstacle traversal are not implemented in the inspected flat-ground environment.
- Add a dependency manifest and setup instructions; versions observed during this audit were Python 3.14, MuJoCo 3.15.0, PyTorch 2.14.1+cpu, NumPy 2.4.0. These are observed versions, not independently validated compatibility requirements.

## Verification results and next actions

verify_setup.py --full passed: model loading, 1,000 physics frames, 12-joint mapping, environment steps, a 46-element finite observation, and two PPO update iterations. This confirms execution, not algorithm correctness. Its observation check prints obs[-1] as the command although that entry is yaw error; command is entry 42. Shape and finite-value checks should assert the expected contract.

Recommended sequence:

1. Preserve current checkpoints and their environment/code versions.
2. Correct observation/action pairing, GAE masking, likelihood handling, and timeout bootstrapping together; add focused regression tests.
3. Correct action history and synchronize gait phase; test command transitions and timing.
4. Run a short controlled training experiment against the zero-residual CPG baseline. Inspect saturation, actual exploration, per-term rewards, heading errors, and speed tracking.
5. Use fixed validation seeds for selection and separate evaluation seeds for reporting. Save full per-episode outputs and actual task completion metrics.
6. Reassess flat-ground readiness, then implement waypoint tracking before progressively adding terrain observations and obstacles according to the original plan.

No full retraining, terrain experiment, rendering inspection, or exhaustive checkpoint sweep was performed in this audit. Existing benchmark numbers were not all independently reproduced.
