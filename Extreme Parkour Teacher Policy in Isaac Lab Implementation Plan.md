# Extreme Parkour Teacher Policy: MuJoCo Implementation Plan

**Revised:** 11 October 2026  
**Scope:** Phase 1 — Teacher Policy Only  
**Simulator:** MuJoCo  
**RL Algorithm:** Proximal Policy Optimization (PPO)  
**Robot:** Unitree A1 quadruped

---

## 1. Project Summary

We will implement and train a quadruped teacher policy inspired by *Extreme Parkour with Legged Robots*, using MuJoCo for physics simulation and PPO for reinforcement learning.

The first milestone is to get an A1-compatible robot to walk stably. We will then progressively add waypoint navigation, terrain-height observations, and parkour obstacles.

**Primary goal:** Train an RL policy that follows a sequence of waypoints and crosses obstacles using terrain-height samples and proprioceptive information.

This is a **MuJoCo reimplementation**, not a drop-in port of the original Isaac Gym code.

### Scope

**In scope**
- A MuJoCo environment with an A1-compatible quadruped model and 12 actuated joints.
- PPO training with a continuous-action policy.
- Proprioceptive observations and waypoint tracking.
- Terrain-height observations similar to the original scandots.
- Progressive introduction of parkour obstacles.
- Checkpoint saving, evaluation scripts, training curves, and demonstration videos.
- Selected domain randomization to improve robustness.

**Out of scope for the initial version**
- Depth-camera student policy and DAgger/distillation.
- The history-based adaptation module.
- Real-robot deployment.
- Handstand behaviours and fall-recovery controllers.
- Exact reproduction of all 753 observations, every original reward term, and the paper's reported scores on the first attempt.

---

## 2. Technical Approach

### Simulator and software

- **MuJoCo:** Physics simulation.
- **Python:** Environment and training integration.
- **PyTorch:** Neural-network implementation.
- **PPO:** Reinforcement-learning algorithm.
- **Gymnasium-style API:** Environment interface, if convenient.
- **Stable-Baselines3 or a compatible PPO implementation:** Initial training baseline.

Install MuJoCo using:

    pip install mujoco

MuJoCo's Python package includes the simulator, so a separate Isaac Gym-style simulator installation is unnecessary.

The exact software versions should be recorded after the initial setup succeeds.

### Robot control

The policy will produce 12 joint-position offsets.

A proportional-derivative (PD) controller will convert the target joint positions into torques.

Before training, verify:
- Joint names and joint ordering.
- Actuator mapping and signs.
- Torque limits and action scaling.
- Default joint positions.
- Reset pose and contact behaviour.
- That the robot behaves physically as expected under small test commands.

Do not begin long PPO training until the robot's control system is verified.

---

## 3. Observation Design

Start with a small, easily tested observation vector. Add terrain observations only after the basic walking and waypoint tasks work.

### Initial observations

| Observation | Purpose |
|---|---|
| Base angular velocity | Understand rotational movement |
| Base orientation | Maintain balance |
| Joint positions | Determine current leg configuration |
| Joint velocities | Understand joint motion |
| Previous action | Encourage smooth control |
| Commanded walking speed | Specify desired speed |
| Relative waypoint direction | Navigate toward the goal |
| Heading error | Align the robot with the goal |

### Extended observations

After waypoint tracking works, introduce a terrain-height grid similar to the original scandots.

The height samples should:
- Cover terrain around and ahead of the robot.
- Be aligned with the robot's yaw where appropriate.
- Use consistent units and coordinate frames.
- Be updated at a defined frequency.
- Be checked against known flat, step, and gap surfaces.

**Important:** Do not immediately hard-code the original 753-element observation vector. First validate the smaller vector, then expand it in stages.

---

## 4. Reward Design

Begin with a simple reward function and expand it progressively.

### Initial reward terms

| Reward term | Objective |
|---|---|
| Forward velocity toward waypoint | Encourage progress |
| Heading alignment | Encourage facing the goal |
| Upright/alive reward | Encourage stable movement |
| Fall penalty or termination | Discourage falling |
| Torque penalty | Discourage excessive effort |
| Action-rate penalty | Encourage smooth actions |
| Body-collision penalty | Discourage unsafe collisions |

### Later additions

Once the robot can walk and follow waypoints:
- Foot-edge contact penalty.
- Obstacle-specific penalties or rewards.
- Additional stability and smoothness terms.
- Domain-randomization-related training variations.

Log every reward term separately. A high total reward does not necessarily mean the robot is completing the task correctly, so evaluation must include task-success metrics.

The original paper's reward terms can be added incrementally, but their scaling must be checked for the MuJoCo environment and selected PPO implementation.

---

## 5. Phased Roadmap

### Phase 0 — Setup and simulator verification

**Tasks**
- Install MuJoCo and the required Python dependencies.
- Load a minimal MuJoCo model.
- Verify simulation stepping and rendering.
- Confirm that headless execution works.

**Pass condition:** A model loads and runs for 1,000 simulation frames without errors.

Do not proceed until the basic simulator setup is stable.

### Phase 1 — Load and validate the A1 model

**Tasks**
- Find and validate an A1-compatible MuJoCo model.
- Verify its 12 actuated joints.
- Test joint positions, velocities, and actuator commands.
- Implement reset behaviour and PD control.
- Check gravity, floor contact, and body stability.

**Pass condition:** The robot resets consistently and small commands move the intended joints.

If the A1 model causes excessive debugging, temporarily use a known-working quadruped model to validate the training pipeline. Clearly document this substitution.

### Phase 2 — Stable standing and walking

**Tasks**
- Create a flat-ground environment.
- Implement the initial observations and action mapping.
- Establish a working PD controller.
- Define an initial walking reward.
- Train PPO on the flat-ground task.

**Pass condition:** The policy learns to stand and makes repeatable forward progress without frequent falls.

Record the learning curve and compare the trained policy with random or untrained behaviour.

### Phase 3 — Waypoint tracking

**Tasks**
- Add a waypoint position.
- Calculate the relative direction from the robot to the waypoint.
- Add commanded walking speed and heading information.
- Reward progress toward the waypoint.
- Advance the goal when the robot reaches it.

**Pass condition:** The robot can reach a sequence of easy waypoints reliably.

### Phase 4 — Terrain-height observations

**Tasks**
- Add a terrain-height grid using MuJoCo ray queries or a validated height lookup.
- Sample terrain around and ahead of the robot.
- Align the samples to the intended coordinate frame.
- Update observations at the chosen frequency.
- Add unit tests for flat ground, steps, and gaps.

**Pass condition:** The sample dimensions are correct, values are finite, and known surfaces produce the expected measurements.

### Phase 5 — Simple parkour

Start with just one obstacle type, such as a low step or hurdle.

**Tasks**
- Add obstacle geometry to the environment.
- Reward successful forward progress.
- Introduce obstacle variation gradually.
- Track obstacle completion and falls.
- Compare against the flat-ground walking policy.

**Pass condition:** The policy crosses easy obstacles more frequently than an untrained baseline.

Avoid introducing multiple difficult terrain types simultaneously.

### Phase 6 — Extended terrain and evaluation

Only after the simpler obstacle task works, extend the environment.

Possible terrain types:
- Hurdles.
- Steps.
- Gaps.
- Tilted or stepping-stone terrain.
- Flat regions connecting obstacles.

**Pass condition:** The saved checkpoint loads in a fresh run, and evaluation results can be reproduced across multiple episodes.

---

## 6. Terrain Development Strategy

Use curriculum learning rather than implementing the entire original terrain generator immediately.

| Level | Terrain | Goal |
|---|---|---|
| 1 | Flat ground | Learn basic walking |
| 2 | Flat ground with waypoints | Learn navigation |
| 3 | One low step or hurdle | Learn to cross an obstacle |
| 4 | Multiple steps or hurdles | Learn repeated obstacle traversal |
| 5 | Randomized obstacle placement and height | Improve robustness |
| 6 | Gaps and tilted terrain | Stretch goal |

The original plan's five terrain types, ten difficulty levels, and eight goals per course are **stretch targets**, not initial setup requirements.

---

## 7. PPO Training

Start with a small number of environments or simulation instances. Measure simulation throughput before planning a long run.

Use a continuous-action Gaussian actor and a value critic.

Initially, use a standard PPO implementation. Tune the following only after verifying that the environment behaves correctly:

- Learning rate.
- Rollout length.
- Batch size and minibatches.
- Number of optimization epochs.
- Entropy coefficient.
- Action standard deviation.
- Discount factor and GAE parameter.

Do not copy the original Isaac Gym environment count or iteration count directly. MuJoCo throughput and the ported environment will differ.

### Training ladder

1. **Smoke test:** Run a short training session and check for NaNs and environment errors.
2. **Short experiment:** Check whether reward and task success improve.
3. **Waypoint experiment:** Verify that the robot makes measurable progress toward goals.
4. **Parkour experiment:** Add one obstacle type and monitor success rates.
5. **Extended run:** Increase training time only after the earlier stages pass.

### Checkpointing

Save:
- Policy weights.
- Observation-normalization statistics, if used.
- PPO configuration.
- Environment configuration.
- Random seeds.
- Code version or Git commit.
- Training logs and evaluation results.

Save checkpoints regularly so a long experiment can resume after interruption.

---

## 8. Evaluation

### Flat-ground walking

Measure:
- Distance travelled.
- Average forward speed.
- Episode length.
- Fall rate.

### Waypoint following

Measure:
- Fraction of waypoints reached.
- Normalized waypoint progress.
- Completion rate across episodes.

### Parkour

Measure:
- Success rate for each obstacle type and difficulty.
- Number of falls.
- Collision count.
- Foot-edge contacts, if the metric is defined and implemented reliably.
- Distance travelled before failure.

Run multiple evaluation episodes with fixed seeds, followed by additional random seeds. Report averages and variability.

Compare against:
- An untrained or random policy.
- A simpler baseline without terrain-height observations.

### Relationship to paper results

The original paper reports its own metrics, including MXD and MEV.

Do not claim to reproduce those values unless the metric definitions, course setup, evaluation protocol, robot model, and other relevant details are sufficiently aligned.

Otherwise, describe the results as project-specific measurements and clearly list the differences.

---

## 9. Suggested Team Distribution

| Member | Responsibility | Deliverables |
|---|---|---|
| A | MuJoCo setup and robot model | Working model, joint mapping, reset tests |
| B | Environment and terrain | Flat world, obstacles, waypoints, termination |
| C | Observations and sensors | Proprioception, goal information, terrain-height sampling |
| D | Rewards and PPO training | Reward terms, training configuration, logs, checkpoints |
| E | Evaluation and integration | Evaluation scripts, plots, videos, report |

Everyone should help debug the first standing and walking milestone.

Agree on these interfaces early:
- Observation keys and shapes.
- Action scaling and limits.
- Environment reset API.
- Reward dictionary.
- Termination flags.

---

## 10. Go/No-Go Gates

### Gate 1 — Simulator

**Requirement:** MuJoCo loads the chosen robot and can step headlessly.

**If it fails:** Fix the simulator installation or choose a validated robot model before proceeding.

### Gate 2 — Robot control

**Requirement:** Joint mapping, reset pose, control limits, and basic physics tests pass.

**If it fails:** Debug the controller and actuator mapping before introducing RL.

### Gate 3 — Walking

**Requirement:** PPO improves flat-ground walking and produces measurable forward progress.

**If it fails:** Inspect observations, action scaling, reward terms, and reset behaviour.

### Gate 4 — Parkour

**Requirement:** Waypoint tracking works and the robot can cross a simple obstacle more often than an untrained baseline.

**If it fails:** Simplify the obstacle and reward design before adding more terrain types.

### Cut order if time is limited

1. Drop the adaptation/history encoder.
2. Drop extra terrain types.
3. Drop optional ablation experiments.
4. Preserve a working walking policy, a waypoint-following policy, and one obstacle task.

---

## 11. Key Risks and Mitigations

| Risk | Mitigation |
|---|---|
| No reliable A1 MuJoCo model | Validate the model's source, license, joints, and actuators before building the environment. |
| Robot cannot stand or walk | Debug PD control and reset pose without RL first. |
| PPO exploits the reward | Log reward terms separately and evaluate task success, not reward alone. |
| Terrain-height observations are wrong | Test samples on flat ground, a step, and a gap. |
| Training is too slow | Benchmark throughput early and begin with short runs. |
| Port diverges from the paper | Document every major difference and describe the work as a MuJoCo reimplementation. |

---

## 12. Deliverables Checklist

- [ ] Working MuJoCo quadruped model and environment.
- [ ] Stable flat-ground walking checkpoint.
- [ ] Waypoint-following checkpoint.
- [ ] At least one parkour obstacle environment.
- [ ] Trained checkpoint for the obstacle task, if training converges.
- [ ] Saved training and environment configurations.
- [ ] Training logs and evaluation plots.
- [ ] Short demonstration video.
- [ ] Report covering PPO, observations, reward design, results, limitations, and differences from Extreme Parkour.
- [ ] Optional: more terrain types and ablation experiments.

---

## 13. References

- Extreme Parkour with Legged Robots: https://arxiv.org/abs/2309.14341
- Original implementation: https://github.com/chengxuxin/extreme-parkour
- MuJoCo documentation: https://mujoco.readthedocs.io/
- MuJoCo Python package: https://pypi.org/project/mujoco/

**Final note:** This plan deliberately changes the simulator and reduces the initial scope to make a working teacher-policy experiment more achievable. The first priority is not to reproduce every original component immediately; it is to get a validated robot model, reliable joint control, and a working PPO training loop, then build toward parkour.