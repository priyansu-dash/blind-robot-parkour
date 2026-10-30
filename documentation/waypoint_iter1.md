# Waypoint iteration 1 — independent research review

**Reviewed: 27 October 2026. Decision: retain checkpoint 3200 as the gentle-course baseline; run a targeted waypoint iteration 2 before obstacle-policy training.** Phase 4 height-sensor engineering may proceed separately. General waypoint navigation is not yet established.

This replaces the earlier “Phase 3 complete / 100% reliability” conclusion. The saved evaluations were largely accurate; their interpretation was too strong. This review checked all 44 screening records and ran **320 additional evaluation episodes**. No long training campaign was started, no process was stopped, and nothing was pushed to GitHub.

## 1. Findings that determine the next move

1. **Learning contributes substantially.** On fresh seeds, checkpoint 3200 completed the original course in **49/50 episodes**, compared with **5/50** for the same nominal gait generator with zero learned residual. In the paired reset comparison, the learned policy uniquely succeeded on 44 seeds; there were no seeds where only the CPG succeeded.
2. **3200 remains the original-course baseline.** Its observed 98% completion has a **95% Wilson interval of 89.5–99.6%**. Successful traversals averaged 12.26 simulated seconds. One episode ended at the heading limit; none physically fell. This is strong restricted-task performance, not perfect reliability.
3. **Transfer depends on route geometry.** Mirroring the gentle route and rotating its initial bearing by ±30° worked well. Increasing the middle waypoint offset from 0.5 m to 1.2 m reduced 3200 completion to **4/20**. Alternatives 3800 and 6200 achieved **13/20** and **8/20**. None establishes reliable wider-turn navigation.
4. **The final weights are worse for the task.** Checkpoint 7999 completed **2/20**, with 18 timeouts, despite higher mean total and discounted return than 3200. More updates on the same fixed-course objective are not a justified next experiment.
5. **Separate navigation repair, sensing, and jumping.** Height-query engineering can proceed independently. Obstacle-policy training should wait for a navigation acceptance gate, so navigation and terrain failures are not confounded.

## 2. What was actually trained

Saved configurations use 16 environments, 24 policy steps per update, training seed 42, a 20-second horizon, 47 policy inputs, and this fixed course:

`(2, 0) → (4, 0.5) → (6, 0)`, acceptance radius **0.3 m**.

Commands are sampled in [0.4, 0.8] m/s and resampled every six seconds. Speed curriculum is disabled in waypoint mode. The three directories are resumed/replayed stages of **one training seed**, not three independent training replications.

| Run directory | Actual CSV iteration range | Logged updates | Final training return | Final mean episode steps |
|---|---:|---:|---:|---:|
| 20261025_210603 | 0–932 | 933 | 7.4274 | 674.5 |
| 20261025_212847 | 201–3359 | 3159 | 6.6336 | 581.5 |
| 20261026_085423 | 3201–7999 | 4799 | 16.6494 | 747.2 |

There are 8,000 distinct iteration labels but **8,891 logged optimizer updates**, including replayed ranges. The logs therefore account for **3,414,144 policy transitions** (8891 × 16 × 24). The earlier 3,072,000 figure describes the nominal 8,000-label budget, not all executed work. CSV ranges alone do not reconstruct exact resume commands or RNG states.

The previous claim that final *training* return was +58.1 conflated evaluation return with training telemetry. An old seed-123 evaluation reported approximately +58.1; final logged training return was 16.6494. Neither establishes navigation success.

## 3. Method and relationship to the paper

The [implementation plan](../Extreme%20Parkour%20Teacher%20Policy%20in%20Isaac%20Lab%20Implementation%20Plan.md) puts Phase 3 waypoint tracking before Phase 4 terrain-height observations and Phase 5 simple obstacles. Keep those phases distinct.

[Cheng et al., Extreme Parkour with Legged Robots, §3.1](https://arxiv.org/html/2309.14341v1) defines direction to the next waypoint in equation 1 and the capped world-frame velocity projection reward in equation 2. This project adapts those ideas. The paper also trains with privileged terrain observations and a terrain curriculum; this project has not implemented those components. Its two teacher/student phases are different from our engineering phase numbering.

The current model is a MuJoCo CPG-plus-residual adaptation. It does not reproduce the paper’s architecture, calibration, terrain setup, training scale, or reported scores.

### Observation and task contract

| Entries | Meaning |
|---|---|
| 0:3 | Scaled body angular velocity |
| 3:6 | Projected gravity |
| 6:18 | Joint position offsets |
| 18:30 | Scaled joint velocities |
| 30:42 | Previous executed action |
| 42 | Command speed × 2 |
| 43:45 | Continuous gait clock |
| 45 | Target bearing minus heading, wrapped to ±π |
| 46 | Distance to current goal in metres |

The tracking term is `min(world_velocity · unit_direction_to_goal, command_speed)`. Its reward weight is 1.5 and it is multiplied by the policy timestep. The cap removes extra tracking incentive above command speed; it does not enforce a physical speed limit. Other terms include alive, heading, posture, smoothness, and effort. Ordinary terms are summed and clipped to be nonnegative; failure penalties are applied afterward. A negative tracking component is therefore not necessarily a negative total reward.

Arrival is positional: entering a 0.3 m circle advances the goal. It does not require stopping, dwelling, or following an exact connecting line. All goals reached means success. Reaching the time limit without finishing is not success. Heading failures are measured relative to the active goal, with the arrival-radius protection already tested.

## 4. Independent evaluation protocol

### Existing evidence checked

- The [44-checkpoint summary](../logs/waypoint_checkpoint_review/20261026_105358/summary.json) agrees with its five-episode JSON completion counts. No saved screening errors were found.
- Additional `validation_ckpt_*_seed123.json` records confirm the old 10/10 for 3200, 9/10 for 3800, 7/10 for 6200, and 0/10 for 7999.
- Five episodes starting from seed 42 plus ten starting from seed 123 are not reproduced by `--num_episodes 15 --seed 123`. The earlier aggregate verification command was inaccurate.
- The old evaluator seeds once per batch; episode lengths affect later RNG consumption. “Ten independent seeds” was inaccurate. Seed 123 was reused for multiple candidate comparisons, making it a validation set rather than a permanently untouched test set.

### New confirmation design

[Audit artifacts](../logs/waypoint_research_audit/20261027_080811/) include per-episode records, settings, checkpoint hashes, source manifest, software versions, training history, and [combined results](../logs/waypoint_research_audit/20261027_080811/combined_summary.json).

- Each episode is reseeded explicitly with `10000 + episode_index` for Python, NumPy, and Torch. Candidates share seed prefixes for matched reset comparisons.
- Deterministic policy inference; at most 1,000 steps at 0.02 s. Saved command range and mass/friction/motor randomization are retained.
- Standard evaluations disable observation noise and pushes. A separate probe enables both at saved training settings.
- Weights, torque limits, acceptance radius, and heading cutoff were not relaxed to improve completion.
- The primary 260-episode plan was saved before observing its new results. The wider-zigzag probe added 20 diagnostic episodes; the alternatives added another 40 after that result. Those supplemental comparisons are exploratory, not a preregistered final test.
- Total: **320 episodes across conditions**, with repeated paired seeds. This is not 320 independent seeds or multiple independent training campaigns.
- Runtime: Python 3.14.0, PyTorch 2.14.1+cpu, MuJoCo 3.15.0, NumPy 2.4.0.

## 5. Results

Mean speed is episode-averaged velocity toward the active goal, including failures. Completion time is averaged **only over successful episodes**. Returns below use the pre-torque-correction reward implementation fingerprinted in the audit manifest.

### Fresh-seed original course

| Policy | Completed | 95% Wilson interval | Falls / heading / timeout | Success time | Mean goal speed | Tracking MAE | Mean return |
|---|---:|---:|---:|---:|---:|---:|---:|
| **3200** | **49/50 (98%)** | **89.5–99.6%** | 0 / 1 / 0 | **12.26 s** | 0.523 m/s | 0.199 m/s | 28.79 |
| 3800 | 25/30 (83.3%) | 66.4–92.7% | 0 / 0 / 5 | 15.33 s | 0.380 m/s | 0.253 m/s | 36.30 |
| 6200 | 19/30 (63.3%) | 45.5–78.1% | 0 / 1 / 10 | 13.60 s | 0.421 m/s | 0.272 m/s | 31.03 |
| 7999 | 2/20 (10%) | 2.8–30.1% | 0 / 0 / 18 | 12.06 s | 0.132 m/s | 0.474 m/s | 53.03 |
| Zero-residual CPG | 5/50 (10%) | 4.3–21.4% | 0 / 45 / 0 | 13.46 s | 0.402 m/s | 0.253 m/s | 11.93 |

The CPG baseline includes the existing heading feedback and actuator controller; only the learned residual is removed. It establishes a substantial learned contribution on this course, not superiority to every alternative navigation controller.

### Geometry and robustness probes

| Policy / condition | Definition | Completed | Falls / heading / timeout |
|---|---|---:|---:|
| 3200 mirror | Flip goal Y coordinates | 15/15 | 0 / 0 / 0 |
| 3200 left bearing | Rotate goals +30°, initial robot yaw stays 0° | 14/15 | 0 / 1 / 0 |
| 3200 right bearing | Rotate goals −30°, initial robot yaw stays 0° | 15/15 | 0 / 0 / 0 |
| 3200 transformed frame | Rotate goals and robot yaw +60°; translate both by (2,−3) m | 15/15 | 0 / 0 / 0 |
| 3200 noise + pushes | Original course with saved training noise/push settings | 18/20 | 0 / 2 / 0 |
| **3200 wider zigzag** | **(2,0) → (4,1.2) → (6,0)** | **4/20** | **2 / 14 / 0** |
| 3800 wider zigzag | Same route and seed prefix | 13/20 | 0 / 2 / 5 |
| 6200 wider zigzag | Same route and seed prefix | 8/20 | 0 / 3 / 9 |

The wider course changes the nominal middle turn from approximately **28.1° to 61.9°**, not to an immediate 180° reversal. Both nominal angles are within the approximately 90° heading cutoff; accumulated tracking errors can still cross it. The evidence shows a limited turning envelope and a speed/stability tradeoff. It does not establish a steering-sign bug or a particular neural mechanism.

The transformed-frame probe is a coordinate sanity check, not a new route geometry. Each 15/15 result still has a wide interval (79.6–100%). Do not pool distinct conditions into one universal reliability percentage. The noise-plus-push probe does not isolate each disturbance’s effect.

## 6. Reward diagnosis: measurements versus hypotheses

Checkpoint 7999 earns higher average undiscounted return than 3200 (**53.03 versus 28.79**) despite much lower completion. Mean discounted return at γ=0.99 also favors the late policy (**5.455 versus 4.768**).

| Raw component mean per episode | 3200 | 7999 |
|---|---:|---:|
| Alive bonus | 36.34 | 57.62 |
| Goal-directed velocity reward | 7.93 | 3.35 |
| Heading reward | 2.33 | 5.61 |

Raw component sums need not equal returned reward because clipping and terminal penalties occur afterward. These measurements support **objective/task misalignment**: slow survival can score well without finishing. They do not prove intentional “gaming” or establish the alive bonus as the sole cause. Exploration pressure, optimization, and fixed-route specialization remain plausible contributors.

At 50 Hz, γ=0.99 has an effective discounted horizon of about **2 seconds** (`dt / (1−γ)`). A terminal reward after a mean 12.26-second successful traversal receives weight about **0.00211**. A small sparse success bonus alone may therefore have little influence. Do not introduce an arbitrary bonus or increase γ without a controlled comparison.

The earlier recommendation to gate all survival reward on minimum speed is not a proven fix. Future obstacle policies may need to slow down, pause, and reposition. Test dense progress shaping, terminal success, survival balance, and discounting separately.

## 7. Code review and fixes

1. **Torque accounting:** reward computation previously recomputed PD torques after physics and gait-phase advancement, rather than measuring the executed transition. A diagnostic found different squared values (2060.76 at the applied final substep versus 1442.09 in the old reward calculation). The penalty now averages squared measured actuator forces across physics substeps. Current XML motors have unit gear, making those forces joint torques. A new regression test independently measures the same substeps.
2. **Evaluation reporting:** a waypoint timeout was printed as “OK”. It now prints SUCCESS, TIMEOUT, YAW_FAIL, or FALL, plus course completion and mean waypoints.
3. **Training observability:** future waypoint CSVs include the last 100 completed episodes’ success/fall/heading/timeout rates, mean waypoint count, and the sample count. Empty windows remain unspecified. These stochastic training metrics do not replace deterministic held-out validation.
4. **Checkpoint provenance:** new saves carry per-source SHA-256 hashes and `environment_version=applied_torque_cost_v2`. The old `audit_fixes_v1` string did not uniquely identify waypoint/arrival source changes. Equal old version strings do not prove equal code.
5. **Viewer diagnosis:** rejected clicks or Run actions after failure now preserve the specific reason. Tests verify the elapsed step count remains unchanged after those actions. The previous screenshot’s zero timer was not reproduced; it is not claimed fixed by inference alone.

**Version boundary:** the independent benchmark used the pre-torque-correction scoring code recorded in `source_manifest.json`. Those raw results are preserved. The correction changes reward accounting, not policy observations, motor commands, or termination; frozen-policy completion trajectories are unaffected, but exact return values can differ. Do not silently replace historical results with new-score evaluations.

Validation passed: **7 waypoint tests, 6 viewer tests, and 7 existing PPO/environment checks**, plus a two-update integration test for timeout logging, PPO updates, saved source hashes, and the new version. No newly confirmed action-pairing or GAE-mask failure was found in the tested default configuration. Passing tests is not proof of bug-free software.

### Limitations that remain

- One training seed and one fixed course; resumed directories are not independent replications.
- Old checkpoints do not capture live simulator/RNG state for exact continuation. Resume restores weights and optimizer into fresh environments.
- The heading cutoff excludes arbitrary rearward clicks. Relaxing it at evaluation changes the task; it does not teach recovery.
- The policy receives the current goal, without explicit next-goal lookahead or a curvature command. Limited anticipation is a design hypothesis to test, not a proven explanation for every miss.
- Existing `max_lateral_deviation` and `max_yaw_degrees` are global-frame measurements. They are not route cross-track error or goal-heading error. This audit separately records goal-heading error; segment-relative cross-track measurement is still a next-iteration task.
- A 0.3 m arrival radius measures passage through a region, not docking, stopping, or safe precision on narrow landing areas.

## 8. Decision and scope

**Original gentle course:** retain 3200 as a useful baseline and teacher initialization. Do not replace it with 7999 merely because it is later. Keep 3800 as a wider-turn comparison candidate.

**General navigation and future varied terrain routes:** run a targeted second waypoint iteration. The strongest reason is the wider-turn transfer failure, not a demand for impossible perfection on every clicked point.

**Next engineering phase:** Phase 4 height-query development may proceed with frozen weights for integration. Obstacle-policy training belongs to Phase 5 and should wait for navigation and sensing gates. Do not simultaneously introduce 0.2–0.4 m jumps, change rewards, and diagnose steering.

## 9. All next steps, in execution order

### A. Freeze and preserve evidence

1. Preserve 3200, 3800, their configs and hashes, and 6200/7999 as controls. Use new `a1_waypoint_v2_*` experiment names. Record the pre/post torque-correction boundary.
2. Preserve the evaluation JSON and source manifest. The original write-up is backed up at `logs/waypoint_research_audit/20261027_080811/waypoint_iter1_before_review.md`.
3. Follow the user’s local-first workflow. Training weights under `logs/` are ignored by Git; source rollback is not a weight backup. Back up weights deliberately before directory cleanup. Push only when requested.

### B. Define and implement the intended navigation envelope

4. Start with forward-reaching routes and moderate turns. Arbitrary 180° retargeting is a separate extension.
5. Add reproducible **training-only route sampling**: mirror gentle courses, increase middle-goal offset gradually toward 1.2 m on both sides, vary initial bearing within ±30°, and vary feasible segment lengths. Reject overlapping/degenerate goals and routes whose required travel is infeasible within 20 seconds.
6. Freeze validation courses separately from training samples. Reserve untouched final-test seeds; this audit’s seeds are now development evidence. Different seeds on one fixed course are not a geometry-generalization test.
7. Log task completion, failures by active goal, successful traversal time, path length, segment cross-track error, goal-heading error, actuator saturation, raw reward terms, and clipping frequency. Save route-curriculum and RNG state before requiring exact resume reproducibility.

### C. Run bounded, controlled pilots

8. Warm-start one candidate from 3200 weights with a fresh optimizer. Keep a frozen baseline and zero-residual CPG evaluation. Do not default to the slow final weights. Add a fresh-initialization replication later if budget permits.
9. Use a small **2×2 pilot** to separate two factors: fixed versus randomized routes, and current versus revised navigation reward. All arms use the same corrected torque accounting. Start around 1,000 updates per arm under one seed, with validation every 200 updates. This is a screening budget, not a convergence claim.
10. For the revised reward, test dense goal progress with explicit success accounting and controlled survival balance. If using potential shaping, define `F = γΦ(next_state) − Φ(state)` on remaining-course progress and handle terminal potential consistently. Naively resetting goal distance can create artificial shaping rewards at waypoint switches. Calibrate weights against measured reward magnitudes and clipping.
11. Change discounting in a separate ablation if needed. Test entropy scheduling only after examining actual action standard deviation and saturation. Do not simultaneously change γ, CPG gains, torque limits, network architecture, and reward terms, because the result would not identify what helped.
12. Replicate the strongest candidate and a matched control with at least three training seeds, for example 42, 43, 44. Report seed-level variability and all runs. If pilots fail, inspect failure trajectories before launching another blind 8,000-update run.

**These curriculum/reward arms are not implemented by this review.** Repeating the existing `train.py --waypoints ...` command still trains the fixed iteration-1 course. It is not the iteration-2 experiment above.

### D. Freeze advancement criteria before final testing

These are proposed project gates, not paper requirements:

- Original course: **at least 95/100 completions** on fresh per-episode seeds.
- Unseen forward-route suite: **at least 90/100** across balanced left/right and varied-turn families, with no family below **80% observed completion**. Include the 1.2 m offset course explicitly.
- Physical falls: **at most 2/100** in that suite. Report heading failures and timeouts separately.
- Successful traversal must fit the task horizon. Higher survival return without finishing does not pass.
- Repeat observation-noise/push tests and report confidence intervals; 18/20 has a wide uncertainty interval.
- Report confidence intervals alongside rates. For example, 95/100 has a lower 95% Wilson bound near 88.8%; it does not prove true reliability exceeds 95%. Increase sample size if the intended application needs a tighter bound.
- Evaluate variation across **training seeds** as well as reset/evaluation seeds.

If the gate passes, freeze the validated teacher. If turning still fails, adjust the route curriculum or test modest next-goal/curvature lookahead as a separate observation/architecture experiment. Do not mask failure by expanding acceptance radius, disabling heading termination, or adding an unreported steering controller.

### E. Develop terrain sensing, then one simple obstacle

13. Implement a yaw-aligned local height grid with documented origin, axes, resolution, reference height, clipping, update rate, and invalid-ray handling. Choose size from measured lookahead requirements and computational cost.
14. Test flat ground, a known step, ramps, gaps, rotated frames, and exclusion of the robot’s own geometry. Profile sensor cost against the 20 ms policy period. Plan network/checkpoint migration explicitly when adding inputs.
15. After navigation and sensing pass, introduce one low obstacle below the unvalidated 0.2–0.4 m jump range. Define approach/landing waypoints, terrain-relative height logic, and obstacle success. Compare with frozen flat and no-height-input baselines on the same courses.
16. Add edge-contact metrics and harder terrain curricula only after the simple obstacle works repeatedly. Keep waypoint completion, obstacle clearance, and paper-level parkour claims distinct.

## 10. Reproduction and artifacts

```powershell
# Replay all 320 research episodes; creates a new local results directory
python audit_waypoint_iter1.py --include-wide-turns

# Regression checks
python -m unittest test_waypoints test_waypoint_viewer -v
python test_audit_fixes.py

# Original-course baseline in the viewer
python simulate.py --type waypoint --checkpoint "logs/a1_waypoint_v1/20261025_212847/ckpt_003200.pt"
```

Without --include-wide-turns, the script’s primary plan contains 260 episodes. Saved supplemental plans describe the original additional 60 wider-turn episodes and their exploratory chronology; the flag replays all conditions. Re-evaluating after the torque correction preserves task dynamics but changes exact score accounting. Cross-runtime bitwise reproducibility is not claimed. One additional post-correction CLI smoke episode verified that a timeout prints TIMEOUT with 0/1 course completions; it is separate from the 320-episode research comparison.

Artifacts: [all audit files](../logs/waypoint_research_audit/20261027_080811/), [combined results](../logs/waypoint_research_audit/20261027_080811/combined_summary.json), [3200 baseline](../logs/a1_waypoint_v1/20261025_212847/ckpt_003200.pt), [3800 comparison](../logs/a1_waypoint_v1/20261026_085423/ckpt_003800.pt).
