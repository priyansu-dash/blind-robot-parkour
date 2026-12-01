# Corrected training campaign — 23 October 2026

The corrected PPO implementation stores pre-action observations, uses transition-local GAE masks, stores unclipped Gaussian samples for likelihood calculation, and bootstraps genuine timeouts from terminal observations. The environment clips only its execution copy of each action. Action history, gait phase, noise units, physics settings, and command-transition reward accounting have been corrected.

The follow-up fixes restore multiprocessing startup, update the simulation CPG helper, retain a -10 penalty for both physical and heading failures, and keep transition metrics tied to the executed command. Heading failures and physical falls remain separately reported. The next command is available as next_cmd_vel_x in step info.

New checkpoints include environment and policy configuration plus environment_version=audit_fixes_v1. Evaluation restores these settings, uses seed 42 by default, and supports --output for settings, summaries, and per-episode records. Legacy checkpoints print a notice because they lack the environment configuration. Configuration restoration does not reconstruct historical source code: use the matching source revision to reproduce legacy results.

The benchmark records its seed, horizon, and episode count, reports tracking MAE, distinguishes instantaneous peak speed from maximum episode-average speed, and does not count a failure on the last step as survival. Existing benchmark_iter17_results.json is historical and has not been overwritten or reinterpreted as new results.

## Start a fresh run

```powershell
python scripts/train.py --num_envs 16 --max_iter 8000 --experiment a1_audit_fixed_v1
```

Use a fresh experiment rather than resuming old checkpoints: input history, gait timing, exploration, reward, and PPO targets changed. This is a valid starting budget, not a guarantee of convergence at iteration 8000. Track actual speed error, episode completion, heading failure, and comparison with the zero-residual CPG baseline before declaring flat-ground completion.

```powershell
python tests/test_audit_fixes.py
python scripts/verify_setup.py --full
python scripts/evaluate.py --checkpoint logs/a1_audit_fixed_v1/<run>/latest.pt --cmd_vel 0.8 --num_episodes 50 --seed 42 --output evaluation_seed42.json
```

Evaluation disables observation noise and pushes; friction, mass, and motor randomization retain their saved training settings. Repeat using additional seeds. Fixed seeds establish reproducibility for the same implementation and software environment; they do not establish general robustness.

The original audit is retained as a dated record. Historical claims that commanded 2.0 m/s meant achieved 2.0 m/s, that entropy alone caused degradation, or that flat-ground validation established parkour readiness should not be treated as verified conclusions. Follow the original milestone order: stable walking, waypoint tracking, terrain sensing, then obstacles.
