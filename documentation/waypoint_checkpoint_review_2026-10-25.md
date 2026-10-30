# Waypoint checkpoint review — 25 October 2026

Evaluated a snapshot of 14 numbered checkpoints: original run 20261025_210603 (0, 200, 400, 600, 800) and resumed run 20261025_212847 (400 through 2000 every 200). Training continued during evaluation; later checkpoints are outside this snapshot. No training process was stopped and nothing was pushed.

Protocol: deterministic policy inference in the current corrected waypoint environment, saved configuration restored, 20-second maximum episodes, command range 0.4–0.8 m/s, observation noise and pushes disabled, saved friction/mass/motor randomization retained. Each checkpoint had five episodes starting at seed 42. The top two by completion, mean waypoint count, and tracking MAE received ten more episodes starting at seed 123. This is a preliminary comparison, not a robust generalization claim. Episodes within each batch share a random-number stream; these are not independent per-episode seed lists.

Original-run checkpoints were evaluated under the corrected arrival rule, not their historical environment. Their recorded results below are therefore current-environment comparisons.

| Run | Iteration | Course completions | Mean waypoints / 3 | Goal-directed speed (m/s) | Tracking MAE (m/s) |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 0/5 | 0.6 | 0.300 | 0.367 |
| Original | 200 | 0/5 | 1.2 | 0.160 | 0.482 |
| Original | 400 | 0/5 | 0.8 | 0.310 | 0.453 |
| Original | 600 | 1/5 | 1.6 | 0.408 | 0.315 |
| Original | 800 | 3/5 | 2.0 | 0.286 | 0.354 |
| Resumed | 400 | 0/5 | 0.0 | 0.176 | 0.494 |
| Resumed | 600 | 0/5 | 1.4 | 0.314 | 0.315 |
| Resumed | 800 | 2/5 | 1.4 | 0.173 | 0.525 |
| Resumed | 1000 | 3/5 | 2.4 | 0.417 | 0.279 |
| Resumed | 1200 | 3/5 | 2.2 | 0.628 | 0.191 |
| Resumed | 1400 | 3/5 | 2.6 | 0.392 | 0.252 |
| Resumed | 1600 | 4/5 | 2.4 | 0.632 | 0.157 |
| Resumed | 1800 | 3/5 | 2.2 | 0.331 | 0.316 |
| Resumed | 2000 | 1/5 | 2.0 | 0.321 | 0.420 |

Independent follow-up batch (seed 123):

| Resumed checkpoint | Completed | Physical falls | Heading failures | Timeouts without completion | Mean speed | Tracking MAE |
|---|---:|---:|---:|---:|---:|---:|
| 1600 | 7/10 | 0/10 | 3/10 | 0/10 | 0.464 m/s | 0.188 m/s |
| 1400 | 7/10 | 0/10 | 1/10 | 2/10 | 0.362 m/s | 0.258 m/s |

Checkpoint 1600 is the provisional choice for speed/tracking; checkpoint 1400 remains a useful alternative with less frequent heading failure in this follow-up batch. Both completed 70%, so neither establishes reliable navigation. The later checkpoint 2000 performed worse in the screening batch; more training has not produced monotonic improvement. Preserve earlier checkpoints and choose using task completion, not training iteration or reward alone. High returns can accompany a slow policy that stays alive without finishing.

No causal diagnosis of the performance dip was established. This review does not justify changing hyperparameters or stopping training solely on a five-episode comparison.

Per-episode records and exact settings: ../logs/waypoint_checkpoint_review/20261025_221329/. Aggregate data: ../logs/waypoint_checkpoint_review/20261025_221329/summary.json. Total: 90 evaluation episodes, zero checkpoint-load/evaluation errors.
