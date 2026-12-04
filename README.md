# Blind Robot Parkour

A reinforcement-learning controller for the Unitree A1 quadruped, simulated in MuJoCo and trained with PPO. The robot follows waypoint routes at commanded speeds and crosses hurdles, steps and gaps. The policy sees joint states, body motion and a local terrain height scan; it has no camera.

## Results (final policy, reserved test seeds)

| Task | Score |
|---|---|
| Obstacle course success (hurdles, steps, gaps; 0.5–0.8 m/s commands) | **0.938** |
| Hardest obstacle levels (6–9) | **0.96** |
| Flat waypoint route suite completion | **1.00** |
| Obstacle success at 1.6 m/s commands | **0.971** |

Details: [phase_5_plus/H_gate.md](phase_5_plus/H_gate.md).

## Progress

### 1. Learning to walk
A central pattern generator plus a learned residual, trained from scratch on flat ground. Early training (left) vs the final gait at 1.2 m/s (right).

<p><img src="documentation/gifs/01_walk_early.gif" width="380"> <img src="documentation/gifs/02_walk_final.gif" width="380"></p>

### 2. Waypoint navigation
The policy follows random multi-waypoint routes at commanded speeds. Left: top view of the planned route (orange) and the actual path (blue).

<img src="documentation/gifs/03_waypoints.gif" width="640">

### 3. Terrain height scan
A grid of 132 height rays around the robot (right: the scan as the policy sees it, red = raised terrain), shown here on a ramp.

<img src="documentation/gifs/04_height_scan.gif" width="640">

### 4. First obstacle training
The same hurdle before training (left: gait generator only, no learned action) and after the first obstacle curriculum (right).

<img src="documentation/gifs/05_hurdle_before_after.gif" width="720">

### 5. Final policy, hardest level (9)
Each clip: the policy at the start of the obstacle work (left) vs the final policy (right).

| Hurdle | Step |
|---|---|
| <img src="documentation/gifs/06_final_hurdle_L9.gif" width="400"> | <img src="documentation/gifs/07_final_step_L9.gif" width="400"> |
| **Gap** | **Flat waypoint route** |
| <img src="documentation/gifs/08_final_gap_L9.gif" width="400"> | <img src="documentation/gifs/09_final_route.gif" width="400"> |

## What was built

- **Waypoint navigation:** a route-following locomotion policy with random routes and curriculum ramps ([documentation/waypoint_iter2.md](documentation/waypoint_iter2.md)).
- **Terrain perception:** a height-scan sensor. The network is widened from the walking policy with zero-initialised weights, so the start is bit-identical to the parent ([documentation/phase4_height_scan.md](documentation/phase4_height_scan.md)).
- **Obstacle traversal:** a terrain curriculum, plus a fix for a MuJoCo contact bug (stale midphase volumes) found during the work. Later steps added a privileged critic, success bootstrapping, adaptive level selection, gap-specific rewards and a hind-leg scrape penalty ([phase_5_plus/README.md](phase_5_plus/README.md), [documentation/phase5_handoff.md](documentation/phase5_handoff.md)).
- **Tooling:** multi-process vectorised environments (28 cores), evaluators with separate selection, confirmation and final-test seed ranges, jump metrics, and a height-scan visualiser. The repo has about 180 unit tests.

Overview of the techniques: [documentation/concepts_used.md](documentation/concepts_used.md). Commands: [run_guide.md](run_guide.md).

## Running

```bash
pip install mujoco torch numpy
python -m unittest discover -s tests -t .
python scripts/train.py --help
python scripts/eval_terrain.py --help
```

Trained weights: `checkpoints/a1_checkpoints_final.zip` holds the final policy and the main comparison checkpoints. Unzip it in the repository root (`unzip checkpoints/a1_checkpoints_final.zip`); `CHECKPOINTS.md` inside lists each checkpoint and the commands that reproduce the results. Training logs and full-length videos are not included.

## Credits

This project started as a group course project (Robot Autonomy, group 08, with Nikilesh Thotamsetty). The waypoint work and Phase 5 onward (obstacle traversal and segments A–H) are by [priyansu-dash](https://github.com/priyansu-dash).
