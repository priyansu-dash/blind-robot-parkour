# Phase 3: waypoint tracking

Rollback source baseline: commit 175a172e69d2dc18d3fe6d9868a7177d823c49e2 on GitHub private_team/master, verified against the live remote before editing. Training logs and weights are ignored and remain local-only; a source rollback is not a remote checkpoint backup. Work is isolated on codex/phase3-waypoint-tracking.

The implementation plan puts waypoint tracking before height sensing and obstacles. This implementation adds an opt-in three-goal flat course, acceptance-radius advancement, terminal course success, heading relative to the current goal, goal-distance observation, and goal-directed world velocity metrics. Default flat mode remains 46 observations; waypoint mode uses 47. Train a new policy for this observation contract.

Research basis: Cheng et al., Extreme Parkour with Legged Robots, https://arxiv.org/html/2309.14341v1, section 3.1 equations 1–2: normalize waypoint minus position and reward the world-velocity inner product capped at command speed. The implementation uses that term in waypoint mode while retaining this project's CPG and other reward regularizers. This is a staged MuJoCo adaptation, not a reproduction of the paper's terrain curriculum, ROA, scandots, depth distillation, or reported scores.

Run: `python scripts/train.py --waypoints --num_envs 16 --max_iter 8000 --experiment a1_waypoint_v1`

The initial course is (2,0), (4,0.5), (6,0), radius 0.3 metres. Speed curriculum is disabled for this first navigation experiment. Saved environment config restores waypoint mode during evaluation. JSON reports course completion and waypoints reached. A timeout does not count as successful navigation.

Tests cover heading coordinates, observations, reward direction, advancement, terminal success, and reset. Short training checks verify execution only. Reliable learned traversal and comparison to zero-residual CPG remain empirical acceptance criteria before starting terrain sensing.
