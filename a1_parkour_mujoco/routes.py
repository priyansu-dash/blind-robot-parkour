"""
routes.py
─────────
Phase 3 iteration 2: reproducible training-only route sampling.

Course frame: origin at the robot's reset XY position, +x along the reset yaw.
Goal i sits at a cumulative forward advance x_i (segment advances drawn from
``segment_x_range``).  Odd-indexed goals (the "middle" goals of the original
zig-zag) receive a lateral offset whose magnitude is bounded by the
curriculum; other goals receive a small lateral jitter.  The whole course is
then rotated by an initial bearing in ±``bearing_max_deg`` and expressed in
world coordinates.

With 3 goals and level 0, the sampler produces the gentle iteration-1 family
(middle offset ≤ 0.5 m, both sides).  Level 1 bounds the middle offset at
``offset_max`` (1.4 m by default, deliberately above the 1.2 m validation
course so that course is interior to the training distribution).

Rejected samples: goals closer than ``min_goal_spacing``, turns at a waypoint
above ``max_turn_deg`` (the heading-error termination at ~90° would otherwise
fire at the instant the goal switches), and routes whose path length exceeds
``feasible_time_fraction × episode_length × feasible_speed`` (i.e. not
completable inside the horizon at the slowest commanded speed).
"""

import math
from typing import Optional, Tuple

import numpy as np


def route_offset_bound(route_cfg, level: float) -> float:
    level = float(np.clip(level, 0.0, 1.0))
    return route_cfg.offset_start + level * (route_cfg.offset_max - route_cfg.offset_start)


def route_path_length(points: np.ndarray, start_xy: np.ndarray) -> float:
    pts = np.vstack([np.asarray(start_xy, dtype=float)[None, :], np.asarray(points, dtype=float)])
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def route_max_turn(points: np.ndarray, start_xy: np.ndarray, start_yaw: float) -> float:
    """Largest absolute heading change [rad] required: initial bearing vs. reset yaw, then at each goal."""
    pts = np.vstack([np.asarray(start_xy, dtype=float)[None, :], np.asarray(points, dtype=float)])
    headings = [math.atan2(d[1], d[0]) for d in np.diff(pts, axis=0)]
    prev = [start_yaw] + headings[:-1]
    return max(abs(math.atan2(math.sin(h - p), math.cos(h - p))) for h, p in zip(headings, prev))


def route_is_feasible(points, start_xy, start_yaw, route_cfg, episode_length_s: float) -> Tuple[bool, str]:
    pts = np.asarray(points, dtype=float)
    full = np.vstack([np.asarray(start_xy, dtype=float)[None, :], pts])
    spacing = np.linalg.norm(np.diff(full, axis=0), axis=1)
    if spacing.min() < route_cfg.min_goal_spacing:
        return False, "goal spacing"
    if route_max_turn(pts, start_xy, start_yaw) > math.radians(route_cfg.max_turn_deg):
        return False, "turn"
    budget = route_cfg.feasible_time_fraction * episode_length_s * route_cfg.feasible_speed
    if route_path_length(pts, start_xy) > budget:
        return False, "length"
    return True, ""


def sample_route(rng: np.random.Generator, route_cfg, level: float, start_xy, start_yaw: float,
                 episode_length_s: float, offset_bound: Optional[float] = None) -> np.ndarray:
    """Sample one feasible course as an (n_goals, 2) world-frame array."""
    bound = route_offset_bound(route_cfg, level) if offset_bound is None else float(offset_bound)
    start_xy = np.asarray(start_xy, dtype=float)
    for _ in range(route_cfg.max_resample):
        advances = rng.uniform(*route_cfg.segment_x_range, size=route_cfg.n_goals)
        x = np.cumsum(advances)
        y = np.empty(route_cfg.n_goals)
        for i in range(route_cfg.n_goals):
            if i % 2 == 1:
                y[i] = rng.choice([-1.0, 1.0]) * rng.uniform(0.0, bound)
            else:
                y[i] = rng.uniform(-route_cfg.lateral_jitter, route_cfg.lateral_jitter)
        bearing = math.radians(rng.uniform(-route_cfg.bearing_max_deg, route_cfg.bearing_max_deg))
        theta = start_yaw + bearing
        rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
        points = np.stack([x, y], axis=1) @ rot.T + start_xy
        ok, _ = route_is_feasible(points, start_xy, start_yaw, route_cfg, episode_length_s)
        if ok:
            return points
    # Deterministic, always-feasible fallback: the gentle iteration-1 course in the start frame.
    rot = np.array([[math.cos(start_yaw), -math.sin(start_yaw)], [math.sin(start_yaw), math.cos(start_yaw)]])
    return np.array([[2.0, 0.0], [4.0, 0.5], [6.0, 0.0]])[: route_cfg.n_goals] @ rot.T + start_xy


def cross_track_error(position_xy, segment_start, segment_end) -> float:
    """Distance from the position to the segment the robot is currently traversing."""
    p, a, b = (np.asarray(v, dtype=float) for v in (position_xy, segment_start, segment_end))
    ab = b - a
    denom = float(np.dot(ab, ab))
    t = 0.0 if denom < 1e-12 else float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))
