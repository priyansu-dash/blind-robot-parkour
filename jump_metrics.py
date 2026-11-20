"""Phase-5.1 jump metrics for obstacle episodes (evaluation only; training does not use this module).

Per episode, `JumpTracker` records how the robot meets the obstacle:

  approach_speed    mean forward base speed [m/s] while the base is between 0.75 m and 0.25 m before
                    the first obstacle edge (about the last 0.5 m before the front feet reach it).
                    Also measured on flat, against the same x position.
  peak_over_top     highest base height above the obstacle top [m] while the base is within 0.3 m of
                    the obstacle (hurdle or step top; the running surface for a gap). NaN on flat.
  flight_max_s      longest stretch with no robot-terrain contact at all [s], counted while the base
                    is in the obstacle window (same window as peak_over_top). 0 = no flight phase.
  flight_total_s    total time in flight inside that window [s].
  takeoff_front_m   distance from the first edge to the last contact of each front foot before that
                    foot passes the edge, averaged over the front feet that passed it [m].
  takeoff_hind_m    the same for the hind feet.
  edge_touchdowns   foot touchdowns within EDGE_RADIUS (5 cm, along x) of any edge. A touchdown is a
                    contact onset after at least MIN_GAP_STEPS policy steps without contact, so
                    one-step contact flicker is not counted twice.
  riser_hits        contact onsets (same debounce) of any robot geom on a terrain face whose normal
                    is mostly horizontal (|n_z| < 0.5): hurdle sides, the step riser, gap walls,
                    and box corners. A robot stuck at an obstacle collects many of these.
  flight_rate       (per cell) fraction of episodes with a flight of at least FLIGHT_MIN_S.
  fail_where        approach / obstacle / landing / after / none (success). "approach": the base never
                    got within 0.1 m of the first edge; "obstacle": it did not pass the last edge;
                    "landing": past the last edge but short of the landing point; "after": past the
                    landing point but the episode still failed.
  fail_cause        gap_fall / riser_hit / edge_slip / <terminal>, first match in that order, for
                    failed episodes; "" on success. gap_fall: a foot or the base dropped below the
                    running surface in a gap episode; edge_slip: at least one edge touchdown.

Edges, from the ObstacleTerrain geometry: hurdle front and back faces (x = obstacle_x -+ length/2),
step edge (obstacle_x), gap lips (obstacle_x and obstacle_x + gap width).
"""
import math

import mujoco
import numpy as np

EDGE_RADIUS = 0.05
APPROACH_WINDOW = (0.75, 0.25)       # base x in [edge - 0.75, edge - 0.25]
OBSTACLE_MARGIN = 0.3                # obstacle window: [first edge - 0.3, last edge + 0.3]
RISER_NZ = 0.5
GAP_FALL_DEPTH = 0.05                # below the running surface by this much = in the trench
FOOT_RADIUS = 0.022
MIN_GAP_STEPS = 2                    # debounce for touchdown and riser-hit onsets (40 ms)
FLIGHT_MIN_S = 0.04                  # a flight phase must last at least two policy steps
METRIC_KEYS = ("approach_speed", "peak_over_top", "flight_max_s", "flight_total_s",
               "takeoff_front_m", "takeoff_hind_m", "edge_touchdowns", "riser_hits")


def obstacle_edges(terrain):
    """(edge x positions in course order, obstacle top height) for the current terrain."""
    ox = float(terrain.cfg.obstacle_x)
    if terrain.kind == "hurdle":
        half = float(terrain.cfg.hurdle_length) / 2
        return [ox - half, ox + half], float(terrain.hurdle_h)
    if terrain.kind == "step":
        return [ox], float(terrain.step_h)
    if terrain.kind == "gap":
        return [ox, ox + float(terrain.gap)], 0.0
    return [], 0.0


class JumpTracker:
    """Feed one `update` per policy step; read `result()` at the end of the episode."""

    def __init__(self, kind, edges, top, landing_x, reference_x, dt):
        self.kind, self.edges, self.top = kind, list(edges), float(top)
        self.landing_x, self.dt = float(landing_x), float(dt)
        first = self.edges[0] if self.edges else float(reference_x)
        self.first_edge = first
        self.approach = (first - APPROACH_WINDOW[0], first - APPROACH_WINDOW[1])
        self.window = ((self.edges[0] - OBSTACLE_MARGIN, self.edges[-1] + OBSTACLE_MARGIN)
                       if self.edges else None)
        self._speeds = []
        self.peak = -math.inf
        self.flight_run = self.flight_max = self.flight_total = 0.0
        self.last_contact_x = [None] * 4     # last stance x of each foot before it passes the edge
        self.takeoff = [None] * 4
        self.off_steps = [MIN_GAP_STEPS] * 4     # steps since each foot last touched terrain
        self.riser_off = MIN_GAP_STEPS
        self.edge_touchdowns = 0
        self.riser_hits = 0
        self.gap_fall = False
        self.max_x = -math.inf

    def update(self, base_x, base_z, base_vx, foot_x, foot_z, foot_contact, any_contact, riser_contact):
        self.max_x = max(self.max_x, base_x)
        if self.approach[0] <= base_x <= self.approach[1]:
            self._speeds.append(base_vx)
        in_window = self.window is not None and self.window[0] <= base_x <= self.window[1]
        if in_window:
            self.peak = max(self.peak, base_z - self.top)
        if in_window and not any_contact:
            self.flight_run += self.dt
            self.flight_total += self.dt
            self.flight_max = max(self.flight_max, self.flight_run)
        else:
            self.flight_run = 0.0
        for i in range(4):
            if self.edges and self.takeoff[i] is None:
                if foot_contact[i] and foot_x[i] < self.first_edge:
                    self.last_contact_x[i] = foot_x[i]
                elif foot_x[i] > self.first_edge + EDGE_RADIUS and self.last_contact_x[i] is not None:
                    self.takeoff[i] = self.first_edge - self.last_contact_x[i]
            if foot_contact[i]:
                if (self.off_steps[i] >= MIN_GAP_STEPS
                        and any(abs(foot_x[i] - e) <= EDGE_RADIUS for e in self.edges)):
                    self.edge_touchdowns += 1
                self.off_steps[i] = 0
            else:
                self.off_steps[i] += 1
            if (self.kind == "gap" and self.edges[0] < foot_x[i] < self.edges[1]
                    and foot_z[i] - FOOT_RADIUS < -GAP_FALL_DEPTH):
                self.gap_fall = True
        if self.kind == "gap" and self.edges[0] < base_x < self.edges[1] and base_z < 0.0:
            self.gap_fall = True
        if riser_contact:
            if self.riser_off >= MIN_GAP_STEPS:
                self.riser_hits += 1
            self.riser_off = 0
        else:
            self.riser_off += 1

    def result(self, terminal):
        def mean(vals):
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else float("nan")

        out = dict(
            approach_speed=mean(self._speeds),
            peak_over_top=self.peak if math.isfinite(self.peak) else float("nan"),
            flight_max_s=self.flight_max if self.edges else float("nan"),
            flight_total_s=self.flight_total if self.edges else float("nan"),
            takeoff_front_m=mean(self.takeoff[:2]) if self.edges else float("nan"),
            takeoff_hind_m=mean(self.takeoff[2:]) if self.edges else float("nan"),
            edge_touchdowns=self.edge_touchdowns, riser_hits=self.riser_hits)
        if terminal == "success":
            out.update(fail_where="none", fail_cause="")
            return out
        if not self.edges:
            where = "approach" if self.max_x < self.first_edge else "after"
        elif self.max_x < self.edges[0] - 0.1:
            where = "approach"
        elif self.max_x < self.edges[-1]:
            where = "obstacle"
        elif self.max_x < self.landing_x:
            where = "landing"
        else:
            where = "after"
        if not self.edges:
            cause = terminal       # flat: a corner contact at the box seam is not a riser failure
        else:
            cause = ("gap_fall" if self.gap_fall else "riser_hit" if self.riser_hits else
                     "edge_slip" if self.edge_touchdowns else terminal)
        out.update(fail_where=where, fail_cause=cause)
        return out


def tracker_for(env):
    t = env._terrain
    edges, top = obstacle_edges(t)
    return JumpTracker(t.kind, edges, top, t.landing_x, float(t.cfg.obstacle_x), env.policy_dt)


def observe(env):
    """Extract the per-step inputs of JumpTracker.update from an A1FlatEnv with terrain."""
    data, terrain = env.data, env._terrain
    feet = env._ordered_foot_geom_ids
    foot_contact = [False] * 4
    any_contact = riser = False
    for ci in range(data.ncon):
        con = data.contact[ci]
        g1, g2 = int(con.geom1), int(con.geom2)
        t1, t2 = terrain.is_terrain_geom(g1), terrain.is_terrain_geom(g2)
        if t1 == t2:
            continue                       # robot-robot (or terrain-terrain) contact
        any_contact = True
        robot = g2 if t1 else g1
        if robot in feet:
            foot_contact[feet.index(robot)] = True
        if abs(float(con.frame[2])) < RISER_NZ:
            riser = True
    pos = data.geom_xpos[feet]
    return dict(base_x=float(data.qpos[0]), base_z=float(data.qpos[2]), base_vx=float(data.qvel[0]),
                foot_x=[float(p[0]) for p in pos], foot_z=[float(p[2]) for p in pos],
                foot_contact=foot_contact, any_contact=any_contact, riser_contact=riser)


def summarize_cell(records):
    """Mean metrics (NaN-aware) and failure-cause counts for one (policy, type, level) cell."""
    out = {}
    for k in METRIC_KEYS:
        vals = np.array([r[k] for r in records], dtype=float)
        vals = vals[np.isfinite(vals)]
        out[k] = round(float(vals.mean()), 4) if len(vals) else None
    fails = [r for r in records if r["fail_where"] != "none"]
    flights = [r["flight_max_s"] for r in records if math.isfinite(r["flight_max_s"])]
    out["flight_rate"] = round(float(np.mean([f >= FLIGHT_MIN_S - 1e-9 for f in flights])), 4) if flights else None
    out["fail_cause"] = {c: sum(r["fail_cause"] == c for r in fails) for c in sorted({r["fail_cause"] for r in fails})}
    out["fail_where"] = {w: sum(r["fail_where"] == w for r in fails) for w in sorted({r["fail_where"] for r in fails})}
    return out
