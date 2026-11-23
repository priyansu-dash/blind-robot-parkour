"""Phase 5 obstacle terrain with a per-type difficulty curriculum.

Ported from the team's parkour environment (ppo branch, src/envs/quadruped_env.py), which follows
the Extreme Parkour terrain generator (Cheng et al., ICRA 2024, terrain.py and the game-inspired
level curriculum in legged_robot.py):

* Four terrain types: ``flat``, ``hurdle`` (a box across the course), ``step`` (the ground rises
  and stays raised) and ``gap`` (a trench). Each episode uses one type, sampled by weight.
* Difficulty levels 0 .. L-1 per type: size = lo + (hi - lo) * level / (L - 1). Defaults match the
  ported values: hurdle 3 -> 20 cm, step 2 -> 20 cm, gap 5 -> 40 cm.
* Curriculum, applied at reset from the previous episode of the same type: level up when the base
  got past the landing point (obstacle_x + promote_margin), level down when it never reached the
  obstacle (obstacle_x - demote_margin), otherwise unchanged.

Geometry. The A1 XML's floor plane is lowered to the pit depth and three boxes are added:

    runway   x in [-10, obstacle_x], top at z = 0
    landing  x in [obstacle_x + gap, ~20], top at z = step height (0 unless a step)
    hurdle   x in obstacle_x +- hurdle_length / 2, top at z = hurdle height (below the pit floor
             when unused)

All terrain changes move boxes (geom_pos) and never resize them. Moving world-body geoms at run
time does NOT update MuJoCo's static bounding-volume hierarchy (model.bvh_aabb, built at compile
time with every box top at or below z = 0), so the midphase would cull contacts with a raised step
or hurdle and feet would sink into it. ObstacleTerrain therefore disables the midphase
(mjDSBL_MIDPHASE); with three boxes the cost is negligible. Terrain geoms belong to the world body,
so they never collide with each other. Without a gap the runway is shifted RUNWAY_UNDERLAP metres
under the landing box, so there is no vertical seam at the obstacle edge for a foot to wedge in.
"""
import re
from typing import Optional

import mujoco
import numpy as np

TERRAIN_TYPES = ("flat", "hurdle", "step", "gap")
RUNWAY_START_X = -10.0
LANDING_END_X = 20.0
HALF_WIDTH = 8.0                 # terrain spans y in [-8, 8] m
HURDLE_HALF_Z = 0.15             # hurdle box is 0.30 m tall; only its top shows above the runway
SEAM_OVERLAP = 0.002             # runway/landing overlap when there is no gap
RUNWAY_UNDERLAP = 1.0            # runway shift under the landing box when there is no gap [m]
HURDLE_COLOR = "0.80 0.45 0.20 1"


def validate(cfg) -> None:
    unknown = [t for t in cfg.types if t not in TERRAIN_TYPES]
    if unknown:
        raise ValueError(f"unknown terrain types {unknown}; choose from {TERRAIN_TYPES}")
    if len(cfg.types) == 0 or len(cfg.weights) != len(cfg.types):
        raise ValueError("terrain.types and terrain.weights must be nonempty and the same length")
    if min(cfg.weights) < 0 or sum(cfg.weights) <= 0:
        raise ValueError("terrain.weights must be nonnegative with a positive sum")
    if cfg.num_levels < 2:
        raise ValueError("terrain.num_levels must be at least 2")
    if not 0 <= cfg.initial_level < cfg.num_levels:
        raise ValueError("terrain.initial_level must lie in [0, num_levels)")
    if cfg.fixed_type and cfg.fixed_type not in TERRAIN_TYPES:
        raise ValueError(f"terrain.fixed_type must be one of {TERRAIN_TYPES}")
    if cfg.fixed_level >= cfg.num_levels:
        raise ValueError("terrain.fixed_level must be < num_levels")
    if max(cfg.hurdle_height[1], cfg.step_height[1]) > 2 * HURDLE_HALF_Z:
        raise ValueError("hurdle and step heights above 0.30 m are not supported")
    if cfg.gap_width[1] >= LANDING_END_X - cfg.obstacle_x - 1.0:
        raise ValueError("gap too wide for the landing platform")


def terrain_xml(base_xml: str, cfg) -> str:
    """Return the robot XML with the floor lowered to the pit depth and the terrain boxes added."""
    floor = re.search(r'<geom name="floor"[^>]*/>', base_xml)
    if floor is None:
        raise RuntimeError('terrain needs a <geom name="floor" .../> in the model XML')
    tag = floor.group(0)
    if " pos=" in tag:
        raise RuntimeError("terrain expects the floor plane at the origin (no pos attribute)")
    depth = float(cfg.pit_depth)
    lowered = tag.replace("/>", f' pos="0 0 {-depth:g}"/>')
    run_half = (cfg.obstacle_x - RUNWAY_START_X) / 2
    land_half = (LANDING_END_X - cfg.obstacle_x) / 2
    land_half_z = depth / 2 + 2 * HURDLE_HALF_Z
    boxes = (
        f'<geom name="terrain_runway" type="box" pos="{RUNWAY_START_X + run_half:g} 0 {-depth / 2:g}" '
        f'size="{run_half:g} {HALF_WIDTH:g} {depth / 2:g}" material="groundplane" friction="1.0 0.02 0.01"/>'
        f'<geom name="terrain_landing" type="box" pos="{cfg.obstacle_x + land_half:g} 0 {-land_half_z:g}" '
        f'size="{land_half:g} {HALF_WIDTH:g} {land_half_z:g}" material="groundplane" friction="1.0 0.02 0.01"/>'
        f'<geom name="terrain_hurdle" type="box" pos="{cfg.obstacle_x:g} 0 {-depth - 0.05 - HURDLE_HALF_Z:g}" '
        f'size="{cfg.hurdle_length / 2:g} {HALF_WIDTH:g} {HURDLE_HALF_Z:g}" rgba="{HURDLE_COLOR}" '
        f'friction="1.0 0.02 0.01"/>'
    )
    return base_xml[:floor.start()] + lowered + boxes + base_xml[floor.end():]


def obstacle_size(cfg, kind: str, level: int) -> float:
    """Hurdle height, step height or gap width at a level; 0 for flat."""
    if kind == "flat":
        return 0.0
    lo, hi = {"hurdle": cfg.hurdle_height, "step": cfg.step_height, "gap": cfg.gap_width}[kind]
    return float(lo + (hi - lo) * level / (cfg.num_levels - 1))


# Segment G: level window around the runner's top level for one obstacle type.
WINDOW_P_TOP = 0.4        # exactly the top level (the level being tested for promotion)
WINDOW_P_NEAR = 0.35      # one of the two levels below it
# remaining 0.25: uniform over 0 .. top (keeps the easy levels in the mix against forgetting)


def sample_window_level(top: int, u1: float, u2: float) -> int:
    """Level from the window distribution, given two uniform [0, 1) numbers."""
    top = max(0, int(top))
    if u1 < WINDOW_P_TOP or top == 0:
        return top
    if u1 < WINDOW_P_TOP + WINDOW_P_NEAR:
        lo = max(0, top - 2)
        return int(lo + min(int(u2 * (top - lo)), top - lo - 1))
    return int(min(int(u2 * (top + 1)), top))


class ObstacleTerrain:
    """Per-environment terrain state: current type and level, geometry and curriculum."""

    def __init__(self, model: mujoco.MjModel, cfg):
        validate(cfg)
        self.model = model
        self.cfg = cfg
        ids = {}
        for name in ("terrain_runway", "terrain_landing", "terrain_hurdle"):
            gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            if gid < 0:
                raise RuntimeError(f"terrain geom {name} missing; build the model with terrain_xml()")
            ids[name] = gid
        floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self._terrain_geoms = set(ids.values()) | ({floor} if floor >= 0 else set())
        # Static BVH goes stale when the boxes move (module docstring): use the broadphase only.
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_MIDPHASE)
        self._runway = ids["terrain_runway"]
        self._runway_pos0 = model.geom_pos[self._runway].copy()
        self._landing = ids["terrain_landing"]
        self._hurdle = ids["terrain_hurdle"]
        self._landing_half_x = float(model.geom_size[self._landing][0])
        self._landing_half_z = float(model.geom_size[self._landing][2])
        start = cfg.fixed_level if cfg.fixed_level >= 0 else cfg.initial_level
        self.levels = {t: int(start) for t in TERRAIN_TYPES}
        weights = np.asarray(cfg.weights, dtype=float)
        self._probs = weights / weights.sum()
        self.kind = "flat"
        self.level = 0
        self.gap = 0.0
        self.step_h = 0.0
        self.hurdle_h = 0.0
        self.max_x = -np.inf
        self._episode_open = False
        self.apply("flat", 0)

    # -- curriculum ------------------------------------------------------------------------
    @property
    def landing_x(self) -> float:
        return float(self.cfg.obstacle_x + self.cfg.promote_margin)

    @property
    def crossed(self) -> bool:
        """True once the base has passed the landing point in this episode (obstacle types)."""
        return self.kind != "flat" and self.max_x >= self.landing_x

    def end_episode(self) -> Optional[int]:
        """Apply the level rule to the episode that just ended. Returns the level change."""
        if not self._episode_open:
            return None
        self._episode_open = False
        if self.kind == "flat" or not self.cfg.curriculum or self.cfg.fixed_level >= 0:
            return 0
        old = self.levels[self.kind]
        if self.max_x >= self.landing_x:
            new = min(self.cfg.num_levels - 1, old + 1)
        elif self.max_x < self.cfg.obstacle_x - self.cfg.demote_margin:
            new = max(0, old - 1)
        elif self.kind == "gap" and getattr(self.cfg, "gap_demote", False):
            new = max(0, old - 1)       # reached the gap but did not land beyond it
        else:
            new = old
        self.levels[self.kind] = new
        return new - old

    def start_episode(self, level_tops: Optional[dict] = None) -> str:
        """Close the previous episode, pick this episode's type, and set the geometry.

        level_tops (segment G, adaptive levels): {type: top level} from the runner. For a type in
        it, the level is drawn by sample_window_level instead of the per-environment rule."""
        self.end_episode()
        if self.cfg.fixed_type:
            kind = self.cfg.fixed_type
        else:
            # Global NumPy stream (seeded by train.py / the evaluator), like route sampling.
            kind = self.cfg.types[int(np.random.choice(len(self.cfg.types), p=self._probs))]
        level = self.levels[kind]
        if getattr(self.cfg, "uniform_levels", False) and self.cfg.fixed_level < 0:
            level = int(np.random.randint(self.cfg.num_levels))
        if level_tops and kind in level_tops and self.cfg.fixed_level < 0:
            level = sample_window_level(int(level_tops[kind]), np.random.random(), np.random.random())
        self.apply(kind, level)
        self.max_x = -np.inf
        self._episode_open = True
        return kind

    def track(self, base_x: float) -> None:
        if base_x > self.max_x:
            self.max_x = float(base_x)

    def in_zone(self, base_x: float) -> bool:
        """True in the obstacle zone of an obstacle episode (terrain reward)."""
        return (self.kind != "flat" and
                self.cfg.obstacle_x - self.cfg.zone_before <= base_x <= self.landing_x)

    def is_terrain_geom(self, gid: int) -> bool:
        return gid in self._terrain_geoms

    # -- geometry ----------------------------------------------------------------------------
    def apply(self, kind: str, level: int) -> None:
        if kind not in TERRAIN_TYPES:
            raise ValueError(kind)
        size = obstacle_size(self.cfg, kind, level)
        self.kind, self.level = kind, int(level)
        self.gap = size if kind == "gap" else 0.0
        self.step_h = size if kind == "step" else 0.0
        self.hurdle_h = size if kind == "hurdle" else 0.0
        ox = float(self.cfg.obstacle_x)
        start = ox + self.gap if self.gap > 0 else ox - SEAM_OVERLAP
        self.model.geom_pos[self._landing] = (start + self._landing_half_x, 0.0,
                                              self.step_h - self._landing_half_z)
        # No gap: slide the runway under the landing box (removes the seam at obstacle_x).
        runway = self._runway_pos0.copy()
        if self.gap <= 0:
            runway[0] += RUNWAY_UNDERLAP
        self.model.geom_pos[self._runway] = runway
        # Unused hurdle: buried below the pit floor, so it cannot form a false floor in a gap.
        top = self.hurdle_h if self.hurdle_h > 0 else -(float(self.cfg.pit_depth) + 0.05)
        self.model.geom_pos[self._hurdle] = (ox, 0.0, top - HURDLE_HALF_Z)

    def edges(self):
        """Obstacle edge x positions in course order: hurdle front and back faces, the step edge,
        or both gap lips; empty on flat."""
        ox = float(self.cfg.obstacle_x)
        if self.kind == "hurdle":
            half = float(self.cfg.hurdle_length) / 2
            return [ox - half, ox + half]
        if self.kind == "step":
            return [ox]
        if self.kind == "gap":
            return [ox, ox + float(self.gap)]
        return []

    def obstacle_top(self) -> float:
        """Height of the obstacle top: hurdle or step height; 0 for gaps and flat."""
        return float(self.hurdle_h if self.kind == "hurdle" else self.step_h if self.kind == "step" else 0.0)

    def surface_height(self, x: float, fill_gap: bool = True) -> float:
        """Running-surface height at x (exact, from the geometry). With fill_gap the trench counts
        as surface level 0, so the height above ground stays meaningful while jumping a gap."""
        ox = float(self.cfg.obstacle_x)
        if self.gap > 0 and ox < x < ox + self.gap:
            return 0.0 if fill_gap else -float(self.cfg.pit_depth)
        h = self.step_h if x >= ox + self.gap else 0.0
        if self.hurdle_h > 0 and abs(x - ox) <= self.cfg.hurdle_length / 2:
            h = max(h, self.hurdle_h)
        return float(h)

    def info(self) -> dict:
        return {"terrain_type": self.kind, "terrain_level": self.level,
                "terrain_size": obstacle_size(self.cfg, self.kind, self.level),
                "terrain_crossed": bool(self.crossed)}
