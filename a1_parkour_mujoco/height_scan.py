"""
height_scan.py
──────────────
Phase 4 terrain-height sensor: a yaw-aligned local height grid built on
MuJoCo ray queries (a MuJoCo analogue of the "scandots" in Cheng et al.,
Extreme Parkour, which sample a height map around the robot).

Frame and sample layout
-----------------------
* Origin: the robot base position projected onto the horizontal plane
  (world x, y of the freejoint base).
* Axes: yaw-aligned body frame. +x points forward along the base heading,
  +y points to the robot's left, +z is world up. Roll and pitch are
  deliberately ignored, so samples stay on a horizontal grid while the
  trunk rocks during the gait.
* Grid: the Cartesian product of ``x_points`` × ``y_points`` (metres, in the
  yaw frame). Flattened in row-major order with x as the slow index:
  ``index = ix * len(y_points) + iy``.

Each sample point casts one vertical ray straight down (direction
(0, 0, -1)), starting at ``base_z + ray_start_height`` in world z.

Output value (explicit reference height)
----------------------------------------
    h = clip(base_z - ref_offset - terrain_z, clip_lo, clip_hi)      [metres]

This is the same convention as the original teacher's ``measured_heights``
observation (``root_z - 0.3 - heights`` clipped to [-1, 1]):
* On flat ground at nominal base height (base_z ≈ ref_offset), h ≈ 0.
* Terrain HIGHER than the floor (a step or hurdle) gives NEGATIVE h.
* Terrain LOWER than the floor (a gap or a drop) gives POSITIVE h.

Invalid-ray handling
--------------------
A ray that hits nothing within ``max_ray_dist`` (for example, over a
bottomless gap or past the end of the world) is treated as terrain deeper
than the clip range: its value is ``clip_hi`` (``miss_value``). The output
never contains NaN or inf, because every value is clipped and a miss is
replaced before clipping. The per-ray hit mask from the most recent scan
is exposed as ``last_valid`` for diagnostics; it is NOT part of the
observation.

Self-exclusion
--------------
The robot's own geometry (every geom whose body is in the robot's
kinematic tree) must never be "seen" as terrain. MuJoCo's ``bodyexclude``
argument excludes only a single body, not a subtree, and the A1 model puts
its collision geoms in group 0, the same group as the floor. So during a
scan the sensor temporarily moves every robot geom into a geom group that
no non-robot geom uses, passes a ``geomgroup`` mask that disables that
group, and restores the original groups in a ``finally`` block. The
mutation lasts only for the duration of ``scan()``, and the env is
single-threaded per process, so rendering is unaffected.

Note: like every ``mj_ray`` query, fully transparent geoms (rgba alpha = 0)
are invisible to the sensor. Terrain must therefore be drawn with nonzero
alpha.

Update rate
-----------
``observe()`` refreshes the scan when ``step % update_every == 0`` or when
no cached scan exists (after ``reset()``), and otherwise returns the cached
values. With the default ``update_every = 1``, the scan is refreshed at every
policy step (50 Hz, 20 ms).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import mujoco

from .math_utils import euler_from_quat_wxyz


class HeightScanner:
    """Yaw-aligned vertical-ray height grid around a robot base."""

    def __init__(self, model: mujoco.MjModel, cfg, robot_body_id: int):
        self.model = model
        self.cfg = cfg

        xs = np.asarray(cfg.x_points, dtype=np.float64)
        ys = np.asarray(cfg.y_points, dtype=np.float64)
        if xs.ndim != 1 or ys.ndim != 1 or xs.size == 0 or ys.size == 0:
            raise ValueError("height_scan x_points and y_points must be nonempty 1-D sequences")
        if not (np.isfinite(xs).all() and np.isfinite(ys).all()):
            raise ValueError("height_scan grid points must be finite")
        lo, hi = cfg.clip
        if not lo < hi:
            raise ValueError("height_scan clip must satisfy lo < hi")
        if cfg.max_ray_dist <= 0 or cfg.update_every < 1:
            raise ValueError("height_scan max_ray_dist must be > 0 and update_every >= 1")

        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        # (N, 2) local sample offsets in the yaw frame; row-major, x slow.
        self.local_points = np.stack([gx.ravel(), gy.ravel()], axis=1)
        self.num_points = int(self.local_points.shape[0])
        self.grid_shape = (int(xs.size), int(ys.size))

        # Robot geoms = geoms whose body shares the robot body's kinematic root.
        root = int(model.body_rootid[robot_body_id])
        geom_root = model.body_rootid[model.geom_bodyid]
        self._robot_geom_ids = np.flatnonzero(geom_root == root).astype(np.int64)
        other_groups = set(int(g) for g in
                           model.geom_group[np.flatnonzero(geom_root != root)])
        free = [g for g in range(5, -1, -1) if g not in other_groups]
        if not free:
            raise ValueError("height_scan needs one geom group (0-5) unused by terrain geoms "
                             "to exclude the robot; all six are in use")
        self._exclude_group = free[0]
        self._geomgroup = np.ones(6, dtype=np.uint8)
        self._geomgroup[self._exclude_group] = 0

        # Preallocated ray buffers.
        self._pnt = np.zeros(3, dtype=np.float64)
        self._vec = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._geomid = np.zeros(1, dtype=np.int32)

        self.last_valid = np.zeros(self.num_points, dtype=bool)
        self.last_terrain_z = np.full(self.num_points, -np.inf)
        self._cache: Optional[np.ndarray] = None

    @property
    def miss_value(self) -> float:
        return float(self.cfg.clip[1])

    def reset(self) -> None:
        self._cache = None

    def sample_points_world(self, base_pos: np.ndarray, yaw: float) -> np.ndarray:
        """World XY of every sample point, shape (N, 2)."""
        c, s = math.cos(yaw), math.sin(yaw)
        lp = self.local_points
        wx = base_pos[0] + c * lp[:, 0] - s * lp[:, 1]
        wy = base_pos[1] + s * lp[:, 0] + c * lp[:, 1]
        return np.stack([wx, wy], axis=1)

    def scan(self, data: mujoco.MjData, base_pos: np.ndarray, yaw: float) -> np.ndarray:
        """Cast all rays now and return the clipped height vector (float64, shape (N,))."""
        cfg = self.cfg
        m = self.model
        xy = self.sample_points_world(base_pos, yaw)
        z0 = float(base_pos[2]) + cfg.ray_start_height
        terrain_z = np.full(self.num_points, -np.inf)
        valid = np.zeros(self.num_points, dtype=bool)

        saved = m.geom_group[self._robot_geom_ids].copy()
        m.geom_group[self._robot_geom_ids] = self._exclude_group
        try:
            pnt, vec, gid, gg = self._pnt, self._vec, self._geomid, self._geomgroup
            pnt[2] = z0
            for i in range(self.num_points):
                pnt[0] = xy[i, 0]
                pnt[1] = xy[i, 1]
                d = mujoco.mj_ray(m, data, pnt, vec, gg, 1, -1, gid)
                if 0.0 <= d <= cfg.max_ray_dist:
                    terrain_z[i] = z0 - d
                    valid[i] = True
        finally:
            m.geom_group[self._robot_geom_ids] = saved

        self.last_valid = valid
        self.last_terrain_z = terrain_z
        h = np.full(self.num_points, self.miss_value)
        h[valid] = float(base_pos[2]) - cfg.ref_offset - terrain_z[valid]
        return np.clip(h, cfg.clip[0], cfg.clip[1])

    def observe(self, data: mujoco.MjData, base_pos: np.ndarray, yaw: float, step: int) -> np.ndarray:
        """Decimated scan for observations: refresh every ``update_every`` steps."""
        if self._cache is None or step % self.cfg.update_every == 0:
            self._cache = self.scan(data, base_pos, yaw)
        return self._cache.copy()

    def scan_from_freejoint(self, data: mujoco.MjData) -> np.ndarray:
        """Convenience for tools/tests: base pose read from qpos[:7] of a freejoint robot."""
        _, _, yaw = euler_from_quat_wxyz(data.qpos[3:7])
        return self.scan(data, data.qpos[:3].copy(), yaw)
