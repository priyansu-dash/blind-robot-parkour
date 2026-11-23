"""
env.py
──────
A1FlatEnv — MuJoCo flat-ground walking environment for the teacher policy.

Design closely follows legged_robot.py from the extreme-parkour codebase:
  • Proprioceptive observation (43 dims: ang_vel, gravity, dof_pos, dof_vel, last_action, cmd_vel_x)
  • Reward formulation matching extreme-parkour teacher (tracking_goal_vel, lin_vel_z, ang_vel_xy,
    orientation, dof_acc, action_rate, torques, collision, dof_error)
  • PD controller converting policy action offsets to motor torques
  • Domain randomisation: friction, base mass, random pushes, motor strength
  • Full MuJoCo integration with freejoint base and 12 actuated joints
"""

import os
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import mujoco

from .config import A1EnvConfig, DEFAULT_JOINT_ANGLES, A1_DOF_NAMES
from .height_scan import HeightScanner
from . import terrain as terrain_mod
from .math_utils import (
    euler_from_quat_wxyz,
    quat_rotate_inverse,
)
from .routes import sample_route, cross_track_error


def _find_model(path: str) -> str:
    """Resolve model XML path."""
    if os.path.isabs(path) and os.path.exists(path):
        return path
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        path,
        os.path.join(here, path),
        os.path.join(here, "..", path),
        os.path.join(here, "..", "..", path),
    ]
    for c in candidates:
        norm = os.path.normpath(c)
        if os.path.exists(norm):
            return norm
    raise FileNotFoundError(
        f"Cannot find MuJoCo model at '{path}'. Searched:\n  " + "\n  ".join(candidates)
    )


class A1FlatEnv:
    """
    MuJoCo environment for A1 quadruped flat-ground walking.
    """

    PENALISE_BODY_KEYWORDS = ("thigh", "calf", "trunk", "base", "hip")
    FOOT_NAMES = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")

    def __init__(self, cfg: Optional[A1EnvConfig] = None, render: bool = False):
        self.cfg = cfg or A1EnvConfig()
        if self.cfg.waypoint.enabled:
            points = np.asarray(self.cfg.waypoint.points, dtype=float)
            if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
                raise ValueError("Waypoints must be a nonempty finite sequence of XY positions")
            if self.cfg.waypoint.acceptance_radius <= 0:
                raise ValueError("Waypoint acceptance radius must be positive")
        self._render = render

        # Load MuJoCo model
        resolved_path = _find_model(self.cfg.model_path)
        self._terrain = None
        if getattr(getattr(self.cfg, "terrain", None), "enabled", False):
            # Phase 5: lowered floor plus runway / landing / hurdle boxes (terrain.py).
            with open(resolved_path) as f:
                xml = terrain_mod.terrain_xml(f.read(), self.cfg.terrain)
            self.model = mujoco.MjModel.from_xml_string(xml)
        else:
            self.model = mujoco.MjModel.from_xml_path(resolved_path)
        self.data = mujoco.MjData(self.model)

        # Set physics timestep and gravity from config
        if hasattr(self.cfg, "sim"):
            self.model.opt.timestep = self.cfg.sim.dt
            self.model.opt.gravity[:] = self.cfg.sim.gravity

        self.renderer = None
        if self._render:
            try:
                self.renderer = mujoco.Renderer(self.model)
            except Exception:
                self.renderer = None

        # Parse joints and actuator mappings
        self._parse_joints()
        if getattr(getattr(self.cfg, "terrain", None), "enabled", False):
            self._terrain = terrain_mod.ObstacleTerrain(self.model, self.cfg.terrain)
        self._height_scanner = None
        if getattr(getattr(self.cfg, "height_scan", None), "enabled", False):
            self._height_scanner = HeightScanner(self.model, self.cfg.height_scan, self._trunk_body_id)

        # Default joint positions in policy order
        self._default_dof_pos = np.array(
            [DEFAULT_JOINT_ANGLES.get(n, 0.0) for n in self._dof_names],
            dtype=np.float64,
        )

        # Simulation parameters
        self.policy_dt = self.cfg.policy_dt
        self.max_steps = self.cfg.max_episode_steps
        self.num_dof = len(self._dof_names)

        # Domain randomisation buffers
        self._init_dr_buffers()

        # Episode state
        self._last_action = np.zeros(self.num_dof, dtype=np.float64)
        self._last_dof_vel = np.zeros(self.num_dof, dtype=np.float64)
        self._last_torques = np.zeros(self.num_dof, dtype=np.float64)
        self._step_count = 0
        self._episode_steps = 0
        self._phase = 0.0
        self._cmd_vel_x = 0.5
        self._push_countdown = 0
        self._command_countdown = 0
        self._feet_air_time = np.zeros(4, dtype=np.float64)
        self._last_contacts = np.ones(4, dtype=bool)
        self._effective_freq = getattr(self.cfg.control, "cpg_freq", 3.0)

        # Values set by the trainer at run time (VecA1FlatEnv.set_runtime); defaults = off.
        self._runtime: Dict[str, float] = {"prior_weight": 1.0, "speed_cap": 0.0, "penalty_ramp": 1.0}

        self._episode_sums: Dict[str, float] = {}
        # Phase 5 terrain reward state (only used with terrain.shaping).
        self._shaping = bool(getattr(getattr(self.cfg, "terrain", None), "enabled", False)
                             and getattr(self.cfg.terrain, "shaping", False))
        self._progress_hist: List[float] = []
        self._cross_paid = False

        # Phase 3 iteration 2: training-only route sampling. The sampled course is written
        # into this instance's cfg.waypoint.points at reset, so goal logic, the viewer and
        # the recorder read it unchanged. VecA1FlatEnv deep-copies cfg per environment.
        self._route_level = float(self.cfg.waypoint.route.initial_level)
        self._route_start = np.asarray(self.cfg.init_state.pos[:2], dtype=float)
        # Course used by flat-terrain episodes when route sampling is off.
        self._base_points = tuple(tuple(float(v) for v in p) for p in self.cfg.waypoint.points)

        self.reset()

    # ------------------------------------------------------------------
    # Joint & Model setup
    # ------------------------------------------------------------------

    def _parse_joints(self):
        """Map joints, dof addresses, and actuator indices to A1_DOF_NAMES order."""
        self._dof_names: List[str] = list(A1_DOF_NAMES)
        self._dof_qpos_indices = []
        self._dof_qvel_indices = []
        self._actuator_indices = []

        for name in self._dof_names:
            jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jnt_id < 0:
                raise ValueError(f"Joint '{name}' not found in MuJoCo model.")
            self._dof_qpos_indices.append(self.model.jnt_qposadr[jnt_id])
            self._dof_qvel_indices.append(self.model.jnt_dofadr[jnt_id])

            act_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            if act_id < 0:
                raise ValueError(f"Actuator '{name}' not found in MuJoCo model.")
            self._actuator_indices.append(act_id)

        self._dof_qpos_indices = np.array(self._dof_qpos_indices, dtype=np.int32)
        self._dof_qvel_indices = np.array(self._dof_qvel_indices, dtype=np.int32)
        self._actuator_indices = np.array(self._actuator_indices, dtype=np.int32)

        # Trunk body ID
        self._trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk")
        if self._trunk_body_id < 0:
            self._trunk_body_id = 1
        self._default_trunk_mass = float(self.model.body_mass[self._trunk_body_id])

        # Penalised geoms (anything on trunk, hip, thigh, calf)
        self._penalised_geom_ids = set()
        self._foot_geom_ids = set()
        self._ordered_foot_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, foot)
            for foot in self.FOOT_NAMES
        ]

        # calf geom id -> same-leg foot geom id (for the foot-proximity collision exclusion)
        self._calf_to_foot_geom = {}
        for foot_name, foot_id in zip(self.FOOT_NAMES, self._ordered_foot_geom_ids):
            calf_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, foot_name[:2] + "_calf_geom")
            if calf_id >= 0 and foot_id >= 0:
                self._calf_to_foot_geom[calf_id] = foot_id

        for g_id in range(self.model.ngeom):
            g_name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g_id) or ""
            if any(foot in g_name for foot in self.FOOT_NAMES):
                self._foot_geom_ids.add(g_id)
            elif any(kw in g_name.lower() for kw in self.PENALISE_BODY_KEYWORDS):
                self._penalised_geom_ids.add(g_id)

    # ------------------------------------------------------------------
    # Public Gymnasium-style API
    # ------------------------------------------------------------------

    @property
    def observation_space_dim(self) -> int:
        scan_dim = self._height_scanner.num_points if self._height_scanner is not None else 0
        return (self.cfg.obs.n_proprio + int(self.cfg.waypoint.enabled) + scan_dim
                + (5 if self._skill_obs_on() else 0))

    def _skill_obs_on(self) -> bool:
        return self._terrain is not None and bool(getattr(self.cfg.terrain, "skill_obs", False))

    def _skill_vector(self) -> np.ndarray:
        """Privileged obstacle-skill input (terrain.skill_obs): [walk, climb, jump] one-hot gated
        to the obstacle zone, signed distance from the base to the obstacle edge / 1 m (clipped to
        [-1, 1]), and the obstacle size / 0.4 m."""
        t, tc = self._terrain, self.cfg.terrain
        x = float(self.data.qpos[0])
        dist = float(np.clip((tc.obstacle_x - x) / 1.0, -1.0, 1.0))
        out = np.zeros(5)
        if t.kind != "flat" and t.in_zone(x):
            out[2 if t.kind == "gap" else 1] = 1.0
            out[3] = dist
            out[4] = max(t.hurdle_h, t.step_h, t.gap) / 0.4
        else:
            out[0] = 1.0
        return out

    # -- privileged critic inputs (cfg.obs.privileged_critic; training only) -------------------
    PRIVILEGED_DIM = 25
    EDGE_MASK_RADIUS = 0.05          # a foot within this distance (along x) of an edge [m]

    @property
    def critic_extra_dim(self) -> int:
        return self.PRIVILEGED_DIM if getattr(self.cfg.obs, "privileged_critic", False) else 0

    def foot_contacts(self) -> np.ndarray:
        """(4,) bool: each foot (FL, FR, RL, RR) touches anything."""
        out = np.zeros(4, dtype=bool)
        feet = self._ordered_foot_geom_ids
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            for fi, fid in enumerate(feet):
                if con.geom1 == fid or con.geom2 == fid:
                    out[fi] = True
        return out

    def foot_edge_mask(self) -> np.ndarray:
        """(4,) float: 1 for each foot within EDGE_MASK_RADIUS (along x) of an obstacle edge."""
        out = np.zeros(4)
        if self._terrain is None:
            return out
        edges = self._terrain.edges()
        if not edges:
            return out
        for fi, fid in enumerate(self._ordered_foot_geom_ids):
            fx = float(self.data.geom_xpos[fid][0])
            out[fi] = float(any(abs(fx - e) <= self.EDGE_MASK_RADIUS for e in edges))
        return out

    def critic_extra(self) -> np.ndarray:
        """Privileged critic inputs for the current state (no random draws, no side effects).

        [0:4]   terrain type one-hot (flat, hurdle, step, gap); flat when terrain is off
        [4]     obstacle size / 0.4 m
        [5]     first edge x - base x [m], clipped to [-1, 2]
        [6]     last edge x - base x [m], clipped to [-1, 2]
        [7]     curriculum level / (levels - 1)
        [8:11]  base linear velocity in the body frame [m/s]
        [11]    base height above the running surface - 0.26 m
        [12:16] foot contacts (FL, FR, RL, RR)
        [16:20] foot edge mask
        [20]    friction coefficient
        [21]    trunk mass offset [kg]
        [22]    motor strength factor (Kp / nominal)
        [23]    take-off prior weight (segment D; 0 when off)
        [24]    take-off prior phase in [0, 1] (0 when inactive)
        """
        out = np.zeros(self.PRIVILEGED_DIM)
        t = self._terrain
        x = float(self.data.qpos[0])
        if t is None:
            out[0] = 1.0
        else:
            out[("flat", "hurdle", "step", "gap").index(t.kind)] = 1.0
            out[4] = max(t.hurdle_h, t.step_h, t.gap) / 0.4
            edges = t.edges()
            if edges:
                out[5] = np.clip(edges[0] - x, -1.0, 2.0)
                out[6] = np.clip(edges[-1] - x, -1.0, 2.0)
            out[7] = t.level / max(1, t.cfg.num_levels - 1)
        out[8:11] = quat_rotate_inverse(self._get_base_quat(), self._get_base_lin_vel_world())
        out[11] = self._height_above_ground(self._get_base_pos()) - 0.26
        out[12:16] = self.foot_contacts()
        out[16:20] = self.foot_edge_mask()
        out[20] = float(self.model.geom_friction[0, 0])
        out[21] = float(self.model.body_mass[self._trunk_body_id]) - self._default_trunk_mass
        out[22] = float(self._motor_kp[0]) / float(self.cfg.control.stiffness)
        out[23], out[24] = self._prior_state()
        return out.astype(np.float32)

    def _prior_on(self) -> bool:
        return self._terrain is not None and bool(getattr(self.cfg.terrain, "takeoff_prior", False))

    def _prior_state(self):
        """(weight, phase) of the take-off prior: phase = progress of the front-leg motion in
        [0, 1] while it runs, else 0."""
        if not self._prior_on():
            return 0.0, 0.0
        w = float(self._runtime.get("prior_weight", 1.0))
        if self._prior_t0 is None:
            return w, 0.0
        tau = (self._episode_steps - self._prior_t0) * self.policy_dt / float(self.cfg.terrain.prior_duration)
        return w, float(tau) if 0.0 <= tau < 1.0 else 0.0

    def _update_takeoff_prior(self):
        """Trigger the take-off motion and return its joint-target offset [rad] for this step."""
        tc, t = self.cfg.terrain, self._terrain
        offset = np.zeros(self.num_dof)
        if t.kind == "flat" or t.kind not in tuple(getattr(tc, "prior_types", ("hurdle", "step", "gap"))):
            return offset
        if self._prior_t0 is None:
            front_x = float(np.mean([self.data.geom_xpos[g][0] for g in self._ordered_foot_geom_ids[:2]]))
            if front_x >= t.edges()[0] - float(tc.prior_lead):
                self._prior_t0 = self._episode_steps
            else:
                return offset
        w = float(self._runtime.get("prior_weight", 1.0))
        if w <= 0.0:
            return offset
        elapsed = (self._episode_steps - self._prior_t0) * self.policy_dt
        dur = float(tc.prior_duration)
        for leg in range(4):                      # FL, FR, RL, RR; thigh 4 + leg, calf 8 + leg
            hind = leg >= 2
            tau = (elapsed - (float(tc.prior_hind_delay) if hind else 0.0)) / dur
            if not 0.0 <= tau < 1.0:
                continue
            if tau < 0.4:
                bump = math.sin(math.pi * tau / 0.4)
                offset[8 + leg] -= float(tc.prior_crouch) * bump
                offset[4 + leg] += 0.5 * float(tc.prior_crouch) * bump
            else:
                bump = math.sin(math.pi * (tau - 0.4) / 0.6)
                push = float(tc.prior_push_hind if hind else tc.prior_push_front)
                offset[8 + leg] += push * bump
                offset[4 + leg] += float(tc.prior_hip) * bump
        return w * offset

    def _alive_scale(self, cmd: float) -> float:
        """Slow-command fix: alive reward scaled by min(1, cmd / alive_cmd_ref); 1 when off."""
        ref = float(getattr(self.cfg.reward, "alive_cmd_ref", 0.0))
        if ref <= 0.0:
            return 1.0
        return min(1.0, max(0.0, float(cmd)) / ref)

    def _level_tops(self):
        """Segment G: {type: top level} pushed by the runner (lvl_top_<type>), or None."""
        if not getattr(self.cfg.terrain, "adaptive_levels", False):
            return None
        tops = {k: int(self._runtime[f"lvl_top_{k}"]) for k in ("hurdle", "step", "gap")
                if f"lvl_top_{k}" in self._runtime}
        return tops or None

    def _gap_rewards(self) -> dict:
        """Segment F: landing bonus beyond the far lip and base-height reward over the gap."""
        tc, t = self.cfg.terrain, self._terrain
        out = {}
        near, far = t.edges()
        if float(getattr(tc, "gap_land_bonus", 0.0)) and not self._gap_land_paid:
            for fi in (0, 1):
                fid = self._ordered_foot_geom_ids[fi]
                fx = float(self.data.geom_xpos[fid][0])
                if fx > far + 0.02 and self.foot_contacts()[fi] > 0.5:
                    self._gap_land_paid = True
                    out["gap_land_bonus"] = float(tc.gap_land_bonus)
                    break
        if float(getattr(tc, "gap_foot", 0.0)):
            n_in = 0
            for fid in self._ordered_foot_geom_ids:
                fx, fz = float(self.data.geom_xpos[fid][0]), float(self.data.geom_xpos[fid][2])
                if near < fx < far and fz - 0.022 < -0.02:
                    n_in += 1
            if n_in:
                out["gap_foot"] = float(tc.gap_foot) * n_in * self.policy_dt
        if float(getattr(tc, "gap_height", 0.0)):
            base = self._get_base_pos()
            if near - 0.2 <= float(base[0]) <= far + 0.1:
                lift = (self._height_above_ground(base) - float(tc.gap_height_ref)) / 0.1
                out["gap_height"] = float(tc.gap_height) * min(1.0, max(0.0, lift)) * self.policy_dt
        return out

    def _cpg_fade_scale(self) -> float:
        """Segment E: factor on the gait-generator offsets, 1 - cpg_fade * w * z(base x)."""
        t = self._terrain
        tc = getattr(self.cfg, "terrain", None)
        fade = float(getattr(tc, "cpg_fade", 0.0)) if tc is not None else 0.0
        if t is None or fade <= 0.0 or t.kind == "flat" or t.kind not in tuple(tc.cpg_fade_types):
            return 1.0
        w = float(self._runtime.get("cpg_fade_w", 1.0))
        if w <= 0.0:
            return 1.0
        x = float(self.data.qpos[0])
        edges = t.edges()
        lo = edges[0] - float(tc.cpg_fade_before)
        hi = edges[-1] + float(tc.cpg_fade_after)
        r = max(1e-6, float(tc.cpg_fade_ramp))
        z = min(1.0, max(0.0, (x - (lo - r)) / r), max(0.0, ((hi + r) - x) / r))
        return 1.0 - fade * w * z

    # -- runtime settings pushed by the trainer each update (schedules, caps) ------------------
    def set_runtime(self, **values):
        """Training-time values set by the runner, e.g. prior_weight, speed_cap, penalty_ramp."""
        self._runtime.update({k: float(v) for k, v in values.items()})

    @property
    def action_space_dim(self) -> int:
        return self.num_dof

    def reset(self) -> np.ndarray:
        """Reset simulation to nominal standing pose with small noise."""
        self._waypoint_index = 0
        mujoco.mj_resetData(self.model, self.data)

        # Domain randomisation
        self._resample_dr()

        # Phase 5: apply the previous episode's level rule, then pick this episode's terrain.
        # Only drawn when terrain is enabled, so terrain-off runs keep their random stream.
        if self._terrain is not None:
            self._terrain.start_episode(self._level_tops())

        # Set initial base position and orientation
        self.data.qpos[:3] = np.array(self.cfg.init_state.pos, dtype=float)
        self.data.qpos[3:7] = np.array(self.cfg.init_state.quat_wxyz, dtype=float)

        # Default joint positions + small noise
        noise = np.random.uniform(
            -self.cfg.init_state.joint_reset_noise,
            self.cfg.init_state.joint_reset_noise,
            size=self.num_dof,
        )
        self.data.qpos[self._dof_qpos_indices] = self._default_dof_pos + noise
        self.data.qvel[:3] = np.array(getattr(self.cfg.init_state, "lin_vel", (0.0, 0.0, 0.0)), dtype=float)
        self.data.qvel[3:6] = np.array(getattr(self.cfg.init_state, "ang_vel", (0.0, 0.0, 0.0)), dtype=float)
        self.data.qvel[6:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self._route_start = self.data.qpos[:2].copy()
        if self._terrain is not None and self._terrain.kind != "flat":
            # Obstacle course: approach, landing and final goals on a straight line.
            self.cfg.waypoint.points = tuple(tuple(float(v) for v in p) for p in self.cfg.terrain.goals)
        elif self._terrain is not None and not self.cfg.waypoint.route.enabled:
            self.cfg.waypoint.points = self._base_points
        elif self.cfg.waypoint.enabled and self.cfg.waypoint.route.enabled:
            start_yaw = self._get_roll_pitch_yaw()[2]
            # Draw route randomness from the global NumPy stream (seeded by train.py) so a
            # seeded run is reproducible; a per-call Generator wraps that stream.
            rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
            route = sample_route(rng, self.cfg.waypoint.route, self._route_level,
                                 self._route_start, start_yaw, self.cfg.env.episode_length_s)
            self.cfg.waypoint.points = tuple(tuple(float(v) for v in p) for p in route)

        # Reset episode state
        self._last_action = np.zeros(self.num_dof, dtype=np.float64)
        self._last_dof_vel = np.zeros(self.num_dof, dtype=np.float64)
        self._last_torques = np.zeros(self.num_dof, dtype=np.float64)
        self._episode_steps = 0
        self._phase = 0.0
        self._feet_air_time[:] = 0.0
        self._applied_torque_sq_mean = 0.0
        self._last_contacts[:] = True
        self._episode_sums = {k: 0.0 for k in self._reward_names()}
        self._push_countdown = int(self.cfg.domain_rand.push_interval_s / self.policy_dt)
        self._command_countdown = int(self.cfg.command.resampling_time / self.policy_dt)

        self._set_episode_command_range()
        self._resample_command()
        if self._height_scanner is not None:
            self._height_scanner.reset()
        self._progress_hist = []
        self._cross_paid = False
        self._prior_t0 = None
        self._prior_offset = None
        self._cpg_scale = 1.0
        self._gap_land_paid = False

        return self._compute_obs()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Apply action, run physics sub-steps, return (obs, reward, done, info)."""
        clip_val = 1.2 / self.cfg.control.action_scale
        action = np.clip(action, -clip_val, clip_val)

        # Segment D: take-off prior offset for this policy step (zero unless enabled and active).
        self._prior_offset = self._update_takeoff_prior() if self._prior_on() else None
        # Segment E: gait-generator scale for this policy step (1.0 unless the fade is on).
        self._cpg_scale = self._cpg_fade_scale()

        # Decimation inner loop
        applied_torque_sq_sum = 0.0
        saturated = 0
        for _ in range(self.cfg.sim.decimation):
            torques = self._compute_torques(action)
            clipped_torques = np.clip(
                torques,
                -self.cfg.control.torque_limit,
                self.cfg.control.torque_limit,
            )
            self.data.ctrl[self._actuator_indices] = clipped_torques
            saturated += int(np.sum(np.abs(torques) >= self.cfg.control.torque_limit))
            mujoco.mj_step(self.model, self.data)
            # These XML motors have unit gear: actuator force is joint torque.
            applied_torque_sq_sum += float(np.sum(
                self.data.actuator_force[self._actuator_indices] ** 2))
        self._applied_torque_sq_mean = applied_torque_sq_sum / self.cfg.sim.decimation

        self._episode_steps += 1
        self._step_count += 1
        if self._terrain is not None:
            self._terrain.track(float(self.data.qpos[0]))
            if self._shaping:
                self._progress_hist.append(float(self._terrain.max_x))
                window = max(1, int(round(self.cfg.terrain.stall_window_s / self.policy_dt)))
                if len(self._progress_hist) > window + 1:
                    del self._progress_hist[0]

        # Advance continuous gait phase accumulator
        base_freq = getattr(self.cfg.control, "cpg_freq", 2.5)
        freq = float(np.clip(base_freq + 1.5 * (self._cmd_vel_x / 2.0), base_freq, 4.5))
        self._effective_freq = freq
        self._phase = (self._phase + self._effective_freq * self.policy_dt) % 1.0

        # Periodic random push
        self._push_countdown -= 1
        if self._push_countdown <= 0 and self.cfg.domain_rand.push_robots:
            self._apply_random_push()
            self._push_countdown = int(self.cfg.domain_rand.push_interval_s / self.policy_dt)

        transition_cmd = float(self._cmd_vel_x)
        transition_direction = self._goal_direction()
        # Reward evaluated on transition before command resampling
        reward, rew_dict = self._compute_reward(action)
        for k, v in rew_dict.items():
            self._episode_sums[k] = self._episode_sums.get(k, 0.0) + v

        # Penalize task failures, including heading failures, but not timeouts.
        done, term_info = self._check_termination()
        fall_penalty = 0.0
        if done and (term_info.get("fell", False) or term_info.get("yaw_fail", False)
                     or term_info.get("stalled", False)):
            fall_penalty = -10.0
            rew_dict["termination"] = fall_penalty
            if term_info.get("stalled", False):
                rew_dict["stall"] = fall_penalty

        reward_clipped = bool(self.cfg.reward.only_positive_rewards and reward < 0.0)
        if self.cfg.reward.only_positive_rewards:
            reward = max(0.0, reward)
        # Posture terms (terrain.posture_reward) bypass the clip so they always shape the gait.
        reward += getattr(self, "_posture_unclipped", 0.0)
        self._posture_unclipped = 0.0

        reward += fall_penalty
        if self._shaping and term_info.get("stall_now", False) and self.cfg.terrain.stall_penalty > 0:
            p = -float(self.cfg.terrain.stall_penalty) * self.policy_dt
            reward += p
            rew_dict["stall"] = p
        # Segment F: gap rewards (zero unless enabled), after the clip.
        if self._terrain is not None and self._terrain.kind == "gap" and not term_info["fell"]:
            for key, value in self._gap_rewards().items():
                reward += value
                rew_dict[key] = value
        # Terrain reward: one-off bonus when the base first passes the landing point.
        if (self._shaping and not self._cross_paid and self._terrain.crossed
                and not term_info["fell"]):
            self._cross_paid = True
            reward += float(self.cfg.terrain.cross_bonus)
            rew_dict["cross_bonus"] = float(self.cfg.terrain.cross_bonus)
        success = False
        active_goal = int(getattr(self, "_waypoint_index", 0))
        cross_track = 0.0
        if self.cfg.waypoint.enabled:
            index = min(active_goal, len(self.cfg.waypoint.points) - 1)
            seg_start = self._route_start if index == 0 else self.cfg.waypoint.points[index - 1]
            cross_track = cross_track_error(self.data.qpos[:2], seg_start, self.cfg.waypoint.points[index])
        if self.cfg.waypoint.enabled and not (term_info["fell"] or term_info["yaw_fail"]):
            if self._goal_distance() <= self.cfg.waypoint.acceptance_radius:
                self._waypoint_index += 1
                success = self._waypoint_index == len(self.cfg.waypoint.points)
                # Iteration-2 event rewards (0.0 by default), after clipping like the failure penalty.
                bonus = self.cfg.reward.course_bonus if success else self.cfg.reward.waypoint_bonus
                if bonus:
                    reward += bonus
                    rew_dict["course_bonus" if success else "waypoint_bonus"] = bonus
                if success:
                    done = True
                    term_info["timeout"] = False

        # Periodic velocity command resampling for the NEXT transition
        self._command_countdown -= 1
        if self._command_countdown <= 0:
            self._resample_command()
            self._command_countdown = int(self.cfg.command.resampling_time / self.policy_dt)

        # Update action and state history before computing next observation (s_{t+1})
        self._last_action = action.copy()
        self._last_dof_vel = self._get_dof_vel().copy()
        self._last_torques = torques.copy()

        # Compute observation for the next step (now contains a_t as last_action)
        obs = self._compute_obs()

        lin_vel_world = self._get_base_lin_vel_world()
        _, _, yaw = self._get_roll_pitch_yaw()
        fwd_vel = float(lin_vel_world[0] * math.cos(yaw) + lin_vel_world[1] * math.sin(yaw))
        if self.cfg.waypoint.enabled:
            fwd_vel = float(np.dot(lin_vel_world[:2], transition_direction))

        relative = bool(getattr(self.cfg.command, "speed_gate_relative", False))
        if getattr(self, "_ep_sprint", False) or (relative and getattr(self, "_ep_track_ref", False)):
            # Sprint tracking test (runner speed gate): mean of min(v, cmd) / cmd over the episode;
            # relative gate: steady-state steps only (after 1 s, > 0.6 m from the active goal).
            if not relative or (self._episode_steps * self.policy_dt >= 1.0
                                and self._goal_distance() > 0.6):
                self._track_sum += min(fwd_vel, transition_cmd) / max(transition_cmd, 1e-6)
                self._track_n += 1
        info = {
            "reward_breakdown": rew_dict,
            "success": success,
            "waypoints_reached": self._waypoint_index,
            "active_goal": active_goal,
            "cross_track_error": float(cross_track),
            "goal_heading_error": float(abs(self._heading_error())) if self.cfg.waypoint.enabled else 0.0,
            "reward_clipped": reward_clipped,
            "torque_saturation": saturated / float(self.num_dof * self.cfg.sim.decimation),
            "episode_sums": self._episode_sums.copy(),
            "fwd_vel": fwd_vel,
            "cmd_vel_x": transition_cmd,
            "next_cmd_vel_x": float(self._cmd_vel_x),
            "tracking_error": float(abs(fwd_vel - transition_cmd)),
            "tracking_rew": float(rew_dict.get("tracking_goal_vel", 0.0) / (self.cfg.reward.tracking_goal_vel * self.policy_dt + 1e-6)),
            **term_info,
        }
        if self._terrain is not None:
            info.update(self._terrain.info())
        if done and self._track_n > 0:
            if getattr(self, "_ep_sprint", False):
                info["sprint_track_ratio"] = self._track_sum / self._track_n
            elif getattr(self, "_ep_track_ref", False):
                info["ref_track_ratio"] = self._track_sum / self._track_n

        return obs, float(reward), bool(done), info

    # ------------------------------------------------------------------
    # Getters
    # ------------------------------------------------------------------

    def _goal_distance(self):
        index = min(self._waypoint_index, len(self.cfg.waypoint.points) - 1)
        return float(np.linalg.norm(np.asarray(self.cfg.waypoint.points[index]) - self.data.qpos[:2]))

    def _goal_direction(self):
        if not self.cfg.waypoint.enabled:
            return np.array([1.0, 0.0])
        index = min(self._waypoint_index, len(self.cfg.waypoint.points) - 1)
        delta = np.asarray(self.cfg.waypoint.points[index]) - self.data.qpos[:2]
        return delta / max(float(np.linalg.norm(delta)), 1e-8)

    def _heading_error(self):
        yaw = self._get_roll_pitch_yaw()[2]
        direction = self._goal_direction()
        target = math.atan2(direction[1], direction[0])
        return math.atan2(math.sin(yaw - target), math.cos(yaw - target))

    def _get_base_pos(self) -> np.ndarray:
        return self.data.qpos[:3].copy()

    def _height_above_ground(self, base_pos: np.ndarray) -> float:
        if self._terrain is None:
            return float(base_pos[2])
        return float(base_pos[2] - self._terrain.surface_height(float(base_pos[0])))

    def _get_base_quat(self) -> np.ndarray:
        return self.data.qpos[3:7].copy()

    def _get_base_lin_vel_world(self) -> np.ndarray:
        return self.data.qvel[:3].copy()

    def _get_base_ang_vel_world(self) -> np.ndarray:
        return self.data.cvel[self._trunk_body_id][:3].copy()

    def _get_base_ang_vel_body(self) -> np.ndarray:
        return self.data.qvel[3:6].copy()

    def _get_projected_gravity(self) -> np.ndarray:
        return quat_rotate_inverse(self._get_base_quat(), np.array([0.0, 0.0, -1.0]))

    def _get_roll_pitch_yaw(self) -> Tuple[float, float, float]:
        return euler_from_quat_wxyz(self._get_base_quat())

    def _get_dof_pos(self) -> np.ndarray:
        return self.data.qpos[self._dof_qpos_indices].copy()

    def _get_dof_vel(self) -> np.ndarray:
        return self.data.qvel[self._dof_qvel_indices].copy()

    # ------------------------------------------------------------------
    # Observations
    # ------------------------------------------------------------------

    def _compute_obs(self) -> np.ndarray:
        cfg = self.cfg.obs
        ang_vel = self._get_base_ang_vel_body() * cfg.ang_vel_scale
        proj_grav = self._get_projected_gravity()
        dof_pos = (self._get_dof_pos() - self._default_dof_pos) * cfg.dof_pos_scale
        dof_vel = self._get_dof_vel() * cfg.dof_vel_scale
        last_act = self._last_action.copy()
        cmd = np.array([self._cmd_vel_x * cfg.lin_vel_scale])

        parts = [ang_vel, proj_grav, dof_pos, dof_vel, last_act, cmd]

        if getattr(cfg, "use_gait_clock", True):
            phase = self._phase
            clock = np.array([
                math.sin(2.0 * math.pi * phase),
                math.cos(2.0 * math.pi * phase),
            ], dtype=np.float64)
            parts.append(clock)

        if getattr(cfg, "include_delta_yaw", True):
            _, _, yaw = self._get_roll_pitch_yaw()
            # Extreme Parkour paper line 389: delta_yaw = target_yaw - yaw (target_yaw = 0.0)
            delta_yaw = -self._heading_error()
            parts.append(np.array([delta_yaw], dtype=np.float64))

        if self.cfg.waypoint.enabled:
            parts.append(np.array([self._goal_distance()]))
        if self._height_scanner is not None:
            # Phase 4 terrain heights, appended last; noise below touches only indices < 30.
            parts.append(self._height_scanner.observe(
                self.data, self._get_base_pos(), self._get_roll_pitch_yaw()[2], self._episode_steps))
        if self._skill_obs_on():
            parts.append(self._skill_vector())     # appended last (after the scan)
        obs = np.concatenate(parts)

        if cfg.add_noise:
            noise = np.zeros_like(obs)
            noise[:3] = np.random.randn(3) * cfg.ang_vel_noise * cfg.noise_level * cfg.ang_vel_scale
            noise[3:6] = np.random.randn(3) * cfg.gravity_noise * cfg.noise_level
            noise[6:18] = np.random.randn(12) * cfg.dof_pos_noise * cfg.noise_level * cfg.dof_pos_scale
            noise[18:30] = np.random.randn(12) * cfg.dof_vel_noise * cfg.noise_level * cfg.dof_vel_scale
            obs += noise

        return np.clip(obs, -cfg.clip_obs, cfg.clip_obs).astype(np.float32)

    # ------------------------------------------------------------------
    # PD Control
    # ------------------------------------------------------------------

    def _compute_cpg_action(self) -> np.ndarray:
        phi_A = 2.0 * math.pi * self._phase
        phi_B = phi_A + math.pi

        roll, pitch, yaw = self._get_roll_pitch_yaw()
        base_pos = self._get_base_pos()
        lat_y = base_pos[1]
        if self.cfg.waypoint.enabled:
            yaw = self._heading_error()
            lat_y = 0.0

        # Differential stride heading control (Raibert 1986 / Walk These Ways Margolis 2023)
        # Yaw is steered smoothly via differential forward stride on the sagittal plane;
        # Hips remain locked at nominal trapezoidal stance (+/-0.1 rad) to avoid roll disturbances.
        steer = float(np.clip(0.08 * yaw + 0.04 * lat_y, -0.05, 0.05))

        # Fix 2 (Iter 17): Raise stride_scale cap from 1.6 -> 2.5 for higher-speed gaits
        stride_scale = float(np.clip(self._cmd_vel_x / 0.5, 0.6, 2.5))

        per_leg = self._swing_lifts_per_leg()
        lift = self._swing_lift() if per_leg is None else 0.0

        def leg_targets(phi: float, front: bool, steer_side: float, leg_lift=None):
            s = math.sin(phi)
            base_thigh = 0.76 if front else 0.96
            base_calf  = -1.50
            if leg_lift is None:
                if s > 0:
                    thigh_tgt = base_thigh - (0.50 * stride_scale + steer_side + lift) * s
                    calf_tgt  = base_calf  - (0.45 * stride_scale + lift) * s
                else:
                    thigh_tgt = base_thigh - 0.30 * stride_scale * s
                    calf_tgt  = base_calf
                return thigh_tgt, calf_tgt
            # Per-leg obstacle swing: the calf folds early (lift first), the extra thigh
            # protraction peaks late in swing (reach over the edge). Both extras are zero at
            # lift-off and touchdown, so the targets stay continuous across the phase switch.
            knee = 0.0
            if not front and leg_lift > 0:
                base_thigh -= float(self.cfg.terrain.rear_thigh_shift)
                knee = float(getattr(self.cfg.terrain, "rear_knee_lift", 0.0)) * leg_lift
            if s > 0:
                p = (phi % (2.0 * math.pi)) / math.pi            # 0 .. 1 through swing
                early, late = s * (1.0 - p) * 2.0, s * p * 2.0
                thigh_tgt = base_thigh - (0.50 * stride_scale + steer_side) * s - leg_lift * late - knee * s
                calf_tgt  = base_calf  - 0.45 * stride_scale * s - 1.3 * leg_lift * early
            else:
                thigh_tgt = base_thigh - 0.30 * stride_scale * s
                calf_tgt  = base_calf
            return thigh_tgt, calf_tgt

        lf = per_leg if per_leg is not None else (None, None, None, None)
        thigh_FL, calf_FL = leg_targets(phi_A, front=True,  steer_side=-steer, leg_lift=lf[0])
        thigh_FR, calf_FR = leg_targets(phi_B, front=True,  steer_side=steer,  leg_lift=lf[1])
        thigh_RL, calf_RL = leg_targets(phi_B, front=False, steer_side=-steer, leg_lift=lf[2])
        thigh_RR, calf_RR = leg_targets(phi_A, front=False, steer_side=steer,  leg_lift=lf[3])
        if per_leg is not None and self._front_brace_active(per_leg):
            # Fore limbs as a stable base while the hind legs clear the obstacle (no front swing).
            brace = float(self.cfg.terrain.front_brace)
            thigh_FL = thigh_FR = 0.76 - brace
            calf_FL = calf_FR = -1.50

        q_targets = self._default_dof_pos.copy()
        # Stable trapezoidal base: hips strictly maintain default angles (+/- 0.1 rad)
        q_targets[4] = thigh_FL; q_targets[5] = thigh_FR
        q_targets[6] = thigh_RL; q_targets[7] = thigh_RR
        q_targets[8] = calf_FL;  q_targets[9] = calf_FR
        q_targets[10] = calf_RL; q_targets[11] = calf_RR

        return (q_targets - self._default_dof_pos) / self.cfg.control.action_scale

    def _front_brace_active(self, lifts) -> bool:
        """terrain.front_brace: hurdle episode, a hind leg is lifting, and both front feet are past
        the hurdle. Hurdles only: on steps the brace lowered crossing in testing (handoff §15)."""
        tc, t = self.cfg.terrain, self._terrain
        if float(getattr(tc, "front_brace", 0.0)) <= 0.0 or t.kind != "hurdle":
            return False
        if lifts[2] <= 0.0 and lifts[3] <= 0.0:
            return False
        far = float(tc.obstacle_x) + tc.hurdle_length / 2 + 0.02
        return all(float(self.data.geom_xpos[g][0]) > far for g in self._ordered_foot_geom_ids[:2])

    def _swing_lifts_per_leg(self):
        """Per-leg extra swing flexion [rad] (FL, FR, RL, RR) from the terrain profile ahead of
        each foot (terrain.swing_per_leg), or None when the per-leg mode is off."""
        t = self._terrain
        tc = getattr(self.cfg, "terrain", None)
        if (t is None or not getattr(tc, "swing_boost", False)
                or not getattr(tc, "swing_per_leg", False)):
            return None
        if t.kind == "flat":
            return (0.0, 0.0, 0.0, 0.0)
        out = []
        for fid in self._ordered_foot_geom_ids:
            fx = float(self.data.geom_xpos[fid][0])
            here = t.surface_height(fx)
            ahead = [t.surface_height(fx + d, fill_gap=False)
                     for d in np.linspace(0.0, tc.swing_leg_window, 8)]
            rise = max(ahead) - here
            gap_ahead = min(ahead) < here - 0.05
            if rise > 0.01:
                h = rise
            elif gap_ahead:
                h = 0.1
            else:
                out.append(0.0)
                continue
            out.append(float(tc.swing_min + tc.swing_gain * min(1.0, h / 0.2)))
        rs = float(getattr(tc, "rear_lift_scale", 1.0))
        return (out[0], out[1], out[2] * rs, out[3] * rs)

    def _swing_lift(self) -> float:
        """Extra swing flexion [rad] for an obstacle ahead (terrain.swing_boost), else 0."""
        t = self._terrain
        if t is None or not getattr(self.cfg.terrain, "swing_boost", False) or t.kind == "flat":
            return 0.0
        tc = self.cfg.terrain
        x = float(self.data.qpos[0])
        if not (x - 0.45 <= tc.obstacle_x + t.gap + 0.1 and tc.obstacle_x - x <= tc.swing_lookahead):
            return 0.0
        h = max(t.hurdle_h, t.step_h, 0.1 if t.gap > 0 else 0.0)
        return float(tc.swing_min + tc.swing_gain * min(1.0, h / 0.2))

    def _compute_torques(self, action: np.ndarray) -> np.ndarray:
        cfg = self.cfg.control
        if getattr(cfg, "use_residual", False):
            cpg_act = self._compute_cpg_action()
            scale = getattr(self, "_cpg_scale", 1.0)
            if scale != 1.0:
                cpg_act = cpg_act * scale
            # Fix 1 (Iter 17): Separate scaling paths for CPG and RL residual.
            # CPG part: cpg_act * action_scale recovers the CPG joint targets.
            # RL part: action * residual_scale is applied directly in radians,
            # NOT multiplied by action_scale again (which was the double-scaling bug).
            residual_scale = getattr(cfg, "residual_scale", 0.25)
            target = (cpg_act * cfg.action_scale + self._default_dof_pos
                      + action * residual_scale)
        else:
            target = action * cfg.action_scale + self._default_dof_pos
        prior = getattr(self, "_prior_offset", None)
        if prior is not None:
            target = target + prior

        q = self._get_dof_pos()
        dq = self._get_dof_vel()
        torques = self._motor_kp * (target - q) - self._motor_kd * dq
        return torques

    # ------------------------------------------------------------------
    # Rewards
    # ------------------------------------------------------------------

    def _reward_names(self) -> List[str]:
        return [
            "tracking_goal_vel",
            "tracking_yaw",
            "feet_air_time",
            "alive",
            "base_height",
            "lin_vel_z",
            "lin_vel_y",
            "ang_vel_xy",
            "ang_vel_z",
            "orientation",
            "dof_acc",
            "action_rate",
            "action_magnitude",
            "torques",
            "collision",
            "dof_error",
            "feet_stumble",
        ]

    def _compute_reward(self, action: np.ndarray) -> Tuple[float, dict]:
        rc = self.cfg.reward
        dt = self.policy_dt
        ang_vel_world = self._get_base_ang_vel_world()
        ang_vel_body = self._get_base_ang_vel_body()
        proj_grav = self._get_projected_gravity()
        dof_vel = self._get_dof_vel()
        dof_pos = self._get_dof_pos()
        base_pos = self._get_base_pos()

        # 1. Forward velocity tracking along robot heading (Extreme Parkour line 1226)
        lin_vel_world = self._get_base_lin_vel_world()
        _, _, yaw = self._get_roll_pitch_yaw()
        # Project forward velocity along heading
        fwd_vel = float(lin_vel_world[0] * math.cos(yaw) + lin_vel_world[1] * math.sin(yaw))
        cmd_x = self._cmd_vel_x
        sigma = getattr(rc, "tracking_sigma", 0.25)
        # Heading-conditioned tracking reward: gate by forward facing (zero if backward)
        heading_gate = max(0.0, math.cos(yaw))
        r_tracking = float(math.exp(-((fwd_vel - cmd_x) ** 2) / (sigma ** 2))) * heading_gate
        if self.cfg.waypoint.enabled:
            r_tracking = min(float(np.dot(lin_vel_world[:2], self._goal_direction())), cmd_x)
            yaw = self._heading_error()

        # 2. Heading alignment tracking reward (Extreme Parkour paper line 1234)
        r_yaw_tracking = float(math.exp(-abs(yaw) / 0.25))

        # 3. Feet air time (rewards rhythmic swing and ground clearance)
        contacts = np.zeros(4, dtype=bool)
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            for fi, fid in enumerate(self._ordered_foot_geom_ids):
                if con.geom1 == fid or con.geom2 == fid:
                    contacts[fi] = True

        # Fix 4 (Iter 17): Dynamic air-time threshold — scales with cadence
        # so higher stepping frequencies (needed for speed) are not penalized.
        # At 3.0 Hz: threshold = 0.133s.  At 4.5 Hz: threshold = 0.089s.
        eff_freq = getattr(self, "_effective_freq", 3.0)
        air_time_thresh = max(0.08, 0.4 / eff_freq)
        r_air_time = 0.0
        for fi in range(4):
            if not contacts[fi]:
                self._feet_air_time[fi] += dt
            else:
                if not self._last_contacts[fi] and self._feet_air_time[fi] > air_time_thresh:
                    r_air_time += (self._feet_air_time[fi] - air_time_thresh)
                self._feet_air_time[fi] = 0.0
        self._last_contacts = contacts.copy()

        # 4. Base height maintenance
        target_height = getattr(rc, "target_base_height", 0.26)
        # On terrain, height is measured above the running surface under the base (a gap counts
        # as surface level), so standing on a step is not penalized as standing too high.
        r_height = float(-((self._height_above_ground(base_pos) - target_height) ** 2))

        # 5. Alive reward
        r_alive = 1.0

        # 6. Stability & Regularisation penalties
        r_lin_z = float(lin_vel_world[2] ** 2)
        # Lateral velocity in body coordinates (penalizes crabbing / zig-zag drift)
        lin_vel_body = quat_rotate_inverse(self._get_base_quat(), lin_vel_world)
        r_lin_y = float(lin_vel_body[1] ** 2)

        # Angular velocity penalties: roll/pitch and yaw rate oscillation
        r_ang_xy = float(ang_vel_world[0] ** 2 + ang_vel_world[1] ** 2)
        r_ang_z = float(ang_vel_body[2] ** 2)

        r_orient = float(proj_grav[0] ** 2 + proj_grav[1] ** 2)
        dof_acc = (dof_vel - self._last_dof_vel) / dt
        r_dof_acc = float(np.sum(dof_acc ** 2))
        r_act_rate = float(np.linalg.norm(action - self._last_action))
        r_action_mag = float(np.sum(action ** 2))
        r_torques = self._applied_torque_sq_mean
        r_collision = self._count_penalised_contacts()
        r_dof_err = float(np.sum((dof_pos - self._default_dof_pos) ** 2))

        # Phase 5 terrain reward: relaxed posture penalties in the obstacle zone, and feet_stumble.
        orient_scale, lin_z_scale, r_stumble = 1.0, 1.0, 0.0
        if self._shaping and self._terrain.kind != "flat":
            tc = self.cfg.terrain
            if self._terrain.in_zone(float(base_pos[0])):
                orient_scale, lin_z_scale = tc.zone_orientation_scale, tc.zone_lin_vel_z_scale
            r_stumble = self._foot_stumble()

        posture = {}
        tc = getattr(self.cfg, "terrain", None)
        if self._terrain is not None and getattr(tc, "posture_reward", False):
            in_zone = self._terrain.in_zone(float(base_pos[0]))
            roll = self._get_roll_pitch_yaw()[0]
            posture["posture_roll"] = float(tc.posture_roll) * roll * roll * dt
            if not in_zone:
                orient_scale *= float(tc.posture_orientation_scale)
                if getattr(tc, "posture_residual_scope", "all") == "all" or self._terrain.kind != "flat":
                    posture["posture_residual"] = (float(tc.posture_residual)
                                                   * float(np.mean(np.square(action))) * dt)
            # Posture v2 (weights 0 unless --posture_v2).
            if tc.posture_hip:
                hip_dev = dof_pos[:4] - self._default_dof_pos[:4]
                posture["posture_hip"] = float(tc.posture_hip) * float(np.sum(hip_dev ** 2)) * dt
            if getattr(tc, "posture_hip_sym", 0.0):
                hd = dof_pos[:4] - self._default_dof_pos[:4]          # FL, FR, RL, RR
                asym = (hd[0] + hd[1]) ** 2 + (hd[2] + hd[3]) ** 2
                posture["posture_hip_sym"] = float(tc.posture_hip_sym) * float(asym) * dt
            if tc.posture_height and not in_zone:
                h_err = self._height_above_ground(base_pos) - target_height
                posture["posture_height"] = float(tc.posture_height) * float(h_err ** 2) * dt
            if in_zone and (tc.posture_zone_pitch or tc.hind_clearance):
                pitch = self._get_roll_pitch_yaw()[1]
                excess = max(0.0, abs(pitch) - float(tc.zone_pitch_free))
                posture["posture_zone_pitch"] = float(tc.posture_zone_pitch) * excess ** 2 * dt
                clear = []
                for fi in (2, 3):
                    if not contacts[fi]:
                        fpos = self.data.geom_xpos[self._ordered_foot_geom_ids[fi]]
                        gap = fpos[2] - 0.022 - self._terrain.surface_height(float(fpos[0]))
                        clear.append(min(max(gap, 0.0), 0.12) / 0.12)
                posture["hind_clearance"] = (float(tc.hind_clearance)
                                             * (float(np.mean(clear)) if clear else 0.0) * dt)

        rew_dict = {
            "tracking_goal_vel": r_tracking * rc.tracking_goal_vel * dt,
            "tracking_yaw":      r_yaw_tracking * getattr(rc, "tracking_yaw", 0.5) * dt,
            "feet_air_time":     r_air_time * getattr(rc, "feet_air_time", 1.5) * dt,
            "alive":             r_alive * getattr(rc, "alive", 0.5) * self._alive_scale(cmd_x) * dt,
            "base_height":       r_height * abs(getattr(rc, "base_height", 10.0)) * dt,
            "lin_vel_z":         r_lin_z * rc.lin_vel_z * lin_z_scale * dt,
            "lin_vel_y":         r_lin_y * getattr(rc, "lin_vel_y", -0.5) * dt,
            "ang_vel_xy":        r_ang_xy * rc.ang_vel_xy * dt,
            "ang_vel_z":         r_ang_z * getattr(rc, "ang_vel_z", -0.05) * dt,
            "orientation":       r_orient * rc.orientation * orient_scale * dt,
            "dof_acc":           r_dof_acc * rc.dof_acc * dt,
            "action_rate":       r_act_rate * rc.action_rate * dt,
            "action_magnitude":  r_action_mag * getattr(rc, "action_magnitude", -0.01) * dt,
            "torques":           r_torques * rc.torques * dt,
            "collision":         r_collision * rc.collision * dt,
            "dof_error":         r_dof_err * rc.dof_error * dt,
            "feet_stumble":      r_stumble * float(getattr(self.cfg.terrain, "feet_stumble", 0.0)) * dt,
        }
        # Segment C: obstacle-zone relief and energy, edge penalty (all off by default).
        t = self._terrain
        edge_term = 0.0
        if t is not None and t.kind != "flat":
            if t.in_zone(float(base_pos[0])):
                relief = float(getattr(tc, "zone_relief", 1.0))
                if relief != 1.0:
                    for key in ("torques", "dof_acc", "action_rate", "action_magnitude"):
                        rew_dict[key] *= relief
                if getattr(tc, "zone_energy", 0.0):
                    tau = self.data.actuator_force[self._actuator_indices]
                    power = float(np.sum(np.maximum(tau * dof_vel, 0.0)))
                    rew_dict["zone_energy"] = float(tc.zone_energy) * power * dt
            if getattr(tc, "edge_penalty", 0.0):
                n_edge = float(np.sum(contacts * self.foot_edge_mask()))
                edge_term = (float(tc.edge_penalty) * n_edge * dt
                             * float(self._runtime.get("penalty_ramp", 1.0)))
        total = sum(rew_dict.values())
        if posture:
            if getattr(tc, "posture_unclipped", True):
                self._posture_unclipped = sum(posture.values())   # added after the >= 0 clip
            else:
                total += sum(posture.values())
            rew_dict.update(posture)
        w_hind = float(getattr(tc, "hind_contact", 0.0)) if tc is not None else 0.0
        if w_hind and t is not None and t.kind in tuple(getattr(tc, "hind_contact_types", ("hurdle", "step"))):
            hind_term = w_hind * float(self._hind_face_contacts()) * dt
            self._posture_unclipped = getattr(self, "_posture_unclipped", 0.0) + hind_term
            rew_dict["hind_contact"] = hind_term
        if edge_term:
            # Like the posture terms, after the >= 0 clip so that it always acts.
            self._posture_unclipped = getattr(self, "_posture_unclipped", 0.0) + edge_term
            rew_dict["feet_edge"] = edge_term
        return total, rew_dict

    def _hind_face_contacts(self) -> int:
        """Number of hind-leg geoms (thigh, calf, foot of RL/RR) touching a near-vertical terrain face."""
        if not hasattr(self, "_hind_geoms"):
            self._hind_geoms = set()
            for gi in range(self.model.ngeom):
                body = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, int(self.model.geom_bodyid[gi])) or ""
                if body[:2] in ("RL", "RR") and "hip" not in body:
                    self._hind_geoms.add(gi)
        hit = set()
        for ci in range(self.data.ncon):
            con = self.data.contact[ci]
            for g, o in ((con.geom1, con.geom2), (con.geom2, con.geom1)):
                if g in self._hind_geoms and self._terrain.is_terrain_geom(o) and abs(float(con.frame[2])) < 0.5:
                    hit.add(g)
        return len(hit)

    def _foot_stumble(self) -> float:
        """1.0 if any foot pushes on terrain with horizontal force > stumble_ratio x vertical force
        (the foot is hitting a vertical face: hurdle side, step riser, gap edge), else 0.0."""
        ratio = float(self.cfg.terrain.stumble_ratio)
        force = np.zeros(6)
        geoms = list(self._ordered_foot_geom_ids)
        if getattr(self.cfg.terrain, "stumble_calf", False):
            geoms += list(self._calf_to_foot_geom.keys())
        for fid in geoms:
            total = np.zeros(3)
            for ci in range(self.data.ncon):
                con = self.data.contact[ci]
                if fid not in (con.geom1, con.geom2):
                    continue
                other = con.geom2 if con.geom1 == fid else con.geom1
                if not self._terrain.is_terrain_geom(other):
                    continue
                mujoco.mj_contactForce(self.model, self.data, ci, force)
                # Contact frame rows are the normal and two tangents, in world coordinates.
                total += con.frame.reshape(3, 3).T @ force[:3]
            if np.linalg.norm(total[:2]) > ratio * abs(total[2]):
                return 1.0
        return 0.0

    def _count_penalised_contacts(self) -> float:
        count = 0
        radius = float(getattr(self.cfg.reward, "collision_foot_exclusion_radius", 0.0))
        for ci in range(self.data.ncon):
            contact = self.data.contact[ci]
            for gid in (contact.geom1, contact.geom2):
                if gid in self._penalised_geom_ids:
                    foot = self._calf_to_foot_geom.get(gid)
                    if (radius > 0.0 and foot is not None and
                            np.linalg.norm(contact.pos - self.data.geom_xpos[foot]) <= radius):
                        break   # calf end cap at the foot: ordinary foot contact
                    count += 1
                    break
        return float(count)

    # ------------------------------------------------------------------
    # Termination
    # ------------------------------------------------------------------

    def _check_termination(self) -> Tuple[bool, dict]:
        roll, pitch, yaw = self._get_roll_pitch_yaw()
        base_z = self._get_base_pos()[2]

        roll_fail = abs(roll) > self.cfg.term.roll_limit
        pitch_fail = abs(pitch) > self.cfg.term.pitch_limit
        yaw_limit = getattr(self.cfg.term, "yaw_limit", 1.57)
        yaw_fail = abs(self._heading_error()) > yaw_limit
        # Arrival is position-based. Inside the acceptance circle the bearing
        # can flip by pi after a small overshoot; this must not reject a goal.
        if self.cfg.waypoint.enabled and self._goal_distance() <= self.cfg.waypoint.acceptance_radius:
            yaw_fail = False
        height_fail = base_z < self.cfg.term.height_min
        if self._terrain is not None:
            # Also fail when the body is down on a raised surface. The lowest surface from 0.45 m
            # behind to 0.25 m ahead of the base (the rear feet sit ~0.2-0.3 m behind it) is used,
            # so climbing a step or crossing a hurdle is not counted as a fall.
            x = float(self._get_base_pos()[0])
            ground = min(self._terrain.surface_height(x + dx) for dx in (-0.45, -0.25, 0.0, 0.25))
            height_fail = height_fail or (base_z - ground) < self.cfg.term.height_min
        timeout = self._episode_steps >= self.max_steps

        fell = bool(roll_fail or pitch_fail or height_fail)
        timeout = bool(self._episode_steps >= self.max_steps)
        # Phase 5 anti-stall: no forward progress before the landing point ends the episode.
        stalled = False
        if self._shaping and self._terrain.kind != "flat" and self.cfg.terrain.stall_terminate:
            window = max(1, int(round(self.cfg.terrain.stall_window_s / self.policy_dt)))
            hist = self._progress_hist
            stalled = bool(len(hist) > window and not self._terrain.crossed
                           and hist[-1] - hist[-1 - window] < self.cfg.terrain.stall_min_progress)
            stalled = stalled and not (fell or yaw_fail)
        stall_now = False
        if self._shaping and self._terrain.kind != "flat" and not self.cfg.terrain.stall_terminate:
            window = max(1, int(round(self.cfg.terrain.stall_window_s / self.policy_dt)))
            hist = self._progress_hist
            stall_now = bool(len(hist) > window and not self._terrain.crossed
                             and hist[-1] - hist[-1 - window] < self.cfg.terrain.stall_min_progress)
        done = bool(fell or timeout or yaw_fail or stalled)
        info = {
            "stalled": stalled,
            "stall_now": stall_now,
            "timeout": bool(timeout and not (fell or yaw_fail or stalled)),
            "time_limit": bool(timeout),
            "fell": fell,
            "yaw_fail": bool(yaw_fail),
            "roll": float(roll),
            "pitch": float(pitch),
            "yaw": float(yaw),
            "base_height": float(base_z),
        }
        return done, info

    # ------------------------------------------------------------------
    # Domain Randomisation
    # ------------------------------------------------------------------

    def _init_dr_buffers(self):
        self._motor_kp = self.cfg.control.stiffness * np.ones(self.num_dof)
        self._motor_kd = self.cfg.control.damping * np.ones(self.num_dof)

    def _resample_dr(self):
        dr = self.cfg.domain_rand

        if dr.randomize_motor_strength:
            kp_factor = np.random.uniform(*dr.motor_strength_range)
            kd_factor = np.random.uniform(*dr.motor_strength_range)
        else:
            kp_factor = kd_factor = 1.0
        self._motor_kp = self.cfg.control.stiffness * kp_factor * np.ones(self.num_dof)
        self._motor_kd = self.cfg.control.damping * kd_factor * np.ones(self.num_dof)

        if dr.randomize_base_mass:
            delta_mass = np.random.uniform(*dr.added_range_mass if hasattr(dr, "added_range_mass") else dr.added_mass_range)
            self.model.body_mass[self._trunk_body_id] = max(
                0.1, self._default_trunk_mass + delta_mass
            )

        if dr.randomize_friction:
            friction = np.random.uniform(*dr.friction_range)
            self.model.geom_friction[:, 0] = friction

    def _apply_random_push(self):
        max_vel = self.cfg.domain_rand.max_push_vel_xy
        self.data.qvel[0] += np.random.uniform(-max_vel, max_vel)
        self.data.qvel[1] += np.random.uniform(-max_vel, max_vel)

    def _set_episode_command_range(self):
        """Segment B: per-episode command range (level-tied for obstacles, sprint for flat).
        Leaves the range unset (the configured one is used) when both options are off, and draws
        random numbers only when sprint episodes are enabled."""
        c = self.cfg.command
        self._ep_cmd_range = None
        self._ep_sprint = False
        self._ep_track_ref = False
        self._track_sum, self._track_n = 0.0, 0
        level_top = float(getattr(c, "level_top", 0.0))
        sprint_frac = float(getattr(c, "sprint_frac", 0.0))
        if level_top <= 0.0 and sprint_frac <= 0.0:
            return
        lo0, hi0 = c.lin_vel_x_range
        t = self._terrain
        lo, hi = lo0, hi0
        if t is not None and t.kind != "flat":
            if level_top > 0.0:
                f = t.level / max(1, t.cfg.num_levels - 1)
                lo, hi = lo0 + 0.5 * f * (level_top - hi0), hi0 + f * (level_top - hi0)
                if getattr(c, "level_cmd_widen", False):
                    lo = lo0
        elif sprint_frac > 0.0 and np.random.uniform() < sprint_frac:
            lo, hi = hi0, float(c.sprint_top)
            self._ep_sprint = True
        elif sprint_frac > 0.0:
            self._ep_track_ref = True           # ordinary flat episode: reference for the relative gate
        cap = float(self._runtime.get("speed_cap", 0.0))
        if cap > 0.0:
            hi = min(hi, max(cap, hi0))
            lo = min(lo, hi)
        self._ep_cmd_range = (float(lo), float(hi))

    def _resample_command(self):
        rng = getattr(self, "_ep_cmd_range", None)
        lo, hi = rng if rng is not None else self.cfg.command.lin_vel_x_range
        self._cmd_vel_x = np.random.uniform(lo, hi)

    def set_route_level(self, level: float):
        """Set the route-curriculum level in [0, 1]; takes effect at the next reset."""
        self._route_level = float(np.clip(level, 0.0, 1.0))

    def set_command_range(self, lo: float, hi: float):
        """Update velocity command range for curriculum learning."""
        self.cfg.command.lin_vel_x_range = (float(lo), float(hi))
        self._cmd_vel_x = float(np.clip(self._cmd_vel_x, lo, hi))

    def render(self):
        if self.renderer:
            self.renderer.update_scene(self.data)
            return self.renderer.render()
        return None

    def close(self):
        if self.renderer:
            self.renderer.close()
