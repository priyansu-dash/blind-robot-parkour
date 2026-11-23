"""
config.py
─────────
Central configuration for the A1 MuJoCo parkour teacher policy.
Mirrors the structure of legged_robot_config.py / a1_parkour_config.py
from the original extreme-parkour codebase, but adapted for MuJoCo.

Phase 0-2: flat-ground walking.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# A1 joint ordering in the MuJoCo XML
# MuJoCo uses alphabetical order for joints by default.
# Actual order depends on the URDF/XML; we track it explicitly here.
# ---------------------------------------------------------------------------
A1_DOF_NAMES: List[str] = [
    # Hip (abduction/adduction)
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    # Thigh (flexion/extension)
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    # Calf (knee)
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
]

# Index that maps [FR_hip, FL_hip, RR_hip, RL_hip, FR_thigh, FL_thigh, RR_thigh,
#                  RL_thigh, FR_calf, FL_calf, RR_calf, RL_calf]  (MuJoCo order)
# → policy order  [FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, FR_thigh, …]
# The original code uses reindex = [3,4,5,0,1,2,9,10,11,6,7,8].
# We define default joint angles in the policy convention.

# Default standing joint angles (radians)
DEFAULT_JOINT_ANGLES: Dict[str, float] = {
    "FL_hip_joint":  0.1,
    "FR_hip_joint": -0.1,
    "RL_hip_joint":  0.1,
    "RR_hip_joint": -0.1,

    "FL_thigh_joint":  0.8,
    "FR_thigh_joint":  0.8,
    "RL_thigh_joint":  1.0,
    "RR_thigh_joint":  1.0,

    "FL_calf_joint": -1.5,
    "FR_calf_joint": -1.5,
    "RL_calf_joint": -1.5,
    "RR_calf_joint": -1.5,
}


@dataclass
class SimConfig:
    """MuJoCo simulation parameters."""
    dt: float = 0.005           # physics timestep [s]
    decimation: int = 4         # policy runs every decimation physics steps
    gravity: Tuple[float, ...] = (0.0, 0.0, -9.81)


@dataclass
class ControlConfig:
    """PD controller parameters — tuned for Unitree A1."""
    control_type: str = "P"         # P=position targets, T=torques
    # Stiffness Kp [N·m/rad]
    stiffness: float = 40.0
    # Damping Kd [N·m·s/rad]
    damping: float = 1.0
    # Action scale: target_angle = action_scale * action + default_angle
    action_scale: float = 0.25
    # Hard torque limit [N·m]
    torque_limit: float = 33.5
    # Residual RL over nominal gait generator (DeepMind / Walk These Ways)
    use_residual: bool = True
    residual_scale: float = 0.25
    cpg_freq: float = 3.0


@dataclass
class InitStateConfig:
    """Robot initial / reset state."""
    pos: Tuple[float, float, float] = (0.0, 0.0, 0.27)   # [m] - nominal standing height on ground
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)  # identity
    lin_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ang_vel: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    # Joint noise at reset [rad]
    joint_reset_noise: float = 0.02


@dataclass
class ObsConfig:
    """Observation dimensions and scaling."""
    # Phase 0-2 proprioceptive observation:
    # [ang_vel(3), projected_gravity(3), dof_pos(12), dof_vel(12), last_action(12), cmd_vel_x(1)] = 43
    # + gait clock [sin, cos] (2) + delta_yaw (1) = 46 dims
    n_proprio: int = 46
    use_gait_clock: bool = True
    gait_freq: float = 3.0
    include_delta_yaw: bool = True

    # Scales (match original paper / Isaac Gym config)
    ang_vel_scale: float  = 0.25
    dof_pos_scale: float  = 1.0
    dof_vel_scale: float  = 0.05
    lin_vel_scale: float  = 2.0
    clip_obs: float       = 100.0

    # Phase 5 (segment A): privileged critic. The critic (training only) also receives
    # env.PRIVILEGED_DIM values the actor does not see: terrain type and size, distances to the
    # obstacle edges, curriculum level, true base velocity and height, foot contacts and edge
    # mask, friction, mass offset, motor strength, take-off prior weight and phase. Off by default.
    privileged_critic: bool = False

    # Observation noise
    add_noise: bool = True
    noise_level: float = 1.0
    dof_pos_noise: float = 0.01
    dof_vel_noise: float = 1.5
    ang_vel_noise: float = 0.05
    gravity_noise: float = 0.05


@dataclass
class CommandConfig:
    """Velocity commands."""
    lin_vel_x_range: Tuple[float, float] = (0.4, 0.8)   # [m/s] Initial dynamic range for curriculum start
    resampling_time: float = 6.0                        # [s]
    # Segment B (run-up speed); all off by default. With lin_vel_x_range = (lo, hi):
    # level_top > 0: obstacle episodes at level l (fraction f = l / (levels - 1)) draw commands from
    #   [lo + f (level_top - hi) / 2, hi + f (level_top - hi)], e.g. 0.5-0.8 at L0 to 0.85-1.5 at L9.
    level_top: float = 0.0
    # Widened variant (fix, 22 Nov): the lower end stays at lo, so obstacle episodes draw from
    # [lo, hi + f (level_top - hi)]. With the shifted range, B3 policies trained at levels 8-9
    # rarely saw commands near 0.5 m/s and stalled at them (phase_5_plus/B_run_up_speed.md).
    level_cmd_widen: bool = False
    # sprint_frac > 0: that fraction of flat episodes draws commands from [hi, sprint_top].
    sprint_frac: float = 0.0
    sprint_top: float = 0.0
    # speed_gate_start > 0: both extensions are capped at a speed that starts here and rises by
    # speed_gate_step whenever the last speed_gate_episodes sprint episodes tracked their command to
    # at least speed_gate_ratio (mean of min(v, cmd) / cmd). Runner-side; see runner.py.
    speed_gate_start: float = 0.0
    speed_gate_step: float = 0.1
    speed_gate_ratio: float = 0.85
    speed_gate_episodes: int = 100
    # Relative gate (fix, 22 Nov): the absolute ratio above is measured on noisy training rollouts
    # over whole episodes and curved routes, which caps it near 0.6 even for a policy that tracks
    # 1.0 m/s (phase_5_plus/B_run_up_speed.md). With speed_gate_relative, only steady-state steps
    # count (after the first second, more than 0.6 m from the active goal), and the gate opens when
    # the sprint ratio reaches speed_gate_ratio times the same ratio of ordinary flat episodes in
    # the same rollouts (same noise, same kind of routes).
    speed_gate_relative: bool = False


@dataclass
class CurriculumConfig:
    """Velocity command curriculum parameters (Path 1)."""
    enabled: bool = True
    initial_vel_x_range: Tuple[float, float] = (0.4, 0.8)  # Starting range [m/s]
    target_vel_x_max: float = 2.0                          # Final target top speed [m/s]
    update_interval_iters: int = 50                        # Check performance every N iterations (calibrated for v4)
    success_threshold: float = 0.18                        # Empirically tuned tracking reward threshold (calibrated for v4)
    vel_step: float = 0.05                                 # Speed expansion step [m/s]


@dataclass
class RewardConfig:
    """Reward scales (per second; training code multiplies by dt)."""
    # Tracking
    tracking_goal_vel: float  = 1.5
    tracking_sigma: float     = 0.25
    tracking_yaw: float       = 0.5     # Extreme Parkour paper line 297

    # Gait shaping (ETH Rudin et al. / Walk These Ways)
    feet_air_time: float      = 1.5
    alive: float              = 3.0     # boosted from 0.5 to keep step returns healthy and prevent policy suicide
    # Slow-command fix (22 Nov): alive x min(1, cmd / alive_cmd_ref) when > 0. At the lowest commands
    # the alive term (3.0/s) outweighs the speed term (<= 1.5 x cmd), and speed-trained policies
    # dawdled at 0.5 m/s (phase_5_plus/B_run_up_speed.md section 11). 0 = off.
    alive_cmd_ref: float      = 0.0
    base_height: float        = -15.0
    target_base_height: float = 0.26

    # Stability / regularization (Anti-zigzag & heading stabilization)
    lin_vel_z: float          = -1.0
    lin_vel_y: float          = -0.5     # penalizes lateral drift / crabbing
    ang_vel_xy: float         = -0.05
    ang_vel_z: float          = -0.05    # penalizes yaw rate oscillation / zig-zag
    orientation: float        = -1.0
    dof_acc: float            = -2.5e-7
    action_rate: float        = -0.05
    action_magnitude: float   = -0.01
    torques: float            = -1e-5
    collision: float          = -10.0
    dof_error: float          = -0.02

    only_positive_rewards: bool = True

    # Phase 3 iteration 2 ("v2" reward arm). Event rewards, added after the
    # only_positive_rewards clip like the failure penalty. 0.0 = iteration-1 behaviour.
    # Calf contacts within this distance [m] of the same leg's foot centre are foot contact,
    # not collisions. 0.0 = legacy behaviour. The calf capsule (r=0.01) ends at the foot centre
    # (sphere r=0.022), so in stance its end cap carries ~11-13 N of ground force; the legacy
    # count therefore penalised ordinary walking (~0.4-0.8 "collisions" per step).
    collision_foot_exclusion_radius: float = 0.0
    waypoint_bonus: float     = 0.0     # per intermediate goal reached
    course_bonus: float       = 0.0     # on reaching the final goal


@dataclass
class TerminationConfig:
    """Termination / episode-reset thresholds."""
    roll_limit: float  = 1.5    # [rad] — fall detection
    pitch_limit: float = 1.5    # [rad]
    height_min: float  = 0.15   # [m] — too close to ground
    yaw_limit: float   = 1.57   # [rad] ~90 deg heading deviation limit


@dataclass
class DomainRandConfig:
    """Domain randomisation settings."""
    randomize_friction: bool = True
    friction_range: Tuple[float, float] = (0.5, 2.0)

    randomize_base_mass: bool = True
    added_mass_range: Tuple[float, float] = (0.0, 3.0)

    push_robots: bool = True
    push_interval_s: float = 8.0   # [s]
    max_push_vel_xy: float = 0.5   # [m/s]

    randomize_motor_strength: bool = True
    motor_strength_range: Tuple[float, float] = (0.8, 1.2)


@dataclass
class EnvConfig:
    """High-level environment settings."""
    num_envs: int = 16         # Parallel environments for accelerated PPO rollouts
    episode_length_s: float = 20.0


@dataclass
class RouteSamplingConfig:
    """Phase 3 iteration 2: training-only route sampling (see routes.py)."""
    enabled: bool = False
    n_goals: int = 3
    segment_x_range: Tuple[float, float] = (1.5, 2.2)   # forward advance per goal [m]
    lateral_jitter: float = 0.2                          # |y| bound for even-indexed goals [m]
    offset_start: float = 0.5                            # middle-goal |y| bound at level 0 [m]
    offset_max: float = 1.4                              # middle-goal |y| bound at level 1 [m]
    bearing_max_deg: float = 30.0                        # whole-course rotation bound
    min_goal_spacing: float = 1.0                        # [m]
    max_turn_deg: float = 75.0                           # below the ~90 deg heading termination
    feasible_speed: float = 0.4                          # slowest commanded speed [m/s]
    feasible_time_fraction: float = 0.9
    max_resample: int = 100
    # Curriculum on the offset bound (level in [0, 1]).
    # "success": +level_step when training success >= success_threshold. Measured caveat: with the
    #   learned action std ~1.0-1.4, even ckpt 3200 succeeds only ~5 % of stochastic training
    #   episodes (deterministic: 100 %), so this gate may never fire.
    # "linear": level = initial_level + (1 - initial_level) * min(1, updates / ramp_iters).
    curriculum: bool = True
    schedule: str = "success"
    ramp_iters: int = 1000
    initial_level: float = 0.0
    level_step: float = 0.1
    success_threshold: float = 0.75
    update_interval_iters: int = 50
    min_episodes: int = 50


@dataclass
class WaypointConfig:
    enabled: bool = False
    points: Tuple[Tuple[float, float], ...] = ((2.0, 0.0), (4.0, 0.5), (6.0, 0.0))
    acceptance_radius: float = 0.3
    route: RouteSamplingConfig = field(default_factory=RouteSamplingConfig)


@dataclass
class HeightScanConfig:
    """Phase 4 yaw-aligned terrain-height grid (see height_scan.py). Opt-in.

    Grid matches the original teacher's measured points: x in [-0.45, 1.2] m,
    y in [-0.75, 0.75] m, 0.15 m spacing -> 12 x 11 = 132 samples appended
    after all other observation entries.
    """
    enabled: bool = False
    x_points: Tuple[float, ...] = tuple(round(-0.45 + 0.15 * i, 4) for i in range(12))
    y_points: Tuple[float, ...] = tuple(round(-0.75 + 0.15 * i, 4) for i in range(11))
    ref_offset: float = 0.3          # h = clip(base_z - ref_offset - terrain_z, *clip)
    clip: Tuple[float, float] = (-1.0, 1.0)
    ray_start_height: float = 1.0    # rays start this far above base_z [m]
    max_ray_dist: float = 3.0        # farther hits / no hit -> clip[1]
    update_every: int = 1            # policy steps between refreshes (1 = 50 Hz)


@dataclass
class TerrainConfig:
    """Phase 5 obstacle terrain with a per-type difficulty curriculum (see terrain.py). Opt-in.

    Ported from the team's parkour environment (Extreme Parkour terrain generator): one obstacle
    on a straight course, `obstacle_x` metres ahead of the start, with difficulty levels
    0 .. num_levels-1 per obstacle type. Size = lo + (hi - lo) * level / (num_levels - 1).
    """
    enabled: bool = False
    types: Tuple[str, ...] = ("flat", "hurdle", "step", "gap")
    weights: Tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)   # per-episode sampling weights
    obstacle_x: float = 2.5           # hurdle centre, step edge and gap near edge [m]
    hurdle_length: float = 0.2        # along the course (2.40 .. 2.60 m by default)
    pit_depth: float = 0.5            # gap floor below the running surface [m]
    hurdle_height: Tuple[float, float] = (0.03, 0.20)   # level 0 .. max level [m]
    step_height: Tuple[float, float] = (0.02, 0.20)
    gap_width: Tuple[float, float] = (0.05, 0.40)
    num_levels: int = 10
    initial_level: int = 0
    curriculum: bool = True
    # Level up when the base got past obstacle_x + promote_margin during the episode (3.2 m);
    # level down when it never got past obstacle_x - demote_margin (2.3 m). Otherwise unchanged.
    promote_margin: float = 0.7
    demote_margin: float = 0.2
    # Obstacle courses: approach, landing and final goals. Flat episodes keep the normal course
    # (random routes when route sampling is on).
    goals: Tuple[Tuple[float, float], ...] = ((1.8, 0.0), (3.2, 0.0), (5.5, 0.0))
    fixed_type: str = ""              # evaluation: always this type ("" = sample by weight)
    fixed_level: int = -1             # evaluation: always this level (>= 0 disables the curriculum)

    # Terrain reward (Phase 5, "t1"). Off by default, so terrain runs without it and every earlier
    # configuration replay unchanged. All terms act only in obstacle episodes (not "flat").
    # See documentation/phase5_terrain.md section 7 for the derivation of each value.
    shaping: bool = False
    # One-off event reward when the base first passes the landing point (obstacle_x +
    # promote_margin). Added after the only_positive_rewards clip, like the waypoint bonuses.
    cross_bonus: float = 5.0
    # Obstacle zone: x in [obstacle_x - zone_before, obstacle_x + promote_margin]. Inside it the
    # orientation penalty and the vertical-velocity penalty are multiplied by these factors
    # (Extreme Parkour sets the orientation penalty to zero on parkour terrain).
    zone_before: float = 0.6
    zone_orientation_scale: float = 0.0
    zone_lin_vel_z_scale: float = 0.5
    # Foot hitting a vertical face: per second, while any foot's horizontal contact force exceeds
    # stumble_ratio times its vertical force (Extreme Parkour feet_stumble, weight -1).
    feet_stumble: float = -1.0
    stumble_ratio: float = 4.0
    # Anti-stall: before the landing point, end the episode as a failure (same -10 penalty as a
    # fall) when the furthest x reached has advanced less than stall_min_progress metres over the
    # last stall_window_s seconds. Evaluation turns this off so all policies are scored alike.
    stall_terminate: bool = True
    stall_window_s: float = 1.5
    stall_min_progress: float = 0.15
    # Non-terminating alternative: per-second penalty while stalled (applied after the clip).
    stall_penalty: float = 0.0
    # Terrain-aware swing height in the gait generator: when an obstacle of height h lies within
    # swing_lookahead metres ahead of the base, the swing phase adds swing_gain * clip(h/0.2, 0, 1)
    # rad of extra thigh and calf flexion (plus swing_min for any obstacle). Off by default.
    swing_boost: bool = False
    swing_lookahead: float = 0.7
    swing_gain: float = 0.6
    swing_min: float = 0.25
    # Per-leg variant of swing_boost (requires swing_boost): each leg gets its own lift from the
    # terrain profile ahead of that foot, and the extra thigh protraction is phase-delayed
    # (lift the foot first, then reach forward) so the shin does not swing into the riser.
    # Rear legs also shift their stance forward near an obstacle. Off by default.
    swing_per_leg: bool = False
    swing_leg_window: float = 0.35     # metres ahead of each foot that are scanned
    rear_thigh_shift: float = 0.15     # rad: rear base_thigh 0.96 -> 0.81 while lifting
    # Count calf (shin) hits on vertical terrain faces in the stumble penalty, not only feet.
    stumble_calf: bool = False
    # Privileged obstacle-skill observation (teacher only), appended after the height scan:
    # [walk, climb (hurdle/step), jump (gap)] one-hot, gated to the obstacle zone, plus the
    # signed distance to the obstacle edge / 1 m and the obstacle size / 0.4 m (5 values).
    skill_obs: bool = False
    # Posture reward (gait quality away from obstacles). Outside the obstacle zone (and on flat
    # episodes) the residual action and the joint deviation from the gait generator target are
    # penalized and the orientation penalty is scaled up; inside the zone they are relaxed.
    posture_reward: bool = False
    posture_orientation_scale: float = 5.0      # x reward.orientation outside the zone
    posture_residual: float = -0.1              # per second, x mean(action^2) outside the zone
    # Segment B: "all" (default) applies posture_residual in every episode outside the zone;
    # "obstacle" only in obstacle episodes, so flat episodes may use the residual freely for speed.
    posture_residual_scope: str = "all"
    posture_roll: float = -10.0                 # per second, x roll^2 [rad^2] everywhere
    posture_unclipped: bool = True              # posture terms are added after the >= 0 clip
    # Posture v2 terms (all 0 = off; set together by train.py --posture_v2). Per second.
    posture_hip: float = 0.0            # x sum(hip abduction deviation^2), everywhere (splay, lean)
    posture_height: float = 0.0         # x (base height above surface - target)^2, outside the zone
    posture_zone_pitch: float = 0.0     # x max(0, |pitch| - zone_pitch_free)^2, inside the zone
    zone_pitch_free: float = 0.25       # rad of pitch allowed for free while crossing
    hind_clearance: float = 0.0         # x mean over airborne hind feet of clip(clearance, 0, 0.12)/0.12, in the zone
    # Front-leg brace in the gait generator (requires swing_per_leg; hurdles only): while a hind
    # leg is lifting over the hurdle and both front feet are past it, the front legs stop swinging and hold a
    # stance with the feet front_brace rad forward, as a stable base against pitching over.
    front_brace: float = 0.0            # rad (0 = off)
    # Hind-leg lift (requires swing_per_leg). rear_lift_scale multiplies the hind legs' per-leg lift
    # (late thigh reach and early calf fold). The calf fold already reaches the joint limit at high
    # levels, so rear_knee_lift adds in-phase thigh flexion, k * lift * sin(phase), to raise the knee.
    rear_lift_scale: float = 1.0
    rear_knee_lift: float = 0.0
    # Left/right hip-abduction symmetry (per second): x sum over the front and hind pairs of
    # ((q_L - d_L) + (q_R - d_R))^2. Mirrored splay is free (posture_hip handles it); a lean is not.
    posture_hip_sym: float = 0.0
    # Segment C (all off by default).
    # Edge penalty (Extreme Parkour feet_edge): per second, edge_penalty x number of feet in contact
    # within 5 cm (along x) of an obstacle edge, in obstacle episodes. Added after the >= 0 clip and
    # multiplied by the runner's penalty ramp (penalty_ramp_iters).
    edge_penalty: float = 0.0
    # Ramp for new penalties: weight factor 0.2 -> 1.0 linearly over this many updates (0 = full).
    penalty_ramp_iters: int = 0
    # Obstacle-zone relief: inside the zone the torque, joint-acceleration, action-rate and
    # action-magnitude penalties are multiplied by zone_relief, and zone_energy (per second,
    # negative) charges positive mechanical power sum(max(tau * qdot, 0)) [W]; braking is free.
    zone_relief: float = 1.0
    zone_energy: float = 0.0
    # Gap curriculum: demote a gap episode that reached the gap but did not land beyond it
    # (default rule: only episodes that never reached the obstacle are demoted).
    gap_demote: bool = False
    # Segment D: take-off prior (off by default). Once per obstacle episode, when the front feet
    # come within prior_lead metres of the first obstacle edge, a scripted motion is added to the
    # joint targets for prior_duration seconds (the hind legs start prior_hind_delay seconds later):
    #   first 40 %: crouch  - calf flexes by prior_crouch, thigh by prior_crouch / 2 (sine bump)
    #   last 60 %:  push    - calf extends by prior_push_front / prior_push_hind, thigh by prior_hip
    # scaled by the runner's prior weight, which follows prior_fade = (start, end) updates: 1 until
    # start, then a cosine fade to exactly 0 at end (train.py requires the run to reach end).
    takeoff_prior: bool = False
    prior_lead: float = 0.25
    prior_duration: float = 0.3
    prior_hind_delay: float = 0.15
    prior_crouch: float = 0.3
    prior_push_front: float = 0.6
    prior_push_hind: float = 0.6
    prior_hip: float = 0.2
    prior_fade: Tuple[int, int] = (0, 0)
    # Obstacle types the prior acts on. The open-loop search (run_guide 8.5) found it costs step
    # success (L6 0.63 -> about 0.3) while being about neutral on hurdles and gaps.
    prior_types: Tuple[str, ...] = ("hurdle", "step", "gap")
    # Segment E: gait-generator fade near obstacles (off by default). In obstacle episodes of the
    # types in cpg_fade_types, the gait generator's joint-target offsets are multiplied by
    #   1 - cpg_fade * w * z(x)
    # where z(x) is 1 for base x inside [first edge - cpg_fade_before, last edge + cpg_fade_after],
    # falling linearly to 0 over cpg_fade_ramp metres on both sides, and w is the runner's schedule
    # weight (0 until cpg_fade_sched[0] updates, linear to 1 at cpg_fade_sched[1]; 1 when no runner
    # sets it, e.g. in evaluation). The policy residual then has direct joint control there.
    cpg_fade: float = 0.0
    cpg_fade_before: float = 0.45
    cpg_fade_after: float = 0.45
    cpg_fade_ramp: float = 0.25
    cpg_fade_sched: Tuple[int, int] = (0, 0)
    cpg_fade_types: Tuple[str, ...] = ("hurdle", "step", "gap")
    # Segment F: gap rewards (off by default; gap episodes only, added after the >= 0 clip).
    # gap_land_bonus: one-off, when a front foot first touches down beyond the far lip.
    # gap_height: per second, x clip((base height - gap_height_ref) / 0.1, 0, 1) while the base is
    # within [near lip - 0.2 m, far lip + 0.1 m] (height measured over the filled trench).
    gap_land_bonus: float = 0.0
    gap_height: float = 0.0
    gap_height_ref: float = 0.30
    # gap_foot: per second, x number of feet below the running surface (deeper than 2 cm) between the
    # lips (negative). In the 21 Nov diagnosis most gap failures, even at 5-13 cm widths, began
    # with a foot dropping into the trench.
    gap_foot: float = 0.0
    # Segment G: adaptive per-type level windows set by the runner (runner.AdaptiveLevels). When
    # on, an obstacle episode's level is drawn from the runner's window for its type instead of the
    # per-environment promote/demote rule.
    adaptive_levels: bool = False
    adaptive_up: float = 0.65       # cross rate at the top level that raises it by one
    adaptive_down: float = 0.30     # cross rate at the top level below which it drops by one
    adaptive_min_n: int = 20        # episodes at the top level needed for a decision
    adaptive_cooldown: int = 10     # updates between two changes of one type (trust region)
    # Hind-leg contact penalty: per second, hind_contact x number of hind thigh/calf/foot geoms
    # touching a near-vertical obstacle face (|n_z| < 0.5), on hind_contact_types only (0 = off).
    hind_contact: float = 0.0
    hind_contact_types: Tuple[str, ...] = ("hurdle", "step")
    uniform_levels: bool = False    # distillation: draw every episode's level uniformly from 0 .. num_levels-1


@dataclass
class A1EnvConfig:
    """Master config — aggregates all sub-configs."""
    sim: SimConfig          = field(default_factory=SimConfig)
    control: ControlConfig  = field(default_factory=ControlConfig)
    init_state: InitStateConfig = field(default_factory=InitStateConfig)
    obs: ObsConfig          = field(default_factory=ObsConfig)
    command: CommandConfig  = field(default_factory=CommandConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    reward: RewardConfig    = field(default_factory=RewardConfig)
    term: TerminationConfig = field(default_factory=TerminationConfig)
    domain_rand: DomainRandConfig = field(default_factory=DomainRandConfig)
    env: EnvConfig          = field(default_factory=EnvConfig)
    waypoint: WaypointConfig = field(default_factory=WaypointConfig)
    height_scan: HeightScanConfig = field(default_factory=HeightScanConfig)
    terrain: TerrainConfig = field(default_factory=TerrainConfig)

    # Path to the A1 MuJoCo XML.  Can be overridden at launch.
    model_path: str = "assets/a1/a1.xml"

    @property
    def policy_dt(self) -> float:
        """Time between policy steps [s]."""
        return self.sim.dt * self.sim.decimation

    @property
    def max_episode_steps(self) -> int:
        return int(np.ceil(self.env.episode_length_s / self.policy_dt))


def apply_config_dict(cfg, values: dict):
    """Restore a dataclasses.asdict() snapshot onto a config, recursing into nested dataclasses.

    Unknown keys from newer snapshots are ignored, and keys missing from older snapshots keep
    their current defaults, so iteration-1 checkpoints restore exactly as before.
    """
    import dataclasses
    for key, value in values.items():
        if not hasattr(cfg, key):
            continue
        current = getattr(cfg, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            apply_config_dict(current, value)
        else:
            setattr(cfg, key, value)
    return cfg


# ---------------------------------------------------------------------------
# PPO hyper-parameters
# ---------------------------------------------------------------------------

@dataclass
class PolicyConfig:
    """Actor / critic network architecture."""
    actor_hidden_dims: Tuple[int, ...] = (512, 256, 128)
    critic_hidden_dims: Tuple[int, ...] = (512, 256, 128)
    activation: str = "elu"
    init_noise_std: float = 1.0
    # Phase 3 iteration 2 ablation: optional cap on the learned action std. After every PPO
    # update (and at warm start) log_std is clamped to log(cap), where the cap moves linearly from
    # std_cap_start to std_cap_end over std_cap_iters updates of this run. 0.0 = disabled.
    # Measured: ckpt 3200 has std 0.95-1.43 and falls in 23/40 stochastic training episodes.
    std_cap_start: float = 0.0
    std_cap_end: float = 0.0
    std_cap_iters: int = 1000
    # Critic input size; 0 = same as the actor's (no privileged critic inputs).
    critic_obs_dim: int = 0


@dataclass
class PPOConfig:
    """PPO algorithm hyper-parameters — mirrors LeggedRobotCfgPPO."""
    # Collection
    num_steps_per_env: int  = 24        # rollout horizon (policy steps)
    # B5 (22 Nov): bootstrap the value at a successful course end like at a timeout. Without it a
    # success is terminal: it ends the stream of non-negative per-step reward (alive 3.0/s), so
    # finishing is worth less than walking slowly, most of all at low speed commands
    # (phase_5_plus/B_run_up_speed.md section 8).
    success_bootstrap: bool = False
    # Anchor (off by default): MSE between the action mean and a frozen reference policy on gap-zone states.
    anchor_checkpoint: str = ""
    anchor_coef: float = 0.0
    # Optimisation
    num_learning_epochs: int  = 5
    num_mini_batches: int     = 4
    learning_rate: float      = 2e-4
    weight_decay: float       = 1e-4
    schedule: str             = "adaptive"
    desired_kl: float         = 0.02
    # Loss coefficients
    value_loss_coef: float    = 1.0
    entropy_coef: float       = 0.01
    clip_param: float         = 0.2
    use_clipped_value_loss: bool = True
    max_grad_norm: float      = 1.0
    # Returns
    gamma: float = 0.99
    lam: float   = 0.95
    # Training budget
    max_iterations: int       = 15000
    # Checkpointing
    save_interval: int        = 200
    experiment_name: str      = "a1_flat_walk"


@dataclass
class TrainConfig:
    """Top-level training config."""
    seed: int = 42
    device: str = "cpu"          # "cuda" if GPU available
    policy: PolicyConfig  = field(default_factory=PolicyConfig)
    ppo: PPOConfig        = field(default_factory=PPOConfig)
    log_dir: str          = "logs"
