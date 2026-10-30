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
class WaypointConfig:
    enabled: bool = False
    points: Tuple[Tuple[float, float], ...] = ((2.0, 0.0), (4.0, 0.5), (6.0, 0.0))
    acceptance_radius: float = 0.3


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

    # Path to the A1 MuJoCo XML.  Can be overridden at launch.
    model_path: str = "assets/a1/a1.xml"

    @property
    def policy_dt(self) -> float:
        """Time between policy steps [s]."""
        return self.sim.dt * self.sim.decimation

    @property
    def max_episode_steps(self) -> int:
        return int(np.ceil(self.env.episode_length_s / self.policy_dt))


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


@dataclass
class PPOConfig:
    """PPO algorithm hyper-parameters — mirrors LeggedRobotCfgPPO."""
    # Collection
    num_steps_per_env: int  = 24        # rollout horizon (policy steps)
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
