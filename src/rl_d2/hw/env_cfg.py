"""Hardware-matched G1 velocity task.

Structure (observations, rewards, default pose, 50 Hz control) follows
unitree_rl_mjlab's ``Unitree-G1-Flat`` task. Three things differ, each because the
robot behind HIM Arena differs from Unitree's own deployment:

  * **Gains.** Arena's checker applies its own profile gains whatever a controller
    sends (hip 150/2, knee 200/4, ankle 40/2, waist and arms 60/1.5), so the
    actuators here use those, with torque limits at 90% of the profile ratings,
    the same budget Arena clips position targets to.
  * **Action scale.** 0.25 rad per unit action, the value unitree_rl_gym and
    NVIDIA GR00T WBC pair with these leg gains on real G1s. Unitree's mjlab scale
    (0.25 * effort / stiffness) assumes its softer 40-99 N m/rad gains.
  * **Randomization.** Wider than the reference and centred on the builder kit's
    plant (armature 0.01, friction loss 0.3, foot friction 2.0), because the
    first unknown the policy meets is Arena's simulator and the second is a real
    robot whose joint friction, latency and foot contact nobody has measured.

Levels:
  ``train``     the first recipe's ranges (``hw_v1``).
  ``train_v2``  the same with a wider foot-friction range (``hw_v2``).
  ``train_v3``  ``train_v2`` with wider leg start poses (``hw_v3``, the submitted recipe).
  ``stress``    harder than ``train`` in every randomized quantity; used only to judge.
  ``nominal``   no randomization, no noise; used for parity tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from rl_d2.hw import spec

# ----------------------------------------------------------------------------------
# Randomization levels
# ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Randomization:
  foot_friction: tuple[float, float]
  kp_scale: tuple[float, float]
  kd_scale: tuple[float, float]
  effort_scale: tuple[float, float]
  armature_scale: tuple[float, float]  # log-uniform about the kit's 0.01
  frictionloss: tuple[float, float]  # N m, absolute
  viscous_damping: tuple[float, float]  # N m s/rad, absolute, added passive damping
  torso_density_log: tuple[float, float]  # mass and inertia scale by exp(2 * alpha)
  torso_com: float  # m, +/- on each axis
  encoder_bias: float  # rad, +/-
  action_lag_steps: tuple[int, int]  # physics steps of 5 ms between policy and motor
  obs_lag_steps: tuple[int, int]  # control steps of 20 ms on IMU and encoders
  push_interval_s: tuple[float, float] | None
  push_lin: float  # m/s, +/- on x and y
  push_ang: float  # rad/s, +/- on roll and pitch
  noise_scale: float
  reset_leg_offset: float  # rad, +/-
  reset_arm_offset: float  # rad, +/-
  reset_base_vel: float  # m/s and rad/s, +/-


LEVELS: dict[str, Randomization] = {
  "train": Randomization(
    foot_friction=(0.35, 2.0),
    kp_scale=(0.85, 1.15),
    kd_scale=(0.7, 1.6),
    effort_scale=(0.85, 1.0),
    armature_scale=(0.35, 2.6),
    frictionloss=(0.0, 0.6),
    viscous_damping=(0.0, 1.0),
    torso_density_log=(-0.08, 0.10),
    torso_com=0.05,
    encoder_bias=0.015,
    action_lag_steps=(0, 4),
    obs_lag_steps=(0, 1),
    push_interval_s=(4.0, 8.0),
    push_lin=0.5,
    push_ang=0.52,
    noise_scale=1.0,
    reset_leg_offset=0.1,
    reset_arm_offset=0.5,
    reset_base_vel=0.2,
  ),
  "stress": Randomization(
    foot_friction=(0.25, 2.2),
    kp_scale=(0.75, 1.25),
    kd_scale=(0.5, 2.0),
    effort_scale=(0.75, 1.0),
    armature_scale=(0.25, 3.5),
    frictionloss=(0.0, 0.9),
    viscous_damping=(0.0, 1.5),
    torso_density_log=(-0.12, 0.14),
    torso_com=0.07,
    encoder_bias=0.025,
    action_lag_steps=(0, 6),
    obs_lag_steps=(0, 1),
    push_interval_s=None,  # the stress evaluator applies its own scheduled pushes
    push_lin=0.0,
    push_ang=0.0,
    noise_scale=1.5,
    # Starts are not made harder: on Arena the policy always takes over from a
    # robot the host is holding in a quiet stand. Large random joint offsets start
    # limbs inside the body or the floor, which tests the contact solver, not the policy.
    reset_leg_offset=0.05,
    reset_arm_offset=0.5,
    reset_base_vel=0.1,
  ),
  "nominal": Randomization(
    foot_friction=(1.0, 1.0),
    kp_scale=(1.0, 1.0),
    kd_scale=(1.0, 1.0),
    effort_scale=(1.0, 1.0),
    armature_scale=(1.0, 1.0),
    frictionloss=(spec.PLANT_FRICTIONLOSS, spec.PLANT_FRICTIONLOSS),
    viscous_damping=(0.0, 0.0),
    torso_density_log=(0.0, 0.0),
    torso_com=0.0,
    encoder_bias=0.0,
    action_lag_steps=(0, 0),
    obs_lag_steps=(0, 0),
    push_interval_s=None,
    push_lin=0.0,
    push_ang=0.0,
    noise_scale=0.0,
    reset_leg_offset=0.0,
    reset_arm_offset=0.0,
    reset_base_vel=0.0,
  ),
}

# Second training level, after the first official run was diagnosed: every robot that
# tripped a stop under stress had foot friction at the edges of the first range
# (mostly above 1.9), and the builder kit's own feet are at 2.0. The range now
# covers the stress range on both sides. Nothing else changes.
LEVELS["train_v2"] = replace(LEVELS["train"], foot_friction=(0.25, 2.6))

# Third level (the submitted recipe, ``hw_v3``): the default pose itself changed to
# the host's handoff stance (see spec.DEFAULT_POSE), and episodes start anywhere
# within 0.15 rad of it per leg joint, which covers the difference between the
# default and the stance the host actually holds (at most 0.09 rad).
LEVELS["train_v3"] = replace(LEVELS["train_v2"], reset_leg_offset=0.15)

# Commands the policy trains on. The hardware test uses vx 0.3-0.5 m/s and a slow
# turn in place, well inside these.
COMMAND_RANGES = {"lin_vel_x": (-0.5, 1.0), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-1.0, 1.0)}

ALIVE_BONUS = 10.0  # reward per second of not having fallen

LEG_WAIST_JOINTS = tuple(spec.JOINT_NAMES[i] for i in spec.LEG_WAIST)
ARM_JOINTS = tuple(spec.JOINT_NAMES[i] for i in spec.ARMS)


# ----------------------------------------------------------------------------------
# Robot
# ----------------------------------------------------------------------------------


def _actuators(lag: tuple[int, int]):
  """One actuator group per distinct (kp, kd, torque limit), from the spec."""
  from mjlab.actuator import BuiltinPositionActuatorCfg

  groups: dict[tuple[float, float, float], list[str]] = {}
  for name, kp, kd, effort in zip(
    spec.JOINT_NAMES, spec.HOST_KP, spec.HOST_KD, spec.EFFORT_LIMIT, strict=True
  ):
    groups.setdefault((kp, kd, effort), []).append(name)
  return tuple(
    BuiltinPositionActuatorCfg(
      target_names_expr=tuple(names),
      stiffness=kp,
      damping=kd,
      effort_limit=effort,
      armature=spec.PLANT_ARMATURE,
      frictionloss=spec.PLANT_FRICTIONLOSS,
      delay_min_lag=lag[0],
      delay_max_lag=lag[1],
      # A robot's latency is mostly constant with some jitter: hold the sampled lag
      # most of the time instead of redrawing it every physics step.
      delay_hold_prob=0.98 if lag[1] > lag[0] else 0.0,
    )
    for (kp, kd, effort), names in groups.items()
  )


def robot_cfg(lag: tuple[int, int] = (0, 0)):
  from mjlab.asset_zoo.robots import get_g1_robot_cfg
  from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

  cfg = get_g1_robot_cfg()
  cfg.init_state = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, spec.DEFAULT_BASE_HEIGHT),
    joint_pos=dict(zip(spec.JOINT_NAMES, spec.DEFAULT_POSE, strict=True)),
    joint_vel={".*": 0.0},
  )
  cfg.articulation = EntityArticulationInfoCfg(
    actuators=_actuators(lag), soft_joint_pos_limit_factor=spec.SOFT_LIMIT_FACTOR
  )
  return cfg


# ----------------------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------------------


def make_hw_env_cfg(level: str = "train"):
  """Build the hardware task at one randomization level."""
  from mjlab.envs import mdp as envs_mdp
  from mjlab.envs.mdp import dr
  from mjlab.envs.mdp.actions import JointPositionActionCfg
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from mjlab.managers.termination_manager import TerminationTermCfg
  from mjlab.tasks.velocity import mdp
  from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
  from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
  from mjlab.utils.noise import UniformNoiseCfg as Unoise

  from rl_d2.hw import mdp as hw_mdp

  r = LEVELS[level]
  # Start from mjlab's flat G1 task for its scene, contact sensors and physics
  # settings, then replace the robot, the MDP and the randomization.
  cfg = unitree_g1_flat_env_cfg(play=False)
  cfg.scene.entities = {"robot": robot_cfg(r.action_lag_steps)}

  action = cfg.actions["joint_pos"]
  assert isinstance(action, JointPositionActionCfg)
  action.scale = dict(zip(spec.JOINT_NAMES, spec.ACTION_SCALE, strict=True))
  # Arena clips every position target to the profile's joint limits before it
  # reaches a motor. mjlab does not, so a target past a limit would act as extra
  # torque in training and vanish on the robot. Clip here exactly as the host does.
  action.clip = {
    name: (lo, hi) for name, (lo, hi) in zip(spec.JOINT_NAMES, spec.HOST_POSITION_LIMITS, strict=True)
  }

  # ---- observations ---------------------------------------------------------------
  n = r.noise_scale
  lag = {"delay_min_lag": r.obs_lag_steps[0], "delay_max_lag": r.obs_lag_steps[1]}

  def noise(a: float):
    return Unoise(n_min=-a * n, n_max=a * n) if n > 0.0 else None

  cmd = {"command_name": "twist"}
  actor = {
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}, noise=noise(0.2), **lag
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity, noise=noise(0.05), **lag),
    "command": ObservationTermCfg(func=hw_mdp.command_deadband, params=cmd),
    "phase": ObservationTermCfg(func=hw_mdp.phase, params={"period": spec.GAIT_PERIOD, **cmd}),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, params={"biased": True}, noise=noise(0.01), **lag
    ),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, noise=noise(1.5), **lag),
    "actions": ObservationTermCfg(func=mdp.last_action),
  }
  assert tuple(actor) == tuple(name for name, _ in spec.OBS_LAYOUT)
  feet = SceneEntityCfg("robot", site_names=("left_foot", "right_foot"))
  critic = {
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}
    ),
    "base_ang_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}
    ),
    "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
    "command": ObservationTermCfg(func=hw_mdp.command_deadband, params=cmd),
    "phase": ObservationTermCfg(func=hw_mdp.phase, params={"period": spec.GAIT_PERIOD, **cmd}),
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "foot_height": ObservationTermCfg(func=hw_mdp.foot_height, params={"asset_cfg": feet}),
    "foot_air_time": ObservationTermCfg(
      func=mdp.foot_air_time, params={"sensor_name": "feet_ground_contact"}
    ),
    "foot_contact": ObservationTermCfg(
      func=mdp.foot_contact, params={"sensor_name": "feet_ground_contact"}
    ),
    "foot_contact_forces": ObservationTermCfg(
      func=mdp.foot_contact_forces, params={"sensor_name": "feet_ground_contact"}
    ),
  }
  cfg.observations = {
    "actor": ObservationGroupCfg(terms=actor, concatenate_terms=True, enable_corruption=n > 0.0),
    "critic": ObservationGroupCfg(terms=critic, concatenate_terms=True, enable_corruption=False),
  }
  # mjlab's flat task ray-casts foot height for its own rewards. On a plane the foot
  # site height is the same number, so the hardware task reads that and drops the sensor.
  cfg.scene.sensors = tuple(
    s for s in (cfg.scene.sensors or ()) if s.name != "foot_height_scan"
  )

  # ---- commands -------------------------------------------------------------------
  cfg.commands = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot",
      resampling_time_range=(3.0, 8.0),
      rel_standing_envs=0.15,
      rel_heading_envs=0.3,
      rel_forward_envs=0.25,
      heading_command=True,
      heading_control_stiffness=0.5,
      debug_vis=False,
      ranges=UniformVelocityCommandCfg.Ranges(heading=(-math.pi, math.pi), **COMMAND_RANGES),
    )
  }
  cfg.curriculum = {}

  # ---- events ---------------------------------------------------------------------
  v = r.reset_base_vel
  robot = SceneEntityCfg("robot")
  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform,
      mode="reset",
      params={
        "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.0, 0.03), "yaw": (-3.14, 3.14)},
        "velocity_range": {k: (-v, v) for k in ("x", "y", "roll", "pitch", "yaw")},
      },
    ),
    # Legs start near the stand pose. Arms start anywhere within a wide band: at
    # handoff on the robot they are wherever the operator left them.
    "reset_legs": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-r.reset_leg_offset, r.reset_leg_offset),
        "velocity_range": (-0.2 * (n > 0), 0.2 * (n > 0)),
        "asset_cfg": SceneEntityCfg("robot", joint_names=LEG_WAIST_JOINTS),
      },
    ),
    "reset_arms": EventTermCfg(
      func=mdp.reset_joints_by_offset,
      mode="reset",
      params={
        "position_range": (-r.reset_arm_offset, r.reset_arm_offset),
        "velocity_range": (0.0, 0.0),
        "asset_cfg": SceneEntityCfg("robot", joint_names=ARM_JOINTS),
      },
    ),
  }
  if r.push_interval_s is not None:
    events["push_robot"] = EventTermCfg(
      func=mdp.push_by_setting_velocity,
      mode="interval",
      interval_range_s=r.push_interval_s,
      params={
        "velocity_range": {
          "x": (-r.push_lin, r.push_lin),
          "y": (-r.push_lin, r.push_lin),
          "z": (-0.2, 0.2),
          "roll": (-r.push_ang, r.push_ang),
          "pitch": (-r.push_ang, r.push_ang),
          "yaw": (-0.78, 0.78),
        }
      },
    )
  if level != "nominal":
    foot_geoms = tuple(
      f"{side}_foot{i}_collision" for side in ("left", "right") for i in range(1, 8)
    )
    c = r.torso_com
    events.update({
      "foot_friction": EventTermCfg(
        mode="startup",
        func=dr.geom_friction,
        params={
          "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geoms),
          "operation": "abs",
          "ranges": r.foot_friction,
          "shared_random": True,
        },
      ),
      "encoder_bias": EventTermCfg(
        mode="startup",
        func=dr.encoder_bias,
        params={"asset_cfg": robot, "bias_range": (-r.encoder_bias, r.encoder_bias)},
      ),
      "torso_com": EventTermCfg(
        mode="startup",
        func=dr.body_com_offset,
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
          "operation": "add",
          "ranges": {0: (-c, c), 1: (-c, c), 2: (-c, c)},
        },
      ),
      "torso_mass": EventTermCfg(
        mode="startup",
        func=dr.pseudo_inertia,
        params={
          "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link", "pelvis")),
          "alpha_range": r.torso_density_log,
        },
      ),
      "pd_gains": EventTermCfg(
        mode="startup",
        func=dr.pd_gains,
        params={"asset_cfg": robot, "kp_range": r.kp_scale, "kd_range": r.kd_scale},
      ),
      "motor_strength": EventTermCfg(
        mode="startup",
        func=dr.effort_limits,
        params={"asset_cfg": robot, "effort_limit_range": r.effort_scale},
      ),
      "joint_armature": EventTermCfg(
        mode="startup",
        func=dr.joint_armature,
        params={
          "asset_cfg": robot,
          "operation": "scale",
          "distribution": "log_uniform",
          "ranges": r.armature_scale,
        },
      ),
      "joint_frictionloss": EventTermCfg(
        mode="startup",
        func=dr.joint_friction,
        params={"asset_cfg": robot, "operation": "abs", "ranges": r.frictionloss},
      ),
      "joint_damping": EventTermCfg(
        mode="startup",
        func=dr.joint_damping,
        params={"asset_cfg": robot, "operation": "abs", "ranges": r.viscous_damping},
      ),
    })
  cfg.events = events

  # ---- rewards (weights and shapes from unitree_rl_mjlab) --------------------------
  std_walking = {
    r".*hip_pitch.*": 0.5,
    r".*hip_roll.*": 0.15,
    r".*hip_yaw.*": 0.15,
    r".*knee.*": 0.5,
    r".*ankle_pitch.*": 0.15,
    r".*ankle_roll.*": 0.1,
    r".*waist_yaw.*": 0.15,
    r".*waist_roll.*": 0.1,
    r".*waist_pitch.*": 0.1,
    r".*shoulder_pitch.*": 0.15,
    r".*shoulder_roll.*": 0.1,
    r".*shoulder_yaw.*": 0.1,
    r".*elbow.*": 0.1,
    r".*wrist.*": 0.1,
  }
  std_running = dict(std_walking)
  std_running.update({
    r".*hip_roll.*": 0.25,
    r".*hip_yaw.*": 0.25,
    r".*ankle_pitch.*": 0.25,
    r".*waist_yaw.*": 0.25,
    r".*shoulder_pitch.*": 0.25,
  })
  torso = SceneEntityCfg("robot", body_names=("torso_link",))
  all_joints = SceneEntityCfg("robot", joint_names=(".*",))
  gate = {"command_name": "twist", "command_threshold": spec.COMMAND_DEADBAND}
  cfg.rewards = {
    # Reference weights are 1.0 and 1.0. Raised after two 15-minute development runs
    # (docs/hardware/DECISIONS.md H13): yaw-rate error under stress fell by a third
    # and the stops under stress halved.
    "track_linear_velocity": RewardTermCfg(
      func=hw_mdp.track_linear_velocity, weight=1.5, params={"std": math.sqrt(0.25), **cmd}
    ),
    "track_angular_velocity": RewardTermCfg(
      func=hw_mdp.track_angular_velocity, weight=2.5, params={"std": math.sqrt(0.5), **cmd}
    ),
    "body_orientation_l2": RewardTermCfg(
      func=hw_mdp.body_orientation_l2, weight=-1.0, params={"asset_cfg": torso}
    ),
    "pose": RewardTermCfg(
      func=mdp.variable_posture,
      weight=1.0,
      params={
        "asset_cfg": all_joints,
        "command_name": "twist",
        "std_standing": {".*": 0.05},
        "std_walking": std_walking,
        "std_running": std_running,
        "walking_threshold": spec.COMMAND_DEADBAND,
        "running_threshold": 1.5,
      },
    ),
    "body_ang_vel": RewardTermCfg(
      func=mdp.body_angular_velocity_penalty, weight=-0.05, params={"asset_cfg": torso}
    ),
    "angular_momentum": RewardTermCfg(
      func=mdp.angular_momentum_penalty, weight=-0.025, params={"sensor_name": "robot/root_angmom"}
    ),
    "is_terminated": RewardTermCfg(func=envs_mdp.is_terminated, weight=-200.0),
    # Not in the reference. With the host's stiff gains the smoothness penalties
    # outweigh every positive term under the random actions PPO starts from
    # (measured: -0.16 per step), and falling early then scores better than
    # surviving. A constant alive bonus makes survival worth more than any exit.
    "is_alive": RewardTermCfg(func=envs_mdp.is_alive, weight=ALIVE_BONUS),
    # Reference weight is -2.5e-7 at 40-99 N m/rad. Joint accelerations under the
    # same action noise scale with stiffness, so the weight is scaled down with it.
    "joint_acc_l2": RewardTermCfg(func=envs_mdp.joint_acc_l2, weight=-1.0e-7),
    "joint_pos_limits": RewardTermCfg(func=envs_mdp.joint_pos_limits, weight=-10.0),
    "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.05),
    "foot_gait": RewardTermCfg(
      func=hw_mdp.feet_gait,
      weight=0.5,
      params={
        "period": spec.GAIT_PERIOD,
        "offset": (0.0, 0.5),
        "threshold": 0.56,
        "command_name": "twist",
        "sensor_name": "feet_ground_contact",
      },
    ),
    "foot_clearance": RewardTermCfg(
      func=hw_mdp.feet_clearance,
      weight=-1.0,
      params={"target_height": 0.10, "asset_cfg": feet, **cmd},
    ),
    "foot_slip": RewardTermCfg(
      func=mdp.feet_slip,
      weight=-0.25,
      params={"sensor_name": "feet_ground_contact", "asset_cfg": feet, **gate},
    ),
    "soft_landing": RewardTermCfg(
      func=mdp.soft_landing, weight=-1e-3, params={"sensor_name": "feet_ground_contact", **gate}
    ),
    "stand_still": RewardTermCfg(
      func=hw_mdp.stand_still, weight=-1.0, params={"asset_cfg": all_joints, **cmd}
    ),
    "self_collisions": RewardTermCfg(
      func=mdp.self_collision_cost,
      weight=-1.0,
      params={"sensor_name": "self_collision", "force_threshold": 10.0},
    ),
  }

  # ---- terminations ---------------------------------------------------------------
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(70.0)}
    ),
  }
  cfg.episode_length_s = 20.0
  return cfg
