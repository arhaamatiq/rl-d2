"""Single source of truth for the hardware interface.

Joint order, default pose, the PD gains the robot will actually run, torque
budgets, action scaling and the observation layout. The training environment
(``env_cfg.py``), the exported deploy bundle (``export.py``) and the Arena
controller (``deploy/arena``) all derive from this file, and
``tests/test_hw_spec.py`` checks them against each other and against the builder
kit, so a mapping bug fails a test instead of a robot.

Plain Python on purpose: no torch, no mjlab, importable anywhere.

Sources
  * Joint order and limits: HIM Arena G1 builder kit e93c492-v1,
    ``robot_safety/hardware_constants.py`` and ``profiles/g1_type5.template.json``.
  * Gains: the same profile. Arena's checker discards the kp/kd a controller
    sends and applies the profile values ("host-approved gains apply"), so the
    policy is trained on exactly these.
  * Observation structure: unitree_rl_mjlab (Unitree, Apache-2.0), commit f954f6e,
    ``deploy/robots/g1/.../deploy.yaml``.
  * Default pose: mjlab 1.6.0 ``KNEES_BENT_KEYFRAME`` (the pose of Arena's
    g1-walker-99-v1 contract), matched to the host's stance at handoff.
"""

from __future__ import annotations

KIT_VERSION = "g1-builder-kit-e93c492-v1"
KIT_URL = "https://arena.himrobotics.com/policy-contracts/g1-builder-kit-e93c492-v1.zip"
KIT_SHA256 = "42b235a847bd89ff2ce63bbc56ff6c157e9fb2617abe72cb4d2fff7f2038222c"
KIT_REVISION = "e93c49267a7b6b905c6666c8c70668f8ee7ac397"

CONTROL_DT = 0.02  # s. Kit plant: 10 physics steps of 2 ms per command.
GAIT_PERIOD = 0.6  # s. One full left-right stride of the gait clock.
COMMAND_DEADBAND = 0.1  # |v_xy| + |w_z| at or below this means "stand".

# Unitree SDK motor order. The kit, rt/lowstate and mjlab's G1 all use it.
JOINT_NAMES: tuple[str, ...] = (
  "left_hip_pitch_joint",
  "left_hip_roll_joint",
  "left_hip_yaw_joint",
  "left_knee_joint",
  "left_ankle_pitch_joint",
  "left_ankle_roll_joint",
  "right_hip_pitch_joint",
  "right_hip_roll_joint",
  "right_hip_yaw_joint",
  "right_knee_joint",
  "right_ankle_pitch_joint",
  "right_ankle_roll_joint",
  "waist_yaw_joint",
  "waist_roll_joint",
  "waist_pitch_joint",
  "left_shoulder_pitch_joint",
  "left_shoulder_roll_joint",
  "left_shoulder_yaw_joint",
  "left_elbow_joint",
  "left_wrist_roll_joint",
  "left_wrist_pitch_joint",
  "left_wrist_yaw_joint",
  "right_shoulder_pitch_joint",
  "right_shoulder_roll_joint",
  "right_shoulder_yaw_joint",
  "right_elbow_joint",
  "right_wrist_roll_joint",
  "right_wrist_pitch_joint",
  "right_wrist_yaw_joint",
)
NUM_JOINTS = len(JOINT_NAMES)
LEG_WAIST = tuple(range(15))
ARMS = tuple(range(15, NUM_JOINTS))


def _by_pattern(table: dict[str, float], default: float | None = None) -> tuple[float, ...]:
  """Resolve a {substring: value} table to one value per joint, in JOINT_NAMES order.

  The first key contained in the joint name wins, so list specific keys first.
  """
  out = []
  for name in JOINT_NAMES:
    for key, value in table.items():
      if key in name:
        out.append(float(value))
        break
    else:
      if default is None:
        raise KeyError(f"no entry for {name}")
      out.append(float(default))
  return tuple(out)


# Default (standing) pose, rad: mjlab's KNEES_BENT_KEYFRAME, which is also the default
# pose of Arena's own g1-walker-99-v1 contract. It is chosen to match where the robot
# actually is when the policy takes over: Arena's startup balance controller holds
# hip pitch -0.40, knee +0.74, ankle pitch -0.35 at handoff (measured in the kit's
# plant), a crouch at 0.756 m pelvis height. With a near-straight default pose the
# policy had to stand up during the one-second handoff blend, and one policy tipped
# backward doing it (docs/hardware/design-notes.md, H16).
DEFAULT_POSE: tuple[float, ...] = _by_pattern(
  {
    "hip_pitch": -0.312,
    "knee": 0.669,
    "ankle_pitch": -0.363,
    "left_shoulder_pitch": 0.2,
    "right_shoulder_pitch": 0.2,
    "left_shoulder_roll": 0.2,
    "right_shoulder_roll": -0.2,
    "elbow": 0.6,
  },
  default=0.0,
)
DEFAULT_BASE_HEIGHT = 0.76  # m, pelvis height of the default pose on flat ground

# PD gains the robot runs (Arena profile g1_type5.template.json).
HOST_KP: tuple[float, ...] = _by_pattern(
  {"knee": 200.0, "hip": 150.0, "ankle": 40.0, "waist": 60.0}, default=60.0
)
HOST_KD: tuple[float, ...] = _by_pattern(
  {"knee": 4.0, "hip": 2.0, "ankle": 2.0, "waist": 1.5}, default=1.5
)

# Profile torque limits, N m. Arena clips each position target so that the PD
# demand stays inside TORQUE_TARGET_FRACTION of these.
HOST_MAX_TORQUE: tuple[float, ...] = _by_pattern(
  {
    "hip_roll": 139.0,
    "knee": 139.0,
    "hip": 88.0,
    "ankle": 35.0,
    "waist_yaw": 88.0,
    "waist": 35.0,
    "wrist_pitch": 5.0,
    "wrist_yaw": 5.0,
  },
  default=25.0,
)
TORQUE_TARGET_FRACTION = 0.9
EFFORT_LIMIT: tuple[float, ...] = tuple(TORQUE_TARGET_FRACTION * t for t in HOST_MAX_TORQUE)

# Profile velocity ratings, rad/s (exceeding them is a warning in the kit, not a stop).
HOST_MAX_VELOCITY: tuple[float, ...] = _by_pattern(
  {
    "hip_roll": 20.0,
    "knee": 20.0,
    "hip": 32.0,
    "ankle": 30.0,
    "waist_yaw": 32.0,
    "waist": 30.0,
    "wrist_pitch": 22.0,
    "wrist_yaw": 22.0,
  },
  default=37.0,
)

# Profile position limits, rad (min, max). Same numbers as the MJCF joint ranges.
HOST_POSITION_LIMITS: tuple[tuple[float, float], ...] = (
  (-2.5307, 2.8798),
  (-0.5236, 2.9671),
  (-2.7576, 2.7576),
  (-0.087267, 2.8798),
  (-0.87267, 0.5236),
  (-0.2618, 0.2618),
  (-2.5307, 2.8798),
  (-2.9671, 0.5236),
  (-2.7576, 2.7576),
  (-0.087267, 2.8798),
  (-0.87267, 0.5236),
  (-0.2618, 0.2618),
  (-2.618, 2.618),
  (-0.52, 0.52),
  (-0.52, 0.52),
  (-3.0892, 2.6704),
  (-1.5882, 2.2515),
  (-2.618, 2.618),
  (-1.0472, 2.0944),
  (-1.972222054, 1.972222054),
  (-1.614429558, 1.614429558),
  (-1.614429558, 1.614429558),
  (-3.0892, 2.6704),
  (-2.2515, 1.5882),
  (-2.618, 2.618),
  (-1.0472, 2.0944),
  (-1.972222054, 1.972222054),
  (-1.614429558, 1.614429558),
  (-1.614429558, 1.614429558),
)
SOFT_LIMIT_FACTOR = 0.9  # Same as the training env's soft_joint_pos_limit_factor.


def soft_position_limits() -> tuple[tuple[float, float], ...]:
  """Limits shrunk about their centre; the controller never commands past these."""
  out = []
  for lo, hi in HOST_POSITION_LIMITS:
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * SOFT_LIMIT_FACTOR
    out.append((mid - half, mid + half))
  return tuple(out)


# target = DEFAULT_POSE + ACTION_SCALE * action.
#   Legs and waist: 0.25 rad per unit action, the value unitree_rl_gym and NVIDIA
#   GR00T WBC pair with these leg gains on real G1s.
#   Arms: 0.1, wrist pitch/yaw 0.03. At the host's 60 N m/rad that is 6 N m and
#   1.8 N m per unit action, the same torque authority unitree_rl_mjlab gives its
#   arm joints (0.25 * effort / stiffness), and inside the 5 N m wrist budget.
ACTION_SCALE: tuple[float, ...] = _by_pattern(
  {"wrist_pitch": 0.03, "wrist_yaw": 0.03, "shoulder": 0.1, "elbow": 0.1, "wrist_roll": 0.1},
  default=0.25,
)

# Kit plant joint properties (g1_robot.xml): the nominal the training randomizes around.
PLANT_ARMATURE = 0.01
PLANT_FRICTIONLOSS = 0.3

# Actor observation: (term, width). Deployable inputs only: pelvis IMU, joint
# encoders, the command the controller itself issues, its own clock and its own
# previous action. No base linear velocity, no height, no contact.
OBS_LAYOUT: tuple[tuple[str, int], ...] = (
  ("base_ang_vel", 3),  # pelvis gyro, body frame, rad/s
  ("projected_gravity", 3),  # unit gravity in body frame, (0, 0, -1) upright
  ("command", 3),  # vx m/s, vy m/s, wz rad/s after the deadband
  ("phase", 2),  # sin, cos of the gait clock; (0, 0) when standing
  ("joint_pos", NUM_JOINTS),  # q - DEFAULT_POSE
  ("joint_vel", NUM_JOINTS),  # dq
  ("actions", NUM_JOINTS),  # previous raw action
)
OBS_DIM = sum(width for _, width in OBS_LAYOUT)


def obs_slices() -> dict[str, tuple[int, int]]:
  out, start = {}, 0
  for name, width in OBS_LAYOUT:
    out[name] = (start, start + width)
    start += width
  return out


def as_dict() -> dict:
  """Everything the deploy controller needs, JSON-serialisable."""
  return {
    "kit_version": KIT_VERSION,
    "kit_sha256": KIT_SHA256,
    "control_dt": CONTROL_DT,
    "gait_period": GAIT_PERIOD,
    "command_deadband": COMMAND_DEADBAND,
    "joint_names": list(JOINT_NAMES),
    "default_pose": list(DEFAULT_POSE),
    "action_scale": list(ACTION_SCALE),
    "kp": list(HOST_KP),
    "kd": list(HOST_KD),
    "max_torque": list(HOST_MAX_TORQUE),
    "max_velocity": list(HOST_MAX_VELOCITY),
    "position_limits": [list(p) for p in HOST_POSITION_LIMITS],
    "soft_position_limits": [list(p) for p in soft_position_limits()],
    "obs_layout": [[name, width] for name, width in OBS_LAYOUT],
    "obs_dim": OBS_DIM,
  }
