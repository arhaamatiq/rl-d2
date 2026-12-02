"""Hardware interface spec: internal consistency and agreement with the builder kit.

The kit comparison needs an unpacked kit (``deploy/arena/fetch_kit.sh``) and is
skipped without one. Everything else is pure Python.
"""

import json
import math
from pathlib import Path

import pytest

from rl_d2.hw import spec

REPO = Path(__file__).resolve().parents[1]
KIT = REPO / "deploy" / "arena" / ".kit" / "g1-builder-kit"


def _mirror(name: str) -> str:
  return name.replace("left_", "\0").replace("right_", "left_").replace("\0", "right_")


def test_shapes_and_order():
  n = spec.NUM_JOINTS
  assert n == 29 and len(set(spec.JOINT_NAMES)) == 29
  for field in (spec.DEFAULT_POSE, spec.HOST_KP, spec.HOST_KD, spec.HOST_MAX_TORQUE,
                spec.HOST_MAX_VELOCITY, spec.HOST_POSITION_LIMITS, spec.ACTION_SCALE, spec.EFFORT_LIMIT):
    assert len(field) == n
  # Unitree SDK order: left leg, right leg, waist, left arm, right arm.
  assert spec.JOINT_NAMES[0] == "left_hip_pitch_joint" and spec.JOINT_NAMES[6] == "right_hip_pitch_joint"
  assert spec.JOINT_NAMES[12:15] == ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
  assert spec.JOINT_NAMES[15] == "left_shoulder_pitch_joint" and spec.JOINT_NAMES[22] == "right_shoulder_pitch_joint"
  assert spec.OBS_DIM == 3 + 3 + 3 + 2 + 29 * 3 == 98
  assert sum(w for _, w in spec.OBS_LAYOUT) == spec.OBS_DIM


def test_left_right_symmetry():
  """Mirrored joints share gains, scales and limits; the default pose mirrors with roll/yaw negated."""
  for i, name in enumerate(spec.JOINT_NAMES):
    j = spec.JOINT_NAMES.index(_mirror(name))
    sign = -1.0 if ("roll" in name or "yaw" in name) else 1.0
    assert spec.DEFAULT_POSE[j] == pytest.approx(sign * spec.DEFAULT_POSE[i])
    for field in (spec.HOST_KP, spec.HOST_KD, spec.HOST_MAX_TORQUE, spec.HOST_MAX_VELOCITY, spec.ACTION_SCALE):
      assert field[i] == field[j], name
    lo, hi = spec.HOST_POSITION_LIMITS[i]
    mlo, mhi = spec.HOST_POSITION_LIMITS[j]
    if sign > 0:
      assert (lo, hi) == pytest.approx((mlo, mhi))
    else:
      assert (lo, hi) == pytest.approx((-mhi, -mlo))


def test_default_pose_and_unit_action_stay_inside_limits():
  soft = spec.soft_position_limits()
  for name, q0, scale, (lo, hi), kp, torque in zip(
    spec.JOINT_NAMES, spec.DEFAULT_POSE, spec.ACTION_SCALE, soft, spec.HOST_KP, spec.HOST_MAX_TORQUE, strict=True
  ):
    assert lo < q0 < hi, name
    # A unit action from the default pose must not, by itself, saturate the torque budget.
    assert kp * scale <= spec.TORQUE_TARGET_FRACTION * torque, name
  assert all(math.isfinite(v) for v in spec.DEFAULT_POSE)


def test_as_dict_round_trips_through_json():
  d = json.loads(json.dumps(spec.as_dict()))
  assert d["joint_names"] == list(spec.JOINT_NAMES)
  assert d["obs_dim"] == spec.OBS_DIM
  assert [tuple(x) for x in d["obs_layout"]] == list(spec.OBS_LAYOUT)


@pytest.mark.skipif(not KIT.is_dir(), reason="builder kit not fetched")
def test_matches_builder_kit_profile_and_joint_order():
  profile = json.loads((KIT / "robot_safety/profiles/g1_type5.template.json").read_text())
  namespace: dict = {}
  exec((KIT / "robot_safety/hardware_constants.py").read_text(), namespace)  # constants only
  kit_names = tuple(f"{n}_joint" for n in namespace["G1_29_JOINT_NAMES"])
  assert kit_names == spec.JOINT_NAMES
  for i, name in enumerate(namespace["G1_29_JOINT_NAMES"]):
    row = profile["joints"][name]
    assert row["kp"] == spec.HOST_KP[i], name
    assert row["kd"] == spec.HOST_KD[i], name
    assert row["max_torque_nm"] == spec.HOST_MAX_TORQUE[i], name
    assert row["max_velocity_rad_secs"] == spec.HOST_MAX_VELOCITY[i], name
    assert (row["position_min_rad"], row["position_max_rad"]) == pytest.approx(spec.HOST_POSITION_LIMITS[i]), name
  joint_checks = (KIT / "robot_safety/joint_checks.py").read_text()
  assert f"TORQUE_TARGET_FRACTION = {spec.TORQUE_TARGET_FRACTION}" in joint_checks
