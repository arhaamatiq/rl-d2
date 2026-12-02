"""Arena controller core: arming gate, handoff, schedule, safe hold. NumPy only."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from rl_d2.hw import spec
from rl_d2.hw.bundle import write_zero_bundle

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy" / "arena"))
from controller.core import (  # noqa: E402
  ACTIVE,
  PREARM,
  SAFE,
  SCHEDULES,
  ControllerCore,
  projected_gravity,
)


class Clock:
  def __init__(self):
    self.t = 50.0

  def __call__(self):
    return self.t


def make(tmp_path, schedule="run1"):
  write_zero_bundle(tmp_path)
  clock, lines = Clock(), []
  return ControllerCore(str(tmp_path), schedule=schedule, log=lines.append, clock=clock), clock, lines


def state(q=None, quat=(1.0, 0.0, 0.0, 0.0), gyro=(0.0, 0.0, 0.0), **extra):
  q = list(spec.DEFAULT_POSE) if q is None else list(q)
  return dict(q=q, dq=[0.0] * 29, quat=list(quat), gyro=list(gyro), **extra)


def tilted(angle, axis="pitch"):
  h = 0.5 * angle
  return (math.cos(h), 0.0, math.sin(h), 0.0) if axis == "pitch" else (math.cos(h), math.sin(h), 0.0, 0.0)


def run(core, clock, s, steps):
  out = None
  for _ in range(steps):
    out = core.step(s)
    clock.t += 0.02
  return out


def arm(core, clock):
  run(core, clock, state(), 30)
  assert core.wants_arm()
  core.armed()


def test_gravity_convention():
  assert projected_gravity((1, 0, 0, 0)) == pytest.approx((0, 0, -1))
  # Pitched forward 90 degrees: gravity points along body +x.
  assert projected_gravity(tilted(math.pi / 2)) == pytest.approx((1, 0, 0), abs=1e-9)
  # Rolled right-side-down 90 degrees (positive roll): gravity along body -y... check sign by rotation.
  g = projected_gravity(tilted(math.pi / 2, "roll"))
  assert g == pytest.approx((0, -1, 0), abs=1e-9)


def test_nothing_is_sent_before_arming_and_arming_needs_a_still_standing_robot(tmp_path):
  core, clock, _ = make(tmp_path)
  assert core.step(state()) is None and not core.wants_arm()  # gate must hold for a while first
  run(core, clock, state(), 30)
  assert core.mode == PREARM and core.wants_arm()


@pytest.mark.parametrize("pose", ["supine", "prone", "left_side", "right_side", "seated", "spinning"])
def test_never_arms_unless_standing(tmp_path, pose):
  core, clock, lines = make(tmp_path)
  root = math.sqrt(0.5)
  q = list(spec.DEFAULT_POSE)
  quat, gyro = (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
  if pose == "seated":  # the kit's seated counterfactual: upright torso, legs out front
    for side in (0, 6):
      q[side + 0], q[side + 3], q[side + 4] = -1.45, 0.15, 0.0
  elif pose == "spinning":
    gyro = (0.0, 0.0, 2.0)
  else:
    quat = {"supine": (root, 0, -root, 0), "prone": (root, 0, root, 0),
            "left_side": (root, -root, 0, 0), "right_side": (root, root, 0, 0)}[pose]
  out = run(core, clock, state(q=q, quat=quat, gyro=gyro), 200)
  assert out is None and not core.wants_arm() and core.mode == PREARM
  assert any("not arming" in line for line in lines)


def test_straight_leg_start_pose_can_arm(tmp_path):
  """The kit's stand keyframe has all leg joints at zero."""
  core, clock, _ = make(tmp_path)
  q = [0.0] * 29
  run(core, clock, state(q=q), 30)
  assert core.wants_arm()


def test_command_stays_zero_until_handoff_then_follows_schedule(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  frame = run(core, clock, state(control_ready=False), 100)
  assert core.mode == ACTIVE and frame is not None and not core.command.any()
  assert frame["q"] == pytest.approx(list(spec.DEFAULT_POSE))  # zero-action bundle
  assert frame["dq"] == [0.0] * 29 and frame["tau"] == [0.0] * 29
  assert frame["kp"] == list(spec.HOST_KP) and frame["kd"] == list(spec.HOST_KD)
  run(core, clock, state(control_ready=True), int(9.0 / 0.02))
  assert not core.command.any()  # still inside the 10 s stand
  run(core, clock, state(control_ready=True), int(3.0 / 0.02))
  assert core.command == pytest.approx((0.3, 0.0, 0.0), abs=1e-6)
  total = sum(row[0] for row in SCHEDULES["run1"])
  run(core, clock, state(control_ready=True), int((total + 3.0) / 0.02))
  assert core.command == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)  # stands after the schedule


def test_arms_follow_measurement_before_handoff_and_ramp_after(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  q = list(spec.DEFAULT_POSE)
  hanging = [0.0] * 14  # arms straight down, far from the policy's arm pose
  q[15:] = hanging
  frame = run(core, clock, state(q=q, control_ready=False), 50)
  assert frame["q"][15:] == pytest.approx(hanging)  # no arm torque asked for while the host holds them
  assert frame["q"][:15] == pytest.approx(list(spec.DEFAULT_POSE[:15]))  # legs are the policy's
  previous, biggest = np.array(frame["q"][15:]), 0.0
  for _ in range(int(core.arm_ramp_s / 0.02) + 20):
    frame = core.step(state(q=q, control_ready=True))
    clock.t += 0.02
    now_q = np.array(frame["q"][15:])
    biggest = max(biggest, float(np.max(np.abs(now_q - previous))))
    previous = now_q
  assert frame["q"][15:] == pytest.approx(list(spec.DEFAULT_POSE[15:]))  # zero-action policy: default arm pose
  assert biggest < 0.012  # under 0.6 rad/s at 50 Hz for a 0.87 rad elbow move


def test_command_changes_are_slew_limited(tmp_path):
  core, clock, _ = make(tmp_path, schedule="walk_short")
  arm(core, clock)
  run(core, clock, state(control_ready=True), int(10.0 / 0.02))
  previous, biggest = core.command.copy(), 0.0
  for _ in range(100):
    core.step(state(control_ready=True))
    clock.t += 0.02
    biggest = max(biggest, float(np.max(np.abs(core.command - previous))))
    previous = core.command.copy()
  assert 0.0 < biggest <= 0.6 * 0.02 + 1e-9


def test_fall_latches_safe_hold_that_follows_the_joints(tmp_path):
  core, clock, lines = make(tmp_path)
  arm(core, clock)
  run(core, clock, state(control_ready=True), 20)
  q = [0.1 * math.sin(i) for i in range(29)]
  frame = core.step(state(q=q, quat=tilted(1.0), control_ready=True))
  assert core.mode == SAFE and frame["q"] == pytest.approx(q) and frame["dq"] == [0.0] * 29
  clock.t += 0.02
  frame = core.step(state(q=q, control_ready=True))  # upright again: still latched
  assert core.mode == SAFE and frame["q"] == pytest.approx(q)
  assert any("SAFE HOLD" in line for line in lines)


def test_bad_input_never_reaches_the_policy(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  run(core, clock, state(control_ready=True), 5)
  bad = state(control_ready=True)
  bad["dq"][3] = float("nan")
  frame = core.step(bad)
  assert core.mode == SAFE
  assert frame is not None and np.isfinite(frame["q"]).all()


def test_one_policy_step_per_control_period_on_a_fast_feed(tmp_path):
  core, clock, lines = make(tmp_path)
  for _ in range(200):  # a 500 Hz state feed, standing
    core.step(state())
    clock.t += 0.002
  assert core.decimation == 10 and core.wants_arm()
  core.armed()
  sent = 0
  for _ in range(1000):
    sent += core.step(state(control_ready=True)) is not None
    clock.t += 0.002
  assert sent == 100
  assert any("one policy step per 10 messages" in line for line in lines)


def test_every_message_is_a_step_on_a_50hz_feed_even_when_it_arrives_late_or_bunched(tmp_path):
  """Arena's simulator sends one state per control step; jitter must not drop a step."""
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  rng = np.random.default_rng(1)
  sent = 0
  for _ in range(500):
    sent += core.step(state(control_ready=True)) is not None
    clock.t += float(rng.choice([0.003, 0.012, 0.020, 0.020, 0.020, 0.045]))
  assert core.decimation == 1 and sent == 500


def test_targets_never_leave_the_joint_limits(tmp_path):
  core, _, _ = make(tmp_path)
  hard = np.array(spec.HOST_POSITION_LIMITS)
  for scale in (-50.0, 50.0):
    targets = core.targets_from_action(np.full(29, scale))
    assert (targets >= hard[:, 0] - 1e-12).all() and (targets <= hard[:, 1] + 1e-12).all()


def test_schedule_starts_without_a_handoff_flag_only_after_a_wait(tmp_path):
  """If the robot's state feed carries no control_ready field at all."""
  core, clock, lines = make(tmp_path)
  arm(core, clock)
  run(core, clock, state(), int(7.0 / 0.02))
  assert core.handoff_time is None
  run(core, clock, state(), int(2.0 / 0.02))
  assert core.handoff_time is not None and any("no handoff flag" in line for line in lines)
