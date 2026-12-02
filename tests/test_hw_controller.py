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
  TORQUE_REQUEST_FRACTION,
  ControllerCore,
  projected_gravity,
  torque_request_fractions,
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
    q[15:] = frame["q"][15:]  # the arms go where they are sent
  assert frame["q"][15:] == pytest.approx(list(spec.DEFAULT_POSE[15:]))  # zero-action policy: default arm pose
  assert biggest < 0.006  # under 0.3 rad/s at 50 Hz for a 0.6 rad elbow move
  assert core.status()["torque_limited_steps"] == 0  # a move this slow never needs the torque budget


def test_policy_is_shown_default_arms_until_the_arm_move_is_over(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  q = np.array(spec.DEFAULT_POSE)
  q[15:] = 0.0
  dq = np.zeros(29)
  dq[15:] = 0.7
  lo, hi = spec.obs_slices()["joint_pos"]
  vlo, vhi = spec.obs_slices()["joint_vel"]
  gravity = np.array([0.0, 0.0, -1.0])
  shown = core._observation(q, dq, np.zeros(3), gravity, arms_real=False)
  assert shown[lo:hi][15:] == pytest.approx(np.zeros(14)) and shown[vlo:vhi][15:] == pytest.approx(np.zeros(14))
  real = core._observation(q, dq, np.zeros(3), gravity, arms_real=True)
  assert real[lo:hi][15:] == pytest.approx(-np.array(spec.DEFAULT_POSE[15:])) and real[vlo:vhi][15:] == pytest.approx(0.7)
  assert not core._arms_with_policy(clock.t)  # before the handoff
  core.step(state(control_ready=True))
  clock.t += core.arm_ramp_s - 0.1
  assert not core._arms_with_policy(clock.t)
  clock.t += 0.2
  assert core._arms_with_policy(clock.t)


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
  for i in range(200):  # a 500 Hz state feed, standing
    core.step(state(observation_id=i + 1))
    clock.t += 0.002
  assert core.decimation == 10 and core.wants_arm()
  core.armed()
  sent = 0
  for i in range(1000):
    sent += core.step(state(control_ready=True, observation_id=201 + i)) is not None
    clock.t += 0.002
  assert sent == 100
  assert any("one policy step per 10 observations" in line for line in lines)


def test_fast_feed_with_dropped_messages_still_runs_at_50hz_and_keeps_time(tmp_path):
  """Only every third message of a 500 Hz feed arrives; the control rate must not change."""
  core, clock, _ = make(tmp_path)
  for i in range(200):
    core.step(state(observation_id=i + 1))
    clock.t += 0.002
  core.armed()
  sent, start_clock = 0, core.clock_s
  for i in range(0, 3000, 3):
    sent += core.step(state(control_ready=True, observation_id=201 + i)) is not None
    clock.t += 0.006
  assert 298 <= sent <= 301  # 6 s at 50 Hz
  assert core.clock_s - start_clock == pytest.approx(6.0, abs=0.05)  # the gait clock follows host time


def test_every_message_is_a_step_on_a_50hz_feed_even_when_it_arrives_late_or_bunched(tmp_path):
  """Arena's simulator sends one state per control step; jitter must not drop a step."""
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  rng = np.random.default_rng(1)
  sent = 0
  for i in range(500):
    sent += core.step(state(control_ready=True, observation_id=1000 + i)) is not None
    clock.t += float(rng.choice([0.003, 0.012, 0.020, 0.020, 0.020, 0.045]))
  assert core.decimation == 1 and sent == 500


def test_a_lost_message_on_a_50hz_feed_advances_the_gait_clock_by_two_steps(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  core.step(state(control_ready=True, observation_id=500))
  before = core.clock_s
  clock.t += 0.04
  assert core.step(state(control_ready=True, observation_id=502)) is not None
  assert core.clock_s - before == pytest.approx(0.04)


def test_does_not_arm_on_a_stale_picture(tmp_path):
  core, clock, _ = make(tmp_path)
  run(core, clock, state(), 30)
  assert core.wants_arm()
  clock.t += 0.5  # the state feed went quiet
  assert not core.wants_arm()


def test_thirty_five_slot_joint_arrays_use_the_first_29(tmp_path):
  core, clock, lines = make(tmp_path)
  wide = state()
  wide["q"] = wide["q"] + [0.0] * 6
  wide["dq"] = wide["dq"] + [0.0] * 6
  run(core, clock, wide, 30)
  assert core.wants_arm() and any("35 joint slots" in line for line in lines)
  core.armed()
  frame = core.step(dict(wide, control_ready=True))
  assert frame is not None and len(frame["q"]) == 29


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


def yawed(angle):
  h = 0.5 * angle
  return (math.cos(h), 0.0, 0.0, math.sin(h))


def walk_from(core, clock, yaw0=0.0, seconds=12.0):
  """Arm, hand over while facing ``yaw0`` and run into the 0.3 m/s walk segment."""
  run(core, clock, state(quat=yawed(yaw0)), 30)
  core.armed()
  run(core, clock, state(quat=yawed(yaw0), control_ready=True), int(seconds / 0.02))
  assert core.command[0] == pytest.approx(0.3)


def turn_to(core, clock, yaw_from, yaw_to):
  """Rotate the measured heading slowly (0.02 rad per step), as a walking robot would."""
  steps = max(1, int(round(abs(yaw_to - yaw_from) / 0.02)))
  for k in range(1, steps + 1):
    core.step(state(quat=yawed(yaw_from + (yaw_to - yaw_from) * k / steps), control_ready=True))
    clock.t += 0.02


def test_heading_hold_steers_back_to_the_heading_at_handoff(tmp_path):
  core, clock, _ = make(tmp_path)
  walk_from(core, clock, yaw0=1.0)  # "forward" is wherever the robot faced at the handoff
  assert core.sent_command == pytest.approx((0.3, 0.0, 0.0), abs=1e-9)
  turn_to(core, clock, 1.0, 1.2)  # the robot has veered 0.2 rad to its left
  assert core.sent_command[0] == pytest.approx(0.3)
  assert core.sent_command[2] == pytest.approx(-0.2, abs=1e-6)  # gain 1/s: turn right at 0.2 rad/s
  assert core.command[2] == 0.0  # the schedule itself is untouched
  turn_to(core, clock, 1.2, 1.9)  # far off: the correction is limited
  assert core.sent_command[2] == pytest.approx(-core.heading_limit)
  turn_to(core, clock, 1.9, 0.6)
  assert core.sent_command[2] == pytest.approx(core.heading_limit)
  assert core.status()["heading_error_max"] == pytest.approx(0.9, abs=1e-3)


def test_heading_reference_wraps_at_pi(tmp_path):
  core, clock, _ = make(tmp_path)
  walk_from(core, clock, yaw0=math.pi - 0.05)
  turn_to(core, clock, math.pi - 0.05, math.pi + 0.1)  # crosses the +pi / -pi seam
  assert core.sent_command[2] == pytest.approx(-0.15, abs=1e-6)


def test_no_heading_correction_while_told_to_stand(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  run(core, clock, state(control_ready=True), 50)
  turn_to(core, clock, 0.0, 0.3)  # turned on the spot during the opening stand
  assert core.heading_error == pytest.approx(-0.3, abs=1e-6)
  assert not core.sent_command.any()  # a robot told to stand is given a zero command


def test_heading_reference_follows_a_scheduled_turn(tmp_path):
  core, clock, _ = make(tmp_path, schedule="turn_only")
  arm(core, clock)
  run(core, clock, state(control_ready=True), 500)  # the opening 10 s stand
  yaw = 0.0
  for _ in range(200):  # 4 s into the +0.4 rad/s turn, the robot turning exactly as commanded
    core.step(state(quat=yawed(yaw), control_ready=True))
    yaw += core.command[2] * 0.02
    clock.t += 0.02
  assert core.command[2] == pytest.approx(0.4)
  assert core.sent_command[2] == pytest.approx(0.4, abs=0.01)  # nothing to correct
  for _ in range(50):  # the robot stops turning for a second: the reference keeps going
    core.step(state(quat=yawed(yaw), control_ready=True))
    clock.t += 0.02
  assert core.sent_command[2] == pytest.approx(0.4 + core.heading_limit, abs=0.01)


def test_a_yaw_jump_switches_heading_hold_off(tmp_path):
  core, clock, lines = make(tmp_path)
  walk_from(core, clock)
  run(core, clock, state(quat=yawed(2.0), control_ready=True), 5)  # 2 rad in 20 ms is not a turn
  assert not core.heading_hold and any("heading hold off" in line for line in lines)
  assert core.sent_command == pytest.approx((0.3, 0.0, 0.0))


def test_heading_hold_can_be_switched_off(tmp_path):
  core, clock, _ = make(tmp_path)
  core.heading_hold = False
  walk_from(core, clock)
  turn_to(core, clock, 0.0, 0.3)
  assert core.sent_command == pytest.approx((0.3, 0.0, 0.0))


def host_demand(core, frame, s):
  """PD demand of a submitted command as the host computes it: kp (target - q) - kd dq."""
  q, dq = np.asarray(s["q"][:29]), np.asarray(s["dq"][:29])
  return np.abs(np.asarray(core.kp) * (np.asarray(frame["q"]) - q) - np.asarray(core.kd) * dq)


def test_torque_budget_covers_every_joint_and_is_tighter_at_the_ankles(tmp_path):
  core, _, _ = make(tmp_path)
  fractions = dict(zip(spec.JOINT_NAMES, core.torque_fractions, strict=True))
  assert len(fractions) == 29 and all(math.isfinite(f) for f in fractions.values())
  for name, fraction in fractions.items():
    assert fraction == (0.8 if "ankle_pitch" in name else TORQUE_REQUEST_FRACTION), name
  assert TORQUE_REQUEST_FRACTION <= 1.0  # never ask any joint for more than its rating
  # The sensitivity override: named joints, a default, and 0 for "no limit".
  other = dict(zip(spec.JOINT_NAMES, torque_request_fractions(spec.JOINT_NAMES, "default=0,knee=0.9"), strict=True))
  assert other["left_knee_joint"] == 0.9 and math.isinf(other["left_ankle_pitch_joint"])


def test_no_submitted_target_asks_for_more_torque_than_its_budget(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  rating = np.asarray(spec.HOST_MAX_TORQUE)
  low = np.asarray([lo for lo, _ in spec.HOST_POSITION_LIMITS])
  high = np.asarray([hi for _, hi in spec.HOST_POSITION_LIMITS])
  rng = np.random.default_rng(0)
  s = state(control_ready=True)
  unprojected_over = 0
  for step in range(600):
    # A robot thrown around: joints far from the default pose and moving fast, so the
    # zero bundle's targets (the default pose) would need several times the rating.
    q = np.clip(np.asarray(spec.DEFAULT_POSE) + rng.uniform(-0.8, 0.8, size=29), low, high)
    s = dict(s, q=list(q), dq=list(rng.uniform(-6.0, 6.0, size=29)))
    wanted = dict(q=list(spec.DEFAULT_POSE))  # what the zero-action policy asks for
    unprojected_over += int(np.any(host_demand(core, wanted, s)[:15] > rating[:15]))
    frame = core.step(s)
    clock.t += 0.02
    assert frame is not None
    target = np.asarray(frame["q"])
    assert np.all(target >= low - 1e-9) and np.all(target <= high + 1e-9)
    demand = host_demand(core, frame, s)
    # Wherever the position limits leave room, every joint's request is inside its budget.
    at_limit = (np.abs(target - low) < 1e-9) | (np.abs(target - high) < 1e-9)
    assert np.all((demand <= core.torque_fractions * rating + 1e-6) | at_limit), step
  assert unprojected_over > 0  # the test would mean nothing if the raw targets were already fine
  assert core.status()["torque_limited_steps"] > 0


def test_safe_hold_stays_inside_the_torque_budget(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  run(core, clock, state(control_ready=True), 5)
  q = np.asarray(spec.DEFAULT_POSE, dtype=float)
  dq = np.zeros(29)
  wrist = spec.JOINT_NAMES.index("left_wrist_pitch_joint")
  dq[wrist] = 6.0  # damping alone would ask this 5 N m joint for 9 N m
  fallen = dict(state(q=list(q), quat=tilted(1.2), control_ready=True), dq=list(dq))
  frame = run(core, clock, fallen, 3)
  assert core.mode == SAFE
  rating = np.asarray(spec.HOST_MAX_TORQUE)
  assert np.all(host_demand(core, frame, fallen) <= core.torque_fractions * rating + 1e-6)
  others = np.delete(np.arange(29), wrist)
  assert np.asarray(frame["q"])[others] == pytest.approx(q[others])  # everything else: follow the joint


def test_arm_move_never_asks_a_stuck_arm_for_more_than_its_torque_budget(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  q = list(spec.DEFAULT_POSE)
  q[15:] = [0.0] * 14
  s = state(q=q, control_ready=True)  # arms that do not move at all (blocked, or unpowered)
  frame = run(core, clock, s, int(core.arm_ramp_s / 0.02) + 20)
  rating = np.asarray(spec.HOST_MAX_TORQUE)
  assert np.all(host_demand(core, frame, s) <= core.torque_fractions * rating + 1e-6)
  elbow = spec.JOINT_NAMES.index("left_elbow_joint")
  assert frame["q"][elbow] == pytest.approx(core.torque_fractions[elbow] * rating[elbow] / spec.HOST_KP[elbow])


def test_torque_projection_leaves_ordinary_targets_alone(tmp_path):
  core, clock, _ = make(tmp_path)
  arm(core, clock)
  frame = run(core, clock, state(control_ready=True), 300)  # standing at the default pose
  assert frame["q"] == pytest.approx(list(spec.DEFAULT_POSE), abs=1e-9)
  assert core.status()["torque_limited_steps"] == 0


def test_torque_projection_matches_the_hosts_rule(tmp_path):
  core, clock, _ = make(tmp_path)
  ankle = spec.JOINT_NAMES.index("left_ankle_pitch_joint")
  q = np.asarray(spec.DEFAULT_POSE, dtype=float)
  dq = np.zeros(29)
  dq[ankle] = 3.0
  targets = q.copy()
  targets[ankle] = q[ankle] + 0.9  # 40 N m/rad x 0.9 rad - 2 x 3 = 30 N m; budget 0.8 x 35 = 28
  out = core._within_torque(targets, q, dq)
  budget = 0.8 * spec.HOST_MAX_TORQUE[ankle]
  assert core.torque_fractions[ankle] == 0.8
  # The kit's limit_torque_target: upper = q + (budget - kd (0 - dq)) / kp.
  assert out[ankle] == pytest.approx(q[ankle] + (budget + spec.HOST_KD[ankle] * 3.0) / spec.HOST_KP[ankle])
  assert np.delete(out, ankle) == pytest.approx(np.delete(targets, ankle))
  dq[ankle] = -3.0  # moving the other way, damping already adds 6 N m to the demand
  out = core._within_torque(targets, q, dq)
  assert spec.HOST_KP[ankle] * (out[ankle] - q[ankle]) + spec.HOST_KD[ankle] * 3.0 == pytest.approx(budget)
