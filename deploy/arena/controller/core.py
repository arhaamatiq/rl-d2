"""RL-D2 walking controller for the HIM Arena G1 safety interface: the part with no ROS in it.

One call per control tick: measured state in, a full 29-joint command (or nothing) out.
Everything that decides what the robot does lives here, so the same code runs in
the ROS node inside the submission image, in unit tests, and in the in-process
replica of Arena's checker (``deploy/arena/harness``).

Runs on Python 3.8 with only NumPy (the ROS 2 Foxy base image), so no newer syntax.

Behaviour
  PREARM  Nothing is sent. The controller asks to arm only after the robot has been
          upright, in a standing leg configuration and still for ``gate_hold_s``.
          A robot that starts seated or lying down is never armed.
  ACTIVE  The policy runs every tick. Until the host reports that it has handed
          over control the commanded velocity is zero, so the handoff blends from
          the host's stand into the policy's own stand. From the handoff on, the
          command follows the schedule: stand, walk, turn, stand.
          Arms: the host holds the arms wherever they were when it started, which
          can be far from the arm pose the policy trained around. Until the
          handoff the controller's arm targets follow the measured arm angles;
          after it the controller itself moves the arms to the policy's default
          arm pose over ``arm_ramp_s``, and only then gives them to the policy.
          Until then the policy is shown its arms at the default pose and at rest,
          so an arm configuration it never trained on cannot disturb its balance
          (measured: this halves the sway at takeover). The arms never jump and
          never ask for a torque the host would have to clip. The legs and waist
          are the policy's throughout.
          Heading: the schedule commands speeds, and a policy that tracks yaw
          rate from a gyro does not hold a heading (in Arena's plant with sensor
          offsets the walk veered up to a radian). So the controller keeps a
          heading reference, the IMU yaw at the handoff plus the integral of the
          scheduled yaw rate, and adds ``heading_gain`` x heading error to the
          commanded yaw rate while the robot is told to move, limited to
          ``heading_limit``. This is the heading mode the policy trained under.
          Torque: the host applies its own gains, so a position target is a
          torque request, kp x (target - q) - kd x dq. The policy was trained
          with motor torque capped, and asks for more than a joint's rating at
          times: the ankles when stopping, a knee in a hard recovery. Arena's
          simulator clips such a request to 90% of the rating and notes it;
          the kit's checker can also be run to stop on it. So every target is
          first projected into the range whose PD demand is at most
          ``torque_fractions`` of the joint's rating, the host's own rule
          applied a step earlier (DECISIONS H21, H22). The ankle-pitch
          fraction is tighter than the rest because ankle requests sit at the
          limit routinely and the joint keeps moving before the command
          arrives.
  SAFE    Latched. Entered on a tilt past ``tilt_limit`` or non-finite input. Every
          joint target follows the measured joint angle with zero target velocity,
          which under the host's gains is pure damping: no policy output, no
          fighting a fall. Left only by restarting the container.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np

PREARM, ACTIVE, SAFE = "PREARM", "ACTIVE", "SAFE"

# Standing-configuration gate: leg joints must be inside these bands (rad) to arm.
# Wide enough for straight legs, the host's balance stance and a mild crouch;
# narrow enough to reject a seated robot (hip pitch about -1.45).
_GATE_BANDS = {
  "hip_pitch": (-0.8, 0.5),
  "hip_roll": (-0.4, 0.4),
  "hip_yaw": (-0.4, 0.4),
  "knee": (-0.1, 1.0),
  "ankle_pitch": (-0.75, 0.45),
  "ankle_roll": (-0.3, 0.3),
  "waist": (-0.4, 0.4),
}

SCHEDULES = {
  # (seconds, vx m/s, vy m/s, wz rad/s). After the last row the robot stands.
  "run1": (
    (10.0, 0.0, 0.0, 0.0),
    (5.0, 0.3, 0.0, 0.0),
    (4.0, 0.5, 0.0, 0.0),
    (3.0, 0.0, 0.0, 0.0),
    (6.0, 0.0, 0.0, 0.4),
    (3.0, 0.0, 0.0, 0.0),
    (6.0, 0.0, 0.0, -0.4),
  ),
  "stand": ((10.0, 0.0, 0.0, 0.0),),
  "walk_short": ((10.0, 0.0, 0.0, 0.0), (4.0, 0.3, 0.0, 0.0)),
  "turn_only": (
    (10.0, 0.0, 0.0, 0.0),
    (6.0, 0.0, 0.0, 0.4),
    (3.0, 0.0, 0.0, 0.0),
    (6.0, 0.0, 0.0, -0.4),
  ),
}
DEFAULT_SCHEDULE = "run1"

# Heading hold (see the module docstring). The training command generator used the same
# law on 30% of robots: yaw-rate command = stiffness x heading error.
HEADING_GAIN = 1.0  # 1/s
HEADING_LIMIT = 0.3  # rad/s, the most the correction may add to the yaw-rate command

# Largest PD demand a submitted target may imply, as a fraction of the joint's torque
# rating (DECISIONS H21, H22). Every joint gets the first value; a joint whose name
# contains one of the keys gets that key's value instead. The host clips every joint at
# 0.9 with fresher state; training capped torque at 0.765-0.9.
TORQUE_REQUEST_FRACTION = 1.0
TORQUE_REQUEST_FRACTION_FOR = {"ankle_pitch": 0.8}


def torque_request_fractions(joint_names, override=None):
  """Per-joint fraction of the torque rating a submitted target may ask for.

  ``override`` is for sensitivity runs: text such as ``"default=0.9,ankle_pitch=0.8"``.
  A value of 0 means no limit for those joints.
  """
  default, special = TORQUE_REQUEST_FRACTION, dict(TORQUE_REQUEST_FRACTION_FOR)
  if override is not None:
    default, special = float("inf"), {}
    for item in override.split(","):
      if item.strip():
        key, value = item.split("=")
        fraction = float(value) if float(value) > 0.0 else float("inf")
        if key.strip() == "default":
          default = fraction
        else:
          special[key.strip()] = fraction
  out = []
  for name in joint_names:
    value = default
    for key, fraction in special.items():
      if key in name:
        value = fraction
    out.append(value)
  return out


def schedule_duration(name):
  return sum(row[0] for row in SCHEDULES[name])


def projected_gravity(quat_wxyz):
  """Unit gravity in the body frame from a w, x, y, z quaternion. Upright is (0, 0, -1)."""
  w, x, y, z = (float(v) for v in quat_wxyz)
  n = math.sqrt(w * w + x * x + y * y + z * z)
  w, x, y, z = w / n, x / n, y / n, z / n
  return np.array(
    [-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y))],
    dtype=np.float64,
  )


def tilt_from_gravity(gravity):
  return math.acos(max(-1.0, min(1.0, -float(gravity[2]))))


def yaw_from_quat(quat_wxyz):
  """Heading (rotation about the vertical) of a w, x, y, z quaternion, in (-pi, pi]."""
  w, x, y, z = (float(v) for v in quat_wxyz)
  return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def wrap_angle(a):
  return (a + math.pi) % (2.0 * math.pi) - math.pi


class Policy(object):
  """obs -> (obs - mean) / denom -> [Linear, ELU]* -> Linear. Float32 NumPy."""

  def __init__(self, bundle_dir):
    with open(os.path.join(bundle_dir, "policy.json")) as f:
      self.meta = json.load(f)
    data = np.load(os.path.join(bundle_dir, "policy.npz"))
    self.mean = data["obs_mean"].astype(np.float32)
    self.denom = data["obs_denom"].astype(np.float32)
    n = int(self.meta["num_layers"])
    self.weights = [data["w%d" % i].astype(np.float32) for i in range(n)]
    self.biases = [data["b%d" % i].astype(np.float32) for i in range(n)]
    if self.meta["activation"] != "elu":
      raise ValueError("unsupported activation: %s" % self.meta["activation"])
    spec = self.meta["spec"]
    if self.weights[0].shape[1] != int(spec["obs_dim"]) or self.mean.shape[0] != int(spec["obs_dim"]):
      raise ValueError("policy input width does not match the bundle spec")
    if self.weights[-1].shape[0] != len(spec["joint_names"]):
      raise ValueError("policy output width does not match the joint count")

  def __call__(self, obs):
    x = (obs.astype(np.float32) - self.mean) / self.denom
    last = len(self.weights) - 1
    for i in range(len(self.weights)):
      x = self.weights[i].dot(x) + self.biases[i]
      if i < last:
        x = np.where(x > 0.0, x, np.expm1(np.minimum(x, 0.0)))
    return x


class ControllerCore(object):
  def __init__(self, bundle_dir, schedule=DEFAULT_SCHEDULE, log=None, clock=None):
    self.policy = Policy(bundle_dir)
    spec = self.policy.meta["spec"]
    self.joint_names = list(spec["joint_names"])
    self.n = len(self.joint_names)
    self.default_pose = np.asarray(spec["default_pose"], dtype=np.float64)
    self.action_scale = np.asarray(spec["action_scale"], dtype=np.float64)
    self.kp = [float(v) for v in spec["kp"]]
    self.kd = [float(v) for v in spec["kd"]]
    hard = np.asarray(spec["position_limits"], dtype=np.float64)
    self.hard_low, self.hard_high = hard[:, 0], hard[:, 1]
    self.kp_array = np.asarray(self.kp, dtype=np.float64)
    self.kd_array = np.asarray(self.kd, dtype=np.float64)
    self.max_torque = np.asarray(spec["max_torque"], dtype=np.float64)
    self.dt = float(spec["control_dt"])
    self.period = float(spec["gait_period"])
    self.deadband = float(spec["command_deadband"])
    self.obs_dim = int(spec["obs_dim"])
    self.layout = [(str(name), int(width)) for name, width in spec["obs_layout"]]

    if schedule not in SCHEDULES:
      raise ValueError("unknown schedule %r; known: %s" % (schedule, sorted(SCHEDULES)))
    self.schedule_name = schedule
    self.schedule = SCHEDULES[schedule]

    self._log = log or (lambda text: print(text, flush=True))
    self._clock = clock or time.monotonic

    # Tunables. Not learned; chosen conservatively and exercised by the harness.
    self.gate_tilt = 0.35  # rad. Arm only if the pelvis is within 20 degrees of upright.
    self.gate_gyro = 1.0  # rad/s. Arm only if the base is nearly still.
    self.gate_hold_s = 0.3  # The gate must hold this long without interruption.
    self.tilt_limit = 0.8  # rad. Past 46 degrees the policy is switched off for good.
    self.action_clip = 8.0  # Raw action clamp, far outside anything a healthy policy emits.
    self.cmd_accel = (0.6, 0.6, 1.2)  # m/s^2, m/s^2, rad/s^2 slew limit on the command.
    # The policy runs once per ``decimation`` host observations. The host numbers every
    # feedback sample (``observation_id``); how many of them make one 20 ms control step
    # is measured, not assumed: 1 on Arena's 50 Hz simulator, 10 on a 500 Hz feed.
    # Pacing on the host's own counter means a late, bunched or dropped message never
    # changes the control rate, and the gait clock advances with the robot's time.
    self.decimation = 1
    self.assume_control_s = 8.0  # Start the schedule if the host never reports handoff.
    self.arm_ramp_s = 4.0  # Arms go from where the host held them to the default arm pose.
    # Heading hold: yaw-rate correction = gain x heading error, while commanded to move.
    self.heading_hold = True
    self.heading_gain = HEADING_GAIN
    self.heading_limit = HEADING_LIMIT
    self.heading_jump = 0.5  # rad between two control steps: not a robot turning, a broken yaw
    self.torque_fractions = np.asarray(torque_request_fractions(self.joint_names), dtype=np.float64)
    self.arm_index = [i for i, name in enumerate(self.joint_names) if i >= 15]

    self.gate_index = []
    for i, name in enumerate(self.joint_names[:15]):
      for key, band in _GATE_BANDS.items():
        if key in name:
          self.gate_index.append((i, band[0], band[1], name))
          break

    self.mode = PREARM
    self.reason = None
    self.gate_since = None
    self.gate_block = None
    self.arm_time = None
    self.handoff_time = None
    self.handoff_seen_flag = False
    self.saw_control_key = False
    self.arrivals = []  # (arrival time, observation id) of recent state messages
    self.feed_period = None  # seconds per host observation
    self.fallback_id = 0  # counts messages if the feed carries no observation id
    self.next_due_id = None  # host observation at which the next command is due
    self.last_act_id = None
    self.clock_s = 0.0  # gait clock, seconds since the policy started
    self.steps = 0
    self.last_action = np.zeros(self.n, dtype=np.float64)
    self.arm_hold = None  # measured arm angles at the handoff
    self.command = np.zeros(3, dtype=np.float64)  # the schedule's command, slew limited
    self.sent_command = np.zeros(3, dtype=np.float64)  # what the policy was given
    self.yaw_ref = None  # heading the robot should have, from the handoff on
    self.yaw_last = None
    self.heading_error = 0.0
    self.heading_error_max = 0.0
    self.torque_limited_steps = 0  # control steps in which a target was pulled in for torque
    self.torque_limited_joints = set()
    self.infer_ms = []
    self.max_abs_action = 0.0
    self.last_status = None
    self.last_good_time = None  # last state that passed the standing gate, before arming
    self.warned_extra_joints = False

  # ---- helpers ----------------------------------------------------------------------
  def _standing(self, q, tilt, gyro):
    """None when the robot looks like it is standing, else a short reason."""
    if tilt > self.gate_tilt:
      return "tilt %.2f rad" % tilt
    speed = float(np.linalg.norm(gyro))
    if speed > self.gate_gyro:
      return "base turning %.2f rad/s" % speed
    for i, low, high, name in self.gate_index:
      if not low <= q[i] <= high:
        return "%s at %.2f rad" % (name, q[i])
    return None

  def _measure_feed(self, now, obs_id):
    """Median time per host observation -> how many observations make one control step."""
    self.arrivals.append((now, obs_id))
    if len(self.arrivals) > 101:
      del self.arrivals[0]
    if len(self.arrivals) >= 11 and (self.feed_period is None or len(self.arrivals) % 25 == 1):
      rates = []
      for i in range(len(self.arrivals) - 1):
        ids = self.arrivals[i + 1][1] - self.arrivals[i][1]
        if ids > 0:
          rates.append((self.arrivals[i + 1][0] - self.arrivals[i][0]) / ids)
      rates.sort()
      if rates and rates[len(rates) // 2] > 0.0:
        self.feed_period = rates[len(rates) // 2]
        decimation = max(1, int(round(self.dt / self.feed_period)))
        if decimation != self.decimation:
          self._log("[rld2] host observations every %.1f ms: one policy step per %d observations"
                    % (1000.0 * self.feed_period, decimation))
          self.decimation = decimation

  def _due(self, obs_id):
    """Is a command due at this host observation? Returns control steps elapsed, or 0."""
    if self.next_due_id is None:
      self.next_due_id = obs_id
    if obs_id < self.next_due_id:
      return 0
    behind = (obs_id - self.next_due_id) // self.decimation
    self.next_due_id += (behind + 1) * self.decimation
    elapsed_ids = self.decimation if self.last_act_id is None else obs_id - self.last_act_id
    self.last_act_id = obs_id
    return max(0.5, min(3.0, elapsed_ids / float(self.decimation)))

  def _target_command(self, now):
    if self.handoff_time is None:
      return np.zeros(3)
    t = now - self.handoff_time
    for seconds, vx, vy, wz in self.schedule:
      if t < seconds:
        return np.array([vx, vy, wz], dtype=np.float64)
      t -= seconds
    return np.zeros(3)

  def _slew(self, target, dt):
    for k in range(3):
      step = self.cmd_accel[k] * dt
      self.command[k] += max(-step, min(step, target[k] - self.command[k]))

  def _arms_with_policy(self, now):
    """True once the arm move is over and the policy has its arms back."""
    return self.handoff_time is not None and now - self.handoff_time >= self.arm_ramp_s

  def _heading_correction(self, yaw, elapsed):
    """Yaw-rate correction (rad/s) that steers the robot back to its heading reference."""
    if not self.heading_hold or self.handoff_time is None:
      self.yaw_last = yaw
      return 0.0
    if self.yaw_ref is None:
      self.yaw_ref = yaw  # the way the robot faces when it is handed over is "forward"
    else:
      if abs(wrap_angle(yaw - self.yaw_last)) > self.heading_jump:
        self.heading_hold = False
        self.heading_error = 0.0
        self._log("[rld2] IMU yaw jumped %.2f rad in one step; heading hold off, yaw rate follows the schedule only"
                  % wrap_angle(yaw - self.yaw_last))
        return 0.0
      self.yaw_ref = wrap_angle(self.yaw_ref + self.command[2] * elapsed)
    self.yaw_last = yaw
    self.heading_error = wrap_angle(self.yaw_ref - yaw)
    self.heading_error_max = max(self.heading_error_max, abs(self.heading_error))
    return max(-self.heading_limit, min(self.heading_limit, self.heading_gain * self.heading_error))

  def _observation(self, q, dq, gyro, gravity, arms_real=True, yaw_correction=0.0):
    if not arms_real:
      # The controller is still moving the arms: show the policy arms at rest at the default pose.
      q, dq = q.copy(), dq.copy()
      q[self.arm_index] = self.default_pose[self.arm_index]
      dq[self.arm_index] = 0.0
    cmd = self.command.copy()
    moving = (math.hypot(cmd[0], cmd[1]) + abs(cmd[2])) > self.deadband
    if not moving:
      # A robot told to stand stands: no heading correction either.
      cmd[:] = 0.0
      phase = (0.0, 0.0)
    else:
      cmd[2] += yaw_correction
      angle = 2.0 * math.pi * ((self.clock_s % self.period) / self.period)
      phase = (math.sin(angle), math.cos(angle))
    self.sent_command = cmd
    parts = {
      "base_ang_vel": gyro,
      "projected_gravity": gravity,
      "command": cmd,
      "phase": phase,
      "joint_pos": q - self.default_pose,
      "joint_vel": dq,
      "actions": self.last_action,
    }
    obs = np.concatenate([np.asarray(parts[name], dtype=np.float64) for name, _ in self.layout])
    if obs.shape[0] != self.obs_dim:
      raise ValueError("observation width %d, expected %d" % (obs.shape[0], self.obs_dim))
    return obs

  def _frame(self, targets):
    return {
      "q": [float(v) for v in targets],
      "dq": [0.0] * self.n,
      "kp": list(self.kp),
      "kd": list(self.kd),
      "tau": [0.0] * self.n,
    }

  def _within_torque(self, targets, q, dq):
    """Pull each target into the range whose PD demand the host will accept.

    Same projection as the kit's ``limit_torque_target`` for a command with zero target
    velocity and zero feed-forward torque: |kp (target - q) - kd dq| <= fraction x rating.
    """
    budget = self.torque_fractions * self.max_torque
    damping = self.kd_array * dq
    lower = np.maximum(self.hard_low, q + (damping - budget) / self.kp_array)
    upper = np.minimum(self.hard_high, q + (damping + budget) / self.kp_array)
    # A joint measured past a limit while moving fast has no target that satisfies both;
    # the position limit wins there, as it does in the host.
    feasible = lower <= upper
    limited = np.where(feasible, np.minimum(np.maximum(targets, lower), upper), targets)
    changed = np.nonzero(np.abs(limited - targets) > 1e-9)[0]
    if changed.size:
      self.torque_limited_steps += 1
      self.torque_limited_joints.update(int(i) for i in changed)
    return limited

  def _hold(self, q, dq=None):
    """Targets that follow the measured joints: zero position error, so only damping acts.

    Clipped to the robot's hard limits, not the soft ones, so a joint resting
    between the two is not pulled anywhere. With the joint speeds known, a joint
    moving so fast that damping alone would ask for more than its torque budget
    gets the budget instead.
    """
    targets = np.clip(q, self.hard_low, self.hard_high)
    if dq is not None and np.isfinite(dq).all():
      targets = self._within_torque(targets, q, dq)
    return self._frame(targets)

  def _enter_safe(self, reason):
    if self.mode != SAFE:
      self.mode = SAFE
      self.reason = reason
      self._log("[rld2] SAFE HOLD (latched): %s. Policy off, joints damped." % reason)

  # ---- one control tick -------------------------------------------------------------
  def wants_arm(self):
    """True once the robot has looked like it is standing for long enough, as of right now."""
    now = self._clock()
    return (
      self.mode == PREARM
      and self.gate_since is not None
      and now - self.gate_since >= self.gate_hold_s
      and now - self.last_good_time < 0.1  # never arm on a stale picture of the robot
    )

  def armed(self):
    """Call once the session is open; the next tick starts publishing."""
    self.mode = ACTIVE
    self.arm_time = self._clock()
    self._log("[rld2] armed: robot is standing; policy running with a zero command until handoff")

  def step(self, state):
    """Return a command frame for this state, or None to send nothing this tick."""
    now = self._clock()
    try:
      q = np.asarray(state["q"], dtype=np.float64)
      dq = np.asarray(state["dq"], dtype=np.float64)
      quat = np.asarray(state["quat"], dtype=np.float64)
      gyro = np.asarray(state["gyro"], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
      self._enter_safe("state message without q, dq, quat or gyro")
      return None
    if q.ndim == 1 and dq.ndim == 1 and q.shape[0] > self.n and dq.shape[0] == q.shape[0]:
      # The Unitree SDK has 35 motor slots; the 29 body joints come first, in this order.
      if not self.warned_extra_joints:
        self.warned_extra_joints = True
        self._log("[rld2] state carries %d joint slots; using the first %d" % (q.shape[0], self.n))
      q, dq = q[: self.n], dq[: self.n]
    finite = (
      q.shape == (self.n,)
      and dq.shape == (self.n,)
      and quat.shape == (4,)
      and gyro.shape == (3,)
      and np.isfinite(q).all()
      and np.isfinite(dq).all()
      and np.isfinite(quat).all()
      and np.isfinite(gyro).all()
      and 0.5 < float(np.dot(quat, quat)) < 2.0
    )
    if not finite:
      self._enter_safe("non-finite or malformed state")
      if self.mode == SAFE and self.arm_time is not None and q.shape == (self.n,) and np.isfinite(q).all():
        return self._hold(q)
      return None

    gravity = projected_gravity(quat)
    tilt = tilt_from_gravity(gravity)
    obs_id = state.get("observation_id") if isinstance(state, dict) else None
    if type(obs_id) is not int:
      self.fallback_id += 1
      obs_id = self.fallback_id
    self._measure_feed(now, obs_id)

    if self.mode == PREARM:
      block = self._standing(q, tilt, gyro)
      if block is None:
        if self.gate_since is None:
          self.gate_since = now
        self.last_good_time = now
      else:
        self.gate_since = None
        if self.gate_block is None or block.split(" ")[0] != self.gate_block.split(" ")[0]:
          self._log("[rld2] not arming: robot is not standing still (%s)" % block)
        self.gate_block = block
      return None

    if self.mode == ACTIVE and tilt > self.tilt_limit:
      self._enter_safe("tilt %.2f rad past the %.2f rad limit" % (tilt, self.tilt_limit))
    # One command per control period of host observations, in every mode.
    periods = self._due(obs_id)
    if not periods:
      return None
    if self.mode == SAFE:
      # Nothing can be published before a session exists.
      return self._hold(q, dq) if self.arm_time is not None else None
    elapsed = periods * self.dt

    if "control_ready" in state:
      self.saw_control_key = True
    if self.handoff_time is None:
      if bool(state.get("control_ready", False)):
        self.handoff_time = now
        self.handoff_seen_flag = True
        self._log("[rld2] host handoff reported; schedule %r starts now" % self.schedule_name)
      elif not self.saw_control_key and now - self.arm_time >= self.assume_control_s:
        self.handoff_time = now
        self._log("[rld2] no handoff flag in the state feed after %.0f s; starting schedule %r"
                  % (self.assume_control_s, self.schedule_name))

    self._slew(self._target_command(now), elapsed)
    arms_real = self._arms_with_policy(now)
    obs = self._observation(q, dq, gyro, gravity, arms_real,
                            self._heading_correction(yaw_from_quat(quat), elapsed))
    t0 = time.perf_counter()
    action = np.asarray(self.policy(obs), dtype=np.float64)
    self.infer_ms.append((time.perf_counter() - t0) * 1000.0)
    if len(self.infer_ms) > 4000:
      del self.infer_ms[:2000]
    if not np.isfinite(action).all():
      self._enter_safe("policy produced a non-finite action")
      return self._hold(q, dq)
    self.max_abs_action = max(self.max_abs_action, float(np.max(np.abs(action))))
    action = np.clip(action, -self.action_clip, self.action_clip)
    self.last_action = action
    self.clock_s += elapsed
    self.steps += 1
    self.last_status = (now, tilt)
    targets = self.targets_from_action(action)
    arms = self.arm_index
    if self.handoff_time is None:
      targets[arms] = np.clip(q[arms], self.hard_low[arms], self.hard_high[arms])
    elif not arms_real:
      if self.arm_hold is None:
        self.arm_hold = np.clip(q[arms], self.hard_low[arms], self.hard_high[arms])
      x = min(1.0, max(0.0, (now - self.handoff_time) / self.arm_ramp_s))
      blend = x * x * (3.0 - 2.0 * x)
      targets[arms] = (1.0 - blend) * self.arm_hold + blend * self.default_pose[arms]
    return self._frame(self._within_torque(targets, q, dq))

  def targets_from_action(self, action):
    """Joint position targets for a raw policy action.

    Clipped to the robot's joint limits, which is what the host does to every
    target anyway and what the training environment does too.
    """
    return np.clip(self.default_pose + self.action_scale * np.asarray(action, dtype=np.float64),
                   self.hard_low, self.hard_high)

  # ---- reporting --------------------------------------------------------------------
  def status(self):
    ms = self.infer_ms[-500:]
    return {
      "mode": self.mode,
      "reason": self.reason,
      "steps": self.steps,
      "schedule": self.schedule_name,
      "handoff": self.handoff_time is not None,
      "handoff_from_flag": self.handoff_seen_flag,
      "command": [round(float(v), 3) for v in self.command],
      "command_to_policy": [round(float(v), 3) for v in self.sent_command],
      "heading_hold": self.heading_hold,
      "heading_error": round(self.heading_error, 3),
      "heading_error_max": round(self.heading_error_max, 3),
      "torque_limited_steps": self.torque_limited_steps,
      "torque_limited_joints": [self.joint_names[i].replace("_joint", "") for i in sorted(self.torque_limited_joints)],
      "infer_ms_mean": round(float(np.mean(ms)), 4) if ms else None,
      "infer_ms_max": round(float(np.max(ms)), 4) if ms else None,
      "decimation": self.decimation,
      "max_abs_action": round(self.max_abs_action, 3),
    }
