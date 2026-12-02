"""ROS 2 Foxy node: the Arena safety interface around ``ControllerCore``.

Reads   /safety/policy_observation  (him_safety_interfaces/RobotFeedback: q, dq, observation_id)
        /safety/policy_state        (std_msgs/String, JSON: joints, IMU quaternion wxyz, gyro, startup status)
        /safety/abort               (him_safety_interfaces/Abort)
Calls   /safety/checker/arm         (std_srvs/Trigger; the reply message is the session id)
Writes  /safety/precheck            (him_safety_interfaces/JointCommand, all 29 slots)

It never touches rt/lowcmd, rt/arm_sdk or the safety stops, opens no other topic, and
needs only joints and the IMU.
"""

import json
import os
import sys
import time

import rclpy
from him_safety_interfaces.msg import Abort, JointCommand, RobotFeedback
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from std_srvs.srv import Trigger

from controller.core import ACTIVE, DEFAULT_SCHEDULE, SCHEDULES, ControllerCore

OBSERVATION = "/safety/policy_observation"
STATE = "/safety/policy_state"
PRECHECK = "/safety/precheck"
ABORT = "/safety/abort"
ARM = "/safety/checker/arm"

BUNDLE_DIR = os.environ.get("RLD2_BUNDLE", "/submission/bundle")
SESSION_SILENCE_S = 2.0


def pick_schedule():
  """RLD2_SCHEDULE, or Arena's G1_TASK_COMMAND if it names a schedule, else the default."""
  for key in ("RLD2_SCHEDULE", "G1_TASK_COMMAND"):
    value = (os.environ.get(key) or "").strip()
    if value in SCHEDULES:
      return value
    if value and key == "RLD2_SCHEDULE":
      print("[rld2] unknown RLD2_SCHEDULE %r; using %r" % (value, DEFAULT_SCHEDULE), flush=True)
  return DEFAULT_SCHEDULE


class Rld2Controller(Node):
  def __init__(self):
    super().__init__("rld2_controller")
    self.core = ControllerCore(BUNDLE_DIR, schedule=pick_schedule())
    if (os.environ.get("RLD2_HEADING_HOLD") or "").strip() == "0":
      self.core.heading_hold = False  # yaw rate then follows the schedule only
    self.session_id = None
    self.arming = None
    self.next_arm_time = 0.0  # a refused arm request is retried once a second, not every tick
    self.sequence = 0
    self.done = False
    self.published = 0
    self.last_observation_id = 0
    self.last_feedback_id = 0
    self.last_report = time.monotonic()
    self.state_gaps = []
    self.last_state_time = None
    self.last_publish_time = None
    self.max_state_gap = 0.0
    # Depth 1 on the feeds: if this process ever falls behind a fast feed it must act on
    # the newest state, never on a backlog. Pacing uses the host's observation ids, so a
    # dropped message costs nothing.
    feedback_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
    command_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE)
    abort_qos = QoSProfile(
      depth=1,
      reliability=ReliabilityPolicy.RELIABLE,
      durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )
    self.pub = self.create_publisher(JointCommand, PRECHECK, command_qos)
    self.create_subscription(RobotFeedback, OBSERVATION, self.on_feedback, feedback_qos)
    self.create_subscription(String, STATE, self.on_state, feedback_qos)
    self.create_subscription(Abort, ABORT, self.on_abort, abort_qos)
    self.arm_client = self.create_client(Trigger, ARM)
    meta = self.core.policy.meta
    print("[rld2] controller up: policy %s (%s), schedule %r, %d-d observation, heading hold %s"
          % (meta.get("policy_sha256", "?")[:12], meta.get("source", "?"),
             self.core.schedule_name, self.core.obs_dim, "on" if self.core.heading_hold else "off"), flush=True)

  # ---- inputs -----------------------------------------------------------------------
  def on_abort(self, message):
    if not self.done:
      now = time.monotonic()
      # How stale this side was when the abort arrived: tells a controller fault
      # (old publish, fresh state) from a starved state feed (both old).
      state_age = None if self.last_state_time is None else round(1000.0 * (now - self.last_state_time), 1)
      publish_age = None if self.last_publish_time is None else round(1000.0 * (now - self.last_publish_time), 1)
      print("[rld2] abort from %s: %s. Publishing stopped. last state %s ms ago, last command %s ms ago, "
            "largest state gap this session %s ms"
            % (message.source, message.reason, state_age, publish_age,
               round(1000.0 * self.max_state_gap, 1)), flush=True)
    self.done = True

  def on_feedback(self, message):
    # The checker-issued id also arrives inside the state JSON; this is the cross-check.
    self.last_feedback_id = int(message.observation_id)

  def on_state(self, message):
    if self.done:
      return
    try:
      state = json.loads(message.data)
    except ValueError:
      return
    observation_id = state.get("observation_id")
    if type(observation_id) is not int:
      return
    if self.session_id is None and observation_id < self.last_observation_id:
      self.last_observation_id = 0  # the checker restarted before this controller armed
    if observation_id <= self.last_observation_id:
      return  # A repeated or out-of-order sample is never acted on twice.
    self.last_observation_id = observation_id
    theirs = state.get("session_id")
    if self.session_id is not None and theirs and theirs != self.session_id:
      # The host has moved on to another session. This controller's authority is over.
      print("[rld2] host session changed; publishing stopped", flush=True)
      self.done = True
      return
    now = time.monotonic()
    if self.last_state_time is not None:
      gap = now - self.last_state_time
      self.state_gaps.append(gap)
      if self.session_id is not None:
        self.max_state_gap = max(self.max_state_gap, gap)
      if len(self.state_gaps) > 400:
        del self.state_gaps[:200]
    self.last_state_time = now

    try:
      frame = self.core.step(state)
    except Exception:  # noqa: BLE001  A controller bug must end in silence, not in motion.
      import traceback

      traceback.print_exc()
      print("[rld2] controller error; publishing stopped", flush=True)
      self.done = True
      return
    if self.session_id is None:
      self.maybe_arm()
      return
    if frame is None:
      return
    command = JointCommand()
    command.session_id = self.session_id
    command.sequence = self.sequence
    command.observation_id = observation_id
    command.q = frame["q"]
    command.dq = frame["dq"]
    command.kp = frame["kp"]
    command.kd = frame["kd"]
    command.tau = frame["tau"]
    self.pub.publish(command)
    self.last_publish_time = time.monotonic()
    self.sequence += 1
    self.published += 1
    if now - self.last_report >= 2.0:
      self.report(now)

  # ---- arming -----------------------------------------------------------------------
  def maybe_arm(self):
    if self.arming is not None:
      if not self.arming.done():
        return
      result = self.arming.result()
      self.arming = None
      if result is None or not result.success or not result.message:
        print("[rld2] arm refused: %s. Retrying in 1 s."
              % (getattr(result, "message", None) or "no reply"), flush=True)
        self.next_arm_time = time.monotonic() + 1.0
        return
      self.session_id = result.message
      self.core.armed()
      return
    if (self.core.wants_arm() and time.monotonic() >= self.next_arm_time
        and self.arm_client.service_is_ready()):
      self.arming = self.arm_client.call_async(Trigger.Request())

  # ---- reporting --------------------------------------------------------------------
  def report(self, now):
    self.last_report = now
    status = self.core.status()
    gaps = self.state_gaps[-200:]
    status["commands"] = self.published
    status["state_period_ms"] = round(1000.0 * sum(gaps) / len(gaps), 2) if gaps else None
    status["state_period_max_ms"] = round(1000.0 * max(gaps), 2) if gaps else None
    status["state_gap_session_max_ms"] = round(1000.0 * self.max_state_gap, 2)
    print("[rld2] " + json.dumps(status, sort_keys=True), flush=True)


def main():
  rclpy.init()
  node = Rld2Controller()
  code = 0
  try:
    while rclpy.ok() and not node.done:
      rclpy.spin_once(node, timeout_sec=0.05)
      if node.session_id is None and node.core.mode != ACTIVE:
        node.maybe_arm()
      elif node.session_id is not None and node.last_state_time is not None:
        # An armed controller whose state feed has gone quiet has no session left to
        # serve (the host's own deadlines are 0.2 s). Exit instead of waiting, so a
        # stale controller can never resume into a later session.
        if time.monotonic() - node.last_state_time > SESSION_SILENCE_S:
          print("[rld2] no state for %.0f s after arming; session over, exiting"
                % SESSION_SILENCE_S, flush=True)
          break
  except KeyboardInterrupt:
    pass
  finally:
    node.report(time.monotonic())
    node.destroy_node()
    rclpy.shutdown()
  return code


if __name__ == "__main__":
  sys.exit(main())
