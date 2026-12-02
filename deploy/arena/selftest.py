"""Checks run inside the image: at build time (--build) and on demand.

  docker run --rm --entrypoint /bin/bash rld2-g1:hw-01 -c \
    "source /opt/ros/foxy/setup.bash && source /submission/install/setup.bash && cd /submission && python3 selftest.py"

Verifies the policy file against its recorded sha256, that the ROS message types
import, that the controller refuses to arm a robot that is lying down and arms a
standing one, and measures inference time on this machine.
"""

import hashlib
import json
import math
import sys
import time

import numpy as np
from controller.core import ACTIVE, PREARM, ControllerCore

BUNDLE = "/submission/bundle" if len(sys.argv) < 2 or sys.argv[-1].startswith("--") else sys.argv[-1]


class Clock(object):
  def __init__(self):
    self.t = 10.0

  def __call__(self):
    return self.t


def main():
  with open(BUNDLE + "/policy.json") as f:
    meta = json.load(f)
  with open(BUNDLE + "/policy.npz", "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
  assert digest == meta["policy_sha256"], "policy.npz does not match policy.json"

  import rclpy  # noqa: F401
  from him_safety_interfaces.msg import Abort, JointCommand, RobotFeedback  # noqa: F401
  from std_srvs.srv import Trigger  # noqa: F401

  spec = meta["spec"]
  n = len(spec["joint_names"])
  assert n == 29

  def state(q, quat):
    return {"q": list(q), "dq": [0.0] * n, "quat": list(quat), "gyro": [0.0, 0.0, 0.0], "control_ready": True}

  root = math.sqrt(0.5)
  for name, quat in (("supine", (root, 0, -root, 0)), ("prone", (root, 0, root, 0)),
                     ("left side", (root, -root, 0, 0)), ("right side", (root, root, 0, 0))):
    clock = Clock()
    core = ControllerCore(BUNDLE, log=lambda _text: None, clock=clock)
    for _ in range(200):
      assert core.step(state(spec["default_pose"], quat)) is None
      clock.t += 0.02
    assert core.mode == PREARM and not core.wants_arm(), name

  clock = Clock()
  core = ControllerCore(BUNDLE, log=lambda _text: None, clock=clock)
  for _ in range(30):
    core.step(state(spec["default_pose"], (1, 0, 0, 0)))
    clock.t += 0.02
  assert core.wants_arm()
  core.armed()
  low = np.array(spec["position_limits"])[:, 0]
  high = np.array(spec["position_limits"])[:, 1]
  times = []
  for _ in range(2000):
    t0 = time.perf_counter()
    frame = core.step(state(spec["default_pose"], (1, 0, 0, 0)))
    times.append((time.perf_counter() - t0) * 1000.0)
    clock.t += 0.02
    q = np.array(frame["q"])
    assert core.mode == ACTIVE and np.isfinite(q).all() and (q >= low).all() and (q <= high).all()
    assert len(frame["q"]) == len(frame["dq"]) == len(frame["kp"]) == len(frame["kd"]) == len(frame["tau"]) == 29
  times = np.array(times[100:])
  infer = np.array(core.infer_ms[100:])
  report = {
    "selftest": "ok",
    "policy_sha256": digest,
    "layer_sizes": meta["layer_sizes"],
    "numpy": np.__version__,
    "python": sys.version.split()[0],
    "tick_ms": {"mean": round(float(times.mean()), 4), "p99": round(float(np.percentile(times, 99)), 4),
                "max": round(float(times.max()), 4)},
    "inference_ms": {"mean": round(float(infer.mean()), 4), "p99": round(float(np.percentile(infer, 99)), 4),
                     "max": round(float(infer.max()), 4)},
    "deadline_ms": 200.0,
  }
  print(json.dumps(report, sort_keys=True))
  assert report["tick_ms"]["p99"] < 20.0, "controller tick slower than the control period"


if __name__ == "__main__":
  main()
