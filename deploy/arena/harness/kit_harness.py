"""In-process replica of Arena's container simulation, for fast repeatable testing.

``bash sim.sh`` runs three things in Docker in real time: the MuJoCo plant with its
startup balance and limit checks (``containers/sim/runner.py``), the shared safety
checker (``robot_safety/core.py`` Supervisor, with thrash detection in enforce
mode) and the motor gate, joined by ROS 2 topics. This module imports those same
classes from an unpacked builder kit and wires them together with direct calls and
a virtual clock, with ``ControllerCore`` in the place of the submission container.

What it is for: hundreds of seeded runs with pushes, friction changes, sensor noise
and latency in the time one real-time Docker run takes, plus per-substep torque and
joint-limit margins that the kit's own report does not record.

What it is not: the official test. ROS transport, DDS timing and the container are
absent, so a pass here is evidence about the controller and policy, and ``sim.sh``
remains the check that counts. Nothing in the kit is modified; the kit directory is
only read.

Run with the kit's Python pins (numpy, mujoco 3.3.x, onnxruntime), for example:
  deploy/arena/.venv-kit/bin/python -I deploy/arena/harness/kit_harness.py \
      --kit deploy/arena/.kit/g1-builder-kit --bundle deploy/arena/bundle --seeds 20
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # deploy/arena, for ``controller``

POSES = ("standing", "seated", "supine", "prone", "left_side", "right_side")
_KIT = {}


def load_kit(kit_dir):
  """Import the kit's plant, checker and report guard. Returns a namespace dict."""
  kit = Path(kit_dir).resolve()
  if _KIT.get("dir") == kit:
    return _KIT
  if not (kit / "containers/sim/runner.py").is_file():
    raise FileNotFoundError(f"{kit} is not an unpacked G1 builder kit (run deploy/arena/fetch_kit.sh)")
  for sub in ("containers/sim", "robot_safety", "packages/policy_safety/src", ""):
    sys.path.insert(0, str(kit / sub))
  os.environ["G1_SIM_THRASH_MODE"] = "off"  # the plant's own detector; the checker enforces instead
  os.environ.pop("G1_SIM_TRACE", None)
  os.environ.pop("G1_SIM_LIVE", None)
  cwd = os.getcwd()
  os.chdir(kit)  # the kit resolves its balance model relative to its own files
  try:
    import check_report
    from robot_safety.config import Config, ThrashConfig
    from robot_safety.core import Supervisor
    from robot_safety.motor_gate import MotorCommandGate
    from runner import Runner
  finally:
    os.chdir(cwd)
  _KIT.update(
    dir=kit, Runner=Runner, Config=Config, ThrashConfig=ThrashConfig, Supervisor=Supervisor,
    MotorCommandGate=MotorCommandGate, coverage_problem=check_report.coverage_problem,
  )
  return _KIT


class VirtualClock:
  def __init__(self):
    self.t = 100.0  # arbitrary non-zero origin, like a monotonic clock

  def __call__(self):
    return self.t


def _quat_mul(a, b):
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array([
    w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
    w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
  ])


class Perturbation:
  """What a seed changes. ``nominal()`` changes nothing and reproduces sim.sh's plant."""

  def __init__(self, seed=None, **kw):
    self.seed = seed
    self.latency_s = kw.get("latency_s", 0.003)  # state in -> command out, wall time
    self.latency_jitter_s = kw.get("latency_jitter_s", 0.0)
    self.foot_friction = kw.get("foot_friction")  # absolute; kit default 2.0
    self.gyro_noise = kw.get("gyro_noise", 0.0)  # rad/s, uniform +/-
    self.joint_pos_noise = kw.get("joint_pos_noise", 0.0)  # rad
    self.joint_vel_noise = kw.get("joint_vel_noise", 0.0)  # rad/s
    self.imu_tilt_bias = kw.get("imu_tilt_bias", (0.0, 0.0))  # rad roll, pitch mounting error
    self.encoder_bias = kw.get("encoder_bias")  # rad per joint, or None
    self.pushes = kw.get("pushes", ())  # dicts: start (s after handoff), duration, force xyz (N)
    self.torso_mass_scale = kw.get("torso_mass_scale", 1.0)
    self.frictionloss_scale = kw.get("frictionloss_scale", 1.0)
    self.armature_scale = kw.get("armature_scale", 1.0)
    self.drop_command_prob = kw.get("drop_command_prob", 0.0)  # lost precheck messages
    self.arm_start = kw.get("arm_start")  # None, "hanging", or 14 arm joint angles (rad)
    self.lock_waist = kw.get("lock_waist", False)  # waist roll and pitch held rigid

  @staticmethod
  def nominal():
    return Perturbation()

  @staticmethod
  def sample(seed, hard=False):
    """A random but reproducible plant and sensor variation around the kit's nominal."""
    rng = np.random.default_rng(seed)
    k = 1.5 if hard else 1.0
    pushes = []
    for start in (rng.uniform(12.0, 14.5), rng.uniform(16.0, 18.5), rng.uniform(24.0, 28.0)):
      angle = rng.uniform(0.0, 2.0 * math.pi)
      impulse = rng.uniform(4.0, 12.0 * k)  # N s; on a 35 kg robot 12 N s is 0.34 m/s
      duration = 0.1
      pushes.append({
        "start": float(start), "duration": duration,
        "force": [impulse / duration * math.cos(angle), impulse / duration * math.sin(angle), 0.0],
      })
    # Where the arms are when the session starts: the kit's start pose, straight down, or
    # anywhere in between and around. On the robot this is wherever the operator left them.
    kind = int(seed) % 3
    arm_start = None if kind == 0 else "hanging" if kind == 1 else rng.uniform(-0.25, 0.25, size=14) + np.tile(
      rng.uniform(0.0, 1.0) * np.array([0.2, 0.2, 0.0, 1.28, 0.0, 0.0, 0.0]), 2) * np.array([1, 1, 1, 1, 1, 1, 1, 1, -1, 1, 1, 1, 1, 1])
    return Perturbation(
      seed=seed,
      arm_start=arm_start,
      latency_s=float(rng.uniform(0.002, 0.012 * k)),
      latency_jitter_s=float(rng.uniform(0.0, 0.004 * k)),
      foot_friction=float(rng.uniform(0.5 / k, 2.0)),
      gyro_noise=0.1 * k,
      joint_pos_noise=0.005 * k,
      joint_vel_noise=0.5 * k,
      imu_tilt_bias=tuple(float(v) for v in rng.uniform(-0.02 * k, 0.02 * k, size=2)),
      encoder_bias=rng.uniform(-0.01 * k, 0.01 * k, size=29),
      pushes=tuple(pushes),
      torso_mass_scale=float(rng.uniform(1.0 - 0.1 * k, 1.0 + 0.12 * k)),
      frictionloss_scale=float(rng.uniform(1.0 / (1.0 + k), 1.0 + k)),
      armature_scale=float(rng.uniform(0.6, 1.0 + k)),
      drop_command_prob=0.01 * k,
    )

  def describe(self):
    out = {k: v for k, v in self.__dict__.items() if k not in ("encoder_bias", "pushes", "arm_start")}
    out["arm_start"] = ("kit start pose" if self.arm_start is None else self.arm_start
                        if isinstance(self.arm_start, str) else "random")
    out["pushes"] = [{"start": round(p["start"], 2), "impulse_ns": round(
      float(np.linalg.norm(p["force"])) * p["duration"], 2)} for p in self.pushes]
    out["encoder_bias_max"] = None if self.encoder_bias is None else float(np.max(np.abs(self.encoder_bias)))
    return out


class Session:
  """One simulated Arena run of ``ControllerCore`` against the kit's plant and checker."""

  def __init__(self, kit_dir, bundle_dir, pose="standing", schedule="run1", perturbation=None,
               seconds=60.0, record=False, quiet=True):
    from controller.core import ControllerCore

    kit = load_kit(kit_dir)
    self.kit = kit
    self.p = perturbation or Perturbation.nominal()
    self.rng = np.random.default_rng(self.p.seed if self.p.seed is not None else 0)
    self.seconds = float(seconds)
    self.clock = VirtualClock()
    cwd = os.getcwd()
    os.chdir(kit["dir"])
    try:
      self.runner = kit["Runner"](pose, safety_checks=True)
    finally:
      os.chdir(cwd)
    config = kit["Config"](thrash=kit["ThrashConfig"](mode="enforce"))
    self.supervisor = kit["Supervisor"](config)
    self.gate = kit["MotorCommandGate"]("harness-boot", config)
    self.config = config
    self.log_lines = []
    self.core = ControllerCore(
      bundle_dir, schedule=schedule,
      log=(self.log_lines.append if quiet else None), clock=self.clock,
    )
    # Sensitivity runs only: override the controller's torque-request fraction (0 switches it off).
    if os.environ.get("RLD2_TORQUE_FRACTION"):
      self.core.torque_fraction = float(os.environ["RLD2_TORQUE_FRACTION"]) or 1.0e6
    if os.environ.get("RLD2_TORQUE_JOINTS") is not None:  # comma-separated substrings; "all" for every joint
      keys = [k for k in os.environ["RLD2_TORQUE_JOINTS"].split(",") if k]
      self.core.torque_joints = np.array([keys == ["all"] or any(k in n for k in keys) for n in self.core.joint_names])
    self.plant = self.runner.plant
    self._apply_plant_changes()
    self.record = record
    self.rows = []
    self.sim_session = self.runner.arm()
    self.session_id = None
    self.sequence = 0
    self.obs_map = {}
    self.abort_reason = None
    self.accepted = False
    self.run_started = None
    self.created = self.clock()
    self.pending = []  # (deliver_time, frame, checker_obs_id)
    self.handoff_sim_time = None
    self.push_armed = False
    # Margins, taken at every 2 ms physics step after the policy has control.
    n = 29
    self.max_torque = np.zeros(n)
    self.max_speed = np.zeros(n)
    self.max_request = np.zeros(n)  # PD demand of each submitted command, as the host computes it
    self.request_over = 0  # submitted commands with any joint above its torque rating
    self.max_demand = np.zeros(n)  # PD demand in the plant, every 2 ms substep
    self.demand_over = 0  # substeps with any joint's demand above its rating
    self.q_min = np.full(n, np.inf)
    self.q_max = np.full(n, -np.inf)
    self.target_min = np.full(n, np.inf)
    self.target_max = np.full(n, -np.inf)
    self.max_gyro = 0.0
    self.max_tilt = 0.0
    self.min_height = np.inf
    self.max_thrash = 0.0
    # The takeover itself: worst tilt, horizontal speed and drift in the 3 s after handoff,
    # while the command is still "stand". On the robot this is the moment that matters most.
    self.handoff_pos = None
    self.handoff_tilt = 0.0
    self.handoff_speed = 0.0
    self.handoff_drift = 0.0
    self._wrap_physics()

  # ---- plant variations (attributes of the kit's MjModel, set after it is built) -------
  def _apply_plant_changes(self):
    import mujoco

    m, p = self.plant.model, self.p
    if p.foot_friction is not None:
      for g in range(m.ngeom):
        body = m.body(int(m.geom_bodyid[g])).name or ""
        if "ankle_roll" in body and m.geom_contype[g] != 0:
          m.geom_friction[g, 0] = p.foot_friction
    if p.torso_mass_scale != 1.0:
      b = m.body("torso_link").id
      m.body_mass[b] *= p.torso_mass_scale
      m.body_inertia[b] *= p.torso_mass_scale
    if p.frictionloss_scale != 1.0:
      m.dof_frictionloss[self.plant.vadr] *= p.frictionloss_scale
    if p.armature_scale != 1.0:
      m.dof_armature[self.plant.vadr] *= p.armature_scale
    if p.lock_waist:
      # Some G1s run with the waist roll/pitch joints mechanically locked. Model that
      # with damping and friction far beyond anything the 60 N m/rad servo can move.
      for name in ("waist_roll_joint", "waist_pitch_joint"):
        dof = int(m.joint(name).dofadr[0])
        m.dof_damping[dof] = 500.0
        m.dof_frictionloss[dof] = 200.0
    if p.torso_mass_scale != 1.0 or p.armature_scale != 1.0:
      # mj_setConst leaves the data in the model's reference configuration, which would
      # silently replace the kit's start pose. Put the state back afterwards.
      data = self.plant.data
      saved = data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), float(data.time)
      mujoco.mj_setConst(m, data)
      data.qpos[:], data.qvel[:], data.ctrl[:] = saved[0], saved[1], saved[2]
      data.time = saved[3]
      mujoco.mj_forward(m, data)
    if p.arm_start is not None:
      # Where the operator left the arms before the session. The kit's keyframe has
      # them raised and bent; "hanging" is straight down at the robot's sides.
      arms = np.zeros(14) if isinstance(p.arm_start, str) else np.asarray(p.arm_start, dtype=float)
      plant = self.plant
      plant.data.qpos[plant.qadr[15:]] = arms
      plant.data.ctrl[plant.actuators[15:]] = arms
      mujoco.mj_forward(m, plant.data)
      plant._apply_arrays(*plant.damping_command(plant.q(), plant.dq()))

  def _wrap_physics(self):
    plant, original = self.plant, self.plant.step_physics
    limits = [entry[2] for entry in self.runner.rules.entries]
    self.limit_torque = np.array([lim.max_torque_nm for lim in limits])
    self.limit_speed = np.array([lim.max_velocity_rad_secs for lim in limits])
    self.limit_low = np.array([lim.position_min_rad for lim in limits])
    self.limit_high = np.array([lim.position_max_rad for lim in limits])

    def step_physics():
      dq = original()
      if self.handoff_sim_time is not None:
        self.max_torque = np.maximum(self.max_torque, np.abs(plant.data.qfrc_actuator[plant.vadr]))
        self.max_speed = np.maximum(self.max_speed, np.abs(dq))
        q = plant.data.qpos[plant.qadr]
        self.q_min = np.minimum(self.q_min, q)
        self.q_max = np.maximum(self.q_max, q)
        self.max_gyro = max(self.max_gyro, float(np.max(np.abs(
          plant.data.qvel[plant.base_vadr + 3:plant.base_vadr + 6]))))
        upright = float(plant.data.xmat[plant.base].reshape(3, 3)[2, 2])
        self.max_tilt = max(self.max_tilt, math.acos(max(-1.0, min(1.0, upright))))
        self.min_height = min(self.min_height, float(plant.data.xpos[plant.base, 2]))
      return dq

    plant.step_physics = step_physics

    # Torque the submitted commands ask for, measured where the host measures it. With
    # ``enforce_torque`` on (the kit's default outside this simulator) a submitted command
    # whose PD demand is above a joint's rating is a ``joint_torque_limit`` stop.
    rules = self.runner.rules
    kp = np.array([lim.kp for lim in limits])
    kd = np.array([lim.kd for lim in limits])
    process, note = rules.process_command, rules.note_torque

    def process_command(command, q, dq, **kw):
      target = np.clip(np.asarray(command["q"], dtype=float), self.limit_low, self.limit_high)
      demand = np.abs(kp * (target - np.asarray(q)) + kd * (np.asarray(command["dq"], dtype=float) - np.asarray(dq))
                      + np.asarray(command["tau"], dtype=float))
      self.max_request = np.maximum(self.max_request, demand)
      self.request_over += int(np.any(demand > self.limit_torque))
      return process(command, q, dq, **kw)

    def note_torque(torque, warnings, *, kind):
      if kind == "PD demand":
        demand = np.abs(np.asarray(torque, dtype=float))
        self.max_demand = np.maximum(self.max_demand, demand)
        self.demand_over += int(np.any(demand > self.limit_torque))
      return note(torque, warnings, kind=kind)

    rules.process_command, rules.note_torque = process_command, note_torque

  # ---- what the controller sees ---------------------------------------------------------
  def _sensed(self, state):
    p, rng = self.p, self.rng
    out = dict(state)
    q = np.asarray(state["q"], dtype=float)
    dq = np.asarray(state["dq"], dtype=float)
    gyro = np.asarray(state["gyro"], dtype=float)
    quat = np.asarray(state["quat"], dtype=float)
    if p.encoder_bias is not None:
      q = q + p.encoder_bias
    if p.joint_pos_noise:
      q = q + rng.uniform(-p.joint_pos_noise, p.joint_pos_noise, size=29)
    if p.joint_vel_noise:
      dq = dq + rng.uniform(-p.joint_vel_noise, p.joint_vel_noise, size=29)
    if p.gyro_noise:
      gyro = gyro + rng.uniform(-p.gyro_noise, p.gyro_noise, size=3)
    roll, pitch = p.imu_tilt_bias
    if roll or pitch:
      quat = _quat_mul(quat, np.array([1.0, 0.5 * roll, 0.5 * pitch, 0.0]))
      quat = quat / np.linalg.norm(quat)
    out.update(q=q.tolist(), dq=dq.tolist(), gyro=gyro.tolist(), quat=quat.tolist())
    return out

  # ---- the wiring of bridge.py, without ROS -----------------------------------------------
  def _latch(self, reason, detail=None):
    if self.abort_reason is None:
      self.abort_reason = reason
      self.gate.abort(reason)
      if detail is None and self.supervisor.stop_reason == reason:
        detail = self.supervisor.stop_detail
      self.runner.handle({"op": "abort", "reason": reason, "detail": detail})

  def _deliver(self, frame, checker_obs_id, now):
    """Controller -> /safety/precheck -> checker -> /safety/postcheck -> motor gate -> plant."""
    if self.abort_reason is not None:
      return
    message = dict(frame, session=self.session_id, seq=self.sequence, state_id=checker_obs_id)
    self.sequence += 1
    if not self.supervisor.accept(message, now):
      if self.supervisor.stop_reason:
        self._latch(self.supervisor.stop_reason)
      return
    received = self.supervisor.observation_received_times_secs[checker_obs_id]
    expires = min(now + self.config.action_timeout, received + self.config.observation_timeout)
    if self.gate.policy_session_id is None:
      self.gate.arm(self.session_id, now)
    if not self.gate.receive(message, "harness-boot", now, expires, now):
      self._latch(self.gate.abort_reason or "invalid_postcheck")
      return
    source = self.obs_map.get(checker_obs_id)
    if source is None:
      self._latch("unknown_sim_observation")
      return
    sim_frame = {k: list(frame[k]) for k in ("q", "dq", "kp", "kd", "tau")}
    sim_frame.update(session_id=source[0], sequence=message["seq"], observation_id=source[1])
    result = self.runner.handle({"op": "command", "time": now - self.created, "frame": sim_frame})
    if result.get("ok"):
      self.accepted = True
      if self.run_started is None:
        self.run_started = now
    else:
      self._latch(result.get("reason") or "invalid_command")

  def run(self):
    """Run to the end of the session. Returns the kit's report plus harness measurements."""
    dt, sub = 0.02, 0.005
    startup = 30.0
    while True:
      now = self.clock()
      self.gate.cycle(now)
      if self.gate.abort_reason:
        self._latch(self.gate.abort_reason)
      if self.run_started is None:
        if now - self.created >= startup:
          break
      elif now - self.run_started >= self.seconds:
        break
      request = {"op": "feedback", "time": now - self.created}
      if self.accepted:
        request.update(op="step", feedback=True, clock_origin=None,
                       thrash=self.supervisor.thrash_detector.snapshot())
        self._arm_pushes()
        request.pop("clock_origin")
      if request["op"] == "step":
        result = self.runner.step(request["time"])
        self.runner.external_thrash = request["thrash"]
        state = dict(result, ok=result.get("reason") not in ("plant_error", "nonfinite_simulation"))
        if state["ok"]:
          state.update(self.runner.feedback(now - self.created))
      else:
        state = self.runner.handle(request)
      if state.get("reason"):
        self._latch(state["reason"], state.get("detail"))
      if not state.get("ok"):
        self._latch(state.get("reason") or "plant_error")
        break
      if self.handoff_sim_time is None and state.get("control_ready"):
        self.handoff_sim_time = self.runner.sim_time
        self.handoff_pos = np.asarray(state["position"][:2], dtype=float)
      if self.handoff_sim_time is not None and self.runner.sim_time - self.handoff_sim_time <= 3.0:
        self.handoff_tilt = max(self.handoff_tilt, math.acos(max(-1.0, min(1.0, float(state["upright"])))))
        self.handoff_speed = max(self.handoff_speed, float(np.hypot(*state["base_velocity"][:2])))
        self.handoff_drift = max(self.handoff_drift, float(np.linalg.norm(
          np.asarray(state["position"][:2], dtype=float) - self.handoff_pos)))

      # Robot feedback -> checker -> policy observation (same host, same instant).
      self.supervisor.state({"q": list(state["q"]), "dq": list(state["dq"])}, False, now,
                            received_time_secs=now)
      if self.supervisor.stop_reason:
        self._latch(self.supervisor.stop_reason)
      self.supervisor.cycle(now)
      metrics = self.supervisor.thrash_detector.metrics or {}
      if self.handoff_sim_time is not None:
        self.max_thrash = max(self.max_thrash, float(metrics.get("weighted_rms", 0.0)))
      checker_id = self.supervisor.latest_observation_id
      if self.supervisor.supervisor_phase.value != "STOP_LATCHED":
        self.obs_map[checker_id] = (state["session_id"], state["observation_id"])
        while len(self.obs_map) > 512:
          del self.obs_map[next(iter(self.obs_map))]
        seen = dict(self._sensed(state), observation_id=checker_id)
        frame = None
        if self.abort_reason is None:
          frame = self.core.step(seen)
          if self.session_id is None and self.core.wants_arm():
            reply = self.supervisor.control("arm", now)
            if "error" not in reply:
              self.session_id = reply["session"]
              self.core.armed()
        if frame is not None and self.session_id is not None:
          if self.rng.random() >= self.p.drop_command_prob or not self.accepted:
            delay = self.p.latency_s + (
              self.rng.uniform(0.0, self.p.latency_jitter_s) if self.p.latency_jitter_s else 0.0)
            self.pending.append((now + delay, frame, checker_id))
          if self.handoff_sim_time is not None:
            target = np.asarray(frame["q"])
            self.target_min = np.minimum(self.target_min, target)
            self.target_max = np.maximum(self.target_max, target)
      if self.record:
        self._record(state, metrics)

      # Advance one control period in checker-timer steps, delivering commands when due.
      end = now + dt
      t = now
      while t < end - 1e-9:
        t = min(end, t + sub)
        due = [item for item in self.pending if item[0] <= t + 1e-12]
        self.pending = [item for item in self.pending if item[0] > t + 1e-12]
        for when, frame, checker_id in sorted(due, key=lambda item: item[0]):
          self.clock.t = max(self.clock.t, when)
          self._deliver(frame, checker_id, self.clock.t)
        self.clock.t = t
        self.supervisor.cycle(t)
        if self.supervisor.stop_reason:
          self._latch(self.supervisor.stop_reason)
    return self._report()

  def _arm_pushes(self):
    if self.push_armed or self.handoff_sim_time is None or not self.p.pushes:
      return
    # The kit's plant applies one push dict at a time, keyed on plant time. Chain them.
    plant, pushes, handoff = self.plant, list(self.p.pushes), float(self.plant.data.time)
    original = plant.apply_push

    def apply_push(_push, elapsed):
      plant.data.xfrc_applied[:] = 0
      for push in pushes:
        start = handoff + push["start"]
        if start <= elapsed < start + push["duration"] - 1e-12:
          original({"start": start, "duration": push["duration"], "body": "torso_link",
                    "force": push["force"], "point": None}, elapsed)

    plant.apply_push = apply_push
    self.push_armed = True

  def _record(self, state, metrics):
    active = self.runner.active
    self.rows.append({
      "t": self.runner.sim_time,
      "phase": state.get("startup_phase"),
      "pos": list(state["position"]),
      "vel": list(state["base_velocity"]),
      "quat": list(state["quat"]),
      "q": list(state["q"]),
      "dq": list(state["dq"]),
      "target": None if active is None else [float(v) for v in active["q"]],
      "command": [float(v) for v in self.core.command],
      "mode": self.core.mode,
      "thrash": float(metrics.get("weighted_rms", 0.0)),
      "qpos": self.plant.data.qpos.copy().tolist(),
    })

  def _report(self):
    report = self.runner.report(False)
    report.update(execution="in_process_harness", policy=None)
    problem = self.kit["coverage_problem"](report)
    handed = self.handoff_sim_time is not None
    margins = None
    if handed:
      rng_ = self.limit_high - self.limit_low
      pos_margin = np.minimum(self.q_min - self.limit_low, self.limit_high - self.q_max)
      tgt_margin = np.minimum(self.target_min - self.limit_low, self.limit_high - self.target_max)
      torque_frac = self.max_torque / self.limit_torque
      speed_frac = self.max_speed / self.limit_speed
      request_frac = self.max_request / self.limit_torque
      demand_frac = self.max_demand / self.limit_torque
      i_r, i_d = int(np.argmax(request_frac)), int(np.argmax(demand_frac))
      names = [n.replace("_joint", "") for n in self.plant.joint_names]
      i_t, i_p, i_s = int(np.argmax(torque_frac)), int(np.argmin(pos_margin / rng_)), int(np.argmax(speed_frac))
      i_g = int(np.argmin(tgt_margin / rng_))
      margins = {
        "torque_peak_fraction_of_limit": round(float(torque_frac[i_t]), 4),
        "torque_tightest_joint": names[i_t],
        "torque_peak_nm": round(float(self.max_torque[i_t]), 2),
        # What the controller asked for: PD demand of each submitted command at the host.
        "request_torque_peak_fraction_of_rating": round(float(request_frac[i_r]), 4),
        "request_torque_tightest_joint": names[i_r],
        "request_commands_over_rating": self.request_over,
        "request_torque_fraction_per_joint": {n: round(float(v), 3) for n, v in zip(names, request_frac, strict=True)},
        # What the plant was asked for after the host's clip, every 2 ms.
        "plant_demand_peak_fraction_of_rating": round(float(demand_frac[i_d]), 4),
        "plant_demand_tightest_joint": names[i_d],
        "plant_demand_over_rating_ms": 2 * self.demand_over,
        "joint_limit_margin_rad": round(float(pos_margin[i_p]), 4),
        "joint_limit_tightest_joint": names[i_p],
        "target_limit_margin_rad": round(float(tgt_margin[i_g]), 4),
        "target_limit_tightest_joint": names[i_g],
        "joint_speed_peak_fraction_of_rating": round(float(speed_frac[i_s]), 4),
        "joint_speed_tightest_joint": names[i_s],
        "base_angular_speed_peak_rad_s": round(self.max_gyro, 3),
        "base_angular_speed_limit_rad_s": 6.0,
        "thrash_peak_weighted_rms": round(self.max_thrash, 4),
        "thrash_limit_weighted_rms": self.config.thrash.weighted_rms_limit,
        "tilt_peak_rad": round(self.max_tilt, 4),
        "tilt_fall_limit_rad": 1.0,
        "pelvis_height_min_m": round(self.min_height, 4),
        "pelvis_height_fall_limit_m": 0.28,
        "handoff_tilt_peak_rad": round(self.handoff_tilt, 4),
        "handoff_speed_peak_mps": round(self.handoff_speed, 3),
        "handoff_drift_m": round(self.handoff_drift, 3),
        "per_joint_torque_fraction": {n: round(float(v), 3) for n, v in zip(names, torque_frac, strict=True)},
      }
    return {
      "passed": problem is None,
      "coverage_problem": problem,
      "report": report,
      "margins": margins,
      "controller": self.core.status(),
      "controller_log": list(self.log_lines),
      "perturbation": self.p.describe(),
      "rows": self.rows if self.record else None,
    }


def tracking_summary(rows, schedule_rows, handoff_time):
  """Mean achieved velocity against the commanded value, per schedule segment."""
  if not rows or handoff_time is None:
    return []
  t = np.array([r["t"] for r in rows]) - handoff_time
  out, start = [], 0.0
  for seconds, vx, vy, wz in schedule_rows:
    # Skip the first 1.5 s of each segment: command slew plus the gait settling.
    sel = (t >= start + 1.5) & (t < start + seconds)
    start += seconds
    if not sel.any():
      continue
    vel = np.array([rows[i]["vel"] for i in np.nonzero(sel)[0]])
    quat = np.array([rows[i]["quat"] for i in np.nonzero(sel)[0]])
    yaw = np.arctan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]),
                     1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
    forward = vel[:, 0] * np.cos(yaw) + vel[:, 1] * np.sin(yaw)
    lateral = -vel[:, 0] * np.sin(yaw) + vel[:, 1] * np.cos(yaw)
    last = rows[int(np.nonzero(sel)[0][-1])]
    out.append({
      "command": [vx, vy, wz], "seconds": seconds,
      "mean_vx": round(float(forward.mean()), 3), "mean_vy": round(float(lateral.mean()), 3),
      "mean_wz": round(float(vel[:, 5].mean()), 3),
      "vx_error": round(float(forward.mean() - vx), 3), "wz_error": round(float(vel[:, 5].mean() - wz), 3),
      # Where the pelvis is when the segment ends: x, y in metres and heading in radians,
      # in the frame the session started in (x forward, y left).
      "end_pose": [round(float(last["pos"][0]), 3), round(float(last["pos"][1]), 3), round(float(yaw[-1]), 3)],
    })
  return out


def run_case(job):
  """One session, as a picklable job: (kit, bundle, pose, seed, perturbation, schedule, seconds, trace)."""
  from controller.core import SCHEDULES

  kit, bundle, pose, seed, pert, schedule, seconds, trace = job
  record = pose == "standing"
  s = Session(kit, bundle, pose=pose, schedule=schedule, perturbation=pert, seconds=seconds, record=record)
  r = s.run()
  rep = r["report"]
  row = {
    "pose": pose, "seed": seed, "passed": r["passed"], "status": rep["status"],
    "reason": rep["reason"], "detail": rep.get("detail"), "stop_time": rep["stop_time_seconds"],
    "seconds": round(rep["seconds"], 2), "commands": rep["commands"],
    "handoff": rep.get("policy_handoff_at_secs"), "coverage_problem": r["coverage_problem"],
    "margins": r["margins"], "controller": r["controller"], "perturbation": r["perturbation"],
    "final_position": rep["motion"]["final_position"],
    "warnings": {k: v.get("limits") for k, v in rep["warnings"].items() if v.get("limits")},
    "controller_log": r["controller_log"],
  }
  if record:
    row["tracking"] = tracking_summary(r["rows"], SCHEDULES[schedule], s.handoff_sim_time)
    if trace:
      np.savez_compressed(
        trace, time=np.array([x["t"] for x in r["rows"]]),
        qpos=np.array([x["qpos"] for x in r["rows"]]),
        command=np.array([x["command"] for x in r["rows"]]))
  return row


def main():
  from controller.core import SCHEDULES

  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--kit", required=True)
  ap.add_argument("--bundle", required=True)
  ap.add_argument("--pose", default="standing", choices=POSES + ("all",))
  ap.add_argument("--schedule", default="run1", choices=sorted(SCHEDULES))
  ap.add_argument("--seconds", type=float, default=60.0)
  ap.add_argument("--seeds", type=int, default=0, help="0 = one nominal run; N = N perturbed seeds")
  ap.add_argument("--seed-start", type=int, default=0, help="first perturbation seed (with --seeds)")
  ap.add_argument("--jobs", type=int, default=1, help="sessions to run in parallel (one process each)")
  ap.add_argument("--hard", action="store_true", help="1.5x wider perturbations")
  ap.add_argument("--arms", default=None, choices=("hanging",), help="start with the arms straight down")
  ap.add_argument("--lock-waist", action="store_true", help="waist roll and pitch mechanically locked")
  ap.add_argument("--latency-ms", type=float, default=None, help="fixed state-to-command latency")
  ap.add_argument("--no-pushes", action="store_true", help="seeded perturbations without the pushes")
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--save-trace", type=Path, default=None, help="write qpos rows of the first run (npz)")
  args = ap.parse_args()

  poses = POSES if args.pose == "all" else (args.pose,)
  cases = [(None, Perturbation.nominal())] if args.seeds == 0 else [
    (s, Perturbation.sample(s, hard=args.hard)) for s in range(args.seed_start, args.seed_start + args.seeds)]
  for _, pert in cases:
    if args.arms:
      pert.arm_start = args.arms
    if args.lock_waist:
      pert.lock_waist = True
    if args.latency_ms is not None:
      pert.latency_s, pert.latency_jitter_s = args.latency_ms / 1000.0, 0.0
    if args.no_pushes:
      pert.pushes = ()
  jobs = [(args.kit, args.bundle, pose, seed, pert, args.schedule, args.seconds, None)
          for pose in poses for seed, pert in cases]
  if args.save_trace:
    first = next((i for i, j in enumerate(jobs) if j[2] == "standing"), None)
    if first is not None:
      jobs[first] = jobs[first][:-1] + (args.save_trace,)

  def show(row):
    m = row["margins"] or {}
    print(f"{row['pose']:10s} seed={row['seed']!s:5s} {'PASS' if row['passed'] else 'FAIL':4s} "
          f"status={row['status']:13s} reason={row['reason']!s:28s} t={row['seconds']:5.1f} "
          f"torque={m.get('torque_peak_fraction_of_limit')} thrash={m.get('thrash_peak_weighted_rms')} "
          f"tilt={m.get('tilt_peak_rad')} handoff: tilt={m.get('handoff_tilt_peak_rad')} "
          f"speed={m.get('handoff_speed_peak_mps')} drift={m.get('handoff_drift_m')}", flush=True)

  results = []
  if args.jobs > 1 and len(jobs) > 1:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
      for row in pool.map(run_case, jobs):  # results come back in job order
        results.append(row)
        show(row)
  else:
    for job in jobs:
      row = run_case(job)
      results.append(row)
      show(row)
  n_pass = sum(r["passed"] for r in results)
  print(f"passed {n_pass}/{len(results)}")
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1, default=float) + "\n")
  return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
  sys.exit(main())
