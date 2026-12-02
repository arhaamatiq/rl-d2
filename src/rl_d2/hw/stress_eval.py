"""Judge a hardware-track checkpoint: the run-1 command schedule under harder randomization.

Every robot in the batch plays the same schedule the Arena controller will play
on the real G1 (stand 10 s, walk 0.3 then 0.5 m/s, stop, turn in place both ways,
stand), each with its own draw of the ``stress`` randomization level, which is
wider than training in every quantity.

A robot counts as failed if it
  * falls at any time (pelvis tilt past 1.0 rad or pelvis below 0.28 m: the kit's fall
    check), or
  * after the first 2 s (the host's own startup window on Arena) would have tripped
    one of Arena's motion stops: base angular speed past
    6 rad/s on any axis, or the checker's weighted joint-velocity oscillation
    ("thrash") score at or above 1.5 for 0.5 s. The thrash score is recomputed here
    with the same filter constants and joint weights as ``robot_safety/thrash.py``.

It reports the failures, tracking error per schedule segment, and the worst and
typical margins: torque against the profile ratings, distance to joint limits,
joint speed against the ratings, thrash score and tilt.

  python -m rl_d2.hw.stress_eval --checkpoint runs/x/checkpoints/policy_0040.pt \
      --out runs/x/stress.json [--level stress] [--envs 2048] [--pushes]

``--pushes`` adds horizontal velocity kicks during the walk and turn segments and
is reported separately: the zero-failure requirement applies to the run without them.

``--as-deployed`` plays the schedule the way the robot behind Arena's host gets it:
  * ``--heading-hold``: each robot's yaw-rate command gets the controller's heading
    correction (same gain and limit, imported from the controller);
  * ``--torque-projection``: the controller's torque budget on the joints it applies to,
    worked out from the joint state the policy observes (noise, bias and delay
    included); the policy is fed back its own raw action, as in the controller;
  * ``--host-clip``: Arena's host then projects every joint target to 90% of the joint's
    rating with the profile gains and the true joint state (the kit's
    ``limit_torque_target``). The training environment caps motor torque instead, which
    lets a far-away target hold full torque for a whole control step; the host's clip
    does not, and that costs some robustness whatever the controller does.
The hardware bar and the checkpoint scan keep the plain schedule they were frozen with.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from rl_d2 import policy as policy_io
from rl_d2.hw import spec

REPO_ROOT = Path(__file__).resolve().parents[3]

# Arena limits (builder kit e93c492-v1).
FALL_TILT_RAD = 1.0
FALL_HEIGHT_M = 0.28
BASE_ANGULAR_SPEED_LIMIT = 6.0
THRASH_LIMIT = 1.5
THRASH_PERSIST_S = 0.5
THRASH_FAST_HZ, THRASH_SLOW_HZ, THRASH_AVG_S = 25.0, 4.0, 0.15
_LEG_W, _ARM_W = (4.0, 4.0, 4.0, 4.0, 2.0, 2.0), (3.0, 3.0, 3.0, 1.0, 0.25, 0.25, 0.25)
THRASH_WEIGHTS = _LEG_W * 2 + (4.0,) * 3 + _ARM_W * 2
CMD_ACCEL = (0.6, 0.6, 1.2)  # the controller's command slew limits
# Arena's host balances the robot for at least 2 s before handing over. Motion stops
# and margins are judged from this point on; falls are counted from the first step.
SETTLE_S = 2.0


def controller_schedule(name: str = "run1"):
  """The schedule table from the controller itself, so the two cannot drift apart."""
  sys.path.insert(0, str(REPO_ROOT / "deploy" / "arena"))
  from controller.core import SCHEDULES

  return SCHEDULES[name]


def controller_torque_law(override: str | None = None) -> list[float]:
  """Per-joint fraction of the rating the controller's torque projection allows."""
  sys.path.insert(0, str(REPO_ROOT / "deploy" / "arena"))
  from controller.core import torque_request_fractions

  return torque_request_fractions(spec.JOINT_NAMES, override)


def controller_heading_law() -> tuple[float, float]:
  """(gain 1/s, limit rad/s) of the controller's heading hold."""
  sys.path.insert(0, str(REPO_ROOT / "deploy" / "arena"))
  from controller.core import HEADING_GAIN, HEADING_LIMIT

  return HEADING_GAIN, HEADING_LIMIT


def _fixed_command_cfg():
  from dataclasses import dataclass as _dc

  from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand,
    UniformVelocityCommandCfg,
  )

  class HeldVelocityCommand(UniformVelocityCommand):
    """Holds whatever the evaluator writes into ``vel_command_b``."""

    def _resample_command(self, env_ids):
      for flag in (self.is_heading_env, self.is_standing_env, self.is_world_env, self.is_forward_env):
        flag[env_ids] = False

    def _update_command(self, env_ids=None):
      del env_ids

  @_dc(kw_only=True)
  class HeldVelocityCommandCfg(UniformVelocityCommandCfg):
    def build(self, env):
      return HeldVelocityCommand(self, env)

  return HeldVelocityCommandCfg, UniformVelocityCommandCfg


def make_eval_env(level: str, num_envs: int, seed: int, device: str, extra_s: float, schedule,
                  overrides: dict | None = None):
  from dataclasses import replace

  from mjlab.envs import ManagerBasedRlEnv

  from rl_d2.hw import env_cfg as hw_env_cfg

  held_cfg, uniform_cfg = _fixed_command_cfg()
  if overrides:
    # Sensitivity runs: change single randomization ranges of the chosen level.
    hw_env_cfg.LEVELS["_custom"] = replace(hw_env_cfg.LEVELS[level], **overrides)
    level = "_custom"
  cfg = hw_env_cfg.make_hw_env_cfg(level)
  cfg.scene.num_envs = num_envs
  cfg.seed = seed
  total = sum(row[0] for row in schedule) + extra_s
  cfg.episode_length_s = total + 5.0  # nothing times out inside the test
  cfg.commands = {
    "twist": held_cfg(
      entity_name="robot",
      resampling_time_range=(1.0e9, 1.0e9),
      heading_command=False,
      rel_standing_envs=0.0,
      rel_heading_envs=0.0,
      rel_forward_envs=0.0,
      debug_vis=False,
      ranges=uniform_cfg.Ranges(
        lin_vel_x=(-3.0, 3.0), lin_vel_y=(-3.0, 3.0), ang_vel_z=(-3.0, 3.0), heading=None
      ),
    )
  }
  # A fallen robot stays fallen: the evaluator does the counting, not an auto-reset.
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  cfg.rewards = {}
  cfg.curriculum = {}
  cfg.events.pop("push_robot", None)
  return ManagerBasedRlEnv(cfg=cfg, device=device), total


@dataclass
class Thrash:
  """Batched copy of robot_safety.thrash.ThrashDetector at the 50 Hz feedback rate."""

  fast: torch.Tensor
  slow: torch.Tensor
  energy: torch.Tensor
  evidence: torch.Tensor
  weights: torch.Tensor
  started: bool = False

  @staticmethod
  def create(n: int, device: str) -> "Thrash":
    z = torch.zeros(n, spec.NUM_JOINTS, device=device)
    w = torch.tensor(THRASH_WEIGHTS, device=device)
    return Thrash(z.clone(), z.clone(), z.clone(), torch.zeros(n, device=device), w)

  def update(self, dq: torch.Tensor, dt: float) -> torch.Tensor:
    if not self.started:
      self.fast.copy_(dq)
      self.slow.copy_(dq)
      self.started = True
      return torch.zeros_like(self.evidence)
    fa = -math.expm1(-2 * math.pi * THRASH_FAST_HZ * dt)
    sa = -math.expm1(-2 * math.pi * THRASH_SLOW_HZ * dt)
    ea = -math.expm1(-dt / THRASH_AVG_S)
    self.fast += fa * (dq - self.fast)
    self.slow += sa * (self.fast - self.slow)
    self.energy += ea * ((self.fast - self.slow) ** 2 - self.energy)
    score = torch.sqrt((self.energy * self.weights).sum(dim=1) / self.weights.sum())
    self.evidence = torch.where(
      score >= THRASH_LIMIT, (self.evidence + dt).clamp(max=THRASH_PERSIST_S), torch.zeros_like(score)
    )
    return score


def run(checkpoint: Path, level: str = "stress", num_envs: int = 2048, seed: int = 9001,
        device: str = "cuda:0", pushes: bool = False, push_speed: float = 0.5,
        schedule_name: str = "run1", tail_s: float = 5.0, overrides: dict | None = None,
        heading_hold: bool = False, torque_projection: bool = False, host_clip: bool = False,
        torque_fractions: str | None = None) -> dict:
  schedule = controller_schedule(schedule_name)
  env, total_s = make_eval_env(level, num_envs, seed, device, tail_s, schedule, overrides)
  try:
    return evaluate(env, total_s, schedule, checkpoint, level=level, seed=seed, device=device,
                    pushes=pushes, push_speed=push_speed, schedule_name=schedule_name,
                    tail_s=tail_s, overrides=overrides, heading_hold=heading_hold,
                    torque_projection=torque_projection, host_clip=host_clip,
                    torque_fractions=torque_fractions)
  finally:
    env.close()


@torch.no_grad()
def evaluate(env, total_s: float, schedule, checkpoint: Path, *, level: str, seed: int, device: str,
             pushes: bool, push_speed: float, schedule_name: str, tail_s: float,
             overrides: dict | None, heading_hold: bool = False,
             torque_projection: bool = False, host_clip: bool = False,
             torque_fractions: str | None = None) -> dict:
  """One policy on an already-built evaluation env (same robots and draws for every policy)."""
  t_start = time.time()
  num_envs = env.num_envs
  policy = policy_io.load(checkpoint).to_torch(device)
  robot = env.scene["robot"]
  term = env.command_manager.get_term("twist")
  dt = env.step_dt
  n_steps = int(round(total_s / dt))
  N = num_envs

  env.seed(seed)
  obs, _ = env.reset()
  gain, limit = controller_heading_law()
  yaw_ref = robot.data.heading_w.clone()  # the heading each robot starts with is its "forward"
  fractions = torch.tensor(controller_torque_law(torque_fractions), device=device)
  slices = spec.obs_slices()
  kp_host = torch.tensor(spec.HOST_KP, device=device)
  kd_host = torch.tensor(spec.HOST_KD, device=device)
  rating = torch.tensor(spec.HOST_MAX_TORQUE, device=device)
  default_pose = torch.tensor(spec.DEFAULT_POSE, device=device)
  action_scale = torch.tensor(spec.ACTION_SCALE, device=device)
  hard = torch.tensor(spec.HOST_POSITION_LIMITS, device=device)
  limited_steps = torch.zeros(num_envs, device=device)
  start_xy = (robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]).clone()
  start_yaw = yaw_ref.clone()

  # Segment bookkeeping.
  bounds, t0 = [], 0.0
  for seconds, vx, vy, wz in schedule:
    bounds.append((t0, t0 + seconds, (vx, vy, wz)))
    t0 += seconds
  bounds.append((t0, t0 + tail_s, (0.0, 0.0, 0.0)))
  seg_err = torch.zeros(len(bounds), 2, N, device=device)  # lin, yaw sums
  seg_cnt = torch.zeros(len(bounds), N, device=device)

  command = torch.zeros(3, device=device)
  accel = torch.tensor(CMD_ACCEL, device=device)
  alive = torch.ones(N, dtype=torch.bool, device=device)
  fell = torch.zeros(N, dtype=torch.bool, device=device)
  thrash_stop = torch.zeros(N, dtype=torch.bool, device=device)
  spin_stop = torch.zeros(N, dtype=torch.bool, device=device)
  fail_time = torch.full((N,), float("nan"), device=device)
  thrash = Thrash.create(N, device)

  limit_torque = torch.tensor(spec.HOST_MAX_TORQUE, device=device)
  limit_speed = torch.tensor(spec.HOST_MAX_VELOCITY, device=device)
  limits = torch.tensor(spec.HOST_POSITION_LIMITS, device=device)
  max_torque = torch.zeros(N, spec.NUM_JOINTS, device=device)
  max_speed = torch.zeros(N, spec.NUM_JOINTS, device=device)
  q_lo = torch.full((N, spec.NUM_JOINTS), float("inf"), device=device)
  q_hi = torch.full((N, spec.NUM_JOINTS), float("-inf"), device=device)
  max_thrash = torch.zeros(N, device=device)
  max_tilt = torch.zeros(N, device=device)
  max_spin = torch.zeros(N, device=device)
  max_action_step = torch.zeros(N, device=device)
  prev_action = torch.zeros(N, spec.NUM_JOINTS, device=device)

  push_steps = {}
  if pushes:
    # One kick in each moving segment, direction spread evenly over the batch.
    for a, b, cmd in bounds:
      if any(abs(c) > 0 for c in cmd):
        push_steps[int(round((a + 0.5 * (b - a)) / dt))] = True
    push_dir = torch.arange(N, device=device) * (2 * math.pi / 16)

  for k in range(n_steps):
    t = k * dt
    target = torch.zeros(3, device=device)
    for a, b, cmd in bounds:
      if a <= t < b:
        target = torch.tensor(cmd, device=device)
    command += torch.clamp(target - command, -accel * dt, accel * dt)
    sent = command.expand(N, 3).clone()
    if heading_hold:
      yaw_ref = yaw_ref + command[2] * dt
      error = torch.atan2(torch.sin(yaw_ref - robot.data.heading_w), torch.cos(yaw_ref - robot.data.heading_w))
      if float(torch.linalg.norm(command[:2]) + command[2].abs()) > spec.COMMAND_DEADBAND:
        sent[:, 2] += torch.clamp(gain * error, -limit, limit)
    term.vel_command_b[:] = sent
    term.vel_command_w[:] = sent

    if k in push_steps:
      vel = robot.data.root_link_vel_w.clone()
      ang = robot.data.heading_w + push_dir
      vel[:, 0] += push_speed * torch.cos(ang)
      vel[:, 1] += push_speed * torch.sin(ang)
      robot.write_root_link_velocity_to_sim(vel)

    action = raw_action = policy(obs["actor"])
    if torque_projection or host_clip:
      target = wanted = torch.clamp(default_pose + action_scale * raw_action, hard[:, 0], hard[:, 1])
      if torque_projection:
        # controller.core._within_torque, batched, on the joint state the policy was shown.
        q_seen = obs["actor"][:, slices["joint_pos"][0]:slices["joint_pos"][1]] + default_pose
        dq_seen = obs["actor"][:, slices["joint_vel"][0]:slices["joint_vel"][1]]
        budget, damping = fractions * rating, kd_host * dq_seen
        lower = torch.maximum(hard[:, 0], q_seen + (damping - budget) / kp_host)
        upper = torch.minimum(hard[:, 1], q_seen + (damping + budget) / kp_host)
        target = torch.where(lower <= upper, torch.minimum(torch.maximum(target, lower), upper), target)
        limited_steps += ((target - wanted).abs().amax(dim=1) > 1e-6).float()
      if host_clip:
        # The kit's limit_torque_target: every joint, profile gains, the host's own fresh state.
        budget, damping = spec.TORQUE_TARGET_FRACTION * rating, kd_host * robot.data.joint_vel
        lower = torch.maximum(hard[:, 0], robot.data.joint_pos + (damping - budget) / kp_host)
        upper = torch.minimum(hard[:, 1], robot.data.joint_pos + (damping + budget) / kp_host)
        target = torch.where(lower <= upper, torch.minimum(torch.maximum(target, lower), upper), target)
      action = (target - default_pose) / action_scale
    obs, _, _, _, _ = env.step(action)
    if torque_projection or host_clip:
      obs["actor"][:, slices["actions"][0]:slices["actions"][1]] = raw_action

    g = robot.data.projected_gravity_b
    tilt = torch.acos(torch.clamp(-g[:, 2], -1.0, 1.0))
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    dq = robot.data.joint_vel
    q = robot.data.joint_pos
    gyro = robot.data.root_link_ang_vel_b
    score = thrash.update(dq, dt)
    spin = gyro.abs().amax(dim=1)

    judged = t >= SETTLE_S
    new_fall = alive & ((tilt > FALL_TILT_RAD) | (z < FALL_HEIGHT_M))
    new_thrash = alive & (thrash.evidence >= THRASH_PERSIST_S) & judged
    new_spin = alive & (spin > BASE_ANGULAR_SPEED_LIMIT) & judged
    fell |= new_fall
    thrash_stop |= new_thrash & ~new_fall
    spin_stop |= new_spin & ~new_fall
    newly = new_fall | new_thrash | new_spin
    fail_time = torch.where(newly, torch.full_like(fail_time, t), fail_time)
    alive &= ~newly

    m = alive.float()
    live = (alive & judged).unsqueeze(1)
    max_torque = torch.where(live, torch.maximum(max_torque, robot.data.qfrc_actuator.abs()), max_torque)
    max_speed = torch.where(live, torch.maximum(max_speed, dq.abs()), max_speed)
    q_lo = torch.where(live, torch.minimum(q_lo, q), q_lo)
    q_hi = torch.where(live, torch.maximum(q_hi, q), q_hi)
    scored = alive & judged
    max_thrash = torch.where(scored, torch.maximum(max_thrash, score), max_thrash)
    max_tilt = torch.where(scored, torch.maximum(max_tilt, tilt), max_tilt)
    max_spin = torch.where(scored, torch.maximum(max_spin, spin), max_spin)
    step_change = (action - prev_action).abs().amax(dim=1) if k > 0 else torch.zeros(N, device=device)
    max_action_step = torch.where(scored, torch.maximum(max_action_step, step_change), max_action_step)
    prev_action = action

    if k % 50 == 0 and not bool(alive.any()):
      break  # every robot is down: nothing left to measure

    v = robot.data.root_link_lin_vel_b
    for i, (a, b, cmd) in enumerate(bounds):
      if max(a + 1.5, SETTLE_S) <= t < b:  # skip the command slew and the gait settling
        c = torch.tensor(cmd, device=device)
        seg_err[i, 0] += torch.linalg.norm(c[:2] - v[:, :2], dim=1) * m
        seg_err[i, 1] += (c[2] - gyro[:, 2]).abs() * m
        seg_cnt[i] += m

  def pct(x: torch.Tensor, q_: float) -> float:
    return float(torch.quantile(x.float(), q_).item()) if x.numel() else float("nan")

  def top(x: torch.Tensor) -> float:
    return float(x.max()) if x.numel() else float("nan")

  survivors = alive
  torque_frac = (max_torque / limit_torque)[survivors]
  speed_frac = (max_speed / limit_speed)[survivors]
  margin = torch.minimum(q_lo - limits[:, 0], limits[:, 1] - q_hi)[survivors]
  names = [n.replace("_joint", "") for n in spec.JOINT_NAMES]

  def worst_joint(per_joint: torch.Tensor, largest: bool) -> tuple[str, float]:
    if per_joint.shape[0] == 0:
      return "", float("nan")
    agg = per_joint.amax(dim=0) if largest else per_joint.amin(dim=0)
    i = int(agg.argmax() if largest else agg.argmin())
    return names[i], float(agg[i])

  segments = []
  for i, (a, b, cmd) in enumerate(bounds):
    c = seg_cnt[i].clamp(min=1.0)
    has = seg_cnt[i] > 0
    if not bool(has.any()):
      continue
    lin, yaw = (seg_err[i, 0] / c)[has], (seg_err[i, 1] / c)[has]
    segments.append({
      "t": [a, b], "command": list(cmd),
      "lin_err_mean": float(lin.mean()), "lin_err_p95": pct(lin, 0.95),
      "yaw_err_mean": float(yaw.mean()), "yaw_err_p95": pct(yaw, 0.95),
    })

  # Where the surviving robots ended up, in the frame each one started in (x forward, y left).
  d = (robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]) - start_xy
  c0, s0 = torch.cos(start_yaw), torch.sin(start_yaw)
  ahead, left = (c0 * d[:, 0] + s0 * d[:, 1])[survivors], (-s0 * d[:, 0] + c0 * d[:, 1])[survivors]
  turned = torch.atan2(torch.sin(robot.data.heading_w - start_yaw), torch.cos(robot.data.heading_w - start_yaw))[survivors]
  end_pose = {
    "ahead_m": {"p05": pct(ahead, 0.05), "p50": pct(ahead, 0.5), "p95": pct(ahead, 0.95)},
    "left_m": {"p05": pct(left, 0.05), "p50": pct(left, 0.5), "p95": pct(left, 0.95),
               "min": float(left.min()) if left.numel() else float("nan"),
               "max": float(left.max()) if left.numel() else float("nan")},
    "heading_rad": {"p05": pct(turned, 0.05), "p50": pct(turned, 0.5), "p95": pct(turned, 0.95)},
  }
  n_fail = int((~alive).sum())
  tj, tv = worst_joint(torque_frac, True)
  sj, sv = worst_joint(speed_frac, True)
  mj, mv = worst_joint(margin, False)
  result = {
    "checkpoint": str(checkpoint),
    "level": level,
    "overrides": {k: list(v) if isinstance(v, tuple) else v for k, v in (overrides or {}).items()},
    "schedule": schedule_name,
    "pushes": bool(pushes),
    "push_speed_mps": push_speed if pushes else None,
    "heading_hold": bool(heading_hold),
    "torque_projection": bool(torque_projection),
    "torque_fractions": ({n.replace("_joint", ""): (None if math.isinf(f) else f) for n, f in
                          zip(spec.JOINT_NAMES, fractions.tolist(), strict=True)} if torque_projection else None),
    "host_clip": bool(host_clip),
    "torque_limited_steps_per_robot": {"p50": pct(limited_steps[survivors], 0.5),
                                       "p99": pct(limited_steps[survivors], 0.99)} if torque_projection else None,
    "end_pose": end_pose,
    "envs": N,
    "seed": seed,
    "seconds": total_s,
    "failures": n_fail,
    "falls": int(fell.sum()),
    "thrash_stops": int(thrash_stop.sum()),
    "base_spin_stops": int(spin_stop.sum()),
    "failure_rate": n_fail / N,
    "failure_times_s": sorted(round(float(x), 2) for x in fail_time[~alive].tolist())[:50],
    "segments": segments,
    "margins": {
      "torque_peak_fraction_of_limit": {"worst": tv, "joint": tj, "p50": pct(torque_frac.amax(dim=1), 0.5),
                                         "p99": pct(torque_frac.amax(dim=1), 0.99)},
      "joint_speed_peak_fraction_of_rating": {"worst": sv, "joint": sj,
                                               "p99": pct(speed_frac.amax(dim=1), 0.99)},
      "joint_limit_margin_rad": {"worst": mv, "joint": mj, "p01": pct(margin.amin(dim=1), 0.01)},
      "thrash_weighted_rms": {"worst": top(max_thrash[survivors]), "p50": pct(max_thrash[survivors], 0.5),
                              "p99": pct(max_thrash[survivors], 0.99), "limit": THRASH_LIMIT},
      "tilt_rad": {"worst": top(max_tilt[survivors]), "p99": pct(max_tilt[survivors], 0.99),
                   "fall_limit": FALL_TILT_RAD},
      "base_angular_speed_rad_s": {"worst": top(max_spin[survivors]), "limit": BASE_ANGULAR_SPEED_LIMIT},
      "action_step_max": {"worst": top(max_action_step[survivors]),
                          "p99": pct(max_action_step[survivors], 0.99)},
      "per_joint_torque_fraction_worst": {
        n: round(float(x), 3) for n, x in zip(
          names, (torque_frac.amax(dim=0) if torque_frac.shape[0] else torch.zeros(len(names))).tolist(),
          strict=True)},
    },
    "eval_s": time.time() - t_start,
  }
  return result


# The hardware bar: what "hardware-qualified in simulation" means for a checkpoint.
# Fixed before the official training run (docs/hardware/DECISIONS.md H14).
BAR = {
  "level": "stress",
  "envs": 2048,
  "seed": 9001,
  "failures_max": 0,  # no fall and no Arena-style stop in any robot
  "walk_lin_err_max": 0.20,  # m/s, mean over the walk segments, under stress noise
  "turn_yaw_err_max": 0.25,  # rad/s, mean over the turn segments
  "stand_lin_err_max": 0.12,  # m/s, mean over the stand segments
}


def bar_verdict(res: dict) -> dict:
  walk = [s["lin_err_mean"] for s in res["segments"] if abs(s["command"][0]) > 0]
  turn = [s["yaw_err_mean"] for s in res["segments"] if abs(s["command"][2]) > 0]
  stand = [s["lin_err_mean"] for s in res["segments"] if not any(s["command"])]
  if not (walk and turn and stand):  # no robot survived long enough to be measured
    return {"passed": False, "checks": {}, "failures": res["failures"], "walk_lin_err": None,
            "turn_yaw_err": None, "stand_lin_err": None}
  checks = {
    "failures": res["failures"] <= BAR["failures_max"],
    "walk": max(walk) <= BAR["walk_lin_err_max"],
    "turn": max(turn) <= BAR["turn_yaw_err_max"],
    "stand": max(stand) <= BAR["stand_lin_err_max"],
  }
  return {
    "passed": all(checks.values()), "checks": checks, "failures": res["failures"],
    "walk_lin_err": max(walk), "turn_yaw_err": max(turn), "stand_lin_err": max(stand),
  }


def scan(run_dir: Path, every: int = 1, device: str = "cuda:0", start: int = 0) -> dict:
  """Time-to-hardware-bar for a training run: judge its wall-clock checkpoints in order."""
  rows = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines()]
  schedule = controller_schedule("run1")
  env, total_s = make_eval_env(BAR["level"], BAR["envs"], BAR["seed"], device, 5.0, schedule)
  out, first = [], None
  try:
    for row in rows:
      if row["k"] < start or (row["k"] - start) % every:
        continue
      res = evaluate(env, total_s, schedule, run_dir / row["path"], level=BAR["level"],
                     seed=BAR["seed"], device=device, pushes=False, push_speed=0.0,
                     schedule_name="run1", tail_s=5.0, overrides=None)
      verdict = bar_verdict(res)
      entry = {"k": row["k"], "iteration": row["iteration"], "t_wall_s": row["t_wall_s"],
               "t_train_s": row["t_train_s"], **verdict,
               "thrash_worst": res["margins"]["thrash_weighted_rms"]["worst"]}
      out.append(entry)
      print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in entry.items()
                        if k != "checks"}), flush=True)
      if verdict["passed"] and first is None:
        first = entry
  finally:
    env.close()
  result = {"bar": BAR, "run": str(run_dir), "every": every, "first_pass": first, "checkpoints": out}
  (run_dir / "hw_bar_scan.json").write_text(json.dumps(result, indent=1) + "\n")
  return result


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--checkpoint", type=Path, default=None)
  ap.add_argument("--scan", type=Path, default=None, metavar="RUN_DIR",
                  help="judge a run's checkpoints against the hardware bar, in order")
  ap.add_argument("--every", type=int, default=1, help="with --scan: judge every Nth checkpoint")
  ap.add_argument("--start", type=int, default=0, help="with --scan: first checkpoint index")
  ap.add_argument("--out", type=Path, default=None)
  ap.add_argument("--level", default="stress", choices=("train", "stress", "nominal"))
  ap.add_argument("--envs", type=int, default=2048)
  ap.add_argument("--seed", type=int, default=9001)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--pushes", action="store_true")
  ap.add_argument("--heading-hold", action="store_true",
                  help="add the deployed controller's heading correction to the yaw-rate command")
  ap.add_argument("--torque-projection", action="store_true",
                  help="limit each joint target to the deployed controller's torque budget")
  ap.add_argument("--torque-fractions", default=None, metavar="TEXT",
                  help='sensitivity: other controller fractions, e.g. "default=0.9,ankle_pitch=0.8" (0 = no limit)')
  ap.add_argument("--host-clip", action="store_true",
                  help="then project every target to 90%% of its rating, as Arena's host does")
  ap.add_argument("--as-deployed", action="store_true", help="all three of the above")
  ap.add_argument("--push-speed", type=float, default=0.5)
  ap.add_argument("--schedule", default="run1")
  ap.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE",
                  help="override one randomization range of the level, e.g. obs_lag_steps=(0,0)")
  args = ap.parse_args()
  import ast

  if args.scan is not None:
    result = scan(args.scan, args.every, args.device, args.start)
    first = result["first_pass"]
    print("first passing checkpoint:", None if first is None else
          {k: first[k] for k in ("k", "iteration", "t_wall_s", "t_train_s")})
    return
  if args.checkpoint is None:
    ap.error("--checkpoint or --scan is required")
  overrides = {k: ast.literal_eval(v) for k, v in (item.split("=", 1) for item in args.set)}
  heading_hold = args.heading_hold or args.as_deployed
  torque_projection = args.torque_projection or args.as_deployed
  host_clip = args.host_clip or args.as_deployed
  res = run(args.checkpoint, args.level, args.envs, args.seed, args.device, args.pushes,
            args.push_speed, args.schedule, overrides=overrides, heading_hold=heading_hold,
            torque_projection=torque_projection, host_clip=host_clip, torque_fractions=args.torque_fractions)
  brief = {k: res[k] for k in ("level", "pushes", "heading_hold", "torque_projection", "host_clip", "envs", "failures", "falls",
                                "thrash_stops", "base_spin_stops", "eval_s", "end_pose",
                                "torque_limited_steps_per_robot")}
  brief["segments"] = [(s["command"], round(s["lin_err_mean"], 3), round(s["yaw_err_mean"], 3))
                       for s in res["segments"]]
  brief["margins"] = {k: (round(v["worst"], 3), v.get("joint")) for k, v in res["margins"].items()
                      if isinstance(v, dict) and "worst" in v}
  print(json.dumps(brief, indent=1))
  plain = not args.pushes and not overrides and not heading_hold and not torque_projection and not host_clip
  brief["bar"] = bar_verdict(res) if plain and args.level == BAR["level"] else None
  print(json.dumps({"bar": brief["bar"]}))
  if args.out:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
  main()
