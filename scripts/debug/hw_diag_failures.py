"""Which stress-randomized robots trip a stop, and what is special about them?

Re-runs the stress evaluation for one checkpoint, records per-robot failure type/time and
the peak base angular speed per axis, and compares each failed robot's sampled physical
parameters with the population.
"""
import sys
from pathlib import Path

import torch

from rl_d2 import policy as policy_io
from rl_d2.hw import spec
from rl_d2.hw import stress_eval as se

ck, seed, n = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
schedule = se.controller_schedule("run1")
env, total_s = se.make_eval_env("stress", n, seed, "cuda:0", 5.0, schedule)
robot = env.scene["robot"]; term = env.command_manager.get_term("twist")
m = env.sim.model
# per-env sampled parameters
ctrl = robot.indexing.ctrl_ids
kp = m.actuator_gainprm[:, ctrl, 0]; kd = -m.actuator_biasprm[:, ctrl, 2]
dev = kp.device
kp0 = torch.tensor(spec.HOST_KP, device=dev); kd0 = torch.tensor(spec.HOST_KD, device=dev)
# ctrl order may differ from joint order: use ratios to nominal by matching sorted unique? use per-actuator default
kp_def = env.sim.get_default_field("actuator_gainprm")[ctrl, 0]; kd_def = -env.sim.get_default_field("actuator_biasprm")[ctrl, 2]
feat = {
  "kp_scale_mean": (kp / kp_def).mean(1), "kp_scale_min": (kp / kp_def).amin(1),
  "kd_scale_mean": (kd / kd_def).mean(1), "kd_scale_min": (kd / kd_def).amin(1),
}
dofs = robot.indexing.joint_v_adr
feat["armature_mean"] = m.dof_armature[:, dofs].mean(1); feat["armature_min"] = m.dof_armature[:, dofs].amin(1)
feat["frictionloss_mean"] = m.dof_frictionloss[:, dofs].mean(1); feat["damping_mean"] = m.dof_damping[:, dofs].mean(1)
feat["effort_scale_min"] = (m.actuator_forcerange[:, ctrl, 1] / env.sim.get_default_field("actuator_forcerange")[ctrl, 1]).amin(1)
gid = robot.indexing.geom_ids
fr = m.geom_friction[:, gid, 0]
feat["foot_friction"] = fr.amax(1) if fr.ndim > 1 else fr
torso = [i for i, b in enumerate(robot.body_names) if b == "torso_link"][0]
bid = robot.indexing.body_ids[torso]
feat["torso_mass_scale"] = m.body_mass[:, bid] / env.sim.get_default_field("body_mass")[bid]

policy = policy_io.load(ck).to_torch("cuda:0")
env.seed(seed); obs, _ = env.reset()
dt = env.step_dt; steps = int(round(total_s / dt))
bounds, t0 = [], 0.0
for s_, vx, vy, wz in schedule:
    bounds.append((t0, t0 + s_, (vx, vy, wz))); t0 += s_
command = torch.zeros(3, device="cuda:0"); accel = torch.tensor(se.CMD_ACCEL, device="cuda:0")
alive = torch.ones(n, dtype=torch.bool, device="cuda:0")
ftype = torch.zeros(n, dtype=torch.long, device="cuda:0"); ftime = torch.zeros(n, device="cuda:0")
fgyro = torch.zeros(n, 3, device="cuda:0"); peak = torch.zeros(n, 3, device="cuda:0")
thr = se.Thrash.create(n, "cuda:0")
with torch.no_grad():
  for k in range(steps):
    t = k * dt
    target = torch.zeros(3, device="cuda:0")
    for a, b, c in bounds:
        if a <= t < b: target = torch.tensor(c, device="cuda:0")
    command += torch.clamp(target - command, -accel * dt, accel * dt)
    term.vel_command_b[:] = command; term.vel_command_w[:] = command
    obs, *_ = env.step(policy(obs["actor"]))
    g = robot.data.projected_gravity_b; tilt = torch.acos(torch.clamp(-g[:, 2], -1, 1))
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    gyro = robot.data.root_link_ang_vel_b; thr.update(robot.data.joint_vel, dt)
    judged = t >= se.SETTLE_S
    fall = alive & ((tilt > 1.0) | (z < 0.28)); th = alive & (thr.evidence >= 0.5) & judged & ~fall
    spin = alive & (gyro.abs().amax(1) > 6.0) & judged & ~fall & ~th
    new = fall | th | spin
    ftype = torch.where(fall, 1, torch.where(th, 2, torch.where(spin, 3, ftype)))
    ftime = torch.where(new, torch.full_like(ftime, t), ftime); fgyro = torch.where(new.unsqueeze(1), gyro, fgyro)
    if judged: peak = torch.where(alive.unsqueeze(1), torch.maximum(peak, gyro.abs()), peak)
    alive &= ~new
bad = (~alive).nonzero().flatten().tolist()
names = {1: "fall", 2: "thrash", 3: "spin"}
print("failures", len(bad), "of", n)
pop = {k: (float(v.float().mean()), float(v.float().quantile(0.05)), float(v.float().quantile(0.95))) for k, v in feat.items()}
print("population mean / p05 / p95:"); [print("  %-18s %.3f  %.3f  %.3f" % (k, *v)) for k, v in pop.items()]
for i in bad:
    cmd_t = [c for a, b, c in bounds if a <= float(ftime[i]) < b]
    print("env", i, names[int(ftype[i])], "t=%.2f" % float(ftime[i]), "cmd", cmd_t[0] if cmd_t else (0, 0, 0), "gyro", [round(float(x), 2) for x in fgyro[i]],
          {k: round(float(v[i]), 3) for k, v in feat.items()})
print("peak |gyro| per axis over survivors: p50", [round(float(x), 2) for x in peak[alive].quantile(0.5, dim=0)], "p99.9", [round(float(x), 2) for x in peak[alive].quantile(0.999, dim=0)], "max", [round(float(x), 2) for x in peak[alive].amax(0)])
