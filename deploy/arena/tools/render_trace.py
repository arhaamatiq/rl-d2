"""Render a simulation trace to MP4: side view and front view, 1 m floor marks.

Reads the ``trace.npz`` the builder kit writes for every run (``time``, ``qpos``) or
the one ``kit_harness.py --save-trace`` writes, rebuilds the kit's own scene (its G1
on a flat floor) for drawing, and plays the recorded joint and base positions back.
Nothing is re-simulated: every frame is the pose the checker's plant was in.

  deploy/arena/.venv-kit/bin/python deploy/arena/tools/render_trace.py \
      --kit deploy/arena/.kit/g1-builder-kit --trace <dir>/trace.npz --out run.mp4

Needs mujoco, imageio, imageio-ffmpeg and pillow (all in deploy/arena/.venv-kit).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCENE = """<mujoco model="rld2_trace_view">
  <include file="g1_robot.xml"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="{w}" offheight="{h}"/>
    <headlight ambient="0.35 0.35 0.35" diffuse="0.5 0.5 0.5" specular="0.05 0.05 0.05"/>
    <quality shadowsize="4096"/>
    <map znear="0.05"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.93 0.95 0.97" rgb2="0.80 0.84 0.88" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.72 0.74 0.76" rgb2="0.62 0.64 0.66" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0.05"/>
  </asset>
  <worldbody>
    <geom name="safety_floor" type="plane" size="0 0 0.05" friction="1.15" material="grid"/>
    {marks}
  </worldbody>
</mujoco>
"""


def build_model(kit: Path, width: int, height: int) -> mujoco.MjModel:
  robot_dir = kit / "packages/policy_safety/src/policy_safety/robots/g1"
  marks = []
  for x in range(-2, 9):  # a thin dark line across the path every metre, thicker at 0
    half = 0.012 if x else 0.02
    marks.append(
      f'<geom type="box" pos="{x} 0 0.0005" size="{half} 1.5 0.0005" rgba="0.15 0.2 0.3 1" contype="0" conaffinity="0"/>'
    )
  xml = SCENE.format(w=width, h=height, marks="\n    ".join(marks))
  with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", prefix=".rld2_view_", dir=robot_dir) as f:
    f.write(xml)
    f.flush()
    return mujoco.MjModel.from_xml_path(f.name)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("--kit", type=Path, required=True)
  ap.add_argument("--trace", type=Path, required=True)
  ap.add_argument("--out", type=Path, required=True)
  ap.add_argument("--fps", type=int, default=25)
  ap.add_argument("--width", type=int, default=640, help="per view")
  ap.add_argument("--height", type=int, default=480)
  ap.add_argument("--title", default="")
  ap.add_argument("--report", type=Path, default=None, help="report.json, for the handoff time")
  args = ap.parse_args()

  trace = np.load(args.trace, allow_pickle=False)
  time, qpos = trace["time"], trace["qpos"]
  command = trace["command"] if "command" in trace.files else None
  handoff = None
  if args.report and args.report.exists():
    handoff = json.loads(args.report.read_text()).get("policy_handoff_at_secs")

  model = build_model(args.kit.resolve(), args.width, args.height)
  data = mujoco.MjData(model)
  if qpos.shape[1] != model.nq:
    raise SystemExit(f"trace has {qpos.shape[1]} coordinates, the kit's robot has {model.nq}")
  renderer = mujoco.Renderer(model, height=args.height, width=args.width)
  pelvis = model.body("pelvis").id
  side, front = mujoco.MjvCamera(), mujoco.MjvCamera()
  for cam in (side, front):
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation = 3.4, -8.0
  look = None
  # The kit's trace is not evenly spaced (after a stop it advances one physics step
  # per tick), so frames are picked by time, not by index.
  clock = np.maximum.accumulate(time)
  picks = np.searchsorted(clock, np.arange(0.0, float(clock[-1]), 1.0 / args.fps))
  picks = np.clip(picks, 0, len(time) - 1)
  args.out.parent.mkdir(parents=True, exist_ok=True)
  writer = imageio.get_writer(str(args.out), fps=args.fps, codec="libx264", quality=7,
                              macro_block_size=1, pixelformat="yuv420p")
  frames = 0
  font = ImageFont.load_default(size=15)
  bar = 26
  for i in picks:
    data.qpos[:] = qpos[i]
    mujoco.mj_forward(model, data)
    p = data.xpos[pelvis].copy()
    target = np.array([p[0], p[1], 0.75])
    look = target if look is None else 0.9 * look + 0.1 * target  # smooth follow, fixed height
    yaw = 0.0  # world-fixed view directions: side looks along -y, front looks along -x
    side.lookat[:], side.azimuth = look, 90.0 + yaw
    front.lookat[:], front.azimuth = look, 180.0 + yaw
    views = []
    for cam in (side, front):
      renderer.update_scene(data, camera=cam)
      views.append(renderer.render())
    image = Image.fromarray(np.concatenate(views, axis=1))
    draw = ImageDraw.Draw(image)
    t = float(time[i])
    line = f"t = {t:5.1f} s   x = {p[0]:+.2f} m   pelvis z = {p[2]:.2f} m"
    if handoff is not None:
      line += "   host startup" if t < handoff else f"   policy in control (+{t - handoff:4.1f} s)"
    if command is not None:
      c = command[i]
      line += f"   command vx {c[0]:+.2f} m/s  wz {c[2]:+.2f} rad/s"
    draw.rectangle([0, 0, image.width, bar], fill=(255, 255, 255))
    draw.text((8, 4), line, fill=(20, 30, 50), font=font)
    draw.text((8, args.height - 24), "side view", fill=(20, 30, 50), font=font)
    draw.text((args.width + 8, args.height - 24), "front view", fill=(20, 30, 50), font=font)
    if args.title:
      width = draw.textlength(args.title, font=font)
      draw.text((image.width - 8 - width, 4), args.title, fill=(20, 30, 50), font=font)
    writer.append_data(np.asarray(image))
    frames += 1
  writer.close()
  print(json.dumps({"out": str(args.out), "frames": frames, "seconds": float(time[-1]),
                    "bytes": args.out.stat().st_size}))


if __name__ == "__main__":
  main()
