# Hardware track: RL-D2 on a real Unitree G1

Goal: the policy this repo trains in minutes walks on a real 29-DoF G1 EDU, run
by HIM Robotics through their Arena platform, on the first attempt: stand 10 s,
walk forward at 0.3 and 0.5 m/s, turn slowly in place, no falls, no safety
stops, clean logs back.

This page is the map. It separates what existed before from what is new, and
points at the evidence.

| if you want | read |
|---|---|
| the result, numbers and exact commands for hardware run 1 | [`runs/hw-01/README.md`](../../runs/hw-01/README.md) |
| what to send HIM (test plan, video and log requests, questions) | [`runs/hw-01/WRITEUP.md`](../../runs/hw-01/WRITEUP.md) |
| why each design choice was made | [`DECISIONS.md`](DECISIONS.md) |
| what could still go wrong on the robot | [`RISKS.md`](RISKS.md) |
| how to rebuild, retest and resubmit | [`RUNBOOK.md`](RUNBOOK.md) |

## Before: the v1 speedrun (tag `v1-speedrun`, branch `main`)

A benchmark and a record. Nothing below was changed by the hardware work, and
`git checkout v1-speedrun` reproduces it exactly.

* **Task:** mjlab 1.6.0's stock `Mjlab-Velocity-Flat-Unitree-G1`, unmodified.
* **Result:** time to a frozen robust-walking bar on one RTX 4090, stock 13.26 min →
  Track A 4.69 min (2.83×), 5 seeds, cold start.
* **How:** the whole rollout and the PPO update each replayed as one CUDA graph
  (`src/rl_d2/systems`), plus KL 0.02, symmetry, 8 epochs, bf16, yaw weight 4.
* **Where:** `src/rl_d2/{train,systems,eval}`, `bar/`, `results/`, `scripts/`,
  `README.md`, `RULES.md`, `DECISIONS.md` (D1–D13), `LEDGER.md`.

Why that policy cannot go on a robot as it is:

| v1 policy | what the robot behind Arena needs |
|---|---|
| observes base linear velocity | joints and IMU only |
| gains 40–99 N m/rad (mjlab defaults) | Arena applies its own: hip 150, knee 200, ankle 40, others 60 |
| no notion of a host that balances the robot first and then hands over | a controller that arms only a standing robot and takes over from the host's crouch without a jolt |
| randomizes friction, CoM, encoder bias | also gains, motor strength, joint friction and inertia, latency, mass |
| a network file | a linux/arm64 container speaking Arena's ROS 2 safety interface |

## New: the hardware track (branch `hardware`)

| path | what it is |
|---|---|
| `src/rl_d2/hw/spec.py` | Single source of truth: joint order, default pose, host gains, torque and position limits, action scale, observation layout |
| `src/rl_d2/hw/env_cfg.py` | The hardware-matched task and its randomization levels: training (`train_v3`), judging (`stress`, wider than training) and `nominal` |
| `src/rl_d2/hw/mdp.py` | Gait clock, gait and stand rewards (ported from unitree_rl_mjlab), deadbanded command |
| `src/rl_d2/hw/recipes.py` | `hw_v3` (CUDA-graph runner), the submitted recipe, and `hw_v3_stock`; `hw_v1` and `hw_v2` are the two earlier official runs, kept as commits |
| `src/rl_d2/hw/stress_eval.py` | Judge: run-1 schedule on thousands of robots under harder randomization; the hardware bar; time-to-bar scan |
| `src/rl_d2/hw/bundle.py`, `export.py` | Checkpoint → `policy.npz` + `policy.json` (NumPy only) |
| `deploy/arena/controller/` | The controller that runs on the robot: ROS-free core plus the ROS 2 Foxy node |
| `deploy/arena/Dockerfile`, `build.sh`, `entrypoint.sh`, `selftest.py` | The linux/arm64 image, with a build-time self-test |
| `deploy/arena/fetch_kit.sh`, `run_sim.sh` | Fetch Arena's builder kit by URL and hash; run its simulator unmodified (locally, and in CI on arm64 Linux) |
| `deploy/arena/harness/kit_harness.py`, `run_matrix.sh` | The kit's plant, checker and motor gate in-process, for seeded testing and margins; the fixed matrix of cases run for every submission |
| `deploy/arena/tools/render_trace.py`, `tools/summarize_run.py`, `package.sh` | Trace → MP4; every number of a run from its artifacts; assemble the upload ZIP |
| `deploy/arena/bundle/` | The policy that is in the submitted image |
| `tests/test_hw_*.py` | Spec vs kit, controller behaviour, training env vs controller parity, mjlab G1 vs kit G1 |
| `runs/hw-01/` | Everything about hardware run 1: image identity, simulator outputs, video, evaluations, write-up |
| `docs/hardware/` | This page, decisions, risks, runbook |

**v1 files touched** (six, all additive; the v1 recipes behave exactly as before):

| file | change |
|---|---|
| `src/rl_d2/train/recipes.py` | `get_recipe` imports `rl_d2.hw.recipes` when asked for an `hw_` recipe (3 lines) |
| `src/rl_d2/systems/symmetry.py` | one mirror rule for the gait-clock observation (3 lines) |
| `.gitignore` | `runs/hw-01/` is tracked; the kit, its venv, image archives and simulator traces are ignored |
| `.github/workflows/ci.yml` | the test job sets `MUJOCO_GL=disable`, so the hardware parity tests run on a headless runner (4 lines) |
| `README.md`, `ATTRIBUTION.md` | a pointer to this page; credits for the hardware track's sources |

New beside them: `.github/workflows/arena-sim.yml`, which runs Arena's own
simulator against the image on a native arm64 Linux runner.

## How the pieces fit

```
train (RTX 4090)                 judge                         package and check                 robot
rl_d2.hw.recipes: hw_v3  ─▶  rl_d2.hw.stress_eval   ─▶  rl_d2.hw.export ─▶ deploy/arena/bundle
4096 robots, CUDA graphs      2048 robots, stress DR         deploy/arena/build.sh ─▶ submission.tar (arm64)
30 s wall-clock checkpoints   falls and Arena stops counted  run_matrix.sh: seeded, in-process
                                                             run_sim.sh: the kit's own sim.sh    ─▶  HIM Arena runner
```

One spec drives all four stages, and the tests fail if any two of them disagree
about the robot.

## How the work went (three official training runs, one submission)

| run | what changed | what it showed | kept as |
|---|---|---|---|
| `hw_v1` seed 0 | first hardware-matched recipe | Walks in Arena's plant. Rare stops under stress traced to foot friction near 2.0, the kit's own value (H15). | commit `dc76c3c`, `runs/hw-01/training/hw_v1_s0/` |
| `hw_v2` seed 0 | foot friction 0.25–2.6 in training | Friction corner fixed, but 4 of 48 perturbed takeovers from the host failed: the policy's default pose was far from the host's handoff stance (H16). | commit `31238b0`, `runs/hw-01/training/hw_v2_s0/` |
| `hw_v3` seed 0 | default pose = the host's stance; then, in the controller only: it owns the arms for 4 s after handoff (H17), holds heading (H19) and keeps every joint's torque request inside the joint's rating (H21, H22) | **Submitted.** Final checkpoint of a 30-minute run (H18). | `runs/hw-01/` |

## Status

The done-when list from the brief, with where the evidence is, lives at the top of
[`runs/hw-01/README.md`](../../runs/hw-01/README.md).
