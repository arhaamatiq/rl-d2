# Hardware: a walking policy for the Unitree G1 behind HIM Arena

**Status: qualified in simulation, not yet run on a robot.** Release
[`hw-01`](https://github.com/arhaamatiq/rl-d2/releases/tag/hw-01) is the controller
image prepared for the first physical test.

The target is a 29-DoF G1 EDU operated by HIM Robotics through their Arena platform. The
first test is deliberately modest: stand for 10 s, walk forward at 0.3 and then 0.5 m/s,
turn in place and back, with no fall and no safety stop.

## Results in simulation

| check | result |
|---|---|
| Arena's own simulator (`sim.sh` from builder kit `e93c492-v1`, unmodified, native arm64 Linux) | 5 of 5 runs complete with no warnings, for the release archive as hosted (downloaded and sha256-checked by CI), for the same archive on the build machine, and for a CI rebuild of the commit |
| Arena's plant, checker and motor gate driven in-process, 608 perturbed sessions | 608 pass. No command asks any joint for more than its torque rating |
| The same with 1 or 2 extra control steps of latency, 384 sessions | 383 pass. 118 sessions contain a command over a rating |
| GPU stress evaluation (mjlab), randomization wider than training | 86 failures among 81,920 simulated robot instances (0.10%): 43 falls, 43 motion stops |
| The same at the training randomization | 0 of 8,192 |
| Policy inference inside the arm64 container | 0.24 ms per step, 0.34 ms per control tick (deadline 200 ms) |
| Training | 30 minutes on one RTX 4090; a checkpoint first passed the qualification threshold at 6.9 minutes |

Per-cohort tables, margins and the exact builds behind each row are in
[`runs/hw-01`](../../runs/hw-01/README.md).

## Why the benchmark policy could not be deployed

The policy from the training benchmark (branch `main`, tag `v1-speedrun`) is the wrong
shape for this robot in five ways.

| benchmark policy | what the robot behind Arena needs |
|---|---|
| observes base linear velocity | joint encoders and IMU only |
| gains 40–99 N m/rad (mjlab defaults) | Arena applies its own: hip 150, knee 200, ankle 40, others 60 |
| starts from its own default pose | takes over from the host's balance controller, mid-crouch, without a jolt |
| randomizes friction, CoM, encoder bias | also gains, motor strength, joint friction and inertia, latency, mass |
| a network file | a linux/arm64 container speaking Arena's ROS 2 safety interface |

So this branch defines a hardware-matched task, retrains on it with the same CUDA-graph
PPO trainer, and adds a controller and a test harness. The benchmark code is unchanged
apart from a recipe lookup hook and one mirror rule for the gait-clock observation;
`git checkout v1-speedrun` still reproduces the benchmark exactly.

## Pipeline

```
train (RTX 4090)                 evaluate                      package and check                 robot
rl_d2.hw.recipes: hw_v3  ─▶  rl_d2.hw.stress_eval   ─▶  rl_d2.hw.export ─▶ deploy/arena/bundle
4096 robots, CUDA graphs      2048 robots, stress DR         deploy/arena/build.sh ─▶ submission.tar (arm64)
30 s wall-clock checkpoints   falls and Arena stops counted  run_matrix.sh: seeded, in-process
                                                             run_sim.sh: the kit's own sim.sh    ─▶  HIM Arena runner
```

One spec file (`src/rl_d2/hw/spec.py`: joint order, default pose, host gains, torque and
position limits, action scale, observation layout) drives all four stages. The tests
fail if the training environment, the controller and the kit disagree about the robot.

## What the controller does

The policy is a 98→512→256→128→29 MLP evaluated in NumPy. Around it:

* **Arming gate.** Nothing is sent until the pelvis has been within 20° of upright, the
  base nearly still and the legs in a standing configuration for 0.3 s. A seated or
  fallen robot is left under the host's damping.
* **Handoff.** From arming on, the policy runs with a zero velocity command, so the
  host's blend goes from its stand into the policy's stand. The command schedule starts
  when the host reports `control_ready`.
* **Arms.** The controller moves the arms from wherever the host held them to the
  policy's arm pose over 4 s, and shows the policy default arm angles meanwhile.
* **Heading hold.** The IMU yaw at handoff plus the integral of the scheduled yaw rate is
  the heading reference; the error feeds the yaw-rate command at 1.0/s, limited to
  ±0.3 rad/s. Position is not controlled.
* **Torque budget.** Arena's host applies its own gains, so a position target is a torque
  request. Every target is projected so that its PD demand stays within the joint's
  rating (80% of it for ankle pitch), from the joint state the controller last saw.
* **Safe hold.** A tilt past 0.8 rad or a non-finite input latches a damping-only mode
  for the rest of the session. The controller does not try to recover a fall.

The core is ROS-free (`deploy/arena/controller/core.py`), so the same code runs in the
ROS 2 Foxy node, in unit tests and in the in-process test harness.

## Three training iterations

Each is one 30-minute run on one RTX 4090, kept as a commit with its records.

| recipe | change | what testing showed |
|---|---|---|
| `hw_v1` | first hardware-matched recipe | Walks in Arena's plant. Rare failures under stress traced to foot friction near 2.0, which is the kit's own value. |
| `hw_v2` | foot friction 0.25–2.6 in training | Friction case fixed, but 4 of 48 perturbed takeovers from the host failed: the policy's default pose was far from the host's handoff stance. |
| `hw_v3` | default pose set to the host's stance | Released. The remaining issues were handled in the controller, without retraining: arm handling at takeover, heading hold, torque budget. |

The reasoning and the measurements behind each step are in
[`design-notes.md`](design-notes.md) (H15–H22).

## Not yet validated

Everything above is simulation. The assumptions that most need an answer from HIM or
from the robot before or during the first test:

* the gains on the real robot (the kit's profile is marked uncalibrated),
* IMU frame and sign conventions,
* whether the hardware state feed carries `control_ready`. If the field never appears,
  the controller starts its schedule 8 s after arming. That fallback is untested against
  the real interface and should be confirmed or removed before the run,
* total sensor-to-motor latency, which directly erodes the torque budget,
* whether the hardware checker stops on a command that exceeds a torque rating.

[`limitations.md`](limitations.md) covers each of these, the known limits of the policy
and the limits of the evidence.

## Layout

| path | contents |
|---|---|
| `src/rl_d2/hw/spec.py` | the robot as Arena presents it: joints, gains, limits, observation layout |
| `src/rl_d2/hw/env_cfg.py`, `mdp.py` | hardware-matched task; training, stress and nominal randomization levels; gait-clock terms ported from unitree_rl_mjlab |
| `src/rl_d2/hw/recipes.py` | `hw_v3` (released), `hw_v1`, `hw_v2` |
| `src/rl_d2/hw/stress_eval.py` | GPU stress evaluator, qualification threshold, checkpoint scan |
| `src/rl_d2/hw/bundle.py`, `export.py` | checkpoint → `policy.npz` + `policy.json` (NumPy only) |
| `deploy/arena/controller/` | ROS-free controller core and the ROS 2 Foxy node |
| `deploy/arena/Dockerfile`, `build.sh`, `selftest.py` | linux/arm64 image with a build-time self-test |
| `deploy/arena/run_sim.sh` | runs the kit's `sim.sh` unmodified, locally and in CI |
| `deploy/arena/harness/`, `run_matrix.sh` | the kit's plant, checker and motor gate in-process, for seeded tests and margins |
| `deploy/arena/tools/` | trace → MP4; run summary generated from artifacts |
| `tests/test_hw_*.py` | spec vs kit, controller behaviour, training-environment vs controller parity |
| `runs/hw-01/` | the release build: identity, simulator outputs, evaluations, video |

## Documents

| | |
|---|---|
| [`runs/hw-01/README.md`](../../runs/hw-01/README.md) | results for the release build |
| [`runs/hw-01/experiment-protocol.md`](../../runs/hw-01/experiment-protocol.md) | plan for the first physical test: schedule, space, logging, success criteria |
| [`design-notes.md`](design-notes.md) | design decisions H1–H22 with the measurements behind them, including what was tried and dropped |
| [`limitations.md`](limitations.md) | unverified assumptions, known limits, limits of the evidence |
| [`reproduction.md`](reproduction.md) | retrain, evaluate, build and test, command by command |
