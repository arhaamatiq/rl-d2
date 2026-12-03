# RL-D2 on HIM's G1: test request for hardware run 1

Draft for Ethan Aldrich, HIM Robotics. Numbers marked (sim) are from simulation
only; nothing here has touched a robot.

## What this is

RL-D2 is a PPO training speedrun for G1 locomotion (mjlab on MuJoCo Warp,
rsl_rl with the rollout and update captured as CUDA graphs:
<https://github.com/leggedrobotics/rsl_rl/pull/307>). The policy in this
submission was trained from scratch in **30 minutes on one RTX 4090**, cold
start included (a checkpoint of the same run first met our simulation bar after
6.9 minutes), and has never run on hardware. The question for this run is the
simplest one: does a policy trained that fast stand and walk on your robot.

Repository and branch: <https://github.com/arhaamatiq/rl-d2/tree/hardware>.
Everything about this submission is under `runs/hw-01/`.

## What the container does

* One linux/arm64 image, one entrypoint, built from your kit's template
  (`ros:foxy-ros-base`, your `him_safety_interfaces`). Python 3.8 and NumPy only;
  the policy is a 98→512→256→128→29 MLP evaluated in NumPy (0.24 ms per step
  inside the container, 0.34 ms for the whole control tick, against your 200 ms
  deadline). Nothing is installed or downloaded at start.
* Reads `/safety/policy_observation`, `/safety/policy_state` and `/safety/abort`.
  Uses only `q`, `dq`, `quat`, `gyro` and the startup flags from the state.
  Required sensors: joint state and IMU. No camera, lidar or base state.
* Arms once through `/safety/checker/arm`, then publishes all 29 slots of
  `JointCommand` on `/safety/precheck` with the checker's session and observation
  ids and an increasing sequence: position targets, zero velocity and torque
  targets, and your profile's gains. Never touches `rt/lowcmd`, `rt/arm_sdk` or
  the safety stops. Stops publishing on any abort.
* **It only arms a robot that is standing.** Until the pelvis has been within 20°
  of upright, nearly still, with the legs in a standing configuration for 0.3 s,
  it sends nothing and logs why.
* After arming it runs the policy with a zero velocity command, so your startup
  blend goes from your stand into the policy's stand. When the state reports
  `control_ready` the schedule below starts. Arm targets follow the measured arm
  angles until then; over the next 4 s the controller moves the arms slowly to
  the policy's arm pose (shoulder pitch 0.2, roll ±0.2, elbow 0.6 rad).
* **Heading hold.** The schedule commands speeds. So that the robot walks a
  straight line instead of wherever small sensor offsets take it, the controller
  remembers the IMU yaw at handoff and, while the robot is told to move, adds
  `1.0/s × heading error` (at most ±0.3 rad/s) to the yaw-rate command. This is
  the heading mode the policy was trained with. It uses only `quat`. If the yaw
  ever jumps by more than 0.5 rad in one step the hold turns itself off, and
  `RLD2_HEADING_HOLD=0` disables it.
* **Torque budget.** Your host applies its own gains, so a position target is a
  torque request. The policy was trained with motor torque capped and asks for
  more than a joint's rating at times: the ankles when stopping, a knee in a
  hard recovery. Before sending, every joint target is pulled into the range
  whose PD demand, `kp × (target − q) − kd × dq` with your profile's gains, is at
  most the joint's `max_torque_nm`, and for ankle pitch at most 80% of it. This
  is your `limit_torque_target` rule applied one step earlier, so that a
  command does not reach your checker asking for more than a rating
  (question 7).
* If the pelvis tilts past 0.8 rad, or any input is non-finite, it switches for
  the rest of the session to targets that follow the measured joints with zero
  target velocity (damping only under your gains). It does not try to recover.

## Test plan

One session is the schedule below, 37 s after handoff, then standing until you
stop it. Three sessions, please, with the robot returned to the start mark
between them.

| after handoff | command | expected (simulation, your plant) |
|---|---|---|
| 0 – 10 s | stand | stays within 9 cm of the start if the arms start in the kit's pose (see question 5) |
| 10 – 15 s | forward 0.3 m/s | about 1.4 m (walks about 13% faster than commanded) |
| 15 – 19 s | forward 0.5 m/s | about 2.1 m more, 3.0 to 4.0 m from the start in total |
| 19 – 22 s | stand | stops within about 0.4 m |
| 22 – 28 s | turn left 0.4 rad/s in place | 138°, creeping forward about 0.4 m while it turns |
| 28 – 31 s | stand | |
| 31 – 37 s | turn right 0.4 rad/s in place | back to the starting heading within about 6° |
| 37 s on | stand | until stopped |

Command changes are ramped at 0.6 m/s² and 1.2 rad/s². Heading is held by the
controller; position is not (there is no position estimate), so the path drifts
sideways. In your simulator with sensor and plant offsets and nobody pushing
(128 sessions), the robot ended 3.3 to 5.0 m ahead of the start mark (furthest
5.5 m) and between 0.4 m right and 1.8 m left of the line it started on; the
unperturbed run ends 4.27 m ahead and 0.63 m left. Our wider GPU randomization
puts 90% of robots within 1.7 m of the line.

**Space needed: a clear, flat, hard, dry area about 7 m long and 4 m wide**,
start mark on the centre line 1 m from one end, nothing downrange. A gantry or a
spotter with the stop for the first session would be welcome; nobody should push
the robot.

If the space is smaller, the same image runs shorter schedules, selected with
the environment variable `RLD2_SCHEDULE` (or `G1_TASK_COMMAND`, which your
compose file already passes through):

| schedule | what it does | space |
|---|---|---|
| `stand` | stand only | 2 m × 2 m |
| `walk_short` | stand 10 s, then 0.3 m/s for 4 s: about 1.2 m | 3 m × 2 m |
| `turn_only` | stand, turn left 138°, stand, turn back | 2 m × 2 m |
| `run1` (default) | the table above | 7 m × 4 m |

The most conservative order is `stand`, then `walk_short`, then `run1`. If each
schedule has to be its own image, say so and three images will follow.

Success for run 1: all three sessions complete with no fall and no safety stop.

## Video

* Two fixed cameras, one side-on to the walking lane and one head-on from the far
  end, whole body in frame for the whole session, including the 5 s before
  handoff and 5 s after the last stand.
* Unedited, real time, with audio if convenient (footfalls are informative).
* Floor marks every 1 m along the lane, visible in the side view.
* One file per session, named with the session number.

## Logs

Per session, time-stamped on one clock:

1. `rt/lowstate` at full rate: joint position, velocity, estimated torque, IMU quaternion and gyro, motor temperatures, battery voltage if present.
2. Every command sent to the motors after your checker and motor gate (position, velocity, gains, torque), and the precheck commands as received.
3. The safety checker's report and any abort reason, with its thrash telemetry.
4. `/safety/policy_state` as published, or at least its rate and the time `control_ready` went true.
5. The container's stdout. It prints the policy hash, the arming decision, the handoff time, the active command, inference time and state-feed timing every 2 s, and on an abort how stale its last state and last command were.
6. The image sha256 you ran and the profile (gains, limits) that was active.

## What will be measured from them

* Falls and safety stops: count, time, reason.
* Speed tracking: mean forward speed over each walk segment against 0.3 and 0.5 m/s (from the floor marks and video time), yaw rate over each turn against 0.4 rad/s.
* Standing: drift and joint motion over the first 10 s.
* Torque margin: peak per-joint torque against your profile limits, especially ankle pitch.
* Sim against real, same schedule: joint trajectories, gait period (0.6 s in sim), thrash score, base angular rates.

## Questions that would lower the risk before the run

1. **Gains.** Does the robot run the gains in `g1_type5.template.json` (hip 150/2, knee 200/4, ankle 40/2, waist and arms 60/1.5)? The policy is trained on exactly those; your checker replaces whatever a controller sends.
2. **IMU.** Is `quat` in `/safety/policy_state` the pelvis IMU orientation, w-x-y-z, with body x forward, y left, z up, and `gyro` in rad/s in the same frame, as in the kit simulator?
3. **State feed.** At what rate does `/safety/policy_state` arrive on the robot, and does it carry `control_ready` and `policy_handoff_at_secs` as in the simulator?
4. **Waist.** Are waist roll and pitch free or mechanically locked on your unit? (The policy passes in your plant either way.)
5. **Stance and arms at handoff.** In your simulator the startup controller hands over from a crouch (hip pitch −0.40, knee 0.74, ankle pitch −0.35 rad) and leaves the arms where they were when the session started; the kit's start pose has them at shoulder 0.18 / ±0.17, elbow 1.28 rad. Is that where the real robot stands, and where its arms are, when `control_ready` goes true? The policy was trained to take over from that stance. From the kit's arm pose the simulated takeover moves the robot less than 9 cm. From arms hanging straight down it takes balance steps while the controller brings the arms up: 0.05 to 0.1 m typically, up to 0.5 m at the 95th percentile, 0.8 m at worst, never a fall in 405 such sessions. If the arms can start in the kit's pose, please start them there.
6. **Environment variables.** Can a session set `RLD2_SCHEDULE` or `G1_TASK_COMMAND` for the container, or should each schedule be a separate image?
7. **Torque on submitted commands.** Your simulator records a submitted command whose PD demand is above a joint's rating as a warning (`enforce_torque=False` in `containers/sim/runner.py`); the checker's default is to enforce. On the robot, is such a command a stop? With the torque budget above, no command exceeded a rating in any simulated session at your simulator's latency. The budget is worked out from the joint state the controller last saw, so with one or two extra control steps of latency a disturbed robot can still send a command that arrives over a rating.

## Evidence so far (all simulation)

| check | result |
|---|---|
| Your `bash sim.sh --seconds 60` on the hosted archive (the bytes at the URL in `g1-runner.json`, sha256 checked), native arm64 Linux (GitHub `ubuntu-24.04-arm`) | 5 of 5 `simulation_checks_complete`, 60 s each, 3,001 commands accepted, no warning in any report, robot ends 4.27 m ahead |
| Same command, the same archive, on the Mac that built it | 5 of 5 `simulation_checks_complete`, no warning in any report |
| Same command, native arm64 Linux (GitHub `ubuntu-24.04-arm`), image rebuilt from the submitted commit | 5 of 5 `simulation_checks_complete`, no warning in any report |
| Your `--counterfactuals` | standing pose passes; the other five report `no_command` because the controller declines to arm a robot that is not standing (see below) |
| Your plant, checker and motor gate driven in-process, 608 sessions with friction 0.3–2.0, mass, latency, sensor offsets, dropped commands and arbitrary arm poses, 480 of them with three pushes each | 608 pass: no fall, no motion stop |
| Same, single changes: arms hanging; waist roll and pitch locked; one and two extra control steps of latency | all pass |
| Torque asked of any joint by a submitted command, as your host computes it | undisturbed run: at most 80% of the rating (ankle pitch). 608 perturbed sessions: never over a rating (largest 0.99 ×, a knee during the hardest pushes) |
| Ankle-pitch PD demand in your plant between commands | undisturbed run: peak 86% of the rating; with pushes, over the rating for at most 16 ms in a run |
| Our GPU simulator (mjlab) with your torque clip modelled, 81,920 robots at a randomization wider than training, the schedule above | 43 falls and 43 motion stops (0.10%); 0 of 8,192 at the training randomization |
| Thrash score, undisturbed | 0.9 against your limit of 1.5 |
| Policy step inside the arm64 container | 0.24 ms mean, 0.29 ms 99th percentile |

All of it, with the raw reports and logs, is under `runs/hw-01/` in the
repository (`summary.md` first).

## Two things about the kit worth knowing

* **`--counterfactuals` cannot report `simulation_checks_complete` for any
  controller with kit `e93c492-v1`.** `check_report.py` requires a policy handoff
  in all six start poses, but in the five non-standing poses your startup balance
  controller, which runs as soon as a first command is accepted and ignores the
  submission until handoff, trips `base_angular_speed_limit` at 0.35–0.60 s with
  `policy_handoff_at_secs: null`. Your template controller does the same
  (`runs/hw-01/baseline/`). This submission therefore sends no command in those
  poses and reports `no_command` with zero violations; the standing pose passes.
* **On Docker Desktop for Mac the simulator needed one host setting to start**
  (`net.core.fb_tunnels_only_for_init_net=1` in the Docker VM; otherwise the
  isolated network namespace has tunnel devices and `bridge.py` refuses to
  start), and it stops runs with `loop_progress`, `action_timeout`,
  `observation_timeout`, `postcheck_timeout`, `checked_command_expired` or
  `motor_gate_loop_timeout` whenever the host stalls for 0.2 s. With the Mac
  short of memory that stopped 21 of 25 runs of earlier builds, your template's
  runs as well, and runs in which the submission had sent no command; in every
  such stop the controller's log shows it answering each state within
  milliseconds while the state feed itself had gaps of 75 to 270 ms. After a
  restart of Docker the same machine completed 5 of 5.
