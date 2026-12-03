# Test protocol: first hardware run of hw-01

Plan for the first physical test of the hw-01 controller on HIM's 29-DoF Unitree G1.
Everything quoted as a result is from simulation; the controller has never run on
hardware.

## Purpose

RL-D2 trains G1 locomotion with PPO in mjlab (MuJoCo Warp), with rsl_rl's rollout and
update replayed as CUDA graphs
([rsl_rl #307](https://github.com/leggedrobotics/rsl_rl/pull/307)). The policy in this
build was trained from scratch in 30 minutes on one RTX 4090, cold start included. The
question for this test is the simplest one: does a policy trained that quickly, and
qualified only in simulation, stand and walk on the real robot.

**Success:** three sessions of the schedule below complete with no fall and no safety
stop.

## What the container does

* One linux/arm64 image, one entrypoint, built from the kit's template
  (`ros:foxy-ros-base`, the kit's `him_safety_interfaces`). Python 3.8 and NumPy only.
  The policy is a 98→512→256→128→29 MLP evaluated in NumPy: 0.24 ms per step inside the
  container, 0.34 ms for the whole control tick, against the 200 ms deadline. Nothing is
  installed or downloaded at start.
* Reads `/safety/policy_observation`, `/safety/policy_state` and `/safety/abort`. Uses
  only `q`, `dq`, `quat`, `gyro` and the startup flags from the state. Required sensors:
  joint state and IMU. No camera, lidar or base state.
* Arms once through `/safety/checker/arm`, then publishes all 29 slots of `JointCommand`
  on `/safety/precheck` with the checker's session and observation ids and an increasing
  sequence: position targets, zero velocity and torque targets, and the profile's gains.
  It never touches `rt/lowcmd`, `rt/arm_sdk` or the safety stops, and it stops
  publishing on any abort.
* **It only arms a standing robot.** Until the pelvis has been within 20° of upright,
  nearly still, with the legs in a standing configuration for 0.3 s, it sends nothing
  and logs why.
* After arming it runs the policy with a zero velocity command, so the host's startup
  blend goes from the host's stand into the policy's stand. When the state reports
  `control_ready`, the schedule below starts. If the state feed never carries a
  `control_ready` field at all, the schedule starts 8 s after arming (question 3).
* Arm targets follow the measured arm angles until handoff. Over the next 4 s the
  controller moves the arms to the policy's arm pose (shoulder pitch 0.2, roll ±0.2,
  elbow 0.6 rad).
* **Heading hold.** The schedule commands speeds. So that the robot walks a straight
  line and not wherever small sensor offsets take it, the controller remembers the IMU
  yaw at handoff and, while the robot is told to move, adds `1.0/s × heading error`
  (at most ±0.3 rad/s) to the yaw-rate command. This is the heading mode the policy was
  trained with, and it uses only `quat`. If the yaw jumps by more than 0.5 rad in one
  step the hold turns itself off; `RLD2_HEADING_HOLD=0` disables it.
* **Torque budget.** The host applies its own gains, so a position target is a torque
  request. The policy was trained with motor torque capped and at times asks for more
  than a joint's rating: the ankles when stopping, a knee in a hard recovery. Before
  sending, every joint target is pulled into the range whose PD demand,
  `kp × (target − q) − kd × dq` with the profile's gains, is at most the joint's
  `max_torque_nm`, and at most 80% of it for ankle pitch. This is the host's own
  `limit_torque_target` rule applied one step earlier (question 7).
* If the pelvis tilts past 0.8 rad, or any input is non-finite, it switches for the rest
  of the session to targets that follow the measured joints with zero target velocity,
  which is damping only under the host's gains. It does not try to recover.

## Schedule

One session is the schedule below, 37 s after handoff, then standing until stopped.
Three sessions, with the robot returned to the start mark between them.

| after handoff | command | expected, from Arena's simulated plant |
|---|---|---|
| 0–10 s | stand | stays within 9 cm of the start if the arms start in the kit's pose (question 5) |
| 10–15 s | forward 0.3 m/s | about 1.4 m (it walks about 13% faster than commanded) |
| 15–19 s | forward 0.5 m/s | about 2.1 m more; 3.0 to 4.0 m from the start in total |
| 19–22 s | stand | stops within about 0.4 m |
| 22–28 s | turn left 0.4 rad/s in place | 138°, creeping forward about 0.4 m while it turns |
| 28–31 s | stand | |
| 31–37 s | turn right 0.4 rad/s in place | back to the starting heading within about 6° |
| 37 s on | stand | until stopped |

Command changes are ramped at 0.6 m/s² and 1.2 rad/s². Heading is held by the
controller; position is not, because there is no position estimate, so the path drifts
sideways. In the simulator with sensor and plant offsets and no pushes (128 sessions),
the robot ended 3.3 to 5.0 m ahead of the start mark (furthest 5.5 m) and between 0.4 m
right and 1.8 m left of the line it started on. The unperturbed run ends 4.27 m ahead
and 0.63 m left. Under the wider GPU randomization 90% of simulated robots stay within
1.7 m of the line.

## Space and safety

**A clear, flat, hard, dry area about 7 m long and 4 m wide**, start mark on the centre
line 1 m from one end, nothing downrange. A gantry, or a spotter holding the stop, for
at least the first session. Nobody should push the robot.

If the space is smaller, the same image runs shorter schedules, selected with the
environment variable `RLD2_SCHEDULE` (or `G1_TASK_COMMAND`, which the kit's compose file
already passes through):

| schedule | what it does | space |
|---|---|---|
| `stand` | stand only | 2 m × 2 m |
| `walk_short` | stand 10 s, then 0.3 m/s for 4 s: about 1.2 m | 3 m × 2 m |
| `turn_only` | stand, turn left 138°, stand, turn back | 2 m × 2 m |
| `run1` (default) | the table above | 7 m × 4 m |

The most conservative order is `stand`, then `walk_short`, then `run1`.

## Video

* Two fixed cameras, one side-on to the walking lane and one head-on from the far end,
  whole body in frame for the whole session, including the 5 s before handoff and 5 s
  after the last stand.
* Unedited, real time, with audio if convenient (footfalls are informative).
* Floor marks every 1 m along the lane, visible in the side view.
* One file per session, named with the session number.

## Logs

Per session, time-stamped on one clock:

1. `rt/lowstate` at full rate: joint position, velocity, estimated torque, IMU
   quaternion and gyro, motor temperatures, battery voltage if present.
2. Every command sent to the motors after the checker and motor gate (position,
   velocity, gains, torque), and the precheck commands as received.
3. The safety checker's report and any abort reason, with its thrash telemetry.
4. `/safety/policy_state` as published, or at least its rate and the time
   `control_ready` went true.
5. The container's stdout. It prints the policy hash, the arming decision, the handoff
   time, the active command, inference time and state-feed timing every 2 s, and on an
   abort how stale its last state and last command were.
6. The image sha256 that ran and the profile (gains, limits) that was active.

## What will be measured

* Falls and safety stops: count, time, reason.
* Speed tracking: mean forward speed over each walk segment against 0.3 and 0.5 m/s
  (from the floor marks and video time), yaw rate over each turn against 0.4 rad/s.
* Standing: drift and joint motion over the first 10 s.
* Torque margin: peak per-joint torque against the profile limits, ankle pitch
  especially.
* Sim against real on the same schedule: joint trajectories, gait period (0.6 s in
  sim), thrash score, base angular rates.

## Open questions for HIM

Answers to these lower the risk before the run. Questions 3 and 7 should be settled
first: each can stop a run or start one on a wrong assumption.

1. **Gains.** Does the robot run the gains in `g1_type5.template.json` (hip 150/2,
   knee 200/4, ankle 40/2, waist and arms 60/1.5)? The policy is trained on exactly
   those, and the checker replaces whatever a controller sends.
2. **IMU.** Is `quat` in `/safety/policy_state` the pelvis IMU orientation, w-x-y-z,
   with body x forward, y left, z up, and `gyro` in rad/s in the same frame, as in the
   kit simulator?
3. **State feed and handoff.** At what rate does `/safety/policy_state` arrive on the
   robot, and does it carry `control_ready` and `policy_handoff_at_secs` as in the
   simulator? If `control_ready` can be absent, the controller's 8 s fallback would
   start the schedule without confirmation of handoff. In that case the build should be
   changed to require the flag and requalified before the test.
4. **Waist.** Are waist roll and pitch free or mechanically locked on this unit? The
   policy passes in the simulated plant either way.
5. **Stance and arms at handoff.** In the simulator the startup controller hands over
   from a crouch (hip pitch −0.40, knee 0.74, ankle pitch −0.35 rad) and leaves the
   arms where they were when the session started; the kit's start pose has them at
   shoulder 0.18 / ±0.17, elbow 1.28 rad. Is that where the real robot stands, and where
   its arms are, when `control_ready` goes true? The policy was trained to take over
   from that stance. From the kit's arm pose the simulated takeover moves the robot less
   than 9 cm. From arms hanging straight down it takes balance steps while the
   controller brings the arms up: 0.05 to 0.1 m typically, up to 0.5 m at the 95th
   percentile, 0.8 m at worst, and never a fall in 405 such sessions.
6. **Environment variables.** Can a session set `RLD2_SCHEDULE` or `G1_TASK_COMMAND`
   for the container, or should each schedule be a separate image?
7. **Torque on submitted commands.** The simulator records a submitted command whose PD
   demand is above a joint's rating as a warning (`enforce_torque=False` in
   `containers/sim/runner.py`); the checker's default is to enforce. On the robot, is
   such a command a stop? With the torque budget, no command exceeded a rating in any
   of the 608 matrix sessions at the simulator's latency. With one or two extra control
   steps of latency a disturbed robot does send commands that arrive over a rating
   (118 of 384 sessions).

## Simulation evidence

| check | result |
|---|---|
| Arena's `bash sim.sh --seconds 60` on the hosted archive (sha256 checked), native arm64 Linux | 5 of 5 `simulation_checks_complete`, 60 s each, 3,001 commands accepted, no warning in any report, robot ends 4.27 m ahead |
| The same archive on the Mac that built it | 5 of 5, no warnings |
| An image rebuilt from the same commit, native arm64 Linux | 5 of 5, no warnings |
| `--counterfactuals` | does not complete: the standing pose passes, the other five report `no_command` because the controller declines to arm a robot that is not standing |
| Arena's plant, checker and motor gate driven in-process: 608 sessions with friction 0.3–2.0, mass, latency jitter, sensor offsets, dropped commands and varied arm poses, 480 of them with three pushes each | 608 pass: no fall, no motion stop, no command over a torque rating (largest 0.99×, a knee during the hardest pushes) |
| The same with 1 and 2 extra control steps of latency, 384 sessions | 383 pass; 118 contain a command over a rating |
| Single changes: arms hanging; waist roll and pitch locked | pass |
| Ankle-pitch PD demand in the plant between commands | undisturbed: peak 86% of the rating; with pushes, over the rating for at most 16 ms in a session |
| GPU simulator (mjlab) with the host's torque clip modelled, 81,920 simulated robots at a randomization wider than training | 43 falls and 43 motion stops (0.10%); 0 of 8,192 at the training randomization |
| Thrash score, undisturbed | 0.94 against a limit of 1.5 |

Tables and raw reports: [`README.md`](README.md) and [`summary.md`](summary.md).

## Notes on the builder kit

* **`--counterfactuals` did not report `simulation_checks_complete` for either
  controller tried with kit `e93c492-v1`.** `check_report.py` requires a policy handoff
  in all six start poses. In the five non-standing poses the kit's template controller
  is stopped by `base_angular_speed_limit` at 0.35–0.60 s with
  `policy_handoff_at_secs: null` ([`baseline/`](baseline/)); this controller sends no
  command in those poses and reports `no_command` with zero violations. From the kit's
  code the cause looks like the startup balance controller, which runs as soon as a
  first command is accepted and before any handoff. Confirmation from HIM would settle
  whether a submission is expected to pass this mode.
* **On Docker Desktop for Mac the simulator needs one host setting to start**
  (`net.core.fb_tunnels_only_for_init_net=1` in the Docker VM; otherwise the isolated
  network namespace has tunnel devices and `bridge.py` refuses to start). It also stops
  runs with `loop_progress`, `action_timeout`, `observation_timeout`,
  `postcheck_timeout`, `checked_command_expired` or `motor_gate_loop_timeout` whenever
  the host stalls for 0.2 s. With the Mac short of memory that stopped 21 of 25 runs of
  the two earliest builds, runs of the kit's template, and runs in which the controller
  had sent no command. In each such stop the controller's log shows it answering every
  state within milliseconds while the state feed itself had gaps of 75 to 270 ms. After
  a Docker restart the same machine completed 5 of 5.
