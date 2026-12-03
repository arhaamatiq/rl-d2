# Limitations and open risks

Simulation evidence is in [`runs/hw-01/README.md`](../../runs/hw-01/README.md). This
page is about what that evidence does not cover, ordered by how much each item could
hurt the first hardware test. Question numbers refer to the list for HIM in
[`runs/hw-01/experiment-protocol.md`](../../runs/hw-01/experiment-protocol.md).

## To confirm with HIM before the test

These are assumptions about the robot or its interface that nothing in the kit settles.

| # | unknown | why it matters | current mitigation |
|---|---|---|---|
| 1 | **Gains on the real robot.** The profile in the kit is named `template` and marked `profile_calibrated: false`. | The policy is trained on that profile's gains (hip 150/2, knee 200/4, ankle 40/2, others 60/1.5). Very different gains are a different plant. | Training randomizes kp ±15% and kd −30%/+60%; the stress evaluation goes to ±25% and −50%/+100%. Question 1. |
| 2 | **IMU frame and sign conventions.** Assumed: pelvis IMU, quaternion w-x-y-z, body x forward / y left / z up, gyro in rad/s in that frame, as in the kit's simulator. | A flipped axis means the policy leans the wrong way and falls within a second of handoff. | The arming gate refuses to arm unless measured gravity is within 20° of straight down, which catches a frame rotated about a horizontal axis. It cannot catch a rotation about the vertical. Question 2. |
| 3 | **The handoff signal.** In the simulator `/safety/policy_state` arrives at 50 Hz and carries `control_ready`. The hardware node is not in the kit. | If the field is absent, the controller assumes it has control 8 s after arming and starts the schedule. That fallback begins with 10 s of standing, but it is still the controller acting on an assumption about authority that has only been unit-tested. | **Needs a positive answer from HIM before the run.** If the hardware feed is not guaranteed to carry `control_ready`, the conservative change is to require the flag and never start on a timer, which means a new build and a repeat of the qualification runs. The released controller is not changed in place. Question 3. |
| 4 | **State-feed rate.** | A different rate changes the control period. | The controller counts the host's observation ids and steps the policy once per 20 ms worth of messages (tested at 500 Hz, with drops and bunching). Question 3. |
| 5 | **Total latency**, sensor to motor, through HIM's checker and motor gate. | Balance at 50 Hz degrades with latency, and the torque budget is computed from a joint state that is older by exactly this much. | Trained with 0–20 ms actuation and 0–20 ms sensor latency. In Arena's plant the policy still walks with one and two extra control steps (20 and 40 ms), tracking more slowly, but commands then exceed torque ratings (below). Beyond about 60 ms total is untested. |
| 6 | **Torque enforcement on submitted commands.** The kit's checker enforces torque ratings by default; its simulator turns that off and only warns. | If the hardware host enforces, one command over a rating is a stop. | The torque budget keeps every command within its rating at the simulator's latency (0 of 608 sessions). With added latency it does not: see "Known limits". Question 7. |
| 7 | **Whether waist roll and pitch are locked** on HIM's unit. | The policy drives them; a locked joint ignores it. | Passes in Arena's plant with both joints held rigid. Question 4. |
| 8 | **Stance and arm pose at handoff.** In the simulator the host hands over from a crouch (hip pitch −0.40, knee 0.74, ankle −0.35, pelvis 0.756 m) with the arms in the kit's start pose. | The policy's default pose was chosen to match that stance ([design notes](design-notes.md), H16). A clearly different stance on hardware puts the takeover outside what was tested. | Training starts episodes within ±0.15 rad per leg joint of the default pose and ±0.5 rad per arm joint; the controller moves the arms itself for 4 s after handoff (H17). Question 5. |
| 9 | **Real joint friction, backlash and motor torque-speed limits.** | The host's kd of 2 on a 150 N m/rad hip is underdamped in an ideal simulator; the real gearbox adds damping that has not been measured. | Friction loss 0–0.6 N m, added damping 0–1 N m s/rad, armature ×0.35–2.6, torque limit ×0.85–1.0 in training. No system identification was possible. |
| 10 | **Floor.** | Friction below about 0.25, a soft mat, a slope or a cable under a foot are all outside training. | Trained on flat rigid ground, friction 0.25–2.6 (evaluated at 0.25–2.2). The protocol asks for a flat, hard, dry floor. |

## Known limits of the policy and controller

* **No position control.** The controller holds heading from the IMU yaw (H19) but has
  no position estimate, so the robot drifts sideways. In Arena's plant with sensor and
  plant offsets and no pushes it ends 3.3 to 5.0 m ahead (furthest 5.5 m) and from 0.4 m
  right to 1.8 m left of its start line; under the wider GPU randomization 90% of
  simulated robots stay within 1.7 m of the line. It needs about 7 m × 4 m clear and
  nothing downrange, or one of the shorter schedules. There is no operator input: the
  container has no command topic. If the hardware `quat` carries no usable yaw the hold
  either does nothing useful or, on a jump, switches itself off; the walk is then open
  loop, which veered by up to a radian in simulation.
* **No fall recovery.** After a tilt past 0.8 rad the controller only damps the joints,
  permanently. A person has to recover the robot.
* **Ankle pitch has the least torque margin.** In the undisturbed run the plant's ankle
  demand peaks at 86% of the 35 N m rating, and the controller's own requests are held
  to 80% (H21). With pushes the demand between commands exceeds the rating for a few
  milliseconds (worst run 16 ms, peak 1.16×). Training capped ankle torque at 76 to 90%
  of the rating, so the policy does not depend on the excess, but a real ankle weaker
  than the profile says loses standing margin first.
* **Joint position and speed excursions under hard pushes.** In 3 of the 128 hardest
  pushed sessions the measured left ankle roll goes past its modelled position limit, by
  at most 0.013 rad (0.7°). The commanded targets stay at the limit and the kit's
  checker reports those sessions as within limits, but it is an excursion, not a margin.
  In the same cohort the knee briefly exceeds its 20 rad/s speed rating, which is a
  warning on Arena and not a stop. In the GPU stress evaluation the worst surviving
  robot is 0.045 rad past its ankle-pitch limit.
* **The torque budget does not survive added latency.** The budget is computed from the
  joint state the controller last saw. At the simulator's latency no command exceeded a
  rating in any of the 608 matrix sessions. With one and two extra control steps:

  | cohort | sessions | passed | sessions with a command over a rating |
  |---|---|---|---|
  | no pushes, +1 step | 64 | 64 | 1 |
  | no pushes, +2 steps | 64 | 64 | 5 |
  | hardest pushes, +1 step | 128 | 127 | 29 |
  | hardest pushes, +2 steps | 128 | 128 | 83 |

  If the hardware checker stops on torque requests (item 6) and the real latency is
  higher than the simulator's (item 5), a disturbed robot can be stopped by its own
  recovery command.
* **Arms.** The policy holds them near its default pose (shoulder pitch 0.2, shoulder
  roll ±0.2, elbow 0.6 rad). Wherever they start, the controller moves them there over
  4 s after handoff. Anything in that path, or a payload in the hands, was not modelled.
* **Takeover.** In the 3 s after handoff the simulated robot moves less than 9 cm when
  its arms start in the kit's pose (203 perturbed sessions). If the arms start hanging
  straight down or anywhere else, it takes balance steps while the controller brings
  them up: 0.05 to 0.1 m typically, up to 0.5 m at the 95th percentile, 0.8 m in the
  worst of 405 sessions; none fell. The area around the start mark should be clear by a
  metre in every direction, with the arms starting in the kit's pose if possible.
* **Pushes.** With a 0.5 m/s horizontal velocity kick during walking or turning, under
  the wider randomization, 12 of 2,048 simulated robots (0.6%) fall or trip a motion
  stop. Nobody should push the robot in the first test.
* **Heat and battery.** Not modelled. The schedule is under a minute.

## Limits of the evidence

* **Nothing here is hardware validation.** Passing the simulation qualification
  threshold, the in-process matrix and Arena's simulator are all statements about
  models of the robot.
* **`--counterfactuals` does not complete.** With kit `e93c492-v1` neither this
  controller nor the kit's own template reaches `simulation_checks_complete` in that
  mode. The standing pose passes; in the other five poses this controller deliberately
  sends nothing. The suspected cause is the kit's startup balance controller (H11); that
  has not been confirmed by HIM.
* **Arena's simulator pass rate depends on the host.** `sim.sh` runs in real time and
  stops a run if its own event loop falls 0.2 s behind. On the development Mac, while it
  was short of memory, 21 of 25 runs of the two earliest builds were stopped that way
  (`loop_progress`, `action_timeout`, `postcheck_timeout`, `checked_command_expired`),
  as were runs of the kit's own template and runs in which the controller never sent a
  command. Those runs are kept as recorded. None of the stops is a motion check. The
  release archive completed 5 of 5 on the same Mac after a Docker restart and 5 of 5 on
  a native arm64 Linux CI runner (H20).
* **CI runs are tied to specific commits.** The simulator workflow runs when deployment
  code, the workflow or a runner manifest changes. The runs that tested the release are
  cited by URL and commit in `runs/hw-01/ci/SOURCE.md` and `runs/hw-01/hosted/SOURCE.md`;
  a green check on a later documentation commit is not a re-run.
* **The in-process harness is not Arena's test.** It runs the kit's plant, checker and
  motor gate, and it reproduced a `sim.sh` run to the millisecond, but it has no ROS, no
  DDS and no container.
* **One training seed** produced the released policy. A second seed of the same recipe
  also passed the qualification threshold (13.1 minutes on a slower, shared machine,
  against 6.9), but this is not the five-seed protocol of the training benchmark.
* **First passage is not convergence.** After the first pass at 6.9 minutes, 6 of the
  39 later checkpoints of the same run pass the threshold's zero-failure clause; the
  others miss it by 1 to 3 of 2,048 simulated robots. The final 30-minute checkpoint is
  the one released, without selection (H18).
* **The GPU stress evaluation is not at zero.** At the level wider than training, with
  the controller's heading hold and torque budget and Arena's host clip modelled:
  43 falls and 43 motion stops among 81,920 simulated robots (40 seeds × 2,048), 0.10%.
  At the training level, 0 of 8,192. About 0.1 points of that is the host's torque clip,
  which training did not model (H21); the rest sits at high foot friction (H18).
* **Arena's automatic model screening was not used.** Its `g1-walker-99-v1` adapter
  expects a 99-input network that reads base linear velocity. This policy has 98 inputs
  and does not, and relabelling it to fit would misrepresent it.
* **Redistribution of the kit's message package.** The released image contains the kit's
  `him_safety_interfaces` ROS message package, compiled, as the kit's template
  Dockerfile produces for every Arena submission. The kit states no licence of its own,
  so whether that archive may stay publicly downloadable is a question for HIM.

## If the first test fails: likely causes, in order

1. Falls within the first second after handoff → IMU convention (item 2) or gains (item 1).
2. Stands, then oscillates or trips the thrash stop → real joint damping or latency outside the trained range (items 5, 9). Compare `rt/lowstate` joint velocity spectra with the simulator trace.
3. Stands, never walks → the handoff flag never arrived and the fallback timer did not fire, or the schedule variable was overridden (item 3). The container log says which.
4. Stops on a torque limit during a recovery → enforcement plus latency (items 5, 6).
5. Walks but drifts into something → no position control; shorten the schedule (`RLD2_SCHEDULE=walk_short`) or give it more room.
6. Nothing happens at all → the arming gate did not see a standing robot. The container log prints the reason every time it changes.
