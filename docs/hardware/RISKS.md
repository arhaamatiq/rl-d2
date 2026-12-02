# What could still go wrong on the real robot

Simulation evidence is in [`runs/hw-01/README.md`](../../runs/hw-01/README.md).
This page is about everything that evidence does not cover. Ordered by how much
each item could hurt hardware run 1.

## Not verified at all (needs an answer from HIM, or the robot)

| # | unknown | why it matters | what was done about it |
|---|---|---|---|
| 1 | **Gains on the real robot.** The profile in the kit is named `template` and marked `profile_calibrated: false`. | The policy is trained on that profile's gains (hip 150/2, knee 200/4, ankle 40/2, others 60/1.5). Very different gains are a different robot. | Training randomizes kp ±15% and kd −30%/+60%; the stress judge goes to ±25% and −50%/+100%. Question 1 in the write-up. |
| 2 | **IMU frame and sign conventions on hardware.** Assumed: pelvis IMU, quaternion w-x-y-z, body x forward / y left / z up, gyro in rad/s in that frame, as in the kit's simulator. | A flipped axis means the policy leans the wrong way and falls within a second of handoff. | The arming gate refuses to arm unless measured gravity is within 20° of straight down, which catches a frame rotated about a horizontal axis. It cannot catch a frame rotated about the vertical (yaw), so this is question 2 in the write-up. |
| 3 | **The state feed on hardware.** In the simulator `/safety/policy_state` arrives at 50 Hz and carries `control_ready`. The hardware node is not in the kit. | A different rate changes the control period; a missing flag means the controller cannot tell when it has control. | The controller measures the feed rate and steps the policy once per 20 ms worth of messages (tested at 500 Hz). If no `control_ready` field ever appears it starts the schedule 8 s after arming, which begins with 10 s of standing either way. Question 3. |
| 4 | **Total latency**, sensor to motor, through HIM's checker and motor gate. | Balance control at 50 Hz degrades as latency grows. | Trained with 0–20 ms actuation latency plus 0–20 ms sensor latency. In Arena's plant the policy still passes with one and with two extra control steps (20 and 40 ms) of delay, tracking more slowly. Beyond about 60 ms total is untested. |
| 5 | **Whether the waist roll/pitch joints are locked** on HIM's unit. | The policy drives them; a locked joint ignores it. | Passes in Arena's plant with both joints held rigid. |
| 6 | **Real joint friction, backlash and motor torque-speed limits.** | The host's kd of 2 on a 150 N m/rad hip is underdamped in an ideal simulator; the real gearbox adds damping nobody here has measured. | Friction loss 0–0.6 N m, added damping 0–1 N m s/rad, armature ×0.35–2.6, torque limit ×0.85–1.0 in training. No system identification was possible. |
| 7 | **Floor.** | Friction below about 0.25, a soft mat, a slope or a cable under a foot are all outside training. | Trained on flat rigid ground, friction 0.25–2.6 (judge: 0.25–2.2). Ask for a flat, hard, dry floor. |
| 8 | **Where the host holds the robot at handoff.** In the simulator the host's balance controller hands over from a crouch (hip pitch −0.40, knee 0.74, ankle −0.35, pelvis 0.756 m) with the arms in the kit's start pose. | The policy's default pose was chosen to match that stance (DECISIONS H16). A host that hands over from a clearly different stance on hardware puts the takeover back outside what was tested. | Training starts episodes within ±0.15 rad per leg joint of the default pose and ±0.5 rad per arm joint; the controller moves the arms itself for 4 s after handoff (H17). Question 5 in the write-up. |

## Known limits of the policy and controller

* **Open-loop path.** The schedule commands velocities, not positions. In
  Arena's simulator the robot ends about 3.5 m forward and 0.2–0.3 m to one
  side, with some heading drift. It needs a clear lane of about 5 m × 2 m and
  nothing downrange. There is no heading hold and no operator input: the
  container has no command topic.
* **It will not get up.** After a tilt past 0.8 rad the controller only damps
  the joints, permanently. A human has to recover the robot.
* **Ankle pitch is the tightest joint.** Peak ankle torque is 85–93% of the
  profile's 35 N m rating in the perturbed simulator runs, and the policy holds
  the ankle target at its joint limit at times. If the real ankle is weaker than
  the profile says, standing margin goes first.
* **Arms.** The policy holds them near its default pose (shoulder pitch 0.2,
  shoulder roll ±0.2, elbow 0.6 rad). Wherever they start, the controller moves
  them there over 4 s after handoff. Anything in that path, or a payload in the
  hands, was not modelled.
* **Takeover.** In the 3 s after handoff the simulated robot shifts by 3 to 6 cm
  with the arms where the host holds them. If the arms start hanging straight
  down instead, it can take a balance step of up to about 0.3 m before settling
  (worst of 24 perturbed runs; none fell). Keep the area around the start mark
  clear by a metre in every direction.
* **Pushes.** With a 0.5 m/s horizontal velocity kick during walking or turning,
  under the harder randomization, a fraction of a percent of simulated robots
  fall or trip a motion stop (numbers in the run README). Nobody should push the
  robot in run 1.
* **Heat and battery.** Not modelled. The schedule is under a minute.

## Limits of the evidence

* **The official simulator pass rate depends on the host.** `sim.sh` runs in
  real time and stops a run if its own event loop falls 0.2 s behind. On the
  Mac used here, under memory pressure, some runs were stopped that way
  (`loop_progress`, `action_timeout`, `postcheck_timeout`,
  `checked_command_expired`), including runs of the kit's own template and runs
  in which the submission never sent a command. Those stops are recorded, not
  hidden, and none of them is a motion check. A quiet arm64 Linux machine would
  settle it.
* **`--counterfactuals` does not reach `simulation_checks_complete`** with kit
  `e93c492-v1`, for this or any controller (DECISIONS H11). The standing pose
  passes; in the other five the controller deliberately sends nothing.
* **The in-process harness is not the official test.** It runs the kit's plant,
  checker and motor gate, and it reproduced an official run to the millisecond,
  but it has no ROS, no DDS and no container.
* **One training seed** produced the submitted policy. Development runs on
  other seeds behaved alike, but this is not the five-seed protocol of the v1
  record.
* **Arena's automatic model screening was not used.** Its `g1-walker-99-v1`
  adapter expects a 99-input network that reads base linear velocity; this
  policy has 98 inputs and does not. Relabelling it to fit would be exactly what
  the docs say not to do.

## If run 1 fails, the likely causes in order

1. Falls within the first second after handoff → IMU convention (item 2) or gains (item 1).
2. Stands, then oscillates or trips the thrash stop → real joint damping or latency outside the trained range (items 4, 6); look at `rt/lowstate` joint velocity spectra against the simulator trace.
3. Stands, never walks → the handoff flag never arrived and the fallback timer did not fire, or the schedule variable was overridden (item 3); the container log says which.
4. Walks but drifts into something → open-loop path; shorten the schedule (`RLD2_SCHEDULE=walk_short`) or give it more room.
5. Nothing happens at all → the arming gate did not see a standing robot; the container log prints the reason every time it changes.
