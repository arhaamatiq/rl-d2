# Hardware design notes

Design decisions for the hardware work, in the order they were made, each with the
measurement behind it. Dead ends are kept. The benchmark's own decisions are in
[`docs/methodology.md`](../methodology.md) (D1–D13).

Section numbers H1–H22 are stable. Code comments cite them, and the released controller
cites H21 and H22 as `DECISIONS H21, H22`, after this file's former name.

Nothing here has run on a physical robot. Every count of "robots" below is a count of
simulated robot instances.

Sources:
* **Kit**: HIM Arena G1 builder kit `e93c492-v1`
  (<https://arena.himrobotics.com/policy-contracts/g1-builder-kit-e93c492-v1.zip>,
  sha256 `42b235a8…2222c`, upstream revision `e93c4926…c397`).
* **Unitree reference**: `unitreerobotics/unitree_rl_mjlab` at `f954f6e` (Apache-2.0),
  task `Unitree-G1-Flat` and `deploy/robots/g1`.

## H1. The builder kit defines the interface
The kit has no licence of its own; it only carries third-party notices for the
Unitree meshes and the NVIDIA balance model it bundles. So no kit file is
committed. `deploy/arena/fetch_kit.sh` downloads the zip, checks its sha256 and
unpacks it into the git-ignored `deploy/arena/.kit/`; the Dockerfile takes the
kit's ROS message package from there as a build context. Arena's interface
specification takes precedence over the Unitree reference wherever the two differ (H3).

## H2. Observation: IMU, encoders, command, gait clock, last action
The v1 policy reads base linear velocity, which the robot cannot measure (the
kit: "Base position/velocity needs a configured qualified source"). The hardware
policy is retrained on a 98-value observation, the same terms in the same order
as the Unitree reference's actor: pelvis gyro (3), projected gravity (3), velocity
command (3), gait clock sin/cos (2), joint positions relative to the default pose
(29), joint velocities (29), previous action (29). The critic keeps privileged
terms (base velocity, foot contact). The kit's state feed also exposes simulator
ground truth (base position and velocity, height); the controller reads only
`q`, `dq`, `quat`, `gyro` and the startup flags.

## H3. Gains: the host's profile, not Unitree's
The Unitree reference trains on gains of 40 to 99 N m/rad. They do not apply here:
`JointRules.process_command` → `checked_targets` builds every accepted command
with `"kp": limits.kp, "kd": limits.kd` from `profiles/g1_type5.template.json`,
whatever the submission sent ("Host-approved gains apply"). The robot therefore
runs hip 150/2, knee 200/4, ankle 40/2, waist 60/1.5, arms and wrists 60/1.5.
A policy trained on softer gains would meet a different plant on its first step,
so the actuators in `rl_d2.hw.env_cfg` use the profile values and
`tests/test_hw_spec.py` compares them with the kit's file joint by joint.
Torque limits are 90% of the profile ratings, the budget the kit's
`limit_torque_target` clips position targets to.

*Open question for HIM (test protocol, question 1): the profile is named "template" and
marked `profile_calibrated: false`. If the robot's real profile has other gains
the policy should be retrained on them; training randomizes kp ±15% and kd
−30/+60% as cover.*

## H4. Action scale: 0.25 rad for legs and waist, 0.1 for arms, 0.03 for wrist pitch/yaw
Unitree's rule (0.25 × effort / stiffness) assumes its own gains. With the
host's leg gains the proven pairing is 0.25 rad per unit action
(unitree_rl_gym G1; NVIDIA GR00T WBC, which is also the balance policy the kit
runs before handoff). Arms at the host's 60 N m/rad get 0.1 (6 N m per unit
action, the torque authority the Unitree rule gives its arm joints) and the
5 N m wrist joints 0.03. First attempt used 0.25 everywhere; the light arm links
then produced most of the joint-acceleration penalty under action noise.

## H5. Default pose (superseded by H16)
First choice: Unitree HOME, legs −0.1 / 0.3 / −0.2, arms 0.35 / ±0.18 / 0.87, on the
assumption that the kit's startup controller (GR00T balance, whose own
`DEFAULT_ANGLES` are those leg values) holds the robot there before handoff. It
does not. See H16.

## H6. Rewards: Unitree's set, plus an alive bonus and a rescaled acceleration penalty
Terms, weights and shapes are the Unitree reference's (velocity tracking, gait
clock agreement, posture, foot clearance and slip, soft landing, stand-still,
termination −200). Two changes, both measured:
* Under the random actions PPO starts from, the host's stiff gains made the
  smoothness penalties outweigh every positive term (−0.16 per step against
  +0.02), so ending the episode early scored better than surviving: by iteration
  135 the mean episode was 9 steps long. An **alive bonus of 10 per second**
  makes survival worth more than any exit; episodes reached 980 of 1000 steps by
  iteration 150.
* `joint_acc_l2` −2.5e-7 → **−1e-7**: joint accelerations under the same action
  noise scale with stiffness.
Command deadband (|v| + |w| ≤ 0.1 means stand) is applied where the command is
read instead of where it is sampled, so mjlab's stock command term, which the
CUDA-graph runner patches, stays untouched.

## H7. Position targets clipped to joint limits in training
mjlab leaves position targets unbounded, so a target past a joint limit acts as
extra torque in simulation; the kit clips every target to the profile limits
first. The parity test caught the controller and the environment disagreeing on
an ankle-roll target. Both now clip to the profile's hard limits.

## H8. Randomization: centred on the kit's plant, wider than the reference
Values are those of the released recipe (`hw_v3`); the two rows that changed
after the first full training runs say so.

| quantity | training | stress (evaluation only) | reference |
|---|---|---|---|
| foot friction | 0.25 – 2.6 (was 0.35 – 2.0, H15) | 0.25 – 2.2 | 0.3 – 1.6 |
| kp scale / kd scale | 0.85–1.15 / 0.7–1.6 | 0.75–1.25 / 0.5–2.0 | none |
| motor strength (torque limit scale) | 0.85 – 1.0 | 0.75 – 1.0 | none |
| joint armature (log-uniform × 0.01) | 0.35 – 2.6 | 0.25 – 3.5 | none |
| joint friction loss, N m | 0 – 0.6 | 0 – 0.9 | none |
| added joint damping, N m s/rad | 0 – 1.0 | 0 – 1.5 | none |
| torso and pelvis density | ×0.85 – 1.22 | ×0.79 – 1.32 | none |
| torso centre of mass | ±5 cm | ±7 cm | ±5 cm |
| encoder bias | ±0.015 rad | ±0.025 rad | ±0.015 rad |
| action latency | 0 – 20 ms | 0 – 30 ms | none |
| observation latency | 0 – 20 ms (was none, H13) | 0 – 20 ms | none |
| observation noise | reference | ×1.5 | reference |
| pushes | ±0.5 m/s every 4–8 s | scheduled by the evaluator | ±0.5 m/s every 5–6 s |
| arm start pose | ±0.5 rad | ±0.5 rad | fixed |
| leg start pose | ±0.15 rad (was ±0.1, H16) | ±0.05 rad | not compared |
The kit plant's values (armature 0.01, friction loss 0.3, foot friction 2.0) and
the real G1's reflected inertias (0.0036 to 0.025) are both inside the training
ranges. Commands train on vx −0.5…1.0, vy ±0.4, wz ±1.0; the hardware test uses
vx 0.3 and 0.5 and wz ±0.4.

## H9. Trainer: the benchmark's CUDA-graph PPO
`hw_v1` = the hardware task on the v1 Track A runner: rollout and update as CUDA
graphs, KL target 0.02, symmetry augmentation, 8 epochs, bf16. The mirror map
gained one rule for the gait clock (both components flip: the mirrored gait is
the same gait half a period later). One capture blocker appeared (a tensor built
from a Python tuple inside the gait reward) and was fixed by building it once.
Measured: 0.39 to 0.47 s per iteration at 4096 envs, the same as Track A.

## H10. Controller: arming gate, handoff, safe hold
* **Arming gate.** Nothing is published until the pelvis has been within 20° of
  upright, the base nearly still and every leg joint inside a standing band for
  0.3 s. The first command is what starts the host's startup balance controller,
  so a robot that is seated or lying down is left alone under the host's damping.
* **Handoff.** The policy runs with a zero command from arming, so the host's
  blend goes from its stand into the policy's stand; the command schedule starts
  when the host reports `control_ready`. If the state feed never carries a
  `control_ready` field at all, the schedule starts 8 s after arming. The
  simulator always sends the field, so that path is covered by a unit test only;
  it is an assumption about the hardware interface and is listed as such in
  [`limitations.md`](limitations.md).
* **Arms.** Arm targets follow the measured arm angles until handoff. Without
  this the report listed elbow torque warnings (26 N m demand against 25) while
  the host still held the arms. What happens after handoff is H17.
* **Safe hold.** A tilt past 0.8 rad or a non-finite input switches, for the rest
  of the session, to targets that follow the measured joints with zero target
  velocity: under the host's gains that is pure damping.
* **Rate.** One policy step per 20 ms of the host's state feed, counted on the
  host's own observation ids, so dropped, bunched or faster messages cannot
  change the control period.

## H11. `--counterfactuals` does not complete with kit `e93c492-v1`
The kit's `--counterfactuals` mode starts the robot in six poses and
`check_report.py` requires a recorded policy handoff in all six before it reports
`simulation_checks_complete`. Neither this controller nor the kit's own template
gets there.

What was observed: with the template controller, all five non-standing poses stop
on `base_angular_speed_limit` at 0.35 to 0.60 s with `policy_handoff_at_secs: null`
(`runs/hw-01/baseline/`), and the in-process harness reproduces those stop times to
the millisecond.

Suspected cause, from reading the kit: `StartupBalance` hands over only after the
pelvis has been within 0.15 rad of upright for a second, and the host's balance
controller starts as soon as a first command is accepted and does not use the
submitted commands until handoff. From a seated or lying start it throws the robot
around before any handoff can happen. If that reading is right, no submission-side
behaviour passes this mode. None has been found, but only two controllers were
actually tested.

Given that, the safest available behaviour is H10's gate. In the five non-standing
poses the controller sends nothing, the robot stays in host damping, and the report
is `no_command` with zero commands and no violation. This is a failure to complete
the check, not a pass, and it is raised with HIM as a suspected startup-controller
limitation.

## H12. Three sources of evidence
1. `bash sim.sh` from the kit, unmodified, in Docker on native arm64: Arena's
   official pre-submission check. It runs in real time, so one run costs a minute,
   and on Docker Desktop it is sensitive to host load (a stall of 0.2 s in the kit's own simulator process is
   a `loop_progress` or `checked_command_expired` violation; it happened to the
   kit's template and to an idle no-command run while the Mac was busy).
2. `deploy/arena/harness/kit_harness.py`: the kit's plant, checker and motor gate
   imported and driven in-process on a virtual clock. Used for seeded
   perturbations and per-substep margins. It reproduced the template controller's `sim.sh` run
   to the millisecond (fall at 4.472 s, pelvis height 0.47425 m) but has no ROS
   or container in it.
3. `rl_d2.hw.stress_eval`: mjlab on GPU, thousands of robots, harder
   randomization than training, with Arena's stops recomputed.

## H13. Tracking weights 1.5 / 2.5 and sensor latency in training
Three 15-minute development runs on development seeds 201 to 203, scored with the
stress evaluator on 2,048 robots:

| run | change | failures (falls) | walk error | turn yaw error | standing yaw error |
|---|---|---|---|---|---|
| dev1 | reference weights 1.0 / 1.0 | 10 (0) | 0.175 m/s | 0.31 rad/s | 0.21 rad/s |
| dev2 | tracking 1.5 / 2.5 | 5 (0) | 0.163 | 0.22 | 0.11 |
| dev3 | dev2 + sensor latency 0–20 ms in training | 0 (0) | 0.182 | 0.21 | 0.09 |

In Arena's plant, dev1 turned at 0.27 rad/s for a 0.4 rad/s command and dev3 at
0.37 to 0.40. A sensitivity sweep on dev2 showed its five stops came from latency
the policy had never trained on: with training-level latency and everything else
at stress level it had none. Sensor latency (each IMU and encoder term delayed by
0 or 1 control step) was therefore added to training. The stress level keeps
longer actuation latency than training (30 ms against 20 ms).

## H14. Simulation qualification threshold, fixed before the first full run
A checkpoint meets the threshold (the *hardware bar* in the code) when, on 2,048 robots at the
`stress` level, seed 9001, playing the run-1 schedule: no robot falls and none
trips an Arena motion stop (base angular speed over 6 rad/s, or the checker's
thrash score at or above 1.5 for 0.5 s, both counted from 2 s on, the host's own
startup window); and mean velocity error is at most 0.20 m/s on the walk
segments, 0.25 rad/s on the turn segments and 0.12 m/s on the stand segments.
The reported time is the wall-clock time of the first checkpoint that passes,
from a cold start, checkpoints every 30 s, as in the benchmark protocol. Passing
it is a statement about simulation only.

What the first full run showed about this threshold: its zero-failure clause sits
at the noise floor. Of the 40 checkpoints trained for more than 10 minutes, 6
passed and the rest failed with 1 to 6 robots of 2,048 (82 of 81,920 pooled,
0.10%), and the same checkpoint scored 0 and 2 on two evaluations (MuJoCo Warp
is not bitwise repeatable and the noise stream differs). The pass time is
therefore a first-passage time and not evidence of convergence. It is reported as
measured, together with the pooled failure rate, which is the steadier number.

## H15. Recipe `hw_v2`: foot friction 0.25–2.6 in training (was 0.35–2.0)
First full run (`hw_v1`, seed 0, 30 minutes, commit `dc76c3c`): first
checkpoint to pass the threshold at 8.9 minutes; final checkpoint 0 falls and 2 stops
in 2,048 on its dedicated evaluation, 7 of 2,048 with 0.5 m/s pushes.
A per-robot diagnostic of the failures (`runs/hw-01/training/diagnosis.md`)
found that in 7 of 8 failed robots foot friction was above 1.9, the top of the
stress range and at or past the top of the training range; the eighth was at the
slippery end. Arena's plant has foot friction 2.0. So the one weak corner of the
policy was the kit's own nominal contact condition. `hw_v2` widens the training
range to 0.25–2.6 and changes nothing else. The threshold is not changed: it still
evaluates at 0.25–2.2, which training now covers on both sides (the one quantity in
which the evaluation is no longer harder than training).

## H16. Recipe `hw_v3`: the default pose is the host's handoff stance
`hw_v2` (seed 0, commit `31238b0`) fixed the friction corner: its final checkpoint
had 0 falls and 1 motion stop in 8,192 stress-randomized robots. It then failed
3 of 32 perturbed runs (and 1 of 16 harder ones) in Arena's plant, where `hw_v1`'s
final checkpoint had passed all 48. All four failures were the same event: the
robot tipped over 1.3 to 1.9 s after handoff, long before any push.

Cause, from the joint traces (`runs/hw-01/training/diagnosis.md`): at handoff the
host's balance controller is holding hip pitch −0.40, knee +0.74, ankle pitch −0.35
at 0.756 m pelvis height. That is a crouch, 0.3 to 0.44 rad per joint away from the
Unitree HOME pose both recipes used as their default. The policy's first act was
therefore to stand the robot up by 4 cm during the host's one-second blend, with
partial authority, from a start it never trained on. `hw_v1`'s policy did it with
a forward lurch (0.3 m/s at a zero command); `hw_v2`'s leaned back and, with a
lighter torso, fell.

Fix: the default pose is now mjlab's `KNEES_BENT_KEYFRAME` (legs −0.312 / 0.669 /
−0.363, arms 0.2 / ±0.2 / 0.6), within 0.09 rad of the host's stance on every leg
joint, and the pose of Arena's own `g1-walker-99-v1` contract. Training also
starts each episode anywhere within 0.15 rad of it per leg joint. Nothing else
changes from `hw_v2`. The in-process harness now reports the takeover directly
(worst tilt, horizontal speed and drift in the 3 s after handoff).

This cost two 30-minute training runs that were never released. It also meant the
failure showed up in a simulator and not on HIM's robot.

## H17. Arm handling at takeover
`hw_v3` at an early checkpoint passed 25 of 25 perturbed takeovers, so the pose
fix of H16 held. Two more things were then found in the same place.

* **A harness bug had hidden the arms.** Changing a body mass in the in-process
  harness (`mj_setConst`) reset the robot to the model's reference pose, so every
  *seeded* run so far had started with the arms hanging straight down, while the
  nominal run started in the kit's own start pose. The harness now saves and
  restores the state around mass changes and draws the arm start from three
  cases by seed (kit pose, hanging, random), so the earlier seeded results for
  `hw_v1` and `hw_v2` were takeovers from hanging arms only.
* **Arms far from the default pose disturbed the takeover.** The policy reads
  arm angles relative to its default pose. With the arms 0.6 to 1.3 rad away it
  saw an input it treats as a large disturbance and stepped to catch itself.
  The controller now owns the arms for the first 4 s after handoff: it moves
  them on a smooth ramp from where the host held them to the default arm pose,
  and during that time the policy is shown default arm angles, zero arm
  velocities and its own previous arm actions as zero. After 4 s the arms are
  the policy's. Schedule timing is unchanged: the first 10 s are a stand either
  way.

Effect in Arena's plant, 24 perturbed stand-only runs, worst value in the 3 s
after handoff (tilt rad / horizontal speed m/s / drift m): arms in the kit's
pose 0.11 / 0.12 / 0.05; arms random 0.10 / 0.18 / 0.06; arms hanging
0.18 / 0.35 / 0.34. All 24 pass. A robot whose arms start hanging can still take
a balance step of up to about 0.3 m at takeover; the host's own startup
controller holds the arms in the kit pose in the simulator, so that is the
sensitivity case, not the expected one.

Tried and removed: a "bumpless" takeover that faded a constant offset between
the host's last targets and the policy's first ones. It lowered the nominal
transient and raised the perturbed one (it holds the policy away from the
targets it is asking for exactly when it needs them), so it is not in the
controller.

## H18. Checkpoint selection: the final checkpoint of `hw_v3` seed 0
`hw_v3` seed 0 (commit `cf7fe82`, one RTX 4090, cold start, 30 minutes): the first
checkpoint to pass the qualification threshold came at 6.9 minutes of wall-clock
time (5.6 minutes of training). After 10 minutes, 6 of 39 checkpoints meet the threshold's
zero-failure clause on its 2,048 robots and the rest miss it by 1 to 3 robots
(48 of 79,872 pooled, 0.06%), the same noise floor as in H14.

Whether a better checkpoint could be picked from the run was tested with the
criterion fixed in advance: switch away from the final checkpoint only if a
candidate has zero failures both on the seeds used to pick it and on seeds never
used for anything.

| checkpoint | seeds 9001–9004 (used to pick) | seeds 9005–9008 (fresh) |
|---|---|---|
| k=55 (29.0 min) | 0 of 8,192 | 1 fall of 8,192 |
| k=42 (22.5 min) | 0 of 8,192 | 1 fall + 1 stop of 8,192 |
| k=58, final (30.0 min) | 4 falls of 8,192 | 1 fall + 1 stop of 8,192 |

On fresh seeds the picked checkpoints are no better than the final one: their
clean scores were the selection, not the policy. So the release uses the final
checkpoint, which involved no selection. Its stress result is 5 falls and
1 motion stop in 16,384 robots (0.04%) at a randomization level wider than
training in every physical and sensor parameter except foot friction (H8). In
Arena's own plant the same policy passed all 608 perturbed sessions with the
final controller (H12, source 2).

The aim was zero falls under randomization harder than training. That holds in
Arena's plant and at the training randomization in mjlab (0 of 8,192). At the
wider stress level the failure rate is 0.04% (0.02% with the heading hold of H19:
2 falls and 1 stop in 16,384; both figures predate the host-clip model of H21,
which raises them to about 0.1%). Three of the four
failed robots examined one by one (`runs/hw-01/training/diagnosis.md`) had foot
friction of 1.8 or more, the top fifth of the stress range, so the weak corner
of H15 is smaller than it was but not gone.

## H19. Heading hold
The schedule commands speeds. Played open loop in Arena's plant with sensor and
plant offsets but no pushes (128 sessions: encoder bias up to 0.01 rad, IMU tilt
bias up to 0.02 rad, friction 0.5 to 2.0, mass, latency), the robot kept its
balance every time and did not keep its direction: at the end of the 9 s walk
its heading was off by −1.06 to +0.84 rad (5th to 95th percentile) and it was
up to 2.7 m to the side of the line it started on. The policy tracks yaw *rate*
from the gyro to within about 0.1 rad/s, and nothing integrates the error.

The training command generator already had a heading mode (30% of robots:
yaw-rate command = stiffness × heading error). The controller now does the
same: the IMU yaw at the handoff, plus the integral of the scheduled yaw rate,
is the heading reference, and while the robot is told to move the yaw-rate
command gets `1.0/s × heading error`, limited to ±0.3 rad/s. A robot told to
stand is given a zero command as before. If the IMU yaw jumps by more than
0.5 rad between two control steps the hold switches itself off for the rest of
the session, and `RLD2_HEADING_HOLD=0` disables it from outside.

Same 128 sessions with the hold: heading at the end of the walk −0.08 to
+0.09 rad, sideways −0.40 to +0.49 m (worst 0.77 m), and the two in-place turns
end within 0.11 rad of where they started. What remains is sideways drift the
controller cannot see without a position estimate. The mjlab evaluator can play the
schedule the same way (`--heading-hold`, gain and limit imported from the
controller); the qualification threshold and the checkpoint scans keep the plain schedule
they were frozen with.

## H20. Arena's simulator on a native arm64 CI runner
`sim.sh` is a real-time test with 0.2 s deadlines on the kit's own event loop,
feed and motor gate. On the development Mac (16 GB, swap full, other work
running) the image built at `c82a020` completed 2 of 20 `sim.sh` runs; the other
18 stopped on `loop_progress`, `action_timeout`, `observation_timeout`,
`postcheck_timeout`, `checked_command_expired` or `motor_gate_loop_timeout`, one
of them 0.4 s before the end. None was a motion check, and in every one the
controller's log shows it answering each state within milliseconds while the
state feed itself had gaps of 75 to 270 ms. An idle container on the same
machine measured scheduling stalls of 55 ms with nothing running. Earlier in
the day, with the Mac quieter, development images had completed 11 of 13.

So the same command now also runs where the kit expects to run: a GitHub
Actions `ubuntu-24.04-arm` runner (`.github/workflows/arena-sim.yml`) builds the
image from the commit, runs `bash sim.sh --seconds 60` five times and
`--counterfactuals` once, fails unless all five standing runs report
`simulation_checks_complete`, and uploads every output. The Mac's runs are in
`runs/hw-01/` and `runs/hw-01/superseded/` unedited. The image in
`runs/hw-01/submission.tar` is built on the Mac; the CI image is a rebuild of
the same commit, and `image.json` in both places records commit and policy hash.

Outcome for the image built at `98c2307`: 5 of 5 on CI, and 5 of 5 for the
archive itself on the Mac once Docker had been restarted and the machine was
quieter. Across the three builds the Mac completed 9 of 30 standing runs and
the CI runner 15 of 15. A third job, `hosted-archive`, downloads the archive
from the URL in `g1-runner.json` and runs the same check on those bytes.

The final build (`6480e4e`, H22) repeated it: 5 of 5 on the Mac, 5 of 5 for the
CI rebuild, and 5 of 5 for the hosted archive itself, downloaded from release
`hw-01` and matched against the sha256 in the manifest before it was run.

## H21. Torque budget on ankle pitch
Arena's host applies its own gains, so a position target is a torque request:
`kp × (target − q) − kd × dq`. The simulator's report for the image built at
`7fec22a` carried one warning in an undisturbed run: `joint_torque_limit`,
ankle pitch, 39.6 N m against a 35 N m rating, 4 times. An earlier version of the run README read this as the ankle being
overloaded for 8 ms. That was wrong. Measured where the kit measures it:

* **What the plant is asked for** between commands, every 2 ms, after the
  host's clip: at most 31.9 N m in the undisturbed run. Never over the rating.
* **What the controller's commands ask for** when the host receives them: over
  the rating on 4 commands, all in the second after the robot is told to stop
  from 0.5 m/s. The host clips each to 90% of the rating and notes it. With
  pushes it was most runs: 91 of 96 perturbed sessions, up to 1.48 × the
  rating, always ankle pitch.

The policy learned this in training, where motor torque was capped and a target
far past what the cap allows cost nothing. In Arena's simulator it is a warning.
But the kit's checker takes `enforce_torque`, on by default and switched off only
by the simulator, and with it a submitted command over a rating is a
`joint_torque_limit` stop. Whether HIM's hardware host enforces it is not in the
kit (test protocol, question 7).

So the controller now applies the host's own projection (`limit_torque_target`)
to each ankle-pitch target before sending it, one step earlier and a notch
tighter: the PD demand of a submitted ankle target is at most **80% of the
rating** for the joint state the controller last saw (the host clips at 90%
with fresher state; training capped torque at 76 to 90%). No retraining.

| in Arena's plant | before | with the ankle budget |
|---|---|---|
| undisturbed run: largest request / rating | 1.13 (4 commands over) | 0.80 (none over) |
| undisturbed run: warnings in the report | 1 | 0 |
| undisturbed run: speed at 0.3 and 0.5 m/s, turn rate at 0.4 rad/s | 0.343, 0.574, 0.398 | 0.343, 0.573, 0.396 |
| 608 perturbed sessions passing | 608 | 608 |
| perturbed sessions with a command over a rating | 91 of the 96 measured | 2 of 608 (one knee command each, at 1.07, in the hardest pushed set) |

What it does not cover is latency. The budget holds for the joint state the
controller saw; the host works the demand out when the command arrives. With
one extra control step of latency the undisturbed run still peaks at 0.93, but
among 64 perturbed sessions without pushes one had a single ankle command at
1.00, and with two extra steps 5 of 64 had commands up to 1.06.

**Effect on walking.** None that is measurable, once the evaluator models the host.
The mjlab evaluator caps motor torque and never modelled the host's clip, which
exists on the robot whatever the controller does. With that clip added
(`--host-clip`), 16,384 stress-randomized robots per row:

| mjlab, stress level, heading hold | falls | motion stops | failure rate |
|---|---|---|---|
| host clip only (the controller before this change) | 10 | 8 | 0.110% |
| host clip + ankle budget (**as deployed**) | 14 | 8 | 0.134% |
| host clip + the same budget on all 29 joints | 14 | 7 | 0.128% |

The three rows are within noise of each other. The same table also corrects
earlier evidence: the 0.018% reported for the previous image left the host's
clip out. A far-away target holds full torque for a whole control
step under a torque cap and only for its first instant under the host's
projection, and at the stress level that costs about 0.1 percentage points
whatever the controller does. At the training randomization it is still 0 of
8,192. Training with the host's projection in the loop is the obvious next
recipe; it was not done for this release.

Why ankle pitch only, at this point: that is where the requests were, and a
change confined to two joints leaves the rest of a controller that had passed
everything exactly as it was. H22 then extended the budget to every joint, at
the rating itself, which turned out to change even less.

Tried and dropped: extrapolating each joint along its measured speed for 40 ms
before projecting (it did not reduce the over-rating commands at +45 ms
latency, because what changes the demand in transit is foot-strike
acceleration, which the speed does not predict), and lower fractions (0.75 and
0.7 did not help that tail either).

## H22. Torque budget on all 29 joints
H21 left two sessions of 608, both in the hardest pushed set, in which one knee
command reached the host asking for 1.07 and 1.01 times the knee's rating. If
the hardware checker stops on that (H21), it is a stopped run, and a stopped run
costs days. The same projection now applies to every joint: a submitted target
may ask for at most the joint's rating, and ankle pitch keeps its tighter 80%.
In the safe hold too, where a joint moving very fast could otherwise ask for
more than its rating in damping alone.

The condition for keeping it was that no other number got worse. Checked
against the build of H21, same seeds:

| check | H21 build (ankle pitch only) | this build (all joints) |
|---|---|---|
| Arena's plant, 746 sessions of the matrix | | 744 identical to the last digit; the 2 that differ are the two knee sessions |
| perturbed sessions passing | 608 of 608 | 608 of 608 |
| perturbed sessions with a command over a rating | 2 | 0 |
| largest request / rating, any joint, 608 sessions | 1.07 (knee) | 0.99 (knee) |
| the two knee sessions: tilt peak, thrash peak | 0.249, 1.633 and 0.269, 1.010 | 0.249, 1.633 and 0.269, 1.008 |
| undisturbed run: speeds, turn rate, end position, warnings | 0.343, 0.573, 0.396; 4.27 m, 0.63 m; none | the same |
| Arena's `sim.sh`, the archive on the Mac | 5 of 5, no warnings | 5 of 5, no warnings |
| Arena's `sim.sh`, arm64 Linux CI | 5 of 5, no warnings | 5 of 5, no warnings |
| policy step in the arm64 container | 0.24 ms | 0.24 ms |
| mjlab stress evaluation with the host clip, 40 seeds × 2,048 simulated robots each | 48 falls, 40 stops (0.107%) | 43 falls, 43 stops (0.105%) |
| the same at the training randomization, 8,192 robots | 0 | 0 |
| the same with 0.5 m/s kicks, 2,048 robots | 11 | 12 |

The evaluator is not repeatable robot for robot (H14), so its row needed more
robots than usual to mean anything: on the first 8 seeds the two builds scored 19 and 22
failures, and the H21 build had scored 22 on those same seeds a day earlier. At
40 seeds the difference is 2 in 88, against a standard error of 13.

Why the rating and not the host's own 90%: at 100% the host's clip, which works
from fresher state, still decides the torque the robot gets in all but the rare
case where the joint has moved by more than 10% of its rating's worth between
the controller's look and the host's. That is why 744 sessions did not change
at all. At 90% the two clips compete: 14 sessions changed (none failed, no
aggregate got worse, the knee requests fell to 0.91). Both were run in full;
the smaller change was kept.

Neither level is protection against latency. With the hardest pushes **and**
one or two extra control steps of latency (128 sessions each, outside the
matrix, `runs/hw-01/sensitivity/`):

| hardest pushes + extra latency | sessions passing | sessions with a non-ankle command over its rating | with an ankle command over |
|---|---|---|---|
| +1 step, H21 build | 126 of 128 | 9 | 25 |
| +1 step, this build | 127 of 128 | 8 | 24 |
| +1 step, all joints at 90% | 127 of 128 | 5 | 24 |
| +2 steps, H21 build | 126 of 128 | 37 | 70 |
| +2 steps, this build | 128 of 128 | 23 | 74 |
| +2 steps, all joints at 90% | 125 of 128 | 21 | 75 |

The budget is computed from the joint state the controller saw, and by the time
a late command arrives a shoved robot's joints have moved. The claim is therefore
limited to this: at the simulator's latency no command asked any joint for more
than its rating in 608 perturbed sessions. With more latency and a hard
disturbance, some do. Whether the checker stops on it, and what the latency is,
are questions 7 and 3 in the test protocol.

