# hw-01: the first hardware submission

RL-D2's walking policy for HIM's 29-DoF Unitree G1, packaged for Arena. Nothing
here has touched a robot; every number is simulation. Not submitted yet: the
last three steps are manual and listed at the bottom.

Every table of numbers is in [`summary.md`](summary.md), generated from the
files in this directory by `deploy/arena/tools/summarize_run.py`. This page
says what they add up to.

## What is being submitted

| | |
|---|---|
| policy | recipe `hw_v3`, seed 0, **final checkpoint** of a 30-minute run on one RTX 4090 (training commit `cf7fe82`); `policy_checkpoint.pt`, sha256 of the exported weights `882e8cec…48e3` |
| image | `submission.tar`, linux/arm64, 231.9 MB, sha256 `b2359a98a04cd369bdf116585a9794e45553b41d3eba500155201fb533742a8b`, image id `sha256:7d9d820a…d025`, built from commit `6480e4e` ([`image.json`](image.json)) |
| inputs it reads | joint positions and velocities, IMU quaternion and gyro, the host's handoff flag. No base velocity, no camera |
| what it does | arms only a standing robot; stands for 10 s after handoff; walks 0.3 then 0.5 m/s; stops; turns left and back in place; stands. Holds heading from the IMU yaw. Details in [`WRITEUP.md`](WRITEUP.md) |

## Done-when list from the brief

| # | item | status | evidence |
|---|---|---|---|
| 1 | Policy retrained on deployable inputs, hardware-matched settings and randomization | **done** | 98-value observation (IMU, encoders, command, gait clock, last action); the host's own gains and limits; randomized friction, mass and centre of mass, motor strength, gains, joint friction and inertia, actuation and sensor latency, pushes. `docs/hardware/DECISIONS.md` H2–H8, `tests/test_hw_*.py` |
| 2a | arm64 image passes `bash sim.sh --seconds 60`, repeatedly | **done: 5 of 5 three times over** | The hosted archive, the exact bytes Arena will download, fetched and hash-checked by the arm64 Linux CI runner: 5 of 5 `simulation_checks_complete`, no warning in any report ([`hosted/`](hosted/)). The same archive on the development Mac: 5 of 5 ([`sim/`](sim/)). An image rebuilt by CI from the same commit: 5 of 5 ([`ci/`](ci/)). Earlier builds completed 9 of 30 on the Mac, most of them while it was short of memory and the simulator's 0.2 s real-time deadlines stopped the runs, and 20 of 20 on CI ([`superseded/`](superseded/)). H20 |
| 2b | … and with `--counterfactuals` | **cannot be met with this kit, by any controller** | The standing pose passes. In the five non-standing poses the host's own startup controller trips the base-rotation limit before any submission can take over, so the kit's template fails the same way ([`baseline/`](baseline/)). This controller sends nothing in those poses: `no_command`, no violation ([`sim-cf/`](sim-cf/), [`ci/sim-cf/`](ci/sim-cf/)). H11 |
| 3 | mjlab stress evaluation: zero falls at the run-1 commands under harder randomization | **zero at the training randomization; 0.10% at the wider stress level** | As deployed, with Arena's host clip modelled, 40 seeds × 2,048 robots at the `stress` level (wider than training): 43 falls and 43 motion stops in 81,920. At the training level: 0 of 8,192. With 0.5 m/s kicks at stress level: 12 of 2,048. An earlier figure of 0.018% left the host's torque clip out and is superseded. H14, H18, H21, H22 |
| 3′ | Repeated passes in Arena's simulation | **608 of 608**, none with a command over any joint's torque rating | The kit's plant, checker and motor gate in-process, perturbed sessions with friction 0.3–2.0, mass, latency, sensor offsets, dropped commands and arbitrary arm start poses, 480 of them with three pushes each; plus arms hanging, waist locked, one and two extra control steps of latency. H12 |
| 4 | Submission bundle ready under the size limits | **done; archive hosted** | `rld2-g1-hw-01.zip` (source, evidence, `g1-runner.json`) and `video.mp4` (7.3 MB, rendered from an official `sim.sh` trace of this archive). The image archive is over the 100 MB limit, so the ZIP names a download URL and sha256: release [`hw-01`](https://github.com/arhaamatiq/rl-d2/releases/tag/hw-01) |
| 5 | Write-up draft for HIM | **done** | [`WRITEUP.md`](WRITEUP.md): test plan, space, video and log requests, metrics, six questions |
| 6 | Training wall-clock from scratch to a hardware-qualified policy on one 4090 | **recorded** | The submitted checkpoint: 30.0 minutes including an 80 s cold start. First checkpoint to meet the hardware bar: 6.9 minutes (seed 0); 13.1 minutes on a second seed on a slower, shared machine. H14, H18 |

## The numbers that matter

**Margins** (smallest first). Ankle pitch: in the undisturbed run the plant's
ankle demand peaks at 86% of the 35 N m rating and no submitted command asks
any joint for more than 80% of its rating (the report has no warning); across
608 perturbed sessions no command asks for more than a rating. With pushes the demand between
commands exceeds the rating for a few milliseconds in some runs (worst 16 ms,
peak 1.16 ×); training capped ankle torque at 76–90% of the rating, so the
policy does not rely on the excess. Joint limits: 0.45 rad to the nearest limit
in the undisturbed run; ankle roll reaches its limit in the hardest pushed
runs. Knee speed exceeds its 20 rad/s rating briefly in some pushed runs (a
warning on Arena, not a stop). Thrash score: 0.9 undisturbed against a limit of
1.5 held for 0.5 s. Tilt: 0.12 rad undisturbed, 0.37 rad worst perturbed,
against 1.0.

**Inference**, inside the arm64 container on native arm64: 0.24 ms mean,
0.29 ms 99th percentile per policy step, 0.34 ms for the whole control tick
(deadline 200 ms). On the CI runner 0.15 ms.

**Path.** Heading is held; position is not. With sensor and plant offsets and
no pushes the robot ends 3.3–5.0 m ahead (furthest 5.5 m) and from 0.4 m right
to 1.8 m left of its start line. Ask for 7 m × 4 m, or use a shorter schedule.

**Takeover.** With the arms where the kit's start pose has them the robot moves
less than 9 cm when it takes over from the host. With the arms hanging it takes
balance steps: 0.1 m typically, up to 0.5 m at the 95th percentile, 0.8 m at
worst.

## What changed on the way here

Three official 30-minute training runs, one submission
([`docs/hardware/README.md`](../../docs/hardware/README.md) has the table):
`hw_v1` walked but was weak at the kit's own foot friction; `hw_v2` fixed that
and exposed a bad takeover from the host's crouch; `hw_v3` trains from that
crouch. Then three controller changes found by testing in Arena's plant: the
controller moves the arms itself after handoff (H17); it holds heading (H19),
without which the walk veered by up to a radian; and it keeps every joint's
torque request inside the joint's rating (H21, H22), which removed the one
warning from the official report. Earlier images and all their official runs are in
[`superseded/`](superseded/); the comparisons behind the torque budget are in
[`sensitivity/`](sensitivity/).

## Reproduce

```bash
scripts/train.sh hw_v3 0 runs/hw_v3_s0 30                                   # GPU: train, cold start
.venv/bin/python -m rl_d2.hw.stress_eval --scan runs/hw_v3_s0               # GPU: time to the hardware bar
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint runs/hw-01/policy_checkpoint.pt --as-deployed       # GPU: behind Arena's host
.venv/bin/python -m rl_d2.hw.export --checkpoint runs/hw-01/training/hw_v3_s0/checkpoints/policy_0058.pt --out deploy/arena/bundle
deploy/arena/build.sh rld2-g1:hw-01 runs/hw-01                              # arm64: image, self-test, submission.tar
BIG=256 deploy/arena/run_matrix.sh runs/hw-01                               # CPU: 608 perturbed sessions in Arena's plant
deploy/arena/run_sim.sh runs/hw-01/submission.tar runs/hw-01/sim 5 60 standing          # idle arm64 machine
deploy/arena/run_sim.sh runs/hw-01/submission.tar runs/hw-01/sim-cf 1 60 counterfactuals
python3 deploy/arena/tools/summarize_run.py runs/hw-01
```

Exact simulator commands, kit hash, archive hash and host are in
`sim/commands.txt`, `sim-cf/commands.txt` and `ci/sim/commands.txt`.

## What is left, and it is manual

`submission.tar` is hosted as the asset of release
[`hw-01`](https://github.com/arhaamatiq/rl-d2/releases/tag/hw-01) (a prerelease,
tagged at the commit the image was built from), at the URL `g1-runner.json`
names. The `hosted-archive` job of the `arena-sim` workflow downloaded it on an
arm64 Linux runner, found the sha256 the manifest names, and ran the official
check on those bytes: 5 of 5 `simulation_checks_complete`, no warnings
([`hosted/`](hosted/)).

1. **Upload** `rld2-g1-hw-01.zip` and `video.mp4` to Arena as a Unitree G1
   policy. The ZIP is not in the repository: `deploy/arena/package.sh runs/hw-01`
   writes it.
2. **Send HIM** the Arena link and `WRITEUP.md`.

## Not verified

Gains, IMU frame, state-feed rate and total latency on the real robot; whether
the waist is locked; where the arms are at handoff; real joint friction. Each
has a question in the write-up and an entry in
[`docs/hardware/RISKS.md`](../../docs/hardware/RISKS.md), with what was done to
cover it in simulation.
