# hw-01: G1 walking controller, release build

The controller image prepared for the first test on HIM's 29-DoF Unitree G1, with the
simulation evidence behind it. **It has not run on a robot. Every number on this page
is from simulation.**

The tables these numbers come from are in [`summary.md`](summary.md), which
`deploy/arena/tools/summarize_run.py` generates from the files in this directory.

## Build

| | |
|---|---|
| policy | recipe `hw_v3`, seed 0, final checkpoint of a 30-minute run on one RTX 4090 (training commit `cf7fe82`). `policy_checkpoint.pt`; exported weights sha256 `882e8cec…48e3` |
| image | `submission.tar`, linux/arm64, 231.9 MB, sha256 `b2359a98a04cd369bdf116585a9794e45553b41d3eba500155201fb533742a8b`, image id `sha256:7d9d820a…d025`, built from commit `6480e4e` ([`image.json`](image.json)) |
| hosted at | release [`hw-01`](https://github.com/arhaamatiq/rl-d2/releases/tag/hw-01); [`g1-runner.json`](g1-runner.json) names the URL and hash |
| inputs | joint positions and velocities, IMU quaternion and gyro, the host's handoff flag. No base velocity, no camera |
| behaviour | arms only a standing robot; stands 10 s after handoff; walks at 0.3 then 0.5 m/s; stops; turns left and back in place; stands. Holds heading from the IMU yaw. Schedule and space in [`experiment-protocol.md`](experiment-protocol.md) |

## Results

### Arena's own simulator

`bash sim.sh --seconds 60` from builder kit `e93c492-v1`, unmodified.

| what was run | where | result | outputs |
|---|---|---|---|
| the hosted archive: the bytes at the release URL, sha256 checked first | GitHub `ubuntu-24.04-arm` runner | 5 of 5 `simulation_checks_complete`, no warning in any report | [`hosted/`](hosted/), [run 47004126962](https://github.com/arhaamatiq/rl-d2/actions/runs/47004126962) at commit `a969e8a` |
| the same archive | the Apple Silicon Mac that built it | 5 of 5, no warnings | [`sim/`](sim/) |
| an image rebuilt from commit `6480e4e` | GitHub `ubuntu-24.04-arm` runner | 5 of 5, no warnings | [`ci/`](ci/), [run 46996198318](https://github.com/arhaamatiq/rl-d2/actions/runs/46996198318) |
| `--counterfactuals` | Mac and CI | **does not complete** (`review_required`): the standing pose passes, the five non-standing poses report `no_command` | [`sim-cf/`](sim-cf/), [`ci/sim-cf/`](ci/sim-cf/) |

On `--counterfactuals`: the kit requires a policy handoff in all six start poses. In the
five non-standing ones this controller declines to arm and sends nothing. The kit's own
template controller, which does send commands, is stopped in the same five poses by
`base_angular_speed_limit` before any handoff ([`baseline/`](baseline/)). The suspected
cause is the kit's startup balance controller, and that is a question for HIM, not a
result ([design notes](../../docs/hardware/design-notes.md), H11).

The three earlier builds of this policy completed 9 of 30 runs on the Mac, most of them
stopped by the simulator's 0.2 s real-time deadlines while the machine was short of
memory, and 20 of 20 on CI ([`superseded/`](superseded/)).

### Arena's plant and checker, driven in-process

The kit's plant, checker and motor gate imported and stepped on a virtual clock
(`deploy/arena/harness`), with seeded perturbations: foot friction 0.3–2.0, mass,
latency jitter, sensor offsets, dropped commands, and arm start poses drawn from the
kit's pose, hanging or random.

| cohort | sessions | passed | sessions with a command over a joint's torque rating |
|---|---|---|---|
| standard perturbations, three pushes per session | 320 | 320 | 0 |
| harder pushes | 160 | 160 | 0 |
| no pushes | 128 | 128 | 0 |
| **qualification matrix** | **608** | **608** | **0** |
| no pushes, 1 and 2 extra control steps of latency | 128 | 128 | 6 |
| harder pushes, 1 and 2 extra control steps of latency | 256 | 255 | 112 |

The 608/608 figure covers the first three rows only. The two latency rows add 20 and
40 ms beyond the simulator's own delay. The policy still balances there (one failure in
384), but the torque budget is computed from joint state that is by then one or two
steps old, so commands arrive asking for more than a rating: up to 1.06× without pushes
and 1.69× with the hardest ones. Whether that matters depends on the robot's real
latency and on whether the hardware checker stops on such commands; both are open
([limitations](../../docs/hardware/limitations.md)).

Single-factor cases (arms hanging, waist roll and pitch locked, one and two extra
control steps of latency, no other perturbation): all pass.

### GPU stress evaluation (mjlab)

The test schedule played on simulated robots, with the controller's heading hold and
torque budget and Arena's host clip modelled.

| randomization | simulated robots | falls | motion stops | failure rate |
|---|---|---|---|---|
| `stress` (wider than training) | 81,920 (40 seeds × 2,048) | 43 | 43 | 0.105% |
| `train` | 8,192 | 0 | 0 | 0 |
| `stress`, with 0.5 m/s kicks | 2,048 | 10 | 2 | 0.59% |

An earlier figure of 0.018% for the stress level left the host's torque clip out of the
model and is superseded (design notes, H21).

### Training time

The released checkpoint is the last one of a 30.0-minute run, cold start (80 s)
included. A checkpoint of that run first passed the simulation qualification threshold
at 6.9 minutes; a second seed, on a slower shared machine, at 13.1 minutes.

That 6.9 minutes is a first-passage time, not convergence. The threshold demands zero
failures among 2,048 simulated robots, and of the 39 later checkpoints of the same run
only 6 pass it; the rest miss by 1 to 3 robots (48 of 79,872 pooled, 0.06%). The final
checkpoint was used because picking a "clean" one turned out to be selection on noise
(design notes, H18).

## Margins

Smallest first.

* **Ankle pitch torque.** Undisturbed, the plant's ankle demand peaks at 86% of the
  35 N m rating and no command asks any joint for more than 80% of its rating. Across
  the 608 matrix sessions no command exceeds a rating (largest 0.99×, a knee). With
  pushes, the demand between commands does exceed the ankle rating for a few
  milliseconds in some sessions (worst 16 ms, peak 1.16×). Training capped ankle torque
  at 76–90% of the rating, so the policy does not rely on the excess.
* **Joint limits.** 0.45 rad to the nearest limit in the undisturbed run. In 3 of the
  128 hardest pushed sessions the measured left ankle roll goes **past** its modelled
  limit, by at most 0.013 rad (0.7°). Commanded targets stay at the limit and the
  checker reports those sessions as within limits.
* **Knee speed** exceeds its 20 rad/s rating briefly in some pushed sessions: a warning
  on Arena, not a stop.
* **Thrash score.** 0.94 undisturbed, against a limit of 1.5 held for 0.5 s.
* **Tilt.** 0.12 rad undisturbed, 0.37 rad in the worst perturbed session, against 1.0.

**Inference** inside the arm64 container on native arm64: 0.24 ms mean and 0.27 ms 99th
percentile per policy step, 0.34 ms mean for the whole control tick, against a 200 ms
deadline.

**Path.** Heading is held; position is not. With sensor and plant offsets and no pushes
the robot ends 3.3–5.0 m ahead (furthest 5.5 m) and from 0.4 m right to 1.8 m left of
its start line. The protocol asks for 7 m × 4 m, or a shorter schedule.

**Takeover.** With the arms in the kit's start pose the robot moves less than 9 cm when
it takes over from the host. With the arms hanging it takes balance steps: 0.1 m
typically, up to 0.5 m at the 95th percentile, 0.8 m at worst.

## How this build came about

Three 30-minute training runs. `hw_v1` walked but was weak at the kit's own foot
friction. `hw_v2` fixed that and exposed a bad takeover from the host's crouch. `hw_v3`
trains from that crouch and is the released policy. Three controller changes followed
from testing in Arena's plant, none of which needed retraining: the controller moves the
arms itself after handoff, it holds heading (without which the walk veered by up to a
radian), and it keeps every joint's torque request inside the joint's rating, which
removed the one warning from the simulator's report. Each earlier image and all of its
runs are in [`superseded/`](superseded/); the comparisons behind the torque budget are
in [`sensitivity/`](sensitivity/). The reasoning is in the
[design notes](../../docs/hardware/design-notes.md), H15–H22.

## Reproduce

```bash
scripts/train.sh hw_v3 0 runs/hw_v3_s0 30                                   # GPU: train, cold start
.venv/bin/python -m rl_d2.hw.stress_eval --scan runs/hw_v3_s0               # GPU: first passage of the threshold
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint runs/hw-01/policy_checkpoint.pt --as-deployed       # GPU: behind Arena's host
.venv/bin/python -m rl_d2.hw.export --checkpoint runs/hw-01/policy_checkpoint.pt --out deploy/arena/bundle
deploy/arena/build.sh rld2-g1:hw-01 runs/hw-01                              # arm64: image, self-test, submission.tar
BIG=256 deploy/arena/run_matrix.sh runs/hw-01                               # CPU: the 608-session matrix
deploy/arena/run_sim.sh runs/hw-01/submission.tar runs/hw-01/sim 5 60 standing          # idle arm64 machine
deploy/arena/run_sim.sh runs/hw-01/submission.tar runs/hw-01/sim-cf 1 60 counterfactuals
python3 deploy/arena/tools/summarize_run.py runs/hw-01
```

`policy_checkpoint.pt` is the checkpoint the committed bundle in `deploy/arena/bundle`
was exported from, so everything from the export step on works from a fresh clone, and
the export itself can be skipped. A rebuilt image gets a different image id; the
released archive is the one whose sha256 is above. Setup and the remaining commands are
in [`docs/hardware/reproduction.md`](../../docs/hardware/reproduction.md).

## Files

| path | contents |
|---|---|
| `summary.md`, `summary.json` | every table, generated from the files below |
| `image.json`, `selftest.json`, `g1-runner.json` | image identity, in-container self-test, runner manifest |
| `policy_checkpoint.pt`, `video.mp4` | released checkpoint; video rendered from a `sim.sh` trace of the release archive |
| `sim/`, `sim-cf/` | Arena's simulator on the build machine |
| `hosted/`, `ci/` | the same on CI: the hosted archive, and a rebuild of the commit. `SOURCE.md` in each gives the workflow run and commit |
| `harness/` | in-process sessions, one file per cohort |
| `stress_eval/` | GPU stress evaluations, one file per seed |
| `sensitivity/` | comparisons made to choose the torque budget, outside the matrix |
| `training/` | records of the four training runs (`hw_v1`, `hw_v2`, `hw_v3` seeds 0 and 1) and the failure diagnosis |
| `baseline/` | the kit's own template controller through the same simulator |
| `superseded/` | the three earlier builds, with all of their runs |

Simulator outputs are kept as written, with two exceptions. Traces (`trace.npz`, 47 MB
each) are not in git. And where the kit wrote the build machine's absolute checkout path
into its logs and reports, that prefix is replaced by `<repo>`; nothing else in those
files is edited.

## Not verified

Gains, IMU frame, handoff signalling, state-feed rate and total latency on the real
robot; whether the hardware checker stops on torque requests; whether the waist is
locked; where the arms are at handoff; real joint friction. Each has an entry in
[`docs/hardware/limitations.md`](../../docs/hardware/limitations.md) and a question in
the [test protocol](experiment-protocol.md).
