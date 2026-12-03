# Benchmark protocol

rl-d2 measures **time to threshold**: wall-clock time from launch to the first saved
checkpoint that passes a frozen evaluation, on a single RTX 4090. The code and result
files call the threshold *the bar* and the metric *time-to-bar*.

## Evaluation (frozen: `bar/bar_v1.json`, sha256 `3a1ee106cfdb7e13755985a06bf7f3a1fe7e17be33249b6ee84fed5cc2bc3058`)

Task: the G1 humanoid (29 actuated joints) tracking commanded planar velocity and yaw
rate on flat ground, as defined by mjlab 1.6.0's `Mjlab-Velocity-Flat-Unitree-G1`. The
robot model, physics, observations and action space are never modified.

A checkpoint passes when **all** of the following hold:

| check | where | threshold |
|---|---|---|
| mean linear-velocity tracking error | GPU, 24 held-out commands × 8 seeded robots, 20 s, after a 2 s settle | ≤ 0.11 m/s |
| mean yaw-rate tracking error | same episodes | ≤ 0.12 rad/s |
| fall-free 20 s episodes | same episodes (fall = torso tilt > 70° or pelvis < 0.5 m) | ≥ 0.98 |
| push recovery | 8 commands × 8 directions × 2, horizontal kick of 1.25 m/s at t = 6 s | ≥ 0.90 survive to 20 s |
| sim-to-sim | same policy in CPU MuJoCo (C engine), nominal model, 8 commands × 2 headings | ≥ 0.875 (14 of 16) episodes fall-free with linear error ≤ 0.165 m/s |

Held-out commands: 8 structured (stand, forward 0.5 / 1.0, backward 0.5, strafe ±0.5,
turn ±0.5) and 16 drawn with a fixed seed from the stock training range before any run
was trained. The evaluation environment is mjlab's stock flat *play* configuration (no
observation noise, no random pushes) with startup domain randomization (friction,
centre-of-mass offset, encoder bias) kept and seeded.

The thresholds were set by a rule fixed before the calibration runs finished; see
[`methodology.md`](methodology.md) D6 and the `calibration` block inside the bar file.

## Timing

* The clock starts in `scripts/train.sh`, before the Python interpreter, after the Warp
  kernel, Torch Inductor/Triton and CUDA JIT caches are wiped. Startup, kernel
  compilation, CUDA-graph capture and any `torch.compile` are inside the clock.
* Every run writes a portable checkpoint every 30 s of wall time. The reported time is
  the timestamp of the first checkpoint that passes; all earlier checkpoints are
  evaluated too.
* Also reported: time from the first learning iteration, which excludes startup and
  compilation.
* Evaluation runs offline, on saved checkpoints, with fixed seeds, by code that does not
  import any training code.

Passing is a first-passage event, not convergence: a later checkpoint of the same run
can fail the evaluation again, and the result moves in 30 s steps.

## What may change

Anything on the training side: algorithm hyperparameters, network, number of
environments, batching, reward shaping, curriculum, normalization, and systems work
(CUDA graphs, kernels, precision, overlap). Never the evaluation, the robot model, the
physics settings (timestep, decimation, solver) or the task definition used for
evaluation.

* **Track A**: the PPO family (on-policy actor-critic with clipped surrogate and GAE),
  the same family as the stock recipe.
* **Track B**: any algorithm. No Track B result exists yet.

## Reporting a result

* One RTX 4090, one run at a time, 5 seeds (0–4). Report the median and IQR, the
  per-seed values, and the robustness metrics at the passing checkpoint.
* A headline number is reported only after a from-scratch re-run on a fresh machine of
  the same host class reproduces the median within 10%.
* Calibration seeds (100–102) and development seeds (200+) are never used for reported
  results.

The two results reported so far, the stock baseline and Track A, are in the
[README](../README.md) and row by row in [`results.md`](results.md).

## Comparing another method

To measure a different recipe against the same threshold, keep per seed: the recipe
(code or overrides), the exact command, the commit, `run.json`, `checkpoints.jsonl` and
`checkpoints/`, and the evaluator output (`time_to_bar.json`). That is enough for
someone else to re-run the evaluation on the saved checkpoints and to re-train a seed.
