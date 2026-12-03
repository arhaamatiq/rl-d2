# rl-d2

**How fast can one GPU teach a humanoid to walk robustly?**

rl-d2 measures PPO training time for Unitree G1 locomotion against a fixed, offline
evaluation, cuts it by 2.83× on a single RTX 4090, and carries the same training stack
through to a controller packaged for a real G1.

| | |
|---|---|
| **2.83×** | less wall-clock time than stock mjlab PPO to reach a frozen robust-walking threshold: 13.26 → 4.69 min on one RTX 4090, median of 5 seeds, cold start |
| **97.6%** | throughput scaling efficiency of the same trainer on two GPUs |
| **608 / 608** | perturbed sessions passed in HIM Arena's simulated plant and safety checker by a policy retrained for hardware. Simulation only; the physical test is pending |

* **Training benchmark** (this branch): the rest of this page.
* **Hardware deployment** (branch [`hardware`](https://github.com/arhaamatiq/rl-d2/tree/hardware)):
  [overview](https://github.com/arhaamatiq/rl-d2/blob/hardware/docs/hardware/README.md) ·
  [hw-01 results](https://github.com/arhaamatiq/rl-d2/blob/hardware/runs/hw-01/README.md) ·
  [controller release](https://github.com/arhaamatiq/rl-d2/releases/tag/hw-01)

## Training benchmark

The robot is the 29-DoF G1 in [mjlab](https://github.com/mujocolab/mjlab) (MuJoCo Warp).
The baseline is mjlab's stock velocity-tracking PPO recipe
([rsl_rl](https://github.com/leggedrobotics/rsl_rl)), run exactly as shipped. Both are
timed from launch, with compilation caches wiped, to the first saved checkpoint that
passes an evaluation frozen before any optimization started. One RTX 4090 on a
Ryzen 9 7950X host, 5 seeds each.

| | time to threshold, median [IQR] | per seed (min) | iterations | s / iteration | GPU util (NVML) |
|---|---|---|---|---|---|
| stock mjlab PPO | **13.26 min** [12.77, 15.78] | 18.05, 13.26, 12.77, 15.78, 12.77 | 1,432 | 0.528 | 73.1% |
| rl-d2 (Track A) | **4.69 min** [4.69, 4.80] | 4.69, 5.20, 4.69, 4.68, 4.80 | 601 | 0.399 | 99.99% |
| ratio | **2.83×** | | 2.38× | 1.32× | |

All ten runs pass every check. At the first passing checkpoint (medians, stock vs
Track A): linear error 0.098 vs 0.097 m/s, yaw-rate error 0.113 vs 0.106 rad/s, fall-free
episodes 100% vs 100%, push survival 100% vs 99.2% (1 of 128 pushes), sim-to-sim 16/16
vs 16/16.

The speedup has two parts, and they are measured separately. Replaying the rollout and
the PPO update as CUDA graphs, with stock hyperparameters, is worth 1.36× on this host
(ablation row 1 below). The rest comes from PPO recipe changes that reach the threshold
in fewer iterations. Excluding the ~40 s of startup and kernel compilation that both
recipes pay, the ratio is 3.14×.

![stock vs Track A after 4.75 minutes of training](videos/minute_4p75_frame.png)
*Same wall-clock budget, seed, command schedule and push. Stock (left, its checkpoint
at 4.4 min) falls after the push; Track A (right) keeps walking.
[Video](videos/minute_4p75.mp4).*

## Hardware deployment

The benchmark policy reads base linear velocity and assumes mjlab's default gains, so it
cannot run on a robot as it is. The `hardware` branch trains a second policy on what the
robot can measure (joint encoders and IMU) and on the gains HIM Arena's host applies,
and wraps it in a linux/arm64 ROS 2 container that speaks Arena's safety interface.

It has not run on a robot yet. In simulation:

* **Arena's own simulator** (`sim.sh` from the builder kit, unmodified, native arm64):
  5 of 5 runs complete with no warnings, for the released archive downloaded and
  hash-checked in CI and for a CI rebuild of the same commit.
* **Arena's plant and checker driven in-process**: 608 of 608 perturbed sessions pass
  (320 standard, 160 with harder pushes, 128 without pushes), and no command in any of
  them asks a joint for more than its torque rating. With more latency than the
  simulator has, some commands do; those cohorts are reported separately.
* **GPU stress evaluation**: 86 failures among 81,920 simulated robot instances (0.10%)
  at a randomization wider than training, 0 of 8,192 at the training level.
* **Training**: one 30-minute run on an RTX 4090. A checkpoint first passed the
  simulation qualification threshold after 6.9 minutes; the final checkpoint is the one
  released.

Details, limits and what is still unverified:
[`docs/hardware`](https://github.com/arhaamatiq/rl-d2/blob/hardware/docs/hardware/README.md).

## The evaluation threshold

A checkpoint passes ("meets the bar", in the code's terms) when, evaluated offline with
fixed seeds, it

1. tracks 24 held-out velocity commands (8 structured, 16 drawn before any training)
   within **0.11 m/s** linear and **0.12 rad/s** yaw-rate error,
2. completes **≥ 98%** of 20 s episodes without falling under randomized friction,
   centre-of-mass offset and encoder bias,
3. survives **≥ 90%** of **1.25 m/s** horizontal pushes from 8 directions,
4. still walks when the same weights drive **CPU MuJoCo** instead of MuJoCo Warp
   (≥ 14 of 16 episodes fall-free with linear error ≤ 0.165 m/s).

The thresholds come from a rule written before calibration finished (1.25× the worst of
three stock reference policies, on separate seeds) and were frozen with a sha256 before
any optimization. The evaluator never imports training code: every recipe writes a
portable checkpoint (normalizer and MLP weights) every 30 s of wall time, and the
reported time is the timestamp of the first one that passes. Full definition:
[`docs/benchmark.md`](docs/benchmark.md).

## Where the time went

Nsight Systems with NVTX ranges, 10 steady-state iterations, same host and procedure for
both ([`scripts/profile_pair.sh`](scripts/profile_pair.sh)). Stock phases come from NVTX
(host) and kernel attribution (GPU). Track A runs as two CUDA graphs, so its phases were
timed as separately captured graphs
([`scripts/bench_components.py`](scripts/bench_components.py)).

| per iteration | stock host ms | stock GPU ms | Track A GPU ms |
|---|---|---|---|
| simulation (MuJoCo Warp step, forward, sensors) | 24.7 | 236.0 | 243.0 |
| env managers (rewards, obs, resets, commands, events) | **359.8** | 30.1 | 37.7 |
| policy inference | 14.9 | 4.1 | 3.4 |
| rollout storage | 11.4 | 1.7 | 1.7 |
| GAE | 2.2 | 0.4 | 0.4 |
| update forward + loss | 30.4 | 9.1 | 27.5 (8 epochs, symmetry, bf16) |
| backprop | 27.2 | 39.8 (autograd thread) | 42.7 |
| optimizer step + grad clip | 11.5 | 2.4 | 10.3 |
| host↔device: sync API calls / kernel launches | **2,278 / 27,898** | | **2 / 5 (+2 graph launches)** |
| kernel coverage (time any kernel runs / wall) | **57.6%** | | **99.9%** |

The stock loop is host-bound: mjlab's manager-based environment issues about 1,100 small
kernels and 95 synchronizations per control step. Physics is already a CUDA graph, and
it is the real floor.

## What changed

Systems, with no change to the MDP:

* **The whole environment step in one CUDA graph, without rewriting the task.** The
  environment runs N+1 worlds. Reset, resample and push indices come from
  `torch.nonzero_static(..., fill_value=N)`, so mjlab's own `reset(env_ids)` code runs
  with static shapes and padded entries land on a dummy world the learner never sees.
  MuJoCo Warp kernels are recorded into the PyTorch graph through Warp's external
  capture. A 24-step rollout (policy, physics, rewards, resets, storage) plus GAE is one
  graph launch.
* **The PPO update as one graph.** rsl_rl's update with the same math, but the
  KL-adaptive learning rate lives on the device and feeds a capturable fused Adam, under
  bf16 autocast. This part is proposed upstream as
  [rsl_rl #307](https://github.com/leggedrobotics/rsl_rl/pull/307).
* Statistics are read back through pinned memory and CUDA events one iteration late:
  **1 sync per iteration** instead of about 2,300.
* Parity: post-reset observations are bitwise identical to stock over 203 matched
  resets, and the graphed update matches rsl_rl's to 1.6e-7 ([`tests/`](tests)).

Recipe (still PPO, same task, same evaluation): KL target 0.01 → 0.02, left-right
symmetry augmentation of the actor loss (mirror map verified against physics), 8 epochs
instead of 5, yaw-rate tracking reward weight 2 → 4.

### Ablation

Cumulative, top to bottom. Cold start, same host class (RTX 4090 + Ryzen 9 7950X). Rows
0 and 6 are the 5-seed reference runs; the middle rows use seeds 0–2, some of them two
per 2-GPU host with separate compilation caches
([`docs/methodology.md`](docs/methodology.md), D12).

| # | change (cumulative) | seeds | time to threshold, median [IQR] (min) | iterations | s / iteration | startup (s) |
|---|---|---|---|---|---|---|
| 0 | stock mjlab PPO | 0–4 | **13.26** [12.77, 15.78] | 1432 | 0.527 | 38 |
| 1 | + rollout and PPO update as CUDA graphs (same hyperparameters) | 0–2 | **9.75** [9.49, 9.84] (1.36×) | 1426 | 0.375 | 42 |
| 2 | + KL target 0.01 → 0.02 | 0–2 | **10.21** [9.73, 10.46] (0.96×) | 1525 | 0.375 | 39 |
| 3 | + left-right symmetry augmentation | 0–2 | **9.20** [8.45, 9.71] (1.11×) | 1273 | 0.399 | 39 |
| 4 | + 8 PPO epochs (was 5) | 0–2 | **7.74** [7.48, 8.50] (1.19×) | 930 | 0.454 | 41 |
| 5 | + bf16 autocast in the update | 0–2 | **7.20** [6.95, 7.23] (1.07×) | 980 | 0.399 | 38 |
| 6 | + yaw-rate tracking weight 2 → 4 (= Track A) | 0–4 | **4.69** [4.69, 4.80] (1.53×) | 601 | 0.401 | 40 |

Row 1 is pure systems work: the same learning per iteration (1,426 vs 1,432 iterations)
in 29% less time per iteration. Rows 2–6 trade more work per iteration for far fewer
iterations. The yaw weight matters most because yaw-rate error is the check that gates
passing for every recipe; most of it is gait-induced pelvis yaw oscillation, measured at
50 Hz. KL 0.02 alone is neutral here but is part of the combination that won on
development seeds.

Tried on development seeds and dropped (`docs/methodology.md`, D11): 8k environments,
12 steps per environment, tighter tracking kernels (they trade turning for linear
precision), a turn-in-place curriculum, looser yaw posture, KL 0.03 (unstable), smaller
initial action noise, sparser training pushes, and eager parallel Warp compilation,
which breaks mjlab's own graph capture.

## Reproduction on a fresh instance

The headline was re-run from scratch on a newly provisioned cloud instance of the same
host class, set up only from the committed tree (`reproduce.sh headline`). This is the
project's own clean-environment reproduction, not a replication by a second party.

**5 of 5 seeds pass, median 5.15 min [4.66, 5.65], 9.8% slower than the 4.69 min
reference**, inside the 10% criterion but only just. On the reproduction the speedup is
2.57×. The same seeds do not give the same run: MuJoCo Warp is not bitwise
deterministic, and time is quantized to 30 s checkpoints, so one seed slipping a
checkpoint moves a 5-seed median by about half a minute. In 3 of the 5 fresh seeds the
passing checkpoint sat exactly at the sim-to-sim threshold (14/16). Re-evaluating the
reference checkpoints agreed on 7 of the 8 runs that were read back; the exception was a
borderline checkpoint that failed originally and passed on re-evaluation. Details:
[`results/verify/`](results/verify/README.md).

## Multi-GPU

The graphed trainer also runs data-parallel (`torchrun`, with the NCCL all-reduce of
gradients and of the adaptive-LR KL captured inside the update graph). On 2× RTX 4090
(PCIe, same host class), Track A with 4096 environments per GPU:

| | time to threshold, median [IQR] | iterations | s / iteration | throughput scaling |
|---|---|---|---|---|
| 1 GPU (5 seeds) | 4.69 min [4.69, 4.80] | 601 | 0.399 | 1× |
| 2 GPUs (3 seeds) | 4.22 min [3.97, 4.22] | 518 | 0.408 | **97.6%** efficiency |

Throughput scales almost linearly. Time to threshold improves only 1.11×, because PPO
turns a doubled batch into far fewer than half the iterations.

## Reproduce

```bash
docker build -t rl-d2 .
docker run --gpus all rl-d2 headline    # Track A: 5 seeds, cold start, evaluation, median/IQR
docker run --gpus all rl-d2 baseline    # stock: 5 seeds
```

Without Docker (Ubuntu 24.04, NVIDIA driver with CUDA ≥ 12.8):

```bash
bash scripts/pod_setup.sh          # locked env; rebuilds the sim-to-sim model and checks its hash
bash scripts/reproduce.sh headline
```

Individual steps:

```bash
scripts/train.sh <recipe> <seed> runs/<name> <budget_min>    # cold-start timed run
.venv/bin/python -m rl_d2.eval.time_to_bar --run runs/<name> --procs 4
.venv/bin/python scripts/profile_report.py <trace.sqlite>     # NVTX phase breakdown
.venv/bin/python scripts/make_video.py --left runs/a --right runs/b --minute 5 --out v.mp4
```

Startup is inside the clock: the wrapper wipes the Warp, Inductor/Triton and CUDA JIT
caches before starting it. Cold startup is 38 s for stock and 40 s for Track A on the
reference host, mostly MuJoCo Warp kernel compilation; a slower host CPU adds tens of
seconds to both.

## Repository layout

| path | contents |
|---|---|
| `bar/` | frozen evaluation spec, sim-to-sim model metadata and pinned hash |
| `src/rl_d2/eval/` | evaluator: GPU tracking, falls and pushes; CPU sim-to-sim; ordered checkpoint scan |
| `src/rl_d2/train/` | timing harness, stock runner, graphed runner, recipes |
| `src/rl_d2/systems/` | graph-capturable environment step, graphed PPO update, symmetry, NVTX |
| `scripts/` | reference runs, reproduction, live early stop, profiling, calibration, video |
| `tests/` | parity tests against stock mjlab and rsl_rl, mirror-map physics test, CPU unit tests |
| `results/` | raw outputs of every run quoted here |
| [`docs/benchmark.md`](docs/benchmark.md) | evaluation and timing protocol |
| [`docs/methodology.md`](docs/methodology.md) | design decisions and the reasoning behind them |
| [`docs/results.md`](docs/results.md) | every reported number with its command, commit and artifact |

## Related work

* Seo, Sferrazza, Chen, Shi, Duan, Abbeel, "Learning Sim-to-Real Humanoid Locomotion in
  15 Minutes" (arXiv:2512.01996, 2025). FastSAC and FastTD3: off-policy RL with massively
  parallel simulation trains G1 and T1 locomotion in about 15 minutes on one RTX 4090.
  FastSAC is available in [Holosoma](https://github.com/amazon-far/holosoma). The task
  definition and success criterion differ, so the numbers are not directly comparable.
* Rudin et al., "Learning to Walk in Minutes Using Massively Parallel Deep RL" (CoRL 2021).
* Mittal et al., "Symmetry Considerations for Learning Task Symmetric Robot Policies"
  (ICRA 2024).

rl-d2 is not the first fast humanoid locomotion result. What it adds is a fixed,
robustness-checked threshold with an offline evaluator, and an accounting of where
single-GPU PPO time goes.

## License and credits

Apache-2.0. Third-party code and assets are listed in [`ATTRIBUTION.md`](ATTRIBUTION.md).
