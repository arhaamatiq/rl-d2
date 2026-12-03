### Identity

| | |
|---|---|
| repository commit of the image build | `6480e4eeff537e226c264e9659db484f0c8b21d1` |
| image id | `sha256:7d9d820a4cd495a4084a286ccfad079768351ef21b2e584c404a95c902ffd025` |
| platform, entrypoint | linux/arm64, `/bin/bash /submission/entrypoint.sh` |
| `submission.tar` sha256 | `b2359a98a04cd369bdf116585a9794e45553b41d3eba500155201fb533742a8b` |
| `submission.tar` size | 231.9 MB |
| policy (`policy.npz`) sha256 | `882e8cecf5b915813588dc5bcf05bb153689d3e09c0c5708cf2754d4d7c048e3` |

### Inference inside the arm64 container

Python 3.8.10, NumPy 1.17.4, network [98, 512, 256, 128, 29].

| | mean | 99th percentile | max | deadline |
|---|---|---|---|---|
| policy forward pass | 0.236 ms | 0.275 ms | 0.369 ms | 200 ms |
| whole controller tick | 0.335 ms | 0.412 ms | 0.887 ms | 200 ms |

### Training runs: first passage of the simulation qualification threshold

The threshold requires zero failures among 2,048 simulated robots, which is at the noise floor of a batch that size: a run first passes early and most of its later checkpoints then miss by a few robots. The time below is therefore a first-passage time, not a convergence time, and the pooled failure rate is the steadier figure.

| run | recipe | seed | cold start | first checkpoint to pass: wall clock | training time only | iteration | checkpoints past 10 min that pass | pooled failures, checkpoints past 10 min |
|---|---|---|---|---|---|---|---|---|
| `hw_v1_s0` | hw_v1 | 0 | 79 s | 8.9 min | 7.6 min | 996 | 5 of 38 | 78 of 77824 (0.10%) |
| `hw_v3_s0` | hw_v3 | 0 | 80 s | 6.9 min | 5.6 min | 727 | 6 of 39 | 48 of 79872 (0.06%) |
| `hw_v3_s1` | hw_v3 | 1 | 121 s | 13.1 min | 11.1 min | 1430 | 13 of 47 | 46 of 96256 (0.05%) |

### Released checkpoint in mjlab (GPU), test schedule

Every count is of simulated robot instances (seeds × 2,048). `stress` is wider than training in every physical and sensor parameter except foot friction; `train` is the training randomization without its pushes. "As deployed" is the robot behind Arena's host: the controller's heading hold and torque budget, then the host's own projection of every target to 90% of the joint's rating. "Host clip, no torque budget" is the same without the controller's budget, to show what that budget costs. "Plain schedule" is the training environment's own actuator model (torque capped, no host clip), which is how the qualification threshold was frozen.

| schedule | randomization | pushes | simulated robots | falls | thrash stops | base-rotation stops | failure rate | walk error m/s | turn error rad/s | stand error m/s | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as deployed | stress | none | 81920 | 43 | 7 | 36 | 0.105% | 0.155 | 0.188 | 0.097 | 9001–9040 |
| as deployed | train | none | 8192 | 0 | 0 | 0 | 0.000% | 0.097 | 0.133 | 0.077 | 9001–9004 |
| as deployed | stress | 0.5 m/s kicks | 2048 | 10 | 1 | 1 | 0.586% | 0.249 | 0.200 | 0.095 | 9001 |
| host clip, no torque budget | stress | none | 16384 | 10 | 3 | 5 | 0.110% | 0.153 | 0.188 | 0.095 | 9001–9008 |
| plain schedule | stress | none | 16384 | 5 | 1 | 0 | 0.037% | 0.150 | 0.211 | 0.095 | 9001–9008 |
| plain schedule | train | none | 8192 | 0 | 0 | 0 | 0.000% | 0.095 | 0.147 | 0.076 | 9001–9004 |
| plain schedule | stress | 0.5 m/s kicks | 2048 | 4 | 1 | 1 | 0.293% | 0.246 | 0.220 | 0.094 | 9001 |

Where the surviving robots are at the end of the schedule, as deployed (5th to 95th percentile over each batch; ahead and left of the start, heading relative to the start):

| randomization | ahead m | left m | heading rad |
|---|---|---|---|
| train | 2.74 to 4.11 | -0.55 to +0.83 | -0.21 to +0.19 |
| stress | 1.64 to 4.62 | -1.66 to +1.51 | -0.39 to +0.57 |

Margins over the surviving robots of the first stress batch (worst robot, and typical):

| quantity | worst | typical | limit |
|---|---|---|---|
| peak joint torque, fraction of profile rating | 0.90 (right_ankle_pitch) | 0.82 median | training caps torque at 0.90 of the rating, the host's clip |
| distance to a joint limit (negative: past the modelled limit) | -0.045 rad (right_ankle_pitch) | 0.000 rad, 1st percentile | 0 |
| peak joint speed, fraction of rating | 1.22 (right_knee) | 0.85, 99th percentile | 1.0 (a warning on Arena) |
| thrash score, momentary | 2.09 | 0.75 median, 1.36 99th | 1.5 held for 0.5 s |
| base angular speed | 4.09 rad/s | | 6.0 rad/s |
| pelvis tilt | 0.40 rad | 0.22 rad, 99th | 1.0 rad |

### Arena's plant and checker, in-process replica

Perturbed sessions by cohort. The qualification matrix is the first three rows; the latency rows add delay beyond the simulator's own and are reported apart from it.

| cohort | sessions | passed | sessions with a command over a joint's torque rating |
|---|---|---|---|
| standard perturbations, three pushes per session | 320 | 320 | 0 |
| harder pushes | 160 | 160 | 0 |
| no pushes | 128 | 128 | 0 |
| **qualification matrix** | **608** | **608** | **0** |
| no pushes, 1 and 2 extra control steps of latency | 128 | 128 | 6 |
| harder pushes, 1 and 2 extra control steps of latency | 256 | 255 | 112 |

Per result file. Handoff columns are the worst values in the 3 s after the host hands over, command still "stand".

| case | runs | pass | peak torque / rating | thrash peak (limit 1.5) | tilt peak rad | handoff tilt rad | handoff speed m/s | handoff drift m | runs with warnings |
|---|---|---|---|---|---|---|---|---|---|
| hanging arms | 1 | 1 | 0.86 | 0.94 | 0.12 | 0.11 | 0.24 | 0.20 | 0 |
| latency plus 1 step | 1 | 1 | 0.90 | 0.66 | 0.10 | 0.10 | 0.13 | 0.07 | 0 |
| latency plus 2 steps | 1 | 1 | 0.90 | 0.51 | 0.12 | 0.12 | 0.14 | 0.08 | 0 |
| locked waist | 1 | 1 | 0.84 | 0.86 | 0.12 | 0.09 | 0.10 | 0.06 | 0 |
| no pushes | 128 | 128 | 0.95 | 1.06 | 0.22 | 0.22 | 0.61 | 0.83 | 0 |
| no pushes latency plus 1 step | 64 | 64 | 1.01 | 1.12 | 0.26 | 0.26 | 0.81 | 0.68 | 2 |
| no pushes latency plus 2 steps | 64 | 64 | 0.97 | 1.13 | 0.27 | 0.27 | 0.96 | 0.78 | 5 |
| nominal | 6 | 1 | 0.86 | 0.94 | 0.12 | 0.09 | 0.12 | 0.07 | 0 |
| seeds | 64 | 64 | 1.02 | 1.38 | 0.27 | 0.17 | 0.46 | 0.41 | 1 |
| seeds 1000 up | 256 | 256 | 1.03 | 1.37 | 0.27 | 0.27 | 0.85 | 0.65 | 3 |
| seeds hard | 32 | 32 | 1.16 | 1.89 | 0.33 | 0.17 | 0.41 | 0.45 | 8 |
| seeds hard 1000 up | 128 | 128 | 1.10 | 2.16 | 0.37 | 0.27 | 0.86 | 0.79 | 25 |

Torque, as fractions of each joint's rating (the tightest joint is ankle pitch throughout). "Requested" is the PD demand of each submitted command at the moment the host receives it: above 1.0 the simulator records a warning, and the kit's checker can be configured to stop. "In the plant" is the demand between commands, every 2 ms, after the host's own clip at 0.9.

| case | requested, worst command | runs with a command over the rating | such commands | in the plant, peak | time over the rating per run: median | worst run | smallest joint-limit margin (negative: past the limit) |
|---|---|---|---|---|---|---|---|
| hanging arms | 0.80 | 0 | 0 | 0.86 | 0 ms | 0 ms | 0.447 rad |
| latency plus 1 step | 0.93 | 0 | 0 | 0.90 | 0 ms | 0 ms | 0.441 rad |
| latency plus 2 steps | 0.91 | 0 | 0 | 0.90 | 0 ms | 0 ms | 0.440 rad |
| locked waist | 0.80 | 0 | 0 | 0.85 | 0 ms | 0 ms | 0.442 rad |
| no pushes | 0.84 | 0 | 0 | 0.96 | 0 ms | 0 ms | 0.385 rad |
| no pushes latency plus 1 step | 1.00 | 1 | 1 | 1.01 | 0 ms | 6 ms | 0.059 rad |
| no pushes latency plus 2 steps | 1.06 | 5 | 6 | 0.97 | 0 ms | 0 ms | 0.025 rad |
| nominal | 0.80 | 0 | 0 | 0.86 | 0 ms | 0 ms | 0.447 rad |
| seeds | 0.84 | 0 | 0 | 1.03 | 0 ms | 6 ms | 0.046 rad |
| seeds 1000 up | 0.92 | 0 | 0 | 1.05 | 0 ms | 6 ms | 0.033 rad |
| seeds hard | 0.98 | 0 | 0 | 1.16 | 0 ms | 16 ms | 0.001 rad |
| seeds hard 1000 up | 0.99 | 0 | 0 | 1.12 | 0 ms | 16 ms | -0.013 rad |

Outside the matrix: the hardest pushes together with extra latency. Sessions fail here, and commands reach the host over a rating, because the joint state the controller budgeted against is one or two control steps old by the time the command arrives.

| case | runs | pass | runs with a command over a rating | requested, worst command | tilt peak rad |
|---|---|---|---|---|---|
| seeds hard 1000 up latency plus 1 step | 128 | 127 | 29 | 1.31 | 1.39 |
| seeds hard 1000 up latency plus 2 steps | 128 | 128 | 83 | 1.69 | 0.52 |

Where the robot is at the end of each schedule segment, 128 sessions with sensor and plant offsets and nobody pushing (5th to 95th percentile, and the extremes):

| end of | ahead m | left m | left m, extremes | heading rad |
|---|---|---|---|---|
| stand 10 s | -0.01 to 0.18 (max 0.74) | -0.03 to +0.02 | -0.07 / +0.06 | -0.12 to +0.09 |
| walk 0.3 m/s, 5 s | 1.16 to 1.68 (max 2.30) | -0.18 to +0.26 | -0.33 / +0.42 | -0.10 to +0.09 |
| walk 0.5 m/s, 4 s | 3.03 to 4.04 (max 4.59) | -0.41 to +0.50 | -0.76 / +0.77 | -0.08 to +0.09 |
| stand 3 s | 3.36 to 4.62 (max 5.08) | -0.47 to +0.56 | -1.01 / +0.85 | -0.20 to +0.24 |
| turn left 0.4 rad/s, 6 s | 3.45 to 4.87 (max 5.32) | -0.36 to +0.90 | -0.66 / +1.25 | +2.31 to +2.51 |
| stand 3 s | 3.43 to 4.85 (max 5.30) | -0.33 to +0.94 | -0.63 / +1.27 | +2.38 to +2.61 |
| turn right 0.4 rad/s, 6 s | 3.34 to 5.00 (max 5.47) | -0.21 to +1.41 | -0.36 / +1.75 | -0.11 to +0.11 |

Tracking in Arena's plant, nominal run (mean over each segment after 1.5 s):

| command | achieved forward m/s | achieved yaw rate rad/s |
|---|---|---|
| stand | -0.000 | +0.001 |
| forward 0.3 m/s | +0.343 | -0.001 |
| forward 0.5 m/s | +0.573 | +0.007 |
| stand | -0.038 | +0.001 |
| turn +0.4 rad/s | +0.069 | +0.396 |
| stand | +0.008 | +0.016 |
| turn -0.4 rad/s | +0.072 | -0.410 |

End of the 60 s run: 4.27 m ahead of the start, +0.63 m to the side.

### The kit's own simulator, `bash sim.sh --seconds 60`: the release archive, on the machine that built it

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:7d9d820a4cd495a4084a286ccfad079768351ef21b2e584c404a95c902ffd025`, commit `6480e4eeff53`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| sim/run-01 | simulation_checks_complete | within_limits |  | 59.9 | 2.0 | 2994 | 0 |
| sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-05 | simulation_checks_complete | within_limits |  | 59.9 | 2.0 | 2996 | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: the release archive, on the machine that built it

`sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |
|---|---|---|---|---|---|---|
| standing | within_limits |  | 3001 | 60.0 | 2.0 | 0 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | no_command |  | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60`: the hosted archive, downloaded by the arm64 Linux CI runner

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:7d9d820a4cd495a4084a286ccfad079768351ef21b2e584c404a95c902ffd025`, commit `6480e4eeff53`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| hosted/sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| hosted/sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| hosted/sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| hosted/sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| hosted/sim/run-05 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60`: a rebuild of the same commit, on the arm64 Linux CI runner

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:1912d98c133d601b1760412d7e9efeb8e9ee19140d7615f3bc9717d9faea4c05`, commit `6480e4eeff53`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| ci/sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| ci/sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| ci/sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| ci/sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| ci/sim/run-05 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: a rebuild of the same commit, on the arm64 Linux CI runner

`ci/sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |
|---|---|---|---|---|---|---|
| standing | within_limits |  | 3001 | 60.0 | 2.0 | 0 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | no_command |  | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

