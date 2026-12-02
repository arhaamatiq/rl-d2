### Identity

| | |
|---|---|
| repository commit of the image build | `7fec22ad12976ee1943cbf6213cd972f61ffeb0a` |
| image id | `sha256:f0ee8af5c8e834fd52bd35bec11cb286b4b1174c399344e3ad801b9d17cb7d04` |
| platform, entrypoint | linux/arm64, `/bin/bash /submission/entrypoint.sh` |
| `submission.tar` sha256 | `da39aaaa30e1c65419a78546bd8c8df7e7f88217489bbd77d45282451e6542f1` |
| `submission.tar` size | 231.9 MB |
| policy (`policy.npz`) sha256 | `882e8cecf5b915813588dc5bcf05bb153689d3e09c0c5708cf2754d4d7c048e3` |

### Inference inside the arm64 container

Python 3.8.10, NumPy 1.17.4, network [98, 512, 256, 128, 29].

| | mean | 99th percentile | max | deadline |
|---|---|---|---|---|
| policy forward pass | 0.253 ms | 0.343 ms | 3.501 ms | 200 ms |
| whole controller tick | 0.359 ms | 0.577 ms | 3.686 ms | 200 ms |

### Training runs and time to the hardware bar

| run | recipe | seed | cold start | first checkpoint to pass: wall clock | training time only | iteration | later checkpoints passing | pooled failures, checkpoints past 10 min |
|---|---|---|---|---|---|---|---|---|
| `hw_v1_s0` | hw_v1 | 0 | 79 s | 8.9 min | 7.6 min | 996 | 5 of 38 | 78 of 77824 (0.10%) |
| `hw_v3_s0` | hw_v3 | 0 | 80 s | 6.9 min | 5.6 min | 727 | 6 of 39 | 48 of 79872 (0.06%) |
| `hw_v3_s1` | hw_v3 | 1 | 121 s | 13.1 min | 11.1 min | 1430 | 13 of 47 | 46 of 96256 (0.05%) |

### Submitted checkpoint in mjlab (GPU), run-1 schedule

`stress` is wider than training in every quantity except foot friction; `train` is the training randomization without its pushes. "As deployed" adds the controller's heading hold to the command, as the image does; "plain schedule" is how the hardware bar was frozen.

| schedule | randomization | pushes | robots | falls | thrash stops | base-rotation stops | failure rate | walk error m/s | turn error rad/s | stand error m/s | seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| as deployed | stress | none | 16384 | 2 | 0 | 1 | 0.018% | 0.152 | 0.187 | 0.094 | 9001–9008 |
| as deployed | train | none | 8192 | 0 | 0 | 0 | 0.000% | 0.095 | 0.133 | 0.076 | 9001–9004 |
| as deployed | stress | 0.5 m/s kicks | 2048 | 3 | 1 | 2 | 0.293% | 0.247 | 0.200 | 0.094 | 9001 |
| plain schedule | stress | none | 16384 | 5 | 1 | 0 | 0.037% | 0.150 | 0.211 | 0.095 | 9001–9008 |
| plain schedule | train | none | 8192 | 0 | 0 | 0 | 0.000% | 0.095 | 0.147 | 0.076 | 9001–9004 |
| plain schedule | stress | 0.5 m/s kicks | 2048 | 4 | 1 | 1 | 0.293% | 0.246 | 0.220 | 0.094 | 9001 |

Where the surviving robots are at the end of the schedule, as deployed (5th to 95th percentile over each batch; ahead and left of the start, heading relative to the start):

| randomization | ahead m | left m | heading rad |
|---|---|---|---|
| train | 2.75 to 4.11 | -0.54 to +0.83 | -0.21 to +0.19 |
| stress | 1.64 to 4.59 | -1.69 to +1.49 | -0.38 to +0.55 |

Margins over the surviving robots of the first stress batch (worst robot, and typical):

| quantity | worst | typical | limit |
|---|---|---|---|
| peak joint torque, fraction of profile rating | 0.90 (right_ankle_pitch) | 0.83 median | training caps torque at 0.90 of the rating, the host's clip |
| distance to a joint limit | -0.018 rad (left_ankle_roll) | 0.003 rad, 1st percentile | 0 |
| peak joint speed, fraction of rating | 1.22 (right_knee) | 0.88, 99th percentile | 1.0 (a warning on Arena) |
| thrash score, momentary | 1.86 | 0.75 median, 1.36 99th | 1.5 held for 0.5 s |
| base angular speed | 4.37 rad/s | | 6.0 rad/s |
| pelvis tilt | 0.48 rad | 0.22 rad, 99th | 1.0 rad |

### Arena's plant and checker, in-process replica

Handoff columns are the worst values in the 3 s after the host hands over, command still "stand".

| case | runs | pass | peak torque / rating | thrash peak (limit 1.5) | tilt peak rad | handoff tilt rad | handoff speed m/s | handoff drift m | runs with warnings |
|---|---|---|---|---|---|---|---|---|---|
| hanging arms | 1 | 1 | 0.91 | 0.90 | 0.12 | 0.11 | 0.24 | 0.20 | 1 |
| latency plus 1 step | 1 | 1 | 0.90 | 0.65 | 0.10 | 0.10 | 0.13 | 0.07 | 1 |
| latency plus 2 steps | 1 | 1 | 0.90 | 0.55 | 0.12 | 0.12 | 0.14 | 0.08 | 0 |
| locked waist | 1 | 1 | 0.92 | 0.84 | 0.12 | 0.09 | 0.10 | 0.06 | 1 |
| no pushes | 128 | 128 | 0.98 | 1.06 | 0.23 | 0.23 | 0.58 | 0.81 | 91 |
| nominal | 6 | 1 | 0.91 | 0.89 | 0.12 | 0.09 | 0.12 | 0.07 | 1 |
| seeds | 64 | 64 | 1.05 | 1.36 | 0.28 | 0.18 | 0.39 | 0.37 | 59 |
| seeds 1000 up | 256 | 256 | 1.01 | 1.37 | 0.28 | 0.27 | 0.75 | 0.51 | 237 |
| seeds hard | 32 | 32 | 1.11 | 1.92 | 0.34 | 0.19 | 0.36 | 0.43 | 32 |
| seeds hard 1000 up | 128 | 128 | 1.09 | 2.16 | 0.37 | 0.27 | 0.80 | 0.64 | 122 |

The warnings are the plant noting, per 2 ms substep, an ankle-pitch PD demand above the 35 N m rating between two commands (the host clips each command to 0.9 of the rating when it arrives), and in the pushed runs a knee above its speed rating. Time above the rating per 60 s run, and the smallest distance to a joint limit:

| case | ankle demand above rating: median run | worst run | peak demand | smallest joint-limit margin |
|---|---|---|---|---|
| hanging arms | 14 ms | 14 ms | 39.6 N m | 0.454 rad |
| latency plus 1 step | 8 ms | 8 ms | 35.9 N m | 0.453 rad |
| latency plus 2 steps | 0 ms | 0 ms | n/a N m | 0.436 rad |
| locked waist | 8 ms | 8 ms | 37.9 N m | 0.449 rad |
| no pushes | 6 ms | 58 ms | 44.7 N m | 0.385 rad |
| nominal | 0 ms | 8 ms | 39.6 N m | 0.453 rad |
| seeds | 24 ms | 128 ms | 48.4 N m | 0.047 rad |
| seeds 1000 up | 18 ms | 144 ms | 49.6 N m | 0.033 rad |
| seeds hard | 46 ms | 174 ms | 51.6 N m | 0.004 rad |
| seeds hard 1000 up | 38 ms | 184 ms | 50.8 N m | -0.013 rad |

Where the robot is at the end of each schedule segment, 128 sessions with sensor and plant offsets and nobody pushing (5th to 95th percentile, and the extremes):

| end of | ahead m | left m | left m, extremes | heading rad |
|---|---|---|---|---|
| stand 10 s | -0.01 to 0.21 (max 0.70) | -0.03 to +0.02 | -0.07 / +0.09 | -0.10 to +0.09 |
| walk 0.3 m/s, 5 s | 1.16 to 1.69 (max 2.30) | -0.18 to +0.26 | -0.32 / +0.45 | -0.10 to +0.09 |
| walk 0.5 m/s, 4 s | 3.04 to 3.98 (max 4.61) | -0.40 to +0.49 | -0.74 / +0.77 | -0.08 to +0.09 |
| stand 3 s | 3.37 to 4.61 (max 5.11) | -0.46 to +0.53 | -0.86 / +0.86 | -0.20 to +0.22 |
| turn left 0.4 rad/s, 6 s | 3.48 to 4.88 (max 5.37) | -0.34 to +0.90 | -0.62 / +1.30 | +2.31 to +2.51 |
| stand 3 s | 3.46 to 4.85 (max 5.36) | -0.31 to +0.93 | -0.59 / +1.33 | +2.38 to +2.61 |
| turn right 0.4 rad/s, 6 s | 3.38 to 4.97 (max 5.53) | -0.19 to +1.39 | -0.33 / +1.76 | -0.11 to +0.11 |

Tracking in Arena's plant, nominal run (mean over each segment after 1.5 s):

| command | achieved forward m/s | achieved yaw rate rad/s |
|---|---|---|
| stand | -0.000 | +0.001 |
| forward 0.3 m/s | +0.343 | -0.001 |
| forward 0.5 m/s | +0.574 | +0.007 |
| stand | -0.052 | -0.009 |
| turn +0.4 rad/s | +0.069 | +0.398 |
| stand | +0.008 | +0.016 |
| turn -0.4 rad/s | +0.072 | -0.410 |

End of the 60 s run: 4.25 m ahead of the start, +0.62 m to the side.

### The kit's own simulator, `bash sim.sh --seconds 60`: the submitted archive, on the machine that built it

2 of 5 runs reported `simulation_checks_complete`. Image `sha256:f0ee8af5c8e834fd52bd35bec11cb286b4b1174c399344e3ad801b9d17cb7d04`, commit `7fec22ad1297`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| sim/run-02 | review_required | violation | observation_timeout | 55.5 | 2.0 | 2721 | 2 |
| sim/run-03 | review_required | violation | postcheck_timeout | 42.8 | 2.0 | 2023 | 2 |
| sim/run-04 | simulation_checks_complete | within_limits |  | 59.8 | 2.0 | 2991 | 2 |
| sim/run-05 | review_required | violation | action_timeout | 15.6 | 2.0 | 509 | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: the submitted archive, on the machine that built it

`sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |
|---|---|---|---|---|---|---|
| standing | violation | observation_timeout | 1572 | 34.8 | 2.0 | 2 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | violation | loop_progress | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60`: a rebuild of the same commit, on the arm64 Linux CI runner

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:597255bc34391cb34143d4f10d381ae074e7fcbce149c960af02657eb58722b0`, commit `7fec22ad1297`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| ci/sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| ci/sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| ci/sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| ci/sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| ci/sim/run-05 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |

### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: a rebuild of the same commit, on the arm64 Linux CI runner

`ci/sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |
|---|---|---|---|---|---|---|
| standing | within_limits |  | 3001 | 60.0 | 2.0 | 2 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | no_command |  | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

