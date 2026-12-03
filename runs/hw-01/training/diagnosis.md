# Failure diagnosis

Two investigations that changed the training recipe. All robots here are simulated.

## Stress failures of `hw_v1`

Tool: `scripts/debug/hw_diag_failures.py <checkpoint> <seed> <robots>`. It replays the
stress evaluation, records each failed robot's failure type and time, and prints that
robot's sampled physical parameters next to the population's.

Recipe `hw_v1`, seed 0 (training foot friction 0.35–2.0; stress level 0.25–2.2).

### Checkpoint 35 (19.0 min), evaluation seed 9001, 2,048 robots: 5 failures

| robot | failure | time | command then | foot friction | torso mass | min kd scale |
|---|---|---|---|---|---|---|
| 348 | base yaw rate 6.2 rad/s | 40.4 s | stand | 1.93 | ×1.02 | 0.56 |
| 475 | fall | 9.8 s | stand | 2.15 | ×1.23 | 0.50 |
| 654 | fall | 21.6 s | stand | 2.08 | ×0.82 | 0.53 |
| 1266 | base yaw rate 10.8 rad/s | 24.2 s | turn 0.4 rad/s | 2.15 | ×1.11 | 0.53 |
| 1458 | fall | 22.5 s | turn 0.4 rad/s | 1.90 | ×1.28 | 0.52 |

Population: foot friction mean 1.36, 95th percentile 2.09. Gains, armature, joint
friction, damping and motor strength of the failed robots are unremarkable.

### Checkpoint 57 (30.0 min, final), evaluation seed 9002, 4,096 robots: 3 failures

| robot | failure | time | command then | foot friction |
|---|---|---|---|---|
| 1996 | base pitch rate 6.5 rad/s | 32.1 s | turn −0.4 rad/s | 2.09 |
| 3455 | base roll rate 6.1 rad/s | 6.0 s | stand | 2.07 |
| 3919 | base roll rate 6.1 rad/s | 18.1 s | walk 0.5 m/s | below 1.0 |

Surviving robots: peak base angular speed per axis, 99.9th percentile 3.1 / 2.3 / 2.7
rad/s, maximum 3.6 / 2.5 / 3.5 (limit 6.0).

### Interpretation

Seven of the eight failures are at foot friction 1.9 or above: the top 15% of the
stress range and beyond what training covered, and the failures happen while turning in
place or settling into a stand, where a foot that cannot pivot winds the body up.
Arena's simulator has foot friction 2.0, so this corner is the kit's nominal condition
(where the same policy nevertheless passed 48 of 48 perturbed runs in the kit's plant:
the stress level adds latency, noise and weaker motors on top). Recipe `hw_v2` trains on
foot friction 0.25–2.6.


## Handoff failures of `hw_v2` in Arena's plant

Tool: `deploy/arena/harness/kit_harness.py --seeds 32` (perturbed plant and sensors),
then a per-step trace of one failing seed.

`hw_v2` seed 0, final checkpoint: 29 of 32 perturbed runs pass, 15 of 16 harder ones.
The four failures:

| seed | stop | time | handoff at | foot friction | torso mass |
|---|---|---|---|---|---|
| 8 | base rotation 6.1 rad/s (falling) | 3.79 s | 2.10 s | 0.89 | ×0.93 |
| 9 | base rotation 6.2 rad/s (falling) | 3.41 s | 2.10 s | 0.60 | ×0.92 |
| 20 | base rotation 6.1 rad/s (falling) | 4.03 s | 2.10 s | 0.91 | ×0.92 |
| 9 (hard) | fall | 3.70 s | 2.10 s | 0.44 | ×0.88 |

All four are in the first two seconds after handoff, with a zero velocity command.

Where the host leaves the robot at handoff (nominal plant, mean of the last 10 steps
before handoff):

| joint | host stance | `hw_v1`/`hw_v2` default | `hw_v3` default |
|---|---|---|---|
| hip pitch | −0.40 | −0.10 | −0.312 |
| knee | +0.74 | +0.30 | +0.669 |
| ankle pitch | −0.35 | −0.20 | −0.363 |
| pelvis height | 0.756 m | about 0.79 m | 0.76 m |

Seed 9, pelvis pitch and forward speed through the takeover (command: stand):

| time | `hw_v2` pitch rad | `hw_v2` speed m/s | `hw_v1` pitch rad | `hw_v1` speed m/s |
|---|---|---|---|---|
| 2.2 s | +0.01 | −0.04 | +0.01 | −0.04 |
| 2.6 s | −0.09 | −0.26 | −0.04 | −0.10 |
| 2.8 s | −0.18 | −0.29 | −0.02 | 0.00 |
| 3.0 s | −0.14 | −0.51 | +0.02 | +0.13 |
| 3.2 s | −0.08 | −0.93 | +0.04 | +0.34 |
| 3.4 s | falling | | +0.11 | +0.33 |

Both policies stand the robot up from the crouch during the blend. One lurches forward
and recovers; the other leans back and does not. Unperturbed, the takeover drift was
9 cm (`hw_v1`) and 7 cm (`hw_v2`), so nominal runs hid it.

## Remaining stress failures of `hw_v3` seed 0, final checkpoint

`scripts/debug/hw_diag_failures.py` on the final checkpoint (`policy_0058.pt`), stress
level, 2,048 robots per seed. Population: foot friction uniform 0.25 to 2.2.

| seed | event | time | command at the time | foot friction | torso mass scale |
|---|---|---|---|---|---|
| 9001 | fall | 12.2 s | forward 0.3 m/s | 1.94 | 0.94 |
| 9003 | fall | 21.4 s | stand, just stopped from 0.5 m/s | 1.80 | 1.22 |
| 9003 | base rotation over 6 rad/s | during the first walk | forward 0.3 m/s | 2.16 | not recorded |

A fourth robot, on checkpoint k=44, tripped the thrash stop at 2.5 s with foot
friction 1.0. Three of four at friction 1.8 or more, where a fifth of the robots
live. Rerunning a checkpoint on the same seed does not reproduce the same count
(k=36: 2 failures in the scan, 0 on the rerun; k=56: 2 and 0), so these are
marginal events decided by sensor noise, concentrated at high friction, not a
fixed set of bad robots. Arena's plant has foot friction 2.0 with a different
foot contact model (four spheres per foot); there the same policy passed every
perturbed session.

