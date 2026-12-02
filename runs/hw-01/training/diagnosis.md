# Which robots fail under stress, and why

Tool: `scripts/debug/hw_diag_failures.py <checkpoint> <seed> <robots>`. It replays the
stress evaluation, records each failed robot's failure type and time, and prints that
robot's sampled physical parameters next to the population's.

Recipe `hw_v1`, seed 0 (training foot friction 0.35–2.0; stress level 0.25–2.2).

## Checkpoint 35 (19.0 min), evaluation seed 9001, 2,048 robots: 5 failures

| robot | failure | time | command then | foot friction | torso mass | min kd scale |
|---|---|---|---|---|---|---|
| 348 | base yaw rate 6.2 rad/s | 40.4 s | stand | 1.93 | ×1.02 | 0.56 |
| 475 | fall | 9.8 s | stand | 2.15 | ×1.23 | 0.50 |
| 654 | fall | 21.6 s | stand | 2.08 | ×0.82 | 0.53 |
| 1266 | base yaw rate 10.8 rad/s | 24.2 s | turn 0.4 rad/s | 2.15 | ×1.11 | 0.53 |
| 1458 | fall | 22.5 s | turn 0.4 rad/s | 1.90 | ×1.28 | 0.52 |

Population: foot friction mean 1.36, 95th percentile 2.09. Gains, armature, joint
friction, damping and motor strength of the failed robots are unremarkable.

## Checkpoint 57 (30.0 min, final), evaluation seed 9002, 4,096 robots: 3 failures

| robot | failure | time | command then | foot friction |
|---|---|---|---|---|
| 1996 | base pitch rate 6.5 rad/s | 32.1 s | turn −0.4 rad/s | 2.09 |
| 3455 | base roll rate 6.1 rad/s | 6.0 s | stand | 2.07 |
| 3919 | base roll rate 6.1 rad/s | 18.1 s | walk 0.5 m/s | below 1.0 |

Surviving robots: peak base angular speed per axis, 99.9th percentile 3.1 / 2.3 / 2.7
rad/s, maximum 3.6 / 2.5 / 3.5 (limit 6.0).

## Reading

Seven of the eight failures are at foot friction 1.9 or above: the top 15% of the
stress range and beyond what training covered, and the failures happen while turning in
place or settling into a stand, where a foot that cannot pivot winds the body up.
Arena's simulator has foot friction 2.0, so this corner is the kit's nominal condition
(where the same policy nevertheless passed 48 of 48 perturbed runs in the kit's plant:
the stress level adds latency, noise and weaker motors on top). Recipe `hw_v2` trains on
foot friction 0.25–2.6.
