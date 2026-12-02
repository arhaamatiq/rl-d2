# Superseded builds of hw-01

Same policy (`hw_v3` seed 0, final checkpoint) throughout; the controller changed.
Everything here is kept as it was written. The current build is one level up.

| folder | controller | official `sim.sh --seconds 60` | in-process Arena matrix |
|---|---|---|---|
| `image-c82a020/` | arms moved by the controller after handoff; no heading hold | Mac: 2 of 20 complete, 18 stopped by the simulator's real-time deadlines (`sim/` to `sim-4/`) | 480 of 480 perturbed sessions |
| `image-7fec22a/` | + heading hold (DECISIONS H19) | Mac: 2 of 5 (`sim/`); arm64 Linux CI: 5 of 5, twice (`ci/`) | 608 of 608; its reports carry an ankle `joint_torque_limit` warning, which led to H21 |

`image-7fec22a/stress_eval_heading_hold_*.json` are mjlab evaluations made before
the judge modelled Arena's host torque clip (2 falls and 1 stop in 16,384). With
the clip modelled the same controller gives 10 falls and 8 stops
(`../stress_eval_host_clip_only_*.json`), so those earlier figures are optimistic.
