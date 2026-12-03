# Superseded builds of hw-01

Same policy (`hw_v3` seed 0, final checkpoint) throughout; the controller changed.
Everything here is kept as it was written, including each build's own `summary.md` and
its file layout (results at the top of the folder). The one edit: the build machine's
absolute checkout path in the simulator's logs and reports is replaced by `<repo>`.
The current build is one level up.

| folder | controller | Arena's `sim.sh --seconds 60` | in-process Arena matrix |
|---|---|---|---|
| `image-c82a020/` | arms moved by the controller after handoff; no heading hold | Mac: 2 of 20 complete, 18 stopped by the simulator's real-time deadlines (`sim/` to `sim-4/`) | 480 of 480 perturbed sessions |
| `image-7fec22a/` | + heading hold (design notes, H19) | Mac: 2 of 5 (`sim/`); arm64 Linux CI: 5 of 5, twice (`ci/`) | 608 of 608; its reports carry an ankle `joint_torque_limit` warning, which led to H21 |
| `image-98c2307/` | + torque budget on ankle pitch (H21) | Mac: 5 of 5, no warnings (`sim/`); arm64 Linux CI: 5 of 5, twice (`ci/`) | 608 of 608; in 2 of them one knee command asked for more than its rating, which led to H22 |

`image-7fec22a/stress_eval_heading_hold_*.json` are mjlab evaluations made before
the evaluator modelled Arena's host torque clip (2 falls and 1 stop in 16,384). With
the clip modelled the same controller gives 10 falls and 8 stops
(`../stress_eval/stress_eval_host_clip_only_*.json`), so those earlier figures are optimistic.

`image-98c2307/stress_eval_as_deployed_*.json` are that build's evaluations with the
clip modelled: 14 falls and 8 stops in 16,384.
