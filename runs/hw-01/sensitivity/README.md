# Torque-budget comparisons

Runs made to choose the torque budget (`docs/hardware/design-notes.md`, H21 and H22),
kept so the comparison can be redone. None of this is part of the 608-session matrix or
of the "as deployed" figures one level up.

| files | what |
|---|---|
| `harness_seeds_hard_1000_up_latency_plus_1_step.json`, `…_2_steps.json` | The released controller in Arena's plant: the 128 hardest-push sessions with 30 and 45 ms of fixed latency added. Sessions fail here (1 of 128 at +1 step). `SENSITIVITY=1 deploy/arena/run_matrix.sh` writes them |
| `gpu/stress_eval_ankle_only_seed*.json` | mjlab stress evaluation, 40 seeds, the previous build's budget (ankle pitch only): `--as-deployed --torque-fractions "default=0,ankle_pitch=0.8"` |
| `gpu/stress_eval_all_joints_90_*.json` | the same evaluation with every joint at 90% of its rating and ankle pitch at 80%: `--torque-fractions "default=0.9,ankle_pitch=0.8"` (16 seeds, pushes, training level) |

The released budget (every joint 100%, ankle pitch 80%) is `../stress_eval/stress_eval_as_deployed_*.json`.
