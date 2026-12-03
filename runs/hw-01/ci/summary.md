### Identity

| | |
|---|---|
| repository commit of the image build | `6480e4eeff537e226c264e9659db484f0c8b21d1` |
| image id | `sha256:1912d98c133d601b1760412d7e9efeb8e9ee19140d7615f3bc9717d9faea4c05` |
| platform, entrypoint | linux/arm64, `/bin/bash /submission/entrypoint.sh` |
| `submission.tar` sha256 | `3956e42c6e2cab234db2772a4b985e0af9d765150e683a7fee77d0f5a46a1cae` |
| `submission.tar` size | 696.5 MB |
| policy (`policy.npz`) sha256 | `882e8cecf5b915813588dc5bcf05bb153689d3e09c0c5708cf2754d4d7c048e3` |

### Inference inside the arm64 container

Python 3.8.10, NumPy 1.17.4, network [98, 512, 256, 128, 29].

| | mean | 99th percentile | max | deadline |
|---|---|---|---|---|
| policy forward pass | 0.154 ms | 0.184 ms | 0.216 ms | 200 ms |
| whole controller tick | 0.280 ms | 0.324 ms | 0.368 ms | 200 ms |

### The kit's own simulator, `bash sim.sh --seconds 60`: the submitted archive, on the machine that built it

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:1912d98c133d601b1760412d7e9efeb8e9ee19140d7615f3bc9717d9faea4c05`, commit `6480e4eeff53`, policy `882e8cecf5b9`.

| run | builder-check | status | reason | simulated s | handoff s | commands | joints with warnings |
|---|---|---|---|---|---|---|---|
| sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |
| sim/run-05 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 0 |

### The kit's own simulator, `bash sim.sh --seconds 60 --counterfactuals`: the submitted archive, on the machine that built it

`sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | joints with warnings |
|---|---|---|---|---|---|---|
| standing | within_limits |  | 3001 | 60.0 | 2.0 | 0 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | no_command |  | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

