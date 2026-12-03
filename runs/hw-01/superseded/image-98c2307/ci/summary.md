### Identity

| | |
|---|---|
| repository commit of the image build | `98c230785dff7cb74c14a5f84f4f0e774ce2ccb3` |
| image id | `sha256:7d975f4ffd05ec4037fc426f2641d3e450d33cf04d5a1197035fbe721a350dfc` |
| platform, entrypoint | linux/arm64, `/bin/bash /submission/entrypoint.sh` |
| `submission.tar` sha256 | `8c81ff4e7f974562046c0fc8406a177566e57a2072d68062e727ea4a8815a06e` |
| `submission.tar` size | 696.5 MB |
| policy (`policy.npz`) sha256 | `882e8cecf5b915813588dc5bcf05bb153689d3e09c0c5708cf2754d4d7c048e3` |

### Inference inside the arm64 container

Python 3.8.10, NumPy 1.17.4, network [98, 512, 256, 128, 29].

| | mean | 99th percentile | max | deadline |
|---|---|---|---|---|
| policy forward pass | 0.153 ms | 0.179 ms | 0.204 ms | 200 ms |
| whole controller tick | 0.276 ms | 0.318 ms | 0.337 ms | 200 ms |

### The kit's own simulator, `bash sim.sh --seconds 60`: the submitted archive, on the machine that built it

5 of 5 runs reported `simulation_checks_complete`. Image `sha256:7d975f4ffd05ec4037fc426f2641d3e450d33cf04d5a1197035fbe721a350dfc`, commit `98c230785dff`, policy `882e8cecf5b9`.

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

