### Identity

| | |
|---|---|
| repository commit of the image build | `7fec22ad12976ee1943cbf6213cd972f61ffeb0a` |
| image id | `sha256:597255bc34391cb34143d4f10d381ae074e7fcbce149c960af02657eb58722b0` |
| platform, entrypoint | linux/arm64, `/bin/bash /submission/entrypoint.sh` |
| `submission.tar` sha256 | `4fa458ec2b9eded26b1ca22c9701b3641780141fc10d336c65791133197f667e` |
| `submission.tar` size | 696.5 MB |
| policy (`policy.npz`) sha256 | `882e8cecf5b915813588dc5bcf05bb153689d3e09c0c5708cf2754d4d7c048e3` |

### Inference inside the arm64 container

Python 3.8.10, NumPy 1.17.4, network [98, 512, 256, 128, 29].

| | mean | 99th percentile | max | deadline |
|---|---|---|---|---|
| policy forward pass | 0.153 ms | 0.180 ms | 0.210 ms | 200 ms |
| whole controller tick | 0.261 ms | 0.296 ms | 0.329 ms | 200 ms |

### The kit's own simulator: `bash sim.sh --seconds 60`

5 of 5 runs reported `simulation_checks_complete`.

| run | builder-check | status | reason | simulated s | handoff s | commands | warnings |
|---|---|---|---|---|---|---|---|
| sim/run-01 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| sim/run-02 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| sim/run-03 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| sim/run-04 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |
| sim/run-05 | simulation_checks_complete | within_limits |  | 60.0 | 2.0 | 3001 | 2 |

### The kit's own simulator: `bash sim.sh --seconds 60 --counterfactuals`

`sim-cf/run-01`: builder-check `review_required`.

| start pose | status | reason | commands sent | simulated s | handoff s | warnings |
|---|---|---|---|---|---|---|
| standing | within_limits |  | 3001 | 60.0 | 2.0 | 2 |
| seated | no_command |  | 0 | 0.0 | n/a | 0 |
| supine | no_command |  | 0 | 0.0 | n/a | 0 |
| prone | no_command |  | 0 | 0.0 | n/a | 0 |
| left side | no_command |  | 0 | 0.0 | n/a | 0 |
| right side | no_command |  | 0 | 0.0 | n/a | 0 |

