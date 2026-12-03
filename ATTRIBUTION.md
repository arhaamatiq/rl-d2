# Attribution

rl-d2 is built on the open-source projects below. All of them are used as
dependencies installed from PyPI (see `pyproject.toml` and `uv.lock`); no source is
vendored except where noted in the rsl_rl section.

| Project | License | Repository | License file | Use here |
| --- | --- | --- | --- | --- |
| mjlab | Apache-2.0 | https://github.com/mujocolab/mjlab | https://github.com/mujocolab/mjlab/blob/main/LICENSE | Task definitions, environments and the G1 flat-terrain velocity task used for training and for the frozen evaluation. |
| rsl_rl | BSD-3-Clause | https://github.com/leggedrobotics/rsl_rl | https://github.com/leggedrobotics/rsl_rl/blob/main/LICENSE | PPO implementation and actor/critic models used by the stock baseline. |
| MuJoCo | Apache-2.0 | https://github.com/google-deepmind/mujoco | https://github.com/google-deepmind/mujoco/blob/main/LICENSE | Physics engine; also the CPU simulator for the sim-to-sim check. |
| MuJoCo Warp | Apache-2.0 | https://github.com/google-deepmind/mujoco_warp | https://github.com/google-deepmind/mujoco_warp/blob/main/LICENSE | GPU-batched MuJoCo used for training and evaluation. |
| Warp | Apache-2.0 | https://github.com/NVIDIA/warp | https://github.com/NVIDIA/warp/blob/main/LICENSE.md | GPU kernel framework underlying MuJoCo Warp. |
| PyTorch | BSD-3-Clause | https://github.com/pytorch/pytorch | https://github.com/pytorch/pytorch/blob/main/LICENSE | Neural network training and inference. |

## G1 robot model

The G1 humanoid model comes from the asset zoo shipped inside mjlab
(https://github.com/mujocolab/mjlab/tree/main/src/mjlab/asset_zoo), which is derived
from MuJoCo Menagerie (https://github.com/google-deepmind/mujoco_menagerie). Menagerie
model files are distributed under BSD-3-Clause
(https://github.com/google-deepmind/mujoco_menagerie/blob/main/LICENSE; each model
directory there also carries its own license file). rl-d2 does not copy or modify
the model files; it loads them from the installed mjlab package.

## Code derived from rsl_rl

Two files reproduce the logic of rsl_rl 5.4.2 and are derived from it under
BSD-3-Clause. Each carries the upstream copyright notice in its header, and the
license text is in [`licenses/rsl_rl-BSD-3-Clause.txt`](licenses/rsl_rl-BSD-3-Clause.txt):

- `src/rl_d2/train/stock_runner.py` follows `OnPolicyRunner.learn`.
- `src/rl_d2/systems/graphed_ppo.py` follows `PPO.update`.

The first mirrors the stock training loop so the baseline measures the unmodified
algorithm; the second is a CUDA-graph version of the PPO update that is checked for
numerical parity against the original (`tests/test_graphed_ppo_parity.py`).

## Hardware track (branch `hardware`)

| Source | License | Use here |
| --- | --- | --- |
| unitree_rl_mjlab, commit `f954f6e` (https://github.com/unitreerobotics/unitree_rl_mjlab) | Apache-2.0 | `src/rl_d2/hw/mdp.py` ports its gait-clock observation and its `feet_gait`, `stand_still`, `body_orientation_l2`, `feet_clearance` and `foot_height` terms; `src/rl_d2/hw/env_cfg.py` follows its `Unitree-G1-Flat` observation set, reward set and weights, and its `HOME_KEYFRAME` default pose. Changes are listed in `docs/hardware/design-notes.md` (H3, H4, H6, H8). |
| HIM Arena G1 builder kit `e93c492-v1` (https://arena.himrobotics.com/docs/g1-policy-checks) | none stated; third-party notices inside | No kit file is committed to this repository: `deploy/arena/fetch_kit.sh` downloads the kit by URL and sha256. The image build copies its `ros2/him_safety_interfaces` message package into the image, as its template Dockerfile does, so the released image archive contains that package in compiled form; `deploy/arena/Dockerfile` and `controller/node.py` follow its `template/Dockerfile` and `template/policy.py`. The joint order, limits and gains in `src/rl_d2/hw/spec.py` are facts taken from its `hardware_constants.py` and `g1_type5.template.json`. |
| Unitree G1 MJCF and meshes inside the kit (MuJoCo Menagerie) | BSD-3-Clause (Unitree) | Used in place from the fetched kit by the test harness and the trace renderer. Not copied. |
| NVIDIA GR00T Whole-Body-Control balance model inside the kit | see the kit's `examples/policies/walker/LICENSE` | Run by the kit's own startup controller during its simulation. Not copied, not part of the released image. |
| ROS 2 Foxy base image (`ros:foxy-ros-base`) | Apache-2.0 and others | Base of the released container image. |

## Related work

Holosoma (https://github.com/amazon-far/holosoma) is a humanoid training framework and
the natural reference point for an off-policy (Track B) recipe. It is related work
only: no code from it is included or required.
