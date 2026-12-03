# Reproduction: train, evaluate, build, test

Every command used for the hardware work, in the order a new run goes. `hw-02` stands
for a new run directory; `hw-01` is the released build.

To check the released policy without retraining, skip step 2 and use
`runs/hw-01/policy_checkpoint.pt` wherever a checkpoint is asked for. Steps 2 and 3 need
an NVIDIA GPU; everything from step 4 on runs on an arm64 machine with Docker.

## 0. Once per machine

```bash
# GPU machine (Ubuntu 24.04, NVIDIA driver with CUDA >= 12.8): the locked training env
uv sync --locked --extra cu128

# Build/test machine (native arm64 with Docker: Apple Silicon or arm64 Linux)
deploy/arena/fetch_kit.sh                      # Arena's builder kit, by URL and sha256
uv venv deploy/arena/.venv-kit --python 3.12   # the kit simulator's own pins
uv pip install --no-config --python deploy/arena/.venv-kit/bin/python \
  "numpy>=1.26,<3" "mujoco>=3.3.2,<3.4" "onnxruntime>=1.22,<2" "onnx>=1.17,<2" "pyyaml>=6,<7" \
  "imageio>=2.34" "imageio-ffmpeg>=0.5" "pillow>=10"
```

Docker Desktop only: the kit's simulator refuses to start unless its network
namespace contains just `lo`. If `docker run --rm --network none ros:foxy-ros-base ip -o link`
lists tunnel devices (`tunl0`, `gre0`, ...), set this once per Docker start:

```bash
docker run --rm --privileged --network host ros:foxy-ros-base sysctl -w net.core.fb_tunnels_only_for_init_net=1
```

## 1. Tests (CPU, about 15 s)

```bash
.venv/bin/python -m pytest tests/test_hw_spec.py tests/test_hw_controller.py tests/test_hw_env_parity.py -q
```

Run these after any change to `src/rl_d2/hw/spec.py`, the task or the controller.
They compare the spec with the kit's limits file, the controller's observation
with the training environment's, and mjlab's G1 with the kit's G1.

## 2. Train (one RTX 4090)

```bash
scripts/train.sh hw_v3 0 runs/hw_v3_s0 30     # recipe, seed, run dir, budget in minutes; cold caches
```

Writes a portable checkpoint every 30 s of wall time to `runs/hw_v3_s0/checkpoints/`.

## 3. Evaluate

```bash
# First passage of the qualification threshold: every checkpoint, in order, 2048 stress-randomized robots
.venv/bin/python -m rl_d2.hw.stress_eval --scan runs/hw_v3_s0

# One checkpoint in full, without and with pushes. policy_0058.pt is the last checkpoint
# of a 30-minute run; yours may be numbered differently.
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint runs/hw_v3_s0/checkpoints/policy_0058.pt --out runs/hw-02/stress_eval/stress_eval.json
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint runs/hw_v3_s0/checkpoints/policy_0058.pt --pushes --out runs/hw-02/stress_eval/stress_eval_pushes.json

# As the robot sees it behind Arena's host: heading hold, torque budget, host clip
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint runs/hw-01/policy_checkpoint.pt --as-deployed

# Sensitivity to one randomization range (here: no sensor latency)
.venv/bin/python -m rl_d2.hw.stress_eval --checkpoint ... --set "obs_lag_steps=(0,0)"
```

## 4. Export and build the image (arm64 machine)

```bash
.venv/bin/python -m rl_d2.hw.export --checkpoint runs/hw_v3_s0/checkpoints/policy_0058.pt --out deploy/arena/bundle
deploy/arena/build.sh rld2-g1:hw-02 runs/hw-02     # image, in-container self-test, submission.tar, image.json
```

## 5. Arena's checks

```bash
# In-process replica: every start pose, 64 + 32 seeded perturbed sessions, the
# single-factor cases, and (BIG=256) 256 + 128 more on fresh seeds. 4 parallel jobs.
# Results go to runs/hw-02/harness/.
BIG=256 deploy/arena/run_matrix.sh runs/hw-02 deploy/arena/bundle 4

# One case by hand
deploy/arena/.venv-kit/bin/python -I deploy/arena/harness/kit_harness.py \
  --kit deploy/arena/.kit/g1-builder-kit --bundle deploy/arena/bundle --seeds 32 --jobs 4

# Arena's own check: the kit's sim.sh, unmodified, real time. Idle machine only.
deploy/arena/run_sim.sh runs/hw-02/submission.tar runs/hw-02/sim 5 60 standing
deploy/arena/run_sim.sh runs/hw-02/submission.tar runs/hw-02/sim-cf 1 60 counterfactuals
```

The harness needs no Docker, GPU or arm64: on a Linux machine with more cores set
`PYTHON` and `KIT` and raise the job count (a 60 s session takes about 12 s per
core, and a nominal run matched the Mac's to seven digits).

A pass is `builder-check.json` → `simulation_checks_complete`. If a run stops on
`loop_progress`, `action_timeout`, `postcheck_timeout` or `checked_command_expired`,
look at the last lines of that run's `policy.log`: the controller prints how long
ago it last received a state and last sent a command. A stale state means the
simulator's own process stalled (host load), not the controller.

`--counterfactuals` is expected to end in `review_required` with this kit version: the
standing pose passes and the other five report `no_command` (design notes, H11).

```bash
python3 deploy/arena/tools/summarize_run.py runs/hw-02     # every table of the run, from its artifacts
```

## 6. Video and package

```bash
deploy/arena/.venv-kit/bin/python -I deploy/arena/tools/render_trace.py --kit deploy/arena/.kit/g1-builder-kit \
  --trace runs/hw-02/sim/run-01/standing/trace.npz --report runs/hw-02/sim/run-01/standing/report.json \
  --out runs/hw-02/video.mp4
ARCHIVE_URL=https://.../submission.tar deploy/arena/package.sh runs/hw-02     # ZIP + size check
```

The image archive is larger than Arena's 100 MB upload limit, so the ZIP carries
`g1-runner.json` (public URL + sha256) and `submission.tar` is hosted separately.

## 7. Submit

1. Host `runs/hw-02/submission.tar` at a permanent public HTTPS URL; the sha256 is in
   `image.json`. Pushing `g1-runner.json` then makes CI download that URL, check the
   hash and run Arena's simulator on those bytes. An unreachable URL fails the job.
2. Upload the ZIP and `video.mp4` to Arena as a Unitree G1 policy.
3. Send HIM the Arena link and the test protocol.

The ZIP is a deployment and evidence bundle: controller source, the hardware task
definition, tests, reports. It does not contain the trainer or the lockfile, so
retraining needs this repository at the commit named in the ZIP's `source/COMMIT`.

## 8. After a hardware run

Put the returned video and logs under `runs/hw-0N/hardware/`. Compare the logged
`rt/lowstate` and commands with the simulator trace of the same schedule
(tracking, torque, joint ranges, state-feed rate). If the robot's gains, latency
or joint friction differ from the assumptions in `design-notes.md` H3 and H8, change
`src/rl_d2/hw/spec.py` or the ranges in `env_cfg.py`, rerun from step 1.
