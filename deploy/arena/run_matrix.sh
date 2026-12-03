#!/usr/bin/env bash
# The in-process Arena matrix for one policy bundle: every start pose, seeded
# perturbations at two strengths, and the single-factor cases (arms hanging, waist
# locked, one and two extra control steps of latency). Writes OUT_DIR/harness/*.json,
# the files deploy/arena/tools/summarize_run.py reads.
#   deploy/arena/run_matrix.sh OUT_DIR [BUNDLE_DIR] [JOBS] [SEEDS] [HARD_SEEDS]
# PYTHON and KIT can point at another interpreter and kit copy (for example on a
# Linux machine with more cores; results match across machines to 7 digits).
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
out="${1:?output directory}"; bundle="${2:-$here/bundle}"
jobs="${3:-4}"; seeds="${4:-64}"; hard="${5:-32}"
py="${PYTHON:-$here/.venv-kit/bin/python}"; kit="${KIT:-$here/.kit/g1-builder-kit}"
mkdir -p "$out/work" "$out/harness"; out="$(cd "$out" && pwd)"; bundle="$(cd "$bundle" && pwd)"
h() { (cd /tmp && "$py" -I "$here/harness/kit_harness.py" --kit "$kit" --bundle "$bundle" --seconds 60 --jobs "$jobs" "$@"); }
h --pose all --out "$out/harness/harness_nominal.json" --save-trace "$out/work/harness_trace.npz" | cut -c1-30,60-250 | tail -7
h --pose standing --seeds "$seeds" --out "$out/harness/harness_seeds.json" | grep -E "FAIL|^passed"
h --pose standing --seeds "$hard" --hard --out "$out/harness/harness_seeds_hard.json" | grep -E "FAIL|^passed"
h --pose standing --arms hanging --out "$out/harness/harness_hanging_arms.json" | tail -1
h --pose standing --lock-waist --out "$out/harness/harness_locked_waist.json" | tail -1
h --pose standing --latency-ms 30 --out "$out/harness/harness_latency_plus_1_step.json" | tail -1
h --pose standing --latency-ms 45 --out "$out/harness/harness_latency_plus_2_steps.json" | tail -1
# The same kinds of offsets with nobody pushing the robot: where the open-loop schedule
# takes it (end pose of every schedule segment), which sizes the test lane.
h --pose standing --seeds 128 --seed-start 3000 --no-pushes --out "$out/harness/harness_no_pushes.json" | grep -E "FAIL|^passed"
# The same quiet sessions with one and two extra control steps of latency: how often a
# submitted command then reaches the host asking for more than a joint's torque rating.
h --pose standing --seeds 64 --seed-start 3000 --no-pushes --latency-ms 30 --out "$out/harness/harness_no_pushes_latency_plus_1_step.json" | grep -E "FAIL|^passed"
h --pose standing --seeds 64 --seed-start 3000 --no-pushes --latency-ms 45 --out "$out/harness/harness_no_pushes_latency_plus_2_steps.json" | grep -E "FAIL|^passed"
# A larger batch on seeds the matrix above never used (1000 and up).
if [[ "${BIG:-0}" != 0 ]]; then
  h --pose standing --seeds "$BIG" --seed-start 1000 --out "$out/harness/harness_seeds_1000_up.json" | grep -E "FAIL|^passed"
  h --pose standing --seeds "$((BIG / 2))" --seed-start 1000 --hard --out "$out/harness/harness_seeds_hard_1000_up.json" | grep -E "FAIL|^passed"
fi
# Outside the matrix: the hardest pushes together with one and two extra control steps of
# latency. Sessions do fail here; the question is how the torque budget behaves when the
# joint state the controller saw is that much older than the one the host checks against.
if [[ "${SENSITIVITY:-0}" != 0 ]]; then
  mkdir -p "$out/sensitivity"
  h --pose standing --seeds 128 --seed-start 1000 --hard --latency-ms 30 --out "$out/sensitivity/harness_seeds_hard_1000_up_latency_plus_1_step.json" | grep -E "^passed"
  h --pose standing --seeds 128 --seed-start 1000 --hard --latency-ms 45 --out "$out/sensitivity/harness_seeds_hard_1000_up_latency_plus_2_steps.json" | grep -E "^passed"
fi
echo "matrix written to $out"
