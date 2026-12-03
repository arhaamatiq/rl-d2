#!/usr/bin/env bash
# Assemble the Arena upload for a hardware run: one ZIP (deployment source and evidence)
# and one MP4.
#   deploy/arena/package.sh RUN_DIR
# RUN_DIR (for example runs/hw-01) must already hold image.json (from build.sh), the
# simulator outputs under sim/, and video.mp4. Writes RUN_DIR/rld2-g1-<run>.zip.
#
# The image archive is far over Arena's 100 MB limit (a ROS 2 Foxy base image), so the
# ZIP carries g1-runner.json: a public download URL for submission.tar plus its sha256,
# the form Arena's docs give for large images. Set ARCHIVE_URL to the permanent public
# URL before packaging; the placeholder makes the script refuse to finish.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
run="$(cd -- "${1:?run directory}" && pwd)"
name="$(basename "$run")"
url="${ARCHIVE_URL:-https://github.com/arhaamatiq/rl-d2/releases/download/$name/submission.tar}"
[[ -f "$run/image.json" ]] || { echo "missing $run/image.json (run deploy/arena/build.sh rld2-g1:$name $run)" >&2; exit 1; }
[[ -f "$run/video.mp4" ]] || { echo "missing $run/video.mp4" >&2; exit 1; }

python3 - "$run/image.json" "$run/g1-runner.json" "$url" <<'PY'
import json, sys
image = json.load(open(sys.argv[1]))
runner = {
  "schema_version": 1,
  "repository_commit": "e93c49267a7b6b905c6666c8c70668f8ee7ac397",  # builder kit revision the image was built against
  "image": {"archive_url": sys.argv[3], "sha256": image["submission_tar_sha256"]},
  "required_sensors": ["joint_state", "imu"],
}
json.dump(runner, open(sys.argv[2], "w"), indent=2)
open(sys.argv[2], "a").write("\n")
print(json.dumps(runner, indent=2))
PY

stage="$(mktemp -d)"
trap 'rm -rf "$stage"' EXIT
top="$stage/rld2-g1-$name"
mkdir -p "$top/source/deploy" "$top/source/src/rl_d2" "$top/evidence"
cp "$run/g1-runner.json" "$top/"
cp "$run/README.md" "$top/README.md"
[[ -f "$run/experiment-protocol.md" ]] && cp "$run/experiment-protocol.md" "$top/"
# Source: the deployment code, the hardware task definition and its tests, which is
# enough to rebuild the image from the bundled policy. Retraining also needs the trainer
# and the lockfile, so it needs the repository at the commit written to source/COMMIT.
# No kit files.
rsync -a --exclude '.kit' --exclude '.venv-kit' --exclude 'out' --exclude '__pycache__' \
  "$here/" "$top/source/deploy/arena/"
rsync -a --exclude '__pycache__' "$repo/src/rl_d2/hw" "$top/source/src/rl_d2/"
cp "$repo/LICENSE" "$repo/ATTRIBUTION.md" "$top/source/"
mkdir -p "$top/source/docs" "$top/source/tests"
rsync -a "$repo/docs/hardware" "$top/source/docs/"
cp "$repo"/tests/test_hw_*.py "$top/source/tests/"
git -C "$repo" rev-parse HEAD > "$top/source/COMMIT"
# Evidence: reports, guards, controller logs, image identity. Traces stay in the repo
# (they embed the kit's compiled model and are large); the MP4 is rendered from them.
for f in "$run"/image.json "$run"/selftest.json "$run"/summary.md "$run"/summary.json; do
  [[ -f "$f" ]] && cp "$f" "$top/evidence/"
done
for d in harness stress_eval; do
  [[ -d "$run/$d" ]] && rsync -a "$run/$d" "$top/evidence/"
done
# Outputs of Arena's simulator: the release archive on the build machine (sim, sim-cf),
# the hosted archive as CI downloaded it (hosted/), the CI rebuild on native arm64 Linux
# (ci/), and the harness batches outside the matrix (sensitivity/).
for d in sim sim-cf ci hosted sensitivity; do
  [[ -d "$run/$d" ]] || continue
  (cd "$run/$d" && find . \( -name 'report.json' -o -name 'builder-check.json' -o -name 'summary.json' \
     -o -name 'policy.log' -o -name 'commands.txt' -o -name 'image.json' -o -name 'selftest.json' \
     -o -name 'harness_*.json' -o -name 'SOURCE.md' \) -print0 \
     | rsync -a --from0 --files-from=- . "$top/evidence/$d/")
done
zip_path="$run/rld2-g1-$name.zip"
rm -f "$zip_path"
(cd "$stage" && zip -q -r "$zip_path" "rld2-g1-$name")
zip_bytes="$(wc -c < "$zip_path" | tr -d ' ')"
mp4_bytes="$(wc -c < "$run/video.mp4" | tr -d ' ')"
total=$((zip_bytes + mp4_bytes))
echo "zip   $zip_bytes bytes  $zip_path"
echo "mp4   $mp4_bytes bytes  $run/video.mp4"
echo "total $total bytes (limit 104857600; video limit 52428800)"
[[ "$mp4_bytes" -le 52428800 && "$total" -le 104857600 ]] || { echo "over Arena's size limits" >&2; exit 1; }
if [[ "$url" == *"/releases/download/$name/submission.tar" ]]; then
  echo "note: archive_url is the default GitHub release path. Upload $run/submission.tar there (or set ARCHIVE_URL) before submitting."
fi
