#!/usr/bin/env bash
# Build the linux/arm64 submission image and save it as submission.tar.
#   deploy/arena/build.sh [TAG] [OUT_DIR]
# Prints the image id, platform, entrypoint and the tar's sha256, and writes them to
# OUT_DIR/image.json. Needs Docker with buildx; run on native arm64 (Apple Silicon
# or arm64 Linux) so the same machine can then run the kit's timing checks.
set -euo pipefail
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
tag="${1:-rld2-g1:hw-01}"
out="${2:-$here/out}"
"$here/fetch_kit.sh"
[[ -f "$here/bundle/policy.npz" && -f "$here/bundle/policy.json" ]] || {
  echo "no policy bundle in $here/bundle (run: python -m rl_d2.hw.export --checkpoint ... --out deploy/arena/bundle)" >&2
  exit 1
}
commit="$(git -C "$repo" rev-parse HEAD 2>/dev/null || echo unknown)"
git -C "$repo" diff --quiet -- deploy/arena src/rl_d2/hw 2>/dev/null || commit="${commit}-dirty"
mkdir -p "$out"
docker buildx build --platform linux/arm64 --load \
  --build-context "kit=$here/.kit/g1-builder-kit" \
  --build-arg "RLD2_COMMIT=$commit" \
  -f "$here/Dockerfile" -t "$tag" "$here"
inspect="$(docker image inspect "$tag" --format '{{.Os}}/{{.Architecture}} {{json .Config.Entrypoint}} {{.Id}}')"
echo "$inspect"
[[ "$inspect" == linux/arm64* ]] || { echo "image is not linux/arm64" >&2; exit 1; }
docker run --rm --network none --entrypoint /bin/bash "$tag" -c \
  "source /opt/ros/foxy/setup.bash && source /submission/install/setup.bash && cd /submission && python3 selftest.py" \
  | tee "$out/selftest.json"
docker save "$tag" -o "$out/submission.tar"
tar_sha="$(sha256 "$out/submission.tar")"
size="$(wc -c < "$out/submission.tar" | tr -d ' ')"
python3 - "$out/image.json" "$tag" "$inspect" "$tar_sha" "$size" "$commit" "$here/bundle/policy.json" <<'PY'
import json, sys
path, tag, inspect, tar_sha, size, commit, bundle = sys.argv[1:8]
platform, rest = inspect.split(" ", 1)
entrypoint, image_id = rest.rsplit(" ", 1)
info = {
  "tag": tag, "platform": platform, "entrypoint": json.loads(entrypoint), "image_id": image_id,
  "submission_tar_sha256": tar_sha, "submission_tar_bytes": int(size), "repository_commit": commit,
  "policy_sha256": json.load(open(bundle))["policy_sha256"],
}
json.dump(info, open(path, "w"), indent=1)
print(json.dumps(info, indent=1))
PY
