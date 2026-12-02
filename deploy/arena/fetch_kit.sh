#!/usr/bin/env bash
# Download HIM Arena's public G1 builder kit into deploy/arena/.kit (not committed:
# the kit carries no licence of its own, only third-party notices for the files it
# bundles, so the repo records its version, URL and hash instead of its contents).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
url="https://arena.himrobotics.com/policy-contracts/g1-builder-kit-e93c492-v1.zip"
sha="42b235a847bd89ff2ce63bbc56ff6c157e9fb2617abe72cb4d2fff7f2038222c"
dest="$here/.kit"
if [[ -f "$dest/g1-builder-kit/sim.sh" && "${1:-}" != "--force" ]]; then
  echo "kit already present: $dest/g1-builder-kit"
  exit 0
fi
mkdir -p "$dest"
zip="$dest/g1-builder-kit-e93c492-v1.zip"
curl -fsSL -A "rl-d2-build" -o "$zip" "$url"
if command -v sha256sum >/dev/null 2>&1; then got="$(sha256sum "$zip" | cut -d' ' -f1)"; else got="$(shasum -a 256 "$zip" | cut -d' ' -f1)"; fi
if [[ "$got" != "$sha" ]]; then
  echo "kit sha256 mismatch: got $got, expected $sha" >&2
  echo "Arena may have published a new kit. Check the docs before changing the pin." >&2
  exit 1
fi
rm -rf "$dest/g1-builder-kit"
unzip -q "$zip" -d "$dest"
echo "kit ready: $dest/g1-builder-kit (sha256 $sha)"
