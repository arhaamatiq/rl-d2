#!/usr/bin/env bash
# Run the builder kit's own simulator against submission.tar and keep everything it writes.
#   deploy/arena/run_sim.sh TAR OUT_DIR [REPEATS] [SECONDS]
# For each repeat: `bash sim.sh --seconds S`, then `bash sim.sh --seconds S --counterfactuals`,
# exactly the two commands in Arena's docs, each with --output so runs do not overwrite
# each other. The kit is used unmodified; this script only places the archive in the
# kit's containers/upload slot and collects the outputs.
#
# Docker Desktop (macOS/Windows) note: the kit refuses to start unless the sim network
# namespace contains only `lo`. If your Docker VM adds tunnel devices (tunl0, gre0, ...),
# set, once per Docker start:
#   docker run --rm --privileged --network host ros:foxy-ros-base sysctl -w net.core.fb_tunnels_only_for_init_net=1
set -uo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tar="${1:?path to submission.tar}"; out="${2:?output directory}"; repeats="${3:-1}"; seconds="${4:-60}"
kit="$here/.kit/g1-builder-kit"
"$here/fetch_kit.sh" >/dev/null
mkdir -p "$out" "$kit/containers/upload"
out="$(cd "$out" && pwd)"
rm -f "$kit/containers/upload/"*.tar "$kit/containers/upload/"*.tar.gz
cp "$tar" "$kit/containers/upload/submission.tar"
ifaces="$(docker run --rm --network none ros:foxy-ros-base python3 -c "import socket; print(','.join(sorted(n for _, n in socket.if_nameindex())))" 2>/dev/null)"
if [[ "$ifaces" != "lo" ]]; then
  echo "This Docker's isolated network has interfaces [$ifaces]; the kit needs only lo. See the note at the top of this script." >&2
  exit 2
fi
cd "$kit"
{
  echo "kit: $(basename "$kit") sha256 of zip 42b235a847bd89ff2ce63bbc56ff6c157e9fb2617abe72cb4d2fff7f2038222c"
  echo "archive: $tar sha256 $(shasum -a 256 "$tar" | cut -d' ' -f1)"
  echo "host: $(uname -srm); docker $(docker version --format '{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}')"
} > "$out/commands.txt"
for i in $(seq 1 "$repeats"); do
  run="$out/run-$(printf '%02d' "$i")"
  mkdir -p "$run"
  echo "[$(date -u +%FT%TZ)] bash sim.sh --seconds $seconds --output $run/standing" | tee -a "$out/commands.txt"
  bash sim.sh --seconds "$seconds" --output "$run/standing" > "$run/standing.log" 2>&1
  echo "  exit=$? $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'])" "$run/standing/builder-check.json" 2>/dev/null)" | tee -a "$out/commands.txt"
  echo "[$(date -u +%FT%TZ)] bash sim.sh --seconds $seconds --counterfactuals --output $run/counterfactuals" | tee -a "$out/commands.txt"
  bash sim.sh --seconds "$seconds" --counterfactuals --output "$run/counterfactuals" > "$run/counterfactuals.log" 2>&1
  echo "  exit=$? $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'])" "$run/counterfactuals/builder-check.json" 2>/dev/null)" | tee -a "$out/commands.txt"
done
rm -f "$kit/containers/upload/submission.tar"
