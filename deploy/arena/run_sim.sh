#!/usr/bin/env bash
# Run the builder kit's own simulator against submission.tar and keep everything it writes.
#   deploy/arena/run_sim.sh TAR OUT_DIR [REPEATS] [SECONDS] [both|standing|counterfactuals]
# For each repeat: `bash sim.sh --seconds S`, then `bash sim.sh --seconds S --counterfactuals`,
# exactly the two commands in Arena's docs, each with --output so runs do not overwrite
# each other. The last argument limits a repeat to one of the two.
#
# The kit's simulator runs in real time and stops a run if its own event loop falls
# 0.2 s behind. Run this on an otherwise idle machine. The kit is used unmodified; this
# script only places the archive in the kit's containers/upload slot and collects the
# outputs. The kit writes absolute output paths into its logs and reports; afterwards the
# checkout's own prefix in those text files is replaced by <repo>, so committed outputs
# do not carry one machine's directory layout (KEEP_ABSOLUTE_PATHS=1 skips this).
#
# Docker Desktop (macOS/Windows) note: the kit refuses to start unless the sim network
# namespace contains only `lo`. If your Docker VM adds tunnel devices (tunl0, gre0, ...),
# set, once per Docker start:
#   docker run --rm --privileged --network host ros:foxy-ros-base sysctl -w net.core.fb_tunnels_only_for_init_net=1
set -uo pipefail
sha256() { if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../.." && pwd)"
tar="${1:?path to submission.tar}"; out="${2:?output directory}"; repeats="${3:-1}"; seconds="${4:-60}"
mode="${5:-both}"
kit="$here/.kit/g1-builder-kit"
"$here/fetch_kit.sh" >/dev/null
mkdir -p "$out" "$kit/containers/upload"
out="$(cd "$out" && pwd)"
tar="$(cd "$(dirname "$tar")" && pwd)/$(basename "$tar")"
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
  echo "archive: $tar sha256 $(sha256 "$tar")"
  echo "host: $(uname -srm); docker $(docker version --format '{{.Server.Version}} {{.Server.Os}}/{{.Server.Arch}}')"
} > "$out/commands.txt"
for i in $(seq 1 "$repeats"); do
  run="$out/run-$(printf '%02d' "$i")"
  mkdir -p "$run"
  if [[ "$mode" != counterfactuals ]]; then
    echo "[$(date -u +%FT%TZ)] bash sim.sh --seconds $seconds --output $run/standing" | tee -a "$out/commands.txt"
    bash sim.sh --seconds "$seconds" --output "$run/standing" > "$run/standing.log" 2>&1
    echo "  exit=$? $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); r=json.load(open(sys.argv[2])); print(d['status'], '|', r.get('status'), r.get('reason'), 'seconds', round(r.get('seconds', 0), 1))" "$run/standing/builder-check.json" "$run/standing/report.json" 2>/dev/null)" | tee -a "$out/commands.txt"
  fi
  if [[ "$mode" != standing ]]; then
    echo "[$(date -u +%FT%TZ)] bash sim.sh --seconds $seconds --counterfactuals --output $run/counterfactuals" | tee -a "$out/commands.txt"
    bash sim.sh --seconds "$seconds" --counterfactuals --output "$run/counterfactuals" > "$run/counterfactuals.log" 2>&1
    echo "  exit=$? $(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['status'])" "$run/counterfactuals/builder-check.json" 2>/dev/null)" | tee -a "$out/commands.txt"
  fi
done
rm -f "$kit/containers/upload/submission.tar"
if [[ "${KEEP_ABSOLUTE_PATHS:-0}" == 0 ]]; then
  find "$out" -type f \( -name 'commands.txt' -o -name '*.log' -o -name 'builder-check.json' -o -name 'summary.json' \) -print0 \
    | REPO_PREFIX="$repo" xargs -0 perl -pi -e 's{\Q$ENV{REPO_PREFIX}\E}{<repo>}g'
fi
