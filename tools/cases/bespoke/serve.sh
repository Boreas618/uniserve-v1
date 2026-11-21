#!/bin/bash
# Serves one of case 4's deployments (artifacts/cases/bespoke/protocol.md) on this host:
# `serve.sh serve <package> [--ready-fd N]`, the `evoserve serve` command of docs/configuration.md,
# with the executable of the export of the tree under test (EVOSERVE_TREE).
#
# On a fresh start (`--ready-fd`): clears prior state, archives earlier buffer-pool traces to
# Lustre, measures transfer calibration if the package names one and the host lacks it, sets
# offline Hugging Face and FFmpeg environment for video deployments, and serves in foreground.
# Without `--ready-fd`: applies `<package>` as a live update against the running deployment.
set -uo pipefail

REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
TOOLS_BIN=${EVOSERVE_TOOLS_BIN:-/root/.cargo/bin:/workspace/tools/uv}
FFMPEG_LIB=${EVOSERVE_FFMPEG_LIB:-/workspace/tools/ffmpeg-8.1.2/shared-lib}
HUB_CACHE=${HF_HUB_CACHE:-$REPO/target/agents/u8/hf-cache-ac981e}
TREE=${EVOSERVE_TREE:?the export of the tree under test}
BIN=${EVOSERVE_BIN:-$TREE/target/release/evoserve}
WORK=$CASES_WORK/bespoke
RUNTIME=/tmp/cases-bespoke-run

[ "${1:-}" = serve ] && [ -n "${2:-}" ] || {
  echo "usage: serve.sh serve <package> [--ready-fd N]" >&2
  exit 2
}
package=$(realpath "$2")
shift 2

start=0
for arg in "$@"; do
  [ "$arg" = --ready-fd ] && start=1
done

run_env() {
  env PATH="$TOOLS_BIN:/usr/local/bin:/usr/bin:/bin" \
    TMPDIR="$WORK/tmp" \
    XDG_RUNTIME_DIR="$RUNTIME" \
    XDG_STATE_HOME="$WORK/state" \
    XDG_CACHE_HOME="$WORK/cache" \
    HF_HUB_OFFLINE=1 \
    HF_HUB_CACHE="$HUB_CACHE" \
    LD_LIBRARY_PATH="$FFMPEG_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    NCCL_NVLS_ENABLE=0 \
    CARGO_BUILD_JOBS=48 \
    MAX_JOBS=16 "$@"
}

if [ $start = 1 ]; then
  for p in $(pgrep -f 'evoserve|/proc/self/exe' 2>/dev/null || true); do
    grep -qaF "$WORK/state" "/proc/$p/environ" 2>/dev/null && kill -9 "$p" 2>/dev/null || true
  done
  rm -rf "$WORK/state" "$RUNTIME/evoserve"
  mkdir -p "$WORK/tmp" "$WORK/state" "$WORK/cache" "$RUNTIME"

  # Archive previous buffer-pool traces and link a fresh trace directory for this run.
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  if [ -d /var/tmp/cases-bespoke/traces ]; then
    for old in $(ls /var/tmp/cases-bespoke/traces 2>/dev/null); do
      mkdir -p "$WORK/traces/$old/$(uname -n)"
      cp -r "/var/tmp/cases-bespoke/traces/$old/." "$WORK/traces/$old/$(uname -n)/"
      rm -rf "/var/tmp/cases-bespoke/traces/$old"
    done
  fi
  mkdir -p "/var/tmp/cases-bespoke/traces/$stamp"
  ln -sfn "/var/tmp/cases-bespoke/traces/$stamp" /var/tmp/cases-bespoke/trace

  # Calibrate transfer rates if the package references a calibration file absent on this host.
  cal=$(sed -n 's/.*transfer_calibration *= *"\([^"]*\)".*/\1/p' "$package/Cargo.toml" | head -n 1)
  if [ -n "$cal" ] && [ ! -s "$cal" ]; then
    mkdir -p "$(dirname "$cal")"
    run_env "$BIN" storage-server calibrate --output "$cal.part" --reads && mv "$cal.part" "$cal"
  fi

  cd /tmp
  exec run_env "$BIN" serve "$package" "$@"
fi

# Live update against the already-running deployment (e.g. dsv41-inherited probe attach/detach).
cd /tmp
for attempt in $(seq 1 30); do
  output=$(run_env "$BIN" serve "$package" "$@" 2>&1)
  status=$?
  echo "$output"
  if [ $status -ne 0 ] && grep -qiE "in progress|409" <<< "$output"; then
    sleep 2
    continue
  fi
  exit $status
done
exit 1
