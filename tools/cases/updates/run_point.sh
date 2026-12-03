#!/bin/bash
# Runs one point of profiles.toml (protocol.md) from a fresh deployment start into
# artifacts/ownership/updates/<group>/: the harness bundle <point>/, server-logs/<point>.log,
# harness-<point>.log, host-start-<point>.txt and host-end-<point>.txt (host load,
# memory, GPU processes, the commit and the binaries' digests).
# Usage: run_point.sh POINT GROUP LIMIT_S. LIMIT_S bounds the whole run, the
# deployment's start included; at the limit the harness is stopped and the point is
# invalid. The point's bundle must not exist yet: earlier evidence is moved out of
# the canonical path by hand, never overwritten. Whatever the outcome, every process
# of the point's deployment is stopped before the script returns. The point holds the
# host's measurement lock, the file EVOSERVE_MEASURE_LOCK names, for its whole run
# (tools/cases/scripts/measure_lock.sh):
#   EVOSERVE_MEASURE_LOCK=<the host's measurement lock> tools/cases/updates/run_point.sh ...
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
point=$1; group=$2; limit=$3
port=18797

# The cases' configuration (../scripts/env.sh); the profile reads these variables.
source "$REPO/tools/cases/scripts/env.sh"
export PATH
out=$EVOSERVE_ARTIFACTS_DIR/ownership/updates/$group
export UPDATES_WORK=${UPDATES_WORK:-$EVOSERVE_CASES_WORK/updates}
export UPDATES_PROMPTS=${UPDATES_PROMPTS:-$EVOSERVE_ARTIFACTS_DIR/cases/prompts/fixed-512.jsonl}
export MAX_JOBS=8 CARGO_BUILD_JOBS=16
gpu=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_VISIBLE_DEVICES=$gpu

if [ -e "$out/$point" ]; then
  echo "run_point.sh: $out/$point exists; move it out of the canonical path first" >&2
  exit 1
fi
if ! echo "4df00392c6b7ca488698f4cb31fb5dce29b948ad4d5cff00893e6a28caca0e83  $UPDATES_PROMPTS" \
    | sha256sum -c --quiet; then
  echo "run_point.sh: $UPDATES_PROMPTS is not the protocol's prompt set" >&2
  exit 1
fi

# The host's measurement lock (EVOSERVE_MEASURE_LOCK), held until the script ends; a caller
# that holds it already (`flock -x LOCK run_point.sh ...`) passes its descriptor, and the
# evaluator takes it through the descriptor it inherits.
source "$REPO/tools/cases/scripts/measure_lock.sh"
hold_measure_lock || exit 1

# Host memory floor (protocol.md section 9): the weights' load through the page
# cache, the host tier and the compile jobs, with a reserve for the host's other work.
available_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$available_gb" -lt 200 ]; then
  echo "run_point.sh: ${available_gb} GB available, below the 200 GB floor" >&2
  exit 1
fi
if [ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "run_point.sh: GPU $gpu is not free" >&2
  exit 1
fi
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/health"; then
  echo "run_point.sh: port $port already serves" >&2
  exit 1
fi

# The packages, written again byte for byte, and a state directory of the point's own,
# so that the start finds no revision another point left.
python3 "$HERE/packages.py" "$REPO" "$UPDATES_WORK/packages" > /dev/null || exit 1
stamp=$(date -u +%Y%m%dT%H%M%SZ)
export UPDATES_STATE=$UPDATES_WORK/state/$point-$stamp
mkdir -p "$UPDATES_STATE" "$out"

host_state() {
  date -u +%FT%TZ
  uname -n
  echo "commit $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" status --short | wc -l) modified"
  sha256sum "$REPO/target/release/evoserve" "$REPO/target/release/evoserve-download" \
    "$REPO"/target/release/evoserve-?val
  echo "GPU $gpu, state $UPDATES_STATE"
  uptime
  free -g
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
  ps -eo pid,etimes,cmd | grep -E 'evoserve|sglang|vllm' | grep -v grep
}
host_state > "$out/host-start-$point.txt" 2>&1

cd "$REPO"
timeout --signal=TERM --kill-after=120 "$limit" \
  target/release/evoserve-?val run --config "$HERE/profiles.toml" "$point" \
  --output-root "$out" --launch-timeout-s 1800 > "$out/harness-$point.log" 2>&1
status=$?
echo "exit status $status" >> "$out/harness-$point.log"

# The harness stops its deployment; one stopped at the limit may leave it behind, so
# every process whose environment names this point's state directory ends here:
# SIGTERM, then SIGKILL after a grace period.
ours() {
  for pid in $(pgrep -f 'evoserve' 2>/dev/null); do
    grep -qaF "$UPDATES_STATE" "/proc/$pid/environ" 2>/dev/null && echo "$pid"
  done
}
left=$(ours)
if [ -n "$left" ]; then
  echo "stopping leftover processes: $left" >> "$out/harness-$point.log"
  kill -TERM $left 2>/dev/null
  for _ in $(seq 60); do
    [ -z "$(ours)" ] && break
    sleep 1
  done
  left=$(ours)
  [ -n "$left" ] && kill -KILL $left 2>/dev/null
fi
host_state > "$out/host-end-$point.txt" 2>&1
exit "$status"
