#!/bin/bash
# Runs one SGLang point of profiles.toml from a fresh server start into
# artifacts/memory-design/e2e/sglang/<trace>/: the harness bundle <point>/,
# server-logs/<point>.log, metrics.jsonl (sample_metrics.py over the server's
# whole life), host-start.txt and host-end.txt (host load, memory and GPU
# processes), and harness.log.
# Usage: run_point.sh POINT TRACE LIMIT_S. LIMIT_S bounds the whole run, server
# start included; at the limit the harness is stopped and the point is invalid.
# The output directory must not exist yet: earlier evidence is moved out of the
# canonical path by hand, never overwritten. Whatever the outcome, the point's
# server processes are stopped before the script returns.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
point=$1; trace=$2; limit=$3
port=18796

# The cases' configuration (../scripts/env.sh), which the profile's server reads.
source "$REPO/tools/cases/scripts/env.sh"
export EVOSERVE_CASES_WORK
out=$EVOSERVE_ARTIFACTS_DIR/memory-design/e2e/sglang/$trace

if [ -e "$out" ]; then
  echo "run_point.sh: $out exists; move it out of the canonical path first" >&2
  exit 1
fi

# The host's measurement lock (EVOSERVE_MEASURE_LOCK), held until the script ends; a caller
# that holds it already (`flock -x LOCK run_point.sh ...`) passes its descriptor, and the
# evaluator takes it through the descriptor it inherits.
source "$REPO/tools/cases/scripts/measure_lock.sh"
hold_measure_lock || exit 1

# Host memory floor: the server's loading peak (~70 GB of weights through the
# page cache plus its processes) with a reserve for the host's other work.
available_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
if [ "$available_gb" -lt 200 ]; then
  echo "run_point.sh: ${available_gb} GB available, below the 200 GB floor" >&2
  exit 1
fi
gpu=${CUDA_VISIBLE_DEVICES:-2}
if [ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "run_point.sh: GPU $gpu is not free" >&2
  exit 1
fi

mkdir -p "$out"
host_state() {
  date -u +%FT%TZ
  uptime
  free -g
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
  ps -eo pid,etimes,cmd | grep -E 'evoserve-eval|sglang|vllm' | grep -v grep
}
host_state > "$out/host-start.txt" 2>&1

python3 "$HERE/sample_metrics.py" "http://127.0.0.1:$port/metrics" \
  "$out/metrics.jsonl" &
sampler=$!

cd "$REPO"
timeout --signal=TERM --kill-after=120 "$limit" \
  target/release/evoserve-eval run --config "$HERE/profiles.toml" "$point" \
  --output-root "$out" --launch-timeout-s 1800 > "$out/harness.log" 2>&1
status=$?
echo "exit status $status" >> "$out/harness.log"

# The harness stops its deployment; a harness stopped at the limit may leave
# the server's session behind, so every process of this port's server ends
# here: SIGTERM (SGLang writes its final lazy-compaction counters on it), then
# SIGKILL after a grace period.
pids=$(pgrep -f "sglang.launch_server.*--port $port" || true)
if [ -n "$pids" ]; then
  for pid in $pids; do kill -TERM -- "-$(ps -o pgid= -p "$pid" | tr -d ' ')" 2>/dev/null; done
  for _ in $(seq 60); do
    pgrep -f "sglang.launch_server.*--port $port" > /dev/null || break
    sleep 1
  done
  for pid in $(pgrep -f "sglang.launch_server.*--port $port"); do
    kill -KILL -- "-$(ps -o pgid= -p "$pid" | tr -d ' ')" 2>/dev/null
  done
fi
kill "$sampler" 2>/dev/null
wait "$sampler" 2>/dev/null
host_state > "$out/host-end.txt" 2>&1
exit "$status"
