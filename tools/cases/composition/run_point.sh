#!/bin/bash
# Runs one selection of profiles.toml (protocol.md) from a fresh deployment start into
# artifacts/ownership/composition/<run>/: the harness bundle of each point (<point>/), the
# server's log (server-logs/), harness-<selection>.log, samples-<selection>.jsonl (the
# deployment's metrics, its GPUs and its processes once a second), host-start-<selection>.txt
# and host-end-<selection>.txt (host load, memory, GPU processes, the commit and the binaries'
# digests).
#
# Usage: run_point.sh SELECTION RUN LIMIT_S. SELECTION is a point or a suite of the profile (a
# suite's points share one deployment start); RUN names the output directory (`slices`,
# `calibration`, `r1`, `r2`, `r3`); LIMIT_S bounds the whole run, the deployment's start
# included: at the limit the harness is stopped and the run is invalid. A bundle that exists is
# never overwritten: earlier evidence is moved out of the canonical path by hand. Whatever the
# outcome, every process of the run's deployment is stopped before the script returns. The run
# holds the host's measurement lock, the file EVOSERVE_MEASURE_LOCK names, for its whole run
# (tools/cases/scripts/measure_lock.sh):
#   EVOSERVE_MEASURE_LOCK=<the host's measurement lock> \
#     tools/cases/composition/run_point.sh single-rates r1 3600
set -uo pipefail

main() {
  HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  REPO=$(cd "$HERE/../../.." && pwd)
  selection=$1
  run=$2
  limit=$3
  port=18811

  # The cases' configuration (../scripts/env.sh); the profile reads these variables.
  source "$REPO/tools/cases/scripts/env.sh"
  export PATH EVOSERVE_CASES_STATE
  export COMPOSITION_WORK=${COMPOSITION_WORK:-$EVOSERVE_CASES_WORK/composition}
  export COMPOSITION_ROWS=${COMPOSITION_ROWS:-$EVOSERVE_ARTIFACTS_DIR/cases/prompts/composition}
  export COMPOSITION_BIN=${COMPOSITION_BIN:-$EVOSERVE_CASES_WORK/ownership-binaries/release}
  export MAX_JOBS=8 CARGO_BUILD_JOBS=16
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
  out=$EVOSERVE_ARTIFACTS_DIR/ownership/composition/$run

  # The points the selection runs: a suite's, or the point itself.
  points=$(python3 - "$HERE/profiles.toml" "$selection" <<'EOF'
import sys, tomllib
profile = tomllib.load(open(sys.argv[1], "rb"))
name = sys.argv[2]
suite = profile.get("suites", {}).get(name)
print(" ".join(suite["points"] if suite else [name]))
EOF
)
  for point in $points; do
    if [ -e "$out/$point" ]; then
      echo "run_point.sh: $out/$point exists; move it out of the canonical path first" >&2
      return 1
    fi
  done
  reuse=()
  [ "$(echo "$points" | wc -w)" -gt 1 ] && reuse=(--reuse-deployment)
  mkdir -p "$out"

  # The rows the protocol fixed (manifest.json beside them).
  if ! (cd "$COMPOSITION_ROWS" && sha256sum -c --quiet <<'EOF'
4a2e338f402ffdfeec211cee1cb24ac1d3e81629699d3a8e86ba1277a87eee93  tenants.jsonl
49c599e105cec7eed8082e49203c123907aa9314c011f2d20dcc2133d1d74ba8  alone.jsonl
EOF
  ); then
    echo "run_point.sh: the rows under $COMPOSITION_ROWS are not the protocol's" >&2
    return 1
  fi

  # The host's measurement lock (EVOSERVE_MEASURE_LOCK), held until the script ends; a caller
  # that holds it already (`flock -x LOCK run_point.sh ...`) passes its descriptor, and the
  # evaluator takes it through the descriptor it inherits.
  source "$REPO/tools/cases/scripts/measure_lock.sh"
  hold_measure_lock || return 1

  # Host memory floor (protocol.md section 8): two engines' weights through the page cache and
  # the compile jobs, with a reserve for the host's other work.
  available_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$available_gb" -lt 250 ]; then
    echo "run_point.sh: ${available_gb} GB available, below the 250 GB floor" >&2
    return 1
  fi
  # The deployment's caches lie on this host's own disk (profiles.py, CACHE): its compile
  # environment and modules take tens of GB.
  mkdir -p "$EVOSERVE_CASES_STATE/compile-venv"
  free_gb=$(df -BG --output=avail "$EVOSERVE_CASES_STATE" | tail -1 | tr -dc 0-9)
  if [ "$free_gb" -lt 60 ]; then
    echo "run_point.sh: ${free_gb} GB free under $EVOSERVE_CASES_STATE, below 60 GB" >&2
    return 1
  fi
  for gpu in ${CUDA_VISIBLE_DEVICES//,/ }; do
    if [ -n "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]; then
      echo "run_point.sh: GPU $gpu is not free" >&2
      return 1
    fi
  done
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$port/health"; then
    echo "run_point.sh: port $port already serves" >&2
    return 1
  fi

  # The transfer calibration the packages name, measured on this run's GPUs: the Transfer Server
  # copies a handoff's pages by it.
  if ! "$COMPOSITION_BIN/evoserve" storage-server calibrate --output "$EVOSERVE_CASES_STATE/calibration-composition.json" \
      > "$out/calibration-$selection.log" 2>&1; then
    echo "run_point.sh: the transfer calibration failed: $out/calibration-$selection.log" >&2
    return 1
  fi

  # The packages, written again byte for byte, and a state directory of the run's own, so that
  # the start finds no revision another run left.
  python3 "$HERE/packages.py" "$REPO" "$COMPOSITION_WORK/packages" > /dev/null || return 1
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  export COMPOSITION_STATE=$COMPOSITION_WORK/state/$selection-$stamp
  mkdir -p "$COMPOSITION_STATE" "$out"

  host_state() {
    date -u +%FT%TZ
    uname -n
    echo "commit $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" status --short | wc -l) modified"
    sha256sum "$COMPOSITION_BIN/evoserve" "$COMPOSITION_BIN/evoserve-eval"
    echo "GPUs $CUDA_VISIBLE_DEVICES, state $COMPOSITION_STATE"
    uptime
    free -g
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    ps -eo pid,etimes,cmd | grep -E 'evoserve|sglang|vllm' | grep -v grep
  }
  host_state > "$out/host-start-$selection.txt" 2>&1

  python3 "$REPO/tools/cases/scripts/sample_deployment.py" "http://127.0.0.1:$port/metrics" \
    "XDG_STATE_HOME=$COMPOSITION_STATE" "$out/samples-$selection.jsonl" &
  sampler=$!

  cd "$REPO" || return 1
  timeout --signal=TERM --kill-after=120 "$limit" \
    "$COMPOSITION_BIN/evoserve-eval" run --config "$HERE/profiles.toml" "$selection" \
    --output-root "$out" --launch-timeout-s 1800 "${reuse[@]}" > "$out/harness-$selection.log" 2>&1
  status=$?
  echo "exit status $status" >> "$out/harness-$selection.log"

  # The harness stops its deployment; one stopped at the limit may leave it behind, so every
  # process whose environment names this run's state directory ends here: SIGTERM, then SIGKILL
  # after a grace period.
  ours() {
    for pid in $(ls /proc | grep -E '^[0-9]+$'); do
      grep -qaF "XDG_STATE_HOME=$COMPOSITION_STATE" "/proc/$pid/environ" 2>/dev/null && echo "$pid"
    done
  }
  left=$(ours)
  if [ -n "$left" ]; then
    echo "stopping leftover processes: $left" >> "$out/harness-$selection.log"
    kill -TERM $left 2>/dev/null
    for _ in $(seq 60); do
      [ -z "$(ours)" ] && break
      sleep 1
    done
    left=$(ours)
    [ -n "$left" ] && kill -KILL $left 2>/dev/null
  fi
  kill -TERM "$sampler" 2>/dev/null
  wait "$sampler" 2>/dev/null
  host_state > "$out/host-end-$selection.txt" 2>&1
  return "$status"
}

main "$@"
