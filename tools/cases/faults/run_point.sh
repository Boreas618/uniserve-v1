#!/bin/bash
# Runs one point of profiles.toml (protocol.md) from a fresh deployment start into
# artifacts/ownership/faults/<run>/: the harness bundle (<point>/), the server's log (server-logs/),
# harness-<point>.log, samples-<point>.jsonl (the deployment's metrics, its GPUs and its
# processes once a second), host-start-<point>.txt and host-end-<point>.txt (host load, memory,
# GPU processes, the commit and the binaries' digests); for a remote point also the second
# host's daemon log (peer-<point>.log), its samples (peer-samples-<point>.jsonl) and its state
# before and after (peer-start-<point>.txt, peer-end-<point>.txt).
#
# Usage: run_point.sh POINT RUN LIMIT_S. RUN names the output directory (`slices`, `control`,
# `runs`); LIMIT_S bounds the whole run, the deployment's start included: at the limit the
# harness is stopped and the point is invalid. A bundle that exists is never overwritten:
# earlier evidence is moved out of the canonical path by hand. Whatever the outcome, every
# process of the point's deployment, on both hosts, is stopped before the script returns. A
# remote point (`remote-*`) runs replica 1 on a free GPU of the second host (FAULTS_PEER), whose GPU
# lock, `$EVOSERVE_GPU_LOCKS/<host>-<gpu>.lock`, it holds for the whole point. The point holds
# the host's measurement
# lock, the file EVOSERVE_MEASURE_LOCK names, for its whole run
# (tools/cases/scripts/measure_lock.sh):
#   EVOSERVE_MEASURE_LOCK=<the host's measurement lock> \
#     tools/cases/faults/run_point.sh plugin-run runs 3600
set -uo pipefail

main() {
  HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  REPO=$(cd "$HERE/../../.." && pwd)
  point=$1
  run=$2
  limit=$3
  port=18812
  join=29712

  # The cases' configuration (../scripts/env.sh); the profile reads these variables.
  source "$REPO/tools/cases/scripts/env.sh"
  export PATH EVOSERVE_CASES_STATE
  export FAULTS_WORK=${FAULTS_WORK:-$EVOSERVE_CASES_WORK/faults}
  export FAULTS_PROMPTS=${FAULTS_PROMPTS:-$EVOSERVE_ARTIFACTS_DIR/cases/prompts/fixed-512.jsonl}
  export FAULTS_BIN=${FAULTS_BIN:-$EVOSERVE_CASES_WORK/ownership-binaries/release}
  export MAX_JOBS=8 CARGO_BUILD_JOBS=16
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
  out=$EVOSERVE_ARTIFACTS_DIR/ownership/faults/$run
  remote=false
  case $point in remote-*) remote=true ;; esac

  if [ -e "$out/$point" ]; then
    echo "run_point.sh: $out/$point exists; move it out of the canonical path first" >&2
    return 1
  fi
  mkdir -p "$out"
  if ! echo "4df00392c6b7ca488698f4cb31fb5dce29b948ad4d5cff00893e6a28caca0e83  $FAULTS_PROMPTS" \
      | sha256sum -c --quiet; then
    echo "run_point.sh: $FAULTS_PROMPTS is not the protocol's prompt set" >&2
    return 1
  fi

  # The host's measurement lock (EVOSERVE_MEASURE_LOCK), held until the script ends; a caller
  # that holds it already (`flock -x LOCK run_point.sh ...`) passes its descriptor, and the
  # evaluator takes it through the descriptor it inherits.
  source "$REPO/tools/cases/scripts/measure_lock.sh"
  hold_measure_lock || return 1

  # Host memory floor (protocol.md section 9) and the host's own disk for the caches.
  available_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$available_gb" -lt 200 ]; then
    echo "run_point.sh: ${available_gb} GB available, below the 200 GB floor" >&2
    return 1
  fi
  mkdir -p "$EVOSERVE_CASES_STATE/compile-venv"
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

  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  export FAULTS_STATE=$FAULTS_WORK/state/$point-$stamp
  mkdir -p "$FAULTS_STATE"

  # A remote point's second host: a GPU of it free under its lock, held until the point ends.
  peer_args=()
  if $remote; then
    export FAULTS_PEER=${FAULTS_PEER:?set FAULTS_PEER to the second host of a remote point}
    locks=${EVOSERVE_GPU_LOCKS:?set EVOSERVE_GPU_LOCKS to the directory of the GPU locks}
    export FAULTS_PEER_RUNTIME=/tmp/faults-peer-$stamp
    peer_gpu=
    for gpu in 0 1 2 3; do
      exec {peer_lock}> "$locks/$FAULTS_PEER-$gpu.lock"
      if flock -n "$peer_lock"; then
        if [ -z "$(ssh -o BatchMode=yes "$FAULTS_PEER" nvidia-smi -i "$gpu" \
            --query-compute-apps=pid --format=csv,noheader < /dev/null)" ]; then
          peer_gpu=$gpu
          break
        fi
        flock -u "$peer_lock"
      fi
      exec {peer_lock}>&-
    done
    if [ -z "$peer_gpu" ]; then
      echo "run_point.sh: no GPU of $FAULTS_PEER is free under its lock" >&2
      return 1
    fi
    peer_args=(--peer "$FAULTS_PEER" --peer-gpu 0)
    peer_env=(env "XDG_RUNTIME_DIR=$FAULTS_PEER_RUNTIME" "XDG_STATE_HOME=$FAULTS_STATE-peer"
      "XDG_CACHE_HOME=$EVOSERVE_CASES_STATE/cache" "CUDA_VISIBLE_DEVICES=$peer_gpu"
      "CUDA_DEVICE_ORDER=PCI_BUS_ID" "HF_HUB_OFFLINE=1" "MAX_JOBS=8" "CARGO_BUILD_JOBS=16"
      "PATH=$PATH")
    ssh -o BatchMode=yes "$FAULTS_PEER" mkdir -p "$EVOSERVE_CASES_STATE/compile-venv" "$FAULTS_PEER_RUNTIME" \
      "$FAULTS_STATE-peer" < /dev/null
    # Each host's transfer calibration with NIXL's READs, on the GPU of the deployment there.
    if ! "$FAULTS_BIN/evoserve" storage-server calibrate --reads \
        --output "$EVOSERVE_CASES_STATE/calibration-faults.json" > "$out/calibration-$point.log" 2>&1 \
      || ! ssh -o BatchMode=yes "$FAULTS_PEER" "${peer_env[@]}" "$FAULTS_BIN/evoserve" storage-server \
        calibrate --reads --output "$EVOSERVE_CASES_STATE/calibration-faults.json" \
        > "$out/peer-calibration-$point.log" 2>&1 < /dev/null; then
      echo "run_point.sh: a transfer calibration failed: $out/*calibration-$point.log" >&2
      return 1
    fi
  fi

  # The packages, written again byte for byte.
  python3 "$HERE/packages.py" "$REPO" "$FAULTS_WORK/packages" "${peer_args[@]}" > /dev/null || return 1

  host_state() {
    date -u +%FT%TZ
    uname -n
    echo "commit $(git -C "$REPO" rev-parse HEAD) $(git -C "$REPO" status --short | wc -l) modified"
    sha256sum "$FAULTS_BIN/evoserve" "$FAULTS_BIN/evoserve-eval"
    echo "GPUs $CUDA_VISIBLE_DEVICES, state $FAULTS_STATE"
    uptime
    free -g
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    ps -eo pid,etimes,cmd | grep -E 'evoserve|sglang|vllm' | grep -v grep
  }
  peer_state() {
    ssh -o BatchMode=yes "$FAULTS_PEER" "date -u +%FT%TZ; uname -n; uptime; free -g; \
      nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv; \
      nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv; \
      ps -eo pid,etimes,cmd | grep -E 'evoserve' | grep -v grep" < /dev/null
  }
  host_state > "$out/host-start-$point.txt" 2>&1
  $remote && { echo "peer GPU $peer_gpu"; peer_state; } > "$out/peer-start-$point.txt" 2>&1

  python3 "$REPO/tools/cases/scripts/sample_deployment.py" "http://127.0.0.1:$port/metrics" \
    "XDG_STATE_HOME=$FAULTS_STATE" "$out/samples-$point.jsonl" &
  sampler=$!

  cd "$REPO" || return 1
  timeout --signal=TERM --kill-after=120 "$limit" \
    "$FAULTS_BIN/evoserve-eval" run --config "$HERE/profiles.toml" "$point" \
    --output-root "$out" --launch-timeout-s 1800 > "$out/harness-$point.log" 2>&1 &
  harness=$!

  # The second host's daemon joins the leader once the leader's join listener is bound, which
  # the leader does as it starts, before it loads anything; it serves the same package, from
  # the shared file system, under a runtime directory of its own there.
  if $remote; then
    for _ in $(seq 300); do
      (echo > "/dev/tcp/127.0.0.1/$join") 2> /dev/null && break
      kill -0 "$harness" 2> /dev/null || break
      sleep 1
    done
    ssh -o BatchMode=yes "$FAULTS_PEER" "${peer_env[@]}" "$FAULTS_BIN/evoserve" serve \
      "$FAULTS_WORK/packages/remote/base" > "$out/peer-$point.log" 2>&1 < /dev/null &
    peer=$!
    ssh -o BatchMode=yes "$FAULTS_PEER" "${peer_env[@]}" python3 \
      "$REPO/tools/cases/scripts/sample_deployment.py" "http://127.0.0.1:1/none" \
      "XDG_RUNTIME_DIR=$FAULTS_PEER_RUNTIME" /dev/stdout > "$out/peer-samples-$point.jsonl" \
      2> /dev/null < /dev/null &
    peer_sampler=$!
  fi

  wait "$harness"
  status=$?
  echo "exit status $status" >> "$out/harness-$point.log"

  # The harness stops its deployment; one stopped at the limit may leave it behind, so every
  # process whose environment names this point's state directory ends here: SIGTERM, then
  # SIGKILL after a grace period. The second host's daemon ends when the leader's connection
  # closes; what is left of it there is stopped the same way, and counted.
  ours() {
    for pid in $(ls /proc | grep -E '^[0-9]+$'); do
      grep -qaF "XDG_STATE_HOME=$FAULTS_STATE" "/proc/$pid/environ" 2>/dev/null && echo "$pid"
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
  kill -TERM "$sampler" 2>/dev/null
  wait "$sampler" 2>/dev/null
  host_state > "$out/host-end-$point.txt" 2>&1
  if $remote; then
    # The second host's daemon is given 120 s to follow its leader out.
    for _ in $(seq 120); do
      kill -0 "$peer" 2> /dev/null || break
      sleep 1
    done
    ssh -o BatchMode=yes "$FAULTS_PEER" "pkill -f -TERM 'sample_deployment.py.*$FAULTS_PEER_RUNTIME'" \
      < /dev/null
    { echo "peer GPU $peer_gpu"; peer_state; echo "processes left under $FAULTS_PEER_RUNTIME:";
      ssh -o BatchMode=yes "$FAULTS_PEER" "for p in \$(ls /proc | grep -E ^[0-9]+\$); do \
        tr '\\0' '\\n' < /proc/\$p/environ 2>/dev/null | grep -qxF 'XDG_RUNTIME_DIR=$FAULTS_PEER_RUNTIME' \
        && ps -o pid,etimes,cmd -p \$p | tail -1; done" < /dev/null; } \
      > "$out/peer-end-$point.txt" 2>&1
    ssh -o BatchMode=yes "$FAULTS_PEER" "for p in \$(ls /proc | grep -E ^[0-9]+\$); do \
      tr '\\0' '\\n' < /proc/\$p/environ 2>/dev/null | grep -qxF 'XDG_RUNTIME_DIR=$FAULTS_PEER_RUNTIME' \
      && kill -KILL \$p; done; rm -rf $FAULTS_PEER_RUNTIME" < /dev/null
    kill "$peer" "$peer_sampler" 2> /dev/null
    wait "$peer" "$peer_sampler" 2> /dev/null
  fi
  return "$status"
}

main "$@"
