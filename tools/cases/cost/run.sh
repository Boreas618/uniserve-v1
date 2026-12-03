#!/bin/bash
# Runs one serving-cost run of profiles.toml (protocol.md) on this host, holding the host's
# measurement lock for the whole run: `run.sh SYSTEM RUN LIMIT_S`, SYSTEM one of evoserve, vllm,
# sglang; RUN `slice` (the point `<system>-slice`) or a repetition `r1`, `r2`, `r3` (the suite
# `<system>-sweep`, its points on one server start). LIMIT_S bounds the run from the server's
# start; at the limit the harness is stopped and the run is invalid.
#
# Writes artifacts/ownership/cost/<system>/<run>/: the harness bundle of each point (`<point>/`),
# the server's log (`server-logs/`), harness.log, the resolved plan (plan.json), the build it
# measures (build.txt), the host's state before and after (host-start.txt, host-end.txt: load,
# memory, GPU processes), and for EvoServe its cost counters once a second (metrics.jsonl). The directory must not exist yet: earlier evidence is moved out of the
# canonical path by hand, never overwritten. Whatever the outcome, the run's server processes are
# stopped before the lock is released.
set -uo pipefail

# The whole run is one function, which bash reads before it runs any of it: an edit of this file
# during a run cannot change the run.
main() {
  HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  REPO=$(cd "$HERE/../../.." && pwd)
  system=$1
  run=$2
  limit=$3

  case $system in
    evoserve) pattern="evoserve serve tools/cases/cost/packages/evoserve" ;;
    vllm) pattern="vllm serve .*--port 18832" ;;
    sglang) pattern="sglang.launch_server.*--port 18833" ;;
    *) echo "run.sh: unknown system $system" >&2; exit 1 ;;
  esac
  case $run in
    slice) selection=$system-slice; reuse=() ;;
    r[0-9]) selection=$system-sweep; reuse=(--reuse-deployment) ;;
    *) echo "run.sh: unknown run $run" >&2; exit 1 ;;
  esac

  # The comparison's points run on the measurement host alone, one GPU of it.
  host=${EVOSERVE_COST_HOST:?set EVOSERVE_COST_HOST to the measurement host of the comparison}
  if [ "$(hostname)" != "$host" ]; then
    echo "run.sh: the comparison runs on $host, not $(hostname)" >&2
    exit 1
  fi
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
  # The cases' configuration (../scripts/env.sh), which the profile's servers read.
  source "$REPO/tools/cases/scripts/env.sh"
  export EVOSERVE_ROOT EVOSERVE_ARTIFACTS_DIR EVOSERVE_CASES_WORK PATH
  # The EvoServe deployment's state, temporary files and compile cache, on the host's own disk: its
  # admin socket's path stays within the 108 bytes a Unix socket address holds.
  export EVOSERVE_COST_WORK=${EVOSERVE_COST_WORK:-$EVOSERVE_CASES_STATE/cost}
  out=$EVOSERVE_ARTIFACTS_DIR/ownership/cost/$system/$run
  if [ -e "$out" ]; then
    echo "run.sh: $out exists; move it out of the canonical path first" >&2
    exit 1
  fi
  # The inputs the run reads, checked before it waits for the host: the rows the profile names
  # under EVOSERVE_ARTIFACTS_DIR and the binaries.
  for input in "$EVOSERVE_ARTIFACTS_DIR/ownership/cost/prompts/fixed-1024-1024.jsonl" \
    "$REPO/target/release/evoserve" "$REPO/target/release/evoserve-eval"; do
    if [ ! -s "$input" ]; then
      echo "run.sh: $input is missing" >&2
      exit 1
    fi
  done

  # The host's measurement lock (EVOSERVE_MEASURE_LOCK), held until the script ends: other
  # measurement points of the host wait for it, this run waits for theirs, and the evaluator
  # takes it through the descriptor it inherits.
  source "$REPO/tools/cases/scripts/measure_lock.sh"
  hold_measure_lock || exit 1

  # Host memory floor: a server's loading peak (~70 GB of weights through the page cache, its
  # processes and kernel compilation) with a reserve for the host's other work.
  available_gb=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$available_gb" -lt 200 ]; then
    echo "run.sh: ${available_gb} GB available, below the 200 GB floor" >&2
    exit 1
  fi
  # No other GPU process and no other benchmark server or harness on the host.
  if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; then
    echo "run.sh: a GPU of the host runs a process" >&2
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv >&2
    exit 1
  fi
  # A harness or server is recognized by its own argument vector, not by a substring of its command
  # line: a shell whose `-c` string or a `flock` whose queued command names a harness runs nothing
  # itself. A harness is `evoserve-eval run` or `uniserve-eval run` (argv[0] and argv[1]); an SGLang
  # server is an interpreter run with `-m sglang.launch_server`; a vLLM server is the `vllm` entry
  # point (argv[0], or argv[1] under its interpreter) followed by `serve`.
  benchmark_process() {
    local argv
    mapfile -d '' -t argv < "/proc/$1/cmdline" 2> /dev/null || return 1
    [ "${#argv[@]}" -ge 2 ] || return 1
    case "${argv[0]##*/}" in
      flock | bash | sh | dash | zsh | ssh | timeout | nohup) return 1 ;;
    esac
    case "${argv[0]##*/} ${argv[1]}" in
      "evoserve-eval run" | "uniserve-eval run" | "vllm serve") return 0 ;;
    esac
    local i
    for ((i = 0; i + 1 < ${#argv[@]}; i++)); do
      if [ "${argv[i]}" = -m ] && [ "${argv[i + 1]}" = sglang.launch_server ]; then
        return 0
      fi
      if [ "${argv[i]##*/}" = vllm ] && [ "${argv[i + 1]}" = serve ]; then
        return 0
      fi
    done
    return 1
  }
  for pid in $(pgrep -f 'evoserve-eval run|uniserve-eval run|sglang.launch_server|vllm serve'); do
    if benchmark_process "$pid"; then
      echo "run.sh: another benchmark server or harness runs on the host" >&2
      ps -o pid,etimes,cmd -p "$pid" >&2
      exit 1
    fi
  done

  mkdir -p "$out"
  host_state() {
    date -u +%FT%TZ
    uptime
    free -g
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
    ps -eo pid,etimes,cmd | grep -E 'evoserve|sglang|vllm' | grep -v -E 'grep|run.sh'
  }
  host_state > "$out/host-start.txt" 2>&1
  # The build the run measures: the tree's commit, its uncommitted changes to what the binaries are
  # built from, and the binaries' digests.
  {
    echo "commit $(git -C "$REPO" rev-parse HEAD)"
    git -C "$REPO" status --short -- backends core sdk packages cli tools/eval
    sha256sum "$REPO/target/release/evoserve" "$REPO/target/release/evoserve-eval"
  } > "$out/build.txt" 2>&1

  # A deployment's state starts empty; its compile cache is kept across runs.
  if [ "$system" = evoserve ]; then
    rm -rf "$EVOSERVE_COST_WORK/evoserve/state" "$EVOSERVE_COST_WORK/evoserve/tmp"
    mkdir -p "$EVOSERVE_COST_WORK/evoserve/state" "$EVOSERVE_COST_WORK/evoserve/tmp" \
      "$EVOSERVE_COST_WORK/cache"
  fi

  cd "$REPO"
  profile=tools/cases/cost/profiles.toml
  target/release/evoserve-eval plan --config "$profile" "$selection" > "$out/plan.json"
  # EvoServe's cost counters, scraped once a second over the server's life (metrics.jsonl): the
  # harness's own read of the deployment's store is a statement the store's SQL does not serve.
  sampler=
  if [ "$system" = evoserve ]; then
    python3 "$HERE/sample_metrics.py" http://127.0.0.1:18831/metrics "$out/metrics.jsonl" &
    sampler=$!
  fi
  timeout --signal=TERM --kill-after=120 "$limit" \
    target/release/evoserve-eval run --config "$profile" "$selection" \
    --output-root "$out" --launch-timeout-s 1800 "${reuse[@]}" > "$out/harness.log" 2>&1
  status=$?
  echo "exit status $status" >> "$out/harness.log"
  if [ -n "$sampler" ]; then
    kill "$sampler" 2>/dev/null
    wait "$sampler" 2>/dev/null
  fi

  # The harness stops its deployment; one stopped at the limit may leave the server behind, so
  # every process of this system's server ends here: SIGTERM, then SIGKILL after a grace. A server
  # in a process group of its own is signalled as a group; one in this script's group, with its
  # children, process by process.
  own=$(ps -o pgid= -p $$ | tr -d ' ')
  stop() {
    local pids group
    pids=$(pgrep -f "$pattern" || true)
    for pid in $pids; do
      group=$(ps -o pgid= -p "$pid" | tr -d ' ')
      if [ -n "$group" ] && [ "$group" != "$own" ]; then
        kill "-$1" -- "-$group" 2>/dev/null
      else
        pkill "-$1" -P "$pid" 2>/dev/null
        kill "-$1" "$pid" 2>/dev/null
      fi
    done
  }
  stop TERM
  for _ in $(seq 60); do
    pgrep -f "$pattern" > /dev/null || break
    sleep 1
  done
  stop KILL
  for _ in $(seq 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break
    sleep 1
  done
  host_state > "$out/host-end.txt" 2>&1
  echo "run.sh: released $EVOSERVE_MEASURE_LOCK at $(date -u +%FT%TZ), status $status" >&2
  exit "$status"
}

main "$@"
