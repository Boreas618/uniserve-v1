#!/bin/bash
# The one serial runner of the case studies' benchmark points (one benchmark server and one
# driver on the cluster at a time). Its arguments are queue files in priority order; before each
# point it reads them all again and runs the first line of the first file that is not logged as
# done whose GPUs are free, so a point appended to an earlier file runs before the later files'
# points, and a point whose GPUs another track holds lets a later one run meanwhile. Each line:
# HOSTS|PROFILE|SELECTION|OUTPUT_ROOT|EXTRA ARGS, HOSTS the hosts and GPUs a point uses as
# host:gpu,gpu;host:gpu..., the driver running on the first host. Before a point: no guard flag
# on its hosts, no `hold-<host>` file beside the queues and no process on its GPUs; after it, the processes the point started and left on
# its GPUs are stopped: those younger than the point whose environment names the cases' tree
# (`target/agents/cases/`, which scripts/env.sh and the case deployments' launchers set). A process
# another track runs on a GPU it borrowed is left alone.
# Progress goes to serial.log beside this script's queue files (a point logged done by an
# earlier runner in queue-3.txt.log counts as done); a point's own log to
# <output root>/<selection>.driver.log. The runner ends when every line is done and the file
# `serial.stop` exists; otherwise it waits for more lines.
set -uo pipefail
REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
ARTIFACTS=${EVOSERVE_ARTIFACTS_DIR:-$REPO/artifacts}
C=$ARTIFACTS/cases
log=$C/serial.log

# One runner on the cluster: a second one, or one started while an earlier runner's point still
# runs, refuses to start (the lock is a directory, made atomically on the shared file system).
mkdir "$C/serial.lock" 2>/dev/null || { echo "serial.sh: $C/serial.lock exists: another runner runs" >&2; exit 1; }
echo $$ > "$C/serial.lock/pid"
trap 'rm -rf "$C/serial.lock"' EXIT

# Every line not logged as done, in priority order.
pending() {
  for queue in "$@"; do
    while IFS='|' read -r hosts profile selection root extra; do
      [[ -z "$hosts" || "$hosts" == \#* ]] && continue
      # grep reads the logs itself: a pipe into `grep -q` fails under pipefail once grep exits early.
      if grep -qsF "done $selection $profile " "$log" "$C/queue-3.txt.log"; then continue; fi
      echo "$hosts|$profile|$selection|$root|$extra"
    done < "$queue"
  done
}

# Whether every GPU of a point's hosts (host:gpu,gpu;host:gpu...) is free: no guard flag on its
# hosts and no process on its GPUs.
free() {
  local entry h gpus n
  IFS=';' read -r -a list <<< "$1"
  for entry in "${list[@]}"; do
    h=${entry%%:*}; gpus=${entry#*:}
    [ -e "$ARTIFACTS/hosts/stop-$h" ] && return 1
    # A host another track's window holds (`hold-<host>` beside the queues) takes no point.
    [ -e "$C/hold-$h" ] && return 1
    n=$(ssh -n "$h" "nvidia-smi -i $gpus --query-compute-apps=pid --format=csv,noheader | wc -l")
    [ "$n" != "0" ] && return 1
  done
  return 0
}

while true; do
  # The first pending point whose GPUs are free runs: a point whose GPUs another track holds waits
  # while a later one runs on free GPUs, so the points' GPUs stay busy, one point at a time.
  mapfile -t candidates < <(pending "$@")
  if [ ${#candidates[@]} = 0 ]; then
    [ -e "$C/serial.stop" ] && break
    sleep 60
    continue
  fi
  line=
  for candidate in "${candidates[@]}"; do
    if free "${candidate%%|*}"; then line=$candidate; break; fi
  done
  if [ -z "$line" ]; then sleep 30; continue; fi
  IFS='|' read -r hosts profile selection root extra <<< "$line"
  IFS=';' read -r -a list <<< "$hosts"
  mkdir -p "$root"
  first=${list[0]%%:*}
  started=$(date +%s)
  echo "start $selection $profile $(date -u +%FT%TZ)" >> "$log"
  ssh -n "$first" "cd /tmp; $C/scripts/bench.sh $profile $selection $root $extra" > "$root/$selection.driver.log" 2>&1
  status=$?
  for entry in "${list[@]}"; do
    h=${entry%%:*}; gpus=${entry#*:}
    ssh -n "$h" "now=\$(date +%s); for p in \$(nvidia-smi -i $gpus --query-compute-apps=pid --format=csv,noheader); do age=\$(ps -o etimes= -p \$p) || continue; if [ \$age -le \$((now - $started)) ] && tr '\\0' '\\n' < /proc/\$p/environ | grep -q /target/agents/cases/; then kill -9 \$p; fi; done; $ARTIFACTS/buffer-pool/scripts/release-nccl-shm.sh >/dev/null 2>&1; true"
  done
  echo "done $selection $profile status=$status $(date -u +%FT%TZ) $(tail -n 1 $root/$selection.driver.log)" >> "$log"
done
echo "runner end $(date -u +%FT%TZ)" >> "$log"
