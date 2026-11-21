#!/bin/bash
# Serves case 2's deployment (artifacts/cases/shape/protocol-2.md) over rank-4, the leader, and
# rank-0: `serve.sh serve <package> [--ready-fd N]`, the `evoserve serve` command of
# docs/configuration.md on both hosts.
#
# The first run (no daemon of the deployment on the leader) starts it fresh: it clears both hosts'
# state of the deployment, measures each host's transfer calibration where the package names it
# when the host has none (rank-0 on its GPUs 0 and 1 alone), starts the follower on rank-0 when
# the package lists it, and then serves on this host in the foreground. A later run is the
# deployment's update: it starts the follower on rank-0 first when the package lists rank-0 and no
# daemon of the deployment runs there (a host the change adds runs the command there, its first
# run of the name), and then runs the update on this host, ending with its status. An update
# refused because another one is in flight (the `chunk` controller's) is submitted again.
#
# The executable is the one built in the export of the tree under test (EVOSERVE_TREE). Every
# process it starts carries TMPDIR under target/agents/cases/, so the serial runner stops what a
# point leaves on its GPUs.
set -uo pipefail

REPO=${EVOSERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${EVOSERVE_CASES_WORK:-$REPO/target/agents/cases}
TOOLS_BIN=${EVOSERVE_TOOLS_BIN:-/root/.cargo/bin:/workspace/tools/uv}
TREE=${EVOSERVE_TREE:?the export of the tree under test}
BIN=${EVOSERVE_BIN:-$TREE/target/release/evoserve}
WORK=$CASES_WORK/shape
if [ -n "${EVOSERVE_HOSTS:-}" ]; then
  IFS=',' read -r _primary _secondary <<< "$EVOSERVE_HOSTS"
  RANK0=${RANK0:-${_secondary:-$_primary}}
fi
PEER=${EVOSERVE_PEER:-${RANK0:-rank-0}}
NAME=shape
CALIBRATION=/var/tmp/cases-shape/transfer-calibration.json

[ "${1:-}" = serve ] && [ -n "${2:-}" ] || { echo "usage: serve.sh serve <package> [--ready-fd N]" >&2; exit 2; }
package=$(realpath "$2")
shift 2

host=$(uname -n)
# The environment of every process of the deployment on a host: the cargo the module builds with,
# a runtime directory on the host's own storage (Unix sockets), state, caches and temporary files
# on Lustre.
environment() {
  echo "PATH=$TOOLS_BIN:$TREE/.venv/bin:/usr/local/bin:/usr/bin:/bin" \
    "TMPDIR=$WORK/tmp/$1" \
    "XDG_RUNTIME_DIR=/tmp/cases-shape-run" \
    "XDG_STATE_HOME=$WORK/state/$1" \
    "XDG_CACHE_HOME=$WORK/cache/$1" \
    "CARGO_BUILD_JOBS=48 MAX_JOBS=16"
}

# Whether a daemon of the deployment serves on host $1.
serving() {
  ssh -n "$1" "pgrep -f 'evoserve serve .*/tools/cases/shape/packages' > /dev/null"
}

# Whether the package lists host $1.
lists() {
  grep -E '^hosts = ' "$package/Cargo.toml" | grep -q "\"$1\""
}

# Measures host $1's transfer calibration when it has none, on its devices $2 (all when empty).
calibrate() {
  ssh -n "$1" "test -s $CALIBRATION" && return 0
  local devices=${2:+CUDA_VISIBLE_DEVICES=$2}
  ssh -n "$1" "mkdir -p $(dirname $CALIBRATION) $WORK/tmp/$1 && env $(environment "$1") $devices \
    $BIN storage-server calibrate --output $CALIBRATION.part --reads && mv $CALIBRATION.part $CALIBRATION"
}

# Starts the follower on rank-0, detached, its log under the work tree. A node joins the leader
# at its join port, which the leader binds when it starts: the follower waits until the port
# accepts, for at most ten minutes.
follow() {
  mkdir -p "$WORK/logs"
  local log=$WORK/logs/$PEER-$(date -u +%Y%m%dT%H%M%SZ).log
  local join
  join=$(grep -A3 'admin_config\]' "$package/Cargo.toml" | sed -n 's/^join = //p')
  # Only the waiting shell is in the background, so that ssh returns at once.
  ssh -n "$PEER" "mkdir -p $WORK/tmp/$PEER /tmp/cases-shape-run; cd /tmp; setsid nohup bash -c \
    'for second in \$(seq 600); do (exec 3<>/dev/tcp/$host/$join) 2>/dev/null && \
     exec env $(environment $PEER) CUDA_VISIBLE_DEVICES=0,1 $BIN serve $package; sleep 1; done' \
    > $log 2>&1 < /dev/null &"
  echo "serve.sh: follower on $PEER, log $log" >&2
}

# The evaluation driver starts a point's server with `--ready-fd`, and applies its changes without
# it: a start whose deployment still runs on a host (a point before it ended without its daemon)
# stops that daemon first.
start=0
for argument in "$@"; do
  [ "$argument" = --ready-fd ] && start=1
done
if [ $start = 1 ]; then
  for h in "$host" "$PEER"; do
    ssh -n "$h" "pkill -TERM -f 'evoserve serve .*/tools/cases/shape/packages'; sleep 5; \
      for p in \$(pgrep -f 'evoserve|/proc/self/exe'); do grep -qaF $WORK/state /proc/\$p/environ 2>/dev/null && kill -9 \$p; done; true"
  done
fi

if ! serving "$host"; then
  # A fresh deployment: nothing of an earlier point's state on either host, and a buffer pool
  # trace of its own on each host, /var/tmp/cases-shape/traces/<start time>, which the packages'
  # trace path links to; the traces of the runs before go to traces/<start time>/<host> on the
  # shared file system.
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  for h in "$host" "$PEER"; do
    ssh -n "$h" "rm -rf $WORK/state/$h /tmp/cases-shape-run/evoserve; mkdir -p $WORK/tmp/$h /tmp/cases-shape-run; \
      cd /var/tmp/cases-shape 2>/dev/null && for run in \$(ls traces 2>/dev/null); do \
        mkdir -p $WORK/traces/\$run/$h && cp -r traces/\$run/. $WORK/traces/\$run/$h/ && rm -rf traces/\$run; done; \
      mkdir -p /var/tmp/cases-shape/traces/$stamp && ln -sfn /var/tmp/cases-shape/traces/$stamp /var/tmp/cases-shape/trace"
  done
  echo "serve.sh: buffer pool trace /var/tmp/cases-shape/traces/$stamp on each host" >&2
  calibrate "$host" "" || exit 1
  if lists "$PEER"; then
    calibrate "$PEER" 0,1 || exit 1
    follow
  fi
  cd /tmp
  exec env $(environment "$host") "$BIN" serve "$package" "$@"
fi

if lists "$PEER" && ! serving "$PEER"; then
  calibrate "$PEER" 0,1 || exit 1
  follow
fi

cd /tmp
for attempt in $(seq 1 30); do
  output=$(env $(environment "$host") "$BIN" serve "$package" "$@" 2>&1)
  status=$?
  echo "$output"
  if [ $status -ne 0 ] && grep -qiE "in progress|409" <<< "$output"; then
    sleep 2
    continue
  fi
  exit $status
done
exit 1
