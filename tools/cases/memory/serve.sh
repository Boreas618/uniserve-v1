#!/bin/bash
# Serves case 5's deployment (artifacts/cases/memory/protocol.md) on rank-0, the leader, and rank-4:
# `serve.sh serve <package> [--ready-fd N]`, the `evoserve serve` command of
# docs/configuration.md on both hosts.
#
# The first run (no daemon of the deployment on the leader) starts it fresh: it clears both hosts'
# state of the deployment, measures each host's transfer calibration where the package names it
# when the host has none (each on its GPUs 0 and 1 alone), starts the follower on rank-4 when
# the package lists it, and then serves on this host in the foreground. A later run is the
# deployment's update: it starts the follower on rank-4 first when the package lists rank-4 and no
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
WORK=$CASES_WORK/memory
if [ -n "${EVOSERVE_HOSTS:-}" ]; then
  IFS=',' read -r _primary _secondary <<< "$EVOSERVE_HOSTS"
  RANK4=${RANK4:-$_primary}
fi
PEER=${EVOSERVE_PEER:-${RANK4:-rank-4}}
NAME=memory
CALIBRATION=/var/tmp/cases-memory/transfer-calibration.json
MOONCAKE_MASTER=${EVOSERVE_MOONCAKE_MASTER:-/workspace/uniserve-v1/artifacts/native/mooncake-0.3.13.post1/bin/mooncake_master}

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
    "XDG_RUNTIME_DIR=/tmp/cases-memory-run" \
    "XDG_STATE_HOME=$WORK/state/$1" \
    "XDG_CACHE_HOME=$WORK/cache/$1" \
    "CARGO_BUILD_JOBS=48 MAX_JOBS=16"
}

# Whether a daemon of the deployment serves on host $1.
serving() {
  ssh -n "$1" "pgrep -f '^$BIN serve .*/tools/cases/memory/' > /dev/null"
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

# Starts the follower on rank-4, detached, its log under the work tree. A node joins the leader
# at its join port, which the leader binds when it starts: the follower waits until the port
# accepts, for at most ten minutes.
follow() {
  mkdir -p "$WORK/logs"
  local log=$WORK/logs/$PEER-$(date -u +%Y%m%dT%H%M%SZ).log
  local join
  join=$(grep -A3 'admin_config\]' "$package/Cargo.toml" | sed -n 's/^join = //p')
  # Only the waiting shell is in the background, so that ssh returns at once.
  ssh -n "$PEER" "mkdir -p $WORK/tmp/$PEER /tmp/cases-memory-run; cd /tmp; setsid nohup bash -c \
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
    ssh -n "$h" "pkill -TERM -f '^$BIN serve .*/tools/cases/memory/'; sleep 5; \
      for p in \$(pgrep -f 'evoserve|/proc/self/exe'); do grep -qaF $WORK/state /proc/\$p/environ 2>/dev/null && kill -9 \$p; done; true"
  done
fi

if ! serving "$host"; then
  # A fresh deployment: nothing of an earlier point's state on either host, and a buffer pool
  # trace of its own on each host, /var/tmp/cases-memory/traces/<start time>, which the packages'
  # trace path links to; the traces of the runs before go to traces/<start time>/<host> on the
  # shared file system.
  stamp=$(date -u +%Y%m%dT%H%M%SZ)
  for h in "$host" "$PEER"; do
    ssh -n "$h" "rm -rf $WORK/state/$h /tmp/cases-memory-run/evoserve; mkdir -p $WORK/tmp/$h /tmp/cases-memory-run; \
      cd /var/tmp/cases-memory 2>/dev/null && for run in \$(ls traces 2>/dev/null); do \
        mkdir -p $WORK/traces/\$run/$h && cp -r traces/\$run/. $WORK/traces/\$run/$h/ && rm -rf traces/\$run; done; \
      mkdir -p /var/tmp/cases-memory/traces/$stamp && ln -sfn /var/tmp/cases-memory/traces/$stamp /var/tmp/cases-memory/trace"
  done
  echo "serve.sh: buffer pool trace /var/tmp/cases-memory/traces/$stamp on each host" >&2
  calibrate "$host" 0,1 || exit 1
  # The remote store: a Mooncake master of its own on rank-4 for every fresh start, so no point
  # reads what an earlier one stored.
  ssh -n "$PEER" "pkill -KILL -x mooncake_master; sleep 1; mkdir -p $WORK/logs; cd /tmp; setsid nohup \
    env LD_LIBRARY_PATH=$(dirname $(dirname $MOONCAKE_MASTER))/lib $MOONCAKE_MASTER --rpc_port=50281 \
    --metrics_port=50282 --enable_http_metadata_server=false > $WORK/logs/mooncake-master-$stamp.log 2>&1 < /dev/null &"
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
# With ROLLBACK_AFTER_S set, the update is rolled back by interrupting the command that many seconds
# after it entered its trial, as an operator interrupts it; the script then ends with status 0 when
# the update rolled back and 1 when it converged first. A change that takes effect in place prints no
# phase and rolls back by its command's end too (its options set back to the current revision's).
for attempt in $(seq 1 30); do
  log=$(mktemp "$WORK/tmp/update.XXXXXX")
  env $(environment "$host") "$BIN" serve "$package" "$@" > "$log" 2>&1 &
  command=$!
  if [ -n "${ROLLBACK_AFTER_S:-}" ]; then
    # The trial begins at the phase `trial` of an update the engines prepare; a change that takes
    # effect in place (a `step` effect) prints no phase and is on trial from its submission.
    waited=0
    while kill -0 $command 2>/dev/null && ! grep -q '^evoserve: trial' "$log"; do
      if grep -q '^evoserve: updating' "$log" && ! grep -q '^evoserve: preparing' "$log"; then
        waited=$((waited + 1))
        [ $waited -ge 10 ] && break
      fi
      sleep 0.2
    done
    if kill -0 $command 2>/dev/null; then
      sleep "$ROLLBACK_AFTER_S"
      kill -INT $command 2>/dev/null
    fi
  fi
  wait $command
  status=$?
  cat "$log"
  if [ $status -ne 0 ] && grep -qiE "in progress|409" "$log"; then
    rm -f "$log"
    sleep 2
    continue
  fi
  if [ -n "${ROLLBACK_AFTER_S:-}" ]; then
    # An interrupted command ends without the revision's record: the change rolled back unless the
    # command reported it converged first.
    grep -qE '^evoserve: revision [0-9]+ converged' "$log" && status=1 || status=0
  fi
  rm -f "$log"
  exit $status
done
exit 1
