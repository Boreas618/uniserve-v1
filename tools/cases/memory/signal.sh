#!/bin/bash
# A fault of case 5's point 3 (artifacts/cases/memory/protocol.md): signals one process of the
# deployment on a host.
#
#   signal.sh HOST KIND SIGNAL [SECONDS SIGNAL]
#
# KIND names the process: `daemon` (the state-holding process, `uniserve serve`, which serves the
# host's storage), `engine` (the oldest engine process), `connector` (the Mooncake connector the
# storage server runs as its child) or `transfer` (the Transfer Server, its other child). A process
# is the deployment's when its environment names the case's state directory. With SECONDS and a
# second SIGNAL, the second is sent that many seconds after the first (a stop and its continue).
# Prints the process signalled; fails when none matches.
set -euo pipefail
REPO=${UNISERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${UNISERVE_CASES_WORK:-$REPO/target/agents/cases}
host=$1 kind=$2 first=$3 delay=${4:-} second=${5:-}
WORK=$CASES_WORK/memory
case $kind in
  daemon) pattern='uniserve serve ' ;;
  engine) pattern='^/proc/self/exe engine ' ;;
  connector) pattern='^/proc/self/exe .*mooncake' ;;
  transfer) pattern='^/proc/self/exe .*transfer' ;;
  *) echo "signal.sh: unknown kind $kind" >&2; exit 2 ;;
esac
ssh -n "$host" "set -e; for p in \$(pgrep -f '$pattern' | sort -n); do
    if grep -qaF $WORK/state /proc/\$p/environ 2>/dev/null; then
      kill -$first \$p; echo \"$kind \$p: $first\"
      if [ -n '$delay' ]; then sleep $delay; kill -$second \$p; echo \"$kind \$p: $second after ${delay}s\"; fi
      exit 0
    fi
  done; echo 'no $kind of the deployment on $host' >&2; exit 1"
