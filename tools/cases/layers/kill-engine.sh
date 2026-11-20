#!/bin/bash
# Case 3's last change, the engine process killed (artifacts/cases/layers/protocol.md, change 14):
# SIGKILL to one engine process of the deployment on this host, the one serving its first worker
# group (the oldest engine whose environment names the case's state directory). Prints its pid.
set -euo pipefail
REPO=${UNISERVE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}
CASES_WORK=${UNISERVE_CASES_WORK:-$REPO/target/agents/cases}
WORK=$CASES_WORK/layers
for pid in $(pgrep -o -f '^/proc/self/exe engine ' ; pgrep -f '^/proc/self/exe engine ' | sort -n); do
  if grep -qaF "$WORK/state" /proc/$pid/environ 2>/dev/null; then
    kill -KILL "$pid"
    echo "killed engine $pid: $(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null || true)"
    exit 0
  fi
done
echo "no engine of the deployment runs on $(uname -n)" >&2
exit 1
