#!/bin/bash
# Serves case 5's deployment on the secondary host of HLSE_HOSTS, the leader, and the primary
# host, which also runs the deployment's Mooncake master: `serve.sh serve <package> [--ready-fd N]`
# (../scripts/serve-two-host.sh). Each host's transfer calibration is measured on its GPUs 0 and 1.
# The master is HLSE_MOONCAKE_MASTER, else `mooncake_master` on PATH (docs/mooncake.md).
master=${HLSE_MOONCAKE_MASTER:-$(command -v mooncake_master)}
[ -n "$master" ] || { echo "serve.sh: no mooncake_master on PATH; set HLSE_MOONCAKE_MASTER" >&2; exit 2; }
MOONCAKE_MASTER=$master LEADER_DEVICES=0,1 CASE=memory \
  exec "$(dirname "${BASH_SOURCE[0]}")/../scripts/serve-two-host.sh" "$@"
