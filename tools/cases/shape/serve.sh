#!/bin/bash
# Serves case 2's deployment over the primary host of EVOSERVE_HOSTS, the leader, and the
# secondary host: `serve.sh serve <package> [--ready-fd N]` (../scripts/serve-two-host.sh).
CASE=shape exec "$(dirname "${BASH_SOURCE[0]}")/../scripts/serve-two-host.sh" "$@"
