#!/bin/bash
# Serves case 3's deployment on the primary host of EVOSERVE_HOSTS, the leader, and, while a
# package lists it, the secondary host: `serve.sh serve <package> [--ready-fd N]`
# (../scripts/serve-two-host.sh). With ROLLBACK_AFTER_S set, an update is rolled back that many
# seconds into its trial.
CASE=layers exec "$(dirname "${BASH_SOURCE[0]}")/../scripts/serve-two-host.sh" "$@"
