#!/bin/bash
# Serves one of case 4's deployments (artifacts/cases/bespoke/protocol.md) on this host:
# `serve.sh serve <package> [--ready-fd N]`, the `uniserve serve` command of docs/configuration.md,
# with the executable of the export of the tree under test (UNISERVE_TREE). Each start is fresh: no
# revision of an earlier point. State, caches and temporary files live on Lustre under the cases'
# tree, which the serial runner's cleanup recognizes; the runtime directory is the host's own.
set -uo pipefail
REPO=/workspace/dev/uniserve-v1
TREE=${UNISERVE_TREE:?the export of the tree under test}
WORK=$REPO/target/agents/cases/bespoke
RUNTIME=/tmp/cases-bespoke-run
[ "${1:-}" = serve ] && [ -n "${2:-}" ] || { echo "usage: serve.sh serve <package> [--ready-fd N]" >&2; exit 2; }
package=$(realpath "$2")
shift 2
rm -rf "$WORK/state" "$RUNTIME/uniserve"
mkdir -p "$WORK/tmp" "$WORK/state" "$WORK/cache" "$RUNTIME"
cd /tmp
exec env PATH=/root/.cargo/bin:/workspace/tools/uv:/usr/local/bin:/usr/bin:/bin TMPDIR=$WORK/tmp \
  XDG_RUNTIME_DIR=$RUNTIME XDG_STATE_HOME=$WORK/state XDG_CACHE_HOME=$WORK/cache \
  CARGO_BUILD_JOBS=48 MAX_JOBS=16 "$TREE/target/release/uniserve" serve "$package" "$@"
