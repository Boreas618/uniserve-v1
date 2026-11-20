#!/bin/bash
# Proves ConnectionsProof and ConnectionsStep with TLAPS.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
export PATH=$T/tlaps/bin:$T/jdk-21.0.13+9/bin:$PATH
here=$(cd "$(dirname "$0")/.." && pwd)
modules=${*:-ConnectionsProof ConnectionsStep}
cd "$here/proof"
status=0
for module in $modules; do
    tlapm -I ../model -I ../properties --threads "${TLAPS_THREADS:-16}" --stretch 6 \
        --solver "$here/scripts/z3-capped.sh \"\$file\"" "$module.tla" > "$module.log" 2>&1 || status=1
    pkill -f "tlacache/$module.tlaps/" 2>/dev/null || true
    echo "$module: $(grep -E 'obligations (proved|failed)' "$module.log" | tail -1)"
done
exit $status
