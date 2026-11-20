#!/bin/bash
# Runs TLC on one configuration of the Registry model.
#   tlc.sh CONFIG [-- extra TLC arguments]
# With HAZARDS=Name switches on that hazard; with ONLY="Inv..." replaces
# invariants with TypeOK and ONLY; with LIVE=1 checks RegistryLiveness under
# FairSpec without symmetry.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
config=$1; shift; [ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${TLC_LOGS:-$(cd "$here/../../.." && pwd)/artifacts/verification/registry}; mkdir -p "$logs"
configs=${TLC_CONFIGS:-$here/configs}
cd "$configs"
cfg="$configs/$config.cfg"; name="$config"; spec="$config.tla"; live=()
if [ -n "${LIVE:-}" ]; then
    name="${config}Live"; spec="$logs/$name.tla"; live=(-lncheck final)
    printf -- '---- MODULE %s ----\nEXTENDS %s, RegistryLiveness\n====\n' "$name" "$config" > "$spec"
    awk '/^SPECIFICATION/ { print "SPECIFICATION FairSpec"; next }
         /^SYMMETRY/ { next }
         /^PROPERTIES/ { print; print "    R5_UnregisterFallback CallEnds StepEnds TrialDecides PrepareCompletes"; skip = 1; next }
         skip && /^    / { next } { skip = 0; print }' "$cfg" > "$logs/$name.cfg"
    cfg="$logs/$name.cfg"
fi
if [ -n "${HAZARDS:-}" ]; then
    name="$name-$HAZARDS"; sed "s/Hazards = {}/Hazards = {\"$HAZARDS\"}/" "$cfg" > "$logs/$name.cfg"; cfg="$logs/$name.cfg"
fi
if [ -n "${ONLY:-}" ]; then
    name="$name-$(echo $ONLY | tr ' ' '-')"
    awk -v only="$ONLY" '/^INVARIANTS/ { print; print "    TypeOK " only; skip = 1; next }
                         skip && /^    / { next } { skip = 0; print }' "$cfg" > "$logs/$name.cfg.tmp"
    mv "$logs/$name.cfg.tmp" "$logs/$name.cfg"; cfg="$logs/$name.cfg"
fi
log="$logs/$name.log"
states=${TLC_STATES:-$logs}; mkdir -p "$states"
"$T"/jdk-21.0.13+9/bin/java -XX:+UseParallelGC -Xmx${TLC_HEAP:-16g} \
    -DTLA-Library="$here/configs:$here/model:$here/properties:$here/proof" -cp "$T/tla2tools.jar" tlc2.TLC \
    -workers ${TLC_WORKERS:-16} -noGenerateSpecTE -metadir "$states/states-$name" -config "$cfg" "${live[@]}" "$@" "$spec" > "$log" 2>&1
status=$?
rm -rf "$states/states-$name"
grep -E "^Error: (Invariant|Action property|Temporal|Deadlock|.*is violated)|^State [0-9]+: <|states generated,|Model checking completed|The depth of the complete|Finished in|^Error: " "$log" \
    | sed -E 's/^(State [0-9]+: <[A-Za-z0-9_]+(\([^)]*\))?).*/\1>/'
echo "exit $status, log $log"
exit $status
