#!/bin/bash
# Runs TLC on one configuration of the context layer's model and prints its
# verdict: the violated property with the actions of the shortest behaviour, or
# the states of a complete search.
#   tlc.sh CONFIG [-- extra TLC arguments]
# With HAZARDS=Name the hazard of that name is switched on. With ONLY="Inv..."
# the configuration's invariants are replaced by TypeOK and the ones named.
# The full output and TLC's states are kept in $TLC_LOGS (default:
# artifacts/verification/context-layer under the repository, on the shared disk).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
config=$1; shift; [ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${TLC_LOGS:-$(cd "$here/../../.." && pwd)/artifacts/verification/context-layer}; mkdir -p "$logs"
# The configurations run from configs/ (or $TLC_CONFIGS for trace runs); the
# modules they extend lie in model/, properties/ and proof/, which TLC searches
# as its library.
configs=${TLC_CONFIGS:-$here/configs}
cd "$configs"
cfg="$configs/$config.cfg"; name="$config"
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
"$T"/jdk-21.0.13+9/bin/java -XX:+UseParallelGC -Xmx${TLC_HEAP:-32g} \
    -DTLA-Library="$here/configs:$here/model:$here/properties:$here/proof" -cp "$T/tla2tools.jar" tlc2.TLC \
    -workers ${TLC_WORKERS:-32} -noGenerateSpecTE -metadir "$states/states-$name" -config "$cfg" "$@" "$config.tla" > "$log" 2>&1
status=$?
# The states directory is only TLC's working store: removed once the run ends.
rm -rf "$states/states-$name"
grep -E "^Error: (Invariant|Action property|Temporal|Deadlock|.*is violated)|^State [0-9]+: <|states generated,|Model checking completed|The depth of the complete|Finished in|^Error: " "$log" \
    | sed -E 's/^(State [0-9]+: <[A-Za-z]+(\([^)]*\))?).*/\1>/'
echo "exit $status, log $log"
exit $status
