#!/bin/bash
# Runs TLC on one configuration of the device storage's model and prints its
# verdict: the violated property with the actions of the shortest behaviour, or
# the states of a complete search.
#   tlc.sh CONFIG [-- extra TLC arguments]
# With HAZARDS=Name (or Name,Name...) the hazards of those names are switched on. With ONLY="Inv..."
# the configuration's invariants are replaced by TypeOK and the ones named. With
# LIVE=1 the configuration is searched under `FairSpec` for S7 (`TaskFinality`)
# beside its own properties, its liveness checked once the states are found.
# The full output and TLC's states are kept in $TLC_LOGS (default:
# artifacts/verification/device-storage under the repository, on the shared disk).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
config=$1; shift; [ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${TLC_LOGS:-$(cd "$here/../../.." && pwd)/artifacts/verification/device-storage}; mkdir -p "$logs"
# TLC's states: a liveness check reads its behaviour graph at random, so a run under
# fairness keeps them on a local disk ($TLC_STATES), not on a network file system.
states=${TLC_STATES:-$logs}; mkdir -p "$states"
# The configurations run from configs/; the modules they extend lie in model/
# and properties/, which TLC searches as its library.
# TLC_CONFIGS names another directory of configurations: a run's trace (`trace.py`).
configs=${TLC_CONFIGS:-$here/configs}
cd "$configs"
cfg="$configs/$config.cfg"; name="$config"
live=()
if [ -n "${LIVE:-}" ]; then
    name="$name-Live"; live=(-lncheck final)
    awk '/^SPECIFICATION/ { print "SPECIFICATION FairSpec"; next }
         /^PROPERTIES/ { print; print "    TaskFinality"; next } { print }' "$cfg" > "$logs/$name.cfg"
    cfg="$logs/$name.cfg"
fi
if [ -n "${HAZARDS:-}" ]; then
    set=$(echo "$HAZARDS" | sed 's/[^,][^,]*/"&"/g')
    name="$name-${HAZARDS//,/-}"; sed "s/Hazards = {}/Hazards = {$set}/" "$cfg" > "$logs/$name.cfg"; cfg="$logs/$name.cfg"
fi
if [ -n "${ONLY:-}" ]; then
    name="$name-$(echo $ONLY | tr ' ' '-')"
    # A name the configuration states among its PROPERTIES stays there; the others become its
    # invariants beside TypeOK.
    invariants=$(for word in $ONLY; do grep -A3 '^PROPERTIES' "$cfg" | grep -qw "$word" || echo -n "$word "; done)
    awk -v only="$invariants" '/^INVARIANTS/ { print; print "    TypeOK " only; skip = 1; next }
                         skip && /^    / { next } { skip = 0; print }' "$cfg" > "$logs/$name.cfg.tmp"
    mv "$logs/$name.cfg.tmp" "$logs/$name.cfg"; cfg="$logs/$name.cfg"
fi
log="$logs/$name.log"
"$T"/jdk-21.0.13+9/bin/java -XX:+UseParallelGC -Xmx${TLC_HEAP:-32g} \
    -DTLA-Library="$here/model:$here/properties" -cp "$T/tla2tools.jar" tlc2.TLC \
    -workers ${TLC_WORKERS:-32} -noGenerateSpecTE -metadir "$states/states-$name" -config "$cfg" "${live[@]}" "$@" "$config.tla" > "$log" 2>&1
status=$?
# The states directory is only TLC's working store: removed once the run ends.
rm -rf "$states/states-$name"
grep -E "^Error: (Invariant|Action property|Temporal|Deadlock|.*is violated)|^State [0-9]+: <|states generated,|Model checking completed|The depth of the complete|Finished in|^Error: " "$log" \
    | sed -E 's/^(State [0-9]+: <[A-Za-z]+(\([^)]*\))?).*/\1>/'
echo "exit $status, log $log"
exit $status
