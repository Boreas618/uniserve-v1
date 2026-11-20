#!/bin/bash
# Runs TLC on one configuration of the data plane's model and prints its
# verdict: the violated property with the actions of the shortest behaviour, or
# the states of a complete search.
#   tlc.sh CONFIG [-- extra TLC arguments]
# With HAZARDS=Name the hazard of that name is switched on. With ONLY="Inv..."
# the configuration's invariants are replaced by TypeOK and the ones named. With
# LIVE=1 the configuration is searched for D8 (`Finality`, `Released`) under
# `FairSpec` on its own constants, with no symmetry (TLC may miss a violation of
# a temporal property under symmetry) and the liveness check once the states
# are found.
# The full output and TLC's states are kept in $TLC_LOGS (default:
# artifacts/verification/data-plane under the repository, on the shared disk).
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
config=$1; shift; [ "${1:-}" = "--" ] && shift
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${TLC_LOGS:-$(cd "$here/../../.." && pwd)/artifacts/verification/data-plane}; mkdir -p "$logs"
# The configurations run from configs/; the modules they extend lie in model/,
# properties/ and proof/, which TLC searches as its library.
cd "$here/configs"
cfg="$here/configs/$config.cfg"; name="$config"; spec="$config.tla"; live=()
if [ -n "${LIVE:-}" ]; then
    # A module that adds D8's fairness and formulas to the configuration's own.
    name="${config}Live"; spec="$logs/$name.tla"; live=(-lncheck final)
    printf -- '---- MODULE %s ----\nEXTENDS %s, PlaneFinality\n====\n' "$name" "$config" > "$spec"
    awk '/^SPECIFICATION/ { print "SPECIFICATION FairSpec"; next }
         /^SYMMETRY/ { next }
         /^PROPERTIES/ { print; print "    Finality Released"; skip = 1; next }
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
# TLC's states: a liveness check reads its behaviour graph at random, so a run under
# fairness keeps them on a local disk ($TLC_STATES), not on a network file system.
states=${TLC_STATES:-$logs}; mkdir -p "$states"
"$T"/jdk-21.0.13+9/bin/java -XX:+UseParallelGC -Xmx${TLC_HEAP:-32g} \
    -DTLA-Library="$here/configs:$here/model:$here/properties:$here/proof" -cp "$T/tla2tools.jar" tlc2.TLC \
    -workers ${TLC_WORKERS:-32} -noGenerateSpecTE -metadir "$states/states-$name" -config "$cfg" "${live[@]}" "$@" "$spec" > "$log" 2>&1
status=$?
# The states directory is only TLC's working store: removed once the run ends.
rm -rf "$states/states-$name"
grep -E "^Error: (Invariant|Action property|Temporal|Deadlock|.*is violated)|^State [0-9]+: <|states generated,|Model checking completed|The depth of the complete|Finished in|^Error: " "$log" \
    | sed -E 's/^(State [0-9]+: <[A-Za-z]+(\([^)]*\))?).*/\1>/'
echo "exit $status, log $log"
exit $status
