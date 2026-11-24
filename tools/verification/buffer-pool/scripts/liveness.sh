#!/bin/bash
# P4 on the configurations of the design: each configuration searched under
# `LiveSpec` for the finality properties of `KvFinality`, with no symmetry (TLC
# may miss a violation of a temporal property under symmetry) and the liveness
# check run once the states are found. Prints the verdict of each run and exits
# non-zero when one is not a complete search without a violation.
#   liveness.sh [CONFIGURATION...]   (every configuration with a copy, a task of
#                                     the tiers, a lend or a crossing by default)
# A configuration with none of these (MaxCopies = MaxTasks = 0, Handoffs = FALSE
# and no readers: `MC_Core`, `MC_Trial`, `MC_Resize`) gives every formula of P4
# nothing to speak of and is not run.
set -u
source "$(dirname "$0")/../../scripts/env.sh"
T=$(resolve_tla_tools)
java=$(resolve_java) || exit 1
here=$(cd "$(dirname "$0")/.." && pwd)
logs=${TLC_LOGS:-$(mktemp -d)}; mkdir -p "$logs"; logs=$(cd "$logs" && pwd)
# TLC's states and behaviour graph: the liveness check reads the graph at random, so it
# belongs on a local disk ($TLC_STATES), not on a network file system.
states=${TLC_STATES:-$logs}; mkdir -p "$states"
# MC_Cross itself (48,448,667 distinct states, 581,384,004 graph nodes) is
# beyond TLC's strong-fairness check; MC_FinalityCross checks its features
# (crossings, imports and lends) with one device unit.
configs=${*:-MC_Finality MC_FinalityCross MC_Tiers MC_TrialTiers MC_Handoff MC_Copies MC_LossCopies MC_HostParts MC_HostSplit MC_Loss}
status=0
for config in $configs; do
    name="${config}Live"
    # Each formula of P4 whose subject the configuration has: one with none
    # is a tautology, which TLC refuses as a property.
    cfg="$here/configs/$config.cfg"; properties=""
    grep -Eq '^ +MaxCopies = 0$' "$cfg" || properties="$properties CopyFinality"
    grep -Eq '^ +MaxTasks = 0$' "$cfg" || properties="$properties TaskFinality"
    grep -Eq '^ +Readers <- NoReaders$' "$cfg" || properties="$properties CrossingFinality"
    grep -Eq '^ +Handoffs = TRUE$' "$cfg" && properties="$properties ImportFinality"
    # A module that adds the fairness and the properties to the configuration's own.
    printf -- '---- MODULE %s ----\nEXTENDS %s, KvFinality\n====\n' "$name" "$config" > "$logs/$name.tla"
    # Its constants are the configuration's; the specification is `LiveSpec`,
    # with no symmetry and no invariant.
    awk -v props="$properties" '
        /^SPECIFICATION/ { print "SPECIFICATION LiveSpec"; next }
        /^SYMMETRY/ { next }
        /^(INVARIANTS|PROPERTIES)/ { skip = 1; next }
        skip && /^    / { next }
        /^CHECK_DEADLOCK/ { print "PROPERTIES " props }
        { skip = 0; print }' "$here/configs/$config.cfg" > "$logs/$name.cfg"
    log="$logs/$name.log"
    (cd "$logs" && "$java" -XX:+UseParallelGC -Xmx${TLC_HEAP:-64g} \
        -DTLA-Library="$here/configs:$here/model:$here/properties:$here/proof:$T/tlaps/lib/tlapm/stdlib" \
        -cp "$T/tla2tools.jar" tlc2.TLC -workers ${TLC_WORKERS:-32} -lncheck final -noGenerateSpecTE \
        -metadir "$states/states-$name" -config "$name.cfg" "$name.tla" > "$log" 2>&1)
    rm -rf "$states/states-$name"
    if grep -q "Model checking completed. No error has been found." "$log"; then
        echo "ok    $config: $(grep 'distinct states found' "$log" | tail -1)"
    else
        status=1
        echo "FAIL  $config: $(grep -E '^Error: ' "$log" | head -2 | tr '\n' ' ') log $log"
    fi
done
exit $status
