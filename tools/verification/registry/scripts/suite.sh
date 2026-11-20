#!/bin/bash
# Full verification suite for Registry: design safety configs, hazards,
# non-vacuity witnesses, liveness (without symmetry), and Verus handle proof.
#   suite.sh [design|hazards|witnesses|liveness|verus]...
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/registry/suite}
parts=${*:-design hazards witnesses liveness verus}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

safety="R1 R2 R3 R4"

hazards="
MC_Handles NoEndCallClean R1
MC_Handles DeriveOwned R1
MC_Handles SkipHandleCheck R1
MC_Handles SkipAccessCheck R2
MC_Handles SkipAliasCheck R2
MC_Handles DoubleWriteLend R2
MC_Handles DeriveEscalate R2
MC_Hierarchy MidStepSwitch R3|R4
MC_Hierarchy CallRemoved R4
MC_Hierarchy UnregisterWipeAll R5_UnregisterFallback
"

witnesses="
MC_Handles NoBaseRead NoBaseWrite NoTwoArgReadSame NoDeriveLent NoEndCallCleaned NoDowngrade NoRelease
MC_Hierarchy NoCommit NoRollback NoUnregFallbackSame NoUnregFallbackParent
"

run() {
    local label=$1 config=$2 expected=$3 output violated; shift 3
    output=$(./tlc.sh "$config" "$@" 2>&1)
    violated=$(echo "$output" | sed -nE 's/^Error: (Invariant|Temporal property|Action property) (.*) (is|was) violated.*/\2/p' | head -1)
    if [ "$expected" = none ]; then
        if echo "$output" | grep -q "Model checking completed. No error has been found."; then
            echo "ok    $label: $(echo "$output" | grep 'distinct states found' | tail -1)" >> "$results"
        else
            echo "FAIL  $label: expected complete search, got: ${violated:-$(echo "$output" | tail -1)}" >> "$results"
        fi
    elif [ -n "$violated" ] && echo "$violated" | grep -Eqx "$expected"; then
        echo "ok    $label: $violated" >> "$results"
    else
        echo "FAIL  $label: expected $expected, got: ${violated:-no violation}" >> "$results"
    fi
}

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Handles MC_Hierarchy MC_Combined; do
                TLC_WORKERS=16 TLC_HEAP=16g run "$cfg" "$cfg" none &
            done
            wait ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="$safety" \
                    run "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name run "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        liveness)
            TLC_WORKERS=16 TLC_HEAP=16g run "MC_LivenessHandles" MC_LivenessHandles none -- -lncheck final &
            TLC_WORKERS=16 TLC_HEAP=16g run "MC_LivenessHierarchy" MC_LivenessHierarchy none -- -lncheck final &
            TLC_WORKERS=16 TLC_HEAP=16g run "MC_LivenessCombined" MC_LivenessCombined none -- -lncheck final &
            wait ;;
        verus)
            out=$(./verus.sh 2>&1)
            if echo "$out" | grep -q "0 errors"; then
                echo "ok    Verus Handles<T>: $(echo "$out" | grep 'verification results' | tail -1)" >> "$results"
            else
                echo "FAIL  Verus Handles<T>: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
