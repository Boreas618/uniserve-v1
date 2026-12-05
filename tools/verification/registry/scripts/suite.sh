#!/bin/bash
# Full verification suite for Registry: design safety configs, hazards,
# witnesses, liveness (without symmetry), in-place Verus proof, Rust->TLC
# traces, TLC->Rust bidirectional replay, and Rust-side hazards.
#   suite.sh [design|hazards|witnesses|liveness|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/registry/suite}
parts=${*:-design hazards witnesses liveness verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

# Each hazard: configuration, hazard switched on, its target properties (one of which TLC must
# report violated). The run checks those properties alone, invariants and action properties alike,
# so another property failing first neither hides nor stands in for the target.
hazards="
MC_Handles NoEndCallClean R1
MC_Handles DeriveOwned R1
MC_Handles SkipHandleCheck R1
MC_Handles DeriveOutOfRange R1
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

for part in $parts; do
    case $part in
        design)
            for cfg in MC_Handles MC_Hierarchy MC_Combined; do
                TLC_WORKERS=16 TLC_HEAP=16g tlc_expect "$results" "$cfg" "$cfg" none &
            done
            wait ;;
        hazards)
            while read -r config hazard expected; do
                [ -n "$config" ] && TLC_WORKERS=4 TLC_HEAP=8g HAZARDS=$hazard ONLY="${expected//|/ }" \
                    tlc_expect "$results" "$config $hazard" "$config" "$expected" &
            done <<< "$hazards"
            wait ;;
        witnesses)
            while read -r config names; do
                [ -n "$config" ] || continue
                for name in $names; do
                    TLC_WORKERS=4 TLC_HEAP=8g ONLY=$name tlc_expect "$results" "$config $name" "$config" "$name" &
                done
            done <<< "$witnesses"
            wait ;;
        liveness)
            TLC_WORKERS=16 TLC_HEAP=16g tlc_expect "$results" "MC_LivenessHandles" MC_LivenessHandles none -- -lncheck final &
            TLC_WORKERS=16 TLC_HEAP=16g tlc_expect "$results" "MC_LivenessHierarchy" MC_LivenessHierarchy none -- -lncheck final &
            TLC_WORKERS=16 TLC_HEAP=16g tlc_expect "$results" "MC_LivenessCombined" MC_LivenessCombined none -- -lncheck final &
            wait ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/{handles,registry}.rs: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/{handles,registry}.rs: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$("$PYTHON" ./trace.py --export 2>&1); then
                echo "ok    rust->tlc registry: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  rust->tlc registry: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" "$ROOT/tools/verification/tlc_drive.py" registry 2>&1); then
                echo "$out" >> "$results"
            else
                echo "FAIL  tlc->rust registry: $(echo "$out" | tail -5 | tr '\n' ' ')" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" "$ROOT/tools/verification/rust_hazards.py" registry 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards registry: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
