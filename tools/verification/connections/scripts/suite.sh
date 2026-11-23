#!/bin/bash
# Full verification suite for Connections: design configs, hazards, witnesses,
# liveness, in-place Verus proof, Rust->TLC traces, TLC->Rust bidirectional
# replay, and Rust-side hazards.
#   suite.sh [design|hazards|witnesses|liveness|verus|trace|bidirectional|rust-hazards]...
set -u
cd "$(dirname "$0")"
ROOT=$(cd ../../../.. && pwd)
PYTHON=${PYTHON:-$ROOT/.venv/bin/python}
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/connections/suite}
parts=${*:-design hazards witnesses liveness verus trace bidirectional rust-hazards}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

safety="C1_InboundOrder C2_OutboundOrder C3_ListenersKept C4_HandoverHoldsTaken"

hazards="
MC_Stream SkipReadByte C1_InboundOrder
MC_Stream DuplicateConsume C1_InboundOrder
MC_Stream SkipWriteByte C2_OutboundOrder
MC_Stream DuplicateWrite C2_OutboundOrder
MC_Stream SilentWriteDrop C2_OutboundOrder
MC_Recovery DropConnOnExec C3_Survival
MC_Recovery DropBufOnExec C3_Survival|C1_InboundOrder
MC_Recovery ResetTxOffOnExec C3_Survival|C2_OutboundOrder
MC_Recovery DropBufOnLoss C3_Survival|C1_InboundOrder
MC_Recovery ResetRxOffOnLoss C3_Survival|C1_InboundOrder
MC_Recovery StaleAcceptCommit C1_InboundOrder
MC_Recovery ExecWhileDialing C4_HandoverHoldsTaken
"

witnesses="
MC_Stream NoAccepted NoConnected NoDialFailed NoRead NoNeedMore NoDelivered NoResponded NoWritten NoWriteErrorClosed NoClosed
MC_Recovery NoExecDone NoEngineRestarted NoDeliveredAfterRecovery NoWrittenAfterRecovery
"

run() {
    local label=$1 config=$2 expected=$3 output violated
    output=$(./tlc.sh "$config" 2>&1)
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
            for cfg in MC_Stream MC_Recovery MC_MultiRecovery; do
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
            TLC_WORKERS=16 TLC_HEAP=16g run "MC_LivenessStream" MC_LivenessStream none &
            for cfg in MC_Recovery MC_MultiRecovery; do
                TLC_WORKERS=16 TLC_HEAP=16g LIVE=1 run "$cfg FairSpec" "$cfg" none &
            done
            wait ;;
        verus)
            # verus.sh exits zero only on a results line with functions verified and no error.
            if out=$(./verus.sh 2>&1); then
                echo "ok    Verus core/src/connections.rs: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  Verus core/src/connections.rs: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        trace)
            if out=$("$PYTHON" ./trace.py --export 2>&1); then
                echo "ok    rust->tlc connections: $(echo "$out" | tail -1)" >> "$results"
            else
                echo "FAIL  rust->tlc connections: $(echo "$out" | tail -3 | tr '\n' ' ')" >> "$results"
            fi ;;
        bidirectional)
            if out=$("$PYTHON" ./tlc_drive.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "FAIL  tlc->rust connections: $(echo "$out" | tail -5 | tr '\n' ' ')" >> "$results"
            fi ;;
        rust-hazards)
            if out=$("$PYTHON" ./rust_hazards.py 2>&1); then
                echo "$out" >> "$results"
            else
                echo "$out" >> "$results"
                echo "FAIL  rust-hazards connections: see lines above" >> "$results"
            fi ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
