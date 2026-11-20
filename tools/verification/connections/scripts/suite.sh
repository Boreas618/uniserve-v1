#!/bin/bash
# Full verification suite for Connections: design configs, hazards, witnesses, liveness.
#   suite.sh [design|hazards|witnesses|liveness]...
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/connections/suite}
parts=${*:-design hazards witnesses liveness}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

safety="C1_InboundOrder C2_OutboundOrder C3_ListenersKept"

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
"

witnesses="
MC_Stream NoAccepted NoConnected NoRead NoNeedMore NoDelivered NoResponded NoWritten NoWriteErrorClosed NoClosed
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
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
