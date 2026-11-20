#!/bin/bash
# Full verification suite for Requests: design configs, hazards, witnesses, liveness.
#   suite.sh [design|hazards|witnesses|liveness]...
set -u
cd "$(dirname "$0")"
export TLC_LOGS=${TLC_LOGS:-$(cd ../../../.. && pwd)/artifacts/verification/requests/suite}
parts=${*:-design hazards witnesses liveness}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"

safety="Q1_TokenFromCompletedStep Q3_PositionCommitted Q4_ResumableAfterLoss"

hazards="
MC_Decode PartialRankCommit Q1_TokenFromCompletedStep
MC_Decode UnlaunchedToken Q1_TokenFromCompletedStep
MC_MultiReq WrongRequestToken Q1_TokenFromCompletedStep
MC_Decode OverwriteToken Q2_TokensAppendOnly
MC_Decode RecordBeforeContext Q3_PositionCommitted
MC_Loss DropSeedOnLoss Q4_ResumableAfterLoss
MC_Loss DropBlocksOnLoss Q3_PositionCommitted|Q4_ResumableAfterLoss
MC_Loss KeepStepOnLoss Q4_ResumableAfterLoss
MC_Loss TruncateTokensOnLoss Q2_TokensAppendOnly|Q4_ResumableAfterLoss
"

witnesses="
MC_Decode NoAdmitted NoMounted NoLaunched NoRankDone NoCtxCommitted NoPosCommitted NoTokenCommitted NoRequestDone
MC_Loss NoEngineLost NoEngineRestarted NoResumedAfterLoss NoTokenAfterLoss NoDoneAfterLoss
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
            for cfg in MC_Decode MC_Loss MC_MultiReq; do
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
            for cfg in MC_Decode MC_Loss MC_MultiReq; do
                TLC_WORKERS=16 TLC_HEAP=32g LIVE=1 run "$cfg FairSpec" "$cfg" none &
            done
            wait ;;
    esac
done
wait
sort "$results"
! grep -q "^FAIL" "$results"
