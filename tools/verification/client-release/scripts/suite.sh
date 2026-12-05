#!/bin/bash
# Verification suite for ClientRelease: the shipped design in both channel shapes, the release at
# the commit in both, and the witness that a report overtakes an end.
set -u
cd "$(dirname "$0")"
source ../../scripts/env.sh
ROOT=$(cd ../../../.. && pwd)
export TLC_LOGS=${TLC_LOGS:-$ROOT/artifacts/verification/client-release/suite}
mkdir -p "$TLC_LOGS"
results="$TLC_LOGS/suite.txt"; : > "$results"
export TLC_WORKERS=${TLC_WORKERS:-4} TLC_HEAP=${TLC_HEAP:-4g}

# The release once nothing is in flight: R1 to R3 hold whether or not the report and the ends
# share one ordered channel.
tlc_expect "$results" "MC_TwoChannels" MC_TwoChannels none
tlc_expect "$results" "MC_OneChannel" MC_OneChannel none
tlc_expect "$results" "MC_Drain" MC_Drain none
# The release at the commit: a request in flight ends with an error when the report travels apart
# from the ends, and never when it travels behind them.
HAZARDS=ReleaseAtCommit tlc_expect "$results" "MC_TwoChannels ReleaseAtCommit" MC_TwoChannels R1_NoError
HAZARDS=ReleaseAtCommit tlc_expect "$results" "MC_Drain ReleaseAtCommit" MC_Drain R1_NoError
HAZARDS=ReleaseAtCommit tlc_expect "$results" "MC_OneChannel ReleaseAtCommit" MC_OneChannel none
# Not vacuous: with two channels the core reads Drained while an end is in transit.
ONLY=NoReportOvertakesEnd tlc_expect "$results" "MC_TwoChannels NoReportOvertakesEnd" \
    MC_TwoChannels NoReportOvertakesEnd

cat "$results"
! grep -q '^FAIL' "$results"
