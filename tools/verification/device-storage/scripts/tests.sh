#!/bin/bash
# The Storage Server's tests against the device storage model. Runs the crate's integration tests
# (`cargo test -p storage-server --test it`; the device tests stay ignored), each test's servers
# recording their trace (`storage_config.server_trace`, which the tests' harness sets to a
# directory per test), then checks each test's run as one behaviour of the model (`trace.py`),
# several at a time. Prints one line per test: accepted, outside the model (with what the model
# leaves out), or not accepted (with the first event the model does not take); exits non-zero
# when a run the model states is not accepted.
#   tests.sh [TEST_FILTER...]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
source "$(dirname "$0")/../../scripts/env.sh"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target/agents/formal-b/cargo-f8}
out=${TRACE_CHECKS:-$root/artifacts/verification/device-storage/tests}
traces=$CARGO_TARGET_DIR/tmp/storage-traces
# CHECK_ONLY=1 checks the traces the last run of the tests left.
if [ -z "${CHECK_ONLY:-}" ]; then
    rm -rf "$traces" "$out"; mkdir -p "$out"
    (cd "$root" && cargo test -j "${CARGO_JOBS:-48}" -p storage-server --test it -- "$@") > "$out/cargo-test.log" 2>&1
fi
echo "tests: $(grep -E '^test result' "$out/cargo-test.log" | tail -1)"
check() {
    local run=$1 name verdict
    name=$(basename "$run")
    TLC_WORKERS=1 TLC_HEAP=2g python3 "$here/trace.py" "$run" --work "$out/$name" > "$out/$name.txt" 2>&1
    case $? in
        0) verdict="accepted   $(grep '^accepted: [^0-9]' "$out/$name.txt" | sed 's/^accepted: [^:]*: //' | paste -sd';')" ;;
        2) verdict="outside    $(grep -m1 '^outside the model: ' "$out/$name.txt" | sed 's/^outside the model: [^:]*: //')" ;;
        *) verdict="REJECTED   $(grep -m1 -A1 'does not take' "$out/$name.txt" | tr '\n' ' ')" ;;
    esac
    printf '%-100s %s\n' "$name" "$verdict"
}
export -f check; export here out
ls -d "$traces"/*/ 2>/dev/null | sed 's:/$::' | xargs -P "${CHECKS:-16}" -I{} bash -c 'check {}' | sort > "$out/verdicts.txt"
cat "$out/verdicts.txt"
echo "accepted $(grep -c ' accepted ' "$out/verdicts.txt"), outside $(grep -c ' outside ' "$out/verdicts.txt"), rejected $(grep -c ' REJECTED ' "$out/verdicts.txt")"
! grep -q ' REJECTED ' "$out/verdicts.txt"
