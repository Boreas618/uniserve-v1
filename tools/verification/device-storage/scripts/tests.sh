#!/bin/bash
# The Storage Server's tests against the device storage model. Runs the crate's integration tests
# (`cargo test -p storage-server --test it`; the device tests stay ignored), each test's servers
# recording their trace (`storage_config.server_trace`, which the tests' harness sets to a
# directory per test), then checks each test's run as one behaviour of the model (`trace.py`),
# several at a time. Prints one line per test: accepted, outside the model (with what the model
# leaves out), or not accepted (with the first event the model does not take).
#
# It exits non-zero when the tests do not build or a test fails, when no test recorded a trace,
# when a recorded trace is empty or was not checked, and when a run the model states is not
# accepted. A verdict counts only with the line `trace.py` prints for it, so a checker that fails
# to start is a rejection, not an acceptance.
#   tests.sh [TEST_FILTER...]
set -u
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
source "$(dirname "$0")/../../scripts/env.sh"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$root/target/agents/formal-b/cargo-f8}
out=${TRACE_CHECKS:-$root/artifacts/verification/device-storage/tests}
traces=$CARGO_TARGET_DIR/tmp/storage-traces

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

# CHECK_ONLY=1 checks the traces the last run of the tests left, which its log must show passed.
if [ -z "${CHECK_ONLY:-}" ]; then
    rm -rf "$traces" "$out"; mkdir -p "$out"
    if ! (cd "$root" && cargo test -j "${CARGO_JOBS:-48}" -p storage-server --test it -- "$@") > "$out/cargo-test.log" 2>&1; then
        tail -n 20 "$out/cargo-test.log" >&2
        fail "cargo test -p storage-server --test it failed (log: $out/cargo-test.log)"
    fi
fi
summary=$(grep -E '^test result: ' "$out/cargo-test.log" 2>/dev/null | tail -n 1)
case $summary in
    "test result: ok. "*) echo "tests: $summary" ;;
    *) fail "the tests' log holds no passing result (log: $out/cargo-test.log)" ;;
esac

# The runs to check: one directory per test that started a server, each holding its servers'
# trace files. A run with no file recorded nothing the model could check.
runs=()
for run in "$traces"/*/; do
    [ -d "$run" ] || continue
    run=${run%/}
    if [ -z "$(ls -A "$run")" ]; then
        fail "the trace of $(basename "$run") is empty"
    fi
    runs+=("$run")
done
if [ ${#runs[@]} -eq 0 ]; then
    fail "no test recorded a trace in $traces"
fi

check() {
    local run=$1 name verdict status
    name=$(basename "$run")
    # A run's TLC holds its whole behaviour, one state per record: the largest run the tests
    # record (an exec under load, 1,428 records) peaks at 7.8 GiB resident under a 16g heap and
    # runs out of memory under 4g. The heap is a ceiling the JVM grows into, so the CHECKS (16)
    # checks at once can reach 256 GiB only if every run were that large; the rest stay small.
    TLC_WORKERS=1 TLC_HEAP=16g python3 "$here/trace.py" "$run" --work "$out/$name" > "$out/$name.txt" 2>&1
    status=$?
    # trace.py exits 0 for an accepted run and 2 for one outside the model, each with its line;
    # any other exit, or an exit without its line (Python's own usage errors also exit 2), is a
    # rejection.
    if [ $status -eq 0 ] && grep -q '^accepted: ' "$out/$name.txt"; then
        verdict="accepted   $(grep '^accepted: [^0-9]' "$out/$name.txt" | sed 's/^accepted: [^:]*: //' | paste -sd';')"
    elif [ $status -eq 2 ] && grep -q '^outside the model: ' "$out/$name.txt"; then
        verdict="outside    $(grep -m1 '^outside the model: ' "$out/$name.txt" | sed 's/^outside the model: [^:]*: //')"
    else
        verdict="REJECTED   (exit $status) $(grep -m1 -A1 'does not take' "$out/$name.txt" | tr '\n' ' ')"
    fi
    printf '%-100s %s\n' "$name" "$verdict"
}
export -f check; export here out
printf '%s\n' "${runs[@]}" | xargs -P "${CHECKS:-16}" -I{} bash -c 'check {}' | sort > "$out/verdicts.txt"
cat "$out/verdicts.txt"

accepted=$(grep -c ' accepted ' "$out/verdicts.txt")
outside=$(grep -c ' outside ' "$out/verdicts.txt")
rejected=$(grep -c ' REJECTED ' "$out/verdicts.txt")
echo "accepted $accepted, outside $outside, rejected $rejected"

# Every recorded run has exactly one verdict.
if [ $((accepted + outside + rejected)) -ne ${#runs[@]} ]; then
    fail "${#runs[@]} runs recorded, $((accepted + outside + rejected)) checked"
fi
[ "$rejected" -eq 0 ]
