#!/usr/bin/env bash
# Experiment E1 of the ownership design (`specs/ownership.md` Part II §II.11): runs every test of
# `tests/ownership/` (the compile-fail doctests, their controls and the ledger-refusal tests) and
# writes `artifacts/ownership/e1/results.json` and `summary.md` from the defects' classification
# (`tests/ownership/defects.toml`) and the tests' outcomes.
#
# The run needs no device and builds only the core and the test crate. It exits non-zero when a
# test the classification names fails or does not run, or a test no defect names ran; the results
# are written either way and say which.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$root"

out="artifacts/ownership/e1"
mkdir -p "$out"
log="$out/tests.log"

python="${PYTHON:-.venv/bin/python}"
if [[ ! -x "$python" ]]; then
  python="python3"
fi

# Every target of the crate, doctests included; a failure is recorded, not fatal, so the report
# still states which tests failed.
status=0
cargo test -p ownership-defects --no-fail-fast >"$log" 2>&1 || status=$?

commit="$(git rev-parse --short=12 HEAD)"
if [[ -n "$(git status --porcelain -- tests/ownership core)" ]]; then
  commit="$commit (with uncommitted changes to tests/ownership or core)"
fi

report=0
"$python" -I tools/ownership/e1_report.py tests/ownership/defects.toml "$log" "$out" "$commit" || report=$?

if [[ $status -ne 0 && $report -eq 0 ]]; then
  echo "cargo test failed before running every test; see $log" >&2
  exit "$status"
fi
exit "$report"
