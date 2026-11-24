#!/bin/bash
# Prepares the tree under test of the case studies: `tree.sh [COMMIT]` (default HEAD) exports the
# commit to $EVOSERVE_CASES_WORK/trees/<sha>/, builds its `evoserve` (target/release/evoserve), builds
# the executable of case 3's change 12 (the same commit with the storage protocol's newest version
# raised by one, target/raised/release/evoserve, from the copy <sha>-raised/), and writes the
# packages and profiles of cases 3, 4 and 5 inside the export (each case's packages.py and
# profiles.py, whose paths name the export). Prints the export's path on its last line.
#
# Builds are capped (cargo -j 48, MAX_JOBS=16) and their logs are <export>/build.log and
# <export>-raised/build.log. A commit already exported and built is left as it is.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export PATH
REPO=$EVOSERVE_ROOT
CASES=$EVOSERVE_CASES_WORK
export CARGO_BUILD_JOBS=48 MAX_JOBS=16 TMPDIR=$CASES/tmp/tree-$(hostname)
mkdir -p "$TMPDIR"

sha=$(git -C "$REPO" rev-parse --short=10 "${1:-HEAD}")
tree=$CASES/trees/$sha
raised=$CASES/trees/$sha-raised

# The export: the commit's files only, so uncommitted edits of the shared checkout stay out.
if [ ! -x "$tree/target/release/evoserve" ]; then
  rm -rf "$tree" "$raised"
  mkdir -p "$tree"
  git -C "$REPO" archive "$sha" | tar -x -C "$tree"
  cp -a "$tree" "$raised"

  # Case 3's change 12: the newest storage protocol version raised by one, nothing else changed.
  protocol=$raised/sdk/storage/src/protocol.rs
  version='^\(pub const VERSIONS: service::Versions = service::Versions::new(\)\([0-9]*\), \([0-9]*\))'
  newest=$(sed -n "s/$version.*/\3/p" "$protocol")
  [ -n "$newest" ] || { echo "tree.sh: no VERSIONS constant in $protocol" >&2; exit 1; }
  sed -i "s/$version/\1\2, $((newest + 1)))/" "$protocol"

  # The two builds run one after the other: each takes about 60 GB of host memory at -j 48.
  (cd "$tree" && CARGO_TARGET_DIR=$tree/target cargo build --release -p evoserve-cli -p eval > build.log 2>&1)
  (cd "$raised" && CARGO_TARGET_DIR=$tree/target/raised cargo build --release -p evoserve-cli > build.log 2>&1)
  # Keep the cases runner's shared evoserve-eval binary in sync with the tree under test.
  mkdir -p "$CASES/cargo/release"
  cp -f "$tree/target/release/evoserve-eval" "$CASES/cargo/release/evoserve-eval"
fi

# The packages and profiles of all five cases, inside the export.
python3 "$tree/tools/cases/iteration/packages.py" "$tree"
python3 "$tree/tools/cases/iteration/profiles.py" "$tree"
python3 "$tree/tools/cases/shape/packages.py"
python3 "$tree/tools/cases/shape/profiles.py" "$tree"
for case in layers bespoke memory; do
  python3 "$tree/tools/cases/$case/packages.py"
  python3 "$tree/tools/cases/$case/profiles.py" "$tree"
done
echo "$tree"
