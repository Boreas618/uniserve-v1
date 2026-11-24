#!/usr/bin/env bash
# Installs the source release of a revision as a user receives it and exercises the result.
#
# The source release is the repository's tracked files at REVISION (`git archive`). The check
# unpacks it apart from the checkout, installs it into a fresh Python environment with
# `uv pip install` (a release build of the executables through setuptools-rust), removes the
# unpacked source, and then requires:
#   - the installed executables `evoserve` (`--help`) and `evoserve-download` to run;
#   - `evoserve sysroot` to name the sysroot installed beside the executable,
#     `<environment>/share/evoserve`, which holds the built-in packages (docs/configuration.md,
#     Sysroot);
#   - the README's video quickstart package, which names the interface crate and the MiniMax-H3
#     package by their paths in that sysroot, to resolve to the sysroot's packages;
#   - the installed distribution to state `License-Expression: Apache-2.0` and to carry LICENSE
#     and NOTICE.
# The installation is left in WORK_DIR/env, which the GPU case of
# tests/python/e2e/test_installation_http.py serves the README's chat quickstart from.
# `evoserve-media` is an optional executable (it needs FFmpeg 8.1 with libx264 on the build host)
# and is exercised only when the installation holds it.
#
# Exits non-zero at the first step that fails.
#   install_check.sh [REVISION] [WORK_DIR]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
revision=${1:-HEAD}
work=${2:-$(mktemp -d)}
source_dir="$work/source"
environment="$work/env"
python=${PYTHON:-python3.12}

rm -rf "$source_dir" "$environment"
mkdir -p "$source_dir"
git -C "$root" archive "$revision" | tar -x -C "$source_dir"

uv venv --python "$python" "$environment"
VIRTUAL_ENV="$environment" uv pip install "$source_dir"

# What the installation runs must not come from the unpacked source.
rm -rf "$source_dir"

"$environment/bin/evoserve" --help > /dev/null
echo "ok    evoserve runs from the installation"

# The helper executables are spawned by `evoserve` with an inherited channel descriptor; started
# without one, a helper that loads and runs refuses its arguments by naming `--channel`.
helper() {
    local program=$1 output
    if output=$("$environment/bin/$program" 2>&1); then
        echo "FAIL: $program started without a channel" >&2
        return 1
    fi
    if [[ $output != *--channel* ]]; then
        printf '%s\n' "$output" >&2
        echo "FAIL: $program did not run" >&2
        return 1
    fi
    echo "ok    $program runs from the installation"
}
helper evoserve-download
if [[ -e $environment/bin/evoserve-media ]]; then
    helper evoserve-media
fi

# The installed executable serves the sysroot beside it, never the source it was built from,
# which is gone.
sysroot=$("$environment/bin/evoserve" sysroot)
if [[ $sysroot != "$(cd "$environment/share/evoserve" && pwd -P)" ]] \
    || [[ ! -f $sysroot/packages/builtins/Cargo.toml ]]; then
    echo "FAIL: the installed evoserve serves the sysroot $sysroot" >&2
    exit 1
fi
echo "ok    evoserve serves the sysroot installed beside it"

# The README's video quickstart: a package of its own, outside every Cargo workspace, composed of
# the interface crate and the MiniMax-H3 package by their paths in the sysroot.
quickstart=$(mktemp -d)
trap 'rm -rf "$quickstart"' EXIT
(cd "$quickstart" && cargo new --quiet --vcs none fasth3)
cat >> "$quickstart/fasth3/Cargo.toml" <<TOML
evoserve = { path = "$sysroot/sdk/evoserve" }
minimax-h3 = { path = "$sysroot/packages/models/minimax-h3" }
TOML
echo 'fn main() { minimax_h3::register(); }' > "$quickstart/fasth3/src/main.rs"
cargo metadata --format-version 1 --manifest-path "$quickstart/fasth3/Cargo.toml" \
    | "$environment/bin/python" -I -c '
import json, sys
from pathlib import Path

sysroot = Path(sys.argv[1])
manifests = {
    package["name"]: Path(package["manifest_path"])
    for package in json.load(sys.stdin)["packages"]
}
for name in ("evoserve", "minimax-h3"):
    if not manifests[name].is_relative_to(sysroot):
        raise SystemExit(f"FAIL: {name} resolves to {manifests[name]}")
' "$sysroot"
echo "ok    the video quickstart package resolves to the sysroot's packages"

"$environment/bin/python" -I - <<'PYTHON'
from importlib import metadata

distribution = metadata.distribution("evoserve")
expression = distribution.metadata["License-Expression"]
if expression != "Apache-2.0":
    raise SystemExit(f"FAIL: License-Expression is {expression!r}")

names = {path.name for path in distribution.files or [] if "licenses" in path.parts}
missing = {"LICENSE", "NOTICE"} - names
if missing:
    raise SystemExit(f"FAIL: the distribution does not carry {sorted(missing)}")
print("ok    the distribution states Apache-2.0 and carries LICENSE and NOTICE")
PYTHON
