#!/usr/bin/env bash
# Installs the source release of a revision as a user receives it and exercises the result.
#
# The source release is the repository's tracked files at REVISION (`git archive`). The check
# unpacks it apart from the checkout, installs it into a fresh Python environment with
# `uv pip install` (a release build of the executables through setuptools-rust), removes the
# unpacked source, and then requires:
#   - the installed executables `hlse` (`--help`) and `hlse-download` to run;
#   - `hlse sysroot` to name the sysroot installed beside the executable,
#     `<environment>/share/hlse`, which holds the built-in packages (docs/configuration.md,
#     Sysroot);
#   - the README's video quickstart package, which names the interface crate and the MiniMax-H3
#     package by their paths in that sysroot, to resolve to the sysroot's packages;
#   - the installed distribution to state `License-Expression: Apache-2.0` and to carry LICENSE
#     and NOTICE;
#   - the installed distribution to hold no GPL component: no media component (`hlse-media`),
#     no FFmpeg or libx264 library, and no installed executable that links one;
#   - with no media component installed, the preparation of a text deployment (the quickstart's
#     package, over the repository's tiny Qwen3-MoE checkpoint) to succeed and reach its engine's
#     start, which a host with no visible device refuses, and a video deployment's start to be
#     refused by the error that names the media component and how to install it.
# The installation is left in WORK_DIR/env, which the GPU case of
# tests/python/e2e/test_installation_http.py serves the README's chat quickstart from. The media
# component is a package of its own, which tools/release/media_check.sh checks.
#
# Needs uv, cargo (rustup's) and readelf. Exits non-zero at the first step that fails.
#   install_check.sh [REVISION] [WORK_DIR]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
revision=${1:-HEAD}
cleanup_dirs=()
cleanup() {
    local dir
    for dir in "${cleanup_dirs[@]}"; do
        rm -rf "$dir"
    done
}
trap cleanup EXIT

if [[ -n ${2:-} ]]; then
    work=$2
else
    work=$(mktemp -d)
    cleanup_dirs+=("$work")
fi
source_dir="$work/source"
environment="$work/env"
python=${PYTHON:-python3.12}

rm -rf "$source_dir" "$environment"
mkdir -p "$source_dir"
git -C "$root" archive "$revision" | tar -x -C "$source_dir"

uv venv --python "$python" "$environment"
VIRTUAL_ENV="$environment" uv pip install "$source_dir"

# The checkpoint the deployments below serve, kept apart from the source.
rm -rf "$work/checkpoint"
cp -r "$source_dir/tests/crates/testkit/data/qwen3/qwen3_moe/bf16" "$work/checkpoint"

# What the installation runs must not come from the unpacked source.
rm -rf "$source_dir"

"$environment/bin/hlse" --help > /dev/null
echo "ok    hlse runs from the installation"

# The helper executables are spawned by `hlse` with an inherited channel descriptor; started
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
helper hlse-download

# The installed executable serves the sysroot beside it, never the source it was built from,
# which is gone.
sysroot=$("$environment/bin/hlse" sysroot)
if [[ $sysroot != "$(cd "$environment/share/hlse" && pwd -P)" ]] \
    || [[ ! -f $sysroot/packages/builtins/Cargo.toml ]]; then
    echo "FAIL: the installed hlse serves the sysroot $sysroot" >&2
    exit 1
fi
echo "ok    hlse serves the sysroot installed beside it"

# The README's video quickstart: a package of its own, outside every Cargo workspace, composed of
# the interface crate and the MiniMax-H3 package by their paths in the sysroot.
quickstart=$(mktemp -d)
cleanup_dirs+=("$quickstart")
(cd "$quickstart" && cargo new --quiet --vcs none fasth3)
cat >> "$quickstart/fasth3/Cargo.toml" <<TOML
hlse = { path = "$sysroot/sdk/hlse" }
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
for name in ("hlse", "minimax-h3"):
    if not manifests[name].is_relative_to(sysroot):
        raise SystemExit(f"FAIL: {name} resolves to {manifests[name]}")
' "$sysroot"
echo "ok    the video quickstart package resolves to the sysroot's packages"
rm -rf "$quickstart"

"$environment/bin/python" -I - <<'PYTHON'
import re
import subprocess
from importlib import metadata

distribution = metadata.distribution("hlse")
expression = distribution.metadata["License-Expression"]
if expression != "Apache-2.0":
    raise SystemExit(f"FAIL: License-Expression is {expression!r}")

names = {path.name for path in distribution.files or [] if "licenses" in path.parts}
missing = {"LICENSE", "NOTICE"} - names
if missing:
    raise SystemExit(f"FAIL: the distribution does not carry {sorted(missing)}")
print("ok    the distribution states Apache-2.0 and carries LICENSE and NOTICE")

# The GPL components: the media component, and FFmpeg's and libx264's libraries, by file and by
# what an installed executable links.
gpl = re.compile(r"^(hlse-media|lib(av\w+|sw\w+|postproc|x264)\.so(\.\d+)*)$")
held = [str(path) for path in distribution.files or [] if gpl.match(path.name)]
if held:
    raise SystemExit(f"FAIL: the distribution holds GPL components {held}")
for path in distribution.files or []:
    file = path.locate()
    with open(file, "rb") as opened:
        if opened.read(4) != b"\x7fELF":
            continue
    dynamic = subprocess.run(
        ["readelf", "--dynamic", file], capture_output=True, text=True, check=True
    ).stdout
    needed = re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", dynamic)
    linked = [library for library in needed if gpl.match(library)]
    if linked:
        raise SystemExit(f"FAIL: {path} links GPL components {linked}")
print("ok    the distribution holds and links no GPL component")
PYTHON

# A deployment's package as a user writes it (README, Quickstart), serving `model`, in `$work/$1`.
package() {
    local name=$1 model=$2
    rm -rf "${work:?}/$name"
    mkdir -p "$work/$name/src"
    echo 'fn main() {}' > "$work/$name/src/main.rs"
    cat > "$work/$name/Cargo.toml" <<TOML
[package]
name = "$name"
version = "0.1.0"
edition = "2024"
publish = false

[package.metadata.hlse]
model = "$model"
admin_config = { host = "127.0.0.1", port = 0 }

[workspace]
TOML
}

# `hlse serve` of the package `$1` with no device visible and no media component reachable:
# PATH holds the installation, the toolchain cargo reads the package with, and the system's
# programs. Prints what it wrote; fails explicitly if `timeout` (124) expires or if the
# command unexpectedly succeeds.
serve_expect_refusal() {
    local cargo status=0 output
    cargo=$(dirname "$(command -v cargo)")
    output=$(
        env -u HLSE_MEDIA_BIN \
            PATH="$environment/bin:$cargo:/usr/bin:/bin" \
            CUDA_VISIBLE_DEVICES= \
            XDG_RUNTIME_DIR="$runtime" XDG_STATE_HOME="$runtime" \
            timeout 300 "$environment/bin/hlse" serve "$work/$1" 2>&1
    ) || status=$?
    if ((status == 0)); then
        printf '%s\n' "$output" >&2
        echo "FAIL: hlse serve $1 unexpectedly succeeded without a GPU" >&2
        return 1
    fi
    if ((status == 124)); then
        printf '%s\n' "$output" >&2
        echo "FAIL: hlse serve $1 timed out after 300s" >&2
        return 1
    fi
    printf '%s\n' "$output"
}
# The deployments' runtime directory, on a short path as a user's runtime directory is: the
# sockets in it are bound by their paths, which a Unix socket address bounds to 107 bytes.
runtime=$(mktemp -d /tmp/hlse-install-check.XXXXXX)
cleanup_dirs+=("$runtime")

# The text quickstart: its preparation needs no media component, and its start goes on to the
# engine's, which a host with no visible device refuses.
package text "$work/checkpoint"
output=$(serve_expect_refusal text)
if [[ $output == *hlse-media* ]] \
    || [[ $output != *"failed to start the HLSE engine"* && $output != *"CUDA"* && $output != *"device"* ]]; then
    printf '%s\n' "$output" >&2
    echo "FAIL: the text deployment's preparation did not reach its engine's start" >&2
    exit 1
fi
echo "ok    a text deployment is prepared without the media component"

# A video deployment (a pipeline checkpoint directory: a diffusers modular pipeline, whose root
# states its format and class by `modular_model_index.json`) is refused at its start, by the error
# that names the media component and how to install it; the refusal precedes reading any of the
# pipeline's components, so the index alone suffices.
mkdir -p "$work/pipeline"
echo '{"_class_name": "MiniMaxH3ModularPipeline"}' > "$work/pipeline/modular_model_index.json"
package video "$work/pipeline"
output=$(serve_expect_refusal video)
for stated in "this host cannot serve a video deployment" "\`hlse-media\` is not installed" \
    "GPL-3.0-or-later" "--features vendored" "HLSE_MEDIA_BIN"; do
    if [[ $output != *"$stated"* ]]; then
        printf '%s\n' "$output" >&2
        echo "FAIL: a video deployment without the media component was not refused naming it" >&2
        exit 1
    fi
done
echo "ok    a video deployment without the media component is refused, naming how to install it"
