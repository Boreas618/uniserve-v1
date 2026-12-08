#!/usr/bin/env bash
# Builds and installs HLSE's media component from its source release, as a user who receives
# that release does, and exercises the result.
#
# The check makes the component's source release of REVISION (tools/release/media_source.sh),
# unpacks it apart from the checkout, installs its package (`backends/media/package`) into a fresh
# Python environment with `uv pip install`, building in a Cargo target directory of its own with
# Cargo offline and no `curl` to run, so that the release's vendored crates and source archives
# are all the build has; it then removes the unpacked source and requires:
#   - the installed `hlse-media` to load the libraries it links and run, refusing to start
#     without the channel its supervisor passes;
#   - the executable's run path to be `$ORIGIN/../lib/hlse-media` and every library it loads
#     (FFmpeg's and libx264's) to come from the installation's `lib/hlse-media`, also after
#     the installation's files are moved to another prefix;
#   - the installed distribution to state `License-Expression: GPL-3.0-or-later` and to carry
#     COPYING, COPYING.GPLv2, LICENSE, NOTICE and CORRESPONDING-SOURCE.
# The source release is kept in WORK_DIR: it is what a publication of the package offers beside it.
#
# Needs git, uv, cargo (rustup's), curl, readelf, ldd, a C compiler, make, tar with xz, and nasm on
# x86-64. Exits non-zero at the first step that fails.
#   media_check.sh [REVISION] [WORK_DIR]
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
revision=${1:-HEAD}
work=${2:-$(mktemp -d)}
mkdir -p "$work"
work=$(cd "$work" && pwd)
environment="$work/env"
python=${PYTHON:-python3.12}

release=$("$root/tools/release/media_source.sh" "$revision" "$work" | tail -n 1)
echo "ok    source release $release"

rm -rf "$work/unpacked" "$environment" "$work/moved"
mkdir -p "$work/unpacked"
tar -xzf "$release" -C "$work/unpacked"
unpacked=("$work"/unpacked/*)
if ((${#unpacked[@]} != 1)) || [[ ! -d ${unpacked[0]} ]]; then
    echo "FAIL: expected one unpacked directory under $work/unpacked, got ${#unpacked[@]}" >&2
    exit 1
fi
source_dir=${unpacked[0]}

# Every crate the build uses is vendored in the release, and the FFmpeg and libx264 archives lie
# beside sources.toml, so the build reads no registry and fetches no archive: Cargo is offline,
# the `curl` the vendored build would fetch an archive with fails, and the target directory is
# new, so no earlier build's FFmpeg stands in for the release's.
rm -rf "$work/target" "$work/offline"
mkdir -p "$work/offline"
printf '#!/bin/sh\necho "curl: the build of the source release fetches nothing" >&2\nexit 1\n' \
    > "$work/offline/curl"
chmod +x "$work/offline/curl"
uv venv --python "$python" "$environment"
VIRTUAL_ENV="$environment" CARGO_NET_OFFLINE=true CARGO_TARGET_DIR="$work/target" \
    PATH="$work/offline:$PATH" uv pip install "$source_dir/backends/media/package"

# What the installation runs must not come from the unpacked source.
rm -rf "$work/unpacked"

# Started without a channel, an `hlse-media` that loads and runs refuses its arguments by
# naming `--channel`.
runs() {
    local program=$1 output
    if output=$("$program" 2>&1); then
        echo "FAIL: $program started without a channel" >&2
        return 1
    fi
    if [[ $output != *--channel* ]]; then
        printf '%s\n' "$output" >&2
        echo "FAIL: $program did not run" >&2
        return 1
    fi
}

# The libraries `program` loads come from `libraries`: FFmpeg's and libx264's at least, and none
# is missing.
loads() {
    local program=$1 libraries resolved library path
    libraries=$(realpath "$2")
    resolved=$(ldd "$program")
    if [[ $resolved == *"not found"* ]]; then
        printf '%s\n' "$resolved" >&2
        echo "FAIL: $program does not find a library it links" >&2
        return 1
    fi
    for library in libavcodec libavformat libavfilter libavutil libswscale libswresample libx264; do
        path=$(sed -nE "s/^[[:space:]]*$library\.so(\.[0-9]+)* => (.*) \(0x[0-9a-f]+\)$/\2/p" <<<"$resolved")
        if [[ -z $path || $(dirname "$(realpath "$path")") != "$libraries" ]]; then
            printf '%s\n' "$resolved" >&2
            echo "FAIL: $program does not load $library from $libraries" >&2
            return 1
        fi
    done
}

program="$environment/bin/hlse-media"
runs "$program"
loads "$program" "$environment/lib/hlse-media"
run_path=$(readelf --dynamic "$program" | sed -n 's/.*(RUNPATH).*\[\(.*\)\]$/\1/p')
if [[ $run_path != "\$ORIGIN/../lib/hlse-media" ]]; then
    echo "FAIL: hlse-media's run path is '$run_path'" >&2
    exit 1
fi
echo "ok    hlse-media runs from the installation with the libraries it installed"

# The installation's files work from another prefix.
mkdir -p "$work/moved/bin" "$work/moved/lib"
cp "$program" "$work/moved/bin/"
cp -r "$environment/lib/hlse-media" "$work/moved/lib/"
runs "$work/moved/bin/hlse-media"
loads "$work/moved/bin/hlse-media" "$work/moved/lib/hlse-media"
echo "ok    hlse-media runs with its libraries from another prefix"

"$environment/bin/python" -I - <<'PYTHON'
from importlib import metadata

distribution = metadata.distribution("hlse-media")
expression = distribution.metadata["License-Expression"]
if expression != "GPL-3.0-or-later":
    raise SystemExit(f"FAIL: License-Expression is {expression!r}")

names = {path.name for path in distribution.files or [] if "licenses" in path.parts}
required = {"COPYING", "COPYING.GPLv2", "LICENSE", "NOTICE", "CORRESPONDING-SOURCE"}
missing = required - names
if missing:
    raise SystemExit(f"FAIL: the distribution does not carry {sorted(missing)}")
print(
    "ok    the distribution states GPL-3.0-or-later and carries "
    + ", ".join(sorted(required))
)
PYTHON
