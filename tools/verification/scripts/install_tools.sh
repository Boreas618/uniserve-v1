#!/bin/bash
# Installs pinned formal verification tools (Verus, TLA+ tools, TLAPS) into
# `${HLSE_TOOLS_DIR:-<repo>/../tools}` when they are not already available via
# `tools/verification/scripts/env.sh`.
#
# Usage:
#   install_tools.sh <verus|tla|tlaps|all>
set -euo pipefail

if (($# != 1)); then
    echo "usage: install_tools.sh <verus|tla|tlaps|all>" >&2
    exit 2
fi

SCRIPTS_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPTS_DIR/../../.." && pwd)
source "$SCRIPTS_DIR/versions.env"
source "$SCRIPTS_DIR/env.sh"

TOOLS_BASE="${HLSE_TOOLS_DIR:-$(dirname "$REPO_ROOT")/tools}"

ensure_verus_toolchain() {
    local verus_dir=$1 toolchain
    if [[ ! -f "$verus_dir/version.json" ]] || ! command -v rustup >/dev/null 2>&1; then
        return 0
    fi
    toolchain=$(python3 -c '
import json, sys
data = json.load(open(sys.argv[1]))
raw = data.get("verus", {}).get("toolchain", "")
print(raw.split()[0] if raw else "")
' "$verus_dir/version.json")
    if [[ -n "$toolchain" ]] && ! rustup toolchain list | awk '{print $1}' | grep -qxF "$toolchain"; then
        rustup toolchain install "$toolchain" --profile minimal --no-self-update
    fi
}

install_verus() {
    local existing
    if existing=$(resolve_verus 2>/dev/null); then
        ensure_verus_toolchain "$(dirname "$existing")"
        echo "verus already available: $existing"
        return 0
    fi
    local arch verus_arch url dest tmp zip_file
    arch=$(uname -m)
    case "$arch" in
        x86_64|amd64)  verus_arch=x86 ;;
        aarch64|arm64) verus_arch=arm64 ;;
        *)
            echo "FAIL: unsupported Verus architecture: $arch" >&2
            return 1
            ;;
    esac
    dest="$TOOLS_BASE/verus/verus-${verus_arch}-linux"
    mkdir -p "$(dirname "$dest")"
    tmp=$(mktemp -d)
    trap "rm -rf $(printf '%q' "$tmp"); trap - RETURN" RETURN
    zip_file="$tmp/verus.zip"
    url="https://github.com/verus-lang/verus/releases/download/release/${VERUS_VERSION}/verus-${VERUS_VERSION}-${verus_arch}-linux.zip"
    curl -fsSL "$url" -o "$zip_file"
    unzip -q "$zip_file" -d "$tmp/unpacked"
    rm -rf "$dest"
    mv "$tmp/unpacked/verus-${verus_arch}-linux" "$dest"
    chmod +x "$dest/verus" "$dest/rust_verify" "$dest/z3"
    ensure_verus_toolchain "$dest"
    echo "installed verus ${VERUS_VERSION}: $dest/verus"
}

install_tlaps() {
    local tla_dir
    tla_dir=$(resolve_tla_tools)
    if [[ -x "$tla_dir/tlaps/bin/tlapm" && -f "$tla_dir/tlaps/lib/tlapm/stdlib/TLAPS.tla" ]]; then
        echo "tlaps already available: $tla_dir/tlaps/bin/tlapm"
        return 0
    fi
    local arch tmp archive
    arch=$(uname -m)
    if [[ "$arch" != "x86_64" && "$arch" != "amd64" ]]; then
        echo "FAIL: prebuilt TLAPS archive is published for x86_64 only (found $arch); pre-provision HLSE_TOOLS_DIR/tla/tlaps" >&2
        return 1
    fi
    mkdir -p "$tla_dir/tlaps"
    tmp=$(mktemp -d)
    trap "rm -rf $(printf '%q' "$tmp"); trap - RETURN" RETURN
    archive="$tmp/tlaps.tar.gz"
    curl -fsSL "$TLAPS_URL_X86_64" -o "$archive"
    tar -xzf "$archive" -C "$tla_dir/tlaps" --strip-components=1
    echo "installed tlaps ${TLAPS_RELEASE}: $tla_dir/tlaps/bin/tlapm"
}

install_apalache() {
    local tla_dir tmp archive
    tla_dir=$(resolve_tla_tools)
    if [[ -f "$tla_dir/apalache/lib/apalache.jar" ]]; then
        echo "apalache already available: $tla_dir/apalache/lib/apalache.jar"
        return 0
    fi
    mkdir -p "$tla_dir/apalache"
    tmp=$(mktemp -d)
    trap "rm -rf $(printf '%q' "$tmp"); trap - RETURN" RETURN
    archive="$tmp/apalache.tgz"
    curl -fsSL "$APALACHE_URL" -o "$archive"
    tar -xzf "$archive" -C "$tla_dir/apalache" --strip-components=1
    echo "installed apalache ${APALACHE_RELEASE}: $tla_dir/apalache/lib/apalache.jar"
}

install_tla() {
    local tla_dir
    tla_dir=$(resolve_tla_tools)
    mkdir -p "$tla_dir"
    if [[ ! -f "$tla_dir/tla2tools.jar" ]]; then
        curl -fsSL "$TLA2TOOLS_URL" -o "$tla_dir/tla2tools.jar.tmp"
        mv "$tla_dir/tla2tools.jar.tmp" "$tla_dir/tla2tools.jar"
        echo "installed tla2tools ${TLA2TOOLS_RELEASE}: $tla_dir/tla2tools.jar"
    else
        echo "tla2tools already available: $tla_dir/tla2tools.jar"
    fi
    install_tlaps
    install_apalache
}

case "$1" in
    verus) install_verus ;;
    tla)   install_tla ;;
    tlaps) install_tla ;;
    all)   install_verus; install_tla ;;
    *)
        echo "usage: install_tools.sh <verus|tla|tlaps|all>" >&2
        exit 2
        ;;
esac
