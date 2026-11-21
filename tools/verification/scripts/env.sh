#!/bin/bash
# Shared tool discovery for `tools/verification/` shell scripts.
#
# Resolves `VERUS`, `TLA_TOOLS`, and `PATH` from environment variables, `PATH`,
# or an optional sibling tools directory (`${EVOSERVE_TOOLS_DIR:-$(dirname "$REPO_ROOT")/tools}`),
# avoiding machine-specific hardcoded paths.

_env_root="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"

if [[ -d "${CARGO_HOME:-$HOME/.cargo}/bin" ]]; then
    case ":$PATH:" in
        *":${CARGO_HOME:-$HOME/.cargo}/bin:"*) ;;
        *) export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH" ;;
    esac
fi

resolve_verus() {
    if [[ -n "${VERUS:-}" ]]; then
        printf '%s\n' "$VERUS"
        return 0
    fi
    if command -v verus >/dev/null 2>&1; then
        command -v verus
        return 0
    fi
    if [[ -n "${VERUS_HOME:-}" && -x "$VERUS_HOME/verus" ]]; then
        printf '%s\n' "$VERUS_HOME/verus"
        return 0
    fi
    local arch verus_arch tools_base candidate
    arch=$(uname -m)
    case "$arch" in
        aarch64|arm64) verus_arch=arm64 ;;
        x86_64|amd64)  verus_arch=x86 ;;
        *)             verus_arch="$arch" ;;
    esac
    tools_base="${EVOSERVE_TOOLS_DIR:-$(dirname "$_env_root")/tools}"
    candidate="$tools_base/verus/verus-${verus_arch}-linux/verus"
    if [[ -x "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    echo "FAIL: verus not found on PATH; set VERUS=/path/to/verus or VERUS_HOME" >&2
    return 1
}

resolve_tla_tools() {
    if [[ -n "${TLA_TOOLS:-}" ]]; then
        printf '%s\n' "$TLA_TOOLS"
        return 0
    fi
    local tools_base candidate
    tools_base="${EVOSERVE_TOOLS_DIR:-$(dirname "$_env_root")/tools}"
    candidate="$tools_base/tla"
    if [[ -d "$candidate" ]]; then
        printf '%s\n' "$candidate"
        return 0
    fi
    if command -v tlapm >/dev/null 2>&1; then
        dirname "$(dirname "$(command -v tlapm)")"
        return 0
    fi
    printf '%s\n' "$candidate"
}
