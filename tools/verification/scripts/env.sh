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

# Checks a Verus log for evidence that the proof ran and held: its last results line,
# `verification results:: <n> verified, 0 errors`, with at least one function verified. A log
# without that line (Verus did not finish, or a filter selected nothing) or with any error fails.
# Prints the line on success.
#   verus_verified LOG
verus_verified() {
    local log=$1 results
    # A log without the line (grep finding nothing, or no log) is the failure reported below.
    results=$(grep -E '^verification results:: [0-9]+ verified, [0-9]+ errors' "$log" | tail -n 1) || true
    if [[ ! $results =~ ^verification\ results::\ ([0-9]+)\ verified,\ ([0-9]+)\ errors ]]; then
        echo "FAIL: $log holds no Verus results line" >&2
        return 1
    fi
    if ((BASH_REMATCH[2] != 0 || BASH_REMATCH[1] == 0)); then
        echo "FAIL: Verus reports $results" >&2
        return 1
    fi
    printf '%s\n' "$results"
}

# Stops the solver processes TLAPS left behind for MODULE, but only those whose working directory
# lies under DIR: provers of the same module name in another worktree or proof directory belong to
# another run and are left alone.
#   reap_provers MODULE DIR
reap_provers() {
    local module=$1 dir=$2 pid cwd
    for pid in $(pgrep -f "[t]lacache/$module.tlaps/" || true); do
        cwd=$(readlink "/proc/$pid/cwd" 2>/dev/null) || continue
        case "$cwd/" in
            "$dir"/*) kill "$pid" 2>/dev/null || true ;;
        esac
    done
}
