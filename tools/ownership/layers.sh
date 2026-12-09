#!/usr/bin/env bash
# The workspace's crate layering: which crates each layer may reach through its normal
# dependencies (README.md, Architecture). It reads each crate's dependency graph with
# `cargo tree --offline` and fails when
#
#   - the default `hlse-core` reaches `serde` or depends on another workspace crate;
#   - `daemon` reaches the engine, the numerical crates, media, `wasmtime` or a protocol crate;
#   - `engine` reaches `daemon`;
#   - `storage-server` reaches `daemon`, `engine`, `tensor` or `weights`;
#   - `tensor` depends on another workspace crate;
#   - `weights` depends on `platform` directly.
#
# A graph it cannot read fails the check: every query must exit zero and print the tree of the
# crate it names (its root line `<crate> v<version> (<path>)`), so no boundary is reported as
# holding from a missing or foreign graph.
#   layers.sh [WORKSPACE_ROOT]
set -euo pipefail

root=$(cd "${1:-$(dirname "${BASH_SOURCE[0]}")/../..}" && pwd)
cd "$root"

# The dependency tree of one crate, `cargo tree -p <crate> [options]`. Exits the check when cargo
# fails or the tree's first line is not the crate's own: the caller assigns the result, so
# `set -e` ends the script on this function's failure.
tree() {
    local crate=$1 output
    shift
    if ! output=$(cargo tree -p "$crate" --locked --offline "$@"); then
        echo "FAIL: cannot read the dependency graph of $crate (cargo tree -p $crate $*)" >&2
        return 1
    fi
    if [[ ${output%%$'\n'*} != "$crate v"* ]]; then
        echo "FAIL: the dependency graph of $crate does not start at $crate (cargo tree -p $crate $*)" >&2
        return 1
    fi
    printf '%s\n' "$output"
}

# The direct dependencies of a tree read with `--depth 1`: every line below its root.
direct() {
    tail -n +2 <<<"$1"
}

# Strips trailing ` (<path>)` annotations so workspace directory names (such as a worktree named
# `engine-host`) cannot falsely match crate names in `cargo tree` output.
crates() {
    sed 's/ ([^)]*)$//' <<<"$1"
}

failed=0
violation() {
    echo "FAIL: $1" >&2
    failed=1
}

# Each graph is read whole before any is interpreted; `grep` reads a here-string, so a match
# never closes a pipe on cargo.
core=$(tree hlse-core --no-default-features -e normal)
core_direct=$(tree hlse-core --no-default-features -e normal --depth 1)
daemon=$(tree daemon -e normal)
engine=$(tree engine -e normal)
storage=$(tree storage-server -e normal)
tensor_direct=$(tree tensor -e normal --depth 1)
weights_direct=$(tree weights -e normal --depth 1)

# The core: no serde in its default build and no edge to another workspace crate, whose lines
# name a path under the workspace root.
if crates "$core" | grep -qE '\bserde v'; then
    violation "default hlse-core dependency tree contains serde"
fi
if direct "$core_direct" | grep -Fq "($root/"; then
    violation "hlse-core depends on another workspace crate"
fi

# The daemon executes no package code and holds no numerical or protocol crate.
if crates "$daemon" | grep -qE '\b(engine|tensor|ops|weights|media|wasmtime|axum|datafusion|arrow|hf-hub|reqwest|zeromq) v'; then
    violation "daemon violates its layer boundary"
fi
if crates "$engine" | grep -qE '\bdaemon v'; then
    violation "engine depends on daemon"
fi
if crates "$storage" | grep -qE '\b(daemon|engine|tensor|weights) v'; then
    violation "storage-server violates its layer boundary"
fi

# The numerical crates: tensor stands alone, and weights reaches the device only through ops.
if direct "$tensor_direct" | grep -Fq "($root/"; then
    violation "tensor depends on a workspace crate"
fi
if direct "$weights_direct" | grep -qE '\bplatform v'; then
    violation "weights directly depends on platform"
fi

if ((failed)); then
    exit 1
fi
echo "ok    layers: all crate layer boundaries hold"
