# The repository's checks and test suites. cargo is rustup's, at the release
# `rust-toolchain.toml` pins; every Python command runs in the repository's
# environment, which installs the `evoserve` executable the tests run. Serving
# is `evoserve serve <package>`, a policy package directory (docs/configuration.md).

# A recipe's arguments reach its command as the shell's positional arguments,
# so `"$@"` passes each one as it was given, a marker expression's spaces
# included.
set positional-arguments

# A Python command, in the repository's environment with the extras of the
# development tools and the tests (docs/testing.md), which uv
# first brings up to date with the lockfile.
uv_run := "uv run --locked --extra dev --extra test"

# Where a GPU suite writes what a run leaves: pytest's temporary directory,
# which holds every server's log, and the JUnit report. `just e2e=DIR <recipe>`
# names another directory.
e2e := "artifacts/e2e/" + datetime_utc("%Y%m%dT%H%M%SZ")

[doc("Format check (Rust)")]
fmt:
    cargo fmt --all -- --check

[doc("Clippy lint (Rust); arguments go to cargo, such as `--features media/vendored`")]
clippy *cargo:
    cargo clippy --workspace --all-targets "$@" -- -D warnings

[doc("Run Rust tests; arguments go to cargo")]
test-rust *cargo:
    cargo test --workspace "$@"

[doc("Build benchmarks without running; arguments go to cargo")]
bench-build *cargo:
    cargo bench --workspace --no-run "$@"

# The base's layer rules (`[workspace.metadata.rules]` of `Cargo.toml`): every crate of the served
# system other than a backend forbids `unsafe`, depends on neither `platform` nor `wasmtime`
# directly, and disallows the clock, files, sockets, processes, threads and type inspection in a
# `clippy.toml` of its own, which for a package is the one `tools/ownership/rules.py --write`
# generates. The check prints the crates that break each rule and fails when they differ from the
# crates listed for it or a package's file is not the generated one; cargo-deny enforces the
# dependency grants of `deny.toml`, the workspace's `unsafe_code = "forbid"` every build, and
# Clippy each crate's disallowed paths.
[doc("Layer rules: the crates that break each rule, dependency bans and the core's disallowed paths")]
rules:
    python3 -I tools/ownership/rules.py
    cargo deny check bans
    cargo clippy -p evoserve-core --lib --no-deps -- -D warnings

[doc("Lint: fmt + clippy + ruff")]
lint: fmt clippy
    {{ uv_run }} ruff check tests
    {{ uv_run }} ruff format --check tests

[doc("Fast Python tests (CPU only); arguments go to pytest")]
test-python-fast *pytest:
    {{ uv_run }} pytest -m "unit and not gpu" "$@"

# One pytest-xdist worker per GPU the run may lease, each case on the GPUs it
# leases (docs/testing.md). pytest makes its temporary directory, but not the
# directories above it.
[doc("End-to-end Python tests (GPU); arguments go to pytest, such as a module")]
test-python-gpu *pytest:
    mkdir -p "{{ e2e }}"
    {{ uv_run }} pytest -n auto --dist loadgroup --basetemp "{{ e2e }}/pytest" \
        --junitxml "{{ e2e }}/junit.xml" -m "e2e and gpu" "$@"

# Every deployment runs `evoserve` under memcheck (tests/python/sanitizer/evoserve),
# its engines included, with more of each device left free
# (tests/python/sanitizer/options.toml) and every wait stretched (docs/testing.md).
[doc("The missing-state tests (GPU) under compute-sanitizer's memcheck; arguments go to pytest")]
test-python-sanitizer *pytest:
    {{ just_executable() }} e2e="{{ e2e }}" test-python-gpu --evoserve tests/python/sanitizer/evoserve --time-scale 20 \
        --serve-config tests/python/sanitizer/options.toml \
        -m "e2e and gpu and missing_state" "$@"

[doc("Verify the shipped evoserve-core crate in place with Verus (zero escapes, default-off serde)")]
verus-core *verus:
    tools/verification/scripts/verus_core.sh "$@"

[doc("Verify workspace crate layering and dependency boundaries")]
verify-arch:
    #!/usr/bin/env bash
    set -euo pipefail
    # Layer 1: default evoserve-core has zero serde and zero workspace crate edges.
    ROOT=$(pwd)
    if cargo tree -p evoserve-core --no-default-features -e normal --offline | grep -qw serde; then
        echo "FAIL: default evoserve-core dependency tree contains serde" >&2
        exit 1
    fi
    if cargo tree -p evoserve-core --no-default-features -e normal --offline --depth 1 | tail -n +2 | grep -Fq "($ROOT/"; then
        echo "FAIL: evoserve-core depends on another workspace crate" >&2
        exit 1
    fi
    # Layer 2: daemon never pulls engine, tensor/ops/nn, media, wasmtime, or protocol crates.
    if cargo tree -p daemon -e normal --offline | grep -qE '\b(engine|tensor|ops|nn|media|wasmtime|axum|datafusion|arrow|hf-hub|reqwest|zeromq)\b'; then
        echo "FAIL: daemon violates layer boundary" >&2
        exit 1
    fi
    # Layer 2: engine never depends on daemon; storage-server never depends on daemon/engine/tensor/nn.
    if cargo tree -p engine -e normal --offline | grep -qE '\bdaemon v'; then
        echo "FAIL: engine depends on daemon" >&2
        exit 1
    fi
    if cargo tree -p storage-server -e normal --offline | grep -qE '\b(daemon|engine|tensor|nn) v'; then
        echo "FAIL: storage-server violates layer boundary" >&2
        exit 1
    fi
    # Layer 2: tensor depends on zero workspace crates; nn has no direct platform edge.
    if cargo tree -p tensor -e normal --offline --depth 1 | tail -n +2 | grep -Fq "($ROOT/"; then
        echo "FAIL: tensor depends on a workspace crate" >&2
        exit 1
    fi
    if cargo tree -p nn -e normal --offline --depth 1 | grep -qE '\bplatform v'; then
        echo "FAIL: nn directly depends on platform" >&2
        exit 1
    fi
    echo "ok    verify-arch: all crate layer boundaries hold"

[doc("Run all checks")]
test-all: fmt clippy test-rust bench-build test-python-fast verify-arch
