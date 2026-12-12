# The repository's checks and test suites. cargo is rustup's, at the release
# `rust-toolchain.toml` pins; every Python command runs in the repository's
# environment, which installs the `hlse` executable the tests run. Serving
# is `hlse serve <package>`, a policy package directory (docs/configuration.md).

# A recipe's arguments reach its command as the shell's positional arguments,
# so `"$@"` passes each one as it was given, a marker expression's spaces
# included.
set positional-arguments

# A Python command, in the repository's environment with the extras of the
# development tools and the tests, which uv first brings up to date with the
# lockfile.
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
# `clippy.toml` of its own. The `ownership-defects` Rust test suite checks every crate's class,
# layering boundaries, `clippy.toml` entries, and `deny.toml` wrappers; cargo-deny enforces the
# dependency bans of `deny.toml` (of every crate, with every feature), the workspace's
# `unsafe_code = "forbid"` every build, and Clippy each crate's disallowed paths.
[doc("Layer rules: workspace structural rules, dependency bans and the core's disallowed paths")]
rules:
    cargo test -p ownership-defects --test workspace_rules
    cargo deny --all-features check bans
    cargo clippy -p hlse-core --lib --no-deps -- -D warnings

# The release's third-party licenses (docs/licenses.md): the base's license policy of `deny.toml`
# over the workspace's default features, which every program of the `hlse` distribution, the
# tools and the sysroot's packages are built with; the media component's policy
# (`backends/media/deny.toml`) over `hlse-media` as its package builds it; and the advisories and
# sources of every crate with every feature.
[doc("Licenses: the license, advisory and source policies")]
licenses:
    cargo deny check licenses
    cargo deny --config backends/media/deny.toml --manifest-path backends/media/Cargo.toml \
        --features vendored check licenses
    cargo deny --all-features check advisories sources

# The Python the repository maintains: packaging and the test suites
# (the formal verification scripts keep their own style).
python_sources := "setup.py tests"

[doc("Lint: fmt + clippy + ruff")]
lint: fmt clippy
    {{ uv_run }} ruff check {{ python_sources }}
    {{ uv_run }} ruff format --check {{ python_sources }}

[doc("Fast Python tests (CPU only); arguments go to pytest")]
test-python-fast *pytest:
    {{ uv_run }} pytest -m "unit and not gpu" "$@"

# The built-in kernel package's device checks: the tests that
# launch its programs through PyTorch in the repository's environment, then the
# ones that compile them through the compile environment's own drivers, in an
# environment of the compile lock and its test group (`.venv-test`) apart from
# the one engines compile with, whose distributions are part of every module's
# key.
[doc("The built-in kernel package's device checks (GPU)")]
test-python-kernels:
    {{ uv_run }} pytest -m "unit and gpu"
    UV_PROJECT_ENVIRONMENT="{{ justfile_directory() }}/backends/builder/python/.venv-test" uv run --locked \
        --project backends/builder/python --group test pytest -m gpu backends/builder/python/tests

# One pytest-xdist worker per GPU the run may lease, each case on the GPUs it
# leases (tests/python/e2e/conftest.py). pytest makes its temporary directory, but not the
# directories above it.
[doc("End-to-end Python tests (GPU); arguments go to pytest, such as a module")]
test-python-gpu *pytest:
    mkdir -p "{{ e2e }}"
    {{ uv_run }} pytest -n auto --dist loadgroup --basetemp "{{ e2e }}/pytest" \
        --junitxml "{{ e2e }}/junit.xml" -m "e2e and gpu" "$@"

# Every deployment runs `hlse` under memcheck (tests/python/sanitizer/hlse),
# its engines included, with more of each device left free
# (tests/python/sanitizer/options.toml) and every wait stretched (`--time-scale`).
[doc("The missing-state tests (GPU) under compute-sanitizer's memcheck; arguments go to pytest")]
test-python-sanitizer *pytest:
    {{ just_executable() }} e2e="{{ e2e }}" test-python-gpu --hlse tests/python/sanitizer/hlse --time-scale 20 \
        --serve-config tests/python/sanitizer/options.toml \
        -m "e2e and gpu and missing_state" "$@"

[doc("List hardware-tagged #[ignore] Rust tests grouped by [hw:<tier>]")]
rust-gpu-list *args:
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py list "$@"

[doc("Validate that every #[ignore] Rust test declares a valid [hw:<tier>] tag")]
verify-rust-gpu-tags:
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py validate

[doc("Single-GPU ignored Rust tests ([hw:gpu1]); arguments go to rust_gpu_suites.py")]
test-rust-gpu-1 *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run gpu1 --output-dir "{{ e2e }}/rust-gpu1" "$@"

[doc("Single-GPU + RDMA/NIXL ignored Rust tests ([hw:gpu1-rdma])")]
test-rust-gpu-1-rdma *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run gpu1-rdma --output-dir "{{ e2e }}/rust-gpu1-rdma" "$@"

[doc("Single-host multi-GPU ignored Rust tests ([hw:gpu4]: 2-4 GPUs, NVSwitch/MNNVL fabric/handoff)")]
test-rust-gpu-4 *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run gpu4 --output-dir "{{ e2e }}/rust-gpu4" "$@"

[doc("Two-host MNNVL/RDMA ignored Rust tests ([hw:mnnvl-2node]; requires HLSE_PEER_HOST)")]
test-rust-mnnvl-2node *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run mnnvl-2node --output-dir "{{ e2e }}/rust-mnnvl-2node" "$@"

[doc("External-checkpoint meta/CPU ignored Rust tests ([hw:checkpoint])")]
test-rust-checkpoints *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run checkpoint --output-dir "{{ e2e }}/rust-checkpoint" "$@"

[doc("Long measurement/stress ignored Rust tests ([hw:benchmark], opt-in)")]
test-rust-gpu-bench *args:
    mkdir -p "{{ e2e }}"
    python3 tests/support/src/hlse_testing/rust_gpu_suites.py run benchmark --output-dir "{{ e2e }}/rust-benchmark" "$@"

[doc("Verify the shipped hlse-core crate in place with Verus (zero escapes, default-off serde)")]
verus-core *verus:
    tools/verification/scripts/verus_core.sh "$@"

# Every TLA+ module of the formal models parsed by SANY, the TLA+ tools' front end, a symbol
# that two imported modules declare differently counting as an error (tools/verification/README.md).
[doc("Parse every TLA+ module of tools/verification with SANY")]
verify-tla *args:
    tools/verification/scripts/sany.sh "$@"

[doc("Validate formal verification model.toml manifests, tool pins, and README summary markers")]
verify-manifests:
    python3 tools/verification/scripts/runner.py validate
    python3 tools/verification/scripts/report.py check-readme

[doc("Run TLAPS proofs across all declared models (or named models)")]
prove-tla *models:
    python3 tools/verification/scripts/runner.py prove-all "$@"

[doc("Run TLC & trace verification suites across all declared models (or named models)")]
verify-suites *models:
    python3 tools/verification/scripts/runner.py suite-all "$@"

# The updater driven through every input sequence of its small deployments
# (`backends/daemon/src/updates/enumeration.rs`), each transition checked to be a step of
# `Updater.tla`: the `trace` part of the convergence model's suite, from an empty directory, so
# the transitions checked are those of this checkout. The suite builds the enumeration with
# optimization and the daemon's `verification` feature, which adds the configurations that take
# a build without optimization hours; `just test-rust` enumerates only the others.
[doc("Enumerate every updater configuration (optimized) and check each transition against Updater.tla")]
verify-enumeration:
    rm -rf "{{ justfile_directory() }}/artifacts/verification/convergence/enumeration"
    CONVERGENCE_TRANSITIONS="{{ justfile_directory() }}/artifacts/verification/convergence/enumeration" \
        python3 tools/verification/scripts/runner.py suite convergence trace

# The engine's worker group replayed against recorded completions, batches and stamped requests in
# every interleaving the recordings allow (`backends/engine/tests/it/obligations.rs`), each step
# checked against the control-plane obligations A1 to A4: the `obligations` part of the scheduler
# model's suite. The suite builds the cases with optimization and the engine's `verification`
# feature, which alone compiles them; a build without optimization takes tens of minutes over
# them, so `just test-rust` runs none.
[doc("Replay the engine workers through every interleaving of their recordings (optimized) against obligations A1-A4")]
verify-obligations:
    python3 tools/verification/scripts/runner.py suite scheduler obligations

[doc("Render or check formal verification summaries from real Verus/SANY/TLAPS/TLC logs")]
verification-report *args:
    python3 tools/verification/scripts/report.py "$@"

# The crates each layer may reach through its normal dependencies (`deny.toml` and `tests/ownership`).
[doc("Verify workspace crate layering and dependency boundaries")]
verify-arch:
    cargo deny --all-features check bans
    cargo test -p ownership-defects --test workspace_rules

[doc("Run all checks")]
test-all: fmt clippy test-rust bench-build test-python-fast verify-arch verify-manifests
