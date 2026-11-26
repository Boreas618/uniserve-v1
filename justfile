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
# dependency grants of `deny.toml` (of every crate, with every feature), the workspace's
# `unsafe_code = "forbid"` every build, and Clippy each crate's disallowed paths.
[doc("Layer rules: the crates that break each rule, dependency bans and the core's disallowed paths")]
rules:
    python3 -I tools/ownership/rules.py
    cargo deny --all-features check bans
    cargo clippy -p evoserve-core --lib --no-deps -- -D warnings

# The release's third-party licenses (docs/licenses.md): the base's license policy of `deny.toml`
# over the workspace's default features, which every program of the `evoserve` distribution, the
# tools and the sysroot's packages are built with; the media component's policy
# (`backends/media/deny.toml`) over `evoserve-media` as its package builds it; the advisories and
# sources of every crate with every feature; and the inventory of `docs/licenses/` against the
# locks. cargo-deny fetches the RustSec advisory database, and the inventory reads the Python
# wheels' metadata from the package index; it runs in the repository's environment, for
# `packaging`, which needs none of the executables the project builds: the environment is brought
# to the lock's development tools without installing the project or removing what it holds.
[doc("Licenses: the license, advisory and source policies and the license inventory")]
licenses:
    cargo deny check licenses
    cargo deny --config backends/media/deny.toml --manifest-path backends/media/Cargo.toml \
        --features vendored check licenses
    cargo deny --all-features check advisories sources
    uv sync --locked --inexact --no-install-project --extra dev
    .venv/bin/python -I tools/release/licenses.py

# The Python the repository maintains: the test suites and the tools' scripts (the formal
# verification scripts keep their own style).
python_sources := "tests tools/cases tools/ownership tools/naming tools/profile tools/release"

[doc("Lint: fmt + clippy + ruff")]
lint: fmt clippy
    {{ uv_run }} ruff check {{ python_sources }}
    {{ uv_run }} ruff format --check {{ python_sources }}

[doc("Fast Python tests (CPU only); arguments go to pytest")]
test-python-fast *pytest:
    {{ uv_run }} pytest -m "unit and not gpu" "$@"

# The built-in kernel package's device checks (docs/testing.md): the tests that
# launch its programs through PyTorch in the repository's environment, then the
# ones that compile them through the compile environment's own drivers, in an
# environment of the compile lock and its test group (`.venv-test`) apart from
# the one engines compile with, whose distributions are part of every module's
# key.
[doc("The built-in kernel package's device checks (GPU)")]
test-python-kernels:
    {{ uv_run }} pytest -m "unit and gpu"
    UV_PROJECT_ENVIRONMENT="{{ justfile_directory() }}/backends/compile/python/.venv-test" uv run --locked \
        --project backends/compile/python --group test pytest -m gpu backends/compile/python/tests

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

# Every TLA+ module of the formal models parsed by SANY, the TLA+ tools' front end, a symbol
# that two imported modules declare differently counting as an error (tools/verification/README.md).
[doc("Parse every TLA+ module of tools/verification with SANY")]
verify-tla:
    tools/verification/scripts/sany.sh

# The crates each layer may reach through its normal dependencies (`tools/ownership/layers.sh`).
# A dependency graph cargo cannot produce fails the check.
[doc("Verify workspace crate layering and dependency boundaries")]
verify-arch:
    tools/ownership/layers.sh

[doc("Run all checks")]
test-all: fmt clippy test-rust bench-build test-python-fast verify-arch
