//! How the base runs cargo on a crate it reads (`builder::cargo`): with no program named by a
//! cargo configuration the base did not mean cargo to read.
//!
//! The test stands alone in its binary: it sets the process's `TMPDIR`, which every toolchain
//! child's scratch directory lies under, and no other test may read the environment meanwhile.

#![cfg(test)]

use std::os::unix::fs::PermissionsExt as _;
use std::time::Duration;

use builder::child::{ChildExit, Sink};

/// cargo run by the base reads no configuration from the directories above a toolchain child's
/// scratch directory: the host's temporary directory, where any user may write a `.cargo`
/// whose `build.rustc-wrapper` cargo would run as the compiler.
#[test]
fn cargo_runs_no_wrapper_a_configuration_above_its_scratch_directory_names() {
    let root = tempfile::tempdir().unwrap();
    let temporary = root.path().join("tmp");
    let configuration = temporary.join(".cargo");
    std::fs::create_dir_all(&configuration).unwrap();

    // The wrapper fails whatever cargo asks of it, so a cargo that runs it fails.
    let wrapper = root.path().join("wrapper.sh");
    std::fs::write(&wrapper, "#!/bin/sh\necho 'the wrapper ran' >&2\nexit 1\n").unwrap();
    std::fs::set_permissions(&wrapper, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(
        configuration.join("config.toml"),
        format!("[build]\nrustc-wrapper = \"{}\"\n", wrapper.display()),
    )
    .unwrap();

    let crate_directory = root.path().join("probe");
    std::fs::create_dir_all(crate_directory.join("src")).unwrap();
    std::fs::write(
        crate_directory.join("Cargo.toml"),
        "[package]\nname = \"probe\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
    )
    .unwrap();
    std::fs::write(crate_directory.join("src/main.rs"), "fn main() {}\n").unwrap();
    let lockfile = crate_directory.join("Cargo.lock");
    std::fs::write(&lockfile, "").unwrap();

    // SAFETY: this binary runs this test alone, so no other thread reads the environment.
    unsafe {
        std::env::set_var("TMPDIR", &temporary);
        std::env::remove_var("RUSTC_WRAPPER");
    }

    let finished = builder::cargo::child(&crate_directory, Duration::from_secs(120), 4 << 30)
        .unwrap()
        .args(["metadata", "--format-version", "1", "--offline"])
        .arg("--manifest-path")
        .arg(crate_directory.join("Cargo.toml"))
        .stdout(Sink::Capture)
        .stderr(Sink::Capture)
        .writable_file(&lockfile)
        .run()
        .unwrap();
    assert!(
        matches!(finished.outcome, ChildExit::Exited(status) if status.success()),
        "{:?}: {}",
        finished.outcome,
        String::from_utf8_lossy(&finished.stderr)
    );
}
