//! Shared wasm package build helper for `registry` integration tests.

use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) fn build_package_wasm(
    manifest_path: Option<&str>,
    package: &str,
    bin_name: &str,
) -> Vec<u8> {
    let target = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("packages");
    // The cargo that compiled this suite runs the build, and the rustc beside it compiles every
    // crate: the rustc on the `PATH` is rustup's proxy, which picks its toolchain by the working
    // directory and the host's default when the suite runs outside `cargo test`, and could build
    // host dependencies with another release than the one that later reads them.
    let mut cmd = Command::new(env!("CARGO"));
    cmd.env("RUSTC", Path::new(env!("CARGO")).with_file_name("rustc"))
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args([
            "--config",
            r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#,
        ]);
    if let Some(manifest) = manifest_path {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(manifest);
        cmd.arg("--manifest-path").arg(workspace_root);
    }
    let build = cmd
        .args(["--package", package])
        .arg("--target-dir")
        .arg(&target)
        .output()
        .expect("cargo runs");
    assert!(
        build.status.success(),
        "building {package}: {}",
        String::from_utf8_lossy(&build.stderr)
    );
    std::fs::read(target.join(format!("wasm32-unknown-unknown/release/{bin_name}.wasm")))
        .expect("the build wrote the module")
}
