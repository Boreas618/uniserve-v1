//! Builds `packages/builtins` (`uniserve-builtins`) into a WebAssembly module embedded directly
//! inside `registry`, so `engine` and `daemon` link zero packages and every built-in package
//! runs through the same wasm32 boundary as a deployment module (`specs/core.md` §3.5).

use std::path::{Path, PathBuf};
use std::process::Command;

const WASM_RUSTFLAGS_CONFIG: &str =
    r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest_dir = PathBuf::from(
        std::env::var_os("CARGO_MANIFEST_DIR").ok_or("CARGO_MANIFEST_DIR is not set by Cargo")?,
    );
    let workspace_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .ok_or("crates/registry lives two levels under workspace root")?;

    // Watch every crate that goes into `uniserve-builtins.wasm`.
    for relative in [
        "crates/core/src",
        "crates/core/Cargo.toml",
        "crates/uniserve/src",
        "crates/uniserve/Cargo.toml",
        "crates/uniserve/macros/src",
        "crates/uniserve/macros/Cargo.toml",
        "crates/layers/src",
        "crates/layers/Cargo.toml",
        "crates/kernels/src",
        "packages/accept/src",
        "packages/builtin-kernels/src",
        "packages/builtin-kernels/Cargo.toml",
        "packages/builtins",
        "packages/arrival/src",
        "packages/dynamo/src",
        "packages/graph-runner/src",
        "packages/http-api/src",
        "packages/kv-events/src",
        "packages/openai/src",
        "packages/processors/src",
        "packages/qwen3/src",
        "packages/qwen3-vl/src",
        "packages/qwen36/src",
        "packages/qwen36-mtp/src",
        "packages/qwen4-exp/src",
        "packages/sql-query/src",
        "packages/step-probes/src",
        "packages/request-probes/src",
        "packages/telemetry/src",
    ] {
        println!(
            "cargo:rerun-if-changed={}",
            workspace_root.join(relative).display()
        );
    }

    let out_dir = PathBuf::from(std::env::var_os("OUT_DIR").ok_or("OUT_DIR is not set by Cargo")?);
    // Use an isolated target directory under `OUT_DIR` so invoking Cargo inside `build.rs`
    // never contends on the outer Cargo invocation's target lock.
    let target_dir = out_dir.join("builtins-target");
    let cargo = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());

    let mut command = Command::new(cargo);
    command
        .current_dir(workspace_root)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args(["--package", "uniserve-builtins"])
        .args(["--config", WASM_RUSTFLAGS_CONFIG])
        .arg("--target-dir")
        .arg(&target_dir);

    // Strip Cargo jobserver / rustflags variables that can confuse a cross-target inner build.
    command.env_remove("CARGO_ENCODED_RUSTFLAGS");
    command.env_remove("RUSTFLAGS");

    let output = command.output()?;
    if !output.status.success() {
        return Err(format!(
            "building uniserve-builtins.wasm failed:\n{}",
            String::from_utf8_lossy(&output.stderr)
        )
        .into());
    }

    let built = target_dir.join("wasm32-unknown-unknown/release/uniserve-builtins.wasm");
    let destination = out_dir.join("uniserve-builtins.wasm");
    std::fs::copy(&built, &destination)?;
    Ok(())
}
