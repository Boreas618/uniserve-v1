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
        .ok_or("backends/registry lives two levels under workspace root")?;

    // Watch every workspace crate compiled into `uniserve-builtins.wasm` (both `src/` and its
    // `Cargo.toml` manifest).
    for crate_root in [
        "core",
        "sdk/uniserve",
        "sdk/uniserve/macros",
        "packages/layers",
        "packages/builtins",
        "packages/kernels/builtin-kernels",
        "packages/models/qwen3",
        "packages/models/qwen3-vl",
        "packages/models/qwen36",
        "packages/models/qwen36-mtp",
        "packages/models/qwen4-exp",
        "packages/protocols/dynamo",
        "packages/protocols/http-api",
        "packages/protocols/kv-events",
        "packages/protocols/openai",
        "packages/protocols/processors",
        "packages/protocols/sql-query",
        "packages/protocols/telemetry",
        "packages/schedules/arrival",
        "packages/runners/graph-runner",
        "packages/probes/request-probes",
        "packages/probes/step-probes",
    ] {
        let dir = workspace_root.join(crate_root);
        println!("cargo:rerun-if-changed={}", dir.join("src").display());
        println!("cargo:rerun-if-changed={}", dir.join("Cargo.toml").display());
    }

    // Watch external source directories embedded via `include_str!` inside `builtin-kernels`.
    for relative in ["backends/kernels/src", "packages/kernels/accept/src"] {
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
