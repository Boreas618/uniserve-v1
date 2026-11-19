//! Building a deployment's root crate into its module (`specs/design.md` §3.1).
//!
//! The base builds the package itself: cargo builds the root crate's binary for
//! `wasm32-unknown-unknown` into a target directory the base keeps, which holds every crate's
//! build, so a change rebuilds only the crates that changed. Every process that calls packages
//! (the daemon for its controllers and processors, the engine for everything in the step loop)
//! builds the same crate the same way and finds cargo's products in the same cache.

use std::path::{Path, PathBuf};

use crate::instance::Module;
use crate::{Error, Result};

impl Module {
    /// Builds the root crate in `directory` for wasm32, with `target` as cargo's target
    /// directory, and compiles its binary.
    ///
    /// The crate is built with the toolchain it pins (its `rust-toolchain.toml`, or the one of
    /// the workspace it lies in), through the cargo the process's `CARGO` names, rustup's in
    /// `$HOME/.cargo/bin` otherwise, and `cargo` on the `PATH` last.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for a crate that does not build, builds no binary, or whose binary does
    /// not compile.
    pub fn build(directory: &Path, target: &Path) -> Result<Self> {
        let file = binary(directory, target)?;
        let bytes = std::fs::read(&file)
            .map_err(|error| Error::Load(format!("reading {}: {error}", file.display())))?;

        Self::new(&bytes)
    }
}

/// Builds the root crate in `directory` into `target` and returns its binary's file.
fn binary(directory: &Path, target: &Path) -> Result<PathBuf> {
    let manifest = directory.join("Cargo.toml");
    let cargo = std::env::var_os("CARGO")
        .map(PathBuf::from)
        .or_else(|| {
            let home = std::env::var_os("HOME")?;
            Some(PathBuf::from(home).join(".cargo/bin/cargo"))
        })
        .filter(|cargo| cargo.exists())
        .unwrap_or_else(|| PathBuf::from("cargo"));

    let output = std::process::Command::new(cargo)
        .current_dir(directory)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args(["--message-format", "json-render-diagnostics"])
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(target)
        .output()
        .map_err(|error| {
            Error::Load(format!("running cargo on {}: {error}", manifest.display()))
        })?;
    if !output.status.success() {
        return Err(Error::Load(format!(
            "building {}: {}",
            directory.display(),
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    // The binary's artifact: the one executable the build reports.
    output
        .stdout
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter(|message| message["reason"] == "compiler-artifact")
        .find_map(|message| message["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| {
            Error::Load(format!(
                "{} builds no binary: a deployment's root crate is a program with a `main`",
                directory.display()
            ))
        })
}
