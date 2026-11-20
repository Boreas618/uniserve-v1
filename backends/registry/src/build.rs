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

/// The repository's `rust-toolchain.toml`, which rustup selects for every cargo command in the
/// tree: the toolchain the base is built with.
const TOOLCHAIN_FILE: &str = include_str!("../../../rust-toolchain.toml");

/// Cargo `--config` override selecting `getrandom`'s `custom` backend for `wasm32-unknown-unknown`.
///
/// UniServe hosts provide only `uniserve` host functions, never a JavaScript runtime. Without this
/// setting, crates built outside the workspace (which do not inherit `.cargo/config.toml`) compile
/// transitive `getrandom` dependencies with the default `wasm_js` backend, pulling `wasm-bindgen`
/// imports into the module that fail instantiation.
const WASM_RUSTFLAGS_CONFIG: &str =
    r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#;

/// The channel of the toolchain the base is built with ([`TOOLCHAIN_FILE`]).
fn toolchain() -> Result<&'static str> {
    channel(TOOLCHAIN_FILE).ok_or_else(|| {
        Error::Load("the repository's rust-toolchain.toml states no channel".to_owned())
    })
}

/// The value of a `rust-toolchain.toml`'s `channel = "..."` line.
fn channel(file: &str) -> Option<&str> {
    file.lines()
        .find_map(|line| line.trim().strip_prefix("channel"))
        .and_then(|rest| rest.trim_start().strip_prefix('='))
        .and_then(|value| value.trim().strip_prefix('"'))
        .and_then(|value| value.split('"').next())
}

/// Whether `directory` or a directory above it pins a toolchain.
fn pins_toolchain(directory: &Path) -> bool {
    directory.ancestors().any(|directory| {
        directory.join("rust-toolchain.toml").is_file()
            || directory.join("rust-toolchain").is_file()
    })
}

impl Module {
    /// Builds the root crate in `directory` for wasm32, with `target` as cargo's target
    /// directory, and compiles its binary.
    ///
    /// The crate is built with the toolchain it pins (its `rust-toolchain.toml`, or the one of
    /// the workspace it lies in), and a crate that pins none with the toolchain the base was
    /// built with ([`toolchain`]), so a module's code is compiled as the base's packages are
    /// whatever toolchain the host defaults to; through the cargo the process's `CARGO` names,
    /// rustup's in `$HOME/.cargo/bin` otherwise, and `cargo` on the `PATH` last.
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

    let mut command = std::process::Command::new(cargo);
    if !pins_toolchain(directory) {
        command.env("RUSTUP_TOOLCHAIN", toolchain()?);
    }
    let output = command
        .current_dir(directory)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args(["--config", WASM_RUSTFLAGS_CONFIG])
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

#[cfg(test)]
mod tests {
    use super::channel;

    /// A toolchain file's channel is the quoted value of its `channel` key, whatever surrounds
    /// it; a file without the key states none.
    #[test]
    fn a_toolchain_file_states_its_channel() {
        let file = "# The toolchain.\n[toolchain]\nchannel = \"1.99.1\"\ntargets = [\"wasm32\"]\n";
        assert_eq!(channel(file), Some("1.99.1"));
        assert_eq!(
            channel("[toolchain]\n  channel=\"nightly-2026-01-01\"\n"),
            Some("nightly-2026-01-01")
        );
        assert_eq!(channel("[toolchain]\ncomponents = [\"clippy\"]\n"), None);
    }
}
