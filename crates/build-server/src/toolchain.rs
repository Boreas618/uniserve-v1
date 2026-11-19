//! The toolchain that compiles a package (design section 6.2): cargo, from
//! rustup.
//!
//! The `cargo` program runs the toolchain the pinned `rust-toolchain.toml` of
//! the workspace it builds names, and its release is read from the structured
//! fields of `cargo -vV` in that workspace. The release is the toolchain's
//! identity, which an installed revision records with its inputs
//! (`crate::inputs`), so a module is found only where it was built by the
//! release that is there.
//!
//! A host without cargo is not an error of the server: the toolchain is
//! discovered as missing, with the reason, and only a build that needs it
//! fails. That keeps a host without a Rust toolchain able to serve the modules
//! it already has.

use std::path::Path;
use std::process::Command;

use crate::{Error, Result};

/// cargo, as rustup installs it: a proxy that runs the toolchain the
/// directory's `rust-toolchain.toml` names.
pub const CARGO: &str = "cargo";

/// A cargo command run in `directory`, whose `rust-toolchain.toml` selects the
/// release rustup runs.
///
/// A toolchain the server's own environment names (`RUSTUP_TOOLCHAIN`, which
/// `cargo run` and `cargo test` set for their children) would override that
/// file, so the command does not inherit it.
pub fn cargo(directory: &Path) -> Command {
    let mut command = Command::new(CARGO);
    command
        .current_dir(directory)
        .env_remove("RUSTUP_TOOLCHAIN");
    command
}

/// What builds a package in `workspace` on this host, as one line read now:
/// `cargo` and the release its `rust-toolchain.toml` selects. Two hosts, or one
/// host before and after an upgrade, state the same line only when they build
/// the same bytes from the same package (`crate::inputs`).
///
/// # Errors
///
/// [`Error::Toolchain`] when cargo cannot be run in `workspace` or states no
/// release.
pub fn identity(workspace: &Path) -> Result<String> {
    let missing = |message: String| Error::Toolchain { message };
    let reported = cargo(workspace).arg("-vV").output().map_err(|error| {
        missing(format!(
            "{CARGO} cannot be run in {}: {error}; rustup installs it",
            workspace.display()
        ))
    })?;
    if !reported.status.success() {
        return Err(missing(format!(
            "{CARGO} -vV failed in {} with {}: {}",
            workspace.display(),
            reported.status,
            String::from_utf8_lossy(&reported.stderr).trim()
        )));
    }
    String::from_utf8_lossy(&reported.stdout)
        .lines()
        .find_map(|line| line.strip_prefix("release: "))
        .map(|release| format!("{CARGO} {}", release.trim()))
        .ok_or_else(|| missing(format!("{CARGO} -vV states no release")))
}
