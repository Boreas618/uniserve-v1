//! The ABI identity of this SDK (`evoserve::abi::IDENTITY`): the identity of the Rust sources of
//! the crate and of its procedural macros, which define what crosses the module boundary (the
//! types and their layouts, the wire encodings, the argument entries, the interfaces and their
//! method numbers), and of the items of `evoserve-core` they reach, as
//! `evoserve_identity::identity` derives it from their tokens, so comments, documentation,
//! formatting, lint settings, tests and the items of `evoserve-core` the SDK does not reach leave
//! it unchanged. A module carries the identity of the SDK it was built against, and a base runs
//! only modules of its own.

#![expect(
    clippy::disallowed_methods,
    reason = "build script reads the SDK's source files at compile time"
)]

use std::io;
use std::path::{Path, PathBuf};

/// Every Rust source under `directory`. A directory or entry that cannot be read fails the
/// build: an identity that silently left a source out would let two different SDKs share it.
fn sources(directory: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            sources(&path, found)?;
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            found.push(path);
        }
    }
    Ok(())
}

/// The Rust sources under `directories`, each named by its path relative to `root`,
/// `/`-separated on every host, so the identity does not depend on where the crate lies or on the
/// host's path separator, and its text.
fn named_sources(root: &Path, directories: &[PathBuf]) -> io::Result<Vec<(String, String)>> {
    let mut found = Vec::new();
    for directory in directories {
        println!("cargo:rerun-if-changed={}", directory.display());
        sources(directory, &mut found)?;
    }

    let mut named = Vec::with_capacity(found.len());
    for file in &found {
        let relative = file
            .strip_prefix(root)
            .map_err(io::Error::other)?
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        named.push((relative, std::fs::read_to_string(file)?));
    }
    Ok(named)
}

fn main() -> io::Result<()> {
    let root = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .map_err(|error| io::Error::other(format!("CARGO_MANIFEST_DIR: {error}")))?,
    );
    let sdk = named_sources(&root, &[root.join("src"), root.join("macros/src")])?;

    // The path dependency `evoserve-core`, which lies where the workspace manifest names it
    // (`core`, beside `sdk`), in a checkout and in a sysroot alike: the identity covers the
    // items of it the SDK reaches (`evoserve_identity::Dependency`).
    let core_root = root.join("../../core");
    let core = named_sources(&core_root, &[core_root.join("src")])?;
    let dependencies = [evoserve_identity::Dependency {
        name: "evoserve_core",
        sources: core
            .iter()
            .map(|(path, text)| (path.as_str(), text.as_str()))
            .collect(),
    }];

    let identity = evoserve_identity::identity(
        sdk.iter()
            .map(|(path, text)| (path.as_str(), text.as_str())),
        &dependencies,
    )
    .map_err(io::Error::other)?;
    println!("cargo:rustc-env=EVOSERVE_ABI={identity}");
    Ok(())
}
