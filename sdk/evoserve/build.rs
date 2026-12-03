//! The ABI identity of this SDK (`evoserve::abi::IDENTITY`): the identity of the Rust sources of
//! the crate and of its procedural macros, which define what crosses the module boundary (the
//! types and their layouts, the wire encodings, the argument entries, the interfaces and their
//! method numbers), as `evoserve_identity::identity` derives it from their tokens, so comments,
//! documentation, formatting, lint settings and tests leave it unchanged. A module carries the
//! identity of the SDK it was built against, and a base runs only modules of its own.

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

fn main() -> io::Result<()> {
    let root = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR")
            .map_err(|error| io::Error::other(format!("CARGO_MANIFEST_DIR: {error}")))?,
    );

    let mut found = Vec::new();
    for directory in [root.join("src"), root.join("macros/src")] {
        println!("cargo:rerun-if-changed={}", directory.display());
        sources(&directory, &mut found)?;
    }

    // Each source is named by its path in the crate, `/`-separated on every host, so the
    // identity does not depend on where the crate lies or on the host's path separator.
    let mut named = Vec::with_capacity(found.len());
    for file in &found {
        let relative = file
            .strip_prefix(&root)
            .map_err(io::Error::other)?
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        named.push((relative, std::fs::read_to_string(file)?));
    }

    let identity = evoserve_identity::identity(
        named
            .iter()
            .map(|(path, text)| (path.as_str(), text.as_str())),
    )
    .map_err(io::Error::other)?;
    println!("cargo:rustc-env=EVOSERVE_ABI={identity}");
    Ok(())
}
