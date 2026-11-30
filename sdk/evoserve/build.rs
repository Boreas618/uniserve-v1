//! The ABI identity of this SDK (`evoserve::abi::IDENTITY`): the SHA-256 of every source of the
//! crate and of its procedural macros, which define what crosses the module boundary (the wire
//! encodings, the argument entries, the interfaces and their method numbers). A module carries
//! the identity of the SDK it was built against, and a base runs only modules of its own.

#![expect(
    clippy::disallowed_methods,
    reason = "build script hashes SDK source files at compile time"
)]

use std::io;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

/// Every file under `directory`. A directory or entry that cannot be read fails the build: an
/// identity that silently left a source out would let two different SDKs share it.
fn files(directory: &Path, found: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        if path.is_dir() {
            files(&path, found)?;
        } else {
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
    let sources = [
        root.join("src"),
        root.join("macros/src"),
        root.join("Cargo.toml"),
        root.join("macros/Cargo.toml"),
    ];

    let mut found = Vec::new();
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
        match source.is_dir() {
            true => files(source, &mut found)?,
            false => found.push(source.clone()),
        }
    }
    found.sort();

    // Each file folds in as its path in the crate, its length and its bytes.
    let mut hasher = Sha256::new();
    for file in &found {
        let relative = file.strip_prefix(&root).unwrap_or(file);
        let bytes = std::fs::read(file)?;
        hasher.update(relative.to_string_lossy().as_bytes());
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let identity: String = hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    println!("cargo:rustc-env=EVOSERVE_ABI={identity}");
    Ok(())
}
