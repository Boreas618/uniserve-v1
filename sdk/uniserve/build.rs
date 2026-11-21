//! The ABI identity of this SDK (`uniserve::abi::IDENTITY`): the SHA-256 of every source of the
//! crate and of its procedural macros, which define what crosses the module boundary (the wire
//! encodings, the argument entries, the interfaces and their method numbers). A module carries
//! the identity of the SDK it was built against, and a base runs only modules of its own.

use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};

fn files(directory: &Path, found: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, found);
        } else {
            found.push(path);
        }
    }
}

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("cargo states the manifest directory"));
    let sources = [root.join("src"), root.join("macros/src"), root.join("Cargo.toml"), root.join("macros/Cargo.toml")];

    let mut found = Vec::new();
    for source in &sources {
        println!("cargo:rerun-if-changed={}", source.display());
        match source.is_dir() {
            true => files(source, &mut found),
            false => found.push(source.clone()),
        }
    }
    found.sort();

    // Each file folds in as its path in the crate, its length and its bytes.
    let mut hasher = Sha256::new();
    for file in &found {
        let relative = file.strip_prefix(&root).unwrap_or(file);
        let bytes = std::fs::read(file).expect("an SDK source reads");
        hasher.update(relative.to_string_lossy().as_bytes());
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(&bytes);
    }
    let identity: String = hasher.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
    println!("cargo:rustc-env=UNISERVE_ABI={identity}");
}
