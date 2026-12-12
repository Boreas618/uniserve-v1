//! Compiles the cross-build interfaces' Protobuf schemas into Rust, and names the build this crate
//! is compiled in (`HLSE_SOURCE_DIGEST`).
//!
//! The schemas are compiled with `protox`, a Protobuf compiler written in
//! Rust, so a build needs no `protoc`. They lie under `src/`, so they count
//! towards the build identity like every other source.
//!
//! The build identity is a digest of the workspace sources every artifact of
//! a build is compiled from. A node's daemon and the engine processes of the
//! epochs it serves may run different builds of `hlse` and exchange the engine
//! interface's messages in a positional encoding, so each registration
//! states the build it runs and the engine refuses any other; the package
//! version cannot tell two builds of one version apart, the digest does.
//!
//! The digest covers what Cargo compiles those artifacts from: the
//! workspace's manifest, lockfile and toolchain file, and of each member
//! crate under `cli/`, `core/`, `sdk/`, `backends/` and `packages/` its
//! manifest, its build script and every file under its `src/`. A member's
//! tests, benches and examples are part of no artifact and are left out. Each file enters with its path
//! relative to the workspace root and its length, so the digest depends on
//! neither where the tree is checked out nor how files split their bytes.

#![expect(
    clippy::disallowed_methods,
    reason = "build script reads workspace sources and invokes `cargo locate-project` at compile time"
)]

use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

/// Files at the workspace root that configure every build of it.
const ROOT_FILES: [&str; 3] = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml"];

/// Hex digits of the digest the build version carries: its leading 64 bits,
/// which tell builds apart as a short commit hash does.
const DIGEST_HEX_DIGITS: usize = 16;

/// The workspace root, as Cargo itself locates it: the directory of the
/// workspace manifest. The Cargo that runs this script names itself in `CARGO`,
/// and a build script runs in its package's directory.
fn workspace_root() -> io::Result<PathBuf> {
    let cargo =
        std::env::var_os("CARGO").ok_or_else(|| io::Error::other("Cargo did not set CARGO"))?;
    let located = Command::new(cargo)
        .args(["locate-project", "--workspace", "--message-format", "plain"])
        .output()?;
    if !located.status.success() {
        return Err(io::Error::other(format!(
            "cargo locate-project failed: {}",
            String::from_utf8_lossy(&located.stderr)
        )));
    }
    let manifest = PathBuf::from(
        String::from_utf8(located.stdout)
            .map_err(io::Error::other)?
            .trim(),
    );
    manifest
        .parent()
        .map(Path::to_path_buf)
        .ok_or_else(|| io::Error::other("the workspace manifest has no directory"))
}

/// Emits `HLSE_SOURCE_DIGEST`, the digest of the workspace sources every artifact of the
/// build is compiled from; `HLSE_ENGINE_DIGEST`, the digest of the sources an engine process
/// runs (every member under `core`, `sdk` and `backends` but the daemon's crate: no package,
/// which the engines build into modules from their source, and no command-line or daemon code);
/// and `HLSE_WORKSPACE`, the workspace root they were computed over.
fn emit_source_digest() -> io::Result<()> {
    let root = workspace_root()?;
    println!("cargo:rustc-env=HLSE_WORKSPACE={}", root.display());

    let mut members = Vec::new();
    for root_dir in ["cli", "core", "sdk", "backends", "packages"] {
        let dir = Path::new(root_dir);
        if root.join(dir).is_dir() {
            find_members(&root, dir, &mut members)?;
        }
    }
    let engine: Vec<PathBuf> = members
        .iter()
        .filter(|member| {
            !member.starts_with("cli")
                && !member.starts_with("packages")
                && !member.starts_with("backends/daemon")
        })
        .cloned()
        .collect();

    let mut watched = Vec::new();
    let whole = digest_members(&root, &members, &mut watched)?;
    let engine = digest_members(&root, &engine, &mut watched)?;
    watched.sort();
    watched.dedup();
    for path in &watched {
        println!("cargo:rerun-if-changed={}", root.join(path).display());
    }
    println!("cargo:rustc-env=HLSE_SOURCE_DIGEST={whole}");
    println!("cargo:rustc-env=HLSE_ENGINE_DIGEST={engine}");
    Ok(())
}

/// The leading [`DIGEST_HEX_DIGITS`] hex digits of the digest of the root files and of
/// `members`' manifests, build scripts and `src/` files, each entering with its path relative to
/// the root and its length; every input that exists, and each member's `src/`, which Cargo scans
/// recursively so an added source file counts too, is added to `watched`.
fn digest_members(
    root: &Path,
    members: &[PathBuf],
    watched: &mut Vec<PathBuf>,
) -> io::Result<String> {
    let mut inputs: Vec<PathBuf> = ROOT_FILES.iter().map(PathBuf::from).collect();
    for member in members {
        inputs.push(member.join("Cargo.toml"));
        inputs.push(member.join("build.rs"));
        let sources = member.join("src");
        watched.push(sources.clone());
        list_files(root, &sources, &mut inputs)?;
    }
    inputs.sort();
    inputs.dedup();

    let mut digest = Sha256::new();
    for input in &inputs {
        // An optional input that is absent (a member without a build script) is skipped; a path
        // Cargo is told to watch must exist, or Cargo reruns the script on every build.
        let contents = match std::fs::read(root.join(input)) {
            Ok(contents) => contents,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        watched.push(input.clone());
        digest.update(input.as_os_str().as_encoded_bytes());
        digest.update([0]);
        digest.update((contents.len() as u64).to_le_bytes());
        digest.update(&contents);
    }
    let hex: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    Ok(hex[..DIGEST_HEX_DIGITS].to_owned())
}

/// Adds every member crate below `directory` (relative to `root`): each
/// directory holding a `Cargo.toml`, without descending into it.
fn find_members(root: &Path, directory: &Path, members: &mut Vec<PathBuf>) -> io::Result<()> {
    if root.join(directory).join("Cargo.toml").is_file() {
        members.push(directory.to_path_buf());
        return Ok(());
    }
    for entry in std::fs::read_dir(root.join(directory))? {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            find_members(root, &directory.join(entry.file_name()), members)?;
        }
    }
    Ok(())
}

/// Adds every file below `directory` (relative to `root`), recursively.
fn list_files(root: &Path, directory: &Path, files: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in std::fs::read_dir(root.join(directory))? {
        let entry = entry?;
        let path = directory.join(entry.file_name());
        if entry.file_type()?.is_dir() {
            list_files(root, &path, files)?;
        } else {
            files.push(path);
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR")?);
    let schemas = [
        manifest.join("src/process.proto"),
        manifest.join("src/request.proto"),
    ];
    for schema in &schemas {
        println!("cargo:rerun-if-changed={}", schema.display());
    }
    let descriptors = protox::compile(&schemas, [manifest.join("src")])?;
    // An engine process's launch file is JSON (`config::EngineArgs`), and the handover messages it
    // carries read and write there as well as on the wire.
    let mut config = prost_build::Config::new();
    for message in [
        "Predecessor",
        "CacheSegments",
        "CacheSegment",
        "ExpertOrder",
        "DomainSchedulerStats",
    ] {
        config.type_attribute(
            format!(".hlse.request.{message}"),
            "#[derive(serde::Serialize, serde::Deserialize)]",
        );
    }
    config.type_attribute(
        ".hlse.process.RetireReason",
        "#[derive(serde::Serialize, serde::Deserialize)]",
    );
    // A launch file written before a field was added still reads, the field at its default.
    for field in [
        "lent",
        "builtins",
        "builtins_digest",
        "package",
        "package_digest",
        "abi_identity",
        "precopy_targets",
    ] {
        config.field_attribute(
            format!(".hlse.request.Predecessor.{field}"),
            "#[serde(default)]",
        );
    }
    config.compile_fds(descriptors)?;

    emit_source_digest()?;
    Ok(())
}
