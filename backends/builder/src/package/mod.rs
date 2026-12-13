//! A package's source: what the module of a root package is built from, the digest that names it,
//! and this host's copy of it ([`copy`]).
//!
//! A root package (a deployment's, or the built-in packages of the executable's sysroot,
//! [`builtins`]) is built into its module by every process that serves it (`registry::Module`).
//! What it is built from is read here ([`source`]): the files of every path package it depends on
//! transitively, the lockfile of its workspace and the toolchain and cargo configuration cargo and
//! rustup read, under one SHA-256 digest. A module built from a source is kept under that digest,
//! so every process of a host that names the package by the same digest reads the kept module
//! rather than building it again. The daemon reads a deployment's package here and the built-in
//! packages it serves with; a test or a tool that names the built-in packages reads them the same
//! way, so they are named by one digest wherever they are served.

pub mod copy;
mod files;
mod index;
pub mod wasm;

pub use files::package_files;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail, ensure};
use serde::Deserialize;
use sha2::Digest as _;

use crate::key::{hex, sha256};

/// The package's manifest.
pub use crate::MANIFEST;

/// The lockfile beside the manifest, or at the root of the workspace the package belongs to.
pub const LOCKFILE: &str = "Cargo.lock";

/// The key of the manifest's `[package.metadata]` that holds the deployment's options.
pub const METADATA: &str = "hlse";

/// The interface crate: a package whose normal dependencies reach it, directly or through another
/// package (a probe package's `register`, say), registers implementations of interfaces, so it
/// has a module the engines build and load.
pub const INTERFACE: &str = "hlse";

/// The built-in packages the engines serve (`hlse-builtins`): `packages/builtins` of the
/// sysroot `sysroot` (the executable's, [`crate::sysroot::locate`]), and the digest of what
/// its module is built from, every path package it depends on, as a deployment's root package's
/// digest covers its own ([`source`]).
///
/// The copy of that source is kept on this host under the digest ([`copy`]), and every kernel
/// source under its own ([`keep_kernel`]): an engine of the host builds the module from the copy
/// and keeps it under the digest, so every later process that loads the built-in packages by
/// this digest reads the kept module. The daemon serves its engines with what this returns, and a
/// test names the built-in packages by it too, so a test's engine loads them as a deployment's
/// does.
///
/// # Errors
///
/// Fails when the sysroot holds no built-in packages, a file of them cannot be read, or the copy
/// of their source cannot be kept.
/// Governs whether dependency resolution may mutate a workspace's `Cargo.lock`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockPolicy {
    /// Strictly read-only (`cargo metadata --locked`): never creates or rewrites `Cargo.lock`.
    ReadOnly,
    /// Seeds and updates `Cargo.lock` only when it is missing or Cargo explicitly reports that
    /// `Cargo.lock` needs to be updated (`--locked` stale diagnostic). Never rewrites on timeout,
    /// OOM, or manifest errors.
    UpdateIfStale,
}

/// Typed outcome of [`metadata`] distinguishing a confirmed stale lockfile from every other
/// failure (timeout, OOM, spawn failure, manifest error).
#[derive(Debug)]
enum MetadataError {
    LockfileOutOfDate(String),
    Other(anyhow::Error),
}

impl MetadataError {
    fn into_anyhow(self) -> anyhow::Error {
        match self {
            Self::LockfileOutOfDate(message) => anyhow::anyhow!("{message}"),
            Self::Other(error) => error,
        }
    }
}

/// Whether `stderr` from `cargo metadata --locked` explicitly states that `Cargo.lock` needs to
/// be updated (rather than a timeout, OOM, missing path, or manifest syntax error).
fn is_lockfile_out_of_date(stderr: &str) -> bool {
    stderr.contains("needs to be updated but --locked was passed")
        || stderr.contains("cannot update the lock file") && stderr.contains("--locked was passed")
        || stderr.contains("lock file") && stderr.contains("needs to be updated")
}

pub fn builtins(sysroot: &Path) -> anyhow::Result<proto::config::Package> {
    builtins_with_config(sysroot, &proto::config::BuilderConfig::default())
}

/// [`builtins`] governed by the caller's [`proto::config::BuilderConfig`]; always strictly
/// read-only (`LockPolicy::ReadOnly`).
pub fn builtins_with_config(
    sysroot: &Path,
    config: &proto::config::BuilderConfig,
) -> anyhow::Result<proto::config::Package> {
    // The copy names every file by its canonical path, so the package is named by its canonical
    // directory: a sysroot reached through a symbolic link (an installation prefix that passes
    // through one) names the same files as the directory it links to.
    let named = sysroot.join(crate::sysroot::BUILTINS);
    let directory = named
        .canonicalize()
        .with_context(|| format!("resolving the built-in packages at {}", named.display()))?;
    let Read {
        digest,
        files,
        kernels,
        ..
    } = source_with_policy(&directory, sysroot, LockPolicy::ReadOnly, config)
        .with_context(|| format!("reading the built-in packages at {}", directory.display()))?;
    // Every engine builds the built-in packages' module from the copy of what was digested here,
    // as it builds a deployment's.
    if !copy::held(&digest, &directory)? {
        copy::keep(&digest, files).context("keeping the source of the built-in packages")?;
    }
    Ok(proto::config::Package {
        directory: directory.to_string_lossy().into_owned(),
        digest,
        kernels,
    })
}

/// `cargo metadata --offline` of the package in `directory`, whose workspace's lockfile is
/// `lockfile`: cargo's response.
///
/// The daemon runs no program a package names (it is the root of trust that checks what every
/// engine sends, so no package code runs in it), and cargo and rustup read
/// programs from a package's files: `build.rustc-wrapper` and the like from the cargo
/// configuration of the working directory and its parents, and a toolchain `path` from its
/// `rust-toolchain.toml`. cargo therefore runs in a scratch directory of its own, whose parents
/// hold no package, with the toolchain channel the package pins read by the base
/// ([`crate::cargo`]); and it runs as a toolchain child ([`crate::child`]), within the caller's
/// [`proto::config::BuilderConfig`] time and memory limits, writing nothing but the lockfile.
///
/// When `locked` is true, runs strictly read-only (`--locked`) without touching `<root>/Cargo.lock`.
/// When `locked` is false (caller holds the per-root exclusive lockfile guard), permits cargo to
/// write `lockfile` in place.
fn metadata(
    directory: &Path,
    lockfile: &Path,
    locked: bool,
    config: &proto::config::BuilderConfig,
) -> std::result::Result<Vec<u8>, MetadataError> {
    let manifest = directory.join(MANIFEST);
    let memory = crate::child::memory_limit(
        config.peak_memory.cuda,
        crate::child::available_memory(),
        config.host_reserve,
        1,
    );
    let mut child = crate::cargo::child(directory, config.timeout, memory)
        .map_err(|error| MetadataError::Other(anyhow::anyhow!(error)))
        .map_err(|error| {
            MetadataError::Other(
                error
                    .into_anyhow()
                    .context(format!("resolving {}", manifest.display())),
            )
        })?
        .args(["metadata", "--format-version", "1", "--offline"]);
    if locked {
        child = child.arg("--locked");
    } else {
        // cargo writes the lockfile in place, so a workspace that has none gets an empty one first,
        // which cargo reads as recording nothing.
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(lockfile)
            .with_context(|| format!("creating {}", lockfile.display()))
            .map_err(MetadataError::Other)?;
        child = child.writable_file(lockfile);
    }
    let resolved = child
        .arg("--manifest-path")
        .arg(&manifest)
        .stdout(crate::child::Sink::Capture)
        .stderr(crate::child::Sink::Capture)
        .run()
        .context("running cargo metadata")
        .map_err(MetadataError::Other)?;
    match resolved.outcome {
        crate::child::ChildExit::Exited(status) if status.success() => Ok(resolved.stdout),
        crate::child::ChildExit::Exited(_) => {
            let stderr = String::from_utf8_lossy(&resolved.stderr).trim().to_owned();
            let message = format!("cargo metadata: {stderr}");
            if locked && is_lockfile_out_of_date(&stderr) {
                Err(MetadataError::LockfileOutOfDate(message))
            } else {
                Err(MetadataError::Other(anyhow::anyhow!(message)))
            }
        }
        crate::child::ChildExit::TimedOut { limit, .. } => {
            Err(MetadataError::Other(anyhow::anyhow!(
                "cargo metadata ran past its {} s limit, and every process of it was killed",
                limit.as_secs()
            )))
        }
        crate::child::ChildExit::MemoryExceeded { observed, limit } => {
            Err(MetadataError::Other(anyhow::anyhow!(
                "cargo metadata held {observed} bytes against its limit of {limit}, and every \
                 process of it was killed"
            )))
        }
        crate::child::ChildExit::Cancelled => Err(MetadataError::Other(anyhow::anyhow!(
            "cargo metadata was cancelled"
        ))),
    }
}

/// Acquires an exclusive process lock under the user's cache (or temp) directory for mutating the
/// workspace `root`'s `Cargo.lock` without writing any `.lock` file into the user's source tree.
fn hold_lockfile_mutation(root: &Path) -> anyhow::Result<std::fs::File> {
    let canonical = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let key = hex(&sha256(canonical.as_os_str().as_encoded_bytes()));
    let lock_dir = service::cache_directory()
        .unwrap_or_else(|_| std::env::temp_dir().join("hlse"))
        .join("lockfile-locks");
    crate::seal::hold_tree(&lock_dir.join(key), true)
        .with_context(|| format!("locking lockfile updates for {}", root.display()))
}

/// The SHA-256 of the lockfile at `path` by its stat ([`index::digest`]), or of empty bytes when
/// there is none: what a resolved path graph records of the lockfile it was resolved from.
///
/// # Errors
///
/// The lockfile cannot be read.
fn lockfile_digest(path: &Path) -> anyhow::Result<[u8; 32]> {
    Ok(index::digest_if_present(path)?.map_or_else(|| sha256(&[]), |(_, digest)| digest))
}

/// What the base reads of the manifest at `path` ([`index::Manifest`]) and the SHA-256 of its
/// bytes; `None` when no file lies there. The bytes are named by the file's stat
/// ([`index::digest`]) and the facts by the bytes' digest, so a manifest that did not change is
/// neither read nor parsed.
///
/// # Errors
///
/// The manifest cannot be read or is no valid manifest, or it changed while it was read.
fn manifest_at(path: &Path) -> anyhow::Result<Option<([u8; 32], index::Manifest)>> {
    let Some((_, digest, read_bytes)) = index::digest_if_present_with_bytes(path, true)? else {
        return Ok(None);
    };
    if let Some(manifest) = index::manifest(&digest) {
        return Ok(Some((digest, manifest)));
    }
    let bytes = match read_bytes {
        Some(bytes) => bytes,
        None => {
            let bytes =
                std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
            ensure!(
                sha256(&bytes) == digest,
                "{} changed while it was read: read the package again",
                path.display()
            );
            bytes
        }
    };
    let manifest = read_manifest(&bytes).with_context(|| format!("reading {}", path.display()))?;
    index::keep_manifest(&digest, manifest.clone());
    Ok(Some((digest, manifest)))
}

/// What the base reads of the manifest `bytes` ([`index::Manifest`]), parsed once.
///
/// # Errors
///
/// The bytes are not UTF-8 or not TOML, or `package.include` or `package.exclude` is no array
/// of strings.
fn read_manifest(bytes: &[u8]) -> anyhow::Result<index::Manifest> {
    let text = std::str::from_utf8(bytes).context("the manifest is not UTF-8")?;
    let table: toml::Table = toml::from_str(text).context("the manifest is not TOML")?;
    let package = table.get("package").and_then(toml::Value::as_table);
    let patterns = |field: &str| -> anyhow::Result<Option<Vec<String>>> {
        let Some(stated) = package.and_then(|package| package.get(field)) else {
            return Ok(None);
        };
        let stated = stated
            .as_array()
            .with_context(|| format!("`package.{field}` is no array of patterns"))?
            .iter()
            .map(|pattern| {
                pattern
                    .as_str()
                    .map(str::to_owned)
                    .with_context(|| format!("a pattern of `package.{field}` is no string"))
            })
            .collect::<anyhow::Result<Vec<String>>>()?;
        Ok((!stated.is_empty()).then_some(stated))
    };
    let bare = bare_bytes(table.clone())?;
    Ok(index::Manifest {
        bare: bare.len() as u64,
        bare_digest: sha256(&bare),
        workspace: table.contains_key("workspace"),
        package: package.is_some(),
        name: package
            .and_then(|package| package.get("name"))
            .and_then(toml::Value::as_str)
            .map(str::to_owned),
        dependencies: states_dependencies(&table),
        include: patterns("include")?,
        exclude: patterns("exclude")?,
        confirmed: 0,
    })
}

/// Whether the manifest `table` states a dependency its package is built with: an entry of
/// `[dependencies]` or of a target's `[target.<cfg>.dependencies]`. Development and build
/// dependencies are not linked into the module, so they reach no interface for it.
fn states_dependencies(table: &toml::Table) -> bool {
    let nonempty = |table: Option<&toml::Value>| {
        table
            .and_then(toml::Value::as_table)
            .is_some_and(|dependencies| !dependencies.is_empty())
    };
    nonempty(table.get("dependencies"))
        || table
            .get("target")
            .and_then(toml::Value::as_table)
            .is_some_and(|targets| {
                targets.values().any(|target| {
                    nonempty(
                        target
                            .as_table()
                            .and_then(|target| target.get("dependencies")),
                    )
                })
            })
}

/// The path graph of the root package in `directory`: its workspace's root, the sorted
/// directories of every path package it depends on transitively, and whether its normal
/// dependencies reach the interface crate ([`INTERFACE`]), which decides whether it has a module.
///
/// A package that states no dependency ([`states_dependencies`]) cannot reach the interface
/// crate: it has no module and skips `cargo metadata` completely. Any other package, whether it
/// names the interface crate itself or reaches it through another package (a probe package whose
/// `main` calls a reference probe's `register`), validates and reuses the cached graph when
/// `Cargo.lock` and every resolved `Cargo.toml` (ignoring `[package.metadata.hlse]` on the
/// root) are unchanged, and is resolved offline otherwise, its lockfile seeded with the versions
/// the lockfile of `sysroot` holds ([`seed_lock`]).
fn resolve_path_graph(
    directory: &Path,
    sysroot: &Path,
    policy: LockPolicy,
    config: &proto::config::BuilderConfig,
) -> anyhow::Result<(PathBuf, Vec<PathBuf>, bool)> {
    #[derive(Deserialize)]
    struct Metadata {
        packages: Vec<MetadataPackage>,
        resolve: Option<Resolve>,
        workspace_root: PathBuf,
    }
    #[derive(Deserialize)]
    struct MetadataPackage {
        id: String,
        name: String,
        source: Option<String>,
        manifest_path: PathBuf,
    }
    #[derive(Deserialize)]
    struct Resolve {
        root: Option<String>,
        nodes: Vec<Node>,
    }
    #[derive(Deserialize)]
    struct Node {
        id: String,
        dependencies: Vec<String>,
        deps: Vec<NodeDep>,
    }
    #[derive(Deserialize)]
    struct NodeDep {
        pkg: String,
        dep_kinds: Vec<DepKind>,
    }
    #[derive(Deserialize)]
    struct DepKind {
        /// `None` for a normal dependency, `"dev"` or `"build"` otherwise.
        kind: Option<String>,
    }

    let root_manifest_path = directory.join(MANIFEST);
    let (_, root_manifest) = manifest_at(&root_manifest_path)?
        .with_context(|| format!("reading {}: no such file", root_manifest_path.display()))?;
    ensure!(
        root_manifest.package,
        "the manifest is a virtual workspace, not a package"
    );
    if !root_manifest.dependencies {
        return Ok((
            workspace_root(directory),
            vec![directory.to_path_buf()],
            false,
        ));
    }

    // The graph resolved before stands while the lockfile and every manifest it read hold what
    // they held then ([`index::Graph`]): an edit of options or of sources leaves it. Each is
    // checked by its stat and its manifest's facts, so a graph that stands costs a stat per
    // manifest, on several threads, and parses nothing.
    if let Some(entry) = index::graph(directory)
        && lockfile_digest(&entry.workspace_root.join(LOCKFILE))? == entry.lockfile_hash
        && service::fork_join(&entry.manifests, |(path, expected)| {
            manifest_at(path)
                .ok()
                .flatten()
                .is_some_and(|(_, manifest)| manifest.bare_digest == *expected)
        })
        .into_iter()
        .all(|stands| stands)
    {
        return Ok((entry.workspace_root, entry.directories, entry.interface));
    }

    let root = workspace_root(directory);
    let lockfile = root.join(LOCKFILE);
    // Run strictly read-only `--locked` first whenever `Cargo.lock` exists. Only update
    // `Cargo.lock` when the caller explicitly requested `LockPolicy::UpdateIfStale` AND the
    // lockfile is either absent or confirmed out of date by Cargo's `--locked` diagnostic; never
    // rewrite `Cargo.lock` on timeout, OOM, manifest errors, or on read-only paths.
    let response = if lockfile.is_file() {
        match metadata(directory, &lockfile, true, config) {
            Ok(bytes) => bytes,
            Err(MetadataError::LockfileOutOfDate(reason)) => match policy {
                LockPolicy::ReadOnly => bail!(
                    "{} is out of date ({reason}); read-only package inspection never rewrites \
                     Cargo.lock",
                    lockfile.display()
                ),
                LockPolicy::UpdateIfStale => {
                    let _guard = hold_lockfile_mutation(&root)?;
                    seed_lock(&root, sysroot)?;
                    metadata(directory, &lockfile, false, config)
                        .map_err(MetadataError::into_anyhow)?
                }
            },
            Err(MetadataError::Other(error)) => return Err(error),
        }
    } else {
        match policy {
            LockPolicy::ReadOnly => bail!(
                "{} is missing; read-only package inspection never creates Cargo.lock",
                lockfile.display()
            ),
            LockPolicy::UpdateIfStale => {
                let _guard = hold_lockfile_mutation(&root)?;
                seed_lock(&root, sysroot)?;
                metadata(directory, &lockfile, false, config).map_err(MetadataError::into_anyhow)?
            }
        }
    };
    let metadata: Metadata =
        serde_json::from_slice(&response).context("reading cargo metadata's response")?;
    let resolve = metadata
        .resolve
        .context("cargo metadata resolved no dependencies")?;
    let root = resolve
        .root
        .context("the manifest is a virtual workspace, not a package")?;

    // The root package and every package it reaches through its dependencies.
    let edges: BTreeMap<&str, &[String]> = resolve
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node.dependencies.as_slice()))
        .collect();
    let mut reached = BTreeSet::from([root.as_str()]);
    let mut queue = VecDeque::from([root.as_str()]);
    while let Some(id) = queue.pop_front() {
        for dependency in edges.get(id).copied().unwrap_or_default() {
            if reached.insert(dependency.as_str()) {
                queue.push_back(dependency.as_str());
            }
        }
    }

    let mut directories: Vec<PathBuf> = metadata
        .packages
        .iter()
        .filter(|package| package.source.is_none() && reached.contains(package.id.as_str()))
        .filter_map(|package| package.manifest_path.parent().map(Path::to_path_buf))
        .collect();
    directories.sort_unstable();
    directories.dedup();

    // The module is built from the root package and what its normal dependencies link into it,
    // transitively: it registers implementations when the interface crate is among them.
    let normal: BTreeMap<&str, Vec<&str>> = resolve
        .nodes
        .iter()
        .map(|node| {
            let linked = node
                .deps
                .iter()
                .filter(|dep| dep.dep_kinds.iter().any(|kind| kind.kind.is_none()))
                .map(|dep| dep.pkg.as_str())
                .collect();
            (node.id.as_str(), linked)
        })
        .collect();
    let mut linked = BTreeSet::from([root.as_str()]);
    let mut queue = VecDeque::from([root.as_str()]);
    while let Some(id) = queue.pop_front() {
        for &dependency in normal.get(id).map(Vec::as_slice).unwrap_or_default() {
            if linked.insert(dependency) {
                queue.push_back(dependency);
            }
        }
    }
    let interface = metadata
        .packages
        .iter()
        .any(|package| package.name == INTERFACE && linked.contains(package.id.as_str()));

    let manifests = directories
        .iter()
        .map(|directory| {
            let path = directory.join(MANIFEST);
            let (_, manifest) = manifest_at(&path)?
                .with_context(|| format!("reading {}: no such file", path.display()))?;
            Ok((path, manifest.bare_digest))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let lockfile_hash = lockfile_digest(&metadata.workspace_root.join(LOCKFILE))?;
    index::keep_graph(
        directory,
        index::Graph {
            workspace_root: metadata.workspace_root.clone(),
            lockfile_hash,
            manifests,
            directories: directories.clone(),
            interface,
            confirmed: 0,
        },
    );
    Ok((metadata.workspace_root, directories, interface))
}

/// The root of the workspace the package in `base` belongs to: the directory of the nearest
/// manifest at or above it that declares a workspace, else the package's own directory.
fn workspace_root(base: &Path) -> PathBuf {
    workspace_manifest(base)
        .ok()
        .flatten()
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| base.to_path_buf())
}

/// Seeds the lockfile of the workspace rooted at `root` with the registry packages the lockfile
/// of the sysroot `sysroot` holds ([`crate::sysroot`]), before cargo resolves the package
/// offline.
///
/// A dependency a base crate gains (the interface crate's, say) is new to the lockfile of every
/// deployment package that depends on that crate. Cargo keeps a version a lockfile lists when it
/// meets the requirement and resolves only the rest; offline, it restricts each crate apart to
/// the versions downloaded locally, so it can choose a crate some other build downloaded without
/// the optional dependencies this one enables, whose download then fails. The sysroot's lockfile
/// names a whole graph the build of its packages downloaded: listing its versions locks every
/// dependency the package's lockfile does not yet hold to that graph, so no package needs a
/// network fetch for what the base already builds with. The package's own entries come first and
/// win where both lockfiles hold a name and version; cargo writes the lockfile back with only the
/// packages the resolution uses, so a resolution that needs nothing new leaves it as it was.
///
/// Every dependency is written by name, version and source, which keeps two versions of one name
/// from the two lockfiles apart. A package of the sysroot's own workspace has the sysroot's
/// lockfile and is left as it is.
fn seed_lock(root: &Path, sysroot: &Path) -> anyhow::Result<()> {
    if root.canonicalize().ok() == sysroot.canonicalize().ok() {
        return Ok(());
    }

    let held_path = sysroot.join(LOCKFILE);
    let Some(held) = read_lock(&held_path)? else {
        return Ok(());
    };
    let lock_path = root.join(LOCKFILE);
    let mut lock = read_lock(&lock_path)?.unwrap_or_default();

    // The package's entries, then each registry entry of the sysroot's it lacks. Path entries of
    // the sysroot name its own crates, which the package's resolution reads from their
    // manifests.
    let mut packages =
        qualified_packages(&lock).with_context(|| format!("reading {}", lock_path.display()))?;
    let mut listed: BTreeSet<(String, String, String)> =
        packages.iter().map(lock_identity).collect();
    let mut added = 0usize;
    for package in
        qualified_packages(&held).with_context(|| format!("reading {}", held_path.display()))?
    {
        if package.contains_key("source") && listed.insert(lock_identity(&package)) {
            packages.push(package);
            added += 1;
        }
    }
    if added == 0 && lock_path.exists() {
        return Ok(());
    }

    if !lock.contains_key("version")
        && let Some(version) = held.get("version")
    {
        lock.insert("version".to_owned(), version.clone());
    }
    lock.insert(
        "package".to_owned(),
        toml::Value::Array(packages.into_iter().map(toml::Value::Table).collect()),
    );
    let text = toml::to_string(&lock).context("writing the seeded lockfile")?;
    let staged = root.join(format!(".{LOCKFILE}.{}", crate::seal::unique_tag()));
    let written = std::fs::File::create(&staged)
        .and_then(|mut file| {
            use std::io::Write as _;
            file.write_all(text.as_bytes())
                .and_then(|()| file.sync_all())
        })
        .and_then(|()| std::fs::rename(&staged, &lock_path))
        .and_then(|()| crate::seal::sync_dir(root));
    if let Err(error) = written {
        let _ = std::fs::remove_file(&staged);
        return Err(error).with_context(|| format!("writing {}", lock_path.display()));
    }
    Ok(())
}

/// The lockfile at `path` as a TOML table, `None` when there is none.
fn read_lock(path: &Path) -> anyhow::Result<Option<toml::Table>> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error).with_context(|| format!("reading {}", path.display())),
    };
    let table = toml::from_str(&text).with_context(|| format!("{} is not TOML", path.display()))?;
    Ok(Some(table))
}

/// A lockfile entry's name, version and source (empty for a path package), which identify it.
fn lock_identity(package: &toml::Table) -> (String, String, String) {
    let field = |key: &str| {
        package
            .get(key)
            .and_then(toml::Value::as_str)
            .unwrap_or_default()
            .to_owned()
    };
    (field("name"), field("version"), field("source"))
}

/// The `[[package]]` entries of the lockfile `lock`, each dependency written in cargo's full form,
/// `name version (source)` (`name version` for a path package). Cargo writes a dependency by its
/// name alone when the lockfile holds one package of that name, and adds the version and then the
/// source as more packages share it: each written form names exactly one entry of `lock`.
fn qualified_packages(lock: &toml::Table) -> anyhow::Result<Vec<toml::Table>> {
    let mut packages: Vec<toml::Table> = match lock.get("package") {
        None => Vec::new(),
        Some(value) => value
            .as_array()
            .context("`package` is no array")?
            .iter()
            .map(|entry| {
                entry
                    .as_table()
                    .cloned()
                    .context("a `package` entry is no table")
            })
            .collect::<anyhow::Result<_>>()?,
    };
    let identities: Vec<(String, String, String)> = packages.iter().map(lock_identity).collect();

    for package in &mut packages {
        let Some(dependencies) = package.get_mut("dependencies") else {
            continue;
        };
        let dependencies = dependencies
            .as_array_mut()
            .context("`dependencies` is no array")?;
        for dependency in dependencies {
            let written = dependency.as_str().context("a dependency is no string")?;
            let mut parts = written.split_whitespace();
            let name = parts.next().context("a dependency is empty")?;
            let version = parts.next();
            let source = parts
                .next()
                .map(|source| source.trim_start_matches('(').trim_end_matches(')'));
            let mut named =
                identities
                    .iter()
                    .filter(|(entry_name, entry_version, entry_source)| {
                        entry_name == name
                            && version.is_none_or(|version| entry_version == version)
                            && source.is_none_or(|source| entry_source == source)
                    });
            let (Some((name, version, source)), None) = (named.next(), named.next()) else {
                bail!("the lockfile names no single package by `{written}`");
            };
            *dependency = toml::Value::String(if source.is_empty() {
                format!("{name} {version}")
            } else {
                format!("{name} {version} ({source})")
            });
        }
    }
    Ok(packages)
}

/// The directory of a package that holds its kernel sources: data of the package that the base
/// reads and compiles, which its module names by path and never reads as it is built.
pub const KERNELS: &str = "kernels";

/// The root prefix stripped from file paths when covering a source's digest and matching
/// placements in a shared source tree: the outermost ancestor of `directory` whose `Cargo.toml`
/// belongs to the source, falling back to `directory`.
///
/// For a member of a workspace (such as `<sysroot>/packages/builtins`), stripping the workspace
/// root keeps every sibling workspace crate and `Cargo.lock` path-independent across sysroot
/// directory moves, so identical built-in packages at two checkouts share one digest and reuse the
/// compiled `.wasm` artifact. For a standalone package with its own `[workspace]`, this is
/// `directory` itself.
pub(super) fn cover_root(directory: &Path, mut has_manifest: impl FnMut(&Path) -> bool) -> &Path {
    directory
        .ancestors()
        .filter(|ancestor| has_manifest(&ancestor.join(MANIFEST)))
        .last()
        .unwrap_or(directory)
}
/// What [`source`] read of a package: what its module is built from, its digest, and the kernel
/// sources of the path packages it depends on.
pub struct Read {
    /// The lowercase hexadecimal SHA-256 digest of what the module is built from.
    pub digest: String,
    /// The files the module is built from, by their absolute paths.
    pub files: BTreeMap<PathBuf, Content>,
    /// Each path package's kernel sources by its name, each file of its `kernels` directory by
    /// its path there to its digest.
    pub kernels: proto::config::Kernels,
    /// Whether the root package has a module: its normal dependencies reach the interface crate
    /// ([`INTERFACE`]), directly or through another package.
    pub module: bool,
}

/// A file of a module's source as a copy of the source holds it ([`copy`]), its bytes read only
/// when a copy is written ([`Content::bytes`]).
#[derive(Debug)]
pub enum Content {
    /// A file whose bytes the copy holds as they are: the SHA-256 of the bytes read with it.
    File { path: PathBuf, digest: [u8; 32] },
    /// A workspace's manifest, which the copy states as the workspace of the path packages
    /// `directories` alone ([`workspace_of`]): the SHA-256 of the manifest's own bytes.
    Workspace {
        path: PathBuf,
        digest: [u8; 32],
        directories: Vec<PathBuf>,
    },
}

impl Content {
    /// The file's bytes as the copy holds them, read now.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or no longer holds the bytes the source's digest covers: the
    /// package changed since it was read.
    pub fn bytes(&self) -> anyhow::Result<Vec<u8>> {
        let (Self::File { path, digest } | Self::Workspace { path, digest, .. }) = self;
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        ensure!(
            sha256(&bytes) == *digest,
            "{} changed since the package was read: read the package again",
            path.display()
        );
        match self {
            Self::File { .. } => Ok(bytes),
            Self::Workspace {
                path, directories, ..
            } => workspace_of(&bytes, path, directories)
                .with_context(|| format!("reading {}", path.display())),
        }
    }
}

/// What the module of the package in `directory` is built from, its digest and the kernel sources
/// of its path packages: the lowercase hexadecimal SHA-256 over the SHA-256 of its workspace's
/// lockfile, then, for every path package the root package depends on transitively (itself
/// included), each file of its source by its path, its length and the SHA-256 of its bytes, in
/// order, but the files of its `kernels` directory, then the manifest of each workspace those
/// packages belong to that is no package of them, and the toolchain and cargo configuration files
/// cargo and rustup read in the root package's directory and its parents, each the same way. A
/// manifest is covered without the deployment's options ([`bare_manifest`]). The files are
/// returned by their canonical paths, as cargo states them, and `directory` must be canonical
/// itself (`std::fs::canonicalize`), so the root package's files lie under it: a node of the
/// deployment writes them at those paths under its copy of the source (`service::source_copy`)
/// and builds the module there, each file at its place relative to every other. A package
/// outside the sysroot `sysroot`'s workspace that cargo resolves is resolved with the sysroot's
/// registry versions ([`seed_lock`]).
///
/// A file's SHA-256 is the index's when its `stat` is the one the index recorded ([`index`]), so
/// reading a package again reads only the files that changed and the manifests; the bytes of
/// the rest are read only when a copy of the source is written ([`Content::bytes`]).
///
/// A package's source is what cargo packages of it ([`files::package_paths`]): no build product,
/// no package nested in its directory and nothing its repository ignores (a Python environment
/// beside its sources) is part of the module's source or digest. The packages are those cargo
/// loads to build the module, each development dependency of a package among them: cargo
/// resolves those of every member of the module's workspace.
///
/// A file of a package's `kernels` directory is a kernel source: it is digested apart, recorded
/// under the package's name and its path there, and kept by its digest on this host
/// (`service::kernel_source`), so an edit of a kernel source leaves the module's digest as it is
/// and every engine compiles the bytes read here. The base refuses a module whose build reads a
/// kernel source (`registry::Module::build`), so the module's digest covers everything it is built
/// from.
/// Strictly read-only package source inspection (`LockPolicy::ReadOnly`): never creates or
/// rewrites `Cargo.lock` in the package's source tree.
///
/// # Errors
///
/// Fails when `directory` is not a canonical path, and when the package cannot be resolved or
/// read.
pub fn source(directory: &Path, sysroot: &Path) -> anyhow::Result<Read> {
    source_with_policy(
        directory,
        sysroot,
        LockPolicy::ReadOnly,
        &proto::config::BuilderConfig::default(),
    )
}

/// Package source inspection governed by the caller's [`proto::config::BuilderConfig`], strictly
/// read-only (`LockPolicy::ReadOnly`).
pub fn source_with_config(
    directory: &Path,
    sysroot: &Path,
    config: &proto::config::BuilderConfig,
) -> anyhow::Result<Read> {
    source_with_policy(directory, sysroot, LockPolicy::ReadOnly, config)
}

/// Package resolution that may seed or update a missing/confirmed-stale `Cargo.lock`
/// (`LockPolicy::UpdateIfStale`), governed by the caller's [`proto::config::BuilderConfig`].
pub fn resolve_source(
    directory: &Path,
    sysroot: &Path,
    config: &proto::config::BuilderConfig,
) -> anyhow::Result<Read> {
    source_with_policy(directory, sysroot, LockPolicy::UpdateIfStale, config)
}

/// Reads and digests a package's source under `policy` and `config`.
pub fn source_with_policy(
    directory: &Path,
    sysroot: &Path,
    policy: LockPolicy,
    config: &proto::config::BuilderConfig,
) -> anyhow::Result<Read> {
    /// A file of a path package as it was digested.
    enum Digested {
        /// A kernel source, by its lowercase hexadecimal digest.
        Kernel(String),
        /// A manifest: its bytes' SHA-256, and the length and SHA-256 it is covered by.
        Manifest([u8; 32], u64, [u8; 32]),
        /// Any other file: its length and SHA-256.
        File(u64, [u8; 32]),
    }

    // Cargo states canonical paths: of every package's manifest and of the workspace a package
    // inherits from. Every file of the copy is named by its canonical path, the root package's
    // too, so each file keeps its place relative to every other, and a root package reached
    // through a symbolic link (an installation prefix, `HLSE_SYSROOT` or a deployment's directory
    // that passes through one) still lies in the workspace its manifest inherits from. The digest
    // names files relative to their covered root ([`cover_root`]), so copies of one source at two
    // places still have one digest.
    ensure!(
        directory.canonicalize().ok().as_deref() == Some(directory),
        "the package directory {} is not a canonical path: a package's copy names each file by \
         its canonical path, and the caller names the package by its canonical directory",
        directory.display()
    );
    let (workspace_root, directories, module) = service::logging::timed("resolve", || {
        resolve_path_graph(directory, sysroot, policy, config)
    })?;

    // Every path package listed, then every file of them digested, each on several threads: a
    // read of a package again costs a stat per file and per directory, each a round trip of a
    // network file system, which the threads overlap.
    let listed = service::logging::timed("list", || {
        service::fork_join(&directories, |root| files::package_paths(root))
            .into_iter()
            .collect::<anyhow::Result<Vec<BTreeSet<PathBuf>>>>()
    })?;
    let files: Vec<(usize, &PathBuf)> = listed
        .iter()
        .enumerate()
        .flat_map(|(package, paths)| paths.iter().map(move |path| (package, path)))
        .collect();
    let digesting = std::time::Instant::now();
    let digested = service::fork_join(&files, |&(package, path)| -> anyhow::Result<Digested> {
        let file = directories[package].join(path);
        if path.starts_with(KERNELS) {
            let (_, digest, bytes) = index::digest_with_bytes(&file)?;
            let digest = hex(&digest);
            keep_kernel_file(&digest, &file, bytes.as_deref())?;
            return Ok(Digested::Kernel(digest));
        }
        if path == Path::new(MANIFEST) {
            let (digest, manifest) = manifest_at(&file)?
                .with_context(|| format!("reading {}: no such file", file.display()))?;
            return Ok(Digested::Manifest(
                digest,
                manifest.bare,
                manifest.bare_digest,
            ));
        }
        let (length, digest) = index::digest(&file)?;
        Ok(Digested::File(length, digest))
    })
    .into_iter()
    .collect::<anyhow::Result<Vec<Digested>>>()?;
    service::logging::phase("digest", digesting);

    // Collect every source file and its covered (length, digest) before stripping `cover_root`,
    // because workspace manifests added in `beside` determine the outermost workspace root of
    // `directory` identically to [`digest_of`].
    let mut covered_paths: Vec<(PathBuf, (u64, [u8; 32]))> = Vec::new();
    let mut source = BTreeMap::new();
    let mut kernels = proto::config::Kernels::new();
    let lockfile = workspace_root.join(LOCKFILE);
    if let Some((length, digest)) = index::digest_if_present(&lockfile)? {
        covered_paths.push((lockfile.clone(), (length, digest)));
        source.insert(
            lockfile.clone(),
            Content::File {
                path: lockfile,
                digest,
            },
        );
    }
    let mut held: Vec<BTreeMap<String, String>> = vec![BTreeMap::new(); directories.len()];
    for (&(package, path), digested) in files.iter().zip(digested) {
        let root = &directories[package];
        let file = root.join(path);
        let digest = match digested {
            Digested::Kernel(digest) => {
                let kernel = path.strip_prefix(KERNELS).unwrap_or(path);
                held[package].insert(kernel.to_string_lossy().into_owned(), digest);
                continue;
            }
            Digested::Manifest(digest, length, bare) => {
                covered_paths.push((file.clone(), (length, bare)));
                digest
            }
            Digested::File(length, digest) => {
                covered_paths.push((file.clone(), (length, digest)));
                digest
            }
        };
        source.insert(file.clone(), Content::File { path: file, digest });
    }
    for (root, held) in directories.iter().zip(held) {
        if held.is_empty() {
            continue;
        }
        let name = package_name(root)?;
        ensure!(
            kernels.insert(name.clone(), held).is_none(),
            "two path packages named {name} hold kernel sources"
        );
    }

    // What cargo and rustup read beside the packages: the manifest of each workspace a package
    // inherits its fields from, and the toolchain and configuration of the root package's
    // directory and its parents.
    let mut beside: BTreeSet<PathBuf> =
        service::fork_join(&directories, |root| workspace_manifest(root))
            .into_iter()
            .collect::<anyhow::Result<Vec<Option<PathBuf>>>>()?
            .into_iter()
            .flatten()
            .filter(|manifest| !source.contains_key(manifest))
            .collect();
    for ancestor in directory.ancestors() {
        for name in ["rust-toolchain.toml", ".cargo/config.toml"] {
            let file = ancestor.join(name);
            if file.is_file() {
                beside.insert(file);
            }
        }
    }
    for file in beside {
        let content = if file.file_name() == Some(MANIFEST.as_ref()) {
            // The copy holds the workspace of its own packages, which its digest covers.
            let bytes =
                std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
            let copied = workspace_of(&bytes, &file, &directories)
                .with_context(|| format!("reading {}", file.display()))?;
            let bare =
                bare_manifest(&copied).with_context(|| format!("reading {}", file.display()))?;
            covered_paths.push((file.clone(), (bare.len() as u64, sha256(&bare))));
            Content::Workspace {
                path: file.clone(),
                digest: sha256(&bytes),
                directories: directories.clone(),
            }
        } else {
            let (length, digest) = index::digest(&file)?;
            covered_paths.push((file.clone(), (length, digest)));
            Content::File {
                path: file.clone(),
                digest,
            }
        };
        source.insert(file, content);
    }

    let cover = cover_root(directory, |path| source.contains_key(path));
    let mut covered: BTreeMap<String, (u64, [u8; 32])> = BTreeMap::new();
    for (file, entry) in covered_paths {
        let name = file
            .strip_prefix(cover)
            .unwrap_or(&file)
            .to_string_lossy()
            .into_owned();
        covered.insert(name, entry);
    }
    service::logging::timed("index", index::save);
    Ok(Read {
        digest: covering(&covered),
        files: source,
        kernels,
        module,
    })
}

/// The digest of a module's source of the root package `directory` whose copy holds `files`,
/// by their absolute paths, and the SHA-256 of each file's bytes, the name of its object
/// (`copy`): what a node that receives another's copy verifies the copy by, in the one pass over
/// its bytes it writes them with ([`copy::write`]).
///
/// The digest is the lowercase hexadecimal SHA-256, in the files' names' order, of each file's
/// name (relative to [`cover_root`], or its own path outside it), length and SHA-256 of the bytes
/// it is covered by: its bytes, or for a manifest (`Cargo.toml`) its bytes without the
/// deployment's options ([`bare_manifest`]). It is the digest [`source`] names the source it read
/// by.
///
/// # Errors
///
/// A manifest that is not UTF-8 or not TOML.
pub fn digest_of(
    directory: &Path,
    files: &BTreeMap<String, Vec<u8>>,
) -> anyhow::Result<(String, BTreeMap<String, [u8; 32]>)> {
    let cover = cover_root(directory, |path| {
        files.contains_key(path.to_string_lossy().as_ref())
    });
    let entries: Vec<(&String, &Vec<u8>)> = files.iter().collect();
    let read = service::fork_join(&entries, |(path, bytes)| -> anyhow::Result<_> {
        let object = sha256(bytes);
        let file = Path::new(path.as_str());
        let named = file
            .strip_prefix(cover)
            .unwrap_or(file)
            .to_string_lossy()
            .into_owned();
        let covered = if file.file_name() == Some(MANIFEST.as_ref()) {
            let bare = bare_manifest(bytes).with_context(|| format!("reading {path}"))?;
            (bare.len() as u64, sha256(&bare))
        } else {
            (bytes.len() as u64, object)
        };
        Ok((named, covered, ((*path).clone(), object)))
    })
    .into_iter()
    .collect::<anyhow::Result<Vec<_>>>()?;
    let mut covered = BTreeMap::new();
    let mut objects = BTreeMap::new();
    for (named, entry, (path, object)) in read {
        covered.insert(named, entry);
        objects.insert(path, object);
    }
    Ok((covering(&covered), objects))
}

/// The digest of a source whose files, by their names, are covered by `covered`: each one's name,
/// length and SHA-256 in the names' order ([`digest_of`]).
fn covering(covered: &BTreeMap<String, (u64, [u8; 32])>) -> String {
    let mut hasher = sha2::Sha256::new();
    for (name, (length, digest)) in covered {
        hasher.update(name.as_bytes());
        hasher.update(length.to_le_bytes());
        hasher.update(digest);
    }
    hex(&hasher.finalize())
}

/// The manifest `manifest` as a module's digest covers it and its module is built from it:
/// without the deployment's options (`[package.metadata.hlse]`), which cargo neither reads
/// nor hands to a build, so a change of options alone is no change of the module and takes the
/// effect its options state. The rest is the manifest's table as TOML, in its keys' order.
fn bare_manifest(manifest: &[u8]) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(manifest).context("the manifest is not UTF-8")?;
    bare_bytes(toml::from_str(text).context("the manifest is not TOML")?)
}

/// The workspace manifest `manifest`, of the file `file`, as the copy of a module's source holds
/// it: a workspace of the path packages `directories` that lie in it alone, every other manifest
/// field as it is. The copy holds the packages a module is built from and no other member of
/// their workspace, whose manifests cargo would load; which packages a workspace holds is no
/// input of any member's build, so the copy builds what the workspace builds. A manifest that
/// states no workspace is copied as it is.
fn workspace_of(manifest: &[u8], file: &Path, directories: &[PathBuf]) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(manifest).context("the manifest is not UTF-8")?;
    let mut table: toml::Table = toml::from_str(text).context("the manifest is not TOML")?;
    let Some(workspace) = table
        .get_mut("workspace")
        .and_then(toml::Value::as_table_mut)
    else {
        return Ok(manifest.to_vec());
    };
    let root = file.parent().context("a manifest lies in a directory")?;
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let members: Vec<toml::Value> = directories
        .iter()
        .filter_map(|directory| directory.strip_prefix(&root).ok())
        .filter(|member| !member.as_os_str().is_empty())
        .map(|member| toml::Value::String(member.to_string_lossy().into_owned()))
        .collect();
    workspace.insert("members".to_owned(), toml::Value::Array(members));
    workspace.remove("default-members");
    workspace.remove("exclude");
    Ok(toml::to_string(&table)
        .context("writing the manifest as TOML")?
        .into_bytes())
}

/// The name the manifest of the package in `directory` states (`[package].name`).
fn package_name(directory: &Path) -> anyhow::Result<String> {
    let path = directory.join(MANIFEST);
    manifest_at(&path)?
        .and_then(|(_, manifest)| manifest.name)
        .with_context(|| format!("{} states no package name", path.display()))
}

/// Keeps the kernel source `contents`, of digest `digest`, on this host
/// (`service::keep_kernel_source`), where every engine of the host reads it by its digest.
///
/// # Errors
///
/// Fails when the cache directory is not stated or the file cannot be written.
pub fn keep_kernel(digest: &str, contents: &[u8]) -> anyhow::Result<()> {
    service::keep_kernel_source(digest, contents)
        .with_context(|| format!("keeping the kernel source {digest}"))
}

/// Byte budget for process-lifetime in-memory package verification LRU metadata, derived from the
/// host OS virtual-memory page size and hardware thread count (strictly bounded regardless of
/// `RLIMIT_NOFILE` / `RLIM_INFINITY`).
pub(super) fn verified_cache_byte_budget() -> usize {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions and returns the OS page size in bytes.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_bytes = usize::try_from(page)
        .ok()
        .filter(|&n| n > 0)
        .unwrap_or(4096);
    let cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    page_bytes.saturating_mul(cpus)
}

struct LruNode<K> {
    key: K,
    bytes: usize,
    prev: Option<usize>,
    next: Option<usize>,
}

/// True O(1) byte-budgeted least-recently-used membership cache backed by an index-slab
/// doubly-linked list (head = most recently used, tail = least recently used) and hash index.
pub(super) struct BoundedLruSet<K> {
    index: std::collections::HashMap<K, usize>,
    nodes: Vec<Option<LruNode<K>>>,
    free: Vec<usize>,
    head: Option<usize>,
    tail: Option<usize>,
    used_bytes: usize,
    max_bytes: usize,
}

impl<K: Eq + std::hash::Hash + Clone> BoundedLruSet<K> {
    pub(super) fn with_byte_budget(max_bytes: usize) -> Self {
        Self {
            index: std::collections::HashMap::new(),
            nodes: Vec::new(),
            free: Vec::new(),
            head: None,
            tail: None,
            used_bytes: 0,
            max_bytes,
        }
    }

    fn detach(&mut self, slot: usize) {
        let (prev, next) = match self.nodes[slot].as_ref() {
            Some(node) => (node.prev, node.next),
            None => return,
        };
        if let Some(p) = prev {
            if let Some(node) = self.nodes[p].as_mut() {
                node.next = next;
            }
        } else {
            self.head = next;
        }
        if let Some(n) = next {
            if let Some(node) = self.nodes[n].as_mut() {
                node.prev = prev;
            }
        } else {
            self.tail = prev;
        }
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = None;
        }
    }

    fn push_front(&mut self, slot: usize) {
        let old_head = self.head;
        if let Some(node) = self.nodes[slot].as_mut() {
            node.prev = None;
            node.next = old_head;
        }
        if let Some(h) = old_head {
            if let Some(node) = self.nodes[h].as_mut() {
                node.prev = Some(slot);
            }
        } else {
            self.tail = Some(slot);
        }
        self.head = Some(slot);
    }

    pub(super) fn contains_and_touch(&mut self, key: &K) -> bool {
        let Some(&slot) = self.index.get(key) else {
            return false;
        };
        if self.head != Some(slot) {
            self.detach(slot);
            self.push_front(slot);
        }
        true
    }

    pub(super) fn remove(&mut self, key: &K) {
        let Some(slot) = self.index.remove(key) else {
            return;
        };
        self.detach(slot);
        if let Some(node) = self.nodes[slot].take() {
            self.used_bytes = self.used_bytes.saturating_sub(node.bytes);
        }
        self.free.push(slot);
    }

    pub(super) fn insert(&mut self, key: K, entry_bytes: usize) {
        let cost = entry_bytes.max(1);
        if cost > self.max_bytes {
            return;
        }
        if let Some(&slot) = self.index.get(&key) {
            if self.head != Some(slot) {
                self.detach(slot);
                self.push_front(slot);
            }
            return;
        }
        while self.used_bytes.saturating_add(cost) > self.max_bytes {
            let Some(evict_slot) = self.tail else {
                break;
            };
            self.detach(evict_slot);
            if let Some(node) = self.nodes[evict_slot].take() {
                self.used_bytes = self.used_bytes.saturating_sub(node.bytes);
                self.index.remove(&node.key);
            }
            self.free.push(evict_slot);
        }
        let slot = match self.free.pop() {
            Some(reused) => {
                self.nodes[reused] = Some(LruNode {
                    key: key.clone(),
                    bytes: cost,
                    prev: None,
                    next: None,
                });
                reused
            }
            None => {
                let idx = self.nodes.len();
                self.nodes.push(Some(LruNode {
                    key: key.clone(),
                    bytes: cost,
                    prev: None,
                    next: None,
                }));
                idx
            }
        };
        self.used_bytes = self.used_bytes.saturating_add(cost);
        self.index.insert(key, slot);
        self.push_front(slot);
    }
}

/// Keeps the kernel source `file`, of digest `digest`, on this host unless the host keeps that
/// digest already: reuses `already_read` when [`index::digest_with_bytes`] just read the bytes
/// from disk, and otherwise reads the file only when absent and verifies its digest before writing.
///
/// # Errors
///
/// As [`keep_kernel`], or a file that cannot be read or changed since it was digested.
fn keep_kernel_file(digest: &str, file: &Path, already_read: Option<&[u8]>) -> anyhow::Result<()> {
    let kept = service::kernel_source(digest).context("naming a kernel source")?;
    if kept.is_file() {
        return Ok(());
    }
    if let Some(contents) = already_read {
        keep_kernel(digest, contents)?;
    } else {
        let contents =
            std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
        ensure!(
            hex(&sha256(&contents)) == digest,
            "{} changed since the package was read: read the package again",
            file.display()
        );
        keep_kernel(digest, &contents)?;
    }
    Ok(())
}

/// The manifest of the workspace the package in `directory` belongs to, as cargo finds it for a
/// package that inherits its fields: its own manifest when it states `[workspace]`, else the
/// first manifest of a parent directory that does; `None` for a package of no workspace. Each
/// manifest on the way is read by its stat and its facts ([`manifest_at`]).
///
/// # Errors
///
/// A manifest on the way cannot be read or is no valid manifest.
fn workspace_manifest(directory: &Path) -> anyhow::Result<Option<PathBuf>> {
    for ancestor in directory.ancestors() {
        let manifest = ancestor.join(MANIFEST);
        if manifest_at(&manifest)?.is_some_and(|(_, facts)| facts.workspace) {
            return Ok(Some(manifest));
        }
    }
    Ok(None)
}

/// The manifest `table` as its module is built from it ([`bare_manifest`]), as TOML.
fn bare_bytes(mut table: toml::Table) -> anyhow::Result<Vec<u8>> {
    if let Some(package) = table.get_mut("package").and_then(toml::Value::as_table_mut) {
        let empty_metadata = package
            .get_mut("metadata")
            .and_then(toml::Value::as_table_mut)
            .is_some_and(|metadata| {
                metadata.remove(METADATA);
                metadata.is_empty()
            });
        if empty_metadata {
            package.remove("metadata");
        }
    }
    Ok(toml::to_string(&table)
        .context("writing the manifest as TOML")?
        .into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sysroot the tests read: the checkout they are compiled in.
    fn checkout() -> &'static Path {
        Path::new(proto::WORKSPACE)
    }

    /// A source's digest is the digest of its copy's files (`digest_of`), which a node verifies
    /// a copy it receives by: the built-in packages' copy, with its lockfile, path packages and
    /// the workspace manifest the copy states, is of the digest their read names.
    #[test]
    fn the_digest_of_a_source_is_the_digest_of_its_copy() {
        let builtins = builtins(checkout()).unwrap();
        let files = copy::read(&builtins.digest, Path::new(&builtins.directory)).unwrap();
        let (digest, objects) = digest_of(Path::new(&builtins.directory), &files).unwrap();
        assert_eq!(digest, builtins.digest);
        assert_eq!(objects.len(), files.len());
    }

    /// The copy of the built-in packages' source, which every engine builds their module from,
    /// is a workspace cargo loads on its own: its workspace manifest names the packages the copy
    /// holds, and every one of them resolves offline.
    #[test]
    fn the_copy_of_the_built_in_packages_loads_as_a_workspace() {
        loads_as_a_workspace(&builtins(checkout()).unwrap());
    }

    /// A sysroot reached through a symbolic link (an installation prefix that passes through
    /// one) reads the built-in packages it links to: the same source, whose copy keeps the root
    /// package inside the workspace it inherits from, so cargo loads the copy on its own.
    #[test]
    fn a_sysroot_behind_a_symbolic_link_reads_the_packages_it_links_to() {
        let links = tempfile::tempdir().unwrap();
        let sysroot = links.path().join("share-hlse");
        std::os::unix::fs::symlink(checkout(), &sysroot).unwrap();

        let linked = builtins(&sysroot).unwrap();
        let direct = builtins(checkout()).unwrap();
        assert_eq!(linked.digest, direct.digest);
        assert_eq!(linked.directory, direct.directory);
        loads_as_a_workspace(&linked);
    }

    /// Writes the copy of `builtins`' source into a scratch directory by its files' paths and
    /// loads the root package there with `cargo metadata`, which fails when the copy does not
    /// hold the root package inside its workspace.
    fn loads_as_a_workspace(builtins: &proto::config::Package) {
        let placed = tempfile::tempdir().unwrap();
        let directory = Path::new(&builtins.directory);
        for (path, bytes) in copy::read(&builtins.digest, directory).unwrap() {
            let file = placed.path().join(copy::relative(&path).unwrap());
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, bytes).unwrap();
        }
        let directory = copy::relative(&builtins.directory).unwrap();
        let copy = placed.path().join(directory);
        assert!(copy.join(MANIFEST).is_file());
        let lockfile = workspace_root(&copy).join(LOCKFILE);
        metadata(
            &copy,
            &lockfile,
            false,
            &proto::config::BuilderConfig::default(),
        )
        .unwrap();
    }

    /// A package outside the sysroot resolves offline to the registry versions the sysroot's
    /// lockfile holds: its lockfile, written by the resolution, lists only packages of the
    /// sysroot's lockfile, at the sysroot's versions, however newer the versions the local index
    /// names.
    #[test]
    fn a_package_resolves_to_the_versions_the_sysroot_holds() {
        let directory = tempfile::tempdir().unwrap();
        let interface = checkout().join("sdk/hlse");
        std::fs::create_dir(directory.path().join("src")).unwrap();
        std::fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            directory.path().join(MANIFEST),
            format!(
                "[package]\nname = \"d\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [dependencies]\nhlse = {{ path = \"{}\" }}\nhalf = \"2\"\n\n[workspace]\n",
                interface.display()
            ),
        )
        .unwrap();
        resolve_source(
            directory.path(),
            checkout(),
            &proto::config::BuilderConfig::default(),
        )
        .unwrap();

        let registry = |lock: &toml::Table| -> BTreeSet<(String, String, String)> {
            qualified_packages(lock)
                .unwrap()
                .iter()
                .map(lock_identity)
                .filter(|(_, _, source)| !source.is_empty())
                .collect()
        };
        let tree = registry(&read_lock(&checkout().join(LOCKFILE)).unwrap().unwrap());
        let resolved = registry(
            &read_lock(&directory.path().join(LOCKFILE))
                .unwrap()
                .unwrap(),
        );
        assert!(resolved.iter().any(|(name, _, _)| name == "half"));
        assert!(
            resolved.is_subset(&tree),
            "{:?}",
            resolved.difference(&tree).collect::<Vec<_>>()
        );
    }

    /// Removing `[package.metadata.hlse]` also removes an empty `[package.metadata]` table so
    /// manifests with and without metadata canonicalize identically.
    #[test]
    fn a_bare_manifest_prunes_empty_metadata() {
        let with_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n\
                          [package.metadata.hlse]\nmodel = \"m\"\n";
        let without_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n";
        assert_eq!(
            bare_manifest(with_meta).unwrap(),
            bare_manifest(without_meta).unwrap()
        );
    }

    #[test]
    fn bounded_lru_set_evicts_least_recently_used_by_byte_budget_and_reuses_slots() {
        let mut lru = BoundedLruSet::with_byte_budget(300);
        lru.insert("a", 100);
        lru.insert("b", 100);
        lru.insert("c", 100);
        assert_eq!(lru.used_bytes, 300);

        // Touch `"a"` so `"b"` becomes the least recently used entry.
        assert!(lru.contains_and_touch(&"a"));
        lru.insert("d", 100);
        assert!(!lru.contains_and_touch(&"b"));
        assert!(lru.contains_and_touch(&"a"));
        assert!(lru.contains_and_touch(&"c"));
        assert!(lru.contains_and_touch(&"d"));
        assert_eq!(lru.used_bytes, 300);

        // Removing `"c"` frees bytes and a slot so inserting `"e"` evicts nothing.
        lru.remove(&"c");
        assert_eq!(lru.used_bytes, 200);
        lru.insert("e", 100);
        assert!(lru.contains_and_touch(&"a"));
        assert!(lru.contains_and_touch(&"d"));
        assert!(lru.contains_and_touch(&"e"));
        assert_eq!(lru.nodes.len(), 3);

        // Oversized entry exceeding `max_bytes` is skipped without evicting live entries.
        lru.insert("huge", 400);
        assert!(!lru.contains_and_touch(&"huge"));
        assert_eq!(lru.used_bytes, 300);

        // A larger entry evicts multiple LRU entries until `used_bytes <= max_bytes`.
        lru.insert("wide", 200);
        assert!(lru.contains_and_touch(&"wide"));
        assert!(lru.used_bytes <= 300);
        assert!(verified_cache_byte_budget() >= 4096);
    }

    #[test]
    fn read_only_source_never_rewrites_stale_or_missing_lockfile() {
        let directory = tempfile::tempdir().unwrap();
        let interface = checkout().join("sdk/hlse");
        std::fs::create_dir(directory.path().join("src")).unwrap();
        std::fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            directory.path().join(MANIFEST),
            format!(
                "[package]\nname = \"ro\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [dependencies]\nhlse = {{ path = \"{}\" }}\n\n[workspace]\n",
                interface.display()
            ),
        )
        .unwrap();

        // Missing Cargo.lock is refused without creating one on read-only `source`.
        assert!(source(directory.path(), checkout()).is_err());
        assert!(!directory.path().join(LOCKFILE).exists());

        // Write a sentinel stale Cargo.lock and confirm read-only `source` refuses without
        // modifying a single byte.
        let stale = "version = 4\n\n[[package]]\nname = \"ro\"\nversion = \"0.1.0\"\n";
        std::fs::write(directory.path().join(LOCKFILE), stale).unwrap();
        assert!(source(directory.path(), checkout()).is_err());
        assert_eq!(
            std::fs::read_to_string(directory.path().join(LOCKFILE)).unwrap(),
            stale
        );

        // Even under `resolve_source`, a non-lockfile error (broken manifest syntax) must not
        // rewrite `Cargo.lock`.
        std::fs::write(directory.path().join(MANIFEST), "[package\nbroken = ").unwrap();
        assert!(
            resolve_source(
                directory.path(),
                checkout(),
                &proto::config::BuilderConfig::default(),
            )
            .is_err()
        );
        assert_eq!(
            std::fs::read_to_string(directory.path().join(LOCKFILE)).unwrap(),
            stale
        );
    }
}
