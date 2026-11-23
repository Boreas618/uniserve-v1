//! A package's source: what the module of a root package is built from, the digest that names it,
//! and this host's copy of it ([`copy`]).
//!
//! A root package (a deployment's, or the built-in packages of the EvoServe source tree,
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

pub use files::package_files;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use anyhow::{Context as _, bail, ensure};
use serde::Deserialize;
use sha2::Digest as _;

use crate::key::hex;

/// The package's manifest.
pub const MANIFEST: &str = "Cargo.toml";

/// The lockfile beside the manifest, or at the root of the workspace the package belongs to.
pub const LOCKFILE: &str = "Cargo.lock";

/// The key of the manifest's `[package.metadata]` that holds the deployment's options.
pub const METADATA: &str = "evoserve";

/// The interface crate: a package that depends on it registers implementations of interfaces,
/// so it has a module the engines build and load.
pub const INTERFACE: &str = "evoserve";

/// The built-in packages the engines serve (`evoserve-builtins`): `packages/builtins` of the
/// EvoServe source tree this executable was built from (`proto::WORKSPACE`), and the digest of
/// what its module is built from, every path package it depends on, as a deployment's root
/// package's digest covers its own ([`source`]).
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
/// Fails when the tree holds no built-in packages, a file of them cannot be read, or the copy of
/// their source cannot be kept.
pub fn builtins() -> anyhow::Result<proto::config::Package> {
    let directory = Path::new(proto::WORKSPACE).join("packages/builtins");
    let Read {
        digest,
        files,
        kernels,
    } = source(&directory)
        .with_context(|| format!("reading the built-in packages at {}", directory.display()))?;
    // Every engine builds the built-in packages' module from the copy of what was digested here,
    // as it builds a deployment's.
    if !copy::held(&digest, &directory)? {
        copy::write(&digest, &contents(files)?)
            .context("keeping the source of the built-in packages")?;
    }
    Ok(proto::config::Package {
        directory: directory.to_string_lossy().into_owned(),
        digest,
        kernels,
    })
}

/// The wall-clock limit of resolving a package's path packages (`cargo metadata`), which reads

/// The wall-clock limit of resolving a package's path packages (`cargo metadata`), which reads
/// manifests and the local registry index alone.
const METADATA_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(120);

/// The memory limit of resolving a package's path packages.
const METADATA_MEMORY: u64 = 4 << 30;

/// `cargo metadata --offline` of the package in `directory`, whose workspace's lockfile is
/// `lockfile`: cargo's response.
///
/// The daemon runs no program a package names (it is the root of trust that checks what every
/// engine sends, so no package code runs in it), and cargo and rustup read
/// programs from a package's files: `build.rustc-wrapper` and the like from the cargo
/// configuration of the working directory and its parents, and a toolchain `path` from its
/// `rust-toolchain.toml`. cargo therefore runs in a scratch directory of its own, whose parents
/// hold no package, with the toolchain channel the package pins read by the base
/// ([`crate::cargo`]); and it runs as a toolchain child ([`crate::child`]), within time and
/// memory limits, writing nothing but the lockfile.
fn metadata(directory: &Path, lockfile: &Path) -> anyhow::Result<Vec<u8>> {
    let manifest = directory.join(MANIFEST);
    // cargo writes the lockfile in place, so a workspace that has none gets an empty one first,
    // which cargo reads as recording nothing.
    std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(lockfile)
        .with_context(|| format!("creating {}", lockfile.display()))?;
    let resolved = crate::cargo::child(directory, METADATA_TIMEOUT, METADATA_MEMORY)
        .map_err(|error| anyhow::anyhow!(error))
        .with_context(|| format!("resolving {}", manifest.display()))?
        .args([
            "metadata",
            "--format-version",
            "1",
            "--offline",
            "--manifest-path",
        ])
        .arg(&manifest)
        .stdout(crate::child::Sink::Capture)
        .stderr(crate::child::Sink::Capture)
        .writable_file(lockfile)
        .run()
        .context("running cargo metadata")?;
    match resolved.outcome {
        crate::child::Outcome::Exited(status) if status.success() => Ok(resolved.stdout),
        crate::child::Outcome::Exited(_) => bail!(
            "cargo metadata: {}",
            String::from_utf8_lossy(&resolved.stderr).trim()
        ),
        crate::child::Outcome::TimedOut { limit, .. } => bail!(
            "cargo metadata ran past its {} s limit, and every process of it was killed",
            limit.as_secs()
        ),
        crate::child::Outcome::MemoryExceeded { observed, limit } => bail!(
            "cargo metadata held {observed} bytes against its limit of {limit}, and every \
             process of it was killed"
        ),
    }
}

/// Computes the SHA-256 hash of `bytes`.
fn sha256(bytes: &[u8]) -> [u8; 32] {
    sha2::Sha256::digest(bytes).into()
}

/// Computes the SHA-256 hash of a file, or of empty bytes when the file does not exist.
fn file_hash_or_empty(path: &Path) -> [u8; 32] {
    std::fs::read(path)
        .map(|bytes| sha256(&bytes))
        .unwrap_or_else(|_| sha256(&[]))
}

/// Resolves the workspace root and sorted transitive path-package directories for `directory`,
/// returning `(workspace_root, directories)`.
///
/// Packages that do not depend on the `evoserve` interface crate build no wasm module and skip
/// `cargo metadata` completely. Packages that depend on `evoserve` validate and reuse the cached
/// path-dependency graph when `Cargo.lock` and every resolved `Cargo.toml` (ignoring
/// `[package.metadata.evoserve]` on the root) are unchanged, and are resolved offline otherwise,
/// their lockfile seeded with the versions the EvoServe tree's build holds ([`seed_lock`]).
fn resolve_path_graph(directory: &Path, base: &Path) -> anyhow::Result<(PathBuf, Vec<PathBuf>)> {
    #[derive(Deserialize)]
    struct Metadata {
        packages: Vec<MetadataPackage>,
        resolve: Option<Resolve>,
        workspace_root: PathBuf,
    }
    #[derive(Deserialize)]
    struct MetadataPackage {
        id: String,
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
    }

    let root_manifest_path = base.join(MANIFEST);
    let root_manifest_bytes = std::fs::read(&root_manifest_path)
        .with_context(|| format!("reading {}", root_manifest_path.display()))?;
    let root_table: toml::Table = std::str::from_utf8(&root_manifest_bytes)
        .context("the manifest is not UTF-8")?
        .parse()
        .context("the manifest is not TOML")?;
    ensure!(
        root_table.get("package").is_some_and(toml::Value::is_table),
        "the manifest is a virtual workspace, not a package"
    );
    let depends_on_interface = root_table
        .get("dependencies")
        .and_then(toml::Value::as_table)
        .is_some_and(|dependencies| dependencies.contains_key(INTERFACE));
    if !depends_on_interface {
        return Ok((workspace_root(base), vec![base.to_path_buf()]));
    }

    // The graph resolved before stands while the lockfile and every manifest it read hold what
    // they held then ([`index::Graph`]): an edit of options or of sources leaves it.
    let root_hash = sha256(&without_options(&root_manifest_bytes)?);
    if let Some(hit) = index::graph(base).and_then(|entry| {
        let lock_ok =
            file_hash_or_empty(&entry.workspace_root.join(LOCKFILE)) == entry.lockfile_hash;
        if !lock_ok {
            return None;
        }
        let manifests_ok = entry.manifests.iter().all(|(path, expected)| {
            if *path == root_manifest_path {
                root_hash == *expected
            } else {
                std::fs::read(path)
                    .ok()
                    .and_then(|bytes| without_options(&bytes).ok())
                    .is_some_and(|stripped| sha256(&stripped) == *expected)
            }
        });
        manifests_ok.then_some((entry.workspace_root, entry.directories))
    }) {
        return Ok(hit);
    }

    let root = workspace_root(base);
    seed_lock(&root)?;
    let response = metadata(directory, &root.join(LOCKFILE))?;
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

    let mut manifests = Vec::with_capacity(directories.len());
    for dir in &directories {
        let path = dir.join(MANIFEST);
        let hash = if path == root_manifest_path {
            root_hash
        } else {
            let bytes =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            sha256(&without_options(&bytes)?)
        };
        manifests.push((path, hash));
    }
    let lockfile_hash = file_hash_or_empty(&metadata.workspace_root.join(LOCKFILE));
    index::keep_graph(
        base,
        index::Graph {
            workspace_root: metadata.workspace_root.clone(),
            lockfile_hash,
            manifests,
            directories: directories.clone(),
        },
    );
    Ok((metadata.workspace_root, directories))
}

/// The root of the workspace the package in `base` belongs to: the directory of the nearest
/// manifest at or above it that declares a workspace, else the package's own directory.
fn workspace_root(base: &Path) -> PathBuf {
    workspace_manifest(base)
        .and_then(|path| path.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| base.to_path_buf())
}

/// Seeds the lockfile of the workspace rooted at `root` with the registry packages the EvoServe
/// tree's own lockfile holds (`proto::WORKSPACE`), before cargo resolves the package offline.
///
/// A dependency a base crate gains (the interface crate's, say) is new to the lockfile of every
/// deployment package that depends on that crate. Cargo keeps a version a lockfile lists when it
/// meets the requirement and resolves only the rest; offline, it restricts each crate apart to
/// the versions downloaded locally, so it can choose a crate some other build downloaded without
/// the optional dependencies this one enables, whose download then fails. The tree's lockfile
/// names a whole graph its own build downloaded: listing its versions locks every dependency the
/// package's lockfile does not yet hold to that graph, so no package needs a network fetch for
/// what the base already builds with. The package's own entries come first and win where both
/// lockfiles hold a name and version; cargo writes the lockfile back with only the packages the
/// resolution uses, so a resolution that needs nothing new leaves it as it was.
///
/// Every dependency is written by name, version and source, which keeps two versions of one name
/// from the two lockfiles apart. A package of the tree's own workspace has the tree's lockfile and
/// is left as it is.
fn seed_lock(root: &Path) -> anyhow::Result<()> {
    let tree = Path::new(proto::WORKSPACE);
    if root.canonicalize().ok() == tree.canonicalize().ok() {
        return Ok(());
    }

    let held_path = tree.join(LOCKFILE);
    let Some(held) = read_lock(&held_path)? else {
        return Ok(());
    };
    let lock_path = root.join(LOCKFILE);
    let mut lock = read_lock(&lock_path)?.unwrap_or_default();

    // The package's entries, then each registry entry of the tree's it lacks. Path entries of
    // the tree name its own crates, which the package's resolution reads from their manifests.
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

    if !lock.contains_key("version") {
        if let Some(version) = held.get("version") {
            lock.insert("version".to_owned(), version.clone());
        }
    }
    lock.insert(
        "package".to_owned(),
        toml::Value::Array(packages.into_iter().map(toml::Value::Table).collect()),
    );
    let text = toml::to_string(&lock).context("writing the seeded lockfile")?;
    std::fs::write(&lock_path, text).with_context(|| format!("writing {}", lock_path.display()))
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
}

/// A file of a module's source as a copy of the source holds it ([`copy`]).
#[derive(Debug)]
pub enum Content {
    /// Bytes read as the source was digested: a manifest, which the digest covers without the
    /// deployment's options, and a workspace's manifest as the copy states it.
    Read(Vec<u8>),
    /// A file of a path package that the digest covers by the SHA-256 of its bytes, read only
    /// when a copy is written ([`Content::bytes`]).
    File { path: PathBuf, digest: [u8; 32] },
}

impl Content {
    /// The file's bytes: those read, or the file's, read now.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or no longer holds the bytes the source's digest covers: the
    /// package changed since it was read.
    pub fn bytes(self) -> anyhow::Result<Vec<u8>> {
        match self {
            Self::Read(bytes) => Ok(bytes),
            Self::File { path, digest } => {
                let bytes =
                    std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
                ensure!(
                    sha256(&bytes) == digest,
                    "{} changed since the package was read: read the package again",
                    path.display()
                );
                Ok(bytes)
            }
        }
    }
}

/// The bytes of every file of `files`, a module's source ([`Read::files`]), by its absolute path
/// as a copy names it ([`copy::write`]).
///
/// # Errors
///
/// As [`Content::bytes`].
pub fn contents(files: BTreeMap<PathBuf, Content>) -> anyhow::Result<BTreeMap<String, Vec<u8>>> {
    files
        .into_iter()
        .map(|(path, content)| Ok((path.to_string_lossy().into_owned(), content.bytes()?)))
        .collect()
}

/// What the module of the package in `directory` is built from, its digest and the kernel sources
/// of its path packages: the lowercase hexadecimal SHA-256 over the SHA-256 of its workspace's
/// lockfile, then, for every path package the root package depends on transitively (itself
/// included), each file of its source by its path, its length and the SHA-256 of its bytes, in
/// order, but the files of its `kernels` directory, then the manifest of each workspace those
/// packages belong to that is no package of them, and the toolchain and cargo configuration files
/// cargo and rustup read in the root package's directory and its parents, each the same way. A
/// manifest is covered without the deployment's options ([`without_options`]). The files are
/// returned by their absolute paths, the root package's under `directory`: a node of the
/// deployment writes them at those paths under its copy of the source (`service::source_copy`)
/// and builds the module there.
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
pub fn source(directory: &Path) -> anyhow::Result<Read> {
    // Cargo states canonical manifest paths. The root package's files are named by their place
    // in it, so copies of one source at two places have one digest, and returned under
    // `directory` as the deployment names it; a file outside it by its own path.
    let base = directory
        .canonicalize()
        .unwrap_or_else(|_| directory.to_path_buf());
    let (workspace_root, directories) =
        service::logging::timed("resolve", || resolve_path_graph(directory, &base))?;
    let placed = |file: &Path| match file.strip_prefix(&base) {
        Ok(inside) => directory.join(inside),
        Err(_) => file.to_path_buf(),
    };
    let mut hasher = sha2::Sha256::new();
    let mut source = BTreeMap::new();
    let mut kernels = proto::config::Kernels::new();
    let lockfile = workspace_root.join(LOCKFILE);
    if let Ok(lock) = std::fs::read(&lockfile) {
        hasher.update(sha256(&lock));
        source.insert(placed(&lockfile), Content::Read(lock));
    }
    let mut add = |name: &Path, length: u64, digest: &[u8; 32]| {
        hasher.update(name.to_string_lossy().as_bytes());
        hasher.update(length.to_le_bytes());
        hasher.update(digest);
    };
    for root in &directories {
        let named = root.strip_prefix(&base).unwrap_or(root);
        let mut held = BTreeMap::new();
        for path in files::package_paths(root)? {
            let file = root.join(&path);
            if let Ok(kernel) = path.strip_prefix(KERNELS) {
                let (_, digest) = index::digest(&file)?;
                let digest = hex(&digest);
                keep_kernel_file(&digest, &file)?;
                held.insert(kernel.to_string_lossy().into_owned(), digest);
                continue;
            }
            if path == Path::new(MANIFEST) {
                let contents =
                    std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
                let hashed = without_options(&contents)
                    .with_context(|| format!("reading {}", file.display()))?;
                add(&named.join(&path), hashed.len() as u64, &sha256(&hashed));
                source.insert(placed(&file), Content::Read(contents));
                continue;
            }
            let (length, digest) = index::digest(&file)?;
            add(&named.join(&path), length, &digest);
            source.insert(placed(&file), Content::File { path: file, digest });
        }
        if !held.is_empty() {
            let name = package_name(root)?;
            ensure!(
                kernels.insert(name.clone(), held).is_none(),
                "two path packages named {name} hold kernel sources"
            );
        }
    }

    // What cargo and rustup read beside the packages: the manifest of each workspace a package
    // inherits its fields from, and the toolchain and configuration of the root package's
    // directory and its parents.
    let mut beside: BTreeSet<PathBuf> = directories
        .iter()
        .filter_map(|root| workspace_manifest(root))
        .filter(|manifest| !source.contains_key(&placed(manifest)))
        .collect();
    for ancestor in base.ancestors() {
        for name in [
            "rust-toolchain.toml",
            "rust-toolchain",
            ".cargo/config.toml",
            ".cargo/config",
        ] {
            let file = ancestor.join(name);
            if file.is_file() {
                beside.insert(file);
            }
        }
    }
    for file in beside {
        let contents =
            std::fs::read(&file).with_context(|| format!("reading {}", file.display()))?;
        let mut hashed = contents.clone();
        let mut copied = contents;
        if file.file_name() == Some(MANIFEST.as_ref()) {
            hashed =
                without_options(&copied).with_context(|| format!("reading {}", file.display()))?;
            copied = workspace_of(&copied, &file, &directories)
                .with_context(|| format!("reading {}", file.display()))?;
        }
        let named = file.strip_prefix(&base).unwrap_or(&file);
        add(named, hashed.len() as u64, &sha256(&hashed));
        source.insert(placed(&file), Content::Read(copied));
    }
    index::save();
    Ok(Read {
        digest: hex(&hasher.finalize()),
        files: source,
        kernels,
    })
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
    let manifest = directory.join(MANIFEST);
    let text = std::fs::read_to_string(&manifest)
        .with_context(|| format!("reading {}", manifest.display()))?;
    let table: toml::Table =
        toml::from_str(&text).with_context(|| format!("parsing {}", manifest.display()))?;
    table
        .get("package")
        .and_then(toml::Value::as_table)
        .and_then(|package| package.get("name"))
        .and_then(toml::Value::as_str)
        .map(str::to_owned)
        .with_context(|| format!("{} states no package name", manifest.display()))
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

/// Keeps the kernel source `file`, of digest `digest`, on this host unless the host keeps that
/// digest already: the file is read only then, and kept only when it still holds those bytes.
///
/// # Errors
///
/// As [`keep_kernel`], or a file that cannot be read or changed since it was digested.
fn keep_kernel_file(digest: &str, file: &Path) -> anyhow::Result<()> {
    let kept = service::kernel_source(digest).context("naming a kernel source")?;
    if kept.is_file() {
        return Ok(());
    }
    let contents = std::fs::read(file).with_context(|| format!("reading {}", file.display()))?;
    ensure!(
        hex(&sha256(&contents)) == digest,
        "{} changed since the package was read: read the package again",
        file.display()
    );
    keep_kernel(digest, &contents)
}

/// The manifest of the workspace the package in `directory` belongs to, as cargo finds it for a
/// package that inherits its fields: its own manifest when it states `[workspace]`, else the
/// first manifest of a parent directory that does; `None` for a package of no workspace.
fn workspace_manifest(directory: &Path) -> Option<PathBuf> {
    directory.ancestors().find_map(|ancestor| {
        let manifest = ancestor.join(MANIFEST);
        let text = std::fs::read_to_string(&manifest).ok()?;
        let table: toml::Table = toml::from_str(&text).ok()?;
        table.contains_key("workspace").then_some(manifest)
    })
}

/// A package's manifest `manifest` as its module is built from it: without the deployment's
/// options (`[package.metadata.evoserve]`), which cargo neither reads nor hands to a build, so a
/// change of options alone is no change of the module and takes the effect its options state.
/// The rest is the manifest's table as TOML, in its keys' order.
fn without_options(manifest: &[u8]) -> anyhow::Result<Vec<u8>> {
    let text = std::str::from_utf8(manifest).context("the manifest is not UTF-8")?;
    let mut table: toml::Table = toml::from_str(text).context("the manifest is not TOML")?;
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

    /// The copy of the built-in packages' source, which every engine builds their module from,
    /// is a workspace cargo loads on its own: its workspace manifest names the packages the copy
    /// holds, and every one of them resolves offline.
    #[test]
    fn the_copy_of_the_built_in_packages_loads_as_a_workspace() {
        let builtins = builtins().unwrap();
        let copy =
            service::module_source(&builtins.digest, Path::new(&builtins.directory)).unwrap();
        assert_ne!(copy, Path::new(&builtins.directory));
        let lockfile = workspace_root(&copy).join(LOCKFILE);
        metadata(&copy, &lockfile).unwrap();
    }

    /// A package outside the tree resolves offline to the registry versions the tree's own build
    /// holds: its lockfile, written by the resolution, lists only packages of the tree's
    /// lockfile, at the tree's versions, however newer the versions the local index names.
    #[test]
    fn a_package_resolves_to_the_versions_the_tree_holds() {
        let directory = tempfile::tempdir().unwrap();
        let interface = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../sdk/evoserve");
        std::fs::create_dir(directory.path().join("src")).unwrap();
        std::fs::write(directory.path().join("src/main.rs"), "fn main() {}\n").unwrap();
        std::fs::write(
            directory.path().join(MANIFEST),
            format!(
                "[package]\nname = \"d\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
                 [dependencies]\nevoserve = {{ path = \"{}\" }}\nhalf = \"2\"\n\n[workspace]\n",
                interface.display()
            ),
        )
        .unwrap();
        source(directory.path()).unwrap();

        let registry = |lock: &toml::Table| -> BTreeSet<(String, String, String)> {
            qualified_packages(lock)
                .unwrap()
                .iter()
                .map(lock_identity)
                .filter(|(_, _, source)| !source.is_empty())
                .collect()
        };
        let tree = registry(
            &read_lock(&Path::new(proto::WORKSPACE).join(LOCKFILE))
                .unwrap()
                .unwrap(),
        );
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

    /// Removing `[package.metadata.evoserve]` also removes an empty `[package.metadata]` table so
    /// manifests with and without metadata canonicalize identically.
    #[test]
    fn without_options_prunes_empty_metadata() {
        let with_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n\
                          [package.metadata.evoserve]\nmodel = \"m\"\n";
        let without_meta = b"[package]\nname = \"d\"\nversion = \"0.1.0\"\n";
        assert_eq!(
            without_options(with_meta).unwrap(),
            without_options(without_meta).unwrap()
        );
    }
}
