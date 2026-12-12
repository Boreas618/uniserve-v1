//! What a main process loads: the built-in kernel package as the base registry and the compile
//! jobs of the modules its profile runs name ([`kernels`]), and the wasm modules a generation's
//! configuration names, its deployment's root package and its built-in packages
//! (`proto::config::EngineConfig::package` and `builtins`), each built from its source
//! ([`module`], [`kernels`]).

pub(crate) mod kernels;
mod place;

pub use kernels::{generation, meta_generation};

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use registry::{Budget, Module};
use service::lock;

/// The error of a call into a package's module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> weights::Error {
    weights::Error::Unsupported(format!("the package's module: {error}"))
}

fn cache_io(path: impl Into<PathBuf>, source: io::Error) -> weights::Error {
    weights::Error::Io {
        path: path.into(),
        source,
    }
}

/// The cached `.wasm` artifact of the package of `digest`, keyed by the digest and the SDK's ABI
/// identity (`hlse::abi::IDENTITY`), when `digest` is a non-empty hex digest: no process
/// reads a module another SDK's build left.
///
/// The artifact is named by the digest of the source it was built from, which its bytes cannot
/// be checked against without building again, so it is sealed ([`builder::seal`]) by the base
/// process that built it, or installed it from another engine's build: a reader takes the bytes
/// and the slice beside them only once their seals verify, and builds otherwise.
fn cached_wasm_path(cache: &Path, digest: &str) -> Option<PathBuf> {
    builder::package::wasm::cached_path(cache, digest, hlse::abi::IDENTITY)
}

/// The file beside a cached `.wasm` artifact `wasm` that records the digest of its module's
/// device slice (`registry::Module::slice`), which a process that reads the artifact instead of
/// building it takes the slice from.
fn slice_path(wasm: &Path) -> PathBuf {
    builder::package::wasm::slice_path(wasm)
}

/// What the cached artifact `wasm` is sealed as: the module of the source its name states.
fn wasm_context(wasm: &Path) -> String {
    builder::package::wasm::wasm_context(wasm)
}

/// What the device slice beside the cached artifact `wasm` is sealed as.
fn slice_context(wasm: &Path) -> String {
    builder::package::wasm::slice_context(wasm)
}

/// The bytes of the cached artifact `wasm`, when a base process sealed them.
fn sealed_wasm(wasm: &Path) -> Option<Vec<u8>> {
    builder::package::wasm::read_sealed_wasm(wasm)
}

/// The device slice the build recorded beside the cached artifact `wasm`, when a base process
/// sealed one there.
fn sealed_slice(wasm: &Path) -> Option<String> {
    builder::package::wasm::read_sealed_slice(wasm)
}

/// `module` with the device slice its build recorded beside the cached artifact `wasm`, when one
/// is recorded; a slice is only ever recorded by the build that made the module, from the same
/// sources.
fn recorded(module: Module, wasm: &Path) -> Module {
    match sealed_slice(wasm) {
        Some(slice) => module.with_slice(&slice),
        None => module,
    }
}

/// Writes `module`'s artifact to the cache path `wasm`, sealed, with the digest of its device
/// slice beside it when it is known; the slice is written first, so an artifact a reader finds
/// has its slice recorded whenever its build knew it.
fn keep(wasm: &Path, module: &Module) {
    if let Some(slice) = module.slice()
        && let Err(error) =
            builder::seal::write_file(&slice_path(wasm), slice.as_bytes(), &slice_context(wasm))
    {
        tracing::warn!(
            path = %slice_path(wasm).display(),
            %error,
            "failed to persist sealed device slice"
        );
    }
    if let Err(error) = builder::seal::write_file(wasm, module.bytes(), &wasm_context(wasm)) {
        tracing::warn!(
            path = %wasm.display(),
            %error,
            "failed to persist sealed wasm artifact"
        );
    }
}

/// The file of a staging root that records what it holds ([`Staged`]).
const STAGED: &str = ".staged";

/// What a staging root holds, by each file's path relative to it: the digest of the object its
/// bytes are (`builder::package::copy::object`), and what `stat` stated of it once it was written.
/// A file whose `stat` still states that holds those bytes: only the engine's builds write a
/// staging root, under its package's build lock ([`lock_package_build`]).
#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Staged {
    files: std::collections::BTreeMap<PathBuf, StagedFile>,
}

/// A file of a staging root as [`Staged`] records it.
#[derive(Clone, PartialEq, serde::Serialize, serde::Deserialize)]
struct StagedFile {
    /// The SHA-256 of its bytes.
    digest: [u8; 32],
    /// Its device, inode, size and modification time (seconds, nanoseconds) once written.
    stat: (u64, u64, u64, i64, i64),
}

/// What `stat` states of the file at `path` that [`StagedFile::stat`] records; `None` when there
/// is none.
fn staged_stat(path: &Path) -> Option<(u64, u64, u64, i64, i64)> {
    use std::os::unix::fs::MetadataExt as _;

    let meta = fs::symlink_metadata(path)
        .ok()
        .filter(fs::Metadata::is_file)?;
    Some((
        meta.dev(),
        meta.ino(),
        meta.size(),
        meta.mtime(),
        meta.mtime_nsec(),
    ))
}

/// Stages the copy of a source, its `tree` (`builder::package::copy::tree`: every file's
/// absolute path on the leader to its object's digest), of the root package in `package` (its
/// directory on the leader), into the stable staging root `stage_root` of its package's builds,
/// and returns the root package's place there.
///
/// Each file lies where it is staged by what it is, not by the directory the leader read it
/// from ([`place::Placement`]): copies of the same crates read from two checkouts stage every
/// file at one path, so Cargo names every path package as it did before. Only the paths whose
/// bytes differ from what the root holds ([`Staged`]) are written, each object read once and
/// checked against its name, so an edit of one file of a package writes one file; every other
/// file keeps its modification time, which keeps Cargo's incremental build of every unchanged
/// path dependency (such as `sdk/hlse` and the schedule crates). A file the root held that
/// the tree no longer names is removed, across the root package and every path dependency alike,
/// so the root mirrors the tree (a deleted file of a dependency would skew a `build.rs`'s hash
/// of its sources): by the record, or, when the root has none, by a walk that keeps only the
/// root package's `Cargo.lock` Cargo writes when the source pins none.
fn sync_staging(
    tree: &builder::package::copy::Tree,
    stage_root: &Path,
    package: &Path,
) -> io::Result<PathBuf> {
    use sha2::Digest as _;

    let record = stage_root.join(STAGED);
    let held: Option<Staged> = fs::read(&record)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());

    // The manifests are read first: they place the files, and a manifest that names a package
    // by its directory on the leader is staged naming its staged directory.
    let paths: Vec<PathBuf> = tree.keys().map(PathBuf::from).collect();
    let mut manifests = std::collections::BTreeMap::new();
    for (path, digest) in tree {
        let path = PathBuf::from(path);
        if path.file_name().is_some_and(|name| name == "Cargo.toml") {
            let bytes = builder::package::copy::object(digest).map_err(io::Error::other)?;
            manifests.insert(path, bytes);
        }
    }
    let placement = place::Placement::of(&paths, &manifests);
    let placed = |path: &Path| {
        placement.file(path).ok_or_else(|| {
            io::Error::other(format!("{} lies in no root of the source", path.display()))
        })
    };

    // Each file's staged path and the bytes it is staged with: a manifest's as staged, read
    // above; every other file's its object's, read when it is written.
    let mut files: Vec<(PathBuf, [u8; 32], Option<Vec<u8>>)> = Vec::with_capacity(tree.len());
    for (path, digest) in tree {
        let path = PathBuf::from(path);
        let relative = placed(&path)?;
        match manifests.get(&path) {
            Some(bytes) => {
                let staged = placement
                    .manifest(&path, bytes, stage_root)
                    .unwrap_or_else(|| bytes.clone());
                let digest: [u8; 32] = sha2::Sha256::digest(&staged).into();
                files.push((relative, digest, Some(staged)));
            }
            None => files.push((relative, *digest, None)),
        }
    }

    // Each changed file on a thread of its own among a few: on a network file system every read
    // and write is a round trip, which the threads overlap.
    let staged = service::fork_join(
        &files,
        |(relative, digest, bytes)| -> io::Result<StagedFile> {
            let destination = stage_root.join(relative);
            let recorded = held
                .as_ref()
                .and_then(|held| held.files.get(relative))
                .filter(|file| file.digest == *digest);
            if let Some(file) = recorded
                && staged_stat(&destination) == Some(file.stat)
            {
                return Ok(file.clone());
            }
            let bytes = match bytes {
                Some(bytes) => bytes.clone(),
                None => builder::package::copy::object(digest).map_err(io::Error::other)?,
            };
            // A file of the same bytes, as the first staging after the record was lost finds it,
            // keeps its modification time.
            let unchanged = fs::read(&destination)
                .ok()
                .is_some_and(|held| held == bytes);
            if !unchanged {
                if let Some(parent) = destination.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&destination, &bytes)?;
            }
            let stat = staged_stat(&destination).ok_or_else(|| {
                io::Error::other(format!("{} was not written", destination.display()))
            })?;
            Ok(StagedFile {
                digest: *digest,
                stat,
            })
        },
    )
    .into_iter()
    .collect::<io::Result<Vec<StagedFile>>>()?;
    let staged = Staged {
        files: files
            .into_iter()
            .map(|(relative, ..)| relative)
            .zip(staged)
            .collect(),
    };

    let stage_pkg = stage_root.join(placed(&package.join("Cargo.toml"))?);
    let stage_pkg = stage_pkg.parent().unwrap_or(stage_root).to_path_buf();
    match held {
        Some(held) => {
            for relative in held.files.keys() {
                if !staged.files.contains_key(relative) {
                    let _ = fs::remove_file(stage_root.join(relative));
                }
            }
        }
        None => prune_staging(stage_root, &stage_pkg, &staged)?,
    }

    // The record is written last and renamed into place: a build that ends before it leaves the
    // record of the files the root held before, which a later staging compares and rewrites.
    let written = stage_root.join(format!("{STAGED}.{}", std::process::id()));
    fs::write(
        &written,
        serde_json::to_vec(&staged).map_err(io::Error::other)?,
    )?;
    fs::rename(&written, &record)?;
    Ok(stage_pkg)
}

/// Removes every file of `stage_root` that `staged` does not hold, but the Cargo-generated
/// `Cargo.lock` of the root package `stage_pkg` and the record itself, then every directory left
/// empty: what the first staging of a root, with no record of what it holds, prunes by a walk.
fn prune_staging(stage_root: &Path, stage_pkg: &Path, staged: &Staged) -> io::Result<()> {
    if !stage_root.is_dir() {
        return Ok(());
    }
    let mut prune = vec![stage_root.to_path_buf()];
    let mut dirs = Vec::new();
    while let Some(dir) = prune.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(path.clone());
                prune.push(path);
            } else if kind.is_file() {
                let rel = path.strip_prefix(stage_root).unwrap_or(&path);
                let is_lockfile =
                    path.parent() == Some(stage_pkg) && entry.file_name() == "Cargo.lock";
                let is_record = path.parent() == Some(stage_root)
                    && entry
                        .file_name()
                        .to_str()
                        .is_some_and(|name| name.starts_with(STAGED));
                if !is_lockfile && !is_record && !staged.files.contains_key(rel) {
                    let _ = fs::remove_file(&path);
                }
            }
        }
    }
    for dir in dirs.into_iter().rev() {
        let _ = fs::remove_dir(&dir);
    }
    Ok(())
}

/// The modules this process built or installed, each by the module it is of: the directory and
/// the digest of its source ([`proto::config::Package::module`]). The kernel sources a package
/// records are no part of its module, which never reads them, so packages of one module and other
/// kernel sources share one module.
///
/// A module stays here while anything else holds it (a generation's schedulers, handlers and
/// runtimes, a preparation, a comparison), so every holder of one source shares one compiled
/// module; once nothing else does, [`release_unused_modules`] drops it at the next generation
/// boundary, and a later request reads it again from the host's sealed module cache. Without
/// that release the process would keep the compiled code and the registration instance of every
/// module any generation ever served.
static MODULES: OnceLock<Mutex<HashMap<(String, String), Module>>> = OnceLock::new();

/// Drops every module of [`MODULES`] that nothing beside the map holds any more
/// (`registry::Module::holders`), and returns how many it dropped: called at a generation
/// boundary (a commit, a rollback, or a discarded preparation), once the superseded generation
/// released its handles.
pub(crate) fn release_unused_modules() -> usize {
    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    let before = modules.len();

    // The map's own handle is the one left when no generation holds the module.
    modules.retain(|_, module| module.holders() > 1);
    before - modules.len()
}

/// Returns the deduplicated `(package, kernel_dir)` pairs for the tree's built-in module and
/// every module currently cached in [`MODULES`], replacing `registry`'s global `BUILT` table.
pub(super) fn kernel_directories() -> Vec<(String, PathBuf)> {
    let mut dirs = Vec::new();
    let mut push_unique = |entries: &[(String, PathBuf)]| {
        for entry in entries {
            if !dirs.contains(entry) {
                dirs.push(entry.clone());
            }
        }
    };
    match registry::tree_builtins() {
        Ok(builtins) => push_unique(builtins.kernel_directories()),
        Err(error) => tracing::warn!(%error, "the tree's built-in packages did not build"),
    }
    let modules = lock(MODULES.get_or_init(Mutex::default));
    for module in modules.values() {
        push_unique(module.kernel_directories());
    }
    dirs
}

/// The key `package`'s module is kept under in [`MODULES`].
fn kept(package: &proto::config::Package) -> (String, String) {
    let (directory, digest) = package.module();
    (directory.to_owned(), digest.to_owned())
}

/// Installs precompiled `.wasm` bytecode for `package`, of the device slice `slice` its build
/// recorded (`registry::Module::slice`), into both the in-process module cache and the
/// digest-keyed on-disk `.wasm` cache, avoiding redundant `cargo build` invocations on sibling
/// replicas and peer nodes.
///
/// # Errors
///
/// Fails if the wasm bytecode does not compile or link.
fn install_wasm(
    package: &proto::config::Package,
    bytes: &[u8],
    slice: Option<&str>,
) -> weights::Result<Module> {
    {
        let modules = lock(MODULES.get_or_init(Mutex::default));
        if let Some(module) = modules.get(&kept(package)) {
            return Ok(module.clone());
        }
    }
    let module = match service::cache_directory() {
        Ok(cache_root) => service::logging::timed("wasm", || {
            Module::cached(bytes, &cache_root.join("packages"))
        })
        .map_err(refused)?,
        Err(_) => Module::new(bytes).map_err(refused)?,
    };
    let module = match slice {
        Some(slice) => module.with_slice(slice),
        None => module,
    };
    if let Ok(cache_root) = service::cache_directory()
        && let Some(path) = cached_wasm_path(&cache_root.join("packages"), &package.digest)
    {
        keep(&path, &module);
    }
    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    modules.insert(kept(package), module.clone());
    Ok(module)
}

/// A module as one process hands it to another, which installs it rather than building it
/// ([`installed`]): its `.wasm` bytes and the digest of its device slice
/// (`registry::Module::slice`), `None` when its build recorded none.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Built {
    #[serde(with = "serde_bytes")]
    pub wasm: Vec<u8>,
    pub slice: Option<String>,
}

impl Built {
    /// `module` as a process hands it on.
    pub fn of(module: &Module) -> Self {
        Self {
            wasm: module.bytes().to_vec(),
            slice: module.slice().map(str::to_owned),
        }
    }
}

impl From<proto::request::wire::BuiltModule> for Built {
    fn from(built: proto::request::wire::BuiltModule) -> Self {
        Self {
            wasm: built.wasm,
            slice: built.slice,
        }
    }
}

impl From<Built> for proto::request::wire::BuiltModule {
    fn from(built: Built) -> Self {
        Self {
            wasm: built.wasm,
            slice: built.slice,
        }
    }
}

/// The module of `package`: the one `built` hands over, or the one this process builds or holds
/// ([`module`]) when none is handed over.
///
/// A module handed over with its bytes (an engine interface before `proto::MODULES_BY_DIGEST`)
/// is installed from them ([`install_wasm`]). One handed over by its digest alone is the module
/// another engine built of `package`: it is loaded from this host's sealed module cache, or built
/// from this node's copy of the source, which the digest names; a node that holds neither refuses
/// it rather than build whatever `package`'s directory holds on this host.
///
/// # Errors
///
/// A crate that does not build, a module that does not compile, or a module handed over by a
/// digest this node holds neither the module nor the source of.
pub(crate) fn installed(
    package: &proto::config::Package,
    built: Option<&Built>,
) -> weights::Result<Module> {
    match built {
        Some(built) if !built.wasm.is_empty() => {
            install_wasm(package, &built.wasm, built.slice.as_deref())
        }
        Some(_) if !held(package)? => Err(refused(format!(
            "this node holds neither the module of the source of digest {} nor that source's copy",
            package.digest
        ))),
        _ => module(package),
    }
}

/// Whether this process or host holds `package`'s module, or this node the copy of the source it
/// is built from: what a module handed over by its digest is loaded or built from.
///
/// # Errors
///
/// The cache directory is not stated, or the copy's tree cannot be read.
fn held(package: &proto::config::Package) -> weights::Result<bool> {
    if lock(MODULES.get_or_init(Mutex::default)).contains_key(&kept(package)) {
        return Ok(true);
    }
    let cache = service::cache_directory()
        .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?
        .join("packages");
    if cached_wasm_path(&cache, &package.digest).is_some_and(|path| sealed_wasm(&path).is_some()) {
        return Ok(true);
    }
    let manifest = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    let tree = builder::package::copy::tree(&package.digest).map_err(|unread| {
        refused(format!(
            "this node's copy of the source of digest {} does not read: {unread:#}",
            package.digest
        ))
    })?;
    Ok(tree.is_some_and(|tree| tree.contains_key(&manifest)))
}

/// The key of `package`'s build lock, staging root and Cargo target directory: the SHA-256, as
/// 32 hexadecimal digits, of where the build reads its source (this node's copy of it or the
/// package's directory), the source roots of its dependencies (the outermost of their
/// directories, [`source_roots`]) and whether the root crate lies inside one of them, read from
/// the copy when the node holds one and else from the directory. A copy's directories
/// are named as they are staged ([`place::Placement`]): by the crates they hold, not the checkout
/// the leader read them from, since staging writes every file whose bytes changed and keeps the
/// modification time of every other, so Cargo judges every unit of the staged tree by the copy it
/// was staged from. Copies of the same crates from any checkout then share a key and every
/// unchanged unit; a build from a directory, which is not staged, keeps the key of its checkout,
/// as below.
///
/// The root crate's own package name is intentionally excluded so deployments with different
/// `[package] name` values on the same SDK/dependency crates reuse the already-compiled dependency
/// units (`hlse`, `schedules`, `hlse-core`, `serde`, etc.) instead of cold-recompiling dozens of
/// crates per deployment name. Every package directory whose root crate builds on one checkout of
/// its dependencies shares their key, so a live operator's candidates compile the dependencies
/// once and each candidate after the first compiles its root crate alone: the build removes the
/// root crate's units before it compiles ([`registry::clean_root`]), as a unit another directory's
/// root crate left passes for this one's. Two checkouts built from their directories never share a
/// key: Cargo names a path package's units by its path relative to its workspace's root and judges
/// them fresh by the modification times of the files their dep-info lists, so a target directory
/// two checkouts shared would serve units of one as the other's.
///
/// The key names the dependencies' source roots, not each dependency package: a deployment that
/// gains or drops a package of a workspace it already depends on (a probe or kernel package of
/// the repository) keeps its target directory, so Cargo compiles the added crates and the units
/// whose features change, not every dependency again. A package outside every root it reached
/// before (one written next to the deployment) is a root of its own and a new key. Builds of one
/// key run one at a time under its build lock ([`lock_package_build`]), so two dependency sets of
/// one target directory never invalidate each other's units mid-build. The built-in packages,
/// whose root crate lies inside the repository's workspace, and a deployment's package, whose root
/// crate lies outside it, keep distinct keys and compile concurrently under locks of their own.
fn package_key(package: &proto::config::Package) -> String {
    let directory = Path::new(&package.directory);
    let manifest = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    let copy = builder::package::copy::tree(&package.digest)
        .ok()
        .flatten()
        .filter(|tree| tree.contains_key(&manifest));
    match copy {
        // The copy holds every manifest the build reads by its path on the host that read the
        // source, which its staging root places by what it holds ([`resolve_source_dir`]).
        Some(tree) => {
            let read = |path: &Path| {
                let digest = tree.get(path.to_str()?)?;
                builder::package::copy::object(digest).ok()
            };
            let files: Vec<PathBuf> = tree.keys().map(PathBuf::from).collect();
            let manifests = files
                .iter()
                .filter(|path| path.file_name().is_some_and(|name| name == "Cargo.toml"))
                .filter_map(|path| Some((path.clone(), read(path)?)))
                .collect();
            let placement = place::Placement::of(&files, &manifests);
            build_key("copy", directory, read, place::normalize, |root| {
                placement
                    .directory(root)
                    .unwrap_or_else(|| root.to_path_buf())
            })
        }
        None => build_key(
            "directory",
            directory,
            |path| fs::read(path).ok(),
            |path| {
                path.canonicalize()
                    .unwrap_or_else(|_| place::normalize(path))
            },
            Path::to_path_buf,
        ),
    }
}

/// The key of a build ([`package_key`]) that reads its source from `source` (`copy` or
/// `directory`), of the root crate in `directory`, its manifests read by `read`, its
/// directories placed by `place` ([`dependency_roots`]) and each named in the key by `named`.
fn build_key(
    source: &str,
    directory: &Path,
    read: impl Fn(&Path) -> Option<Vec<u8>>,
    place: impl Fn(&Path) -> PathBuf,
    named: impl Fn(&Path) -> PathBuf,
) -> String {
    use sha2::Digest as _;

    // Each field ends in a zero byte, which no path holds. Excluding the root crate's name allows
    // distinct deployment packages sharing the same dependency roots to reuse compiled dependency
    // units while `registry::clean_root` keeps the root crate's own units isolated.
    let mut hash = sha2::Sha256::new();
    hash.update(source.as_bytes());
    hash.update([0]);
    let placed = place(directory);
    let roots = source_roots(&dependency_roots(directory, read, &place));
    for root in roots
        .iter()
        .map(|root| named(root))
        .collect::<BTreeSet<PathBuf>>()
    {
        hash.update(root.as_os_str().as_encoded_bytes());
        hash.update([0]);
    }
    // The root crate inside a dependency's workspace (the built-in packages) and one outside every
    // root (a deployment's package) build in target directories of their own.
    let inside = roots.iter().any(|root| placed.starts_with(root));
    hash.update([u8::from(inside)]);
    hash.finalize()[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// The source roots of the dependency directories `roots` ([`dependency_roots`]): those that lie
/// inside no other of them. A workspace's root is among the directories of every package it
/// holds, so the packages of one workspace come down to its root, and a package of no workspace
/// to its own directory.
fn source_roots(roots: &BTreeSet<PathBuf>) -> BTreeSet<PathBuf> {
    roots
        .iter()
        .filter(|root| {
            !roots
                .iter()
                .any(|other| other != *root && root.starts_with(other))
        })
        .cloned()
        .collect()
}

/// The source directories of the dependencies a build of the root package in `directory`
/// resolves: every path package it reaches through `path` dependencies (normal, development,
/// build and target-specific ones, and those its workspace states or patches), transitively, and
/// the workspace root of each, the nearest directory at or above a package whose manifest states
/// a `[workspace]`; but not the root package's own directory, which is the root's workspace root
/// too when the root states its own workspace. Each is placed by `place` (canonical on the file
/// system, lexically normal in a copy); `read` reads a manifest by its path and yields nothing
/// for one that is not there.
fn dependency_roots(
    directory: &Path,
    read: impl Fn(&Path) -> Option<Vec<u8>>,
    place: impl Fn(&Path) -> PathBuf,
) -> BTreeSet<PathBuf> {
    let manifest = |directory: &Path| -> Option<toml::Table> {
        let bytes = read(&directory.join("Cargo.toml"))?;
        String::from_utf8(bytes).ok()?.parse().ok()
    };

    let root = place(directory);
    let mut roots = BTreeSet::new();
    let mut pending = vec![root.clone()];
    while let Some(package) = pending.pop() {
        if !roots.insert(package.clone()) {
            continue;
        }
        let Some(table) = manifest(&package) else {
            continue;
        };
        pending.extend(
            path_dependencies(&table)
                .into_iter()
                .map(|path| place(&package.join(path))),
        );

        // The workspace a package belongs to states the dependencies it inherits and patches.
        let workspace = package.ancestors().find_map(|ancestor| {
            let table = manifest(ancestor)?;
            table
                .contains_key("workspace")
                .then(|| (ancestor.to_path_buf(), table))
        });
        if let Some((workspace, table)) = workspace {
            pending.extend(
                path_dependencies(&table)
                    .into_iter()
                    .map(|path| place(&workspace.join(path))),
            );
            pending.push(workspace);
        }
    }
    roots.remove(&root);
    roots
}

/// The `path` of every dependency a manifest `table` states, relative to its directory: under
/// `[dependencies]`, `[dev-dependencies]`, `[build-dependencies]`, each `[target.*]` table of
/// them, `[workspace.dependencies]` and each `[patch.*]`.
fn path_dependencies(table: &toml::Table) -> Vec<PathBuf> {
    const KINDS: [&str; 3] = ["dependencies", "dev-dependencies", "build-dependencies"];

    let mut lists: Vec<&toml::Value> = KINDS.iter().filter_map(|kind| table.get(*kind)).collect();
    if let Some(targets) = table.get("target").and_then(toml::Value::as_table) {
        for target in targets.values() {
            lists.extend(KINDS.iter().filter_map(|kind| target.get(*kind)));
        }
    }
    if let Some(workspace) = table.get("workspace") {
        lists.extend(workspace.get("dependencies"));
    }
    if let Some(patches) = table.get("patch").and_then(toml::Value::as_table) {
        lists.extend(patches.values());
    }

    lists
        .into_iter()
        .filter_map(toml::Value::as_table)
        .flat_map(toml::Table::values)
        .filter_map(|dependency| dependency.get("path")?.as_str())
        .map(PathBuf::from)
        .collect()
}

/// Acquires the cross-process build lock for the package identified by `key` under `cache`.
fn lock_package_build(cache: &Path, key: &str) -> weights::Result<fs::File> {
    let locks = cache.join("locks");
    fs::create_dir_all(&locks).map_err(|source| cache_io(&locks, source))?;
    let lock_path = locks.join(format!("{key}.build.lock"));
    let lock_file = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|source| cache_io(&lock_path, source))?;
    lock_file
        .lock()
        .map_err(|source| cache_io(&lock_path, source))?;
    Ok(lock_file)
}

/// The directory `package`'s module builds in, under the package's build lock: this node's copy
/// of its source staged into the package's staging root ([`sync_staging`]), which keeps Cargo's
/// incremental build of what did not change, or the package's directory when the node holds no
/// copy of it.
///
/// A node's copy is built from only as the daemon that wrote it sealed it: its tree verified
/// under the daemon's key (`builder::package::copy::tree`) and every object staged checked
/// against its name, so a copy no daemon wrote, or one changed since, fails the build.
fn resolve_source_dir(
    package: &proto::config::Package,
    cache: &Path,
    key: &str,
) -> weights::Result<PathBuf> {
    let pkg_dir = Path::new(&package.directory);
    let tree = builder::package::copy::tree(&package.digest).map_err(|unread| {
        refused(format!(
            "this node's copy of the source of digest {} does not read: {unread:#}",
            package.digest
        ))
    })?;
    let copied = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    match tree {
        Some(tree) if tree.contains_key(&copied) => {
            let stage_root = cache.join("staging").join(key);
            sync_staging(&tree, &stage_root, pkg_dir)
                .map_err(|source| cache_io(&stage_root, source))
        }
        // A host that holds no copy builds from the directory itself, as the leader of a
        // deployment of one node may.
        _ => Ok(pkg_dir.to_path_buf()),
    }
}

/// Updates the in-process cached [`Module`] for `package` with its computed device slice `digest`.
fn record_slice(package: &proto::config::Package, digest: &str) {
    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    let key = kept(package);
    if let Some(existing) = modules.get(&key) {
        let updated = existing.clone().with_slice(digest);
        modules.insert(key, updated);
    }
}

/// Loads a sealed `.wasm` artifact from `path`, attaches any sealed device slice beside it, and
/// inserts the resulting [`Module`] into [`MODULES`].
fn load_cached_wasm(
    package: &proto::config::Package,
    path: &Path,
    cache: &Path,
) -> weights::Result<Option<Module>> {
    let Some(bytes) = sealed_wasm(path) else {
        return Ok(None);
    };
    let module = recorded(
        service::logging::timed("wasm", || Module::cached(&bytes, cache)).map_err(refused)?,
        path,
    );
    lock(MODULES.get_or_init(Mutex::default)).insert(kept(package), module.clone());
    Ok(Some(module))
}

/// The module built from the root package `package`, a deployment's or the built-in packages',
/// compiled once per process for each digest of its source, so an edit in the same directory
/// builds and loads again. A generation's built-in packages' module and its deployment's module
/// are both built here from its configuration, so a registry layers the two of one generation.
///
/// Compiled `.wasm` binaries are cached by source digest under `$XDG_CACHE_HOME/hlse/packages/wasm/`,
/// and their machine code beside them (`registry::Module::cached`), so a new process neither
/// builds nor compiles a module an earlier one loaded. A module built here is built with its
/// device slice (`registry::Module::slice`), at once, and the slice's digest is kept beside the
/// cached `.wasm`. Each package builds under the lock, staging root and Cargo target directory of
/// its dependencies' checkout ([`package_key`]), its root crate's units
/// removed first, so `builtins` and a deployment package build concurrently, the candidates of
/// one checkout compile its dependencies once, and no two checkouts share a build.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn module(package: &proto::config::Package) -> weights::Result<Module> {
    {
        let modules = lock(MODULES.get_or_init(Mutex::default));
        if let Some(module) = modules.get(&kept(package)) {
            return Ok(module.clone());
        }
    }

    let cache = service::cache_directory()
        .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?
        .join("packages");
    let wasm_cache = cached_wasm_path(&cache, &package.digest);

    // Fast path: reuse a previously compiled `.wasm` artifact for this exact source digest
    // without invoking Cargo or contending on the build lock.
    if let Some(path) = &wasm_cache
        && let Some(module) = load_cached_wasm(package, path, &cache)?
    {
        return Ok(module);
    }

    // Serialize Cargo builds of the same package across processes while allowing distinct
    // packages (`builtins` and a deployment root crate) to compile in parallel.
    fs::create_dir_all(&cache).map_err(|source| cache_io(&cache, source))?;
    let key = package_key(package);
    let lock_file = lock_package_build(&cache, &key)?;

    // A thread of this process that called while another built waited on the lock above: the
    // module the other kept in `MODULES` before it released the lock is this call's, so the
    // process builds a package once, however many of its threads ask for it at once.
    {
        let modules = lock(MODULES.get_or_init(Mutex::default));
        if let Some(module) = modules.get(&kept(package)) {
            return Ok(module.clone());
        }
    }

    if let Some(path) = &wasm_cache
        && let Some(module) = load_cached_wasm(package, path, &cache)?
    {
        return Ok(module);
    }

    // The module and its device slice build at once from the same sources: every generation's
    // numerics and every program update's comparison need the slice of a module built here, and
    // building it beside the module costs no time beyond the module's own build.
    let directory = service::logging::timed("stage", || resolve_source_dir(package, &cache, &key))?;
    let target = cache.join("targets").join(&key);
    service::logging::timed("clean", || registry::clean_root(&directory, &target))
        .map_err(refused)?;
    let mut module =
        service::logging::timed("build", || Module::build(&directory, &target, &cache))
            .map_err(refused)?;
    if let Some(path) = &wasm_cache {
        module = recorded(module, path);
        keep(path, &module);
    }

    // Kept before the lock is released, so a thread of this process waiting on it finds the
    // module rather than building it again.
    lock(MODULES.get_or_init(Mutex::default)).insert(kept(package), module.clone());
    drop(lock_file);
    Ok(module)
}

/// The kernel sources of `builtins` and `package`, the packages a generation's modules are built
/// from: each path package's kernel sources as either records them, each file's text read by its
/// digest from this host's kernel sources (`service::kernel_source`), where the daemon that read
/// the package kept it, or taken from `kept`, the sources a generation already holds, for a file
/// of the same digest.
///
/// # Errors
///
/// A path package whose kernel sources the two record otherwise, or a file this host does not
/// hold or holds of another digest.
pub(crate) fn sources(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
    kept: Option<&ops::compute::Sources>,
) -> weights::Result<ops::compute::Sources> {
    let mut kernels = builtins.kernels.clone();
    for (name, files) in package
        .map(|package| &package.kernels)
        .into_iter()
        .flatten()
    {
        match kernels.get(name) {
            Some(held) if held != files => {
                return Err(refused(format!(
                    "the path package {name} holds other kernel sources in the deployment's \
                     package than in the built-in packages"
                )));
            }
            Some(_) => {}
            None => {
                kernels.insert(name.clone(), files.clone());
            }
        }
    }
    ops::compute::Sources::read(&kernels, kept, |digest| {
        fs::read(service::kernel_source(digest)?)
    })
    .map_err(refused)
}

/// The paths `package`'s module registers kernels at (the interface `Kernel`), its `main`
/// having run in an instance over no checkpoint; none for no package. An update to another
/// package changes the functions at every path its module registers.
///
/// # Errors
///
/// A crate that does not build, or a module whose `main` fails.
pub(crate) fn kernels(
    package: Option<&proto::config::Package>,
) -> weights::Result<BTreeSet<String>> {
    let Some(package) = package else {
        return Ok(BTreeSet::new());
    };
    let module = module(package)?;
    let table = module.registrations(Budget::MODEL).map_err(refused)?;
    Ok(table
        .all("Kernel")
        .map(|(path, _)| path.to_owned())
        .collect())
}

/// The digest of the device slice of `package`'s module (`registry::Module::slice`): the empty
/// digest for no package, which computes nothing on the devices. Built on demand and persisted
/// beside the cached `.wasm` artifact when not already recorded in memory or on disk.
///
/// It loads the module first ([`module`]), so for a package named by its source digest one call
/// leaves the host holding both under that digest, as an engine's start loads them: any later
/// process's load of the package, an engine's start among them, builds nothing.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub fn slice(package: Option<&proto::config::Package>) -> weights::Result<Option<String>> {
    let Some(package) = package else {
        return Ok(Some(String::new()));
    };
    let loaded = module(package)?;
    if let Some(slice) = loaded.slice() {
        return Ok(Some(slice.to_owned()));
    }

    let cache = service::cache_directory()
        .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?
        .join("packages");
    let wasm_cache = cached_wasm_path(&cache, &package.digest);
    if let Some(digest) = wasm_cache.as_deref().and_then(sealed_slice) {
        record_slice(package, &digest);
        return Ok(Some(digest));
    }

    let key = package_key(package);
    let lock_file = lock_package_build(&cache, &key)?;
    if let Some(digest) = wasm_cache.as_deref().and_then(sealed_slice) {
        record_slice(package, &digest);
        return Ok(Some(digest));
    }

    let directory = resolve_source_dir(package, &cache, &key)?;
    let target = cache.join("targets").join(&key);
    registry::clean_root(&directory, &target).map_err(refused)?;
    let digest =
        service::logging::timed("slice", || Module::build_slice(&directory, &target, &cache))
            .map_err(refused)?;
    if let Some(path) = &wasm_cache
        && let Err(error) =
            builder::seal::write_file(&slice_path(path), digest.as_bytes(), &slice_context(path))
    {
        tracing::warn!(
            path = %slice_path(path).display(),
            %error,
            "failed to persist sealed device slice"
        );
    }
    drop(lock_file);
    record_slice(package, &digest);
    Ok(Some(digest))
}

/// The device slices of the modules of `builtins` and of `package` ([`slice`]), `None` for no
/// package: the device code of a generation of them, of which its numerics are computed
/// ([`numerics`]).
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn slices(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
) -> weights::Result<(String, Option<String>)> {
    let sliced = |package: &proto::config::Package| {
        slice(Some(package))?
            .ok_or_else(|| refused(format!("{} has no device slice", package.directory)))
    };
    let deployed = package.map(sliced).transpose()?;
    Ok((sliced(builtins)?, deployed))
}

/// The numerics a generation of the packages `builtins` and `package`, whose modules' device
/// slices are `slices` ([`slices`]), computes with on this process's devices: their device
/// slices, the kernel sources they record, the build the process compiles its kernels for
/// ([`kernels::build`]), and the weights digest of a separate drafter checkpoint (`drafter`) when
/// one is active.
pub(crate) fn numerics(
    (builtins, package): (&proto::config::Package, Option<&proto::config::Package>),
    (built, deployed): &(String, Option<String>),
    drafter: Option<&storage::Key>,
) -> crate::batch::Numerics {
    let deployment = package
        .zip(deployed.as_deref())
        .map(|(package, slice)| (slice, &package.kernels));
    crate::batch::Numerics::with_drafter(
        &kernels::build(),
        (built, &builtins.kernels),
        deployment,
        drafter,
    )
}

/// Whether the device slices of `target` (the built-in packages and the deployment's) match
/// `serving`'s ([`slice`]). Callers deciding whether an update is host-only must also compare
/// kernel sources and device probe attachments (`crate::probes::device`).
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn computes_alike(
    serving: (&proto::config::Package, Option<&proto::config::Package>),
    target: (&proto::config::Package, Option<&proto::config::Package>),
) -> weights::Result<bool> {
    let alike = |serving: Option<&proto::config::Package>,
                 target: Option<&proto::config::Package>|
     -> weights::Result<bool> {
        match (serving, target) {
            (None, None) => return Ok(true),
            // Identical non-empty source digests necessarily compile to identical device slices.
            (Some(s), Some(t)) if !s.digest.is_empty() && s.digest == t.digest => {
                return Ok(true);
            }
            _ => {}
        }
        let serving = slice(serving)?;
        Ok(serving.is_some() && serving == slice(target)?)
    };
    Ok(alike(Some(serving.0), Some(target.0))? && alike(serving.1, target.1)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the files `files` (path relative to `root`, text) under `root`.
    fn write_tree(root: &Path, files: &[(&str, &str)]) {
        for (path, text) in files {
            let path = root.join(path);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, text).unwrap();
        }
    }

    /// The package of the root crate in `directory`, read from the directory itself.
    fn package_in(directory: &Path) -> proto::config::Package {
        proto::config::Package {
            directory: directory.to_string_lossy().into_owned(),
            digest: String::new(),
            kernels: proto::config::Kernels::new(),
        }
    }

    /// A checkout of an SDK in `root`: the crate `hlse` in `sdk`, which depends by path on
    /// the macros crate in `macros`.
    fn sdk_checkout(root: &Path) {
        write_tree(
            root,
            &[
                (
                    "sdk/Cargo.toml",
                    "[package]\nname = 'hlse'\n[dependencies]\nmacros = { path = '../macros' }\n",
                ),
                ("sdk/src/lib.rs", ""),
                ("macros/Cargo.toml", "[package]\nname = 'macros'\n"),
                ("macros/src/lib.rs", ""),
            ],
        );
    }

    /// A deployment's package in `directory`, a crate of its own workspace named `deployment`,
    /// that depends on the SDK crate in `sdk` by its absolute path.
    fn candidate(directory: &Path, sdk: &Path) -> proto::config::Package {
        let manifest = format!(
            "[package]\nname = 'deployment'\n[dependencies]\nhlse = {{ path = '{}' }}\n\
             [workspace]\n",
            sdk.display()
        );
        write_tree(
            directory,
            &[("Cargo.toml", &manifest), ("src/main.rs", "fn main() {}\n")],
        );
        package_in(directory)
    }

    /// The package directories of the candidates built on one checkout of their dependencies
    /// share their key, so they share the dependencies' units; two checkouts do not, and an edit
    /// of a checkout's sources or of a candidate's keeps the key.
    #[test]
    fn candidates_on_one_checkout_share_a_key_and_two_checkouts_do_not() {
        let host = tempfile::tempdir().unwrap();
        let first = host.path().join("first");
        let second = host.path().join("second");
        sdk_checkout(&first);
        sdk_checkout(&second);
        let one = candidate(&host.path().join("candidates/one"), &first.join("sdk"));
        let two = candidate(&host.path().join("candidates/two"), &first.join("sdk"));
        let other = candidate(&host.path().join("candidates/other"), &second.join("sdk"));

        let key = package_key(&one);
        assert_eq!(key, package_key(&two));
        assert_ne!(key, package_key(&other));

        write_tree(
            host.path(),
            &[
                ("candidates/one/src/main.rs", "fn main() { hlse::run(); }\n"),
                ("first/macros/src/lib.rs", "pub fn edited() {}\n"),
            ],
        );
        assert_eq!(key, package_key(&one));
    }

    /// A checkout of a repository workspace in `root`: the SDK crate `hlse` in `sdk`, its
    /// macros crate, a probe package and the built-in packages' crate, which depends on the SDK.
    fn workspace_checkout(root: &Path) {
        write_tree(
            root,
            &[
                (
                    "Cargo.toml",
                    "[workspace]\nmembers = ['sdk', 'macros', 'probe', 'builtins']\n",
                ),
                (
                    "sdk/Cargo.toml",
                    "[package]\nname = 'hlse'\n[dependencies]\nmacros = { path = '../macros' }\n",
                ),
                ("sdk/src/lib.rs", ""),
                ("macros/Cargo.toml", "[package]\nname = 'macros'\n"),
                ("macros/src/lib.rs", ""),
                ("probe/Cargo.toml", "[package]\nname = 'probe'\n"),
                ("probe/src/lib.rs", ""),
                (
                    "builtins/Cargo.toml",
                    "[package]\nname = 'builtins'\n[dependencies]\nhlse = { path = '../sdk' }\n",
                ),
                ("builtins/src/main.rs", "fn main() {}\n"),
            ],
        );
    }

    /// A deployment's package in `directory`, a crate of its own workspace, that depends by
    /// absolute path on each crate of `dependencies` (name, directory).
    fn deployment_in(directory: &Path, dependencies: &[(&str, &Path)]) -> proto::config::Package {
        let mut manifest = String::from("[package]\nname = 'deployment'\n[dependencies]\n");
        for (name, path) in dependencies {
            manifest.push_str(&format!("{name} = {{ path = '{}' }}\n", path.display()));
        }
        manifest.push_str("[workspace]\n");
        write_tree(
            directory,
            &[("Cargo.toml", &manifest), ("src/main.rs", "fn main() {}\n")],
        );
        package_in(directory)
    }

    /// A deployment that gains a package of the repository's workspace keeps its key, and so its
    /// target directory; one that gains a package outside every root it reached gets another;
    /// and the built-in packages, whose root crate is a member of the workspace, keep a key
    /// apart from a deployment's on the same dependencies.
    #[test]
    fn a_package_of_a_workspace_the_deployment_reaches_keeps_its_key() {
        let host = tempfile::tempdir().unwrap();
        let repository = host.path().join("repository");
        workspace_checkout(&repository);
        let sdk = repository.join("sdk");
        let probe = repository.join("probe");
        let written = host.path().join("written");
        write_tree(
            &written,
            &[
                ("Cargo.toml", "[package]\nname = 'written'\n[workspace]\n"),
                ("src/lib.rs", ""),
            ],
        );

        let alone = deployment_in(&host.path().join("one"), &[("hlse", &sdk)]);
        let probed = deployment_in(
            &host.path().join("two"),
            &[("hlse", &sdk), ("probe", &probe)],
        );
        let outside = deployment_in(
            &host.path().join("three"),
            &[("hlse", &sdk), ("written", &written)],
        );
        let builtins = package_in(&repository.join("builtins"));

        let key = package_key(&alone);
        assert_eq!(key, package_key(&probed));
        assert_ne!(key, package_key(&outside));
        assert_ne!(key, package_key(&builtins));
    }

    /// The directories of a copy's build are read from the copy's manifests by their paths:
    /// the dependencies the root package's workspace states, those they reach by path, and the
    /// workspace's root, which lies above the root package.
    #[test]
    fn a_copys_build_resolves_its_workspace_and_its_path_dependencies() {
        let manifests: HashMap<PathBuf, &str> = [
            (
                "/tree/Cargo.toml",
                "[workspace]\nmembers = ['pkg']\n[workspace.dependencies]\n\
                 hlse = { path = 'sdk/hlse' }\n",
            ),
            (
                "/tree/pkg/Cargo.toml",
                "[package]\nname = 'p'\n[dependencies]\nhlse = { workspace = true }\n",
            ),
            (
                "/tree/sdk/hlse/Cargo.toml",
                "[package]\nname = 'hlse'\n[target.'cfg(unix)'.dependencies]\n\
                 macros = { path = '../macros' }\n",
            ),
            (
                "/tree/sdk/macros/Cargo.toml",
                "[package]\nname = 'macros'\n",
            ),
        ]
        .into_iter()
        .map(|(path, text)| (PathBuf::from(path), text))
        .collect();

        let roots = dependency_roots(
            Path::new("/tree/pkg"),
            |path| manifests.get(path).map(|text| text.as_bytes().to_vec()),
            place::normalize,
        );
        let expected: BTreeSet<PathBuf> = ["/tree", "/tree/sdk/hlse", "/tree/sdk/macros"]
            .into_iter()
            .map(PathBuf::from)
            .collect();
        assert_eq!(roots, expected);
    }

    /// The build products of `package` in the user's package cache (its target directory, its
    /// staging root and its lock), removed when this is dropped: a case's packages lie in a
    /// temporary directory, so no later build reuses them.
    struct Products(String);

    impl Drop for Products {
        fn drop(&mut self) {
            let cache = service::cache_directory().unwrap().join("packages");
            let _ = fs::remove_dir_all(cache.join("targets").join(&self.0));
            let _ = fs::remove_dir_all(cache.join("staging").join(&self.0));
            let _ = fs::remove_file(cache.join("locks").join(format!("{}.build.lock", self.0)));
        }
    }

    /// A procedural macro crate's source whose `marker!()` places `variant` (nine bytes) in the
    /// custom section `marker` of the module that calls it.
    fn marker_macro(variant: &str) -> String {
        format!(
            "#[proc_macro]\n\
             pub fn marker(_: proc_macro::TokenStream) -> proc_macro::TokenStream {{\n\
             \"#[used] #[unsafe(link_section = \\\"marker\\\")] \
             static MARKER: [u8; 9] = *b\\\"{variant}\\\";\".parse().unwrap()\n\
             }}\n"
        )
    }

    /// The `main.rs` of a root crate that calls `marker!()` and holds `items`: it exports what
    /// the base binds of a module and states this base's interface identity, so its module loads
    /// and slices with no SDK built.
    fn marker_main(items: &str) -> String {
        format!(
            "marker::marker!();\n\
             {items}\n\
             #[used]\n\
             #[unsafe(link_section = \"{}\")]\n\
             static IDENTITY: [u8; 64] = *b\"{}\";\n\
             #[unsafe(no_mangle)]\n\
             extern \"C\" fn hlse_alloc(_len: usize) -> usize {{ 0 }}\n\
             #[unsafe(no_mangle)]\n\
             extern \"C\" fn hlse_free(_pointer: usize, _len: usize) {{}}\n\
             #[unsafe(no_mangle)]\n\
             extern \"C\" fn hlse_invoke(_: u32, _: u32, _: u32, _: u32, _: u32) -> u64 {{ 0 }}\n\
             fn main() {{}}\n",
            hlse::abi::IDENTITY_SECTION,
            hlse::abi::IDENTITY
        )
    }

    /// The manifest of a package named `name`, followed by `rest`.
    fn manifest(name: &str, rest: &str) -> String {
        format!("[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n{rest}")
    }

    /// Whether `module`'s bytes hold `bytes`.
    fn carries(module: &Module, bytes: &[u8]) -> bool {
        module
            .bytes()
            .windows(bytes.len())
            .any(|window| window == bytes)
    }

    /// Two source trees of one layout, whose root crates share a name and differ only in the
    /// procedural macro of a path dependency (two checkouts of the SDK at two revisions), build
    /// two modules, each of its own tree's macro. Cargo names the units of both trees alike and
    /// the second tree's files are older than the first tree's build, so a build of the second
    /// that reused a unit of the first would carry the first tree's macro.
    #[test]
    fn two_source_trees_of_one_layout_build_apart() {
        let trees = tempfile::tempdir().unwrap();

        // A workspace of the root crate `app` and the macro crate `sdk/macros` it depends on.
        let write = |name: &str, variant: &str| {
            let root = trees.path().join(name);
            write_tree(
                &root,
                &[
                    (
                        "Cargo.toml",
                        "[workspace]\nmembers = [\"app\", \"sdk/macros\"]\nresolver = \"3\"\n",
                    ),
                    (
                        "sdk/macros/Cargo.toml",
                        &manifest("marker", "[lib]\nproc-macro = true\n"),
                    ),
                    ("sdk/macros/src/lib.rs", &marker_macro(variant)),
                    (
                        "app/Cargo.toml",
                        &manifest(
                            "two-trees-app",
                            "[dependencies]\nmarker = { path = \"../sdk/macros\" }\n",
                        ),
                    ),
                    ("app/src/main.rs", &marker_main("")),
                ],
            );
            package_in(&root.join("app"))
        };

        // The second tree is written first, so each of its files is older than the first
        // tree's build.
        let second = write("second", "variant-b");
        let first = write("first", "variant-a");
        let _products = [package_key(&first), package_key(&second)].map(Products);

        let built = module(&first).expect("the first tree builds");
        assert!(carries(&built, b"variant-a") && !carries(&built, b"variant-b"));
        let built = module(&second).expect("the second tree builds");
        assert!(
            carries(&built, b"variant-b") && !carries(&built, b"variant-a"),
            "the second tree's module carries its own macro's variant"
        );
    }

    /// Two candidates of a deployment, package directories of one crate name on one checkout of
    /// their dependency, build their own modules, and the second compiles its root crate alone:
    /// every unit of the dependency the first build left is kept as it was. The second
    /// candidate's files are older than the first's build, so a build that took the first's
    /// root crate for the second's would carry the first's module.
    #[test]
    fn candidates_on_one_checkout_compile_only_their_root_crate() {
        let host = tempfile::tempdir().unwrap();
        let macros = host.path().join("checkout/macros");
        write_tree(
            &macros,
            &[
                (
                    "Cargo.toml",
                    &manifest("marker", "[lib]\nproc-macro = true\n[workspace]\n"),
                ),
                ("src/lib.rs", &marker_macro("checkout1")),
            ],
        );
        // Each candidate's directory is named apart from the bytes its module carries, which a
        // path the module records could otherwise hold.
        let write = |name: &str, marker: &str| {
            let directory = host.path().join(name);
            let dependency = format!(
                "[dependencies]\nmarker = {{ path = \"{}\" }}\n[workspace]\n",
                macros.display()
            );
            let section = format!(
                "#[used]\n#[unsafe(link_section = \"candidate\")]\n\
                 static CANDIDATE: [u8; 11] = *b\"{marker}\";\n"
            );
            write_tree(
                &directory,
                &[
                    ("Cargo.toml", &manifest("deployment", &dependency)),
                    ("src/main.rs", &marker_main(&section)),
                ],
            );
            package_in(&directory)
        };
        let second = write("two", "candidate-2");
        let first = write("one", "candidate-1");
        let key = package_key(&first);
        assert_eq!(key, package_key(&second));
        let _products = Products(key.clone());

        // The units of the dependency, a procedural macro built for the host, in the module's
        // and the slice's target directories, each with its modification time.
        let target = service::cache_directory()
            .unwrap()
            .join("packages/targets")
            .join(&key);
        let dependency_units = || {
            let mut units = Vec::new();
            for deps in [
                target.join("release/deps"),
                target.join("slice/release/deps"),
            ] {
                if let Ok(entries) = fs::read_dir(&deps) {
                    for entry in entries.flatten() {
                        let modified = entry.metadata().unwrap().modified().unwrap();
                        units.push((entry.path(), modified));
                    }
                }
            }
            units.sort();
            units
        };

        let built = module(&first).expect("the first candidate builds");
        assert!(carries(&built, b"candidate-1") && carries(&built, b"checkout1"));
        assert_eq!(built.slice(), Some(""));
        let units = dependency_units();
        assert!(!units.is_empty());

        let built = module(&second).expect("the second candidate builds");
        assert!(
            carries(&built, b"candidate-2") && !carries(&built, b"candidate-1"),
            "the second candidate's module is built from its own root crate"
        );
        assert_eq!(units, dependency_units());

        // A third deployment package with a different `[package] name` on the exact same
        // dependency checkout shares the target key and reuses the compiled dependency units.
        let renamed_dir = host.path().join("renamed");
        let dependency = format!(
            "[dependencies]\nmarker = {{ path = \"{}\" }}\n[workspace]\n",
            macros.display()
        );
        let section = "#[used]\n#[unsafe(link_section = \"candidate\")]\n\
                       static CANDIDATE: [u8; 11] = *b\"candidate-3\";\n";
        write_tree(
            &renamed_dir,
            &[
                ("Cargo.toml", &manifest("other-deployment", &dependency)),
                ("src/main.rs", &marker_main(section)),
            ],
        );
        let renamed = package_in(&renamed_dir);
        assert_eq!(key, package_key(&renamed));
        let built = module(&renamed).expect("the renamed deployment builds");
        assert!(carries(&built, b"candidate-3") && carries(&built, b"checkout1"));
        assert_eq!(units, dependency_units());
    }

    /// The process keeps a module only while something holds it: at a generation boundary a
    /// module a generation still holds stays this process's (handed over by its digest alone, it
    /// is that module), and one no generation holds any more is released, so that a node whose
    /// module cache no longer has it holds it nowhere.
    #[test]
    fn a_module_no_generation_holds_is_released_at_a_boundary() {
        use sha2::Digest as _;

        // A digest no other package of the user's cache is of.
        let digest: String = sha2::Sha256::digest(format!(
            "released-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
        let package = proto::config::Package {
            directory: "/nonexistent/deployment".to_owned(),
            digest,
            kernels: proto::config::Kernels::new(),
        };
        let bytes = wat::parse_str(format!(
            r#"(module (@custom "{}" "{}") (func (export "served")))"#,
            hlse::abi::IDENTITY_SECTION,
            hlse::abi::IDENTITY
        ))
        .unwrap();

        // A generation installs the module, and the host's module cache loses its sealed copy:
        // what the process keeps is all that holds it.
        let generation = installed(
            &package,
            Some(&Built {
                wasm: bytes,
                slice: None,
            }),
        )
        .unwrap();
        let named = cached_wasm_path(
            &service::cache_directory().unwrap().join("packages"),
            &package.digest,
        )
        .unwrap();
        for path in [named.clone(), slice_path(&named)] {
            let _ = fs::remove_file(&path);
            let mut record = path.into_os_string();
            record.push(".seal");
            let _ = fs::remove_file(record);
        }
        let by_digest = Built {
            wasm: Vec::new(),
            slice: None,
        };

        // Held by the generation, the module outlives a boundary.
        release_unused_modules();
        let handed = installed(&package, Some(&by_digest)).expect("the generation holds it");
        assert!(handed.same_bytes(&generation));

        // Once the generation released it, the next boundary releases it too: a module handed
        // over by its digest is then refused, the node holding neither it nor its source.
        drop((generation, handed));
        release_unused_modules();
        let refused = installed(&package, Some(&by_digest)).expect_err("nothing holds it");
        assert!(refused.to_string().contains("holds neither"), "{refused}");
    }

    /// The module of a package is the bytes a base process built from its source and sealed
    /// under its digest: bytes and a slice another writer placed under that name are no module of
    /// the package, whose build then runs (and here fails, the package's directory being none),
    /// while the bytes the base kept read back with their slice.
    #[test]
    fn a_wasm_named_by_a_source_digest_is_the_packages_module_only_as_sealed() {
        use sha2::Digest as _;

        // A digest no other package of the user's cache is of.
        let digest: String = sha2::Sha256::digest(format!(
            "{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
        let package = proto::config::Package {
            directory: "/nonexistent/deployment".to_owned(),
            digest,
            kernels: proto::config::Kernels::new(),
        };
        let named = cached_wasm_path(
            &service::cache_directory().unwrap().join("packages"),
            &package.digest,
        )
        .unwrap();
        let module_of = |name: &str| {
            wat::parse_str(format!(
                r#"(module (@custom "hlse_abi" "{}") (func (export "{name}")))"#,
                hlse::abi::IDENTITY
            ))
            .unwrap()
        };

        fs::create_dir_all(named.parent().unwrap()).unwrap();
        fs::write(&named, module_of("planted")).unwrap();
        fs::write(slice_path(&named), "planted-slice").unwrap();
        let refused = module(&package).expect_err("the planted bytes are no module of it");
        assert!(
            refused.to_string().contains("/nonexistent/deployment"),
            "{refused}"
        );

        let kept = Module::new(&module_of("kept"))
            .unwrap()
            .with_slice("kept-slice");
        keep(&named, &kept);
        let loaded = module(&package).expect("the kept bytes are the package's module");
        assert!(loaded.same_bytes(&kept));
        assert_eq!(loaded.slice(), Some("kept-slice"));

        for path in [named.clone(), slice_path(&named)] {
            let _ = fs::remove_file(&path);
            let mut record = path.into_os_string();
            record.push(".seal");
            let _ = fs::remove_file(record);
        }
    }

    /// A module handed over by its digest alone is the one this host's module cache holds sealed
    /// under that digest, with the device slice its build recorded there.
    #[test]
    fn a_module_handed_by_its_digest_loads_from_the_hosts_sealed_cache() {
        use sha2::Digest as _;

        // A digest no other package of the user's cache is of.
        let digest: String = sha2::Sha256::digest(format!(
            "handed-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ))
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
        let package = proto::config::Package {
            directory: "/nonexistent/deployment".to_owned(),
            digest,
            kernels: proto::config::Kernels::new(),
        };
        let named = cached_wasm_path(
            &service::cache_directory().unwrap().join("packages"),
            &package.digest,
        )
        .unwrap();
        fs::create_dir_all(named.parent().unwrap()).unwrap();

        // The module the building engine kept under the digest.
        let bytes = wat::parse_str(format!(
            r#"(module (@custom "hlse_abi" "{}") (func (export "built")))"#,
            hlse::abi::IDENTITY
        ))
        .unwrap();
        let built = Module::new(&bytes).unwrap().with_slice("built-slice");
        keep(&named, &built);

        let handed = Built {
            wasm: Vec::new(),
            slice: Some("built-slice".to_owned()),
        };
        let loaded = installed(&package, Some(&handed)).expect("the host's cache holds it");
        assert!(loaded.same_bytes(&built));
        assert_eq!(loaded.slice(), Some("built-slice"));

        for path in [named.clone(), slice_path(&named)] {
            let _ = fs::remove_file(&path);
            let mut record = path.into_os_string();
            record.push(".seal");
            let _ = fs::remove_file(record);
        }
    }

    /// A module handed over by its digest alone, which this node holds neither in its module
    /// cache nor as a copy of its source, is refused: the engine never builds whatever the
    /// package's directory holds on this host in its stead.
    #[test]
    fn a_module_handed_by_a_digest_this_node_lacks_is_refused() {
        let package = proto::config::Package {
            directory: "/nonexistent/deployment".to_owned(),
            digest: "f".repeat(64),
            kernels: proto::config::Kernels::new(),
        };
        let handed = Built {
            wasm: Vec::new(),
            slice: Some("slice".to_owned()),
        };
        let refused = installed(&package, Some(&handed)).expect_err("nothing holds the module");
        assert!(refused.to_string().contains("holds neither"), "{refused}");
    }

    /// A copy of the root package `package` holding `files`, named by their digest: its tree.
    fn copied(package: &str, files: &[(&str, &str)]) -> builder::package::copy::Tree {
        let files: std::collections::BTreeMap<String, Vec<u8>> = files
            .iter()
            .map(|(path, text)| ((*path).to_owned(), text.as_bytes().to_vec()))
            .collect();
        let directory = Path::new(package);
        let (digest, _) = builder::package::digest_of(directory, &files).unwrap();
        builder::package::copy::write(&digest, directory, &files).unwrap();
        builder::package::copy::tree(&digest).unwrap().unwrap()
    }

    /// The files of a root package at `package` that depends by absolute path on the package
    /// `hlse` of the workspace checked out at `checkout`, with the cargo configuration of
    /// the package's parent; `main` and `lib` are the two crates' sources.
    fn checkout_files(
        package: &str,
        checkout: &str,
        main: &str,
        lib: &str,
    ) -> Vec<(String, String)> {
        vec![
            (
                format!("{package}/Cargo.toml"),
                format!(
                    "[package]\nname = \"p\"\n\n[dependencies]\nhlse = {{ path = \"{checkout}/sdk/hlse\" }}\n\n[workspace]\n"
                ),
            ),
            (format!("{package}/src/main.rs"), main.to_owned()),
            (
                format!(
                    "{}/.cargo/config.toml",
                    Path::new(package).parent().unwrap().display()
                ),
                "[build]\n".to_owned(),
            ),
            (
                format!("{checkout}/Cargo.toml"),
                "[workspace]\nmembers = [\"sdk/hlse\"]\n".to_owned(),
            ),
            (
                format!("{checkout}/sdk/hlse/Cargo.toml"),
                "[package]\nname = \"hlse\"\n".to_owned(),
            ),
            (format!("{checkout}/sdk/hlse/src/lib.rs"), lib.to_owned()),
        ]
    }

    /// The package of the root crate at `package`, read as this node's copy of `files`.
    fn copied_package(package: &str, files: &[(String, String)]) -> proto::config::Package {
        let files: std::collections::BTreeMap<String, Vec<u8>> = files
            .iter()
            .map(|(path, text)| (path.clone(), text.as_bytes().to_vec()))
            .collect();
        let directory = Path::new(package);
        let (digest, _) = builder::package::digest_of(directory, &files).unwrap();
        builder::package::copy::write(&digest, directory, &files).unwrap();
        proto::config::Package {
            directory: package.to_owned(),
            digest,
            kernels: proto::config::Kernels::new(),
        }
    }

    /// The directory the staged root package at `staged` names its dependency `hlse` at.
    fn staged_dependency(staged: &Path) -> PathBuf {
        let manifest = fs::read_to_string(staged.join("Cargo.toml")).unwrap();
        let table = manifest.parse::<toml::Table>().unwrap();
        PathBuf::from(table["dependencies"]["hlse"]["path"].as_str().unwrap())
    }

    /// Staging a copy writes only the files whose bytes changed: an unchanged dependency keeps
    /// its modification time for Cargo's incremental build, an edited file is rewritten, and a
    /// file the next copy no longer holds is removed from the root package and from a dependency
    /// alike.
    #[test]
    fn sync_staging_preserves_unchanged_dependencies_and_prunes_removed_root_files() {
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("staging");
        let tree = |files: Vec<(String, String)>| {
            let files: Vec<(&str, &str)> = files
                .iter()
                .map(|(path, text)| (path.as_str(), text.as_str()))
                .collect();
            copied("/work/pkg", &files)
        };

        let mut first = checkout_files(
            "/work/pkg",
            "/ckpt",
            "fn main() { a(); }\n",
            "pub fn a() {}\n",
        );
        first.push(("/work/pkg/src/old.rs".into(), "pub fn old() {}\n".into()));
        first.push((
            "/ckpt/sdk/hlse/src/removed.rs".into(),
            "pub fn gone() {}\n".into(),
        ));
        let pkg_dir = sync_staging(&tree(first), &stage, Path::new("/work/pkg")).unwrap();
        let dependency = staged_dependency(&pkg_dir);
        assert!(dependency.starts_with(&stage));
        let dep_path = dependency.join("src/lib.rs");
        let removed = dependency.join("src/removed.rs");
        assert_eq!(fs::read_to_string(&dep_path).unwrap(), "pub fn a() {}\n");
        // Rewind mtime deterministically so any rewrite immediately jumps forward to `now`
        // without sleeping in the test.
        let prior_mtime = fs::metadata(&dep_path).unwrap().modified().unwrap()
            - std::time::Duration::from_secs(10);
        fs::File::options()
            .write(true)
            .open(&dep_path)
            .unwrap()
            .set_modified(prior_mtime)
            .unwrap();
        let mtime_before = fs::metadata(&dep_path).unwrap().modified().unwrap();

        // The second copy edits only `src/main.rs`, removes `src/old.rs` and
        // `sdk/hlse/src/removed.rs`, and keeps `sdk/hlse/src/lib.rs` identical.
        let second = tree(checkout_files(
            "/work/pkg",
            "/ckpt",
            "fn main() { b(); }\n",
            "pub fn a() {}\n",
        ));
        sync_staging(&second, &stage, Path::new("/work/pkg")).unwrap();
        let mtime_after = fs::metadata(&dep_path).unwrap().modified().unwrap();
        assert_eq!(
            mtime_before, mtime_after,
            "unchanged dependency files must keep their mtime for Cargo incremental builds"
        );
        assert_eq!(
            fs::read_to_string(pkg_dir.join("src/main.rs")).unwrap(),
            "fn main() { b(); }\n"
        );
        assert!(
            !pkg_dir.join("src/old.rs").exists(),
            "removed root package files must be pruned from staging"
        );
        assert!(
            !removed.exists(),
            "removed dependency files must be pruned from staging"
        );

        // A staged file changed behind the record is written again from the copy.
        fs::write(pkg_dir.join("src/main.rs"), "fn main() { planted(); }\n").unwrap();
        sync_staging(&second, &stage, Path::new("/work/pkg")).unwrap();
        assert_eq!(
            fs::read_to_string(pkg_dir.join("src/main.rs")).unwrap(),
            "fn main() { b(); }\n"
        );
    }

    /// The same crates read from another checkout, with the root package read from another
    /// directory, stage every file at the path it was staged at before: an unchanged
    /// dependency keeps its modification time and its staged directory, which the staged root
    /// package names, so Cargo builds again only what changed.
    #[test]
    fn the_same_crates_read_from_another_checkout_stage_at_the_same_paths() {
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("staging");
        let tree = |package: &str, files: Vec<(String, String)>| {
            let files: Vec<(&str, &str)> = files
                .iter()
                .map(|(path, text)| (path.as_str(), text.as_str()))
                .collect();
            copied(package, &files)
        };

        let first = tree(
            "/launch/one/pkg",
            checkout_files(
                "/launch/one/pkg",
                "/trees/first",
                "fn main() { a(); }\n",
                "pub fn a() {}\n",
            ),
        );
        let pkg_dir = sync_staging(&first, &stage, Path::new("/launch/one/pkg")).unwrap();
        let dependency = staged_dependency(&pkg_dir);
        let lib = dependency.join("src/lib.rs");
        let prior_time =
            fs::metadata(&lib).unwrap().modified().unwrap() - std::time::Duration::from_secs(10);
        fs::File::options()
            .write(true)
            .open(&lib)
            .unwrap()
            .set_modified(prior_time)
            .unwrap();
        let lib_time = fs::metadata(&lib).unwrap().modified().unwrap();
        // The parent's configuration is still a parent's of the staged root package, where cargo
        // reads it.
        assert!(
            pkg_dir
                .ancestors()
                .any(|parent| parent.join(".cargo/config.toml").is_file())
        );

        // The same crates from another checkout, the root package from another directory, with
        // an edit of the root package alone.
        let second = tree(
            "/launch/two/pkg",
            checkout_files(
                "/launch/two/pkg",
                "/trees/second",
                "fn main() { b(); }\n",
                "pub fn a() {}\n",
            ),
        );
        let moved = sync_staging(&second, &stage, Path::new("/launch/two/pkg")).unwrap();
        assert_eq!(moved, pkg_dir);
        assert_eq!(staged_dependency(&moved), dependency);
        assert_eq!(
            fs::metadata(&lib).unwrap().modified().unwrap(),
            lib_time,
            "a dependency of the same bytes keeps its modification time"
        );
        assert_eq!(
            fs::read_to_string(moved.join("src/main.rs")).unwrap(),
            "fn main() { b(); }\n"
        );
    }

    /// Copies of the same crates read from two checkouts, each root package read from a
    /// directory of its own and the SDK edited between them, build under one key, so the second
    /// build reuses every unit the edit leaves; the same package built from its directory, which
    /// is not staged, builds under another.
    #[test]
    fn copies_of_the_same_crates_from_two_checkouts_share_a_key() {
        let one = copied_package(
            "/launch/one/pkg",
            &checkout_files(
                "/launch/one/pkg",
                "/trees/first",
                "fn main() {}\n",
                "pub fn a() {}\n",
            ),
        );
        let two = copied_package(
            "/launch/two/pkg",
            &checkout_files(
                "/launch/two/pkg",
                "/trees/second",
                "fn main() {}\n",
                "pub fn b() {}\n",
            ),
        );

        assert_eq!(package_key(&one), package_key(&two));
        assert_ne!(
            package_key(&one),
            package_key(&package_in(Path::new("/launch/one/pkg")))
        );
    }

    /// A copy of a deployment that also depends on a second package of the workspace its SDK
    /// lies in (a probe package of the repository) builds under the key of the copy without it,
    /// and stages the SDK at the same path, whichever of the two comes first: the SDK's files keep
    /// their modification times when the package is added and when it is dropped again, so a
    /// build after either change compiles no unit of the SDK.
    #[test]
    fn a_copy_that_gains_or_drops_a_package_of_its_workspace_keeps_its_key_and_staged_paths() {
        let checkout = "/trees/subsets";
        // A copy states as the workspace's members the packages it holds, as a node's copy does.
        let workspace = |members: &str| {
            (
                format!("{checkout}/Cargo.toml"),
                format!("[workspace]\nmembers = [{members}]\nresolver = \"3\"\n"),
            )
        };
        let sdk = [
            (
                format!("{checkout}/sdk/hlse/Cargo.toml"),
                "[package]\nname = \"hlse\"\n".to_owned(),
            ),
            (
                format!("{checkout}/sdk/hlse/src/lib.rs"),
                "pub fn a() {}\n".to_owned(),
            ),
        ];
        let deployment = |package: &str, probes: bool| {
            let mut dependencies = format!("hlse = {{ path = \"{checkout}/sdk/hlse\" }}\n");
            let members = if probes {
                "\"sdk/hlse\", \"probes\""
            } else {
                "\"sdk/hlse\""
            };
            let mut files = vec![workspace(members)];
            files.extend(sdk.iter().cloned());
            if probes {
                dependencies.push_str(&format!("probes = {{ path = \"{checkout}/probes\" }}\n"));
                files.push((
                    format!("{checkout}/probes/Cargo.toml"),
                    "[package]\nname = \"probes\"\n".to_owned(),
                ));
                files.push((format!("{checkout}/probes/src/lib.rs"), String::new()));
            }
            files.push((
                format!("{package}/Cargo.toml"),
                format!("[package]\nname = \"p\"\n\n[dependencies]\n{dependencies}\n[workspace]\n"),
            ));
            files.push((
                format!("{package}/src/main.rs"),
                "fn main() {}\n".to_owned(),
            ));
            files
        };

        let alone_files = deployment("/launch/alone/pkg", false);
        let probed_files = deployment("/launch/probed/pkg", true);
        let alone = copied_package("/launch/alone/pkg", &alone_files);
        let probed = copied_package("/launch/probed/pkg", &probed_files);
        assert_eq!(package_key(&alone), package_key(&probed));

        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("staging");
        let tree = |package: &str, files: &[(String, String)]| {
            let files: Vec<(&str, &str)> = files
                .iter()
                .map(|(path, text)| (path.as_str(), text.as_str()))
                .collect();
            copied(package, &files)
        };
        let stage_alone = || {
            sync_staging(
                &tree("/launch/alone/pkg", &alone_files),
                &stage,
                Path::new("/launch/alone/pkg"),
            )
            .unwrap()
        };
        let stage_probed = || {
            sync_staging(
                &tree("/launch/probed/pkg", &probed_files),
                &stage,
                Path::new("/launch/probed/pkg"),
            )
            .unwrap()
        };

        let first = stage_alone();
        let sdk = staged_dependency(&first);
        let lib = sdk.join("src/lib.rs");
        // Rewind the SDK file's time so a rewrite would move it forward without a sleep.
        let rewound =
            fs::metadata(&lib).unwrap().modified().unwrap() - std::time::Duration::from_secs(10);
        fs::File::options()
            .write(true)
            .open(&lib)
            .unwrap()
            .set_modified(rewound)
            .unwrap();
        let lib_time = fs::metadata(&lib).unwrap().modified().unwrap();

        // The package gained, then dropped again.
        let gained = stage_probed();
        assert_eq!(staged_dependency(&gained), sdk);
        assert_eq!(fs::metadata(&lib).unwrap().modified().unwrap(), lib_time);
        let dropped = stage_alone();
        assert_eq!(staged_dependency(&dropped), sdk);
        assert_eq!(fs::metadata(&lib).unwrap().modified().unwrap(), lib_time);
    }

    #[test]
    fn manifest_rewrite_updates_only_dependency_and_workspace_paths() {
        let files = vec![
            PathBuf::from("/work/pkg/Cargo.toml"),
            PathBuf::from("/work/pkg/src/main.rs"),
            PathBuf::from("/ckpt/sdk/hlse/Cargo.toml"),
            PathBuf::from("/ckpt/sdk/hlse/src/lib.rs"),
        ];
        let pkg_manifest = "\
[package]
name = \"p\"

[[bin]]
name = \"p\"
path = \"src/main.rs\"

[package.metadata.note]
path = \"/ckpt/sdk/hlse\"

[dependencies]
hlse = { path = \"/ckpt/sdk/hlse\" }
";
        let manifests = std::collections::BTreeMap::from([
            (
                PathBuf::from("/work/pkg/Cargo.toml"),
                pkg_manifest.as_bytes().to_vec(),
            ),
            (
                PathBuf::from("/ckpt/sdk/hlse/Cargo.toml"),
                b"[package]\nname = \"hlse\"\n".to_vec(),
            ),
        ]);
        let placement = place::Placement::of(&files, &manifests);
        let rewritten = placement
            .manifest(
                Path::new("/work/pkg/Cargo.toml"),
                pkg_manifest.as_bytes(),
                Path::new("/stage"),
            )
            .expect("dependency path should be rewritten");
        let parsed: toml::Table = std::str::from_utf8(&rewritten).unwrap().parse().unwrap();
        let dep_path = parsed["dependencies"]["hlse"]["path"].as_str().unwrap();
        assert!(dep_path.starts_with("/stage/"), "got {dep_path}");
        // Non-dependency path keys must remain untouched.
        assert_eq!(parsed["bin"][0]["path"].as_str(), Some("src/main.rs"));
        assert_eq!(
            parsed["package"]["metadata"]["note"]["path"].as_str(),
            Some("/ckpt/sdk/hlse")
        );
    }
}
