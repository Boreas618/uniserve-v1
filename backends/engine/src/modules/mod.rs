//! What a main process loads: the built-in kernel package as the base registry and the compile
//! jobs of the modules its profile runs name ([`kernels`]), and the wasm modules a generation's
//! configuration names, its deployment's root package and its built-in packages
//! (`proto::config::EngineConfig::package` and `builtins`), each built from its source
//! ([`module`], [`kernels`]).

pub(crate) mod kernels;

pub use kernels::generation;

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use registry::{Budget, Module};
use service::lock;

/// The error of a call into a package's module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> nn::Error {
    nn::Error::Unsupported(format!("the package's module: {error}"))
}

fn cache_io(path: impl Into<PathBuf>, source: io::Error) -> nn::Error {
    nn::Error::Io {
        path: path.into(),
        source,
    }
}

/// The cached `.wasm` artifact of the package of `digest`, keyed by the digest and the SDK's ABI
/// identity (`evoserve::abi::IDENTITY`), when `digest` is a non-empty hex digest: no process
/// reads a module another SDK's build left.
///
/// The artifact is named by the digest of the source it was built from, which its bytes cannot
/// be checked against without building again, so it is sealed ([`compile::seal`]) by the base
/// process that built it, or installed it from another engine's build: a reader takes the bytes
/// and the slice beside them only once their seals verify, and builds otherwise.
fn cached_wasm_path(cache: &Path, digest: &str) -> Option<PathBuf> {
    if !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(
            cache
                .join("wasm")
                .join(format!("{digest}-{}.wasm", evoserve::abi::IDENTITY)),
        )
    } else {
        None
    }
}

/// The file beside a cached `.wasm` artifact `wasm` that records the digest of its module's
/// device slice (`registry::Module::slice`), which a process that reads the artifact instead of
/// building it takes the slice from.
fn slice_path(wasm: &Path) -> PathBuf {
    wasm.with_extension("slice")
}

/// What the cached artifact `wasm` is sealed as: the module of the source its name states.
fn wasm_context(wasm: &Path) -> String {
    format!(
        "module {}",
        wasm.file_name().unwrap_or_default().to_string_lossy()
    )
}

/// What the device slice beside the cached artifact `wasm` is sealed as.
fn slice_context(wasm: &Path) -> String {
    format!(
        "device slice {}",
        wasm.file_name().unwrap_or_default().to_string_lossy()
    )
}

/// The bytes of the cached artifact `wasm`, when a base process sealed them.
fn sealed_wasm(wasm: &Path) -> Option<Vec<u8>> {
    compile::seal::read_file(wasm, &wasm_context(wasm)).ok()
}

/// The device slice the build recorded beside the cached artifact `wasm`, when a base process
/// sealed one there.
fn sealed_slice(wasm: &Path) -> Option<String> {
    let path = slice_path(wasm);
    compile::seal::read_file(&path, &slice_context(wasm))
        .ok()
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .map(|slice| slice.trim().to_owned())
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
    if let Some(slice) = module.slice() {
        let _ =
            compile::seal::write_file(&slice_path(wasm), slice.as_bytes(), &slice_context(wasm));
    }
    let _ = compile::seal::write_file(wasm, module.bytes(), &wasm_context(wasm));
}

/// The file of a staging root that records what it holds ([`Staged`]).
const STAGED: &str = ".staged";

/// What a staging root holds, by each file's path relative to it: the digest of the object its
/// bytes are (`compile::package::copy::object`), and what `stat` stated of it once it was written.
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

/// Stages the copy of a source, its `tree` (`compile::package::copy::tree`: every file's
/// absolute path on the leader to its object's digest), into the stable staging root
/// `stage_root` of its package's builds, and returns the root package's place there (`rel_pkg`
/// beneath it).
///
/// Only the paths whose objects differ from what the root holds ([`Staged`]) are written, each
/// object read once and checked against its name, so an edit of one file of a package writes one
/// file; every other file keeps its modification time, which keeps Cargo's incremental build of
/// every unchanged path dependency (such as `sdk/evoserve` and the schedule crates). A file the
/// root held that the tree no longer names is removed, across the root package and every path
/// dependency alike, so the root mirrors the tree (a deleted file of a dependency would skew a
/// `build.rs`'s hash of its sources): by the record, or, when the root has none, by a walk that
/// keeps only the root package's `Cargo.lock` Cargo writes when the source pins none.
fn sync_staging(
    tree: &compile::package::copy::Tree,
    stage_root: &Path,
    rel_pkg: &Path,
) -> io::Result<PathBuf> {
    let record = stage_root.join(STAGED);
    let held: Option<Staged> = fs::read(&record)
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok());
    let files = tree
        .iter()
        .map(|(path, digest)| {
            let relative = compile::package::copy::relative(path).map_err(io::Error::other)?;
            Ok((relative, *digest))
        })
        .collect::<io::Result<Vec<(PathBuf, [u8; 32])>>>()?;

    // Each changed file on a thread of its own among a few: on a network file system every read
    // and write is a round trip, which the threads overlap.
    let staged = service::fork_join(&files, |(relative, digest)| -> io::Result<StagedFile> {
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
        let bytes = compile::package::copy::object(digest).map_err(io::Error::other)?;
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
    })
    .into_iter()
    .collect::<io::Result<Vec<StagedFile>>>()?;
    let staged = Staged {
        files: files
            .into_iter()
            .map(|(relative, _)| relative)
            .zip(staged)
            .collect(),
    };

    let stage_pkg = stage_root.join(rel_pkg);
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
/// boundary (a commit, a rollback, a discarded preparation, the shadow sandbox's release of a
/// candidate), once the superseded generation released its handles.
pub(crate) fn release_unused_modules() -> usize {
    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    let before = modules.len();

    // The map's own handle is the one left when no generation holds the module.
    modules.retain(|_, module| module.holders() > 1);
    before - modules.len()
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
) -> nn::Result<Module> {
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
) -> nn::Result<Module> {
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
fn held(package: &proto::config::Package) -> nn::Result<bool> {
    if lock(MODULES.get_or_init(Mutex::default)).contains_key(&kept(package)) {
        return Ok(true);
    }
    let cache = service::cache_directory()
        .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?
        .join("packages");
    if cached_wasm_path(&cache, &package.digest).is_some_and(|path| path.is_file()) {
        return Ok(true);
    }
    let manifest = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    let tree = compile::package::copy::tree(&package.digest).map_err(|unread| {
        refused(format!(
            "this node's copy of the source of digest {} does not read: {unread:#}",
            package.digest
        ))
    })?;
    Ok(tree.is_some_and(|tree| tree.contains_key(&manifest)))
}

/// The key of `package`'s build lock, staging root and Cargo target directory: a 64-bit FNV-1a
/// hex digest of the root crate's name (`[package].name` of its manifest, read from this node's
/// copy of the source or else from its directory), and of its directory when the manifest states
/// none. Every directory of one deployment's package (the deployment is its name) builds in one
/// target directory, so a package applied from another directory compiles its own crate alone and
/// reuses every dependency the deployment built before; the built-in packages and a deployment's
/// package, of other names, compile concurrently without contending on one lock.
fn package_key(package: &proto::config::Package) -> String {
    let directory = Path::new(&package.directory);
    let copied = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    let manifest = compile::package::copy::tree(&package.digest)
        .ok()
        .flatten()
        .and_then(|tree| tree.get(&copied).copied())
        .and_then(|digest| compile::package::copy::object(&digest).ok())
        .or_else(|| fs::read(directory.join("Cargo.toml")).ok());
    let name = manifest
        .and_then(|bytes| String::from_utf8(bytes).ok())
        .and_then(|text| text.parse::<toml::Table>().ok())
        .and_then(|table| {
            table
                .get("package")?
                .get("name")?
                .as_str()
                .map(|name| format!("package {name}"))
        })
        .unwrap_or_else(|| format!("directory {}", package.directory));

    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("{hash:016x}")
}

/// Acquires the cross-process build lock for the package identified by `key` under `cache`.
fn lock_package_build(cache: &Path, key: &str) -> nn::Result<fs::File> {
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
/// under the daemon's key (`compile::package::copy::tree`) and every object staged checked
/// against its name, so a copy no daemon wrote, or one changed since, fails the build.
fn resolve_source_dir(
    package: &proto::config::Package,
    cache: &Path,
    key: &str,
) -> nn::Result<PathBuf> {
    let pkg_dir = Path::new(&package.directory);
    let tree = compile::package::copy::tree(&package.digest).map_err(|unread| {
        refused(format!(
            "this node's copy of the source of digest {} does not read: {unread:#}",
            package.digest
        ))
    })?;
    let copied = format!("{}/Cargo.toml", package.directory.trim_end_matches('/'));
    match tree {
        Some(tree) if tree.contains_key(&copied) => {
            let rel_pkg = pkg_dir.strip_prefix("/").unwrap_or(pkg_dir);
            let stage_root = cache.join("staging").join(key);
            sync_staging(&tree, &stage_root, rel_pkg)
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

/// The module built from the root package `package`, a deployment's or the built-in packages',
/// compiled once per process for each digest of its source, so an edit in the same directory
/// builds and loads again. A generation's built-in packages' module and its deployment's module
/// are both built here from its configuration, so a registry layers the two of one generation.
///
/// Compiled `.wasm` binaries are cached by source digest under `$XDG_CACHE_HOME/evoserve/packages/wasm/`,
/// and their machine code beside them (`registry::Module::cached`), so a new process neither
/// builds nor compiles a module an earlier one loaded. A module built here is built with its
/// device slice (`registry::Module::slice`), at once, and the slice's digest is kept beside the
/// cached `.wasm`. Each package builds under the lock, staging root and Cargo target directory of
/// its name ([`package_key`]), so `builtins` and a deployment package build concurrently.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn module(package: &proto::config::Package) -> nn::Result<Module> {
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
        && let Some(bytes) = sealed_wasm(path)
    {
        let module = recorded(
            service::logging::timed("wasm", || Module::cached(&bytes, &cache)).map_err(refused)?,
            path,
        );
        let mut modules = lock(MODULES.get_or_init(Mutex::default));
        modules.insert(kept(package), module.clone());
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
        && let Some(bytes) = sealed_wasm(path)
    {
        let module = recorded(
            service::logging::timed("wasm", || Module::cached(&bytes, &cache)).map_err(refused)?,
            path,
        );
        let mut modules = lock(MODULES.get_or_init(Mutex::default));
        modules.insert(kept(package), module.clone());
        return Ok(module);
    }

    // The module and its device slice build at once from the same sources: every generation's
    // numerics and every program update's comparison need the slice of a module built here, and
    // building it beside the module costs no time beyond the module's own build.
    let directory = service::logging::timed("stage", || resolve_source_dir(package, &cache, &key))?;
    let target = cache.join("targets").join(&key);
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
) -> nn::Result<ops::compute::Sources> {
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

/// The kernels the base's calls of operators resolve in, of the deployment's `module` over the
/// built-in packages' `builtins`: what a computation with them enters (`ops::packages::enter`),
/// as every model the engine loads does with its own generation's modules.
///
/// # Errors
///
/// A module that does not instantiate.
pub fn packages(
    builtins: &Module,
    module: Option<&Module>,
) -> nn::Result<std::sync::Arc<dyn ops::Packages>> {
    Ok(std::sync::Arc::new(crate::package::dispatch::Kernels::new(
        builtins, module,
    )?))
}

/// The paths `package`'s module registers kernels at (the interface `Kernel`), its `main`
/// having run in an instance over no checkpoint; none for no package. An update to another
/// package changes the functions at every path its module registers.
///
/// # Errors
///
/// A crate that does not build, or a module whose `main` fails.
pub(crate) fn kernels(package: Option<&proto::config::Package>) -> nn::Result<BTreeSet<String>> {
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
pub fn slice(package: Option<&proto::config::Package>) -> nn::Result<Option<String>> {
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
    let digest =
        service::logging::timed("slice", || Module::build_slice(&directory, &target, &cache))
            .map_err(refused)?;
    if let Some(path) = &wasm_cache {
        let _ =
            compile::seal::write_file(&slice_path(path), digest.as_bytes(), &slice_context(path));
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
) -> nn::Result<(String, Option<String>)> {
    let sliced = |package: &proto::config::Package| {
        slice(Some(package))?
            .ok_or_else(|| refused(format!("{} has no device slice", package.directory)))
    };
    let deployed = package.map(sliced).transpose()?;
    Ok((sliced(builtins)?, deployed))
}

/// The numerics a generation of the packages `builtins` and `package`, whose modules' device
/// slices are `slices` ([`slices`]), computes with on this process's devices: their device
/// slices, the kernel sources they record and the build the process compiles its kernels for
/// ([`kernels::build`]).
pub(crate) fn numerics(
    (builtins, package): (&proto::config::Package, Option<&proto::config::Package>),
    (built, deployed): &(String, Option<String>),
) -> crate::batch::Numerics {
    let deployment = package
        .zip(deployed.as_deref())
        .map(|(package, slice)| (slice, &package.kernels));
    crate::batch::Numerics::of(&kernels::build(), (built, &builtins.kernels), deployment)
}

/// Whether a generation of the packages `target` (the built-in packages and the deployment's)
/// computes on the devices as one of `serving` does, so that replacing `serving` with `target`
/// is a program, which changes host code alone: every layer's module has the same device slice
/// ([`slice`]), and the probes of the two attach to the same device functions, whose stamps a
/// capture records ([`crate::probes::device`]). The kernel sources the packages record are the
/// caller's to compare, as the configuration states them.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn computes_alike(
    serving: (&proto::config::Package, Option<&proto::config::Package>),
    target: (&proto::config::Package, Option<&proto::config::Package>),
) -> nn::Result<bool> {
    // Check device probe attachments first before spending any time building a device slice.
    if crate::probes::device(serving.0, serving.1) != crate::probes::device(target.0, target.1) {
        return Ok(false);
    }
    let alike = |serving: Option<&proto::config::Package>,
                 target: Option<&proto::config::Package>|
     -> nn::Result<bool> {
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
            evoserve::abi::IDENTITY_SECTION,
            evoserve::abi::IDENTITY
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
                r#"(module (@custom "evoserve_abi" "{}") (func (export "{name}")))"#,
                evoserve::abi::IDENTITY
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
            r#"(module (@custom "evoserve_abi" "{}") (func (export "built")))"#,
            evoserve::abi::IDENTITY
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

    /// Staging a copy writes only the files whose bytes changed: an unchanged dependency keeps
    /// its modification time for Cargo's incremental build, an edited file is rewritten, and a
    /// file the next copy no longer holds is removed from the root package and from a dependency
    /// alike.
    #[test]
    fn sync_staging_preserves_unchanged_dependencies_and_prunes_removed_root_files() {
        // A copy of the root package `/work/pkg` holding `files`, named by their digest.
        let copied = |files: &[(&str, &str)]| {
            let files: std::collections::BTreeMap<String, Vec<u8>> = files
                .iter()
                .map(|(path, text)| ((*path).to_owned(), text.as_bytes().to_vec()))
                .collect();
            let directory = Path::new("/work/pkg");
            let (digest, _) = compile::package::digest_of(directory, &files).unwrap();
            compile::package::copy::write(&digest, directory, &files).unwrap();
            compile::package::copy::tree(&digest).unwrap().unwrap()
        };
        let dir = tempfile::tempdir().unwrap();
        let stage = dir.path().join("staging");
        let rel_pkg = Path::new("work/pkg");

        let first = copied(&[
            ("/work/pkg/Cargo.toml", "[package]\nname='p'\n"),
            ("/work/pkg/src/main.rs", "fn main() { a(); }\n"),
            ("/work/pkg/src/old.rs", "pub fn old() {}\n"),
            ("/sdk/evoserve/src/lib.rs", "pub fn a() {}\n"),
            ("/sdk/evoserve/src/removed.rs", "pub fn gone() {}\n"),
        ]);
        let pkg_dir = sync_staging(&first, &stage, rel_pkg).unwrap();
        assert_eq!(pkg_dir, stage.join(rel_pkg));
        let dep_path = stage.join("sdk/evoserve/src/lib.rs");
        let mtime_before = fs::metadata(&dep_path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));

        // The second copy edits only `src/main.rs`, removes `src/old.rs` and
        // `sdk/evoserve/src/removed.rs`, and keeps `sdk/evoserve/src/lib.rs` identical.
        let second = copied(&[
            ("/work/pkg/Cargo.toml", "[package]\nname='p'\n"),
            ("/work/pkg/src/main.rs", "fn main() { b(); }\n"),
            ("/sdk/evoserve/src/lib.rs", "pub fn a() {}\n"),
        ]);
        sync_staging(&second, &stage, rel_pkg).unwrap();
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
            !stage.join("sdk/evoserve/src/removed.rs").exists(),
            "removed dependency files must be pruned from staging"
        );

        // A staged file changed behind the record is written again from the copy.
        fs::write(pkg_dir.join("src/main.rs"), "fn main() { planted(); }\n").unwrap();
        sync_staging(&second, &stage, rel_pkg).unwrap();
        assert_eq!(
            fs::read_to_string(pkg_dir.join("src/main.rs")).unwrap(),
            "fn main() { b(); }\n"
        );
    }
}
