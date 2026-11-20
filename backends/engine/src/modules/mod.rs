//! What a main process loads: the built-in kernel package as the base registry and the compile
//! jobs of the modules its profile runs name ([`kernels`]), and the deployment's compiled wasm
//! module ([`module`], [`kernels`]).

pub(crate) mod kernels;

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use registry::{Budget, Module};
use service::lock;

/// The error of a call into the module, as the model library states a refusal.
fn refused(error: impl std::fmt::Display) -> nn::Error {
    nn::Error::Unsupported(format!("the deployment's model package: {error}"))
}

fn cache_io(path: impl Into<PathBuf>, source: io::Error) -> nn::Error {
    nn::Error::Io {
        path: path.into(),
        source,
    }
}

/// Returns the digest-keyed cached `.wasm` artifact path when `digest` is a non-empty hex digest.
fn cached_wasm_path(cache: &Path, digest: &str) -> Option<PathBuf> {
    if !digest.is_empty() && digest.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        Some(cache.join("wasm").join(format!("{digest}.wasm")))
    } else {
        None
    }
}

/// Writes `bytes` to `destination` atomically via a PID-scoped sibling temp file.
fn write_atomic(destination: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = destination.with_extension(format!("wasm.tmp.{}", std::process::id()));
    fs::write(&tmp, bytes)?;
    match fs::rename(&tmp, destination) {
        Ok(()) => Ok(()),
        Err(error) => {
            let _ = fs::remove_file(&tmp);
            Err(error)
        }
    }
}

/// Synchronizes a multi-node source copy (`src_root` = `$XDG_CACHE_HOME/uniserve/sources/<digest>`)
/// into a single stable staging root (`stage_root` = `$XDG_CACHE_HOME/uniserve/packages/staging`),
/// writing only files whose contents actually changed.
///
/// Keeping unchanged path dependencies (such as `sdk/uniserve` and schedule crates) at fixed paths
/// with untouched mtimes preserves Cargo's incremental `rlib` cache across hot-update edits,
/// turning a 1-line `src/main.rs` change from a ~18s full rebuild into an ~85ms incremental build.
/// Stale files removed from the root package directory (`rel_pkg`) are pruned while dependency
/// crates remain cached under `stage_root`.
fn sync_staging(src_root: &Path, stage_root: &Path, rel_pkg: &Path) -> io::Result<PathBuf> {
    let mut stack = vec![src_root.to_path_buf()];
    let mut root_pkg_files = BTreeSet::new();
    let src_pkg = src_root.join(rel_pkg);

    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            let kind = entry.file_type()?;
            if kind.is_dir() {
                stack.push(path);
                continue;
            }
            if !kind.is_file() {
                continue;
            }
            let rel = path.strip_prefix(src_root).unwrap_or(&path);
            if path.starts_with(&src_pkg) {
                root_pkg_files.insert(rel.to_path_buf());
            }
            let dst = stage_root.join(rel);
            let bytes = fs::read(&path)?;
            let unchanged = fs::metadata(&dst)
                .ok()
                .is_some_and(|meta| meta.len() == bytes.len() as u64)
                && fs::read(&dst)
                    .ok()
                    .is_some_and(|existing| existing == bytes);
            if !unchanged {
                if let Some(parent) = dst.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&dst, &bytes)?;
            }
        }
    }

    // Remove source files deleted from the root package since the previous digest, preserving
    // Cargo.lock when the source snapshot did not pin one.
    let stage_pkg = stage_root.join(rel_pkg);
    if stage_pkg.is_dir() {
        let mut prune = vec![stage_pkg.clone()];
        while let Some(dir) = prune.pop() {
            for entry in fs::read_dir(&dir)? {
                let entry = entry?;
                let path = entry.path();
                let kind = entry.file_type()?;
                if kind.is_dir() {
                    prune.push(path);
                } else if kind.is_file() {
                    let rel = path.strip_prefix(stage_root).unwrap_or(&path);
                    let is_lockfile = path.parent() == Some(stage_pkg.as_path())
                        && entry.file_name() == "Cargo.lock";
                    if !is_lockfile && !root_pkg_files.contains(rel) {
                        let _ = fs::remove_file(&path);
                    }
                }
            }
        }
    }

    Ok(stage_pkg)
}

static MODULES: OnceLock<Mutex<HashMap<proto::config::Package, Module>>> = OnceLock::new();

/// Installs precompiled `.wasm` bytecode for `package` into both the in-process module cache and
/// the digest-keyed on-disk `.wasm` cache, avoiding redundant `cargo build` invocations on sibling
/// replicas and peer nodes.
///
/// # Errors
///
/// Fails if the wasm bytecode does not compile or link.
pub(crate) fn install_wasm(package: &proto::config::Package, bytes: &[u8]) -> nn::Result<Module> {
    {
        let modules = lock(MODULES.get_or_init(Mutex::default));
        if let Some(module) = modules.get(package) {
            return Ok(module.clone());
        }
    }
    let module = Module::new(bytes).map_err(refused)?;
    if let Ok(cache_root) = service::cache_directory() {
        let cache = cache_root.join("packages");
        if let Some(path) = cached_wasm_path(&cache, &package.digest) {
            let _ = write_atomic(&path, bytes);
        }
    }
    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    modules.insert(package.clone(), module.clone());
    Ok(module)
}

/// The deployment's module built from the root package `package`, compiled once per process for
/// each digest of its source, so an edit in the same directory builds and loads again.
///
/// Compiled `.wasm` binaries are cached by source digest under `$XDG_CACHE_HOME/uniserve/packages/wasm/`
/// and multi-node source snapshots are synced into a single content-preserving staging root under
/// a build lock so Cargo compiles only changed crates and sibling engines reuse the cached `.wasm`.
///
/// # Errors
///
/// A crate that does not build, or a module that does not compile.
pub(crate) fn module(package: &proto::config::Package) -> nn::Result<Module> {
    {
        let modules = lock(MODULES.get_or_init(Mutex::default));
        if let Some(module) = modules.get(package) {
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
        && let Ok(bytes) = fs::read(path)
    {
        let module = Module::new(&bytes).map_err(refused)?;
        let mut modules = lock(MODULES.get_or_init(Mutex::default));
        modules.insert(package.clone(), module.clone());
        return Ok(module);
    }

    // Serialize Cargo builds across processes sharing `$XDG_CACHE_HOME/uniserve/packages` so
    // concurrent multi-replica starts build once and let siblings hit the `.wasm` cache.
    fs::create_dir_all(&cache).map_err(|source| cache_io(&cache, source))?;
    let lock_path = cache.join(".build.lock");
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

    if let Some(path) = &wasm_cache
        && let Ok(bytes) = fs::read(path)
    {
        let module = Module::new(&bytes).map_err(refused)?;
        let mut modules = lock(MODULES.get_or_init(Mutex::default));
        modules.insert(package.clone(), module.clone());
        return Ok(module);
    }

    let pkg_dir = Path::new(&package.directory);
    let source_copy = service::source_copy(&package.digest)
        .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?;
    let rel_pkg = pkg_dir.strip_prefix("/").unwrap_or(pkg_dir);
    let directory = if source_copy.join(rel_pkg).is_dir() {
        let stage_root = cache.join("staging");
        sync_staging(&source_copy, &stage_root, rel_pkg)
            .map_err(|source| cache_io(&stage_root, source))?
    } else {
        service::module_source(&package.digest, pkg_dir)
            .map_err(|source| cache_io("$XDG_CACHE_HOME", source))?
    };

    let module = Module::build(&directory, &cache).map_err(refused)?;
    if let Some(path) = &wasm_cache {
        let _ = write_atomic(path, module.bytes());
    }
    drop(lock_file);

    let mut modules = lock(MODULES.get_or_init(Mutex::default));
    modules.insert(package.clone(), module.clone());
    Ok(module)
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

/// Whether `package`'s module registers any device-side or graph-shaping interface
/// (`Model`, `Kernel`, `Runner`, or `Tier`).
///
/// Packages that register only host/CPU interfaces (`Schedule`, `Handler`, `Controller`,
/// `Processor`, `KvPolicy`, or host-only `Probe`s) do not touch the serving model or its captured
/// CUDA graphs, so switching between them takes [`proto::reload::Effect::Program`] at the next
/// step boundary rather than a full [`proto::reload::Effect::Generation`].
pub(crate) fn affects_device_graphs(package: Option<&proto::config::Package>) -> nn::Result<bool> {
    let Some(package) = package else {
        return Ok(false);
    };
    let module = module(package)?;
    let table = module.registrations(Budget::MODEL).map_err(refused)?;
    Ok(["Model", "Kernel", "Runner", "Tier"]
        .into_iter()
        .any(|interface| table.all(interface).next().is_some()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_staging_preserves_unchanged_dependencies_and_prunes_removed_root_files() {
        let dir = tempfile::tempdir().unwrap();
        let snap1 = dir.path().join("snap1");
        let snap2 = dir.path().join("snap2");
        let stage = dir.path().join("staging");
        let rel_pkg = Path::new("work/pkg");

        fs::create_dir_all(snap1.join("work/pkg/src")).unwrap();
        fs::create_dir_all(snap1.join("sdk/uniserve/src")).unwrap();
        fs::write(snap1.join("work/pkg/Cargo.toml"), b"[package]\nname='p'\n").unwrap();
        fs::write(snap1.join("work/pkg/src/main.rs"), b"fn main() { a(); }\n").unwrap();
        fs::write(snap1.join("work/pkg/src/old.rs"), b"pub fn old() {}\n").unwrap();
        fs::write(snap1.join("sdk/uniserve/src/lib.rs"), b"pub fn a() {}\n").unwrap();

        let pkg_dir = sync_staging(&snap1, &stage, rel_pkg).unwrap();
        assert_eq!(pkg_dir, stage.join(rel_pkg));
        let dep_path = stage.join("sdk/uniserve/src/lib.rs");
        let mtime_before = fs::metadata(&dep_path).unwrap().modified().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));

        // Second snapshot edits only `src/main.rs`, removes `src/old.rs`, keeps `sdk/uniserve` identical.
        fs::create_dir_all(snap2.join("work/pkg/src")).unwrap();
        fs::create_dir_all(snap2.join("sdk/uniserve/src")).unwrap();
        fs::write(snap2.join("work/pkg/Cargo.toml"), b"[package]\nname='p'\n").unwrap();
        fs::write(snap2.join("work/pkg/src/main.rs"), b"fn main() { b(); }\n").unwrap();
        fs::write(snap2.join("sdk/uniserve/src/lib.rs"), b"pub fn a() {}\n").unwrap();

        sync_staging(&snap2, &stage, rel_pkg).unwrap();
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
    }
}
