//! Building a deployment's root crate into its module.
//!
//! The base builds the package itself: cargo builds the root crate's binary for
//! `wasm32-unknown-unknown` into a target directory the base keeps, which holds every crate's
//! build, so a change rebuilds only the crates that changed. Every process that builds a module
//! builds the same crate the same way and finds cargo's products in the same cache.
//!
//! A build runs the package's own code natively (its build scripts and procedural macros, and
//! whatever its cargo configuration names), so cargo runs as a toolchain child ([`builder::child`],
//! the toolchain confinement assumption): it writes only its own target directory and the lockfile
//! of the crate's workspace, reads every file but the base's sealing keys, and every process of it
//! is killed once it runs past [`BUILD_TIMEOUT`] or holds more than its share of the host's memory
//! ([`build_memory`]). The compiled code of the module it builds is kept in a cache directory
//! outside the target directory, which the build therefore cannot write.
//!
//! Beside the module the same build makes its device slice ([`Module::slice`]): the program
//! slice of the module whose criterion is its device-side registrations, built from the same
//! sources with `--cfg hlse_slice="device"`, under which the interface crate constructs every
//! host-side implementation without registering it (`hlse::register`), so the linker leaves
//! out every function only host code reaches. Two modules of equal slices compute alike on the
//! devices: an edit of host code alone changes the module and keeps its slice.

use std::io::Write as _;
use std::os::unix::fs::PermissionsExt as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use builder::child::{Cancel, Cancellation, ChildExit, Sink};

use crate::instance::Module;
use crate::{Error, Result};

/// The wall-clock limit of one build of a root crate (toolchain confinement): a build of the
/// built-in packages from nothing takes well under a minute on a host of many cores, and a
/// deployment's crate with dependencies of its own some minutes on one of few. A build that runs
/// past it fails, and so does the engine start it is part of.
pub const BUILD_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// Computes the per-build memory cap from the host's currently available memory using the shared
/// [`builder::child::memory_limit`] formula across the two concurrent builds (module and device
/// slice), honoring any explicit `builder_config.host_reserve` override or deriving the reserve
/// proportionally from live `MemAvailable`.
fn build_memory_limit(available: u64, host_reserve: Option<u64>) -> u64 {
    builder::child::memory_limit(None, Some(available), host_reserve, 2)
}

/// The memory limit of one build of a root crate: half of what the host has available beyond the
/// configured or proportional host reserve when the build starts, as a module and its device slice
/// build at once.
///
/// # Errors
///
/// [`Error::Load`] when the host's available memory (`MemAvailable` of `/proc/meminfo`) cannot
/// be read: no limit then keeps the build within what serving leaves it, so it does not start.
fn build_memory() -> Result<u64> {
    let available = builder::child::available_memory().ok_or_else(|| {
        Error::Load(
            "the host's available memory (`MemAvailable` of `/proc/meminfo`) cannot be read, \
             which bounds a build's memory"
                .to_owned(),
        )
    })?;
    Ok(build_memory_limit(available, None))
}

/// POSIX shell `build.rustc-wrapper` script that remaps each compiled wasm32 crate's own
/// `CARGO_MANIFEST_DIR` to `/hlse-pkg/<CARGO_PKG_NAME>` without embedding path-dependent
/// prefixes in global `rustflags`.
///
/// Passing per-dependency `--remap-path-prefix` flags through Cargo's global `rustflags` changes
/// the fingerprint of every crate in the dependency graph whenever any single path dependency
/// moves, forcing a full cold rebuild of all registry and unchanged path crates. Applying each
/// crate's own remap inside a constant wrapper preserves Cargo's incremental cache for every
/// untouched crate while still normalizing embedded `file!()` / panic paths across directory moves.
const RUSTC_REMAP_WRAPPER: &str = "\
#!/bin/sh
rustc=\"$1\"
shift
if [ -n \"${CARGO_MANIFEST_DIR:-}\" ] && [ -n \"${CARGO_PKG_NAME:-}\" ]; then
    for arg in \"$@\"; do
        if [ \"$arg\" = \"wasm32-unknown-unknown\" ]; then
            phys=\"$(cd \"${CARGO_MANIFEST_DIR}\" 2>/dev/null && pwd -P)\"
            if [ -n \"$phys\" ] && [ \"$phys\" != \"${CARGO_MANIFEST_DIR}\" ]; then
                exec \"$rustc\" \"$@\" \"--remap-path-prefix=${phys}=/hlse-pkg/${CARGO_PKG_NAME}\" \"--remap-path-prefix=${CARGO_MANIFEST_DIR}=/hlse-pkg/${CARGO_PKG_NAME}\"
            fi
            exec \"$rustc\" \"$@\" \"--remap-path-prefix=${CARGO_MANIFEST_DIR}=/hlse-pkg/${CARGO_PKG_NAME}\"
        fi
    done
fi
exec \"$rustc\" \"$@\"
";

/// The wrapper installations this process started, which name their temporary files apart.
static WRAPPER_INSTALLS: AtomicU64 = AtomicU64::new(0);

/// Ensures the constant [`RUSTC_REMAP_WRAPPER`] script exists in `dir` (which lies outside the
/// build child's writable `target` directory, preventing build scripts or proc macros from
/// tampering with the wrapper) without rewriting its mtime when already up to date, and returns
/// the `--config build.rustc-wrapper=...` argument.
///
/// Builds sharing one wrapper directory may run concurrently, in one process or several, and each
/// may find the script missing. Each installation therefore writes the script into a temporary
/// file of its own, created exclusively and named by the process and installation sequence, and
/// renames it over the script. A failed installation removes its temporary file.
fn rustc_wrapper_config(dir: &Path) -> Result<String> {
    std::fs::create_dir_all(dir)
        .map_err(|error| Error::Load(format!("creating {}: {error}", dir.display())))?;
    let path = dir.join(".hlse-rustc-remap.sh");
    let up_to_date = std::fs::read_to_string(&path).is_ok_and(|cur| cur == RUSTC_REMAP_WRAPPER);
    if !up_to_date {
        let install = WRAPPER_INSTALLS.fetch_add(1, Ordering::Relaxed);
        let tmp = dir.join(format!(
            ".hlse-rustc-remap.{}.{install}.tmp",
            std::process::id()
        ));
        let installed = install_wrapper(&tmp, &path);
        if installed.is_err() {
            // The file may not exist (its creation failed): nothing is left to remove then.
            let _ = std::fs::remove_file(&tmp);
        }
        installed?;
    }
    let canonical = path.canonicalize().unwrap_or(path);
    let encoded = toml::Value::String(canonical.to_string_lossy().into_owned());
    Ok(format!("build.rustc-wrapper={encoded}"))
}

/// Writes [`RUSTC_REMAP_WRAPPER`] into the new file `tmp`, which must not exist, makes it
/// executable and renames it to `path`.
fn install_wrapper(tmp: &Path, path: &Path) -> Result<()> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)
        .map_err(|error| Error::Load(format!("creating {}: {error}", tmp.display())))?;
    file.write_all(RUSTC_REMAP_WRAPPER.as_bytes())
        .map_err(|error| Error::Load(format!("writing {}: {error}", tmp.display())))?;
    file.set_permissions(std::fs::Permissions::from_mode(0o755))
        .map_err(|error| Error::Load(format!("chmod {}: {error}", tmp.display())))?;
    drop(file);
    std::fs::rename(tmp, path)
        .map_err(|error| Error::Load(format!("installing {}: {error}", path.display())))
}

/// Resolved sysroot and commit hash of a Rust toolchain, cached per channel so every wasm32 build
/// can normalize `rust-src` standard-library source paths across heterogeneous hosts.
#[derive(Clone, Debug, PartialEq, Eq)]
struct RustcIdentity {
    sysroot: PathBuf,
    commit: String,
}

/// Locates the `rustc` binary matching [`builder::cargo::child`]'s toolchain lookup order.
fn find_rustc() -> PathBuf {
    std::env::var_os("RUSTC")
        .map(PathBuf::from)
        .filter(|path| path.exists())
        .or_else(|| {
            std::env::var_os("CARGO_HOME")
                .map(|home| PathBuf::from(home).join("bin/rustc"))
                .filter(|path| path.exists())
        })
        .or_else(|| {
            std::env::var_os("HOME")
                .map(|home| PathBuf::from(home).join(".cargo/bin/rustc"))
                .filter(|path| path.exists())
        })
        .unwrap_or_else(|| PathBuf::from("rustc"))
}

/// Parses the `commit-hash: <hex>` line from `rustc -vV` output.
fn parse_rustc_commit(verbose_version: &str) -> Option<String> {
    verbose_version.lines().find_map(|line| {
        let hash = line.strip_prefix("commit-hash:")?.trim();
        (!hash.is_empty() && hash != "unknown").then(|| hash.to_owned())
    })
}

/// Queries and caches `(sysroot, commit-hash)` for the toolchain channel selected for `directory`.
fn rustc_identity(directory: &Path) -> Option<RustcIdentity> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    static CACHE: OnceLock<Mutex<HashMap<String, Option<RustcIdentity>>>> = OnceLock::new();
    let toolchain = builder::cargo::toolchain(directory).ok()?;
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock()
        && let Some(cached) = guard.get(&toolchain)
    {
        return cached.clone();
    }

    let rustc = find_rustc();
    let sysroot_out = std::process::Command::new(&rustc)
        .env("RUSTUP_TOOLCHAIN", &toolchain)
        .args(["--print", "sysroot"])
        .output()
        .ok()
        .filter(|out| out.status.success());
    let version_out = std::process::Command::new(&rustc)
        .env("RUSTUP_TOOLCHAIN", &toolchain)
        .arg("-vV")
        .output()
        .ok()
        .filter(|out| out.status.success());

    let identity = sysroot_out.zip(version_out).and_then(|(s, v)| {
        let sysroot = String::from_utf8(s.stdout).ok()?.trim().to_owned();
        let commit = parse_rustc_commit(&String::from_utf8(v.stdout).ok()?)?;
        (!sysroot.is_empty()).then(|| RustcIdentity {
            sysroot: PathBuf::from(sysroot),
            commit,
        })
    });

    if let Ok(mut guard) = cache.lock() {
        guard.insert(toolchain, identity.clone());
    }
    identity
}

/// Produces `--remap-path-prefix` flags normalizing any installed `rust-src` sysroot tree
/// (`<sysroot>/lib/rustlib/src/rust`) back to the canonical `/rustc/<commit>` virtual prefix.
///
/// Precompiled standard-library `.rlib`s ship with `RealFileName::Remapped` pointing at
/// `/rustc/<commit>/library/...`, which `rustc` does not re-remap on hosts without `rust-src`.
/// On hosts *with* `rust-src` installed, `rustc` resolves monomorphized generic stdlib locations
/// to `<sysroot>/lib/rustlib/src/rust/library/...` and applies `--remap-path-prefix` to that local
/// path. Remapping `<sysroot>/lib/rustlib/src/rust` back to `/rustc/<commit>` ensures hosts with
/// and without `rust-src` emit bit-for-bit identical wasm executable sections and `.slice` digests.
fn rust_src_remap_flags(identity: &RustcIdentity) -> Vec<String> {
    let target = format!("/rustc/{}", identity.commit);
    let mut flags = Vec::new();
    let raw_src = identity.sysroot.join("lib/rustlib/src/rust");
    if let Ok(canonical_sysroot) = identity.sysroot.canonicalize() {
        let canonical_src = canonical_sysroot.join("lib/rustlib/src/rust");
        if canonical_src != raw_src {
            flags.push(format!(
                "--remap-path-prefix={}={target}",
                canonical_src.display()
            ));
        }
    }
    flags.push(format!(
        "--remap-path-prefix={}={target}",
        raw_src.display()
    ));
    flags
}

/// Builds the constant Cargo `--config` `target.wasm32-unknown-unknown.rustflags=[...]` argument
/// selecting `getrandom`'s custom backend (plus `hlse_slice="device"` for [`Image::Slice`]),
/// remapping `CARGO_HOME`, and normalizing any installed `rust-src` tree to `/rustc/<commit>`.
fn rustflags_for(image: Image, cargo_home: Option<&Path>, rustc: Option<&RustcIdentity>) -> String {
    let mut flags: Vec<String> = vec![
        "--cfg".to_owned(),
        "getrandom_backend=\"custom\"".to_owned(),
    ];
    if matches!(image, Image::Slice) {
        flags.push("--cfg".to_owned());
        flags.push("hlse_slice=\"device\"".to_owned());
    }
    if let Some(cargo_home) = cargo_home {
        if let Ok(canonical) = cargo_home.canonicalize()
            && canonical != cargo_home
        {
            flags.push(format!(
                "--remap-path-prefix={}=/hlse-cargo",
                canonical.display()
            ));
        }
        flags.push(format!(
            "--remap-path-prefix={}=/hlse-cargo",
            cargo_home.display()
        ));
    }
    if let Some(identity) = rustc {
        flags.extend(rust_src_remap_flags(identity));
    }

    let encoded = toml::Value::Array(flags.into_iter().map(toml::Value::String).collect());
    format!("target.wasm32-unknown-unknown.rustflags={encoded}")
}

/// Builds the constant Cargo `--config` `target.wasm32-unknown-unknown.rustflags=[...]` argument
/// for `directory` and `image`.
fn rustflags_config(directory: &Path, image: Image) -> String {
    let cargo_home = std::env::var_os("CARGO_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cargo")));
    let rustc = rustc_identity(directory);
    rustflags_for(image, cargo_home.as_deref(), rustc.as_ref())
}

/// The directory under a module's target directory that cargo builds its device slice in: the
/// slice's crates are built with another configuration, so they keep a cache of their own
/// rather than displacing the module's.
const SLICE_TARGET: &str = "slice";

/// Host-side interfaces omitted under `--cfg hlse_slice="device"` (`sdk/hlse/src/register.rs`).
/// A module whose `main()` registers only a subset of these interfaces has an empty device slice
/// (`""`) by construction and does not need a second `cargo build` into `target/slice`.
const HOST_INTERFACES: [&str; 7] = [
    <dyn hlse::schedule::Schedule as hlse::interface::Interface>::NAME,
    <dyn hlse::allocator::Allocator as hlse::interface::Interface>::NAME,
    <dyn hlse::kv::KvConnector as hlse::interface::Interface>::NAME,
    <dyn hlse::controller::Controller as hlse::interface::Interface>::NAME,
    <dyn hlse::handler::Handler as hlse::interface::Interface>::NAME,
    <dyn hlse::processor::Processing as hlse::interface::Interface>::NAME,
    <dyn hlse::probe::Probe as hlse::interface::Interface>::NAME,
];

/// Whether every interface `module`'s `main()` registers is host-only (and therefore omitted from
/// the device slice under `--cfg hlse_slice="device"`).
fn is_host_only_module(module: &Module) -> Result<bool> {
    let table = module.registrations(crate::Budget::MODEL)?;
    Ok(table
        .interfaces()
        .all(|interface| HOST_INTERFACES.contains(&interface)))
}

/// What a build of a root crate makes: its module, or the module's device slice.
#[derive(Clone, Copy)]
enum Image {
    Module,
    Slice,
}

impl Module {
    /// Builds the root crate in `directory` for wasm32, with `target` as cargo's target
    /// directory, and compiles its binary, its machine code kept in the package cache `cache`
    /// for the next process that loads the same binary ([`Module::cached`]); `cache` lies outside
    /// `target`, which the build writes.
    ///
    /// The crate is built with the toolchain channel it pins (its `rust-toolchain.toml`, or the
    /// one of the workspace it lies in), and a crate that pins none with the toolchain the base
    /// was built with, so a module's code is compiled as the base's packages are whatever
    /// toolchain the host defaults to ([`builder::cargo`]).
    ///
    /// The module's device slice is built into `target`'s `slice` subdirectory, and its digest is
    /// the module's [`Module::slice`]. Modules that register only host-side interfaces have an
    /// empty device slice (`""`) by construction and skip or cancel the redundant slice build.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for a crate that does not build, builds no binary, or whose binary does
    /// not compile; a build that runs past its limits; a `cache` inside `target`.
    pub fn build(directory: &Path, target: &Path, cache: &Path) -> Result<Self> {
        let warm_module = target.join("wasm32-unknown-unknown/release/deps").is_dir();

        // When the module target directory already has compiled dependency units, build the module
        // alone first: host-only deployments (schedules, handlers, probes) finish quickly without
        // spawning Cargo for `target/slice` at all, while device-bearing packages proceed to build
        // their slice right after.
        if warm_module {
            let built = Self::build_module(directory, target, cache)?;
            if is_host_only_module(&built)? {
                return Ok(built.with_slice(""));
            }
            let slice = Self::build_slice(directory, target, cache)?;
            return Ok(built.with_slice(&slice));
        }

        // On a cold target directory, build module and device slice concurrently so device-bearing
        // packages (such as `hlse-builtins`) pay no sequential latency penalty, while cancelling
        // the slice build immediately if `build_module` finishes first and proves the module is
        // host-only (or fails to compile).
        let (cancel, slice_cancel) = Cancel::new().map_err(|error| {
            Error::Load(format!("creating build cancellation channel: {error}"))
        })?;
        let (built, host_only, slice) = std::thread::scope(|scope| {
            let slice = scope.spawn(move || {
                Self::build_slice_cancellable(directory, target, cache, Some(slice_cancel))
            });
            let built = Self::build_module(directory, target, cache);
            let host_only = match &built {
                Ok(module) => is_host_only_module(module),
                Err(_) => {
                    cancel.cancel();
                    Ok(false)
                }
            };
            if matches!(host_only, Ok(true)) || host_only.is_err() {
                cancel.cancel();
            }
            let slice = slice
                .join()
                .unwrap_or_else(|_| Err(Error::Load("the slice's build panicked".to_owned())));
            (built, host_only, slice)
        });
        let built = built?;
        if host_only? {
            return Ok(built.with_slice(""));
        }
        Ok(built.with_slice(&slice?))
    }

    /// Builds only the wasm32 module binary of the root crate in `directory` into `target`,
    /// caching its compiled code in `cache`, without building the device slice (`Module::slice`
    /// is left `None`).
    ///
    /// Startup paths that do not compare two modules for host-only program updates call this
    /// instead of [`Self::build`] and compute the slice on demand via [`Self::build_slice`].
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for a crate that does not build, builds no binary, or whose binary does
    /// not compile.
    pub fn build_module(directory: &Path, target: &Path, cache: &Path) -> Result<Self> {
        outside(cache, target)?;
        let (file, kernels) = binary(directory, target, cache, Image::Module, None)?;
        let bytes = std::fs::read(&file)
            .map_err(|error| Error::Load(format!("reading {}: {error}", file.display())))?;

        let mut module = Self::cached(&bytes, cache)?;
        module.kernels = kernels.into();
        Ok(module)
    }

    /// Builds only the device slice of the root crate in `directory` into `target/slice` and
    /// returns its digest ([`Module::slice`]), caching compiled wasmtime artifacts in `cache`:
    /// the empty digest when the slice registers nothing, as no module computes nothing on the
    /// devices, and otherwise the SHA-256 of its sections.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when the slice does not build, compile, or parse.
    pub fn build_slice(directory: &Path, target: &Path, cache: &Path) -> Result<String> {
        Self::build_slice_cancellable(directory, target, cache, None)
    }

    fn build_slice_cancellable(
        directory: &Path,
        target: &Path,
        cache: &Path,
        cancel: Option<Cancellation>,
    ) -> Result<String> {
        outside(cache, target)?;
        let (file, _) = binary(
            directory,
            &target.join(SLICE_TARGET),
            cache,
            Image::Slice,
            cancel,
        )?;
        let bytes = std::fs::read(&file)
            .map_err(|error| Error::Load(format!("reading {}: {error}", file.display())))?;

        // A slice is compiled through the package cache like a module: a host-only edit leaves its
        // bytes as they were, so its compiled code is read back rather than compiled again.
        let registers = Self::cached(&bytes, cache)?
            .registrations(crate::Budget::MODEL)?
            .interfaces()
            .next()
            .is_some();
        Ok(match registers {
            true => sections_digest(&bytes)?,
            false => String::new(),
        })
    }
}

/// Refuses a package cache `cache` inside the target directory `target`: a build writes
/// everything beneath its target directory, so compiled code kept there would be the build's to
/// choose.
fn outside(cache: &Path, target: &Path) -> Result<()> {
    let canonical = |path: &Path| {
        std::fs::create_dir_all(path)
            .and_then(|()| path.canonicalize())
            .map_err(|error| Error::Load(format!("{}: {error}", path.display())))
    };
    match canonical(cache)?.starts_with(canonical(target)?) {
        true => Err(Error::Load(format!(
            "the package cache {} lies in the target directory {}, which the build writes",
            cache.display(),
            target.display()
        ))),
        false => Ok(()),
    }
}

/// The lowercase hexadecimal SHA-256 of the module `bytes`' sections other than its custom
/// sections, each as its identifier, length and contents in the module's order. Custom sections
/// (names, producers, target features) mean nothing to execution in the WebAssembly
/// specification (section 5.5.3), and a build writes a name section that follows symbol names
/// of code no execution reaches.
///
/// # Errors
///
/// [`Error::Load`] for bytes that do not parse as a module.
pub(crate) fn sections_digest(bytes: &[u8]) -> Result<String> {
    use sha2::{Digest, Sha256};

    let malformed = |error: wasmparser::BinaryReaderError| {
        Error::Load(format!("the slice does not parse: {error}"))
    };
    let mut hasher = Sha256::new();
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let Some((id, range)) = payload.map_err(malformed)?.as_section() else {
            continue;
        };
        if id == 0 {
            continue;
        }
        let contents = usize::try_from(range.start)
            .ok()
            .zip(usize::try_from(range.end).ok())
            .and_then(|(start, end)| bytes.get(start..end))
            .ok_or_else(|| Error::Load("a section of the slice lies outside it".to_owned()))?;
        hasher.update([id]);
        hasher.update((contents.len() as u64).to_le_bytes());
        hasher.update(contents);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// The built-in packages' module (`hlse-builtins`) of the source tree this crate was compiled
/// in, built once per process from `packages/builtins` into the tree's `target/builtins`, its
/// compiled code kept in the tree's `target/packages`: what a test or a tool instantiates when it
/// serves the tree's built-in packages with no deployment's configuration to name them. A serving
/// engine builds the module its configuration names (`proto::config::EngineConfig::builtins`).
///
/// # Errors
///
/// [`Error::Load`] when the crate does not build or its module does not compile.
pub fn tree_builtins() -> Result<&'static Module> {
    static BUILTINS: std::sync::OnceLock<std::result::Result<Module, String>> =
        std::sync::OnceLock::new();
    BUILTINS
        .get_or_init(|| {
            let tree = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
            Module::build_module(
                &tree.join("packages/builtins"),
                &tree.join("target/builtins"),
                &tree.join("target/packages"),
            )
            .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|error| Error::Load(error.clone()))
}

/// The tag of a cache directory (<https://bford.info/cachedir/>) that cargo writes in each
/// target directory it creates, and requires of one it cleans.
const CACHE_DIRECTORY_TAG: &str = "Signature: 8a477f597d28d172789f06886806bc55\n\
# This file is a cache directory tag created by cargo.\n\
# For information about cache directory tags see https://bford.info/cachedir/\n";

/// Creates the target directory `target` of a build as cargo creates one, tagged as a cache
/// directory: the build writes its rustc wrapper there before cargo runs, and cargo tags only a
/// target directory it creates itself, while [`clean_root`] cleans only a tagged one.
///
/// # Errors
///
/// [`Error::Load`] when the directory or its tag cannot be written.
fn target_directory(target: &Path) -> Result<()> {
    std::fs::create_dir_all(target)
        .map_err(|error| Error::Load(format!("creating {}: {error}", target.display())))?;
    let tag = target.join("CACHEDIR.TAG");
    if !tag.is_file() {
        let seq = WRAPPER_INSTALLS.fetch_add(1, Ordering::Relaxed);
        let tmp = target.join(format!(".CACHEDIR.TAG.{}.{seq}.tmp", std::process::id()));
        let written = (|| -> std::io::Result<()> {
            let mut file = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp)?;
            file.write_all(CACHE_DIRECTORY_TAG.as_bytes())?;
            drop(file);
            std::fs::rename(&tmp, &tag)
        })();
        if let Err(error) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(Error::Load(format!("writing {}: {error}", tag.display())));
        }
    }
    Ok(())
}

/// Removes what the target directory `target`, and its device slice's `slice` subdirectory, hold of
/// the root crate in `directory`, so the next [`Module::build`] into `target` compiles that crate
/// from `directory`'s sources, and keeps every unit of its dependencies.
///
/// Cargo names a root crate's units by the crate's path relative to its workspace's root and
/// judges them fresh by the modification times of the files their dep-info lists, which are
/// named relative to the crate: a standalone root crate in another directory names its units
/// alike, and its files may be older than the units another directory built, so a target
/// directory that root crates of several directories build in serves one directory's crate as
/// the next one's. Its dependencies' units are named by their own directories and are compiled
/// once for every root crate built on them. A crate whose manifest states no package (a virtual
/// manifest) has nothing to remove.
///
/// The caller holds the target directory for this crate's build from this call to the build's
/// end: a build of another root crate into it between the two leaves its own units again.
///
/// # Errors
///
/// [`Error::Load`] for a manifest that does not read, or a `cargo clean` that fails or runs past
/// its limits.
pub fn clean_root(directory: &Path, target: &Path) -> Result<()> {
    let manifest = directory.join("Cargo.toml");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|error| Error::Load(format!("reading {}: {error}", manifest.display())))?;
    let table: toml::Table = text
        .parse()
        .map_err(|error| Error::Load(format!("parsing {}: {error}", manifest.display())))?;
    let Some(name) = table
        .get("package")
        .and_then(|package| package.get("name"))
        .and_then(toml::Value::as_str)
    else {
        return Ok(());
    };
    let lockfile = lockfile(directory)?;

    for target in [target.to_path_buf(), target.join(SLICE_TARGET)] {
        // Every build tags its target directory first ([`target_directory`]), and cargo cleans
        // none that is not tagged: a directory without the tag holds nothing a build left.
        if !target.join("CACHEDIR.TAG").is_file() {
            continue;
        }
        // `cargo clean -p` removes the crate's units of the release profile for wasm32 by its
        // name (its fingerprints, dep-info, objects and the binary it uplifts) and nothing else.
        let cleaned = builder::cargo::child(directory, BUILD_TIMEOUT, build_memory()?)
            .map_err(|error| Error::Load(format!("cleaning {}: {error}", directory.display())))?
            .current_dir(directory)
            .args(["clean", "--release", "--offline"])
            .args(["--target", "wasm32-unknown-unknown", "--package", name])
            .arg("--manifest-path")
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target)
            .stdout(Sink::Capture)
            .stderr(Sink::Capture)
            .writable(&target)
            .writable_file(&lockfile)
            .run()
            .map_err(|error| {
                Error::Load(format!("running cargo on {}: {error}", manifest.display()))
            })?;
        match cleaned.outcome {
            ChildExit::Exited(status) if status.success() => {}
            ChildExit::Exited(status) => {
                return Err(Error::Load(format!(
                    "cleaning {} of {} ({status}): {}{}",
                    target.display(),
                    directory.display(),
                    String::from_utf8_lossy(&cleaned.stdout),
                    String::from_utf8_lossy(&cleaned.stderr)
                )));
            }
            ChildExit::TimedOut { limit, .. } => {
                return Err(Error::Load(format!(
                    "cleaning {} ran past its {} s limit, and every process of it was killed",
                    directory.display(),
                    limit.as_secs()
                )));
            }
            ChildExit::MemoryExceeded { observed, limit } => {
                return Err(Error::Load(format!(
                    "cleaning {} held {observed} bytes against its limit of {limit}, and every \
                     process of it was killed",
                    directory.display()
                )));
            }
            ChildExit::Cancelled => {
                return Err(Error::Load(format!(
                    "cleaning {} was cancelled",
                    directory.display()
                )));
            }
        }
    }
    Ok(())
}

/// Builds `image` of the root crate in `directory` into `target` and returns its binary's file,
/// with the `kernels` directory of each path package it was built from that holds one, by the
/// package's name.
fn binary(
    directory: &Path,
    target: &Path,
    wrapper_dir: &Path,
    image: Image,
    cancel: Option<Cancellation>,
) -> Result<(PathBuf, Vec<(String, PathBuf)>)> {
    let manifest = directory.join("Cargo.toml");
    let lockfile = lockfile(directory)?;
    target_directory(target)?;
    let rustflags = rustflags_config(directory, image);
    // Keep the rustc wrapper outside child-writable `target` so build scripts / proc macros
    // cannot overwrite it during compilation.
    let wrapper = rustc_wrapper_config(wrapper_dir)?;

    let mut child = builder::cargo::child(directory, BUILD_TIMEOUT, build_memory()?)
        .map_err(|error| Error::Load(format!("building {}: {error}", directory.display())))?
        .current_dir(directory)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args(["--config", &rustflags])
        .args(["--config", &wrapper])
        // Match the base workspace's release profile so standalone deployment packages share
        // compiled dependency units across target directories and emit compact wasm binaries.
        .args(["--config", "profile.release.lto=\"thin\""])
        .args(["--config", "profile.release.panic=\"abort\""]);
    if let Some(cancel) = cancel {
        child = child.cancel_with(cancel);
    }
    // Build the device slice in a single codegen unit so ThinLTO partitioning does not shift
    // device code across CGUs when a host-only module in the same model crate is edited.
    if matches!(image, Image::Slice) {
        child = child.args(["--config", "profile.release.codegen-units=1"]);
    }
    let built = child
        .args(["--message-format", "json-render-diagnostics"])
        .arg("--manifest-path")
        .arg(&manifest)
        .arg("--target-dir")
        .arg(target)
        .stdout(Sink::Capture)
        .stderr(Sink::Capture)
        .writable(target)
        .writable_file(&lockfile)
        .run()
        .map_err(|error| {
            Error::Load(format!("running cargo on {}: {error}", manifest.display()))
        })?;
    match built.outcome {
        ChildExit::Exited(status) if status.success() => {}
        ChildExit::Exited(_) => {
            return Err(Error::Load(format!(
                "building {}: {}",
                directory.display(),
                String::from_utf8_lossy(&built.stderr)
            )));
        }
        ChildExit::TimedOut { limit, .. } => {
            return Err(Error::Load(format!(
                "building {} ran past its {} s limit, and every process of it was killed",
                directory.display(),
                limit.as_secs()
            )));
        }
        ChildExit::MemoryExceeded { observed, limit } => {
            return Err(Error::Load(format!(
                "building {} held {observed} bytes against its limit of {limit}, and every \
                 process of it was killed",
                directory.display()
            )));
        }
        ChildExit::Cancelled => {
            return Err(Error::Load(format!(
                "building {} was cancelled",
                directory.display()
            )));
        }
    }

    // The binary's artifact: the one executable the build reports.
    let artifacts: Vec<serde_json::Value> = built
        .stdout
        .split(|byte| *byte == b'\n')
        .filter_map(|line| serde_json::from_slice::<serde_json::Value>(line).ok())
        .filter(|message| message["reason"] == "compiler-artifact")
        .collect();
    let binary = artifacts
        .iter()
        .find_map(|message| message["executable"].as_str().map(PathBuf::from))
        .ok_or_else(|| {
            Error::Load(format!(
                "{} builds no binary: a deployment's root crate is a program with a `main`",
                directory.display()
            ))
        })?;

    // The path packages the module is built from, each by its name and directory.
    let packages: Vec<(String, PathBuf)> = artifacts
        .iter()
        .filter_map(|message| {
            let id = message["package_id"].as_str()?.strip_prefix("path+")?;
            let directory = Path::new(message["manifest_path"].as_str()?).parent()?;
            Some((name(id, directory), directory.to_path_buf()))
        })
        .collect();
    let directories: Vec<PathBuf> = packages.iter().map(|(_, dir)| dir.clone()).collect();
    read_no_kernel_source(&binary, &directories)?;
    let mut kernels: Vec<(String, PathBuf)> = packages
        .into_iter()
        .map(|(name, directory)| (name, directory.join(KERNELS)))
        .filter(|(_, kernels)| kernels.is_dir())
        .collect();
    kernels.sort();
    kernels.dedup();
    Ok((binary, kernels))
}

/// The lockfile of the workspace the crate in `directory` belongs to: `Cargo.lock` beside the
/// nearest manifest at or above `directory` that declares a workspace, or beside the crate's own
/// manifest. cargo writes it when the crate's dependencies resolve otherwise than it records, so
/// it is the one file outside its target directory a build may write; one that does not exist
/// yet is created empty, which cargo reads as recording nothing.
///
/// # Errors
///
/// [`Error::Load`] when the lockfile cannot be created.
fn lockfile(directory: &Path) -> Result<PathBuf> {
    let declares_workspace = |manifest: &Path| {
        std::fs::read_to_string(manifest)
            .ok()
            .and_then(|text| text.parse::<toml::Table>().ok())
            .is_some_and(|table| table.contains_key("workspace"))
    };
    let root = directory
        .ancestors()
        .find(|ancestor| declares_workspace(&ancestor.join("Cargo.toml")))
        .unwrap_or(directory);
    let lockfile = root.join("Cargo.lock");
    if !lockfile.exists() {
        std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lockfile)
            .map_err(|error| Error::Load(format!("creating {}: {error}", lockfile.display())))?;
    }
    Ok(lockfile)
}

/// The name of the path package of ID `id` (its package ID specification without its scheme,
/// `file:///<directory>#<name>@<version>`) in `directory`: the name the specification states, or
/// the directory's when the specification states its version alone, as cargo writes it for a
/// package named after its directory.
fn name(id: &str, directory: &Path) -> String {
    let fragment = id.rsplit_once('#').map_or("", |(_, fragment)| fragment);
    match fragment.split_once('@') {
        Some((name, _)) => name.to_owned(),
        None => directory
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default(),
    }
}

/// The directory of a package that holds its kernel sources, which the base reads and compiles
/// and a module names by path, never reading it as it is built.
const KERNELS: &str = "kernels";

/// Refuses the module `binary` when its build read a kernel source: a file of the `kernels`
/// directory of one of `packages`, the path packages it is built from. The dep-info cargo writes
/// beside the binary lists every file the build's crates read, the files an `include_str!` or an
/// `include_bytes!` names among them; a kernel source is data of its package outside the digest a
/// module is kept under, so a module that read one is never built.
///
/// # Errors
///
/// [`Error::Load`] when the build read a kernel source, or its dep-info does not read.
/// Normalizes `path` by resolving symlinks when it exists on disk, falling back to lexical
/// `.` / `..` normalization so paths such as `src/../kernels/foo.cu` cannot bypass prefix checks.
fn normalize_path(path: &Path) -> PathBuf {
    if let Ok(canonical) = path.canonicalize() {
        return canonical;
    }
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn read_no_kernel_source(binary: &Path, packages: &[PathBuf]) -> Result<()> {
    let info = binary.with_extension("d");
    let text = std::fs::read_to_string(&info)
        .map_err(|error| Error::Load(format!("reading {}: {error}", info.display())))?;
    let read = dependencies(&text);
    let kernel_dirs: Vec<PathBuf> = packages
        .iter()
        .map(|package| normalize_path(&package.join(KERNELS)))
        .collect();
    let kernel = read.iter().find(|file| {
        let normalized = normalize_path(file);
        kernel_dirs.iter().any(|dir| normalized.starts_with(dir))
    });
    match kernel {
        Some(file) => Err(Error::Load(format!(
            "the module's build reads {}, a kernel source: a kernel source is a file its package's \
             `kernels` directory holds, which the base compiles and a kernel names by path \
             (`hlse::kernel_file!`), never a part of the module",
            file.display()
        ))),
        None => Ok(()),
    }
}

/// The files a dep-info file `text` lists for its targets: every path after a target's colon,
/// a backslash escaping a space within a path.
fn dependencies(text: &str) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for line in text.lines() {
        let Some((_, listed)) = line.split_once(": ") else {
            continue;
        };
        let mut path = String::new();
        let mut escaped = false;
        for character in listed.chars() {
            match (escaped, character) {
                (false, '\\') => escaped = true,
                (false, ' ') => {
                    if !path.is_empty() {
                        files.push(PathBuf::from(std::mem::take(&mut path)));
                    }
                }
                (_, character) => {
                    escaped = false;
                    path.push(character);
                }
            }
        }
        if !path.is_empty() {
            files.push(PathBuf::from(path));
        }
    }
    files
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::{dependencies, sections_digest};

    /// A dep-info file lists the files each target was built from, a backslash escaping a space
    /// within a path.
    #[test]
    fn a_dep_info_file_lists_the_files_its_targets_read() {
        let text = "/t/m.wasm: /p/src/main.rs /p/kernels/a\\ b.cu\n\n/p/src/main.rs:\n";
        assert_eq!(
            dependencies(text),
            vec![
                PathBuf::from("/p/src/main.rs"),
                PathBuf::from("/p/kernels/a b.cu")
            ]
        );
    }

    /// A slice's digest covers every section execution reads and none of the custom sections,
    /// which a build writes with the names of code no execution reaches.
    #[test]
    fn a_slice_digest_reads_the_sections_execution_reads() {
        let module = |body: &str| wat::parse_str(format!("(module (func (export \"f\") {body}))"));
        let named = |name: &[u8]| {
            let mut bytes = module("").expect("the module parses");
            // A custom section: identifier 0, its size, then its name's size and its name.
            let contents = [&[name.len() as u8][..], name].concat();
            bytes.extend([0, contents.len() as u8]);
            bytes.extend(contents);
            bytes
        };

        let plain = sections_digest(&module("").expect("the module parses")).unwrap();
        assert_eq!(sections_digest(&named(b"name")).unwrap(), plain);
        assert_eq!(sections_digest(&named(b"producers")).unwrap(), plain);
        assert_ne!(
            sections_digest(&module("i32.const 1 drop").expect("the module parses")).unwrap(),
            plain
        );
    }

    /// Moving a path dependency to a new directory produces identical executable Wasm sections
    /// (`sections_digest`) AND preserves Cargo's incremental cache for untouched dependencies
    /// (because per-crate remapping runs via `build.rustc-wrapper` rather than mutating global
    /// `rustflags`).
    #[test]
    fn moving_path_dependency_preserves_sections_digest_and_untouched_crate_cache() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let stable_dir = tempfile::tempdir().unwrap();
        let stable = stable_dir.path().join("stable-dep");
        std::fs::create_dir_all(stable.join("src")).unwrap();
        std::fs::write(
            stable.join("Cargo.toml"),
            "[package]\nname = \"stable-dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
        )
        .unwrap();
        std::fs::write(
            stable.join("src/lib.rs"),
            "#[inline(never)]\npub fn stable_val() -> usize { 42 }\n",
        )
        .unwrap();

        let write_helper = |dep: &std::path::Path, msg: &str| {
            std::fs::create_dir_all(dep.join("src")).unwrap();
            std::fs::write(
                dep.join("Cargo.toml"),
                "[package]\nname = \"helper-dep\"\nversion = \"0.1.0\"\nedition = \"2024\"\n",
            )
            .unwrap();
            std::fs::write(
                dep.join("src/lib.rs"),
                format!(
                    "#[inline(never)]\npub fn where_am_i(fail: bool) -> &'static str {{\n\
                     if fail {{ panic!(\"{msg}\"); }}\n\
                     file!()\n\
                     }}\n"
                ),
            )
            .unwrap();
        };
        let write_app = |app: &std::path::Path, helper_path: &std::path::Path| {
            std::fs::create_dir_all(app.join("src")).unwrap();
            std::fs::write(
                app.join("Cargo.toml"),
                format!(
                    "[package]\nname = \"remap-app\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
                     [workspace]\n\
                     [dependencies]\n\
                     helper-dep = {{ path = \"{}\" }}\n\
                     stable-dep = {{ path = \"{}\" }}\n",
                    helper_path.display(),
                    stable.display(),
                ),
            )
            .unwrap();
            std::fs::write(
                app.join("src/main.rs"),
                "fn main() {\n\
                 let p = helper_dep::where_am_i(false);\n\
                 let here = file!();\n\
                 if p.len() == 999999 && here.len() == 999999 && stable_dep::stable_val() == 0 {\n\
                     panic!(\"never\");\n\
                 }\n\
                 }\n",
            )
            .unwrap();
        };

        let dep_a = dir_a.path().join("dep-a");
        let dep_b = dir_b.path().join("much-longer/nested/dep-b");
        write_helper(&dep_a, "boom");
        write_helper(&dep_b, "boom");

        let app_a = dir_a.path().join("app");
        let app_b = dir_b.path().join("other/app");
        write_app(&app_a, &dep_a);
        write_app(&app_b, &dep_b);

        // 1. Completely separate checkouts and target dirs produce identical executable sections.
        let target_a = dir_a.path().join("target");
        let target_b = dir_b.path().join("target");
        let cache_a = dir_a.path().join("cache");
        let cache_b = dir_b.path().join("cache");
        let (wasm_a, _) =
            super::binary(&app_a, &target_a, &cache_a, super::Image::Module, None).unwrap();
        let (wasm_b, _) =
            super::binary(&app_b, &target_b, &cache_b, super::Image::Module, None).unwrap();
        let digest_a = sections_digest(&std::fs::read(&wasm_a).unwrap()).unwrap();
        let digest_b = sections_digest(&std::fs::read(&wasm_b).unwrap()).unwrap();
        assert_eq!(
            digest_a, digest_b,
            "executable wasm sections digest must not depend on checkout/dependency directory path"
        );

        // 2. Moving helper-dep from dep-a to dep-b in the SAME app & target dir must preserve the
        //    compiled `.rlib` of untouched `stable-dep` (no global rustflags invalidation) while
        //    producing the exact same sections digest.
        let deps_dir = target_a.join("wasm32-unknown-unknown/release/deps");
        let stable_rlib = || {
            std::fs::read_dir(&deps_dir)
                .unwrap()
                .filter_map(std::result::Result::ok)
                .map(|entry| entry.path())
                .find(|path| {
                    path.file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.starts_with("libstable_dep-") && name.ends_with(".rlib")
                        })
                })
                .expect("libstable_dep-*.rlib must exist after initial build")
        };
        let rlib_before = stable_rlib();
        let mtime_before = std::fs::metadata(&rlib_before).unwrap().modified().unwrap();

        // Ensure filesystem mtime resolution would distinguish a rebuild.
        std::thread::sleep(std::time::Duration::from_millis(50));
        write_app(&app_a, &dep_b);
        let (wasm_moved, _) =
            super::binary(&app_a, &target_a, &cache_a, super::Image::Module, None).unwrap();
        let digest_moved = sections_digest(&std::fs::read(&wasm_moved).unwrap()).unwrap();
        assert_eq!(digest_moved, digest_a);
        let rlib_after = stable_rlib();
        let mtime_after = std::fs::metadata(&rlib_after).unwrap().modified().unwrap();
        assert_eq!(
            (rlib_before, mtime_before),
            (rlib_after, mtime_after),
            "untouched dependency crate must not be recompiled when a sibling path dependency moves"
        );

        // 3. Any actual source edit in the moved path dependency must still alter sections_digest.
        write_helper(&dep_b, "changed");
        let (wasm_c, _) =
            super::binary(&app_a, &target_a, &cache_a, super::Image::Module, None).unwrap();
        assert_ne!(
            sections_digest(&std::fs::read(&wasm_c).unwrap()).unwrap(),
            digest_a,
            "a real source edit must still change the sections digest"
        );
    }

    /// Builds of several root crates that start at once in one process, into one target
    /// directory that holds no rustc wrapper yet, all succeed: each installs the wrapper without
    /// disturbing another's installation.
    #[test]
    fn builds_at_once_into_one_new_target_all_succeed() {
        let crate_at = |root: &std::path::Path, name: &str| {
            let app = root.join(name);
            std::fs::create_dir_all(app.join("src")).unwrap();
            std::fs::write(
                app.join("Cargo.toml"),
                format!(
                    "[package]\nname = \"{name}\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\
                     [workspace]\n"
                ),
            )
            .unwrap();
            std::fs::write(app.join("src/main.rs"), "fn main() {}\n").unwrap();
            app
        };

        // The installations race only within the moments the builds start, so eight builds start
        // together, over a few rounds, each into a target directory no build installed into yet.
        for round in 0..4 {
            let root = tempfile::tempdir().unwrap();
            let apps: Vec<_> = (0..8)
                .map(|index| crate_at(root.path(), &format!("app{index}")))
                .collect();
            let target = root.path().join("target");
            let cache = root.path().join("cache");
            let start = std::sync::Barrier::new(apps.len());

            std::thread::scope(|scope| {
                let builds: Vec<_> = apps
                    .iter()
                    .map(|app| {
                        scope.spawn(|| {
                            start.wait();
                            super::binary(app, &target, &cache, super::Image::Module, None)
                        })
                    })
                    .collect();
                for (app, build) in apps.iter().zip(builds) {
                    let built = build.join().expect("the build's thread");
                    assert!(
                        built.is_ok(),
                        "round {round}: {} fails to build: {:?}",
                        app.display(),
                        built.err()
                    );
                }
            });
        }
    }

    #[test]
    fn build_memory_limit_scales_proportionally_on_constrained_hosts() {
        const GIB: u64 = 1 << 30;
        // Explicit override matches builder's reserve ceiling across 2 concurrent builds.
        assert_eq!(super::build_memory_limit(64 * GIB, Some(8 * GIB)), 28 * GIB);
        assert_eq!(super::build_memory_limit(16 * GIB, Some(8 * GIB)), 4 * GIB);
        assert_eq!(super::build_memory_limit(8 * GIB, Some(8 * GIB)), 2 * GIB);
        // Dynamic proportional default (5% reserve, split across 2 builds) scales smoothly.
        assert_eq!(
            super::build_memory_limit(100 * GIB, None),
            47 * GIB + (512 << 20)
        );
        let expected_2g = (2 * GIB - (2 * GIB * 5 / 100)) / 2;
        assert_eq!(super::build_memory_limit(2 * GIB, None), expected_2g);
    }

    #[test]
    fn rustflags_remaps_rust_src_to_rustc_commit_prefix() {
        let identity = super::RustcIdentity {
            sysroot: PathBuf::from("/opt/rustup/toolchains/1.99.1"),
            commit: "deadbeef1234567890".to_owned(),
        };
        let cfg = super::rustflags_for(
            super::Image::Slice,
            Some(std::path::Path::new("/home/user/.cargo")),
            Some(&identity),
        );
        let parsed: toml::Table = cfg.parse().expect("rustflags config is valid TOML");
        let flags: Vec<&str> = parsed["target"]["wasm32-unknown-unknown"]["rustflags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert!(flags.contains(&"hlse_slice=\"device\""));
        assert!(flags.contains(&"--remap-path-prefix=/home/user/.cargo=/hlse-cargo"));
        assert!(flags.contains(
            &"--remap-path-prefix=/opt/rustup/toolchains/1.99.1/lib/rustlib/src/rust=/rustc/deadbeef1234567890"
        ));
    }

    /// Compiling the same wasm32 crate on a toolchain with `rust-src` installed versus one without
    /// `rust-src` must produce bit-for-bit identical executable sections once `rust_src_remap_flags`
    /// is applied, preventing cross-node `.slice` digest drift during `ApplyProgram` hot updates.
    #[test]
    fn rust_src_presence_preserves_wasm_sections_digest() {
        let dir = tempfile::tempdir().unwrap();
        let identity = super::rustc_identity(dir.path())
            .expect("pinned rustc toolchain must report sysroot and commit hash");
        let toolchain = builder::cargo::toolchain(dir.path()).unwrap();
        let rustc = super::find_rustc();

        // Construct a synthetic sysroot containing `lib/rustlib/src/rust/library/...` markers so
        // `rustc` takes the `rust-src` local-path resolution branch for monomorphized stdlib code.
        let fake_sysroot = dir.path().join("fake-sysroot");
        for rel in [
            "library/Cargo.toml",
            "library/std/src/lib.rs",
            "library/core/src/lib.rs",
            "library/alloc/src/lib.rs",
            "library/alloc/src/collections/btree/map/entry.rs",
            "library/alloc/src/collections/btree/navigate.rs",
            "library/alloc/src/collections/btree/node.rs",
            "library/core/src/slice/sort/stable/quicksort.rs",
        ] {
            let p = fake_sysroot.join("lib/rustlib/src/rust").join(rel);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, "// stub\n").unwrap();
        }
        for entry in std::fs::read_dir(identity.sysroot.join("lib/rustlib")).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "src" {
                std::os::unix::fs::symlink(
                    entry.path(),
                    fake_sysroot.join("lib/rustlib").join(entry.file_name()),
                )
                .unwrap();
            }
        }
        for entry in std::fs::read_dir(identity.sysroot.join("lib")).unwrap() {
            let entry = entry.unwrap();
            if entry.file_name() != "rustlib" {
                std::os::unix::fs::symlink(
                    entry.path(),
                    fake_sysroot.join("lib").join(entry.file_name()),
                )
                .unwrap();
            }
        }

        let src = dir.path().join("main.rs");
        std::fs::write(
            &src,
            "use std::collections::{BTreeMap, HashMap};\n\
             #[inline(never)]\n\
             fn work(n: usize) -> usize {\n\
                 let mut v: Vec<u64> = (0..n as u64).collect();\n\
                 v.sort();\n\
                 let mut hm = HashMap::new();\n\
                 for x in &v { hm.insert(*x, x.wrapping_mul(3)); }\n\
                 let mut bm = BTreeMap::new();\n\
                 for (k, val) in hm { bm.insert(k, val); }\n\
                 bm.len()\n\
             }\n\
             fn main() {\n\
                 let n = std::hint::black_box(16usize);\n\
                 if work(n) == 99999 { panic!(\"done\"); }\n\
             }\n",
        )
        .unwrap();

        let compile = |out: &std::path::Path, extra: &[String]| {
            let status = std::process::Command::new(&rustc)
                .env("RUSTUP_TOOLCHAIN", &toolchain)
                .args([
                    "--target",
                    "wasm32-unknown-unknown",
                    "-C",
                    "opt-level=3",
                    "-C",
                    "lto=thin",
                    "-C",
                    "panic=abort",
                ])
                .args(extra)
                .arg(&src)
                .arg("-o")
                .arg(out)
                .status()
                .unwrap();
            assert!(status.success(), "rustc failed for {}", out.display());
            sections_digest(&std::fs::read(out).unwrap()).unwrap()
        };

        // 1. Baseline without `rust-src` (using the real sysroot + its remap flags).
        let base_flags = super::rust_src_remap_flags(&identity);
        let digest_no_src = compile(&dir.path().join("no_src.wasm"), &base_flags);

        // 2. Same source on a sysroot WITH `rust-src` and NO remap: reproduces the drift bug.
        let unremapped_flags = vec![
            "--sysroot".to_owned(),
            fake_sysroot.to_string_lossy().into_owned(),
        ];
        let digest_with_src_unremapped = compile(
            &dir.path().join("with_src_unremapped.wasm"),
            &unremapped_flags,
        );
        assert_ne!(
            digest_no_src, digest_with_src_unremapped,
            "test must reproduce the unremapped rust-src wasm sections_digest drift"
        );

        // 3. Same source on the `rust-src` sysroot WITH `rust_src_remap_flags`: bit-for-bit match!
        let fake_identity = super::RustcIdentity {
            sysroot: fake_sysroot.clone(),
            commit: identity.commit.clone(),
        };
        let mut remapped_flags = unremapped_flags;
        remapped_flags.extend(super::rust_src_remap_flags(&fake_identity));
        let digest_with_src_remapped =
            compile(&dir.path().join("with_src_remapped.wasm"), &remapped_flags);
        assert_eq!(
            digest_no_src, digest_with_src_remapped,
            "remapping rust-src back to /rustc/<commit> must eliminate cross-node .slice drift"
        );
    }
}
