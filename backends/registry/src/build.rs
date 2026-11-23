//! Building a deployment's root crate into its module.
//!
//! The base builds the package itself: cargo builds the root crate's binary for
//! `wasm32-unknown-unknown` into a target directory the base keeps, which holds every crate's
//! build, so a change rebuilds only the crates that changed. Every process that builds a module
//! builds the same crate the same way and finds cargo's products in the same cache.
//!
//! A build runs the package's own code natively (its build scripts and procedural macros, and
//! whatever its cargo configuration names), so cargo runs as a toolchain child
//! ([`compile::child`], backend assumption J1): it writes only its own target directory and the
//! lockfile of the crate's workspace, reads every file but the base's sealing key, and every
//! process of it is killed once it runs past [`BUILD_TIMEOUT`] or holds more than its share of
//! the host's memory ([`build_memory`]). The compiled code of the module it builds is kept in a
//! cache directory outside the target directory, which the build therefore cannot write.
//!
//! Beside the module the same build makes its device slice ([`Module::slice`]): the program
//! slice of the module whose criterion is its device-side registrations, built from the same
//! sources with `--cfg evoserve_slice="device"`, under which the interface crate constructs every
//! host-side implementation without registering it (`evoserve::register`), so the linker leaves
//! out every function only host code reaches. Two modules of equal slices compute alike on the
//! devices: an edit of host code alone changes the module and keeps its slice.

use std::path::{Path, PathBuf};
use std::time::Duration;

use compile::child::{Outcome, Sink};

use crate::instance::Module;
use crate::{Error, Result};

/// The wall-clock limit of one build of a root crate (J1): a build of the built-in packages from
/// nothing takes well under a minute on a host of many cores, and a deployment's crate with
/// dependencies of its own some minutes on one of few. A build that runs past it fails, and so
/// does the engine start it is part of.
pub const BUILD_TIMEOUT: Duration = Duration::from_secs(30 * 60);

/// The host memory a build leaves free for serving.
const BUILD_RESERVE: u64 = 8 << 30;

/// The memory limit of a build when the host's available memory cannot be read.
const BUILD_MEMORY_UNMEASURED: u64 = 8 << 30;

/// The memory limit of one build of a root crate: half of what the host has available beyond
/// [`BUILD_RESERVE`] when the build starts, as a module and its device slice build at once; a
/// fixed [`BUILD_MEMORY_UNMEASURED`] when the host's memory cannot be read.
fn build_memory() -> u64 {
    match compile::child::available_memory() {
        Some(available) => (available.saturating_sub(BUILD_RESERVE) / 2).max(1 << 30),
        None => BUILD_MEMORY_UNMEASURED,
    }
}

/// Cargo `--config` override selecting `getrandom`'s `custom` backend for `wasm32-unknown-unknown`.
///
/// EvoServe hosts provide only `evoserve` host functions, never a JavaScript runtime. Without this
/// setting, crates built outside the workspace (which do not inherit `.cargo/config.toml`) compile
/// transitive `getrandom` dependencies with the default `wasm_js` backend, pulling `wasm-bindgen`
/// imports into the module that fail instantiation.
const WASM_RUSTFLAGS_CONFIG: &str =
    r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\""]"#;

/// [`WASM_RUSTFLAGS_CONFIG`] with the configuration of a module's device slice,
/// `evoserve_slice = "device"`, which the interface crate's host-side registrations read.
const SLICE_RUSTFLAGS_CONFIG: &str = r#"target.wasm32-unknown-unknown.rustflags=["--cfg", "getrandom_backend=\"custom\"", "--cfg", "evoserve_slice=\"device\""]"#;

/// The directory under a module's target directory that cargo builds its device slice in: the
/// slice's crates are built with another configuration, so they keep a cache of their own
/// rather than displacing the module's.
const SLICE_TARGET: &str = "slice";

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
    /// toolchain the host defaults to ([`compile::cargo`]).
    ///
    /// The module's device slice is built at the same time, from the same sources, into
    /// `target`'s [`SLICE_TARGET`], and its digest is the module's [`Module::slice`].
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for a crate that does not build, builds no binary, or whose binary does
    /// not compile; a build that runs past its limits; a `cache` inside `target`.
    pub fn build(directory: &Path, target: &Path, cache: &Path) -> Result<Self> {
        // The two builds read the same sources into separate target directories, so they run
        // at once: the slice costs no time beyond the module's own build.
        let (built, slice) = std::thread::scope(|scope| {
            let slice = scope.spawn(|| Self::build_slice(directory, target, cache));
            let built = Self::build_module(directory, target, cache);
            let slice = slice
                .join()
                .unwrap_or_else(|_| Err(Error::Load("the slice's build panicked".to_owned())));
            (built, slice)
        });
        Ok(built?.with_slice(&slice?))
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
        let (file, kernels) = binary(directory, target, Image::Module)?;
        let bytes = std::fs::read(&file)
            .map_err(|error| Error::Load(format!("reading {}: {error}", file.display())))?;

        let mut module = Self::cached(&bytes, cache)?;
        {
            let mut built = BUILT
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for kernel in &kernels {
                if !built.contains(kernel) {
                    built.push(kernel.clone());
                }
            }
        }
        module.kernels = kernels.into();
        Ok(module)
    }

    /// Builds only the device slice of the root crate in `directory` into `target/slice` and
    /// returns its digest ([`Module::slice`]), caching compiled wasmtime artifacts in `cache`.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when the slice does not build, compile, or parse.
    pub fn build_slice(directory: &Path, target: &Path, cache: &Path) -> Result<String> {
        outside(cache, target)?;
        slice(directory, &target.join(SLICE_TARGET), cache)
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

/// The `kernels` directories of the path packages of every module this process built, each by
/// its package's name, in the order they were first built ([`built_kernel_directories`]).
static BUILT: std::sync::Mutex<Vec<(String, PathBuf)>> = std::sync::Mutex::new(Vec::new());

/// The `kernels` directories of the path packages of every module this process built
/// ([`Module::kernel_directories`]): where a process that computes outside a deployment (a test,
/// a tool) finds the kernel sources its modules' kernels name.
pub fn built_kernel_directories() -> Vec<(String, PathBuf)> {
    BUILT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// The digest of the device slice of the root crate in `directory` ([`Module::slice`]), built
/// into `target`, its compiled code kept in `cache`: the empty digest when the slice registers
/// nothing, as no module computes nothing on the devices, and otherwise the SHA-256 of its
/// sections ([`sections_digest`]).
fn slice(directory: &Path, target: &Path, cache: &Path) -> Result<String> {
    let (file, _) = binary(directory, target, Image::Slice)?;
    let bytes = std::fs::read(&file)
        .map_err(|error| Error::Load(format!("reading {}: {error}", file.display())))?;

    // A slice is compiled through the package cache like a module: a host-only edit leaves its
    // bytes as they were, so its compiled code is read back rather than compiled again.
    let registers = Module::cached(&bytes, cache)?
        .registrations(crate::Budget::MODEL)?
        .interfaces()
        .next()
        .is_some();
    Ok(match registers {
        true => sections_digest(&bytes)?,
        false => String::new(),
    })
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
fn sections_digest(bytes: &[u8]) -> Result<String> {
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

/// The built-in packages' module (`evoserve-builtins`) of the source tree this crate was compiled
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

/// Builds `image` of the root crate in `directory` into `target` and returns its binary's file,
/// with the `kernels` directory of each path package it was built from that holds one, by the
/// package's name.
fn binary(
    directory: &Path,
    target: &Path,
    image: Image,
) -> Result<(PathBuf, Vec<(String, PathBuf)>)> {
    let manifest = directory.join("Cargo.toml");
    let lockfile = lockfile(directory)?;
    std::fs::create_dir_all(target)
        .map_err(|error| Error::Load(format!("creating {}: {error}", target.display())))?;

    let mut child = compile::cargo::child(directory, BUILD_TIMEOUT, build_memory())
        .map_err(|error| Error::Load(format!("building {}: {error}", directory.display())))?
        .current_dir(directory)
        .args(["build", "--release", "--offline", "--quiet"])
        .args(["--target", "wasm32-unknown-unknown"])
        .args([
            "--config",
            match image {
                Image::Module => WASM_RUSTFLAGS_CONFIG,
                Image::Slice => SLICE_RUSTFLAGS_CONFIG,
            },
        ]);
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
        Outcome::Exited(status) if status.success() => {}
        Outcome::Exited(_) => {
            return Err(Error::Load(format!(
                "building {}: {}",
                directory.display(),
                String::from_utf8_lossy(&built.stderr)
            )));
        }
        Outcome::TimedOut { limit, .. } => {
            return Err(Error::Load(format!(
                "building {} ran past its {} s limit, and every process of it was killed",
                directory.display(),
                limit.as_secs()
            )));
        }
        Outcome::MemoryExceeded { observed, limit } => {
            return Err(Error::Load(format!(
                "building {} held {observed} bytes against its limit of {limit}, and every \
                 process of it was killed",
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
fn read_no_kernel_source(binary: &Path, packages: &[PathBuf]) -> Result<()> {
    let info = binary.with_extension("d");
    let text = std::fs::read_to_string(&info)
        .map_err(|error| Error::Load(format!("reading {}: {error}", info.display())))?;
    let read = dependencies(&text);
    let kernel = read.iter().find(|file| {
        packages
            .iter()
            .any(|package| file.starts_with(package.join(KERNELS)))
    });
    match kernel {
        Some(file) => Err(Error::Load(format!(
            "the module's build reads {}, a kernel source: a kernel source is a file its package's \
             `kernels` directory holds, which the base compiles and a kernel names by path \
             (`evoserve::kernel_file!`), never a part of the module",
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
}
