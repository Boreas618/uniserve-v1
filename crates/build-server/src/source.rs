//! How a package's files become its module (design sections 5.2, 5.3 and
//! 6.2).
//!
//! A package is a program: a crate built for wasm32 from the revision's
//! whole-workspace snapshot (`crate::snapshot`). [`build`] builds it into a
//! [`Workspace`] and returns the names of the files it wrote; the store
//! publishes them (design section 5.3).

use std::path::{Path, PathBuf};

use crate::toolchain::CARGO;
use crate::{Error, Result};

/// The name the store keeps a program's wasm32 module under (design section
/// 5.3).
pub const MODULE_WASM: &str = "module.wasm";

/// The versions of its interface the module a build wrote into `workspace`
/// implements: the one its program module states in its own section
/// (`program::kind`).
///
/// # Errors
///
/// Why no version was read: the module cannot be read, or states none, or
/// states 0.
pub fn stated_interface(workspace: &Path) -> std::result::Result<service::Versions, String> {
    let bytes = std::fs::read(workspace.join(MODULE_WASM))
        .map_err(|error| format!("reading the built {MODULE_WASM}: {error}"))?;
    let (_, version) =
        program::kind(&bytes).map_err(|error| format!("the built {MODULE_WASM}: {error}"))?;
    match version {
        0 => Err(format!(
            "the built {MODULE_WASM} states interface version 0; versions start at 1"
        )),
        version => Ok(service::Versions::one(version)),
    }
}

/// The file a build's compiler writes its output to, inside the build's
/// workspace. A dot file is the build's own bookkeeping, not a module file.
const BUILD_LOG: &str = ".build.log";

/// The JSON messages cargo prints about what it built, inside the build's
/// workspace.
const CARGO_MESSAGES: &str = ".cargo-messages.json";

/// The Build Server's directories of what builds keep between them, under one
/// cache root: cargo's target directory, the vendored registry sources of each
/// lockfile, the program SDK's workspace copies and the workspaces builds
/// write into.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cache {
    root: PathBuf,
}

impl Cache {
    pub fn new(root: PathBuf) -> Cache {
        Cache { root }
    }

    /// cargo's target directory, where what one revision compiled is found by
    /// the next.
    pub fn cargo(&self) -> PathBuf {
        self.root.join("cargo")
    }

    /// The provisioning of the lockfile whose SHA-256 is `lock`: its vendored
    /// registry and git sources and the cargo configuration that names them.
    pub fn vendor(&self, lock: &str) -> PathBuf {
        self.root.join("vendor").join(lock)
    }

    /// The directory builds' workspaces are made in.
    pub fn work(&self) -> PathBuf {
        self.root.join("work")
    }

    /// The copy of the program SDK's workspace snapshot whose digest is
    /// `digest`, which a policy package's program crates are composed into.
    pub fn sdk(&self, digest: &str) -> PathBuf {
        self.root.join("sdk").join(digest)
    }
}

/// The directory one build writes into. It is private to the build and is
/// deleted when the build ends, after the store has published the module.
#[derive(Debug)]
pub struct Workspace {
    directory: tempfile::TempDir,
}

impl Workspace {
    /// A new workspace among the cache's ([`Cache::work`]).
    pub fn new(cache: &Cache) -> Result<Workspace> {
        let work = cache.work();
        std::fs::create_dir_all(&work)?;
        Ok(Workspace {
            directory: tempfile::tempdir_in(work)?,
        })
    }

    pub fn path(&self) -> &Path {
        self.directory.path()
    }
}

/// Builds the module of the package revision installed at `revision` into
/// `workspace` and returns the names of the files it wrote, relative to it:
/// the crate's wasm32 binary as [`MODULE_WASM`], which its host's wasmtime
/// compiles under its own configuration when it loads it.
///
/// `cache` holds cargo's target directory and the vendored sources, and
/// `jobs` is cargo's `--jobs`.
///
/// # Errors
///
/// [`Error::Build`] with cargo's log when cargo fails or reports no wasm32
/// artifact of the crate, and the I/O errors of the workspace.
pub fn build(
    revision: &Path,
    cache: &Cache,
    jobs: usize,
    workspace: &Workspace,
) -> Result<Vec<String>> {
    let built = cargo_build(revision, cache, jobs, workspace)?;
    let output = workspace.path().join(MODULE_WASM);
    std::fs::copy(&built, &output)?;
    Ok(vec![MODULE_WASM.to_owned()])
}

/// A failed build, which the queue names its module path in.
fn failure(message: impl Into<String>) -> Error {
    Error::Build {
        op: String::new(),
        backend: String::new(),
        revision: 0,
        target: String::new(),
        descriptor: String::new(),
        message: message.into(),
    }
}

/// The text of a build's log, or a note that it cannot be read.
fn read_log(log: &Path) -> String {
    std::fs::read_to_string(log).unwrap_or_else(|error| format!("<unreadable: {error}>"))
}

/// Builds the library of the package's crate of its revision's workspace
/// snapshot for wasm32 with cargo, and returns the module cargo reports it
/// wrote.
///
/// The build is `cargo build --release --locked --offline` in the snapshot,
/// against the registry sources the installation vendored for its lockfile:
/// no crate is fetched and no version is chosen, so the module is a function
/// of the revision and the toolchain. What cargo compiled stays in the Build
/// Server's cargo target directory, where the next revision finds the
/// dependencies it shares. The crate is the workspace member whose
/// `package.toml` is the revision's own; the module is read from cargo's JSON
/// messages, not guessed under the target directory.
fn cargo_build(
    revision: &Path,
    cache: &Cache,
    jobs: usize,
    workspace: &Workspace,
) -> Result<PathBuf> {
    let log = workspace.path().join(BUILD_LOG);
    let snapshot = revision.join(crate::snapshot::WORKSPACE);
    let member = crate::snapshot::member(revision).map_err(|error| failure(error.to_string()))?;
    let vendor =
        crate::snapshot::vendored(&snapshot, cache).map_err(|error| failure(error.to_string()))?;

    let messages = workspace.path().join(CARGO_MESSAGES);
    let mut command = crate::toolchain::cargo(&snapshot);
    command
        .args([
            "build",
            "--release",
            "--locked",
            "--offline",
            "--message-format=json-render-diagnostics",
        ])
        .arg("--package")
        .arg(&member.id)
        .arg("--jobs")
        .arg(jobs.to_string())
        .arg("--target-dir")
        .arg(cache.cargo())
        .arg("--config")
        .arg(vendor)
        .args(["--lib", "--target", crate::target::WASM]);
    // The messages are cargo's standard output; its standard error, with the
    // compiler's rendered diagnostics, is the build's log.
    let errors = std::fs::File::create(&log)?;
    let status = command
        .stdout(std::fs::File::create(&messages)?)
        .stderr(errors)
        .status()
        .map_err(|error| failure(format!("{CARGO} cannot be run: {error}")))?;
    if !status.success() {
        return Err(failure(format!(
            "{CARGO} build failed with {status}; its log was:\n{}",
            read_log(&log)
        )));
    }

    let text = std::fs::read_to_string(&messages)?;
    let written = text
        .lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter(|message| {
            message["reason"] == "compiler-artifact" && message["package_id"] == member.id.as_str()
        })
        .find_map(|message| {
            message["filenames"]
                .as_array()?
                .iter()
                .filter_map(serde_json::Value::as_str)
                .find(|file| file.ends_with(".wasm"))
                .map(PathBuf::from)
        });
    written.ok_or_else(|| {
        failure(format!(
            "{CARGO} reported no artifact of {}; its log was:\n{}",
            member.id,
            read_log(&log)
        ))
    })
}
