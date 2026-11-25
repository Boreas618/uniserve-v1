//! The compile environment: the locked Python project that holds the toolchains a kernel source
//! compiles with, and its description.
//!
//! The environment is the locked project `backends/compile/python` of the executable's sysroot
//! ([`crate::sysroot`]). uv creates it, or brings it to the project's lock, the first time a
//! compile job needs it
//! ([`Environment::sync`]), and the cache runs the environment's program,
//! `evoserve-compile toolchain --json`, once and keeps the description ([`Toolchain`]): the
//! versions of Triton, the CuTe DSL, the CUDA toolkit, cuDNN and the host C++ compiler, the
//! environment's distributions, its interpreter and the digest of its compile driver and of the
//! kernel sources' shared library. Every compile job runs through that interpreter with the
//! description passed back in its request, and the description's digest is part of every key
//! ([`crate::Key`]).
//!
//! A host without a sysroot, or whose environment uv cannot create, compiles nothing: it serves
//! what the cache's roots hold, and a module they lack is refused with the reason
//! ([`crate::Error::Toolchain`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::child::{Child, Sink};
use crate::key::hex;
use crate::source::Kind;
use crate::{Error, Result};

/// The compile environment's project, relative to a sysroot.
pub const PROJECT: &str = "backends/compile/python";

/// The program of the compile environment.
pub(crate) const PROGRAM: &str = "evoserve-compile";

/// uv, which creates the environment from its project's lock.
pub(crate) const UV: &str = "uv";

/// The environment's directory in its project: uv's default, the project's own `.venv`.
const DIRECTORY: &str = ".venv";

/// The file in the environment's directory that records the lock the environment was last
/// brought to: the SHA-256 of the project's `uv.lock`, in hexadecimal.
const SYNCED_LOCK: &str = "evoserve-synced-lock";

/// The file in the project that a process holds an exclusive lock of while it decides whether to
/// sync the environment and syncs it. It lies beside the environment's directory rather than in
/// it, because uv creates that directory.
const SYNC_LOCK: &str = ".venv.lock";

/// The compile environment of a sysroot, as uv installs it in the project's own `.venv`.
#[derive(Clone, Debug)]
pub struct Environment {
    /// The environment's program, [`PROGRAM`] in its `bin`.
    program: PathBuf,
    /// The environment's interpreter, which runs every compile job.
    interpreter: PathBuf,
}

impl Environment {
    /// The environment of the sysroot `sysroot`, created, or brought to its project's lock, by
    /// `uv sync --locked`. An environment already brought to that lock is left as it is, so the
    /// processes of one sysroot, on every host that mounts it, share it. The project's directory
    /// is written: the environment, its record and its lock file lie in it.
    ///
    /// uv does not leave every environment at its lock as it is: it reinstalls a distribution
    /// whose wheel states a platform tag uv does not count as the host's (NVIDIA's aarch64
    /// cuSPARSELt wheel states `manylinux2014_sbsa`), and a process that lists the environment's
    /// distributions while another's sync reinstalls one finds a distribution with no metadata.
    /// A sync therefore runs only for a lock the environment does not record ([`SYNCED_LOCK`]),
    /// and the decision and the sync run under an exclusive lock of [`SYNC_LOCK`], which a
    /// process holds on every host that shares the sysroot (`flock`, coherent across a cluster
    /// file system mounted with it).
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] naming why there is no environment: the project's lock cannot be
    /// read or held, uv cannot be run, its sync fails, with what uv said, or the record of the
    /// synced lock cannot be written.
    pub fn sync(sysroot: &Path) -> Result<Self> {
        let project = sysroot.join(PROJECT);
        let directory = project.join(DIRECTORY);
        let environment = Self {
            program: directory.join("bin").join(PROGRAM),
            interpreter: directory.join("bin").join("python"),
        };
        let missing = |message: String| Error::Toolchain {
            kind: None,
            message,
        };

        // The lock the environment is brought to, as the project's `uv.lock` states it; `uv sync
        // --locked` refuses a lock its project does not match, so the lock's bytes stand for
        // every locked distribution.
        let lock = std::fs::read(project.join("uv.lock")).map_err(|error| {
            missing(format!(
                "the compile environment has no lock: {} cannot be read ({error})",
                project.join("uv.lock").display()
            ))
        })?;
        let digest = hex(&Sha256::digest(&lock));

        // Held until the function returns, whichever way: a process that finds the record
        // written by another one's sync waits for that sync first.
        let guard = std::fs::File::create(project.join(SYNC_LOCK))
            .and_then(|file| file.lock().map(|()| file))
            .map_err(|error| {
                missing(format!(
                    "the compile environment cannot be held: {} ({error})",
                    project.join(SYNC_LOCK).display()
                ))
            })?;

        let record = directory.join(SYNCED_LOCK);
        let recorded = std::fs::read_to_string(&record).ok();
        if recorded.as_deref().map(str::trim) == Some(digest.as_str()) {
            drop(guard);
            return Ok(environment);
        }

        // The project's own `.venv`, whatever environment the caller runs in: `uv run` names its
        // own project's environment in `VIRTUAL_ENV`, and `UV_PROJECT_ENVIRONMENT` would move
        // this project's.
        let synced = Command::new(UV)
            .args(["sync", "--locked", "--project"])
            .arg(&project)
            .env_remove("VIRTUAL_ENV")
            .env_remove("UV_PROJECT_ENVIRONMENT")
            .output()
            .map_err(|error| {
                missing(format!(
                    "the compile environment cannot be created: {UV} cannot be run ({error}); \
                     install uv"
                ))
            })?;
        if !synced.status.success() {
            return Err(missing(format!(
                "{UV} sync --locked --project {} failed with {}: {}",
                project.display(),
                synced.status,
                String::from_utf8_lossy(&synced.stderr).trim()
            )));
        }

        // Written whole before it is named, so a reader finds either no record or the complete
        // digest.
        let written = directory.join(format!("{SYNCED_LOCK}.{}", std::process::id()));
        std::fs::write(&written, &digest)
            .and_then(|()| std::fs::rename(&written, &record))
            .map_err(|error| {
                missing(format!(
                    "the lock the compile environment was synced to cannot be recorded in {} \
                     ({error})",
                    record.display()
                ))
            })?;
        drop(guard);
        Ok(environment)
    }

    /// The environment's own toolchain description, read from its program, which runs as a
    /// toolchain child ([`crate::child`]) like every job of the environment: it imports what the
    /// environment holds, and writes nothing but a scratch directory of its own.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] naming why the environment cannot describe itself: its program
    /// cannot be run, fails, runs past its limits, or prints no description.
    pub fn describe(&self) -> Result<Toolchain> {
        let missing = |message: String| Error::Toolchain {
            kind: None,
            message,
        };
        let described = Child::new(&self.program, DESCRIBE_TIMEOUT, DESCRIBE_MEMORY)
            .args(["toolchain", "--json"])
            .stdout(Sink::Capture)
            .stderr(Sink::Capture)
            .run()
            .map_err(|error| {
                missing(format!(
                    "the compile environment cannot be run ({}: {error})",
                    self.program.display()
                ))
            })?;
        if !described.success() {
            return Err(missing(format!(
                "{PROGRAM} toolchain --json ended with {:?}: {}",
                described.outcome,
                String::from_utf8_lossy(&described.stderr).trim()
            )));
        }
        Toolchain::from_json(&described.stdout).map_err(|error| {
            missing(format!(
                "{PROGRAM} printed no toolchain description: {error}"
            ))
        })
    }

    /// The provisioning of `files` of the pinned source `pin` (its published manifest alone when
    /// none) into the cache of pins `cache`, at most `jobs` files fetched at once: the
    /// environment's program, which fetches each file and verifies it against its pin before it
    /// places it, as a toolchain child ended once it runs `timeout` or holds `memory` bytes,
    /// which may write nothing until its caller states where. Each file is passed as one
    /// `--file=<path>` argument, so a path is never read as an option; `pin` is one the caller
    /// checked is a name, which the program refuses unless it pins it.
    pub fn provision(
        &self,
        pin: &str,
        files: &[String],
        cache: &Path,
        jobs: usize,
        timeout: Duration,
        memory: u64,
    ) -> Child {
        let mut cache_option = std::ffi::OsString::from("--cache=");
        cache_option.push(cache);
        Child::new(&self.program, timeout, memory)
            .args(["provision", "--jobs", &jobs.max(1).to_string()])
            .arg(cache_option)
            .args(files.iter().map(|file| format!("--file={file}")))
            .arg(pin)
    }

    /// A compile job: the environment's interpreter running the compile driver in `workspace`,
    /// a toolchain child ended once it runs `timeout` or holds `memory` bytes, which may write
    /// nothing until its caller states where.
    pub fn compile(&self, workspace: &Path, timeout: Duration, memory: u64) -> Child {
        Child::new(&self.interpreter, timeout, memory)
            .current_dir(workspace)
            .args(["-m", "evoserve_compile", "compile"])
    }
}

/// The wall-clock limit of describing the environment: its program imports the environment's
/// compilers once, which takes seconds.
const DESCRIBE_TIMEOUT: Duration = Duration::from_secs(300);

/// The memory limit of describing the environment, whose program imports Triton, the CuTe DSL
/// and the CUDA bindings.
const DESCRIBE_MEMORY: u64 = 8 << 30;

/// A toolchain entry of the environment's description: what the host has, or why it has none.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Entry<T> {
    Available(T),
    Missing(String),
}

impl<T> Entry<T> {
    /// What the host has, or an [`Error::Toolchain`] of `kind` naming why it has none.
    fn require(&self, kind: Kind) -> Result<&T> {
        match self {
            Self::Available(value) => Ok(value),
            Self::Missing(reason) => Err(Error::Toolchain {
                kind: Some(kind),
                message: reason.clone(),
            }),
        }
    }
}

/// The CUDA toolkit the environment resolved through the pkg-config modules of the CUDA release
/// its lock fixes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuda {
    /// nvcc's release and build, such as `13.0.48`.
    pub version: String,
    pub root: PathBuf,
    pub nvcc: PathBuf,
    pub include: PathBuf,
    pub lib: PathBuf,
    /// The driver API's link-time stub library's directory.
    pub stubs: PathBuf,
}

/// The cuDNN the environment resolved: the host distribution package of the release its lock
/// fixes, on the default search paths.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cudnn {
    /// The headers' release, such as `9.12.0`.
    pub version: String,
    pub include: PathBuf,
    pub lib: PathBuf,
}

/// The kernel sources' shared library (`evoserve_kernels`, `backends/compile/python/kernels`) as
/// the environment installs it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kernels {
    /// The SHA-256 of the library's files, in hex: what a source imports and includes, and so
    /// part of every key.
    pub digest: String,
    /// The directory of the C headers the library ships, the include directory of every native
    /// compilation.
    pub include: PathBuf,
}

/// The toolchain description `evoserve-compile toolchain --json` prints
/// (`evoserve_compile.toolchain.Toolchain`), which a compile job is passed back in its request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Toolchain {
    /// The environment's interpreter, which runs every compile job.
    pub interpreter: PathBuf,
    /// The SHA-256 of the compile driver's files, in hex.
    pub driver: String,
    /// The kernel sources' shared library: its digest and its include directory.
    pub kernels: Entry<Kernels>,
    /// Every installed distribution by its normalized name, with its version.
    pub distributions: BTreeMap<String, String>,
    pub triton: Entry<String>,
    pub cute_dsl: Entry<String>,
    pub cuda: Entry<Cuda>,
    pub cudnn: Entry<Cudnn>,
    pub host_compiler: Entry<PathBuf>,
    /// The SHA-256 of what the environment installs beyond the distributions' names and
    /// versions: every distribution's record of its files and every `.pth` file of its site
    /// directories (`evoserve_compile.toolchain.installed`).
    #[serde(default)]
    pub installed: String,
    /// The digest of everything above, which every key carries ([`Toolchain::identity`]);
    /// computed when the description is read, never printed by the environment.
    #[serde(default, skip_serializing)]
    identity: String,
}

impl Toolchain {
    /// Parses a JSON toolchain description printed by the compile environment and computes its
    /// [`Self::identity`].
    fn from_json(bytes: &[u8]) -> std::result::Result<Self, serde_json::Error> {
        let mut toolchain: Self = serde_json::from_slice(bytes)?;
        toolchain.identity = toolchain.digest();
        Ok(toolchain)
    }

    /// What every module compiled through this environment is compiled by, as one digest: the
    /// compile driver, the kernel sources' shared library, the version of every compiler and
    /// library the environment describes, its distributions, and what it installs. A build
    /// module may use any of them (a CuTe DSL kernel linked by nvcc, FlashInfer's sources), so a
    /// change of any is another key.
    pub fn identity(&self) -> &str {
        &self.identity
    }

    /// Whether the environment holds the compiler of `kind`.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] naming why the host has none.
    pub fn require(&self, kind: Kind) -> Result<()> {
        match kind {
            Kind::Triton => self.triton.require(kind).map(|_| ()),
            Kind::CuteDsl => self
                .cute_dsl
                .require(kind)
                .and_then(|_| self.cuda.require(kind))
                .map(|_| ()),
            Kind::Nvcc => self.cuda.require(kind).map(|_| ()),
        }
    }

    fn digest(&self) -> String {
        let mut described = self.clone();
        described.identity = String::new();
        // The interpreter's and the libraries' paths are where this host installed them, which
        // the versions and digests already name; a key is the same on every host that holds the
        // same toolchain.
        described.interpreter = PathBuf::new();
        let text = format!(
            "driver {}; kernels {}; triton {}; cute_dsl {}; cuda {}; cudnn {}; distributions {:?}; \
             installed {}",
            described.driver,
            match &described.kernels {
                Entry::Available(kernels) => kernels.digest.as_str(),
                Entry::Missing(_) => "none",
            },
            version(&described.triton),
            version(&described.cute_dsl),
            match &described.cuda {
                Entry::Available(cuda) => cuda.version.as_str(),
                Entry::Missing(_) => "none",
            },
            match &described.cudnn {
                Entry::Available(cudnn) => cudnn.version.as_str(),
                Entry::Missing(_) => "none",
            },
            described.distributions,
            described.installed,
        );
        hex(&Sha256::digest(text.as_bytes()))
    }
}

/// A compiler's version, or `none`.
fn version(entry: &Entry<String>) -> &str {
    match entry {
        Entry::Available(version) => version,
        Entry::Missing(_) => "none",
    }
}
