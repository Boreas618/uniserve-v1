//! The compile environment: the locked Python project that holds the toolchains a kernel source
//! compiles with, and its description.
//!
//! The environment is the locked project `backends/builder/python` of the executable's sysroot
//! ([`crate::sysroot`]). uv creates it, or brings it to the project's lock, the first time a
//! compile job needs it
//! ([`Environment::sync`]), and the cache runs the environment's program,
//! `hlse-compile toolchain --json`, once and keeps the description ([`Toolchain`]): the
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
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::child::{Child, Sink};
use crate::key::{Toolchains, hex};
use crate::source::Kind;
use crate::{Error, Result};

/// The compile environment's project, relative to a sysroot.
pub const PROJECT: &str = "backends/builder/python";

/// The program of the compile environment.
const PROGRAM: &str = "hlse-compile";

/// uv, which creates the environment from its project's lock.
const UV: &str = "uv";

/// The environment's directory in its project: uv's default, the project's own `.venv`.
const DIRECTORY: &str = ".venv";

/// The file in the environment's directory that records the lock the environment was last
/// brought to and found complete at: the SHA-256 of the project's `uv.lock`, in hexadecimal. It
/// is written only once every installed distribution holds every file its `RECORD` states
/// ([`incomplete`]), so an environment that records the project's lock is whole.
const COMPLETE_LOCK: &str = "hlse-complete-lock";

/// The file in the project that a process holds an exclusive lock of while it decides whether to
/// sync the environment and syncs it. It lies beside the environment's directory rather than in
/// it, because uv creates that directory.
const SYNC_LOCK: &str = ".venv.lock";

/// The compile environment of a sysroot, as uv installs it in the project's own `.venv`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
    /// A sync therefore runs only for a lock the environment does not record ([`COMPLETE_LOCK`]),
    /// and the decision and the sync run under an exclusive lock of [`SYNC_LOCK`], which a
    /// process holds on every host that shares the sysroot (`flock`, coherent across a cluster
    /// file system mounted with it).
    ///
    /// A sync that ends before uv does (its process killed with the start that ran it) leaves
    /// distributions whose metadata is in place and whose files are not all there, and uv counts
    /// a distribution whose metadata is in place as installed: the next `uv sync` succeeds over
    /// them. So uv's success is not what the record states. After the sync the environment's
    /// distributions are checked against their `RECORD`s ([`incomplete`]); each one that lacks a
    /// file is installed again (`--reinstall-package`), and the lock is recorded only once none
    /// lacks one.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] naming why there is no environment: the project's lock cannot be
    /// read or held, uv cannot be run, its sync fails, with what uv said, a distribution is
    /// still incomplete after it is installed again, or the record of the lock cannot be
    /// written.
    pub fn sync(sysroot: &Path) -> Result<Self> {
        Self::sync_with(sysroot, Path::new(UV))
    }

    /// [`Self::sync`] with the uv executable `uv`.
    fn sync_with(sysroot: &Path, uv: &Path) -> Result<Self> {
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

        let record = directory.join(COMPLETE_LOCK);
        let recorded = std::fs::read_to_string(&record).ok();
        if recorded.as_deref().map(str::trim) == Some(digest.as_str()) {
            drop(guard);
            return Ok(environment);
        }

        // Default concurrency scales with available host parallelism while keeping background
        // environment sync restrained beside serving workloads.
        let concurrency = default_sync_concurrency();
        let limits = EnvironmentLimits::default();
        let sync_timeout = limits.sync_timeout;
        let sync = |reinstall: &[String]| -> Result<()> {
            let mut command = Command::new(uv);
            command
                .args(["sync", "--locked", "--project"])
                .arg(&project)
                .args(
                    reinstall
                        .iter()
                        .flat_map(|name| ["--reinstall-package", name.as_str()]),
                )
                .env_remove("VIRTUAL_ENV")
                .env_remove("UV_PROJECT_ENVIRONMENT")
                .env("RAYON_NUM_THREADS", concurrency.to_string())
                .env("UV_CONCURRENT_INSTALLS", concurrency.to_string())
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::piped());
            // SAFETY: `lower_child_priority` executes only async-signal-safe Linux syscalls
            // (`setpriority`, `sched_setscheduler`, `ioprio_set`) in the freshly forked child.
            unsafe {
                command.pre_exec(|| {
                    crate::child::lower_child_priority();
                    Ok(())
                });
            }
            let child = command.spawn().map_err(|error| {
                missing(format!(
                    "the compile environment cannot be created: {} cannot be run ({error}); \
                     install uv",
                    uv.display()
                ))
            })?;
            let child_pid = child.id();
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(child.wait_with_output());
            });
            let synced = match rx.recv_timeout(sync_timeout) {
                Ok(output) => output.map_err(|error| {
                    missing(format!(
                        "the compile environment cannot be created: waiting for {} failed \
                         ({error})",
                        uv.display()
                    ))
                })?,
                Err(_) => {
                    // SAFETY: kills the spawned `uv` child process whose PID we still hold.
                    unsafe {
                        libc::kill(child_pid as libc::pid_t, libc::SIGKILL);
                    }
                    return Err(missing(format!(
                        "{} sync --locked --project {} timed out after {}s",
                        uv.display(),
                        project.display(),
                        sync_timeout.as_secs()
                    )));
                }
            };
            if !synced.status.success() {
                return Err(missing(format!(
                    "{} sync --locked --project {} failed with {}: {}",
                    uv.display(),
                    project.display(),
                    synced.status,
                    String::from_utf8_lossy(&synced.stderr).trim()
                )));
            }
            Ok(())
        };
        sync(&[])?;

        // A distribution an interrupted sync left without some of its files is installed again,
        // once; one still incomplete after that is an environment uv cannot make whole.
        let partial = incomplete(&directory).map_err(|error| {
            missing(format!(
                "inspecting the compile environment {} failed ({error})",
                directory.display()
            ))
        })?;
        if !partial.is_empty() {
            tracing::warn!(
                distributions = ?partial,
                "the compile environment holds distributions without all their files; \
                 installing them again"
            );
            sync(&partial)?;
            let partial = incomplete(&directory).map_err(|error| {
                missing(format!(
                    "inspecting the compile environment {} failed ({error})",
                    directory.display()
                ))
            })?;
            if !partial.is_empty() {
                return Err(missing(format!(
                    "the compile environment {} holds distributions without all the files \
                     their RECORD states after they were installed again: {}",
                    directory.display(),
                    partial.join(", ")
                )));
            }
        }

        // Written whole, fsynced, and renamed under a globally unique staged name so concurrent
        // NFS hosts never collide and crashes never leave a half-written record.
        let written = directory.join(format!(".{COMPLETE_LOCK}.{}", crate::seal::unique_tag()));
        let persisted = std::fs::File::create(&written)
            .and_then(|mut file| {
                use std::io::Write as _;
                file.write_all(digest.as_bytes())
                    .and_then(|()| file.sync_all())
            })
            .and_then(|()| std::fs::rename(&written, &record))
            .and_then(|()| crate::seal::sync_dir(&directory));
        if let Err(error) = persisted {
            let _ = std::fs::remove_file(&written);
            return Err(missing(format!(
                "the lock the compile environment was synced to cannot be recorded in {} \
                 ({error})",
                record.display()
            )));
        }
        drop(guard);
        Ok(environment)
    }

    /// The compile environment of the sysroot `sysroot` brought to its lock ([`Self::sync`])
    /// with the toolchain it describes ([`Self::describe`]): what [`crate::Jobs`] compiles with.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] for no sysroot, and as [`Self::sync`] and [`Self::describe`].
    pub fn of(sysroot: Option<&Path>) -> Result<(Self, Toolchain)> {
        let sysroot = sysroot.ok_or_else(|| Error::Toolchain {
            kind: None,
            message: "no sysroot holds a compile environment".to_owned(),
        })?;
        let environment = Self::sync(sysroot)?;
        let toolchain = environment.describe()?;
        Ok((environment, toolchain))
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
        let limits = EnvironmentLimits::default();
        self.describe_with_limits(limits)
    }

    /// As [`Self::describe`], using explicit wall-clock and memory limits.
    pub fn describe_with_limits(&self, limits: EnvironmentLimits) -> Result<Toolchain> {
        let missing = |message: String| Error::Toolchain {
            kind: None,
            message,
        };
        let described = Child::new(
            &self.program,
            limits.describe_timeout,
            limits.describe_memory,
        )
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
            .args(["-m", "hlse_compile", "compile"])
    }
}

/// Resource bounds for environment synchronization and toolchain discovery, derived from host
/// resources by default and overridable by callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnvironmentLimits {
    pub sync_timeout: Duration,
    pub describe_timeout: Duration,
    pub describe_memory: u64,
}

impl Default for EnvironmentLimits {
    fn default() -> Self {
        // Reserve at most half of currently available host RAM for describing the Python
        // toolchain so small hosts never get an impossible ceiling and large hosts are bounded.
        let describe_memory =
            crate::child::available_memory().map_or(0, |avail| (avail / 2).max(1));
        Self {
            sync_timeout: Duration::from_secs(600),
            describe_timeout: Duration::from_secs(300),
            describe_memory,
        }
    }
}

/// Derives background `uv sync` parallelism from available host CPUs without saturating a host.
fn default_sync_concurrency() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1);
    (cpus / 4).max(1)
}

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

/// The kernel sources' shared library (`hlse_kernels`, `backends/builder/python/kernels`) as
/// the environment installs it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Kernels {
    /// The SHA-256 of every file in the library (Python modules and C ABI headers), in hex: used
    /// for native CUDA and CuTe DSL compilations.
    pub digest: String,
    /// The directory of the C headers the library ships, the include directory of every native
    /// compilation.
    pub include: PathBuf,
    /// The SHA-256 of the library's non-header Python files, in hex: used for Triton
    /// compilations, which never read C ABI headers. Falls back to [`Self::digest`] when empty.
    #[serde(default)]
    pub python_digest: String,
}

/// The toolchain description `hlse-compile toolchain --json` prints
/// (`hlse_compile.toolchain.Toolchain`), which a compile job is passed back in its request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Toolchain {
    /// The environment's interpreter, which runs every compile job.
    pub interpreter: PathBuf,
    /// The SHA-256 of the compile driver's files, in hex.
    pub driver: String,
    /// Per-compiler-kind digests of the compile driver's relevant files, keyed by [`Kind::name`]
    /// (`triton`, `cute_dsl`, `cuda`).
    #[serde(default)]
    pub drivers: BTreeMap<String, String>,
    /// The kernel sources' shared library: its digests and its include directory.
    pub kernels: Entry<Kernels>,
    /// Every installed distribution by its normalized name, with its version.
    pub distributions: BTreeMap<String, String>,
    pub triton: Entry<String>,
    pub cute_dsl: Entry<String>,
    pub cuda: Entry<Cuda>,
    pub cudnn: Entry<Cudnn>,
    pub host_compiler: Entry<PathBuf>,
    /// The SHA-256 of what the environment installs beyond the distributions' names and
    /// versions: every distribution's normalized record of its files and every normalized `.pth`
    /// file of its site directories (`hlse_compile.toolchain.installed`).
    #[serde(default)]
    pub installed: String,
    /// The combined and per-kind identities computed when the description is read, never printed
    /// by the environment.
    #[serde(default, skip_serializing)]
    identities: Toolchains,
}

impl Toolchain {
    /// Parses a JSON toolchain description printed by the compile environment and computes its
    /// combined and per-kind identities ([`Self::identities`]).
    fn from_json(bytes: &[u8]) -> std::result::Result<Self, serde_json::Error> {
        let mut toolchain: Self = serde_json::from_slice(bytes)?;
        toolchain.rebuild_identities();
        Ok(toolchain)
    }

    /// Recomputes the combined and per-kind identities (`identities` is skipped during
    /// serialization so a child process deserializing a pre-resolved [`Toolchain`] calls this
    /// before passing it to [`crate::Jobs::new`]).
    pub fn rebuild_identities(&mut self) {
        self.identities = self.compute_identities();
    }

    /// What every module compiled through this environment is compiled by, as one combined digest
    /// covering every compiler, driver, shared library, and installed distribution.
    pub fn identity(&self) -> &str {
        &self.identities.all
    }

    /// Both the combined identity and the per-compiler-kind identities of this environment.
    pub fn identities(&self) -> &Toolchains {
        &self.identities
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

    fn compute_identities(&self) -> Toolchains {
        let driver_for = |kind: Kind| -> &str {
            self.drivers
                .get(kind.name())
                .map_or(self.driver.as_str(), String::as_str)
        };
        let kernels_all = match &self.kernels {
            Entry::Available(kernels) => kernels.digest.as_str(),
            Entry::Missing(_) => "none",
        };
        let kernels_python = match &self.kernels {
            Entry::Available(kernels) if !kernels.python_digest.is_empty() => {
                kernels.python_digest.as_str()
            }
            Entry::Available(kernels) => kernels.digest.as_str(),
            Entry::Missing(_) => "none",
        };
        let cuda_ver = match &self.cuda {
            Entry::Available(cuda) => cuda.version.as_str(),
            Entry::Missing(_) => "none",
        };
        let cudnn_ver = match &self.cudnn {
            Entry::Available(cudnn) => cudnn.version.as_str(),
            Entry::Missing(_) => "none",
        };

        // Canonical deterministic encoding of `self.distributions` (never Rust's `Debug` format,
        // which is not a stability contract across compiler versions).
        let distributions = canonical_distributions(&self.distributions);

        // The interpreter's and the libraries' paths are where this host installed them, which
        // the versions and digests already name; a key is the same on every host and sysroot path
        // that holds the same toolchain.
        let all_text = format!(
            "driver {}; kernels {}; triton {}; cute_dsl {}; cuda {}; cudnn {}; distributions {}; \
             installed {}",
            self.driver,
            kernels_all,
            version(&self.triton),
            version(&self.cute_dsl),
            cuda_ver,
            cudnn_ver,
            distributions,
            self.installed,
        );
        let triton_text = format!(
            "kind triton; driver {}; kernels {}; triton {}; distributions {}; installed {}",
            driver_for(Kind::Triton),
            kernels_python,
            version(&self.triton),
            distributions,
            self.installed,
        );
        let cute_dsl_text = format!(
            "kind cute_dsl; driver {}; kernels {}; cute_dsl {}; cuda {}; cudnn {}; distributions {}; \
             installed {}",
            driver_for(Kind::CuteDsl),
            kernels_all,
            version(&self.cute_dsl),
            cuda_ver,
            cudnn_ver,
            distributions,
            self.installed,
        );
        let cuda_text = format!(
            "kind cuda; driver {}; kernels {}; cuda {}; cudnn {}; distributions {}; installed {}",
            driver_for(Kind::Nvcc),
            kernels_all,
            cuda_ver,
            cudnn_ver,
            distributions,
            self.installed,
        );

        Toolchains {
            all: hex(&Sha256::digest(all_text.as_bytes())),
            triton: Some(hex(&Sha256::digest(triton_text.as_bytes()))),
            cute_dsl: Some(hex(&Sha256::digest(cute_dsl_text.as_bytes()))),
            cuda: Some(hex(&Sha256::digest(cuda_text.as_bytes()))),
        }
    }
}

/// Canonical key=value encoding of a `BTreeMap` of distribution versions for stable hashing.
fn canonical_distributions(distributions: &BTreeMap<String, String>) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (name, ver) in distributions {
        if !out.is_empty() {
            out.push(',');
        }
        let _ = write!(out, "{}={}", name.escape_default(), ver.escape_default());
    }
    out
}

/// A compiler's version, or `none`.
fn version(entry: &Entry<String>) -> &str {
    match entry {
        Entry::Available(version) => version,
        Entry::Missing(_) => "none",
    }
}

/// The names of the distributions installed in the environment `directory` that do not hold
/// all their files, in the order their metadata directories sort: each `*.dist-info` directory
/// of the environment's `lib/<python>/site-packages` that lacks its `INSTALLER` (the file uv
/// writes once a distribution's files are in place) or its `RECORD`, or one of whose `RECORD`
/// rows names a path that is not there. A distribution is named as its `METADATA` names it, or
/// else by its directory's name before the version.
///
/// Propagates directory-read I/O errors so a transient filesystem failure cannot misclassify a
/// broken environment as complete.
fn incomplete(directory: &Path) -> std::io::Result<Vec<String>> {
    let lib = directory.join("lib");
    let entries = match std::fs::read_dir(&lib) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut site_packages_dirs = Vec::new();
    for entry in entries {
        let candidate = entry?.path().join("site-packages");
        if candidate.is_dir() {
            site_packages_dirs.push(candidate);
        }
    }

    let mut partial = Vec::new();
    for site_packages in site_packages_dirs {
        let mut metadata: Vec<PathBuf> = Vec::new();
        for entry in std::fs::read_dir(&site_packages)? {
            let path = entry?.path();
            if path
                .extension()
                .is_some_and(|extension| extension == "dist-info")
            {
                metadata.push(path);
            }
        }
        metadata.sort();

        for dist_info in metadata {
            let whole = dist_info.join("INSTALLER").is_file()
                && std::fs::read_to_string(dist_info.join("RECORD"))
                    .is_ok_and(|record| record.lines().all(|row| holds(&site_packages, row)));
            if !whole {
                partial.push(distribution(&dist_info));
            }
        }
    }
    Ok(partial)
}

/// Whether the environment holds the path the `RECORD` row `row` (`path,hash,size`, the path
/// relative to `site_packages` and quoted when it holds a comma) states.
fn holds(site_packages: &Path, row: &str) -> bool {
    if row.trim().is_empty() {
        return true;
    }
    // The hash and the size hold no comma, so the path is what precedes the last two.
    let Some(path) = row.rsplitn(3, ',').nth(2) else {
        return false;
    };
    let path = match path
        .strip_prefix('"')
        .and_then(|path| path.strip_suffix('"'))
    {
        Some(quoted) => quoted.replace("\"\"", "\""),
        None => path.to_owned(),
    };
    std::fs::symlink_metadata(site_packages.join(path)).is_ok()
}

/// The name the distribution of the metadata directory `dist_info` is installed by: its
/// `METADATA`'s `Name`, or the directory's name before its version.
fn distribution(dist_info: &Path) -> String {
    let named = std::fs::read_to_string(dist_info.join("METADATA"))
        .ok()
        .and_then(|metadata| {
            metadata
                .lines()
                .take_while(|line| !line.is_empty())
                .find_map(|line| line.strip_prefix("Name:"))
                .map(|name| name.trim().to_owned())
        });
    named.unwrap_or_else(|| {
        let stem = dist_info
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        stem.split('-').next().unwrap_or_default().to_owned()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_toolchain_json(
        cuda_driver: &str,
        triton_driver: &str,
        kernels_all: &str,
        kernels_python: &str,
        cuda_version: &str,
    ) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "interpreter": "/env/bin/python",
            "driver": format!("all-{cuda_driver}-{triton_driver}"),
            "drivers": {
                "triton": triton_driver,
                "cute_dsl": format!("cute-{cuda_driver}"),
                "cuda": cuda_driver,
            },
            "kernels": {
                "available": {
                    "digest": kernels_all,
                    "python_digest": kernels_python,
                    "include": "/env/include",
                }
            },
            "distributions": {"triton": "3.7.1"},
            "triton": {"available": "3.7.1"},
            "cute_dsl": {"available": "4.8.0"},
            "cuda": {
                "available": {
                    "version": cuda_version,
                    "root": "/cuda",
                    "nvcc": "/cuda/bin/nvcc",
                    "include": "/cuda/include",
                    "lib": "/cuda/lib",
                    "stubs": "/cuda/lib/stubs",
                }
            },
            "cudnn": {
                "available": {
                    "version": "9.20.0",
                    "include": "/cudnn/include",
                    "lib": "/cudnn/lib",
                }
            },
            "host_compiler": {"available": "/usr/bin/c++"},
            "installed": "same-installed",
        }))
        .unwrap()
    }

    #[test]
    fn per_kind_identities_isolate_cuda_changes_from_triton_and_vice_versa() {
        let base = Toolchain::from_json(&sample_toolchain_json(
            "cuda-v1",
            "triton-v1",
            "kern-all-v1",
            "kern-py-v1",
            "13.0.48",
        ))
        .unwrap();
        let cuda_changed = Toolchain::from_json(&sample_toolchain_json(
            "cuda-v2",
            "triton-v1",
            "kern-all-v2",
            "kern-py-v1",
            "13.0.88",
        ))
        .unwrap();
        let triton_changed = Toolchain::from_json(&sample_toolchain_json(
            "cuda-v1",
            "triton-v2",
            "kern-all-v1",
            "kern-py-v1",
            "13.0.48",
        ))
        .unwrap();

        assert_eq!(
            base.identities().for_kind(Kind::Triton),
            cuda_changed.identities().for_kind(Kind::Triton),
            "CUDA driver, C header, and nvcc changes must not alter Triton identity"
        );
        assert_ne!(
            base.identities().for_kind(Kind::Nvcc),
            cuda_changed.identities().for_kind(Kind::Nvcc)
        );
        assert_ne!(
            base.identities().for_kind(Kind::CuteDsl),
            cuda_changed.identities().for_kind(Kind::CuteDsl)
        );

        assert_eq!(
            base.identities().for_kind(Kind::Nvcc),
            triton_changed.identities().for_kind(Kind::Nvcc),
            "Triton driver changes must not alter CUDA identity"
        );
        assert_eq!(
            base.identities().for_kind(Kind::CuteDsl),
            triton_changed.identities().for_kind(Kind::CuteDsl),
            "Triton driver changes must not alter CuTe DSL identity"
        );
        assert_ne!(
            base.identities().for_kind(Kind::Triton),
            triton_changed.identities().for_kind(Kind::Triton)
        );
    }

    /// A sysroot whose compile environment holds the distribution `pkg` without all its files:
    /// its metadata is in place, and of the files its `RECORD` states, `pkg/kernels.py` is not
    /// there; its `INSTALLER` is written when `installer` holds (a whole install whose file was
    /// removed since) and not otherwise (an install a killed sync left). `uv` stands in for uv at
    /// the process boundary: a sync changes nothing over a distribution whose metadata is in
    /// place, as uv's does, and a sync that names `pkg` to install again writes its files when
    /// `reinstalls` holds.
    fn partial(root: &Path, installer: bool, reinstalls: bool) -> (PathBuf, PathBuf) {
        let sysroot = root.join("sysroot");
        let project = sysroot.join(PROJECT);
        let site_packages = project.join(".venv/lib/python3.12/site-packages");
        let dist_info = site_packages.join("pkg-1.0.dist-info");
        std::fs::create_dir_all(&dist_info).unwrap();
        std::fs::create_dir_all(site_packages.join("pkg")).unwrap();
        std::fs::write(project.join("uv.lock"), "stand-in lock\n").unwrap();
        std::fs::write(
            dist_info.join("METADATA"),
            "Metadata-Version: 2.4\nName: pkg\n\n",
        )
        .unwrap();
        std::fs::write(
            dist_info.join("RECORD"),
            "pkg/__init__.py,sha256=a,5\npkg/kernels.py,sha256=b,7\n\
             pkg-1.0.dist-info/METADATA,,\npkg-1.0.dist-info/RECORD,,\n",
        )
        .unwrap();
        std::fs::write(site_packages.join("pkg/__init__.py"), "init\n").unwrap();
        if installer {
            std::fs::write(dist_info.join("INSTALLER"), "uv\n").unwrap();
        }

        let install = if reinstalls {
            format!(
                "printf 'kernel\\n' > {kernels}\nprintf 'uv\\n' > {installer}\n",
                kernels = site_packages.join("pkg/kernels.py").display(),
                installer = dist_info.join("INSTALLER").display(),
            )
        } else {
            String::new()
        };
        let uv = root.join("uv");
        let script = format!(
            "#!/bin/sh\nfor argument; do\n    if [ \"$argument\" = --reinstall-package ]; then\n\
             {install}        exit 0\n    fi\ndone\nexit 0\n"
        );
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::write(&uv, script).unwrap();
            std::fs::set_permissions(&uv, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        (sysroot, uv)
    }

    /// Syncs the environment of `sysroot` with the stand-in `uv` and asserts that `pkg` holds
    /// its files again and that the project's lock is recorded.
    fn assert_made_whole(sysroot: &Path, uv: &Path) {
        Environment::sync_with(sysroot, uv).unwrap();

        let project = sysroot.join(PROJECT);
        let kernels = project.join(".venv/lib/python3.12/site-packages/pkg/kernels.py");
        assert_eq!(std::fs::read_to_string(kernels).unwrap(), "kernel\n");
        let recorded = std::fs::read_to_string(project.join(".venv").join(COMPLETE_LOCK)).unwrap();
        let lock = std::fs::read(project.join("uv.lock")).unwrap();
        assert_eq!(recorded, hex(&Sha256::digest(&lock)));
    }

    #[test]
    fn a_distribution_an_interrupted_sync_left_without_its_files_is_installed_again() {
        let root = tempfile::tempdir().unwrap();
        let (sysroot, uv) = partial(root.path(), false, true);
        assert_made_whole(&sysroot, &uv);
    }

    #[test]
    fn a_distribution_missing_a_path_its_record_lists_is_installed_again() {
        let root = tempfile::tempdir().unwrap();
        let (sysroot, uv) = partial(root.path(), true, true);
        assert_made_whole(&sysroot, &uv);
    }

    #[test]
    fn an_environment_that_stays_incomplete_records_no_lock_and_is_refused() {
        for installer in [false, true] {
            let root = tempfile::tempdir().unwrap();
            let (sysroot, uv) = partial(root.path(), installer, false);

            let error = Environment::sync_with(&sysroot, &uv).unwrap_err();

            assert!(error.to_string().contains("pkg"), "{error}");
            let record = sysroot.join(PROJECT).join(".venv").join(COMPLETE_LOCK);
            assert!(!record.exists());
        }
    }
}
