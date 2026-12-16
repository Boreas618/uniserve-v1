//! Compile jobs: what compiles a module the cache's roots lack, outside the process that asks.
//!
//! Each compilation is a process of its own, the compile environment's interpreter running the
//! compile driver ([`crate::Environment::compile`]) in a workspace that holds the source's files,
//! so a compiler's crash, its memory and its time are never the serving engine's. The jobs of a
//! host are bounded under the toolchain confinement assumption (a toolchain child ends within its
//! time and memory limits and writes files only in its working directories):
//!
//! - **in parallelism**: a job runs only while it holds one of the host's `max_jobs` slots, a
//!   lock file of the host's job directory (`flock`), so every process of the host that compiles
//!   (the engines of every deployment, a prebuild) shares one bound;
//! - **in admission & runtime memory**: a job starts only when the host's available memory, less
//!   the reserve the host keeps for serving (`host_reserve`), holds the peak one job of its
//!   toolchain reserves (`peak_memory`), and every process of the job is killed once their
//!   resident memory together exceeds that peak;
//! - **in time**: every process of the job is killed once the job runs past its configured
//!   deadline (`builder_config.timeout`), and when the job's program exits, whatever it left
//!   running;
//! - **in filesystem scope**: the job writes only its workspace, its output directory and the
//!   record of its misses, and reads every file but the base's sealing keys: the job is a
//!   toolchain child ([`crate::child`]), which the kernel confines. The base writes the
//!   source's files into the workspace itself, every path validated to stay strictly inside it
//!   (rejecting absolute paths, `..` traversal, NUL bytes, and symlink escapes).
//!
//! The cache of pinned third-party sources is shared by every job of the host, so a job only
//! reads it: a job that misses a pinned file records the miss and fails, and the base provisions
//! what it missed with the environment's own program (`python -m hlse_compile provision`, which runs
//! nothing of a package and verifies every file against its pin as it writes it) and runs the
//! job again until no new misses are reported. No job can change a pinned file another job
//! verified and uses.
//!
//! The parallelism, memory and time bounds are the deployment's options of the builder
//! (`builder_config`, [`proto::config::BuilderConfig`]).
//!
//! A key is compiled once whichever process asks first ([`crate::Cache::hold`]), and the module
//! is sealed and published atomically into the writable root ([`crate::Cache::publish`]).

use std::collections::BTreeSet;
use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt as _;
use std::path::{Component, Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use hlse::compute::{Constant, Source, Value};
use proto::config::{BuilderConfig, PeakMemory};
use serde::{Deserialize, Serialize};

use crate::cache::{BuildRecord, Cache};
use crate::child::{Cancellation, ChildExit, Sink};
use crate::environment::{Environment, Toolchain};
use crate::key::{Build, Key};
use crate::source::{File as SourceFile, JsonValue, Kind};
use crate::target::Target;
use crate::{Error, Result};

/// The optional explicit memory reservation override of one compile job of toolchain `kind` under
/// `peak_memory`.
const fn peak(peak_memory: &PeakMemory, kind: Kind) -> Option<u64> {
    match kind {
        Kind::Triton => peak_memory.triton,
        Kind::CuteDsl => peak_memory.cute_dsl,
        Kind::Nvcc => peak_memory.cuda,
    }
}

/// Event-driven intra-process wakeup hub for host compile slots: waiters register a non-blocking
/// self-pipe write descriptor so they can `poll(2)` simultaneously on intra-process slot releases
/// and cross-process Linux `inotify` events on the `slots` lock directory (zero polling).
struct SlotWake {
    state: Mutex<(u64, Vec<RawFd>)>,
}

impl SlotWake {
    fn new() -> Self {
        Self {
            state: Mutex::new((0, Vec::new())),
        }
    }

    fn generation(&self) -> u64 {
        service::lock(&self.state).0
    }

    /// Registers `write_fd` if generation still equals `seen`, returning `true` when registered
    /// (caller should enter `poll`) or `false` if a release already occurred since `seen`.
    fn register_if_unchanged(&self, seen: u64, write_fd: RawFd) -> bool {
        let mut state = service::lock(&self.state);
        if state.0 != seen {
            return false;
        }
        state.1.push(write_fd);
        true
    }

    fn unregister(&self, write_fd: RawFd) {
        let mut state = service::lock(&self.state);
        if let Some(pos) = state.1.iter().position(|&fd| fd == write_fd) {
            state.1.swap_remove(pos);
        }
    }

    fn notify_all(&self) {
        let mut state = service::lock(&self.state);
        state.0 = state.0.wrapping_add(1);
        let byte = 1_u8;
        for &fd in &state.1 {
            // SAFETY: every registered `fd` stays open until its waiter unregisters it before
            // dropping the pipe; `O_NONBLOCK` ensures `write` never blocks under the lock.
            let _ = unsafe { libc::write(fd, (&raw const byte).cast(), 1) };
        }
    }
}

/// Opens a non-blocking `O_CLOEXEC` self-pipe pair `(read, write)`.
fn wakeup_pipe() -> std::io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as RawFd; 2];
    // SAFETY: `pipe2` writes two fresh file descriptors on success.
    if unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: both descriptors are newly created and owned exclusively here.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

/// Opens a Linux `inotify` descriptor watching `slots` for cross-process lock file closes
/// (`IN_CLOSE_WRITE | IN_DELETE`), waking waiters immediately when another process releases a slot.
fn watch_slots_dir(slots: &Path) -> std::io::Result<OwnedFd> {
    let c_path = CString::new(slots.as_os_str().as_bytes()).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "slots directory path holds a NUL byte",
        )
    })?;
    // SAFETY: `inotify_init1` creates a fresh non-blocking close-on-exec descriptor.
    let raw = unsafe { libc::inotify_init1(libc::IN_NONBLOCK | libc::IN_CLOEXEC) };
    if raw < 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: `raw` is exclusively owned here.
    let fd = unsafe { OwnedFd::from_raw_fd(raw) };
    // SAFETY: `c_path` is a valid NUL-terminated path and `fd` is a valid inotify instance.
    let wd = unsafe {
        libc::inotify_add_watch(
            fd.as_raw_fd(),
            c_path.as_ptr(),
            libc::IN_CLOSE_WRITE | libc::IN_DELETE,
        )
    };
    if wd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(fd)
}

fn drain_nonblocking(fd: RawFd) {
    // At least `sizeof(struct inotify_event) + NAME_MAX + 1` (272 bytes on Linux) so `read(2)` on
    // an `inotify` descriptor never fails with `EINVAL` for any valid filename.
    let mut buf = [0_u8; 512];
    loop {
        // SAFETY: `fd` is an open non-blocking descriptor; reads into stack buffer.
        let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            break;
        }
    }
}

/// Validates that `relative` stays strictly inside `workspace` without absolute paths, parent
/// directory traversal (`..`), NUL bytes, or symlinks along any prefix or target component
/// (toolchain confinement).
///
/// Returns the validated destination path inside `workspace`.
///
/// # Errors
///
/// Returns [`Error::WorkspacePath`] when `relative` is empty, absolute, contains `..`, contains a
/// NUL byte, or traverses a symlink; returns [`Error::Io`] if `workspace` cannot be canonicalized.
pub fn validate_workspace_path(workspace: &Path, relative: &str) -> Result<PathBuf> {
    if relative.is_empty() {
        return Err(Error::WorkspacePath {
            path: relative.to_owned(),
            reason: "empty source path".to_owned(),
        });
    }
    if relative.as_bytes().contains(&0) {
        return Err(Error::WorkspacePath {
            path: relative.to_owned(),
            reason: "path contains a NUL byte".to_owned(),
        });
    }

    let rel = Path::new(relative);
    if rel.is_absolute() {
        return Err(Error::WorkspacePath {
            path: relative.to_owned(),
            reason: "absolute paths are forbidden inside a compile workspace".to_owned(),
        });
    }

    let mut clean = PathBuf::new();
    for component in rel.components() {
        match component {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(Error::WorkspacePath {
                    path: relative.to_owned(),
                    reason: "parent traversal (`..`) escapes the compile workspace".to_owned(),
                });
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(Error::WorkspacePath {
                    path: relative.to_owned(),
                    reason: "root or prefix components are forbidden".to_owned(),
                });
            }
        }
    }

    if clean.as_os_str().is_empty() {
        return Err(Error::WorkspacePath {
            path: relative.to_owned(),
            reason: "path resolves to the workspace directory itself".to_owned(),
        });
    }

    let canonical_workspace =
        std::fs::canonicalize(workspace).map_err(|error| Error::io(workspace, error))?;
    let mut cursor = canonical_workspace.clone();
    for component in clean.components() {
        cursor.push(component);
        match std::fs::symlink_metadata(&cursor) {
            Ok(metadata) => {
                if metadata.file_type().is_symlink() {
                    return Err(Error::WorkspacePath {
                        path: relative.to_owned(),
                        reason: format!("component `{}` is a symbolic link", cursor.display()),
                    });
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(Error::io(&cursor, error)),
        }
    }

    Ok(canonical_workspace.join(clean))
}

/// Writes `files` into `workspace` while confining every path to the workspace and
/// opening each target file with `O_NOFOLLOW`.
fn write_workspace_files<S: AsRef<str>>(workspace: &Path, files: &[SourceFile<S>]) -> Result<()> {
    std::fs::create_dir_all(workspace).map_err(|error| Error::io(workspace, error))?;
    let canonical_workspace =
        std::fs::canonicalize(workspace).map_err(|error| Error::io(workspace, error))?;

    for file in files {
        let dest = validate_workspace_path(&canonical_workspace, file.path.as_ref())?;
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent).map_err(|error| Error::io(parent, error))?;
            let canonical_parent =
                std::fs::canonicalize(parent).map_err(|error| Error::io(parent, error))?;
            if !canonical_parent.starts_with(&canonical_workspace) {
                return Err(Error::WorkspacePath {
                    path: file.path.as_ref().to_owned(),
                    reason: "resolved parent directory escapes compile workspace".to_owned(),
                });
            }
        }
        write_file_nofollow(&dest, file.path.as_ref(), file.text.as_ref().as_bytes())?;
    }

    Ok(())
}

/// Writes `contents` to `dest`, refusing to follow a symbolic link at the final path component.
fn write_file_nofollow(dest: &Path, display_path: &str, contents: &[u8]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW);
    }

    let mut handle = options.open(dest).map_err(|error| {
        #[cfg(unix)]
        if error.raw_os_error() == Some(libc::ELOOP) {
            return Error::WorkspacePath {
                path: display_path.to_owned(),
                reason: "target file is a symbolic link".to_owned(),
            };
        }
        Error::io(dest, error)
    })?;
    handle
        .write_all(contents)
        .map_err(|error| Error::io(dest, error))
}

/// One module to compile: its key and what it is compiled from.
#[derive(Clone, Debug)]
pub struct Request {
    pub key: Key,
    pub source: Source<String, Vec<SourceFile<String>>>,
    pub constants: Vec<Constant<String>>,
}

impl Request {
    /// Builds a compile request from any borrowed or owned source and constant list without
    /// leaking `'static` memory.
    pub fn new<S, F>(key: Key, source: &Source<S, F>, constants: &[(S, Value<S>)]) -> Self
    where
        S: AsRef<str>,
        F: AsRef<[SourceFile<S>]>,
    {
        Self {
            key,
            source: source.map(
                |text| text.as_ref().to_owned(),
                |files| {
                    files
                        .as_ref()
                        .iter()
                        .map(|file| SourceFile {
                            path: file.path.as_ref().to_owned(),
                            text: file.text.as_ref().to_owned(),
                        })
                        .collect()
                },
            ),
            constants: constants
                .iter()
                .map(|(name, value)| (name.as_ref().to_owned(), value.to_owned_value()))
                .collect(),
        }
    }
}

/// The compile request a job reads on its standard input
/// (`hlse_compile.request.Request`).
#[derive(Serialize)]
struct Job<'a> {
    kind: &'static str,
    key: &'a str,
    module: &'a str,
    kernel: Option<&'a str>,
    fields: serde_json::Map<String, serde_json::Value>,
    package: &'a Path,
    output: &'a Path,
    target: serde_json::Value,
    jobs: usize,
    cache: &'a Path,
    misses: &'a Path,
    toolchain: &'a Toolchain,
}

/// A pinned source's files a job found the cache of pins lacking (`hlse_compile.fetch`'s
/// record of misses): the pin's name, and the files by their paths in its manifest, none for its
/// published manifest alone.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
struct Miss {
    pin: String,
    files: Vec<String>,
}

/// The misses a job recorded in `misses`, each once; a line that names no pin is no miss (the
/// environment's program refuses a name it does not pin).
fn read_misses(misses: &Path) -> Vec<Miss> {
    let Ok(text) = std::fs::read_to_string(misses) else {
        return Vec::new();
    };
    let found: BTreeSet<Miss> = text
        .lines()
        .filter_map(|line| serde_json::from_str::<Miss>(line).ok())
        .filter(|miss| crate::cargo::is_safe_name(&miss.pin))
        .collect();
    found.into_iter().collect()
}

/// A host's compile jobs for one GPU: the cache they publish into, the environment they compile
/// with, and the bounds they run under.
pub struct Jobs {
    cache: Cache,
    /// The environment and its description, or why the host has none.
    environment: Result<(Environment, Toolchain)>,
    /// The jobs the host runs at once, and the compiler processes each job may run.
    max_jobs: usize,
    /// The host memory in bytes the jobs leave free.
    host_reserve: Option<u64>,
    /// The memory one job of each toolchain reserves (and the per-job RSS ceiling).
    peak_memory: PeakMemory,
    /// Wall-clock deadline enforced on each compile subprocess (`builder_config.timeout`,
    /// toolchain confinement).
    timeout: Duration,

    /// The host's directory of job slots, on a file system of this host alone: every process of
    /// the host that compiles shares the slots it holds.
    slots: PathBuf,
    /// Event-driven wakeup hub incremented and notified whenever a compile job in this process
    /// releases a host slot.
    slot_wake: SlotWake,
    /// The cache of pinned third-party sources: read by every job, written by the base alone
    /// ([`Self::provision`]).
    pins: PathBuf,
    target: Target,
    build: Build,
}

impl Jobs {
    /// The jobs that compile for `target` on a device of model `device`, with the compile
    /// `environment` and its toolchain ([`Environment::of`]; why there is none on a host without
    /// one), publishing into `cache`,
    /// bounded by `config`'s `max_jobs`, `host_reserve`, `peak_memory` and `timeout` over the
    /// host's job slots in `slots`, and provisioning pinned sources into `pins`, which every job
    /// reads.
    ///
    /// Keys are computed against the environment's toolchain identity, or, on a host without an
    /// environment, against the identity a read-only root of `cache` records, so a host without
    /// a toolchain finds what a release shipped.
    ///
    /// # Errors
    ///
    /// [`Error::Toolchain`] when the host has neither an environment nor a read-only root that
    /// records a toolchain: no key could ever be found.
    pub fn new(
        cache: Cache,
        environment: Result<(Environment, Toolchain)>,
        config: &BuilderConfig,
        slots: PathBuf,
        pins: PathBuf,
        target: Target,
        device: String,
    ) -> Result<Self> {
        let toolchains = match &environment {
            Ok((_, toolchain)) => toolchain.identities().clone(),
            Err(error) => match cache.toolchain()? {
                Some(recorded) => recorded,
                None => {
                    return Err(Error::Toolchain {
                        kind: None,
                        message: format!(
                            "{error}, and no read-only root of the cache records the toolchain its \
                             modules were compiled with"
                        ),
                    });
                }
            },
        };
        if let Ok((_, described)) = &environment {
            cache.record_toolchain(described.identities())?;
        }

        let build = Build {
            toolchains,
            target: target.as_str().to_owned(),
            device,
            env: crate::child::compile_env_inputs(),
        };
        std::fs::create_dir_all(&slots).map_err(|error| Error::io(&slots, error))?;
        Ok(Self {
            cache,
            environment,
            max_jobs: config.max_jobs.get(),
            host_reserve: config.host_reserve,
            peak_memory: config.peak_memory,
            timeout: config.timeout,
            slots,
            slot_wake: SlotWake::new(),
            pins,
            target,
            build,
        })
    }

    /// What every key of these jobs is computed against.
    pub fn build(&self) -> &Build {
        &self.build
    }

    /// The cache the jobs publish into.
    pub fn cache(&self) -> &Cache {
        &self.cache
    }

    /// The resolved compile environment and toolchain description, when this host has one.
    pub fn environment(&self) -> Option<(&Environment, &Toolchain)> {
        self.environment
            .as_ref()
            .ok()
            .map(|(environment, toolchain)| (environment, toolchain))
    }

    /// The key of `source` compiled with `constants` here.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name.
    pub fn key<S: AsRef<str>, F: AsRef<[SourceFile<S>]>>(
        &self,
        source: &Source<S, F>,
        constants: &[(S, Value<S>)],
    ) -> Result<Key> {
        Key::new(source, constants, &self.build)
    }

    /// The directory of each requested module, in the order of `requests`: the one a root holds,
    /// or the one a compile job publishes. The jobs run at most `max_jobs` at once in this
    /// process, and each holds one of the host's slots while it runs. Requests are scheduled in
    /// longest-processing-time-first order (multi-TU custom CUDA builds and CuTe DSL before
    /// single-file kernels) so heavy builds start in the first wave rather than forming a tail.
    ///
    /// # Errors
    ///
    /// The first failed request's error: a source the host has no toolchain for, a job that
    /// fails (with its log), or a file that cannot be written.
    pub fn ensure(&self, requests: &[Request]) -> Result<Vec<PathBuf>> {
        self.ensure_bounded(requests, None)
    }

    /// As [`Self::ensure`], optionally capping both the in-process worker count, per-job internal
    /// thread budget, and host compile-slot ceiling to `max_concurrency` (for example, while live
    /// serving traffic is active on this host).
    ///
    /// # Errors
    ///
    /// As [`Self::ensure`].
    pub fn ensure_bounded(
        &self,
        requests: &[Request],
        max_concurrency: Option<usize>,
    ) -> Result<Vec<PathBuf>> {
        self.ensure_bounded_cancellable(requests, max_concurrency, None)
    }

    /// As [`Self::ensure_bounded`], also stopping immediately and killing any in-flight compile
    /// subprocesses or slot waits when `cancel` signals (for example, on `SIGTERM` or `StopEpoch`).
    ///
    /// # Errors
    ///
    /// Returns [`Error::Cancelled`] when `cancel` fires; otherwise as [`Self::ensure_bounded`].
    pub fn ensure_bounded_cancellable(
        &self,
        requests: &[Request],
        max_concurrency: Option<usize>,
        cancel: Option<&Cancellation>,
    ) -> Result<Vec<PathBuf>> {
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }
        if requests.is_empty() {
            return Ok(Vec::new());
        }

        // Fast path & deduplication: group requests by `Key`, then probe the cache once per
        // unique key in parallel (short-circuiting immediately if `cancel` fires) so cache hits
        // satisfy without spawning compile workers and duplicate requests compile at most once.
        let mut results: Vec<Option<PathBuf>> = vec![None; requests.len()];
        let mut unique: Vec<(usize, Vec<usize>)> = Vec::new();
        let mut by_key: std::collections::HashMap<Key, usize> = std::collections::HashMap::new();
        for (index, request) in requests.iter().enumerate() {
            if let Some(&slot) = by_key.get(&request.key) {
                unique[slot].1.push(index);
            } else {
                let slot = unique.len();
                by_key.insert(request.key.clone(), slot);
                unique.push((index, vec![index]));
            }
        }
        let found: Vec<Option<PathBuf>> = service::fork_join(&unique, |(rep, _)| {
            if cancel.is_some_and(Cancellation::is_cancelled) {
                return None;
            }
            self.cache.find(&requests[*rep].key)
        });
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }
        let mut unique_misses: Vec<(usize, Vec<usize>)> = Vec::new();
        for ((rep, indices), hit) in unique.into_iter().zip(found) {
            if let Some(directory) = hit {
                for index in indices {
                    results[index] = Some(directory.clone());
                }
            } else {
                unique_misses.push((rep, indices));
            }
        }
        if unique_misses.is_empty() {
            return Ok(results.into_iter().flatten().collect());
        }

        let miss_requests: Vec<&Request> = unique_misses
            .iter()
            .map(|(rep, _)| &requests[*rep])
            .collect();
        let order = lpt_order(&miss_requests);
        let (budget, workers, per_job_jobs) =
            concurrency_budget(self.max_jobs, unique_misses.len(), max_concurrency);
        let next = AtomicUsize::new(0);
        let failed = std::sync::atomic::AtomicBool::new(false);
        let outcomes: Mutex<Vec<Option<Result<PathBuf>>>> =
            Mutex::new((0..unique_misses.len()).map(|_| None).collect());

        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    crate::child::lower_thread_priority();
                    loop {
                        if failed.load(Ordering::Acquire)
                            || cancel.is_some_and(Cancellation::is_cancelled)
                        {
                            break;
                        }
                        let pos = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&slot) = order.get(pos) else {
                            break;
                        };
                        let result = self.one(miss_requests[slot], per_job_jobs, budget, cancel);
                        if result.is_err() {
                            failed.store(true, Ordering::Release);
                        }
                        service::lock(&outcomes)[slot] = Some(result);
                    }
                });
            }
        });

        let outcomes = std::mem::take(&mut *service::lock(&outcomes));
        let mut first_error: Option<Error> = None;
        for (slot, outcome) in outcomes.into_iter().enumerate() {
            match outcome {
                Some(Ok(path)) => {
                    for &index in &unique_misses[slot].1 {
                        results[index] = Some(path.clone());
                    }
                }
                Some(Err(Error::Cancelled)) => {
                    first_error = Some(Error::Cancelled);
                }
                Some(Err(error)) if first_error.is_none() => {
                    first_error = Some(error);
                }
                Some(Err(_)) | None => {}
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }

        results
            .into_iter()
            .map(|path| path.ok_or_else(|| Error::Constants("a request was not run".to_owned())))
            .collect()
    }

    /// The module of one request: found, or compiled by a job once this process holds its key.
    fn one(
        &self,
        request: &Request,
        per_job_jobs: usize,
        slot_budget: usize,
        cancel: Option<&Cancellation>,
    ) -> Result<PathBuf> {
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        let kind = Kind::of(&request.source);
        let (environment, toolchain) = self.environment.as_ref().map_err(|error| {
            Error::Toolchain {
                kind: Some(kind),
                message: format!(
                    "{} ({}) is in no root of the cache, and this host compiles nothing: {error}",
                    request.source.name(),
                    request.key
                ),
            }
        })?;
        toolchain.require(kind)?;

        let _held = self.cache.hold_cancellable(&request.key, cancel)?;
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        self.with_slot(kind, slot_budget, cancel, || {
            let mut provisioned = BTreeSet::new();
            let staged = loop {
                if cancel.is_some_and(Cancellation::is_cancelled) {
                    return Err(Error::Cancelled);
                }
                let staged = self.cache.stage(&request.key)?;
                let workspace = staged.with_extension("work");
                let misses = staged.with_extension("misses");
                let compiled = self.run(
                    (environment, toolchain),
                    request,
                    (per_job_jobs, slot_budget),
                    (&workspace, &staged, &misses),
                    cancel,
                );
                remove_tree(&workspace);
                let missed = read_misses(&misses);
                let _ = std::fs::remove_file(&misses);
                let Err(error) = compiled else {
                    break staged;
                };
                remove_tree(&staged);
                if matches!(error, Error::Cancelled) {
                    return Err(error);
                }

                // A job that failed for pinned files the cache lacked runs again once they are
                // provisioned; termination is guaranteed because `provisioned` grows strictly over
                // the finite set of pinned manifest files and any repeat failure has `new.is_empty()`.
                let new: Vec<Miss> = missed
                    .into_iter()
                    .filter(|miss| !provisioned.contains(miss))
                    .collect();
                if new.is_empty() {
                    return Err(error);
                }
                for miss in &new {
                    self.provision(environment, request, slot_budget, miss, cancel)?;
                }
                provisioned.extend(new);
            };

            // Every process of the job ended with it, so the output is the job's last word: the
            // cache seals exactly what is there now.
            let record = BuildRecord {
                source: format!("{kind} {}", request.source.name()),
                constants: serde_json::Value::Object(constants(&request.constants)?),
                target: self.build.target.clone(),
                device: self.build.device.clone(),
                toolchain: self.build.toolchains.for_kind(kind).to_owned(),
            };
            let published = self.cache.publish(&request.key, &staged, &record);
            if published.is_ok() {
                // Remove compile logs once the module publishes so `.logs/` does not grow
                // unboundedly on shared cache roots; failed compiles keep their log for diagnosis.
                let _ = std::fs::remove_file(self.cache.log(&request.key));
            } else {
                remove_tree(&staged);
            }
            published
        })
    }

    /// Runs one compile job: the source's files written strictly inside `workspace`, the driver run
    /// there as a toolchain child (toolchain confinement) with the request on its standard input
    /// and its output in the log, recording each pinned file the cache lacks in `misses`.
    fn run(
        &self,
        (environment, toolchain): (&Environment, &Toolchain),
        request: &Request,
        (per_job_jobs, slot_budget): (usize, usize),
        (workspace, output, misses): (&Path, &Path, &Path),
        cancel: Option<&Cancellation>,
    ) -> Result<()> {
        crate::seal::remove_tree(workspace).map_err(|error| Error::io(workspace, error))?;
        write_workspace_files(workspace, request.source.files())?;

        #[expect(
            clippy::expect_used,
            reason = "a target's facts are plain fields that always serialize"
        )]
        let facts = serde_json::to_value(self.target.facts()).expect("a target's facts serialize");
        let mut target = serde_json::Map::new();
        target.insert("name".to_owned(), self.target.as_str().into());
        if let serde_json::Value::Object(facts) = facts {
            target.extend(facts);
        }
        let kind = Kind::of(&request.source);
        let job = Job {
            kind: kind.name(),
            key: request.key.as_str(),
            module: request.source.module(),
            kernel: request.source.kernel(),
            fields: constants(&request.constants)?,
            package: workspace,
            output,
            target: serde_json::Value::Object(target),
            jobs: per_job_jobs,
            cache: &self.pins,
            misses,
            toolchain,
        };
        #[expect(
            clippy::expect_used,
            reason = "a request of strings, paths and JSON values always serializes"
        )]
        let input = serde_json::to_vec(&job).expect("a compile request serializes");

        let log_path = self.cache.log(&request.key);
        let log = File::create(&log_path).map_err(|error| Error::io(&log_path, error))?;
        let errors = log
            .try_clone()
            .map_err(|error| Error::io(&log_path, error))?;
        std::fs::create_dir_all(&self.pins).map_err(|error| Error::io(&self.pins, error))?;
        File::create(misses).map_err(|error| Error::io(misses, error))?;

        // The job is package code: it writes its workspace, its output and the record of its
        // misses, and nothing else; it reads the cache of pins, which the base alone writes.
        // Every tool's cache directories lie in the workspace and its scratch files in the
        // child's own directory, both removed with the job, so no job reads what another left.
        // Bound every internal compiler/runtime thread pool (`OpenMP`, `MLIR`, `LLVM`, `PyTorch`,
        // `OpenBLAS`, `Rayon`, `CMake`, `MAX_JOBS`) to `per_job_jobs` so concurrent CuTe DSL /
        // CUDA / Triton builds never spawn `workers * host_cpus` threads and starve live serving.
        let threads = per_job_jobs.max(1).to_string();
        let mut child = environment
            .compile(workspace, self.timeout, self.job_memory(kind, slot_budget))
            .env("XDG_CACHE_HOME", workspace.join(".cache"))
            .env("OMP_NUM_THREADS", &threads)
            .env("OPENBLAS_NUM_THREADS", &threads)
            .env("MKL_NUM_THREADS", &threads)
            .env("NUMEXPR_NUM_THREADS", &threads)
            .env("RAYON_NUM_THREADS", &threads)
            .env("TORCH_NUM_THREADS", &threads)
            .env("LLVM_NUM_THREADS", &threads)
            .env("MLIR_NUM_THREADS", &threads)
            .env("CMAKE_BUILD_PARALLEL_LEVEL", &threads)
            .env("MAX_JOBS", &threads)
            .input(input)
            .stdout(Sink::File(log))
            .stderr(Sink::File(errors))
            .writable(workspace)
            .writable(output)
            .writable_file(misses);
        if let Some(cancel) = cancel {
            child = child.cancel_with(cancel.clone());
        }
        let finished = child.run()?;

        let failed = |reason: String| Error::Job {
            key: request.key.to_string(),
            name: request.source.name(),
            log: format!("{reason}; {}:\n{}", log_path.display(), log_tail(&log_path)),
        };
        match finished.outcome {
            ChildExit::Exited(status) if status.success() => Ok(()),
            ChildExit::Exited(status) => Err(failed(status.to_string())),
            ChildExit::TimedOut { elapsed, limit } => Err(failed(format!(
                "compile job timed out after {:.2}s (limit {:.2}s) and was killed",
                elapsed.as_secs_f64(),
                limit.as_secs_f64(),
            ))),
            ChildExit::MemoryExceeded { observed, limit } => Err(failed(format!(
                "compile job exceeded memory limit ({observed} bytes > {limit} bytes) and was \
                 killed: a package whose module needs more states it as \
                 `builder_config.peak_memory.{}`",
                kind.name()
            ))),
            ChildExit::Cancelled => Err(Error::Cancelled),
        }
    }

    /// Provisions the files of a pinned source a job of `request` missed into the cache of pins:
    /// the environment's program fetches and verifies them (`python -m hlse_compile provision`), a
    /// toolchain child that writes the cache alone and runs no code of a package, within the
    /// job's limits.
    ///
    /// # Errors
    ///
    /// [`Error::Job`] naming the pin and what the program said when it cannot provision them, or
    /// [`Error::Cancelled`] when `cancel` fires.
    fn provision(
        &self,
        environment: &Environment,
        request: &Request,
        slot_budget: usize,
        miss: &Miss,
        cancel: Option<&Cancellation>,
    ) -> Result<()> {
        let mut child = environment
            .provision(
                &miss.pin,
                &miss.files,
                &self.pins,
                self.max_jobs,
                self.timeout,
                self.job_memory(Kind::of(&request.source), slot_budget),
            )
            .stdout(Sink::Null)
            .stderr(Sink::Capture)
            .writable(&self.pins);
        if let Some(cancel) = cancel {
            child = child.cancel_with(cancel.clone());
        }
        let finished = child.run()?;
        if finished.success() {
            return Ok(());
        }
        if matches!(finished.outcome, ChildExit::Cancelled) {
            return Err(Error::Cancelled);
        }
        Err(Error::Job {
            key: request.key.to_string(),
            name: request.source.name(),
            log: format!(
                "provisioning {} files of the {} pin it needs ended with {:?}: {}",
                miss.files.len(),
                miss.pin,
                finished.outcome,
                String::from_utf8_lossy(&finished.stderr).trim()
            ),
        })
    }

    /// Resolves the resident memory cap for one job of `kind` running within `slot_budget`
    /// concurrent slots: honors an explicit `builder_config.peak_memory.<kind>` override or
    /// derives the per-slot share from current host available memory.
    fn job_memory(&self, kind: Kind, slot_budget: usize) -> u64 {
        crate::child::memory_limit(
            peak(&self.peak_memory, kind),
            crate::child::available_memory(),
            self.host_reserve,
            slot_budget,
        )
    }

    /// Runs `body` while holding one of the host's job slots, taken once the host's memory holds
    /// one job of `kind` beside its reserve. When `/proc/meminfo` cannot be read, fails closed by
    /// serializing compilations to slot 0 (single-job mode) rather than assuming unbounded memory.
    fn with_slot<T>(
        &self,
        kind: Kind,
        slot_budget: usize,
        cancel: Option<&Cancellation>,
        body: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        let needed = self
            .host_reserve
            .unwrap_or(0)
            .saturating_add(peak(&self.peak_memory, kind).unwrap_or(0));
        with_slot(
            SlotBudget {
                slots: &self.slots,
                max_jobs: slot_budget.max(1),
                needed,
                wake: &self.slot_wake,
                memory_wait: self.timeout,
            },
            cancel,
            crate::child::available_memory,
            body,
        )
    }
}

/// Computes `(slot_budget, workers, per_job_jobs)` for `misses` requests so concurrent compile
/// workers and their internal thread pools never oversubscribe the active concurrency ceiling.
fn concurrency_budget(
    max_jobs: usize,
    misses: usize,
    max_concurrency: Option<usize>,
) -> (usize, usize, usize) {
    let budget = max_concurrency
        .map(|cap| max_jobs.min(cap.max(1)))
        .unwrap_or(max_jobs)
        .max(1);
    let workers = budget.clamp(1, misses.max(1));
    let per_job_jobs = (budget / workers).max(1);
    (budget, workers, per_job_jobs)
}

/// Relative compile-cost tier for longest-processing-time (LPT) scheduling, derived from
/// toolchain kind and single- vs multi-file CUDA source structure.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ScheduleTier {
    Triton,
    SingleFileCuda,
    CuteDsl,
    MultiFileCuda,
}

/// Longest-processing-time (LPT) scheduling priority for a compile request: heavier toolchains
/// and multi-file CUDA builds launch ahead of short kernels so heavy compiles start at `t = 0`
/// instead of delaying the makespan into a second wave.
fn schedule_weight(request: &Request) -> (ScheduleTier, usize, usize) {
    let files = request.source.files();
    let tier = match Kind::of(&request.source) {
        Kind::Nvcc if files.len() > 1 => ScheduleTier::MultiFileCuda,
        Kind::CuteDsl => ScheduleTier::CuteDsl,
        Kind::Nvcc => ScheduleTier::SingleFileCuda,
        Kind::Triton => ScheduleTier::Triton,
    };
    let bytes: usize = files.iter().map(|file| file.text.len()).sum();
    (tier, files.len(), bytes)
}

/// Indices `0..requests.len()` sorted by descending [`schedule_weight`] with stable tie-breaking.
fn lpt_order<R: std::borrow::Borrow<Request>>(requests: &[R]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..requests.len()).collect();
    order.sort_by(|&a, &b| {
        schedule_weight(requests[b].borrow())
            .cmp(&schedule_weight(requests[a].borrow()))
            .then_with(|| a.cmp(&b))
    });
    order
}

/// Removes a job's workspace or output, whatever its permissions; a directory that cannot be
/// removed is left for the next job of its key, which removes it first.
fn remove_tree(directory: &Path) {
    let _ = crate::seal::remove_tree(directory);
}

/// Number of trailing log lines included in failed compile-job error summaries.
const FAILED_JOB_LOG_TAIL_LINES: usize = 40;

/// Reads the trailing lines of a failed compile job's log file for error diagnostics.
fn log_tail(log_path: &Path) -> String {
    let text = std::fs::read_to_string(log_path).unwrap_or_default();
    text.lines()
        .rev()
        .take(FAILED_JOB_LOG_TAIL_LINES)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

/// Opens `path` read-only for non-intrusive `flock` probing, creating it once with `create_new`
/// only when missing. Because failed probes close an `O_RDONLY` descriptor (`IN_CLOSE_NOWRITE`),
/// they never emit `IN_CLOSE_WRITE` to self or sibling `inotify` waiters.
fn open_slot_readonly(path: &Path) -> std::io::Result<File> {
    match File::open(path) {
        Ok(file) => Ok(file),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(_) => {}
                Err(create_err) if create_err.kind() == std::io::ErrorKind::AlreadyExists => {}
                Err(create_err) => return Err(create_err),
            }
            File::open(path)
        }
        Err(err) => Err(err),
    }
}

/// Ensures lock files `0..count` exist before attaching an `inotify` watch so initial slot file
/// creation does not deliver spurious `IN_CLOSE_WRITE` wakeups to the wait loop.
fn ensure_slot_files(slots: &Path, count: usize) -> Result<()> {
    for index in 0..count {
        let path = slots.join(format!("{index}.lock"));
        let _ = open_slot_readonly(&path).map_err(|error| Error::io(&path, error))?;
    }
    Ok(())
}

/// Host slot directory, concurrency limit, memory floor, intra-process wakeup hub, and
/// low-memory wait bound passed to [`with_slot`].
struct SlotBudget<'a> {
    slots: &'a Path,
    max_jobs: usize,
    needed: u64,
    wake: &'a SlotWake,
    memory_wait: Duration,
}

/// Acquires a bounded host compile slot from `budget.slots`, runs `body` while holding the `flock`
/// file lock, and unlocks + notifies waiters via `budget.wake` (intra-process self-pipe) and kernel
/// file close (`inotify` `IN_CLOSE_WRITE` for cross-process waiters) before returning (including on
/// unwind).
fn with_slot<T>(
    budget: SlotBudget<'_>,
    cancel: Option<&Cancellation>,
    mut read_memory: impl FnMut() -> Option<u64>,
    body: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let SlotBudget {
        slots,
        max_jobs,
        needed,
        wake,
        memory_wait,
    } = budget;
    if cancel.is_some_and(Cancellation::is_cancelled) {
        return Err(Error::Cancelled);
    }
    let max_slots = max_jobs.max(1);
    ensure_slot_files(slots, max_slots)?;

    let (pipe_read, pipe_write) = wakeup_pipe().map_err(|error| Error::io(slots, error))?;
    let inotify = watch_slots_dir(slots).map_err(|error| Error::io(slots, error))?;
    let mut low_memory_since: Option<Instant> = None;

    let (lock_file, write_sentinel) = loop {
        if cancel.is_some_and(Cancellation::is_cancelled) {
            return Err(Error::Cancelled);
        }
        let seen = wake.generation();
        drain_nonblocking(pipe_read.as_raw_fd());
        drain_nonblocking(inotify.as_raw_fd());

        let available = read_memory();
        let low_memory = available.is_some_and(|bytes| bytes < needed);
        if low_memory {
            let since = *low_memory_since.get_or_insert_with(Instant::now);
            let elapsed = since.elapsed();
            if elapsed >= memory_wait {
                return Err(Error::io(
                    slots,
                    std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        format!(
                            "host available memory ({} bytes) remained below required {needed} \
                             bytes for {:.2}s",
                            available.unwrap_or(0),
                            elapsed.as_secs_f64(),
                        ),
                    ),
                ));
            }
        } else {
            low_memory_since = None;
        }
        // Fail closed when host memory cannot be measured: serialize all compilations through
        // slot 0 rather than admitting parallel jobs with an unknown memory floor.
        let limit = match available {
            Some(_) => max_slots,
            None => 1,
        };

        let mut acquired = None;
        if !low_memory {
            for index in 0..limit {
                let path = slots.join(format!("{index}.lock"));
                // Probe with `O_RDONLY` so failed `try_lock` drops emit only `IN_CLOSE_NOWRITE`
                // and never self-trigger `IN_CLOSE_WRITE` on `inotify`.
                let file = open_slot_readonly(&path).map_err(|error| Error::io(&path, error))?;
                if file.try_lock().is_err() {
                    continue;
                }
                // Only the lock winner opens a write-mode sentinel descriptor held for the job's
                // lifetime: dropping `lock_file` then `write_sentinel` (or kernel cleanup on
                // `SIGKILL`) emits exactly one `IN_CLOSE_WRITE` event to cross-process waiters.
                let sentinel = OpenOptions::new()
                    .write(true)
                    .open(&path)
                    .map_err(|error| Error::io(&path, error))?;
                acquired = Some((file, sentinel));
                break;
            }
        }
        if let Some(pair) = acquired {
            break pair;
        }

        if !wake.register_if_unchanged(seen, pipe_write.as_raw_fd()) {
            continue;
        }
        struct Unregister<'a>(&'a SlotWake, RawFd);
        impl Drop for Unregister<'_> {
            fn drop(&mut self) {
                self.0.unregister(self.1);
            }
        }
        let _guard = Unregister(wake, pipe_write.as_raw_fd());

        let mut fds = [libc::pollfd {
            fd: -1,
            events: libc::POLLIN,
            revents: 0,
        }; 3];
        let mut nfds: libc::nfds_t = 0;
        fds[nfds as usize].fd = pipe_read.as_raw_fd();
        nfds += 1;
        fds[nfds as usize].fd = inotify.as_raw_fd();
        nfds += 1;
        if let Some(cancel) = cancel {
            fds[nfds as usize] = cancel.poll_fd();
            nfds += 1;
        }
        // Block indefinitely on intra-process + cross-process slot release (and caller cancel)
        // events when waiting for a compile slot; bound total low-memory wait to `since +
        // memory_wait` so persistent memory scarcity returns an error instead of looping forever.
        let wait_deadline = low_memory_since.map(|since| since + memory_wait);
        loop {
            if cancel.is_some_and(Cancellation::is_cancelled) {
                return Err(Error::Cancelled);
            }
            let timeout_ms: libc::c_int = match wait_deadline {
                Some(deadline) => {
                    let rem = deadline.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        break;
                    }
                    rem.as_millis().clamp(1, libc::c_int::MAX as u128) as libc::c_int
                }
                None => -1,
            };
            // SAFETY: `fds` has length `>= nfds` and holds live file descriptors.
            let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, timeout_ms) };
            if rc < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break;
        }
    };
    drop((pipe_read, pipe_write, inotify));

    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body));
    // Explicitly unlock the open file description BEFORE closing `lock_file` and `write_sentinel`:
    // `flock` locks survive `close(2)` while a concurrent sibling `fork()` child still holds a
    // duplicated descriptor before `close_others`/`exec`, whereas `LOCK_UN` releases immediately
    // so woken waiters never observe a stale lock, and closing `write_sentinel` afterwards emits
    // `IN_CLOSE_WRITE` for cross-process watchers.
    let _ = lock_file.unlock();
    drop(lock_file);
    drop(write_sentinel);
    wake.notify_all();
    match outcome {
        Ok(result) => result,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

/// The constants as the compile request states them: a JSON object map by name.
///
/// # Errors
///
/// [`Error::Constants`] when a constant cannot be represented in JSON (for example, a non-finite
/// float), rather than silently substituting `null`.
fn constants(constants: &[Constant<String>]) -> Result<serde_json::Map<String, serde_json::Value>> {
    let mut fields = serde_json::Map::new();
    for (name, value) in constants {
        let encoded = serde_json::to_value(JsonValue(value)).map_err(|error| {
            Error::Constants(format!(
                "constant `{name}` cannot be encoded as JSON: {error}"
            ))
        })?;
        fields.insert(name.clone(), encoded);
    }
    Ok(fields)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    use hlse::compute::Source;

    use crate::Error;
    use crate::key::Key;
    use crate::source::File as SourceFile;

    use super::{
        Request, SlotBudget, SlotWake, concurrency_budget, lpt_order, validate_workspace_path,
        with_slot, write_workspace_files,
    };

    #[test]
    fn unreadable_meminfo_serializes_to_single_job() {
        let dir = tempfile::tempdir().unwrap();
        let wake = Arc::new(SlotWake::new());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(4));
        let first_holder = Arc::new(AtomicUsize::new(0));
        let probes = Arc::new((std::sync::Mutex::new(0_usize), std::sync::Condvar::new()));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let path = dir.path().to_path_buf();
                let wake = Arc::clone(&wake);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                let start = Arc::clone(&start);
                let first_holder = Arc::clone(&first_holder);
                let probes = Arc::clone(&probes);
                scope.spawn(move || {
                    start.wait();
                    with_slot(
                        SlotBudget {
                            slots: &path,
                            max_jobs: 4,
                            needed: 1 << 30,
                            wake: &wake,
                            memory_wait: Duration::from_secs(5),
                        },
                        None,
                        || {
                            let mut count = probes.0.lock().unwrap();
                            *count += 1;
                            probes.1.notify_all();
                            None
                        },
                        || {
                            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                            peak.fetch_max(current, Ordering::SeqCst);
                            if first_holder.fetch_add(1, Ordering::AcqRel) == 0 {
                                // Hold slot 0 deterministically until at least one peer has probed
                                // `with_slot` concurrently, proving single-slot serialization
                                // without `thread::sleep`.
                                let mut count = probes.0.lock().unwrap();
                                while *count < 2 {
                                    count = probes.1.wait(count).unwrap();
                                }
                            }
                            active.fetch_sub(1, Ordering::SeqCst);
                            Ok(())
                        },
                    )
                    .unwrap();
                });
            }
        });

        assert_eq!(peak.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn slot_release_wakes_waiter_via_event_pipe() {
        let dir = tempfile::tempdir().unwrap();
        let wake = Arc::new(SlotWake::new());
        let (held_tx, held_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let holder_path = dir.path().to_path_buf();
        let holder_wake = Arc::clone(&wake);
        let holder = std::thread::spawn(move || {
            with_slot(
                SlotBudget {
                    slots: &holder_path,
                    max_jobs: 1,
                    needed: 1024,
                    wake: &holder_wake,
                    memory_wait: Duration::from_secs(5),
                },
                None,
                || Some(1024 * 1024),
                || {
                    held_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(())
                },
            )
            .unwrap();
        });
        held_rx.recv().unwrap();

        let waiter_probes = Arc::new(AtomicUsize::new(0));
        let mut waiters = Vec::new();
        let (probed_tx, probed_rx) = std::sync::mpsc::sync_channel::<()>(2);

        // Attach an independent `inotify` observer before launching two concurrent waiters so we
        // can verify that failed `flock` probes emit ZERO `IN_CLOSE_WRITE` events (no self-spin
        // and no multi-waiter ping-pong storm).
        let observer = super::watch_slots_dir(dir.path()).expect("inotify watch");

        for id in 0..2 {
            let waiter_path = dir.path().to_path_buf();
            let waiter_wake = Arc::clone(&wake);
            let probes = Arc::clone(&waiter_probes);
            let tx = probed_tx.clone();
            waiters.push(std::thread::spawn(move || {
                let began = Instant::now();
                let mut mine = 0usize;
                let elapsed = with_slot(
                    SlotBudget {
                        slots: &waiter_path,
                        max_jobs: 1,
                        needed: 1024,
                        wake: &waiter_wake,
                        memory_wait: Duration::from_secs(5),
                    },
                    None,
                    || {
                        mine += 1;
                        probes.fetch_add(1, Ordering::SeqCst);
                        let _ = tx.try_send(());
                        Some(1024 * 1024)
                    },
                    || Ok(began.elapsed()),
                )
                .unwrap();
                (id, mine, elapsed)
            }));
        }

        // Wait deterministically until both waiters have probed once and blocked in `poll(2)`.
        probed_rx.recv().unwrap();
        probed_rx.recv().unwrap();
        // Yield once so any spurious self-triggered `IN_CLOSE_WRITE` event would be queued.
        let mut obs_pfd = libc::pollfd {
            fd: std::os::fd::AsRawFd::as_raw_fd(&observer),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `obs_pfd` points to a valid `pollfd` for the open `observer` descriptor.
        let spurious = unsafe { libc::poll(&mut obs_pfd, 1, 0) };
        assert_eq!(
            spurious, 0,
            "failed O_RDONLY slot probes must never emit IN_CLOSE_WRITE"
        );
        assert_eq!(
            waiter_probes.load(Ordering::SeqCst),
            2,
            "waiters must park after 1 probe each without spinning while slot is held"
        );

        let released_at = Instant::now();
        release_tx.send(()).unwrap();
        holder.join().unwrap();

        let mut per_waiter = Vec::new();
        for waiter in waiters {
            let (id, mine, total) = waiter.join().unwrap();
            per_waiter.push((id, mine));
            let wake_delay = released_at.elapsed();
            assert!(
                total < Duration::from_secs(1) && wake_delay < Duration::from_secs(1),
                "expected immediate event-driven wake, waited {total:?} (wake delay {wake_delay:?})"
            );
        }
        // Each waiter probed once while blocked and once (or twice when racing with sibling) on
        // release: strictly bounded, never spinning.
        assert!(
            waiter_probes.load(Ordering::SeqCst) <= 6,
            "excessive waiter probes indicate spinning: total={}, per_waiter={per_waiter:?}",
            waiter_probes.load(Ordering::SeqCst)
        );
        // Holder's `write_sentinel` close emitted `IN_CLOSE_WRITE` for cross-process watchers.
        // SAFETY: `obs_pfd` points to the live `observer` descriptor.
        let release_events = unsafe { libc::poll(&mut obs_pfd, 1, 1000) };
        assert!(
            release_events > 0,
            "releasing a held slot must emit IN_CLOSE_WRITE for cross-process waiters"
        );
    }

    #[test]
    fn with_slot_cancels_immediately_while_slot_is_held() {
        let dir = tempfile::tempdir().unwrap();
        let wake = Arc::new(SlotWake::new());
        let (held_tx, held_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let holder_path = dir.path().to_path_buf();
        let holder_wake = Arc::clone(&wake);
        let holder = std::thread::spawn(move || {
            with_slot(
                SlotBudget {
                    slots: &holder_path,
                    max_jobs: 1,
                    needed: 1024,
                    wake: &holder_wake,
                    memory_wait: Duration::from_secs(5),
                },
                None,
                || Some(1024 * 1024),
                || {
                    held_tx.send(()).unwrap();
                    release_rx.recv().unwrap();
                    Ok(())
                },
            )
            .unwrap();
        });
        held_rx.recv().unwrap();

        let (cancel, cancellation) = crate::child::Cancel::new().unwrap();
        let (probed_tx, probed_rx) = std::sync::mpsc::sync_channel::<()>(1);
        let waiter_path = dir.path().to_path_buf();
        let waiter_wake = Arc::clone(&wake);
        let waiter = std::thread::spawn(move || {
            with_slot(
                SlotBudget {
                    slots: &waiter_path,
                    max_jobs: 1,
                    needed: 1024,
                    wake: &waiter_wake,
                    memory_wait: Duration::from_secs(5),
                },
                Some(&cancellation),
                || {
                    let _ = probed_tx.try_send(());
                    Some(1024 * 1024)
                },
                || Ok(()),
            )
        });

        probed_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let cancelled_at = Instant::now();
        cancel.cancel();

        let err = waiter
            .join()
            .unwrap()
            .expect_err("cancelled waiter must return Err(Cancelled)");
        assert!(
            matches!(err, Error::Cancelled),
            "expected Error::Cancelled, got {err:?}"
        );
        assert!(
            cancelled_at.elapsed() < Duration::from_secs(1),
            "slot wait cancellation took {:?}",
            cancelled_at.elapsed()
        );

        release_tx.send(()).unwrap();
        holder.join().unwrap();
    }

    #[test]
    fn low_memory_waits_until_memory_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let wake = Arc::new(SlotWake::new());
        let available = Arc::new(AtomicU64::new(512));
        let (low_seen_tx, low_seen_rx) = std::sync::mpsc::sync_channel::<()>(1);

        let path = dir.path().to_path_buf();
        let waiter_wake = Arc::clone(&wake);
        let waiter_mem = Arc::clone(&available);
        let handle = std::thread::spawn(move || {
            with_slot(
                SlotBudget {
                    slots: &path,
                    max_jobs: 2,
                    needed: 1024,
                    wake: &waiter_wake,
                    memory_wait: Duration::from_secs(5),
                },
                None,
                || {
                    let bytes = waiter_mem.load(Ordering::Acquire);
                    if bytes < 1024 {
                        let _ = low_seen_tx.try_send(());
                    }
                    Some(bytes)
                },
                || Ok(waiter_mem.load(Ordering::Acquire)),
            )
            .unwrap()
        });

        // Wait deterministically until the waiter observes low memory and parks in `poll`.
        low_seen_rx.recv().unwrap();
        available.store(2048, Ordering::Release);
        wake.notify_all();

        let observed = handle.join().unwrap();
        assert_eq!(observed, 2048);
    }

    #[test]
    fn low_memory_times_out_when_memory_stays_below_floor() {
        let dir = tempfile::tempdir().unwrap();
        let wake = SlotWake::new();
        let started = Instant::now();
        let err = with_slot(
            SlotBudget {
                slots: dir.path(),
                max_jobs: 2,
                needed: 1024,
                wake: &wake,
                memory_wait: Duration::from_millis(80),
            },
            None,
            || Some(512),
            || Ok(()),
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                Error::Io { ref source, .. } if source.kind() == std::io::ErrorKind::TimedOut
            ),
            "expected timed-out Io error, got {err:?}"
        );
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "low-memory wait took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn constants_refuses_non_finite_float_instead_of_emitting_null() {
        let bad = vec![(
            "NAN_CONST".to_owned(),
            hlse::compute::Value::Float(f64::NAN),
        )];
        let err = super::constants(&bad).unwrap_err();
        assert!(matches!(err, Error::Constants(_)), "got {err:?}");
    }

    /// Toolchain confinement: paths escaping the workspace (`..`, absolute, NUL, or symlinks) are
    /// refused and never write outside the workspace.
    #[test]
    fn escaping_workspace_paths_are_rejected() {
        let parent = tempfile::tempdir().unwrap();
        let workspace = parent.path().join("work");
        let outside = parent.path().join("outside");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&outside).unwrap();

        // Legitimate relative paths succeed.
        let ok = validate_workspace_path(&workspace, "pkg/kernel.py").unwrap();
        assert!(ok.starts_with(std::fs::canonicalize(&workspace).unwrap()));

        // Escaping relative, absolute, empty, and NUL paths are rejected.
        for bad in [
            "",
            ".",
            "../escape.py",
            "sub/../../escape.py",
            "/tmp/escape.py",
            "bad\0name.py",
        ] {
            let err = write_workspace_files(
                &workspace,
                &[SourceFile {
                    path: bad,
                    text: "evil",
                }],
            )
            .unwrap_err();
            assert!(
                matches!(err, Error::WorkspacePath { .. }),
                "expected WorkspacePath for {bad:?}, got {err:?}"
            );
        }
        assert!(!parent.path().join("escape.py").exists());

        // Pre-existing directory and file symlinks inside the workspace are rejected.
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&outside, workspace.join("link_dir")).unwrap();
            let dir_err = write_workspace_files(
                &workspace,
                &[SourceFile {
                    path: "link_dir/escaped.py",
                    text: "evil",
                }],
            )
            .unwrap_err();
            assert!(matches!(dir_err, Error::WorkspacePath { .. }));
            assert!(!outside.join("escaped.py").exists());

            let target_outside = outside.join("victim.py");
            std::fs::write(&target_outside, "clean").unwrap();
            std::os::unix::fs::symlink(&target_outside, workspace.join("link_file.py")).unwrap();
            let file_err = write_workspace_files(
                &workspace,
                &[SourceFile {
                    path: "link_file.py",
                    text: "overwritten",
                }],
            )
            .unwrap_err();
            assert!(matches!(file_err, Error::WorkspacePath { .. }));
            assert_eq!(std::fs::read_to_string(&target_outside).unwrap(), "clean");
        }
    }

    #[test]
    fn lpt_order_prioritizes_multi_tu_cuda_and_cute_dsl_before_triton() {
        let key = |byte: char| Key::parse(&byte.to_string().repeat(64)).unwrap();
        let triton_files = [SourceFile {
            path: "kernel.py",
            text: "def k(): pass",
        }];
        let single_cuda_files = [SourceFile {
            path: "kernel.cu",
            text: "__global__ void k() {}",
        }];
        let cute_files = [SourceFile {
            path: "dsl.py",
            text: "def spec(req): pass",
        }];
        let multi_cuda_files = [
            SourceFile {
                path: "src/build.py",
                text: "def compile(req): pass",
            },
            SourceFile {
                path: "src/entry.cu",
                text: "__global__ void moe() {}",
            },
        ];

        let requests = vec![
            Request::new(
                key('1'),
                &Source::Triton {
                    files: &triton_files[..],
                    module: "kernel",
                    kernel: "k",
                },
                &[],
            ),
            Request::new(
                key('2'),
                &Source::Cuda {
                    files: &single_cuda_files[..],
                    module: "single",
                },
                &[],
            ),
            Request::new(
                key('3'),
                &Source::CuteDsl {
                    files: &cute_files[..],
                    module: "dsl",
                },
                &[],
            ),
            Request::new(
                key('4'),
                &Source::Cuda {
                    files: &multi_cuda_files[..],
                    module: "moe",
                },
                &[],
            ),
        ];

        assert_eq!(lpt_order(&requests), vec![3, 2, 1, 0]);
    }

    #[test]
    fn concurrency_budget_respects_live_serving_cap_without_oversubscription() {
        // Cold start (`None`): uses full configured `max_jobs`, dividing across workers.
        assert_eq!(concurrency_budget(16, 14, None), (16, 14, 1));
        assert_eq!(concurrency_budget(16, 4, None), (16, 4, 4));

        // Live serving (`Some(4)`): caps both concurrent workers and per-job threads so total
        // active compiler threads (`workers * per_job_jobs`) never exceed the live budget.
        let (budget, workers, per_job) = concurrency_budget(16, 14, Some(4));
        assert_eq!((budget, workers, per_job), (4, 4, 1));
        assert!(workers * per_job <= budget);

        let (budget, workers, per_job) = concurrency_budget(16, 2, Some(4));
        assert_eq!((budget, workers, per_job), (4, 2, 2));
        assert!(workers * per_job <= budget);

        // Configured `max_jobs` lower than cap still dominates.
        assert_eq!(concurrency_budget(2, 14, Some(4)), (2, 2, 1));
    }

    #[test]
    fn ensure_bounded_cancellable_cancels_promptly_while_waiting_on_peer_key_lock() {
        let root = tempfile::tempdir().unwrap();
        let shipped = root.path().join("shipped");
        let writable = root.path().join("writable");
        let shipped_cache = crate::Cache::new(Vec::new(), shipped.clone()).unwrap();
        shipped_cache
            .record_toolchain(&crate::Toolchains {
                all: "t".to_owned(),
                triton: Some("t-triton".to_owned()),
                cute_dsl: None,
                cuda: None,
            })
            .unwrap();

        let cache = crate::Cache::new(vec![shipped], writable).unwrap();
        let files = [SourceFile {
            path: "k.py",
            text: "def k(): pass",
        }];
        let source = Source::Triton {
            files: &files[..],
            module: "k",
            kernel: "k",
        };
        let jobs = super::Jobs::new(
            cache.clone(),
            Err(Error::Toolchain {
                kind: None,
                message: "no host toolchain needed for lock-wait cancellation test".to_owned(),
            }),
            &proto::config::BuilderConfig::default(),
            root.path().join("slots"),
            root.path().join("pins"),
            crate::Target::named("sm_100a").unwrap(),
            "NVIDIA GB200".to_owned(),
        )
        .unwrap();
        let key = jobs.key(&source, &[]).unwrap();
        let request = Request::new(key.clone(), &source, &[]);

        // Even before acquiring a toolchain, a cancelled token aborts immediately.
        let (pre_cancel, pre_token) = crate::child::Cancel::new().unwrap();
        pre_cancel.cancel();
        let err = jobs
            .ensure_bounded_cancellable(std::slice::from_ref(&request), None, Some(&pre_token))
            .unwrap_err();
        assert!(matches!(err, Error::Cancelled), "got {err:?}");

        // Hold the key lock from a simulated peer host, then publish and drop to prove
        // `ensure_bounded_cancellable` hits the published module cleanly once unblocked.
        let held = cache.hold(&key).unwrap();
        let staged = cache.stage(&key).unwrap();
        std::fs::write(staged.join("module.cubin"), b"cubin").unwrap();
        let record = crate::BuildRecord {
            source: "triton k.k".to_owned(),
            constants: serde_json::json!({}),
            target: "sm_100a".to_owned(),
            device: "NVIDIA GB200".to_owned(),
            toolchain: "t-triton".to_owned(),
        };
        let published = cache.publish(&key, &staged, &record).unwrap();
        drop(held);

        let (_live_cancel, live_token) = crate::child::Cancel::new().unwrap();
        let found = jobs
            .ensure_bounded_cancellable(&[request], None, Some(&live_token))
            .unwrap();
        assert_eq!(found, vec![published]);
    }
}
