//! Compile jobs: what compiles a module the cache's roots lack, outside the process that asks.
//!
//! Each compilation is a process of its own, the compile environment's interpreter running the
//! compile driver ([`crate::Environment::compile`]) in a workspace that holds the source's files,
//! so a compiler's crash, its memory and its time are never the serving engine's. The jobs of a
//! host are bounded under backend assumption J1 (`specs/core.md` §2.3, §6.4):
//!
//! - **in parallelism**: a job runs only while it holds one of the host's `max_jobs` slots, a
//!   lock file of the host's job directory (`flock`), so every process of the host that compiles
//!   (the engines of every deployment, a prebuild) shares one bound;
//! - **in admission & runtime memory**: a job starts only when the host's available memory, less
//!   the reserve the host keeps for serving (`host_reserve`), holds the peak one job of its
//!   toolchain reserves (`peak_memory`), and the running subprocess tree is terminated if its
//!   resident memory exceeds the job's memory limit;
//! - **in time**: every compile subprocess runs in its own process group with a wall-clock
//!   deadline (`timeout`, plus `RLIMIT_CPU`), and is terminated with `SIGKILL` to its process
//!   group when the deadline elapses;
//! - **in filesystem scope**: every source file path is validated to stay strictly inside the
//!   job's workspace (rejecting absolute paths, `..` traversal, NUL bytes, and symlink escapes),
//!   and the staged output directory is verified to contain no escaping symlinks before
//!   publication.
//!
//! The bounds are the deployment's options of the cache (`compile_config`,
//! [`proto::config::CompileConfig`]).
//!
//! A key is compiled once whichever process asks first ([`crate::Cache::hold`]), and the module
//! is published atomically into the writable root ([`crate::Cache::publish`]).

use std::borrow::Cow;
use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use proto::config::{CompileConfig, PeakMemory};
use serde::Serialize;

use crate::cache::{Cache, Record};
use crate::environment::{Environment, Toolchain};
use crate::key::{Build, Key};
use crate::source::{File as SourceFile, Kind, OwnedConstant, OwnedSource, Source, Value};
use crate::target::Target;
use crate::{Error, Result};

/// How long a job waits on the slot gate before re-probing cross-process locks or host memory.
const WAIT: Duration = Duration::from_millis(200);

/// How often a bounded compile subprocess is polled for completion, timeout, and RSS bounds.
const POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Default wall-clock time limit for one compile subprocess (J1).
pub const DEFAULT_JOB_TIMEOUT: Duration = Duration::from_secs(600);

/// Runtime resource bounds enforced on a toolchain compile subprocess (J1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct JobLimits {
    /// Maximum wall-clock duration a compile subprocess may run before its process group is killed.
    pub timeout: Duration,
    /// Maximum resident memory (RSS, in bytes) across the compile subprocess's process group.
    pub memory_bytes: u64,
}

impl Default for JobLimits {
    fn default() -> Self {
        Self {
            timeout: DEFAULT_JOB_TIMEOUT,
            memory_bytes: PeakMemory::default().triton,
        }
    }
}

/// Intra-process wakeup gate for compile job slots: releasing a slot increments `generation` and
/// wakes every waiting worker thread immediately, while bounded timeouts still re-probe cross-
/// process `flock` files and OS `MemAvailable` changes.
struct SlotGate {
    generation: Mutex<u64>,
    ready: Condvar,
}

impl SlotGate {
    fn new() -> Self {
        Self {
            generation: Mutex::new(0),
            ready: Condvar::new(),
        }
    }

    fn generation(&self) -> u64 {
        *self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn notify(&self) {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        self.ready.notify_all();
    }

    fn wait_since(&self, seen: u64, timeout: Duration) {
        let guard = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _ = self
            .ready
            .wait_timeout_while(guard, timeout, |current| *current == seen);
    }
}

/// Held host job slot: unlocks its `flock` file on drop and notifies intra-process waiters.
struct SlotGuard<'a> {
    file: Option<File>,
    gate: &'a SlotGate,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        // Release the OS file lock before notifying waiters so the next thread acquires it
        // immediately without an extra round-trip.
        drop(self.file.take());
        self.gate.notify();
    }
}

/// The reservation of one compile job of toolchain `kind` under `peak_memory`.
const fn peak(peak_memory: &PeakMemory, kind: Kind) -> u64 {
    match kind {
        Kind::Triton => peak_memory.triton,
        Kind::CuteDsl => peak_memory.cute_dsl,
        Kind::Nvcc => peak_memory.cuda,
    }
}

/// Validates that `relative` stays strictly inside `workspace` without absolute paths, parent
/// directory traversal (`..`), NUL bytes, or symlinks along any prefix or target component (J1).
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
                        reason: format!(
                            "component `{}` is a symbolic link",
                            cursor.display()
                        ),
                    });
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(Error::io(&cursor, error)),
        }
    }

    Ok(canonical_workspace.join(clean))
}

/// Writes `files` into `workspace` while enforcing J1 workspace confinement on every path and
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

/// Verifies that every entry inside `root` is a regular file or directory confined inside `root`
/// (no symlinks escaping or pointing elsewhere), preventing a toolchain subprocess from planting
/// escaping symlinks in the staged cache output (J1).
fn verify_directory_confined(root: &Path) -> Result<()> {
    let canonical_root = std::fs::canonicalize(root).map_err(|error| Error::io(root, error))?;
    let mut stack = vec![canonical_root.clone()];

    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).map_err(|error| Error::io(&dir, error))? {
            let entry = entry.map_err(|error| Error::io(&dir, error))?;
            let path = entry.path();
            let meta = std::fs::symlink_metadata(&path).map_err(|error| Error::io(&path, error))?;
            if meta.file_type().is_symlink() {
                return Err(Error::WorkspacePath {
                    path: path.display().to_string(),
                    reason: "compile output contains a symbolic link".to_owned(),
                });
            }
            if meta.is_dir() {
                let canonical_dir =
                    std::fs::canonicalize(&path).map_err(|error| Error::io(&path, error))?;
                if !canonical_dir.starts_with(&canonical_root) {
                    return Err(Error::WorkspacePath {
                        path: path.display().to_string(),
                        reason: "output directory escapes staged root".to_owned(),
                    });
                }
                stack.push(canonical_dir);
            }
        }
    }

    Ok(())
}

/// Outcome of waiting on a bounded toolchain subprocess.
enum BoundedOutcome {
    Exited(ExitStatus),
    TimedOut { elapsed: Duration, limit: Duration },
    MemoryExceeded { observed: u64, limit: u64 },
}

/// Runs `command` in an isolated process group with wall-clock timeout and resident-memory bounds
/// (J1), writing optional `input` to its standard input and killing the entire process group when
/// either bound is exceeded.
fn run_bounded(
    command: &mut Command,
    input: Option<&[u8]>,
    limits: JobLimits,
    key: &str,
    name: &str,
    log_path: &Path,
) -> Result<BoundedOutcome> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        let cpu_seconds = limits.timeout.as_secs().saturating_add(1).max(1);
        // SAFETY: `pre_exec` runs only async-signal-safe syscalls (`setpgid`, `setrlimit`)
        // in the newly forked child process before `exec`.
        unsafe {
            command.pre_exec(move || {
                // Put the child in its own process group so timeout/memory enforcement kills the
                // entire compiler subprocess tree (`python`, `nvcc`, `ptxas`, `ld`).
                if libc::setpgid(0, 0) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                // Apply a CPU-time ceiling alongside wall-clock polling as defense in depth.
                let cpu = libc::rlimit {
                    rlim_cur: cpu_seconds as libc::rlim_t,
                    rlim_max: cpu_seconds as libc::rlim_t,
                };
                let _ = libc::setrlimit(libc::RLIMIT_CPU, &cpu);
                Ok(())
            });
        }
    }

    let mut child = command.spawn().map_err(|error| Error::Job {
        key: key.to_owned(),
        name: name.to_owned(),
        log: format!("the compile environment's interpreter cannot be run: {error}"),
    })?;

    if let Some(bytes) = input
        && let Some(mut stdin) = child.stdin.take()
    {
        // Ignore BrokenPipe if the child already exited before reading stdin; `wait` will report
        // its exit status and log.
        if let Err(error) = stdin.write_all(bytes)
            && error.kind() != std::io::ErrorKind::BrokenPipe
        {
            kill_process_tree(&mut child);
            return Err(Error::io(log_path, error));
        }
    }

    let started = Instant::now();
    let pid = child.id();

    loop {
        if let Some(status) = child.try_wait().map_err(|error| Error::io(log_path, error))? {
            return Ok(BoundedOutcome::Exited(status));
        }

        let elapsed = started.elapsed();
        if elapsed >= limits.timeout {
            kill_process_tree(&mut child);
            return Ok(BoundedOutcome::TimedOut {
                elapsed,
                limit: limits.timeout,
            });
        }

        if limits.memory_bytes > 0
            && let Some(rss) = process_group_rss_bytes(pid)
            && rss > limits.memory_bytes
        {
            kill_process_tree(&mut child);
            return Ok(BoundedOutcome::MemoryExceeded {
                observed: rss,
                limit: limits.memory_bytes,
            });
        }

        let remaining = limits.timeout.saturating_sub(elapsed);
        std::thread::sleep(POLL_INTERVAL.min(remaining));
    }
}

/// Terminates the child's entire process group with `SIGKILL` and reaps the direct child.
fn kill_process_tree(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        let pgid = child.id() as libc::pid_t;
        if pgid > 0 {
            // SAFETY: sending SIGKILL to the process group we created via `setpgid(0, 0)`.
            unsafe {
                let _ = libc::kill(-pgid, libc::SIGKILL);
            }
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Sums resident memory (`VmRSS`, in bytes) across every live process belonging to process group
/// `pgid` by inspecting `/proc/<pid>/status` on Linux.
fn process_group_rss_bytes(pgid: u32) -> Option<u64> {
    let entries = std::fs::read_dir("/proc").ok()?;
    let mut total_bytes: u64 = 0;
    let mut found_any = false;

    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(pid_str) = name.to_str() else {
            continue;
        };
        if !pid_str.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(pid) = pid_str.parse::<u32>() else {
            continue;
        };

        // Check whether this process belongs to `pgid` (either leader `pid == pgid` or via stat).
        let in_group = pid == pgid || read_proc_pgid(pid) == Some(pgid);
        if !in_group {
            continue;
        }
        if let Some(rss) = read_proc_rss_bytes(pid) {
            total_bytes = total_bytes.saturating_add(rss);
            found_any = true;
        }
    }

    found_any.then_some(total_bytes)
}

/// Reads the process group id (field 5) from `/proc/<pid>/stat`.
fn read_proc_pgid(pid: u32) -> Option<u32> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    // Field 2 (`comm`) may contain spaces or parentheses; split after the last ')'.
    let after_comm = stat.rsplit_once(')')?.1;
    // Fields after ')': 0=state, 1=ppid, 2=pgrp.
    after_comm.split_whitespace().nth(2)?.parse().ok()
}

/// Reads `VmRSS` in bytes from `/proc/<pid>/status`.
fn read_proc_rss_bytes(pid: u32) -> Option<u64> {
    let status = std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?;
    let kb: u64 = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb.saturating_mul(1024))
}

/// One module to compile: its key and what it is compiled from.
#[derive(Clone, Debug)]
pub struct Request {
    pub key: Key,
    pub source: OwnedSource,
    pub constants: Vec<OwnedConstant>,
}

impl Request {
    /// Builds a compile request from any borrowed or owned source and constant list without
    /// leaking `'static` memory.
    pub fn new<S, F>(key: Key, source: &Source<S, F>, constants: &[(S, Value)]) -> Self
    where
        S: Clone + Into<Cow<'static, str>>,
        F: AsRef<[SourceFile<S>]>,
    {
        Self {
            key,
            source: source.to_owned_source(),
            constants: constants
                .iter()
                .map(|(name, value)| (name.clone().into(), value.clone()))
                .collect(),
        }
    }
}

/// The compile request a job reads on its standard input
/// (`uniserve_compile.request.Request`).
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
    toolchain: &'a Toolchain,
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
    host_reserve: u64,
    /// The memory one job of each toolchain reserves (and the per-job RSS ceiling).
    peak_memory: PeakMemory,
    /// Wall-clock deadline enforced on each compile subprocess (J1).
    job_timeout: Duration,
    /// The host's directory of job slots, on a file system of this host alone: every process of
    /// the host that compiles shares the slots it holds.
    slots: PathBuf,
    /// Wakeup gate signaled whenever a compile job in this process releases a host slot.
    gate: SlotGate,
    /// The cache of pinned third-party sources a build module fetches into.
    pins: PathBuf,
    target: Target,
    build: Build,
}

impl Jobs {
    /// The jobs that compile for `target` on a device of model `device`, with the compile
    /// environment of the source tree `source` (none without one), publishing into `cache`,
    /// bounded by `config`'s `max_jobs`, `host_reserve` and `peak_memory` over the host's job
    /// slots in `slots`, and fetching pinned sources into `pins`.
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
        source: Option<&Path>,
        config: &CompileConfig,
        slots: PathBuf,
        pins: PathBuf,
        target: Target,
        device: String,
    ) -> Result<Self> {
        let environment = match source {
            Some(source) => Environment::sync(source).and_then(|environment| {
                environment
                    .describe()
                    .map(|toolchain| (environment, toolchain))
            }),
            None => Err(Error::Toolchain {
                kind: None,
                message: "no source tree names a compile environment".to_owned(),
            }),
        };

        let toolchain = match (&environment, cache.toolchain()) {
            (Ok((_, toolchain)), _) => toolchain.identity().to_owned(),
            (Err(_), Some(recorded)) => recorded,
            (Err(error), None) => {
                return Err(Error::Toolchain {
                    kind: None,
                    message: format!(
                        "{error}, and no read-only root of the cache records the toolchain its \
                         modules were compiled with"
                    ),
                });
            }
        };
        if let Ok((_, described)) = &environment {
            cache.record_toolchain(described.identity())?;
        }

        let build = Build {
            toolchain,
            target: target.as_str().to_owned(),
            device,
        };
        std::fs::create_dir_all(&slots).map_err(|error| Error::io(&slots, error))?;
        Ok(Self {
            cache,
            environment,
            max_jobs: config.max_jobs.get(),
            host_reserve: config.host_reserve,
            peak_memory: config.peak_memory,
            job_timeout: DEFAULT_JOB_TIMEOUT,
            slots,
            gate: SlotGate::new(),
            pins,
            target,
            build,
        })
    }

    /// Overrides the per-job wall-clock timeout enforced on compile subprocesses (J1).
    #[must_use]
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.job_timeout = timeout;
        self
    }

    /// What every key of these jobs is computed against.
    pub fn build(&self) -> &Build {
        &self.build
    }

    /// The cache the jobs publish into.
    pub fn cache(&self) -> &Cache {
        &self.cache
    }

    /// The key of `source` compiled with `constants` here.
    ///
    /// # Errors
    ///
    /// [`Error::Constants`] when two constants share a name.
    pub fn key<S: AsRef<str>, F: AsRef<[SourceFile<S>]>>(
        &self,
        source: &Source<S, F>,
        constants: &[(S, Value)],
    ) -> Result<Key> {
        Key::new(source, constants, &self.build)
    }

    /// The directory of each requested module, in the order of `requests`: the one a root holds,
    /// or the one a compile job publishes. The jobs run at most `max_jobs` at once in this
    /// process, and each holds one of the host's slots while it runs.
    ///
    /// # Errors
    ///
    /// The first failed request's error: a source the host has no toolchain for, a job that
    /// fails (with its log), or a file that cannot be written.
    pub fn ensure(&self, requests: &[Request]) -> Result<Vec<PathBuf>> {
        let next = Mutex::new(0_usize);
        let found: Mutex<Vec<Option<Result<PathBuf>>>> =
            Mutex::new((0..requests.len()).map(|_| None).collect());

        std::thread::scope(|scope| {
            for _ in 0..self.max_jobs.clamp(1, requests.len().max(1)) {
                scope.spawn(|| {
                    loop {
                        let index = {
                            let mut next = next
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            let index = *next;
                            *next += 1;
                            index
                        };
                        let Some(request) = requests.get(index) else {
                            break;
                        };
                        let result = self.one(request);
                        found
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)[index] =
                            Some(result);
                    }
                });
            }
        });

        found
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .into_iter()
            .map(|result| {
                result.unwrap_or_else(|| Err(Error::Constants("a request was not run".to_owned())))
            })
            .collect()
    }

    /// The module of one request: found, or compiled by a job once this process holds its key.
    fn one(&self, request: &Request) -> Result<PathBuf> {
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        let (environment, toolchain) = self.environment.as_ref().map_err(|error| {
            Error::Toolchain {
                kind: Some(request.source.kind()),
                message: format!(
                    "{} ({}) is in no root of the cache, and this host compiles nothing: {error}",
                    request.source.name(),
                    request.key
                ),
            }
        })?;
        toolchain.require(request.source.kind())?;

        let _held = self.cache.hold(&request.key)?;
        if let Some(found) = self.cache.find(&request.key) {
            return Ok(found);
        }

        let _slot = self.slot(request.source.kind())?;
        let staged = self.cache.stage(&request.key)?;
        let workspace = staged.with_extension("work");
        let compiled = self.run(environment, toolchain, request, &workspace, &staged);
        let _ = std::fs::remove_dir_all(&workspace);
        if let Err(error) = compiled {
            let _ = std::fs::remove_dir_all(&staged);
            return Err(error);
        }

        let record = Record {
            source: format!("{} {}", request.source.kind(), request.source.name()),
            constants: constants(&request.constants),
            target: self.build.target.clone(),
            device: self.build.device.clone(),
            toolchain: self.build.toolchain.clone(),
        };
        self.cache.publish(&request.key, &staged, &record)
    }

    /// Runs one compile job: the source's files written strictly inside `workspace`, the driver
    /// run there under time and memory bounds (J1) with the request on its standard input and its
    /// output in the log.
    fn run(
        &self,
        environment: &Environment,
        toolchain: &Toolchain,
        request: &Request,
        workspace: &Path,
        output: &Path,
    ) -> Result<()> {
        if workspace.exists() {
            std::fs::remove_dir_all(workspace).map_err(|error| Error::io(workspace, error))?;
        }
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
        let job = Job {
            kind: request.source.kind().name(),
            key: request.key.as_str(),
            module: request.source.module(),
            kernel: request.source.kernel(),
            fields: match constants(&request.constants) {
                serde_json::Value::Object(fields) => fields,
                _ => serde_json::Map::new(),
            },
            package: workspace,
            output,
            target: serde_json::Value::Object(target),
            jobs: self.max_jobs,
            cache: &self.pins,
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
        let mut command = environment.compile();
        command
            .current_dir(workspace)
            .stdin(Stdio::piped())
            .stdout(log)
            .stderr(errors);

        let limits = JobLimits {
            timeout: self.job_timeout,
            memory_bytes: peak(&self.peak_memory, request.source.kind()),
        };
        let key_str = request.key.to_string();
        let name = request.source.name();
        let outcome = run_bounded(
            &mut command,
            Some(&input),
            limits,
            &key_str,
            &name,
            &log_path,
        )?;

        match outcome {
            BoundedOutcome::Exited(status) if status.success() => {
                verify_directory_confined(output)?;
                Ok(())
            }
            BoundedOutcome::Exited(status) => Err(Error::Job {
                key: key_str,
                name,
                log: format!("{status}; {}:\n{}", log_path.display(), log_tail(&log_path)),
            }),
            BoundedOutcome::TimedOut { elapsed, limit } => Err(Error::Job {
                key: key_str,
                name,
                log: format!(
                    "compile job timed out after {:.2}s (limit {:.2}s) and was killed; {}:\n{}",
                    elapsed.as_secs_f64(),
                    limit.as_secs_f64(),
                    log_path.display(),
                    log_tail(&log_path),
                ),
            }),
            BoundedOutcome::MemoryExceeded { observed, limit } => Err(Error::Job {
                key: key_str,
                name,
                log: format!(
                    "compile job exceeded memory limit ({observed} bytes > {limit} bytes) and was \
                     killed; {}:\n{}",
                    log_path.display(),
                    log_tail(&log_path),
                ),
            }),
        }
    }

    /// One of the host's job slots, held until the returned guard drops, taken once the host's
    /// memory holds one job of `kind` beside its reserve. When `/proc/meminfo` cannot be read,
    /// fails closed by serializing compilations to slot 0 (single-job mode) rather than assuming
    /// unbounded memory.
    fn slot(&self, kind: Kind) -> Result<SlotGuard<'_>> {
        let needed = self
            .host_reserve
            .saturating_add(peak(&self.peak_memory, kind));
        acquire_slot(
            &self.slots,
            self.max_jobs,
            needed,
            &self.gate,
            WAIT,
            available_memory,
        )
    }
}

/// Reads the last 40 lines of a compile job's log file.
fn log_tail(log_path: &Path) -> String {
    let text = std::fs::read_to_string(log_path).unwrap_or_default();
    text.lines()
        .rev()
        .take(40)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect::<Vec<_>>()
        .join("\n")
}

/// Acquires a bounded host compile slot from `slots`, gating concurrency on `read_memory` and
/// waking via `gate` whenever an in-process job releases its slot.
fn acquire_slot<'a>(
    slots: &Path,
    max_jobs: usize,
    needed: u64,
    gate: &'a SlotGate,
    wait: Duration,
    mut read_memory: impl FnMut() -> Option<u64>,
) -> Result<SlotGuard<'a>> {
    loop {
        let seen = gate.generation();
        let available = read_memory();
        // Fail closed when host memory cannot be measured: serialize all compilations through
        // slot 0 rather than admitting parallel jobs with an unknown memory floor.
        let limit = match available {
            Some(_) => max_jobs.max(1),
            None => 1,
        };

        for index in 0..limit {
            let path = slots.join(format!("{index}.lock"));
            let file = File::create(&path).map_err(|error| Error::io(&path, error))?;
            if file.try_lock().is_err() {
                continue;
            }
            let permitted = match available {
                Some(bytes) => bytes >= needed,
                None => index == 0,
            };
            if permitted {
                return Ok(SlotGuard {
                    file: Some(file),
                    gate,
                });
            }
            drop(file);
            break;
        }
        gate.wait_since(seen, wait);
    }
}

/// The constants as the compile request states them: an object by name.
fn constants(constants: &[OwnedConstant]) -> serde_json::Value {
    let mut fields = serde_json::Map::new();
    for (name, value) in constants {
        fields.insert(
            name.as_ref().to_owned(),
            serde_json::to_value(value).unwrap_or(serde_json::Value::Null),
        );
    }
    serde_json::Value::Object(fields)
}

/// The host memory available to new work without swapping, in bytes: the kernel's
/// `MemAvailable` estimate.
fn available_memory() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kilobytes: u64 = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemAvailable:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kilobytes * 1024)
}

#[cfg(test)]
mod tests {
    use std::process::{Command, Stdio};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use crate::Error;
    use crate::source::File as SourceFile;

    use super::{
        BoundedOutcome, JobLimits, SlotGate, acquire_slot, run_bounded, validate_workspace_path,
        verify_directory_confined, write_workspace_files,
    };

    #[test]
    fn unreadable_meminfo_serializes_to_single_job() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));

        std::thread::scope(|scope| {
            for _ in 0..4 {
                let path = dir.path().to_path_buf();
                let gate = Arc::clone(&gate);
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                scope.spawn(move || {
                    let _guard =
                        acquire_slot(&path, 4, 1 << 30, &gate, Duration::from_secs(5), || None)
                            .unwrap();
                    let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(current, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(15));
                    active.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });

        assert_eq!(peak.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn slot_release_wakes_waiter_via_condvar() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let held = acquire_slot(dir.path(), 1, 1024, &gate, Duration::from_secs(5), || {
            Some(1024 * 1024)
        })
        .unwrap();

        let started = Arc::new(AtomicU64::new(0));
        let path = dir.path().to_path_buf();
        let waiter_gate = Arc::clone(&gate);
        let waiter_started = Arc::clone(&started);
        let handle = std::thread::spawn(move || {
            waiter_started.store(1, Ordering::Release);
            let began = Instant::now();
            let _guard = acquire_slot(&path, 1, 1024, &waiter_gate, Duration::from_secs(5), || {
                Some(1024 * 1024)
            })
            .unwrap();
            began.elapsed()
        });

        while started.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(20));
        let dropped_at = Instant::now();
        drop(held);

        let total = handle.join().unwrap();
        let wake_delay = dropped_at.elapsed();
        assert!(
            total < Duration::from_secs(1) && wake_delay < Duration::from_secs(1),
            "expected immediate condvar wake, waited {total:?} (wake delay {wake_delay:?})"
        );
    }

    #[test]
    fn low_memory_waits_until_memory_recovers() {
        let dir = tempfile::tempdir().unwrap();
        let gate = Arc::new(SlotGate::new());
        let available = Arc::new(AtomicU64::new(512));

        let path = dir.path().to_path_buf();
        let waiter_gate = Arc::clone(&gate);
        let waiter_mem = Arc::clone(&available);
        let handle = std::thread::spawn(move || {
            let _guard = acquire_slot(&path, 2, 1024, &waiter_gate, Duration::from_secs(5), || {
                Some(waiter_mem.load(Ordering::Acquire))
            })
            .unwrap();
            waiter_mem.load(Ordering::Acquire)
        });

        std::thread::sleep(Duration::from_millis(20));
        available.store(2048, Ordering::Release);
        gate.notify();

        let observed = handle.join().unwrap();
        assert_eq!(observed, 2048);
    }

    /// J1: a compile subprocess that runs past its wall-clock deadline is killed promptly.
    #[test]
    fn j1_timed_out_job_is_killed() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("timeout.log");
        let mut command = Command::new("sh");
        command
            .args(["-c", "sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let began = Instant::now();
        let outcome = run_bounded(
            &mut command,
            None,
            JobLimits {
                timeout: Duration::from_millis(150),
                memory_bytes: 1 << 30,
            },
            "deadbeef",
            "sleep-test",
            &log,
        )
        .unwrap();

        assert!(
            matches!(outcome, BoundedOutcome::TimedOut { .. }),
            "expected TimedOut"
        );
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "timed-out subprocess must be killed promptly, took {:?}",
            began.elapsed()
        );
    }

    /// J1: a compile subprocess whose resident memory exceeds its bound is killed.
    #[test]
    fn j1_oversized_memory_job_is_killed() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("oom.log");
        let mut command = Command::new("python3");
        command
            .args([
                "-c",
                "import time; buf = bytearray(48 * 1024 * 1024); buf[::4096] = b'x' * (len(buf) // 4096); time.sleep(10)",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        let began = Instant::now();
        let outcome = run_bounded(
            &mut command,
            None,
            JobLimits {
                timeout: Duration::from_secs(10),
                memory_bytes: 16 * 1024 * 1024,
            },
            "feedface",
            "mem-test",
            &log,
        )
        .unwrap();

        assert!(
            matches!(outcome, BoundedOutcome::MemoryExceeded { .. }),
            "expected MemoryExceeded"
        );
        assert!(
            began.elapsed() < Duration::from_secs(5),
            "memory-exceeding subprocess must be killed promptly, took {:?}",
            began.elapsed()
        );
    }

    /// J1: paths escaping the workspace (`..`, absolute, NUL, or symlinks) are refused and never
    /// write outside the workspace.
    #[test]
    fn j1_escaping_workspace_paths_are_rejected() {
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

            // Staged output verification also rejects symlinks planted by a compiler subprocess.
            let staged = parent.path().join("staged");
            std::fs::create_dir_all(&staged).unwrap();
            std::os::unix::fs::symlink(&target_outside, staged.join("module.cubin")).unwrap();
            let out_err = verify_directory_confined(&staged).unwrap_err();
            assert!(matches!(out_err, Error::WorkspacePath { .. }));
        }
    }
}
