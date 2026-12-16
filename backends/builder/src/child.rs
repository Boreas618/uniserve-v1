//! Toolchain children: the processes that run package code on the base's behalf, confined and
//! bounded under the toolchain confinement assumption: a toolchain child ends within its time and
//! memory limits and writes files only in its working directories.
//!
//! A package's code runs natively in two places, both in a child of the base: the build of a
//! deployment's root crate (cargo runs its build scripts and procedural macros) and a kernel's
//! compile job (the compile driver imports the package's build module). A [`Child`] is the one way
//! the base runs either, and what it guarantees holds for every process the child starts:
//!
//! - **Files.** The child writes only beneath the directories it is given ([`Child::writable`]),
//!   into the files it is given ([`Child::writable_file`]) and in a scratch directory of its own
//!   (its `TMPDIR`, and its working directory unless it is given one, removed when it ends), and
//!   reads every file except the base's sealing keys ([`crate::seal`]). Landlock enforces both in
//!   the kernel; a host whose kernel offers no Landlock runs no toolchain child at all
//!   ([`Error::Unconfined`]).
//! - **Environment.** The child runs with the base's environment and the changes it is given,
//!   less the injection a profiler of the base hands down to the processes it starts
//!   ([`without_profiler`]): a confined child cannot reach the profiler's agent.
//! - **Time and memory.** The child ends within its wall-clock limit and the resident memory of
//!   all its processes (the program and every process it starts) stays within its memory limit,
//!   or every one of them is killed.
//! - **Lifetime.** Every process the child starts ends with it: when the child's program exits,
//!   when a limit is reached, and when the process that started it dies.
//!
//! The process tree is held by a reaper: a process the base forks between itself and the
//! program, which is the program's child subreaper (`PR_SET_CHILD_SUBREAPER`), so a process that
//! leaves the program's process group or session, or whose parent exits, is reparented to the
//! reaper and stays in the tree the limits account. The reaper kills the whole tree once the
//! program exits or the base asks it to, and it watches a pipe whose only writer is the base (its
//! lifeline): the base's exit, however it happens, closes the pipe and the reaper kills the tree.
//! The reaper leads a session of its own, so a signal sent to the base's process group or session
//! (the daemon ending an engine's session, the Storage Server shooting down an engine's group)
//! never ends the reaper together with the base, which would leave the tree with no process to
//! end it: the reaper sees the lifeline close and ends the tree itself. The tree holds none of the
//! base's descriptors (the reaper closes them before it starts the program), so it holds nothing
//! of the base's once the base is gone.
//! A cgroup would hold the tree as well; the subreaper needs no delegated cgroup hierarchy, which
//! a container's read-only cgroup file system does not give.
//!
//! The reaper is no process of the child: it runs none of the child's code and allocates nothing
//! once forked, so its resident pages are the base's, which the fork shares copy-on-write (an
//! engine's whole heap). The program, from its fork until its `execve`, is a copy of the reaper
//! running the base's code alone, so its resident pages are the base's too. The memory limit
//! therefore bounds the processes beneath the reaper once the program executed, the memory the
//! child's own work holds, which a caller reserves for it before it starts
//! (`builder_config.peak_memory`). The program's execution is the end of a close-on-exec pipe
//! only the program writes: its `execve` closes it, as does its exit when it could not execute.

use std::collections::BTreeMap;
use std::ffi::{CString, OsStr, OsString};
use std::fs::File;
use std::io;
use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::ExitStatus;
use std::time::{Duration, Instant};

pub use service::{Cancel, Cancellation};

/// Starts the single lightweight pre-CUDA toolchain spawner helper process for this executable.
///
/// Calling `fork(2)` directly inside a serving GPU engine process that maps hundreds of GiB of
/// CUDA VMM and pinned host memory holds the Linux `mmap_lock` write lock while duplicating page
/// tables, freezing every serving worker and scheduler thread for 20-35 ms per compiled module.
/// Starting this tiny helper once before CUDA contexts or VMM arenas exist lets [`Child::run`]
/// delegate every `fork(2)` over a local Unix socket (`SCM_RIGHTS`) into the helper's tiny
/// non-CUDA address space (~0.1 ms, zero engine `mmap_lock` contention) while preserving 100% of
/// Landlock, subreaper, lifeline, `RLIMIT_CPU`, `SCHED_BATCH`, and `IOPRIO_CLASS_IDLE` isolation.
///
/// Idempotent: subsequent calls in the same process are a no-op.
///
/// # Errors
///
/// Returns an I/O error if the Unix control socketpair or initial helper `fork(2)` fails.
pub fn init_spawner() -> io::Result<()> {
    spawner::init()
}

/// Interval between `/proc/<pid>/status` RSS samples when a memory limit is active (Linux
/// `/proc` VmRSS provides no fd notification without a delegated cgroup).
const MEMORY_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Opens a Linux `pidfd` for `pid` (`O_CLOEXEC` is applied automatically by the kernel) so
/// `poll(2)` wakes immediately when `pid` exits without periodic sleeps.
fn pidfd_open(pid: libc::pid_t) -> io::Result<OwnedFd> {
    // SAFETY: `SYS_pidfd_open` is a kernel syscall taking `(pid, flags=0)` and returning a fresh
    // close-on-exec file descriptor or `-1` with `errno`.
    let raw = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0 as libc::c_uint) };
    if raw < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `raw` is a newly created descriptor owned exclusively here.
    Ok(unsafe { OwnedFd::from_raw_fd(raw as RawFd) })
}

/// The file a process's direct children are listed in (`CONFIG_PROC_CHILDREN`), which the reaper
/// reads to kill its tree and the base reads to account its memory.
const CHILDREN: &[u8] = b"/proc/thread-self/children\0";

/// Why a toolchain child could not run.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The host cannot confine a toolchain child as the toolchain confinement assumption
    /// requires, so none runs.
    #[error("this host cannot confine a toolchain child (toolchain confinement): {0}")]
    Unconfined(String),

    /// The child could not be started: a pipe, the fork, its program, its directory.
    #[error("starting {program}: {source}")]
    Spawn {
        program: String,
        #[source]
        source: io::Error,
    },
}

/// Where one of a child's output streams goes.
#[derive(Debug)]
pub enum Sink {
    /// Kept in memory and returned in [`Finished`].
    Capture,
    /// Written to the file.
    File(File),
    /// Discarded.
    Null,
}

/// How a child ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChildExit {
    /// The program exited, or was killed by a signal it did not get from the base, with this
    /// status. Every process it left was killed before the child was reported finished.
    Exited(ExitStatus),
    /// The child ran past its wall-clock limit and every process of it was killed.
    TimedOut { elapsed: Duration, limit: Duration },
    /// The resident memory of the child's processes exceeded the limit and every process of it
    /// was killed.
    MemoryExceeded { observed: u64, limit: u64 },
    /// The caller signalled cancellation and every process of the child was killed.
    Cancelled,
}

/// A child that ended: how, and the output it was asked to keep.
#[derive(Debug)]
pub struct Finished {
    pub outcome: ChildExit,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl Finished {
    /// Whether the program exited successfully within its limits.
    pub fn success(&self) -> bool {
        matches!(self.outcome, ChildExit::Exited(status) if status.success())
    }
}

/// A toolchain child: a program, what it may write, and its limits.
#[derive(Debug)]
pub struct Child {
    program: OsString,
    args: Vec<OsString>,
    /// Changes to the base's environment, in order: a value, or the variable's removal.
    env: Vec<(OsString, Option<OsString>)>,
    /// The working directory; the child's scratch directory when none is stated.
    directory: Option<PathBuf>,
    input: Vec<u8>,
    stdout: Sink,
    stderr: Sink,
    writable: Vec<PathBuf>,
    files: Vec<PathBuf>,
    timeout: Duration,
    /// When true, `timeout` is enforced as an inactivity window reset whenever the child emits
    /// stdout or stderr progress bytes (used for long-running pin downloads).
    reset_timeout_on_output: bool,
    memory: u64,
    cancel_signal: Option<service::Cancellation>,
}

impl Child {
    /// A child running `program`, ended once it runs `timeout` or, once the program executed,
    /// its processes' resident memory exceeds `memory` bytes. It runs in its scratch directory
    /// and may write nothing else until it is given where ([`Self::current_dir`],
    /// [`Self::writable`]); its standard input is empty and its output discarded until stated.
    pub fn new(program: impl AsRef<OsStr>, timeout: Duration, memory: u64) -> Self {
        Self {
            program: program.as_ref().to_owned(),
            args: Vec::new(),
            env: Vec::new(),
            directory: None,
            input: Vec::new(),
            stdout: Sink::Null,
            stderr: Sink::Null,
            writable: Vec::new(),
            files: Vec::new(),
            timeout,
            reset_timeout_on_output: false,
            memory,
            cancel_signal: None,
        }
    }

    /// Treats `timeout` as a progress inactivity window rather than a fixed wall-clock ceiling:
    /// every byte read from stdout or stderr slides the deadline forward by `timeout`.
    #[must_use]
    pub fn reset_timeout_on_output(mut self) -> Self {
        self.reset_timeout_on_output = true;
        self
    }

    /// Cancels the child and kills its process tree immediately when `cancel` signals, without
    /// periodic polling (`poll(2)` watches the cancellation descriptor directly).
    #[must_use]
    pub fn cancel_with(mut self, cancel: Cancellation) -> Self {
        self.cancel_signal = Some(cancel);
        self
    }

    /// Runs the program in `directory` rather than its scratch directory; the child writes there
    /// only if it is also [`Self::writable`].
    #[must_use]
    pub fn current_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.directory = Some(directory.into());
        self
    }

    /// Adds `arg` to the program's arguments.
    #[must_use]
    pub fn arg(mut self, arg: impl AsRef<OsStr>) -> Self {
        self.args.push(arg.as_ref().to_owned());
        self
    }

    /// Adds every one of `args` to the program's arguments.
    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        self.args
            .extend(args.into_iter().map(|arg| arg.as_ref().to_owned()));
        self
    }

    /// Sets the variable `key` of the child's environment, which is the base's otherwise.
    #[must_use]
    pub fn env(mut self, key: impl AsRef<OsStr>, value: impl AsRef<OsStr>) -> Self {
        self.env
            .push((key.as_ref().to_owned(), Some(value.as_ref().to_owned())));
        self
    }

    /// Removes the variable `key` from the child's environment.
    #[must_use]
    pub fn env_remove(mut self, key: impl AsRef<OsStr>) -> Self {
        self.env.push((key.as_ref().to_owned(), None));
        self
    }

    /// The bytes the program reads on its standard input.
    #[must_use]
    pub fn input(mut self, input: impl Into<Vec<u8>>) -> Self {
        self.input = input.into();
        self
    }

    /// Where the program's standard output goes.
    #[must_use]
    pub fn stdout(mut self, sink: Sink) -> Self {
        self.stdout = sink;
        self
    }

    /// Where the program's standard error goes.
    #[must_use]
    pub fn stderr(mut self, sink: Sink) -> Self {
        self.stderr = sink;
        self
    }

    /// Lets the child create, change and remove files beneath `directory`, which must exist when
    /// the child runs.
    #[must_use]
    pub fn writable(mut self, directory: impl Into<PathBuf>) -> Self {
        self.writable.push(directory.into());
        self
    }

    /// Lets the child rewrite the existing file `file` in place, and nothing else beside it.
    #[must_use]
    pub fn writable_file(mut self, file: impl Into<PathBuf>) -> Self {
        self.files.push(file.into());
        self
    }

    /// Runs the child to its end.
    ///
    /// # Errors
    ///
    /// [`Error::Unconfined`] when the host cannot confine it (no Landlock, no list of a process's
    /// children, a writable directory that holds a sealing key); [`Error::Spawn`] when it
    /// cannot be started.
    pub fn run(self) -> Result<Finished, Error> {
        let name = self.program.to_string_lossy().into_owned();
        let spawn = |source: io::Error| Error::Spawn {
            program: name.clone(),
            source,
        };

        if self
            .cancel_signal
            .as_ref()
            .is_some_and(service::Cancellation::is_cancelled)
        {
            return Ok(Finished {
                outcome: ChildExit::Cancelled,
                stdout: Vec::new(),
                stderr: Vec::new(),
            });
        }

        if !Path::new(OsStr::from_bytes(&CHILDREN[..CHILDREN.len() - 1])).exists() {
            return Err(Error::Unconfined(
                "the kernel lists no process's children (/proc/<pid>/task/<tid>/children), so a \
                 child's processes cannot all be found and ended"
                    .to_owned(),
            ));
        }
        // The child's scratch directory: its `TMPDIR`, and its working directory unless it is
        // given one. It lies beside nothing of the base's, and is removed once every process of
        // the child ended.
        let scratch = Scratch::new().map_err(spawn)?;
        let mut writable = self.writable.clone();
        writable.push(scratch.0.clone());
        let ruleset = landlock::ruleset(&writable, &self.files)?;

        let mut changes = vec![(
            OsString::from("TMPDIR"),
            Some(scratch.0.clone().into_os_string()),
        )];
        changes.extend(self.env.iter().cloned());
        let environment = environment(&changes);
        let working = self.directory.clone().unwrap_or_else(|| scratch.0.clone());
        let program = resolve(&self.program, &environment, &working).map_err(spawn)?;
        let argv: Vec<CString> = std::iter::once(self.program.clone())
            .chain(self.args.iter().cloned())
            .map(c_string)
            .collect::<io::Result<_>>()
            .map_err(spawn)?;
        let envp: Vec<CString> = environment
            .into_iter()
            .map(|(key, value)| {
                let mut entry = key.into_vec();
                entry.push(b'=');
                entry.extend(value.into_vec());
                c_string(OsString::from_vec(entry))
            })
            .collect::<io::Result<_>>()
            .map_err(spawn)?;
        let directory = c_string(working.into_os_string()).map_err(spawn)?;

        let (stdin_read, stdin_write) = pipe().map_err(spawn)?;
        let (stdout_read, stdout_write) = sink(self.stdout).map_err(spawn)?;
        let (stderr_read, stderr_write) = sink(self.stderr).map_err(spawn)?;
        let (lifeline_read, lifeline_write) = pipe().map_err(spawn)?;
        let (status_read, status_write) = pipe().map_err(spawn)?;
        let (exec_read, exec_write) = pipe().map_err(spawn)?;

        // `RLIMIT_CPU` counts cumulative CPU seconds across all threads of a process, so scale
        // the safety-net ceiling by host parallelism to avoid SIGXCPU killing a multi-threaded
        // compiler (`nvcc`/`rustc`) before the wall-clock timeout expires.
        let threads =
            std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get) as u64;
        let cpu = if self.reset_timeout_on_output {
            libc::rlimit {
                rlim_cur: libc::RLIM_INFINITY,
                rlim_max: libc::RLIM_INFINITY,
            }
        } else {
            let seconds = self
                .timeout
                .as_secs()
                .saturating_add(1)
                .max(1)
                .saturating_mul(threads);
            libc::rlimit {
                rlim_cur: seconds as libc::rlim_t,
                rlim_max: seconds as libc::rlim_t,
            }
        };

        let (reaper, reaper_pidfd, direct_child) = if let Some(helper) = spawner::client() {
            let (reaper, pidfd) = helper
                .spawn(
                    &program,
                    &argv,
                    &envp,
                    &directory,
                    cpu,
                    [
                        ruleset.as_raw_fd(),
                        stdin_read.as_raw_fd(),
                        stdout_write.as_raw_fd(),
                        stderr_write.as_raw_fd(),
                        lifeline_read.as_raw_fd(),
                        status_write.as_raw_fd(),
                        exec_write.as_raw_fd(),
                    ],
                )
                .map_err(spawn)?;
            drop((ruleset, stdin_read, stdout_write, stderr_write));
            drop((lifeline_read, status_write, exec_write));
            (reaper, pidfd, false)
        } else {
            let mut argv_pointers: Vec<*const libc::c_char> =
                argv.iter().map(|arg| arg.as_ptr()).collect();
            argv_pointers.push(std::ptr::null());
            let mut envp_pointers: Vec<*const libc::c_char> =
                envp.iter().map(|entry| entry.as_ptr()).collect();
            envp_pointers.push(std::ptr::null());
            let prepared = Prepared {
                program: program.as_ptr(),
                argv: argv_pointers.as_ptr(),
                envp: envp_pointers.as_ptr(),
                directory: directory.as_ptr(),
                ruleset: ruleset.as_raw_fd(),
                stdin: stdin_read.as_raw_fd(),
                stdout: stdout_write.as_raw_fd(),
                stderr: stderr_write.as_raw_fd(),
                lifeline: lifeline_read.as_raw_fd(),
                status: status_write.as_raw_fd(),
                exec: exec_write.as_raw_fd(),
                cpu,
            };

            // SAFETY: the forked process runs only `reap`, which calls async-signal-safe functions
            // on memory prepared above and never returns; this process keeps every buffer `prepared`
            // points into alive until the fork returned.
            let reaper = unsafe { libc::fork() };
            if reaper < 0 {
                return Err(spawn(io::Error::last_os_error()));
            }
            if reaper == 0 {
                // SAFETY: see above; this is the forked process.
                unsafe { reap(&prepared) }
            }

            // The child's ends of every pipe live in the reaper and the program alone, so each of
            // this process's reads ends when they do.
            drop((ruleset, stdin_read, stdout_write, stderr_write));
            drop((lifeline_read, status_write, exec_write));

            let pidfd = match pidfd_open(reaper) {
                Ok(fd) => fd,
                Err(error) => {
                    drop(lifeline_write);
                    let mut status = 0;
                    // SAFETY: `reaper` is a direct child created by `fork` above; reap it before returning.
                    while unsafe { libc::waitpid(reaper, &mut status, 0) } < 0
                        && errno() == libc::EINTR
                    {}
                    return Err(Error::Unconfined(format!(
                        "pidfd_open for child reaper failed: {error}"
                    )));
                }
            };
            (reaper, pidfd, true)
        };
        nonblocking(&exec_read);
        let mut streams = Streams::new(stdin_write, self.input, stdout_read, stderr_read);
        let started = Instant::now();
        let mut deadline = started + self.timeout;
        let mut last_output_bytes = 0_usize;
        let mut lifeline = Some(lifeline_write);
        let mut limited = None;
        // Until the program executed, the tree's resident pages are the base's (the module's
        // documentation), so its memory is read only from then on.
        let mut executed = false;
        let mut last_memory_check: Option<Instant> = None;
        loop {
            let exited = if direct_child {
                reaped(reaper)
            } else {
                spawner::pidfd_exited(reaper_pidfd.as_raw_fd())
            };
            if exited {
                break;
            }
            if limited.is_none() {
                let now = Instant::now();
                if self
                    .cancel_signal
                    .as_ref()
                    .is_some_and(service::Cancellation::is_cancelled)
                {
                    limited = Some(ChildExit::Cancelled);
                } else if now >= deadline {
                    limited = Some(ChildExit::TimedOut {
                        elapsed: now.saturating_duration_since(started),
                        limit: self.timeout,
                    });
                } else if self.memory > 0 {
                    executed = executed || ended(&exec_read);
                    if executed
                        && last_memory_check
                            .is_none_or(|prev| prev.elapsed() >= MEMORY_CHECK_INTERVAL)
                    {
                        last_memory_check = Some(now);
                        let observed = held_memory(reaper as u32);
                        if observed > self.memory {
                            limited = Some(ChildExit::MemoryExceeded {
                                observed,
                                limit: self.memory,
                            });
                        }
                    }
                }
                if limited.is_some() {
                    // Closing the lifeline asks the reaper to kill the tree; it exits once the
                    // tree is gone, waking `reaper_pidfd` immediately.
                    drop(lifeline.take());
                }
            }

            // Compute exact event-driven `poll(2)` wait duration: infinite once cancelled/timed-out
            // and waiting solely on `reaper_pidfd`, otherwise the exact wall-clock deadline (plus
            // descriptor wakeups for `cancel_signal` and `exec_read`, zero polling when no RSS cap
            // is active).
            let mut watch = Vec::with_capacity(3);
            watch.push(reaper_pidfd.as_raw_fd());
            if limited.is_none() {
                if let Some(cancel_signal) = &self.cancel_signal {
                    watch.push(cancel_signal.as_fd().as_raw_fd());
                }
                if self.memory > 0 && !executed {
                    watch.push(exec_read.as_raw_fd());
                }
            }
            let wait = if limited.is_some() {
                None
            } else {
                let mut until = deadline.saturating_duration_since(Instant::now());
                if self.memory > 0 && executed {
                    let next_mem = last_memory_check.map_or(Duration::ZERO, |prev| {
                        MEMORY_CHECK_INTERVAL.saturating_sub(prev.elapsed())
                    });
                    until = until.min(next_mem);
                }
                Some(until)
            };
            streams.pump(&watch, wait);
            if self.reset_timeout_on_output && limited.is_none() {
                let current_output = streams.bytes_read();
                if current_output > last_output_bytes {
                    last_output_bytes = current_output;
                    deadline = Instant::now() + self.timeout;
                }
            }
        }
        drop(reaper_pidfd);
        drop(lifeline);

        let records = read_all(status_read);
        // Every process in the reaper's tree ended before the reaper exited, so stdout/stderr
        // pipes already hold their final bytes and EOF. Drain non-blocking once; only wait for
        // remaining pipe bytes when the child was NOT cancelled so cancellation never blocks up
        // to `self.timeout`.
        streams.pump(&[], Some(Duration::ZERO));
        if !matches!(limited, Some(ChildExit::Cancelled)) {
            while !streams.ended() {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                streams.pump(&[], Some(remaining));
            }
        }
        let (stdout, stderr) = streams.into_output();
        drop(scratch);

        let outcome = match limited {
            Some(limited) => limited,
            None => match records {
                Record::Exited(status) => ChildExit::Exited(ExitStatus::from_raw(status)),
                Record::Failed { stage, errno } => {
                    return Err(spawn(io::Error::other(format!(
                        "{stage}: {}",
                        io::Error::from_raw_os_error(errno)
                    ))));
                }
                Record::Missing => {
                    return Err(spawn(io::Error::other(
                        "the child's reaper ended without reporting the program's end",
                    )));
                }
            },
        };
        Ok(Finished {
            outcome,
            stdout,
            stderr,
        })
    }
}

/// A child's scratch directory, readable and writable by the user alone, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        use std::os::unix::fs::DirBuilderExt as _;

        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!(
            "hlse-child-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        let _ = crate::seal::remove_tree(&path);
        std::fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = crate::seal::remove_tree(&self.0);
    }
}

/// What the forked processes use, prepared before the fork: nothing after it allocates.
struct Prepared {
    program: *const libc::c_char,
    argv: *const *const libc::c_char,
    envp: *const *const libc::c_char,
    directory: *const libc::c_char,
    ruleset: RawFd,
    stdin: RawFd,
    stdout: RawFd,
    stderr: RawFd,
    lifeline: RawFd,
    status: RawFd,
    /// The write end of the pipe whose end tells the base the program executed: close-on-exec,
    /// held by the program alone once the reaper forked it.
    exec: RawFd,
    cpu: libc::rlimit,
}

/// The record kinds the reaper and the program write on the status pipe, each followed by one
/// value: `STARTING`, `CONFINING` and `EXECUTING` an `errno` of the stage that failed, `EXITED`
/// the program's wait status.
const STARTING: i32 = 1;
const CONFINING: i32 = 2;
const EXECUTING: i32 = 3;
const EXITED: i32 = 4;

/// What the status pipe reported.
enum Record {
    Exited(i32),
    Failed { stage: &'static str, errno: i32 },
    Missing,
}

/// Reads every record of the status pipe: a failure the program reported before it could run
/// wins over the exit status the reaper reported after it.
fn read_all(status: OwnedFd) -> Record {
    let mut file = File::from(status);
    let mut bytes = Vec::new();
    let _ = io::Read::read_to_end(&mut file, &mut bytes);

    let mut record = Record::Missing;
    let (records, _) = bytes.as_chunks::<8>();
    for chunk in records {
        let kind = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let value = i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let stage = match kind {
            STARTING => "forking the program",
            CONFINING => "confining the program",
            EXECUTING => "executing the program",
            EXITED => {
                if matches!(record, Record::Missing) {
                    record = Record::Exited(value);
                }
                continue;
            }
            _ => continue,
        };
        record = Record::Failed {
            stage,
            errno: value,
        };
    }
    record
}

/// Lowers the calling Linux thread/process CPU scheduling priority (`nice 19` + `SCHED_BATCH`).
///
/// # Safety
///
/// Async-signal-safe raw system calls operating solely on the calling thread/process (`0`).
unsafe fn lower_cpu_priority() {
    // SAFETY: `setpriority(PRIO_PROCESS, 0, 19)` and `sched_setscheduler(0, SCHED_BATCH, ...)`
    // target only the calling Linux thread (`who = 0` / `pid = 0`), require no privilege, and
    // touch no shared Rust memory.
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let param = libc::sched_param { sched_priority: 0 };
        let _ = libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
    }
}

/// Lowers the calling background thread's CPU scheduling priority (`nice 19` + `SCHED_BATCH`) so
/// background compilation, module teardown, and host heap purging never preempt live serving
/// worker or scheduler threads. Best-effort: failures keep the default scheduling policy.
pub fn lower_thread_priority() {
    // SAFETY: `lower_cpu_priority` targets only the calling thread and touches no shared memory.
    unsafe {
        lower_cpu_priority();
    }
}

/// Lowers a newly forked toolchain child's CPU priority (`nice 19`, `SCHED_BATCH`) and I/O
/// scheduling class (`IOPRIO_CLASS_IDLE`, falling back to lowest best-effort) so background
/// compilers and descendants never preempt live serving threads or contend on storage I/O.
///
/// # Safety
///
/// Async-signal-safe raw system calls only; safe to invoke in a freshly forked child process
/// (including `CommandExt::pre_exec`).
pub(crate) unsafe fn lower_child_priority() {
    const IOPRIO_WHO_PROCESS: libc::c_long = 1;
    const IOPRIO_CLASS_BE: libc::c_long = 2;
    const IOPRIO_CLASS_IDLE: libc::c_long = 3;
    const IOPRIO_CLASS_SHIFT: u32 = 13;

    // SAFETY: every call below is an async-signal-safe raw Linux syscall operating solely on the
    // calling process (`0`) and stack values.
    unsafe {
        lower_cpu_priority();
        let idle = IOPRIO_CLASS_IDLE << IOPRIO_CLASS_SHIFT;
        if libc::syscall(
            libc::SYS_ioprio_set,
            IOPRIO_WHO_PROCESS,
            0 as libc::c_long,
            idle,
        ) != 0
        {
            let lowest_be = (IOPRIO_CLASS_BE << IOPRIO_CLASS_SHIFT) | 7;
            let _ = libc::syscall(
                libc::SYS_ioprio_set,
                IOPRIO_WHO_PROCESS,
                0 as libc::c_long,
                lowest_be,
            );
        }
    }
}

/// The reaper: the forked process between the base and the program. It forks the program, reaps
/// every process reparented to it, and kills the whole tree once the program exits or its
/// lifeline closes, then reports the program's end and exits.
///
/// # Safety
///
/// Called only in a process just forked from a multithreaded one: it calls async-signal-safe
/// functions alone, on memory `prepared` points into, and never returns.
unsafe fn reap(prepared: &Prepared) -> ! {
    // SAFETY: every call is an async-signal-safe system call on descriptors and memory the
    // caller prepared before the fork, as the function's contract states.
    unsafe {
        let keep = [
            prepared.ruleset,
            prepared.stdin,
            prepared.stdout,
            prepared.stderr,
            prepared.lifeline,
            prepared.status,
            prepared.exec,
        ];
        close_others(keep);
        // Out of the base's session and process group: the signals that end the base's session
        // or group end the base, whose lifeline then ends this tree, and never this reaper
        // before it ended the tree (a freshly forked process leads no group, so this succeeds).
        libc::setsid();
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
        // Keep the reaper's polling wakes at lowest CPU priority beside serving threads.
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 19);

        // The base's signal mask and its ignored SIGPIPE are the base's own; the program starts
        // with neither, as every program the shell starts.
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        libc::sigprocmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);

        let program = libc::fork();
        if program < 0 {
            report(prepared.status, STARTING, errno());
            libc::_exit(1);
        }
        if program == 0 {
            start(prepared);
        }
        // The program holds the only write end of the exec pipe from here on, which its `execve`
        // closes.
        for fd in [
            prepared.ruleset,
            prepared.stdin,
            prepared.stdout,
            prepared.stderr,
            prepared.exec,
        ] {
            libc::close(fd);
        }

        // Event-driven child-exit descriptor via `pidfd_open(program)` (Linux >= 5.3, guaranteed
        // on every kernel supporting Landlock >= 5.13). Fail closed if `pidfd_open` fails rather
        // than blocking solely on `lifeline`.
        let program_pidfd =
            libc::syscall(libc::SYS_pidfd_open, program, 0 as libc::c_uint) as RawFd;
        if program_pidfd < 0 {
            let err = *libc::__errno_location();
            let mut status = None;
            kill_tree(program, &mut status);
            report(prepared.status, STARTING, err);
            libc::_exit(0);
        }

        let mut status: Option<libc::c_int> = None;
        loop {
            loop {
                let mut raw = 0;
                let reaped = libc::waitpid(-1, &mut raw, libc::WNOHANG);
                if reaped <= 0 {
                    break;
                }
                if reaped == program {
                    status = Some(raw);
                }
            }
            if status.is_some() {
                break;
            }
            // Event-driven block on both `lifeline` closure and `program` exit: zero periodic
            // polling wakeups while the toolchain child runs.
            let mut fds = [
                libc::pollfd {
                    fd: prepared.lifeline,
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: program_pidfd,
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            let ready = libc::poll(fds.as_mut_ptr(), 2, -1);
            if ready > 0 && fds[0].revents != 0 {
                break;
            }
        }
        libc::close(program_pidfd);

        kill_tree(program, &mut status);
        if let Some(status) = status {
            report(prepared.status, EXITED, status);
        }
        libc::_exit(0)
    }
}

/// The program: in its own process group, with the child's standard streams, directory, CPU
/// limit and confinement, executed.
///
/// # Safety
///
/// As [`reap`].
unsafe fn start(prepared: &Prepared) -> ! {
    // SAFETY: as in `reap`: async-signal-safe system calls on prepared memory alone.
    unsafe {
        libc::close(prepared.lifeline);
        libc::setpgid(0, 0);
        if libc::dup2(prepared.stdin, 0) < 0
            || libc::dup2(prepared.stdout, 1) < 0
            || libc::dup2(prepared.stderr, 2) < 0
            || libc::chdir(prepared.directory) != 0
        {
            report(prepared.status, EXECUTING, errno());
            libc::_exit(127);
        }
        libc::setrlimit(libc::RLIMIT_CPU, &prepared.cpu);
        // A toolchain child prepares what a deployment loads later, beside serving: at the
        // lowest CPU/IO priority under `SCHED_BATCH`, it and every process it starts take no core
        // or disk queue a serving thread wants. Lowering one's own priority needs no privilege.
        lower_child_priority();

        // Landlock binds the process and everything it starts from here on; no new privileges
        // is what lets an unprivileged process bind itself, and keeps a set-user-ID program from
        // leaving the bounds.
        if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
            || libc::syscall(
                libc::SYS_landlock_restrict_self,
                prepared.ruleset,
                0 as libc::c_uint,
            ) != 0
        {
            report(prepared.status, CONFINING, errno());
            libc::_exit(126);
        }
        libc::close(prepared.ruleset);

        libc::execve(prepared.program, prepared.argv, prepared.envp);
        report(prepared.status, EXECUTING, errno());
        libc::_exit(127)
    }
}

/// Kills every process of the reaper's tree and reaps it: each round signals the reaper's
/// children, whose own children are reparented to the reaper as they die, until it has none.
///
/// # Safety
///
/// As [`reap`].
unsafe fn kill_tree(program: libc::pid_t, status: &mut Option<libc::c_int>) {
    // SAFETY: as in `reap`: async-signal-safe system calls, reading into a stack buffer.
    unsafe {
        loop {
            libc::kill(-program, libc::SIGKILL);
            let listed = libc::open(CHILDREN.as_ptr().cast(), libc::O_RDONLY | libc::O_CLOEXEC);
            if listed >= 0 {
                let mut buffer = [0_u8; 512];
                let mut pid: libc::pid_t = 0;
                loop {
                    let read = libc::read(listed, buffer.as_mut_ptr().cast(), buffer.len());
                    if read <= 0 {
                        break;
                    }
                    for &byte in &buffer[..read as usize] {
                        if byte.is_ascii_digit() {
                            pid = pid
                                .saturating_mul(10)
                                .saturating_add(i32::from(byte - b'0'));
                        } else {
                            if pid > 0 {
                                libc::kill(pid, libc::SIGKILL);
                                libc::kill(-pid, libc::SIGKILL);
                            }
                            pid = 0;
                        }
                    }
                }
                if pid > 0 {
                    libc::kill(pid, libc::SIGKILL);
                    libc::kill(-pid, libc::SIGKILL);
                }
                libc::close(listed);
            }

            // Reap all currently terminated children; if descendants remain after `SIGKILL`,
            // block in `waitpid` until the kernel completes tearing down the next child rather
            // than polling with `nanosleep`.
            let mut reaped_any = false;
            loop {
                let mut raw = 0;
                let reaped = libc::waitpid(-1, &mut raw, libc::WNOHANG);
                if reaped > 0 {
                    reaped_any = true;
                    if reaped == program && status.is_none() {
                        *status = Some(raw);
                    }
                    continue;
                }
                if reaped < 0 {
                    if errno() == libc::EINTR {
                        continue;
                    }
                    // `ECHILD`: every descendant in the subreaper tree is gone.
                    return;
                }
                break;
            }
            if !reaped_any {
                let mut raw = 0;
                let reaped = libc::waitpid(-1, &mut raw, 0);
                if reaped < 0 && errno() != libc::EINTR {
                    return;
                }
                if reaped == program && status.is_none() {
                    *status = Some(raw);
                }
            }
        }
    }
}

/// Writes one record on the status pipe.
///
/// # Safety
///
/// As [`reap`].
unsafe fn report(fd: RawFd, kind: i32, value: i32) {
    let mut record = [0_u8; 8];
    record[..4].copy_from_slice(&kind.to_le_bytes());
    record[4..].copy_from_slice(&value.to_le_bytes());
    // SAFETY: writes the stack record it is given the length of.
    unsafe {
        libc::write(fd, record.as_ptr().cast(), record.len());
    }
}

/// Closes every descriptor but `keep`: a forked process holds a copy of each descriptor of the
/// base, another child's lifeline among them, which would keep that lifeline open past the
/// base's exit.
///
/// # Safety
///
/// As [`reap`].
unsafe fn close_others<const N: usize>(mut keep: [RawFd; N]) {
    keep.sort_unstable();
    let sorted = &keep[..];

    let mut close_range_ok = true;
    let mut first: libc::c_uint = 0;
    for &fd in sorted.iter() {
        let fd = fd as libc::c_uint;
        if fd > first {
            // SAFETY: closes descriptors of this process alone, none of them one it keeps.
            if unsafe { libc::syscall(libc::SYS_close_range, first, fd - 1, 0 as libc::c_uint) } < 0
            {
                close_range_ok = false;
                break;
            }
        }
        first = fd + 1;
    }
    if close_range_ok {
        // SAFETY: closes every descriptor above the last one this process keeps.
        if unsafe {
            libc::syscall(
                libc::SYS_close_range,
                first,
                libc::c_uint::MAX,
                0 as libc::c_uint,
            )
        } == 0
        {
            return;
        }
    }

    // Fallback when `SYS_close_range` is unavailable (`ENOSYS`/seccomp): close up to `RLIMIT_NOFILE`.
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: reads this process's own fd limit and closes descriptors not in `sorted`.
    let upper = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } == 0 {
        (limit.rlim_cur as RawFd).clamp(0, 65536)
    } else {
        4096
    };
    for fd in 0..upper {
        if !sorted.contains(&fd) {
            // SAFETY: closes a descriptor not in `keep`.
            unsafe {
                libc::close(fd);
            }
        }
    }
}

/// The calling thread's `errno`.
fn errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

/// Whether the reaper `pid` exited, reaping it if so.
fn reaped(pid: libc::pid_t) -> bool {
    let mut status = 0;
    // SAFETY: waits on this process's own child, writing only `status`.
    let waited = unsafe { libc::waitpid(pid, &mut status, libc::WNOHANG) };
    waited == pid || (waited < 0 && errno() == libc::ECHILD)
}

/// Lightweight pre-CUDA spawner helper process: receives prepared child descriptors over a Unix
/// `SOCK_STREAM` socket (`SCM_RIGHTS`), performs `fork(2)` inside its own tiny non-CUDA address
/// space so the serving engine never contends on `mmap_lock`, runs the identical [`reap`] child
/// confinement path, and returns `(reaper_pid, reaper_pidfd)` while reaping exited reapers via
/// `signalfd(SIGCHLD)`.
mod spawner {
    use std::ffi::CString;
    use std::io;
    use std::mem::{MaybeUninit, size_of};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
    use std::sync::{Mutex, OnceLock};

    use super::{Prepared, close_others, errno, reap};

    const CHILD_FD_COUNT: usize = 7;
    const HEADER_BYTES: usize = 24;
    /// Upper bound on one serialized spawn request payload (program + cwd + argv + envp).
    const MAX_PAYLOAD_BYTES: usize = 64 * 1024 * 1024;

    static CLIENT: OnceLock<SpawnerClient> = OnceLock::new();

    pub(super) struct SpawnerClient {
        socket: Mutex<OwnedFd>,
        _pid: libc::pid_t,
    }

    pub(super) fn client() -> Option<&'static SpawnerClient> {
        CLIENT.get()
    }

    pub(super) fn init() -> io::Result<()> {
        if CLIENT.get().is_some() {
            return Ok(());
        }
        let mut pair = [-1 as RawFd; 2];
        // SAFETY: `socketpair` initializes both descriptors on success.
        let rc = unsafe {
            libc::socketpair(
                libc::AF_UNIX,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC,
                0,
                pair.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the spawner helper executes exclusively async-signal-safe syscalls and `mmap`
        // allocations (never touching the parent's Rust or C heap allocators), so it is safe even
        // if `init_spawner` is called after other threads exist (e.g. unit tests) as well as at
        // single-threaded engine startup.
        let pid = unsafe { libc::fork() };
        if pid < 0 {
            let err = io::Error::last_os_error();
            close_raw_slice(&pair);
            return Err(err);
        }
        if pid == 0 {
            // SAFETY: freshly forked spawner process; closes everything except `[0, 1, 2, pair[1]]`
            // via raw syscalls and never returns.
            unsafe { run_helper(pair[1]) }
        }
        // SAFETY: `pair[1]` belongs to the forked child; close the parent's copy and take exclusive
        // ownership of `pair[0]`.
        let parent_fd = unsafe {
            libc::close(pair[1]);
            OwnedFd::from_raw_fd(pair[0])
        };
        let _ = CLIENT.set(SpawnerClient {
            socket: Mutex::new(parent_fd),
            _pid: pid,
        });
        Ok(())
    }

    /// Returns whether `pidfd` has signalled `POLLIN` (the referenced reaper process has exited).
    pub(super) fn pidfd_exited(pidfd: RawFd) -> bool {
        let mut pfd = libc::pollfd {
            fd: pidfd,
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `poll` reads/writes only `pfd` with timeout 0 (non-blocking).
        let rc = unsafe { libc::poll(&mut pfd, 1, 0) };
        rc > 0 && (pfd.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
    }

    impl SpawnerClient {
        pub(super) fn spawn(
            &self,
            program: &CString,
            argv: &[CString],
            envp: &[CString],
            directory: &CString,
            cpu: libc::rlimit,
            fds: [RawFd; CHILD_FD_COUNT],
        ) -> io::Result<(libc::pid_t, OwnedFd)> {
            let payload = encode_request(program, argv, envp, directory, cpu)?;
            let sock_guard = self
                .socket
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let sock = sock_guard.as_raw_fd();
            let len_bytes = (payload.len() as u32).to_le_bytes();
            send_with_fds(sock, &len_bytes, &fds)?;
            write_all_fd(sock, &payload)?;

            let mut reply = [0_u8; 8];
            let mut reply_fds = [-1 as RawFd; 1];
            let (read_bytes, got_fds) = recv_with_fds(sock, &mut reply, &mut reply_fds)?;
            if read_bytes != reply.len() {
                close_raw_slice(&reply_fds[..got_fds]);
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "toolchain spawner helper closed unexpectedly",
                ));
            }
            let reaper_pid = i32::from_le_bytes([reply[0], reply[1], reply[2], reply[3]]);
            let err_no = i32::from_le_bytes([reply[4], reply[5], reply[6], reply[7]]);
            if err_no != 0 {
                close_raw_slice(&reply_fds[..got_fds]);
                return Err(io::Error::from_raw_os_error(err_no));
            }
            if reaper_pid <= 0 || got_fds != 1 || reply_fds[0] < 0 {
                close_raw_slice(&reply_fds[..got_fds]);
                return Err(io::Error::other(
                    "toolchain spawner helper returned an invalid reaper pidfd",
                ));
            }
            // SAFETY: `reply_fds[0]` was received via `SCM_RIGHTS` with `MSG_CMSG_CLOEXEC` and is
            // owned exclusively here.
            let pidfd = unsafe { OwnedFd::from_raw_fd(reply_fds[0]) };
            Ok((reaper_pid, pidfd))
        }
    }

    fn encode_request(
        program: &CString,
        argv: &[CString],
        envp: &[CString],
        directory: &CString,
        cpu: libc::rlimit,
    ) -> io::Result<Vec<u8>> {
        let argc = u32::try_from(argv.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "too many child arguments"))?;
        let envc = u32::try_from(envp.len()).map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "too many child environment entries",
            )
        })?;
        let mut buf = Vec::with_capacity(
            HEADER_BYTES + program.as_bytes_with_nul().len() + directory.as_bytes_with_nul().len(),
        );
        buf.extend_from_slice(&cpu.rlim_cur.to_le_bytes());
        buf.extend_from_slice(&cpu.rlim_max.to_le_bytes());
        buf.extend_from_slice(&argc.to_le_bytes());
        buf.extend_from_slice(&envc.to_le_bytes());
        buf.extend_from_slice(program.as_bytes_with_nul());
        buf.extend_from_slice(directory.as_bytes_with_nul());
        for arg in argv {
            buf.extend_from_slice(arg.as_bytes_with_nul());
        }
        for entry in envp {
            buf.extend_from_slice(entry.as_bytes_with_nul());
        }
        if buf.len() > MAX_PAYLOAD_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "toolchain child spawn request exceeds maximum payload size",
            ));
        }
        Ok(buf)
    }

    fn close_raw_slice(fds: &[RawFd]) {
        for &fd in fds {
            if fd >= 0 {
                // SAFETY: closes a valid received descriptor owned locally.
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }

    fn write_all_fd(fd: RawFd, mut data: &[u8]) -> io::Result<()> {
        while !data.is_empty() {
            // SAFETY: `send` writes from `data` with `MSG_NOSIGNAL`.
            let n = unsafe { libc::send(fd, data.as_ptr().cast(), data.len(), libc::MSG_NOSIGNAL) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "short write to toolchain spawner socket",
                ));
            }
            data = &data[n as usize..];
        }
        Ok(())
    }

    fn send_with_fds(fd: RawFd, data: &[u8], fds: &[RawFd]) -> io::Result<()> {
        debug_assert!(fds.len() <= CHILD_FD_COUNT);

        #[repr(C)]
        union ControlBuf {
            raw: [u8; 128],
            _align: libc::cmsghdr,
        }

        let mut iov = libc::iovec {
            iov_base: data.as_ptr().cast_mut().cast(),
            iov_len: data.len(),
        };
        let mut cbuf = ControlBuf { raw: [0; 128] };
        let payload_bytes = std::mem::size_of_val(fds);
        // SAFETY: `CMSG_SPACE` / `CMSG_LEN` compute kernel control message sizes for `payload_bytes`.
        let space = unsafe { libc::CMSG_SPACE(payload_bytes as u32) } as usize;
        assert!(space <= size_of::<ControlBuf>());

        // SAFETY: zero-initializing `msghdr` and setting pointers to stack buffers alive across `sendmsg`.
        let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        if !fds.is_empty() {
            // SAFETY: `cbuf` was initialized via its `raw` byte array variant.
            msg.msg_control = unsafe { cbuf.raw.as_mut_ptr().cast() };
            msg.msg_controllen = space as _;
            // SAFETY: `msg_control` is aligned as `cmsghdr` and sized >= `space`.
            unsafe {
                let hdr = libc::CMSG_FIRSTHDR(&msg);
                (*hdr).cmsg_level = libc::SOL_SOCKET;
                (*hdr).cmsg_type = libc::SCM_RIGHTS;
                (*hdr).cmsg_len = libc::CMSG_LEN(payload_bytes as u32) as _;
                std::ptr::copy_nonoverlapping(
                    fds.as_ptr().cast::<u8>(),
                    libc::CMSG_DATA(hdr),
                    payload_bytes,
                );
            }
        }

        loop {
            // SAFETY: `msg` points exclusively to valid stack memory.
            let n = unsafe { libc::sendmsg(fd, &msg, libc::MSG_NOSIGNAL) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(err);
            }
            if n as usize != data.len() {
                write_all_fd(fd, &data[n as usize..])?;
            }
            return Ok(());
        }
    }

    fn recv_with_fds(
        fd: RawFd,
        buf: &mut [u8],
        out_fds: &mut [RawFd],
    ) -> io::Result<(usize, usize)> {
        #[repr(C)]
        union ControlBuf {
            raw: [u8; 128],
            _align: libc::cmsghdr,
        }

        let mut total_read = 0_usize;
        let mut got_fds = 0_usize;
        while total_read < buf.len() {
            let mut iov = libc::iovec {
                iov_base: buf[total_read..].as_mut_ptr().cast(),
                iov_len: buf.len() - total_read,
            };
            let mut cbuf = ControlBuf { raw: [0; 128] };
            // SAFETY: zero-initializing `msghdr` with stack buffers alive across `recvmsg`.
            let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
            msg.msg_iov = &mut iov;
            msg.msg_iovlen = 1;
            // SAFETY: `cbuf` was initialized via its `raw` byte array variant.
            msg.msg_control = unsafe { cbuf.raw.as_mut_ptr().cast() };
            msg.msg_controllen = size_of::<ControlBuf>() as _;

            // SAFETY: `msg` references stack buffers only.
            let n = unsafe { libc::recvmsg(fd, &mut msg, libc::MSG_CMSG_CLOEXEC) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                close_raw_slice(&out_fds[..got_fds]);
                return Err(err);
            }
            // SAFETY: iterating valid control messages populated by the kernel in `cbuf`.
            unsafe {
                let mut hdr = libc::CMSG_FIRSTHDR(&msg);
                while !hdr.is_null() {
                    if (*hdr).cmsg_level == libc::SOL_SOCKET && (*hdr).cmsg_type == libc::SCM_RIGHTS
                    {
                        let data_ptr = libc::CMSG_DATA(hdr);
                        let hdr_offset = data_ptr.offset_from(hdr.cast::<u8>()) as usize;
                        let data_len = ((*hdr).cmsg_len as usize).saturating_sub(hdr_offset);
                        let count = data_len / size_of::<RawFd>();
                        for i in 0..count {
                            let mut raw_fd = MaybeUninit::<RawFd>::uninit();
                            std::ptr::copy_nonoverlapping(
                                data_ptr.add(i * size_of::<RawFd>()),
                                raw_fd.as_mut_ptr().cast::<u8>(),
                                size_of::<RawFd>(),
                            );
                            let received = raw_fd.assume_init();
                            if got_fds < out_fds.len() {
                                out_fds[got_fds] = received;
                                got_fds += 1;
                            } else if received >= 0 {
                                libc::close(received);
                            }
                        }
                    }
                    hdr = libc::CMSG_NXTHDR(&msg, hdr);
                }
            }
            if n == 0 {
                break;
            }
            total_read += n as usize;
        }
        Ok((total_read, got_fds))
    }

    /// Reads exact `len` bytes from `fd` into `dst` using raw syscalls (async-signal-safe).
    unsafe fn read_exact_raw(fd: RawFd, dst: *mut u8, len: usize) -> bool {
        let mut offset = 0_usize;
        while offset < len {
            // SAFETY: caller provides valid buffer `[dst, dst + len)`.
            let n = unsafe { libc::recv(fd, dst.add(offset).cast(), len - offset, 0) };
            if n < 0 {
                if errno() == libc::EINTR {
                    continue;
                }
                return false;
            }
            if n == 0 {
                return false;
            }
            offset += n as usize;
        }
        true
    }

    /// Sends `(reaper_pid, err_no)` and optional `pidfd` back to the parent via raw syscalls.
    unsafe fn send_reply_raw(sock: RawFd, reaper_pid: i32, err_no: i32, pidfd: Option<RawFd>) {
        let mut reply = [0_u8; 8];
        reply[0..4].copy_from_slice(&reaper_pid.to_le_bytes());
        reply[4..8].copy_from_slice(&err_no.to_le_bytes());
        let fds = match pidfd {
            Some(fd) => [fd],
            None => [-1],
        };
        let slice = if pidfd.is_some() {
            &fds[..1]
        } else {
            &fds[..0]
        };
        let _ = send_with_fds(sock, &reply, slice);
    }

    /// Reaps any exited reaper children without blocking so zero zombies accumulate.
    unsafe fn reap_zombies() {
        let mut status = 0;
        loop {
            // SAFETY: non-blocking `waitpid(-1, WNOHANG)` reaps only exited direct children.
            let waited = unsafe { libc::waitpid(-1, &mut status, libc::WNOHANG) };
            if waited <= 0 {
                break;
            }
        }
    }

    /// Entry point of the forked spawner helper process. Uses raw syscalls and `mmap` alone (zero
    /// Rust/C allocator calls) and exits cleanly as soon as `sock` closes.
    unsafe fn run_helper(mut sock: RawFd) -> ! {
        // SAFETY: async-signal-safe syscalls only.
        unsafe {
            // Bind fds 0, 1, 2 to `/dev/null` and keep them open so every descriptor received via
            // `SCM_RIGHTS` is guaranteed >= 3 (never colliding with `dup2(..., 0/1/2)` in `start`).
            let devnull = libc::open(c"/dev/null".as_ptr(), libc::O_RDWR);
            if devnull >= 0 {
                if sock <= 2 {
                    let moved = libc::fcntl(sock, libc::F_DUPFD_CLOEXEC, 3);
                    if moved < 0 {
                        libc::_exit(1);
                    }
                    libc::close(sock);
                    sock = moved;
                }
                let _ = libc::dup2(devnull, 0);
                let _ = libc::dup2(devnull, 1);
                let _ = libc::dup2(devnull, 2);
                if devnull > 2 {
                    libc::close(devnull);
                }
                close_others([0, 1, 2, sock]);
            } else {
                close_others([sock]);
            }

            libc::setsid();
            let _ = libc::prctl(libc::PR_SET_NAME, c"hlse-spawner".as_ptr(), 0, 0, 0);
            let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 19);
            libc::signal(libc::SIGPIPE, libc::SIG_IGN);

            // Event-driven reaping of exited reapers via `signalfd(SIGCHLD)`.
            let mut chld_mask: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut chld_mask);
            libc::sigaddset(&mut chld_mask, libc::SIGCHLD);
            libc::sigprocmask(libc::SIG_BLOCK, &chld_mask, std::ptr::null_mut());
            let sigfd = libc::signalfd(-1, &chld_mask, libc::SFD_NONBLOCK | libc::SFD_CLOEXEC);

            loop {
                reap_zombies();
                let mut fds = [
                    libc::pollfd {
                        fd: sock,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                    libc::pollfd {
                        fd: sigfd,
                        events: libc::POLLIN,
                        revents: 0,
                    },
                ];
                let nfds = if sigfd >= 0 { 2 } else { 1 };
                let rc = libc::poll(fds.as_mut_ptr(), nfds, -1);
                if rc < 0 {
                    if errno() == libc::EINTR {
                        continue;
                    }
                    libc::_exit(0);
                }
                if sigfd >= 0 && fds[1].revents != 0 {
                    let mut info: libc::signalfd_siginfo = std::mem::zeroed();
                    while libc::read(
                        sigfd,
                        (&mut info as *mut libc::signalfd_siginfo).cast(),
                        size_of::<libc::signalfd_siginfo>(),
                    ) > 0
                    {}
                    reap_zombies();
                }
                if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0
                    && !handle_one(sock)
                {
                    libc::_exit(0);
                }
            }
        }
    }

    /// Reads one spawn request + 7 fds from `sock`, forks a lightweight [`reap`] child, and sends
    /// back `(reaper_pid, reaper_pidfd)`. Returns `false` on EOF / broken control socket.
    unsafe fn handle_one(sock: RawFd) -> bool {
        let mut len_bytes = [0_u8; 4];
        let mut child_fds = [-1 as RawFd; CHILD_FD_COUNT];
        let (read_bytes, got_fds) = match recv_with_fds(sock, &mut len_bytes, &mut child_fds) {
            Ok(res) => res,
            Err(_) => return false,
        };
        if read_bytes == 0 {
            close_raw_slice(&child_fds[..got_fds]);
            return false;
        }
        if read_bytes != 4 || got_fds != CHILD_FD_COUNT {
            close_raw_slice(&child_fds[..got_fds]);
            // SAFETY: sending error reply on valid `sock`.
            unsafe { send_reply_raw(sock, 0, libc::EPROTO, None) };
            return false;
        }
        let payload_len = u32::from_le_bytes(len_bytes) as usize;
        if !(HEADER_BYTES..=MAX_PAYLOAD_BYTES).contains(&payload_len) {
            close_raw_slice(&child_fds);
            // SAFETY: sending error reply on valid `sock`.
            unsafe { send_reply_raw(sock, 0, libc::EINVAL, None) };
            return false;
        }

        // SAFETY: `mmap` allocates anonymous private scratch memory without touching any heap lock.
        let payload_ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                payload_len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if payload_ptr == libc::MAP_FAILED {
            let err = errno();
            close_raw_slice(&child_fds);
            // SAFETY: sending error reply on valid control socket `sock`.
            unsafe { send_reply_raw(sock, 0, err, None) };
            return true;
        }
        let payload_bytes = payload_ptr.cast::<u8>();

        // SAFETY: `[payload_bytes, payload_bytes + payload_len)` is valid mapped memory.
        if !unsafe { read_exact_raw(sock, payload_bytes, payload_len) } {
            // SAFETY: `payload_ptr` was mapped with length `payload_len`.
            unsafe { libc::munmap(payload_ptr, payload_len) };
            close_raw_slice(&child_fds);
            return false;
        }

        // Parse header + NUL-terminated C strings in place inside `payload_bytes`.
        // SAFETY: `payload_len >= HEADER_BYTES` was checked above.
        let slice = unsafe { std::slice::from_raw_parts(payload_bytes, payload_len) };
        let rlim_cur = u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as libc::rlim_t;
        let rlim_max = u64::from_le_bytes([
            slice[8], slice[9], slice[10], slice[11], slice[12], slice[13], slice[14], slice[15],
        ]) as libc::rlim_t;
        let argc = u32::from_le_bytes([slice[16], slice[17], slice[18], slice[19]]) as usize;
        let envc = u32::from_le_bytes([slice[20], slice[21], slice[22], slice[23]]) as usize;

        let ptrs_count = match argc
            .checked_add(1)
            .and_then(|v| v.checked_add(envc))
            .and_then(|v| v.checked_add(1))
        {
            Some(v) => v,
            None => {
                // SAFETY: `payload_ptr` was mapped with `payload_len`; `sock` is valid.
                unsafe {
                    libc::munmap(payload_ptr, payload_len);
                    send_reply_raw(sock, 0, libc::EINVAL, None);
                }
                close_raw_slice(&child_fds);
                return true;
            }
        };
        let ptrs_bytes = match ptrs_count.checked_mul(size_of::<*const libc::c_char>()) {
            Some(v) if v > 0 && v <= MAX_PAYLOAD_BYTES => v,
            _ => {
                // SAFETY: `payload_ptr` was mapped with `payload_len`; `sock` is valid.
                unsafe {
                    libc::munmap(payload_ptr, payload_len);
                    send_reply_raw(sock, 0, libc::EINVAL, None);
                }
                close_raw_slice(&child_fds);
                return true;
            }
        };

        // SAFETY: `mmap` allocates anonymous private scratch memory for `argv`/`envp` pointers.
        let ptrs_raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                ptrs_bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptrs_raw == libc::MAP_FAILED {
            let err = errno();
            // SAFETY: `payload_ptr` was mapped with `payload_len`; `sock` is valid.
            unsafe {
                libc::munmap(payload_ptr, payload_len);
                send_reply_raw(sock, 0, err, None);
            }
            close_raw_slice(&child_fds);
            return true;
        }
        let ptrs = ptrs_raw.cast::<*const libc::c_char>();

        let mut cursor = HEADER_BYTES;
        let next_cstr = |cursor: &mut usize| -> Option<*const libc::c_char> {
            let start = *cursor;
            let rel = slice[start..].iter().position(|&b| b == 0)?;
            *cursor = start + rel + 1;
            // SAFETY: `start < payload_len` and NUL terminator exists within `slice`.
            Some(unsafe { payload_bytes.add(start).cast::<libc::c_char>() })
        };

        let mut parsed_ok = true;
        let program_ptr = match next_cstr(&mut cursor) {
            Some(ptr) => ptr,
            None => {
                parsed_ok = false;
                std::ptr::null()
            }
        };
        let directory_ptr = if parsed_ok {
            match next_cstr(&mut cursor) {
                Some(ptr) => ptr,
                None => {
                    parsed_ok = false;
                    std::ptr::null()
                }
            }
        } else {
            std::ptr::null()
        };

        // SAFETY: `ptrs` holds `argc + 1 + envc + 1` writable pointer slots mapped above.
        unsafe {
            if parsed_ok {
                for i in 0..argc {
                    match next_cstr(&mut cursor) {
                        Some(ptr) => ptrs.add(i).write(ptr),
                        None => {
                            parsed_ok = false;
                            break;
                        }
                    }
                }
            }
            if parsed_ok {
                ptrs.add(argc).write(std::ptr::null());
                for i in 0..envc {
                    match next_cstr(&mut cursor) {
                        Some(ptr) => ptrs.add(argc + 1 + i).write(ptr),
                        None => {
                            parsed_ok = false;
                            break;
                        }
                    }
                }
            }
            if parsed_ok {
                ptrs.add(argc + 1 + envc).write(std::ptr::null());
            }
        }

        if !parsed_ok {
            // SAFETY: unmapping the two scratch regions allocated above and replying on `sock`.
            unsafe {
                libc::munmap(ptrs_raw, ptrs_bytes);
                libc::munmap(payload_ptr, payload_len);
                send_reply_raw(sock, 0, libc::EINVAL, None);
            }
            close_raw_slice(&child_fds);
            return true;
        }

        let prepared = Prepared {
            program: program_ptr,
            argv: ptrs,
            // SAFETY: `argc + 1 < ptrs_count`, pointing to the start of `envp`.
            envp: unsafe { ptrs.add(argc + 1) },
            directory: directory_ptr,
            ruleset: child_fds[0],
            stdin: child_fds[1],
            stdout: child_fds[2],
            stderr: child_fds[3],
            lifeline: child_fds[4],
            status: child_fds[5],
            exec: child_fds[6],
            cpu: libc::rlimit { rlim_cur, rlim_max },
        };

        // SAFETY: `fork()` runs inside this tiny non-CUDA helper process; the child executes
        // `reap(&prepared)` on the mapped buffers and never returns, while the parent unmaps both
        // scratch regions and returns `(reaper, pidfd)` over `sock`.
        unsafe {
            let reaper = libc::fork();
            if reaper == 0 {
                reap(&prepared);
            }
            let fork_err = if reaper < 0 { errno() } else { 0 };

            libc::munmap(ptrs_raw, ptrs_bytes);
            libc::munmap(payload_ptr, payload_len);
            close_raw_slice(&child_fds);

            if reaper < 0 {
                send_reply_raw(sock, 0, fork_err, None);
                return true;
            }

            let pidfd = libc::syscall(libc::SYS_pidfd_open, reaper, 0 as libc::c_uint) as RawFd;
            if pidfd < 0 {
                let err = errno();
                send_reply_raw(sock, reaper, err, None);
                return true;
            }
            send_reply_raw(sock, reaper, 0, Some(pidfd));
            libc::close(pidfd);
        }
        true
    }
}

/// The host memory available to new work without swapping, in bytes: the kernel's
/// `MemAvailable` estimate, from which a caller sizes a child's memory limit.
pub fn available_memory() -> Option<u64> {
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

/// Effective host memory reserve in bytes for a compile or build job given live `available`
/// memory (`MemAvailable`): honors an explicit `builder_config.host_reserve` override when stated,
/// otherwise reserves `DEFAULT_HOST_RESERVE_PERCENT`% of `available`, always clamped to at most
/// half of `available` on constrained hosts so budgets stay positive.
pub fn effective_host_reserve(available: u64, host_reserve: Option<u64>) -> u64 {
    let requested = host_reserve.unwrap_or_else(|| {
        available.saturating_mul(u64::from(proto::config::DEFAULT_HOST_RESERVE_PERCENT)) / 100
    });
    requested.min(available / 2)
}

/// Resolves a child's resident memory ceiling in bytes: honors an explicit
/// `builder_config.peak_memory.<kind>` override when stated, otherwise derives the per-slot share
/// of host `MemAvailable` beyond [`effective_host_reserve`] (returns `0` when host memory cannot
/// be measured).
pub fn memory_limit(
    explicit: Option<u64>,
    available: Option<u64>,
    host_reserve: Option<u64>,
    slots: usize,
) -> u64 {
    if let Some(limit) = explicit {
        return limit;
    }
    let Some(available) = available.filter(|&bytes| bytes > 0) else {
        return 0;
    };
    let reserve = effective_host_reserve(available, host_reserve);
    let slots = slots.max(1) as u64;
    (available.saturating_sub(reserve) / slots).max(1)
}

/// The resident memory in bytes of every process the reaper `reaper` holds: its descendants,
/// found through each process's list of children, without the reaper itself. The reaper's
/// subreaper role keeps every process of the child beneath it, whatever session or process group
/// it moved to; the reaper's own pages are the base's, as are the program's until it executed,
/// so the base reads this only from then on (see the module's documentation).
fn held_memory(reaper: u32) -> u64 {
    let mut pending = children(reaper);
    let mut total: u64 = 0;
    while let Some(pid) = pending.pop() {
        total = total.saturating_add(resident(pid));
        pending.extend(children(pid));
    }
    total
}

/// The direct children of the process `pid`, across all its threads; none for a process that
/// ended.
fn children(pid: u32) -> Vec<u32> {
    let Ok(tasks) = std::fs::read_dir(format!("/proc/{pid}/task")) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for task in tasks.flatten() {
        let Ok(listed) = std::fs::read_to_string(task.path().join("children")) else {
            continue;
        };
        found.extend(
            listed
                .split_ascii_whitespace()
                .filter_map(|child| child.parse::<u32>().ok()),
        );
    }
    found
}

/// The resident memory of the process `pid` in bytes (`VmRSS`); none for a process that ended.
fn resident(pid: u32) -> u64 {
    let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|value| {
            value
                .trim()
                .trim_end_matches("kB")
                .trim()
                .parse::<u64>()
                .ok()
        })
        .map_or(0, |kilobytes| kilobytes.saturating_mul(1024))
}

/// Explicit ambient host environment variables that a confined child may inherit.
///
/// Every other host variable (including `LD_PRELOAD`, `LD_AUDIT`, `LD_LIBRARY_PATH`,
/// `CUDA_INJECTION64_PATH`, `NSYS_*`, `QUADD_*`, `CXXFLAGS`, `CFLAGS`, `LDFLAGS`,
/// `NVCC_PREPEND_FLAGS`, `CUDAFLAGS`, `TRITON_*`, `PYTHONPATH`, `PYTHONHOME`, `CPATH`, etc.)
/// is excluded unless explicitly set via [`Child::env`], preventing silent cache poisoning across
/// hosts and processes.
const AMBIENT_ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "TERM",
    "TZ",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "RUSTUP_HOME",
    "CARGO_HOME",
    "PKG_CONFIG_PATH",
    "PKG_CONFIG_LIBDIR",
    "CUDA_HOME",
    "CUDA_PATH",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
];

/// Subset of [`AMBIENT_ENV_ALLOWLIST`] whose values can influence compilation outputs and are
/// therefore hashed directly into [`crate::Key`] (`Build::env`).
const COMPILE_KEY_ENV_VARS: &[&str] = &["LANG", "LC_ALL", "LC_CTYPE", "TZ"];

/// Returns the deterministic map of allowlisted compile-relevant host environment variables
/// included in module cache keys ([`crate::Build`]).
pub fn compile_env_inputs() -> BTreeMap<String, String> {
    COMPILE_KEY_ENV_VARS
        .iter()
        .filter_map(|&name| {
            std::env::var_os(name)
                .map(|value| (name.to_owned(), value.to_string_lossy().into_owned()))
        })
        .collect()
}

/// The child's environment: only the explicitly allowlisted host variables
/// ([`AMBIENT_ENV_ALLOWLIST`]), with `changes` applied in order.
fn environment(changes: &[(OsString, Option<OsString>)]) -> Vec<(OsString, OsString)> {
    environment_from(std::env::vars_os(), changes)
}

/// Filters `host` through [`AMBIENT_ENV_ALLOWLIST`] and applies `changes` in order.
fn environment_from(
    host: impl IntoIterator<Item = (OsString, OsString)>,
    changes: &[(OsString, Option<OsString>)],
) -> Vec<(OsString, OsString)> {
    let mut environment: Vec<(OsString, OsString)> = host
        .into_iter()
        .filter(|(key, _)| {
            key.to_str()
                .is_some_and(|name| AMBIENT_ENV_ALLOWLIST.contains(&name))
        })
        .collect();
    for (key, value) in changes {
        environment.retain(|(present, _)| present != key);
        if let Some(value) = value {
            environment.push((key.clone(), value.clone()));
        }
    }
    environment
}

/// The file `program` names: itself when it names a path, else the first executable of that
/// name in the child's `PATH`. A relative path is resolved against the child's directory, where
/// the program starts.
fn resolve(
    program: &OsStr,
    environment: &[(OsString, OsString)],
    directory: &Path,
) -> io::Result<CString> {
    use std::os::unix::fs::PermissionsExt as _;

    if program.as_bytes().contains(&b'/') {
        let path = Path::new(program);
        let path = match path.is_absolute() {
            true => path.to_path_buf(),
            false => directory.join(path),
        };
        return c_string(path.into_os_string());
    }
    let search = environment
        .iter()
        .find(|(key, _)| key == "PATH")
        .map(|(_, value)| value.clone())
        .unwrap_or_else(|| OsString::from("/usr/local/bin:/usr/bin:/bin"));
    std::env::split_paths(&search)
        .map(|directory| directory.join(program))
        .find(|candidate| {
            std::fs::metadata(candidate)
                .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
        })
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!(
                    "{} is on no directory of the PATH",
                    program.to_string_lossy()
                ),
            )
        })
        .and_then(|path| c_string(path.into_os_string()))
}

/// `value` as a C string.
fn c_string(value: OsString) -> io::Result<CString> {
    CString::new(value.into_vec()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "an argument, a variable or a path holds a NUL byte",
        )
    })
}

/// A pipe whose ends are closed on `exec` and numbered above the standard streams, so the
/// program's `dup2` onto 0, 1 and 2 never overwrites one of them.
fn pipe() -> io::Result<(OwnedFd, OwnedFd)> {
    let (read, write) = service::pipe_cloexec()?;
    Ok((above_streams(read)?, above_streams(write)?))
}

/// `fd`, or a copy of it numbered 3 or above when it is one of the standard streams' numbers
/// (a process started with a closed standard stream gets those numbers for its next files).
fn above_streams(fd: OwnedFd) -> io::Result<OwnedFd> {
    if fd.as_raw_fd() > 2 {
        return Ok(fd);
    }
    // SAFETY: `fcntl` duplicates a descriptor this process owns.
    let copy = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
    if copy < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `copy` was just opened and is owned by nothing else.
    Ok(unsafe { OwnedFd::from_raw_fd(copy) })
}

/// The base's end and the program's end of an output stream going to `sink`.
fn sink(sink: Sink) -> io::Result<(Option<OwnedFd>, OwnedFd)> {
    match sink {
        Sink::Capture => pipe().map(|(read, write)| (Some(read), write)),
        Sink::File(file) => Ok((None, above_streams(OwnedFd::from(file))?)),
        Sink::Null => {
            let null = std::fs::OpenOptions::new().write(true).open("/dev/null")?;
            Ok((None, above_streams(OwnedFd::from(null))?))
        }
    }
}

/// The base's ends of a running child's standard streams: the input it still writes and the
/// output it reads, all without blocking.
struct Streams {
    input: Option<(OwnedFd, Vec<u8>, usize)>,
    stdout: Option<(OwnedFd, Vec<u8>)>,
    stderr: Option<(OwnedFd, Vec<u8>)>,
    kept: [Vec<u8>; 2],
}

impl Streams {
    fn new(
        stdin: OwnedFd,
        input: Vec<u8>,
        stdout: Option<OwnedFd>,
        stderr: Option<OwnedFd>,
    ) -> Self {
        for fd in std::iter::once(&stdin)
            .chain(stdout.iter())
            .chain(stderr.iter())
        {
            nonblocking(fd);
        }
        Self {
            // An empty input is the end of the input at once.
            input: (!input.is_empty()).then_some((stdin, input, 0)),
            stdout: stdout.map(|fd| (fd, Vec::new())),
            stderr: stderr.map(|fd| (fd, Vec::new())),
            kept: [Vec::new(), Vec::new()],
        }
    }

    /// Whether every output stream reached its end.
    fn ended(&self) -> bool {
        self.stdout.is_none() && self.stderr.is_none()
    }

    /// Total bytes read across stdout and stderr so far (both open and closed streams).
    fn bytes_read(&self) -> usize {
        self.stdout.as_ref().map_or(0, |(_, b)| b.len())
            + self.stderr.as_ref().map_or(0, |(_, b)| b.len())
            + self.kept[0].len()
            + self.kept[1].len()
    }

    /// Moves what is ready within `timeout` (`None` blocks indefinitely), multiplexing any
    /// caller-supplied `watch` descriptors (such as a `pidfd` or `exec` pipe) in the same
    /// `poll(2)` call.
    fn pump(&mut self, watch: &[RawFd], timeout: Option<Duration>) {
        let mut polled = Vec::with_capacity(3 + watch.len());
        if let Some((fd, _, _)) = &self.input {
            polled.push(libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLOUT,
                revents: 0,
            });
        }
        for (fd, _) in [&self.stdout, &self.stderr].into_iter().flatten() {
            polled.push(libc::pollfd {
                fd: fd.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            });
        }
        for &fd in watch {
            polled.push(libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            });
        }
        let timeout_ms = match timeout {
            Some(duration) => {
                let ms = duration.as_millis();
                if ms == 0 && !duration.is_zero() {
                    1
                } else {
                    ms.min(libc::c_int::MAX as u128) as libc::c_int
                }
            }
            None => -1,
        };
        if polled.is_empty() {
            return;
        }
        // SAFETY: `poll` reads and writes the `polled` array it is given the length of.
        let ready = unsafe {
            libc::poll(
                polled.as_mut_ptr(),
                polled.len() as libc::nfds_t,
                timeout_ms,
            )
        };
        if ready <= 0 {
            return;
        }

        if let Some((fd, input, written)) = &mut self.input {
            let finished = loop {
                // SAFETY: writes from the initialized remainder of `input`.
                let wrote = unsafe {
                    libc::write(
                        fd.as_raw_fd(),
                        input[*written..].as_ptr().cast(),
                        input.len() - *written,
                    )
                };
                if wrote > 0 {
                    *written += wrote as usize;
                    if *written == input.len() {
                        break true;
                    }
                    continue;
                }
                // `EAGAIN` waits for the next poll; any other error (`EPIPE`: the program stopped
                // reading) ends the input.
                break wrote < 0 && errno() != libc::EAGAIN;
            };
            if finished {
                self.input = None;
            }
        }
        for (index, stream) in [&mut self.stdout, &mut self.stderr].into_iter().enumerate() {
            let Some((fd, kept)) = stream else {
                continue;
            };
            let mut buffer = [0_u8; 1 << 16];
            let ended = loop {
                // SAFETY: reads into the stack buffer it is given the length of.
                let read =
                    unsafe { libc::read(fd.as_raw_fd(), buffer.as_mut_ptr().cast(), buffer.len()) };
                if read > 0 {
                    kept.extend_from_slice(&buffer[..read as usize]);
                    continue;
                }
                break read == 0 || errno() != libc::EAGAIN;
            };
            if ended {
                self.kept[index] = std::mem::take(kept);
                *stream = None;
            }
        }
    }

    /// The output kept of the standard output and the standard error.
    fn into_output(mut self) -> (Vec<u8>, Vec<u8>) {
        for (index, stream) in [self.stdout.take(), self.stderr.take()]
            .into_iter()
            .enumerate()
        {
            if let Some((_, kept)) = stream {
                self.kept[index] = kept;
            }
        }
        let [stdout, stderr] = self.kept;
        (stdout, stderr)
    }
}

/// Makes `fd` non-blocking.
fn nonblocking(fd: &OwnedFd) {
    // SAFETY: reads and sets the status flags of a descriptor this process owns.
    unsafe {
        let flags = libc::fcntl(fd.as_raw_fd(), libc::F_GETFL);
        libc::fcntl(fd.as_raw_fd(), libc::F_SETFL, flags | libc::O_NONBLOCK);
    }
}

/// Whether every write end of the pipe whose read end is `fd` (non-blocking) closed: a read
/// finds its end rather than no data yet. Nothing writes the pipes it is asked of, so a read
/// that returns data never happens and counts as not ended.
fn ended(fd: &OwnedFd) -> bool {
    let mut byte = 0_u8;
    // SAFETY: reads at most one byte into `byte` from a descriptor this process owns.
    let read = unsafe { libc::read(fd.as_raw_fd(), (&raw mut byte).cast(), 1) };
    read == 0
}

/// The Landlock ruleset of a child: what it may write and read.
mod landlock {
    use std::ffi::{CString, OsStr};
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};

    use super::Error;

    /// `landlock_create_ruleset`'s flag asking for the kernel's Landlock ABI version.
    const VERSION: u32 = 1;
    /// `landlock_add_rule`'s rule type of a file hierarchy.
    const PATH_BENEATH: libc::c_int = 1;

    const WRITE_FILE: u64 = 1 << 1;
    const READ_FILE: u64 = 1 << 2;
    const READ_DIR: u64 = 1 << 3;
    const REMOVE_DIR: u64 = 1 << 4;
    const REMOVE_FILE: u64 = 1 << 5;
    const MAKE_CHAR: u64 = 1 << 6;
    const MAKE_DIR: u64 = 1 << 7;
    const MAKE_REG: u64 = 1 << 8;
    const MAKE_SOCK: u64 = 1 << 9;
    const MAKE_FIFO: u64 = 1 << 10;
    const MAKE_BLOCK: u64 = 1 << 11;
    const MAKE_SYM: u64 = 1 << 12;
    /// ABI 2: linking or renaming a file into another directory.
    const REFER: u64 = 1 << 13;
    /// ABI 3: truncating a file.
    const TRUNCATE: u64 = 1 << 14;

    /// The rights a rule on a file (not a directory) may grant.
    const FILE_RIGHTS: u64 = WRITE_FILE | READ_FILE | TRUNCATE;

    #[repr(C)]
    struct RulesetAttr {
        handled_access_fs: u64,
        handled_access_net: u64,
    }

    #[repr(C, packed)]
    struct PathBeneathAttr {
        allowed_access: u64,
        parent_fd: libc::c_int,
    }

    /// The ruleset that lets a child write beneath `writable` and into `files`, and read every
    /// file but those of the base's sealing key directories ([`crate::seal::key_directories`]).
    ///
    /// Landlock grants rights beneath directories and denies the rest; reading is granted beneath
    /// every entry of each directory on the way from `/` to a key's directory except the entries
    /// on the way to any key's directory, which leaves the key directories alone unreadable.
    /// Listing directories is granted everywhere: it shows names, never contents.
    pub(super) fn ruleset(writable: &[PathBuf], files: &[PathBuf]) -> Result<OwnedFd, Error> {
        // SAFETY: asks for the ABI version, passing no attribute.
        let abi = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                std::ptr::null::<RulesetAttr>(),
                0_usize,
                VERSION,
            )
        };
        if abi < 1 {
            return Err(Error::Unconfined(format!(
                "the kernel offers no Landlock ({})",
                std::io::Error::last_os_error()
            )));
        }

        let mut writes = WRITE_FILE
            | REMOVE_DIR
            | REMOVE_FILE
            | MAKE_CHAR
            | MAKE_DIR
            | MAKE_REG
            | MAKE_SOCK
            | MAKE_FIFO
            | MAKE_BLOCK
            | MAKE_SYM;
        if abi >= 2 {
            writes |= REFER;
        }
        if abi >= 3 {
            writes |= TRUNCATE;
        }
        let handled = writes | READ_FILE | READ_DIR;

        let attr = RulesetAttr {
            handled_access_fs: handled,
            handled_access_net: 0,
        };
        // SAFETY: passes the attribute and its size; the kernel returns a new descriptor.
        let fd = unsafe {
            libc::syscall(
                libc::SYS_landlock_create_ruleset,
                &attr as *const RulesetAttr,
                std::mem::size_of::<RulesetAttr>(),
                0_u32,
            )
        };
        if fd < 0 {
            return Err(Error::Unconfined(format!(
                "a Landlock ruleset cannot be created ({})",
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: the kernel just opened `fd`, which nothing else owns.
        let ruleset = unsafe { OwnedFd::from_raw_fd(fd as libc::c_int) };

        let key_dirs = crate::seal::key_directories().map_err(|error| {
            Error::Unconfined(format!("cannot resolve sealing key directories: {error}"))
        })?;
        let mut protected = Vec::with_capacity(key_dirs.len());
        for (index, directory) in key_dirs.into_iter().enumerate() {
            match directory.canonicalize() {
                Ok(canonical) => protected.push(canonical),
                // Secondary cache-root key directories remembered across earlier runs in the same
                // process (e.g. dropped tempdirs in tests) no longer hold any file if removed.
                Err(error) if index > 0 && error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(Error::Unconfined(format!(
                        "cannot canonicalize sealing key directory {}: {error}",
                        directory.display()
                    )));
                }
            }
        }
        if protected.is_empty() {
            return Err(Error::Unconfined(
                "no sealing key directories resolved; refusing to allow unrestricted read of /"
                    .to_owned(),
            ));
        }

        allow(&ruleset, Path::new("/"), READ_DIR, true)?;
        for directory in writable {
            let canonical = directory
                .canonicalize()
                .map_err(|error| Error::Unconfined(format!("{}: {error}", directory.display())))?;
            if protected.iter().any(|protected| {
                protected.starts_with(&canonical) || canonical.starts_with(protected)
            }) {
                return Err(Error::Unconfined(format!(
                    "{} holds or lies in a directory of the base's sealing keys, which no \
                     toolchain child reads or writes",
                    directory.display()
                )));
            }
            allow(&ruleset, &canonical, handled, true)?;
        }
        let file_rights = FILE_RIGHTS & handled;
        for file in files
            .iter()
            .map(PathBuf::as_path)
            .chain([Path::new("/dev/null")])
        {
            allow(&ruleset, file, file_rights, true)?;
        }

        readable_except(&ruleset, &protected)?;
        Ok(ruleset)
    }

    /// Grants reading files beneath everything but the canonical directories `protected`:
    /// beneath each entry of every directory on the way to one of them, other than the entries
    /// on the way to any of them.
    fn readable_except(ruleset: &OwnedFd, protected: &[PathBuf]) -> Result<(), Error> {
        // Every directory on the way to a protected one, each listed once.
        let mut ways: Vec<&Path> = Vec::new();
        for directory in protected
            .iter()
            .flat_map(|protected| protected.ancestors().skip(1))
        {
            if !ways.contains(&directory) {
                ways.push(directory);
            }
        }
        for directory in ways {
            let is_cache_root = protected.iter().any(|dir| {
                dir.parent() == Some(directory) && dir.file_name() == Some(OsStr::new(".keys"))
            });
            let Ok(entries) = std::fs::read_dir(directory) else {
                continue;
            };
            for entry in entries.flatten() {
                // Inside a writable compile cache root (the parent of `.keys`), skip compiled
                // module directories (64-hex keys), staging dirs, locks, and logs: no toolchain
                // child reads other compiled modules, and skipping them eliminates O(N_modules)
                // `open(O_PATH)` + `stat` + `landlock_add_rule` RPC storms on shared NFS caches.
                if is_cache_root && is_cache_internal_entry(&entry.file_name()) {
                    continue;
                }
                // An entry that leads into a protected directory, or above one (the next
                // directory on its way, a symbolic link to it, or to one of the directories that
                // hold it), would grant it. `directory` is canonical, as every directory on the
                // way to a canonical one is, so only a symbolic link needs resolving.
                let real = match entry.file_type() {
                    Ok(kind) if !kind.is_symlink() => entry.path(),
                    _ => match entry.path().canonicalize() {
                        Ok(real) => real,
                        Err(_) => continue,
                    },
                };
                if protected
                    .iter()
                    .any(|protected| real.starts_with(protected) || protected.starts_with(&real))
                {
                    continue;
                }
                allow(ruleset, &real, READ_FILE, false)?;
            }
        }
        Ok(())
    }

    /// Whether `name` is an internal entry of a compile cache writable root that no compile child
    /// needs read rules for: a 64-hex compiled module key, `.staged-*`, `.locks`, or `.logs`.
    fn is_cache_internal_entry(name: &OsStr) -> bool {
        let bytes = name.as_bytes();
        bytes == b".locks"
            || bytes == b".logs"
            || bytes.starts_with(b".staged-")
            || (bytes.len() == 64
                && bytes
                    .iter()
                    .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f')))
    }

    /// Adds the rule granting `rights` beneath `path` (on `path` itself for a file); a path that
    /// cannot be opened fails the ruleset when `required`, and is skipped otherwise.
    fn allow(ruleset: &OwnedFd, path: &Path, rights: u64, required: bool) -> Result<(), Error> {
        let unconfined =
            |error: std::io::Error| Error::Unconfined(format!("{}: {error}", path.display()));
        let Ok(name) = CString::new(path.as_os_str().as_bytes()) else {
            return Err(unconfined(std::io::Error::other(
                "the path holds a NUL byte",
            )));
        };
        // SAFETY: opens a path-only descriptor of a NUL-terminated path.
        let fd = unsafe { libc::open(name.as_ptr(), libc::O_PATH | libc::O_CLOEXEC) };
        if fd < 0 {
            let error = std::io::Error::last_os_error();
            return match required {
                true => Err(unconfined(error)),
                false => Ok(()),
            };
        }
        // SAFETY: `fd` was just opened and is owned by nothing else.
        let parent = unsafe { OwnedFd::from_raw_fd(fd) };
        // Query file mode via `fstat` on the already-open `O_PATH` fd rather than issuing a
        // second path-based `stat` RPC.
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fstat` initializes `st` on success for the valid owned descriptor `parent`.
        let directory = unsafe { libc::fstat(parent.as_raw_fd(), st.as_mut_ptr()) } == 0
            && unsafe { (st.assume_init().st_mode & libc::S_IFMT) == libc::S_IFDIR };
        let rights = match directory {
            true => rights,
            false => rights & FILE_RIGHTS,
        };
        if rights == 0 {
            return Ok(());
        }
        let rule = PathBeneathAttr {
            allowed_access: rights,
            parent_fd: parent.as_raw_fd(),
        };
        // SAFETY: passes a path-beneath rule over a descriptor this process owns.
        let added = unsafe {
            libc::syscall(
                libc::SYS_landlock_add_rule,
                ruleset.as_raw_fd(),
                PATH_BENEATH,
                &rule as *const PathBeneathAttr,
                0_u32,
            )
        };
        if added != 0 {
            let error = std::io::Error::last_os_error();
            return match required {
                true => Err(unconfined(error)),
                false => Ok(()),
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::{OsStr, OsString};
    use std::io::Read as _;
    use std::time::{Duration, Instant};

    use super::{Child, ChildExit, Sink};

    #[test]
    fn cancel_with_terminates_running_child_promptly() {
        let dir = tempfile::tempdir().unwrap();
        let fifo = dir.path().join("ready.fifo");
        let c_fifo = std::ffi::CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: creates a named FIFO inside our private temporary directory.
        let fifo_rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
        assert_eq!(fifo_rc, 0);

        let (cancel, token) = service::Cancel::new().unwrap();
        let fifo_for_thread = fifo.clone();
        let trigger = std::thread::spawn(move || {
            // Blocks cleanly in the kernel until the child opens the FIFO and writes "ready".
            let mut reader = std::fs::File::open(&fifo_for_thread).unwrap();
            let mut buf = [0_u8; 8];
            let _ = reader.read(&mut buf);
            cancel.cancel();
        });

        let started = Instant::now();
        let finished = Child::new("sh", Duration::from_secs(30), 0)
            .args([
                "-c",
                &format!("echo ready > '{}'; exec sleep 30", fifo.display()),
            ])
            .writable(dir.path())
            .cancel_with(token)
            .run()
            .unwrap();
        trigger.join().unwrap();

        assert_eq!(finished.outcome, ChildExit::Cancelled);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancel_with took too long: {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn memory_limit_honors_explicit_override_and_scales_dynamically_when_unset() {
        const GIB: u64 = 1 << 30;

        // Explicit override takes precedence regardless of host available memory or slot count.
        assert_eq!(
            super::memory_limit(Some(64 << 20), Some(64 * GIB), Some(8 * GIB), 4),
            64 << 20
        );
        assert_eq!(
            super::memory_limit(Some(0), Some(64 * GIB), Some(8 * GIB), 4),
            0
        );

        // When unset (`None`), divides host headroom beyond `host_reserve` across active slots.
        assert_eq!(
            super::memory_limit(None, Some(64 * GIB), Some(8 * GIB), 4),
            14 * GIB
        );
        assert_eq!(
            super::memory_limit(None, Some(64 * GIB), Some(8 * GIB), 1),
            56 * GIB
        );

        // Proportional default reserve (5% of available) when `host_reserve` is `None`.
        assert_eq!(
            super::memory_limit(None, Some(100 * GIB), None, 1),
            95 * GIB
        );

        // On constrained hosts where `available <= host_reserve`, clamps reserve to half of
        // `available` so the derived cap remains positive instead of collapsing to unlimited `0`.
        assert_eq!(
            super::memory_limit(None, Some(8 * GIB), Some(8 * GIB), 4),
            GIB
        );
        assert_eq!(
            super::memory_limit(None, Some(8 * GIB), Some(8 * GIB), 1),
            4 * GIB
        );

        // Unmeasurable host memory returns `0` without fabricating a chip-specific constant.
        assert_eq!(super::memory_limit(None, None, Some(8 * GIB), 4), 0);
    }

    #[test]
    fn environment_from_applies_strict_allowlist_and_explicit_overrides() {
        let host = vec![
            (OsString::from("PATH"), OsString::from("/usr/bin")),
            (OsString::from("LANG"), OsString::from("C.UTF-8")),
            (OsString::from("CXXFLAGS"), OsString::from("-O0 -DPOISON")),
            (OsString::from("NVCC_PREPEND_FLAGS"), OsString::from("-G")),
            (OsString::from("LD_PRELOAD"), OsString::from("/tmp/evil.so")),
            (OsString::from("NSYS_SESSION"), OsString::from("123")),
        ];
        let changes = vec![
            (OsString::from("MAX_JOBS"), Some(OsString::from("4"))),
            (OsString::from("LANG"), Some(OsString::from("C"))),
        ];
        let env: std::collections::BTreeMap<OsString, OsString> =
            super::environment_from(host, &changes)
                .into_iter()
                .collect();

        assert_eq!(
            env.get(OsStr::new("PATH")),
            Some(&OsString::from("/usr/bin"))
        );
        assert_eq!(env.get(OsStr::new("LANG")), Some(&OsString::from("C")));
        assert_eq!(env.get(OsStr::new("MAX_JOBS")), Some(&OsString::from("4")));
        for blocked in [
            "CXXFLAGS",
            "NVCC_PREPEND_FLAGS",
            "LD_PRELOAD",
            "NSYS_SESSION",
        ] {
            assert!(!env.contains_key(OsStr::new(blocked)), "{blocked} leaked");
        }
    }

    #[test]
    fn reset_timeout_on_output_keeps_active_child_alive_and_kills_stalled_child() {
        // Active child emits output every 150ms for ~750ms under a 450ms inactivity timeout.
        let active = Child::new("sh", Duration::from_millis(450), 0)
            .args([
                "-c",
                "for i in 1 2 3 4 5; do echo tick-$i >&2; sleep 0.15; done",
            ])
            .stderr(Sink::Capture)
            .reset_timeout_on_output()
            .run()
            .unwrap();
        assert!(active.success(), "{active:?}");
        assert!(
            String::from_utf8_lossy(&active.stderr).contains("tick-5"),
            "missing final heartbeat: {}",
            String::from_utf8_lossy(&active.stderr)
        );

        // Silent child still times out promptly when no progress arrives.
        let stalled = Child::new("sh", Duration::from_millis(300), 0)
            .args(["-c", "sleep 10"])
            .stderr(Sink::Capture)
            .reset_timeout_on_output()
            .run()
            .unwrap();
        assert!(
            matches!(stalled.outcome, ChildExit::TimedOut { .. }),
            "expected TimedOut, got {:?}",
            stalled.outcome
        );
    }

    #[test]
    fn cancel_with_terminates_running_child_tree_promptly_without_waiting_for_timeout() {
        let (cancel, token) = super::Cancel::new().unwrap();
        let started = Instant::now();
        let handle = std::thread::spawn(move || {
            Child::new("sh", Duration::from_secs(60), 0)
                .args(["-c", "sleep 60 & wait"])
                .stdout(Sink::Capture)
                .stderr(Sink::Capture)
                .cancel_with(token)
                .run()
                .unwrap()
        });

        std::thread::sleep(Duration::from_millis(50));
        cancel.cancel();

        let finished = handle.join().unwrap();
        assert!(
            matches!(finished.outcome, ChildExit::Cancelled),
            "expected Cancelled, got {:?}",
            finished.outcome
        );
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "cancelled child took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn pre_cuda_spawner_runs_confined_children_concurrently_and_cancels_trees() {
        super::init_spawner().expect("spawner helper starts");

        // 1. Concurrent spawns with stdout, stderr, stdin, env, and Landlock confinement.
        let dir = tempfile::tempdir().expect("tempdir");
        let allowed = dir.path().join("allowed");
        let forbidden = dir.path().join("forbidden");
        std::fs::create_dir(&allowed).expect("create allowed");
        std::fs::create_dir(&forbidden).expect("create forbidden");

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|idx| {
                    let allowed = allowed.clone();
                    let forbidden = forbidden.clone();
                    scope.spawn(move || {
                        let out = Child::new("/bin/sh", Duration::from_secs(10), 256 << 20)
                            .args([
                                "-c",
                                "cat; echo err-$IDX >&2; echo ok > \"$ALLOWED/f-$IDX\"; \
                                 (echo bad > \"$FORBIDDEN/f-$IDX\" 2>/dev/null && exit 42) || true",
                            ])
                            .env("IDX", idx.to_string())
                            .env("ALLOWED", &allowed)
                            .env("FORBIDDEN", &forbidden)
                            .writable(&allowed)
                            .input(format!("in-{idx}"))
                            .stdout(Sink::Capture)
                            .stderr(Sink::Capture)
                            .run()
                            .expect("spawner child runs");
                        assert!(out.success(), "child {idx} failed: {out:?}");
                        assert_eq!(out.stdout, format!("in-{idx}").into_bytes());
                        let stderr_str = String::from_utf8_lossy(&out.stderr);
                        assert!(
                            stderr_str.starts_with(&format!("err-{idx}\n")),
                            "unexpected stderr for child {idx}: {stderr_str:?}"
                        );
                        assert!(
                            stderr_str.contains("Permission denied"),
                            "expected Landlock permission denial on stderr for child {idx}, got {stderr_str:?}"
                        );
                        assert!(allowed.join(format!("f-{idx}")).exists());
                        assert!(!forbidden.join(format!("f-{idx}")).exists());
                    })
                })
                .collect();
            for handle in handles {
                handle.join().expect("worker joined");
            }
        });

        // 2. Subreaper cancellation through the spawner kills grandchild trees promptly.
        let (cancel, token) = super::Cancel::new().expect("cancel channel");
        let handle = std::thread::spawn(move || {
            Child::new("/bin/sh", Duration::from_secs(30), 256 << 20)
                .args(["-c", "sleep 30 & wait"])
                .cancel_with(token)
                .run()
                .expect("cancelled spawner child runs")
        });
        let started = Instant::now();
        std::thread::sleep(Duration::from_millis(80));
        cancel.cancel();
        let finished = handle.join().expect("cancel thread joined");
        assert!(
            matches!(finished.outcome, ChildExit::Cancelled),
            "expected Cancelled, got {:?}",
            finished.outcome
        );
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "cancelling spawner child tree took {:?}",
            started.elapsed()
        );
    }
}
