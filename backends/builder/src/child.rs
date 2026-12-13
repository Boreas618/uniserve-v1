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
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

pub use service::{Cancel, Cancellation};

/// Interval between `/proc/<pid>/status` RSS samples when a memory limit is active (Linux
/// `/proc` VmRSS provides no fd notification without a delegated cgroup).
const MEMORY_CHECK_INTERVAL: Duration = Duration::from_millis(100);

/// Write end of the forked reaper's `SIGCHLD` self-pipe when `pidfd_open` is unavailable.
/// Used exclusively inside the forked single-threaded reaper process via async-signal-safe `write`.
static REAPER_SIGCHLD_PIPE_WRITE: AtomicI32 = AtomicI32::new(-1);

extern "C" fn reaper_sigchld_handler(_sig: libc::c_int) {
    // SAFETY: `__errno_location` returns the calling thread's `errno` slot; preserving it keeps
    // the signal handler strictly POSIX async-signal-safe.
    let saved_errno = unsafe { *libc::__errno_location() };
    let fd = REAPER_SIGCHLD_PIPE_WRITE.load(Ordering::Relaxed);
    if fd >= 0 {
        let byte = 1_u8;
        // SAFETY: `write(2)` is async-signal-safe and `fd` is a non-blocking self-pipe write end.
        let _ = unsafe { libc::write(fd, (&raw const byte).cast(), 1) };
    }
    // SAFETY: restores the thread-local `errno` slot saved on handler entry.
    unsafe {
        *libc::__errno_location() = saved_errno;
    }
}

/// Opens a Linux `pidfd` for `pid` (`O_CLOEXEC` is applied automatically by the kernel) so
/// `poll(2)` wakes immediately when `pid` exits without periodic sleeps.
fn pidfd_open(pid: libc::pid_t) -> Option<OwnedFd> {
    // SAFETY: `SYS_pidfd_open` is a kernel syscall taking `(pid, flags=0)` and returning a fresh
    // close-on-exec file descriptor or `-1` with `errno`.
    let raw = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0 as libc::c_uint) };
    if raw < 0 {
        return None;
    }
    // SAFETY: `raw` is a newly created descriptor owned exclusively here.
    Some(unsafe { OwnedFd::from_raw_fd(raw as RawFd) })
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

/// Wrapper adding `Debug` around [`service::Cancellation`] for [`Child`].
struct CancelSignal(service::Cancellation);

impl std::fmt::Debug for CancelSignal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Cancellation(..)")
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
    cancel_signal: Option<CancelSignal>,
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
        self.cancel_signal = Some(CancelSignal(cancel));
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
            .is_some_and(|signal| signal.0.is_cancelled())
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

        let mut argv_pointers: Vec<*const libc::c_char> =
            argv.iter().map(|arg| arg.as_ptr()).collect();
        argv_pointers.push(std::ptr::null());
        let mut envp_pointers: Vec<*const libc::c_char> =
            envp.iter().map(|entry| entry.as_ptr()).collect();
        envp_pointers.push(std::ptr::null());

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
        nonblocking(&exec_read);

        let reaper_pidfd = pidfd_open(reaper);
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
            if reaped(reaper) {
                break;
            }
            if limited.is_none() {
                let now = Instant::now();
                if self
                    .cancel_signal
                    .as_ref()
                    .is_some_and(|signal| signal.0.is_cancelled())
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
            if let Some(pidfd) = &reaper_pidfd {
                watch.push(pidfd.as_raw_fd());
            }
            if limited.is_none() {
                if let Some(cancel_signal) = &self.cancel_signal {
                    watch.push(cancel_signal.0.as_fd().as_raw_fd());
                }
                if self.memory > 0 && !executed {
                    watch.push(exec_read.as_raw_fd());
                }
            }
            let wait = if limited.is_some() {
                reaper_pidfd.is_none().then_some(MEMORY_CHECK_INTERVAL)
            } else {
                let mut until = deadline.saturating_duration_since(Instant::now());
                if self.memory > 0 && executed {
                    let next_mem = last_memory_check.map_or(Duration::ZERO, |prev| {
                        MEMORY_CHECK_INTERVAL.saturating_sub(prev.elapsed())
                    });
                    until = until.min(next_mem);
                }
                if reaper_pidfd.is_none() {
                    until = until.min(MEMORY_CHECK_INTERVAL);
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
        // pipes already hold their final bytes and EOF. Drain until EOF within the child's own
        // remaining wall-clock budget (plus one final non-blocking sweep if already at deadline).
        streams.pump(&[], Some(Duration::ZERO));
        while !streams.ended() {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            streams.pump(&[], Some(remaining));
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

/// Lowers the calling background thread's CPU scheduling priority (`nice 19` + `SCHED_BATCH`) so
/// background compilation, module teardown, and host heap purging never preempt live serving
/// worker or scheduler threads. Best-effort: failures keep the default scheduling policy.
pub fn lower_thread_priority() {
    // SAFETY: `setpriority(PRIO_PROCESS, 0, 19)` and `sched_setscheduler(0, SCHED_BATCH, ...)`
    // target only the calling Linux thread (`who = 0` / `pid = 0`), require no privilege, and
    // touch no shared Rust memory.
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let param = libc::sched_param { sched_priority: 0 };
        let _ = libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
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
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 19);
        let param = libc::sched_param { sched_priority: 0 };
        let _ = libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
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
        close_others(&keep);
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

        // Event-driven child-exit descriptor: prefer `pidfd_open(program)` on Linux >= 5.3, and
        // fall back to a `SIGCHLD` self-pipe (zero periodic polling in either mode). If neither
        // event notification mechanism can be established, fail closed immediately rather than
        // blocking solely on `lifeline` and hanging normal child exits until timeout.
        let mut sigchld_fds: [RawFd; 2] = [-1, -1];
        let mut program_pidfd =
            libc::syscall(libc::SYS_pidfd_open, program, 0 as libc::c_uint) as RawFd;
        if program_pidfd < 0 {
            if libc::pipe2(sigchld_fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) != 0 {
                let err = *libc::__errno_location();
                let mut status = None;
                kill_tree(program, &mut status);
                report(prepared.status, STARTING, err);
                libc::_exit(0);
            }
            REAPER_SIGCHLD_PIPE_WRITE.store(sigchld_fds[1], Ordering::Release);
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = reaper_sigchld_handler as *const () as usize;
            action.sa_flags = libc::SA_RESTART | libc::SA_NOCLDSTOP;
            libc::sigemptyset(&mut action.sa_mask);
            if libc::sigaction(libc::SIGCHLD, &action, std::ptr::null_mut()) != 0 {
                let err = *libc::__errno_location();
                REAPER_SIGCHLD_PIPE_WRITE.store(-1, Ordering::Release);
                libc::close(sigchld_fds[0]);
                libc::close(sigchld_fds[1]);
                let mut status = None;
                kill_tree(program, &mut status);
                report(prepared.status, STARTING, err);
                libc::_exit(0);
            }
            program_pidfd = sigchld_fds[0];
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
            if sigchld_fds[0] >= 0 && ready > 0 && fds[1].revents != 0 {
                let mut drain = [0_u8; 64];
                while libc::read(sigchld_fds[0], drain.as_mut_ptr().cast(), drain.len()) > 0 {}
            }
        }
        REAPER_SIGCHLD_PIPE_WRITE.store(-1, Ordering::Release);
        if sigchld_fds[0] >= 0 {
            libc::close(sigchld_fds[0]);
            libc::close(sigchld_fds[1]);
        } else if program_pidfd >= 0 {
            libc::close(program_pidfd);
        }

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
unsafe fn close_others(keep: &[RawFd]) {
    let mut sorted = [0 as RawFd; 8];
    let count = keep.len().min(sorted.len());
    sorted[..count].copy_from_slice(&keep[..count]);
    let sorted = &mut sorted[..count];
    sorted.sort_unstable();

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

/// Resolves a child's resident memory ceiling in bytes: honors an explicit
/// `builder_config.peak_memory.<kind>` override when stated, otherwise derives the per-slot share
/// of host `MemAvailable` beyond `host_reserve` (clamping `host_reserve` to at most half of
/// `available` on constrained hosts so the ceiling stays positive without fabricated constants;
/// returns `0` when host memory cannot be measured).
pub(crate) fn memory_limit(
    explicit: Option<u64>,
    available: Option<u64>,
    host_reserve: u64,
    slots: usize,
) -> u64 {
    if let Some(limit) = explicit {
        return limit;
    }
    let Some(available) = available.filter(|&bytes| bytes > 0) else {
        return 0;
    };
    let reserve = host_reserve.min(available / 2);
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

        let protected: Vec<PathBuf> = crate::seal::key_directories()
            .iter()
            .filter_map(|directory| directory.canonicalize().ok())
            .collect();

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

        match protected.is_empty() {
            false => readable_except(&ruleset, &protected)?,
            true => allow(&ruleset, Path::new("/"), READ_FILE, true)?,
        }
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
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::time::{Duration, Instant};

    use super::{Child, ChildExit, REAPER_SIGCHLD_PIPE_WRITE, Sink, reaper_sigchld_handler};

    #[test]
    fn reaper_sigchld_handler_preserves_errno() {
        let mut fds = [-1; 2];
        // SAFETY: `pipe2` writes two fresh non-blocking descriptors.
        let pipe_rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_NONBLOCK | libc::O_CLOEXEC) };
        assert_eq!(pipe_rc, 0);
        // SAFETY: `fds` are newly opened descriptors exclusively owned here.
        let (read_fd, write_fd) =
            unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) };
        // Keep `read_fd` open and fill the non-blocking pipe until `write` fails with `EAGAIN`,
        // verifying `reaper_sigchld_handler` restores our sentinel `ENOENT` rather than leaving
        // `EAGAIN` in `errno` (and never triggering `SIGPIPE`).
        let chunk = [0_u8; 4096];
        // SAFETY: `write_fd` is a valid non-blocking pipe write end; stops once full (`EAGAIN`).
        while unsafe { libc::write(write_fd.as_raw_fd(), chunk.as_ptr().cast(), chunk.len()) } > 0 {
        }
        REAPER_SIGCHLD_PIPE_WRITE.store(write_fd.as_raw_fd(), std::sync::atomic::Ordering::Release);
        // SAFETY: `__errno_location` returns the calling thread's `errno` slot.
        unsafe {
            *libc::__errno_location() = libc::ENOENT;
        }
        reaper_sigchld_handler(libc::SIGCHLD);
        // SAFETY: reads the calling thread's `errno` slot.
        let after = unsafe { *libc::__errno_location() };
        REAPER_SIGCHLD_PIPE_WRITE.store(-1, std::sync::atomic::Ordering::Release);
        drop((read_fd, write_fd));
        assert_eq!(after, libc::ENOENT);
    }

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
            super::memory_limit(Some(64 << 20), Some(64 * GIB), 8 * GIB, 4),
            64 << 20
        );
        assert_eq!(super::memory_limit(Some(0), Some(64 * GIB), 8 * GIB, 4), 0);

        // When unset (`None`), divides host headroom beyond `host_reserve` across active slots.
        assert_eq!(
            super::memory_limit(None, Some(64 * GIB), 8 * GIB, 4),
            14 * GIB
        );
        assert_eq!(
            super::memory_limit(None, Some(64 * GIB), 8 * GIB, 1),
            56 * GIB
        );

        // On constrained hosts where `available <= host_reserve`, clamps reserve to half of
        // `available` so the derived cap remains positive instead of collapsing to unlimited `0`.
        assert_eq!(super::memory_limit(None, Some(8 * GIB), 8 * GIB, 4), GIB);
        assert_eq!(
            super::memory_limit(None, Some(8 * GIB), 8 * GIB, 1),
            4 * GIB
        );

        // Unmeasurable host memory returns `0` without fabricating a chip-specific constant.
        assert_eq!(super::memory_limit(None, None, 8 * GIB, 4), 0);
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
}
