//! What every HLSE process shares: its runtime files, the endpoints it binds and the
//! readiness record that reports them, a deployment's servers on a node, the one connection every
//! process interface runs on, logging and the stop signals.
//!
//! Runtime files live in the user's runtime directory ([`RuntimeDirectory`]); a server that is
//! not one of a deployment's servers owns an instance directory there ([`Instance`]). Every
//! server binds its listeners when it starts, port 0 allowed, and reports the [`Endpoint`]s it bound in its
//! [`Readiness`] record, written to the descriptor its caller passed ([`ReadyFd`]) and served by
//! its status route; callers read the record instead of choosing ports or deriving paths.
//!
//! A deployment's storage is served on each of its nodes by the node's daemon ([`host`]): one
//! storage server per deployment and node, in the deployment's runtime directory
//! ([`RuntimeDirectory::deployment`]), owning its socket by a lock and publishing its readiness
//! record beside its socket. A process logs to standard error in the one convention of every
//! process ([`logging`]) and stops on SIGTERM or SIGINT ([`stop_signals`]), the one stop mechanism every process waits
//! on. A supervised process states the error it ends with to its supervisor ([`exit_reason`]).
//! It also states the NCCL shared memory it maps, which its supervisor removes once it reaped the
//! process ([`shm`]).
//! A command that must end on an interrupt however it was started restores the signals' default
//! action ([`default_stop_signals`]), and a process passes descriptors to a child it starts at
//! their own numbers ([`inherit`]). A supervised process ends as the POSIX session it leads,
//! every process group in it with it ([`session`]).
//!
//! Every process interface runs on one [`Connection`] over a Unix or TCP
//! socket, framed by [`frame`], whose messages each protocol encodes
//! ([`Message`]). [`lock`] is the one way a thread takes a mutex, and [`wait`],
//! [`wait_while`] and [`wait_timeout`] the one way it waits on a condition variable.
//!
//! A process finds a program it starts that is installed apart from it, such as the media
//! component, by one rule ([`program`]).
//!
//! A supervisor resolves and downloads checkpoints through the `hlse-download` helper
//! process, whose interface and client are [`download`].
//!
//! A process maps the files it reads in place, such as a checkpoint's shards, read-only
//! ([`Mapping`]).
//!
//! Every process records the stages its requests and batches pass through in rings of its
//! own ([`span`]), which a reader turns into the spans of the deployment's request timelines.
//!
//! Every interface between a deployment's processes is spoken in a window of versions
//! ([`Versions`]), and the two peers of a connection agree at its hello on the newest version
//! both speak. A value that another build wrote, such as the checkpoint of a hot restart, is read
//! with the fields this build's types no longer name skipped ([`lenient`]).

pub mod admin;
pub mod checkpoint;
mod connection;
mod directories;
pub mod download;
mod endpoint;
pub mod exit_reason;
pub mod frame;
pub mod host;
pub mod image;
pub mod lenient;
pub mod logging;
mod mapping;
pub mod msgpack;
mod os;
pub mod program;
mod readiness;
mod runtime;
pub mod session;
pub mod shell;
pub mod shm;
pub mod span;
mod versions;

pub use checkpoint::{Checkpointable, FdTable, HandoverReply, Inheritance};
pub use connection::{
    Cancel, Cancellation, Connection, ConnectionSnapshot, Hangup, Listener, ListenerSnapshot,
    Liveness, Message, Socket, Wake, Waker, keep_alive, poll_fd, readable_fd, receive_buffer_bytes,
    wait_ready, wait_until,
};
pub use directories::{
    cache_directory, data_directory, deployment, keep_kernel_source, kernel_source, source_copies,
};
pub use endpoint::{Endpoint, EndpointError};
pub use mapping::{AtomicPage, Mapping};
pub use os::{
    ParentDeathPipe, ReadFile, SignalWatch, UnixSocket, dup_fd_cloexec, get_nofile_limit,
    host_interface_addrs, memfd, mkfifo, ofd_is_locked, ofd_try_lock, ofd_unlock, peak_rss_bytes,
    pidfd_exited, pidfd_open, pipe_cloexec, pipe_cloexec_nonblock, poll_readable, read_bytes,
    read_dir, read_to_string, sealed_memfd, set_nofile_limit, signal_process, stop_signals,
    try_lock_exclusive,
};
pub use readiness::{Endpoints, Readiness, ReadyFd, ReadyReader, State};
pub use runtime::{Instance, RuntimeDirectory};
pub use versions::Versions;

use std::cell::Cell;
use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt as _;
use std::panic::Location;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock, TryLockError};
use std::time::{Duration, Instant};

/// What a thread that finds a lock poisoned states as it panics too.
const POISONED: &str = "a thread panicked while it held the lock";

/// The parallelism [`fork_join`] uses on this host: derived from the host's available CPU
/// parallelism rather than a fixed thread count.
pub fn fork_join_threads() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

thread_local! {
    /// Whether the current thread is already running inside a [`fork_join`] worker: prevents
    /// nested calls (for example, parallel cache-key lookups invoking per-tree seal verification)
    /// from multiplying thread pools (`O(N_outer * N_inner)` threads) and saturating shared
    /// filesystem RPCs.
    static IN_FORK_JOIN: Cell<bool> = const { Cell::new(false) };
}

/// Panic-safe RAII guard marking the calling thread as an active [`fork_join`] worker.
struct ForkJoinGuard(bool);

impl ForkJoinGuard {
    fn enter() -> Self {
        Self(IN_FORK_JOIN.replace(true))
    }
}

impl Drop for ForkJoinGuard {
    fn drop(&mut self) {
        IN_FORK_JOIN.set(self.0);
    }
}

/// `work` applied to every item of `items`, on at most [`fork_join_threads`] scoped threads
/// that each take the next item not yet taken (fork-join), the results in the items' order. A
/// single item, or a nested call from inside an outer [`fork_join`] worker, runs on the calling
/// thread so concurrency never multiplies quadratically. What a caller reads, writes or syncs
/// files with, each a round trip a network file system serves at its own latency: a sync of a few
/// milliseconds costs far more than a thread's start, so even two items take a thread each.
///
/// The work is an update's preparation beside serving (reading a package, writing and staging
/// its copies, instantiating its schedules), never serving itself, so its threads run at the
/// lowest priority (`nice` 19): on a busy host a serving thread always takes a CPU first, and a
/// preparation's burst of threads delays no step.
pub fn fork_join<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = fork_join_threads().min(items.len());
    if threads <= 1 || IN_FORK_JOIN.get() {
        return items.iter().map(work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let _nested_guard = ForkJoinGuard::enter();
                // `None` names the calling thread, whose nice value Linux keeps apart from its
                // process's other threads; a priority that cannot be lowered leaves it as it is.
                let _ = rustix::process::setpriority_process(None, 19);
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(index) else {
                        break;
                    };
                    *lock(&results[index]) = Some(work(item));
                }
            });
        }
    });
    // A panic of `work` ended the scope above with it, so every item was worked.
    #[expect(
        clippy::expect_used,
        reason = "the scope propagates a worker's panic, so every slot holds its result"
    )]
    results
        .into_iter()
        .map(|slot| lock(&slot).take().expect("every item was worked"))
        .collect()
}

/// Default threshold (`1 ms`) for contended [`lock`] wait warnings (`HLSE_STALL_LOCK_WAIT_US`).
const DEFAULT_LOCK_WAIT_WARN_US: u64 = 1_000;

/// Default threshold (`5 ms`) for top-level slow loop iteration warnings (`HLSE_STALL_LOOP_US`).
const DEFAULT_LOOP_WARN_US: u64 = 5_000;

/// Minimum interval (`50 ms`) between repeated non-severe slow-operation warnings.
const WARN_MIN_INTERVAL_NS: u64 = 50_000_000;

/// Stalls at or above `100 ms` always bypass the warning rate limit.
const SEVERE_WARN_US: u64 = 100_000;

fn env_threshold_us(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

fn lock_wait_threshold_us() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD
        .get_or_init(|| env_threshold_us("HLSE_STALL_LOCK_WAIT_US", DEFAULT_LOCK_WAIT_WARN_US))
}

/// Active threshold (`us`) for top-level slow loop iteration warnings (`HLSE_STALL_LOOP_US`).
#[inline]
pub fn loop_stall_threshold_us() -> u64 {
    static THRESHOLD: OnceLock<u64> = OnceLock::new();
    *THRESHOLD.get_or_init(|| env_threshold_us("HLSE_STALL_LOOP_US", DEFAULT_LOOP_WARN_US))
}

/// Rate-limits repeated slow-operation warnings against `(last_ns, suppressed)`: returns
/// `Some(previously_suppressed)` when a `tracing::warn!` should fire now, or `None` when
/// suppressed within the `50 ms` window (stalls `>= 100 ms` always fire immediately).
pub fn allow_slow_warn(last_ns: &AtomicU64, suppressed: &AtomicU64, wall_us: u64) -> Option<u64> {
    let now = span::now().max(1);
    if wall_us >= SEVERE_WARN_US {
        last_ns.store(now, Ordering::Relaxed);
        return Some(suppressed.swap(0, Ordering::Relaxed));
    }
    let prev = last_ns.load(Ordering::Relaxed);
    if prev != 0 && now.saturating_sub(prev) < WARN_MIN_INTERVAL_NS {
        suppressed.fetch_add(1, Ordering::Relaxed);
        return None;
    }
    if last_ns
        .compare_exchange(prev, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_ok()
    {
        Some(suppressed.swap(0, Ordering::Relaxed))
    } else {
        suppressed.fetch_add(1, Ordering::Relaxed);
        None
    }
}

/// Current thread's accumulated CPU time in microseconds (`CLOCK_THREAD_CPUTIME_ID`), used to
/// separate CPU saturation (`cpu_us ≈ wall_us`) from off-CPU blocking (`blocked_us >> cpu_us`)
/// on top-level slow loop warnings.
#[inline]
pub fn thread_cpu_us() -> u64 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: `ts` is a valid aligned `libc::timespec` pointer written by `clock_gettime`.
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
    if rc != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0 {
        return 0;
    }
    (ts.tv_sec as u64)
        .saturating_mul(1_000_000)
        .saturating_add((ts.tv_nsec as u64) / 1_000)
}

/// Emits a rate-limited structured `tracing::warn!` for a top-level loop iteration whose wall
/// duration breached [`loop_stall_threshold_us`].
#[cold]
#[inline(never)]
pub fn warn_slow_loop(
    component: &'static str,
    op: &'static str,
    wall_us: u64,
    cpu_us: u64,
    detail: impl std::fmt::Display,
) {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    static SUPPRESSED: AtomicU64 = AtomicU64::new(0);
    if let Some(suppressed) = allow_slow_warn(&LAST_NS, &SUPPRESSED, wall_us) {
        tracing::warn!(
            target: "hlse::stall",
            component,
            op,
            wall_us,
            cpu_us,
            blocked_us = wall_us.saturating_sub(cpu_us),
            %detail,
            suppressed,
            "slow loop iteration"
        );
    }
}

/// Rate-limited slow-operation warning sink for lower-level driver and runtime hooks.
/// driver FFI calls and `driver_gate` contention attribution.
pub fn warn_slow_op(op: &'static str, wall_us: u64, holder: &str, caller: &Location<'static>) {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    static SUPPRESSED: AtomicU64 = AtomicU64::new(0);
    if let Some(suppressed) = allow_slow_warn(&LAST_NS, &SUPPRESSED, wall_us) {
        tracing::warn!(
            target: "hlse::stall",
            op,
            wall_us,
            holder,
            caller = %caller,
            suppressed,
            "slow driver op"
        );
    }
}

/// Locks `mutex`.
///
/// Uncontended acquisitions take a single `try_lock` with zero clock reads and zero atomic writes.
/// Contended waits exceeding `HLSE_STALL_LOCK_WAIT_US` (default `1 ms`) emit a rate-limited
/// `tracing::warn!` attributing the waiter's call site (`#[track_caller]`).
///
/// Every build profile sets `panic = "abort"`, so a holder's panic ends the
/// process and no thread ever observes a poisoned lock. A test build unwinds
/// instead; a thread that finds the lock poisoned there panics as well, so
/// the state a panicking holder left is never used.
#[track_caller]
#[inline]
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::WouldBlock) => lock_contended(mutex, Location::caller()),
        Err(TryLockError::Poisoned(_)) => panic!("{POISONED}"),
    }
}

#[cold]
#[inline(never)]
#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
fn lock_contended<'a, T>(
    mutex: &'a Mutex<T>,
    caller: &'static Location<'static>,
) -> MutexGuard<'a, T> {
    static LAST_NS: AtomicU64 = AtomicU64::new(0);
    static SUPPRESSED: AtomicU64 = AtomicU64::new(0);

    let started = Instant::now();
    let guard = mutex.lock().expect(POISONED);
    let wait_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    if wait_us >= lock_wait_threshold_us()
        && let Some(suppressed) = allow_slow_warn(&LAST_NS, &SUPPRESSED, wait_us)
    {
        tracing::warn!(
            target: "hlse::stall",
            wait_us,
            caller = %caller,
            suppressed,
            "contended mutex wait"
        );
    }
    guard
}

/// Waits on `condvar`, releasing `guard` until it is notified, as [`lock`]
/// takes the lock.
#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
pub fn wait<'a, T>(condvar: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    condvar.wait(guard).expect(POISONED)
}

/// Waits on `condvar` while `condition` holds, as [`wait`] does.
#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
pub fn wait_while<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    condition: impl FnMut(&mut T) -> bool,
) -> MutexGuard<'a, T> {
    condvar.wait_while(guard, condition).expect(POISONED)
}

/// Waits on `condvar` for at most `timeout`, as [`wait`] does; whether the
/// wait timed out is the second value.
#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
pub fn wait_timeout<'a, T>(
    condvar: &Condvar,
    guard: MutexGuard<'a, T>,
    timeout: Duration,
) -> (MutexGuard<'a, T>, bool) {
    let (guard, waited) = condvar.wait_timeout(guard, timeout).expect(POISONED);
    (guard, waited.timed_out())
}

/// Raises the soft limit on open descriptors to the hard limit. Descriptors cross processes in
/// bulk ([`frame`]): a Storage Server holds one per retained storage of every worker on its
/// host, and a rank receives one per part of a KV region's segments it maps, thousands of
/// them for a large cache, which a soft limit of a thousand would refuse.
///
/// # Errors
///
/// What `getrlimit` or `setrlimit` fails with.
pub fn raise_descriptor_limit() -> io::Result<()> {
    use rustix::process::{Resource, Rlimit, getrlimit, setrlimit};

    let limit = getrlimit(Resource::Nofile);
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: limit.maximum,
            maximum: limit.maximum,
        },
    )
    .map_err(io::Error::from)
}

/// Restores the default action of SIGINT and SIGTERM, which ends the process, whatever action
/// the process inherited: a shell starts a command in the background with SIGINT ignored. A
/// command that must end on an interrupt however it was started calls this before it installs
/// any handler of its own ([`stop_signals`]), which this would undo.
pub fn default_stop_signals() {
    for signal in [libc::SIGINT, libc::SIGTERM] {
        // SAFETY: setting a signal's action to its default touches no memory of this process.
        // The call fails only for an invalid signal number, which these are not.
        unsafe { libc::signal(signal, libc::SIG_DFL) };
    }
}

/// Makes the process `command` starts lead a POSIX session, and so a process group, of its own.
pub fn lead_session(command: &mut Command) {
    // SAFETY: the closure runs in the forked child between fork and exec and only calls `setsid`,
    // which is async-signal-safe; it allocates nothing.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// Has the process `command` starts inherit each of `descriptors` at its own number.
///
/// Close-on-exec is cleared only in the forked child, between fork and exec, so no other process
/// this one starts meanwhile inherits them. The caller keeps every descriptor open until the
/// spawn returned, and names each to the child by its number (`as_raw_fd`), as its command line
/// or environment states.
pub fn inherit<'a>(command: &mut Command, descriptors: impl IntoIterator<Item = BorrowedFd<'a>>) {
    let descriptors: Vec<RawFd> = descriptors
        .into_iter()
        .map(|descriptor| descriptor.as_raw_fd())
        .collect();
    // SAFETY: the closure runs in the forked child between fork and exec and only calls `fcntl`,
    // which is async-signal-safe, on the numbers it captured; it allocates nothing.
    unsafe {
        command.pre_exec(move || {
            for &descriptor in &descriptors {
                if libc::fcntl(descriptor, libc::F_SETFD, 0) == -1 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
}

/// Has the process `command` starts inherit `descriptor` at its own number, transferring ownership
/// to `command` so the descriptor stays open until the spawn duplicates it and closes when
/// `command` drops.
///
/// Close-on-exec is cleared only in the forked child, between fork and exec, so no other process
/// this one starts meanwhile inherits `descriptor`.
pub fn inherit_owned<T: AsRawFd + Send + Sync + 'static>(command: &mut Command, descriptor: T) {
    // SAFETY: the closure runs in the forked child between fork and exec and only calls `fcntl`,
    // which is async-signal-safe. Moving `descriptor` into the closure guarantees it stays open in
    // the parent at fork time.
    unsafe {
        command.pre_exec(move || {
            if libc::fcntl(descriptor.as_raw_fd(), libc::F_SETFD, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

/// A command that starts a process which inherits files of this one: the standard library's,
/// which this process forks itself, or a supervisor shell's ([`shell::Command`]), which the shell
/// starts as its own child. What a process is told of the files it inherits (an option, a
/// variable) is stated the same way for either, so the helpers that pass a file
/// ([`exit_reason::inherit`], [`shm::inherit`]) serve both.
pub trait ProcessCommand {
    /// Appends an argument.
    fn arg(&mut self, arg: &std::ffi::OsStr) -> &mut Self;

    /// Sets an environment variable of the process.
    fn env(&mut self, name: &std::ffi::OsStr, value: &std::ffi::OsStr) -> &mut Self;

    /// Removes an environment variable from the process's environment.
    fn env_remove(&mut self, name: &std::ffi::OsStr) -> &mut Self;

    /// Has the process inherit `descriptor` at its own number; the caller keeps it open until the
    /// spawn returned and names it to the process by that number.
    fn inherit(&mut self, descriptor: BorrowedFd<'_>) -> &mut Self;

    /// Has the process inherit `descriptor` at its own number; the command owns it from here on
    /// and closes it once the spawn no longer needs it.
    fn inherit_owned(&mut self, descriptor: OwnedFd) -> &mut Self;
}

impl ProcessCommand for Command {
    fn arg(&mut self, arg: &std::ffi::OsStr) -> &mut Self {
        Command::arg(self, arg)
    }

    fn env(&mut self, name: &std::ffi::OsStr, value: &std::ffi::OsStr) -> &mut Self {
        Command::env(self, name, value)
    }

    fn env_remove(&mut self, name: &std::ffi::OsStr) -> &mut Self {
        Command::env_remove(self, name)
    }

    fn inherit(&mut self, descriptor: BorrowedFd<'_>) -> &mut Self {
        inherit(self, [descriptor]);
        self
    }

    fn inherit_owned(&mut self, descriptor: OwnedFd) -> &mut Self {
        inherit_owned(self, descriptor);
        self
    }
}

/// Marks an inherited descriptor close-on-exec and takes ownership of it as an [`OwnedFd`].
///
/// This is the child-process counterpart to [`inherit`]: marking the descriptor `FD_CLOEXEC`
/// ensures no further subprocess started by this process inherits it unintentionally.
///
/// # Errors
///
/// Returns `InvalidInput` when `descriptor` is negative, or the OS error if `fcntl` fails
/// (for example `EBADF` when the descriptor is not open).
pub fn take_inherited_fd(descriptor: RawFd) -> io::Result<OwnedFd> {
    if descriptor < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("inherited descriptor {descriptor} is negative"),
        ));
    }
    // SAFETY: `fcntl(F_SETFD, FD_CLOEXEC)` only inspects the integer fd table entry and fails
    // with EBADF if the descriptor is not open.
    let borrowed = unsafe { BorrowedFd::borrow_raw(descriptor) };
    rustix::io::fcntl_setfd(borrowed, rustix::io::FdFlags::CLOEXEC)?;
    // SAFETY: the supervisor passed ownership of this open descriptor to the child process.
    Ok(unsafe { OwnedFd::from_raw_fd(descriptor) })
}

/// Spawns a background watcher thread that terminates this process immediately once `lifeline`
/// reaches EOF (when its supervising parent closes the write end or exits).
///
/// # Errors
///
/// Fails when the background watcher thread cannot be spawned.
pub fn follow_lifeline(lifeline: OwnedFd) -> io::Result<()> {
    std::thread::Builder::new()
        .name("lifeline".to_owned())
        .spawn(move || {
            let mut byte = [0_u8; 1];
            loop {
                match rustix::io::read(&lifeline, &mut byte) {
                    Ok(0) => {
                        // SAFETY: terminates immediately when the supervisor is gone, matching
                        // signal termination.
                        unsafe { libc::_exit(1) };
                    }
                    Ok(_) | Err(rustix::io::Errno::INTR) => {}
                    Err(_) => return,
                }
            }
        })
        .map(drop)
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::time::Instant;

    use super::*;

    #[test]
    fn take_inherited_fd_rejects_negative_and_sets_cloexec() {
        let err = take_inherited_fd(-1).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let (reader, _writer) = pipe_cloexec().expect("pipe creates descriptors");
        // Clear CLOEXEC to simulate a descriptor inherited across exec.
        rustix::io::fcntl_setfd(&reader, rustix::io::FdFlags::empty()).expect("clear cloexec");
        let raw = std::os::fd::IntoRawFd::into_raw_fd(reader);
        let taken = take_inherited_fd(raw).expect("valid pipe fd");
        let flags = rustix::io::fcntl_getfd(&taken).expect("read fd flags");
        assert!(flags.contains(rustix::io::FdFlags::CLOEXEC));
    }

    #[test]
    fn raise_descriptor_limit_succeeds() {
        raise_descriptor_limit().expect("raising soft NOFILE limit to hard limit succeeds");
        let limit = rustix::process::getrlimit(rustix::process::Resource::Nofile);
        assert_eq!(limit.current, limit.maximum);
    }

    #[test]
    fn inherit_owned_and_lead_session_pass_descriptor_to_child() {
        let (reader, writer) = pipe_cloexec().expect("pipe creates descriptors");
        let fd = reader.as_raw_fd();
        let mut writer = std::fs::File::from(writer);
        writer.write_all(b"ping").expect("write to pipe");
        drop(writer);

        let mut command = Command::new("/bin/sh");
        command.arg("-c").arg(format!("cat <&{fd}"));
        lead_session(&mut command);
        inherit_owned(&mut command, reader);

        let output = command.output().expect("spawn child");
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"ping");
    }

    #[test]
    fn wait_until_observes_readable_descriptor_and_timeout() {
        let (reader, writer) = pipe_cloexec().expect("pipe creates descriptors");
        let mut fds = [readable_fd(reader.as_raw_fd())];
        wait_until(&mut fds, Some(Instant::now() + Duration::from_millis(5))).expect("timeout ok");
        assert_eq!(fds[0].revents, 0);

        let mut writer = std::fs::File::from(writer);
        writer.write_all(b"x").expect("write byte");
        let mut fds = [readable_fd(reader.as_raw_fd())];
        wait_until(&mut fds, Some(Instant::now() + Duration::from_secs(1))).expect("ready ok");
        assert_ne!(fds[0].revents & libc::POLLIN, 0);
    }

    #[test]
    fn thread_cpu_us_separates_cpu_spin_from_off_cpu_wait() {
        let start_wall = Instant::now();
        let start_cpu = thread_cpu_us();
        let until = start_wall + Duration::from_millis(12);
        let mut acc = 0_u64;
        while Instant::now() < until {
            acc = acc.wrapping_add(1);
            std::hint::black_box(acc);
        }
        let spin_wall = u64::try_from(start_wall.elapsed().as_micros()).unwrap_or(u64::MAX);
        let spin_cpu = thread_cpu_us().saturating_sub(start_cpu);
        assert!(spin_wall >= 10_000, "wall={spin_wall}us");
        assert!(
            spin_cpu * 2 >= spin_wall,
            "CPU spin must track wall time: wall={spin_wall}us cpu={spin_cpu}us"
        );

        let m = Mutex::new(false);
        let cv = Condvar::new();
        let wait_wall_start = Instant::now();
        let wait_cpu_start = thread_cpu_us();
        let g = lock(&m);
        let (_g, timed_out) = wait_timeout(&cv, g, Duration::from_millis(15));
        assert!(timed_out);
        let wait_wall = u64::try_from(wait_wall_start.elapsed().as_micros()).unwrap_or(u64::MAX);
        let wait_cpu = thread_cpu_us().saturating_sub(wait_cpu_start);
        assert!(wait_wall >= 10_000, "wall={wait_wall}us");
        assert!(
            wait_wall.saturating_sub(wait_cpu) > wait_cpu,
            "off-CPU wait must report blocked > cpu: wall={wait_wall}us cpu={wait_cpu}us"
        );
    }

    #[test]
    fn allow_slow_warn_rate_limits_and_passes_severe_immediately() {
        let last = AtomicU64::new(0);
        let suppressed = AtomicU64::new(0);

        assert_eq!(allow_slow_warn(&last, &suppressed, 5_000), Some(0));
        assert_eq!(allow_slow_warn(&last, &suppressed, 5_000), None);
        assert_eq!(allow_slow_warn(&last, &suppressed, 5_000), None);
        // Severe (>= 100 ms) bypasses rate limit and drains suppressed count.
        assert_eq!(allow_slow_warn(&last, &suppressed, 120_000), Some(2));
        assert_eq!(suppressed.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn lock_handles_contended_acquisition_cleanly() {
        use std::sync::{Arc, Barrier};

        let shared = Arc::new(Mutex::new(0_u64));
        let barrier = Arc::new(Barrier::new(2));
        let cv_pair = Arc::new((Mutex::new(false), Condvar::new()));

        let s1 = Arc::clone(&shared);
        let b1 = Arc::clone(&barrier);
        let c1 = Arc::clone(&cv_pair);
        let holder = std::thread::spawn(move || {
            let mut guard = lock(&s1);
            *guard += 1;
            b1.wait();
            let (m, cv) = &*c1;
            let _ = wait_timeout(cv, lock(m), Duration::from_millis(5));
        });

        barrier.wait();
        let mut guard = lock(&shared);
        *guard += 10;
        drop(guard);
        holder.join().expect("holder joined");
        assert_eq!(*lock(&shared), 11);
    }

    #[test]
    fn nested_fork_join_runs_on_outer_worker_thread_without_multiplying_threads() {
        let outer_items = [0_usize, 1, 2, 3];
        let inner_items = [10_usize, 20, 30, 40];
        let nested_results = fork_join(&outer_items, |&outer| {
            let worker_tid = std::thread::current().id();
            let inner = fork_join(&inner_items, |&item| {
                (std::thread::current().id(), outer + item)
            });
            for &(inner_tid, _) in &inner {
                assert_eq!(
                    inner_tid, worker_tid,
                    "nested fork_join must run sequentially on the outer worker thread"
                );
            }
            inner.into_iter().map(|(_, sum)| sum).collect::<Vec<_>>()
        });
        assert_eq!(
            nested_results,
            vec![
                vec![10, 20, 30, 40],
                vec![11, 21, 31, 41],
                vec![12, 22, 32, 42],
                vec![13, 23, 33, 43],
            ]
        );
    }
}
