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

pub use checkpoint::{Checkpointable, FdTable};
pub use connection::{
    Cancel, Cancellation, Connection, ConnectionSnapshot, Hangup, Listener, ListenerSnapshot,
    Liveness, Message, Socket, Wake, Waker, poll_fd, readable_fd, receive_buffer_bytes, wait_ready,
    wait_until,
};
pub use directories::{
    cache_directory, data_directory, deployment, keep_kernel_source, kernel_source, source_copies,
};
pub use endpoint::{Endpoint, EndpointError};
pub use mapping::Mapping;
pub use os::{
    Lifeline, SignalWatch, memfd, pidfd_exited, pidfd_open, pipe_cloexec, pipe_cloexec_nonblock,
    seal_memfd, sealable_memfd, sealed_memfd, stop_signals,
};
pub use readiness::{Endpoints, Readiness, ReadyFd, ReadyReader, State};
pub use runtime::{Instance, RuntimeDirectory};
pub use versions::Versions;

use std::io;
use std::os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::process::CommandExt as _;
use std::process::Command;
use std::sync::atomic::Ordering;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// What a thread that finds a lock poisoned states as it panics too.
const POISONED: &str = "a thread panicked while it held the lock";

/// The threads [`fork_join`] runs at most: enough to keep a network file system's round trips
/// overlapped, few enough to leave the host's cores to serving.
pub const FORK_JOIN_THREADS: usize = 16;

/// `work` applied to every item of `items`, on at most [`FORK_JOIN_THREADS`] scoped threads
/// that each take the next item not yet taken (fork-join), the results in the items' order. A
/// single item runs on the calling thread. What a caller reads, writes or syncs files with, each
/// a round trip a network file system serves at its own latency: a sync of a few milliseconds
/// costs far more than a thread's start, so even two items take a thread each.
///
/// The work is an update's preparation beside serving (reading a package, writing and staging
/// its copies, instantiating its schedules), never serving itself, so its threads run at the
/// lowest priority (`nice` 19): on a busy host a serving thread always takes a CPU first, and a
/// preparation's burst of threads delays no step.
pub fn fork_join<T: Sync, R: Send>(items: &[T], work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = FORK_JOIN_THREADS.min(items.len());
    if threads <= 1 {
        return items.iter().map(work).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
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

/// Locks `mutex`.
///
/// Every build profile sets `panic = "abort"`, so a holder's panic ends the
/// process and no thread ever observes a poisoned lock. A test build unwinds
/// instead; a thread that finds the lock poisoned there panics as well, so
/// the state a panicking holder left is never used.
#[expect(
    clippy::expect_used,
    reason = "a poisoned lock is unreachable under `panic = \"abort\"`"
)]
pub fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect(POISONED)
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
}
