//! Safe ownership wrappers for Linux descriptors, lifelines, process handles, anonymous memory
//! files, and async-signal-safe signal notification.
//!
//! Centralizing these kernel primitives in `service` keeps `unsafe` syscall plumbing out of
//! supervision, worker, media, and download crates and guarantees close-on-exec descriptors,
//! leak-free error paths, and race-free signal delivery.

use std::ffi::CStr;
use std::fs::{File, Metadata};
use std::io::{self, Seek as _, Write as _};
use std::net::IpAddr;
use std::os::fd::{AsFd, AsRawFd as _, BorrowedFd, FromRawFd as _, OwnedFd, RawFd};
use std::os::unix::fs::FileExt as _;
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use rustix::event::{EventfdFlags, PollFd, PollFlags, Timespec, eventfd, poll};
use rustix::fs::{
    CWD, FileType, FlockOperation, MemfdFlags, Mode, SealFlags, fcntl_add_seals, flock,
    memfd_create, mknodat,
};
use rustix::pipe::{PipeFlags, pipe_with};
use rustix::process::{Pid, PidfdFlags, Resource, Rlimit, getrlimit, setrlimit};

/// Seals that freeze an anonymous memory file against further writes, resizing, or seal changes.
const IMMUTABLE_SEALS: SealFlags = SealFlags::WRITE
    .union(SealFlags::SHRINK)
    .union(SealFlags::GROW)
    .union(SealFlags::SEAL);

/// Write ends kept open for the lifetime of the process by [`stop_signals`] so installed signal
/// handlers never write to a closed or reused file descriptor.
static STOP_SIGNAL_WRITERS: Mutex<Vec<OwnedFd>> = Mutex::new(Vec::new());

/// Pool of process-lifetime `eventfd` descriptors used by [`SignalWatch`]. Descriptors in this
/// pool are never closed before process exit, so an in-flight signal handler racing with
/// `unregister` can never target a recycled file descriptor belonging to another subsystem.
static SIGNAL_WAKE_FDS: Mutex<Vec<OwnedFd>> = Mutex::new(Vec::new());

/// Creates a close-on-exec pipe `(read, write)`.
///
/// # Errors
///
/// Fails with the OS error from `pipe2(O_CLOEXEC)`.
pub fn pipe_cloexec() -> io::Result<(OwnedFd, OwnedFd)> {
    pipe_with(PipeFlags::CLOEXEC).map_err(io::Error::from)
}

/// Creates a close-on-exec, non-blocking pipe `(read, write)`.
///
/// # Errors
///
/// Fails with the OS error from `pipe2(O_CLOEXEC | O_NONBLOCK)`.
pub fn pipe_cloexec_nonblock() -> io::Result<(OwnedFd, OwnedFd)> {
    pipe_with(PipeFlags::CLOEXEC | PipeFlags::NONBLOCK).map_err(io::Error::from)
}

/// Both ends of a close-on-exec lifeline pipe coupling supervised child processes to their
/// supervisor.
///
/// Children inherit the read end (and exit on EOF via [`crate::follow_lifeline`]), while the
/// supervisor retains the write end for its lifetime so any crash or exit immediately signals EOF.
pub struct Lifeline {
    /// Read end inherited by supervised children (EOF signals supervisor exit).
    pub read: OwnedFd,
    /// Write end retained by the supervisor for its lifetime.
    pub write: OwnedFd,
}

impl Lifeline {
    /// Creates a new close-on-exec lifeline pipe.
    ///
    /// # Errors
    ///
    /// Fails when `pipe2` cannot allocate descriptors.
    pub fn new() -> io::Result<Self> {
        let (read, write) = pipe_cloexec()?;
        Ok(Self { read, write })
    }
}

/// Opens a Linux `pidfd` referring to process `pid` (close-on-exec by kernel default).
///
/// A `pidfd` names that specific process instance even if `pid` is later recycled by the OS.
///
/// # Errors
///
/// Returns `InvalidInput` when `pid` cannot represent a valid positive `pid_t`, or the OS error
/// from `pidfd_open(2)`.
pub fn pidfd_open(pid: u32) -> io::Result<OwnedFd> {
    let raw = i32::try_from(pid).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("process id {pid} exceeds pid_t"),
        )
    })?;
    let pid = Pid::from_raw(raw).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("process id {pid} is not a valid pid"),
        )
    })?;
    rustix::process::pidfd_open(pid, PidfdFlags::empty()).map_err(io::Error::from)
}

/// Returns whether a Linux `pidfd` reports `POLLIN` (the referenced process has terminated),
/// without blocking.
pub fn pidfd_exited(pidfd: BorrowedFd<'_>) -> bool {
    let mut fds = [PollFd::new(&pidfd, PollFlags::IN)];
    let zero = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    matches!(
        poll(&mut fds, Some(&zero)),
        Ok(ready) if ready > 0 && fds[0].revents().contains(PollFlags::IN)
    )
}

/// Duplicates an open file descriptor into a new close-on-exec descriptor numbered at least `3`
/// (`fcntl(F_DUPFD_CLOEXEC, 3)`), sharing the same open file description (and any `flock` lock it
/// holds).
///
/// # Errors
///
/// Returns `InvalidInput` when `fd` is negative, or the OS error from `fcntl(2)` (for example
/// `EBADF` when `fd` is not open).
pub fn dup_fd_cloexec(fd: RawFd) -> io::Result<OwnedFd> {
    if fd < 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("descriptor {fd} is negative"),
        ));
    }
    // SAFETY: `F_DUPFD_CLOEXEC` inspects the kernel's integer fd table without dereferencing any
    // process memory, returning `EBADF` if `fd` is closed and a fresh owned descriptor `>= 3` on
    // success.
    let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 3) };
    if copy < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `copy` was just freshly allocated by `F_DUPFD_CLOEXEC` and has no other owner.
    Ok(unsafe { OwnedFd::from_raw_fd(copy) })
}

/// Attempts to acquire a non-blocking exclusive advisory lock (`flock(LOCK_EX | LOCK_NB)`) on
/// `fd`.
///
/// Returns `Ok(true)` if the lock was acquired (or already held by the same open file
/// description), `Ok(false)` if another open file description currently holds a conflicting lock,
/// and `Err` on any other OS failure.
///
/// # Errors
///
/// Fails with the OS error from `flock(2)` other than `EWOULDBLOCK` / `EAGAIN`.
pub fn try_lock_exclusive(fd: BorrowedFd<'_>) -> io::Result<bool> {
    match flock(fd, FlockOperation::NonBlockingLockExclusive) {
        Ok(()) => Ok(true),
        Err(rustix::io::Errno::WOULDBLOCK) => Ok(false),
        Err(error) => Err(io::Error::from(error)),
    }
}

/// Sends POSIX signal `signal` to process `pid` (`kill(2)`).
///
/// # Errors
///
/// Returns `InvalidInput` when `pid` is zero or exceeds `pid_t`, or the OS error from `kill(2)`.
pub fn signal_process(pid: u32, signal: i32) -> io::Result<()> {
    let raw = libc::pid_t::try_from(pid).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("process id {pid} exceeds pid_t"),
        )
    })?;
    if raw <= 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("process id {pid} is not a positive pid"),
        ));
    }
    // SAFETY: `kill(2)` takes a validated positive `pid_t` and signal number and touches no
    // memory of this process.
    let status = unsafe { libc::kill(raw, signal) };
    if status != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

/// Returns this process's peak resident set size (`ru_maxrss`) in bytes via `getrusage(2)`.
pub fn peak_rss_bytes() -> u64 {
    // SAFETY: `libc::rusage` is a plain C struct for which all-zero bytes are valid.
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: `usage` is a valid aligned `libc::rusage` writable by `getrusage(RUSAGE_SELF)`.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, &raw mut usage) } != 0 {
        return 0;
    }
    // Linux reports `ru_maxrss` in kibibytes.
    u64::try_from(usage.ru_maxrss)
        .unwrap_or(0)
        .saturating_mul(1024)
}

/// Thin read-only file descriptor wrapper exposing positioned reads (`pread(2)`) and read-only
/// memory mappings without exposing general `std::fs::File` write capabilities to higher-layer
/// crates (such as `weights`).
#[derive(Debug)]
pub struct ReadFile(File);

impl ReadFile {
    /// Opens an existing file at `path` for read-only access.
    ///
    /// # Errors
    ///
    /// Fails with the OS error from `open(2)`.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        File::open(path).map(Self)
    }

    /// Duplicates the underlying read-only file handle.
    ///
    /// # Errors
    ///
    /// Fails with the OS error from descriptor duplication.
    pub fn try_clone(&self) -> io::Result<Self> {
        self.0.try_clone().map(Self)
    }

    /// Reads exactly `buf.len()` bytes starting at byte offset `offset` via `pread(2)` without
    /// mutating the file cursor.
    ///
    /// # Errors
    ///
    /// Fails on short read (`UnexpectedEof`) or any OS read error.
    pub fn read_exact_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        self.0.read_exact_at(buf, offset)
    }

    /// Maps the whole file read-only via [`crate::Mapping::file`].
    ///
    /// # Errors
    ///
    /// Fails when the kernel refuses the read-only mapping.
    pub fn map(&self) -> io::Result<crate::Mapping> {
        crate::Mapping::file(&self.0)
    }

    /// Queries filesystem metadata for the opened descriptor (`fstat(2)`).
    ///
    /// # Errors
    ///
    /// Fails with the OS error from `fstat(2)`.
    pub fn metadata(&self) -> io::Result<Metadata> {
        self.0.metadata()
    }
}

impl AsFd for ReadFile {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

/// Reads the entire UTF-8 text of an existing file at `path`.
///
/// # Errors
///
/// Fails on I/O or invalid UTF-8.
pub fn read_to_string(path: impl AsRef<Path>) -> io::Result<String> {
    std::fs::read_to_string(path)
}

/// Reads the entire byte contents of an existing file at `path`.
///
/// # Errors
///
/// Fails on I/O error.
pub fn read_bytes(path: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    std::fs::read(path)
}

/// A connected Unix domain stream socket wrapped by `service` so higher-layer crates (such as the
/// CLI) do not touch `std::os::unix::net::UnixStream` directly.
#[derive(Debug)]
pub struct UnixSocket(UnixStream);

impl UnixSocket {
    /// Connects to the Unix domain socket at `path`.
    ///
    /// # Errors
    ///
    /// Fails with the OS error from `connect(2)`.
    pub fn connect(path: impl AsRef<Path>) -> io::Result<Self> {
        UnixStream::connect(path).map(Self)
    }

    /// Creates an unnamed pair of connected Unix domain stream sockets (`socketpair(2)`).
    ///
    /// # Errors
    ///
    /// Fails with the OS error from `socketpair(2)`.
    pub fn pair() -> io::Result<(Self, Self)> {
        let (left, right) = UnixStream::pair()?;
        Ok((Self(left), Self(right)))
    }
}

impl io::Read for UnixSocket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

impl io::Read for &UnixSocket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        (&self.0).read(buf)
    }
}

impl io::Write for UnixSocket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

impl io::Write for &UnixSocket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        (&self.0).write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        (&self.0).flush()
    }
}

impl AsFd for UnixSocket {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

impl std::os::fd::AsRawFd for UnixSocket {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }
}

/// RAII guard for the linked list returned by `getifaddrs(3)`.
struct IfAddrs(*mut libc::ifaddrs);

impl IfAddrs {
    fn list() -> io::Result<Self> {
        let mut first: *mut libc::ifaddrs = std::ptr::null_mut();
        // SAFETY: `first` is a valid out-pointer; on success `Drop` frees the list with
        // `freeifaddrs`.
        if unsafe { libc::getifaddrs(&raw mut first) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self(first))
    }

    fn head(&self) -> *const libc::ifaddrs {
        self.0
    }
}

impl Drop for IfAddrs {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is the list `getifaddrs` returned, freed once on drop.
            unsafe { libc::freeifaddrs(self.0) };
        }
    }
}

/// Extracts an IPv4 or IPv6 address from a `libc::sockaddr`; returns `None` for other families.
///
/// # Safety
///
/// `address` must point to a valid socket address whose `sa_family` matches its concrete struct.
unsafe fn sockaddr_ip(address: *const libc::sockaddr) -> Option<IpAddr> {
    // SAFETY: caller guarantees `address` points to a valid `sockaddr`.
    match i32::from(unsafe { (*address).sa_family }) {
        libc::AF_INET => {
            // SAFETY: `AF_INET` addresses are `sockaddr_in`.
            let addr = unsafe { &*address.cast::<libc::sockaddr_in>() };
            Some(IpAddr::from(addr.sin_addr.s_addr.to_ne_bytes()))
        }
        libc::AF_INET6 => {
            // SAFETY: `AF_INET6` addresses are `sockaddr_in6`.
            let addr = unsafe { &*address.cast::<libc::sockaddr_in6>() };
            Some(IpAddr::from(addr.sin6_addr.s6_addr))
        }
        _ => None,
    }
}

/// Returns every IPv4 and IPv6 address configured on this host's network interfaces
/// (`getifaddrs(3)`).
///
/// # Errors
///
/// Fails with the OS error from `getifaddrs(3)`.
pub fn host_interface_addrs() -> io::Result<Vec<IpAddr>> {
    let list = IfAddrs::list()?;
    let mut addresses = Vec::new();
    let mut entry = list.head();
    while !entry.is_null() {
        // SAFETY: `entry` is a live node of `list`, valid until `list` drops.
        let interface = unsafe { &*entry };
        if !interface.ifa_addr.is_null() {
            // SAFETY: a non-null `ifa_addr` points to a kernel-populated socket address whose
            // `sa_family` identifies its concrete layout.
            addresses.extend(unsafe { sockaddr_ip(interface.ifa_addr) });
        }
        entry = interface.ifa_next;
    }
    Ok(addresses)
}

/// Builds a `libc::flock` descriptor for byte range `[start, start + len)` with lock type `kind`.
fn ofd_range(start: u64, len: u64, kind: libc::c_int) -> io::Result<libc::flock> {
    // SAFETY: `libc::flock` is a plain C struct of integer fields where all-zero bytes are valid.
    let mut range: libc::flock = unsafe { std::mem::zeroed() };
    range.l_type = kind as libc::c_short;
    range.l_whence = libc::SEEK_SET as libc::c_short;
    range.l_start = libc::off_t::try_from(start).map_err(io::Error::other)?;
    range.l_len = libc::off_t::try_from(len).map_err(io::Error::other)?;
    Ok(range)
}

/// Tests whether another open file description holds a conflicting write lock on byte range
/// `[start, start + len)` of `fd` (`fcntl(F_OFD_GETLK)`), without taking the lock.
///
/// # Errors
///
/// Fails if `start` or `len` overflows `off_t`, or with the OS error from `fcntl(2)`.
pub fn ofd_is_locked(fd: BorrowedFd<'_>, start: u64, len: u64) -> io::Result<bool> {
    let mut range = ofd_range(start, len, libc::F_WRLCK)?;
    // SAFETY: `F_OFD_GETLK` reads and rewrites `range` for the open descriptor `fd`.
    if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_OFD_GETLK, &mut range) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(range.l_type != libc::F_UNLCK as libc::c_short)
}

/// Sets a Linux open file description lock (`F_OFD_SETLK`) on `[start, start + len)` of `fd` to
/// `kind` (`F_WRLCK` or `F_UNLCK`) without blocking.
fn ofd_set_lock(fd: BorrowedFd<'_>, start: u64, len: u64, kind: libc::c_int) -> io::Result<bool> {
    let range = ofd_range(start, len, kind)?;
    loop {
        // SAFETY: `F_OFD_SETLK` reads `range` for the open descriptor `fd`.
        if unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_OFD_SETLK, &range) } == 0 {
            return Ok(true);
        }
        let error = io::Error::last_os_error();
        match error.raw_os_error() {
            Some(libc::EAGAIN | libc::EACCES) => return Ok(false),
            Some(libc::EINTR) => {}
            _ => return Err(error),
        }
    }
}

/// Attempts to acquire a non-blocking exclusive open file description lock (`F_OFD_SETLK`,
/// `F_WRLCK`) on byte range `[start, start + len)` of `fd`.
///
/// Returns `Ok(true)` when acquired and `Ok(false)` when another open file description holds a
/// conflicting lock.
///
/// # Errors
///
/// Fails if `start` or `len` overflows `off_t`, or with an OS error other than `EAGAIN`/`EACCES`.
pub fn ofd_try_lock(fd: BorrowedFd<'_>, start: u64, len: u64) -> io::Result<bool> {
    ofd_set_lock(fd, start, len, libc::F_WRLCK)
}

/// Releases an open file description lock (`F_OFD_SETLK`, `F_UNLCK`) on byte range
/// `[start, start + len)` of `fd`.
///
/// # Errors
///
/// Fails if `start` or `len` overflows `off_t`, or with the OS error from `fcntl(2)`.
pub fn ofd_unlock(fd: BorrowedFd<'_>, start: u64, len: u64) -> io::Result<()> {
    ofd_set_lock(fd, start, len, libc::F_UNLCK).map(drop)
}

/// Creates a named pipe (FIFO) at `path` with POSIX permission bits `mode`.
///
/// # Errors
///
/// Fails with the OS error from `mknodat(2)`.
pub fn mkfifo(path: impl AsRef<Path>, mode: u32) -> io::Result<()> {
    mknodat(
        CWD,
        path.as_ref(),
        FileType::Fifo,
        Mode::from_raw_mode(mode),
        0,
    )
    .map_err(io::Error::from)
}

/// Returns this process's `(soft, hard)` open-file-descriptor limit (`RLIMIT_NOFILE`).
pub fn get_nofile_limit() -> (Option<u64>, Option<u64>) {
    let limit = getrlimit(Resource::Nofile);
    (limit.current, limit.maximum)
}

/// Sets this process's `(soft, hard)` open-file-descriptor limit (`RLIMIT_NOFILE`).
///
/// # Errors
///
/// Fails with the OS error from `setrlimit(2)`.
pub fn set_nofile_limit(soft: Option<u64>, hard: Option<u64>) -> io::Result<()> {
    setrlimit(
        Resource::Nofile,
        Rlimit {
            current: soft,
            maximum: hard,
        },
    )
    .map_err(io::Error::from)
}

/// Waits up to `timeout` (`None` waits indefinitely) for `fd` to become readable (`POLLIN`),
/// retrying across `EINTR`.
///
/// Returns `Ok(true)` if `fd` became ready before `timeout` elapsed, or `Ok(false)` on timeout.
///
/// # Errors
///
/// Fails with any `poll(2)` error other than `EINTR`.
pub fn poll_readable(fd: BorrowedFd<'_>, timeout: Option<Duration>) -> io::Result<bool> {
    let deadline = timeout.map(|limit| Instant::now() + limit);
    let mut fds = [PollFd::new(&fd, PollFlags::IN)];
    loop {
        let remaining = deadline.map(|end| {
            let left = end.saturating_duration_since(Instant::now());
            Timespec {
                tv_sec: i64::try_from(left.as_secs()).unwrap_or(i64::MAX),
                tv_nsec: i64::from(left.subsec_nanos()),
            }
        });
        match poll(&mut fds, remaining.as_ref()) {
            Ok(ready) => return Ok(ready > 0),
            Err(rustix::io::Errno::INTR) => {}
            Err(error) => return Err(io::Error::from(error)),
        }
    }
}

/// Creates a close-on-exec anonymous memory file (`memfd_create(MFD_CLOEXEC)`).
///
/// # Errors
///
/// Fails with the OS error from `memfd_create(2)`.
pub fn memfd(name: &CStr) -> io::Result<OwnedFd> {
    memfd_create(name, MemfdFlags::CLOEXEC).map_err(io::Error::from)
}

/// Creates a close-on-exec anonymous memory file that allows sealing
/// (`memfd_create(MFD_CLOEXEC | MFD_ALLOW_SEALING)`).
///
/// # Errors
///
/// Fails with the OS error from `memfd_create(2)`.
pub fn sealable_memfd(name: &CStr) -> io::Result<File> {
    let fd = memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
        .map_err(io::Error::from)?;
    Ok(File::from(fd))
}

/// Seals a sealable memory file against writes, resizing, and further seal changes.
///
/// # Errors
///
/// Fails with the OS error from `fcntl(F_ADD_SEALS)`.
pub fn seal_memfd(fd: BorrowedFd<'_>) -> io::Result<()> {
    fcntl_add_seals(fd, IMMUTABLE_SEALS).map_err(io::Error::from)
}

/// Writes `bytes` into a new anonymous memory file, rewinds it to offset 0, and seals it against
/// further mutation.
///
/// # Errors
///
/// Fails when the file cannot be created, written, rewound, or sealed.
pub fn sealed_memfd(name: &CStr, bytes: &[u8]) -> io::Result<OwnedFd> {
    let mut file = sealable_memfd(name)?;
    file.write_all(bytes)?;
    file.rewind()?;
    seal_memfd(file.as_fd())?;
    Ok(OwnedFd::from(file))
}

/// A descriptor that becomes readable, and a flag that is set, when `SIGTERM` or `SIGINT`
/// arrives: a server that polls waits on the descriptor, and one that loops reads the flag.
///
/// # Errors
///
/// Fails when the pipe or a signal handler cannot be installed; partial registrations are rolled
/// back before returning.
pub fn stop_signals() -> io::Result<(OwnedFd, Arc<AtomicBool>)> {
    let (reader, writer) = pipe_cloexec_nonblock()?;
    let writer_raw = writer.as_raw_fd();
    let stop = Arc::new(AtomicBool::new(false));
    let mut registered = Vec::with_capacity(2);

    for signal in [libc::SIGTERM, libc::SIGINT] {
        let flag = Arc::clone(&stop);
        // SAFETY: the handler only stores to an `AtomicBool` and writes one byte to a
        // non-blocking pipe descriptor retained for the process lifetime once registration
        // succeeds, both async-signal-safe.
        let result = unsafe {
            signal_hook_registry::register(signal, move || {
                flag.store(true, Ordering::Release);
                let _ = libc::write(writer_raw, b"x".as_ptr().cast(), 1);
            })
        };
        match result {
            Ok(id) => registered.push(id),
            Err(error) => {
                let any_registered = !registered.is_empty();
                for id in registered {
                    signal_hook_registry::unregister(id);
                }
                // Keep `writer` alive if an earlier signal already registered and could be in
                // flight; otherwise closing it on the first signal's failure is safe.
                if any_registered {
                    crate::lock(&STOP_SIGNAL_WRITERS).push(writer);
                }
                return Err(error);
            }
        }
    }

    crate::lock(&STOP_SIGNAL_WRITERS).push(writer);
    Ok((reader, stop))
}

/// Drains any pending counter value from a non-blocking `eventfd`.
fn drain_eventfd(fd: &OwnedFd) {
    let mut counter = [0_u8; 8];
    while matches!(
        rustix::io::read(fd, &mut counter),
        Ok(8) | Err(rustix::io::Errno::INTR)
    ) {}
}

/// An `eventfd` borrowed from [`SIGNAL_WAKE_FDS`] that returns to the pool on drop (even during
/// unwind) instead of being closed, eliminating FD-reuse races with in-flight signal handlers.
struct PooledSignalFd(Option<OwnedFd>);

impl PooledSignalFd {
    fn acquire() -> io::Result<Self> {
        if let Some(fd) = crate::lock(&SIGNAL_WAKE_FDS).pop() {
            drain_eventfd(&fd);
            return Ok(Self(Some(fd)));
        }
        let fd =
            eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).map_err(io::Error::from)?;
        Ok(Self(Some(fd)))
    }

    fn as_fd(&self) -> Option<BorrowedFd<'_>> {
        self.0.as_ref().map(OwnedFd::as_fd)
    }

    fn drain(&self) {
        if let Some(fd) = &self.0 {
            drain_eventfd(fd);
        }
    }
}

impl Drop for PooledSignalFd {
    fn drop(&mut self) {
        if let Some(fd) = self.0.take() {
            drain_eventfd(&fd);
            crate::lock(&SIGNAL_WAKE_FDS).push(fd);
        }
    }
}

/// RAII watcher that invokes a callback on a background thread when a POSIX signal arrives, and
/// unregisters and joins its watcher thread cleanly on [`Drop`].
///
/// The signal handler only sets an [`AtomicBool`] and writes `1_u64` to a pooled non-blocking
/// `eventfd` that is never closed before process exit:
/// - strictly POSIX async-signal-safe (no allocation, locking, or `SIGPIPE`);
/// - immune to close/FD-reuse corruption when dropped concurrently with signal delivery;
/// - spurious wakeups from a prior owner's in-flight handler are filtered by the per-watch atomic
///   flag;
/// - dropping the watch cancels the watcher via a dedicated `eventfd` and joins the thread.
pub struct SignalWatch {
    sig_id: signal_hook_registry::SigId,
    cancel: OwnedFd,
    thread: Option<JoinHandle<()>>,
}

impl SignalWatch {
    /// Installs a one-shot handler for `signal` that runs `on_signal` on a dedicated watcher
    /// thread named `thread_name` when `signal` is received.
    ///
    /// # Errors
    ///
    /// Fails when the kernel event descriptors, signal registration, or watcher thread cannot be
    /// created; any partially acquired resources are rolled back cleanly.
    pub fn once(
        signal: libc::c_int,
        thread_name: &str,
        on_signal: impl FnOnce() + Send + 'static,
    ) -> io::Result<Self> {
        let wake = PooledSignalFd::acquire()?;
        let wake_raw = wake
            .as_fd()
            .ok_or_else(|| io::Error::other("pooled signal eventfd missing"))?
            .as_raw_fd();
        let cancel =
            eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).map_err(io::Error::from)?;
        let cancel_reader = cancel.try_clone()?;

        let fired = Arc::new(AtomicBool::new(false));
        let handler_fired = Arc::clone(&fired);
        // SAFETY: the handler only stores to an `AtomicBool` and writes an 8-byte counter to a
        // pooled non-blocking `eventfd` that is never closed before process exit, both
        // async-signal-safe.
        let sig_id = unsafe {
            signal_hook_registry::register(signal, move || {
                handler_fired.store(true, Ordering::Release);
                let one = 1_u64.to_ne_bytes();
                let _ = libc::write(wake_raw, one.as_ptr().cast(), one.len());
            })
        }?;

        let spawned = std::thread::Builder::new()
            .name(thread_name.to_owned())
            .spawn(move || {
                let mut callback = Some(on_signal);
                while let Some(wake_fd) = wake.as_fd() {
                    let mut fds = [
                        PollFd::new(&wake_fd, PollFlags::IN),
                        PollFd::new(&cancel_reader, PollFlags::IN),
                    ];
                    match poll(&mut fds, None) {
                        Ok(_) => {}
                        Err(rustix::io::Errno::INTR) => continue,
                        Err(_) => break,
                    }
                    if !fds[1].revents().is_empty() {
                        break;
                    }
                    if !fds[0].revents().is_empty() {
                        // Drain before reading `fired` so any signal setting `fired` after this
                        // drain leaves a fresh counter increment for the next `poll`.
                        wake.drain();
                        if fired.swap(false, Ordering::AcqRel) {
                            if let Some(run) = callback.take() {
                                run();
                            }
                            break;
                        }
                    }
                }
            });

        match spawned {
            Ok(thread) => Ok(Self {
                sig_id,
                cancel,
                thread: Some(thread),
            }),
            Err(error) => {
                signal_hook_registry::unregister(sig_id);
                Err(error)
            }
        }
    }
}

impl Drop for SignalWatch {
    fn drop(&mut self) {
        signal_hook_registry::unregister(self.sig_id);
        let _ = rustix::io::write(&self.cancel, &1_u64.to_ne_bytes());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Returns `true` when `/proc/self/status` reports exactly one live OS thread in this process.
///
/// Used to verify the single-threaded precondition required before mutating the process
/// environment via `std::env::remove_var`.
pub(crate) fn is_single_threaded() -> bool {
    let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
        return false;
    };
    status
        .lines()
        .find_map(|line| line.strip_prefix("Threads:"))
        .and_then(|count| count.trim().parse::<usize>().ok())
        == Some(1)
}

/// Removes `var` from the process environment only when the process is confirmed single-threaded,
/// preventing undefined behavior if an inherited-FD intake helper is ever invoked after threads
/// have already been spawned.
pub(crate) fn remove_env_if_single_threaded(var: &str) {
    if is_single_threaded() {
        // SAFETY: `/proc/self/status` verified `Threads: 1` immediately above, so no other thread
        // can concurrently read or mutate the process environment.
        unsafe { std::env::remove_var(var) };
    } else {
        tracing::debug!(
            variable = var,
            "skipping env removal because process is already multi-threaded; descriptor is already CLOEXEC"
        );
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read as _;
    use std::sync::mpsc;
    use std::time::Duration;

    use super::*;

    #[test]
    fn lifeline_round_trips_and_signals_eof_when_writer_drops() {
        let Lifeline { read, write } = Lifeline::new().expect("create lifeline");
        let mut reader = File::from(read);
        let mut writer = File::from(write);
        writer.write_all(b"ok").expect("write lifeline");
        drop(writer);

        let mut buf = Vec::new();
        reader.read_to_end(&mut buf).expect("read lifeline");
        assert_eq!(buf, b"ok");
    }

    #[test]
    fn sealed_memfd_preserves_contents_and_refuses_writes() {
        let fd = sealed_memfd(c"hlse-test-sealed", b"hello-seal").expect("sealed memfd");
        let mut file = File::from(fd);
        let mut contents = Vec::new();
        file.read_to_end(&mut contents).expect("read sealed memfd");
        assert_eq!(contents, b"hello-seal");

        let err = file
            .write_all(b"x")
            .expect_err("sealed memfd refuses write");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
    }

    #[test]
    fn pidfd_open_rejects_zero_and_tracks_current_process() {
        let err = pidfd_open(0).expect_err("pid 0 rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let pidfd = pidfd_open(std::process::id()).expect("open own pidfd");
        assert!(!pidfd_exited(pidfd.as_fd()));
    }

    #[test]
    fn signal_watch_delivers_signal_and_drops_cleanly_without_delivery() {
        // Drop without delivery joins the watcher thread promptly and returns the pooled eventfd.
        let unused = SignalWatch::once(libc::SIGUSR1, "sigusr1-unused", || {})
            .expect("install unused watch");
        drop(unused);

        // Delivery triggers the callback once.
        let (tx, rx) = mpsc::channel();
        let watch = SignalWatch::once(libc::SIGUSR1, "sigusr1-fired", move || {
            let _ = tx.send(());
        })
        .expect("install fired watch");
        // SAFETY: sending `SIGUSR1` to our own process after registering a handler is safe.
        assert_eq!(unsafe { libc::raise(libc::SIGUSR1) }, 0);
        rx.recv_timeout(Duration::from_secs(2))
            .expect("watcher observed SIGUSR1");
        drop(watch);
    }

    #[test]
    fn dup_fd_cloexec_and_try_lock_exclusive_enforce_lock_and_cloexec() {
        let err = dup_fd_cloexec(-1).expect_err("negative fd rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("lock");
        let first = File::create(&path).expect("create lock file");
        let second = File::open(&path).expect("open second description");

        assert!(try_lock_exclusive(first.as_fd()).expect("acquire lock"));
        // A second independent open file description sees contention.
        assert!(!try_lock_exclusive(second.as_fd()).expect("contended lock"));

        // Duplicating the locked fd shares the open file description and sets CLOEXEC.
        let dup = dup_fd_cloexec(first.as_raw_fd()).expect("dup locked fd");
        assert!(dup.as_raw_fd() >= 3);
        let flags = rustix::io::fcntl_getfd(&dup).expect("read dup fd flags");
        assert!(flags.contains(rustix::io::FdFlags::CLOEXEC));
        assert!(try_lock_exclusive(dup.as_fd()).expect("same description re-locks"));

        drop(first);
        // Lock stays held through `dup` until `dup` unlocks and drops. Explicitly unlock the
        // shared open file description so a concurrent test calling `fork()` before `exec()`
        // cannot transiently hold the lock across `drop(dup)`.
        assert!(!try_lock_exclusive(second.as_fd()).expect("still locked via dup"));
        flock(&dup, FlockOperation::Unlock).expect("unlock via dup");
        drop(dup);
        assert!(try_lock_exclusive(second.as_fd()).expect("lock released after dup unlocks"));
    }

    #[test]
    fn signal_process_validates_pid_and_probes_self() {
        let err = signal_process(0, 0).expect_err("pid 0 rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);

        signal_process(std::process::id(), 0).expect("signal 0 probes current process");
    }

    #[test]
    fn peak_rss_bytes_reports_nonzero_for_running_process() {
        assert!(peak_rss_bytes() > 0);
    }

    #[test]
    fn read_file_supports_pread_mapping_and_clone() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("shard.bin");
        std::fs::write(&path, b"0123456789abcdef").expect("write fixture");

        assert_eq!(
            read_to_string(&path).expect("read_to_string"),
            "0123456789abcdef"
        );
        assert_eq!(read_bytes(&path).expect("read_bytes"), b"0123456789abcdef");

        let opened = ReadFile::open(&path).expect("open ReadFile");
        let cloned = opened.try_clone().expect("clone ReadFile");
        assert_eq!(opened.metadata().expect("metadata").len(), 16);

        let mut slice = [0_u8; 4];
        cloned.read_exact_at(&mut slice, 6).expect("read_exact_at");
        assert_eq!(&slice, b"6789");

        let mapped = opened.map().expect("map ReadFile");
        assert_eq!(&*mapped, b"0123456789abcdef");
    }

    #[test]
    fn unix_socket_pair_transfers_bytes() {
        let (mut left, mut right) = UnixSocket::pair().expect("socket pair");
        left.write_all(b"hello").expect("write");
        let mut buf = [0_u8; 5];
        right.read_exact(&mut buf).expect("read");
        assert_eq!(&buf, b"hello");
    }

    #[test]
    fn host_interface_addrs_lists_loopback() {
        let addrs = host_interface_addrs().expect("getifaddrs");
        assert!(addrs.iter().any(IpAddr::is_loopback), "{addrs:?}");
    }

    #[test]
    fn ofd_range_locks_isolate_ranges_and_unlock() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("ofd.lock");
        let first = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .expect("open first");
        let second = File::open(&path).expect("open second");

        assert!(!ofd_is_locked(second.as_fd(), 0, 64).expect("unlocked initially"));
        assert!(ofd_try_lock(first.as_fd(), 0, 64).expect("lock slot 0"));
        assert!(ofd_is_locked(second.as_fd(), 0, 64).expect("slot 0 locked"));
        assert!(!ofd_is_locked(second.as_fd(), 64, 64).expect("slot 1 unlocked"));

        ofd_unlock(first.as_fd(), 0, 64).expect("unlock slot 0");
        assert!(!ofd_is_locked(second.as_fd(), 0, 64).expect("slot 0 unlocked"));
    }

    #[test]
    fn poll_readable_and_mkfifo_and_nofile_limit_work() {
        let (reader, writer) = pipe_cloexec().expect("pipe");
        assert!(!poll_readable(reader.as_fd(), Some(Duration::ZERO)).expect("poll empty"));
        let mut writer = File::from(writer);
        writer.write_all(b"x").expect("write byte");
        assert!(
            poll_readable(reader.as_fd(), Some(Duration::from_secs(1))).expect("poll readable")
        );

        let dir = tempfile::tempdir().expect("tempdir");
        let fifo = dir.path().join("pipe.fifo");
        mkfifo(&fifo, 0o600).expect("mkfifo");
        assert!(fifo.exists());

        let (soft, hard) = get_nofile_limit();
        assert!(soft.is_some());
        set_nofile_limit(soft, hard).expect("restore identical nofile limit");
    }
}
