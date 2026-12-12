//! The servers of a deployment on a node: the socket each owns and the record it publishes.
//!
//! A deployment's storage is served once on each of its nodes, by the deployment's daemon there
//! (`backends/storage-server`). It listens on a Unix socket in the deployment's runtime directory
//! ([`crate::RuntimeDirectory::deployment`]), so only that user's processes connect and no other
//! deployment reaches it. Every file of a server sits beside its socket and is named after it:
//! `NAME.sock` is the socket, `NAME.lock` the lock that makes one server the socket's owner for
//! its life, `NAME.start` the lock its owner holds while it starts, and `NAME.ready` the
//! readiness record the owner publishes once it serves.
//!
//! A server binds with [`bind`]: it becomes the socket's owner, or learns that another server
//! owns it and reads that server's record. Starts are serialized by the start lock, which a
//! starting owner holds until it published its record ([`Starting::finish`]), so a second
//! starter blocks on that lock until the first serves or dies, and never waits by probing. A
//! client reads the owner's record with [`running`]; the record carries the settings the server
//! serves with.
//!
//! An owner that stops removes its record and its socket before it releases its ownership lock
//! ([`SocketLock`]), so that no reader finds the record of a server that is gone; the lock may
//! also outlive its owner's close for as long as a child the owner forked meanwhile has not yet
//! executed (a lock belongs to the open file, which a fork shares). A held ownership lock without
//! a record is therefore an owner that is stopping: [`running`] finds no server serving, and
//! [`bind`] waits for the lock's release and takes the socket over.

use std::fs::{File, OpenOptions};
use std::io::{self, Write as _};
use std::os::fd::OwnedFd;
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};

use rustix::fs::FlockOperation;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::checkpoint::{Checkpointable, FdTable, Inheritance};
use crate::readiness::Readiness;

/// The mode of a service's socket and lock files: its owner alone.
const PRIVATE_FILE: u32 = 0o600;

/// A file of the service whose socket is `socket`: `socket` with the extension `extension`.
fn beside(socket: &Path, extension: &str) -> PathBuf {
    socket.with_extension(extension)
}

/// Opens (creating it, mode 0600) the lock file `path`.
fn open_lock(path: &Path) -> io::Result<File> {
    OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .mode(PRIVATE_FILE)
        .open(path)
}

/// Takes `operation` on `file`; returns `false` only for a non-blocking lock another holder owns.
fn flock(file: &File, operation: FlockOperation) -> io::Result<bool> {
    loop {
        match rustix::fs::flock(file, operation) {
            Ok(()) => return Ok(true),
            Err(rustix::io::Errno::WOULDBLOCK) => return Ok(false),
            Err(rustix::io::Errno::INTR) => {}
            Err(error) => return Err(io::Error::from(error)),
        }
    }
}

/// Removes a service's published readiness record and socket on drop unless disarmed by
/// [`SocketLock::disarm`] or [`Checkpointable::checkpoint`], or restored under an
/// [`Inheritance`] this process does not own yet.
#[derive(Debug)]
struct SocketCleanup {
    socket: Option<PathBuf>,
    /// `None` for a socket this process bound or took over by its descriptor.
    inheritance: Option<Inheritance>,
}

impl SocketCleanup {
    fn new(socket: PathBuf) -> Self {
        Self {
            socket: Some(socket),
            inheritance: None,
        }
    }

    fn socket(&self) -> Option<&Path> {
        self.socket.as_deref()
    }

    fn disarm(&mut self) {
        self.socket = None;
    }
}

impl Drop for SocketCleanup {
    /// The owner removes its socket and its record when it stops, so a later server binds a
    /// fresh socket and no reader finds the record of a server that is gone.
    fn drop(&mut self) {
        // A socket restored from a predecessor that still serves is the predecessor's.
        if self
            .inheritance
            .as_ref()
            .is_some_and(|inheritance| !inheritance.owns())
        {
            return;
        }
        if let Some(socket) = self.socket.as_ref() {
            let _ = std::fs::remove_file(beside(socket, "ready"));
            let _ = std::fs::remove_file(socket);
        }
    }
}

/// The lock that makes a server the owner of its socket, held for the server's life; dropping it
/// removes the socket and the published record before releasing the ownership lock.
#[derive(Debug)]
pub struct SocketLock {
    // Declared before `file` so `SocketCleanup::drop` removes the ready record and socket while
    // `file` still holds the advisory `flock`.
    cleanup: SocketCleanup,
    file: File,
}

/// Serializable snapshot of a [`SocketLock`] crossing a process checkpoint/restore boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SocketLockSnapshot {
    /// Slot index of the lock file descriptor inside [`FdTable`].
    pub fd: usize,
    /// Socket path owned by this lock.
    pub socket: PathBuf,
}

impl SocketLock {
    /// Publishes `record` as the service's entry (`NAME.ready`), replacing any earlier one at
    /// once: the record is written beside and renamed into place, so a reader never sees part of
    /// one.
    ///
    /// # Errors
    ///
    /// What serializing, writing or renaming fails with.
    pub fn publish<S: Serialize>(&self, record: &Readiness<S>) -> io::Result<()> {
        let socket = self
            .cleanup
            .socket()
            .ok_or_else(|| io::Error::other("socket lock already disarmed"))?;
        publish(socket, record)
    }

    /// Disarms cleanup and returns the underlying lock descriptor without removing the socket or
    /// readiness record, for callers retiring after a successor took ownership.
    ///
    /// Consuming `self` prevents the predecessor from publishing or reusing the lock after
    /// retiring:
    ///
    /// ```compile_fail,E0382
    /// fn reuse(lock: service::host::SocketLock, record: &service::Readiness<u32>) {
    ///     let _fd = lock.disarm();
    ///     let _ = lock.publish(record);
    /// }
    /// ```
    pub fn disarm(self) -> OwnedFd {
        let Self { mut cleanup, file } = self;
        cleanup.disarm();
        OwnedFd::from(file)
    }

    /// A duplicate of the lock's file, which holds the same lock: the next image restores it
    /// while this one serves until cutover.
    ///
    /// # Errors
    ///
    /// Fails when the descriptor cannot be duplicated.
    pub fn duplicate(&self) -> io::Result<OwnedFd> {
        use std::os::fd::AsFd as _;

        self.file.as_fd().try_clone_to_owned()
    }

    /// Reconstructs ownership of `socket` from an inherited lock descriptor `file`, which this
    /// process removes when it stops.
    pub fn from_fd(file: OwnedFd, socket: PathBuf) -> Self {
        Self {
            cleanup: SocketCleanup::new(socket),
            file: File::from(file),
        }
    }
}

/// A restored lock removes its socket and record only once its [`Inheritance`] is this
/// process's.
impl Checkpointable for SocketLock {
    type Snapshot = SocketLockSnapshot;
    type Context = Inheritance;
    type Error = io::Error;

    fn checkpoint(self, fds: &mut FdTable) -> io::Result<SocketLockSnapshot> {
        let socket = self
            .cleanup
            .socket()
            .ok_or_else(|| io::Error::other("socket lock already disarmed"))?
            .to_path_buf();
        let fd = fds.push(self.disarm());
        Ok(SocketLockSnapshot { fd, socket })
    }

    fn restore(
        snap: SocketLockSnapshot,
        fds: &mut FdTable,
        inheritance: &Inheritance,
    ) -> io::Result<Self> {
        let file = fds.take(snap.fd)?;
        let mut lock = Self::from_fd(file, snap.socket);
        lock.cleanup.inheritance = Some(inheritance.clone());
        Ok(lock)
    }
}

/// Publishes `record` as the entry of the server that owns `socket` (`NAME.ready`), replacing
/// any earlier one at once: the record is written beside and renamed into place, so a reader
/// never sees part of one. The owner alone calls it: once it serves ([`SocketLock::publish`]),
/// and again when what its record states changes, as a Storage Server's settings do.
///
/// # Errors
///
/// What serializing, writing or renaming fails with.
pub fn publish<S: Serialize>(socket: &Path, record: &Readiness<S>) -> io::Result<()> {
    let path = beside(socket, "ready");
    let staged = beside(socket, &format!("ready.{}", std::process::id()));
    let written = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .mode(PRIVATE_FILE)
        .open(&staged)
        .and_then(|mut file| file.write_all(&record.line()?))
        .and_then(|()| std::fs::rename(&staged, &path));
    if written.is_err() {
        let _ = std::fs::remove_file(&staged);
    }
    written
}

/// An owner that has bound its socket and not yet published its record: it holds the start lock,
/// so every other starter waits until [`Starting::finish`] or until this owner ends.
pub struct Starting {
    lock: SocketLock,
    /// The start lock, held exclusively until the record is published.
    _start: File,
}

impl Starting {
    /// Publishes `record` and ends the start: other starters now find this server serving.
    /// Returns the ownership lock the server holds for its life.
    ///
    /// # Errors
    ///
    /// What [`SocketLock::publish`] fails with.
    pub fn finish<S: Serialize>(self, record: &Readiness<S>) -> io::Result<SocketLock> {
        self.lock.publish(record)?;
        Ok(self.lock)
    }
}

impl<S> Bound<S> {
    /// The listener and the start of an owner; `AddrInUse` naming `socket` when another server
    /// owns it, for a caller that serves only a socket it owns (a build that holds a store, a
    /// test's server).
    ///
    /// # Errors
    ///
    /// `AddrInUse` when another server owns the socket.
    pub fn owned(self, socket: &Path) -> io::Result<(UnixListener, Starting)> {
        match self {
            Self::Owner { listener, starting } => Ok((listener, starting)),
            Self::Serving(record) => Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!(
                    "another server (process {}) serves on {}",
                    record.pid,
                    socket.display()
                ),
            )),
        }
    }
}

/// What [`bind`] found.
pub enum Bound<S> {
    /// This process owns the socket: the bound listener, and the start it finishes once it
    /// serves.
    Owner {
        listener: UnixListener,
        starting: Starting,
    },
    /// Another server owns the socket and serves: its published record.
    Serving(Box<Readiness<S>>),
}

/// Binds `socket` for a server, creating its directory with mode 0700 and the socket with mode
/// 0600, or finds the server that owns it.
///
/// The start lock serializes starts: a server that is starting holds it until it published its
/// record, so this call blocks until that server serves or ends. The ownership lock then tells
/// whether a server owns the socket; one that owns it published its record, which is returned
/// ([`Bound::Serving`]). Otherwise this process owns the socket: a socket a dead server left is
/// replaced, and the start lock stays held until the caller finishes its start.
///
/// # Errors
///
/// Fails when the directory, a lock or the socket cannot be created, or a serving owner's record
/// cannot be read.
pub fn bind<S: DeserializeOwned>(socket: &Path) -> io::Result<Bound<S>> {
    let directory = socket.parent().ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "the socket has no directory")
    })?;
    std::fs::create_dir_all(directory)?;
    std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700))?;

    let start = open_lock(&beside(socket, "start"))?;
    flock(&start, FlockOperation::LockExclusive)?;
    loop {
        if let Some((listener, lock)) = own(socket)? {
            std::fs::set_permissions(socket, std::fs::Permissions::from_mode(PRIVATE_FILE))?;
            return Ok(Bound::Owner {
                listener,
                starting: Starting {
                    lock,
                    _start: start,
                },
            });
        }
        // The owner finished its start before this process took the start lock, so its record
        // is published, unless the owner is stopping.
        match read_published(socket) {
            Ok(record) => return Ok(Bound::Serving(Box::new(record))),
            Err(error) if error.kind() == io::ErrorKind::NotFound => released(socket)?,
            Err(error) => return Err(error),
        }
    }
}

/// Waits until no process holds the ownership lock of `socket`: its owner stopped, and every
/// child it forked while it held the lock has executed or ended.
fn released(socket: &Path) -> io::Result<()> {
    let lock = open_lock(&beside(socket, "lock"))?;
    flock(&lock, FlockOperation::LockShared)?;
    Ok(())
}

/// Binds the Unix socket `socket` as its owner, or finds that another process owns it.
///
/// Ownership is the lock `NAME.lock` beside the socket, held for the owner's life
/// ([`SocketLock`]): with the lock taken, a socket file at the path was left by an owner that is
/// gone and is replaced, and the socket is removed when the owner drops the lock. `None` when
/// another process holds the lock. A path that holds a file other than a socket is not replaced.
///
/// # Errors
///
/// Fails when the lock cannot be opened or taken, a leftover socket cannot be removed, or the
/// socket cannot be bound.
pub fn own(socket: &Path) -> io::Result<Option<(UnixListener, SocketLock)>> {
    use std::os::unix::fs::FileTypeExt as _;

    let lock = open_lock(&beside(socket, "lock"))?;
    if !flock(&lock, FlockOperation::NonBlockingLockExclusive)? {
        return Ok(None);
    }
    // The lock is ours, so a socket file present now belongs to no live owner.
    match std::fs::symlink_metadata(socket) {
        Ok(metadata) if metadata.file_type().is_socket() => std::fs::remove_file(socket)?,
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AddrInUse,
                format!("{} is not a socket", socket.display()),
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    let listener = UnixListener::bind(socket)?;
    Ok(Some((
        listener,
        SocketLock {
            cleanup: SocketCleanup::new(socket.to_owned()),
            file: lock,
        },
    )))
}

/// The record of the server that owns `socket`, once it serves; `None` when no server owns it.
/// A server that is starting is waited for (its start lock), not probed.
///
/// # Errors
///
/// Fails when a lock cannot be taken or a serving owner's record cannot be read.
pub fn running<S: DeserializeOwned>(socket: &Path) -> io::Result<Option<Readiness<S>>> {
    let start = match OpenOptions::new().write(true).open(beside(socket, "start")) {
        Ok(start) => start,
        // No server ever started here.
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    flock(&start, FlockOperation::LockShared)?;
    let lock = match OpenOptions::new().write(true).open(beside(socket, "lock")) {
        Ok(lock) => lock,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if flock(&lock, FlockOperation::NonBlockingLockShared)? {
        return Ok(None);
    }
    match read_published(socket) {
        Ok(record) => Ok(Some(record)),
        // The owner is stopping: it removed its record and releases its lock next.
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    }
}

/// The record the owner of `socket` published.
fn read_published<S: DeserializeOwned>(socket: &Path) -> io::Result<Readiness<S>> {
    let path = beside(socket, "ready");
    let line = std::fs::read(&path).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!(
                "the server that owns {} published no record at {}: {error}",
                socket.display(),
                path.display()
            ),
        )
    })?;
    Readiness::parse(line.strip_suffix(b"\n").unwrap_or(&line))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Endpoint;
    use crate::readiness::{Endpoints, State};

    fn record(socket: &Path) -> Readiness<u32> {
        Readiness::of_process(
            State::Serving,
            None,
            Endpoints {
                storage: Some(Endpoint::unix(socket)),
                ..Endpoints::default()
            },
            7,
        )
    }

    /// A socket has one owner: a second bind while the first server owns it finds that server
    /// serving with the record it published, and the socket binds again once the owner stops,
    /// leaving no record behind.
    #[test]
    fn one_server_owns_a_socket() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("service.sock");
        assert!(running::<u32>(&socket).unwrap().is_none());

        let Bound::Owner { listener, starting } = bind::<u32>(&socket).unwrap() else {
            panic!("the first server does not own the socket");
        };
        let published = record(&socket);
        let lock = starting.finish(&published).unwrap();
        match bind::<u32>(&socket).unwrap() {
            Bound::Serving(found) => assert_eq!(*found, published),
            Bound::Owner { .. } => panic!("a second server owns the socket"),
        }
        assert_eq!(running::<u32>(&socket).unwrap(), Some(published));

        drop(listener);
        drop(lock);
        assert!(!socket.exists());
        assert!(running::<u32>(&socket).unwrap().is_none());
        assert!(matches!(bind::<u32>(&socket).unwrap(), Bound::Owner { .. }));
    }

    /// An owner that is stopping (its record removed, its ownership lock still held, as by a
    /// child it forked that has not executed yet) serves no one: a reader finds no server, and a
    /// starter takes the socket over once the lock is released.
    #[test]
    fn a_stopping_owner_serves_no_one_and_a_starter_takes_its_socket_once_released() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("service.sock");

        // The files a stopping owner leaves: the start lock's file, released, and the ownership
        // lock held by an open file of this test's alone; no record and no socket. The state is
        // built from these files rather than from a server's stop, so no other holder (a child
        // another test forks, which shares an owner's open files until it executes) decides
        // when it ends.
        drop(open_lock(&beside(&socket, "start")).unwrap());
        let held = open_lock(&beside(&socket, "lock")).unwrap();
        assert!(flock(&held, FlockOperation::LockExclusive).unwrap());

        assert!(running::<u32>(&socket).unwrap().is_none());

        let starter = {
            let socket = socket.clone();
            std::thread::spawn(move || matches!(bind::<u32>(&socket), Ok(Bound::Owner { .. })))
        };
        // A starter cannot pass a held ownership lock: it is still waiting after any delay.
        std::thread::sleep(std::time::Duration::from_millis(50));
        assert!(
            !starter.is_finished(),
            "the starter took a socket whose lock is held"
        );
        // Once released (by every holder of the open file, which a forked child may share for
        // a while), the starter owns the socket.
        drop(held);
        assert!(
            starter.join().unwrap(),
            "the starter did not take the released socket"
        );
    }

    /// A starter that finds a server starting waits until it published its record, and then
    /// finds it serving rather than taking the socket over.
    #[test]
    fn a_second_starter_waits_for_the_first_to_serve() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("service.sock");
        let Bound::Owner {
            listener: _listener,
            starting,
        } = bind::<u32>(&socket).unwrap()
        else {
            panic!("the first server does not own the socket");
        };

        let waiting = {
            let socket = socket.clone();
            std::thread::spawn(move || match bind::<u32>(&socket).unwrap() {
                Bound::Serving(found) => *found,
                Bound::Owner { .. } => panic!("the second starter took the socket over"),
            })
        };
        // The second starter cannot pass the start lock before the first finishes its start.
        assert!(!waiting.is_finished());
        let published = record(&socket);
        let _lock = starting.finish(&published).unwrap();
        assert_eq!(waiting.join().unwrap(), published);
    }

    /// Checkpointing a `SocketLock` leaves the socket and readiness record in place while keeping
    /// the ownership lock held until the restored successor drops it.
    #[test]
    fn checkpoint_preserves_socket_and_transfers_lock_to_successor() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("service.sock");
        let Bound::Owner {
            listener: _listener,
            starting,
        } = bind::<u32>(&socket).unwrap()
        else {
            panic!("first server owns the socket");
        };
        let published = record(&socket);
        let lock = starting.finish(&published).unwrap();

        let mut fds = FdTable::new();
        let snap = lock.checkpoint(&mut fds).unwrap();
        assert!(socket.exists(), "checkpoint must leave the socket in place");
        assert_eq!(running::<u32>(&socket).unwrap(), Some(published));

        let inheritance = Inheritance::new();
        let restored = SocketLock::restore(snap, &mut fds, &inheritance).unwrap();
        assert!(
            own(&socket).unwrap().is_none(),
            "restored lock stays exclusive"
        );
        inheritance.serve();
        drop(restored);
        assert!(!socket.exists(), "dropping restored lock removes socket");
    }

    /// A lock restored by a successor that never serves leaves the predecessor's socket and
    /// readiness record in place: a client that reads the record and connects by the path
    /// afterwards reaches the predecessor.
    #[test]
    fn a_lock_restored_by_a_successor_that_never_serves_leaves_the_socket_to_its_owner() {
        let directory = tempfile::tempdir().unwrap();
        let socket = directory.path().join("service.sock");
        let Bound::Owner { listener, starting } = bind::<u32>(&socket).unwrap() else {
            panic!("first server owns the socket");
        };
        let published = record(&socket);
        let lock = starting.finish(&published).unwrap();

        let mut fds = FdTable::new();
        fds.push(lock.duplicate().unwrap());
        let snap = SocketLockSnapshot {
            fd: 0,
            socket: socket.clone(),
        };
        let restored = SocketLock::restore(snap, &mut fds, &Inheritance::new()).unwrap();
        drop(restored);

        assert_eq!(running::<u32>(&socket).unwrap(), Some(published));
        std::os::unix::net::UnixStream::connect(&socket).unwrap();
        drop(listener);
        drop(lock);
    }
}
