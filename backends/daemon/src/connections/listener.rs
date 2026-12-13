//! Listener abstraction for TCP and Unix-domain sockets (OS transport only; no HTTP or Axum).
//!
//! Every accepted TCP connection takes `TCP_NODELAY`: streamed responses write each frame as
//! its own small segment, which Nagle's algorithm would otherwise delay.
//!
//! A Unix-domain socket bound at a path leaves its file behind when the socket closes, so the
//! listener owns the file of a socket it binds. The client socket is owned through its lock
//! (`NAME.lock` beside it, [`service::host::own`]); the command socket is taken over by rename
//! ([`Listener::bind_over`]).
//!
//! An exec of the daemon's process keeps each listening socket for the next image
//! ([`Listener::checkpoint_in_place`]), with the lock of a Unix socket, which the next image
//! accepts on and owns from then on ([`Listener::restore`]).

use std::io::{ErrorKind, Result};
use std::os::fd::AsFd as _;
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

use service::host::{SocketLock, SocketLockSnapshot};
use service::{FdTable, Inheritance};
use tokio::net::{TcpListener, TcpStream, UnixListener, UnixStream};
use tokio_util::either::Either;
use tracing::trace;

use crate::config::AdminConfig;

/// Unified TCP or Unix-domain listener owned by the daemon's connection backend.
#[derive(Debug)]
pub(crate) enum Listener {
    Tcp(TcpListener),
    Unix {
        listener: UnixListener,
        /// What makes this process the owner of the socket's file.
        owner: Option<Owner>,
    },
}

/// How a listener owns its Unix socket's file.
#[derive(Debug)]
pub(crate) enum Owner {
    /// The socket's lock, held for the listener's life; dropping it removes the file.
    Lock(SocketLock),
    /// The file this process renamed onto the path, held for its drop, which removes it while
    /// the path still names it.
    Renamed { _file: SocketFile },
}

/// How a checkpointed Unix listener owns its socket file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
enum UnixListenerOwner {
    /// Owned through a [`SocketLock`] whose descriptor is stored in the [`FdTable`].
    Lock(SocketLockSnapshot),
    /// Owned by the rename that bound it ([`Listener::bind_over`]).
    Renamed(PathBuf),
}

/// Serializable snapshot of [`Listener`] crossing a daemon checkpoint/restore boundary, referencing
/// its socket (and optional lock) descriptor slots inside [`FdTable`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ListenerSnapshot {
    fd: usize,
    unix: Option<UnixListenerOwner>,
}

/// The filesystem entry of a Unix-domain socket this process renamed onto its path, removed
/// when dropped; one restored from a predecessor only once its [`Inheritance`] is this
/// process's.
#[derive(Debug)]
pub(crate) struct SocketFile {
    path: PathBuf,
    device: u64,
    inode: u64,
    /// `None` for a socket this process renamed onto the path.
    inheritance: Option<Inheritance>,
}

impl Drop for SocketFile {
    fn drop(&mut self) {
        // A socket restored from a predecessor that still serves is the predecessor's.
        if self
            .inheritance
            .as_ref()
            .is_some_and(|inheritance| !inheritance.owns())
        {
            return;
        }
        let bound = std::fs::symlink_metadata(&self.path)
            .is_ok_and(|metadata| metadata.dev() == self.device && metadata.ino() == self.inode);
        if bound {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// The address a listener binds: the TCP host and port, or a Unix socket in place of them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BindAddress<'a> {
    pub(crate) host: &'a str,
    pub(crate) port: u16,
    pub(crate) uds: Option<&'a str>,
}

impl<'a> From<&'a AdminConfig> for BindAddress<'a> {
    fn from(admin: &'a AdminConfig) -> Self {
        Self {
            host: &admin.host,
            port: admin.port,
            uds: admin.uds.as_deref(),
        }
    }
}

impl Listener {
    /// Binds the listener `address` states: a Unix-domain socket at `uds`, owned through its
    /// lock, else TCP on `host` and `port`.
    pub(crate) async fn bind<'a, A: Into<BindAddress<'a>>>(address: A) -> Result<Self> {
        let address = address.into();
        match address.uds {
            Some(path) => Self::bind_unix(Path::new(path)),
            None => Ok(Self::Tcp(
                TcpListener::bind((address.host, address.port)).await?,
            )),
        }
    }

    /// Binds a Unix-domain listener at `path` as the owner of its lock.
    fn bind_unix(path: &Path) -> Result<Self> {
        let Some((listener, lock)) = service::host::own(path)? else {
            return Err(std::io::Error::new(
                ErrorKind::AddrInUse,
                format!("another process owns the socket {}", path.display()),
            ));
        };
        listener.set_nonblocking(true)?;
        Ok(Self::Unix {
            listener: UnixListener::from_std(listener)?,
            owner: Some(Owner::Lock(lock)),
        })
    }

    /// Binds a Unix-domain listener at `path` with file mode `mode`, taking the path over
    /// atomically by rename.
    ///
    /// The socket is bound under a temporary name in `path`'s directory first, so the rename
    /// stays within it: a dot, the process id and a per-process sequence number, in hexadecimal.
    /// That name is no longer than the ten bytes of `admin.sock` for a process's first sixteen
    /// binds, so a path whose own name fits a socket address fits while it is bound.
    pub(crate) fn bind_over(path: &Path, mode: u32) -> Result<Self> {
        use std::os::unix::fs::PermissionsExt as _;
        use std::sync::atomic::{AtomicU32, Ordering};

        static BINDS: AtomicU32 = AtomicU32::new(0);
        // Keep the per-process suffix within one hex digit (`0..=f`) so the temporary socket name
        // stays bounded to <= 10 bytes even after more than 16 live rebinds.
        let bind = BINDS.fetch_add(1, Ordering::Relaxed) & 0x0f;
        let beside = path.with_file_name(format!(".{:x}.{bind:x}", std::process::id()));
        let _ = std::fs::remove_file(&beside);
        let listener = std::os::unix::net::UnixListener::bind(&beside)?;
        listener.set_nonblocking(true)?;
        let placed = std::fs::set_permissions(&beside, std::fs::Permissions::from_mode(mode))
            .and_then(|()| std::fs::rename(&beside, path));
        if let Err(error) = placed {
            let _ = std::fs::remove_file(&beside);
            return Err(error);
        }
        let metadata = std::fs::symlink_metadata(path)?;
        Ok(Self::Unix {
            listener: UnixListener::from_std(listener)?,
            owner: Some(Owner::Renamed {
                _file: SocketFile {
                    path: path.to_owned(),
                    device: metadata.dev(),
                    inode: metadata.ino(),
                    inheritance: None,
                },
            }),
        })
    }

    /// Accepts the next incoming TCP or Unix connection, enabling `TCP_NODELAY` on TCP sockets.
    pub(crate) async fn accept(&self) -> Result<Either<TcpStream, UnixStream>> {
        match self {
            Self::Tcp(listener) => {
                let (stream, _) = listener.accept().await?;
                if let Err(error) = stream.set_nodelay(true) {
                    trace!(%error, "failed to enable TCP_NODELAY on an accepted connection");
                }
                Ok(Either::Left(stream))
            }
            Self::Unix { listener, .. } => {
                let (stream, _) = listener.accept().await?;
                Ok(Either::Right(stream))
            }
        }
    }

    /// Captures a non-destructive [`ListenerSnapshot`], pushing duplicated listening socket (and
    /// lock, when locked) descriptors into `fds`.
    pub(crate) fn checkpoint_ref(&self, fds: &mut FdTable) -> Result<ListenerSnapshot> {
        match self {
            Self::Tcp(listener) => {
                let fd = fds.push(listener.as_fd().try_clone_to_owned()?);
                Ok(ListenerSnapshot { fd, unix: None })
            }
            Self::Unix { listener, owner } => {
                let path = match owner {
                    Some(Owner::Renamed { _file: file }) => file.path.clone(),
                    _ => listener
                        .local_addr()?
                        .as_pathname()
                        .map(Path::to_path_buf)
                        .ok_or_else(|| {
                            std::io::Error::new(ErrorKind::InvalidInput, "an unnamed Unix socket")
                        })?,
                };
                let fd = fds.push(listener.as_fd().try_clone_to_owned()?);
                let unix_owner = match owner {
                    Some(Owner::Lock(lock)) => {
                        let lock_fd = fds.push(lock.duplicate()?);
                        UnixListenerOwner::Lock(SocketLockSnapshot {
                            fd: lock_fd,
                            socket: path,
                        })
                    }
                    Some(Owner::Renamed { .. }) | None => UnixListenerOwner::Renamed(path),
                };
                Ok(ListenerSnapshot {
                    fd,
                    unix: Some(unix_owner),
                })
            }
        }
    }

    /// The endpoint the listener is bound at, with the port a TCP listener picked.
    pub(crate) fn endpoint(&self) -> Result<service::Endpoint> {
        match self {
            Self::Tcp(listener) => Ok(service::Endpoint::tcp(listener.local_addr()?)),
            Self::Unix { listener, .. } => listener
                .local_addr()?
                .as_pathname()
                .map(service::Endpoint::unix)
                .ok_or_else(|| {
                    std::io::Error::new(ErrorKind::InvalidInput, "an unnamed Unix socket")
                }),
        }
    }
}

/// A restored Unix listener removes its socket file only once its [`Inheritance`] is this
/// process's.
impl service::Checkpointable for Listener {
    type Snapshot = ListenerSnapshot;
    type Context = Inheritance;
    type Error = anyhow::Error;

    fn checkpoint(self, fds: &mut FdTable) -> anyhow::Result<ListenerSnapshot> {
        let snap = self.checkpoint_ref(fds)?;
        // Leave the socket file and lock intact for the successor that restores `snap`.
        let _ = std::mem::ManuallyDrop::new(self);
        Ok(snap)
    }

    fn restore(
        snap: ListenerSnapshot,
        fds: &mut FdTable,
        inheritance: &Inheritance,
    ) -> anyhow::Result<Self> {
        let socket = fds.take(snap.fd)?;
        match snap.unix {
            Some(UnixListenerOwner::Renamed(path)) => {
                let listener = std::os::unix::net::UnixListener::from(socket);
                listener.set_nonblocking(true)?;
                let metadata = std::fs::symlink_metadata(&path).map_err(|error| {
                    anyhow::anyhow!("reading the socket {}: {error}", path.display())
                })?;
                Ok(Self::Unix {
                    listener: UnixListener::from_std(listener)?,
                    owner: Some(Owner::Renamed {
                        _file: SocketFile {
                            path,
                            device: metadata.dev(),
                            inode: metadata.ino(),
                            inheritance: Some(inheritance.clone()),
                        },
                    }),
                })
            }
            Some(UnixListenerOwner::Lock(lock_snap)) => {
                let listener = std::os::unix::net::UnixListener::from(socket);
                listener.set_nonblocking(true)?;
                let lock = SocketLock::restore(lock_snap, fds, inheritance)?;
                Ok(Self::Unix {
                    listener: UnixListener::from_std(listener)?,
                    owner: Some(Owner::Lock(lock)),
                })
            }
            None => {
                let listener = std::net::TcpListener::from(socket);
                listener.set_nonblocking(true)?;
                Ok(Self::Tcp(TcpListener::from_std(listener)?))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use service::{Checkpointable as _, FdTable, Inheritance};

    use super::Listener;
    use crate::config::AdminConfig;

    fn uds(path: &std::path::Path) -> AdminConfig {
        AdminConfig {
            uds: Some(path.to_str().unwrap().to_owned()),
            ..AdminConfig::default()
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_socket_file_its_owner_left_is_replaced() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hlse.sock");
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        assert!(path.exists());

        let listener = Listener::bind(&uds(&path)).await.unwrap();
        assert!(matches!(listener, Listener::Unix { .. }));
        std::os::unix::net::UnixStream::connect(&path).unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_a_unix_listener_removes_its_socket_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hlse.sock");
        let mode = uds(&path);

        let listener = Listener::bind(&mode).await.unwrap();
        assert!(path.exists());
        drop(listener);
        assert!(!path.exists());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_owned_socket_or_another_file_is_not_replaced() {
        let directory = tempfile::tempdir().unwrap();

        let owned = directory.path().join("owned.sock");
        let owner = Listener::bind(&uds(&owned)).await.unwrap();
        let error = Listener::bind(&uds(&owned))
            .await
            .expect_err("an owned socket must not be taken over");
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
        std::os::unix::net::UnixStream::connect(&owned).unwrap();
        drop(owner);

        let file = directory.path().join("data.sock");
        std::fs::write(&file, b"not a socket").unwrap();
        let error = Listener::bind(&uds(&file))
            .await
            .expect_err("a regular file must not be replaced");
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
        assert_eq!(std::fs::read(&file).unwrap(), b"not a socket");
    }

    /// A socket path of the longest length a Unix address holds binds: its temporary name is no
    /// longer than it.
    #[test]
    fn a_socket_path_a_unix_address_holds_binds_at_its_full_length() {
        let directory = tempfile::tempdir().unwrap();
        // 107 bytes is the longest path a Unix address holds (with its terminating NUL).
        let name = "admin.sock";
        let room = 107 - directory.path().as_os_str().len() - 1 - name.len() - 1;
        let nested = directory.path().join("d".repeat(room));
        std::fs::create_dir(&nested).unwrap();
        let path = nested.join(name);
        assert_eq!(path.as_os_str().len(), 107);

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_io()
            .build()
            .unwrap();
        let _runtime = runtime.enter();
        let listener = Listener::bind_over(&path, 0o600).unwrap();
        std::os::unix::net::UnixStream::connect(&path).unwrap();
        drop(listener);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn a_renamed_socket_crosses_the_exec_at_its_path() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("admin.sock");
        let previous = Listener::bind_over(&path, 0o600).unwrap();
        let mut fds = FdTable::new();
        let snap = previous.checkpoint(&mut fds).unwrap();
        let next = Listener::restore(snap, &mut fds, &Inheritance::owned()).unwrap();
        std::os::unix::net::UnixStream::connect(&path).unwrap();
        drop(next);
        assert!(!path.exists());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_adopted_socket_stays_owned_by_the_next_image() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("hlse.sock");
        let previous = Listener::bind(&uds(&path)).await.unwrap();

        let mut fds = FdTable::new();
        let snap = previous.checkpoint(&mut fds).unwrap();
        assert!(path.exists());
        let next = Listener::restore(snap, &mut fds, &Inheritance::owned()).unwrap();
        assert!(Listener::bind(&uds(&path)).await.is_err());
        std::os::unix::net::UnixStream::connect(&path).unwrap();

        drop(next);
        assert!(!path.exists());
    }

    /// A successor that restores the listeners of a predecessor and drops them without serving,
    /// as one that refuses the handover does, leaves both kinds of socket file to the
    /// predecessor: a new client connects to each by its path and is accepted by the
    /// predecessor's listener.
    #[tokio::test(flavor = "current_thread")]
    async fn a_successor_that_never_serves_leaves_the_predecessors_socket_files() {
        let directory = tempfile::tempdir().unwrap();
        let locked = directory.path().join("hlse.sock");
        let renamed = directory.path().join("admin.sock");
        let predecessor = [
            Listener::bind(&uds(&locked)).await.unwrap(),
            Listener::bind_over(&renamed, 0o600).unwrap(),
        ];

        let inheritance = Inheritance::new();
        for listener in &predecessor {
            let mut fds = FdTable::new();
            let snap = listener.checkpoint_ref(&mut fds).unwrap();
            drop(Listener::restore(snap, &mut fds, &inheritance).unwrap());
        }

        for (path, listener) in [&locked, &renamed].into_iter().zip(&predecessor) {
            assert!(path.exists(), "{} is gone", path.display());
            let _client = tokio::net::UnixStream::connect(path).await.unwrap();
            listener.accept().await.unwrap();
        }
    }
}
