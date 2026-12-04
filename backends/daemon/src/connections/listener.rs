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
//! ([`Listener::hand_over`]), with the lock of a Unix socket, which the next image accepts on
//! and owns from then on ([`Listener::resume`]).

use std::io::{ErrorKind, Result};
use std::os::fd::{AsFd as _, OwnedFd};
use std::os::unix::fs::MetadataExt as _;
use std::path::{Path, PathBuf};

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
    Lock(LockedSocket),
    /// The file this process renamed onto the path, held for its drop, which removes it while
    /// the path still names it.
    Renamed { _file: SocketFile },
}

/// A socket's ownership lock ([`service::host::SocketLock`]), which has no `Debug` of its own.
pub(crate) struct LockedSocket(service::host::SocketLock);

impl std::fmt::Debug for LockedSocket {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("LockedSocket")
    }
}

/// What the next image needs of a listener besides its descriptors: whether it is a Unix
/// socket, that socket's path, and how the image owns its file.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub(crate) struct ListenerHandoff {
    /// The Unix socket's path; `None` for a TCP listener.
    unix: Option<PathBuf>,
    /// Whether the socket's file is owned by the rename that bound it ([`Listener::bind_over`])
    /// rather than through its lock.
    #[serde(default)]
    renamed: bool,
}

/// The filesystem entry of a Unix-domain socket this process renamed onto its path, removed
/// when dropped.
#[derive(Debug)]
pub(crate) struct SocketFile {
    path: PathBuf,
    device: u64,
    inode: u64,
}

impl Drop for SocketFile {
    fn drop(&mut self) {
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
            owner: Some(Owner::Lock(LockedSocket(lock))),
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
        let bind = BINDS.fetch_add(1, Ordering::Relaxed);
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

    /// Duplicates of the listening socket and what the next image needs beside it.
    pub(crate) fn hand_over(&mut self) -> Result<(ListenerHandoff, Vec<OwnedFd>)> {
        match self {
            Self::Tcp(listener) => Ok((
                ListenerHandoff {
                    unix: None,
                    renamed: false,
                },
                vec![listener.as_fd().try_clone_to_owned()?],
            )),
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
                let mut descriptors = vec![listener.as_fd().try_clone_to_owned()?];
                let renamed = match owner {
                    Some(Owner::Lock(LockedSocket(lock))) => {
                        descriptors.push(lock.duplicate()?);
                        false
                    }
                    Some(Owner::Renamed { .. }) | None => true,
                };
                Ok((
                    ListenerHandoff {
                        unix: Some(path),
                        renamed,
                    },
                    descriptors,
                ))
            }
        }
    }

    /// Accepts on a listening socket the process's previous image passed on.
    pub(crate) fn resume(
        handoff: ListenerHandoff,
        next: &mut impl FnMut() -> anyhow::Result<OwnedFd>,
    ) -> anyhow::Result<Self> {
        let socket = next()?;
        match handoff.unix {
            Some(path) if handoff.renamed => {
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
                        },
                    }),
                })
            }
            Some(path) => {
                let listener = std::os::unix::net::UnixListener::from(socket);
                listener.set_nonblocking(true)?;
                let lock = service::host::SocketLock::resume(next()?, path);
                Ok(Self::Unix {
                    listener: UnixListener::from_std(listener)?,
                    owner: Some(Owner::Lock(LockedSocket(lock))),
                })
            }
            None => {
                let listener = std::net::TcpListener::from(socket);
                listener.set_nonblocking(true)?;
                Ok(Self::Tcp(TcpListener::from_std(listener)?))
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

#[cfg(test)]
mod tests {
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
        let path = directory.path().join("evoserve.sock");
        drop(std::os::unix::net::UnixListener::bind(&path).unwrap());
        assert!(path.exists());

        let listener = Listener::bind(&uds(&path)).await.unwrap();
        assert!(matches!(listener, Listener::Unix { .. }));
        std::os::unix::net::UnixStream::connect(&path).unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn dropping_a_unix_listener_removes_its_socket_file() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("evoserve.sock");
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
        let mut previous = Listener::bind_over(&path, 0o600).unwrap();
        let (handoff, descriptors) = previous.hand_over().unwrap();
        let _previous = std::mem::ManuallyDrop::new(previous);
        let mut descriptors = descriptors.into_iter();
        let next = Listener::resume(handoff, &mut || {
            descriptors
                .next()
                .ok_or_else(|| anyhow::anyhow!("a descriptor"))
        })
        .unwrap();
        std::os::unix::net::UnixStream::connect(&path).unwrap();
        drop(next);
        assert!(!path.exists());
    }

    #[tokio::test(flavor = "current_thread")]
    async fn an_adopted_socket_stays_owned_by_the_next_image() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("evoserve.sock");
        let mut previous = Listener::bind(&uds(&path)).await.unwrap();

        let (handoff, descriptors) = previous.hand_over().unwrap();
        let _previous = std::mem::ManuallyDrop::new(previous);
        assert!(path.exists());
        let mut descriptors = descriptors.into_iter();
        let next = Listener::resume(handoff, &mut || {
            descriptors
                .next()
                .ok_or_else(|| anyhow::anyhow!("a descriptor"))
        })
        .unwrap();
        assert!(Listener::bind(&uds(&path)).await.is_err());
        std::os::unix::net::UnixStream::connect(&path).unwrap();

        drop(next);
        assert!(!path.exists());
    }
}
