//! Thread-control handle, socket/readiness helpers, and common protocol error constructors for
//! the storage server ([`crate::Server`]).

use std::io;
use std::net::TcpListener;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

use ::storage::protocol::{ErrorKind, Scope};
use service::{Endpoint, Endpoints, State};

/// What the owner of a server's thread asks of its loop, and the descriptor that wakes it to
/// read the ask: to stop, or to pass the server on across an exec.
pub struct Control {
    /// An eventfd: written when the owner asks, drained by the loop.
    wake: OwnedFd,
    stop: AtomicBool,
    /// The exec asked for, with the settings the server serves with after it; taken by the loop.
    exec: Mutex<Option<Option<::storage::Settings>>>,
}

impl Control {
    /// A control that asks nothing yet.
    ///
    /// # Errors
    ///
    /// Fails when the eventfd cannot be created.
    pub fn new() -> io::Result<Self> {
        let wake = rustix::event::eventfd(
            0,
            rustix::event::EventfdFlags::CLOEXEC | rustix::event::EventfdFlags::NONBLOCK,
        )?;
        Ok(Self {
            wake,
            stop: AtomicBool::new(false),
            exec: Mutex::new(None),
        })
    }

    /// The descriptor the loop waits on beside its clients.
    pub(crate) fn wake(&self) -> BorrowedFd<'_> {
        self.wake.as_fd()
    }

    /// Whether the owner asked the server to stop.
    pub(crate) fn stopping(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }

    /// The exec the owner asked for since the last call, with the settings it names.
    pub(crate) fn exec(&self) -> Option<Option<::storage::Settings>> {
        service::lock(&self.exec).take()
    }

    /// Asks the server to stop.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.notify();
    }

    /// Asks the server to pass itself on across an exec, serving with `settings` after it, or
    /// with its own when unset.
    pub fn ask_exec(&self, settings: Option<::storage::Settings>) {
        *service::lock(&self.exec) = Some(settings);
        self.notify();
    }

    fn notify(&self) {
        if let Err(error) = rustix::io::write(&self.wake, &1_u64.to_ne_bytes()) {
            tracing::warn!(%error, "waking the storage server's thread failed");
        }
    }
}

/// Binds the TCP `endpoint` other hosts reach the server at (port 0 picks one).
pub(crate) fn bind_tcp(endpoint: &Endpoint) -> io::Result<TcpListener> {
    match endpoint {
        Endpoint::Tcp { host, port } => TcpListener::bind((host.as_str(), *port)),
        Endpoint::Unix(_) => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("other hosts reach a server over TCP, not at {endpoint}"),
        )),
    }
}

/// The readiness record of a server of this process on `socket`, accepting other hosts on
/// `peer`, serving with `settings`.
pub(crate) fn readiness(
    socket: &Path,
    peer: Option<Endpoint>,
    settings: &::storage::Settings,
) -> ::storage::Readiness {
    service::Readiness::of_process(
        State::Serving,
        None,
        Endpoints {
            storage: Some(Endpoint::unix(socket)),
            peer,
            ..Endpoints::default()
        },
        settings.clone(),
    )
}

pub(crate) fn invalid(message: &str) -> (ErrorKind, String) {
    (ErrorKind::Invalid, message.to_owned())
}

/// The refusal of a request of process `pid` of `scope`, whose claim is not its deployment's
/// current one.
pub(crate) fn stale_claim(pid: i32, scope: &Scope) -> (ErrorKind, String) {
    (
        ErrorKind::Invalid,
        format!("process {pid} of {scope} belongs to a previous head of its deployment"),
    )
}

pub(crate) fn resource(error: io::Error) -> (ErrorKind, String) {
    (ErrorKind::Resource, error.to_string())
}

/// Read everything a wake descriptor holds.
pub(crate) fn drain(wake: BorrowedFd<'_>) {
    let mut buffer = [0_u8; 64];
    while matches!(rustix::io::read(wake, &mut buffer), Ok(n) if n > 0) {}
}
