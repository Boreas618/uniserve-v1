//! Thread-control handle, socket/readiness helpers, and common protocol error constructors for
//! the storage server ([`crate::Server`]).

use std::io;
use std::net::TcpListener;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

use ::storage::protocol::{ErrorKind, Scope};
use service::{Endpoint, Endpoints, State};

/// Readiness state waited on by [`Control::wait_transfer_ready`].
#[derive(Default)]
struct TransferReadyState {
    ready: bool,
    stopped: bool,
}

/// What the owner of a server's thread asks of its loop, and the descriptor that wakes it to
/// read the ask: to stop, to switch the server over to a successor process, or, in a successor,
/// to re-bind its predecessor's clients to its own process.
pub struct Control {
    /// An eventfd: written when the owner asks, drained by the loop.
    wake: OwnedFd,
    stop: AtomicBool,
    /// Prevents the server from restarting exited children (TransferServer, connector) while the
    /// owning daemon is shutting down and draining engines before stopping the server itself.
    suppress_child_restarts: AtomicBool,
    /// The switchover asked for; taken by the loop.
    switchover: Mutex<Option<crate::server::Switchover>>,
    /// The predecessor whose clients the loop re-binds to this process; taken by the loop.
    rebind: Mutex<Option<i32>>,
    /// Where the loop tells that it took the commit the owner told it of, while it did not take
    /// it yet: the update that started this process committed, and no build before it takes the
    /// server over any more.
    commit: Mutex<Option<std::sync::mpsc::Sender<()>>>,
    /// Whether the server completed switchover and released everything: set before the outcome
    /// is sent so the owner observes it immediately.
    switched: AtomicBool,
    /// Event-driven notification signaled once the connected Transfer Server reports at least one
    /// GPU context (`Request::Measured`), or when the server stops/exits before that happens.
    transfer_ready: (Mutex<TransferReadyState>, Condvar),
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
            suppress_child_restarts: AtomicBool::new(false),
            switchover: Mutex::new(None),
            rebind: Mutex::new(None),
            commit: Mutex::new(None),
            switched: AtomicBool::new(false),
            transfer_ready: (Mutex::new(TransferReadyState::default()), Condvar::new()),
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

    /// Whether the owner asked the server not to restart exited children.
    pub(crate) fn child_restarts_suppressed(&self) -> bool {
        self.suppress_child_restarts.load(Ordering::Acquire)
    }

    /// The switchover the owner asked for since the last call.
    pub(crate) fn switchover(&self) -> Option<crate::server::Switchover> {
        service::lock(&self.switchover).take()
    }

    /// The predecessor whose clients the owner asked to re-bind since the last call.
    pub(crate) fn rebinding(&self) -> Option<i32> {
        service::lock(&self.rebind).take()
    }

    /// Where to tell that the loop took the commit the owner told it of ([`Self::commit`]) since
    /// the last call, if it told one.
    pub(crate) fn take_commit(&self) -> Option<std::sync::mpsc::Sender<()>> {
        service::lock(&self.commit).take()
    }

    /// Records that the server completed switchover and released everything it held.
    pub(crate) fn switchover_done(&self) {
        self.switched.store(true, Ordering::Release);
    }

    /// Whether the server completed switchover and released everything it held: its thread then
    /// ends without acting on anything.
    pub fn switched(&self) -> bool {
        self.switched.load(Ordering::Acquire)
    }

    /// Updates whether the connected Transfer Server has reported non-empty GPU contexts, waking
    /// every thread blocked in [`Self::wait_transfer_ready`] on transition to `true`.
    pub(crate) fn set_transfer_ready(&self, ready: bool) {
        let (lock, cv) = &self.transfer_ready;
        let mut state = service::lock(lock);
        let became_ready = !state.ready && ready;
        state.ready = ready;
        drop(state);
        if became_ready {
            cv.notify_all();
        }
    }

    /// Marks the server loop as stopped so any thread blocked in [`Self::wait_transfer_ready`]
    /// returns immediately without waiting for its timeout.
    pub(crate) fn note_stopped(&self) {
        let (lock, cv) = &self.transfer_ready;
        service::lock(lock).stopped = true;
        cv.notify_all();
    }

    /// Whether the connected Transfer Server has already reported at least one GPU context.
    pub fn is_transfer_ready(&self) -> bool {
        service::lock(&self.transfer_ready.0).ready
    }

    /// Blocks without polling until the server's Transfer Server has connected and reported at
    /// least one GPU context (`Request::Measured`), or returns `false` if the server stopped or
    /// `timeout` elapsed first.
    pub fn wait_transfer_ready(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let (lock, cv) = &self.transfer_ready;
        let mut state = service::lock(lock);
        while !state.ready && !state.stopped {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return false;
            }
            let (next, _) = service::wait_timeout(cv, state, remaining);
            state = next;
        }
        state.ready
    }

    /// Asks the server to stop.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.note_stopped();
        self.notify();
    }

    /// Suppresses future restarts of exited children (such as the Transfer Server) while keeping
    /// the storage server itself serving until [`Self::stop`] is called.
    pub fn suppress_child_restarts(&self) {
        self.suppress_child_restarts.store(true, Ordering::Release);
        self.notify();
    }

    /// Asks the server to switch over to the successor process `switchover` names
    /// ([`crate::server::Switchover`]).
    pub fn switch_to(&self, switchover: crate::server::Switchover) {
        *service::lock(&self.switchover) = Some(switchover);
        self.notify();
    }

    /// Tells the server that the update that started its process committed: from then on it
    /// writes the buffer pools' images in this build's newest format and agrees on the newest
    /// versions of its protocol and its pools' interface with every connection and session, which
    /// a build before it may not read or speak. The receiver is told once the loop took it, before
    /// it reads another hello; a server whose thread ended tells nothing: the sender drops.
    pub fn commit(&self) -> std::sync::mpsc::Receiver<()> {
        let (told, taken) = std::sync::mpsc::channel();
        *service::lock(&self.commit) = Some(told);
        self.notify();
        taken
    }

    /// Asks the server, a switchover's successor, to re-bind every client and peer whose process
    /// is `predecessor` to this process, once the predecessor ended.
    pub fn rebind(&self, predecessor: i32) {
        *service::lock(&self.rebind) = Some(predecessor);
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
