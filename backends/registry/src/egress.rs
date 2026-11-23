//! The outbound connections every host lends its packages (`evoserve::base::connect`,
//! `connection_write`, `connection_read`, `connection_close`): a `Connection` service whose
//! `connect` lends the calling instance a handle of the connection it dialed, until the instance
//! ends ([`Term::Mount`]).
//!
//! The base dials nothing itself: a host's [`Egress`] carries each call to the daemon that holds
//! the deployment's connections (the engine's process link) and waits for its answer. Every call
//! is charged to the calling instance ([`InterfaceBackend::charged`]): the time a call waits for
//! the daemon counts against the deadline of the base's call into the instance, and each wait is
//! bounded by what that deadline leaves ([`remaining`]), so a package that dials an unreachable
//! peer traps at its deadline as one that loops would.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use evoserve::interface::Interface;
use evoserve::objects::ConnectionObject;
use evoserve_core::{Access, Extent, Handle, Handles, Term};

use crate::objects::{InterfaceBackend, ObjectEntry, decode_borrowed, ok_reply, reply};

/// How long a call waits for the daemon when the calling instance runs under no deadline
/// (`Budget::deadline_ms == 0`): the daemon's own dial bound with room for its answer.
const UNBOUNDED_WAIT: Duration = Duration::from_secs(30);

thread_local! {
    /// What the deadline of the base's call into the instance whose code runs on this thread
    /// leaves, as the instance's last entry into the base stated it; `None` under no deadline.
    static REMAINING: Cell<Option<Duration>> = const { Cell::new(None) };
}

/// States what the running call's deadline leaves, before the base dispatches a call of the
/// instance (`instance.rs`'s `evoserve_call` import).
pub(crate) fn set_remaining(remaining: Option<Duration>) {
    REMAINING.set(remaining);
}

/// How long a call of the running instance may wait: what its deadline leaves, or
/// [`UNBOUNDED_WAIT`] under none.
pub(crate) fn remaining() -> Duration {
    REMAINING.get().unwrap_or(UNBOUNDED_WAIT)
}

/// What carries a host's outbound connection calls to the daemon that holds the connections.
/// Each call waits at most `timeout` for the daemon's answer; an error is the daemon's refusal or
/// the reason no answer came, which the package's call returns.
pub trait Egress: Send + Sync + 'static {
    /// Dials `address`, an entry of the deployment's `server_config.egress`, and returns the
    /// daemon's identity of the connection.
    fn dial(&self, address: &str, timeout: Duration) -> Result<u64, String>;
    /// Queues `bytes` after every byte sent before on `connection`.
    fn send(&self, connection: u64, bytes: &[u8], timeout: Duration) -> Result<(), String>;
    /// Reads up to `max_bytes` of what `connection` received and was not read; empty when none
    /// waits.
    fn receive(
        &self,
        connection: u64,
        max_bytes: u32,
        timeout: Duration,
    ) -> Result<Vec<u8>, String>;
    /// Closes `connection` once the bytes sent before are written. A zero `timeout` asks without
    /// waiting for the answer.
    fn hangup(&self, connection: u64, timeout: Duration) -> Result<(), String>;
}

// NAME-PENDING: `Unreachable`.
/// The egress of a host no daemon link serves (a worker process, a host run only to read what a
/// module registers, a test): every dial fails, stating so.
pub struct Unreachable;

impl Egress for Unreachable {
    fn dial(&self, address: &str, _timeout: Duration) -> Result<u64, String> {
        Err(format!(
            "this host dials no outbound connection: {address} is unreachable from it"
        ))
    }

    fn send(&self, connection: u64, _bytes: &[u8], _timeout: Duration) -> Result<(), String> {
        Err(format!(
            "connection {connection} is no connection of this host"
        ))
    }

    fn receive(&self, connection: u64, _: u32, _: Duration) -> Result<Vec<u8>, String> {
        Err(format!(
            "connection {connection} is no connection of this host"
        ))
    }

    fn hangup(&self, connection: u64, _timeout: Duration) -> Result<(), String> {
        Err(format!(
            "connection {connection} is no connection of this host"
        ))
    }
}

/// One connection an instance dialed, under its handle: the instance's end hangs it up when the
/// package did not, so no connection outlives the instance that dialed it.
struct Dialed {
    connection: u64,
    egress: Arc<dyn Egress>,
    open: bool,
}

impl Drop for Dialed {
    fn drop(&mut self) {
        if self.open {
            let _ = self.egress.hangup(self.connection, Duration::ZERO);
        }
    }
}

/// The `Connection` service and the connection handles its `connect` lends, carried by the
/// host's [`Egress`].
pub(crate) struct ConnectionBackend(pub(crate) Arc<dyn Egress>);

/// The error a package's call returns.
fn refused(reason: String) -> evoserve::Error {
    evoserve::Error::new(reason)
}

impl InterfaceBackend for ConnectionBackend {
    fn interface(&self) -> &'static str {
        <dyn ConnectionObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn ConnectionObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn charged(&self) -> bool {
        true
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        // connect(&mut self, address: &str) -> Result<u32>, on the service's handle.
        if method == 0 {
            let (address,): (&str,) = decode_borrowed(input)?;
            let connection = self.0.dial(address, remaining()).map_err(refused)?;
            let dialed = Dialed {
                connection,
                egress: Arc::clone(&self.0),
                open: true,
            };
            let lent = handles
                .lend(
                    self.interface(),
                    ObjectEntry::Payload(Box::new(dialed)),
                    Extent::whole(),
                    Access::Write,
                    Term::Mount,
                )
                .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
            return ok_reply(&lent);
        }

        let dialed = handles
            .check_mut(handle, self.interface(), Access::Write)
            .ok()
            .and_then(ObjectEntry::downcast_mut::<Dialed>)
            .ok_or_else(|| evoserve::Error::new(format!("handle {handle} names no connection")))?;
        let connection = dialed.connection;
        // A refusal is the package's error, as the method's `Result` states it.
        match method {
            // write(&mut self, bytes: &[u8]) -> Result<()>
            1 => {
                let (bytes,): (&[u8],) = decode_borrowed(input)?;
                reply(self.0.send(connection, bytes, remaining()))
            }
            // read(&mut self, max_bytes: u32) -> Result<Vec<u8>>
            2 => {
                let (max_bytes,): (u32,) = decode_borrowed(input)?;
                reply(self.0.receive(connection, max_bytes, remaining()))
            }
            // close(&mut self) -> Result<()>
            3 => {
                dialed.open = false;
                reply(self.0.hangup(connection, remaining()))
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}
