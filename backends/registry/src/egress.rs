//! The connections every host lends its packages (`hlse::base::connect`,
//! `connection_write`, `connection_read`, `connection_close`, `listen`, `listener_accept`,
//! `listener_close`): an `Io` service whose `connect` lends the calling instance a handle of the
//! connection it dialed, and whose `listen` lends a handle of a listener whose `accept` lends a
//! handle of each connection it takes, each until the instance ends ([`Term::Mount`]).
//!
//! The base dials and listens on nothing itself: a host's [`Egress`] carries each call to the daemon that holds
//! the deployment's connections (the engine's process link) and waits for its answer. Every call
//! is charged to the calling instance ([`HostObject::charged`]): the time a call waits for
//! the daemon counts against the deadline of the base's call into the instance, and each wait is
//! bounded by what that deadline leaves ([`remaining`]), so a package that dials an unreachable
//! peer traps at its deadline as one that loops would.

use std::cell::Cell;
use std::sync::Arc;
use std::time::Duration;

use hlse::interface::Interface;
use hlse::objects::Io;
use hlse_core::{Access, Extent, Handle, Handles, Term};

use crate::objects::{HostObject, ObjectEntry, decode_borrowed, ok_reply, reply};

/// How long a call waits for the daemon when the calling instance runs under no deadline
/// (`Budget::deadline_ms == 0`): the daemon's own dial bound with room for its answer.
const UNBOUNDED_WAIT: Duration = Duration::from_secs(30);

thread_local! {
    /// What the deadline of the base's call into the instance whose code runs on this thread
    /// leaves, as the instance's last entry into the base stated it; `None` under no deadline.
    static REMAINING: Cell<Option<Duration>> = const { Cell::new(None) };
}

/// RAII guard restoring the thread-local remaining deadline on scope exit (including unwinds).
pub(crate) struct RemainingGuard {
    previous: Option<Duration>,
}

impl Drop for RemainingGuard {
    fn drop(&mut self) {
        REMAINING.set(self.previous);
    }
}

/// Sets what the running call's deadline leaves for the duration of the returned guard.
pub(crate) fn with_remaining(remaining: Option<Duration>) -> RemainingGuard {
    let previous = REMAINING.replace(remaining);
    RemainingGuard { previous }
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
    /// Listens on `address` and returns the daemon's identity of the listener.
    fn listen(&self, address: &str, timeout: Duration) -> Result<u64, String>;
    /// Takes one connection waiting on `listener`, without waiting for one: its identity, or
    /// `None` when none waits.
    fn accept(&self, listener: u64, timeout: Duration) -> Result<Option<u64>, String>;
    /// Releases this host's hold of `listener`. A zero `timeout` asks without waiting for the
    /// answer.
    fn unlisten(&self, listener: u64, timeout: Duration) -> Result<(), String>;
}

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

    fn listen(&self, address: &str, _timeout: Duration) -> Result<u64, String> {
        Err(format!("this host listens on no address: {address}"))
    }

    fn accept(&self, listener: u64, _timeout: Duration) -> Result<Option<u64>, String> {
        Err(format!("listener {listener} is no listener of this host"))
    }

    fn unlisten(&self, listener: u64, _timeout: Duration) -> Result<(), String> {
        Err(format!("listener {listener} is no listener of this host"))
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

/// One listener an instance listens on, under its handle: the instance's end releases it when
/// the package did not, so no listener outlives the instance that listens on it.
struct Listening {
    listener: u64,
    egress: Arc<dyn Egress>,
    open: bool,
}

impl Drop for Listening {
    fn drop(&mut self) {
        if self.open {
            let _ = self.egress.unlisten(self.listener, Duration::ZERO);
        }
    }
}

/// Lends the calling instance `entry` under a handle of the `Io` interface, until the
/// instance ends.
fn lend(handles: &mut Handles<ObjectEntry>, entry: ObjectEntry) -> hlse::Result<Vec<u8>> {
    let lent = handles
        .lend(
            <dyn Io as Interface>::NAME,
            entry,
            Extent::whole(),
            Access::Write,
            Term::Mount,
        )
        .map_err(|fault| hlse::Error::new(fault.to_string()))?;
    ok_reply(&lent)
}

/// The `Io` service and the connection and listener handles it lends, carried by the host's
/// [`Egress`].
pub(crate) struct IoBackend(pub(crate) Arc<dyn Egress>);

/// The error a package's call returns.
fn refused(reason: String) -> hlse::Error {
    hlse::Error::new(reason)
}

impl HostObject for IoBackend {
    fn interface(&self) -> &'static str {
        <dyn Io as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn Io as Interface>::ACCESS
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
    ) -> hlse::Result<Vec<u8>> {
        // connect(&mut self, address: &str) -> Result<u32>, on the service's handle.
        if method == 0 {
            let is_service = matches!(
                handles.check(handle, self.interface(), Access::Write),
                Ok(ObjectEntry::Service(_))
            );
            if !is_service {
                return Err(hlse::Error::new(format!(
                    "handle {handle} names no Io service for connect"
                )));
            }
            let (address,): (&str,) = decode_borrowed(input)?;
            let connection = self.0.dial(address, remaining()).map_err(refused)?;
            let dialed = Dialed {
                connection,
                egress: Arc::clone(&self.0),
                open: true,
            };
            return lend(handles, ObjectEntry::Payload(Box::new(dialed)));
        }
        // listen(&mut self, address: &str) -> Result<u32>, on the service's handle.
        if method == 4 {
            let is_service = matches!(
                handles.check(handle, self.interface(), Access::Write),
                Ok(ObjectEntry::Service(_))
            );
            if !is_service {
                return Err(hlse::Error::new(format!(
                    "handle {handle} names no Io service for listen"
                )));
            }
            let (address,): (&str,) = decode_borrowed(input)?;
            let listener = self.0.listen(address, remaining()).map_err(refused)?;
            let listening = Listening {
                listener,
                egress: Arc::clone(&self.0),
                open: true,
            };
            return lend(handles, ObjectEntry::Payload(Box::new(listening)));
        }

        // A listener's handle: `accept` lends each connection it takes as a dialed one, and
        // `close` releases the listener and frees its handle slot.
        if let Some(listening) = handles
            .check_mut(handle, self.interface(), Access::Write)
            .ok()
            .and_then(ObjectEntry::downcast_mut::<Listening>)
        {
            let listener = listening.listener;
            return match method {
                // accept(&mut self) -> Result<Option<u32>>
                5 => {
                    let Some(connection) = self.0.accept(listener, remaining()).map_err(refused)?
                    else {
                        return ok_reply(&None::<u32>);
                    };
                    let accepted = Dialed {
                        connection,
                        egress: Arc::clone(&self.0),
                        open: true,
                    };
                    let lent = handles
                        .lend(
                            self.interface(),
                            ObjectEntry::Payload(Box::new(accepted)),
                            Extent::whole(),
                            Access::Write,
                            Term::Mount,
                        )
                        .map_err(|fault| hlse::Error::new(fault.to_string()))?;
                    ok_reply(&Some(lent))
                }
                // close(&mut self) -> Result<()>
                3 => {
                    let result = self.0.unlisten(listener, remaining());
                    if result.is_ok() {
                        listening.open = false;
                        let _ = handles.take(handle, self.interface());
                    }
                    reply(result)
                }
                other => Err(hlse::Error::new(format!(
                    "handle {handle} names a listener, which method {other} does not take"
                ))),
            };
        }

        let dialed = handles
            .check_mut(handle, self.interface(), Access::Write)
            .ok()
            .and_then(ObjectEntry::downcast_mut::<Dialed>)
            .ok_or_else(|| hlse::Error::new(format!("handle {handle} names no connection")))?;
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
                let result = self.0.hangup(connection, remaining());
                if result.is_ok() {
                    dialed.open = false;
                    let _ = handles.take(handle, self.interface());
                }
                reply(result)
            }
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}
