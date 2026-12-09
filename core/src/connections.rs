//! The `Connections` core state machine.
//!
//! `Connections` lives in the state-holding daemon: it tracks listening sockets, accepted and
//! dialed connections, shared-memory receive/send buffers and committed byte offsets, daemon
//! in-place `exec` handovers, and engine generations across engine loss/restart. It knows no
//! protocol and opens no socket or file descriptor; the OS backend turns socket readiness into
//! [`Input`]s and performs the [`Output`]s this machine produces.
//!
//! Safety properties proved in place with Verus and aligned 1-to-1 with `Connections.tla`
//! (`ConnectionsSafety.tla`, `ConnectionsInductive.tla`):
//!
//! - **C1 (inbound order, exactly once):** bytes read on a connection are delivered to
//!   `Handler::accept` in exact order (`delivered[c] == rx_buf[c][..rx_off[c]]`). Stale commits
//!   from a lost engine generation or mismatched offset are refused with [`Output::Fault`] and
//!   never advance `rx_off`.
//! - **C2 (outbound order, exactly once or closed):** bytes returned by `Handler::respond` are
//!   written to the OS socket in exact order (`written[c] == tx_buf[c][..tx_off[c]]`). A write
//!   error while unwritten bytes remain closes the connection instead of silently dropping bytes.
//! - **C3 (survival across daemon `exec` and engine loss):** neither daemon `exec`
//!   (`DaemonExecStart`, then `DaemonExecFinish` in the next image or `DaemonExecCancel` in this
//!   one when the exec does not replace it) nor engine loss (`LoseEngine`/`RestartEngine`) drops
//!   listeners, open connections, or received/queued bytes. The image that goes on with the
//!   machine after a handover (either one) is asked to write every queued byte from the offset
//!   the machine committed, and [`Connections::restore`] reproduces in the next image every
//!   listener, live connection with its offsets and buffered bytes, closed connection identity,
//!   and counter [`Connections::snapshot`] handed over.
//! - **C4 (no taken or dialed connection outside the handover):** the OS backend takes a
//!   connection from a listener's backlog only under a take the machine granted (`Take`), which
//!   the connection's `Accept` or an `Untake` settles, and dials an address only under a dial the
//!   machine asked for (`Connect`), which the dialed connection's `Establish` or the dial's
//!   `DialFailed` settles; an exec's first transition stops the intake (`StopIntake`), after
//!   which no take or dial is granted, and `DaemonExecStart` holds only once the intake is
//!   stopped and no take or dial is outstanding. So every connection the kernel handed this
//!   image, accepted or dialed, is a connection of the handover's snapshot, a failed dial is a
//!   stated outcome rather than a slot without a socket, and every later client waits in the
//!   backlog of the listener the next image inherits
//!   (`execing ==> !intake_open && taking == 0 && dialing == 0`).
//! - **C5 (each unread byte handed once per frame):** a handler that answers `NeedMore` keeps
//!   the bytes it peeked ([`Connections::peek_off`], as Linux `SO_PEEK_OFF`), and the next
//!   [`Call`] offers more bytes than it peeked and hands only the segment past them
//!   ([`Call::peek_off`], [`Call::bytes`]). The frame a handler holds is exactly the connection's
//!   unread bytes from `rx_off` (no byte handed twice, none skipped), the machine counts as
//!   peeked no byte the handler does not hold (a commit, a close, the engine's loss and a
//!   restore end the peek), and every call hands at least one new byte
//!   (`spec_c5_peeked_prefix`, `spec_c5_new_bytes`). A request that arrives in many reads far
//!   smaller than its frame is therefore copied out of the machine once in all, not once a read.
//!
//! # Only the machine permits a connection's effects
//!
//! Every effect on a connection leaves the machine as an output only it constructs (its fields
//! are private and it has no public constructor) and that is not `Clone`: a take from a backlog
//! ([`Grant`]), serving an accepted socket ([`Accepted`]), a dial ([`Dial`]) and serving the
//! socket it established ([`Established`]), handing bytes to a handler
//! ([`Call`]), acting on committed request bytes ([`Delivered`]), writing bytes ([`Write`]),
//! closing ([`Close`]) and handing the machine to the next image ([`Handover`]). Every input that
//! answers one is made by consuming it ([`Grant::accepted`], [`Dial::established`],
//! [`Dial::failed`], [`Call::commit`], [`Write::wrote`],
//! [`Handover::failed`], ...), so the OS backend cannot act on a commit the machine refused,
//! report a write it was not handed, or report one twice. The machine still checks each response
//! (a recorded trace may replay one out of order) and refuses, counts
//! ([`Connections::refusals`]) and ignores what answers nothing it asked for.
//!
//! A backend that writes bytes the machine did not hand it does not compile:
//!
//! ```compile_fail,E0451
//! use hlse_core::connections::Write;
//! let forged = Write { connection: 1, offset: 0, bytes: b"forged".to_vec() };
//! ```
//!
//! Nor does one that reports a write it was not handed:
//!
//! ```compile_fail,E0451
//! use hlse_core::connections::{Input, Written};
//! let reported = Input::Written(Written { connection: 1, offset: 0, count: 6 });
//! ```
//!
//! Nor one that acts on request bytes the machine did not commit:
//!
//! ```compile_fail,E0451
//! use hlse_core::connections::Delivered;
//! let committed = Delivered { connection: 1, offset: 0, bytes: Vec::new() };
//! ```
//!
//! Nor one that writes a handed write twice:
//!
//! ```compile_fail,E0382
//! use hlse_core::Machine;
//! use hlse_core::connections::{Connections, Input, Output, Write};
//!
//! fn send(_: Write) {}
//!
//! let mut machine = Connections::new([0]);
//! machine.take(Input::Connect { address: "peer:80".to_owned() });
//! if let Some(Output::Connect(dial)) = machine.next() {
//!     machine.take(dial.established(1));
//! }
//! machine.take(Input::Respond { connection: 1, generation: 0, bytes: b"hi".to_vec() });
//! while let Some(output) = machine.next() {
//!     if let Output::Write(write) = output {
//!         send(write);
//!         send(write);
//!     }
//! }
//! ```
//!
//! What the types allow, the same calls in their right order, through the one loop that joins a
//! machine and its backend ([`crate::machine::run`]):
//!
//! ```
//! use std::collections::VecDeque;
//! use hlse_core::connections::{ConnState, Connections, Input, Output};
//! use hlse_core::machine::{Backend, run};
//!
//! /// A backend over one client: it takes the client's connection, reads its request, answers
//! /// the handler's call by consuming the whole request, responds, and reports each write.
//! struct Socket {
//!     events: VecDeque<Input>,
//!     sent: Vec<u8>,
//! }
//!
//! impl Backend<Connections> for Socket {
//!     fn perform(&mut self, output: Output) {
//!         match output {
//!             Output::Grant(grant) => self.events.push_back(grant.accepted(1)),
//!             Output::Accepted(accepted) => {
//!                 let connection = accepted.connection();
//!                 self.events.push_back(Input::Read { connection, bytes: b"ping".to_vec() });
//!                 self.events.push_back(Input::AcceptStart { connection, len: 4 });
//!             }
//!             // The handler's answer; a real backend calls `Handler::accept` in the engine.
//!             Output::Call(call) => {
//!                 let consumed = call.bytes().len();
//!                 self.events.push_back(call.commit(consumed));
//!             }
//!             Output::Delivered(delivered) => self.events.push_back(Input::Respond {
//!                 connection: delivered.connection(),
//!                 generation: 0,
//!                 bytes: b"pong".to_vec(),
//!             }),
//!             // The socket writes the bytes; their report consumes the write.
//!             Output::Write(write) => {
//!                 self.sent.extend_from_slice(write.bytes());
//!                 let count = write.bytes().len();
//!                 let (written, rest) = write.wrote(count);
//!                 assert!(rest.is_none());
//!                 self.events.push_back(written);
//!             }
//!             Output::Flushed { connection, .. } => {
//!                 self.events.push_back(Input::Close { connection });
//!             }
//!             Output::Fault(fault) => panic!("{fault}"),
//!             _ => {}
//!         }
//!     }
//!
//!     fn wait(&mut self) -> Option<Input> {
//!         self.events.pop_front()
//!     }
//! }
//!
//! let mut machine = Connections::new([0]);
//! let mut socket = Socket {
//!     events: VecDeque::from([Input::Take { listener: 0 }]),
//!     sent: Vec::new(),
//! };
//! run(&mut machine, &mut socket);
//!
//! assert_eq!(socket.sent, b"pong");
//! assert_eq!(machine.state(1), ConnState::Closed);
//! assert_eq!(machine.refusals(), 0);
//! ```

use std::collections::BTreeSet;
use std::fmt;

use vstd::prelude::*;

use crate::collections::{FifoQueue, vec_replace};
use crate::machine::Machine;

mod actions;
mod handlers;
mod handoff;
mod observers;
mod ranges;
#[cfg(verus_keep_ghost)]
mod safety;
mod sorted;

pub use handoff::HandoffSnapshot;
// Globs: the specification items are erased outside Verus.
use ranges::*;
#[cfg(verus_keep_ghost)]
pub use safety::*;
use sorted::*;

verus! {

/// A listening socket identifier owned by the daemon.
pub type ListenerId = u32;

/// A connection slot identifier owned by the daemon.
pub type ConnId = u64;

/// Monotonic generation number of the connected engine process.
pub type EngineGen = u64;

/// Lifecycle state of one connection slot (`ConnStates` in `Connections.tla`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub enum ConnState {
    Unused,
    Open,
    Closed,
}

/// An in-flight `Handler::accept` call executing in the engine (`FlightRecs` in `Connections.tla`).
///
/// The call offers the handler the `len` unread bytes from `off`, of which it already peeked the
/// first `peek_off` in earlier calls that answered `NeedMore` (`peekOff[c]` in
/// `Connections.tla`): the call hands only the segment `off + peek_off .. off + len`.
///
/// The machine also keeps, under the same table, what a handler peeked between calls: once a
/// call answers `NeedMore` its entry stays with `peek_off == len` and is no call in flight
/// ([`Connections::accept_flight`] reports only entries with `peek_off < len`). Engine loss, a
/// commit and a close end the peek with the entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AcceptFlight {
    /// Engine generation that started this `Handler::accept` call.
    pub generation: EngineGen,
    /// Offset in `rx_buf` at which this call began reading.
    pub off: usize,
    /// Unread bytes from `off` the handler already peeked when the call began (Linux
    /// `SO_PEEK_OFF`): at most `len`, and below it while the call is in flight.
    pub peek_off: usize,
    /// Number of bytes offered to `Handler::accept`.
    pub len: usize,
}

/// Faults emitted when an input violates a precondition of `Connections` without mutating state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConnectionFault {
    /// Operation is disallowed while the daemon is mid-`exec` handover.
    ExecInProgress,
    /// `Accept` referenced a listener that does not exist.
    UnknownListener(ListenerId),
    /// `Accept` or `Connect` targeted a connection slot that is already open or closed.
    ConnectionAlreadyUsed(ConnId),
    /// Operation targeted a connection that is not currently open.
    ConnectionNotOpen(ConnId),
    /// Engine-side operation arrived while no engine is alive.
    EngineNotAlive,
    /// `AcceptStart` requested while an accept call is already in flight on this connection,
    /// or `DaemonExecStart` requested while an accept call on this connection has not settled.
    AcceptAlreadyInFlight(ConnId),
    /// `AcceptStart` offered no byte the handler has not peeked (zero bytes, or no more than its
    /// peek offset), or `AcceptCommit` consumed zero bytes.
    EmptyAccept(ConnId),
    /// `AcceptNeedMore` or `AcceptCommit` arrived with no accept call in flight.
    NoAcceptInFlight(ConnId),
    /// Engine message carried a stale or mismatched generation.
    StaleGeneration {
        connection: ConnId,
        expected: EngineGen,
        found: EngineGen,
    },
    /// `AcceptCommit` offset did not match the daemon's committed `rx_off`.
    AcceptOffsetMismatch {
        connection: ConnId,
        expected: usize,
        found: usize,
    },
    /// `AcceptStart` or `AcceptCommit` exceeded the received bytes in `rx_buf`.
    AcceptExceedsBuffer {
        connection: ConnId,
        requested: usize,
        available: usize,
    },
    /// `Written` reported more bytes than remain unwritten in `tx_buf`.
    WriteExceedsBuffer {
        connection: ConnId,
        requested: usize,
        available: usize,
    },
    /// `Written` answered a write at another offset than the committed `tx_off`.
    WriteOffsetMismatch {
        connection: ConnId,
        expected: usize,
        found: usize,
    },
    /// `WriteError` reported when no unwritten bytes were pending.
    NothingPendingToWrite(ConnId),
    /// `DaemonExecStart` while already execing.
    AlreadyExecing,
    /// `DaemonExecFinish`, `DaemonExecCancel`, or `snapshot` while not execing (or with a
    /// mismatched `exec_count`).
    NotExecing,
    /// `Take` while the intake is stopped for an exec.
    IntakeStopped,
    /// `Accept` of a connection no granted take covers.
    NotTaken(ListenerId),
    /// `Untake` with no take outstanding.
    NoTake,
    /// `Take` past the takes the machine counts.
    TooManyTakes,
    /// `DaemonExecStart` while the intake is open or a take or a dial is outstanding.
    IntakeOpen,
    /// `Establish` or `DialFailed` with no dial outstanding.
    NoDial,
    /// `Connect` past the dials the machine counts.
    TooManyDials,
    /// `RestartEngine` while engine is already alive.
    EngineAlreadyAlive,
    /// `Connections::restore` rejected a malformed or invariant-violating [`HandoffSnapshot`].
    CorruptSnapshot(&'static str),
}

/// Every input that drives [`Connections`], matching the actions of `Connections.tla`.
///
/// An input that answers an output is made only by consuming that output: a take's settlement by
/// [`Grant::accepted`] or [`Grant::untaken`], a handler call's result by [`Call::need_more`] or
/// [`Call::commit`], a socket write's progress by [`Write::wrote`] or [`Write::failed`], a failed
/// exec by [`Handover::failed`], and the next image's adoption by [`Resumed::finished`]. The
/// other inputs are what the OS backend and the engine observe (bytes read, a peer that closed,
/// response bytes a handler returned, an engine that was lost or attached) and what the daemon
/// asks (a take, an accept call, an exec), each checked against the machine's state.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub enum Input {
    /// The OS backend asks to take one connection from listener `l`'s backlog (`Take(l)`): it
    /// takes it only once the machine answers with a [`Grant`], which settles with the
    /// connection's `Accept` or with `Untake` when it took none.
    Take { listener: ListenerId },
    /// A granted take that took no connection (`Untake(l)`), from [`Grant::untaken`].
    Untake(Untaken),
    /// The exec's first transition (`StopIntake`): no take is granted from here on, so a client
    /// that connects waits in its listener's backlog.
    StopIntake,
    /// An exec that did not happen gives the listeners back to this image (`ResumeIntake`).
    ResumeIntake,
    /// OS listener accepted an inbound connection under a granted take (`Accept(l, c)`), from
    /// [`Grant::accepted`].
    Accept(Accepting),
    /// A package asks to dial `address`, which the daemon's egress allowlist admitted
    /// (`Connect`): the OS backend dials only once the machine answers with a [`Dial`], which
    /// settles with the dialed connection's `Establish` or the dial's `DialFailed`.
    Connect {
        address: String,
    },
    /// A dial reached its peer: the dialed connection opens under an identity the OS backend
    /// never used (`Establish(c)`), from [`Dial::established`].
    Establish(Establishing),
    /// A dial failed: refused, unreachable or timed out (`DialFailed`), from [`Dial::failed`].
    /// No connection opens.
    DialFailed(DialFailure),
    /// OS socket delivered inbound bytes into the daemon's receive buffer (`SocketRead(c, b)`).
    Read {
        connection: ConnId,
        bytes: Vec<u8>,
    },
    /// Engine begins calling `Handler::accept` on the next `len` unread bytes (`AcceptStart(c, n)`):
    /// answered by a [`Call`] that hands over the bytes among them the handler has not peeked,
    /// so `len` must exceed the connection's peek offset ([`Connections::peek_off`]).
    AcceptStart {
        connection: ConnId,
        len: usize,
    },
    /// `Handler::accept` returned `Ok(None)` and needs more bytes (`AcceptNeedMore(c)`), from
    /// [`Call::need_more`].
    AcceptNeedMore(NeedMore),
    /// `Handler::accept` consumed bytes from the front of the call's slice (`AcceptCommit(c)`),
    /// from [`Call::commit`].
    AcceptCommit(Commit),
    /// Engine appends outbound bytes produced by `Handler::respond` to the daemon's send buffer
    /// (`HandlerRespond(c, b)`).
    Respond {
        connection: ConnId,
        generation: EngineGen,
        bytes: Vec<u8>,
    },
    /// OS socket wrote bytes from the front of a [`Write`] (`SocketWrite(c, k)`), from
    /// [`Write::wrote`].
    Written(Written),
    /// OS socket write of a [`Write`] failed (`WriteError(c)`), from [`Write::failed`].
    WriteError(WriteFailed),
    /// Connection closed by peer or handler (`CloseConn(c)`).
    Close {
        connection: ConnId,
    },
    /// Daemon begins in-place `exec` handover (`DaemonExecStart`): answered by a [`Handover`].
    DaemonExecStart,
    /// New daemon image finishes adopting preserved descriptors and buffers (`DaemonExecFinish`),
    /// from [`Resumed::finished`].
    DaemonExecFinish(Finishing),
    /// An exec whose handover began did not replace this image, which goes on with the machine
    /// it handed over (`DaemonExecCancel`), from [`Handover::failed`]; its intake stays stopped
    /// until `ResumeIntake`.
    DaemonExecCancel(Cancelled),
    /// Engine process crashed or disconnected (`LoseEngine`).
    LoseEngine,
    /// Replacement engine process attached (`RestartEngine`).
    RestartEngine,
}

/// A granted take's settlement without a connection; only [`Grant::untaken`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Untaken {
    listener: ListenerId,
}

/// A connection taken under a granted take; only [`Grant::accepted`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Accepting {
    listener: ListenerId,
    connection: ConnId,
}

/// A dialed connection that reached its peer; only [`Dial::established`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Establishing {
    connection: ConnId,
}

/// A dial that failed; only [`Dial::failed`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct DialFailure {
    address: String,
}

/// A handler call that needs more bytes; only [`Call::need_more`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct NeedMore {
    connection: ConnId,
    generation: EngineGen,
}

/// A handler call that consumed `consumed` bytes; only [`Call::commit`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Commit {
    connection: ConnId,
    generation: EngineGen,
    consumed: usize,
}

/// Bytes a socket wrote from a [`Write`]; only [`Write::wrote`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Written {
    connection: ConnId,
    offset: usize,
    count: usize,
}

/// A [`Write`] the socket failed; only [`Write::failed`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct WriteFailed {
    connection: ConnId,
}

/// The next image adopted a handover; only [`Resumed::finished`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Finishing {
    exec_count: u64,
}

/// A handover whose exec did not happen; only [`Handover::failed`] makes one.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(any(test, feature = "verification"), derive(Clone))]
pub struct Cancelled {
    exec_count: u64,
}

/// Every command or observation produced by [`Connections`].
///
/// An output that permits an effect is a value only the machine constructs (its fields are
/// private and it has no public constructor) and is not `Clone`: the OS backend takes a
/// connection only under a [`Grant`], serves a socket only for an [`Accepted`] connection,
/// dials only for a [`Dial`], serves a dialed socket only for an [`Established`] connection, hands bytes to a handler only from a [`Call`], acts on consumed
/// request bytes only for a [`Delivered`] commit, writes bytes only from a [`Write`], closes only
/// for a [`Close`], and hands the machine to a next image only under a [`Handover`]. Records
/// (`Flushed`, `ExecFinished`, `ExecCancelled`, `EngineLost`, `EngineRestarted`, `Fault`) permit
/// nothing.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub enum Output {
    /// A take from a listener's backlog the machine granted.
    Grant(Grant),
    /// A listener accepted `connection`: the OS backend serves its socket.
    Accepted(Accepted),
    /// Asks the OS backend to dial an address.
    Connect(Dial),
    /// A dial reached its peer as `connection`: the OS backend serves its socket.
    Established(Established),
    /// Hands the unread bytes of a connection to `Handler::accept`.
    Call(Call),
    /// C1 commit record: bytes at an offset were committed to `Handler::accept`, and what the
    /// handler decided for them may take effect.
    Delivered(Delivered),
    /// Asks the OS backend to write bytes (starting at an offset in `tx_buf`) to a connection.
    Write(Write),
    /// C2 flush record: `bytes` at `offset` were written out to the OS socket.
    Flushed {
        connection: ConnId,
        offset: usize,
        bytes: Vec<u8>,
    },
    /// Asks the OS backend to close a connection.
    Close(Close),
    /// Daemon entered `exec` handover: the machine may be handed to the next image.
    Handover(Handover),
    /// Daemon completed `exec` handover.
    ExecFinished {
        exec_count: u64,
    },
    /// The `exec` handover was cancelled: this image goes on with the machine.
    ExecCancelled {
        exec_count: u64,
    },
    /// Engine process was lost; in-flight accepts cleared, buffers preserved.
    EngineLost {
        loss_count: u64,
    },
    /// Replacement engine attached at generation `generation`.
    EngineRestarted {
        generation: EngineGen,
    },
    /// Input was refused without mutating state.
    Fault(ConnectionFault),
}

/// A take of one connection from a listener's backlog; settling it consumes it.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Grant {
    listener: ListenerId,
}

/// A connection the machine accepted, whose socket the OS backend serves.
#[derive(Debug, PartialEq, Eq)]
pub struct Accepted {
    listener: ListenerId,
    connection: ConnId,
}

/// A dial the machine asks of the OS backend; settling it consumes it.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Dial {
    address: String,
}

/// A dialed connection the machine opened, whose socket the OS backend serves.
#[derive(Debug, PartialEq, Eq)]
pub struct Established {
    connection: ConnId,
}

/// A `Handler::accept` call over a connection's unread bytes; answering it consumes it.
///
/// The call's frame is the connection's unread bytes from `offset` up to the call's length: the
/// first `peek_off` of them the handler peeked in earlier calls of its engine generation, which
/// answered `NeedMore`, and `bytes` is the segment that follows them, every byte of it new to
/// the handler. So a request that arrives in many small reads is copied once in all, not once a
/// read.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Call {
    connection: ConnId,
    generation: EngineGen,
    offset: usize,
    peek_off: usize,
    bytes: Vec<u8>,
}

/// Request bytes the machine committed to `Handler::accept`.
#[derive(Debug, PartialEq, Eq)]
pub struct Delivered {
    connection: ConnId,
    offset: usize,
    bytes: Vec<u8>,
}

/// Bytes the OS backend writes to a connection's socket; reporting progress consumes it.
///
/// Tracks an internal read cursor `pos` so repeated partial [`Write::wrote`] calls advance in
/// O(1) without reallocating or copying the unwritten tail.
#[must_use]
pub struct Write {
    connection: ConnId,
    offset: usize,
    pos: usize,
    bytes: Vec<u8>,
}

/// A connection the OS backend closes.
#[derive(Debug, PartialEq, Eq)]
pub struct Close {
    connection: ConnId,
}

/// The machine held for an exec's handover; reporting the exec's failure consumes it.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Handover {
    exec_count: u64,
}

/// A machine the next image restored from a handover ([`Connections::restore`]); reporting its
/// adoption consumes it.
#[must_use]
#[derive(Debug, PartialEq, Eq)]
pub struct Resumed {
    exec_count: u64,
}

// The specification views of the inputs and outputs whose fields only this module reaches: the
// public specifications name them through these, so they read the same everywhere.

impl Untaken {
    pub closed spec fn spec_listener(&self) -> ListenerId {
        self.listener
    }
}

impl Accepting {
    pub closed spec fn spec_listener(&self) -> ListenerId {
        self.listener
    }

    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }
}

impl Establishing {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }
}

impl NeedMore {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }

    pub closed spec fn spec_generation(&self) -> EngineGen {
        self.generation
    }
}

impl Commit {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }

    pub closed spec fn spec_generation(&self) -> EngineGen {
        self.generation
    }

    pub closed spec fn spec_consumed(&self) -> usize {
        self.consumed
    }
}

impl Written {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }

    pub closed spec fn spec_offset(&self) -> usize {
        self.offset
    }

    pub closed spec fn spec_count(&self) -> usize {
        self.count
    }
}

impl WriteFailed {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }
}

impl Finishing {
    pub closed spec fn spec_exec_count(&self) -> u64 {
        self.exec_count
    }
}

impl Cancelled {
    pub closed spec fn spec_exec_count(&self) -> u64 {
        self.exec_count
    }
}

impl Handover {
    pub closed spec fn spec_exec_count(&self) -> u64 {
        self.exec_count
    }
}

impl Write {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }

    pub closed spec fn spec_offset(&self) -> usize {
        (self.offset + self.pos) as usize
    }

    pub closed spec fn spec_bytes(&self) -> Seq<u8> {
        self.bytes@.subrange(self.pos as int, self.bytes@.len() as int)
    }
}

impl Output {
    pub closed spec fn spec_grant(listener: ListenerId) -> Output {
        Output::Grant(Grant { listener })
    }

    pub closed spec fn spec_accepted(listener: ListenerId, connection: ConnId) -> Output {
        Output::Accepted(Accepted { listener, connection })
    }

    pub closed spec fn spec_dial(address: String) -> Output {
        Output::Connect(Dial { address })
    }

    pub closed spec fn spec_established(connection: ConnId) -> Output {
        Output::Established(Established { connection })
    }

    pub closed spec fn spec_call(
        connection: ConnId,
        generation: EngineGen,
        offset: usize,
        peek_off: usize,
        bytes: Vec<u8>,
    ) -> Output {
        Output::Call(Call { connection, generation, offset, peek_off, bytes })
    }

    pub closed spec fn spec_delivered(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
        Output::Delivered(Delivered { connection, offset, bytes })
    }

    pub closed spec fn spec_write(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
        Output::Write(Write { connection, offset, pos: 0, bytes })
    }

    pub closed spec fn spec_close(connection: ConnId) -> Output {
        Output::Close(Close { connection })
    }

    pub closed spec fn spec_handover(exec_count: u64) -> Output {
        Output::Handover(Handover { exec_count })
    }
}

/// Per-connection daemon-held durable state for a live (`ConnState::Open`) connection.
///
/// `rx_buf` stores only unconsumed unread bytes starting at cumulative offset `rx_off`,
/// and `tx_buf` stores only unwritten pending bytes starting at cumulative offset `tx_off`.
/// Historical committed/flushed prefixes are drained from runtime memory on `AcceptCommit`
/// and `Written`, and are tracked purely in Verus `Ghost` state for C1–C3 proofs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct ConnectionRecord {
    pub state: ConnState,
    pub rx_buf: Vec<u8>,
    pub rx_off: usize,
    pub tx_buf: Vec<u8>,
    pub tx_off: usize,
}

impl Default for ConnectionRecord {
    fn default() -> Self {
        Self {
            state: ConnState::Unused,
            rx_buf: Vec::new(),
            rx_off: 0,
            tx_buf: Vec::new(),
            tx_off: 0,
        }
    }
}

/// Sorted, duplicate-free view of the daemon's active listeners (`Connections::listeners`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ListenerSet {
    items: Vec<ListenerId>,
}

impl ListenerSet {
    pub closed spec fn items_spec(&self) -> Seq<ListenerId> {
        self.items@
    }

    pub closed spec fn set_view(&self) -> Set<ListenerId> {
        self.items@.to_set()
    }

    pub fn len(&self) -> (res: usize)
        ensures
            res as nat == self.items_spec().len(),
    {
        self.items.len()
    }

    pub fn is_empty(&self) -> (res: bool)
        ensures
            res <==> self.items_spec().len() == 0,
    {
        self.items.is_empty()
    }

    pub fn as_slice(&self) -> (res: &[ListenerId])
        ensures
            res@ == self.items_spec(),
    {
        self.items.as_slice()
    }
}

/// Appends an owned byte vector into `dst` without byte-by-byte looping:
/// O(1) swap when `dst` is empty, otherwise `Vec::append` (`memcpy`).
fn append_vec(dst: &mut Vec<u8>, src: Vec<u8>)
    ensures
        final(dst)@ =~= old(dst)@ + src@,
{
    let mut src = src;
    if dst.is_empty() {
        core::mem::swap(dst, &mut src);
    } else {
        dst.append(&mut src);
    }
}

/// Appends `src` into `dst` via slice `extend_from_slice` (`memcpy`).
fn append_bytes(dst: &mut Vec<u8>, src: &[u8])
    ensures
        final(dst)@ =~= old(dst)@ + src@,
{
    dst.extend_from_slice(src);
    proof {
        assert(final(dst)@ =~= old(dst)@ + src@);
    }
}

/// Clones `src` into a freshly allocated `Vec<u8>` via a single allocation + `memcpy`.
fn clone_bytes(src: &[u8]) -> (res: Vec<u8>)
    ensures
        res@ =~= src@,
{
    let mut out: Vec<u8> = Vec::with_capacity(src.len());
    append_bytes(&mut out, src);
    out
}

/// Drains and returns the first `len` bytes from `buf` without byte-by-byte copying.
/// When `len == buf.len()` (full consume or full flush), `split_off` allocates nothing and
/// moves `buf` directly into the returned chunk in O(1), leaving `buf` empty with 0 capacity.
fn take_prefix(buf: &mut Vec<u8>, len: usize) -> (chunk: Vec<u8>)
    requires
        len <= old(buf)@.len(),
    ensures
        chunk@ =~= old(buf)@.subrange(0, len as int),
        final(buf)@ =~= old(buf)@.subrange(len as int, old(buf)@.len() as int),
{
    let mut tail = buf.split_off(len);
    core::mem::swap(buf, &mut tail);
    tail
}

/// Saturating `u64` increment.
pub open spec fn spec_sat_inc_u64(v: u64) -> u64 {
    if v < u64::MAX {
        (v + 1) as u64
    } else {
        u64::MAX
    }
}

/// Sequence prefix predicate (`IsPrefix` in `ConnectionsSafety.tla`).
pub open spec fn spec_is_prefix(s: Seq<u8>, t: Seq<u8>) -> bool {
    &&& s.len() <= t.len()
    &&& t.subrange(0, s.len() as int) == s
}

/// Helper: total lookup into a byte-stream map defaulting to `Seq::empty()`.
pub open spec fn spec_stream(m: Map<ConnId, Seq<u8>>, c: ConnId) -> Seq<u8> {
    if m.dom().contains(c) {
        m[c]
    } else {
        Seq::empty()
    }
}

/// Ghost-only history of one closed connection (`0` runtime bytes), preserving the full
/// `Connections.tla` specification view after the runtime entry is freed on close.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code))]
ghost struct GhostClosedRecord {
    rx_buf: Seq<u8>,
    rx_off: usize,
    tx_buf: Seq<u8>,
    tx_off: usize,
}

/// The `Connections` core state machine. It is not `Clone`: a copy would hold a copy of every
/// permit it queued.
pub struct Connections {
    listeners: Vec<ListenerId>,
    /// Live (`ConnState::Open`) connections only, sorted by `ConnId`.
    /// Each record's `rx_buf`/`tx_buf` retains only unconsumed/unwritten bytes.
    connections: Vec<(ConnId, ConnectionRecord)>,
    /// Coalesced inclusive ranges `[lo, hi]` of closed `ConnId`s (`0` payloads retained).
    /// Sequential closes coalesce into a single 16-byte range regardless of lifetime volume.
    closed_ranges: Vec<(ConnId, ConnId)>,
    execing: bool,
    exec_count: u64,
    /// Whether takes from the listeners' backlogs are granted (`Take`); stopped by an exec.
    intake_open: bool,
    /// Granted takes not yet settled by an `Accept` or an `Untake`.
    taking: u64,
    /// Dials asked (`Connect`) not yet settled by an `Establish` or a `DialFailed`.
    dialing: u64,

    engine_alive: bool,
    engine_gen: EngineGen,
    loss_count: u64,
    accept_flight: Vec<(ConnId, AcceptFlight)>,

    outputs: FifoQueue<Output>,
    /// Inputs refused without a state change, the responses that answer nothing the machine
    /// asked for among them.
    refused: u64,

    /// Ghost-only committed inbound prefixes for live connections (`0` runtime bytes).
    ghost_rx_delivered: Ghost<Map<ConnId, Seq<u8>>>,
    /// Ghost-only flushed outbound prefixes for live connections (`0` runtime bytes).
    ghost_tx_written: Ghost<Map<ConnId, Seq<u8>>>,
    /// Ghost-only closed connection history (`0` runtime bytes).
    ghost_closed: Ghost<Map<ConnId, GhostClosedRecord>>,
}

impl Connections {
    /// Active listener set (`listeners` in `Connections.tla`).
    pub closed spec fn spec_listeners(&self) -> Set<ListenerId> {
        self.listeners@.to_set()
    }

    /// Lifecycle state of `connection` (`cstate[c]` in `Connections.tla`).
    pub closed spec fn spec_cstate(&self, c: ConnId) -> ConnState {
        if entries_to_map(self.connections@).dom().contains(c) {
            ConnState::Open
        } else if ranges_contains(self.closed_ranges@, c) {
            ConnState::Closed
        } else {
            ConnState::Unused
        }
    }

    /// Cumulative receive history of `connection` (`rxBuf[c]` in `Connections.tla`).
    /// For live connections, concatenates ghost committed prefix with runtime unread `rx_buf`.
    pub closed spec fn spec_rx_buf(&self, c: ConnId) -> Seq<u8> {
        if entries_to_map(self.connections@).dom().contains(c) {
            spec_stream(self.ghost_rx_delivered@, c) + entries_to_map(self.connections@)[c].rx_buf@
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].rx_buf
        } else {
            Seq::empty()
        }
    }

    /// Committed `Handler::accept` offset (`rxOff[c]` in `Connections.tla`).
    pub closed spec fn spec_rx_off(&self, c: ConnId) -> usize {
        if entries_to_map(self.connections@).dom().contains(c) {
            entries_to_map(self.connections@)[c].rx_off
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].rx_off
        } else {
            0
        }
    }

    /// Bytes committed to `Handler::accept` (`rx_buf[..rx_off]`).
    pub open spec fn spec_delivered(&self, c: ConnId) -> Seq<u8> {
        self.spec_rx_buf(c).subrange(0, self.spec_rx_off(c) as int)
    }

    /// Cumulative send history of `connection` (`txBuf[c]` in `Connections.tla`).
    /// For live connections, concatenates ghost written prefix with runtime pending `tx_buf`.
    pub closed spec fn spec_tx_buf(&self, c: ConnId) -> Seq<u8> {
        if entries_to_map(self.connections@).dom().contains(c) {
            spec_stream(self.ghost_tx_written@, c) + entries_to_map(self.connections@)[c].tx_buf@
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].tx_buf
        } else {
            Seq::empty()
        }
    }

    /// Committed OS socket write offset (`txOff[c]` in `Connections.tla`).
    pub closed spec fn spec_tx_off(&self, c: ConnId) -> usize {
        if entries_to_map(self.connections@).dom().contains(c) {
            entries_to_map(self.connections@)[c].tx_off
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].tx_off
        } else {
            0
        }
    }

    /// Bytes written to the OS socket (`tx_buf[..tx_off]`).
    pub open spec fn spec_written(&self, c: ConnId) -> Seq<u8> {
        self.spec_tx_buf(c).subrange(0, self.spec_tx_off(c) as int)
    }

    pub closed spec fn spec_execing(&self) -> bool {
        self.execing
    }

    pub closed spec fn spec_exec_count(&self) -> u64 {
        self.exec_count
    }

    pub closed spec fn spec_intake_open(&self) -> bool {
        self.intake_open
    }

    pub closed spec fn spec_taking(&self) -> u64 {
        self.taking
    }

    /// Dials asked and not yet settled (`dialing` in `Connections.tla`).
    pub closed spec fn spec_dialing(&self) -> u64 {
        self.dialing
    }

    pub closed spec fn spec_engine_alive(&self) -> bool {
        self.engine_alive
    }

    pub closed spec fn spec_engine_gen(&self) -> EngineGen {
        self.engine_gen
    }

    pub closed spec fn spec_loss_count(&self) -> u64 {
        self.loss_count
    }

    pub closed spec fn spec_refusals(&self) -> u64 {
        self.refused
    }

    /// Active in-flight `Handler::accept` record (`acceptFlight[c]` in `Connections.tla`): an
    /// entry of the table whose handler has not yet peeked all its bytes.
    pub closed spec fn spec_flight(&self, c: ConnId) -> Option<AcceptFlight> {
        if entries_to_map(self.accept_flight@).dom().contains(c)
            && entries_to_map(self.accept_flight@)[c].peek_off < entries_to_map(self.accept_flight@)[c].len {
            Some(entries_to_map(self.accept_flight@)[c])
        } else {
            None
        }
    }

    /// Unread bytes of `c` the current engine generation's handler peeked in calls that
    /// answered `NeedMore` (`peekOff[c]` in `Connections.tla`); 0 without an entry.
    pub closed spec fn spec_peek_off(&self, c: ConnId) -> usize {
        if entries_to_map(self.accept_flight@).dom().contains(c) {
            entries_to_map(self.accept_flight@)[c].peek_off
        } else {
            0
        }
    }

    /// Queued outputs in FIFO order.
    pub closed spec fn spec_outputs(&self) -> Seq<Output> {
        self.outputs.view()
    }

    /// Number of currently live (`ConnState::Open`) connections held in runtime memory.
    pub closed spec fn spec_live_count(&self) -> nat {
        self.connections@.len()
    }

    /// Inductive invariant of [`Connections`] matching `IndInv` in `ConnectionsInductive.tla`:
    /// `TypeOK /\ C1_InboundOrder /\ C2_OutboundOrder /\ FlightInv`, plus bounded runtime
    /// representation invariants coupling live drained buffers and coalesced closed ranges
    /// with their ghost histories.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        // C4: while an exec hands the machine over, every connection taken was accepted, every
        // dial settled, and no accept call or peeked frame remains active.
        &&& (self.execing ==> (!self.intake_open && self.taking == 0 && self.dialing == 0
            && self.accept_flight@.len() == 0))
        &&& listeners_sorted(self.listeners@)
        &&& entries_sorted(self.connections@)
        &&& ranges_wf(self.closed_ranges@)
        &&& entries_sorted(self.accept_flight@)
        &&& forall|c: ConnId|
            !(entries_to_map(self.connections@).dom().contains(c)
                && #[trigger] ranges_contains(self.closed_ranges@, c))
        // A closed connection's ghost history, when its image kept one (one restored from a
        // handover has none: its bytes left the handed-over image with it).
        &&& forall|c: ConnId|
            self.ghost_closed@.dom().contains(c)
                ==> #[trigger] ranges_contains(self.closed_ranges@, c)
        &&& forall|c: ConnId| self.ghost_closed@.dom().contains(c) ==> {
            let g = #[trigger] self.ghost_closed@[c];
            (g.rx_off as int) <= g.rx_buf.len() && (g.tx_off as int) <= g.tx_buf.len()
        }
        &&& self.ghost_rx_delivered@.dom() =~= entries_to_map(self.connections@).dom()
        &&& self.ghost_tx_written@.dom() =~= entries_to_map(self.connections@).dom()
        &&& forall|i: int| 0 <= i < self.connections@.len() ==> {
            let cid = (#[trigger] self.connections@[i]).0;
            let r = self.connections@[i].1;
            &&& r.state == ConnState::Open
            &&& self.ghost_rx_delivered@.dom().contains(cid)
            &&& self.ghost_rx_delivered@[cid].len() == r.rx_off as int
            &&& self.ghost_tx_written@.dom().contains(cid)
            &&& self.ghost_tx_written@[cid].len() == r.tx_off as int
            &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
            &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
        }
        &&& forall|i: int| 0 <= i < self.accept_flight@.len() ==> {
            let cid = (#[trigger] self.accept_flight@[i]).0;
            let fl = self.accept_flight@[i].1;
            &&& self.engine_alive
            &&& entries_to_map(self.connections@).dom().contains(cid)
            &&& entries_to_map(self.connections@)[cid].state == ConnState::Open
            &&& fl.generation == self.engine_gen
            &&& fl.off == entries_to_map(self.connections@)[cid].rx_off
            &&& fl.len >= 1
            &&& fl.peek_off <= fl.len
            &&& (fl.len as int) <= entries_to_map(self.connections@)[cid].rx_buf@.len()
        }
    }

    pub(super) proof fn lemma_inv_c4(&self)
        requires
            self.spec_inv(),
        ensures
            self.spec_execing()
                ==> (!self.spec_intake_open()
                    && self.spec_taking() == 0
                    && self.spec_dialing() == 0
                    && forall|c: ConnId|
                        self.spec_flight(c).is_none() && self.spec_peek_off(c) == 0),
    {
        if self.execing {
            assert forall|c: ConnId| !entries_to_map(self.accept_flight@).dom().contains(c) by {
                lemma_entries_map_absent(self.accept_flight@, c);
            };
        }
    }

    /// Helper: daemon durable connection/buffer state of connection `c` is identical.
    pub open spec fn spec_conn_unchanged(pre: Connections, post: Connections, c: ConnId) -> bool {
        &&& post.spec_cstate(c) == pre.spec_cstate(c)
        &&& post.spec_rx_buf(c) == pre.spec_rx_buf(c)
        &&& post.spec_rx_off(c) == pre.spec_rx_off(c)
        &&& post.spec_tx_buf(c) == pre.spec_tx_buf(c)
        &&& post.spec_tx_off(c) == pre.spec_tx_off(c)
    }

    /// Helper: all daemon durable connection/buffer state and listeners are unchanged.
    pub open spec fn spec_durable_unchanged(pre: Connections, post: Connections) -> bool {
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& forall|c: ConnId| Self::spec_conn_unchanged(pre, post, c)
    }

    /// Helper: all engine state is unchanged.
    pub open spec fn spec_engine_unchanged(pre: Connections, post: Connections) -> bool {
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& forall|c: ConnId| post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
    }

    /// Helper: all state except output queue is unchanged.
    pub open spec fn spec_all_state_unchanged(pre: Connections, post: Connections) -> bool {
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
    }

    /// Helper: the listeners' intake and the dials outstanding are unchanged.
    pub open spec fn spec_intake_unchanged(pre: Connections, post: Connections) -> bool {
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_dialing() == pre.spec_dialing()
    }

    /// Initial state predicate (`Init` in `Connections.tla`).
    pub open spec fn spec_init(s: Connections, init_listeners: Set<ListenerId>) -> bool {
        &&& s.spec_listeners() == init_listeners
        &&& !s.spec_execing()
        &&& s.spec_exec_count() == 0
        &&& s.spec_intake_open()
        &&& s.spec_taking() == 0
        &&& s.spec_dialing() == 0
        &&& s.spec_engine_alive()
        &&& s.spec_engine_gen() == 0
        &&& s.spec_loss_count() == 0
        &&& s.spec_outputs() == Seq::empty()
        &&& forall|c: ConnId| {
            &&& s.spec_cstate(c) == ConnState::Unused
            &&& s.spec_rx_buf(c) == Seq::empty()
            &&& s.spec_rx_off(c) == 0
            &&& s.spec_tx_buf(c) == Seq::empty()
            &&& s.spec_tx_off(c) == 0
            &&& s.spec_flight(c).is_none()
            &&& s.spec_peek_off(c) == 0
        }
    }

    /// 1-to-1 `Next` relation of `Connections.tla` (plus stuttering on refused `Output::Fault`).
    pub closed spec fn spec_next(pre: Connections, post: Connections, input: Input) -> bool {
        Self::spec_stutter_fault(pre, post)
        || match input {
            Input::Take { listener } => Self::spec_take(pre, post, listener),
            Input::Untake(_) => Self::spec_untake(pre, post),
            Input::StopIntake => Self::spec_stop_intake(pre, post),
            Input::ResumeIntake => Self::spec_resume_intake(pre, post),
            Input::Accept(accepting) =>
                Self::spec_accept(pre, post, accepting.spec_listener(), accepting.spec_connection()),
            Input::Connect { address } => Self::spec_connect(pre, post, address),
            Input::Establish(establishing) =>
                Self::spec_establish(pre, post, establishing.spec_connection()),
            Input::DialFailed(_) => Self::spec_dial_failed(pre, post),
            Input::Read { connection, bytes } =>
                Self::spec_socket_read(pre, post, connection, bytes@),
            Input::AcceptStart { connection, len } =>
                Self::spec_accept_start(pre, post, connection, len),
            Input::AcceptNeedMore(answer) =>
                Self::spec_accept_need_more(
                    pre,
                    post,
                    answer.spec_connection(),
                    answer.spec_generation(),
                ),
            Input::AcceptCommit(commit) =>
                Self::spec_accept_commit(
                    pre,
                    post,
                    commit.spec_connection(),
                    commit.spec_generation(),
                    commit.spec_consumed(),
                ),
            Input::Respond { connection, generation, bytes } =>
                Self::spec_handler_respond(pre, post, connection, generation, bytes),
            Input::Written(written) =>
                Self::spec_socket_write(
                    pre,
                    post,
                    written.spec_connection(),
                    written.spec_offset(),
                    written.spec_count(),
                ),
            Input::WriteError(failed) =>
                Self::spec_write_error(pre, post, failed.spec_connection()),
            Input::Close { connection } =>
                Self::spec_close_conn(pre, post, connection),
            Input::DaemonExecStart =>
                Self::spec_daemon_exec_start(pre, post),
            Input::DaemonExecFinish(finishing) =>
                Self::spec_daemon_exec_finish(pre, post, finishing.spec_exec_count()),
            Input::DaemonExecCancel(cancelled) =>
                Self::spec_daemon_exec_cancel(pre, post, cancelled.spec_exec_count()),
            Input::LoseEngine =>
                Self::spec_lose_engine(pre, post),
            Input::RestartEngine =>
                Self::spec_restart_engine(pre, post),
        }
    }

    // -----------------------------------------------------------------------
    // Verified constructor
    // -----------------------------------------------------------------------

    /// Creates a new `Connections` machine from a list of listener IDs (`Init` in `Connections.tla`).
    pub fn from_listeners(listeners: Vec<ListenerId>) -> (res: Self)
        ensures
            res.inv(),
            Self::spec_init(res, listeners@.to_set()),
    {
        proof {
            reveal(ranges_wf);
        }
        let sorted = sort_listeners(listeners);
        let res = Self {
            listeners: sorted,
            connections: Vec::new(),
            closed_ranges: Vec::new(),
            execing: false,
            exec_count: 0,
            intake_open: true,
            taking: 0,
            dialing: 0,
            engine_alive: true,
            engine_gen: 0,
            loss_count: 0,
            accept_flight: Vec::new(),
            outputs: FifoQueue::new(),
            refused: 0,
            ghost_rx_delivered: Ghost(Map::empty()),
            ghost_tx_written: Ghost(Map::empty()),
            ghost_closed: Ghost(Map::empty()),
        };
        proof {
            assert forall|c: ConnId| !entries_to_map(res.connections@).dom().contains(c) by {
                lemma_entries_map_absent(res.connections@, c);
            };
            assert forall|c: ConnId| !#[trigger] ranges_contains(res.closed_ranges@, c) by {
                lemma_ranges_empty_absent(res.closed_ranges@, c);
            };
            assert forall|c: ConnId| !entries_to_map(res.accept_flight@).dom().contains(c) by {
                lemma_entries_map_absent(res.accept_flight@, c);
            };
            assert(res.ghost_rx_delivered@.dom() =~= entries_to_map(res.connections@).dom());
            assert(res.ghost_tx_written@.dom() =~= entries_to_map(res.connections@).dom());
        }
        res
    }
}

impl Machine for Connections {
    type Input = Input;
    type Output = Output;

    open spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_next(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::Take { listener } => self.handle_take(listener),
            Input::Untake(_) => self.handle_untake(),
            Input::StopIntake => self.handle_stop_intake(),
            Input::ResumeIntake => self.handle_resume_intake(),
            Input::Accept(accepting) => {
                self.handle_accept(accepting.listener, accepting.connection)
            },
            Input::Connect { address } => self.handle_connect(address),
            Input::Establish(establishing) => self.handle_establish(establishing.connection),
            Input::DialFailed(_) => self.handle_dial_failed(),
            Input::Read { connection, bytes } => self.handle_read(connection, bytes),
            Input::AcceptStart { connection, len } => self.handle_accept_start(connection, len),
            Input::AcceptNeedMore(answer) => {
                self.handle_accept_need_more(answer.connection, answer.generation)
            },
            Input::AcceptCommit(commit) => {
                self.handle_accept_commit(commit.connection, commit.generation, commit.consumed)
            },
            Input::Respond {
                connection,
                generation,
                bytes,
            } => self.handle_respond(connection, generation, bytes),
            Input::Written(written) => {
                self.handle_written(written.connection, written.offset, written.count)
            },
            Input::WriteError(failed) => self.handle_write_error(failed.connection),
            Input::Close { connection } => self.handle_close(connection),
            Input::DaemonExecStart => self.handle_daemon_exec_start(),
            Input::DaemonExecFinish(finishing) => self.handle_daemon_exec_finish(finishing.exec_count),
            Input::DaemonExecCancel(cancelled) => self.handle_daemon_exec_cancel(cancelled.exec_count),
            Input::LoseEngine => self.handle_lose_engine(),
            Input::RestartEngine => self.handle_restart_engine(),
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

// ---------------------------------------------------------------------------
// Plain-Rust Display/Error, Debug/PartialEq, ListenerSet interop, and
// HandoffSnapshot boundary (outside `verus!`, zero `external_body`)
// ---------------------------------------------------------------------------

impl fmt::Debug for Write {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Write")
            .field("connection", &self.connection)
            .field("offset", &self.offset())
            .field("bytes", &self.bytes())
            .finish()
    }
}

impl PartialEq for Write {
    fn eq(&self, other: &Self) -> bool {
        self.connection == other.connection
            && self.offset() == other.offset()
            && self.bytes() == other.bytes()
    }
}

impl Eq for Write {}

impl fmt::Debug for Connections {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            listeners,
            connections,
            closed_ranges,
            execing,
            exec_count,
            intake_open,
            taking,
            dialing,
            engine_alive,
            engine_gen,
            loss_count,
            accept_flight,
            outputs,
            refused,
            ghost_rx_delivered: _,
            ghost_tx_written: _,
            ghost_closed: _,
        } = self;
        f.debug_struct("Connections")
            .field("listeners", listeners)
            .field("connections", connections)
            .field("closed_ranges", closed_ranges)
            .field("execing", execing)
            .field("exec_count", exec_count)
            .field("intake_open", intake_open)
            .field("taking", taking)
            .field("dialing", dialing)
            .field("engine_alive", engine_alive)
            .field("engine_gen", engine_gen)
            .field("loss_count", loss_count)
            .field("accept_flight", accept_flight)
            .field("outputs", outputs)
            .field("refused", refused)
            .finish()
    }
}

impl PartialEq for Connections {
    fn eq(&self, other: &Self) -> bool {
        let Self {
            listeners,
            connections,
            closed_ranges,
            execing,
            exec_count,
            intake_open,
            taking,
            dialing,
            engine_alive,
            engine_gen,
            loss_count,
            accept_flight,
            outputs,
            refused,
            ghost_rx_delivered: _,
            ghost_tx_written: _,
            ghost_closed: _,
        } = self;
        *listeners == other.listeners
            && *connections == other.connections
            && *closed_ranges == other.closed_ranges
            && *execing == other.execing
            && *exec_count == other.exec_count
            && *intake_open == other.intake_open
            && *taking == other.taking
            && *dialing == other.dialing
            && *engine_alive == other.engine_alive
            && *engine_gen == other.engine_gen
            && *loss_count == other.loss_count
            && *accept_flight == other.accept_flight
            && *outputs == other.outputs
            && *refused == other.refused
    }
}

impl Eq for Connections {}

impl fmt::Display for ConnectionFault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ExecInProgress => f.write_str("daemon exec handover in progress"),
            Self::UnknownListener(id) => write!(f, "unknown listener {id}"),
            Self::ConnectionAlreadyUsed(id) => write!(f, "connection {id} already used"),
            Self::ConnectionNotOpen(id) => write!(f, "connection {id} is not open"),
            Self::EngineNotAlive => f.write_str("engine is not alive"),
            Self::AcceptAlreadyInFlight(id) => {
                write!(f, "connection {id} already has an accept in flight")
            }
            Self::EmptyAccept(id) => write!(f, "connection {id} accept requested no new bytes"),
            Self::NoAcceptInFlight(id) => write!(f, "connection {id} has no accept in flight"),
            Self::StaleGeneration {
                connection,
                expected,
                found,
            } => write!(
                f,
                "stale engine generation on connection {connection}: expected {expected}, found {found}"
            ),
            Self::AcceptOffsetMismatch {
                connection,
                expected,
                found,
            } => write!(
                f,
                "accept offset mismatch on connection {connection}: expected {expected}, found {found}"
            ),
            Self::AcceptExceedsBuffer {
                connection,
                requested,
                available,
            } => write!(
                f,
                "accept on connection {connection} requested {requested} bytes with only {available} available"
            ),
            Self::WriteExceedsBuffer {
                connection,
                requested,
                available,
            } => write!(
                f,
                "socket write on connection {connection} reported {requested} bytes with only {available} pending"
            ),
            Self::WriteOffsetMismatch {
                connection,
                expected,
                found,
            } => write!(
                f,
                "socket write on connection {connection} answered offset {found}, expected {expected}"
            ),
            Self::NothingPendingToWrite(id) => {
                write!(f, "write error on connection {id} with no pending bytes")
            }
            Self::AlreadyExecing => f.write_str("daemon exec already in progress"),
            Self::NotExecing => f.write_str("daemon exec is not in progress"),
            Self::IntakeStopped => f.write_str("the listeners' intake is stopped for an exec"),
            Self::NotTaken(listener) => {
                write!(
                    f,
                    "a connection of listener {listener} was accepted under no take"
                )
            }
            Self::NoTake => f.write_str("a take was settled with none outstanding"),
            Self::TooManyTakes => f.write_str("too many takes are outstanding"),
            Self::IntakeOpen => {
                f.write_str("an exec started with the intake open or a take or dial outstanding")
            }
            Self::NoDial => f.write_str("a dial was settled with none outstanding"),
            Self::TooManyDials => f.write_str("too many dials are outstanding"),
            Self::EngineAlreadyAlive => f.write_str("engine is already alive"),
            Self::CorruptSnapshot(msg) => write!(f, "corrupt handoff snapshot: {msg}"),
        }
    }
}

impl std::error::Error for ConnectionFault {}

impl ListenerSet {
    /// Iterates over active listener identifiers in ascending order.
    pub fn iter(&self) -> core::slice::Iter<'_, ListenerId> {
        self.items.iter()
    }

    /// Returns whether `listener` is active in this set.
    pub fn contains(&self, listener: &ListenerId) -> bool {
        self.items.binary_search(listener).is_ok()
    }
}

impl PartialEq<BTreeSet<ListenerId>> for ListenerSet {
    fn eq(&self, other: &BTreeSet<ListenerId>) -> bool {
        self.items.len() == other.len() && self.items.iter().eq(other.iter())
    }
}

impl PartialEq<&BTreeSet<ListenerId>> for ListenerSet {
    fn eq(&self, other: &&BTreeSet<ListenerId>) -> bool {
        *self == **other
    }
}

impl PartialEq<ListenerSet> for BTreeSet<ListenerId> {
    fn eq(&self, other: &ListenerSet) -> bool {
        other == self
    }
}

impl PartialEq<&ListenerSet> for ListenerSet {
    fn eq(&self, other: &&ListenerSet) -> bool {
        self == *other
    }
}

impl<'a> IntoIterator for &'a ListenerSet {
    type Item = &'a ListenerId;
    type IntoIter = core::slice::Iter<'a, ListenerId>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.iter()
    }
}

impl IntoIterator for ListenerSet {
    type Item = ListenerId;
    type IntoIter = std::vec::IntoIter<ListenerId>;

    fn into_iter(self) -> Self::IntoIter {
        self.items.into_iter()
    }
}

impl Connections {
    /// Creates a new `Connections` machine with the initial active `listeners` (`Init` in
    /// `Connections.tla`).
    pub fn new(listeners: impl IntoIterator<Item = ListenerId>) -> Self {
        Self::from_listeners(listeners.into_iter().collect())
    }
}

impl Grant {
    /// The listener whose backlog the take is from.
    pub fn listener(&self) -> ListenerId {
        self.listener
    }

    /// The OS backend took `connection` (an identity it never used) under this take.
    pub fn accepted(self, connection: ConnId) -> Input {
        Input::Accept(Accepting {
            listener: self.listener,
            connection,
        })
    }

    /// The OS backend took no connection under this take.
    pub fn untaken(self) -> Input {
        Input::Untake(Untaken {
            listener: self.listener,
        })
    }
}

impl Accepted {
    pub fn listener(&self) -> ListenerId {
        self.listener
    }

    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl Dial {
    /// The address the OS backend dials.
    pub fn address(&self) -> &str {
        &self.address
    }

    /// The dial reached its peer, served as `connection` (an identity the OS backend never used).
    pub fn established(self, connection: ConnId) -> Input {
        Input::Establish(Establishing { connection })
    }

    /// The dial failed: the peer refused it, it was unreachable, or it timed out.
    pub fn failed(self) -> Input {
        Input::DialFailed(DialFailure {
            address: self.address,
        })
    }
}

impl Established {
    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl Call {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    /// The engine generation the call runs under.
    pub fn generation(&self) -> EngineGen {
        self.generation
    }

    /// The cumulative offset of the call's frame, its first unread byte, in the connection's
    /// receive stream: what [`Call::commit`] consumes from the front of.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// The frame's bytes the handler already holds from earlier calls of its engine generation,
    /// which answered `NeedMore`: the handler keeps the first `peek_off` bytes it holds of this
    /// connection's frame and drops any further ones, then appends [`Call::bytes`]. 0 when the
    /// frame starts afresh (after a commit, or under a new engine generation or daemon image).
    pub fn peek_off(&self) -> usize {
        self.peek_off
    }

    /// The segment the call hands to `Handler::accept`: the frame's unread bytes past
    /// [`Call::peek_off`], never empty.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// `Handler::accept` needs more bytes: the call consumed none, and the handler keeps the
    /// frame it holds, which the next call continues.
    pub fn need_more(self) -> Input {
        Input::AcceptNeedMore(NeedMore {
            connection: self.connection,
            generation: self.generation,
        })
    }

    /// `Handler::accept` consumed `consumed` bytes from the front of the call's bytes.
    pub fn commit(self, consumed: usize) -> Input {
        Input::AcceptCommit(Commit {
            connection: self.connection,
            generation: self.generation,
            consumed,
        })
    }
}

impl Delivered {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    /// The cumulative offset of the committed bytes in the connection's receive stream.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

impl Write {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    /// The cumulative offset of the write's first remaining byte in the connection's send stream.
    pub fn offset(&self) -> usize {
        self.offset + self.pos
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[self.pos..]
    }

    /// The socket wrote the first `count` bytes of this write (`count <= self.bytes().len()`):
    /// the report of them, and the write of the bytes it left, if any, advancing the cursor in
    /// O(1) without reallocating.
    pub fn wrote(mut self, count: usize) -> (Input, Option<Write>) {
        let remaining = self.bytes.len() - self.pos;
        assert!(
            count <= remaining,
            "wrote {count} bytes on connection {} with only {remaining} remaining",
            self.connection
        );
        let offset = self.offset();
        let written = Input::Written(Written {
            connection: self.connection,
            offset,
            count,
        });
        self.pos += count;
        let rest = (self.pos < self.bytes.len()).then_some(self);
        (written, rest)
    }

    /// The socket failed to write this write's bytes.
    pub fn failed(self) -> Input {
        Input::WriteError(WriteFailed {
            connection: self.connection,
        })
    }
}

impl Close {
    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl Handover {
    /// The exec this handover is of, counted from the deployment's first image.
    pub fn exec_count(&self) -> u64 {
        self.exec_count
    }

    /// The exec did not replace this image, which goes on with the machine it handed over.
    pub fn failed(self) -> Input {
        Input::DaemonExecCancel(Cancelled {
            exec_count: self.exec_count,
        })
    }
}

impl Resumed {
    /// The exec this machine was handed over by.
    pub fn exec_count(&self) -> u64 {
        self.exec_count
    }

    /// The next image adopted every descriptor the handover named and goes on with the machine.
    pub fn finished(self) -> Input {
        Input::DaemonExecFinish(Finishing {
            exec_count: self.exec_count,
        })
    }
}

// What a response states, for the traces that record it; none of these makes one.

impl Untaken {
    pub fn listener(&self) -> ListenerId {
        self.listener
    }
}

impl Accepting {
    pub fn listener(&self) -> ListenerId {
        self.listener
    }

    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl Establishing {
    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl DialFailure {
    pub fn address(&self) -> &str {
        &self.address
    }
}

impl NeedMore {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    pub fn generation(&self) -> EngineGen {
        self.generation
    }
}

impl Commit {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    pub fn generation(&self) -> EngineGen {
        self.generation
    }

    pub fn consumed(&self) -> usize {
        self.consumed
    }
}

impl Written {
    pub fn connection(&self) -> ConnId {
        self.connection
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn count(&self) -> usize {
        self.count
    }
}

impl WriteFailed {
    pub fn connection(&self) -> ConnId {
        self.connection
    }
}

impl Finishing {
    pub fn exec_count(&self) -> u64 {
        self.exec_count
    }
}

impl Cancelled {
    pub fn exec_count(&self) -> u64 {
        self.exec_count
    }
}

/// Inputs and outputs as a recorded trace states them, for replaying traces and checking them
/// against the model. Verification builds only: a serving backend obtains every response by
/// consuming the output it answers, and every permit from the machine.
#[cfg(any(test, feature = "verification"))]
pub mod recorded;

#[cfg(test)]
mod tests;
