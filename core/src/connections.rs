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
//! use evoserve_core::connections::Write;
//! let forged = Write { connection: 1, offset: 0, bytes: b"forged".to_vec() };
//! ```
//!
//! Nor does one that reports a write it was not handed:
//!
//! ```compile_fail,E0451
//! use evoserve_core::connections::{Input, Written};
//! let reported = Input::Written(Written { connection: 1, offset: 0, count: 6 });
//! ```
//!
//! Nor one that acts on request bytes the machine did not commit:
//!
//! ```compile_fail,E0451
//! use evoserve_core::connections::Delivered;
//! let committed = Delivered { connection: 1, offset: 0, bytes: Vec::new() };
//! ```
//!
//! Nor one that writes a handed write twice:
//!
//! ```compile_fail,E0382
//! use evoserve_core::Machine;
//! use evoserve_core::connections::{Connections, Input, Output, Write};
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
//! use evoserve_core::connections::{ConnState, Connections, Input, Output};
//! use evoserve_core::machine::{Backend, run};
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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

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
    /// `AcceptStart` requested while an accept call is already in flight on this connection.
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
    /// `DaemonExecFinish` or `DaemonExecCancel` while not execing.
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
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Untaken {
    listener: ListenerId,
}

/// A connection taken under a granted take; only [`Grant::accepted`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Accepting {
    listener: ListenerId,
    connection: ConnId,
}

/// A dialed connection that reached its peer; only [`Dial::established`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Establishing {
    connection: ConnId,
}

/// A dial that failed; only [`Dial::failed`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DialFailure {
    address: String,
}

/// A handler call that needs more bytes; only [`Call::need_more`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeedMore {
    connection: ConnId,
    generation: EngineGen,
}

/// A handler call that consumed `consumed` bytes; only [`Call::commit`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commit {
    connection: ConnId,
    generation: EngineGen,
    consumed: usize,
}

/// Bytes a socket wrote from a [`Write`]; only [`Write::wrote`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Written {
    connection: ConnId,
    offset: usize,
    count: usize,
}

/// A [`Write`] the socket failed; only [`Write::failed`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WriteFailed {
    connection: ConnId,
}

/// The next image adopted a handover; only [`Resumed::finished`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Finishing {
    exec_count: u64,
}

/// A handover whose exec did not happen; only [`Handover::failed`] makes one.
#[derive(Clone, Debug, PartialEq, Eq)]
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
#[derive(Debug, PartialEq, Eq)]
pub struct Write {
    connection: ConnId,
    offset: usize,
    bytes: Vec<u8>,
}

/// A connection the OS backend closes.
#[derive(Debug, PartialEq, Eq)]
pub struct Close {
    connection: ConnId,
}

/// The machine held for an exec's handover; reporting the exec's failure consumes it.
#[derive(Debug, PartialEq, Eq)]
pub struct Handover {
    exec_count: u64,
}

/// A machine the next image restored from a handover ([`Connections::restore`]); reporting its
/// adoption consumes it.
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

impl Write {
    pub closed spec fn spec_connection(&self) -> ConnId {
        self.connection
    }

    pub closed spec fn spec_offset(&self) -> usize {
        self.offset
    }

    pub closed spec fn spec_bytes(&self) -> Seq<u8> {
        self.bytes@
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
        Output::Write(Write { connection, offset, bytes })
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

// ---------------------------------------------------------------------------
// Verified sorted-Vec helpers (listeners, connections, accept_flight, bytes)
// ---------------------------------------------------------------------------

spec fn listeners_sorted(s: Seq<ListenerId>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] < s[j]
}

spec fn conns_sorted(s: Seq<(ConnId, ConnectionRecord)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i].0 < s[j].0
}

spec fn flights_sorted(s: Seq<(ConnId, AcceptFlight)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i].0 < s[j].0
}

spec fn conns_to_map(entries: Seq<(ConnId, ConnectionRecord)>) -> Map<ConnId, ConnectionRecord> {
    Map::new(
        entries.map_values(|p: (ConnId, ConnectionRecord)| p.0).to_set(),
        |id: ConnId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

spec fn flights_to_map(entries: Seq<(ConnId, AcceptFlight)>) -> Map<ConnId, AcceptFlight> {
    Map::new(
        entries.map_values(|p: (ConnId, AcceptFlight)| p.0).to_set(),
        |id: ConnId| {
            let i = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
            entries[i].1
        },
    )
}

proof fn lemma_conns_map_at(entries: Seq<(ConnId, ConnectionRecord)>, idx: int)
    requires
        conns_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        conns_to_map(entries).dom().contains(entries[idx].0),
        conns_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (ConnId, ConnectionRecord)| p.0)[idx] == id);
    assert(conns_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_conns_dom_index(entries: Seq<(ConnId, ConnectionRecord)>, id: ConnId)
    requires
        conns_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (ConnId, ConnectionRecord)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

proof fn lemma_flights_dom_index(entries: Seq<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        flights_to_map(entries).dom().contains(id),
    ensures
        exists|i: int| 0 <= i < entries.len() && entries[i].0 == id,
{
    let ks = entries.map_values(|p: (ConnId, AcceptFlight)| p.0);
    let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
    assert(entries[i].0 == id);
}

proof fn lemma_conns_map_absent(entries: Seq<(ConnId, ConnectionRecord)>, id: ConnId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !conns_to_map(entries).dom().contains(id),
{
    let ks = entries.map_values(|p: (ConnId, ConnectionRecord)| p.0);
    if conns_to_map(entries).dom().contains(id) {
        let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
        assert(entries[i].0 == id);
    }
}

proof fn lemma_flights_map_at(entries: Seq<(ConnId, AcceptFlight)>, idx: int)
    requires
        flights_sorted(entries),
        0 <= idx < entries.len(),
    ensures
        flights_to_map(entries).dom().contains(entries[idx].0),
        flights_to_map(entries)[entries[idx].0] == entries[idx].1,
{
    let id = entries[idx].0;
    assert(entries.map_values(|p: (ConnId, AcceptFlight)| p.0)[idx] == id);
    assert(flights_to_map(entries).dom().contains(id));
    let chosen = choose|i: int| 0 <= i < entries.len() && entries[i].0 == id;
    if chosen < idx {
        assert(entries[chosen].0 < entries[idx].0);
    } else if chosen > idx {
        assert(entries[idx].0 < entries[chosen].0);
    }
    assert(chosen == idx);
}

proof fn lemma_flights_map_absent(entries: Seq<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        forall|i: int| 0 <= i < entries.len() ==> entries[i].0 != id,
    ensures
        !flights_to_map(entries).dom().contains(id),
{
    let ks = entries.map_values(|p: (ConnId, AcceptFlight)| p.0);
    if flights_to_map(entries).dom().contains(id) {
        let i = choose|i: int| 0 <= i < ks.len() && ks[i] == id;
        assert(entries[i].0 == id);
    }
}

fn listener_search(items: &Vec<ListenerId>, id: ListenerId) -> (res: Result<usize, usize>)
    requires
        listeners_sorted(items@),
    ensures
        match res {
            Ok(idx) => idx < items@.len() && items@[idx as int] == id && items@.to_set().contains(id),
            Err(ins) => {
                &&& ins <= items@.len()
                &&& forall|i: int| 0 <= i < ins ==> items@[i] < id
                &&& forall|i: int| ins <= i < items@.len() ==> id < items@[i]
                &&& !items@.to_set().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = items.len();
    while lo < hi
        invariant
            lo <= hi <= items@.len(),
            listeners_sorted(items@),
            forall|i: int| 0 <= i < lo ==> items@[i] < id,
            forall|i: int| hi <= i < items@.len() ==> id < items@[i],
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = items[mid];
        if k < id {
            lo = mid + 1;
        } else if k > id {
            hi = mid;
        } else {
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < items@.len() implies items@[i] != id by {
            if i < lo {
                assert(items@[i] < id);
            } else {
                assert(id < items@[i]);
            }
        };
    }
    Err(lo)
}

fn listener_insert_sorted(items: &mut Vec<ListenerId>, id: ListenerId)
    requires
        listeners_sorted(old(items)@),
    ensures
        listeners_sorted(final(items)@),
        final(items)@.to_set() =~= old(items)@.to_set().insert(id),
{
    if let Err(ins) = listener_search(items, id) {
        items.insert(ins, id);
        proof {
            let n = old(items)@.len();
            assert(listeners_sorted(items@)) by {
                assert forall|a: int, b: int| 0 <= a < b < items@.len() implies
                    items@[a] < items@[b]
                by {
                    if b < ins as int {
                        assert(items@[a] == old(items)@[a]);
                        assert(items@[b] == old(items)@[b]);
                    } else if a > ins as int {
                        assert(items@[a] == old(items)@[a - 1]);
                        assert(items@[b] == old(items)@[b - 1]);
                    } else if b == ins as int {
                        assert(items@[a] == old(items)@[a]);
                    } else if a == ins as int {
                        assert(items@[b] == old(items)@[b - 1]);
                    } else {
                        assert(items@[a] == old(items)@[a]);
                        assert(items@[b] == old(items)@[b - 1]);
                        assert(old(items)@[a] < id);
                        assert(id < old(items)@[b - 1]);
                    }
                };
            };
            assert forall|x: ListenerId|
                items@.to_set().contains(x) <==> old(items)@.to_set().insert(id).contains(x)
            by {
                if x == id {
                    assert(items@[ins as int] == id);
                } else if old(items)@.to_set().contains(x) {
                    let j = choose|j: int| 0 <= j < n && old(items)@[j] == x;
                    if j < ins as int {
                        assert(items@[j] == x);
                    } else {
                        assert(items@[j + 1] == x);
                    }
                } else if items@.to_set().contains(x) {
                    let j = choose|j: int| 0 <= j < n + 1 && items@[j] == x;
                    if j < ins as int {
                        assert(old(items)@[j] == x);
                    } else {
                        assert(old(items)@[j - 1] == x);
                    }
                }
            };
        }
    }
}

fn conn_search(entries: &Vec<(ConnId, ConnectionRecord)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        conns_sorted(entries@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < entries@.len()
                &&& entries@[idx as int].0 == id
                &&& conns_to_map(entries@).dom().contains(id)
                &&& conns_to_map(entries@)[id] == entries@[idx as int].1
            }
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < id
                &&& forall|i: int| ins <= i < entries@.len() ==> id < entries@[i].0
                &&& !conns_to_map(entries@).dom().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            conns_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < id,
            forall|i: int| hi <= i < entries@.len() ==> id < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < id {
            lo = mid + 1;
        } else if k > id {
            hi = mid;
        } else {
            proof {
                lemma_conns_map_at(entries@, mid as int);
            }
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != id by {
            if i < lo {
                assert(entries@[i].0 < id);
            } else {
                assert(id < entries@[i].0);
            }
        };
        lemma_conns_map_absent(entries@, id);
    }
    Err(lo)
}

fn conn_upsert(entries: &mut Vec<(ConnId, ConnectionRecord)>, id: ConnId, rec: ConnectionRecord)
    requires
        conns_sorted(old(entries)@),
    ensures
        conns_sorted(final(entries)@),
        conns_to_map(final(entries)@) =~= conns_to_map(old(entries)@).insert(id, rec),
{
    match conn_search(entries, id) {
        Ok(idx) => {
            entries.set(idx, (id, rec));
            proof {
                lemma_conns_set_map(old(entries)@, entries@, idx as int, id, rec);
            }
        }
        Err(ins) => {
            entries.insert(ins, (id, rec));
            proof {
                lemma_conns_insert_map(old(entries)@, entries@, ins as int, id, rec);
            }
        }
    }
}

proof fn lemma_conns_set_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
    id: ConnId,
    rec: ConnectionRecord,
)
    requires
        conns_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, rec)),
    ensures
        conns_sorted(new_e),
        conns_to_map(new_e) =~= conns_to_map(old_e).insert(id, rec),
{
    assert(conns_sorted(new_e));
    let target = conns_to_map(old_e).insert(id, rec);
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_conns_map_at(new_e, idx);
            } else {
                lemma_conns_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_conns_map_at(new_e, j);
            }
        }
        if conns_to_map(new_e).dom().contains(k) {
            lemma_conns_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_conns_map_at(old_e, j);
        }
    };
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) implies
        conns_to_map(new_e)[k] == target[k]
    by {
        lemma_conns_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_conns_map_at(new_e, j);
        lemma_conns_map_at(old_e, j);
    };
}

proof fn lemma_conns_insert_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    ins: int,
    id: ConnId,
    rec: ConnectionRecord,
)
    requires
        conns_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, rec)),
    ensures
        conns_sorted(new_e),
        conns_to_map(new_e) =~= conns_to_map(old_e).insert(id, rec),
{
    let n = old_e.len();
    assert(conns_sorted(new_e)) by {
        assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
            if b < ins {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b]);
            } else if a > ins {
                assert(new_e[a] == old_e[a - 1]);
                assert(new_e[b] == old_e[b - 1]);
            } else if b == ins {
                assert(new_e[a] == old_e[a]);
            } else if a == ins {
                assert(new_e[b] == old_e[b - 1]);
            } else {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b - 1]);
                assert(old_e[a].0 < id);
                assert(id < old_e[b - 1].0);
            }
        };
    };
    let target = conns_to_map(old_e).insert(id, rec);
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_conns_map_at(new_e, ins);
        } else {
            if conns_to_map(old_e).dom().contains(k) {
                lemma_conns_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_conns_map_at(new_e, j);
                } else {
                    lemma_conns_map_at(new_e, j + 1);
                }
            }
            if conns_to_map(new_e).dom().contains(k) {
                lemma_conns_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_conns_map_at(old_e, j);
                } else {
                    lemma_conns_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: ConnId| conns_to_map(new_e).dom().contains(k) implies
        conns_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_conns_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(conns_to_map(old_e).dom().contains(k));
            lemma_conns_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_conns_map_at(old_e, j);
            if j < ins {
                lemma_conns_map_at(new_e, j);
            } else {
                lemma_conns_map_at(new_e, j + 1);
            }
        }
    };
}

/// Removing the entry at `idx` of a sorted connection table keeps it sorted.
proof fn lemma_conns_remove_sorted(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
)
    requires
        conns_sorted(old_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        conns_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        // Entry `k` of `new_e` is entry `k` of `old_e` below `idx` and `k + 1` from it on.
        let oa = if a < idx { a } else { a + 1 };
        let ob = if b < idx { b } else { b + 1 };
        assert(new_e[a] == old_e[oa]);
        assert(new_e[b] == old_e[ob]);
    };
}

/// Removing the entry at `idx` of a connection table that stays sorted removes exactly its key
/// from the map view.
///
/// Both tables' order and map view are hidden: the proof uses [`lemma_conns_map_at`] and
/// [`lemma_conns_dom_index`] at the indices it names, and the order only to compare the
/// removed index with one other. Unfolded, the quadratic order quantifier and the `choose` of
/// each map view instantiate against every index term of the query, a search whose cost depends
/// on the queries the solver ran before it in the module.
proof fn lemma_conns_remove_map(
    old_e: Seq<(ConnId, ConnectionRecord)>,
    new_e: Seq<(ConnId, ConnectionRecord)>,
    idx: int,
)
    requires
        conns_sorted(old_e),
        conns_sorted(new_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        conns_to_map(new_e) =~= conns_to_map(old_e).remove(old_e[idx].0),
{
    hide(conns_sorted);
    hide(conns_to_map);
    let id = old_e[idx].0;
    let old_m = conns_to_map(old_e);
    let new_m = conns_to_map(new_e);
    let target = old_m.remove(id);
    assert forall|k: ConnId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if new_m.dom().contains(k) {
            lemma_conns_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            // Entry `j` of `new_e` is entry `j` of `old_e` below `idx` and `j + 1` from it on.
            let oj = if j < idx { j } else { j + 1 };
            assert(new_e[j] == old_e[oj]);
            assert(k != id) by {
                reveal(conns_sorted);
                if oj < idx {
                    assert(old_e[oj].0 < old_e[idx].0);
                } else {
                    assert(old_e[idx].0 < old_e[oj].0);
                }
            };
            lemma_conns_map_at(old_e, oj);
        }
        if target.dom().contains(k) {
            lemma_conns_dom_index(old_e, k);
            let oj = choose|oj: int| 0 <= oj < old_e.len() && old_e[oj].0 == k;
            let j = if oj < idx { oj } else { oj - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_conns_map_at(new_e, j);
        }
    };
    assert forall|k: ConnId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        lemma_conns_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        let oj = if j < idx { j } else { j + 1 };
        assert(new_e[j] == old_e[oj]);
        lemma_conns_map_at(new_e, j);
        lemma_conns_map_at(old_e, oj);
    };
    assert(new_m =~= target);
}

/// Removes the connection entry at `idx`, preserving sorted order and map view.
fn conn_remove_at(
    entries: &mut Vec<(ConnId, ConnectionRecord)>,
    idx: usize,
) -> (removed: (ConnId, ConnectionRecord))
    requires
        conns_sorted(old(entries)@),
        idx < old(entries)@.len(),
    ensures
        removed == old(entries)@[idx as int],
        conns_sorted(final(entries)@),
        conns_to_map(final(entries)@) =~= conns_to_map(old(entries)@).remove(removed.0),
{
    let removed = entries.remove(idx);
    proof {
        lemma_conns_remove_sorted(old(entries)@, entries@, idx as int);
        lemma_conns_remove_map(old(entries)@, entries@, idx as int);
    }
    removed
}

// ---------------------------------------------------------------------------
// Verified coalesced closed-ID range set (`closed_ranges: Vec<(ConnId, ConnId)>`)
// ---------------------------------------------------------------------------

/// Inclusive closed-ID ranges `(lo, hi)` are non-empty, strictly sorted, and separated
/// by at least one gap (`r[i].1 + 1 < r[i + 1].0`) so adjacent closes always coalesce.
///
/// Opaque: only the range operations and lemmas that build or search the ranges reveal it, and
/// everything else carries it as one fact of `inv`. Its gap conjunct is triggered by `r[i]` and
/// mentions `r[i + 1]`, a matching loop along the ranges in every query that unfolds it.
#[verifier::opaque]
spec fn ranges_wf(r: Seq<(ConnId, ConnId)>) -> bool {
    &&& forall|i: int| 0 <= i < r.len() ==> (#[trigger] r[i]).0 <= r[i].1
    &&& forall|i: int| 0 <= i < r.len() - 1 ==> ((#[trigger] r[i]).1 as int) + 1 < (r[i + 1].0 as int)
}

#[verifier::opaque]
spec fn ranges_contains(r: Seq<(ConnId, ConnId)>, id: ConnId) -> bool {
    exists|i: int| 0 <= i < r.len() && (#[trigger] r[i]).0 <= id <= r[i].1
}

proof fn lemma_ranges_ordered(r: Seq<(ConnId, ConnId)>, i: int, j: int)
    requires
        ranges_wf(r),
        0 <= i < j < r.len(),
    ensures
        (r[i].1 as int) + 1 < (r[j].0 as int),
    decreases j - i,
{
    reveal(ranges_wf);
    if j == i + 1 {
        assert((r[i].1 as int) + 1 < (r[i + 1].0 as int));
    } else {
        lemma_ranges_ordered(r, i, j - 1);
        assert(r[j - 1].0 <= r[j - 1].1);
        assert((r[j - 1].1 as int) + 1 < (r[j].0 as int));
    }
}

proof fn lemma_ranges_empty_absent(r: Seq<(ConnId, ConnId)>, id: ConnId)
    requires
        r.len() == 0,
    ensures
        !ranges_contains(r, id),
{
    reveal(ranges_contains);
}

proof fn lemma_range_contains_at(r: Seq<(ConnId, ConnId)>, idx: int, x: ConnId)
    requires
        0 <= idx < r.len(),
        r[idx].0 <= x <= r[idx].1,
    ensures
        ranges_contains(r, x),
{
    reveal(ranges_contains);
}

proof fn lemma_range_contains_elim(r: Seq<(ConnId, ConnId)>, x: ConnId) -> (idx: int)
    requires
        ranges_contains(r, x),
    ensures
        0 <= idx < r.len(),
        r[idx].0 <= x <= r[idx].1,
{
    reveal(ranges_contains);
    choose|i: int| 0 <= i < r.len() && (#[trigger] r[i]).0 <= x <= r[i].1
}

fn range_contains(ranges: &Vec<(ConnId, ConnId)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        ranges_wf(ranges@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < ranges@.len()
                &&& ranges@[idx as int].0 <= id <= ranges@[idx as int].1
                &&& ranges_contains(ranges@, id)
            }
            Err(ins) => {
                &&& ins <= ranges@.len()
                &&& forall|i: int| 0 <= i < ins ==> ranges@[i].1 < id
                &&& forall|i: int| ins <= i < ranges@.len() ==> id < ranges@[i].0
                &&& !ranges_contains(ranges@, id)
            }
        }
{
    proof {
        reveal(ranges_wf);
    }
    let mut lo: usize = 0;
    let mut hi: usize = ranges.len();
    while lo < hi
        invariant
            lo <= hi <= ranges@.len(),
            ranges_wf(ranges@),
            forall|i: int| 0 <= i < lo ==> ranges@[i].1 < id,
            forall|i: int| hi <= i < ranges@.len() ==> id < ranges@[i].0,
        decreases hi - lo,
    {
        proof {
            reveal(ranges_wf);
        }
        let mid = lo + (hi - lo) / 2;
        let r = ranges[mid];
        if r.1 < id {
            proof {
                assert forall|i: int| 0 <= i < mid + 1 implies ranges@[i].1 < id by {
                    if i < mid as int {
                        lemma_ranges_ordered(ranges@, i, mid as int);
                        assert(ranges@[i].1 < ranges@[mid as int].0);
                        assert(ranges@[mid as int].0 <= ranges@[mid as int].1);
                    }
                };
            }
            lo = mid + 1;
        } else if id < r.0 {
            proof {
                assert forall|i: int| mid <= i < ranges@.len() implies id < ranges@[i].0 by {
                    if i > mid as int {
                        lemma_ranges_ordered(ranges@, mid as int, i);
                        assert(ranges@[mid as int].0 <= ranges@[mid as int].1);
                        assert(ranges@[mid as int].1 < ranges@[i].0);
                    }
                };
            }
            hi = mid;
        } else {
            proof {
                reveal(ranges_contains);
                assert(ranges@[mid as int].0 <= id <= ranges@[mid as int].1);
            }
            return Ok(mid);
        }
    }
    proof {
        reveal(ranges_contains);
        assert forall|i: int| 0 <= i < ranges@.len() implies
            !((#[trigger] ranges@[i]).0 <= id <= ranges@[i].1)
        by {
            if i < lo as int {
                assert(ranges@[i].1 < id);
            } else {
                assert(id < ranges@[i].0);
            }
        };
    }
    Err(lo)
}

/// Merging ranges `ins - 1` and `ins` across `id` keeps the range set well formed.
proof fn lemma_range_merge_both_wf(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
    ensures
        ranges_wf(new_r),
{
    reveal(ranges_wf);
    assert(new_r.len() == old_r.len() - 1);
    assert forall|i: int| 0 <= i < new_r.len() implies
        (#[trigger] new_r[i]).0 <= new_r[i].1
    by {
        if i < ins - 1 {
            assert(new_r[i] == old_r[i]);
        } else if i == ins - 1 {
            assert(old_r[ins - 1].0 <= old_r[ins - 1].1);
            assert(old_r[ins].0 <= old_r[ins].1);
        } else {
            assert(new_r[i] == old_r[i + 1]);
        }
    };
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i < ins - 1 {
            assert(new_r[i] == old_r[i]);
            if i + 1 == ins - 1 {
                assert(new_r[i + 1].0 == old_r[ins - 1].0);
            } else {
                assert(new_r[i + 1] == old_r[i + 1]);
            }
        } else if i == ins - 1 {
            assert(new_r[i].1 == old_r[ins].1);
            assert(new_r[i + 1] == old_r[ins + 1]);
        } else {
            assert(new_r[i] == old_r[i + 1]);
            assert(new_r[i + 1] == old_r[i + 2]);
        }
    };
}

/// Merging ranges `ins - 1` and `ins` across `id` adds exactly `id` to the covered identities.
///
/// Only the two merged ranges need to be non-empty, so `ranges_wf` is not in this query: with it
/// unfolded, its gap conjunct (triggered by `r[i]`, mentioning `r[i + 1]`) chains along every
/// indexed term of the membership proof.
proof fn lemma_range_merge_both_contains(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
        old_r[ins - 1].0 <= old_r[ins - 1].1,
        old_r[ins].0 <= old_r[ins].1,
    ensures
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_contains);
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i < ins - 1 {
                assert(old_r[i] == new_r[i]);
            } else if i == ins - 1 {
                if x < id {
                    assert(old_r[ins - 1].0 <= x <= old_r[ins - 1].1);
                } else if x > id {
                    assert(old_r[ins].0 <= x <= old_r[ins].1);
                }
            } else {
                assert(old_r[i + 1] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins - 1].0 <= id <= new_r[ins - 1].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            if i < ins - 1 {
                assert(new_r[i] == old_r[i]);
            } else if i == ins - 1 || i == ins {
                assert(new_r[ins - 1].0 <= x <= new_r[ins - 1].1);
            } else {
                assert(new_r[i - 1] == old_r[i]);
            }
        }
    };
}

/// Merging ranges `ins - 1` and `ins` across `id`: the well-formedness and the membership are
/// proved by their own lemmas.
proof fn lemma_range_merge_both(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    lemma_range_merge_both_wf(old_r, new_r, ins, id);
    assert(old_r[ins - 1].0 <= old_r[ins - 1].1 && old_r[ins].0 <= old_r[ins].1) by {
        reveal(ranges_wf);
    };
    lemma_range_merge_both_contains(old_r, new_r, ins, id);
}

proof fn lemma_range_merge_left(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins <= old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, id)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_wf);
    reveal(ranges_contains);
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i == ins - 1 {
            assert(new_r[i].1 == id);
            assert(new_r[i + 1] == old_r[ins]);
        }
    };
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i == ins - 1 {
                if x != id {
                    assert(old_r[i].0 <= x <= old_r[i].1);
                }
            } else {
                assert(old_r[i] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins - 1].0 <= id <= new_r[ins - 1].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            assert(new_r[i].0 <= x <= new_r[i].1);
        }
    };
}

proof fn lemma_range_merge_right(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins < old_r.len(),
        (id as int) + 1 == old_r[ins].0 as int,
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        new_r =~= old_r.update(ins, (id, old_r[ins].1)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_wf);
    reveal(ranges_contains);
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i + 1 == ins {
            assert(new_r[i] == old_r[ins - 1]);
            assert(new_r[i + 1].0 == id);
        }
    };
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i == ins {
                if x != id {
                    assert(old_r[i].0 <= x <= old_r[i].1);
                }
            } else {
                assert(old_r[i] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins].0 <= id <= new_r[ins].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            assert(new_r[i].0 <= x <= new_r[i].1);
        }
    };
}

/// Inserting the isolated singleton range `(id, id)` at `ins` keeps the range set well formed and
/// adds exactly `id` to the covered identities.
///
/// The two conclusions are proved by separate lemmas, each in its own SMT query. `ranges_wf`'s
/// adjacency quantifier is triggered by `r[i]` and itself mentions `r[i + 1]`, so in a query that
/// knows `ranges_wf` every indexed term starts a chain of instantiations along the sequence. The
/// membership proof indexes both sequences many times but needs no well-formedness, so it is proved
/// without `ranges_wf` in context, and the well-formedness proof does not share its query with
/// those indexed terms.
proof fn lemma_range_insert_isolated(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins <= old_r.len(),
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    lemma_range_insert_isolated_wf(old_r, new_r, ins, id);
    lemma_range_insert_contains(old_r, new_r, ins, id);
}

/// Well-formedness half of [`lemma_range_insert_isolated`]: the gaps to both neighbours of `ins`
/// keep every adjacent pair of the extended sequence separated.
proof fn lemma_range_insert_isolated_wf(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins <= old_r.len(),
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        ranges_wf(new_r),
{
    reveal(ranges_wf);
    assert forall|i: int| 0 <= i < new_r.len() implies
        (#[trigger] new_r[i]).0 <= new_r[i].1
    by {
        if i < ins {
            assert(new_r[i] == old_r[i]);
        } else if i > ins {
            assert(new_r[i] == old_r[i - 1]);
        }
    };
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i + 1 < ins {
            assert(new_r[i] == old_r[i]);
            assert(new_r[i + 1] == old_r[i + 1]);
        } else if i + 1 == ins {
            assert(new_r[i] == old_r[i]);
            assert(new_r[i + 1].0 == id);
        } else if i == ins {
            assert(new_r[i].1 == id);
            assert(new_r[i + 1] == old_r[ins]);
        } else {
            assert(new_r[i] == old_r[i - 1]);
            assert(new_r[i + 1] == old_r[i]);
        }
    };
}

/// Membership half of [`lemma_range_insert_isolated`]: inserting `(id, id)` at any position adds
/// exactly `id`, whatever the shape of the other ranges, so `ranges_wf` is deliberately absent.
proof fn lemma_range_insert_contains(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        0 <= ins <= old_r.len(),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = lemma_range_contains_elim(new_r, x);
            if i < ins {
                assert(old_r[i] == new_r[i]);
                lemma_range_contains_at(old_r, i, x);
            } else if i > ins {
                assert(old_r[i - 1] == new_r[i]);
                lemma_range_contains_at(old_r, i - 1, x);
            } else {
                assert(x == id);
            }
        }
        if x == id {
            lemma_range_contains_at(new_r, ins, id);
        } else if ranges_contains(old_r, x) {
            let i = lemma_range_contains_elim(old_r, x);
            if i < ins {
                assert(new_r[i] == old_r[i]);
                lemma_range_contains_at(new_r, i, x);
            } else {
                assert(new_r[i + 1] == old_r[i]);
                lemma_range_contains_at(new_r, i + 1, x);
            }
        }
    };
}

fn range_insert(ranges: &mut Vec<(ConnId, ConnId)>, id: ConnId)
    requires
        ranges_wf(old(ranges)@),
    ensures
        ranges_wf(final(ranges)@),
        forall|x: ConnId|
            #[trigger] ranges_contains(final(ranges)@, x)
                <==> (ranges_contains(old(ranges)@, x) || x == id),
{
    proof {
        reveal(ranges_wf);
    }
    let Err(ins) = range_contains(ranges, id) else {
        return;
    };
    let old_len = ranges.len();
    let merge_left = ins > 0 && ranges[ins - 1].1 + 1 == id;
    let merge_right = ins < old_len && id + 1 == ranges[ins].0;

    if merge_left && merge_right {
        let left_lo = ranges[ins - 1].0;
        let right_hi = ranges[ins].1;
        ranges.set(ins - 1, (left_lo, right_hi));
        let _ = ranges.remove(ins);
        proof {
            lemma_range_merge_both(old(ranges)@, ranges@, ins as int, id);
        }
    } else if merge_left {
        let left_lo = ranges[ins - 1].0;
        ranges.set(ins - 1, (left_lo, id));
        proof {
            lemma_range_merge_left(old(ranges)@, ranges@, ins as int, id);
        }
    } else if merge_right {
        let right_hi = ranges[ins].1;
        ranges.set(ins, (id, right_hi));
        proof {
            lemma_range_merge_right(old(ranges)@, ranges@, ins as int, id);
        }
    } else {
        ranges.insert(ins, (id, id));
        proof {
            lemma_range_insert_isolated(old(ranges)@, ranges@, ins as int, id);
        }
    }
}

/// Whether `r` is a well-formed closed-identity range set (`ranges_wf`), as one handed across an
/// exec must be before the next image adopts it.
fn ranges_check(r: &Vec<(ConnId, ConnId)>) -> (ok: bool)
    ensures
        ok == ranges_wf(r@),
{
    proof {
        reveal(ranges_wf);
    }
    let n = r.len();
    let mut i: usize = 0;
    while i < n
        invariant
            n == r@.len(),
            i <= n,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).0 <= r@[k].1,
            forall|k: int|
                0 <= k < i && k + 1 < n ==> ((#[trigger] r@[k]).1 as int) + 1 < (r@[k + 1].0 as int),
        decreases n - i,
    {
        let (lo, hi) = r[i];
        if lo > hi {
            proof {
                reveal(ranges_wf);
                assert(!((r@[i as int]).0 <= r@[i as int].1));
            }
            return false;
        }
        if i + 1 < n {
            let next_lo = r[i + 1].0;
            if hi == u64::MAX || hi + 1 >= next_lo {
                proof {
                    reveal(ranges_wf);
                    assert(!(((r@[i as int]).1 as int) + 1 < (r@[i as int + 1].0 as int)));
                }
                return false;
            }
        }
        i += 1;
    }
    true
}

/// The live connections and closed identity ranges as [`Connections::snapshot`] hands them over
/// from a machine that keeps `inv` ([`lemma_inv_hands_over`]): live connections sorted by
/// identity, each open with offsets that fit `usize` and outside every closed range, and the
/// closed ranges well-formed.
spec fn spec_handed_over(
    entries: Seq<(ConnId, ConnectionRecord)>,
    closed: Seq<(ConnId, ConnId)>,
) -> bool {
    &&& conns_sorted(entries)
    &&& ranges_wf(closed)
    &&& forall|i: int| 0 <= i < entries.len() ==> {
        let r = (#[trigger] entries[i]).1;
        &&& r.state == ConnState::Open
        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
        &&& !ranges_contains(closed, entries[i].0)
    }
}

/// Extending a sorted prefix by its next entry inserts that entry into the prefix's map.
proof fn lemma_conns_prefix_map(s: Seq<(ConnId, ConnectionRecord)>, j: int)
    requires
        conns_sorted(s),
        0 <= j < s.len(),
    ensures
        conns_to_map(s.subrange(0, j + 1)) =~= conns_to_map(s.subrange(0, j)).insert(s[j].0, s[j].1),
{
    let old_e = s.subrange(0, j);
    let new_e = s.subrange(0, j + 1);
    assert(conns_sorted(old_e));
    assert(new_e =~= old_e.insert(j, (s[j].0, s[j].1)));
    lemma_conns_insert_map(old_e, new_e, j, s[j].0, s[j].1);
}

fn flight_search(entries: &Vec<(ConnId, AcceptFlight)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        flights_sorted(entries@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < entries@.len()
                &&& entries@[idx as int].0 == id
                &&& flights_to_map(entries@).dom().contains(id)
                &&& flights_to_map(entries@)[id] == entries@[idx as int].1
            }
            Err(ins) => {
                &&& ins <= entries@.len()
                &&& forall|i: int| 0 <= i < ins ==> entries@[i].0 < id
                &&& forall|i: int| ins <= i < entries@.len() ==> id < entries@[i].0
                &&& !flights_to_map(entries@).dom().contains(id)
            }
        }
{
    let mut lo: usize = 0;
    let mut hi: usize = entries.len();
    while lo < hi
        invariant
            lo <= hi <= entries@.len(),
            flights_sorted(entries@),
            forall|i: int| 0 <= i < lo ==> entries@[i].0 < id,
            forall|i: int| hi <= i < entries@.len() ==> id < entries@[i].0,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        let k = entries[mid].0;
        if k < id {
            lo = mid + 1;
        } else if k > id {
            hi = mid;
        } else {
            proof {
                lemma_flights_map_at(entries@, mid as int);
            }
            return Ok(mid);
        }
    }
    proof {
        assert forall|i: int| 0 <= i < entries@.len() implies entries@[i].0 != id by {
            if i < lo {
                assert(entries@[i].0 < id);
            } else {
                assert(id < entries@[i].0);
            }
        };
        lemma_flights_map_absent(entries@, id);
    }
    Err(lo)
}

proof fn lemma_flights_set_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
    id: ConnId,
    flight: AcceptFlight,
)
    requires
        flights_sorted(old_e),
        0 <= idx < old_e.len(),
        old_e[idx].0 == id,
        new_e =~= old_e.update(idx, (id, flight)),
    ensures
        flights_sorted(new_e),
        flights_to_map(new_e) =~= flights_to_map(old_e).insert(id, flight),
{
    let target = flights_to_map(old_e).insert(id, flight);
    assert(flights_sorted(new_e));
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if target.dom().contains(k) {
            if k == id {
                lemma_flights_map_at(new_e, idx);
            } else {
                lemma_flights_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < old_e.len() && old_e[j].0 == k;
                lemma_flights_map_at(new_e, j);
            }
        }
        if flights_to_map(new_e).dom().contains(k) {
            lemma_flights_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            lemma_flights_map_at(old_e, j);
        }
    };
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) implies
        flights_to_map(new_e)[k] == target[k]
    by {
        lemma_flights_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        lemma_flights_map_at(new_e, j);
        lemma_flights_map_at(old_e, j);
    };
}

proof fn lemma_flights_insert_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    ins: int,
    id: ConnId,
    flight: AcceptFlight,
)
    requires
        flights_sorted(old_e),
        0 <= ins <= old_e.len(),
        forall|i: int| 0 <= i < ins ==> old_e[i].0 < id,
        forall|i: int| ins <= i < old_e.len() ==> id < old_e[i].0,
        new_e =~= old_e.insert(ins, (id, flight)),
    ensures
        flights_sorted(new_e),
        flights_to_map(new_e) =~= flights_to_map(old_e).insert(id, flight),
{
    let n = old_e.len();
    assert(flights_sorted(new_e)) by {
        assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
            if b < ins {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b]);
            } else if a > ins {
                assert(new_e[a] == old_e[a - 1]);
                assert(new_e[b] == old_e[b - 1]);
            } else if b == ins {
                assert(new_e[a] == old_e[a]);
            } else if a == ins {
                assert(new_e[b] == old_e[b - 1]);
            } else {
                assert(new_e[a] == old_e[a]);
                assert(new_e[b] == old_e[b - 1]);
                assert(old_e[a].0 < id);
                assert(id < old_e[b - 1].0);
            }
        };
    };
    let target = flights_to_map(old_e).insert(id, flight);
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) <==> target.dom().contains(k) by {
        if k == id {
            lemma_flights_map_at(new_e, ins);
        } else {
            if flights_to_map(old_e).dom().contains(k) {
                lemma_flights_dom_index(old_e, k);
                let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
                if j < ins {
                    lemma_flights_map_at(new_e, j);
                } else {
                    lemma_flights_map_at(new_e, j + 1);
                }
            }
            if flights_to_map(new_e).dom().contains(k) {
                lemma_flights_dom_index(new_e, k);
                let j = choose|j: int| 0 <= j < n + 1 && new_e[j].0 == k;
                if j < ins {
                    lemma_flights_map_at(old_e, j);
                } else {
                    lemma_flights_map_at(old_e, j - 1);
                }
            }
        }
    };
    assert forall|k: ConnId| flights_to_map(new_e).dom().contains(k) implies
        flights_to_map(new_e)[k] == target[k]
    by {
        if k == id {
            lemma_flights_map_at(new_e, ins);
        } else {
            assert(target.dom().contains(k));
            assert(flights_to_map(old_e).dom().contains(k));
            lemma_flights_dom_index(old_e, k);
            let j = choose|j: int| 0 <= j < n && old_e[j].0 == k;
            lemma_flights_map_at(old_e, j);
            if j < ins {
                lemma_flights_map_at(new_e, j);
            } else {
                lemma_flights_map_at(new_e, j + 1);
            }
        }
    };
}

fn flight_upsert(entries: &mut Vec<(ConnId, AcceptFlight)>, id: ConnId, flight: AcceptFlight)
    requires
        flights_sorted(old(entries)@),
    ensures
        flights_sorted(final(entries)@),
        flights_to_map(final(entries)@) =~= flights_to_map(old(entries)@).insert(id, flight),
{
    match flight_search(entries, id) {
        Ok(idx) => {
            entries.set(idx, (id, flight));
            proof {
                lemma_flights_set_map(old(entries)@, entries@, idx as int, id, flight);
            }
        }
        Err(ins) => {
            entries.insert(ins, (id, flight));
            proof {
                lemma_flights_insert_map(old(entries)@, entries@, ins as int, id, flight);
            }
        }
    }
}

/// Removing the entry at `idx` of a sorted accept-flight table keeps it sorted.
proof fn lemma_flights_remove_sorted(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
)
    requires
        flights_sorted(old_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        flights_sorted(new_e),
{
    assert forall|a: int, b: int| 0 <= a < b < new_e.len() implies new_e[a].0 < new_e[b].0 by {
        // Entry `k` of `new_e` is entry `k` of `old_e` below `idx` and `k + 1` from it on.
        let oa = if a < idx { a } else { a + 1 };
        let ob = if b < idx { b } else { b + 1 };
        assert(new_e[a] == old_e[oa]);
        assert(new_e[b] == old_e[ob]);
    };
}

/// Removing the entry at `idx` of an accept-flight table that stays sorted removes exactly its
/// key from the map view.
///
/// Both tables' order and map view are hidden: the proof uses [`lemma_flights_map_at`] and
/// [`lemma_flights_dom_index`] at the indices it names, and the order only to compare the
/// removed index with one other. Unfolded, the quadratic order quantifier and the `choose` of
/// each map view instantiate against every index term of the query, a search whose cost depends
/// on the queries the solver ran before it in the module.
proof fn lemma_flights_remove_map(
    old_e: Seq<(ConnId, AcceptFlight)>,
    new_e: Seq<(ConnId, AcceptFlight)>,
    idx: int,
)
    requires
        flights_sorted(old_e),
        flights_sorted(new_e),
        0 <= idx < old_e.len(),
        new_e =~= old_e.remove(idx),
    ensures
        flights_to_map(new_e) =~= flights_to_map(old_e).remove(old_e[idx].0),
{
    hide(flights_sorted);
    hide(flights_to_map);
    let id = old_e[idx].0;
    let old_m = flights_to_map(old_e);
    let new_m = flights_to_map(new_e);
    let target = old_m.remove(id);
    assert forall|k: ConnId| new_m.dom().contains(k) <==> target.dom().contains(k) by {
        if new_m.dom().contains(k) {
            lemma_flights_dom_index(new_e, k);
            let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
            // Entry `j` of `new_e` is entry `j` of `old_e` below `idx` and `j + 1` from it on.
            let oj = if j < idx { j } else { j + 1 };
            assert(new_e[j] == old_e[oj]);
            assert(k != id) by {
                reveal(flights_sorted);
                if oj < idx {
                    assert(old_e[oj].0 < old_e[idx].0);
                } else {
                    assert(old_e[idx].0 < old_e[oj].0);
                }
            };
            lemma_flights_map_at(old_e, oj);
        }
        if target.dom().contains(k) {
            lemma_flights_dom_index(old_e, k);
            let oj = choose|oj: int| 0 <= oj < old_e.len() && old_e[oj].0 == k;
            let j = if oj < idx { oj } else { oj - 1 };
            assert(new_e[j] == old_e[oj]);
            lemma_flights_map_at(new_e, j);
        }
    };
    assert forall|k: ConnId| new_m.dom().contains(k) implies new_m[k] == target[k] by {
        lemma_flights_dom_index(new_e, k);
        let j = choose|j: int| 0 <= j < new_e.len() && new_e[j].0 == k;
        let oj = if j < idx { j } else { j + 1 };
        assert(new_e[j] == old_e[oj]);
        lemma_flights_map_at(new_e, j);
        lemma_flights_map_at(old_e, oj);
    };
    assert(new_m =~= target);
}

fn flight_remove(entries: &mut Vec<(ConnId, AcceptFlight)>, id: ConnId)
    requires
        flights_sorted(old(entries)@),
    ensures
        flights_sorted(final(entries)@),
        flights_to_map(final(entries)@) =~= flights_to_map(old(entries)@).remove(id),
{
    if let Ok(idx) = flight_search(entries, id) {
        let _ = entries.remove(idx);
        proof {
            lemma_flights_remove_sorted(old(entries)@, entries@, idx as int);
            lemma_flights_remove_map(old(entries)@, entries@, idx as int);
        }
    } else {
        proof {
            assert(flights_to_map(old(entries)@).remove(id) =~= flights_to_map(old(entries)@));
        }
    }
}

/// O(1) in-place verified element extraction/replacement in a `Vec<T>` without reallocation.
fn vec_replace<T>(v: &mut Vec<T>, idx: usize, val: T) -> (old_val: T)
    requires
        idx < old(v)@.len(),
    ensures
        old_val == old(v)@[idx as int],
        final(v)@ =~= old(v)@.update(idx as int, val),
{
    let mut slot = val;
    v.set_and_swap(idx, &mut slot);
    slot
}

/// Helper: pushing an element onto a sequence inserts it into `to_set()`.
proof fn lemma_seq_to_set_push<T>(s: Seq<T>, x: T)
    ensures
        s.push(x).to_set() =~= s.to_set().insert(x),
{
    let sp = s.push(x);
    assert forall|v: T| sp.to_set().contains(v) <==> s.to_set().insert(x).contains(v) by {
        if sp.to_set().contains(v) {
            let i = choose|i: int| 0 <= i < sp.len() && sp[i] == v;
            if i < s.len() {
                assert(s[i] == v);
            }
        }
        if s.to_set().contains(v) {
            let i = choose|i: int| 0 <= i < s.len() && s[i] == v;
            assert(sp[i] == v);
        }
        if v == x {
            assert(sp[s.len() as int] == x);
        }
    };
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
        if conns_to_map(self.connections@).dom().contains(c) {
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
        if conns_to_map(self.connections@).dom().contains(c) {
            spec_stream(self.ghost_rx_delivered@, c) + conns_to_map(self.connections@)[c].rx_buf@
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].rx_buf
        } else {
            Seq::empty()
        }
    }

    /// Committed `Handler::accept` offset (`rxOff[c]` in `Connections.tla`).
    pub closed spec fn spec_rx_off(&self, c: ConnId) -> usize {
        if conns_to_map(self.connections@).dom().contains(c) {
            conns_to_map(self.connections@)[c].rx_off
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
        if conns_to_map(self.connections@).dom().contains(c) {
            spec_stream(self.ghost_tx_written@, c) + conns_to_map(self.connections@)[c].tx_buf@
        } else if self.ghost_closed@.dom().contains(c) {
            self.ghost_closed@[c].tx_buf
        } else {
            Seq::empty()
        }
    }

    /// Committed OS socket write offset (`txOff[c]` in `Connections.tla`).
    pub closed spec fn spec_tx_off(&self, c: ConnId) -> usize {
        if conns_to_map(self.connections@).dom().contains(c) {
            conns_to_map(self.connections@)[c].tx_off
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
        if flights_to_map(self.accept_flight@).dom().contains(c)
            && flights_to_map(self.accept_flight@)[c].peek_off < flights_to_map(self.accept_flight@)[c].len {
            Some(flights_to_map(self.accept_flight@)[c])
        } else {
            None
        }
    }

    /// Unread bytes of `c` the current engine generation's handler peeked in calls that
    /// answered `NeedMore` (`peekOff[c]` in `Connections.tla`); 0 without an entry.
    pub closed spec fn spec_peek_off(&self, c: ConnId) -> usize {
        if flights_to_map(self.accept_flight@).dom().contains(c) {
            flights_to_map(self.accept_flight@)[c].peek_off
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
        // C4: while an exec hands the machine over, every connection taken was accepted and
        // every dial settled.
        &&& (self.execing ==> (!self.intake_open && self.taking == 0 && self.dialing == 0))
        &&& listeners_sorted(self.listeners@)
        &&& conns_sorted(self.connections@)
        &&& ranges_wf(self.closed_ranges@)
        &&& flights_sorted(self.accept_flight@)
        &&& forall|c: ConnId|
            !(conns_to_map(self.connections@).dom().contains(c)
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
        &&& self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom()
        &&& self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom()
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
            &&& conns_to_map(self.connections@).dom().contains(cid)
            &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
            &&& fl.generation == self.engine_gen
            &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
            &&& fl.len >= 1
            &&& fl.peek_off <= fl.len
            &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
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

    // -----------------------------------------------------------------------
    // 1-to-1 TLA+ action specifications matching `Connections.tla`
    // -----------------------------------------------------------------------

    /// `Accept(l, c)` in `Connections.tla`.
    pub open spec fn spec_accept(
        pre: Connections,
        post: Connections,
        listener: ListenerId,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_listeners().contains(listener)
        &&& pre.spec_cstate(connection) == ConnState::Unused
        &&& pre.spec_taking() > 0
        &&& post.spec_taking() == pre.spec_taking() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_accepted(listener, connection))
    }

    /// `Connect` in `Connections.tla` (C4): a dial of `address`, asked while the intake is open.
    pub open spec fn spec_connect(pre: Connections, post: Connections, address: String) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_intake_open()
        &&& pre.spec_dialing() < u64::MAX
        &&& post.spec_dialing() == pre.spec_dialing() + 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_dial(address))
    }

    /// `Establish(c)` in `Connections.tla` (C4): a dial reached its peer, which opens as
    /// `connection` and settles the dial.
    pub open spec fn spec_establish(pre: Connections, post: Connections, connection: ConnId) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Unused
        &&& pre.spec_dialing() > 0
        &&& post.spec_dialing() == pre.spec_dialing() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_established(connection))
    }

    /// `DialFailed` in `Connections.tla` (C4): a dial failed and settles; no connection opens.
    pub open spec fn spec_dial_failed(pre: Connections, post: Connections) -> bool {
        &&& pre.spec_dialing() > 0
        &&& post.spec_dialing() == pre.spec_dialing() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `SocketRead(c, bytes)` in `Connections.tla`.
    pub open spec fn spec_socket_read(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        bytes: Seq<u8>,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection) + bytes
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `AcceptStart(c, len)` in `Connections.tla`: the call offers the first `len` unread bytes,
    /// more than the handler peeked (C5: every call hands at least one byte new to it), and
    /// hands only the segment past its peek offset (C5: the handler's peeked bytes and the
    /// segment are exactly the unread prefix, no byte twice and none skipped).
    pub open spec fn spec_accept_start(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        len: usize,
    ) -> bool {
        let peek_off = pre.spec_peek_off(connection);
        let rx_off = pre.spec_rx_off(connection);
        &&& pre.spec_engine_alive()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& pre.spec_flight(connection).is_none()
        &&& len > peek_off
        &&& rx_off as int + len as int <= pre.spec_rx_buf(connection).len()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection) == Some(AcceptFlight {
            generation: pre.spec_engine_gen(),
            off: rx_off,
            peek_off,
            len,
        })
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& exists|bytes: Vec<u8>|
            bytes@ == pre.spec_rx_buf(connection).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ) && post.spec_outputs() == pre.spec_outputs().push(Output::spec_call(
                connection,
                pre.spec_engine_gen(),
                rx_off,
                peek_off,
                bytes,
            ))
    }

    /// `AcceptNeedMore(c)` in `Connections.tla`.
    pub open spec fn spec_accept_need_more(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: EngineGen,
    ) -> bool {
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_flight(connection).is_some()
        &&& pre.spec_flight(connection).unwrap().generation == pre.spec_engine_gen()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == pre.spec_flight(connection).unwrap().len
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `AcceptCommit(c, consumed)` in `Connections.tla`: the handler consumed `consumed` bytes,
    /// `1..=flight.len`, from the front of the call's frame, and ends its peek.
    pub open spec fn spec_accept_commit(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: EngineGen,
        consumed: usize,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& pre.spec_flight(connection).is_some()
        &&& {
            let fl = pre.spec_flight(connection).unwrap();
            let off = fl.off;
            &&& fl.generation == pre.spec_engine_gen()
            &&& off == pre.spec_rx_off(connection)
            &&& consumed >= 1
            &&& consumed <= fl.len
            &&& off as int + consumed as int <= pre.spec_rx_buf(connection).len()
            &&& post.spec_listeners() == pre.spec_listeners()
            &&& post.spec_execing() == pre.spec_execing()
            &&& post.spec_exec_count() == pre.spec_exec_count()
            &&& post.spec_engine_alive() == pre.spec_engine_alive()
            &&& post.spec_engine_gen() == pre.spec_engine_gen()
            &&& post.spec_loss_count() == pre.spec_loss_count()
            &&& post.spec_flight(connection).is_none()
            &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
            &&& post.spec_peek_off(connection) == 0
            &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
            &&& post.spec_cstate(connection) == ConnState::Open
            &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
            &&& post.spec_rx_off(connection) as int == off as int + consumed as int
            &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
            &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
            &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
            &&& exists|chunk: Vec<u8>|
                chunk@ == pre.spec_rx_buf(connection).subrange(off as int, off as int + consumed as int)
                && post.spec_outputs()
                    == pre.spec_outputs().push(Output::spec_delivered(connection, off, chunk))
        }
    }

    /// `HandlerRespond(c, bytes)` in `Connections.tla`.
    pub open spec fn spec_handler_respond(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        generation: EngineGen,
        bytes: Vec<u8>,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_engine_alive()
        &&& generation == pre.spec_engine_gen()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& if bytes@.len() == 0 {
            Self::spec_all_state_unchanged(pre, post)
            && post.spec_outputs() == pre.spec_outputs()
        } else {
            &&& post.spec_listeners() == pre.spec_listeners()
            &&& post.spec_execing() == pre.spec_execing()
            &&& post.spec_exec_count() == pre.spec_exec_count()
            &&& Self::spec_engine_unchanged(pre, post)
            &&& post.spec_cstate(connection) == ConnState::Open
            &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
            &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
            &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection) + bytes@
            &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
            &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
            &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_write(
                connection,
                pre.spec_tx_buf(connection).len() as usize,
                bytes,
            ))
        }
    }

    /// `SocketWrite(c, count)` in `Connections.tla`.
    pub open spec fn spec_socket_write(
        pre: Connections,
        post: Connections,
        connection: ConnId,
        offset: usize,
        count: usize,
    ) -> bool {
        let off = pre.spec_tx_off(connection);
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& offset == off
        &&& count >= 1
        &&& off as int + count as int <= pre.spec_tx_buf(connection).len()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_cstate(connection) == ConnState::Open
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) as int == off as int + count as int
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& exists|chunk: Vec<u8>|
            chunk@ == pre.spec_tx_buf(connection).subrange(off as int, off as int + count as int)
            && post.spec_outputs() == pre.spec_outputs().push(Output::Flushed {
                connection,
                offset: off,
                bytes: chunk,
            })
    }

    /// `WriteError(c)` in `Connections.tla` (C2: closes connection without advancing `tx_off`).
    pub open spec fn spec_write_error(
        pre: Connections,
        post: Connections,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& (pre.spec_tx_off(connection) as int) < pre.spec_tx_buf(connection).len()
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == 0
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_cstate(connection) == ConnState::Closed
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_close(connection))
    }

    /// `CloseConn(c)` in `Connections.tla`.
    pub open spec fn spec_close_conn(
        pre: Connections,
        post: Connections,
        connection: ConnId,
    ) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_cstate(connection) == ConnState::Open
        &&& post.spec_listeners() == pre.spec_listeners()
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_engine_alive() == pre.spec_engine_alive()
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& post.spec_flight(connection).is_none()
        &&& forall|c: ConnId| c != connection ==> post.spec_flight(c) == pre.spec_flight(c)
        &&& post.spec_peek_off(connection) == 0
        &&& forall|c: ConnId| c != connection ==> post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& post.spec_cstate(connection) == ConnState::Closed
        &&& post.spec_rx_buf(connection) == pre.spec_rx_buf(connection)
        &&& post.spec_rx_off(connection) == pre.spec_rx_off(connection)
        &&& post.spec_tx_buf(connection) == pre.spec_tx_buf(connection)
        &&& post.spec_tx_off(connection) == pre.spec_tx_off(connection)
        &&& forall|c: ConnId| c != connection ==> Self::spec_conn_unchanged(pre, post, c)
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_close(connection))
    }

    /// `Take(l)` (C4): a take from listener `l`'s backlog, granted while the intake is open.
    pub open spec fn spec_take(pre: Connections, post: Connections, listener: ListenerId) -> bool {
        &&& !pre.spec_execing()
        &&& pre.spec_intake_open()
        &&& pre.spec_listeners().contains(listener)
        &&& pre.spec_taking() < u64::MAX
        &&& post.spec_taking() == pre.spec_taking() + 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::spec_grant(listener))
    }

    /// `Untake(l)` (C4): a granted take that took no connection is settled.
    pub open spec fn spec_untake(pre: Connections, post: Connections) -> bool {
        &&& pre.spec_taking() > 0
        &&& post.spec_taking() == pre.spec_taking() - 1
        &&& post.spec_intake_open() == pre.spec_intake_open()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `StopIntake` (C4): the exec's first transition stops granting takes; the takes granted
    /// before it are settled by their `Accept` or `Untake`.
    pub open spec fn spec_stop_intake(pre: Connections, post: Connections) -> bool {
        &&& !pre.spec_execing()
        &&& !post.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `ResumeIntake` (C4): an exec that did not happen grants takes again.
    pub open spec fn spec_resume_intake(pre: Connections, post: Connections) -> bool {
        &&& !pre.spec_execing()
        &&& post.spec_intake_open()
        &&& post.spec_taking() == pre.spec_taking()
        &&& post.spec_dialing() == pre.spec_dialing()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs() == pre.spec_outputs()
    }

    /// `DaemonExecStart` in `Connections.tla` (C3: preserves every listener, conn, and buffer;
    /// C4: holds only once the intake is stopped and every take settled, so every connection the
    /// kernel handed this image is in the handover).
    pub open spec fn spec_daemon_exec_start(pre: Connections, post: Connections) -> bool {
        let next_cnt = spec_sat_inc_u64(pre.spec_exec_count());
        &&& !pre.spec_execing()
        &&& !pre.spec_intake_open()
        &&& pre.spec_taking() == 0
        &&& pre.spec_dialing() == 0
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_execing()
        &&& post.spec_exec_count() == next_cnt
        &&& Self::spec_durable_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& post.spec_outputs()
            == pre.spec_outputs().push(Output::spec_handover(next_cnt))
    }

    /// The outputs an image queues once it goes on with the machine after an exec's handover:
    /// `first`, then one `Write` per open connection of exactly its unwritten bytes, from the
    /// offset the machine committed. The OS backend's writers stopped at the handover having
    /// reported every byte they wrote, so the backend writes each pending byte exactly once.
    pub open spec fn spec_resumed_writes(pre: Connections, post: Connections, first: Output) -> bool {
        &&& post.spec_outputs().len() > pre.spec_outputs().len()
        &&& post.spec_outputs().subrange(0, pre.spec_outputs().len() as int) == pre.spec_outputs()
        &&& post.spec_outputs()[pre.spec_outputs().len() as int] == first
        &&& forall|k: int| pre.spec_outputs().len() + 1 <= k < post.spec_outputs().len() ==>
            match #[trigger] post.spec_outputs()[k] {
                Output::Write(write) =>
                    pre.spec_cstate(write.spec_connection()) == ConnState::Open
                    && write.spec_offset() == pre.spec_tx_off(write.spec_connection())
                    && write.spec_bytes() == pre.spec_tx_buf(write.spec_connection()).subrange(
                        write.spec_offset() as int,
                        pre.spec_tx_buf(write.spec_connection()).len() as int,
                    )
                    && write.spec_bytes().len() > 0,
                _ => false,
            }
    }

    /// `DaemonExecFinish` in `Connections.tla` (C3: preserves every listener, conn, and buffer,
    /// then prompts the OS backend to resume any pending outbound writes).
    pub open spec fn spec_daemon_exec_finish(
        pre: Connections,
        post: Connections,
        exec_count: u64,
    ) -> bool {
        &&& pre.spec_execing()
        &&& exec_count == pre.spec_exec_count()
        &&& !post.spec_execing()
        &&& post.spec_intake_open()
        &&& post.spec_taking() == 0
        &&& post.spec_dialing() == 0
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& Self::spec_resumed_writes(
            pre,
            post,
            Output::ExecFinished { exec_count: pre.spec_exec_count() },
        )
    }

    /// `DaemonExecCancel` in `Connections.tla`: an exec whose handover began did not replace this
    /// image, which goes on with the machine it handed over (C3: preserves every listener,
    /// conn, and buffer). Its intake stays stopped (C4) until `ResumeIntake` gives the listeners
    /// back, and its OS backend, whose writers stopped at the handover, is prompted to resume
    /// every pending outbound write.
    pub open spec fn spec_daemon_exec_cancel(
        pre: Connections,
        post: Connections,
        exec_count: u64,
    ) -> bool {
        &&& pre.spec_execing()
        &&& exec_count == pre.spec_exec_count()
        &&& !post.spec_execing()
        &&& Self::spec_intake_unchanged(pre, post)
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& Self::spec_durable_unchanged(pre, post)
        &&& Self::spec_engine_unchanged(pre, post)
        &&& Self::spec_resumed_writes(
            pre,
            post,
            Output::ExecCancelled { exec_count: pre.spec_exec_count() },
        )
    }

    /// `LoseEngine` in `Connections.tla` (C3: drops accept_flight, preserves all daemon buffers).
    pub open spec fn spec_lose_engine(pre: Connections, post: Connections) -> bool {
        let next_loss = spec_sat_inc_u64(pre.spec_loss_count());
        &&& pre.spec_engine_alive()
        &&& !post.spec_engine_alive()
        &&& post.spec_loss_count() == next_loss
        &&& post.spec_engine_gen() == pre.spec_engine_gen()
        &&& forall|c: ConnId| post.spec_flight(c).is_none()
        &&& forall|c: ConnId| post.spec_peek_off(c) == 0
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::EngineLost { loss_count: next_loss })
    }

    /// `RestartEngine` in `Connections.tla` (C3: increments generation, preserves all daemon buffers).
    pub open spec fn spec_restart_engine(pre: Connections, post: Connections) -> bool {
        let next_gen = spec_sat_inc_u64(pre.spec_engine_gen());
        &&& !pre.spec_engine_alive()
        &&& post.spec_engine_alive()
        &&& post.spec_engine_gen() == next_gen
        &&& post.spec_loss_count() == pre.spec_loss_count()
        &&& forall|c: ConnId| post.spec_flight(c) == pre.spec_flight(c)
        &&& forall|c: ConnId| post.spec_peek_off(c) == pre.spec_peek_off(c)
        &&& Self::spec_durable_unchanged(pre, post)
        &&& post.spec_execing() == pre.spec_execing()
        &&& post.spec_exec_count() == pre.spec_exec_count()
        &&& post.spec_outputs() == pre.spec_outputs().push(Output::EngineRestarted { generation: next_gen })
    }

    /// Stuttering fault refusal: leaves ALL daemon and engine state untouched and emits one `Output::Fault`.
    pub open spec fn spec_stutter_fault(pre: Connections, post: Connections) -> bool {
        &&& Self::spec_all_state_unchanged(pre, post)
        &&& post.spec_refusals() == spec_sat_inc_u64(pre.spec_refusals())
        &&& exists|f: ConnectionFault| post.spec_outputs() == pre.spec_outputs().push(Output::Fault(f))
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
    // Verified constructors and observers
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
        let mut sorted: Vec<ListenerId> = Vec::with_capacity(listeners.len());
        let mut i: usize = 0;
        while i < listeners.len()
            invariant
                i <= listeners@.len(),
                listeners_sorted(sorted@),
                sorted@.to_set() =~= listeners@.subrange(0, i as int).to_set(),
            decreases listeners@.len() - i,
        {
            let lid = listeners[i];
            listener_insert_sorted(&mut sorted, lid);
            proof {
                let next_sub = listeners@.subrange(0, (i + 1) as int);
                let prev_sub = listeners@.subrange(0, i as int);
                assert(next_sub =~= prev_sub.push(lid));
                assert forall|x: ListenerId|
                    next_sub.to_set().contains(x) <==> prev_sub.to_set().insert(lid).contains(x)
                by {
                    if next_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < next_sub.len() && next_sub[k] == x;
                        if k < i as int {
                            assert(prev_sub[k] == x);
                        }
                    }
                    if prev_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < prev_sub.len() && prev_sub[k] == x;
                        assert(next_sub[k] == x);
                    }
                    if x == lid {
                        assert(next_sub[i as int] == lid);
                    }
                };
            }
            i += 1;
        }
        proof {
            assert(listeners@.subrange(0, listeners@.len() as int) =~= listeners@);
        }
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
            assert forall|c: ConnId| !conns_to_map(res.connections@).dom().contains(c) by {
                lemma_conns_map_absent(res.connections@, c);
            };
            assert forall|c: ConnId| !#[trigger] ranges_contains(res.closed_ranges@, c) by {
                lemma_ranges_empty_absent(res.closed_ranges@, c);
            };
            assert forall|c: ConnId| !flights_to_map(res.accept_flight@).dom().contains(c) by {
                lemma_flights_map_absent(res.accept_flight@, c);
            };
            assert(res.ghost_rx_delivered@.dom() =~= conns_to_map(res.connections@).dom());
            assert(res.ghost_tx_written@.dom() =~= conns_to_map(res.connections@).dom());
        }
        res
    }

    /// Verified core restoration helper used by [`Connections::restore`]: the machine of the
    /// next image, in the middle of the exec's handover (`execing`, intake stopped, no take or
    /// accept outstanding, no output queued), with `listeners`, the live connections `entries`,
    /// the closed identity ranges `closed`, and the counters. When the parts are what
    /// [`Connections::snapshot`] hands over from a machine that keeps `inv`
    /// ([`lemma_inv_hands_over`]), the restored machine holds exactly those live connections,
    /// each with its offsets and buffered bytes, and exactly those closed identities; parts that
    /// are not are restored to the nearest state that keeps `inv`.
    #[verifier::rlimit(100)]
    fn restore_entries(
        listeners: Vec<ListenerId>,
        entries: Vec<(ConnId, ConnectionRecord)>,
        closed: Vec<(ConnId, ConnId)>,
        exec_count: u64,
        engine_alive: bool,
        engine_gen: EngineGen,
        loss_count: u64,
    ) -> (res: Self)
        ensures
            res.inv(),
            res.spec_execing(),
            !res.spec_intake_open(),
            res.spec_taking() == 0,
            res.spec_dialing() == 0,
            res.spec_listeners() =~= listeners@.to_set(),
            res.spec_exec_count() == exec_count,
            res.spec_engine_alive() == engine_alive,
            res.spec_engine_gen() == engine_gen,
            res.spec_loss_count() == loss_count,
            forall|c: ConnId| res.spec_flight(c).is_none(),
            forall|c: ConnId| res.spec_peek_off(c) == 0,
            res.spec_outputs() =~= Seq::<Output>::empty(),
            spec_handed_over(entries@, closed@) ==> {
                &&& conns_to_map(res.connections@) =~= conns_to_map(entries@)
                &&& res.closed_ranges@ =~= closed@
            },
    {
        let mut sorted_listeners: Vec<ListenerId> = Vec::with_capacity(listeners.len());
        let mut i: usize = 0;
        while i < listeners.len()
            invariant
                i <= listeners@.len(),
                listeners_sorted(sorted_listeners@),
                sorted_listeners@.to_set() =~= listeners@.subrange(0, i as int).to_set(),
            decreases listeners@.len() - i,
        {
            let lid = listeners[i];
            listener_insert_sorted(&mut sorted_listeners, lid);
            proof {
                let next_sub = listeners@.subrange(0, (i + 1) as int);
                let prev_sub = listeners@.subrange(0, i as int);
                assert(next_sub =~= prev_sub.push(lid));
                assert forall|x: ListenerId|
                    next_sub.to_set().contains(x) <==> prev_sub.to_set().insert(lid).contains(x)
                by {
                    if next_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < next_sub.len() && next_sub[k] == x;
                        if k < i as int {
                            assert(prev_sub[k] == x);
                        }
                    }
                    if prev_sub.to_set().contains(x) {
                        let k = choose|k: int| 0 <= k < prev_sub.len() && prev_sub[k] == x;
                        assert(next_sub[k] == x);
                    }
                    if x == lid {
                        assert(next_sub[i as int] == lid);
                    }
                };
            }
            i += 1;
        }
        proof {
            assert(listeners@.subrange(0, listeners@.len() as int) =~= listeners@);
        }

        // The closed identities first: a well-formed range set is adopted as it is, and a live
        // connection inside one of its ranges is not restored (identities are never reused).
        let ghost closed_given = closed@;
        let closed_ranges: Vec<(ConnId, ConnId)> = if ranges_check(&closed) {
            closed
        } else {
            Vec::new()
        };
        let ghost closed_view = closed_ranges@;
        proof {
            if !ranges_wf(closed_given) {
                assert(ranges_wf(closed_view)) by {
                    reveal(ranges_wf);
                };
                assert forall|c: ConnId| !#[trigger] ranges_contains(closed_view, c) by {
                    lemma_ranges_empty_absent(closed_view, c);
                };
            }
        }
        // A closed connection's history is ghost, and the image that closed it kept it.
        let ghost_closed: Ghost<Map<ConnId, GhostClosedRecord>> = Ghost(Map::empty());

        let mut sorted_conns: Vec<(ConnId, ConnectionRecord)> = Vec::with_capacity(entries.len());
        let mut ghost_rx_delivered: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let mut ghost_tx_written: Ghost<Map<ConnId, Seq<u8>>> = Ghost(Map::empty());
        let ghost handed = spec_handed_over(entries@, closed_given);
        let ghost given = entries@;

        proof {
            assert forall|c: ConnId| !conns_to_map(sorted_conns@).dom().contains(c) by {
                lemma_conns_map_absent(sorted_conns@, c);
            };
            assert(ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom());
            assert(ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom());
            assert(sorted_conns@ =~= given.subrange(0, 0));
        }

        let mut entries = entries;
        let n = entries.len();
        let mut j: usize = 0;
        while j < n
            invariant
                j <= n,
                entries@.len() == n,
                given.len() == n,
                forall|k: int| j <= k < n ==> entries@[k] == given[k],
                handed == spec_handed_over(given, closed_given),
                handed ==> closed_view == closed_given,
                closed_view == closed_ranges@,
                conns_sorted(sorted_conns@),
                ranges_wf(closed_ranges@),
                forall|c: ConnId|
                    !(conns_to_map(sorted_conns@).dom().contains(c)
                        && ranges_contains(closed_ranges@, c)),
                forall|c: ConnId|
                    ghost_closed@.dom().contains(c) ==> ranges_contains(closed_ranges@, c),
                forall|c: ConnId| ghost_closed@.dom().contains(c) ==> {
                    let g = #[trigger] ghost_closed@[c];
                    (g.rx_off as int) <= g.rx_buf.len() && (g.tx_off as int) <= g.tx_buf.len()
                },
                ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom(),
                ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom(),
                forall|k: int| 0 <= k < sorted_conns@.len() ==> {
                    let cid = (#[trigger] sorted_conns@[k]).0;
                    let r = sorted_conns@[k].1;
                    &&& r.state == ConnState::Open
                    &&& ghost_rx_delivered@.dom().contains(cid)
                    &&& ghost_rx_delivered@[cid].len() == r.rx_off as int
                    &&& ghost_tx_written@.dom().contains(cid)
                    &&& ghost_tx_written@[cid].len() == r.tx_off as int
                    &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                    &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
                },
                handed ==> conns_to_map(sorted_conns@) =~= conns_to_map(given.subrange(0, j as int)),
            decreases n - j,
        {
            let (cid, mut rec) = vec_replace(&mut entries, j, (0u64, ConnectionRecord::default()));
            proof {
                assert((cid, rec) == given[j as int]);
                if handed {
                    assert(given[j as int].1.state == ConnState::Open);
                    assert(!ranges_contains(closed_given, given[j as int].0));
                    lemma_conns_prefix_map(given, j as int);
                }
            }
            if matches!(rec.state, ConnState::Open) && range_contains(&closed_ranges, cid).is_err() {
                let max_rx_off = usize::MAX - rec.rx_buf.len();
                if rec.rx_off > max_rx_off {
                    rec.rx_off = max_rx_off;
                }
                let max_tx_off = usize::MAX - rec.tx_buf.len();
                if rec.tx_off > max_tx_off {
                    rec.tx_off = max_tx_off;
                }
                proof {
                    if handed {
                        assert(rec == given[j as int].1);
                    }
                }
                let ghost prev_conns = sorted_conns@;
                let ghost rx_prefix = Seq::new(rec.rx_off as nat, |_idx: int| 0u8);
                let ghost tx_prefix = Seq::new(rec.tx_off as nat, |_idx: int| 0u8);
                conn_upsert(&mut sorted_conns, cid, rec);
                ghost_rx_delivered = Ghost(ghost_rx_delivered@.insert(cid, rx_prefix));
                ghost_tx_written = Ghost(ghost_tx_written@.insert(cid, tx_prefix));
                proof {
                    assert(ghost_rx_delivered@.dom() =~= conns_to_map(sorted_conns@).dom());
                    assert(ghost_tx_written@.dom() =~= conns_to_map(sorted_conns@).dom());
                    assert forall|k: int| 0 <= k < sorted_conns@.len() implies {
                        let id = (#[trigger] sorted_conns@[k]).0;
                        let r = sorted_conns@[k].1;
                        &&& r.state == ConnState::Open
                        &&& ghost_rx_delivered@.dom().contains(id)
                        &&& ghost_rx_delivered@[id].len() == r.rx_off as int
                        &&& ghost_tx_written@.dom().contains(id)
                        &&& ghost_tx_written@[id].len() == r.tx_off as int
                        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
                    } by {
                        lemma_conns_map_at(sorted_conns@, k);
                        let id = sorted_conns@[k].0;
                        if id != cid {
                            lemma_conns_dom_index(prev_conns, id);
                            let old_k = choose|old_k: int|
                                0 <= old_k < prev_conns.len() && prev_conns[old_k].0 == id;
                            lemma_conns_map_at(prev_conns, old_k);
                            assert(prev_conns[old_k].0 == id);
                        }
                    };
                }
            }
            j += 1;
        }
        proof {
            assert(given.subrange(0, n as int) =~= given);
        }

        let res = Self {
            listeners: sorted_listeners,
            connections: sorted_conns,
            closed_ranges,
            execing: true,
            exec_count,
            intake_open: false,
            taking: 0,
            dialing: 0,
            engine_alive,
            engine_gen,
            loss_count,
            accept_flight: Vec::new(),
            outputs: FifoQueue::new(),
            refused: 0,
            ghost_rx_delivered,
            ghost_tx_written,
            ghost_closed,
        };
        proof {
            assert forall|c: ConnId| !flights_to_map(res.accept_flight@).dom().contains(c) by {
                lemma_flights_map_absent(res.accept_flight@, c);
            };
        }
        res
    }

    /// Active listening sockets (invariant C3: never dropped).
    pub fn listeners(&self) -> (res: ListenerSet)
        requires
            self.inv(),
        ensures
            res.set_view() =~= self.spec_listeners(),
    {
        ListenerSet {
            items: self.listeners.clone(),
        }
    }

    /// Lifecycle state of `connection`.
    pub fn state(&self, connection: ConnId) -> (res: ConnState)
        requires
            self.inv(),
        ensures
            res == self.spec_cstate(connection),
    {
        if conn_search(&self.connections, connection).is_ok() {
            ConnState::Open
        } else if range_contains(&self.closed_ranges, connection).is_ok() {
            ConnState::Closed
        } else {
            ConnState::Unused
        }
    }

    /// Number of currently live (`ConnState::Open`) connections held in runtime memory.
    pub fn live_count(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res as nat == self.spec_live_count(),
    {
        self.connections.len()
    }

    /// All open connection identifiers in ascending order.
    pub fn open_connections(&self) -> (res: Vec<ConnId>)
        requires
            self.inv(),
        ensures
            forall|i: int, j: int| 0 <= i < j < res@.len() ==> res@[i] < res@[j],
            forall|c: ConnId| res@.to_set().contains(c) <==> self.spec_cstate(c) == ConnState::Open,
    {
        let mut out: Vec<ConnId> = Vec::with_capacity(self.connections.len());
        let mut i: usize = 0;
        while i < self.connections.len()
            invariant
                i <= self.connections@.len(),
                self.inv(),
                out@.len() == i,
                forall|a: int| 0 <= a < i ==> out@[a] == self.connections@[a].0,
                forall|a: int, b: int| 0 <= a < b < out@.len() ==> out@[a] < out@[b],
            decreases self.connections@.len() - i,
        {
            let cid = self.connections[i].0;
            out.push(cid);
            proof {
                assert forall|a: int, b: int| 0 <= a < b < out@.len() implies out@[a] < out@[b] by {
                    assert(out@[a] == self.connections@[a].0);
                    assert(out@[b] == self.connections@[b].0);
                };
            }
            i += 1;
        }
        proof {
            assert forall|c: ConnId| out@.to_set().contains(c) <==> self.spec_cstate(c) == ConnState::Open by {
                if out@.to_set().contains(c) {
                    let k = choose|k: int| 0 <= k < out@.len() && out@[k] == c;
                    assert(self.connections@[k].0 == c);
                    lemma_conns_map_at(self.connections@, k);
                }
                if self.spec_cstate(c) == ConnState::Open {
                    assert(conns_to_map(self.connections@).dom().contains(c));
                    lemma_conns_dom_index(self.connections@, c);
                    let k = choose|k: int| 0 <= k < self.connections@.len() && self.connections@[k].0 == c;
                    assert(out@[k] == c);
                }
            };
        }
        out
    }

    /// Live unconsumed receive buffer of `connection` (drained on `AcceptCommit`, empty once closed).
    pub fn rx_buf(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_rx_buf(connection).subrange(
                    self.spec_rx_off(connection) as int,
                    self.spec_rx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => {
                proof {
                    self.lemma_inv_conn_at(idx as int);
                    lemma_conns_map_at(self.connections@, idx as int);
                }
                self.connections[idx].1.rx_buf.as_slice()
            }
            Err(_) => &[],
        }
    }

    /// Cumulative committed `Handler::accept` byte offset of a live connection (`0` if not open).
    pub fn rx_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==> res == self.spec_rx_off(connection),
            self.spec_cstate(connection) != ConnState::Open ==> res == 0,
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => self.connections[idx].1.rx_off,
            Err(_) => 0,
        }
    }

    /// Unconsumed inbound bytes waiting in the live receive buffer for `Handler::accept`.
    pub fn unread(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_rx_buf(connection).subrange(
                    self.spec_rx_off(connection) as int,
                    self.spec_rx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        self.rx_buf(connection)
    }

    /// Live unwritten send buffer of `connection` (drained on `Written`, empty once closed).
    pub fn tx_buf(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_tx_buf(connection).subrange(
                    self.spec_tx_off(connection) as int,
                    self.spec_tx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => {
                proof {
                    self.lemma_inv_conn_at(idx as int);
                    lemma_conns_map_at(self.connections@, idx as int);
                }
                self.connections[idx].1.tx_buf.as_slice()
            }
            Err(_) => &[],
        }
    }

    /// Cumulative committed OS socket write byte offset of a live connection (`0` if not open).
    pub fn tx_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==> res == self.spec_tx_off(connection),
            self.spec_cstate(connection) != ConnState::Open ==> res == 0,
    {
        match conn_search(&self.connections, connection) {
            Ok(idx) => self.connections[idx].1.tx_off,
            Err(_) => 0,
        }
    }

    /// Unflushed outbound bytes waiting in the live send buffer to be written to the OS socket.
    pub fn pending_write(&self, connection: ConnId) -> (res: &[u8])
        requires
            self.inv(),
        ensures
            self.spec_cstate(connection) == ConnState::Open ==>
                res@ =~= self.spec_tx_buf(connection).subrange(
                    self.spec_tx_off(connection) as int,
                    self.spec_tx_buf(connection).len() as int,
                ),
            self.spec_cstate(connection) != ConnState::Open ==> res@ =~= Seq::empty(),
    {
        self.tx_buf(connection)
    }

    /// Whether an engine process is currently alive.
    pub fn engine_alive(&self) -> (res: bool)
        ensures
            res == self.spec_engine_alive(),
    {
        self.engine_alive
    }

    /// Current engine generation number.
    pub fn engine_gen(&self) -> (res: EngineGen)
        ensures
            res == self.spec_engine_gen(),
    {
        self.engine_gen
    }

    /// Whether a daemon `exec` handover is currently in progress.
    pub fn execing(&self) -> (res: bool)
        ensures
            res == self.spec_execing(),
    {
        self.execing
    }

    /// Whether takes from the listeners' backlogs are granted (`Take`).
    pub fn intake_open(&self) -> (res: bool)
        ensures
            res == self.spec_intake_open(),
    {
        self.intake_open
    }

    /// Granted takes not yet settled by an `Accept` or an `Untake`: zero once an exec's stopped
    /// intake holds every connection the backend took.
    pub fn taking(&self) -> (res: u64)
        ensures
            res == self.spec_taking(),
    {
        self.taking
    }

    /// Dials asked and not yet settled by an `Establish` or a `DialFailed`: zero once an exec's
    /// stopped intake holds every connection the backend dialed.
    pub fn dialing(&self) -> (res: u64)
        ensures
            res == self.spec_dialing(),
    {
        self.dialing
    }

    /// Number of daemon `exec` handovers started so far.
    pub fn exec_count(&self) -> (res: u64)
        ensures
            res == self.spec_exec_count(),
    {
        self.exec_count
    }

    /// Number of engine losses observed so far.
    pub fn loss_count(&self) -> (res: u64)
        ensures
            res == self.spec_loss_count(),
    {
        self.loss_count
    }

    /// Number of inputs refused so far (each answered by one [`Output::Fault`] and no state
    /// change), among them every response that answers nothing the machine asked for.
    pub fn refusals(&self) -> (res: u64)
        ensures
            res == self.spec_refusals(),
    {
        self.refused
    }

    /// Current in-flight `Handler::accept` record for `connection`, if any.
    pub fn accept_flight(&self, connection: ConnId) -> (res: Option<AcceptFlight>)
        requires
            self.inv(),
        ensures
            res == self.spec_flight(connection),
    {
        match flight_search(&self.accept_flight, connection) {
            Ok(idx) if self.accept_flight[idx].1.peek_off < self.accept_flight[idx].1.len => {
                Some(self.accept_flight[idx].1)
            },
            _ => None,
        }
    }

    /// Unread bytes of `connection` the current engine generation's handler already peeked in
    /// calls that answered `NeedMore` (Linux `SO_PEEK_OFF`): the next call offers more than
    /// these and hands only the bytes past them. 0 once a commit, a close or the engine's loss
    /// ended the peek.
    pub fn peek_off(&self, connection: ConnId) -> (res: usize)
        requires
            self.inv(),
        ensures
            res == self.spec_peek_off(connection),
    {
        match flight_search(&self.accept_flight, connection) {
            Ok(idx) => self.accept_flight[idx].1.peek_off,
            Err(_) => 0,
        }
    }

    /// Verifies the local runtime invariants (`TypeOK`, `C1_InboundOrder`, `C2_OutboundOrder`,
    /// `FlightInv`, live/closed disjointness). Proven always `true` whenever `self.inv()` holds.
    pub fn invariants_hold(&self) -> (ok: bool)
        requires
            self.inv(),
        ensures
            ok,
    {
        let mut i: usize = 0;
        while i < self.connections.len()
            invariant
                i <= self.connections@.len(),
                self.inv(),
            decreases self.connections@.len() - i,
        {
            let cid = self.connections[i].0;
            let rec = &self.connections[i].1;
            proof {
                self.lemma_inv_conn_at(i as int);
                lemma_conns_map_at(self.connections@, i as int);
            }
            if !matches!(rec.state, ConnState::Open)
                || range_contains(&self.closed_ranges, cid).is_ok()
                || rec.rx_off > usize::MAX - rec.rx_buf.len()
                || rec.tx_off > usize::MAX - rec.tx_buf.len()
            {
                return false;
            }
            if let Ok(fi) = flight_search(&self.accept_flight, cid) {
                let flight = self.accept_flight[fi].1;
                proof {
                    self.lemma_inv_flight_at(fi as int);
                }
                if !self.engine_alive
                    || flight.generation != self.engine_gen
                    || flight.off != rec.rx_off
                    || flight.len == 0
                    || flight.peek_off > flight.len
                    || flight.len > rec.rx_buf.len()
                {
                    return false;
                }
            }
            i += 1;
        }
        let mut f: usize = 0;
        while f < self.accept_flight.len()
            invariant
                f <= self.accept_flight@.len(),
                self.inv(),
            decreases self.accept_flight@.len() - f,
        {
            let cid = self.accept_flight[f].0;
            let flight = self.accept_flight[f].1;
            proof {
                self.lemma_inv_flight_at(f as int);
            }
            let Ok(ci) = conn_search(&self.connections, cid) else {
                return false;
            };
            let rec = &self.connections[ci].1;
            if !self.engine_alive
                || !matches!(rec.state, ConnState::Open)
                || flight.generation != self.engine_gen
                || flight.off != rec.rx_off
                || flight.len == 0
                || flight.peek_off > flight.len
                || flight.len > rec.rx_buf.len()
            {
                return false;
            }
            f += 1;
        }
        true
    }

    // -----------------------------------------------------------------------
    // Verified action handlers (1-to-1 with `Connections.tla`)
    // -----------------------------------------------------------------------

    proof fn lemma_inv_conn_at(&self, i: int)
        requires
            self.spec_inv(),
            0 <= i < self.connections@.len(),
        ensures
            self.connections@[i].1.state == ConnState::Open,
            self.ghost_rx_delivered@.dom().contains(self.connections@[i].0),
            self.ghost_rx_delivered@[self.connections@[i].0].len()
                == self.connections@[i].1.rx_off as int,
            self.ghost_tx_written@.dom().contains(self.connections@[i].0),
            self.ghost_tx_written@[self.connections@[i].0].len()
                == self.connections@[i].1.tx_off as int,
            (self.connections@[i].1.rx_off as int) + self.connections@[i].1.rx_buf@.len()
                <= usize::MAX as int,
            (self.connections@[i].1.tx_off as int) + self.connections@[i].1.tx_buf@.len()
                <= usize::MAX as int,
    {
        let cid = self.connections@[i].0;
        let r = self.connections@[i].1;
        assert(r.state == ConnState::Open
            && self.ghost_rx_delivered@.dom().contains(cid)
            && self.ghost_tx_written@.dom().contains(cid));
    }

    proof fn lemma_inv_flight_at(&self, i: int)
        requires
            self.spec_inv(),
            0 <= i < self.accept_flight@.len(),
        ensures
            self.engine_alive,
            conns_to_map(self.connections@).dom().contains(self.accept_flight@[i].0),
            conns_to_map(self.connections@)[self.accept_flight@[i].0].state == ConnState::Open,
            self.accept_flight@[i].1.generation == self.engine_gen,
            self.accept_flight@[i].1.off
                == conns_to_map(self.connections@)[self.accept_flight@[i].0].rx_off,
            self.accept_flight@[i].1.len >= 1,
            self.accept_flight@[i].1.peek_off <= self.accept_flight@[i].1.len,
            (self.accept_flight@[i].1.len as int)
                <= conns_to_map(self.connections@)[self.accept_flight@[i].0].rx_buf@.len(),
    {
        let cid = self.accept_flight@[i].0;
        let fl = self.accept_flight@[i].1;
        assert(conns_to_map(self.connections@).dom().contains(cid) && fl.len >= 1);
    }

    fn fault(&mut self, fault: ConnectionFault)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self)),
    {
        let ghost f = fault;
        self.outputs.push_back(Output::Fault(fault));
        self.refused = self.refused.saturating_add(1);
        proof {
            assert(Self::spec_all_state_unchanged(*old(self), *self));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Fault(f)));
        }
    }

    fn handle_accept(&mut self, listener: ListenerId, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept(*old(self), *final(self), listener, connection),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        if listener_search(&self.listeners, listener).is_err() {
            self.fault(ConnectionFault::UnknownListener(listener));
            return;
        }
        if !matches!(self.state(connection), ConnState::Unused) {
            self.fault(ConnectionFault::ConnectionAlreadyUsed(connection));
            return;
        }
        // C4: the connection settles the take the backend was granted before it took it.
        if self.taking == 0 {
            self.fault(ConnectionFault::NotTaken(listener));
            return;
        }
        self.taking = self.taking - 1;
        let rec = ConnectionRecord {
            state: ConnState::Open,
            rx_buf: Vec::new(),
            rx_off: 0,
            tx_buf: Vec::new(),
            tx_off: 0,
        };
        conn_upsert(&mut self.connections, connection, rec);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.insert(connection, Seq::empty()));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.insert(connection, Seq::empty()));
        self.outputs.push_back(Output::Accepted(Accepted {
            listener,
            connection,
        }));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_conns_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                if id != connection {
                    lemma_conns_dom_index(old(self).connections@, id);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                        && old(self).connections@[old_i].0 == id;
                    lemma_conns_map_at(old(self).connections@, old_i);
                    old(self).lemma_inv_conn_at(old_i);
                }
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
            };
            assert(self.spec_rx_buf(connection) =~= Seq::empty());
            assert(self.spec_tx_buf(connection) =~= Seq::empty());
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Accepted(Accepted { listener, connection })));
            assert(Self::spec_accept(*old(self), *self, listener, connection));
        }
    }

    fn handle_connect(&mut self, address: String)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_connect(*old(self), *final(self), address),
    {
        // C4: no dial begins once an exec stopped the intake, so the handover settles them all.
        if self.execing || !self.intake_open {
            self.fault(ConnectionFault::IntakeStopped);
            return;
        }
        if self.dialing == u64::MAX {
            self.fault(ConnectionFault::TooManyDials);
            return;
        }
        self.dialing = self.dialing + 1;
        self.outputs.push_back(Output::Connect(Dial { address }));
    }

    fn handle_establish(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_establish(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        if !matches!(self.state(connection), ConnState::Unused) {
            self.fault(ConnectionFault::ConnectionAlreadyUsed(connection));
            return;
        }
        // C4: the connection settles the dial the backend was asked before it dialed.
        if self.dialing == 0 {
            self.fault(ConnectionFault::NoDial);
            return;
        }
        self.dialing = self.dialing - 1;
        let rec = ConnectionRecord {
            state: ConnState::Open,
            rx_buf: Vec::new(),
            rx_off: 0,
            tx_buf: Vec::new(),
            tx_off: 0,
        };
        conn_upsert(&mut self.connections, connection, rec);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.insert(connection, Seq::empty()));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.insert(connection, Seq::empty()));
        self.outputs.push_back(Output::Established(Established { connection }));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_conns_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                if id != connection {
                    lemma_conns_dom_index(old(self).connections@, id);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                        && old(self).connections@[old_i].0 == id;
                    lemma_conns_map_at(old(self).connections@, old_i);
                    old(self).lemma_inv_conn_at(old_i);
                }
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
            };
            assert(self.spec_rx_buf(connection) =~= Seq::empty());
            assert(self.spec_tx_buf(connection) =~= Seq::empty());
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Established(Established { connection })));
            assert(Self::spec_establish(*old(self), *self, connection));
        }
    }

    fn handle_dial_failed(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_dial_failed(*old(self), *final(self)),
    {
        if self.dialing == 0 {
            self.fault(ConnectionFault::NoDial);
            return;
        }
        self.dialing = self.dialing - 1;
    }

    fn handle_read(&mut self, connection: ConnId, bytes: Vec<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_socket_read(*old(self), *final(self), connection, bytes@),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        let Ok(idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        proof {
            self.lemma_inv_conn_at(idx as int);
        }
        let cur_total = self.connections[idx].1.rx_off + self.connections[idx].1.rx_buf.len();
        if bytes.len() > usize::MAX - cur_total {
            self.fault(ConnectionFault::AcceptExceedsBuffer {
                connection,
                requested: bytes.len(),
                available: usize::MAX - cur_total,
            });
            return;
        }
        let ghost old_rec = self.connections@[idx as int].1;
        let ghost bytes_ghost = bytes@;
        let mut entry = vec_replace(&mut self.connections, idx, (0u64, ConnectionRecord::default()));
        append_vec(&mut entry.1.rx_buf, bytes);
        let ghost new_rec = entry.1;
        self.connections.set(idx, entry);
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@ + bytes_ghost);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_conns_set_map(old(self).connections@, self.connections@, idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            let pre_del = spec_stream(old(self).ghost_rx_delivered@, connection);
            assert(pre_del + (old_rec.rx_buf@ + bytes_ghost) =~= (pre_del + old_rec.rx_buf@) + bytes_ghost);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection) + bytes_ghost);
            assert(Self::spec_socket_read(*old(self), *self, connection, bytes_ghost));
        }
    }

    fn handle_accept_start(&mut self, connection: ConnId, len: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_start(*old(self), *final(self), connection, len),
    {
        if !self.engine_alive {
            self.fault(ConnectionFault::EngineNotAlive);
            return;
        }
        if len == 0 {
            self.fault(ConnectionFault::EmptyAccept(connection));
            return;
        }
        let Ok(idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        // The bytes the handler already peeked: an entry still in flight refuses a second call,
        // and the entry of a call that answered `NeedMore` states where this call's segment
        // starts.
        let peek_off = match flight_search(&self.accept_flight, connection) {
            Ok(f_idx) => {
                let entry = self.accept_flight[f_idx].1;
                if entry.peek_off < entry.len {
                    self.fault(ConnectionFault::AcceptAlreadyInFlight(connection));
                    return;
                }
                entry.peek_off
            },
            Err(_) => 0,
        };
        // C5: a call hands at least one byte the handler has not peeked; one over the bytes it
        // already answered `NeedMore` for would hand it nothing new.
        if len <= peek_off {
            self.fault(ConnectionFault::EmptyAccept(connection));
            return;
        }
        let rx_off = self.connections[idx].1.rx_off;
        let available = self.connections[idx].1.rx_buf.len();
        if len > available {
            self.fault(ConnectionFault::AcceptExceedsBuffer {
                connection,
                requested: len,
                available,
            });
            return;
        }
        let flight = AcceptFlight {
            generation: self.engine_gen,
            off: rx_off,
            peek_off,
            len,
        };
        flight_upsert(&mut self.accept_flight, connection, flight);
        proof {
            old(self).lemma_inv_conn_at(idx as int);
            lemma_conns_map_at(self.connections@, idx as int);
        }
        // C5: the segment starts at the peek offset, so the handler's peeked bytes followed by
        // the segment are the unread prefix of `len` bytes.
        let bytes = clone_bytes(vstd::slice::slice_subrange(
            self.connections[idx].1.rx_buf.as_slice(),
            peek_off,
            len,
        ));
        let ghost bytes_val = bytes;
        self.outputs.push_back(Output::Call(Call {
            connection,
            generation: self.engine_gen,
            offset: rx_off,
            peek_off,
            bytes,
        }));
        proof {
            let pre_del = spec_stream(old(self).ghost_rx_delivered@, connection);
            let unread = self.connections@[idx as int].1.rx_buf@;
            assert(pre_del.len() == rx_off as int);
            assert((pre_del + unread).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ) =~= unread.subrange(peek_off as int, len as int));
            assert(bytes_val@ =~= old(self).spec_rx_buf(connection).subrange(
                rx_off as int + peek_off as int,
                rx_off as int + len as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Call(Call {
                connection,
                generation: old(self).engine_gen,
                offset: rx_off,
                peek_off,
                bytes: bytes_val,
            })));
            assert(old(self).spec_peek_off(connection) == peek_off);
            assert(old(self).spec_flight(connection).is_none());
            assert forall|c: ConnId| self.spec_peek_off(c) == old(self).spec_peek_off(c) by {};
            assert forall|c: ConnId| c != connection implies self.spec_flight(c) == old(self).spec_flight(c) by {};
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_flights_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                if cid == connection {
                    lemma_conns_map_at(self.connections@, idx as int);
                } else {
                    lemma_flights_dom_index(old(self).accept_flight@, cid);
                    let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                        && old(self).accept_flight@[old_i].0 == cid;
                    lemma_flights_map_at(old(self).accept_flight@, old_i);
                    old(self).lemma_inv_flight_at(old_i);
                }
            };
        }
    }

    fn handle_accept_need_more(&mut self, connection: ConnId, generation: EngineGen)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_need_more(*old(self), *final(self), connection, generation),
    {
        if !self.engine_alive {
            self.fault(ConnectionFault::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(f_idx) = flight_search(&self.accept_flight, connection) else {
            self.fault(ConnectionFault::NoAcceptInFlight(connection));
            return;
        };
        let flight = self.accept_flight[f_idx].1;
        // An entry whose handler peeked all its bytes is no call in flight.
        if flight.peek_off >= flight.len {
            self.fault(ConnectionFault::NoAcceptInFlight(connection));
            return;
        }
        if flight.generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: flight.generation,
            });
            return;
        }
        // The handler peeked the call's `len` bytes and keeps them: the next call hands only
        // what follows them.
        proof {
            self.lemma_inv_flight_at(f_idx as int);
        }
        let peeked = AcceptFlight {
            generation: flight.generation,
            off: flight.off,
            peek_off: flight.len,
            len: flight.len,
        };
        flight_upsert(&mut self.accept_flight, connection, peeked);
        proof {
            assert(old(self).spec_flight(connection) == Some(flight));
            assert(self.spec_peek_off(connection) == flight.len);
            assert(self.spec_flight(connection).is_none());
            assert forall|c: ConnId| c != connection implies {
                &&& self.spec_flight(c) == old(self).spec_flight(c)
                &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
            } by {};
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_flights_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                lemma_flights_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_flights_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
        }
    }

    fn handle_accept_commit(&mut self, connection: ConnId, generation: EngineGen, consumed: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_accept_commit(*old(self), *final(self), connection, generation, consumed),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionFault::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let Ok(f_idx) = flight_search(&self.accept_flight, connection) else {
            self.fault(ConnectionFault::NoAcceptInFlight(connection));
            return;
        };
        let flight = self.accept_flight[f_idx].1;
        // An entry whose handler peeked all its bytes is no call in flight.
        if flight.peek_off >= flight.len {
            self.fault(ConnectionFault::NoAcceptInFlight(connection));
            return;
        }
        if flight.generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: flight.generation,
            });
            return;
        }
        let rx_off = self.connections[c_idx].1.rx_off;
        if flight.off != rx_off {
            self.fault(ConnectionFault::AcceptOffsetMismatch {
                connection,
                expected: rx_off,
                found: flight.off,
            });
            return;
        }
        if consumed == 0 {
            self.fault(ConnectionFault::EmptyAccept(connection));
            return;
        }
        let available_buf = self.connections[c_idx].1.rx_buf.len();
        let max_allowed = if flight.len < available_buf {
            flight.len
        } else {
            available_buf
        };
        if consumed > max_allowed {
            self.fault(ConnectionFault::AcceptExceedsBuffer {
                connection,
                requested: consumed,
                available: max_allowed,
            });
            return;
        }

        // All preconditions verified: atomically clear in-flight accept (which ends the
        // handler's peek: it drops the frame the commit consumed from), drain consumed prefix
        // from runtime `rx_buf`, advance `rx_off`, and emit C1 delivery witness.
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        flight_remove(&mut self.accept_flight, connection);
        let ghost old_rec = self.connections@[c_idx as int].1;
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        let chunk = take_prefix(&mut entry.1.rx_buf, consumed);
        entry.1.rx_off = flight.off + consumed;
        let ghost new_rec = entry.1;
        let ghost chunk_ghost = chunk;
        self.connections.set(c_idx, entry);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.insert(connection, old_del + chunk_ghost@));
        self.outputs.push_back(Output::Delivered(Delivered {
            connection,
            offset: flight.off,
            bytes: chunk,
        }));
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(chunk_ghost@ =~= old_rec.rx_buf@.subrange(0, consumed as int));
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@.subrange(consumed as int, old_rec.rx_buf@.len() as int));
            assert(new_rec.rx_off as int == flight.off as int + consumed as int);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_conns_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_flights_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
                lemma_flights_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_flights_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
            assert((old_del + chunk_ghost@) + new_rec.rx_buf@ =~= old_del + old_rec.rx_buf@);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection));
            assert(chunk_ghost@ =~= old(self).spec_rx_buf(connection).subrange(
                flight.off as int,
                flight.off as int + consumed as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Delivered(Delivered {
                connection,
                offset: flight.off,
                bytes: chunk_ghost,
            })));
            assert(self.spec_peek_off(connection) == 0);
            assert forall|c: ConnId| c != connection implies {
                &&& self.spec_flight(c) == old(self).spec_flight(c)
                &&& self.spec_peek_off(c) == old(self).spec_peek_off(c)
            } by {};
            assert(Self::spec_accept_commit(*old(self), *self, connection, generation, consumed));
        }
    }

    fn handle_respond(&mut self, connection: ConnId, generation: EngineGen, bytes: Vec<u8>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_handler_respond(*old(self), *final(self), connection, generation, bytes),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        if !self.engine_alive {
            self.fault(ConnectionFault::EngineNotAlive);
            return;
        }
        if generation != self.engine_gen {
            self.fault(ConnectionFault::StaleGeneration {
                connection,
                expected: self.engine_gen,
                found: generation,
            });
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        if bytes.len() == 0 {
            proof {
                assert(Self::spec_handler_respond(*old(self), *self, connection, generation, bytes));
            }
            return;
        }
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let offset = self.connections[c_idx].1.tx_off + self.connections[c_idx].1.tx_buf.len();
        if bytes.len() > usize::MAX - offset {
            self.fault(ConnectionFault::WriteExceedsBuffer {
                connection,
                requested: bytes.len(),
                available: usize::MAX - offset,
            });
            return;
        }
        let ghost old_rec = self.connections@[c_idx as int].1;
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        append_bytes(&mut entry.1.tx_buf, bytes.as_slice());
        let ghost new_rec = entry.1;
        self.connections.set(c_idx, entry);
        let ghost bytes_ghost = bytes@;
        let ghost bytes_val = bytes;
        self.outputs.push_back(Output::Write(Write {
            connection,
            offset,
            bytes,
        }));
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@ + bytes_ghost);
            assert(new_rec.tx_off == old_rec.tx_off);
            lemma_conns_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            let pre_wr = spec_stream(old(self).ghost_tx_written@, connection);
            assert(pre_wr + (old_rec.tx_buf@ + bytes_ghost) =~= (pre_wr + old_rec.tx_buf@) + bytes_ghost);
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection) + bytes_ghost);
            assert(offset as int == old(self).spec_tx_buf(connection).len());
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Write(Write {
                connection,
                offset,
                bytes: bytes_val,
            })));
            assert(Self::spec_handler_respond(*old(self), *self, connection, generation, bytes_val));
        }
    }

    fn handle_written(&mut self, connection: ConnId, offset: usize, count: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_socket_write(*old(self), *final(self), connection, offset, count),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        let committed = self.connections[c_idx].1.tx_off;
        // The report answers the write the machine handed at its committed offset: one of an
        // earlier handing, already reported, or of bytes never handed, is refused.
        if offset != committed {
            self.fault(ConnectionFault::WriteOffsetMismatch {
                connection,
                expected: committed,
                found: offset,
            });
            return;
        }
        let pending = self.connections[c_idx].1.tx_buf.len();
        if count == 0 || count > pending {
            self.fault(ConnectionFault::WriteExceedsBuffer {
                connection,
                requested: count,
                available: pending,
            });
            return;
        }
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let ghost old_rec = self.connections@[c_idx as int].1;
        let ghost old_wr = self.ghost_tx_written@[connection];
        let mut entry = vec_replace(&mut self.connections, c_idx, (0u64, ConnectionRecord::default()));
        let chunk = take_prefix(&mut entry.1.tx_buf, count);
        entry.1.tx_off = offset + count;
        let ghost new_rec = entry.1;
        let ghost chunk_ghost = chunk;
        self.connections.set(c_idx, entry);
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.insert(connection, old_wr + chunk_ghost@));
        self.outputs.push_back(Output::Flushed {
            connection,
            offset,
            bytes: chunk,
        });
        proof {
            assert(new_rec.state == ConnState::Open);
            assert(new_rec.rx_buf@ =~= old_rec.rx_buf@);
            assert(new_rec.rx_off == old_rec.rx_off);
            assert(chunk_ghost@ =~= old_rec.tx_buf@.subrange(0, count as int));
            assert(new_rec.tx_buf@ =~= old_rec.tx_buf@.subrange(count as int, old_rec.tx_buf@.len() as int));
            assert(new_rec.tx_off as int == offset as int + count as int);
            lemma_conns_set_map(old(self).connections@, self.connections@, c_idx as int, connection, new_rec);
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                old(self).lemma_inv_conn_at(i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                old(self).lemma_inv_flight_at(i);
            };
            assert((old_wr + chunk_ghost@) + new_rec.tx_buf@ =~= old_wr + old_rec.tx_buf@);
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection));
            assert(chunk_ghost@ =~= old(self).spec_tx_buf(connection).subrange(
                offset as int,
                offset as int + count as int,
            ));
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::Flushed {
                connection,
                offset,
                bytes: chunk_ghost,
            }));
            assert(Self::spec_socket_write(*old(self), *self, connection, offset, count));
        }
    }

    fn handle_write_error(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_write_error(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        if self.connections[c_idx].1.tx_buf.is_empty() {
            self.fault(ConnectionFault::NothingPendingToWrite(connection));
            return;
        }
        // C2: never silently drop unwritten outbound bytes; close and evict the connection instead.
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let ghost old_wr = self.ghost_tx_written@[connection];
        let (_, _old_rec) = conn_remove_at(&mut self.connections, c_idx);
        let ghost closed_hist = GhostClosedRecord {
            rx_buf: old_del + _old_rec.rx_buf@,
            rx_off: _old_rec.rx_off,
            tx_buf: old_wr + _old_rec.tx_buf@,
            tx_off: _old_rec.tx_off,
        };
        range_insert(&mut self.closed_ranges, connection);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.remove(connection));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.remove(connection));
        self.ghost_closed = Ghost(self.ghost_closed@.insert(connection, closed_hist));
        flight_remove(&mut self.accept_flight, connection);
        self.outputs.push_back(Output::Close(Close { connection }));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_conns_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                assert(id != connection);
                lemma_conns_dom_index(old(self).connections@, id);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                    && old(self).connections@[old_i].0 == id;
                lemma_conns_map_at(old(self).connections@, old_i);
                old(self).lemma_inv_conn_at(old_i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_flights_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
                lemma_flights_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_flights_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
            assert(self.spec_cstate(connection) == ConnState::Closed);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection));
            assert(self.spec_rx_off(connection) == old(self).spec_rx_off(connection));
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection));
            assert(self.spec_tx_off(connection) == old(self).spec_tx_off(connection));
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Close(Close { connection })));
            assert(Self::spec_write_error(*old(self), *self, connection));
        }
    }

    fn handle_close(&mut self, connection: ConnId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_close_conn(*old(self), *final(self), connection),
    {
        if self.execing {
            self.fault(ConnectionFault::ExecInProgress);
            return;
        }
        let Ok(c_idx) = conn_search(&self.connections, connection) else {
            self.fault(ConnectionFault::ConnectionNotOpen(connection));
            return;
        };
        proof {
            self.lemma_inv_conn_at(c_idx as int);
        }
        let ghost old_del = self.ghost_rx_delivered@[connection];
        let ghost old_wr = self.ghost_tx_written@[connection];
        let (_, _old_rec) = conn_remove_at(&mut self.connections, c_idx);
        let ghost closed_hist = GhostClosedRecord {
            rx_buf: old_del + _old_rec.rx_buf@,
            rx_off: _old_rec.rx_off,
            tx_buf: old_wr + _old_rec.tx_buf@,
            tx_off: _old_rec.tx_off,
        };
        range_insert(&mut self.closed_ranges, connection);
        self.ghost_rx_delivered = Ghost(self.ghost_rx_delivered@.remove(connection));
        self.ghost_tx_written = Ghost(self.ghost_tx_written@.remove(connection));
        self.ghost_closed = Ghost(self.ghost_closed@.insert(connection, closed_hist));
        flight_remove(&mut self.accept_flight, connection);
        self.outputs.push_back(Output::Close(Close { connection }));
        proof {
            assert(self.ghost_rx_delivered@.dom() =~= conns_to_map(self.connections@).dom());
            assert(self.ghost_tx_written@.dom() =~= conns_to_map(self.connections@).dom());
            assert forall|i: int| 0 <= i < self.connections@.len() implies {
                let id = (#[trigger] self.connections@[i]).0;
                let r = self.connections@[i].1;
                &&& r.state == ConnState::Open
                &&& self.ghost_rx_delivered@.dom().contains(id)
                &&& self.ghost_rx_delivered@[id].len() == r.rx_off as int
                &&& self.ghost_tx_written@.dom().contains(id)
                &&& self.ghost_tx_written@[id].len() == r.tx_off as int
                &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
                &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
            } by {
                lemma_conns_map_at(self.connections@, i);
                let id = self.connections@[i].0;
                assert(id != connection);
                lemma_conns_dom_index(old(self).connections@, id);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).connections@.len()
                    && old(self).connections@[old_i].0 == id;
                lemma_conns_map_at(old(self).connections@, old_i);
                old(self).lemma_inv_conn_at(old_i);
            };
            assert forall|i: int| 0 <= i < self.accept_flight@.len() implies {
                let cid = (#[trigger] self.accept_flight@[i]).0;
                let fl = self.accept_flight@[i].1;
                &&& self.engine_alive
                &&& conns_to_map(self.connections@).dom().contains(cid)
                &&& conns_to_map(self.connections@)[cid].state == ConnState::Open
                &&& fl.generation == self.engine_gen
                &&& fl.off == conns_to_map(self.connections@)[cid].rx_off
                &&& fl.len >= 1
                &&& fl.peek_off <= fl.len
                &&& (fl.len as int) <= conns_to_map(self.connections@)[cid].rx_buf@.len()
            } by {
                lemma_flights_map_at(self.accept_flight@, i);
                let cid = self.accept_flight@[i].0;
                assert(cid != connection);
                lemma_flights_dom_index(old(self).accept_flight@, cid);
                let old_i = choose|old_i: int| 0 <= old_i < old(self).accept_flight@.len()
                    && old(self).accept_flight@[old_i].0 == cid;
                lemma_flights_map_at(old(self).accept_flight@, old_i);
                old(self).lemma_inv_flight_at(old_i);
            };
            assert(self.spec_cstate(connection) == ConnState::Closed);
            assert(self.spec_rx_buf(connection) =~= old(self).spec_rx_buf(connection));
            assert(self.spec_rx_off(connection) == old(self).spec_rx_off(connection));
            assert(self.spec_tx_buf(connection) =~= old(self).spec_tx_buf(connection));
            assert(self.spec_tx_off(connection) == old(self).spec_tx_off(connection));
            assert(self.spec_outputs()
                =~= old(self).spec_outputs().push(Output::Close(Close { connection })));
            assert(Self::spec_close_conn(*old(self), *self, connection));
        }
    }

    fn handle_take(&mut self, listener: ListenerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_take(*old(self), *final(self), listener),
    {
        if self.execing || !self.intake_open {
            self.fault(ConnectionFault::IntakeStopped);
            return;
        }
        if listener_search(&self.listeners, listener).is_err() {
            self.fault(ConnectionFault::UnknownListener(listener));
            return;
        }
        if self.taking == u64::MAX {
            self.fault(ConnectionFault::TooManyTakes);
            return;
        }
        self.taking = self.taking + 1;
        self.outputs.push_back(Output::Grant(Grant { listener }));
    }

    fn handle_untake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_untake(*old(self), *final(self)),
    {
        if self.taking == 0 {
            self.fault(ConnectionFault::NoTake);
            return;
        }
        self.taking = self.taking - 1;
    }

    fn handle_stop_intake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_stop_intake(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionFault::AlreadyExecing);
            return;
        }
        self.intake_open = false;
    }

    fn handle_resume_intake(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_resume_intake(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionFault::AlreadyExecing);
            return;
        }
        self.intake_open = true;
    }

    fn handle_daemon_exec_start(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_start(*old(self), *final(self)),
    {
        if self.execing {
            self.fault(ConnectionFault::AlreadyExecing);
            return;
        }
        // C4: the handover holds every connection taken or dialed: the intake is stopped, and
        // every take and dial settled.
        if self.intake_open || self.taking != 0 || self.dialing != 0 {
            self.fault(ConnectionFault::IntakeOpen);
            return;
        }
        // C3: preserve every listener, connection, rx_buf/rx_off, and tx_buf/tx_off verbatim.
        self.execing = true;
        self.exec_count = self.exec_count.saturating_add(1);
        self.outputs.push_back(Output::Handover(Handover {
            exec_count: self.exec_count,
        }));
    }

    fn handle_daemon_exec_finish(&mut self, exec_count: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_finish(*old(self), *final(self), exec_count),
    {
        if !self.execing || exec_count != self.exec_count {
            self.fault(ConnectionFault::NotExecing);
            return;
        }
        self.execing = false;
        // The image that goes on with the deployment takes from its inherited listeners.
        self.intake_open = true;
        self.push_resumed_writes(Output::ExecFinished { exec_count });
    }

    fn handle_daemon_exec_cancel(&mut self, exec_count: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_daemon_exec_cancel(*old(self), *final(self), exec_count),
    {
        if !self.execing || exec_count != self.exec_count {
            self.fault(ConnectionFault::NotExecing);
            return;
        }
        // The intake stays stopped: the exec's stop gives the listeners back (`ResumeIntake`).
        self.execing = false;
        self.push_resumed_writes(Output::ExecCancelled { exec_count });
    }

    /// Queues `first`, then a `Write` of every open connection's unwritten bytes in ascending
    /// `ConnId` order, changing nothing else ([`Self::spec_resumed_writes`]): what the image that
    /// goes on with the machine after an exec's handover asks of its OS backend.
    fn push_resumed_writes(&mut self, first: Output)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).listeners@ =~= old(self).listeners@,
            final(self).connections@ =~= old(self).connections@,
            final(self).closed_ranges@ =~= old(self).closed_ranges@,
            final(self).ghost_rx_delivered@ =~= old(self).ghost_rx_delivered@,
            final(self).ghost_tx_written@ =~= old(self).ghost_tx_written@,
            final(self).ghost_closed@ =~= old(self).ghost_closed@,
            final(self).execing == old(self).execing,
            final(self).exec_count == old(self).exec_count,
            final(self).intake_open == old(self).intake_open,
            final(self).taking == old(self).taking,
            final(self).dialing == old(self).dialing,
            final(self).engine_alive == old(self).engine_alive,
            final(self).engine_gen == old(self).engine_gen,
            final(self).loss_count == old(self).loss_count,
            final(self).accept_flight@ =~= old(self).accept_flight@,
            final(self).refused == old(self).refused,
            Self::spec_resumed_writes(*old(self), *final(self), first),
    {
        let ghost pre_out_len = old(self).outputs.view().len();
        let ghost first_val = first;
        self.outputs.push_back(first);

        let n = self.connections.len();
        let mut i: usize = 0;
        while i < n
            invariant
                i <= n,
                n == self.connections@.len(),
                self.inv(),
                self.execing == old(self).execing,
                self.exec_count == old(self).exec_count,
                self.intake_open == old(self).intake_open,
                self.taking == old(self).taking,
                self.dialing == old(self).dialing,
                self.listeners@ =~= old(self).listeners@,
                self.connections@ =~= old(self).connections@,
                self.closed_ranges@ =~= old(self).closed_ranges@,
                self.ghost_rx_delivered@ =~= old(self).ghost_rx_delivered@,
                self.ghost_tx_written@ =~= old(self).ghost_tx_written@,
                self.ghost_closed@ =~= old(self).ghost_closed@,
                self.engine_alive == old(self).engine_alive,
                self.engine_gen == old(self).engine_gen,
                self.loss_count == old(self).loss_count,
                self.accept_flight@ =~= old(self).accept_flight@,
                self.refused == old(self).refused,
                pre_out_len == old(self).outputs.view().len(),
                self.outputs.view().len() > pre_out_len,
                self.outputs.view().subrange(0, pre_out_len as int) =~= old(self).outputs.view(),
                self.outputs.view()[pre_out_len as int] == first_val,
                forall|k: int| pre_out_len + 1 <= k < self.outputs.view().len() ==>
                    match #[trigger] self.outputs.view()[k] {
                        Output::Write(write) =>
                            old(self).spec_cstate(write.connection) == ConnState::Open
                            && write.offset == old(self).spec_tx_off(write.connection)
                            && write.bytes@ =~= old(self).spec_tx_buf(write.connection).subrange(
                                write.offset as int,
                                old(self).spec_tx_buf(write.connection).len() as int,
                            )
                            && write.bytes@.len() > 0,
                        _ => false,
                    },
            decreases n - i,
        {
            let cid = self.connections[i].0;
            let tx_off = self.connections[i].1.tx_off;
            if !self.connections[i].1.tx_buf.is_empty() {
                let bytes = clone_bytes(self.connections[i].1.tx_buf.as_slice());
                proof {
                    lemma_conns_map_at(self.connections@, i as int);
                    self.lemma_inv_conn_at(i as int);
                }
                let ghost prev_outs = self.outputs.view();
                self.outputs.push_back(Output::Write(Write {
                    connection: cid,
                    offset: tx_off,
                    bytes,
                }));
                proof {
                    assert forall|k: int| pre_out_len + 1 <= k < self.outputs.view().len() implies
                        match #[trigger] self.outputs.view()[k] {
                            Output::Write(write) =>
                                old(self).spec_cstate(write.connection) == ConnState::Open
                                && write.offset == old(self).spec_tx_off(write.connection)
                                && write.bytes@ =~= old(self).spec_tx_buf(write.connection).subrange(
                                    write.offset as int,
                                    old(self).spec_tx_buf(write.connection).len() as int,
                                )
                                && write.bytes@.len() > 0,
                            _ => false,
                        }
                    by {
                        if k < prev_outs.len() {
                            assert(self.outputs.view()[k] == prev_outs[k]);
                        }
                    };
                }
            }
            i += 1;
        }
    }

    fn handle_lose_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_lose_engine(*old(self), *final(self)),
    {
        if !self.engine_alive {
            self.fault(ConnectionFault::EngineNotAlive);
            return;
        }
        // C3: drop all engine in-flight accept state, preserve every daemon-held buffer and offset.
        self.engine_alive = false;
        self.loss_count = self.loss_count.saturating_add(1);
        self.accept_flight.clear();
        self.outputs.push_back(Output::EngineLost {
            loss_count: self.loss_count,
        });
        proof {
            assert forall|c: ConnId| !flights_to_map(self.accept_flight@).dom().contains(c) by {
                lemma_flights_map_absent(self.accept_flight@, c);
            };
        }
    }

    fn handle_restart_engine(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_stutter_fault(*old(self), *final(self))
                || Self::spec_restart_engine(*old(self), *final(self)),
    {
        if self.engine_alive {
            self.fault(ConnectionFault::EngineAlreadyAlive);
            return;
        }
        // Since `!old(self).engine_alive`, `old(self).inv()` guarantees `accept_flight` is empty,
        // so advancing `engine_gen` preserves `FlightInv` vacuously.
        proof {
            assert(self.accept_flight@.len() == 0) by {
                if self.accept_flight@.len() > 0 {
                    self.lemma_inv_flight_at(0);
                    assert(self.engine_alive);
                }
            };
        }
        self.engine_alive = true;
        self.engine_gen = self.engine_gen.saturating_add(1);
        self.outputs.push_back(Output::EngineRestarted {
            generation: self.engine_gen,
        });
        proof {
            assert(self.spec_outputs() =~= old(self).spec_outputs().push(Output::EngineRestarted {
                generation: self.engine_gen,
            }));
        }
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

// ---------------------------------------------------------------------------
// Full Connections.tla ghost safety theorems (C1, C2, C3 & SurvivalAction)
// ---------------------------------------------------------------------------

/// Full observable `Connections.tla` state pairing [`Connections`] with the initial listener set
/// (`Listeners`) and the accumulated observable byte streams (`delivered`, `written`).
pub ghost struct ConnectionsModel {
    pub state: Connections,
    pub init_listeners: Set<ListenerId>,
    pub delivered: Map<ConnId, Seq<u8>>,
    pub written: Map<ConnId, Seq<u8>>,
    /// The bytes each connection's handler holds of the frame it was handed (`peeked` in
    /// `Connections.tla`): a call's handler keeps the first `peek_off` bytes it holds and appends
    /// the call's segment; a commit, a close and the engine's loss drop them.
    pub peeked: Map<ConnId, Seq<u8>>,
}

/// C1 (`C1_InboundOrder` in `ConnectionsSafety.tla`): for every connection `c`,
/// `rx_off <= rx_buf.len()` and `delivered[c] == rx_buf[c][..rx_off[c]]`.
pub open spec fn spec_c1_inbound_order(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        &&& (m.state.spec_rx_off(c) as int) <= m.state.spec_rx_buf(c).len()
        &&& spec_stream(m.delivered, c) == m.state.spec_delivered(c)
    }
}

/// C2 (`C2_OutboundOrder` in `ConnectionsSafety.tla`): for every connection `c`,
/// `tx_off <= tx_buf.len()` and `written[c] == tx_buf[c][..tx_off[c]]`.
pub open spec fn spec_c2_outbound_order(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        &&& (m.state.spec_tx_off(c) as int) <= m.state.spec_tx_buf(c).len()
        &&& spec_stream(m.written, c) == m.state.spec_written(c)
    }
}

/// C3 (`C3_ListenersKept` in `ConnectionsSafety.tla`): listeners never change from `Listeners`.
pub open spec fn spec_c3_listeners_kept(m: ConnectionsModel) -> bool {
    m.state.spec_listeners() == m.init_listeners
}

/// C3 (`SurvivalAction` in `ConnectionsSafety.tla`): daemon `exec` and engine loss/restart lose
/// no listener, no open connection, and no received/queued bytes or offsets; `rx_buf` and `tx_buf`
/// only grow by prefix extension across every transition.
pub open spec fn spec_c3_survival(pre: Connections, post: Connections) -> bool {
    &&& post.spec_listeners() == pre.spec_listeners()
    &&& ((post.spec_execing() != pre.spec_execing() || post.spec_engine_alive() != pre.spec_engine_alive())
        ==> Connections::spec_durable_unchanged(pre, post))
    &&& forall|c: ConnId|
        spec_is_prefix(pre.spec_rx_buf(c), post.spec_rx_buf(c))
        && spec_is_prefix(pre.spec_tx_buf(c), post.spec_tx_buf(c))
}

/// C5 (`C5_PeekedPrefix` in `ConnectionsSafety.tla`): for every connection `c`, the bytes its
/// handler holds are exactly the unread bytes from `rx_off` (no byte handed twice, none skipped,
/// none committed before), and the machine's peek offset counts no more bytes than it holds, so
/// a call's segment always continues the handler's frame.
pub open spec fn spec_c5_peeked_prefix(m: ConnectionsModel) -> bool {
    forall|c: ConnId| {
        let held = #[trigger] spec_stream(m.peeked, c);
        let off = m.state.spec_rx_off(c) as int;
        &&& (m.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= m.state.spec_rx_buf(c).len()
        &&& held == m.state.spec_rx_buf(c).subrange(off, off + held.len())
    }
}

/// C5 (`C5_NewBytes` in `ConnectionsSafety.tla`): a call in flight offers more bytes than its
/// handler peeked, so it hands at least one byte new to the handler.
pub open spec fn spec_c5_new_bytes(m: ConnectionsModel) -> bool {
    forall|c: ConnId| #[trigger] m.state.spec_flight(c).is_some()
        ==> m.state.spec_peek_off(c) < m.state.spec_flight(c).unwrap().len
}

/// The handler of a call in flight holds exactly the call's frame (`PeekInv` in
/// `ConnectionsInductive.tla`).
pub open spec fn spec_peek_frame(m: ConnectionsModel) -> bool {
    forall|c: ConnId| #[trigger] m.state.spec_flight(c).is_some()
        ==> spec_stream(m.peeked, c).len() == m.state.spec_flight(c).unwrap().len as int
}

/// Combined inductive invariant (`IndInv` in `ConnectionsInductive.tla`).
pub open spec fn spec_model_inv(m: ConnectionsModel) -> bool {
    &&& m.state.inv()
    &&& spec_c1_inbound_order(m)
    &&& spec_c2_outbound_order(m)
    &&& spec_c3_listeners_kept(m)
    &&& spec_c5_peeked_prefix(m)
    &&& spec_peek_frame(m)
}

/// Initial model predicate (`Init` in `Connections.tla`).
pub open spec fn spec_model_init(m: ConnectionsModel) -> bool {
    &&& m.state.inv()
    &&& Connections::spec_init(m.state, m.init_listeners)
    &&& m.delivered == Map::empty()
    &&& m.written == Map::empty()
    &&& m.peeked == Map::empty()
}

/// Model transition coupling `Connections::spec_next` with `delivered` and `written` accumulation.
pub closed spec fn spec_model_next(
    pre: ConnectionsModel,
    post: ConnectionsModel,
    input: Input,
) -> bool {
    &&& post.init_listeners == pre.init_listeners
    &&& post.state.inv()
    &&& Connections::spec_next(pre.state, post.state, input)
    &&& if Connections::spec_stutter_fault(pre.state, post.state) {
        post.delivered == pre.delivered && post.written == pre.written && post.peeked == pre.peeked
    } else {
        match input {
            Input::AcceptStart { connection, len } => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(
                    connection,
                    spec_handed_frame(pre.state, pre.peeked, connection, len),
                )
            }
            Input::AcceptCommit(commit) => {
                let connection = commit.spec_connection();
                let consumed = commit.spec_consumed();
                &&& Connections::spec_accept_commit(
                    pre.state,
                    post.state,
                    connection,
                    commit.spec_generation(),
                    consumed,
                )
                &&& {
                    let off = pre.state.spec_rx_off(connection) as int;
                    let chunk = pre.state.spec_rx_buf(connection).subrange(off, off + consumed as int);
                    post.delivered == pre.delivered.insert(
                        connection,
                        spec_stream(pre.delivered, connection) + chunk,
                    )
                }
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(connection, Seq::empty())
            }
            Input::Written(written) => {
                let connection = written.spec_connection();
                let count = written.spec_count();
                &&& Connections::spec_socket_write(
                    pre.state,
                    post.state,
                    connection,
                    written.spec_offset(),
                    count,
                )
                &&& post.delivered == pre.delivered
                &&& {
                    let off = pre.state.spec_tx_off(connection) as int;
                    let chunk = pre.state.spec_tx_buf(connection).subrange(off, off + count as int);
                    post.written == pre.written.insert(
                        connection,
                        spec_stream(pre.written, connection) + chunk,
                    )
                }
                &&& post.peeked == pre.peeked
            }
            Input::WriteError(failed) => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(failed.spec_connection(), Seq::empty())
            }
            Input::Close { connection } => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == pre.peeked.insert(connection, Seq::empty())
            }
            Input::LoseEngine => {
                &&& post.delivered == pre.delivered
                &&& post.written == pre.written
                &&& post.peeked == Map::<ConnId, Seq<u8>>::empty()
            }
            _ => post.delivered == pre.delivered && post.written == pre.written && post.peeked == pre.peeked,
        }
    }
}

/// What a call of `AcceptStart(connection, len)` leaves its handler holding: the first
/// `peek_off` bytes it held (all it holds, should it hold fewer), then the call's segment, the
/// unread bytes from `rx_off + peek_off` to `rx_off + len`.
pub open spec fn spec_handed_frame(
    pre: Connections,
    peeked: Map<ConnId, Seq<u8>>,
    connection: ConnId,
    len: usize,
) -> Seq<u8> {
    let held = spec_stream(peeked, connection);
    let peek_off = pre.spec_peek_off(connection) as int;
    let kept = if peek_off <= held.len() { peek_off } else { held.len() as int };
    let off = pre.spec_rx_off(connection) as int;
    held.subrange(0, kept) + pre.spec_rx_buf(connection).subrange(off + peek_off, off + len as int)
}

/// Initiation theorem (`Init => IndInv`, matching `ConnectionsProof.tla`).
pub proof fn lemma_conn_init_implies_inv(m: ConnectionsModel)
    requires
        spec_model_init(m),
    ensures
        spec_model_inv(m),
{
    assert forall|c: ConnId|
        (m.state.spec_rx_off(c) as int) <= m.state.spec_rx_buf(c).len()
        && spec_stream(m.delivered, c) =~= m.state.spec_delivered(c)
    by {};
    assert forall|c: ConnId|
        (m.state.spec_tx_off(c) as int) <= m.state.spec_tx_buf(c).len()
        && spec_stream(m.written, c) =~= m.state.spec_written(c)
    by {};
    assert forall|c: ConnId| {
        let held = #[trigger] spec_stream(m.peeked, c);
        let off = m.state.spec_rx_off(c) as int;
        &&& (m.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= m.state.spec_rx_buf(c).len()
        &&& held == m.state.spec_rx_buf(c).subrange(off, off + held.len())
    } by {
        assert(m.state.spec_rx_buf(c).subrange(0, 0) =~= Seq::<u8>::empty());
    };
}

/// Safety implication (`IndInv => C1 /\ C2 /\ C3_ListenersKept`, matching `ConnectionsProof.tla`).
pub proof fn lemma_conn_inv_implies_safety(m: ConnectionsModel)
    requires
        spec_model_inv(m),
    ensures
        spec_c1_inbound_order(m),
        spec_c2_outbound_order(m),
        spec_c3_listeners_kept(m),
        spec_c5_peeked_prefix(m),
        spec_c5_new_bytes(m),
{
}

/// Helper lemma: concatenating `buf[off..off+n]` onto `buf[0..off]` yields `buf[0..off+n]`
/// (`ConcatSubSeq` in `ConnectionsProof.tla`).
proof fn lemma_concat_subrange(buf: Seq<u8>, off: int, n: int)
    requires
        0 <= off,
        0 <= n,
        off + n <= buf.len(),
    ensures
        buf.subrange(0, off) + buf.subrange(off, off + n) =~= buf.subrange(0, off + n),
{
}

/// The connection whose durable state an input may change, when it changes one connection's
/// only; `None` for an input that changes no connection's buffers or state.
spec fn spec_touched(input: Input) -> Option<ConnId> {
    match input {
        Input::Accept(accepting) => Some(accepting.connection),
        Input::Establish(establishing) => Some(establishing.connection),
        Input::Read { connection, .. } => Some(connection),
        Input::AcceptCommit(commit) => Some(commit.connection),
        Input::Respond { connection, .. } => Some(connection),
        Input::Written(written) => Some(written.connection),
        Input::WriteError(failed) => Some(failed.connection),
        Input::Close { connection } => Some(connection),
        _ => None,
    }
}

/// Every connection but the one an accepted input touches keeps its durable state.
proof fn lemma_untouched_unchanged(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        !Connections::spec_stutter_fault(pre, post),
        spec_touched(input) != Some(c),
    ensures
        Connections::spec_conn_unchanged(pre, post, c),
{
    match input {
        Input::Take { .. } | Input::Untake(_) | Input::StopIntake | Input::ResumeIntake => {},
        Input::Accept(_) | Input::Connect { .. } | Input::Read { .. } => {},
        Input::Establish(_) | Input::DialFailed(_) => {},
        Input::AcceptStart { .. } | Input::AcceptNeedMore(_) | Input::AcceptCommit(_) => {},
        Input::Respond { .. } | Input::Written(_) | Input::WriteError(_) | Input::Close { .. } => {},
        Input::DaemonExecStart | Input::DaemonExecFinish(_) | Input::DaemonExecCancel(_) => {},
        Input::LoseEngine | Input::RestartEngine => {},
    }
}

/// Direct C3 survival theorem on every `Connections::spec_next` step (`C3_Survival`).
pub proof fn lemma_conn_step_c3_survival(pre: Connections, post: Connections, input: Input)
    requires
        pre.inv(),
        post.inv(),
        Connections::spec_next(pre, post, input),
    ensures
        spec_c3_survival(pre, post),
{
    assert forall|c: ConnId|
        spec_is_prefix(pre.spec_rx_buf(c), post.spec_rx_buf(c))
        && spec_is_prefix(pre.spec_tx_buf(c), post.spec_tx_buf(c))
    by {
        let rx0 = pre.spec_rx_buf(c);
        let tx0 = pre.spec_tx_buf(c);
        assert(rx0.subrange(0, rx0.len() as int) =~= rx0);
        assert(tx0.subrange(0, tx0.len() as int) =~= tx0);
        if Connections::spec_stutter_fault(pre, post) {
            assert(Connections::spec_conn_unchanged(pre, post, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre, post, input, c);
        } else {
            match input {
                Input::Read { connection, bytes } => {
                    assert((rx0 + bytes@).subrange(0, rx0.len() as int) =~= rx0);
                }
                Input::Respond { connection, bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre, post, c));
                    } else {
                        assert((tx0 + bytes@).subrange(0, tx0.len() as int) =~= tx0);
                    }
                }
                _ => {}
            }
        }
    };
}

/// Inductive step theorem (`IndInv /\ Next => IndInv' /\ C3_Survival`, matching `ConnectionsStep.tla`).
pub proof fn lemma_conn_next_preserves_inv(
    pre: ConnectionsModel,
    post: ConnectionsModel,
    input: Input,
)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
    ensures
        spec_model_inv(post),
        spec_c3_survival(pre.state, post.state),
{
    lemma_conn_step_c3_survival(pre.state, post.state, input);

    // Every connection satisfies `rx_off <= rx_buf.len()` and `tx_off <= tx_buf.len()` by `post.state.inv()`.
    assert forall|c: ConnId|
        (post.state.spec_rx_off(c) as int) <= post.state.spec_rx_buf(c).len()
        && (post.state.spec_tx_off(c) as int) <= post.state.spec_tx_buf(c).len()
    by {
        if conns_to_map(post.state.connections@).dom().contains(c) {
            lemma_conns_dom_index(post.state.connections@, c);
            let idx = choose|idx: int| 0 <= idx < post.state.connections@.len()
                && post.state.connections@[idx].0 == c;
            lemma_conns_map_at(post.state.connections@, idx);
            post.state.lemma_inv_conn_at(idx);
        } else if post.state.ghost_closed@.dom().contains(c) {
            let g = post.state.ghost_closed@[c];
            assert((g.rx_off as int) <= g.rx_buf.len() && (g.tx_off as int) <= g.tx_buf.len());
        }
    };

    // C1 (`delivered[c] == rx_buf[c][..rx_off[c]]`) and C2 (`written[c] == tx_buf[c][..tx_off[c]]`).
    assert forall|c: ConnId| spec_stream(post.delivered, c) == post.state.spec_delivered(c) by {
        assert(spec_stream(pre.delivered, c) == pre.state.spec_delivered(c));
        if Connections::spec_stutter_fault(pre.state, post.state) {
            assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre.state, post.state, input, c);
            match input {
                Input::AcceptCommit(_) | Input::Written(_) => {
                    assert(spec_stream(post.delivered, c) == spec_stream(pre.delivered, c));
                }
                _ => {}
            }
        } else {
            match input {
                Input::AcceptCommit(commit) => {
                    let consumed = commit.consumed;
                    let off = pre.state.spec_rx_off(c) as int;
                    let chunk = pre.state.spec_rx_buf(c).subrange(off, off + consumed as int);
                    lemma_concat_subrange(pre.state.spec_rx_buf(c), off, consumed as int);
                    assert(post.delivered.dom().contains(c));
                    assert(spec_stream(post.delivered, c) =~= spec_stream(pre.delivered, c) + chunk);
                    assert(post.state.spec_delivered(c)
                        =~= pre.state.spec_rx_buf(c).subrange(0, off + consumed as int));
                    assert(spec_stream(post.delivered, c) =~= post.state.spec_delivered(c));
                }
                Input::Read { connection, bytes } => {
                    let off = pre.state.spec_rx_off(c) as int;
                    assert((pre.state.spec_rx_buf(c) + bytes@).subrange(0, off)
                        =~= pre.state.spec_rx_buf(c).subrange(0, off));
                }
                Input::Respond { bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
                    }
                }
                _ => {}
            }
        }
    };

    assert forall|c: ConnId| spec_stream(post.written, c) == post.state.spec_written(c) by {
        assert(spec_stream(pre.written, c) == pre.state.spec_written(c));
        if Connections::spec_stutter_fault(pre.state, post.state) {
            assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        } else if spec_touched(input) != Some(c) {
            lemma_untouched_unchanged(pre.state, post.state, input, c);
            match input {
                Input::AcceptCommit(_) | Input::Written(_) => {
                    assert(spec_stream(post.written, c) == spec_stream(pre.written, c));
                }
                _ => {}
            }
        } else {
            match input {
                Input::Written(written) => {
                    let count = written.count;
                    let off = pre.state.spec_tx_off(c) as int;
                    let chunk = pre.state.spec_tx_buf(c).subrange(off, off + count as int);
                    lemma_concat_subrange(pre.state.spec_tx_buf(c), off, count as int);
                    assert(post.written.dom().contains(c));
                    assert(spec_stream(post.written, c) =~= spec_stream(pre.written, c) + chunk);
                    assert(post.state.spec_written(c)
                        =~= pre.state.spec_tx_buf(c).subrange(0, off + count as int));
                    assert(spec_stream(post.written, c) =~= post.state.spec_written(c));
                }
                Input::Respond { bytes, .. } => {
                    if bytes@.len() == 0 {
                        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
                    } else {
                        let off = pre.state.spec_tx_off(c) as int;
                        assert((pre.state.spec_tx_buf(c) + bytes@).subrange(0, off)
                            =~= pre.state.spec_tx_buf(c).subrange(0, off));
                    }
                }
                _ => {}
            }
        }
    };

    // C5 (`C5_PeekedPrefix`) and the handler's frame of a call in flight (`PeekInv`).
    assert forall|c: ConnId| {
        let held = #[trigger] spec_stream(post.peeked, c);
        let off = post.state.spec_rx_off(c) as int;
        &&& (post.state.spec_peek_off(c) as int) <= held.len()
        &&& off + held.len() <= post.state.spec_rx_buf(c).len()
        &&& held == post.state.spec_rx_buf(c).subrange(off, off + held.len())
    } by {
        lemma_peek_step_at(pre, post, input, c);
    };
    assert forall|c: ConnId| #[trigger] post.state.spec_flight(c).is_some() implies
        spec_stream(post.peeked, c).len() == post.state.spec_flight(c).unwrap().len as int
    by {
        lemma_peek_step_at(pre, post, input, c);
    };
}

/// The connection whose handler state (its call in flight, its peek offset and the bytes it
/// holds) an input may change, when it changes one connection's only; `None` for an input that
/// changes none, or every connection's (`LoseEngine`).
spec fn spec_peek_touched(input: Input) -> Option<ConnId> {
    match input {
        Input::AcceptStart { connection, .. } => Some(connection),
        Input::AcceptNeedMore(answer) => Some(answer.connection),
        Input::AcceptCommit(commit) => Some(commit.connection),
        Input::WriteError(failed) => Some(failed.connection),
        Input::Close { connection } => Some(connection),
        _ => None,
    }
}

spec fn spec_loses_engine(input: Input) -> bool {
    match input {
        Input::LoseEngine => true,
        _ => false,
    }
}

/// Every connection but the one an accepted input touches keeps its call in flight and its
/// peek offset, unless the input loses the engine.
proof fn lemma_untouched_peek(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        !Connections::spec_stutter_fault(pre, post),
        spec_peek_touched(input) != Some(c),
        !spec_loses_engine(input),
    ensures
        post.spec_flight(c) == pre.spec_flight(c),
        post.spec_peek_off(c) == pre.spec_peek_off(c),
{
    match input {
        Input::Take { .. } | Input::Untake(_) | Input::StopIntake | Input::ResumeIntake => {},
        Input::Accept(_) | Input::Connect { .. } | Input::Read { .. } => {},
        Input::Establish(_) | Input::DialFailed(_) => {},
        Input::AcceptStart { .. } | Input::AcceptNeedMore(_) | Input::AcceptCommit(_) => {},
        Input::Respond { .. } | Input::Written(_) | Input::WriteError(_) | Input::Close { .. } => {},
        Input::DaemonExecStart | Input::DaemonExecFinish(_) | Input::DaemonExecCancel(_) => {},
        Input::LoseEngine | Input::RestartEngine => {},
    }
}

/// Every connection but the one a `Read` grows or an `AcceptCommit` consumes from keeps its
/// receive stream and committed offset.
proof fn lemma_rx_kept(pre: Connections, post: Connections, input: Input, c: ConnId)
    requires
        Connections::spec_next(pre, post, input),
        match input {
            Input::Read { connection, .. } => connection != c,
            Input::AcceptCommit(commit) => commit.connection != c,
            _ => true,
        },
    ensures
        post.spec_rx_buf(c) == pre.spec_rx_buf(c),
        post.spec_rx_off(c) == pre.spec_rx_off(c),
{
    if Connections::spec_stutter_fault(pre, post) {
        assert(Connections::spec_conn_unchanged(pre, post, c));
    } else if spec_touched(input) != Some(c) {
        lemma_untouched_unchanged(pre, post, input, c);
    } else {
        match input {
            Input::Respond { bytes, .. } => {
                if bytes@.len() == 0 {
                    assert(Connections::spec_conn_unchanged(pre, post, c));
                }
            },
            _ => {},
        }
    }
}

/// C5 and the frame of a call in flight at connection `c` across one step of the model.
proof fn lemma_peek_step_at(pre: ConnectionsModel, post: ConnectionsModel, input: Input, c: ConnId)
    requires
        spec_model_inv(pre),
        spec_model_next(pre, post, input),
        forall|d: ConnId| (post.state.spec_rx_off(d) as int) <= #[trigger] post.state.spec_rx_buf(d).len(),
    ensures
        ({
            let held = spec_stream(post.peeked, c);
            let off = post.state.spec_rx_off(c) as int;
            &&& (post.state.spec_peek_off(c) as int) <= held.len()
            &&& off + held.len() <= post.state.spec_rx_buf(c).len()
            &&& held == post.state.spec_rx_buf(c).subrange(off, off + held.len())
            &&& (post.state.spec_flight(c).is_some()
                ==> held.len() == post.state.spec_flight(c).unwrap().len as int)
        }),
{
    let held = spec_stream(pre.peeked, c);
    let rx = pre.state.spec_rx_buf(c);
    let off = pre.state.spec_rx_off(c) as int;
    let post_rx = post.state.spec_rx_buf(c);
    let post_off = post.state.spec_rx_off(c) as int;
    assert((pre.state.spec_peek_off(c) as int) <= held.len());
    assert(off + held.len() <= rx.len());
    assert(held == rx.subrange(off, off + held.len()));
    if pre.state.spec_flight(c).is_some() {
        assert(held.len() == pre.state.spec_flight(c).unwrap().len as int);
    }
    assert(post_off <= post_rx.len());
    // The handler holds nothing: C5 holds of any receive stream past its committed offset.
    assert(post_rx.subrange(post_off, post_off) =~= Seq::<u8>::empty());

    if Connections::spec_stutter_fault(pre.state, post.state) {
        assert(Connections::spec_conn_unchanged(pre.state, post.state, c));
        return;
    }
    match input {
        Input::AcceptStart { connection, len } => {
            lemma_rx_kept(pre.state, post.state, input, c);
            if c == connection {
                let peek = pre.state.spec_peek_off(c) as int;
                let frame = spec_handed_frame(pre.state, pre.peeked, c, len);
                assert(spec_stream(post.peeked, c) == frame);
                assert(held.subrange(0, peek) =~= rx.subrange(off, off + peek));
                assert(frame =~= rx.subrange(off, off + len as int));
            } else {
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::AcceptNeedMore(answer) => {
            lemma_rx_kept(pre.state, post.state, input, c);
            if c != answer.connection {
                lemma_untouched_peek(pre.state, post.state, input, c);
            }
        },
        Input::AcceptCommit(commit) => {
            if c == commit.connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::WriteError(failed) => {
            if c == failed.connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::Close { connection } => {
            if c == connection {
                assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
                lemma_untouched_peek(pre.state, post.state, input, c);
                assert(spec_stream(post.peeked, c) == held);
            }
        },
        Input::LoseEngine => {
            assert(spec_stream(post.peeked, c) =~= Seq::<u8>::empty());
        },
        Input::Read { connection, bytes } => {
            lemma_untouched_peek(pre.state, post.state, input, c);
            if c == connection {
                assert(post_rx =~= rx + bytes@);
                assert((rx + bytes@).subrange(off, off + held.len()) =~= rx.subrange(off, off + held.len()));
            } else {
                lemma_rx_kept(pre.state, post.state, input, c);
            }
        },
        _ => {
            lemma_rx_kept(pre.state, post.state, input, c);
            lemma_untouched_peek(pre.state, post.state, input, c);
        },
    }
}

/// C2 write-error safety theorem: on a non-faulting `WriteError`, the connection transitions to
/// `Closed` without advancing `tx_off` (no unwritten bytes are silently dropped).
pub proof fn lemma_conn_write_error_closes_without_drop(
    pre: Connections,
    post: Connections,
    connection: ConnId,
)
    requires
        Connections::spec_write_error(pre, post, connection),
    ensures
        post.spec_cstate(connection) == ConnState::Closed,
        post.spec_tx_off(connection) == pre.spec_tx_off(connection),
        post.spec_written(connection) =~= pre.spec_written(connection),
        post.spec_flight(connection).is_none(),
{
}

/// C4 theorem: a daemon `exec` starts only once every connection the OS backend took from a
/// listener's backlog under a granted take, or dialed under a dial the machine asked for, is a
/// connection of the machine (or a dial that failed), so the handover's snapshot holds it, and no
/// take or dial is granted while the exec holds the machine: a client that connects meanwhile is
/// in the backlog of a listener the next image inherits.
pub proof fn lemma_conn_exec_holds_every_taken_connection(pre: Connections, post: Connections)
    requires
        pre.inv(),
        Connections::spec_daemon_exec_start(pre, post),
    ensures
        pre.spec_taking() == 0,
        pre.spec_dialing() == 0,
        !pre.spec_intake_open(),
        post.spec_taking() == 0,
        post.spec_dialing() == 0,
        !post.spec_intake_open(),
{
}

/// C4 theorem: no dial is asked while an exec holds the machine.
pub proof fn lemma_conn_no_dial_while_execing(pre: Connections, post: Connections, address: String)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::Connect { address }),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C4 theorem: no take is granted while an exec holds the machine.
pub proof fn lemma_conn_no_take_while_execing(pre: Connections, post: Connections, listener: ListenerId)
    requires
        pre.inv(),
        pre.spec_execing(),
        Connections::spec_next(pre, post, Input::Take { listener }),
    ensures
        Connections::spec_stutter_fault(pre, post),
{
}

/// C3 theorem across the process boundary: what [`Connections::snapshot`] hands over from a
/// machine that keeps `inv` (its live connections and closed identity ranges, which it copies)
/// is a handover `restore_entries` reproduces exactly (`spec_handed_over`), so the next image's
/// machine holds every live connection with its offsets and buffered bytes and every closed
/// identity of the image that executed it.
proof fn lemma_inv_hands_over(m: Connections)
    requires
        m.inv(),
    ensures
        spec_handed_over(m.connections@, m.closed_ranges@),
{
    assert forall|i: int| 0 <= i < m.connections@.len() implies {
        let r = (#[trigger] m.connections@[i]).1;
        &&& r.state == ConnState::Open
        &&& (r.rx_off as int) + r.rx_buf@.len() <= usize::MAX as int
        &&& (r.tx_off as int) + r.tx_buf@.len() <= usize::MAX as int
        &&& !ranges_contains(m.closed_ranges@, m.connections@[i].0)
    } by {
        m.lemma_inv_conn_at(i);
        lemma_conns_map_at(m.connections@, i);
    };
}

} // verus!

// ---------------------------------------------------------------------------
// Plain-Rust Display/Error, Debug/PartialEq, ListenerSet interop, and
// HandoffSnapshot boundary (outside `verus!`, zero `external_body`)
// ---------------------------------------------------------------------------

impl fmt::Debug for Connections {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connections")
.field("listeners", &self.listeners)
.field("connections", &self.connections)
.field("closed_ranges", &self.closed_ranges)
.field("execing", &self.execing)
.field("exec_count", &self.exec_count)
.field("engine_alive", &self.engine_alive)
.field("engine_gen", &self.engine_gen)
.field("loss_count", &self.loss_count)
.field("accept_flight", &self.accept_flight)
.field("outputs", &self.outputs)
.field("refused", &self.refused)
.finish()
    }
}

impl PartialEq for Connections {
    fn eq(&self, other: &Self) -> bool {
        self.listeners == other.listeners
            && self.connections == other.connections
            && self.closed_ranges == other.closed_ranges
            && self.execing == other.execing
            && self.exec_count == other.exec_count
            && self.engine_alive == other.engine_alive
            && self.engine_gen == other.engine_gen
            && self.loss_count == other.loss_count
            && self.accept_flight == other.accept_flight
            && self.outputs == other.outputs
            && self.refused == other.refused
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
            Self::EmptyAccept(id) => write!(f, "connection {id} accept requested zero bytes"),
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
                write!(f, "a connection of listener {listener} was accepted under no take")
            }
            Self::NoTake => f.write_str("a take was settled with none outstanding"),
            Self::TooManyTakes => f.write_str("too many takes are outstanding"),
            Self::IntakeOpen => {
                f.write_str("an exec started with the intake open or a take or dial outstanding")
            }
            Self::NoDial => f.write_str("a dial was settled with none outstanding"),
            Self::TooManyDials => f.write_str("too many dials are outstanding"),
            Self::EngineAlreadyAlive => f.write_str("engine is already alive"),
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

/// Durable daemon state serialized across in-place `exec` handovers (C3).
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Deserialize))]
pub struct HandoffSnapshot {
    pub listeners: Vec<ListenerId>,
    pub connections: BTreeMap<ConnId, ConnectionRecord>,
    /// Coalesced inclusive ranges `[lo, hi]` of closed connection identities, which the next
    /// image never reuses.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default))]
    pub closed: Vec<(ConnId, ConnId)>,
    pub exec_count: u64,
    pub engine_alive: bool,
    pub engine_gen: EngineGen,
    pub loss_count: u64,
}

impl Connections {
    /// Creates a new `Connections` machine with the initial active `listeners` (`Init` in
    /// `Connections.tla`).
    pub fn new(listeners: impl IntoIterator<Item = ListenerId>) -> Self {
        Self::from_listeners(listeners.into_iter().collect())
    }

    /// The daemon's durable state for the next image of the exec `handover` holds: the
    /// listeners, every live connection with its offsets and unconsumed/unwritten bytes, the
    /// closed connection identities, and the exec, engine and loss counters. Only a machine
    /// held for a handover is handed over.
    pub fn snapshot(&self, handover: &Handover) -> HandoffSnapshot {
        debug_assert_eq!(handover.exec_count, self.exec_count);
        HandoffSnapshot {
            listeners: self.listeners.clone(),
            connections: self.connections.iter().cloned().collect(),
            closed: self.closed_ranges.clone(),
            exec_count: self.exec_count,
            engine_alive: self.engine_alive,
            engine_gen: self.engine_gen,
            loss_count: self.loss_count,
        }
    }

    /// Restores the machine in the new daemon image during `exec` handover (`execing = true`,
    /// intake stopped), beside the [`Resumed`] whose [`Resumed::finished`] reports the image's
    /// adoption of the handed descriptors ([`Input::DaemonExecFinish`]). Restoring a
    /// [`Self::snapshot`] of a machine yields that machine's listeners, live connections with
    /// their offsets and buffered bytes, closed identities and counters exactly
    /// (`restore_entries`, `lemma_inv_hands_over`); no accept is in flight and no output queued.
    /// Nor did any handler peek a frame: the next image's backend holds none of the frames the
    /// image that executed it assembled, so its first call on a connection hands the whole
    /// frame with a peek offset of 0 (C5).
    pub fn restore(snapshot: HandoffSnapshot) -> (Self, Resumed) {
        let exec_count = snapshot.exec_count;
        let machine = Self::restore_entries(
            snapshot.listeners,
            snapshot.connections.into_iter().collect(),
            snapshot.closed,
            snapshot.exec_count,
            snapshot.engine_alive,
            snapshot.engine_gen,
            snapshot.loss_count,
        );
        (machine, Resumed { exec_count })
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

    /// The cumulative offset of the write's first byte in the connection's send stream.
    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// The socket wrote the first `count` bytes of this write (at most its bytes): the report of
    /// them, and the write of the bytes it left, if any, which the OS backend goes on with.
    pub fn wrote(self, count: usize) -> (Input, Option<Write>) {
        let count = count.min(self.bytes.len());
        let written = Input::Written(Written {
            connection: self.connection,
            offset: self.offset,
            count,
        });
        let rest = (count < self.bytes.len()).then(|| Write {
            connection: self.connection,
            offset: self.offset + count,
            bytes: self.bytes[count..].to_vec(),
        });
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
pub mod recorded {
    use super::*;

    pub fn untake(listener: ListenerId) -> Input {
        Input::Untake(Untaken { listener })
    }

    pub fn accept(listener: ListenerId, connection: ConnId) -> Input {
        Input::Accept(Accepting {
            listener,
            connection,
        })
    }

    pub fn need_more(connection: ConnId, generation: EngineGen) -> Input {
        Input::AcceptNeedMore(NeedMore {
            connection,
            generation,
        })
    }

    pub fn commit(connection: ConnId, generation: EngineGen, consumed: usize) -> Input {
        Input::AcceptCommit(Commit {
            connection,
            generation,
            consumed,
        })
    }

    pub fn written(connection: ConnId, offset: usize, count: usize) -> Input {
        Input::Written(Written {
            connection,
            offset,
            count,
        })
    }

    pub fn write_error(connection: ConnId) -> Input {
        Input::WriteError(WriteFailed { connection })
    }

    pub fn establish(connection: ConnId) -> Input {
        Input::Establish(Establishing { connection })
    }

    pub fn dial_failed(address: String) -> Input {
        Input::DialFailed(DialFailure { address })
    }

    pub fn exec_finish(exec_count: u64) -> Input {
        Input::DaemonExecFinish(Finishing { exec_count })
    }

    pub fn exec_cancel(exec_count: u64) -> Input {
        Input::DaemonExecCancel(Cancelled { exec_count })
    }

    pub fn grant(listener: ListenerId) -> Output {
        Output::Grant(Grant { listener })
    }

    pub fn accepted(listener: ListenerId, connection: ConnId) -> Output {
        Output::Accepted(Accepted {
            listener,
            connection,
        })
    }

    pub fn dial(address: String) -> Output {
        Output::Connect(Dial { address })
    }

    pub fn established(connection: ConnId) -> Output {
        Output::Established(Established { connection })
    }

    pub fn call(
        connection: ConnId,
        generation: EngineGen,
        offset: usize,
        peek_off: usize,
        bytes: Vec<u8>,
    ) -> Output {
        Output::Call(Call {
            connection,
            generation,
            offset,
            peek_off,
            bytes,
        })
    }

    pub fn delivered(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
        Output::Delivered(Delivered {
            connection,
            offset,
            bytes,
        })
    }

    pub fn write(connection: ConnId, offset: usize, bytes: Vec<u8>) -> Output {
        Output::Write(Write {
            connection,
            offset,
            bytes,
        })
    }

    pub fn close(connection: ConnId) -> Output {
        Output::Close(Close { connection })
    }

    pub fn handover(exec_count: u64) -> Output {
        Output::Handover(Handover { exec_count })
    }

    /// The handover permit of `exec_count`, for snapshotting a machine a trace replays.
    pub fn handover_permit(exec_count: u64) -> Handover {
        Handover { exec_count }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::{drain, replay};

    /// The one output `machine` queued.
    fn only(machine: &mut Connections) -> Output {
        let mut outputs = drain(machine);
        assert_eq!(outputs.len(), 1, "one output, got {outputs:?}");
        outputs.pop().unwrap()
    }

    /// Accepts `connection` from `listener`'s backlog through the take's grant.
    fn open(machine: &mut Connections, listener: ListenerId, connection: ConnId) {
        machine.take(Input::Take { listener });
        let Output::Grant(grant) = only(machine) else {
            panic!("a take is answered with a grant");
        };
        machine.take(grant.accepted(connection));
        let _ = drain(machine);
    }

    /// The handover of an exec, held once the intake stopped.
    fn hand_over(machine: &mut Connections) -> Handover {
        machine.take(Input::StopIntake);
        machine.take(Input::DaemonExecStart);
        let Output::Handover(handover) = only(machine) else {
            panic!("an exec's start is answered with a handover");
        };
        handover
    }

    /// An exec whose handover began and did not replace the image gives the image its machine
    /// back: every connection, offset and buffered byte as it was, the queued response bytes
    /// handed to the writers again from the committed offset, reading and committing allowed
    /// again, and the intake back once the exec's stop resumes it.
    /// C4: a dial is settled by the connection it established or by its failure, which opens no
    /// connection; once an exec stopped the intake no dial is asked, and the exec starts only
    /// once every dial asked before it settled.
    #[test]
    fn a_dial_settles_by_its_connection_or_its_failure_before_an_exec() {
        let mut machine = Connections::new([0]);
        machine.take(Input::Connect {
            address: "127.0.0.1:4317".to_owned(),
        });
        machine.take(Input::Connect {
            address: "127.0.0.1:5557".to_owned(),
        });
        let mut dials = drain(&mut machine).into_iter().map(|output| match output {
            Output::Connect(dial) => dial,
            other => panic!("expected a dial, got {other:?}"),
        });
        let (otlp, events) = (dials.next().unwrap(), dials.next().unwrap());
        assert_eq!(machine.dialing(), 2);

        machine.take(Input::StopIntake);
        machine.take(Input::Connect {
            address: "127.0.0.1:9000".to_owned(),
        });
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::IntakeStopped)]
        );
        machine.take(Input::DaemonExecStart);
        assert_eq!(drain(&mut machine), vec![Output::Fault(ConnectionFault::IntakeOpen)]);

        machine.take(otlp.established(1));
        assert_eq!(drain(&mut machine), vec![recorded::established(1)]);
        assert_eq!(machine.state(1), ConnState::Open);

        machine.take(events.failed());
        assert!(drain(&mut machine).is_empty());
        assert_eq!(machine.state(2), ConnState::Unused);
        assert_eq!(machine.dialing(), 0);

        machine.take(recorded::dial_failed("127.0.0.1:5557".to_owned()));
        assert_eq!(drain(&mut machine), vec![Output::Fault(ConnectionFault::NoDial)]);

        machine.take(Input::DaemonExecStart);
        assert_eq!(drain(&mut machine), vec![recorded::handover(1)]);
        assert!(machine.invariants_hold());
    }

    #[test]
    fn an_exec_that_does_not_happen_gives_the_machine_back() {
        let mut machine = Connections::new([1]);
        open(&mut machine, 1, 5);
        machine.take(Input::Read {
            connection: 5,
            bytes: b"GET / HTTP/1.1\r\n".to_vec(),
        });
        machine.take(Input::Respond {
            connection: 5,
            generation: 0,
            bytes: b"HTTP/1.1 200 OK\r\n\r\nbody".to_vec(),
        });
        let Output::Write(write) = only(&mut machine) else {
            panic!("a response is answered with a write");
        };
        // The socket wrote the response's head before the exec stopped its writer.
        let (written, rest) = write.wrote(19);
        machine.take(written);
        let _ = drain(&mut machine);
        assert!(rest.is_some());

        let handover = hand_over(&mut machine);
        // While the handover holds the machine nothing reads or writes: the next image would
        // resume from what the handover states.
        machine.take(Input::Read {
            connection: 5,
            bytes: b"host: x\r\n\r\n".to_vec(),
        });
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::ExecInProgress)]
        );

        machine.take(handover.failed());
        assert_eq!(
            drain(&mut machine),
            vec![
                Output::ExecCancelled { exec_count: 1 },
                recorded::write(5, 19, b"body".to_vec()),
            ]
        );
        assert!(!machine.execing());
        assert_eq!(machine.unread(5), b"GET / HTTP/1.1\r\n");
        assert_eq!(machine.tx_off(5), 19);

        // Bytes that waited in the socket meanwhile are read now.
        machine.take(Input::Read {
            connection: 5,
            bytes: b"host: x\r\n\r\n".to_vec(),
        });
        assert!(drain(&mut machine).is_empty());
        assert_eq!(machine.unread(5), b"GET / HTTP/1.1\r\nhost: x\r\n\r\n");

        // The intake stays stopped until the exec's stop gives the listeners back.
        machine.take(Input::Take { listener: 1 });
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::IntakeStopped)]
        );
        machine.take(Input::ResumeIntake);
        machine.take(Input::Take { listener: 1 });
        assert_eq!(drain(&mut machine), vec![recorded::grant(1)]);

        // A cancellation of the handover already cancelled answers nothing.
        let refused = machine.refusals();
        machine.take(recorded::exec_cancel(1));
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::NotExecing)]
        );
        assert_eq!(machine.refusals(), refused + 1);
        assert!(machine.invariants_hold());
    }

    /// The next image's machine holds what the handover handed over: every listener, every live
    /// connection with its offsets and buffered bytes, every closed identity (never reused), and
    /// the counters.
    #[test]
    fn restore_reproduces_the_handed_over_machine() {
        let mut machine = Connections::new([1, 2]);
        for connection in 1..=4 {
            open(&mut machine, 1, connection);
        }
        machine.take(Input::Close { connection: 2 });
        machine.take(Input::Close { connection: 3 });
        machine.take(Input::Read {
            connection: 1,
            bytes: b"abcdef".to_vec(),
        });
        machine.take(Input::AcceptStart {
            connection: 1,
            len: 6,
        });
        let _ = drain(&mut machine);
        machine.take(recorded::commit(1, 0, 2));
        machine.take(Input::Respond {
            connection: 4,
            generation: 0,
            bytes: b"xyz".to_vec(),
        });
        machine.take(recorded::written(4, 0, 1));
        machine.take(Input::LoseEngine);
        machine.take(Input::RestartEngine);
        let _ = drain(&mut machine);

        let handover = hand_over(&mut machine);
        let (mut resumed, adopted) = Connections::restore(machine.snapshot(&handover));
        assert_eq!(adopted.exec_count(), handover.exec_count());
        assert!(resumed.execing());
        assert_eq!(resumed.listeners(), machine.listeners());
        assert_eq!(resumed.open_connections(), machine.open_connections());
        for connection in 0..=5 {
            assert_eq!(resumed.state(connection), machine.state(connection));
            assert_eq!(resumed.rx_off(connection), machine.rx_off(connection));
            assert_eq!(resumed.unread(connection), machine.unread(connection));
            assert_eq!(resumed.tx_off(connection), machine.tx_off(connection));
            assert_eq!(
                resumed.pending_write(connection),
                machine.pending_write(connection)
            );
        }
        assert_eq!(resumed.exec_count(), machine.exec_count());
        assert_eq!(resumed.engine_alive(), machine.engine_alive());
        assert_eq!(resumed.engine_gen(), machine.engine_gen());
        assert_eq!(resumed.loss_count(), machine.loss_count());
        assert!(resumed.invariants_hold());

        resumed.take(adopted.finished());
        let _ = drain(&mut resumed);
        // A closed identity stays closed in the next image.
        resumed.take(Input::Take { listener: 1 });
        resumed.take(recorded::accept(1, 3));
        assert_eq!(
            drain(&mut resumed),
            vec![
                recorded::grant(1),
                Output::Fault(ConnectionFault::ConnectionAlreadyUsed(3)),
            ]
        );
    }

    /// A response that answers nothing the machine asked for (a write report replayed, one at an
    /// offset it never handed, a commit with no call outstanding) is refused, counted, and
    /// changes nothing.
    #[test]
    fn a_response_the_machine_did_not_ask_for_changes_nothing() {
        let mut machine = Connections::new([1]);
        open(&mut machine, 1, 1);
        machine.take(Input::Respond {
            connection: 1,
            generation: 0,
            bytes: b"0123456789".to_vec(),
        });
        let Output::Write(write) = only(&mut machine) else {
            panic!("a response is answered with a write");
        };
        let (written, _rest) = write.wrote(4);
        machine.take(written.clone());
        let _ = drain(&mut machine);
        assert_eq!(machine.tx_off(1), 4);

        // The same report again, a report at an offset never handed, and a commit no call asked
        // for.
        for response in [
            written,
            recorded::written(1, 7, 1),
            recorded::commit(1, 0, 1),
        ] {
            machine.take(response);
        }
        let refused = drain(&mut machine);
        assert_eq!(refused.len(), 3);
        assert!(
            refused
                .iter()
                .all(|output| matches!(output, Output::Fault(_)))
        );
        assert_eq!(machine.refusals(), 3);
        assert_eq!(machine.tx_off(1), 4);
        assert_eq!(machine.pending_write(1), b"456789");
        assert!(machine.invariants_hold());
    }

    /// C1: inbound bytes are delivered to `Handler::accept` in order, exactly once, even when
    /// partial reads trigger `AcceptNeedMore` before a full request completes.
    #[test]
    fn c1_inbound_bytes_delivered_in_order_once() {
        let mut machine = Connections::new([1]);
        machine.take(Input::Take { listener: 1 });
        let Output::Grant(grant) = only(&mut machine) else {
            panic!("a take is answered with a grant");
        };
        machine.take(grant.accepted(10));
        assert_eq!(drain(&mut machine), vec![recorded::accepted(1, 10)]);

        // Partial HTTP request arrives.
        machine.take(Input::Read {
            connection: 10,
            bytes: b"GET /he".to_vec(),
        });
        machine.take(Input::AcceptStart {
            connection: 10,
            len: 7,
        });
        let Output::Call(call) = only(&mut machine) else {
            panic!("an accept start is answered with a call");
        };
        assert_eq!(call.bytes(), b"GET /he");
        machine.take(call.need_more());
        assert!(drain(&mut machine).is_empty());
        assert_eq!(machine.rx_off(10), 0);
        assert_eq!(machine.unread(10), b"GET /he");

        // Remainder of first request plus start of second pipelined request arrives.
        machine.take(Input::Read {
            connection: 10,
            bytes: b"alth HTTP/1.1\r\n\r\nGET /v1".to_vec(),
        });
        assert_eq!(machine.unread(10).len(), 31);
        machine.take(Input::AcceptStart {
            connection: 10,
            len: 31,
        });
        let Output::Call(call) = only(&mut machine) else {
            panic!("an accept start is answered with a call");
        };
        // C5: the handler peeked the first 7 bytes; the call hands only what follows them.
        assert_eq!(call.offset(), 0);
        assert_eq!(call.peek_off(), 7);
        assert_eq!(call.bytes(), b"alth HTTP/1.1\r\n\r\nGET /v1");
        machine.take(call.commit(24));
        assert_eq!(
            drain(&mut machine),
            vec![recorded::delivered(
                10,
                0,
                b"GET /health HTTP/1.1\r\n\r\n".to_vec()
            )]
        );
        assert_eq!(machine.rx_off(10), 24);
        assert_eq!(machine.rx_buf(10), b"GET /v1");
        assert_eq!(machine.unread(10), b"GET /v1");
        // The commit ended the peek: the pipelined request's frame starts afresh.
        assert_eq!(machine.peek_off(10), 0);
        assert!(machine.invariants_hold());
    }

    /// C5: a request whose bytes arrive one small read at a time is handed to the handler one
    /// new segment per call, each call holding at least one byte the handler has not peeked; a
    /// call over bytes it already peeked is refused, and the engine's loss and a daemon image's
    /// restore start the frame afresh.
    #[test]
    fn c5_small_reads_hand_each_byte_once() {
        let mut machine = Connections::new([1]);
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, 4));
        let _ = drain(&mut machine);

        let request = b"POST /v1 HTTP/1.1\r\n";
        let mut frame = Vec::new();
        for (at, byte) in request.iter().enumerate() {
            machine.take(Input::Read {
                connection: 4,
                bytes: vec![*byte],
            });
            machine.take(Input::AcceptStart {
                connection: 4,
                len: at + 1,
            });
            let Output::Call(call) = only(&mut machine) else {
                panic!("an accept start is answered with a call");
            };
            assert_eq!((call.offset(), call.peek_off()), (0, at));
            assert_eq!(call.bytes(), &[*byte]);
            frame.truncate(call.peek_off());
            frame.extend_from_slice(call.bytes());
            assert_eq!(frame.as_slice(), machine.unread(4));
            machine.take(call.need_more());
            assert!(drain(&mut machine).is_empty());
            assert_eq!(machine.peek_off(4), at + 1);

            // A second call over the bytes the handler peeked hands it nothing new.
            machine.take(Input::AcceptStart {
                connection: 4,
                len: at + 1,
            });
            assert_eq!(
                drain(&mut machine),
                vec![Output::Fault(ConnectionFault::EmptyAccept(4))]
            );
        }

        // Coalesced reads while the handler peeks: one call hands every byte that arrived since.
        machine.take(Input::Read {
            connection: 4,
            bytes: b"Hos".to_vec(),
        });
        machine.take(Input::Read {
            connection: 4,
            bytes: b"t:".to_vec(),
        });
        machine.take(Input::AcceptStart {
            connection: 4,
            len: request.len() + 5,
        });
        let Output::Call(call) = only(&mut machine) else {
            panic!("an accept start is answered with a call");
        };
        assert_eq!(call.peek_off(), request.len());
        assert_eq!(call.bytes(), b"Host:");
        machine.take(call.need_more());

        // A lost engine's handler held the frame: the next generation's first call hands it whole.
        machine.take(Input::LoseEngine);
        machine.take(Input::RestartEngine);
        let _ = drain(&mut machine);
        assert_eq!(machine.peek_off(4), 0);
        machine.take(Input::AcceptStart {
            connection: 4,
            len: request.len() + 5,
        });
        let Output::Call(call) = only(&mut machine) else {
            panic!("an accept start is answered with a call");
        };
        assert_eq!((call.generation(), call.peek_off()), (1, 0));
        assert_eq!(call.bytes(), machine.unread(4));
        machine.take(call.need_more());
        assert_eq!(machine.peek_off(4), request.len() + 5);

        // The next daemon image starts the frame afresh too: its handler is told to drop it.
        machine.take(Input::StopIntake);
        machine.take(Input::DaemonExecStart);
        let Some(Output::Handover(handover)) = drain(&mut machine).pop() else {
            panic!("an exec's start is answered with a handover");
        };
        let (mut next, adopted) = Connections::restore(machine.snapshot(&handover));
        next.take(adopted.finished());
        let _ = drain(&mut next);
        assert_eq!(next.peek_off(4), 0);
        next.take(Input::AcceptStart {
            connection: 4,
            len: request.len() + 5,
        });
        let Output::Call(call) = only(&mut next) else {
            panic!("an accept start is answered with a call");
        };
        assert_eq!(call.peek_off(), 0);
        assert_eq!(call.bytes(), next.unread(4));
        assert!(next.invariants_hold());
    }

    /// C2: outbound bytes are written in order, and a write error closes the connection rather
    /// than silently advancing `tx_off`.
    #[test]
    fn c2_outbound_order_and_write_error_closes_connection() {
        let mut machine = Connections::new([1]);
        machine.take(Input::Connect {
            address: "127.0.0.1:2379".to_owned(),
        });
        let Some(Output::Connect(dial)) = machine.next() else {
            panic!("the machine asked for no dial");
        };
        assert_eq!(dial.address(), "127.0.0.1:2379");
        machine.take(dial.established(7));
        assert_eq!(drain(&mut machine), vec![recorded::established(7)]);

        machine.take(Input::Respond {
            connection: 7,
            generation: 0,
            bytes: b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec(),
        });
        assert_eq!(
            drain(&mut machine),
            vec![recorded::write(
                7,
                0,
                b"HTTP/1.1 200 OK\r\n\r\nhello".to_vec()
            )]
        );

        // Partial OS socket write flushes only the prefix and drains it from runtime `tx_buf`.
        machine.take(recorded::written(7, 0, 19));
        assert_eq!(
            drain(&mut machine),
            vec![Output::Flushed {
                connection: 7,
                offset: 0,
                bytes: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
            }]
        );
        assert_eq!(machine.tx_off(7), 19);
        assert_eq!(machine.tx_buf(7), b"hello");
        assert_eq!(machine.pending_write(7), b"hello");

        // Write error on the remaining 5 bytes must close and evict the connection.
        machine.take(recorded::write_error(7));
        assert_eq!(drain(&mut machine), vec![recorded::close(7)]);
        assert_eq!(machine.state(7), ConnState::Closed);
        assert_eq!(machine.live_count(), 0);
        assert!(machine.pending_write(7).is_empty());
        assert!(machine.invariants_hold());
    }

    /// C3: daemon `exec` preserves listeners, open connections, received bytes, and queued
    /// outbound bytes, and refuses mutating operations mid-exec.
    #[test]
    fn c3_daemon_exec_preserves_listeners_connections_and_buffers() {
        let mut machine = Connections::new([1, 2]);
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, 42));
        machine.take(Input::Read {
            connection: 42,
            bytes: b"POST /v1/chat/completions".to_vec(),
        });
        machine.take(Input::Respond {
            connection: 42,
            generation: 0,
            bytes: b"HTTP/1.1 200 OK\r\n\r\n".to_vec(),
        });
        let _ = drain(&mut machine);

        machine.take(Input::StopIntake);

        machine.take(Input::DaemonExecStart);
        let mut started = drain(&mut machine);
        let Some(Output::Handover(handover)) = started.pop() else {
            panic!("an exec's start is answered with a handover");
        };
        assert!(started.is_empty());
        assert_eq!(handover.exec_count(), 1);

        // Operations while execing are refused without mutating state.
        machine.take(Input::Read {
            connection: 42,
            bytes: b"extra".to_vec(),
        });
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::ExecInProgress)]
        );
        assert_eq!(machine.rx_buf(42), b"POST /v1/chat/completions");

        // Snapshot and restore in the new daemon image.
        let snapshot = machine.snapshot(&handover);
        let (mut resumed, adopted) = Connections::restore(snapshot);
        assert!(resumed.execing());
        resumed.take(adopted.finished());
        assert_eq!(
            drain(&mut resumed),
            vec![
                Output::ExecFinished { exec_count: 1 },
                recorded::write(42, 0, b"HTTP/1.1 200 OK\r\n\r\n".to_vec()),
            ]
        );
        assert_eq!(resumed.listeners(), &BTreeSet::from([1, 2]));
        assert_eq!(resumed.state(42), ConnState::Open);
        assert_eq!(resumed.unread(42), b"POST /v1/chat/completions");
        assert_eq!(resumed.pending_write(42), b"HTTP/1.1 200 OK\r\n\r\n");
        assert!(resumed.invariants_hold());
    }

    /// C3 + stale commit rejection: losing the engine clears in-flight accepts, preserves all
    /// daemon buffers and offsets, refuses stale commits/responses from the dead generation, and
    /// allows the restarted engine generation to consume the remaining bytes exactly once.
    #[test]
    fn c3_engine_loss_preserves_bytes_and_rejects_stale_generation() {
        let mut machine = Connections::new([1]);
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, 9));
        machine.take(Input::Read {
            connection: 9,
            bytes: b"abcdef".to_vec(),
        });
        machine.take(Input::AcceptStart {
            connection: 9,
            len: 3,
        });
        machine.take(recorded::commit(9, 0, 3));
        // Start a second accept that is in flight when the engine dies.
        machine.take(Input::AcceptStart {
            connection: 9,
            len: 3,
        });
        let _ = drain(&mut machine);
        assert!(machine.accept_flight(9).is_some());

        // Engine dies mid-accept.
        machine.take(Input::LoseEngine);
        assert_eq!(
            drain(&mut machine),
            vec![Output::EngineLost { loss_count: 1 }]
        );
        assert!(machine.accept_flight(9).is_none());
        assert_eq!(machine.state(9), ConnState::Open);
        assert_eq!(machine.rx_off(9), 3);
        assert_eq!(machine.unread(9), b"def");

        // Stale commit while dead is rejected.
        machine.take(recorded::commit(9, 0, 3));
        assert_eq!(
            drain(&mut machine),
            vec![Output::Fault(ConnectionFault::EngineNotAlive)]
        );

        // Engine restarts at generation 1.
        machine.take(Input::RestartEngine);
        assert_eq!(
            drain(&mut machine),
            vec![Output::EngineRestarted { generation: 1 }]
        );

        // New engine starts accept on unread "def".
        machine.take(Input::AcceptStart {
            connection: 9,
            len: 3,
        });
        assert_eq!(
            drain(&mut machine),
            vec![recorded::call(9, 1, 3, 0, b"def".to_vec())]
        );

        // Stale commit and stale respond from generation 0 are refused; state is untouched.
        machine.take(recorded::commit(9, 0, 3));
        machine.take(Input::Respond {
            connection: 9,
            generation: 0,
            bytes: b"stale".to_vec(),
        });
        assert_eq!(
            drain(&mut machine),
            vec![
                Output::Fault(ConnectionFault::StaleGeneration {
                    connection: 9,
                    expected: 1,
                    found: 0,
                }),
                Output::Fault(ConnectionFault::StaleGeneration {
                    connection: 9,
                    expected: 1,
                    found: 0,
                }),
            ]
        );
        assert_eq!(machine.rx_off(9), 3);
        assert!(machine.tx_buf(9).is_empty());

        // Generation 1 commits cleanly.
        machine.take(recorded::commit(9, 1, 3));
        assert_eq!(
            drain(&mut machine),
            vec![recorded::delivered(9, 3, b"def".to_vec())]
        );
        assert_eq!(machine.rx_off(9), 6);
        assert!(machine.unread(9).is_empty());
        assert!(machine.invariants_hold());
    }

    /// Property test across interleaved lifecycle, exec, and multi-loss transitions verifying
    /// C1 (`obs_delivered + unread == obs_read` and `rx_off == obs_delivered.len()`),
    /// C2 (`obs_written + pending_write == obs_responded` and `tx_off == obs_written.len()`),
    /// C3 (`SurvivalAction` listener/live-connection/buffer preservation), and deterministic
    /// `machine::replay`.
    #[test]
    fn c1_c2_c3_properties_and_deterministic_replay() {
        let initial_listeners = BTreeSet::from([1, 2]);
        let mut machine = Connections::new(initial_listeners.iter().copied());
        let mut obs_read: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut obs_delivered: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut obs_responded: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut obs_written: BTreeMap<ConnId, Vec<u8>> = BTreeMap::new();
        let mut trace = Vec::new();

        let inputs = vec![
            Input::Take { listener: 1 },
            recorded::accept(1, 1),
            Input::Take { listener: 2 },
            recorded::accept(2, 2),
            Input::Read {
                connection: 1,
                bytes: b"part1-".to_vec(),
            },
            Input::AcceptStart {
                connection: 1,
                len: 6,
            },
            Input::StopIntake,
            Input::DaemonExecStart,
            recorded::exec_finish(1),
            recorded::commit(1, 0, 4),
            Input::Read {
                connection: 1,
                bytes: b"part2".to_vec(),
            },
            Input::Respond {
                connection: 1,
                generation: 0,
                bytes: b"resp1".to_vec(),
            },
            recorded::written(1, 0, 2),
            Input::AcceptStart {
                connection: 1,
                len: 7,
            },
            Input::LoseEngine,
            recorded::commit(1, 0, 7),
            Input::RestartEngine,
            Input::AcceptStart {
                connection: 1,
                len: 7,
            },
            recorded::commit(1, 0, 7),
            recorded::commit(1, 1, 7),
            Input::Respond {
                connection: 1,
                generation: 1,
                bytes: b"-resp2".to_vec(),
            },
            Input::StopIntake,
            Input::DaemonExecStart,
            recorded::exec_finish(2),
            recorded::written(1, 2, 9),
            Input::Respond {
                connection: 2,
                generation: 1,
                bytes: b"boom".to_vec(),
            },
            recorded::write_error(2),
            Input::Close { connection: 1 },
        ];

        for input in inputs {
            let pre_execing = machine.execing();
            let pre_alive = machine.engine_alive();
            let pre_listeners = machine.listeners().clone();
            let pre_c1 = (
                machine.state(1),
                machine.rx_buf(1).to_vec(),
                machine.rx_off(1),
                machine.tx_buf(1).to_vec(),
                machine.tx_off(1),
            );
            let pre_c2 = (
                machine.state(2),
                machine.rx_buf(2).to_vec(),
                machine.rx_off(2),
                machine.tx_buf(2).to_vec(),
                machine.tx_off(2),
            );

            machine.take(input.clone());
            let outputs = drain(&mut machine);
            let refused = outputs.iter().any(|o| matches!(o, Output::Fault(_)));

            if !refused {
                match &input {
                    Input::Read { connection, bytes } => {
                        obs_read
.entry(*connection)
.or_default()
.extend_from_slice(bytes);
                    }
                    Input::Respond {
                        connection, bytes,..
                    } => {
                        obs_responded
.entry(*connection)
.or_default()
.extend_from_slice(bytes);
                    }
                    _ => {}
                }
            }

            for out in &outputs {
                match out {
                    Output::Delivered(delivered) => {
                        obs_delivered
                            .entry(delivered.connection())
                            .or_default()
                            .extend_from_slice(delivered.bytes());
                    }
                    Output::Flushed {
                        connection, bytes,..
                    } => {
                        obs_written
.entry(*connection)
.or_default()
.extend_from_slice(bytes);
                    }
                    _ => {}
                }
            }

            // C1 & C2 invariants hold after every single step.
            assert!(machine.invariants_hold());
            for c in [1, 2] {
                if machine.state(c) == ConnState::Open {
                    let del = obs_delivered.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                    let read = obs_read.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                    assert_eq!(machine.rx_off(c), del.len(), "C1 rx_off on conn {c}");
                    let mut rx_rebuilt = del.to_vec();
                    rx_rebuilt.extend_from_slice(machine.unread(c));
                    assert_eq!(rx_rebuilt, read, "C1 stream on conn {c}");

                    let wr = obs_written.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                    let resp = obs_responded.get(&c).map(Vec::as_slice).unwrap_or(&[]);
                    assert_eq!(machine.tx_off(c), wr.len(), "C2 tx_off on conn {c}");
                    let mut tx_rebuilt = wr.to_vec();
                    tx_rebuilt.extend_from_slice(machine.pending_write(c));
                    assert_eq!(tx_rebuilt, resp, "C2 stream on conn {c}");
                }
            }

            // C3_ListenersKept & C3_Survival hold across every transition.
            assert_eq!(machine.listeners(), &initial_listeners);
            if machine.execing() != pre_execing || machine.engine_alive() != pre_alive {
                assert_eq!(machine.listeners(), &pre_listeners);
                assert_eq!(
                    (
                        machine.state(1),
                        machine.rx_buf(1).to_vec(),
                        machine.rx_off(1),
                        machine.tx_buf(1).to_vec(),
                        machine.tx_off(1),
                    ),
                    pre_c1
                );
                assert_eq!(
                    (
                        machine.state(2),
                        machine.rx_buf(2).to_vec(),
                        machine.rx_off(2),
                        machine.tx_buf(2).to_vec(),
                        machine.tx_off(2),
                    ),
                    pre_c2
                );
            }

            trace.push((input, outputs));
        }

        assert_eq!(obs_delivered[&1], b"part1-part2");
        assert_eq!(obs_written[&1], b"resp1-resp2");
        assert_eq!(machine.state(2), ConnState::Closed);
        assert_eq!(machine.state(1), ConnState::Closed);
        assert_eq!(machine.live_count(), 0);
        assert_eq!(machine.closed_ranges, vec![(1, 2)]);

        // Deterministic replay produces identical outputs at every step.
        let mut replayed = Connections::new(initial_listeners);
        assert_eq!(replay(&mut replayed, trace), Ok(()));
    }

    /// Regression test for P0 #1: opening, transferring data, and closing 1,000 connections
    /// drains runtime `rx_buf`/`tx_buf` on commit/write, evicts closed connections so `connections`
    /// stays empty (O(live connections)), coalesces sequential closed IDs into one 16-byte range,
    /// rejects reuse of closed IDs, and keeps `HandoffSnapshot` strictly bounded to live state.
    #[test]
    fn bounded_memory_drains_buffers_and_evicts_closed_connections() {
        let mut machine = Connections::new([1]);
        let req_payload = vec![b'A'; 4096];
        let resp_payload = vec![b'B'; 4096];

        // 1. Keep one long-lived connection open across many pipelined commits/writes.
        machine.take(Input::Take { listener: 1 });
        machine.take(recorded::accept(1, 1));
        let _ = drain(&mut machine);

        for round in 0..64usize {
            let tail_marker = [b'T'; 16];
            let mut inbound = req_payload.clone();
            inbound.extend_from_slice(&tail_marker);
            machine.take(Input::Read {
                connection: 1,
                bytes: inbound,
            });
            let unread_len = machine.unread(1).len();
            machine.take(Input::AcceptStart {
                connection: 1,
                len: unread_len,
            });
            // Commit everything except the trailing 16-byte pipelined marker.
            let to_commit = unread_len - tail_marker.len();
            machine.take(recorded::commit(1, 0, to_commit));
            let _ = drain(&mut machine);
            assert_eq!(machine.rx_buf(1).len(), tail_marker.len());
            assert_eq!(machine.unread(1), &tail_marker);

            // Respond and flush all but 8 bytes on round 0, then flush remainder next round.
            machine.take(Input::Respond {
                connection: 1,
                generation: 0,
                bytes: resp_payload.clone(),
            });
            let pending = machine.pending_write(1).len();
            let to_flush = if round == 0 { pending - 8 } else { pending };
            machine.take(recorded::written(1, machine.tx_off(1), to_flush));
            let _ = drain(&mut machine);
            let expected_pending = if round == 0 { 8 } else { 0 };
            assert_eq!(machine.tx_buf(1).len(), expected_pending);
            assert_eq!(machine.pending_write(1).len(), expected_pending);
        }

        // Snapshot during live traffic holds only connection 1 and its 16-byte unread tail.
        let snap_live = machine.snapshot(&recorded::handover_permit(machine.exec_count()));
        assert_eq!(snap_live.connections.len(), 1);
        assert_eq!(snap_live.connections[&1].rx_buf.len(), 16);
        assert_eq!(snap_live.connections[&1].tx_buf.len(), 0);
        assert!(snap_live.connections[&1].rx_off > 64 * 4096);
        assert_eq!(snap_live.connections[&1].tx_off, 64 * 4096);

        // Close connection 1.
        machine.take(Input::Close { connection: 1 });
        let _ = drain(&mut machine);
        assert_eq!(machine.connections.len(), 0);
        assert_eq!(machine.live_count(), 0);

        // 2. Open, transfer 4 KiB each direction, and close 1,000 more connections (IDs 2..=1001).
        for cid in 2u64..=1001 {
            machine.take(Input::Take { listener: 1 });
            machine.take(recorded::accept(1, cid));
            machine.take(Input::Read {
                connection: cid,
                bytes: req_payload.clone(),
            });
            machine.take(Input::AcceptStart {
                connection: cid,
                len: req_payload.len(),
            });
            machine.take(recorded::commit(cid, 0, req_payload.len()));
            assert!(machine.rx_buf(cid).is_empty());
            assert_eq!(machine.connections[0].1.rx_buf.capacity(), 0);

            machine.take(Input::Respond {
                connection: cid,
                generation: 0,
                bytes: resp_payload.clone(),
            });
            machine.take(recorded::written(cid, machine.tx_off(cid), resp_payload.len()));
            assert!(machine.tx_buf(cid).is_empty());
            assert_eq!(machine.connections[0].1.tx_buf.capacity(), 0);

            machine.take(Input::Close { connection: cid });
            let _ = drain(&mut machine);
        }

        // Runtime connection table is completely empty, closed IDs coalesced to 1 range.
        assert_eq!(machine.connections.len(), 0);
        assert_eq!(machine.live_count(), 0);
        assert!(machine.open_connections().is_empty());
        assert_eq!(machine.closed_ranges, vec![(1, 1001)]);
        assert!(
            machine
                .snapshot(&recorded::handover_permit(machine.exec_count()))
                .connections
                .is_empty()
        );
        assert!(machine.invariants_hold());

        // Closed IDs still report `Closed` and refuse reuse (`ConnectionAlreadyUsed`).
        for cid in [1u64, 500, 1001] {
            assert_eq!(machine.state(cid), ConnState::Closed);
            machine.take(Input::Take { listener: 1 });
            machine.take(recorded::accept(1, cid));
            assert_eq!(
                drain(&mut machine),
                vec![
                    recorded::grant(1),
                    Output::Fault(ConnectionFault::ConnectionAlreadyUsed(cid)),
                ]
            );
        }
        assert_eq!(machine.state(1002), ConnState::Unused);
    }
}
