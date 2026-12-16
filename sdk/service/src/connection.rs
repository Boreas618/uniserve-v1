//! The one connection every process interface of the workspace runs on, over a Unix socket on
//! the host or TCP between hosts, and the listener that accepts it.
//!
//! A [`Connection`] carries the frames of [`crate::frame`], the one frame layout of every
//! protocol: the daemon's interfaces with the engine and the hot-restart handoff, the engines'
//! peer link, and the Storage Server's connections. The codec is each
//! protocol's: its envelope types implement [`Message`], which encodes a message into a frame's
//! payload. One connection carries the messages of one protocol.
//!
//! A connection's peer and a listener's address are an [`Endpoint`]: a Unix socket of this host
//! or a TCP endpoint. A connection is non-blocking and makes progress only when called: [`Connection::send`] queues a
//! frame and writes what the socket takes, and every receive and wait reads what arrived and
//! writes what is queued, so a frame larger than the kernel's send buffer finishes across later
//! calls and two ends that send at once never wait on each other. [`Connection::flush`] waits
//! until every queued frame is written, which an owner does before it closes a connection on
//! purpose, since dropping one discards what is queued, and [`Connection::deliver`] sends and
//! flushes, for an owner that does not go on calling the connection. An owner blocks in
//! [`Connection::wait`] on the socket together with the connection's local [`Wake`], which its
//! other threads fire for work that did not arrive on the socket.
//!
//! A closed connection is terminal. Frames that arrived whole before the close are still
//! delivered; every call after them fails with `UnexpectedEof`. A TCP connection probes its peer
//! ([`Liveness`]), so a peer whose host died closes the connection like one that exited.
//!
//! Over a Unix socket a frame carries descriptors beside it ([`Connection::send_with`]): they
//! travel with the frame's first byte and the receiver gets its own descriptors of the same open
//! files, exactly those of the frame they came with ([`Connection::try_recv_with`]).

use std::collections::VecDeque;
use std::io::{self, ErrorKind, Read as _, Write as _};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd, RawFd};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::Endpoint;
use crate::checkpoint::{Checkpointable, FdTable, Inheritance};
use crate::frame::{self, Segment};

/// How a TCP connection notices a peer whose host stopped responding.
///
/// A host that dies sends no close: without a bound a connection to it would stay open for as long
/// as nothing is sent on it (the kernel's keepalive default, two hours, is no bound in practice).
/// An idle connection is probed after half of `bound` and fails when `probes` probes, spread over
/// the other half, go without a response; data sent and left unacknowledged fails it after the whole
/// `bound` (TCP keepalive and `TCP_USER_TIMEOUT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Liveness {
    /// The time after which a connection whose peer stopped responding fails.
    pub bound: Duration,
    /// The keepalive probes an idle connection sends before it fails.
    pub probes: u32,
}

impl Liveness {
    /// The workspace's policy for every TCP connection: a host that died is noticed within a
    /// minute, inside the deployment's own failure bounds (a member's join, an engine's
    /// watchdog), while a host whose processes are busy for seconds is not taken for dead.
    pub const DEAD_PEER: Self = Self {
        bound: Duration::from_secs(60),
        probes: 3,
    };
}

/// An envelope of one protocol: how it becomes a frame's payload and back. Every message one
/// connection carries in either direction belongs to the same protocol.
pub trait Message: Sized {
    /// The longest payload a peer may send of this message; a longer one is a corrupt stream,
    /// refused before it is buffered whole. The frame header's own limit unless the protocol
    /// states a tighter one for the message.
    const MAX_BYTES: usize = u32::MAX as usize;

    /// The message as a frame's payload.
    ///
    /// # Errors
    ///
    /// Fails when the message cannot be encoded.
    fn encode(&self) -> io::Result<Vec<u8>>;

    /// The message a frame's payload holds.
    ///
    /// # Errors
    ///
    /// Fails with `InvalidData` when the payload is no encoding of this message.
    fn decode(payload: &[u8]) -> io::Result<Self>;
}

/// A connected stream of either kind.
#[derive(Debug)]
pub enum Socket {
    /// A Unix socket of this host, which carries descriptors.
    Unix(UnixStream),
    /// A TCP socket to another host, which carries none.
    Tcp(TcpStream),
}

impl AsFd for Socket {
    fn as_fd(&self) -> BorrowedFd<'_> {
        match self {
            Self::Unix(stream) => stream.as_fd(),
            Self::Tcp(stream) => stream.as_fd(),
        }
    }
}

impl From<UnixStream> for Socket {
    fn from(stream: UnixStream) -> Self {
        Self::Unix(stream)
    }
}

impl From<TcpStream> for Socket {
    fn from(stream: TcpStream) -> Self {
        Self::Tcp(stream)
    }
}

/// Serializable snapshot of a [`Connection`] crossing a process checkpoint/restore boundary:
/// its [`FdTable`] slot index, socket transport family, and bytes already read from the kernel
/// socket but not yet parsed into frames.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ConnectionSnapshot {
    /// Slot index of the socket descriptor inside [`FdTable`].
    pub fd: usize,
    /// Whether the socket is a Unix domain socket rather than TCP.
    pub unix: bool,
    /// Bytes received and not yet taken as frames.
    #[serde(with = "serde_bytes")]
    pub received: Vec<u8>,
}

/// Serializable snapshot of a [`Listener`] crossing a process checkpoint/restore boundary.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ListenerSnapshot {
    /// Slot index of the listening socket descriptor inside [`FdTable`].
    pub fd: usize,
    /// Endpoint peers connect to.
    pub endpoint: Endpoint,
}

/// One end of a connection.
pub struct Connection {
    socket: Socket,
    /// Bytes received and not yet taken as frames.
    inbox: Vec<u8>,
    /// Descriptors received and not yet given to a frame, in arrival order.
    descriptors: VecDeque<OwnedFd>,
    /// Frames, or parts of frames, not yet written.
    outbox: VecDeque<Segment>,
    /// The terminal failure, as its kind and description, reported once the frames that arrived
    /// whole before it were taken: the peer's close (`UnexpectedEof`) or the socket's error.
    failure: Option<(ErrorKind, String)>,
    /// The buffer one receive reads into, allocated at the first receive as large as the
    /// socket's receive buffer (`SO_RCVBUF`): one receive returns at most what the socket holds,
    /// so a larger buffer reads nothing more and a smaller one splits what arrived.
    chunk: Vec<u8>,
    local: LocalWake,
}

impl Connection {
    /// Connects to `endpoint`.
    ///
    /// # Errors
    ///
    /// Fails when nothing listens at the endpoint, or the socket cannot be configured.
    pub fn connect(endpoint: &Endpoint) -> io::Result<Self> {
        let failed = |error: io::Error| {
            io::Error::new(error.kind(), format!("connecting to {endpoint}: {error}"))
        };
        let socket = match endpoint {
            Endpoint::Unix(path) => Socket::Unix(UnixStream::connect(path).map_err(failed)?),
            Endpoint::Tcp { host, port } => {
                Socket::Tcp(TcpStream::connect((host.as_str(), *port)).map_err(failed)?)
            }
        };
        Self::new(socket)
    }

    /// Creates a connected pair of non-blocking Unix domain connections (`socketpair(2)`).
    ///
    /// # Errors
    ///
    /// Fails when the socket pair cannot be created or configured.
    pub fn pair() -> io::Result<(Self, Self)> {
        let (left, right) = UnixStream::pair()?;
        Ok((Self::new(left)?, Self::new(right)?))
    }

    /// One end of a connected socket: made non-blocking, and over TCP sent without delay and
    /// probed for a dead peer.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be configured or the local wake cannot be made.
    pub fn new(socket: impl Into<Socket>) -> io::Result<Self> {
        let socket = socket.into();
        match &socket {
            Socket::Unix(stream) => stream.set_nonblocking(true)?,
            Socket::Tcp(stream) => {
                // Without Nagle a small frame is sent without waiting for earlier data to be
                // acknowledged.
                stream.set_nodelay(true)?;
                keep_alive(stream, Liveness::DEAD_PEER)?;
                stream.set_nonblocking(true)?;
            }
        }
        Ok(Self {
            socket,
            inbox: Vec::new(),
            descriptors: VecDeque::new(),
            outbox: VecDeque::new(),
            failure: None,
            chunk: Vec::new(),
            local: LocalWake::new()?,
        })
    }

    /// Whether [`Checkpointable::checkpoint`] can capture this connection now: no frame waits to
    /// be written and no received descriptor waits to be taken.
    pub fn can_checkpoint(&self) -> bool {
        self.outbox.is_empty() && self.descriptors.is_empty()
    }

    /// A second end of this connection's socket, for a thread that only sends: this one stays the
    /// sole reader with every frame and descriptor it received. Sends on the two ends are ordered
    /// by their callers.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be duplicated.
    pub fn writer(&self) -> io::Result<Self> {
        let socket = match &self.socket {
            Socket::Unix(stream) => Socket::Unix(stream.try_clone()?),
            Socket::Tcp(stream) => Socket::Tcp(stream.try_clone()?),
        };
        Self::new(socket)
    }

    /// Queues `message` as one frame and writes what the socket takes now; later calls write the
    /// rest.
    ///
    /// # Errors
    ///
    /// The terminal failure once the connection failed, a message that does not encode or does
    /// not fit a frame, and a failure of the write. A message longer than its protocol's
    /// [`Message::MAX_BYTES`], which the peer would refuse as a corrupt stream, is refused with
    /// `InvalidInput` and nothing queued: the connection carries the next message as before.
    pub fn send<M: Message>(&mut self, message: &M) -> io::Result<()> {
        self.queue(message, Vec::new())
    }

    /// Queues `message` as one frame that carries `descriptors`, each duplicated, and writes what
    /// the socket takes now. The peer receives its own descriptors of the same open files.
    ///
    /// # Errors
    ///
    /// As [`Connection::send`], and `InvalidInput` for descriptors over TCP.
    pub fn send_with<M: Message>(
        &mut self,
        message: &M,
        descriptors: &[BorrowedFd<'_>],
    ) -> io::Result<()> {
        if !descriptors.is_empty() && matches!(self.socket, Socket::Tcp(_)) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "descriptors cross only a Unix socket",
            ));
        }
        let owned = descriptors
            .iter()
            .map(|descriptor| descriptor.try_clone_to_owned())
            .collect::<io::Result<Vec<_>>>()?;
        self.send_owned(message, owned)
    }

    /// Like [`Connection::send_with`], taking ownership of `descriptors` directly without
    /// duplicating them.
    ///
    /// # Errors
    ///
    /// As [`Connection::send`], and `InvalidInput` for descriptors over TCP.
    pub fn send_owned<M: Message>(
        &mut self,
        message: &M,
        descriptors: Vec<OwnedFd>,
    ) -> io::Result<()> {
        if !descriptors.is_empty() && matches!(self.socket, Socket::Tcp(_)) {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                "descriptors cross only a Unix socket",
            ));
        }
        self.queue(message, descriptors)
    }

    /// Sends `message` and waits until the socket took it and every frame queued before it: the
    /// send of an owner that does not go on calling this connection, so nothing would write the
    /// rest later.
    ///
    /// # Errors
    ///
    /// As [`Connection::send`] and [`Connection::flush`].
    pub fn deliver<M: Message>(&mut self, message: &M) -> io::Result<()> {
        self.send(message)?;
        self.flush()
    }

    /// Writes every queued frame, waiting while the socket is full.
    ///
    /// # Errors
    ///
    /// The terminal failure, which also ends the wait on a peer that is gone.
    pub fn flush(&mut self) -> io::Result<()> {
        loop {
            self.failed()?;
            if self.try_flush()? {
                return Ok(());
            }
            let mut writable = [poll_fd(self.as_raw_fd(), libc::POLLOUT)];
            wait_ready(&mut writable, None)?;
        }
    }

    /// Writes queued frames until the socket would block; whether none is left.
    ///
    /// # Errors
    ///
    /// A failure of the write, which is also recorded as the connection's terminal failure.
    pub fn try_flush(&mut self) -> io::Result<bool> {
        while let Some(segment) = self.outbox.front_mut() {
            match segment.send(self.socket.as_fd()) {
                Ok(()) => {}
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(false),
                Err(error) => return Err(self.fail(error, "sending")),
            }
            if segment.sent() {
                self.outbox.pop_front();
            }
        }
        Ok(true)
    }

    /// Whether frames wait to be written: the socket's writability is then worth waiting on.
    pub fn wants_write(&self) -> bool {
        !self.outbox.is_empty()
    }

    /// The next message once it arrived whole, and `None` while it has not. Reads what the socket
    /// holds and writes what is queued when no whole frame is buffered. The descriptors the frame
    /// carried are closed.
    ///
    /// # Errors
    ///
    /// A frame that does not decode or exceeds the message's bound, and the terminal failure once
    /// every frame that arrived whole before it was taken.
    pub fn try_recv<M: Message>(&mut self) -> io::Result<Option<M>> {
        Ok(self.try_recv_with()?.map(|(message, _)| message))
    }

    /// [`Connection::try_recv`], with the descriptors the frame carried.
    ///
    /// # Errors
    ///
    /// As [`Connection::try_recv`].
    pub fn try_recv_with<M: Message>(&mut self) -> io::Result<Option<(M, Vec<OwnedFd>)>> {
        if let Some(frame) = self.take()? {
            return Ok(Some(frame));
        }
        self.pump();
        if let Some(frame) = self.take()? {
            return Ok(Some(frame));
        }
        self.failed().map(|()| None)
    }

    /// Takes every whole frame that arrived and that `pick` selects, decoded as `M`, in arrival
    /// order, and leaves every frame it does not select received in its place, for
    /// [`Connection::try_recv`] or for [`Checkpointable::checkpoint`].
    /// Reads what the socket holds and writes what is queued first. The scan stops at the first
    /// frame that carries descriptors, which stays unread with every frame after it: received
    /// descriptors belong to frames in arrival order.
    ///
    /// This is how a thread answers one kind of message while the connection's usual reader is
    /// busy elsewhere, without reordering or consuming what that reader takes later.
    ///
    /// # Errors
    ///
    /// A frame that does not decode or exceeds the message's bound, and the terminal failure when
    /// no frame was taken.
    pub fn try_take<M: Message>(&mut self, mut pick: impl FnMut(&M) -> bool) -> io::Result<Vec<M>> {
        self.pump();

        // Walk the whole frames at the head of the inbox: a selected one is decoded and dropped
        // from the bytes, every other one is copied to `kept` unchanged.
        let mut taken = Vec::new();
        let mut kept = Vec::new();
        let mut at = 0;
        while let Some(rest) = self.inbox.get(at..) {
            let (Some(length), Some(total), Some(0)) = (
                frame::payload_bytes(rest),
                frame::frame_bytes(rest),
                frame::descriptor_count(rest),
            ) else {
                break;
            };
            if rest.len() < total {
                break;
            }
            if length > M::MAX_BYTES {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    format!(
                        "a frame of {length} bytes exceeds the {} bytes a message takes",
                        M::MAX_BYTES
                    ),
                ));
            }
            let message = M::decode(&rest[frame::HEADER_BYTES..frame::HEADER_BYTES + length])?;
            if pick(&message) {
                taken.push(message);
            } else {
                kept.extend_from_slice(&rest[..total]);
            }
            at += total;
        }

        if taken.is_empty() {
            self.failed()?;
        } else {
            kept.extend_from_slice(&self.inbox[at..]);
            self.inbox = kept;
        }
        Ok(taken)
    }

    /// Waits up to `timeout` for the next message; `None` when none arrived in time.
    ///
    /// # Errors
    ///
    /// As [`Connection::try_recv`].
    pub fn recv<M: Message>(&mut self, timeout: Duration) -> io::Result<Option<M>> {
        Ok(self.recv_with(timeout)?.map(|(message, _)| message))
    }

    /// Waits for the next message, however long that takes: [`Connection::recv_next_with`]
    /// without the descriptors, which are closed.
    ///
    /// # Errors
    ///
    /// As [`Connection::recv_next_with`].
    pub fn recv_next<M: Message>(&mut self) -> io::Result<M> {
        Ok(self.recv_next_with()?.0)
    }

    /// [`Connection::recv`], with the descriptors the frame carried.
    ///
    /// # Errors
    ///
    /// As [`Connection::try_recv`].
    pub fn recv_with<M: Message>(
        &mut self,
        timeout: Duration,
    ) -> io::Result<Option<(M, Vec<OwnedFd>)>> {
        // A timeout too long to be a point in time is no deadline.
        let deadline = Instant::now().checked_add(timeout);
        loop {
            if let Some(frame) = self.try_recv_with()? {
                return Ok(Some(frame));
            }
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            if remaining.is_some_and(|remaining| remaining.is_zero()) {
                return Ok(None);
            }
            self.wait(remaining.unwrap_or(Duration::MAX))?;
        }
    }

    /// Waits with no deadline for the next message, with the descriptors its frame carried. The
    /// wait ends with a message or with the connection: the peer's close, a failure, or a
    /// [`Connection::shutdown`] through any handle of the socket, which is how the owner of a
    /// thread that reads a connection on its behalf stops it.
    ///
    /// # Errors
    ///
    /// As [`Connection::try_recv`]; a closed connection fails with
    /// [`io::ErrorKind::UnexpectedEof`] once every frame that arrived whole before the close was
    /// taken.
    pub fn recv_next_with<M: Message>(&mut self) -> io::Result<(M, Vec<OwnedFd>)> {
        loop {
            if let Some(frame) = self.try_recv_with()? {
                return Ok(frame);
            }
            self.wait_on(None, None)?;
        }
    }

    /// Blocks until something happens the owner can act on, or `timeout` passes: bytes arrive, a
    /// queued frame is written, or the local wake fires (a wake already pending ends the wait at
    /// once). It does not say which, so the caller checks every source of progress afterwards.
    ///
    /// Frames already buffered do not end the wait: a caller that can take a message calls
    /// [`Connection::try_recv`] until it returns `None` before it waits, and one that cannot take
    /// one now still blocks here rather than spinning.
    ///
    /// # Errors
    ///
    /// The terminal failure once the connection failed or the peer closed it: at once when that
    /// is known, and otherwise when it is observed without new bytes arriving first.
    pub fn wait(&mut self, timeout: Duration) -> io::Result<()> {
        self.wait_on(None, Some(timeout)).map(drop)
    }

    /// [`Connection::wait`], which also ends once `interrupt` becomes readable or reaches its
    /// end; returns whether it did. A thread that waits on a connection on its owner's behalf
    /// blocks here, and the owner stops it by writing to, or closing, the other end of
    /// `interrupt` (a pipe).
    ///
    /// # Errors
    ///
    /// As [`Connection::wait`].
    pub fn wait_or(&mut self, interrupt: BorrowedFd<'_>, timeout: Duration) -> io::Result<bool> {
        self.wait_on(Some(interrupt), Some(timeout))
    }

    /// The wait of [`Connection::wait`], [`Connection::wait_or`] and the receives without a
    /// deadline, for at most `timeout` (`None`: no deadline); whether
    /// `interrupt` ended it.
    fn wait_on(
        &mut self,
        interrupt: Option<BorrowedFd<'_>>,
        timeout: Option<Duration>,
    ) -> io::Result<bool> {
        self.failed()?;
        if self.local.take() {
            return Ok(false);
        }

        // A timeout too long to be a point in time is no deadline.
        let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
        let received = self.inbox.len();
        let queued = self.outbox.len();
        loop {
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            let [socket, local] = self.poll_fds();
            let mut descriptors = [
                socket,
                local,
                readable_fd(interrupt.map_or(-1, |fd| fd.as_raw_fd())),
            ];
            // A negative descriptor is one `poll` skips.
            wait_ready(&mut descriptors, remaining)?;
            if descriptors[2].revents != 0 {
                return Ok(true);
            }
            let woken = self.local.take();
            self.pump();

            // Bytes that arrived with the close are reported first; the next wait reports the
            // close.
            let arrived = self.inbox.len() > received;
            let sent = self.outbox.len() < queued;
            if woken || arrived || sent {
                return Ok(false);
            }
            self.failed()?;
            if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
                return Ok(false);
            }
        }
    }

    /// A handle that fires this connection's local wake, for any thread of this process.
    pub fn wake(&self) -> Wake {
        self.local.wake.clone()
    }

    /// The descriptors whose readiness lets this connection make progress: the socket, writable
    /// only while a frame is queued, and the local wake. An owner of several connections polls
    /// them together and then calls [`Connection::try_recv`] on each.
    pub fn poll_fds(&self) -> [libc::pollfd; 2] {
        let writing = if self.outbox.is_empty() {
            0
        } else {
            libc::POLLOUT
        };
        [
            poll_fd(self.as_raw_fd(), libc::POLLIN | writing),
            self.local.poll_fd(),
        ]
    }

    /// Whether the peer closed the connection or it failed; frames that arrived whole before may
    /// still wait to be taken.
    pub fn is_closed(&self) -> bool {
        self.failure.is_some()
    }

    /// Closes the connection both ways at once, whichever handles of its socket this process
    /// holds: the peer reads its end, and a thread waiting on another handle of the socket wakes.
    pub fn shutdown(&self) {
        let _ = match &self.socket {
            Socket::Unix(stream) => stream.shutdown(std::net::Shutdown::Both),
            Socket::Tcp(stream) => stream.shutdown(std::net::Shutdown::Both),
        };
    }

    /// An observer of the peer's close that does not read the connection, for a thread of the
    /// owner's that can wait while the owner's thread is occupied elsewhere.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be duplicated.
    pub fn hangup(&self) -> io::Result<Hangup> {
        Ok(Hangup {
            socket: self.socket.as_fd().try_clone_to_owned()?,
        })
    }

    /// The peer's address over TCP; `None` over a Unix socket.
    pub fn peer_addr(&self) -> Option<SocketAddr> {
        match &self.socket {
            Socket::Tcp(stream) => stream.peer_addr().ok(),
            Socket::Unix(_) => None,
        }
    }

    /// This end's address over TCP, the address the peer reached it at, which is how a process
    /// that binds every interface learns an address its peers route to; `None` over a Unix
    /// socket.
    pub fn local_addr(&self) -> Option<SocketAddr> {
        match &self.socket {
            Socket::Tcp(stream) => stream.local_addr().ok(),
            Socket::Unix(_) => None,
        }
    }

    /// Queues one frame of `message` carrying `descriptors` and writes what the socket takes.
    fn queue<M: Message>(&mut self, message: &M, descriptors: Vec<OwnedFd>) -> io::Result<()> {
        self.failed()?;
        let payload = message.encode()?;
        if payload.len() > M::MAX_BYTES {
            return Err(io::Error::new(
                ErrorKind::InvalidInput,
                format!(
                    "a frame of {} bytes exceeds the {} bytes a message takes",
                    payload.len(),
                    M::MAX_BYTES
                ),
            ));
        }
        self.outbox.extend(frame::segments(&payload, descriptors)?);
        self.try_flush().map(drop)
    }

    /// Takes one whole frame from the received bytes, decoded as `M`, with its descriptors.
    fn take<M: Message>(&mut self) -> io::Result<Option<(M, Vec<OwnedFd>)>> {
        if let Some(length) = frame::payload_bytes(&self.inbox)
            && length > M::MAX_BYTES
        {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!(
                    "a frame of {length} bytes exceeds the {} bytes a message takes",
                    M::MAX_BYTES
                ),
            ));
        }
        let Some((payload, descriptors)) = frame::take(&mut self.inbox, &mut self.descriptors)
        else {
            return Ok(None);
        };
        Ok(Some((M::decode(&payload)?, descriptors)))
    }

    /// Reads what the socket holds and writes what is queued, recording a failure instead of
    /// returning it, so that the frames that arrived whole before it are delivered first.
    fn pump(&mut self) {
        if self.failure.is_some() {
            return;
        }
        if self.chunk.is_empty() {
            match receive_buffer_bytes(self.socket.as_fd()) {
                Ok(bytes) => self.chunk = vec![0_u8; bytes],
                Err(error) => {
                    self.fail(error, "reading the receive buffer's size");
                    return;
                }
            }
        }
        loop {
            match frame::receive_with_descriptors(
                self.socket.as_fd(),
                &mut self.chunk,
                &mut self.descriptors,
            ) {
                // A peer that responds and then exits closes the stream with its last frames
                // unread, so the bytes already taken stay to be formed into frames.
                Ok(0) => {
                    self.failure = Some((
                        ErrorKind::UnexpectedEof,
                        "the peer closed the connection".to_owned(),
                    ));
                    return;
                }
                Ok(count) => self.inbox.extend_from_slice(&self.chunk[..count]),
                Err(error) if error.kind() == ErrorKind::WouldBlock => break,
                Err(error) if error.kind() == ErrorKind::ConnectionReset => {
                    self.failure = Some((
                        ErrorKind::UnexpectedEof,
                        "the peer reset the connection".to_owned(),
                    ));
                    return;
                }
                Err(error) => {
                    self.fail(error, "receiving");
                    return;
                }
            }
        }
        let _ = self.try_flush();
    }

    /// Records `error` of `action` as the terminal failure and returns it.
    fn fail(&mut self, error: io::Error, action: &str) -> io::Error {
        let kind = match error.kind() {
            ErrorKind::BrokenPipe | ErrorKind::ConnectionReset => ErrorKind::UnexpectedEof,
            kind => kind,
        };
        let message = format!("{action}: {error}");
        self.failure = Some((kind, message.clone()));
        // Nothing is written on a failed connection again (every send and flush reports the
        // failure first), so the frames it could not write are dropped with their descriptors: the
        // connection can then be checkpointed ([`Checkpointable::checkpoint`]) for the successor
        // to observe the failure.
        self.outbox.clear();
        io::Error::new(kind, message)
    }

    /// The terminal failure, once there is one; a close that leaves part of a frame unread says
    /// so.
    fn failed(&self) -> io::Result<()> {
        match &self.failure {
            None => Ok(()),
            Some((kind, message)) if self.inbox.is_empty() => {
                Err(io::Error::new(*kind, message.clone()))
            }
            Some((kind, message)) => Err(io::Error::new(
                *kind,
                format!("{message}, with an incomplete frame unread"),
            )),
        }
    }
}

impl Checkpointable for Connection {
    type Snapshot = ConnectionSnapshot;
    type Context = ();
    type Error = io::Error;

    fn checkpoint(self, fds: &mut FdTable) -> io::Result<ConnectionSnapshot> {
        if !self.can_checkpoint() {
            return Err(io::Error::new(
                ErrorKind::WouldBlock,
                "a connection with frames to write or descriptors to take cannot be checkpointed",
            ));
        }
        let (descriptor, unix) = match self.socket {
            Socket::Unix(stream) => (OwnedFd::from(stream), true),
            Socket::Tcp(stream) => (OwnedFd::from(stream), false),
        };
        let fd = fds.push(descriptor);
        Ok(ConnectionSnapshot {
            fd,
            unix,
            received: self.inbox,
        })
    }

    fn restore(snap: ConnectionSnapshot, fds: &mut FdTable, _ctx: &()) -> io::Result<Self> {
        let descriptor = fds.take(snap.fd)?;
        let socket = if snap.unix {
            Socket::Unix(UnixStream::from(descriptor))
        } else {
            Socket::Tcp(TcpStream::from(descriptor))
        };
        let mut connection = Self::new(socket)?;
        connection.inbox = snap.received;
        Ok(connection)
    }
}

impl AsFd for Connection {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.socket.as_fd()
    }
}

impl AsRawFd for Connection {
    fn as_raw_fd(&self) -> RawFd {
        self.socket.as_fd().as_raw_fd()
    }
}

/// A listening socket that hands out connections. A Unix socket's path is removed when the
/// listener closes, unless it was passed on to another process.
pub struct Listener {
    socket: Listening,
    /// The endpoint peers connect to, with the port a TCP listener picked.
    endpoint: Endpoint,
}

/// A bound, listening socket of either kind.
enum Listening {
    /// A Unix socket and the path it is bound at.
    Unix(UnixListener, UnixPath),
    Tcp(TcpListener),
}

/// The path a listening Unix socket is bound at, removed when it is dropped: the path outlives
/// the socket's descriptor otherwise. `None` once the socket was passed to another process, which
/// keeps serving at the path. A socket restored from a predecessor is removed only once its
/// [`Inheritance`] is this process's: until then the path is the predecessor's, which serves on.
struct UnixPath {
    path: Option<PathBuf>,
    /// `None` for a socket this process bound.
    inheritance: Option<Inheritance>,
}

impl UnixPath {
    fn bound(path: PathBuf) -> Self {
        Self {
            path: Some(path),
            inheritance: None,
        }
    }
}

impl Drop for UnixPath {
    fn drop(&mut self) {
        if self
            .inheritance
            .as_ref()
            .is_some_and(|inheritance| !inheritance.owns())
        {
            return;
        }
        if let Some(path) = &self.path {
            let _ = std::fs::remove_file(path);
        }
    }
}

impl Listener {
    /// Listens at `endpoint`, where TCP port 0 picks a free port.
    ///
    /// # Errors
    ///
    /// Fails when the endpoint cannot be bound, for example a Unix socket path that exists.
    pub fn bind(endpoint: &Endpoint) -> io::Result<Self> {
        let failed =
            |error: io::Error| io::Error::new(error.kind(), format!("binding {endpoint}: {error}"));
        let socket = match endpoint {
            Endpoint::Unix(path) => {
                let listener = UnixListener::bind(path).map_err(failed)?;
                Listening::Unix(listener, UnixPath::bound(path.clone()))
            }
            Endpoint::Tcp { host, port } => {
                Listening::Tcp(TcpListener::bind((host.as_str(), *port)).map_err(failed)?)
            }
        };
        Self::listening(socket)
    }

    /// Accepts on a TCP socket that is already bound and listening: one its process inherited
    /// from the process that reserved it, so the address its peers were given is live before the
    /// process starts.
    ///
    /// # Errors
    ///
    /// Fails when the socket's address cannot be read or it cannot be made non-blocking.
    pub fn from_tcp(listener: TcpListener) -> io::Result<Self> {
        Self::listening(Listening::Tcp(listener))
    }

    /// The endpoint the listener is bound at, with the port it picked.
    pub fn endpoint(&self) -> &Endpoint {
        &self.endpoint
    }

    /// A duplicate of the listening socket, which the next image restores while this one listens.
    ///
    /// # Errors
    ///
    /// Fails when the descriptor cannot be duplicated.
    pub fn duplicate(&self) -> io::Result<OwnedFd> {
        match &self.socket {
            Listening::Unix(listener, _) => listener.as_fd().try_clone_to_owned(),
            Listening::Tcp(listener) => listener.as_fd().try_clone_to_owned(),
        }
    }

    /// Takes one waiting connection without blocking; `None` when none waits.
    ///
    /// A connection whose peer reset it, or whose network failed, while it waited to be accepted
    /// is reported by `accept` as an error of the listener; it is skipped, as accept(2)
    /// prescribes, so that a stray client cannot fail whoever is accepting.
    ///
    /// # Errors
    ///
    /// Fails when accepting fails otherwise, or the connection cannot be configured.
    pub fn try_accept(&self) -> io::Result<Option<Connection>> {
        loop {
            let accepted = match &self.socket {
                Listening::Unix(listener, _) => {
                    listener.accept().map(|(stream, _)| Socket::Unix(stream))
                }
                Listening::Tcp(listener) => {
                    listener.accept().map(|(stream, _)| Socket::Tcp(stream))
                }
            };
            match accepted {
                Ok(socket) => return Connection::new(socket).map(Some),
                Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(None),
                // Linux's `accept4(2)` allocates the new descriptor slot before checking whether
                // the listen queue is empty, returning `EMFILE`/`ENFILE` even on an idle listener.
                // Confirm readiness with a zero-timeout poll (which allocates no descriptor) so
                // an idle poll under FD pressure reports `Ok(None)` while a real pending peer
                // still surfaces the exhaustion error.
                Err(error)
                    if matches!(error.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
                        && !crate::os::poll_readable(self.as_fd(), Some(Duration::ZERO))
                            .unwrap_or(true) =>
                {
                    return Ok(None);
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        ErrorKind::ConnectionAborted
                            | ErrorKind::ConnectionReset
                            | ErrorKind::NetworkDown
                            | ErrorKind::NetworkUnreachable
                            | ErrorKind::HostUnreachable
                    ) => {}
                Err(error) => return Err(error),
            }
        }
    }

    /// `socket`, non-blocking, with the endpoint peers reach it at.
    fn listening(socket: Listening) -> io::Result<Self> {
        let endpoint = match &socket {
            Listening::Unix(listener, path) => {
                listener.set_nonblocking(true)?;
                Endpoint::Unix(path.path.clone().unwrap_or_default())
            }
            Listening::Tcp(listener) => {
                listener.set_nonblocking(true)?;
                Endpoint::tcp(listener.local_addr()?)
            }
        };
        Ok(Self { socket, endpoint })
    }
}

/// A restored Unix listener removes its path only once its [`Inheritance`] is this process's.
impl Checkpointable for Listener {
    type Snapshot = ListenerSnapshot;
    type Context = Inheritance;
    type Error = io::Error;

    fn checkpoint(self, fds: &mut FdTable) -> io::Result<ListenerSnapshot> {
        let descriptor = match self.socket {
            Listening::Unix(listener, mut path) => {
                path.path = None;
                OwnedFd::from(listener)
            }
            Listening::Tcp(listener) => OwnedFd::from(listener),
        };
        let fd = fds.push(descriptor);
        Ok(ListenerSnapshot {
            fd,
            endpoint: self.endpoint,
        })
    }

    fn restore(
        snap: ListenerSnapshot,
        fds: &mut FdTable,
        inheritance: &Inheritance,
    ) -> io::Result<Self> {
        let descriptor = fds.take(snap.fd)?;
        let socket = match &snap.endpoint {
            Endpoint::Unix(path) => Listening::Unix(
                UnixListener::from(descriptor),
                UnixPath {
                    path: Some(path.clone()),
                    inheritance: Some(inheritance.clone()),
                },
            ),
            Endpoint::Tcp { .. } => Listening::Tcp(TcpListener::from(descriptor)),
        };
        Self::listening(socket)
    }
}

impl AsRawFd for Listener {
    /// The descriptor that becomes readable when a connection waits.
    fn as_raw_fd(&self) -> RawFd {
        self.as_fd().as_raw_fd()
    }
}

impl AsFd for Listener {
    /// The descriptor that becomes readable when a connection waits, for as long as the listener
    /// is borrowed.
    fn as_fd(&self) -> BorrowedFd<'_> {
        match &self.socket {
            Listening::Unix(listener, _) => listener.as_fd(),
            Listening::Tcp(listener) => listener.as_fd(),
        }
    }
}

/// Fires a local wake from any thread of the process that owns it ([`Connection::wake`],
/// [`Waker::wake`]).
///
/// A wake never travels between processes. It ends the owner's wait for work that did not arrive
/// on a socket, such as a completion another of the owner's threads raised. Wakes fired before
/// the owner takes them coalesce into one.
#[derive(Clone)]
pub struct Wake {
    /// The non-blocking end every fire writes one byte to.
    writer: Arc<UnixStream>,
}

impl Wake {
    /// Fires one wake.
    pub fn wake(&self) {
        // A write refused because the buffer is full loses nothing: the descriptor already holds
        // unread bytes, so it is readable.
        let _ = (&*self.writer).write(&[1]);
    }
}

/// The owner's end of a local wake: the descriptor it polls and drains.
///
/// The descriptor's unread bytes are the wake's only state. Every fire writes one byte and a drain
/// consumes them all, so a wake is reported exactly when its byte is read: one fired while the
/// owner drains is either read and reported by that drain or left readable for the next poll.
struct LocalWake {
    /// The non-blocking end the owner polls and drains.
    reader: UnixStream,
    /// The firing end, shared with every [`Wake`] given out.
    wake: Wake,
}

impl LocalWake {
    fn new() -> io::Result<Self> {
        let (reader, writer) = UnixStream::pair()?;
        reader.set_nonblocking(true)?;
        writer.set_nonblocking(true)?;
        Ok(Self {
            reader,
            wake: Wake {
                writer: Arc::new(writer),
            },
        })
    }

    /// The descriptor to poll for a pending wake.
    fn poll_fd(&self) -> libc::pollfd {
        readable_fd(self.reader.as_raw_fd())
    }

    /// Drains the descriptor; whether any wake had fired.
    fn take(&mut self) -> bool {
        let mut fired = false;
        let mut sink = [0_u8; 64];
        while (&self.reader).read(&mut sink).is_ok_and(|read| read > 0) {
            fired = true;
        }
        fired
    }
}

/// A local wake not tied to a connection.
///
/// The owner of a loop waits on its descriptor ([`Waker::poll_fd`]) among the sources it polls;
/// every thread that has the [`Wake`] it hands out ends that wait by firing it, and the loop then
/// reads the state the firing thread changed.
pub struct Waker {
    local: LocalWake,
}

impl Waker {
    /// A waker with no firing pending.
    ///
    /// # Errors
    ///
    /// Fails when its socket pair cannot be made.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            local: LocalWake::new()?,
        })
    }

    /// A handle that fires this waker, for any thread.
    pub fn wake(&self) -> Wake {
        self.local.wake.clone()
    }

    /// The descriptor a caller that polls several sources includes: it is readable while a
    /// firing is pending.
    pub fn poll_fd(&self) -> libc::pollfd {
        self.local.poll_fd()
    }

    /// Drains a pending firing, whether or not it ended a wait.
    pub fn drain(&mut self) {
        self.local.take();
    }
}

/// The owner's end of a cancellation that blocking waits observe through a descriptor
/// ([`Cancellation`]): it cancels at [`Cancel::cancel`] or when it is dropped, whichever comes
/// first, so a wait passed to another thread ends once its owner lets go of it, however the owner
/// ends.
///
/// The cancellation is the closing of a socket pair's end: the other end then reads its end of
/// file, which `poll` reports as readable to every waiter at once and for good, so one
/// cancellation ends any number of waits, in any order, without being consumed.
pub struct Cancel {
    /// The end whose shutdown, or close, is the cancellation; nothing is ever written to it.
    end: UnixStream,
}

/// A waiter's end of a [`Cancel`], which any number of threads poll beside their own sources.
#[derive(Clone, Debug)]
pub struct Cancellation {
    /// The end that reads its end of file once the owner's end cancelled.
    end: Arc<UnixStream>,
}

impl Cancel {
    /// A cancellation not yet cancelled, and the end its waiters poll.
    ///
    /// # Errors
    ///
    /// Fails when its socket pair cannot be made.
    pub fn new() -> io::Result<(Self, Cancellation)> {
        let (end, waiter) = UnixStream::pair()?;
        waiter.set_nonblocking(true)?;
        Ok((
            Self { end },
            Cancellation {
                end: Arc::new(waiter),
            },
        ))
    }

    /// Cancels: every wait that polls a [`Cancellation`] of this one ends, now and later.
    pub fn cancel(&self) {
        // A socket already shut down reports `NotConnected`, which is a cancellation too.
        let _ = self.end.shutdown(std::net::Shutdown::Both);
    }
}

impl Cancellation {
    /// The descriptor a wait includes among the sources it polls: readable once cancelled.
    pub fn poll_fd(&self) -> libc::pollfd {
        readable_fd(self.end.as_raw_fd())
    }

    /// Whether the owner cancelled, without waiting.
    pub fn is_cancelled(&self) -> bool {
        let mut descriptors = [self.poll_fd()];
        // SAFETY: poll borrows this live array only for the call.
        let ready = unsafe { libc::poll(descriptors.as_mut_ptr(), 1, 0) };
        // Nothing but the end of file ever arrives, so readable is cancelled; a failed poll
        // of a live descriptor cannot happen, and reports the wait as going on.
        ready > 0
    }
}

/// The descriptor a wait passes as its interrupt ([`Connection::wait_or`]): readable once
/// cancelled.
impl AsFd for Cancellation {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.end.as_fd()
    }
}

/// Observes whether a connection's peer closed it, without reading it ([`Connection::hangup`]).
///
/// The observer holds its own descriptor of the connection, so it stays valid whatever happens to
/// the connection it came from.
pub struct Hangup {
    socket: OwnedFd,
}

impl Hangup {
    /// Blocks until the peer closed the connection or it failed, and returns `true`; or until
    /// `cancel` becomes readable or is closed, and returns `false`.
    ///
    /// Data the peer sent and the connection has not read does not hide the close: `poll` reports
    /// the peer's hangup separately from readability (`POLLRDHUP`).
    ///
    /// # Errors
    ///
    /// Fails when the wait fails.
    pub fn wait(&self, cancel: &impl AsRawFd) -> io::Result<bool> {
        let mut descriptors = [
            poll_fd(self.socket.as_raw_fd(), libc::POLLRDHUP),
            readable_fd(cancel.as_raw_fd()),
        ];
        wait_ready(&mut descriptors, None)?;
        let closed = libc::POLLRDHUP | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL;
        Ok(descriptors[1].revents == 0 && descriptors[0].revents & closed != 0)
    }
}

/// Builds a `pollfd` waiting on `fd` for the requested `events`.
#[must_use]
pub fn poll_fd(fd: RawFd, events: libc::c_short) -> libc::pollfd {
    libc::pollfd {
        fd,
        events,
        revents: 0,
    }
}

/// Builds a `pollfd` waiting for `fd` to become readable (`POLLIN`).
#[must_use]
pub fn readable_fd(fd: RawFd) -> libc::pollfd {
    poll_fd(fd, libc::POLLIN)
}

/// Polls `descriptors` once until one is ready or `deadline` passes (forever for `None`), keeping
/// the deadline across signals. Returns after any completed poll, ready or timed out: callers
/// check their own state rather than `revents`.
///
/// # Errors
///
/// Fails when `poll(2)` fails with an error other than `EINTR`.
pub fn wait_until(descriptors: &mut [libc::pollfd], deadline: Option<Instant>) -> io::Result<()> {
    loop {
        // Rounded up to whole milliseconds, so the poll does not return before the deadline.
        let milliseconds = match deadline {
            Some(deadline) => {
                let left = deadline.saturating_duration_since(Instant::now());
                let rounded =
                    left.as_millis() + u128::from(!left.subsec_nanos().is_multiple_of(1_000_000));
                libc::c_int::try_from(rounded).unwrap_or(libc::c_int::MAX)
            }
            None => -1,
        };
        // SAFETY: poll borrows this live array only for the call.
        let result = unsafe {
            libc::poll(
                descriptors.as_mut_ptr(),
                descriptors.len() as libc::nfds_t,
                milliseconds,
            )
        };
        if result >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

/// Polls `descriptors` once until one is ready or `timeout` passes (forever for `None`), keeping
/// the deadline across signals. Returns after any completed poll, ready or timed out: callers
/// check their own state rather than `revents`.
///
/// # Errors
///
/// Fails when `poll(2)` fails with an error other than `EINTR`.
pub fn wait_ready(descriptors: &mut [libc::pollfd], timeout: Option<Duration>) -> io::Result<()> {
    let deadline = timeout.and_then(|timeout| Instant::now().checked_add(timeout));
    wait_until(descriptors, deadline)
}

/// The most bytes one receive from `socket` returns: the size of its receive buffer
/// (`SO_RCVBUF`), which the kernel never exceeds in one call. A reader's buffer of this size reads
/// what the socket holds at once; a larger one reads nothing more and a smaller one splits it.
///
/// # Errors
///
/// What `getsockopt` fails with.
pub fn receive_buffer_bytes(socket: BorrowedFd<'_>) -> io::Result<usize> {
    let bytes = rustix::net::sockopt::socket_recv_buffer_size(socket)?;
    Ok(bytes.max(1))
}

/// Makes a TCP connection fail when its peer's host stops responding, as `liveness` states: an
/// idle connection is probed after half of the bound and fails when the probes, spread over the
/// other half, go without a response; sent data left unacknowledged fails it after the whole bound.
pub fn keep_alive(stream: &TcpStream, liveness: Liveness) -> io::Result<()> {
    use rustix::net::sockopt;

    let half = liveness.bound / 2;
    let user_timeout = u32::try_from(liveness.bound.as_millis()).unwrap_or(u32::MAX);
    sockopt::set_socket_keepalive(stream, true)?;
    sockopt::set_tcp_keepidle(stream, half)?;
    sockopt::set_tcp_keepintvl(stream, half / liveness.probes.max(1))?;
    sockopt::set_tcp_keepcnt(stream, liveness.probes)?;
    sockopt::set_tcp_user_timeout(stream, user_timeout)?;
    Ok(())
}

#[cfg(test)]
mod tests;
