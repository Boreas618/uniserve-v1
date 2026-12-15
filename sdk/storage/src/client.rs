//! The two clients of a Storage Server.
//!
//! [`Client`] is the engine's: one connection that speaks every request of
//! the protocol. A worker calls it synchronously, at startup, close and
//! promotion ([`Client::call`] and the typed operations beside it); a
//! scheduler submits requests ([`Client::submit`]) and collects their
//! responses when the connection is readable ([`Client::pump`],
//! [`Client::take`]), from its step loop. The server's own processes (its
//! Transfer Server and connector), a peer host and an operator use the same
//! connection under their roles.
//!
//! [`ClaimClient`] is the daemon's: one deployment's claim at this host's
//! server, which lasts while the client lives and crosses a daemon's restart
//! in place with its connection (via `service::Checkpointable`).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::io;
use std::net::ToSocketAddrs;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::protocol::{
    Claim, Claimant, ClientMessage, Event, Extent, Hello, Key, KvProgram, Lent, Link, Listing,
    Location, Mode, PeerReader, PeerSecret, Priority, ProgramRecord, ProgramStart, Quota, RESPONSE,
    Refusal, Registration, RemoteTaskKind, Request, Response, RetainedWeights, Role, Rounds, Scope,
    Segment, ServerMessage, Span, StorageRecord, StorageTag, TaskStatus, TensorRecord, Tensors,
    Throttle, UnitLayout, UnitRun, Usage, VERSIONS, Welcome,
};
use crate::queue::QueueDescriptors;
use crate::runtime::{Open, Opened};
use service::Connection;

/// A connection to a Storage Server.
pub struct Client {
    connection: Connection,
    /// The version of the protocol the connection agreed on at its hello.
    version: u32,
    /// Whether the server is another host's, whose responses the protocol bounds
    /// ([`Request::remote_deadline`]); a server of this host closes the connection when it ends.
    remote: bool,
    /// When each request in flight to another host's server must be responded to.
    deadlines: HashMap<u64, Instant>,
    next: u64,
    /// Responses received and not yet taken, by request, each with the
    /// descriptors that came with it.
    responses: HashMap<u64, (Response, Vec<OwnedFd>)>,
    /// Events received and not yet taken, with their descriptors.
    events: VecDeque<(Event, Vec<OwnedFd>)>,
}

impl Client {
    /// Connect to the server at `socket` as `role`.
    pub fn connect(socket: &Path, role: Role) -> Result<Self> {
        Self::open(Connection::new(UnixStream::connect(socket)?)?, role, None)
    }

    /// Connect to the server at `socket` as `role`, saying hello in `window` alone rather than
    /// in this build's whole window: as a client of an older build that speaks no newer
    /// version than `window` does.
    pub fn connect_speaking(socket: &Path, role: Role, window: service::Versions) -> Result<Self> {
        let connection = Connection::new(UnixStream::connect(socket)?)?;
        Self::open_in(connection, role, None, None, window)
    }

    /// Say hello as `role` on `connection`, a connection to this host's server that exists
    /// already: a child's channel, whose other end the server made and keeps as the child's own
    /// (its Mooncake connector's or its Transfer Server's).
    pub fn on_connection(connection: Connection, role: Role) -> Result<Self> {
        Self::open(connection, role, None)
    }

    /// Connect to the server of another host at `address` (`host:port`,
    /// its `Endpoint`) as a [`Role::Peer`] of `deployment`, proving that this host holds the
    /// deployment's peer secret `secret`: the Transfer Server of this host that READs and
    /// WRITEs storage there, or its Storage Server that borrows a lend. Connecting, and every
    /// call after it ([`Client::call`]), fails once
    /// the protocol's bound of its request passes without a response
    /// ([`Request::remote_deadline`]), so a host that stopped responding fails the caller's task
    /// instead of holding it.
    pub fn connect_peer(address: &str, deployment: &str, secret: &PeerSecret) -> Result<Self> {
        let role = Role::Peer {
            deployment: deployment.to_owned(),
        };
        Self::connect_remote(address, role, secret)
    }

    /// Connect to the server of another host at `address` (`host:port`,
    /// its `Endpoint`) as `role`, as [`Self::connect_peer`] does, proving the role's
    /// deployment's peer secret `secret`. A Storage Server reaches another host's this way for
    /// its buffer pools' tasks: as a [`Role::Peer`] to hold host copies it reads, as a
    /// [`Role::Head`] of the deployment to submit a transfer into a rank of that host.
    ///
    /// # Errors
    ///
    /// Fails when no address answers, and with [`Error::Refused`] when the server refuses the
    /// proof ([`Refusal::Unproven`]).
    pub fn connect_remote(address: &str, role: Role, secret: &PeerSecret) -> Result<Self> {
        let mut refused = None;
        for candidate in address.to_socket_addrs()? {
            match std::net::TcpStream::connect_timeout(&candidate, RESPONSE) {
                Ok(stream) => {
                    let _ = service::keep_alive(&stream, service::Liveness::DEAD_PEER);
                    return Self::open_with(Connection::new(stream)?, role, Some(secret), None);
                }
                Err(error) => refused = Some(error),
            }
        }
        Err(Error::Io(refused.unwrap_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{address} names no address"),
            )
        })))
    }

    /// Connect to another host's server like [`Self::connect_remote`], returning `Interrupted`
    /// promptly if `interrupt` becomes readable (or reaches EOF) during TCP connect or handshake.
    ///
    /// # Errors
    ///
    /// Fails with `io::ErrorKind::Interrupted` when `interrupt` fires, `TimedOut` when `timeout`
    /// elapses, or the underlying connect/handshake error.
    pub fn connect_remote_interruptible(
        address: &str,
        role: Role,
        secret: &PeerSecret,
        interrupt: BorrowedFd<'_>,
        timeout: Duration,
    ) -> Result<Self> {
        let deadline = Instant::now() + timeout;
        let mut refused = None;
        for candidate in address.to_socket_addrs()? {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Io(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "connecting to another host timed out",
                )));
            }
            match connect_tcp_interruptible(candidate, interrupt, remaining) {
                Ok(stream) => {
                    let _ = service::keep_alive(&stream, service::Liveness::DEAD_PEER);
                    return Self::open_with(
                        Connection::new(stream)?,
                        role,
                        Some(secret),
                        Some((interrupt, deadline)),
                    );
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                    return Err(Error::Io(error));
                }
                Err(error) => refused = Some(error),
            }
        }
        Err(Error::Io(refused.unwrap_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("{address} names no address"),
            )
        })))
    }

    /// Says hello as `role` in this build's window of versions ([`VERSIONS`])
    /// and reads the server's welcome, within the protocol's response bound for
    /// another host's server: the connection speaks the version the welcome
    /// agrees on. A connection to another host's server (`secret` given) answers the server's
    /// challenge with the proof that it holds `secret` ([`Hello::proof`]) before the welcome.
    ///
    /// # Errors
    ///
    /// [`Error::Version`] when the server speaks no version of this client's
    /// window, [`Error::Refused`] when it refuses the hello otherwise.
    fn open(connection: Connection, role: Role, secret: Option<&PeerSecret>) -> Result<Self> {
        Self::open_with(connection, role, secret, None)
    }

    fn open_with(
        connection: Connection,
        role: Role,
        secret: Option<&PeerSecret>,
        interrupt: Option<(BorrowedFd<'_>, Instant)>,
    ) -> Result<Self> {
        Self::open_in(connection, role, secret, interrupt, VERSIONS)
    }

    /// [`Self::open_with`] in the versions of `window`.
    fn open_in(
        mut connection: Connection,
        role: Role,
        secret: Option<&PeerSecret>,
        interrupt: Option<(BorrowedFd<'_>, Instant)>,
        window: service::Versions,
    ) -> Result<Self> {
        let remote = secret.is_some();
        let hello = Hello::new(window, role);
        connection.send(&ClientMessage::Hello(hello.clone()))?;
        let (interrupt_fd, deadline) = match interrupt {
            Some((fd, deadline)) => (Some(fd), Some(deadline)),
            None => (None, remote.then(|| Instant::now() + RESPONSE)),
        };
        let mut answered = receive_interruptible(&mut connection, interrupt_fd, deadline)?.0;
        if let (ServerMessage::Challenge { nonce }, Some(secret)) = (&answered, secret) {
            let proof = hello.proof(secret, nonce)?;
            connection.send(&ClientMessage::Proof(proof))?;
            answered = receive_interruptible(&mut connection, interrupt_fd, deadline)?.0;
        }
        let welcome = match answered {
            ServerMessage::Welcome(Welcome::Refused {
                refusal: Refusal::Version(refusal),
            }) => return Err(Error::Version(refusal)),
            ServerMessage::Welcome(Welcome::Refused { refusal }) => {
                return Err(Error::Refused(refusal));
            }
            ServerMessage::Welcome(welcome) => welcome,
            other => return Err(Error::Protocol(format!("{other:?} before a welcome"))),
        };
        let version = welcome
            .version(window)
            .map_err(Error::Protocol)?
            .ok_or_else(|| Error::Protocol("the server refused the hello unstated".into()))?;
        Ok(Self {
            connection,
            version,
            remote,
            deadlines: HashMap::new(),
            next: 1,
            responses: HashMap::new(),
            events: VecDeque::new(),
        })
    }

    /// The version of the protocol this connection agreed on at its hello, which every message
    /// on it is of.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// Unwraps this handshaked connection into its raw [`Connection`], agreed protocol version,
    /// next request identifier, and any unsolicited events already buffered.
    ///
    /// # Errors
    ///
    /// Fails if requests are already in flight or responses have not been taken.
    #[expect(
        clippy::type_complexity,
        reason = "raw connection handoff tuple avoids introducing a single-use wrapper struct"
    )]
    pub fn into_connection(
        self,
    ) -> Result<(Connection, u32, u64, VecDeque<(Event, Vec<OwnedFd>)>)> {
        if !self.responses.is_empty() || !self.deadlines.is_empty() {
            return Err(Error::Protocol(
                "cannot unwrap a client with in-flight or untaken responses".into(),
            ));
        }
        Ok((self.connection, self.version, self.next, self.events))
    }

    /// Checkpoints the connection's socket into `fds` and returns `(fd_slot, next_request_id)`
    /// for restoration in the connection's agreed version.
    fn checkpoint_fd(self, fds: &mut service::FdTable) -> Result<(usize, u64)> {
        use service::Checkpointable as _;

        if !self.responses.is_empty() || !self.events.is_empty() {
            return Err(Error::Protocol(
                "a connection with responses or events not taken cannot be checkpointed".into(),
            ));
        }
        let snap = self.connection.checkpoint(fds)?;
        // Only the socket crosses: bytes received and not yet taken would be lost.
        if !snap.received.is_empty() {
            return Err(Error::Protocol(
                "a connection with part of a message received cannot be checkpointed".into(),
            ));
        }
        Ok((snap.fd, self.next))
    }

    /// Restores a Unix connection on this host from `fd_slot` in `fds`, continuing at `next` in
    /// protocol `version`.
    fn restore_fd(
        fd_slot: usize,
        fds: &mut service::FdTable,
        next: u64,
        version: u32,
    ) -> Result<Self> {
        let descriptor = fds.take(fd_slot)?;
        Ok(Self {
            connection: Connection::new(UnixStream::from(descriptor))?,
            version,
            remote: false,
            deadlines: HashMap::new(),
            next,
            responses: HashMap::new(),
            events: VecDeque::new(),
        })
    }

    /// The connection's descriptor, readable when responses or events
    /// arrive.
    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.connection.as_fd()
    }

    /// Send `request` with `descriptors` and return its identity. The
    /// response is taken with [`Self::wait`] or [`Self::take`].
    pub fn submit(&mut self, request: &Request, descriptors: &[BorrowedFd<'_>]) -> Result<u64> {
        let id = self.next;
        self.next += 1;
        if self.remote {
            self.deadlines
                .insert(id, Instant::now() + request.remote_deadline());
        }
        self.connection.send_with(
            &ClientMessage::Request {
                id,
                request: request.clone(),
            },
            descriptors,
        )?;
        Ok(id)
    }

    /// Read what the server sent without blocking, and write what waits to be sent.
    pub fn pump(&mut self) -> Result<()> {
        self.route()
    }

    /// The response to request `id`, with the descriptors that came with
    /// it, when it has arrived.
    pub fn take(&mut self, id: u64) -> Option<(Response, Vec<OwnedFd>)> {
        let response = self.responses.remove(&id);
        if response.is_some() {
            self.deadlines.remove(&id);
        }
        response
    }

    /// The next event received, with the descriptors that came with it.
    pub fn next_event(&mut self) -> Option<(Event, Vec<OwnedFd>)> {
        self.events.pop_front()
    }

    /// Reads the connection to the server's close, which a connection that gave its claim over
    /// reaches once the server wrote everything it owed it ([`Request::TakeClaim`]), and returns
    /// every event received and not yet taken, in the order the server sent them.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails otherwise than by the server's close, or when a response
    /// arrives: a connection that gave its claim over had no request in flight.
    fn read_to_end(mut self) -> Result<VecDeque<(Event, Vec<OwnedFd>)>> {
        loop {
            match receive(&mut self.connection, None) {
                Ok((ServerMessage::Event(event), descriptors)) => {
                    self.events.push_back((event, descriptors));
                }
                Ok((other, _)) => {
                    return Err(Error::Protocol(format!(
                        "{other:?} on a connection that gave its claim over"
                    )));
                }
                Err(Error::Io(error)) if error.kind() == io::ErrorKind::UnexpectedEof => {
                    return Ok(self.events);
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Blocks until task `task` ended, `interrupt` (when given) becomes readable or reaches its
    /// end, or `deadline` (when given) passes; returns the bytes the task copied and how it
    /// ended. Its
    /// progress events are discarded; other tasks' events stay queued for their owners.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails.
    pub fn wait_task(
        &mut self,
        task: u64,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<Wait<(u64, TaskStatus)>> {
        self.wait_event(interrupt, deadline, |events| {
            let mut ended = None;
            events.retain(|(event, _)| match event {
                Event::TaskProgress { task: found, .. } if *found == task => false,
                Event::TaskEnded {
                    task: found,
                    bytes,
                    status,
                } if *found == task => {
                    ended = Some((*bytes, status.clone()));
                    false
                }
                _ => true,
            });
            ended
        })
    }

    /// Blocks until one of the pages tasks `tasks` ([`Request::Pages`]) reported its results,
    /// `interrupt` (when given) becomes readable or reaches its end, or `deadline` (when given)
    /// passes; returns the task and its results, one per page.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails.
    pub fn wait_pages(
        &mut self,
        tasks: &[u64],
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<Wait<(u64, Vec<bool>)>> {
        self.wait_event(interrupt, deadline, |events| {
            let at = events.iter().position(|(event, _)| {
                matches!(event, Event::PagesMoved { task, .. } if tasks.contains(task))
            })?;
            match events.remove(at)?.0 {
                Event::PagesMoved { task, results } => Some((task, results)),
                _ => None,
            }
        })
    }

    /// Blocks until an event is received, `interrupt` (when given) becomes readable or reaches its
    /// end, or `deadline` (when given) passes; returns the earliest event not yet taken, with the
    /// descriptors that came with it.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails.
    pub fn wait_next_event(
        &mut self,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<Wait<(Event, Vec<OwnedFd>)>> {
        self.wait_event(interrupt, deadline, VecDeque::pop_front)
    }

    /// Blocks until request `id` has its response, `interrupt` (when given) becomes readable or
    /// reaches its end, or `deadline` (when given) passes. Unlike [`Self::wait`], the protocol's
    /// bound of the request on another host's server ([`Request::remote_deadline`]) does not end
    /// the wait: a request that may have taken effect there, such as a task's submission, is
    /// waited for as long as the connection stands. Events received meanwhile stay queued.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails.
    pub fn wait_response(
        &mut self,
        id: u64,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<Wait<(Response, Vec<OwnedFd>)>> {
        self.deadlines.remove(&id);
        self.wait_for(interrupt, deadline, |client| client.responses.remove(&id))
    }

    /// Blocks until `found` takes an event from those received, `interrupt` becomes readable,
    /// or `deadline` passes.
    fn wait_event<T>(
        &mut self,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
        mut found: impl FnMut(&mut VecDeque<(Event, Vec<OwnedFd>)>) -> Option<T>,
    ) -> Result<Wait<T>> {
        self.wait_for(interrupt, deadline, |client| found(&mut client.events))
    }

    /// Blocks until `found` takes what it waits for from what the client received, `interrupt`
    /// becomes readable, or `deadline` passes.
    fn wait_for<T>(
        &mut self,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
        mut found: impl FnMut(&mut Self) -> Option<T>,
    ) -> Result<Wait<T>> {
        loop {
            let routed = self.route();
            if let Some(event) = found(self) {
                return Ok(Wait::Done(event));
            }
            routed?;
            let remaining = deadline.map_or(Duration::MAX, |deadline| {
                deadline.saturating_duration_since(Instant::now())
            });
            if remaining.is_zero() {
                return Ok(Wait::TimedOut);
            }
            let interrupted = match interrupt {
                Some(interrupt) => self.connection.wait_or(interrupt, remaining)?,
                None => self.connection.wait(remaining).map(|()| false)?,
            };
            if interrupted {
                return Ok(Wait::Interrupted);
            }
        }
    }

    /// Block until request `id` has its response: within the protocol's bound of the request
    /// on another host's server ([`Request::remote_deadline`]), unbounded on this host's.
    pub fn wait(&mut self, id: u64) -> Result<(Response, Vec<OwnedFd>)> {
        let deadline = self.deadlines.remove(&id);
        loop {
            if let Some(response) = self.responses.remove(&id) {
                return Ok(response);
            }
            let (message, descriptors) = receive(&mut self.connection, deadline)?;
            self.deliver(message, descriptors)?;
        }
    }

    /// Send `request` and block for its response, which may be the server's
    /// refusal ([`Response::Error`]).
    pub fn call(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> Result<(Response, Vec<OwnedFd>)> {
        let id = self.submit(request, descriptors)?;
        self.wait(id)
    }

    /// Route every complete message received; the server's close, once every message before it
    /// was routed, is an error.
    fn route(&mut self) -> Result<()> {
        while let Some((message, descriptors)) = self.connection.try_recv_with::<ServerMessage>()? {
            self.deliver(message, descriptors)?;
        }
        Ok(())
    }

    fn deliver(&mut self, message: ServerMessage, descriptors: Vec<OwnedFd>) -> Result<()> {
        match message {
            ServerMessage::Response { id, response } => {
                self.responses.insert(id, (response, descriptors));
            }
            ServerMessage::Event(event) => self.events.push_back((event, descriptors)),
            ServerMessage::Welcome(_) => {
                return Err(Error::Protocol("a second welcome".into()));
            }
            ServerMessage::Challenge { .. } => {
                return Err(Error::Protocol("a challenge after the welcome".into()));
            }
        }
        Ok(())
    }

    /// Send `request` and block for its response; the server's refusal is
    /// the error.
    fn request(
        &mut self,
        request: &Request,
        descriptors: &[BorrowedFd<'_>],
    ) -> Result<(Response, Vec<OwnedFd>)> {
        match self.call(request, descriptors)? {
            (Response::Error { kind, message }, _) => Err(Error::Server { kind, message }),
            (
                Response::Refused {
                    shortfall,
                    retirement,
                },
                _,
            ) => Err(Error::refused(shortfall, retirement)),
            response => Ok(response),
        }
    }

    /// See [`Request::Claim`]: become the deployment's head, `claimant`
    /// placing `scopes` on the host for `epoch`, and end every epoch of
    /// `retire` there.
    pub fn claim(
        &mut self,
        claimant: Claimant,
        epoch: u64,
        scopes: Vec<Scope>,
        retire: Vec<u64>,
    ) -> Result<Claim> {
        let request = Request::Claim {
            claimant,
            scopes,
            epoch,
            retire,
        };
        match self.request(&request, &[])?.0 {
            Response::Claimed { claim } => Ok(claim),
            other => Err(unexpected("claim", &other)),
        }
    }

    /// See [`Request::Publish`]: make the claimed, committed epochs' tensors
    /// shared together.
    pub fn publish(&mut self, epochs: Vec<u64>) -> Result<()> {
        match self.request(&Request::Publish { epochs }, &[])?.0 {
            Response::Published => Ok(()),
            other => Err(unexpected("publish", &other)),
        }
    }

    /// See [`Request::GiveUp`]: give up the head's unpublished `epochs`. A server whose agreed
    /// version predates the request (60) keeps no such state: `Ok(false)`, nothing asked.
    pub fn give_up(&mut self, epochs: Vec<u64>) -> Result<bool> {
        if self.version() < 60 {
            return Ok(false);
        }
        match self.request(&Request::GiveUp { epochs }, &[])?.0 {
            Response::GivenUp => Ok(true),
            other => Err(unexpected("give_up", &other)),
        }
    }

    /// See [`Request::Unclaim`]: end `epoch`'s retention of `scopes`. Returns how many tensors
    /// were released.
    pub fn unclaim(&mut self, epoch: u64, scopes: Vec<Scope>) -> Result<u64> {
        match self.request(&Request::Unclaim { epoch, scopes }, &[])?.0 {
            Response::Unclaimed { released } => Ok(released),
            other => Err(unexpected("unclaim", &other)),
        }
    }

    /// See [`Request::KeepWeights`]. Returns how many tensors were released.
    pub fn keep_weights(&mut self, epochs: Vec<u64>, cache_keys: Vec<Key>) -> Result<u64> {
        match self
            .request(&Request::KeepWeights { epochs, cache_keys }, &[])?
            .0
        {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected("keep_weights", &other)),
        }
    }

    /// See [`Request::Offload`]. Returns how many storages moved to host
    /// storage and their bytes, once every copy ended.
    pub fn offload(&mut self, epoch: u64) -> Result<(u64, u64)> {
        match self.request(&Request::Offload { epoch }, &[])?.0 {
            Response::Moved { storages, bytes } => Ok((storages, bytes)),
            other => Err(unexpected("offload", &other)),
        }
    }

    /// See [`Request::Restore`]. Returns how many storages returned to
    /// their GPUs and their bytes, once every copy ended.
    pub fn restore(&mut self, epoch: u64) -> Result<(u64, u64)> {
        match self.request(&Request::Restore { epoch }, &[])?.0 {
            Response::Moved { storages, bytes } => Ok((storages, bytes)),
            other => Err(unexpected("restore", &other)),
        }
    }

    /// See [`Request::Retain`]: retain the copies of `keys` at the
    /// locations `at` (every copy when empty). Returns how many tensors
    /// were released.
    pub fn retain(&mut self, keys: Vec<Key>, at: Vec<Location>) -> Result<u64> {
        match self.request(&Request::Retain { keys, at }, &[])?.0 {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected("retain", &other)),
        }
    }

    /// See [`Request::Unretain`]: end the caller's scope+epoch retention of `keys`, keeping every
    /// other retained key at `at` (every location when empty). Returns how many tensors were
    /// released.
    pub fn unretain(&mut self, keys: Vec<Key>, at: Vec<Location>) -> Result<u64> {
        match self.request(&Request::Unretain { keys, at }, &[])?.0 {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected("unretain", &other)),
        }
    }

    /// See [`Request::Get`]: the copies of `keys` at the locations `at`
    /// (every copy when empty), with one descriptor per storage of the
    /// response, in order.
    pub fn get(
        &mut self,
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        let response = self.request(&Request::Get { keys, mode, at }, &[])?;
        tensors(response)
    }

    /// See [`Request::Allocate`]: storage of at least `bytes` at `location` the server created
    /// for the caller, admitted against its deployment's quota at the size its creator observed.
    /// Returns the storage's number, which a [`Client::put`] names, its record and its
    /// writable descriptor; a refusal for want of quota is [`ErrorKind::Quota`].
    ///
    /// [`ErrorKind::Quota`]: crate::protocol::ErrorKind::Quota
    pub fn allocate(
        &mut self,
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<(u64, StorageRecord, OwnedFd)> {
        let request = Request::Allocate {
            location,
            bytes,
            segment,
        };
        match self.request(&request, &[])? {
            (Response::Allocated { storage, record }, descriptors) => {
                let mut descriptors = descriptors.into_iter();
                match (descriptors.next(), descriptors.next()) {
                    (Some(descriptor), None) => Ok((storage, record, descriptor)),
                    _ => Err(Error::Protocol(
                        "an allocation arrived without its one descriptor".to_owned(),
                    )),
                }
            }
            (other, _) => Err(unexpected("allocate", &other)),
        }
    }

    /// See [`Request::AllocateBatch`]: create a batch of storages at `location` atomically in one
    /// round-trip, admitted together against quota and GPU room.
    pub fn allocate_batch(
        &mut self,
        location: Location,
        sizes: Vec<u64>,
    ) -> Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        self.allocate_batch_segments(location, sizes, Vec::new())
    }

    /// See [`Request::AllocateBatch`]: create a batch of storages at `location` atomically with
    /// optional per-storage KV [`Segment`] tags (`segments` empty or matching `sizes.len()`).
    pub fn allocate_batch_segments(
        &mut self,
        location: Location,
        sizes: Vec<u64>,
        segments: Vec<Option<Segment>>,
    ) -> Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let expected = sizes.len();
        let request = Request::AllocateBatch {
            location,
            sizes,
            segments,
        };
        match self.request(&request, &[])? {
            (Response::AllocatedBatch { storages }, descriptors) => {
                if storages.len() != expected || descriptors.len() != expected {
                    return Err(Error::Protocol(format!(
                        "allocate_batch returned {} records and {} descriptors for {expected} requested",
                        storages.len(),
                        descriptors.len()
                    )));
                }
                Ok(storages
                    .into_iter()
                    .zip(descriptors)
                    .map(|((storage, record), descriptor)| (storage, record, descriptor))
                    .collect())
            }
            (other, _) => Err(unexpected("allocate_batch", &other)),
        }
    }

    /// See [`Request::Put`]: publish `tensors` in the storages `storages`, each a storage the
    /// server created for the caller ([`Client::allocate`]), which each tensor's
    /// [`TensorRecord::storage`] indexes.
    pub fn put(&mut self, storages: Vec<u64>, tensors: Vec<TensorRecord>) -> Result<()> {
        match self.request(&Request::Put { storages, tensors }, &[])?.0 {
            Response::Put => Ok(()),
            other => Err(unexpected("put", &other)),
        }
    }

    /// See [`Request::Derive`]: derive `tensors`, each on the GPU it states, from the tensors
    /// `spans` copy, in `rounds` over the spans. Blocks until every copy landed and the tensors
    /// are published; returns the size of their storages in all.
    pub fn derive(
        &mut self,
        tensors: Vec<(Location, TensorRecord)>,
        spans: Vec<Span>,
        rounds: Rounds,
    ) -> Result<u64> {
        let request = Request::Derive {
            tensors,
            spans,
            rounds,
        };
        match self.request(&request, &[])?.0 {
            Response::Derived { bytes } => Ok(bytes),
            other => Err(unexpected("derive", &other)),
        }
    }

    /// See [`Request::Promote`].
    pub fn promote(&mut self, keys: Vec<Key>) -> Result<()> {
        match self.request(&Request::Promote { keys }, &[])?.0 {
            Response::Promoted => Ok(()),
            other => Err(unexpected("promote", &other)),
        }
    }

    /// See [`Request::Release`].
    pub fn release(&mut self, keys: Vec<Key>) -> Result<()> {
        match self.request(&Request::Release { keys }, &[])?.0 {
            Response::Released => Ok(()),
            other => Err(unexpected("release", &other)),
        }
    }

    /// See [`Request::Quota`]. Returns the quotas of `gpu` the caller
    /// reserves against; a refusal is [`ErrorKind::Quota`], whose message
    /// names every reservation of the quota it would overrun.
    ///
    /// [`ErrorKind::Quota`]: crate::protocol::ErrorKind::Quota
    pub fn reserve(
        &mut self,
        gpu: [u8; 16],
        total: u64,
        limit: Option<u64>,
        reservations: Vec<(StorageTag, u64)>,
    ) -> Result<Vec<Quota>> {
        self.reserve_with_outside_limit(gpu, total, limit, None, reservations)
    }

    /// Like [`Self::reserve`], additionally declaring a per-deployment, per-GPU cap on
    /// outside-quota reservations ([`StorageTag::Sanitizer`], enforced authoritatively by
    /// `DeviceStorage`).
    pub fn reserve_with_outside_limit(
        &mut self,
        gpu: [u8; 16],
        total: u64,
        limit: Option<u64>,
        outside_limit: Option<u64>,
        reservations: Vec<(StorageTag, u64)>,
    ) -> Result<Vec<Quota>> {
        let request = Request::Quota {
            gpu,
            total,
            limit,
            outside_limit,
            reservations,
        };
        match self.request(&request, &[])?.0 {
            Response::Usage(usage) => Ok(usage.quotas),
            other => Err(unexpected("quota", &other)),
        }
    }

    /// See [`Request::Usage`]: the quotas of `gpus` (every GPU when empty),
    /// what the host admits of new host storage, and what the tasks of the
    /// client's deployment copied.
    pub fn usage(&mut self, gpus: Vec<[u8; 16]>) -> Result<Usage> {
        match self.request(&Request::Usage { gpus }, &[])?.0 {
            Response::Usage(usage) => Ok(usage),
            other => Err(unexpected("usage", &other)),
        }
    }

    /// See [`Request::Submit`]. Returns the task, whose progress and end
    /// arrive as events.
    pub fn copy(&mut self, spans: Vec<Span>, priority: Priority, update: u64) -> Result<u64> {
        let request = Request::Submit {
            spans,
            priority,
            update,
            token: None,
        };
        match self.request(&request, &[])?.0 {
            Response::Submitted { task } => Ok(task),
            other => Err(unexpected("submit", &other)),
        }
    }

    /// See [`Request::OpenSession`]: hold the Transfer Server's contexts on
    /// `gpus` between tasks until [`Client::close_session`] or the
    /// connection closes.
    pub fn open_session(&mut self, gpus: Vec<[u8; 16]>) -> Result<u64> {
        match self.request(&Request::OpenSession { gpus }, &[])?.0 {
            Response::SessionOpened { session } => Ok(session),
            other => Err(unexpected("open session", &other)),
        }
    }

    /// See [`Request::CloseSession`]; running tasks keep their own holds.
    pub fn close_session(&mut self, session: u64) -> Result<()> {
        match self.request(&Request::CloseSession { session }, &[])?.0 {
            Response::SessionClosed => Ok(()),
            other => Err(unexpected("close session", &other)),
        }
    }

    /// See [`Request::Cancel`]. Returns how many tasks were cancelled.
    pub fn cancel(&mut self, tasks: Vec<u64>, update: Option<u64>) -> Result<u64> {
        match self.request(&Request::Cancel { tasks, update }, &[])?.0 {
            Response::Cancelled { tasks } => Ok(tasks),
            other => Err(unexpected("cancel", &other)),
        }
    }

    /// See [`Request::Throttle`].
    pub fn throttle(&mut self, links: Vec<Link>, throttle: Throttle) -> Result<()> {
        match self.request(&Request::Throttle { links, throttle }, &[])?.0 {
            Response::Throttled => Ok(()),
            other => Err(unexpected("throttle", &other)),
        }
    }

    /// See [`Request::Expose`]: `ranges` of `deployment`'s regions exposed for READs. Returns the
    /// exposure, which [`Client::unexpose`] ends, the metadata of the agent of `transport` in the
    /// server's Transfer Server, and each range's registration, in order.
    pub fn expose(
        &mut self,
        deployment: String,
        ranges: Vec<Extent>,
        transport: hlse::kv::Transport,
    ) -> Result<(u64, Vec<u8>, Vec<Registration>)> {
        self.expose_as(deployment, ranges, transport, None)
    }

    /// See [`Request::Expose`], stamping the caller's optional [`PeerReader`] lineage so revoked
    /// fabric exposures settle across reconnects and Transfer Server restarts.
    pub fn expose_as(
        &mut self,
        deployment: String,
        ranges: Vec<Extent>,
        transport: hlse::kv::Transport,
        reader: Option<PeerReader>,
    ) -> Result<(u64, Vec<u8>, Vec<Registration>)> {
        self.expose_with(deployment, ranges, transport, reader, false)
    }

    /// See [`Request::Expose`], stamping optional [`PeerReader`] lineage and `fabric_only` hint.
    /// When `fabric_only` is `true` and every exposed range has a [`FabricExport`], the peer
    /// server skips RDMA staging allocation and returns empty `metadata` with fabric-bearing
    /// [`Registration`] entries.
    pub fn expose_with(
        &mut self,
        deployment: String,
        ranges: Vec<Extent>,
        transport: hlse::kv::Transport,
        reader: Option<PeerReader>,
        fabric_only: bool,
    ) -> Result<(u64, Vec<u8>, Vec<Registration>)> {
        let request = Request::Expose {
            deployment,
            ranges,
            transport,
            reader,
            fabric_only,
        };
        match self.request(&request, &[])?.0 {
            Response::Exposed {
                exposure,
                metadata,
                regions,
            } => Ok((exposure, metadata, regions)),
            other => Err(unexpected("expose", &other)),
        }
    }

    /// See [`Request::Peers`]: from the claim's holder, the deployment's peer secret, which
    /// connections from other hosts of the deployment prove.
    pub fn admit_peers(&mut self, secret: PeerSecret) -> Result<()> {
        match self.request(&Request::Peers { secret }, &[])?.0 {
            Response::Noted => Ok(()),
            other => Err(unexpected("peers", &other)),
        }
    }

    /// See [`Request::Unexpose`]: end a READ exposure and release its staging places.
    pub fn unexpose(&mut self, exposure: u64) -> Result<()> {
        self.unexpose_as(exposure, None)
    }

    /// See [`Request::Unexpose`], stamping the caller's optional [`PeerReader`] lineage.
    pub fn unexpose_as(&mut self, exposure: u64, reader: Option<PeerReader>) -> Result<()> {
        match self
            .request(&Request::Unexpose { exposure, reader }, &[])?
            .0
        {
            Response::Unexposed => Ok(()),
            other => Err(unexpected("unexpose", &other)),
        }
    }

    /// See [`Request::WatchFabric`]: subscribe this peer connection to lender fabric-handle
    /// invalidation events for `(deployment, reader)`. Returns `Ok(false)` without sending a
    /// request when the peer agreed on a protocol version older than
    /// [`protocol::FABRIC_IMPORT_CACHE`].
    pub fn watch_fabric(&mut self, deployment: String, reader: PeerReader) -> Result<bool> {
        if self.version < crate::protocol::FABRIC_IMPORT_CACHE {
            return Ok(false);
        }
        match self
            .request(&Request::WatchFabric { deployment, reader }, &[])?
            .0
        {
            Response::WatchingFabric => Ok(true),
            other => Err(unexpected("watch_fabric", &other)),
        }
    }

    /// See [`Request::FabricEvicted`]: acknowledge completion of [`Event::EvictFabric`] `seq`
    /// after all matching cached imports have been unmapped, released, and flushed.
    pub fn fabric_evicted(&mut self, seq: u64) -> Result<()> {
        match self.request(&Request::FabricEvicted { seq }, &[])?.0 {
            Response::Noted => Ok(()),
            other => Err(unexpected("fabric_evicted", &other)),
        }
    }

    /// See [`Request::ConfirmStopped`]: query whether a remote copy has provably stopped on this
    /// peer, returning `Ok(Wait::Done(stopped))`, `Ok(Wait::Interrupted)`, or `Ok(Wait::TimedOut)`.
    pub fn confirm_stopped(
        &mut self,
        kind: RemoteTaskKind,
        task: Option<u64>,
        token: Option<[u8; 16]>,
        interrupt: Option<BorrowedFd<'_>>,
        deadline: Option<Instant>,
    ) -> Result<Wait<bool>> {
        let id = self.submit(&Request::ConfirmStopped { kind, task, token }, &[])?;
        match self.wait_response(id, interrupt, deadline)? {
            Wait::Done((Response::TaskStopped { stopped }, _)) => Ok(Wait::Done(stopped)),
            Wait::Done((Response::Error { kind, message }, _)) => {
                Err(Error::Server { kind, message })
            }
            Wait::Done((other, _)) => Err(unexpected("confirm_stopped", &other)),
            Wait::Interrupted => Ok(Wait::Interrupted),
            Wait::TimedOut => Ok(Wait::TimedOut),
        }
    }

    /// See [`Request::Status`]: the server's readiness record.
    pub fn status(&mut self) -> Result<crate::settings::Readiness> {
        match self.request(&Request::Status, &[])?.0 {
            Response::Status(readiness) => Ok(*readiness),
            other => Err(unexpected("status", &other)),
        }
    }

    /// Closes the connection and returns once the server ended its side of it, which it does
    /// once it acted on the close: what the connection held at the server (its role, its
    /// requests, its processes' write access while the process is gone) has ended, so the caller
    /// observes the server without this client. What arrives meanwhile is dropped.
    ///
    /// # Errors
    ///
    /// Fails when the connection fails otherwise than by the server's close.
    pub fn close(mut self) -> Result<()> {
        self.connection.flush()?;
        // Shutting the socket's sending side ends it at the server whatever other handles of the
        // socket exist, such as a forked child's before it executes.
        rustix::net::shutdown(self.connection.as_fd(), rustix::net::Shutdown::Write)
            .map_err(io::Error::from)?;
        loop {
            match self.connection.recv_with::<ServerMessage>(Duration::MAX) {
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
                Err(error) => return Err(error.into()),
            }
        }
    }

    /// See [`Request::List`].
    pub fn list(&mut self) -> Result<Listing> {
        match self.request(&Request::List, &[])?.0 {
            Response::Listing(listing) => Ok(*listing),
            other => Err(unexpected("list", &other)),
        }
    }

    /// See [`Request::PeerWeights`]: read the shared tensors and weights manifests the peer
    /// Storage Server at `endpoint` retains for this worker's deployment.
    pub fn peer_weights(&mut self, endpoint: String) -> Result<RetainedWeights> {
        match self.request(&Request::PeerWeights { endpoint }, &[])?.0 {
            Response::Weights(weights) => Ok(weights),
            other => Err(unexpected("peer_weights", &other)),
        }
    }

    /// See [`Request::Weights`]: from a [`Role::Peer`] connection or a local
    /// [`Role::Operator`] one, read the shared tensors and weights manifests the server retains
    /// for `deployment`.
    pub fn weights(&mut self, deployment: String) -> Result<RetainedWeights> {
        match self.request(&Request::Weights { deployment }, &[])?.0 {
            Response::Weights(weights) => Ok(weights),
            other => Err(unexpected("weights", &other)),
        }
    }

    /// See [`Request::Configure`]: the running server serves with `settings` from now on.
    pub fn configure(&mut self, settings: crate::settings::ServerSettings) -> Result<()> {
        match self.request(&Request::Configure { settings }, &[])?.0 {
            Response::Configured => Ok(()),
            other => Err(unexpected("configure", &other)),
        }
    }

    /// See [`Request::Open`]: open the epoch's session with the buffer
    /// pool, in the newest version of its interface both speak. Returns the
    /// response and one queue pair's descriptors per scheduler, in the order the
    /// layout lists them, each for [`QueuePair::open`](crate::QueuePair::open)
    /// as the engine's end.
    pub fn open_pool(&mut self, open: Open) -> Result<(Opened, Vec<QueueDescriptors>)> {
        let schedulers = open.schedulers.len();
        let offered = open.versions();
        match self.request(&Request::Open(open), &[])? {
            (Response::Opened(opened), descriptors) => {
                if let Some(offered) = offered {
                    opened.agreed(offered).map_err(Error::Protocol)?;
                }
                let count = descriptors.len();
                if count != schedulers * QueueDescriptors::COUNT
                    || opened.registers.len() != schedulers
                {
                    return Err(Error::Protocol(format!(
                        "{schedulers} schedulers were responded to with {count} descriptors of queue \
                         pairs"
                    )));
                }
                let mut descriptors = descriptors.into_iter();
                let pairs = std::iter::from_fn(|| QueueDescriptors::take(&mut descriptors));
                Ok((opened, pairs.collect()))
            }
            (other, _) => Err(unexpected("open", &other)),
        }
    }

    /// See [`Request::Close`]: the epoch's workers have stopped.
    pub fn close_pool(&mut self) -> Result<()> {
        match self.request(&Request::Close, &[])?.0 {
            Response::Closed => Ok(()),
            other => Err(unexpected("close", &other)),
        }
    }

    /// See [`Request::Place`]: where this rank's part `part` (its index in
    /// its worker group) of the units of the device region `region` lies in
    /// the device memory `memory`.
    pub fn place(
        &mut self,
        region: String,
        memory: String,
        part: u32,
        runs: Vec<UnitRun>,
        layout: Option<UnitLayout>,
    ) -> Result<()> {
        let request = Request::Place {
            region,
            memory,
            part,
            runs,
            layout,
        };
        match self.request(&request, &[])?.0 {
            Response::Placed => Ok(()),
            other => Err(unexpected("place", &other)),
        }
    }

    /// See [`Request::PlaceRemote`]: where part `part` of the units of the
    /// device region `region` lies in the device memory `memory`, for its
    /// rank of the host whose Storage Server listens at `endpoint`.
    pub fn place_remote(
        &mut self,
        region: String,
        memory: String,
        part: u32,
        endpoint: String,
        runs: Vec<UnitRun>,
        layout: Option<UnitLayout>,
    ) -> Result<()> {
        let request = Request::PlaceRemote {
            region,
            memory,
            part,
            endpoint,
            runs,
            layout,
        };
        match self.request(&request, &[])?.0 {
            Response::Placed => Ok(()),
            other => Err(unexpected("place remote", &other)),
        }
    }

    /// See [`Request::Grant`]: the ranks created `run`, consecutive segments
    /// of the device region `region` each with its units, the first from
    /// unit `first`.
    pub fn grant(&mut self, region: String, first: u32, run: &[(Segment, u32)]) -> Result<()> {
        let Some((&(segment, units), following)) = run.split_first() else {
            return Ok(());
        };
        let request = Request::Grant {
            region,
            segment,
            first,
            units,
            following: following.to_vec(),
        };
        match self.request(&request, &[])?.0 {
            Response::Granted => Ok(()),
            other => Err(unexpected("grant", &other)),
        }
    }

    /// See [`Request::Withdraw`]: the ranks are to release `segment` of the
    /// memory space of the device region `region`.
    pub fn withdraw(&mut self, region: String, segment: Segment) -> Result<()> {
        match self.request(&Request::Withdraw { region, segment }, &[])?.0 {
            Response::Withdrawn => Ok(()),
            other => Err(unexpected("withdraw", &other)),
        }
    }

    /// See [`Request::Segments`]: read the authoritative segment table currently held by the
    /// buffer pool for the memory space of device region `region`.
    pub fn segments(&mut self, region: String) -> Result<crate::runtime::Segments> {
        Ok(self.region_state(region)?.0)
    }

    /// See [`Request::Segments`]: read the authoritative segment table, minimum mapped units of
    /// any other open session sharing `region`, and open session count for device region `region`.
    pub fn region_state(
        &mut self,
        region: String,
    ) -> Result<(crate::runtime::Segments, Option<u32>, Option<u32>)> {
        match self
            .request(&Request::Segments { region, tail: None }, &[])?
            .0
        {
            Response::Segments {
                segments,
                peer_mapped_units,
                sessions,
            } => Ok((segments, peer_mapped_units, sessions)),
            other => Err(unexpected("segments", &other)),
        }
    }

    /// See [`Request::HostPart`]: part `part` (the rank's index in its
    /// worker group) of the host region `region`, `bytes` of every unit.
    /// Returns the part's units and its memfd.
    pub fn host_part(
        &mut self,
        region: String,
        part: u32,
        bytes: u64,
        numa_node: Option<u32>,
    ) -> Result<(u32, OwnedFd)> {
        let request = Request::HostPart {
            region,
            part,
            bytes,
            numa_node,
        };
        match self.request(&request, &[])? {
            (Response::HostPart { units }, descriptors) => {
                let descriptor = descriptors.into_iter().next().ok_or_else(|| {
                    Error::Protocol("a host region's part arrived without its memfd".into())
                })?;
                Ok((units, descriptor))
            }
            (other, _) => Err(unexpected("host part", &other)),
        }
    }

    /// See [`Request::Borrow`]: the blocks the owner `owner` of the session `session` of
    /// `deployment`'s buffer pool lent, which this connection holds until it returns them.
    pub fn borrow(&mut self, deployment: String, session: u32, owner: u64) -> Result<Lent> {
        let request = Request::Borrow {
            deployment,
            session,
            owner,
        };
        match self.request(&request, &[])?.0 {
            Response::Borrowed { lent } => Ok(lent),
            other => Err(unexpected("borrow", &other)),
        }
    }

    /// See [`Request::Follow`]: subscribe to streaming follow of a running prefill owner's
    /// committed blocks under a single borrow until [`Self::give_back`] or disconnect.
    pub fn follow(&mut self, deployment: String, session: u32, owner: u64) -> Result<Lent> {
        let request = Request::Follow {
            deployment,
            session,
            owner,
        };
        match self.request(&request, &[])?.0 {
            Response::Following { lent } => Ok(lent),
            other => Err(unexpected("follow", &other)),
        }
    }

    /// See [`Request::Return`]: the import or follow of `(session, owner)` ended.
    pub fn give_back(&mut self, deployment: String, session: u32, owner: u64) -> Result<()> {
        let request = Request::Return {
            deployment,
            session,
            owner,
        };
        match self.request(&request, &[])?.0 {
            Response::Returned => Ok(()),
            other => Err(unexpected("return", &other)),
        }
    }

    /// See [`Request::Pages`]: have the connector of this connection's host
    /// move `pages` of part `part` of the host region `region`, to the KV
    /// storage when `upload` and from it otherwise. Returns the task, whose
    /// results arrive as an event ([`Client::wait_pages`]).
    pub fn pages(
        &mut self,
        region: String,
        part: u32,
        pages: Vec<(Key, u32)>,
        upload: bool,
    ) -> Result<u64> {
        self.pages_with_token(region, part, pages, upload, None)
    }

    /// See [`Request::Pages`], tagging the submission with an optional stop-evidence `token`.
    pub fn pages_with_token(
        &mut self,
        region: String,
        part: u32,
        pages: Vec<(Key, u32)>,
        upload: bool,
        token: Option<[u8; 16]>,
    ) -> Result<u64> {
        let request = Request::Pages {
            region,
            part,
            pages,
            upload,
            token,
        };
        match self.request(&request, &[])?.0 {
            Response::Submitted { task } => Ok(task),
            other => Err(unexpected("pages", &other)),
        }
    }

    /// See [`Request::Program`]: run `program` as the deployment's KV program on this server, or
    /// none. Returns how its instance started, `None` when none runs.
    pub fn program(&mut self, program: Option<KvProgram>) -> Result<Option<ProgramStart>> {
        match self.request(&Request::Program { program }, &[])?.0 {
            Response::Programmed { start } => Ok(start),
            other => Err(unexpected("program", &other)),
        }
    }

    /// See [`Request::ProgramRecords`]: what the deployment's KV program logged and how its
    /// outputs fared since the last call, oldest first.
    pub fn program_records(&mut self) -> Result<Vec<ProgramRecord>> {
        match self.request(&Request::ProgramRecords, &[])?.0 {
            Response::ProgramRecords { records } => Ok(records),
            other => Err(unexpected("program_records", &other)),
        }
    }

    /// See [`Request::Spans`]: the spans the server keeps in its rings that ended at or after
    /// `since`.
    pub fn spans(&mut self, since: u64) -> Result<Vec<service::span::Span>> {
        match self.request(&Request::Spans { since }, &[])?.0 {
            Response::Spans { spans } => Ok(spans),
            other => Err(unexpected("spans", &other)),
        }
    }

    /// See [`Request::AttachHost`]: attach a temporary switch host region to the open session,
    /// returning `(region, active_units)`.
    pub fn attach_host(&mut self, attach: crate::runtime::HostAttachment) -> Result<(u8, u32)> {
        let (region, units, _) = self.attach_host_with_limit(attach)?;
        Ok((region, units))
    }

    /// See [`Request::AttachHost`]: attach a temporary switch host region to the open session,
    /// returning `(region, active_units, limit_units)` where `limit_units` is the Storage Server's
    /// authoritative host-part unit ceiling (`0` if omitted by an older server).
    pub fn attach_host_with_limit(
        &mut self,
        attach: crate::runtime::HostAttachment,
    ) -> Result<(u8, u32, u32)> {
        match self.request(&Request::AttachHost(attach), &[])?.0 {
            Response::HostAttached {
                region,
                units,
                limit,
            } => Ok((region, units, limit)),
            other => Err(unexpected("attach_host", &other)),
        }
    }

    /// See [`Request::ReserveHost`]: reserve `units` free units of switch host region `region`
    /// of the open session, growing it to at most `limit` active units, returning
    /// `Ok((reservation, active_units))`, or `Err(lacking_units)` when it reserved nothing.
    pub fn reserve_host(
        &mut self,
        region: String,
        units: u32,
        limit: u32,
    ) -> Result<std::result::Result<(u64, u32), u32>> {
        match self
            .request(
                &Request::ReserveHost {
                    region,
                    units,
                    limit,
                },
                &[],
            )?
            .0
        {
            Response::HostReserved { reservation, units } => Ok(Ok((reservation, units))),
            Response::HostShort { units, .. } => Ok(Err(units)),
            other => Err(unexpected("reserve_host", &other)),
        }
    }

    /// See [`Request::EndReservation`]: end reservation `reservation` of the open session.
    pub fn end_reservation(&mut self, reservation: u64) -> Result<()> {
        match self
            .request(&Request::EndReservation { reservation }, &[])?
            .0
        {
            Response::ReservationEnded => Ok(()),
            other => Err(unexpected("end_reservation", &other)),
        }
    }

    /// See [`Request::DetachHost`]: detach host region `region` from the open session.
    pub fn detach_host(&mut self, region: String) -> Result<bool> {
        match self.request(&Request::DetachHost { region }, &[])?.0 {
            Response::HostDetached { retired } => Ok(retired),
            other => Err(unexpected("detach_host", &other)),
        }
    }

    /// See [`Request::WindowBegin`]: enter the exclusive per-GPU device measurement window.
    pub fn window_begin(&mut self, gpu: [u8; 16]) -> Result<()> {
        match self.request(&Request::WindowBegin { gpu }, &[])?.0 {
            Response::WindowEntered => Ok(()),
            other => Err(unexpected("window_begin", &other)),
        }
    }

    /// See [`Request::WindowEnd`]: exit the per-GPU device measurement window and settle `tag`
    /// to its measured physical `bytes`.
    pub fn window_end(
        &mut self,
        gpu: [u8; 16],
        total: u64,
        tag: StorageTag,
        bytes: u64,
    ) -> Result<Usage> {
        match self
            .request(
                &Request::WindowEnd {
                    gpu,
                    total,
                    tag,
                    bytes,
                },
                &[],
            )?
            .0
        {
            Response::WindowSettled(usage) => Ok(usage),
            other => Err(unexpected("window_end", &other)),
        }
    }

    /// See [`Request::Reclaimed`]: report reclaim progress or exhaustion on `gpu`.
    pub fn reclaimed(&mut self, gpu: [u8; 16], exhausted: bool) -> Result<()> {
        match self.request(&Request::Reclaimed { gpu, exhausted }, &[])?.0 {
            Response::ReclaimNoted => Ok(()),
            other => Err(unexpected("reclaimed", &other)),
        }
    }

    /// See [`Request::ReleasePlan`]: state the release plan of the head's epoch on `gpu`, as
    /// [`crate::protocol::Event::DescribeRelease`] asked (version 62).
    pub fn release_plan(
        &mut self,
        gpu: [u8; 16],
        steps: Vec<crate::protocol::ReleaseStep>,
        complete: bool,
        lends: Vec<crate::protocol::RequestKey>,
    ) -> Result<()> {
        let request = Request::ReleasePlan {
            gpu,
            steps,
            complete,
            lends,
        };
        match self.request(&request, &[])?.0 {
            Response::ReclaimNoted => Ok(()),
            other => Err(unexpected("release_plan", &other)),
        }
    }

    /// See [`Request::CommandDone`]: report that the command `command` on `gpu` is done
    /// (version 62).
    pub fn command_done(&mut self, gpu: [u8; 16], command: u64) -> Result<()> {
        match self.request(&Request::CommandDone { gpu, command }, &[])?.0 {
            Response::ReclaimNoted => Ok(()),
            other => Err(unexpected("command_done", &other)),
        }
    }

    /// See [`Request::ReclaimFailed`]: report that the reclaim pass on `gpu` failed with `reason`.
    pub fn reclaim_failed(&mut self, gpu: [u8; 16], reason: &str) -> Result<()> {
        let request = Request::ReclaimFailed {
            gpu,
            reason: reason.to_owned(),
        };
        match self.request(&request, &[])?.0 {
            Response::ReclaimNoted => Ok(()),
            other => Err(unexpected("reclaim_failed", &other)),
        }
    }

    /// See [`Request::LocalCopyDone`]: report completion (or Transfer Server fallback) for a
    /// same-PID [`Event::LocalCopy`] task delegated to this engine host.
    pub fn local_copy_done(&mut self, number: u64, ok: bool, fallback: bool) -> Result<()> {
        match self
            .request(
                &Request::LocalCopyDone {
                    number,
                    ok,
                    fallback,
                },
                &[],
            )?
            .0
        {
            Response::LocalCopyNoted => Ok(()),
            other => Err(unexpected("local_copy_done", &other)),
        }
    }

    /// See [`Request::SetLocalCopy`]: opt this local engine head in or out of receiving delegated
    /// same-PID [`Event::LocalCopy`] tasks.
    pub fn set_local_copy(&mut self, enabled: bool) -> Result<()> {
        match self.request(&Request::SetLocalCopy { enabled }, &[])?.0 {
            Response::LocalCopyNoted => Ok(()),
            other => Err(unexpected("set_local_copy", &other)),
        }
    }

    /// See [`Request::RequestReclaim`]: request reclaiming at least `bytes` on `gpu` after a
    /// driver OOM.
    pub fn request_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> Result<u64> {
        match self
            .request(&Request::RequestReclaim { gpu, bytes }, &[])?
            .0
        {
            Response::ReclaimSettled { freed } => Ok(freed),
            other => Err(unexpected("request_reclaim", &other)),
        }
    }

    /// See [`Request::ExpirePending`]: expire all pending queued requests of `(deployment, epoch)`.
    pub fn expire_pending(&mut self, deployment: String, epoch: u64) -> Result<u64> {
        match self
            .request(&Request::ExpirePending { deployment, epoch }, &[])?
            .0
        {
            Response::PendingExpired { expired } => Ok(expired),
            other => Err(unexpected("expire_pending", &other)),
        }
    }
}

/// The tensors of a response to a `Get`, with one descriptor per storage.
fn tensors((response, descriptors): (Response, Vec<OwnedFd>)) -> Result<(Tensors, Vec<OwnedFd>)> {
    match response {
        Response::Tensors(tensors) => {
            if tensors.storages.len() != descriptors.len() {
                return Err(Error::Protocol(format!(
                    "{} storages arrived with {} descriptors",
                    tensors.storages.len(),
                    descriptors.len()
                )));
            }
            Ok((tensors, descriptors))
        }
        other => Err(unexpected("get", &other)),
    }
}

fn unexpected(request: &str, response: &Response) -> Error {
    Error::Protocol(format!("{request} was responded with {response:?}"))
}

/// One deployment's claim at this host's Storage Server: the daemon's
/// client.
///
/// The claim lasts as long as the client: the claiming connection is the
/// deployment's head, so the claim outlives every engine and every epoch. An
/// engine that succeeds another claims the scopes of its own epoch under the
/// same claim, and its workers state the same token as the serving epoch's,
/// so neither epoch's storage is touched by the other's claim. Each engine
/// of an epoch claims as its own [`Claimant`], so one engine's claim never
/// ends the retention of another's storage.
pub struct ClaimClient {
    client: Client,
    deployment: String,
    /// The claim's token, once the first epoch claimed.
    claim: Option<Claim>,
    /// The scopes each claimant of each epoch claimed last, sorted, for the
    /// epochs not retired.
    claimed: BTreeMap<(u64, Claimant), Vec<Scope>>,
}

/// Serializable snapshot of a [`ClaimClient`] crossing a daemon checkpoint/restore boundary;
/// its claiming socket descriptor lives in [`service::FdTable`] at slot [`ClaimSnapshot::fd`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClaimSnapshot {
    pub deployment: String,
    pub claim: Option<Claim>,
    /// The scopes each claimant of each epoch claimed last, as a list,
    /// since the map's key is no string.
    pub claimed: Vec<((u64, Claimant), Vec<Scope>)>,
    /// The connection's next request identity.
    pub next: u64,
    /// The version of the protocol the connection agreed on at its hello, which the process
    /// that goes on with it must speak.
    pub version: u32,
    /// Slot index of the claiming connection descriptor in [`service::FdTable`].
    pub fd: usize,
}

impl ClaimClient {
    /// Connect to the server at `socket` as the head of `deployment`. The
    /// connection holds every epoch of the claim, and reads and publishes
    /// nothing of its own.
    pub fn connect(socket: &Path, deployment: &str) -> Result<Self> {
        let role = Role::Head {
            deployment: deployment.to_owned(),
            epoch: 0,
            generation: 0,
            claim: None,
        };
        Ok(Self {
            client: Client::connect(socket, role)?,
            deployment: deployment.to_owned(),
            claim: None,
            claimed: BTreeMap::new(),
        })
    }

    /// Claim the deployment for `epoch` as `claimant`, which places `scopes`
    /// on the host in place of the scopes it claimed before, and end every
    /// epoch of `retire` there ([`Request::Claim`]). The engines of one epoch
    /// on a host each claim the scopes they place, each as its own claimant:
    /// the independent replicas of the epoch's configuration, and a process
    /// that replaces one of them or stands by for it. The server retains the
    /// epoch's storage of every scope some claimant names, so one engine's
    /// claim never ends the retention of another's. A claimant that claims
    /// the scopes it claimed already, retiring nothing, keeps the claim held
    /// without asking the server. Returns the claim's token, which the
    /// deployment's workers state.
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be reached, or refuses the claim
    /// because another head of the deployment is connected.
    pub fn claim(
        &mut self,
        claimant: Claimant,
        epoch: u64,
        mut scopes: Vec<Scope>,
        retire: Vec<u64>,
    ) -> Result<Claim> {
        scopes.sort();
        scopes.dedup();
        if let Some(claim) = self.claim
            && retire.is_empty()
            && self.claimed.get(&(epoch, claimant)) == Some(&scopes)
        {
            return Ok(claim);
        }

        let claim = self
            .client
            .claim(claimant, epoch, scopes.clone(), retire.clone())?;
        self.claimed
            .retain(|(claimed, _), _| !retire.contains(claimed));
        self.claimed.insert((epoch, claimant), scopes);
        self.claim = Some(claim);
        Ok(claim)
    }

    /// The deployment claimed.
    pub fn deployment(&self) -> &str {
        &self.deployment
    }

    /// See [`Request::Publish`]: publish the committed `epochs` together.
    pub fn publish(&mut self, epochs: Vec<u64>) -> Result<()> {
        self.client.publish(epochs)
    }

    /// See [`Request::GiveUp`]: give up the unpublished `epochs`; `Ok(false)` from a server that
    /// predates the request.
    pub fn give_up(&mut self, epochs: Vec<u64>) -> Result<bool> {
        self.client.give_up(epochs)
    }

    /// The next event the claim's connection received, with the descriptors that came with it.
    pub fn next_event(&mut self) -> Option<(Event, Vec<OwnedFd>)> {
        self.client.next_event()
    }

    /// Moves the claim to a connection that speaks the newest version this build and the server
    /// at `socket` both speak, when the connection holding it agreed on an older one: the daemon
    /// or the server changed image since the claim's connection said hello. A new connection
    /// says hello in this build's window; when it agrees on a newer version that has
    /// [`Request::TakeClaim`] (61), it takes the claim over, and the connection that held it is
    /// read to the server's close, its events kept ahead of the new connection's, in order.
    /// Returns the version the claim speaks from then on, or `None` when it stays where it is:
    /// no claim was made yet, its connection speaks this build's newest version already, or the
    /// server speaks no newer version that has the request (the new connection then closes, and
    /// the claim's connection goes on unchanged).
    ///
    /// The caller has no request in flight on the claim's connection.
    ///
    /// # Errors
    ///
    /// Fails when the server cannot be reached, refuses the hello, refuses the takeover, or the
    /// connection that held the claim fails before the server's close. A refused hello or
    /// takeover leaves the claim on its connection; a failure after the takeover leaves the
    /// claim on the new connection, without the events the old one failed to deliver.
    pub fn upgrade(&mut self, socket: &Path) -> Result<Option<u32>> {
        let Some(claim) = self.claim else {
            return Ok(None);
        };
        let held = self.client.version();
        if held >= VERSIONS.newest() {
            return Ok(None);
        }

        let role = Role::Head {
            deployment: self.deployment.clone(),
            epoch: 0,
            generation: 0,
            claim: None,
        };
        let mut taking = Client::connect(socket, role)?;
        let version = taking.version();
        if version <= held || version < 61 {
            return Ok(None);
        }
        match taking.request(&Request::TakeClaim { claim }, &[])?.0 {
            Response::ClaimTaken => {}
            other => return Err(unexpected("take_claim", &other)),
        }

        // The server answers the old connection nothing more and ends it once it wrote what it
        // owed it: its events come first, then whatever the new connection received.
        let gave = std::mem::replace(&mut self.client, taking);
        let mut events = gave.read_to_end()?;
        events.append(&mut self.client.events);
        self.client.events = events;
        Ok(Some(version))
    }

    /// See [`Request::Peers`]: state the deployment's peer secret, which connections from the
    /// deployment's other hosts prove and this server's own connections to them prove too.
    pub fn admit_peers(&mut self, secret: PeerSecret) -> Result<()> {
        self.client.admit_peers(secret)
    }

    /// See [`Request::Unclaim`]: end `epoch`'s retention of `scopes`, which no claim of this
    /// client names from now on. Returns how many tensors were released.
    pub fn unclaim(&mut self, epoch: u64, mut scopes: Vec<Scope>) -> Result<u64> {
        scopes.sort();
        scopes.dedup();
        for ((claimed, _), named) in &mut self.claimed {
            if *claimed == epoch {
                named.retain(|scope| !scopes.contains(scope));
            }
        }
        self.client.unclaim(epoch, scopes)
    }

    /// See [`Request::KeepWeights`]: `epochs` keep their weights and the
    /// rollback copies of `cache_keys` alone. Returns how many tensors were
    /// released.
    pub fn keep_weights(&mut self, epochs: Vec<u64>, cache_keys: Vec<Key>) -> Result<u64> {
        self.client.keep_weights(epochs, cache_keys)
    }

    /// See [`Request::Offload`]: move `epoch`'s weights to host storage.
    /// Returns how many storages moved and their bytes.
    pub fn offload(&mut self, epoch: u64) -> Result<(u64, u64)> {
        self.client.offload(epoch)
    }

    /// See [`Request::Restore`]: return `epoch`'s weights that an offload
    /// left in host storage to the GPUs they left; nothing moves when there
    /// are none. Returns how many storages moved and their bytes.
    pub fn restore(&mut self, epoch: u64) -> Result<(u64, u64)> {
        self.client.restore(epoch)
    }

    /// Halve or restore the byte budgets of the links the deployment's
    /// tasks use ([`Request::Throttle`] with no links): a halving takes
    /// every link a task of the deployment copies over now, a restoration
    /// every link a halving reduced.
    pub fn throttle(&mut self, throttle: Throttle) -> Result<()> {
        self.client.throttle(Vec::new(), throttle)
    }

    /// See [`Request::ExpirePending`]: expire all pending queued requests of `epoch` in this
    /// deployment on update deadline or rollback.
    pub fn expire_pending(&mut self, epoch: u64) -> Result<u64> {
        self.client.expire_pending(self.deployment.clone(), epoch)
    }

    /// The deployment's quotas of every GPU of the host, what the host
    /// admits of new host storage and what the deployment's tasks copied
    /// ([`Request::Usage`]).
    pub fn usage(&mut self) -> Result<Usage> {
        self.client.usage(Vec::new())
    }

    /// The server's readiness record ([`Request::Status`]): its endpoints, among them the TCP
    /// endpoint other hosts reach it at when it accepts them, and its settings.
    pub fn status(&mut self) -> Result<crate::settings::Readiness> {
        self.client.status()
    }

    /// Runs `program` as the deployment's KV program on this server, or none
    /// ([`Client::program`]).
    pub fn program(&mut self, program: Option<KvProgram>) -> Result<Option<ProgramStart>> {
        self.client.program(program)
    }

    /// What the deployment's KV program logged and how its outputs fared since the last call
    /// ([`Client::program_records`]).
    pub fn program_records(&mut self) -> Result<Vec<ProgramRecord>> {
        self.client.program_records()
    }

    /// The spans the server keeps in its rings that ended at or after `since`
    /// ([`Client::spans`]).
    pub fn spans(&mut self, since: u64) -> Result<Vec<service::span::Span>> {
        self.client.spans(since)
    }

    /// The version of the protocol the claiming connection agreed on at its hello, which a
    /// process that goes on with the claim must speak.
    pub fn version(&self) -> u32 {
        self.client.version()
    }
}

impl service::Checkpointable for ClaimClient {
    type Snapshot = ClaimSnapshot;
    type Context = ();
    type Error = Error;

    fn checkpoint(self, fds: &mut service::FdTable) -> Result<ClaimSnapshot> {
        let version = self.client.version();
        let (fd, next) = self.client.checkpoint_fd(fds)?;
        Ok(ClaimSnapshot {
            deployment: self.deployment,
            claim: self.claim,
            claimed: self.claimed.into_iter().collect(),
            next,
            version,
            fd,
        })
    }

    fn restore(snap: ClaimSnapshot, fds: &mut service::FdTable, _ctx: &()) -> Result<Self> {
        Ok(Self {
            client: Client::restore_fd(snap.fd, fds, snap.next, snap.version)?,
            deployment: snap.deployment,
            claim: snap.claim,
            claimed: snap.claimed.into_iter().collect(),
        })
    }
}

/// How a wait for an event ended ([`Client::wait_task`], [`Client::wait_pages`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Wait<T> {
    /// The event arrived.
    Done(T),
    /// The waiter's owner interrupted the wait.
    Interrupted,
    /// The deadline passed first.
    TimedOut,
}

/// Connects a TCP stream to `addr` non-blockingly so `interrupt` aborts even a blackholed SYN
/// within milliseconds.
fn connect_tcp_interruptible(
    addr: std::net::SocketAddr,
    interrupt: BorrowedFd<'_>,
    timeout: Duration,
) -> io::Result<std::net::TcpStream> {
    use rustix::event::{PollFd, PollFlags, poll};
    use rustix::net::{
        AddressFamily, SocketFlags, SocketType, connect, socket_with, sockopt::socket_error,
    };
    use rustix::time::Timespec;

    let family = match addr {
        std::net::SocketAddr::V4(_) => AddressFamily::INET,
        std::net::SocketAddr::V6(_) => AddressFamily::INET6,
    };
    let fd = socket_with(
        family,
        SocketType::STREAM,
        SocketFlags::CLOEXEC | SocketFlags::NONBLOCK,
        None,
    )?;
    match connect(&fd, &addr) {
        Ok(()) => {}
        Err(rustix::io::Errno::INPROGRESS) => {
            let deadline = Instant::now() + timeout;
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "connecting to another host timed out",
                    ));
                }
                let spec = Timespec::try_from(remaining).unwrap_or_default();
                let mut fds = [
                    PollFd::new(&fd, PollFlags::OUT),
                    PollFd::from_borrowed_fd(interrupt, PollFlags::IN),
                ];
                match poll(&mut fds, Some(&spec)) {
                    Ok(_) => {}
                    Err(rustix::io::Errno::INTR) => continue,
                    Err(error) => return Err(error.into()),
                }
                if !fds[1].revents().is_empty() {
                    return Err(io::Error::new(
                        io::ErrorKind::Interrupted,
                        "remote connect interrupted",
                    ));
                }
                if !fds[0].revents().is_empty() {
                    if let Err(error) = socket_error(&fd)? {
                        return Err(error.into());
                    }
                    break;
                }
            }
        }
        Err(error) => return Err(error.into()),
    }
    let stream = std::net::TcpStream::from(fd);
    stream.set_nonblocking(false)?;
    Ok(stream)
}

/// The next message from the server, waiting until `deadline` (unbounded for `None`).
///
/// # Errors
///
/// `TimedOut` when none arrives in time, and the connection's failure, `UnexpectedEof` once the
/// server closed it.
fn receive(
    connection: &mut Connection,
    deadline: Option<Instant>,
) -> Result<(ServerMessage, Vec<OwnedFd>)> {
    let timeout = deadline.map_or(Duration::MAX, |deadline| {
        deadline.saturating_duration_since(Instant::now())
    });
    connection
        .recv_with::<ServerMessage>(timeout)?
        .ok_or_else(|| {
            Error::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "the storage server of another host did not respond within the protocol's bound",
            ))
        })
}

/// Like [`receive`], additionally waking promptly with `Interrupted` when `interrupt` fires.
fn receive_interruptible(
    connection: &mut Connection,
    interrupt: Option<BorrowedFd<'_>>,
    deadline: Option<Instant>,
) -> Result<(ServerMessage, Vec<OwnedFd>)> {
    let Some(interrupt) = interrupt else {
        return receive(connection, deadline);
    };
    loop {
        if let Some(frame) = connection.try_recv_with::<ServerMessage>()? {
            return Ok(frame);
        }
        let remaining = deadline.map_or(Duration::MAX, |deadline| {
            deadline.saturating_duration_since(Instant::now())
        });
        if remaining.is_zero() {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::TimedOut,
                "the storage server of another host did not respond within the protocol's bound",
            )));
        }
        if connection.wait_or(interrupt, remaining)? {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::Interrupted,
                "remote handshake interrupted",
            )));
        }
    }
}
