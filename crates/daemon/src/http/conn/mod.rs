//! Serving the deployment's HTTP/1.1 connections.
//!
//! hyper cannot hand a connection over: its chunked-encoding position, its
//! write buffer and the request bytes it read ahead all live inside it, and a
//! daemon that executes its next image must know all three to give that image
//! a response in flight. So the daemon keeps its own connection state:
//! this module accepts, reads one request at a time, gives the router the same
//! [`Request`] axum's extractors and handlers already take, and frames the
//! response itself. Parsing is `httparse`'s: a request head
//! ([`httparse::Request`]), a chunk size ([`httparse::parse_chunk_size`]) and a
//! trailer section ([`httparse::parse_headers`]); what stays here is the state
//! an exec carries — the framing position, the bytes queued for the socket
//! and the request bytes read ahead.
//!
//! Every response states its body's framing in its head, and the connection
//! writes exactly that: `Content-Length` for a body whose length is known, a
//! chunked body otherwise, and a body that ends with the connection only for
//! an HTTP/1.0 client, which cannot read chunks. A body that produces more or
//! fewer bytes than its declared length fails the connection instead of
//! writing a corrupt message ([`ResponseFraming`]).
//!
//! A response whose body the daemon produces itself carries a [`ResponseBody`]
//! in its extensions. The connection takes that body out before it writes the
//! response and drives it through [`crate::http::stream`], so the body stops
//! between two frames when an exec asks ([`crate::http::handoff`]): the
//! connection then reports the response frozen, with the HTTP framing it
//! needs, the bytes it did not write, the request bytes it read ahead and a
//! descriptor of the socket, and waits for the exec's decision.
//! [`Decision::Resume`] writes the carried frames and goes on;
//! [`Decision::Adopt`] ends the connection without writing another byte, the
//! next image owning the socket from then on. A connection between two
//! requests once admissions closed hands its socket over with the bytes it
//! read ahead (`handoff::Handoff::pause`), so every connection crosses an exec.
//!
//! While a request is served, the connection watches its client
//! ([`Connection::closed`]): a client that closes or resets the connection
//! ends its request at once, whatever the request waits for. A handler still
//! running is dropped, and a response body waiting for its engine's first or
//! next output is dropped; either drops the request's engine events, which
//! cancels the request on the engine. The disconnect is not left for the
//! response's next write to find, which for a request still being admitted
//! comes only after its prefill.
//!
//! Only HTTP/1.1 (and 1.0) is served: HTTP/2's connection state (the HPACK
//! table, flow-control windows, stream numbering) cannot be exported, while
//! HTTP/1.1's is exactly the framing position and the two byte buffers this
//! module keeps. TLS terminates before the daemon.

use std::io;
use std::os::fd::{AsFd as _, OwnedFd};
use std::pin::Pin;

use anyhow::Context as _;
use axum::Router;
use axum::body::Body;
use axum::http::header;
use axum::http::{Method, Request, Response, StatusCode, Version};
use bytes::{Buf as _, Bytes, BytesMut};
use http_body::Body as _;
use tokio::io::{AsyncReadExt as _, AsyncWrite as _, AsyncWriteExt as _};
use tokio::net::{TcpStream, UnixStream};
use tokio_util::either::Either;
use tokio_util::sync::CancellationToken;
use tower::ServiceExt as _;
use tracing::{debug, error, trace, warn};

use crate::api::body::Document;
use crate::http::handoff::{self, Admissions, ConnectionState, Decision, Handover};
use crate::http::listener::Listener;
use crate::http::stream::{Pause, ResponseBody, ResponseStream};

mod framing;
#[cfg(test)]
mod tests;

use framing::{
    BodyFraming, ConnectionStatus, Drain, Head, HeadError, RequestBody, ResponseFraming,
    declared_length, frame_into, head_bytes, parse_head, status_without_body,
};
#[cfg(test)]
use framing::{ChunkedDecoder, Decoded, header_slots};

/// The accepted connection: a TCP stream on a serving address, a Unix stream
/// on a socket address.
type Io = Either<TcpStream, UnixStream>;

/// What a connection reads requests under, from `server_config`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    /// The largest request head (request line and headers) and the largest
    /// trailer section of a chunked request body, in bytes
    /// (`server_config.max_request_head`).
    pub(crate) head_bytes: usize,
}

impl Limits {
    /// The limits `server` states.
    pub(crate) fn of(server: &crate::config::ServerConfig) -> Self {
        Self {
            head_bytes: server.max_request_head,
        }
    }
}

/// What every connection of one server serves with: its router, the limits it
/// reads requests under, and the registry of the connections an exec hands over.
#[derive(Clone)]
pub(crate) struct Server {
    /// The routes requests are served by.
    pub(crate) app: Router,
    /// The limits requests are read under.
    pub(crate) limits: Limits,
    /// The daemon's connections and responses in flight; an exec closes its admissions, and a
    /// connection then hands itself over at its next request boundary.
    pub(crate) handoff: handoff::Handoff,
}

/// Serves connections accepted on `listener` with `server` until `accepting` is
/// cancelled, then finishes the requests in flight and returns.
///
/// A cancelled `accepting` ends each connection between two requests, as
/// `axum::serve(...).with_graceful_shutdown(...)` does, and the caller bounds
/// the wait (`server_config.shutdown_timeout`). Closed admissions hand them
/// over there instead: the daemon executes its next image, which goes on with
/// them.
pub(crate) async fn serve(
    mut listener: Listener,
    server: Server,
    accepting: CancellationToken,
) -> anyhow::Result<()> {
    let mut connections = tokio::task::JoinSet::new();
    let admitting = server.handoff.admissions();
    loop {
        tokio::select! {
            biased;
            () = accepting.cancelled() => break,
            // An exec takes the listener over: this image accepts no connection from here on,
            // and the connections it serves cross the exec.
            () = admitting.closed() => std::future::pending::<()>().await,
            (io, _address) = axum::serve::Listener::accept(&mut listener) => {
                // Registered at the accept, so a pause that starts meanwhile waits for it.
                let state = server.handoff.connection();
                let server = server.clone();
                let stopping = accepting.clone();
                connections.spawn(async move {
                    if let Err(error) = serve_connection(io, server, stopping, state).await {
                        debug!(%error, "a connection ended with an error");
                    }
                });
            }
        }
    }
    // Stop accepting: the socket closes here, and a Unix socket's file is
    // removed with the listener.
    drop(listener);
    while let Some(joined) = connections.join_next().await {
        if let Err(error) = joined {
            warn!(%error, "a connection task did not finish");
        }
    }
    Ok(())
}

/// Continues one response in flight on a socket the previous image passed on.
///
/// `started` is called once, before the response's first frame of this
/// process's own — after the previous image's bytes are out — and `finished` once,
/// after the last frame and the body's terminator.
///
/// The previous image wrote the response head and ended its ownership at a frame
/// boundary, so this process writes the body bytes it produced and the socket
/// did not take (`http.unwritten`, framed as the previous image frames them: they
/// continue the byte stream exactly where the socket leaves off), then the
/// frames `body` produces from the state the previous image froze, ends the
/// body's framing, and serves the next request on the connection when it is
/// kept alive. `http.read_ahead` are request bytes the previous image read and
/// the next image reads as its own.
pub(crate) async fn adopt(
    descriptor: OwnedFd,
    http: proto::handoff::Http,
    body: ResponseStream,
    server: Server,
    started: impl FnOnce(),
    finished: impl FnOnce(),
) -> anyhow::Result<()> {
    Connection::adopt(descriptor, http, body, server, started, finished).await
}

/// The accepted stream an adopted descriptor names: a Unix socket on a socket
/// address, a TCP socket on an internet address.
fn socket_of(descriptor: OwnedFd) -> io::Result<Io> {
    use rustix::net::AddressFamily;

    match rustix::net::getsockname(&descriptor)?.address_family() {
        AddressFamily::UNIX => {
            let stream = std::os::unix::net::UnixStream::from(descriptor);
            stream.set_nonblocking(true)?;
            UnixStream::from_std(stream).map(Either::Right)
        }
        AddressFamily::INET | AddressFamily::INET6 => {
            let stream = std::net::TcpStream::from(descriptor);
            stream.set_nonblocking(true)?;
            TcpStream::from_std(stream).map(Either::Left)
        }
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "an adopted descriptor that is not a socket",
        )),
    }
}

/// Goes on serving a connection the daemon's previous image passed on between two
/// requests: its socket `descriptor`, from the request bytes `read_ahead` it read and had not
/// parsed.
pub(crate) async fn resume(
    descriptor: OwnedFd,
    read_ahead: Vec<u8>,
    server: Server,
) -> anyhow::Result<()> {
    Connection::resume(descriptor, read_ahead, server).await
}

/// Serves one accepted connection, registered as `state` with the server's registry since its
/// accept, until the client closes it, the server stops serving, or the connection ends it.
pub(crate) async fn serve_connection(
    io: Io,
    server: Server,
    accepting: CancellationToken,
    state: ConnectionState,
) -> anyhow::Result<()> {
    let connection = Connection::new(io, server, accepting, state)
        .context("reading the connection's receive buffer")?;
    connection.run().await
}

/// One connection's state between requests: the socket, the bytes read ahead
/// of the parser, and the counters of the response being written.
struct Connection {
    io: Io,
    app: Router,
    limits: Limits,
    accepting: CancellationToken,
    /// Whether the daemon admits new requests; an exec closes it, and the
    /// connection then hands itself over at its next request boundary.
    admitting: Admissions,
    /// Where the connection is between its requests, as an exec's pause reads it.
    state: ConnectionState,
    /// Bytes read from the socket and not yet processed: the next request's
    /// head and body, or bytes of the request in flight its reader has not
    /// asked for yet.
    buffer: BytesMut,
    /// Whether the peer closed its writing side, or the connection failed
    /// under a read.
    peer_closed: bool,
    /// Response bytes queued for the socket that the kernel has not accepted
    /// yet. A pause freezes the response with exactly these bytes, so a slow
    /// client never holds the exec here.
    pending: BytesMut,
    /// Response bytes the kernel accepted, head included.
    written: u64,
    /// Body frames of the response being written.
    frames: u64,
    /// Body bytes of the response being written that were queued for the
    /// socket, framing excluded: what a declared length is checked against.
    body_bytes: u64,
    /// The most bytes one read takes: the socket's receive buffer
    /// (`service::receive_buffer_bytes`). It is also how many de-framed body
    /// bytes a request's reader may hold unpolled, so a body is read no
    /// further ahead of its handler than one read of the socket.
    read_bytes: usize,
}

/// What one request asks of the response that responds to it.
#[derive(Debug, Clone, Copy)]
struct Exchange {
    /// Whether the client takes another request after this response.
    keep_alive: bool,
    /// The request's protocol version, which decides whether an unknown
    /// length can be chunked.
    version: Version,
    /// Whether the request's method is `HEAD`: its response has a head and no
    /// body.
    head_only: bool,
}

impl Connection {
    fn new(
        io: Io,
        server: Server,
        accepting: CancellationToken,
        state: ConnectionState,
    ) -> io::Result<Self> {
        let Server {
            app,
            limits,
            handoff,
        } = server;
        let socket = match &io {
            Either::Left(stream) => stream.as_fd(),
            Either::Right(stream) => stream.as_fd(),
        };
        let read_bytes = service::receive_buffer_bytes(socket)?;
        Ok(Self {
            io,
            app,
            limits,
            accepting,
            admitting: handoff.admissions(),
            state,
            buffer: BytesMut::new(),
            peer_closed: false,
            pending: BytesMut::new(),
            written: 0,
            frames: 0,
            body_bytes: 0,
            read_bytes,
        })
    }

    /// Continues one response in flight on a socket the previous image passed on.
    async fn adopt(
        descriptor: OwnedFd,
        http: proto::handoff::Http,
        mut body: ResponseStream,
        server: Server,
        started: impl FnOnce(),
        finished: impl FnOnce(),
    ) -> anyhow::Result<()> {
        let io = socket_of(descriptor).context("taking over an adopted connection")?;
        let state = server.handoff.connection();
        let mut connection = Self::new(io, server, CancellationToken::new(), state)
            .context("reading the adopted connection's receive buffer")?;
        connection.buffer = BytesMut::from(http.read_ahead.as_slice());
        connection.written = http.written;
        connection.frames = http.frames;
        connection.body_bytes = http.body_bytes;
        let framing = ResponseFraming::of_handoff(&http);
        let closing = !http.keep_alive;
        let mut started = Some(started);
        if http.head_held && http.written == 0 {
            let opened = tokio::select! {
                opened = body.opened() => opened,
                () = connection.closed(http.request_body_ended) => {
                    anyhow::bail!("the client left before the adopted response's document existed")
                }
            };
            match opened {
                Ok(frame) => {
                    connection.write(&http.unwritten, None).await?;
                    if let Some(started) = started.take() {
                        started();
                    }
                    connection.write_frame(&frame, framing, None).await?;
                }
                Err(document) => {
                    connection.write_document(document, None, closing).await?;
                    finished();
                    if closing {
                        let _ = connection.io.shutdown().await;
                    }
                    return Ok(());
                }
            }
        } else {
            connection.write(&http.unwritten, None).await?;
        }
        loop {
            let frame = tokio::select! {
                frame = body.next_frame() => frame,
                () = connection.closed(http.request_body_ended) => {
                    anyhow::bail!("the client left during the adopted response")
                }
            };
            let Some(frame) = frame else {
                break;
            };
            if let Some(started) = started.take() {
                started();
            }
            connection.write_frame(&frame, framing, None).await?;
        }
        if let Some(started) = started.take() {
            started();
        }
        connection.end_body(framing).await?;
        finished();
        if closing {
            let _ = connection.io.shutdown().await;
            return Ok(());
        }
        connection.run().await
    }

    /// Goes on serving a connection handed over between two requests.
    async fn resume(
        descriptor: OwnedFd,
        read_ahead: Vec<u8>,
        server: Server,
    ) -> anyhow::Result<()> {
        let io = socket_of(descriptor).context("taking over an adopted connection")?;
        let state = server.handoff.connection();
        let mut connection = Self::new(io, server, CancellationToken::new(), state)
            .context("reading the adopted connection's receive buffer")?;
        connection.buffer = BytesMut::from(read_ahead.as_slice());
        connection.run().await
    }

    /// Serves requests on the connection until it ends, or until an exec takes it over at a
    /// request boundary.
    async fn run(mut self) -> anyhow::Result<()> {
        loop {
            // Until it hands itself over or writes a response the pause asks, an exec's pause
            // waits for the connection.
            self.state.busy();
            // A daemon that executes its next image takes no request here: the
            // connection crosses the exec with what it read of the next one.
            if !self.admitting.open() {
                return self.hand_over();
            }
            // A server that is shutting down takes no request it did not
            // already read: the connection closes.
            if self.accepting.is_cancelled() && self.buffer.is_empty() {
                return Ok(());
            }
            let admitting = self.admitting.clone();
            let head = tokio::select! {
                head = self.read_head() => head?,
                () = admitting.closed() => return self.hand_over(),
            };
            let Some(head) = head else {
                return Ok(());
            };
            debug!(method = %head.method, target = %head.target, "a request head");

            self.written = 0;
            self.frames = 0;
            self.body_bytes = 0;
            let exchange = Exchange {
                keep_alive: head.keep_alive,
                version: head.version,
                head_only: head.method == Method::HEAD,
            };
            let mut body = RequestBody::framed(head.framing, self.read_bytes, self.limits);
            if head.expect_continue {
                self.write(b"HTTP/1.1 100 Continue\r\n\r\n", None).await?;
            }
            let request = body.request(head.method, head.target, head.version, head.headers);
            let Some(response) = self.call(request, &mut body).await? else {
                return Ok(());
            };
            let status = self
                .write_response(response, exchange, &mut body)
                .await
                .context("writing a response")?;
            debug!(
                keep_alive = matches!(status, ConnectionStatus::KeepAlive),
                "a response written"
            );
            match status {
                ConnectionStatus::KeepAlive => {
                    if self.accepting.is_cancelled() && self.admitting.open() {
                        return Ok(());
                    }
                }
                // An adopted response's socket belongs to the next image from here: it
                // writes this response's next bytes on the descriptor it was given. Every
                // other ending shuts the socket's write half, which the next image's first
                // write would find shut. Dropping this image's descriptor is all that is left.
                ConnectionStatus::Adopted => return Ok(()),
                ConnectionStatus::Close => {
                    let _ = self.io.shutdown().await;
                    return Ok(());
                }
            }
        }
    }

    /// Hands the connection over at a request boundary: its socket and the request bytes it read
    /// ahead travel to the next image, and this image drops its own descriptor without writing.
    fn hand_over(self) -> anyhow::Result<()> {
        let descriptor = self.descriptor()?;
        let Self { state, buffer, .. } = self;
        state.idle((descriptor, buffer.to_vec()));
        Ok(())
    }

    /// Runs one request through the router, feeding its body as the handler
    /// polls it; `None` when the client disappeared while the handler ran.
    ///
    /// The handler asks for bytes by bumping the body's ask count, and the
    /// connection serves every ask it has not served yet before it parks. The
    /// count, not the notify, decides: a wakeup can find nothing to feed (the
    /// body already ended, or the socket still owes bytes), and a handler that
    /// parked on those bytes must not be left waiting on a notify that has
    /// already been spent.
    async fn call(
        &mut self,
        request: Request<Body>,
        body: &mut RequestBody,
    ) -> anyhow::Result<Option<Response<Body>>> {
        let mut future = std::pin::pin!(self.app.clone().oneshot(request));
        let mut served = body.asks();
        loop {
            let asked = body.asks();
            if asked != served {
                served = asked;
                self.pump(body).await?;
                continue;
            }
            tokio::select! {
                // The handler runs before the connection parks, so bytes an
                // earlier pump left for it are taken before anything waits.
                biased;
                response = &mut future => {
                    return match response {
                        Ok(response) => Ok(Some(response)),
                        Err(never) => match never {},
                    };
                }
                () = body.wait_wanted() => {}
                // The client left while the handler ran: dropping the handler
                // drops what it holds, so a request it submitted is cancelled
                // (a route that generates before it responds holds its
                // request's engine events here).
                () = self.closed(body.complete()) => return Ok(None),
            }
        }
    }

    /// Reads the next request's head, returning `None` at end of stream.
    ///
    /// The bytes the head does not consume stay in [`Self::buffer`] for the
    /// request's body or the next request.
    async fn read_head(&mut self) -> anyhow::Result<Option<Head>> {
        loop {
            match parse_head(&self.buffer) {
                Ok(Some((head, length))) => {
                    self.buffer.advance(length);
                    return Ok(Some(head));
                }
                Ok(None) => {}
                Err(error) => {
                    self.respond_bad_request(&error).await?;
                    return Ok(None);
                }
            }
            if self.buffer.len() > self.limits.head_bytes {
                self.respond_bad_request(&HeadError::TooLarge).await?;
                return Ok(None);
            }
            if !self.read_more().await? {
                if self.buffer.is_empty() {
                    return Ok(None);
                }
                self.respond_bad_request(&HeadError::Incomplete).await?;
                return Ok(None);
            }
        }
    }

    /// Reads more bytes from the socket into the buffer; `false` at end of
    /// stream.
    async fn read_more(&mut self) -> anyhow::Result<bool> {
        if self.peer_closed {
            return Ok(false);
        }
        // Room for as much as one read from the socket takes.
        self.buffer.reserve(self.read_bytes);
        loop {
            match self.io.read_buf(&mut self.buffer).await {
                Ok(0) => {
                    self.peer_closed = true;
                    return Ok(false);
                }
                Ok(_) => return Ok(true),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error).context("reading from a connection"),
            }
        }
    }

    /// Resolves once the client is gone: it closed the connection or its
    /// writing side, or a read failed. Never resolves while the client stays.
    ///
    /// The connection selects this against each wait a request's engine can
    /// hold up (its handler, a held head, an adopted body's next frame), so that
    /// a client that leaves ends its request at once. `body_ended` states
    /// whether the request's body was read to its end: before that, the
    /// socket's bytes are the body's and nothing is read here. After it, the
    /// socket's next bytes are the client's next request or its end of
    /// stream. The first read that brings bytes keeps them in
    /// [`Self::buffer`] for that request, and nothing more is read until it
    /// is served, so a client that pipelines is read at most one read ahead.
    /// This is how hyper's HTTP/1 server watches a connection in the middle
    /// of a message, and like its default it takes a client that shuts its
    /// writing side for one that left.
    ///
    /// Cancel safe: a read that completes has moved its bytes into the buffer
    /// before the future can be dropped.
    async fn closed(&mut self, body_ended: bool) {
        loop {
            if self.peer_closed {
                return;
            }
            if !body_ended || !self.buffer.is_empty() {
                return std::future::pending().await;
            }
            // Room for as much as one read from the socket takes.
            self.buffer.reserve(self.read_bytes);
            match self.io.read_buf(&mut self.buffer).await {
                Ok(0) => {
                    debug!("a client closed its connection while its request was served");
                    self.peer_closed = true;
                    return;
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                Err(error) => {
                    debug!(%error, "a connection failed while its request was served");
                    self.peer_closed = true;
                    return;
                }
            }
        }
    }

    /// De-frames more of the request's body for its reader, reading from the
    /// socket when the buffer holds none.
    ///
    /// It never waits on the socket while the reader holds bytes it has not
    /// polled: returning lets the connection poll the handler first, so a body
    /// the buffer already carries cannot leave the handler parked behind a
    /// socket that owes nothing.
    async fn pump(&mut self, body: &mut RequestBody) -> anyhow::Result<()> {
        loop {
            let fed = body.de_frame(&mut self.buffer)?;
            if body.complete() || fed || body.unpolled() {
                return Ok(());
            }
            if !self.read_more().await? {
                // The client stopped inside its body: the request cannot be
                // completed, and the connection cannot serve another.
                self.peer_closed = true;
                body.end();
                return Ok(());
            }
        }
    }

    /// Writes a protocol error and closes the connection.
    async fn respond_bad_request(&mut self, error: &HeadError) -> anyhow::Result<()> {
        let status = error.status();
        let body = error.to_string();
        let response = Response::builder()
            .status(status)
            .header(header::CONTENT_TYPE, "text/plain; charset=utf-8")
            .body(Body::from(body))
            .map_err(|error| anyhow::anyhow!("building a protocol error response: {error}"))?;
        self.written = 0;
        self.frames = 0;
        self.body_bytes = 0;
        let exchange = Exchange {
            keep_alive: false,
            version: Version::HTTP_11,
            head_only: false,
        };
        let mut absent = RequestBody::framed(BodyFraming::None, self.read_bytes, self.limits);
        self.write_response(response, exchange, &mut absent).await?;
        let _ = self.io.shutdown().await;
        Ok(())
    }

    /// Writes `response`, then ends the body. The returned status says
    /// whether the connection serves another request.
    async fn write_response(
        &mut self,
        response: Response<Body>,
        exchange: Exchange,
        body: &mut RequestBody,
    ) -> anyhow::Result<ConnectionStatus> {
        let handoff_body = response.extensions().get::<ResponseBody>().cloned();
        let mut handoff = handoff_body.as_ref().and_then(ResponseBody::take);
        // An adopted response's registration is what an exec's pause asks from here.
        if handoff.is_some() {
            self.state.settled();
        }
        let (parts, mut payload) = response.into_parts();
        // An adopted body states its own length, which the route declared when it
        // attached the body; a body the handler produced states it in its
        // `Content-Length` or its exact size. Without a length the body is
        // chunked, for a client that reads chunks.
        let length = match handoff_body.filter(|_| handoff.is_some()) {
            Some(body) => body.length,
            None => declared_length(&parts.headers)?.or_else(|| payload.size_hint().exact()),
        };
        let framing = ResponseFraming::of(length, exchange.version);
        let closing = !exchange.keep_alive || !body.complete() || framing.ends_with_connection();
        let bodiless = exchange.head_only || status_without_body(parts.status);
        let head = head_bytes(&parts, framing, closing);

        // A response responded as one document holds its head until the body's
        // first output: the status is the result, so a head sent before the
        // result could not state a failure (§7.5.1 step 4 — such a response
        // has not started writing when a handoff pauses it, and the head bytes
        // travel in `http.unwritten` if it does). The head is queued rather
        // than written for the same reason: a pause in this window must be
        // able to freeze it.
        let mut opening = None;
        let held = if bodiless {
            None
        } else {
            handoff.as_mut().filter(|(stream, _)| stream.head_held())
        };
        if let Some((stream, registration)) = held {
            self.pending.extend_from_slice(&head);
            // A one-document response produces nothing until it ends, so this wait can be the
            // request's whole generation. A pause ends it: the exec must not wait for the
            // request, and the queued head travels with the frozen response.
            let mut pause_requested = registration.watch();
            let opened = loop {
                if *pause_requested.borrow() {
                    break None;
                }
                tokio::select! {
                    opened = stream.opened() => break Some(opened),
                    changed = pause_requested.changed() => {
                        if changed.is_err() {
                            break Some(stream.opened().await);
                        }
                    }
                    // The client left before its document existed: nothing of
                    // the response is written, and dropping its body cancels
                    // the request.
                    () = self.closed(body.complete()) => return Ok(ConnectionStatus::Close),
                }
            };
            // Frozen or resumed, `write_handoff` writes the response from here
            // when the pause came first.
            if let Some(opened) = opened {
                match opened {
                    Ok(frame) => opening = Some(frame),
                    Err(document) => {
                        return self
                            .write_document(document, Some(&parts.headers), closing)
                            .await;
                    }
                }
            }
        } else {
            self.write(&head, None).await?;
        }
        if !bodiless {
            if let Some((stream, registration)) = handoff {
                let writing = Writing {
                    framing,
                    keep_alive: !closing,
                    request_body_ended: body.complete(),
                };
                return self
                    .write_handoff(stream, &registration, writing, body, opening)
                    .await;
            }
            let complete = self.write_payload(&mut payload, framing).await?;
            if !complete {
                // Framing cannot be finished over a failed or unhandable body:
                // the connection ends here rather than serving a corrupt one.
                return Ok(ConnectionStatus::Close);
            }
            self.end_body(framing).await?;
        }
        if closing {
            return Ok(ConnectionStatus::Close);
        }
        Ok(ConnectionStatus::KeepAlive)
    }

    /// Ends the response's body as `framing` states: the chunked terminator, or
    /// nothing for a length, which must have been written exactly.
    ///
    /// # Errors
    ///
    /// Fails when the body wrote fewer bytes than its declared length: the
    /// client would wait for the rest, so the connection ends.
    async fn end_body(&mut self, framing: ResponseFraming) -> anyhow::Result<()> {
        match framing {
            ResponseFraming::Chunked => {
                self.write(b"0\r\n\r\n", None).await?;
            }
            ResponseFraming::Length(length) => {
                if self.body_bytes != length {
                    error!(
                        declared = length,
                        written = self.body_bytes,
                        "a response body ended before its declared length"
                    );
                    anyhow::bail!(
                        "the response body wrote {} of its {length} declared bytes",
                        self.body_bytes
                    );
                }
            }
            ResponseFraming::UntilClose => {}
        }
        Ok(())
    }

    /// Responds with the document of a response whose head was held: its status and headers,
    /// over the held head's other headers (`held`, such as the request's identifier), and its
    /// body.
    async fn write_document(
        &mut self,
        document: Document,
        held: Option<&axum::http::HeaderMap>,
        closing: bool,
    ) -> anyhow::Result<ConnectionStatus> {
        // Nothing of the response is written yet: whatever was queued as its
        // head is replaced by the one the document states.
        self.pending.clear();
        if document.status == StatusCode::INTERNAL_SERVER_ERROR {
            error!(
                body = %String::from_utf8_lossy(&document.body.concat()),
                "a request failed with a server error"
            );
        }
        let mut response = Response::new(());
        *response.status_mut() = document.status;
        if let Some(held) = held {
            response.headers_mut().clone_from(held);
        }
        for (name, value) in document.headers {
            response.headers_mut().insert(name, value);
        }
        let parts = response.into_parts().0;
        let length: u64 = document.body.iter().map(|frame| frame.len() as u64).sum();
        let framing = ResponseFraming::Length(length);
        let head = head_bytes(&parts, framing, closing);
        self.pending.extend_from_slice(&head);
        self.body_bytes = 0;
        for frame in &document.body {
            self.body_bytes += frame.len() as u64;
            self.pending.extend_from_slice(frame);
        }
        self.drain(None).await?;
        Ok(if closing {
            ConnectionStatus::Close
        } else {
            ConnectionStatus::KeepAlive
        })
    }

    /// Writes the frames of a body the handler produced; `false` when the body
    /// failed before its end.
    async fn write_payload(
        &mut self,
        payload: &mut Body,
        framing: ResponseFraming,
    ) -> anyhow::Result<bool> {
        loop {
            let frame = std::future::poll_fn(|cx| Pin::new(&mut *payload).poll_frame(cx)).await;
            let Some(frame) = frame else {
                return Ok(true);
            };
            match frame {
                Ok(frame) => {
                    if let Ok(data) = frame.into_data() {
                        self.write_frame(&data, framing, None).await?;
                    }
                }
                Err(error) => {
                    warn!(%error, "a response body failed while writing");
                    return Ok(false);
                }
            }
        }
    }

    /// Writes a handoffable body to its end, stopping at an event boundary when
    /// an exec asks and following its decision. The returned status says
    /// whether the connection serves another request.
    async fn write_handoff(
        &mut self,
        mut stream: ResponseStream,
        registration: &crate::http::handoff::Registration,
        writing: Writing,
        body: &RequestBody,
        opening: Option<Bytes>,
    ) -> anyhow::Result<ConnectionStatus> {
        let mut pause_requested = registration.watch();
        // After the first pause the exec owns the decision: the report is
        // spent, and the response goes on here whatever later requests say.
        let mut paused = false;
        // The first frame a held-head body produced before its head was
        // written; it goes out after the queued head, and the pause keeps
        // stopping the response before it.
        let mut opening = opening;
        loop {
            if let Some(frame) = opening.take() {
                self.write_frame(
                    &frame,
                    writing.framing,
                    (!paused).then_some(&pause_requested),
                )
                .await?;
                continue;
            }
            if paused {
                // Everything is written here now; a stale request no longer
                // stops the response.
                let _ = self.drain(None).await?;
            } else {
                if *pause_requested.borrow() {
                    // The restart resumed the response here, or the pause
                    // ended it.
                    match self
                        .freeze(&mut stream, registration, writing, body)
                        .await?
                    {
                        None => {
                            paused = true;
                            continue;
                        }
                        Some(status) => return Ok(status),
                    }
                }
                // Everything queued goes to the socket, but a pause stops the
                // drain where it is: a client that reads slowly never holds
                // this process past the boundary it reached.
                if matches!(self.drain(Some(&pause_requested)).await?, Drain::WouldPause) {
                    continue;
                }
            }
            let next = tokio::select! {
                frame = stream.next_frame() => Some(frame),
                changed = pause_requested.changed(), if !paused => {
                    let _ = changed;
                    None
                }
                // The client left while the body waited for its engine: the
                // body cannot be framed to its end, so the connection ends
                // here rather than serving a corrupt one, and dropping the
                // body cancels the request.
                () = self.closed(body.complete()) => return Ok(ConnectionStatus::Close),
            };
            match next {
                None => continue,
                Some(Some(frame)) => {
                    let pause = (!paused).then_some(&pause_requested);
                    self.write_frame(&frame, writing.framing, pause).await?;
                }
                Some(None) => return self.finish(writing).await,
            }
        }
    }

    /// Ends a handoffable body that reached its own last frame, and says
    /// whether the connection serves another request.
    async fn finish(&mut self, writing: Writing) -> anyhow::Result<ConnectionStatus> {
        self.end_body(writing.framing).await?;
        Ok(if writing.keep_alive {
            ConnectionStatus::KeepAlive
        } else {
            ConnectionStatus::Close
        })
    }

    /// Stops the body at the boundary it reached, reports it frozen and
    /// follows the exec's decision: `None` when the restart resumed the
    /// response here and it goes on, or how the connection goes on once the
    /// pause ended the response — its body complete, its connection closed
    /// because it cannot be passed on, or its socket the next image's.
    ///
    /// The bytes the socket did not accept and the frames the body produced
    /// before the boundary travel to the next image in order, framed as this
    /// process frames them, so the next image continues the byte stream where
    /// the socket leaves off.
    async fn freeze(
        &mut self,
        stream: &mut ResponseStream,
        registration: &crate::http::handoff::Registration,
        writing: Writing,
        body: &RequestBody,
    ) -> anyhow::Result<Option<ConnectionStatus>> {
        let request_id = registration.request_id.as_str();
        let (pause, frames) = stream.pause().await;
        // The frames the body produced before the boundary are this
        // response's, whatever the pause found: they join the queued bytes.
        for frame in &frames {
            self.queue_frame(frame, writing.framing)?;
        }
        let application = match pause {
            Pause::Complete => {
                // The body ended at its own last boundary: nothing to carry,
                // and the queued bytes are written here.
                return self.finish(writing).await.map(Some);
            }
            Pause::Ended => {
                // A response whose state cannot be frozen does not keep this
                // process: its connection ends here, as an adopted one does,
                // and the pause hands it over as nothing.
                warn!(
                    request_id,
                    "a response in flight cannot be passed on; ending it here"
                );
                registration.unhandable();
                return Ok(Some(ConnectionStatus::Close));
            }
            Pause::Frozen(application) => application,
        };
        let unwritten = std::mem::take(&mut self.pending);
        let (framing_chunked, content_length) = writing.framing.handoff();
        let http = handoff::Http {
            keep_alive: writing.keep_alive,
            head_held: stream.head_held(),
            unwritten: unwritten.to_vec(),
            read_ahead: body.read_ahead(&self.buffer),
            written: self.written,
            frames: self.frames,
            chunked: framing_chunked,
            content_length,
            request_body_ended: writing.request_body_ended,
            body_bytes: self.body_bytes,
        };
        let state = proto::handoff::Stream {
            http: Some(http),
            request_id: request_id.to_owned(),
            stopped_ns: 0,
            application: Some(application),
        };
        let descriptor = self.descriptor()?;
        match registration.report(Handover::new(state, descriptor)).await {
            Decision::Resume => {
                // The carried bytes are written here, from where the socket
                // left off, and the body goes on producing.
                self.pending = unwritten;
                stream.resume().await;
                Ok(None)
            }
            Decision::Adopt => {
                stream.adopt().await;
                Ok(Some(ConnectionStatus::Adopted))
            }
        }
    }

    /// A descriptor of the connection's socket, for the next image to write the
    /// response on.
    fn descriptor(&self) -> anyhow::Result<OwnedFd> {
        match &self.io {
            Either::Left(stream) => stream.as_fd().try_clone_to_owned(),
            Either::Right(stream) => stream.as_fd().try_clone_to_owned(),
        }
        .context("duplicating the connection's socket")
    }

    /// Queues `bytes` for the socket and writes what the kernel takes.
    ///
    /// With `pause` given, the drain stops as soon as the response is asked to
    /// pause, leaving the rest queued: the caller freezes the response with
    /// those bytes. Without it, the drain runs to completion, which the writes
    /// no exec hands over (the head of a response, a body the handler
    /// produced) rely on.
    async fn write(
        &mut self,
        bytes: &[u8],
        pause: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> anyhow::Result<Drain> {
        self.pending.extend_from_slice(bytes);
        self.drain(pause).await
    }

    /// Writes queued bytes while the kernel takes them.
    async fn drain(
        &mut self,
        pause: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> anyhow::Result<Drain> {
        loop {
            if self.pending.is_empty() {
                return Ok(Drain::Drained);
            }
            if pause.is_some_and(|pause| *pause.borrow()) {
                return Ok(Drain::WouldPause);
            }
            let writing =
                std::future::poll_fn(|cx| Pin::new(&mut self.io).poll_write(cx, &self.pending));
            let accepted = match pause {
                None => writing.await,
                Some(pause) => {
                    let mut asked = pause.clone();
                    tokio::select! {
                        accepted = writing => accepted,
                        changed = asked.changed() => {
                            let _ = changed;
                            if *asked.borrow() {
                                return Ok(Drain::WouldPause);
                            }
                            continue;
                        }
                    }
                }
            };
            let accepted = accepted.context("writing to a connection")?;
            if accepted == 0 {
                anyhow::bail!("the connection closed while writing a response");
            }
            self.pending.advance(accepted);
            self.written += accepted as u64;
            trace!(bytes = accepted, "wrote response bytes");
        }
    }

    /// Queues one body frame as `framing` frames it, without writing it.
    ///
    /// An empty frame queues nothing: it carries no byte, and as a chunk it
    /// would be the body's terminator.
    ///
    /// # Errors
    ///
    /// Fails when the frame would take the body past its declared length.
    fn queue_frame(&mut self, frame: &[u8], framing: ResponseFraming) -> anyhow::Result<bool> {
        if frame.is_empty() {
            return Ok(false);
        }
        let length = frame.len() as u64;
        if let ResponseFraming::Length(declared) = framing
            && self.body_bytes + length > declared
        {
            error!(
                declared,
                written = self.body_bytes,
                frame = length,
                "a response body produced more bytes than its declared length"
            );
            anyhow::bail!("the response body exceeds its {declared} declared bytes");
        }
        frame_into(&mut self.pending, frame, framing);
        self.body_bytes += length;
        Ok(true)
    }

    /// Queues one body frame and writes what the kernel takes. Only a frame
    /// every byte of which the kernel accepted counts as written.
    async fn write_frame(
        &mut self,
        frame: &[u8],
        framing: ResponseFraming,
        pause: Option<&tokio::sync::watch::Receiver<bool>>,
    ) -> anyhow::Result<Drain> {
        let queued = self.queue_frame(frame, framing)?;
        let drain = self.drain(pause).await?;
        if queued && matches!(drain, Drain::Drained) {
            self.frames += 1;
        }
        Ok(drain)
    }
}

/// What a handoffable body's writing needs to know of its response.
#[derive(Debug, Clone, Copy)]
struct Writing {
    /// How the body is delimited.
    framing: ResponseFraming,
    /// Whether the connection serves another request after this response.
    keep_alive: bool,
    /// Whether the request's body was read to its end.
    request_body_ended: bool,
}
