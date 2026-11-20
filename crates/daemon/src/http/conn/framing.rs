//! HTTP/1.1 request/response head parsing, chunked de-framing, and on-demand request body feeding.

use std::io;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use anyhow::Context as _;
use axum::body::Body;
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::http::{Method, Request, StatusCode, Version};
use bytes::{Buf as _, Bytes, BytesMut};
use tokio::sync::Notify;

use super::Limits;

/// How a response body is delimited on the wire, as its head states.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ResponseFraming {
    /// `Content-Length`: exactly this many bytes follow the head.
    Length(u64),
    /// `Transfer-Encoding: chunked`: one chunk per body frame and the
    /// terminating last chunk.
    Chunked,
    /// No framing header: the body ends when the connection closes. Only an
    /// HTTP/1.0 client, which cannot read chunks, gets a body of unknown
    /// length this way.
    UntilClose,
}

impl ResponseFraming {
    /// The framing of a body of `length` bytes, or of unknown length, for a
    /// client speaking `version`.
    pub(super) fn of(length: Option<u64>, version: Version) -> Self {
        match length {
            Some(length) => Self::Length(length),
            None if version == Version::HTTP_10 => Self::UntilClose,
            None => Self::Chunked,
        }
    }

    /// The framing an adopted response states in its handoff record.
    pub(super) fn of_handoff(http: &proto::handoff::Http) -> Self {
        match (http.content_length, http.chunked) {
            (Some(length), _) => Self::Length(length),
            (None, true) => Self::Chunked,
            (None, false) => Self::UntilClose,
        }
    }

    /// The framing as the handoff record states it: whether the body is
    /// chunked, and its declared length.
    pub(super) fn handoff(self) -> (bool, Option<u64>) {
        match self {
            Self::Length(length) => (false, Some(length)),
            Self::Chunked => (true, None),
            Self::UntilClose => (false, None),
        }
    }

    /// Whether the body ends only with the connection.
    pub(super) fn ends_with_connection(self) -> bool {
        self == Self::UntilClose
    }
}

/// Appends `frame` to `out` as `framing` frames it: a chunk with its size line
/// and CRLF, or the bytes themselves.
pub(super) fn frame_into(out: &mut BytesMut, frame: &[u8], framing: ResponseFraming) {
    match framing {
        ResponseFraming::Chunked => {
            out.extend_from_slice(format!("{:x}\r\n", frame.len()).as_bytes());
            out.extend_from_slice(frame);
            out.extend_from_slice(b"\r\n");
        }
        ResponseFraming::Length(_) | ResponseFraming::UntilClose => out.extend_from_slice(frame),
    }
}

/// The body length a handler declared in its `Content-Length`, if it declared
/// one.
///
/// # Errors
///
/// Fails when the header is not a length, which is the handler's defect.
pub(super) fn declared_length(headers: &axum::http::HeaderMap) -> anyhow::Result<Option<u64>> {
    headers
        .get(header::CONTENT_LENGTH)
        .map(|value| {
            value
                .to_str()
                .ok()
                .and_then(|value| value.parse::<u64>().ok())
                .with_context(|| format!("a response declared the length {value:?}"))
        })
        .transpose()
}

/// The head bytes of one response, as this connection writes them: the status
/// from the response, every header the connection does not own, and the framing
/// and connection headers it does.
pub(super) fn head_bytes(
    parts: &axum::http::response::Parts,
    framing: ResponseFraming,
    closing: bool,
) -> BytesMut {
    let reason = parts.status.canonical_reason().unwrap_or("");
    let mut head = BytesMut::new();
    head.extend_from_slice(format!("HTTP/1.1 {} {}\r\n", parts.status.as_u16(), reason).as_bytes());
    for (name, value) in &parts.headers {
        // The connection decides the body's framing and the connection's
        // fate, not the handler.
        if name == header::CONNECTION
            || name == header::TRANSFER_ENCODING
            || name == header::CONTENT_LENGTH
        {
            continue;
        }
        head.extend_from_slice(name.as_str().as_bytes());
        head.extend_from_slice(b": ");
        head.extend_from_slice(value.as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    match framing {
        ResponseFraming::Length(length) => {
            head.extend_from_slice(format!("Content-Length: {length}\r\n").as_bytes());
        }
        ResponseFraming::Chunked => head.extend_from_slice(b"Transfer-Encoding: chunked\r\n"),
        ResponseFraming::UntilClose => {}
    }
    head.extend_from_slice(if closing {
        b"Connection: close\r\n\r\n" as &[u8]
    } else {
        b"Connection: keep-alive\r\n\r\n" as &[u8]
    });
    head
}

/// What a drain found.
pub(super) enum Drain {
    /// The kernel accepted every queued byte.
    Drained,
    /// The response was asked to pause before every byte was accepted.
    WouldPause,
}

/// Whether the connection serves another request after a response.
pub(super) enum ConnectionStatus {
    KeepAlive,
    Close,
    /// The next image took the response over and writes it on the socket this
    /// connection shares: nothing more is written here, and the socket is not
    /// shut down, because that would end the next image's half of it too.
    Adopted,
}

/// Whether a response to `status` carries no body, and so neither framing nor
/// a chunked terminator.
pub(super) fn status_without_body(status: StatusCode) -> bool {
    status.is_informational()
        || status == StatusCode::NO_CONTENT
        || status == StatusCode::NOT_MODIFIED
}

/// How many header slots a head or trailer section in `bytes` can need: one
/// per line it holds, since every header takes a line of its own.
pub(super) fn header_slots(bytes: &[u8]) -> usize {
    bytes.iter().filter(|&&byte| byte == b'\n').count()
}

/// One request's head.
pub(super) struct Head {
    pub(super) method: Method,
    pub(super) target: axum::http::Uri,
    pub(super) version: Version,
    pub(super) headers: axum::http::HeaderMap,
    /// Whether the client takes another request after this response.
    pub(super) keep_alive: bool,
    /// Whether the client waits for `100 Continue` before its body.
    pub(super) expect_continue: bool,
    /// How the request's body is framed.
    pub(super) framing: BodyFraming,
}

/// A malformed request head, and the status its response carries.
#[derive(Debug)]
pub(super) enum HeadError {
    /// The request line or a header is not HTTP/1.x syntax.
    Syntax(httparse::Error),
    /// The request target is not a URI this server serves.
    Target,
    /// The body's framing is contradictory.
    Framing,
    /// A request body was declared with a transfer coding this server does not
    /// serve.
    UnsupportedFraming,
    /// The head is larger than `server_config.max_request_head`.
    TooLarge,
    /// The stream ended inside the head.
    Incomplete,
}

impl HeadError {
    pub(super) fn status(&self) -> StatusCode {
        match self {
            Self::Syntax(_) | Self::Target | Self::Framing | Self::Incomplete => {
                StatusCode::BAD_REQUEST
            }
            Self::UnsupportedFraming => StatusCode::NOT_IMPLEMENTED,
            Self::TooLarge => StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE,
        }
    }
}

impl std::fmt::Display for HeadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Syntax(error) => write!(formatter, "malformed request head: {error}"),
            Self::Target => formatter.write_str("malformed request target"),
            Self::Framing => formatter.write_str("contradictory request framing"),
            Self::UnsupportedFraming => formatter.write_str("unsupported request transfer coding"),
            Self::TooLarge => formatter.write_str("request head too large"),
            Self::Incomplete => formatter.write_str("incomplete request head"),
        }
    }
}

/// Parses the request head at the start of `buffer`: the head with the bytes
/// it took, or `None` while the buffer holds only part of one.
pub(super) fn parse_head(buffer: &[u8]) -> Result<Option<(Head, usize)>, HeadError> {
    let mut slots = vec![httparse::EMPTY_HEADER; header_slots(buffer)];
    let mut request = httparse::Request::new(&mut slots);
    let length = match request.parse(buffer).map_err(HeadError::Syntax)? {
        httparse::Status::Complete(length) => length,
        httparse::Status::Partial => return Ok(None),
    };
    // A complete parse states every part of the request line.
    let (Some(method), Some(target), Some(minor)) = (request.method, request.path, request.version)
    else {
        return Err(HeadError::Incomplete);
    };
    let method = Method::from_bytes(method.as_bytes())
        .map_err(|_| HeadError::Syntax(httparse::Error::Token))?;
    let target = target
        .parse::<axum::http::Uri>()
        .map_err(|_| HeadError::Target)?;
    let version = if minor == 1 {
        Version::HTTP_11
    } else {
        Version::HTTP_10
    };
    let mut headers = axum::http::HeaderMap::with_capacity(request.headers.len());
    for field in request.headers.iter() {
        let name = HeaderName::from_bytes(field.name.as_bytes())
            .map_err(|_| HeadError::Syntax(httparse::Error::HeaderName))?;
        let value = HeaderValue::from_bytes(field.value)
            .map_err(|_| HeadError::Syntax(httparse::Error::HeaderValue))?;
        headers.append(name, value);
    }
    let connection = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|token| token.trim().to_ascii_lowercase())
        .collect::<Vec<_>>();
    let keep_alive = match version {
        Version::HTTP_11 => !connection.iter().any(|token| token == "close"),
        _ => connection.iter().any(|token| token == "keep-alive"),
    };
    let expect_continue = headers
        .get(header::EXPECT)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("100-continue"));
    let framing = BodyFraming::of(&headers)?;
    let head = Head {
        method,
        target,
        version,
        headers,
        keep_alive,
        expect_continue,
        framing,
    };
    Ok(Some((head, length)))
}

/// How the client frames a request body (RFC 9112 §6.3).
#[derive(Debug)]
pub(super) enum BodyFraming {
    /// No body.
    None,
    /// A body of `remaining` bytes.
    Length { remaining: u64 },
    /// A chunked body.
    Chunked(ChunkedDecoder),
}

impl BodyFraming {
    /// The framing a head's headers declare.
    fn of(headers: &axum::http::HeaderMap) -> Result<Self, HeadError> {
        let transfer = headers.contains_key(header::TRANSFER_ENCODING);
        let length = headers
            .get(header::CONTENT_LENGTH)
            .map(|value| {
                value
                    .to_str()
                    .ok()
                    .and_then(|value| value.parse::<u64>().ok())
                    .ok_or(HeadError::Framing)
            })
            .transpose()?;
        match (transfer, length) {
            // Both framings at once is the request-smuggling shape; refuse it.
            (true, Some(_)) => Err(HeadError::Framing),
            (true, None) => {
                let chunked = headers
                    .get_all(header::TRANSFER_ENCODING)
                    .iter()
                    .filter_map(|value| value.to_str().ok())
                    .flat_map(|value| value.split(','))
                    .map(|token| token.trim().to_ascii_lowercase())
                    .all(|token| token == "chunked");
                if !chunked {
                    return Err(HeadError::UnsupportedFraming);
                }
                Ok(Self::Chunked(ChunkedDecoder::new()))
            }
            (false, Some(0) | None) => Ok(Self::None),
            (false, Some(remaining)) => Ok(Self::Length { remaining }),
        }
    }
}

/// The de-framing of a chunked message body (RFC 9112 §7.1): each chunk's
/// size through [`httparse::parse_chunk_size`], its data, and the trailer
/// section after the last chunk through [`httparse::parse_headers`], whose
/// fields are read and discarded: no route reads a trailer.
#[derive(Debug)]
pub(super) struct ChunkedDecoder {
    step: ChunkedStep,
}

/// Where a chunked decoder stands.
#[derive(Debug, Clone, Copy)]
enum ChunkedStep {
    /// Reading a chunk's size line.
    Size,
    /// Reading the data bytes of a chunk of `remaining` bytes.
    Data { remaining: u64 },
    /// Reading the CRLF that ends a chunk's data.
    DataEnd,
    /// The last chunk arrived; reading the trailer section.
    Trailers,
    /// The body ended.
    Ended,
}

/// What one decoding pass did.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Decoded {
    /// It moved bytes and can be called again.
    Progress,
    /// It needs more bytes, or more room in its output.
    NeedMore,
    /// The body ended.
    Ended,
}

impl ChunkedDecoder {
    pub(super) fn new() -> Self {
        Self {
            step: ChunkedStep::Size,
        }
    }

    /// Moves body bytes from the framed `buffer` to `out` until `out` holds
    /// `room` bytes, the buffer runs out, or the body ends. A trailer section
    /// longer than `trailer_bytes` is refused, as a head that long is.
    ///
    /// # Errors
    ///
    /// Fails on malformed framing: a bad chunk size, a chunk not followed by
    /// CRLF, or a malformed or overlong trailer section.
    pub(super) fn decode(
        &mut self,
        buffer: &mut BytesMut,
        out: &mut BytesMut,
        room: usize,
        trailer_bytes: usize,
    ) -> anyhow::Result<Decoded> {
        let mut progressed = false;
        loop {
            let more = if progressed {
                Decoded::Progress
            } else {
                Decoded::NeedMore
            };
            match self.step {
                ChunkedStep::Ended => return Ok(Decoded::Ended),
                ChunkedStep::Size => match httparse::parse_chunk_size(buffer)
                    .map_err(|_| anyhow::anyhow!("malformed chunk size"))?
                {
                    httparse::Status::Partial => return Ok(more),
                    httparse::Status::Complete((length, size)) => {
                        buffer.advance(length);
                        self.step = if size == 0 {
                            ChunkedStep::Trailers
                        } else {
                            ChunkedStep::Data { remaining: size }
                        };
                        progressed = true;
                    }
                },
                ChunkedStep::Data { remaining } => {
                    let room = room.saturating_sub(out.len());
                    if buffer.is_empty() || room == 0 {
                        return Ok(more);
                    }
                    let take = usize::try_from(remaining)
                        .unwrap_or(usize::MAX)
                        .min(room)
                        .min(buffer.len());
                    out.extend_from_slice(&buffer.split_to(take));
                    let left = remaining - take as u64;
                    self.step = if left == 0 {
                        ChunkedStep::DataEnd
                    } else {
                        ChunkedStep::Data { remaining: left }
                    };
                    progressed = true;
                }
                ChunkedStep::DataEnd => {
                    if buffer.len() < 2 {
                        return Ok(more);
                    }
                    anyhow::ensure!(&buffer[..2] == b"\r\n", "a chunk does not end with CRLF");
                    buffer.advance(2);
                    self.step = ChunkedStep::Size;
                    progressed = true;
                }
                ChunkedStep::Trailers => {
                    let mut slots = vec![httparse::EMPTY_HEADER; header_slots(buffer)];
                    match httparse::parse_headers(buffer, &mut slots)
                        .map_err(|error| anyhow::anyhow!("malformed trailer section: {error}"))?
                    {
                        httparse::Status::Partial => {
                            anyhow::ensure!(
                                buffer.len() <= trailer_bytes,
                                "a trailer section longer than {trailer_bytes} bytes"
                            );
                            return Ok(more);
                        }
                        httparse::Status::Complete((length, _)) => {
                            buffer.advance(length);
                            self.step = ChunkedStep::Ended;
                            return Ok(Decoded::Ended);
                        }
                    }
                }
            }
        }
    }
}

/// A request body's framing, and the reader the handler polls for its bytes.
///
/// The connection de-frames the socket's bytes (content-length or chunked)
/// into plain body bytes only when the handler's reader asks: a request whose
/// handler responds without reading its body never has that body read.
pub(super) struct RequestBody {
    /// What the client still owes.
    framing: BodyFraming,
    /// How many de-framed bytes the reader may hold unpolled.
    window: usize,
    limits: Limits,
    /// The handler and the connection share their bytes and wakes here.
    shared: Arc<Mutex<BodyShared>>,
    /// The connection is woken when the handler wants bytes.
    wanted: Arc<Notify>,
    /// Whether the body ended.
    ended: bool,
}

impl RequestBody {
    /// The body `framing` frames, de-framed at most `window` bytes ahead of its
    /// reader.
    pub(super) fn framed(framing: BodyFraming, window: usize, limits: Limits) -> Self {
        let ended = matches!(framing, BodyFraming::None);
        Self {
            framing,
            window,
            limits,
            shared: Arc::new(Mutex::new(BodyShared {
                ready: BytesMut::new(),
                ended,
                reader: None,
                asks: 0,
            })),
            wanted: Arc::new(Notify::new()),
            ended,
        }
    }

    /// The request the handler receives, its body written from [`Self`].
    pub(super) fn request(
        &mut self,
        method: Method,
        target: axum::http::Uri,
        version: Version,
        headers: axum::http::HeaderMap,
    ) -> Request<Body> {
        let source = BodySource {
            shared: Arc::clone(&self.shared),
            wanted: Arc::clone(&self.wanted),
        };
        // Every part is already a valid `http` value — `method`, `target` and
        // `version` come from the parser as parsed values — so building the
        // request cannot fail and there is no error to report to a caller that
        // is the connection itself.
        #[expect(
            clippy::expect_used,
            reason = "a request from parsed parts cannot fail to build"
        )]
        let mut request = Request::builder()
            .method(method)
            .uri(target)
            .version(version)
            .body(Body::new(source))
            .expect("a built request");
        *request.headers_mut() = headers;
        request
    }

    /// Waits until the handler asks for more request body bytes.
    pub(super) async fn wait_wanted(&self) {
        self.wanted.notified().await;
    }

    /// Whether the body ended, so that the connection serves another request.
    pub(super) fn complete(&self) -> bool {
        self.ended
    }

    /// How many times the handler has asked for bytes it did not have.
    pub(super) fn asks(&self) -> u64 {
        service::lock(&self.shared).asks
    }

    /// Whether the handler holds de-framed bytes it has not polled yet.
    pub(super) fn unpolled(&self) -> bool {
        !service::lock(&self.shared).ready.is_empty()
    }

    /// Ends the body, waking its reader: its framing ended, or the client
    /// stopped inside it and nothing more of it can be read.
    pub(super) fn end(&mut self) {
        self.ended = true;
        let mut shared = service::lock(&self.shared);
        shared.ended = true;
        wake(&mut shared);
    }

    /// The request bytes read from the socket that belong to the next request.
    ///
    /// Only a body that ended leaves the connection's buffer holding the next
    /// request; a body stopped mid-way owns those bytes.
    pub(super) fn read_ahead(&self, buffer: &BytesMut) -> Vec<u8> {
        if self.ended {
            buffer.to_vec()
        } else {
            Vec::new()
        }
    }

    /// Moves de-framed bytes from `buffer` to the handler until it holds the
    /// body's window or the body ends; `true` when it fed the handler
    /// anything.
    pub(super) fn de_frame(&mut self, buffer: &mut BytesMut) -> anyhow::Result<bool> {
        if self.ended {
            return Ok(false);
        }
        let mut shared = service::lock(&self.shared);
        let before = shared.ready.len();
        let ended = match &mut self.framing {
            BodyFraming::None => true,
            BodyFraming::Length { remaining } => {
                let room = self.window.saturating_sub(shared.ready.len());
                let take = usize::try_from(*remaining)
                    .unwrap_or(usize::MAX)
                    .min(room)
                    .min(buffer.len());
                shared.ready.extend_from_slice(&buffer.split_to(take));
                *remaining -= take as u64;
                *remaining == 0
            }
            BodyFraming::Chunked(decoder) => {
                decoder.decode(
                    buffer,
                    &mut shared.ready,
                    self.window,
                    self.limits.head_bytes,
                )? == Decoded::Ended
            }
        };
        let fed = shared.ready.len() > before;
        if ended {
            shared.ended = true;
        }
        wake(&mut shared);
        drop(shared);
        self.ended = ended;
        Ok(fed)
    }
}

/// The handler's view of the request body: de-framed bytes, filled by the
/// connection on demand.
struct BodySource {
    shared: Arc<Mutex<BodyShared>>,
    wanted: Arc<Notify>,
}

#[derive(Default)]
struct BodyShared {
    /// De-framed bytes the handler has not polled yet.
    ready: BytesMut,
    /// Whether the body ended.
    ended: bool,
    /// The handler waits for bytes.
    reader: Option<Waker>,
    /// How many times the handler asked for bytes it did not have.
    ///
    /// The connection serves every ask it has not served yet, so a wakeup that
    /// finds nothing to feed (the body already ended, or the socket still owes
    /// bytes) cannot leave the handler waiting on a notify already spent.
    asks: u64,
}

/// Wakes the handler's reader, if it waits.
fn wake(shared: &mut BodyShared) {
    if let Some(reader) = shared.reader.take() {
        reader.wake();
    }
}

impl http_body::Body for BodySource {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, io::Error>>> {
        let mut shared = service::lock(&self.shared);
        if !shared.ready.is_empty() {
            let bytes = shared.ready.split().freeze();
            return Poll::Ready(Some(Ok(http_body::Frame::data(bytes))));
        }
        if shared.ended {
            return Poll::Ready(None);
        }
        shared.reader = Some(cx.waker().clone());
        shared.asks = shared.asks.wrapping_add(1);
        self.wanted.notify_one();
        Poll::Pending
    }
}
