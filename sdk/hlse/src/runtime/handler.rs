//! The handler interface: how raw connection bytes become requests and how outputs become wire
//! bytes.
//!
//! The daemon keeps only OS sockets and shared-memory receive/send buffers (`Connections`); it
//! knows no protocol. Every wire protocol (HTTP/1.1, OpenAI, SQL `/admin/query`, Prometheus
//! `/metrics`, Dynamo TCP request plane) is a package implementing [`Handler`]:
//!
//! - [`Handler::accept`] parses a prefix of unread connection bytes into
//!   `Ok(Some((consumed, Request)))` once a complete frame has arrived, or `Ok(None)` when more
//!   bytes are required.
//! - [`Handler::respond`] turns the request's outputs into outbound wire bytes written back to the
//!   connection's shared-memory send buffer.

use serde::{Deserialize, Serialize};

use crate::interface;
use crate::request::Request;

/// Pure-Rust HTTP/1.1 framing helpers shared by HTTP protocol packages (`http-api`, `openai`,
/// `sql-query`, `telemetry`). Runs inside wasm32 packages with zero base HTTP dependency.
pub mod http {
    use serde::{Deserialize, Serialize};

    use crate::{Error, Result};

    /// Maximum HTTP header block size (64 KiB) refused by [`parse_request`].
    const MAX_HEAD_BYTES: usize = 64 * 1024;

    /// One HTTP/1.1 request parsed from connection bytes.
    #[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Request {
        pub(crate) method: String,
        pub(crate) path: String,
        pub(crate) headers: Vec<(String, String)>,
        pub(crate) body: Vec<u8>,
    }

    impl Request {
        /// The request `method path` with `headers` and `body`. Header names are lowercase.
        pub fn new(
            method: impl Into<String>,
            path: impl Into<String>,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
        ) -> Self {
            Self {
                method: method.into(),
                path: path.into(),
                headers,
                body,
            }
        }

        /// The request's method (`GET`, `POST`, `DELETE`, `PUT`).
        pub fn method(&self) -> &str {
            &self.method
        }

        /// The request's raw request target (path plus optional `?query`).
        pub fn path(&self) -> &str {
            &self.path
        }

        /// The path portion before `?`, if any.
        pub fn path_only(&self) -> &str {
            self.path.split_once('?').map_or(&self.path, |(p, _)| p)
        }

        /// The query string after `?`, if present.
        pub fn query(&self) -> Option<&str> {
            self.path.split_once('?').map(|(_, q)| q)
        }

        /// The request's headers, in order.
        pub fn headers(&self) -> &[(String, String)] {
            &self.headers
        }

        /// The value of the header `name` (lowercase), when the request states it.
        pub fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(header, _)| header.eq_ignore_ascii_case(name))
                .map(|(_, value)| value.as_str())
        }

        /// The request's body.
        pub fn body(&self) -> &[u8] {
            &self.body
        }

        /// Encodes this request as HTTP/1.1 wire bytes (useful for outbound clients and tests).
        pub fn to_http1_bytes(&self) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(self.method.as_bytes());
            out.push(b' ');
            out.extend_from_slice(self.path.as_bytes());
            out.extend_from_slice(b" HTTP/1.1\r\n");
            let mut has_len = false;
            for (name, value) in &self.headers {
                if name.eq_ignore_ascii_case("content-length") {
                    has_len = true;
                }
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(b": ");
                out.extend_from_slice(value.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            if !has_len && !self.body.is_empty() {
                out.extend_from_slice(
                    format!("content-length: {}\r\n", self.body.len()).as_bytes(),
                );
            }
            out.extend_from_slice(b"\r\n");
            out.extend_from_slice(&self.body);
            out
        }
    }

    /// Whether `byte` may appear in an HTTP token, a method or a header name (RFC 9110 §5.6.2).
    fn is_token(byte: u8) -> bool {
        byte.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&byte)
    }

    /// The method and the target of the request line `line` (RFC 9112 §3): a token, a target free
    /// of control characters, and `HTTP/1.0` or `HTTP/1.1`, separated by single spaces.
    pub fn parse_request_line(line: &str) -> Result<(&str, &str)> {
        request_line(line)
    }

    /// The method and the target of the request line `line` (RFC 9112 §3): a token, a target free
    /// of control characters, and `HTTP/1.0` or `HTTP/1.1`, separated by single spaces.
    fn request_line(line: &str) -> Result<(&str, &str)> {
        let mut parts = line.split(' ');
        let method = parts
            .next()
            .filter(|part| !part.is_empty() && part.bytes().all(is_token))
            .ok_or_else(|| Error::new("invalid HTTP method"))?;
        let target = parts
            .next()
            .filter(|part| !part.is_empty() && !part.bytes().any(|byte| byte.is_ascii_control()))
            .ok_or_else(|| Error::new("invalid HTTP request target"))?;
        let version = parts
            .next()
            .ok_or_else(|| Error::new("missing HTTP version"))?;
        if parts.next().is_some() || !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
            return Err(Error::new(format!("unsupported HTTP version {version:?}")));
        }
        Ok((method, target))
    }

    /// Parses one HTTP/1.1 request from the prefix of `bytes`.
    ///
    /// A request line is checked as soon as it has arrived, so a malformed one is refused before
    /// the rest of the head does.
    ///
    /// Returns:
    /// - `Ok(None)` when `bytes` does not yet contain a complete HTTP/1.1 request;
    /// - `Ok(Some((consumed, request)))` when a complete request occupies `bytes[..consumed]`;
    /// - `Err(_)` when the request line, headers, `Content-Length`, or chunked framing is invalid.
    pub fn parse_request(bytes: &[u8]) -> Result<Option<(usize, Request)>> {
        if let Some(end) = bytes.iter().position(|&byte| byte == b'\n') {
            let line = end
                .checked_sub(1)
                .filter(|&cr| bytes[cr] == b'\r')
                .map(|cr| &bytes[..cr])
                .ok_or_else(|| Error::new("malformed HTTP request line"))?;
            let line = std::str::from_utf8(line)
                .map_err(|error| Error::new(format!("HTTP request line is not UTF-8: {error}")))?;
            request_line(line)?;
        }
        let Some(message) = message(bytes, Framing::Request)? else {
            return Ok(None);
        };
        let (method, path) = request_line(message.start)?;

        Ok(Some((
            message.consumed,
            Request {
                method: method.to_owned(),
                path: path.to_owned(),
                headers: message.headers,
                body: message.body,
            },
        )))
    }

    /// Parses one HTTP/1.1 response from the prefix of `bytes`, as an outbound client reads its
    /// peer's answer: the status line `HTTP/1.x <status> <reason>`, the headers, and a body
    /// framed by `Content-Length` or chunked transfer coding.
    ///
    /// Returns `Ok(None)` while the response is incomplete, and `Ok(Some((consumed, response)))`
    /// once it occupies `bytes[..consumed]`.
    ///
    /// # Errors
    ///
    /// A malformed status line, header or framing, and a response that states no framing: a
    /// response delimited only by the connection's close cannot be told complete from its bytes.
    pub fn parse_response(bytes: &[u8]) -> Result<Option<(usize, Response)>> {
        let Some(message) = message(bytes, Framing::Response)? else {
            return Ok(None);
        };
        let start = message.start;
        let mut parts = start.splitn(3, ' ');
        let status = match (parts.next(), parts.next()) {
            (Some("HTTP/1.0" | "HTTP/1.1"), Some(code)) if code.len() == 3 => code.parse().ok(),
            _ => None,
        }
        .ok_or_else(|| Error::new(format!("malformed HTTP status line {start:?}")))?;

        Ok(Some((
            message.consumed,
            Response {
                status,
                headers: message.headers,
                body: message.body,
            },
        )))
    }

    /// The most bytes one read of an outbound connection takes in [`call`].
    const READ_BYTES: u32 = 64 * 1024;

    /// Sends `request` to the peer at `address` (an entry of the deployment's
    /// `server_config.egress`) on a connection of its own and returns the peer's answer, read
    /// until it parses whole: the client half of a package that calls an HTTP service (an etcd
    /// gateway, an OTLP collector). The connection is closed after the answer.
    ///
    /// # Errors
    ///
    /// A connection the egress refuses, a write or read that fails, an answer that does not
    /// parse, and no complete answer within `timeout`. A status that is not success is the
    /// caller's to judge.
    pub fn call(
        address: &str,
        request: &Request,
        timeout: crate::time::Duration,
    ) -> Result<Response> {
        let connection = crate::base::connect(address)?;
        let answer = exchange(connection, &request.to_http1_bytes(), address, timeout);
        let closed = crate::base::connection_close(connection);
        let response = answer?;
        closed?;
        Ok(response)
    }

    /// Writes `request` on `connection` and reads until the answer is complete.
    fn exchange(
        connection: u32,
        request: &[u8],
        address: &str,
        timeout: crate::time::Duration,
    ) -> Result<Response> {
        crate::base::connection_write(connection, request)?;

        // A read returns what arrived, empty when nothing waits, so the answer is read until it
        // parses whole or the timeout passes.
        let started = crate::time::Instant::now();
        let mut received = Vec::new();
        loop {
            if let Some((_, response)) = parse_response(&received)? {
                return Ok(response);
            }
            if crate::time::Instant::now() - started > timeout {
                return Err(Error::new(format!(
                    "{address} gave no complete answer within {timeout:?}"
                )));
            }
            received.extend(crate::base::connection_read(connection, READ_BYTES)?);
        }
    }

    /// Which side's message [`message`] frames: a request without framing has no body; a
    /// response without framing is refused, but for the statuses that have none.
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Framing {
        Request,
        Response,
    }

    /// Whether the response of status line `start` has no body whatever its headers state: a
    /// `1xx`, `204 No Content` or `304 Not Modified` (RFC 9112 §6.3).
    fn bodiless(start: &str) -> bool {
        let code = start.split(' ').nth(1).unwrap_or_default();
        code.starts_with('1') || code == "204" || code == "304"
    }

    /// One HTTP/1.1 message (RFC 9112 §2.1) read from the prefix of a connection's bytes.
    struct Message<'a> {
        /// The bytes it occupies.
        consumed: usize,
        /// Its request line or status line.
        start: &'a str,
        /// Its headers, names lowercase.
        headers: Vec<(String, String)>,
        /// Its body, chunked transfer coding decoded.
        body: Vec<u8>,
    }

    /// One HTTP/1.1 message from the prefix of `bytes`, or `None` while it is incomplete.
    fn message(bytes: &[u8], framing: Framing) -> Result<Option<Message<'_>>> {
        let Some(head_len) = find_crlf_crlf(bytes) else {
            if bytes.len() > MAX_HEAD_BYTES {
                return Err(Error::new("HTTP header block exceeds maximum size"));
            }
            return Ok(None);
        };
        let head_end = head_len + 4;
        let head = std::str::from_utf8(&bytes[..head_len])
            .map_err(|error| Error::new(format!("HTTP headers are not UTF-8: {error}")))?;
        let mut lines = head.split("\r\n");
        let start = lines
            .next()
            .ok_or_else(|| Error::new("empty HTTP start line"))?;

        let mut headers = Vec::new();
        let mut content_length: Option<usize> = None;
        let mut chunked = false;
        for line in lines {
            if line.is_empty() {
                continue;
            }
            let (name, value) = line
                .split_once(':')
                .filter(|(name, _)| !name.is_empty() && name.bytes().all(is_token))
                .ok_or_else(|| Error::new(format!("malformed HTTP header {line:?}")))?;
            let lower = name.to_ascii_lowercase();
            let trimmed = value.trim().to_owned();
            if lower == "content-length" {
                let parsed: usize = trimmed.parse().map_err(|error| {
                    Error::new(format!("invalid Content-Length {trimmed:?}: {error}"))
                })?;
                if let Some(prev) = content_length
                    && prev != parsed
                {
                    return Err(Error::new("conflicting Content-Length headers"));
                }
                content_length = Some(parsed);
            } else if lower == "transfer-encoding"
                && trimmed.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            headers.push((lower, trimmed));
        }

        let rest = &bytes[head_end..];
        let (body_consumed, body) = if chunked {
            match decode_chunked(rest)? {
                Some((consumed, decoded)) => (consumed, decoded),
                None => return Ok(None),
            }
        } else if let Some(len) = content_length {
            if rest.len() < len {
                return Ok(None);
            }
            (len, rest[..len].to_vec())
        } else if framing == Framing::Request || bodiless(start) {
            (0, Vec::new())
        } else {
            return Err(Error::new(
                "an HTTP response states neither Content-Length nor chunked transfer coding",
            ));
        };

        Ok(Some(Message {
            consumed: head_end + body_consumed,
            start,
            headers,
            body,
        }))
    }

    fn find_crlf_crlf(bytes: &[u8]) -> Option<usize> {
        bytes.windows(4).position(|window| window == b"\r\n\r\n")
    }

    fn decode_chunked(bytes: &[u8]) -> Result<Option<(usize, Vec<u8>)>> {
        let mut pos = 0usize;
        let mut out = Vec::new();
        loop {
            let Some(rel) = bytes[pos..].windows(2).position(|w| w == b"\r\n") else {
                return Ok(None);
            };
            let size_line = std::str::from_utf8(&bytes[pos..pos + rel])
                .map_err(|error| Error::new(format!("invalid chunk size line: {error}")))?;
            let size_hex = size_line.split(';').next().unwrap_or_default().trim();
            let size = usize::from_str_radix(size_hex, 16)
                .map_err(|error| Error::new(format!("invalid chunk size {size_hex:?}: {error}")))?;
            pos += rel + 2;
            if size == 0 {
                // Consume trailing headers up to the final CRLF.
                if bytes[pos..].starts_with(b"\r\n") {
                    return Ok(Some((pos + 2, out)));
                }
                let Some(trailer_end) = find_crlf_crlf(&bytes[pos..]) else {
                    return Ok(None);
                };
                return Ok(Some((pos + trailer_end + 4, out)));
            }
            let end = pos
                .checked_add(size)
                .and_then(|value| value.checked_add(2))
                .ok_or_else(|| Error::new("chunk length overflow"))?;
            if bytes.len() < end {
                return Ok(None);
            }
            if &bytes[pos + size..end] != b"\r\n" {
                return Err(Error::new("missing CRLF after HTTP chunk data"));
            }
            out.extend_from_slice(&bytes[pos..pos + size]);
            pos = end;
        }
    }

    /// Encodes `data` as one HTTP/1.1 chunked-transfer frame (`<hex>\r\n<data>\r\n`).
    pub fn encode_chunk(data: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return Vec::new();
        }
        let mut out = format!("{:x}\r\n", data.len()).into_bytes();
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
        out
    }

    /// Server-sent events (HTML Living Standard, "Server-sent events"): the `text/event-stream`
    /// a streamed response's chunks carry.
    pub mod sse {
        use super::Response;

        /// The head of an event stream: `200`, `text/event-stream`, not to be cached.
        pub fn head() -> Response {
            Response::new(200)
                .header("content-type", "text/event-stream")
                .header("cache-control", "no-cache")
        }

        /// Appends one event to `body`: its `event:` name and `id:` when stated, then `data` as
        /// one `data:` field per line of it (a `\r\n`, `\r` or `\n` ends a line), and the blank
        /// line that dispatches it. A client joins the `data:` fields with line feeds, so any
        /// `data` arrives whole.
        pub fn event(body: &mut Vec<u8>, name: Option<&str>, id: Option<&str>, data: &[u8]) {
            if let Some(name) = name {
                body.extend_from_slice(format!("event: {name}\n").as_bytes());
            }
            if let Some(id) = id {
                body.extend_from_slice(format!("id: {id}\n").as_bytes());
            }

            let mut rest = data;
            loop {
                let end = rest
                    .iter()
                    .position(|&byte| byte == b'\n' || byte == b'\r')
                    .unwrap_or(rest.len());
                body.extend_from_slice(b"data: ");
                body.extend_from_slice(&rest[..end]);
                body.push(b'\n');
                if end == rest.len() {
                    break;
                }
                let skip = match rest[end..] {
                    [b'\r', b'\n', ..] => 2,
                    _ => 1,
                };
                rest = &rest[end + skip..];
            }
            body.push(b'\n');
        }
    }

    /// Terminal zero-length HTTP/1.1 chunk frame.
    pub const FINAL_CHUNK: &[u8] = b"0\r\n\r\n";

    /// Standard HTTP reason phrase for common status codes.
    pub fn reason_phrase(status: u16) -> &'static str {
        match status {
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            400 => "Bad Request",
            401 => "Unauthorized",
            403 => "Forbidden",
            404 => "Not Found",
            405 => "Method Not Allowed",
            409 => "Conflict",
            413 => "Payload Too Large",
            429 => "Too Many Requests",
            431 => "Request Header Fields Too Large",
            500 => "Internal Server Error",
            502 => "Bad Gateway",
            503 => "Service Unavailable",
            504 => "Gateway Timeout",
            _ => "Status",
        }
    }

    /// What a handler responds: a status, headers and body bytes.
    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    pub struct Response {
        pub(crate) status: u16,
        pub(crate) headers: Vec<(String, String)>,
        pub(crate) body: Vec<u8>,
    }

    impl Response {
        /// A response of status `status`, with no header and an empty body.
        pub fn new(status: u16) -> Self {
            Self {
                status,
                headers: Vec::new(),
                body: Vec::new(),
            }
        }

        /// The response with the header `name: value` added.
        #[must_use]
        pub fn header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
            self.headers.push((name.into(), value.into()));
            self
        }

        /// The response with `body` as its body.
        #[must_use]
        pub fn body(mut self, body: Vec<u8>) -> Self {
            self.body = body;
            self
        }

        /// The response's status.
        pub fn status(&self) -> u16 {
            self.status
        }

        /// The response's headers, in order.
        pub fn headers(&self) -> &[(String, String)] {
            &self.headers
        }

        /// The response's body bytes.
        pub fn bytes(&self) -> &[u8] {
            &self.body
        }

        /// The response's body, taken.
        pub fn into_body(self) -> Vec<u8> {
            self.body
        }

        /// Serializes this complete response as HTTP/1.1 wire bytes (adding `content-length` when
        /// neither `content-length` nor `transfer-encoding` is present).
        pub fn to_http1_bytes(&self) -> Vec<u8> {
            let mut out = format!(
                "HTTP/1.1 {} {}\r\n",
                self.status,
                reason_phrase(self.status)
            )
            .into_bytes();
            let mut has_framing = false;
            for (name, value) in &self.headers {
                if name.eq_ignore_ascii_case("content-length")
                    || name.eq_ignore_ascii_case("transfer-encoding")
                {
                    has_framing = true;
                }
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(b": ");
                out.extend_from_slice(value.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            if !has_framing {
                out.extend_from_slice(
                    format!("content-length: {}\r\n", self.body.len()).as_bytes(),
                );
            }
            out.extend_from_slice(b"\r\n");
            out.extend_from_slice(&self.body);
            out
        }

        /// Serializes only the HTTP/1.1 response head for a chunked streaming response.
        pub fn to_http1_stream_head(&self) -> Vec<u8> {
            let mut out = format!(
                "HTTP/1.1 {} {}\r\n",
                self.status,
                reason_phrase(self.status)
            )
            .into_bytes();
            let mut has_te = false;
            for (name, value) in &self.headers {
                if name.eq_ignore_ascii_case("transfer-encoding") {
                    has_te = true;
                }
                out.extend_from_slice(name.as_bytes());
                out.extend_from_slice(b": ");
                out.extend_from_slice(value.as_bytes());
                out.extend_from_slice(b"\r\n");
            }
            if !has_te {
                out.extend_from_slice(b"transfer-encoding: chunked\r\n");
            }
            out.extend_from_slice(b"\r\n");
            out
        }
    }
}

/// What [`Handler::respond`] produced from a step's outputs: outbound wire bytes written to the
/// connection, whether the response is finished, and what the handler keeps of the request until
/// its next call.
///
/// Returning `finished: true` ends the request: protocol end conditions (stop strings, stop token
/// identifiers, protocol token limits) belong to the handler, and the base cancels any in-flight
/// device steps and releases the request's resources.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Response {
    pub bytes: Vec<u8>,
    pub finished: bool,
    /// The request's protocol state from this call on (a held-back partial stop string, the
    /// counts and outputs a stop condition reads): the base holds it with the request and hands
    /// it back as [`Request::state`] at the request's next call, on whichever instance serves
    /// that call. Empty when the handler keeps nothing, and once the response finished.
    #[serde(default)]
    pub state: Vec<u8>,
}

impl Response {
    /// Outbound bytes of a response that continues with further steps.
    pub fn more(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            finished: false,
            state: Vec::new(),
        }
    }

    /// Outbound bytes of a response that ends the request now.
    pub fn finished(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            finished: true,
            state: Vec::new(),
        }
    }

    /// The response, keeping `state` as the request's protocol state for its next call.
    #[must_use]
    pub fn keeping(mut self, state: Vec<u8>) -> Self {
        self.state = state;
        self
    }
}

/// Inbound wire framing recognized by a [`Handler`] package.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Framing {
    /// Standard HTTP/1.x framing (`METHOD target HTTP/1.x\r\n...\r\n\r\n`).
    #[default]
    Http1,
    /// Length-prefixed binary frame:
    /// `[u16 BE path_len][UTF-8 path][u16 BE headers_len][JSON headers object][payload...]`.
    ///
    /// Matched when `1 <= path_len <= max_path_len` and the decoded path contains `path_marker`.
    BinaryLengthPrefixed {
        /// Substring that distinguishes this protocol's binary frame paths.
        path_marker: String,
        /// Maximum accepted byte length of the frame path prefix.
        max_path_len: usize,
        /// Case-insensitive key in the frame's JSON header map carrying `Bearer <token>`.
        auth_header: String,
    },
}

/// Listener isolation requirement declared by a [`Handler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ListenerScope {
    /// Reachable from both client and admin listeners.
    #[default]
    Any,
    /// Served exclusively on the local admin listener; rejected on public client listeners.
    AdminOnly,
}

/// Authentication requirement declared by a [`Handler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthScope {
    /// Public route (no API key required).
    #[default]
    None,
    /// Requires a valid `Bearer <api_key>` credential when `server_config.api_key` is set.
    ApiKey,
}

/// Which deployment body-size ceiling governs a route.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum BodyLimit {
    /// Standard request body limit (`server_config.max_request_body`).
    #[default]
    Default,
    /// Expanded media-submission body limit (`max_request_body` + base64 `media_config.max_request_bytes`).
    Media,
}

/// Method-and-path rule selecting a [`BodyLimit`] override declared by a [`Handler`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyLimitRule {
    /// HTTP method (`"POST"`, etc.; empty matches any method).
    pub method: String,
    /// Exact path (without query string) matched by this rule.
    pub path: String,
    /// Ceiling applied when `method` and `path` match.
    pub limit: BodyLimit,
}

/// Host execution lane requested by a [`Handler`] for concurrency isolation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExecutionLane {
    /// Standard request worker pool (or dedicated admin slot on the admin listener).
    #[default]
    Default,
    /// Dedicated statement/query worker pool so observation queries never serialize behind
    /// `/metrics` or inference streaming.
    QueryPool,
}

/// Wire format used by the host when refusing a request before [`Handler::accept`] runs
/// (oversized head/body, malformed framing, unauthorized, admin isolation, or unavailable).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorFormat {
    /// HTTP/1.1 JSON error response (`{"error": {"message", "type", "param", "code"}}`).
    #[default]
    HttpJson,
    /// 4-byte big-endian length-prefixed UTF-8 error text (`[u32 BE len][prefix + message]`).
    BinaryPrefixed { prefix: String },
}

impl ErrorFormat {
    /// Serializes a host-level refusal into wire bytes using this protocol's error framing.
    pub fn format_error(
        &self,
        status: u16,
        code: &str,
        message: &str,
        retry_after_secs: Option<u64>,
        close: bool,
    ) -> Vec<u8> {
        match self {
            Self::HttpJson => {
                let error_type = match status {
                    401 => "authentication_error",
                    500..=599 => "server_error",
                    _ => "invalid_request_error",
                };
                let body = serde_json::json!({
                    "error": {
                        "message": message,
                        "type": error_type,
                        "param": serde_json::Value::Null,
                        "code": code,
                    }
                })
                .to_string();
                let mut response =
                    http::Response::new(status).header("content-type", "application/json");
                if let Some(secs) = retry_after_secs {
                    response = response.header("retry-after", secs.to_string());
                }
                if close {
                    response = response.header("connection", "close");
                }
                response.body(body.into_bytes()).to_http1_bytes()
            }
            Self::BinaryPrefixed { prefix } => {
                let text = format!("{prefix}{message}");
                let len = u32::try_from(text.len()).unwrap_or(u32::MAX);
                let mut out = Vec::with_capacity(4 + text.len());
                out.extend_from_slice(&len.to_be_bytes());
                out.extend_from_slice(text.as_bytes());
                out
            }
        }
    }
}

/// Route-specific unavailability message declared by a [`Handler`] package.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnavailableRoute {
    /// Exact request path matched by this message (e.g. `"/admin/query"`).
    pub path: String,
    /// Human-readable message returned while no engine serves the deployment.
    pub message: String,
}

/// Protocol-owned wire framing and templates exported by registered [`Handler`] packages to
/// the daemon so the daemon never hardcodes HTTP/1.1 framing, status lines, route paths, or
/// error text when refusing oversized frames or unavailable requests.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostResponses {
    /// Wire delimiter terminating a request head for host-level `service_unavailable` checks.
    pub head_delimiter: Vec<u8>,
    /// Wire error framing used for daemon-synthesized responses.
    pub error_format: ErrorFormat,
    /// `Retry-After` delay in seconds included on transient `503` responses, if applicable.
    pub retry_after_secs: Option<u64>,
    /// Client-listener error code when no engine serves (`"no_deployment"`).
    pub no_deployment_code: String,
    /// Client-listener error message when no engine serves.
    pub no_deployment_message: String,
    /// Admin-listener error code when no engine serves (`"service_unavailable"`).
    pub admin_unavailable_code: String,
    /// Admin-listener message template with `{path}` placeholder when a request path is known.
    pub admin_unavailable_path_template: String,
    /// Admin-listener fallback message when no request path could be extracted.
    pub admin_unavailable_fallback: String,
    /// Route-specific admin unavailability messages (e.g. `"/admin/query"`).
    #[serde(default)]
    pub unavailable_routes: Vec<UnavailableRoute>,
    /// Error code when an in-flight response ends before headers leave during restart.
    pub restarting_code: String,
    /// Error message when an in-flight response ends before headers leave during restart.
    pub restarting_message: String,
    /// Error code when the connection receive buffer ceiling is exceeded.
    pub payload_too_large_code: String,
    /// Message template with `{max_bytes}` placeholder when receive buffer ceiling is exceeded.
    pub payload_too_large_template: String,
}

impl Default for HostResponses {
    fn default() -> Self {
        Self::http_json_default()
    }
}

impl HostResponses {
    /// Standard HTTP/1.1 JSON host-response profile used by `http-api` and before the first
    /// serving engine reports its package declarations to the daemon.
    pub fn http_json_default() -> Self {
        Self {
            head_delimiter: b"\r\n\r\n".to_vec(),
            error_format: ErrorFormat::HttpJson,
            retry_after_secs: Some(1),
            no_deployment_code: "no_deployment".to_owned(),
            no_deployment_message:
                "no deployment serves this node now: no engine of the deployment serves".to_owned(),
            admin_unavailable_code: "service_unavailable".to_owned(),
            admin_unavailable_path_template:
                "no engine of the deployment serves now, so no package answers {path}".to_owned(),
            admin_unavailable_fallback: "no engine of the deployment serves now".to_owned(),
            unavailable_routes: Vec::new(),
            restarting_code: "server_restarting".to_owned(),
            restarting_message:
                "The server restarted before the response was ready; retry the request".to_owned(),
            payload_too_large_code: "payload_too_large".to_owned(),
            payload_too_large_template: "Request exceeds maximum buffer size of {max_bytes} bytes"
                .to_owned(),
        }
    }

    /// Merges `other` over `self`, preserving route-specific entries from both while letting
    /// `other` override matching paths and top-level fields.
    pub fn merge_from(&mut self, other: &Self) {
        self.head_delimiter.clone_from(&other.head_delimiter);
        self.error_format.clone_from(&other.error_format);
        self.retry_after_secs = other.retry_after_secs;
        self.no_deployment_code
            .clone_from(&other.no_deployment_code);
        self.no_deployment_message
            .clone_from(&other.no_deployment_message);
        self.admin_unavailable_code
            .clone_from(&other.admin_unavailable_code);
        self.admin_unavailable_path_template
            .clone_from(&other.admin_unavailable_path_template);
        self.admin_unavailable_fallback
            .clone_from(&other.admin_unavailable_fallback);
        self.restarting_code.clone_from(&other.restarting_code);
        self.restarting_message
            .clone_from(&other.restarting_message);
        self.payload_too_large_code
            .clone_from(&other.payload_too_large_code);
        self.payload_too_large_template
            .clone_from(&other.payload_too_large_template);
        for route in &other.unavailable_routes {
            self.add_unavailable_route(route.clone());
        }
    }

    /// Inserts or replaces a route-specific admin unavailability message.
    pub fn add_unavailable_route(&mut self, route: UnavailableRoute) {
        if let Some(existing) = self
            .unavailable_routes
            .iter_mut()
            .find(|entry| entry.path == route.path)
        {
            existing.message = route.message;
        } else {
            self.unavailable_routes.push(route);
        }
    }

    /// Locates the end offset of one request head in `bytes`, returning `None` if incomplete.
    pub fn find_head_end(&self, bytes: &[u8]) -> Option<usize> {
        if self.head_delimiter.is_empty() {
            return (!bytes.is_empty()).then_some(0);
        }
        bytes
            .windows(self.head_delimiter.len())
            .position(|window| window == self.head_delimiter.as_slice())
            .map(|pos| pos + self.head_delimiter.len())
    }

    /// Extracts a request path prefix from the leading line of `bytes` when using HTTP framing.
    pub fn extract_path<'a>(&self, bytes: &'a [u8]) -> Option<&'a str> {
        match self.error_format {
            ErrorFormat::HttpJson => {
                let line_end = bytes
                    .iter()
                    .position(|&b| b == b'\r' || b == b'\n')
                    .unwrap_or_else(|| bytes.len().min(256));
                let line = std::str::from_utf8(&bytes[..line_end]).ok()?;
                let mut parts = line.split(' ');
                let _method = parts.next()?;
                let target = parts.next()?;
                if !target.starts_with('/') {
                    return None;
                }
                Some(target.split_once('?').map_or(target, |(path, _)| path))
            }
            ErrorFormat::BinaryPrefixed { .. } => None,
        }
    }

    /// Formats a `503 Service Unavailable` wire response once a complete request head is present,
    /// returning `Some((consumed, wire_bytes))` or `None` when more inbound bytes are required.
    ///
    /// `closed` is why no engine will serve until the deployment's next package, when the node
    /// knows it: each closed replica and the reason it closed, such as the GPU that requires a
    /// reset. An admin answer states it after its declared message, so an operator reads why the
    /// deployment stopped; a client answer keeps its declared message alone.
    pub fn format_unavailable(
        &self,
        bytes: &[u8],
        is_admin: bool,
        closed: Option<&str>,
    ) -> Option<(usize, Vec<u8>)> {
        let consumed = self.find_head_end(bytes)?;
        let (code, message) = if is_admin {
            let path = self.extract_path(bytes);
            let declared = match path {
                Some(path) => self
                    .unavailable_routes
                    .iter()
                    .find(|route| route.path == path)
                    .map(|route| route.message.clone())
                    .unwrap_or_else(|| {
                        self.admin_unavailable_path_template.replace("{path}", path)
                    }),
                None => self.admin_unavailable_fallback.clone(),
            };
            let message = match closed {
                Some(closed) => format!("{declared}: {closed}"),
                None => declared,
            };
            (self.admin_unavailable_code.as_str(), message)
        } else {
            (
                self.no_deployment_code.as_str(),
                self.no_deployment_message.clone(),
            )
        };
        let wire = self
            .error_format
            .format_error(503, code, &message, self.retry_after_secs, true);
        Some((consumed, wire))
    }

    /// Formats a host-level error response using this profile's declared error framing.
    pub fn format_error(
        &self,
        status: u16,
        code: &str,
        message: &str,
        retry_after_secs: Option<u64>,
        close: bool,
    ) -> Vec<u8> {
        self.error_format
            .format_error(status, code, message, retry_after_secs, close)
    }

    /// Formats the wire response for an in-flight request interrupted before its head left.
    pub fn format_restarting(&self) -> Vec<u8> {
        self.error_format.format_error(
            503,
            &self.restarting_code,
            &self.restarting_message,
            self.retry_after_secs,
            true,
        )
    }

    /// Formats the wire response when a connection's receive buffer ceiling is exceeded.
    pub fn format_payload_too_large(&self, max_bytes: usize) -> Vec<u8> {
        let message = self
            .payload_too_large_template
            .replace("{max_bytes}", &max_bytes.to_string());
        self.error_format
            .format_error(413, &self.payload_too_large_code, &message, None, true)
    }
}

/// Protocol framing, route scope, body-limit, execution-lane, and host-response rules declared
/// by a [`Handler`] package via [`Handler::declare`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declaration {
    /// Inbound wire framing accepted by this handler (`Framing::Http1` by default).
    #[serde(default)]
    pub framing: Framing,
    /// Listener isolation requirement for routes covered by this handler.
    #[serde(default)]
    pub listener: ListenerScope,
    /// Authentication requirement for routes covered by this handler.
    #[serde(default)]
    pub auth: AuthScope,
    /// Additional path prefixes governed by [`ListenerScope::AdminOnly`] beyond the handler's
    /// registration key (e.g. `"/admin"`).
    #[serde(default)]
    pub admin_prefixes: Vec<String>,
    /// Additional path prefixes governed by [`AuthScope::ApiKey`] beyond the handler's
    /// registration key (e.g. `"/v1"`).
    #[serde(default)]
    pub auth_prefixes: Vec<String>,
    /// Per-route body-size ceiling overrides (e.g. inline media submission endpoints).
    #[serde(default)]
    pub body_limits: Vec<BodyLimitRule>,
    /// Host execution lane requested by this handler.
    #[serde(default)]
    pub lane: ExecutionLane,
    /// Wire format used for host-level refusals on frames targeting this handler.
    #[serde(default)]
    pub error_format: ErrorFormat,
    /// Route-specific unavailability messages exported to the daemon.
    #[serde(default)]
    pub unavailable_routes: Vec<UnavailableRoute>,
    /// Base daemon host-response profile (declared by the root protocol handler).
    #[serde(default)]
    pub host_responses: Option<HostResponses>,
}

/// A wire-protocol endpoint registered at its path or listener key
/// (`hlse::register::protocol::handler`).
///
/// `accept` receives raw unread connection bytes from the shared-memory receive buffer and returns:
/// - `Ok(None)` when more bytes must arrive before one request is complete;
/// - `Ok(Some((consumed, request)))` when `bytes[..consumed]` formed a complete request (either a
///   compute request or a direct [`Request::reply`]);
/// - `Err(_)` when the incoming byte stream violates the protocol.
///
/// `respond` formats `outputs` for `request` into raw outbound wire bytes written back to the
/// connection's shared-memory send buffer, and states whether the response is finished.
///
/// `declare` advertises framing, listener/authentication scope, route body limits, execution lane,
/// and host-level error/unavailability formatting so neither engine nor daemon hardcodes client
/// protocol rules.
///
/// A handler keeps nothing between calls: the successive calls of one request may run on
/// different instances, in another process after an epoch's switch, or in a handler that
/// replaced this one. What a response needs of the request's earlier calls is the request's
/// protocol state, which `respond` returns as [`Response::state`] and reads back as
/// [`Request::state`].
#[interface]
pub trait Handler {
    /// Parses a complete request from a prefix of `bytes`, returning bytes consumed and the
    /// request, or `Ok(None)` if more bytes are needed.
    fn accept(&self, bytes: &[u8]) -> crate::Result<Option<(usize, Request)>>;

    /// Formats `outputs` for `request` into raw outbound wire bytes, reports whether the
    /// response is finished, and states the request's protocol state for its next call.
    fn respond(&self, request: &Request, outputs: &[Output]) -> Response;

    /// Declares this handler's protocol framing, listener/auth requirements, route body limits,
    /// execution lane, and host-level error/unavailable wire formatting.
    fn declare(&self) -> Declaration {
        Declaration::default()
    }
}

/// What a request produced, in the order it produced it: the outputs of each step, as the base
/// processed them from the step's tokens (detokenized, and parsed by the model's
/// [`Processor`](crate::processor::Processor)).
///
/// A request computes one sequence per choice of its response: one, or for a completion of
/// several prompts or samples (`n`) one per prompt and sample, choice `prompt * n + sample`.
/// Each choice's outputs run from its `Prompt` to its `Finished`; a request of several choices
/// states the choice the outputs after a [`Output::Choice`] belong to, and its choices' outputs
/// interleave as their steps come. Every request that does not fail ends with [`Output::Done`],
/// after its last choice finished.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Output {
    /// The outputs after it, up to the next `Choice`, belong to the request's choice `index`;
    /// outputs before any `Choice` belong to choice 0.
    Choice(u32),
    /// The request began computing: its prompt's tokens, when the request asked for them the
    /// log probabilities of each prompt position after the first, which nothing precedes (each
    /// position's candidates, the prompt's token first), and what a request that echoes its
    /// prompt prepends to its text.
    Prompt {
        token_ids: Vec<u32>,
        logprobs: Option<Vec<Vec<Logprob>>>,
        echo: Option<Echo>,
        #[serde(default)]
        prompt_tokens: u32,
        #[serde(default)]
        cached_tokens: u32,
    },
    /// Visible text the message gained.
    Text(String),
    /// Reasoning text the message gained.
    Reasoning(String),
    /// A tool call opened, with its index among the request's calls, its identifier and the
    /// function it calls.
    ToolCall {
        index: u32,
        id: String,
        name: String,
    },
    /// The arguments of the tool call `index` gained `text`.
    Arguments { index: u32, text: String },
    /// The tokens of one step, after the outputs their text made: their identifiers, their
    /// log probabilities when the request asked for them (each position's candidates, the
    /// sampled token first), whether they belong to the message's reasoning, in a reasoning
    /// block or opening or closing one, and `offset`, the characters (Unicode scalar values) of
    /// the tokens the request listed log probabilities for before this step, each token's text
    /// counted as its [`Logprob::token`] names it (the echoed prompt's tokens first): where the
    /// text of the step's first token begins among the listed tokens' texts (a completion's
    /// `text_offset`); zero when the request lists no log probabilities.
    Tokens {
        ids: Vec<u32>,
        logprobs: Option<Vec<Vec<Logprob>>>,
        reasoning: bool,
        offset: u32,
    },
    /// The choice finished.
    Finished {
        /// Why, in vLLM's words: `stop`, `length`, `abort`, `repetition`, `cache_capacity`.
        reason: String,
        /// The stop token or string that matched, when one did.
        stop: Option<Stop>,
        /// The tool calls the message made.
        tool_calls: u32,
        /// What the choice consumed and produced.
        usage: Usage,
    },
    /// Every choice of the request finished: what the request consumed and produced over its
    /// choices, each prompt's tokens counted once however many samples it was computed for.
    /// Nothing follows.
    Done(Usage),
    /// The request failed or was refused; nothing follows.
    Failed(Failure),
    /// The record of a request the base keeps (a background request): when it is created,
    /// retrieved, listed or cancelled.
    Job(Box<Job>),
    /// The request's media, `length` bytes of `content_type`, which the base writes as the
    /// response's body after the bytes the handler responds with.
    Media { content_type: String, length: u64 },
    /// A streamed response whose head left produced nothing for `server_config.stream_keep_alive`
    /// (a long prefill, a slow step): the handler responds with what keeps its connection alive
    /// through the proxies between it and its client (an event stream's comment line), or with
    /// nothing. It comes alone, and the response continues after it.
    Idle,
}

/// The record the base keeps of a background request, a video generation: what OpenAI's video
/// object states of it. Timestamps are Unix seconds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Job {
    pub id: String,
    /// The served model's name.
    pub model: String,
    pub created_at: u64,
    pub completed_at: Option<u64>,
    /// Set with `completed_at`, to the base's retention after it.
    pub expires_at: Option<u64>,
    /// The duration of the frames generated, `num_frames` at `fps`, as a decimal string.
    pub seconds: String,
    pub num_frames: u32,
    pub fps: u32,
    /// The generated raster, `WxH` in pixels.
    pub size: String,
    pub status: JobStatus,
    /// The phase of the model's pipeline the engine last reported, while the job runs.
    pub phase: Option<String>,
    /// Completed inference steps; `total_steps` once it completed.
    pub completed_steps: u32,
    pub total_steps: u32,
    /// Seconds its request spent in the phases of its generation so far, as the engines that
    /// computed it measured them; unset before the engine's first progress report.
    pub inference_time_s: Option<f64>,
    /// Seconds its request spent in each stage so far: `queued`, waiting for admission, and
    /// each phase the engine reported (`preparing`, `denoising`, `decoding`). The phases'
    /// seconds sum to `inference_time_s`.
    pub stage_durations: Option<std::collections::BTreeMap<String, f64>>,
    /// Why it failed, for a failed job.
    pub error: Option<Failure>,
}

/// Where a job is: `queued` when it is created, `in_progress` from the engine's first report
/// on, and `completed` or `failed` once it finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    InProgress,
    Completed,
    Failed,
}

/// One candidate token at a position and its log probability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Logprob {
    pub token_id: u32,
    /// The token decoded alone, or `token_id:<id>` when the request names tokens by their
    /// identifiers (`return_tokens_as_token_ids`).
    pub token: String,
    pub logprob: f32,
    /// The token's rank among the position's candidates, 1 for the most likely.
    pub rank: u32,
}

/// What a request that echoes its prompt (a completion's `echo`) prepends to its output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Echo {
    /// The prompt's text: the text the request stated, or its token identifiers decoded.
    pub text: String,
    /// Each prompt token as a [`Logprob::token`] names it, when the request lists log
    /// probabilities: the tokens the echoed positions list, the first of which no log
    /// probability scores; empty otherwise.
    pub tokens: Vec<String>,
}

/// The stop condition that ended a request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Stop {
    /// A stop token, by its identifier.
    Token(u32),
    /// A stop string.
    Text(String),
}

/// What a finished request consumed and produced, in tokens.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    /// The tokens generated: visible text and reasoning alike.
    pub completion_tokens: u32,
    /// Of the prompt's, those its admission found cached and did not compute.
    pub cached_tokens: u32,
}

/// Why the base failed or refused a request: an HTTP status, a stable code (`invalid_request_error`,
/// `model_not_found`, `server_overloaded`, `request_rejected`, `server_error`), the text a client
/// reads, and the request's parameter at fault when one is.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Failure {
    pub status: u16,
    pub code: String,
    pub message: String,
    pub param: Option<String>,
}

/// The names a request may name the served model by: the served model name first, then the
/// name of each LoRA adapter the workers hold.
pub fn models() -> Vec<String> {
    crate::base::models()
}

/// What the base serves a video model with, as JSON: the model's video rules (`video`) and the
/// retention of background requests (`video_jobs`: `max_retained_bytes`, `retention_seconds`);
/// empty for a deployment whose model generates no video.
pub fn capabilities() -> Vec<u8> {
    crate::base::capabilities()
}

/// The checkpoint's `generation_config.json` bytes, or empty when absent.
pub fn generation_config() -> Vec<u8> {
    crate::base::generation_config()
}

#[cfg(test)]
mod tests {
    use super::http::{parse_request, parse_response};

    #[test]
    fn a_response_is_complete_once_its_framed_body_arrived() {
        let whole = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}";
        assert!(parse_response(&whole[..whole.len() - 1]).unwrap().is_none());
        let (consumed, response) = parse_response(whole).unwrap().unwrap();
        assert_eq!(consumed, whole.len());
        assert_eq!((response.status(), response.bytes()), (200, &b"{}"[..]));

        let chunked = b"HTTP/1.1 503 Service Unavailable\r\nTransfer-Encoding: chunked\r\n\r\n\
                        3\r\nbad\r\n0\r\n\r\n";
        let (_, response) = parse_response(chunked).unwrap().unwrap();
        assert_eq!((response.status(), response.bytes()), (503, &b"bad"[..]));
    }

    #[test]
    fn a_response_without_framing_is_refused_unless_its_status_has_no_body() {
        assert!(parse_response(b"HTTP/1.1 200 OK\r\n\r\nrest").is_err());
        let (_, response) = parse_response(b"HTTP/1.1 204 No Content\r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), 204);
        assert!(parse_response(b"HTTP/2 200 OK\r\nContent-Length: 0\r\n\r\n").is_err());
    }

    #[test]
    fn a_malformed_request_line_is_refused_before_the_head_completes() {
        assert!(parse_request(b"GET /health HTTP/9.9\r\n").is_err());
        assert!(parse_request(b"GET  /health HTTP/1.1\r\n").is_err());
        assert!(
            parse_request(b"GET /health HTTP/1.1\r\n")
                .unwrap()
                .is_none()
        );
        assert!(parse_request(b"GET / HTTP/1.1\r\nBad Header: x\r\n\r\n").is_err());
    }

    #[test]
    fn an_event_carries_each_line_of_its_data_in_a_field_of_its_own() {
        use super::http::sse::event;

        let mut body = Vec::new();
        event(&mut body, None, None, b"{\"a\":1}");
        assert_eq!(body, b"data: {\"a\":1}\n\n");

        let mut body = Vec::new();
        event(&mut body, Some("error"), Some("7"), b"one\ntwo\r\nthree");
        assert_eq!(
            body,
            b"event: error\nid: 7\ndata: one\ndata: two\ndata: three\n\n"
        );
    }
}
