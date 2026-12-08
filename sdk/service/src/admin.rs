//! Synchronous HTTP/1.1 + Server-Sent Events client for a deployment daemon's Unix domain
//! admin socket (`/admin/query`).
//!
//! Centralizing the UDS framing, form-encoding, chunked transfer decoding, structured error
//! extraction (`{"error": {"message": ...}}`), and SSE event parsing here avoids duplicating
//! ad-hoc HTTP/1.1 + SSE clients across operator and evaluation tools (`hlse-eval`,
//! `hlse-profile`).

use std::collections::VecDeque;
use std::io::{self, BufRead as _, BufReader, Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::path::Path;

use serde::de::DeserializeOwned;
use serde_json::Value;

/// Canonical admin observation-store query route (`docs/admin.md`).
pub const QUERY_PATH: &str = "/admin/query";

/// Maximum length of a single HTTP response header or chunk-size line (`64 KiB`).
const MAX_LINE_BYTES: usize = 64 * 1024;

/// Maximum number of HTTP response headers accepted per reply.
const MAX_HEADERS: usize = 128;

/// One message from an `/admin/query` Server-Sent Events subscription: the identifier of the last
/// event covered and the query rows produced over the events since the previous message.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub id: u64,
    pub rows: Vec<Value>,
}

/// Extracts the error message from an admin refusal body (`{"error": {"message": ...}}`),
/// falling back to lossy UTF-8 text of the raw body.
pub fn refusal_message(body: &[u8]) -> String {
    serde_json::from_slice::<Value>(body)
        .ok()
        .and_then(|value| value["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| String::from_utf8_lossy(body).into_owned())
}

/// Encodes `sql` as an `application/x-www-form-urlencoded` `q=<sql>` payload.
pub fn form_encode_query(sql: &str) -> String {
    let mut encoded = String::with_capacity(sql.len() + 2);
    encoded.push_str("q=");
    for byte in sql.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'*' => {
                encoded.push(char::from(byte));
            }
            b' ' => encoded.push('+'),
            other => {
                const HEX: &[u8; 16] = b"0123456789ABCDEF";
                encoded.push('%');
                encoded.push(char::from(HEX[usize::from(other >> 4)]));
                encoded.push(char::from(HEX[usize::from(other & 0x0f)]));
            }
        }
    }
    encoded
}

/// Executes one SQL statement over the daemon's Unix admin socket (`POST /admin/query`) and
/// returns the JSON rows as raw [`serde_json::Value`] objects.
///
/// # Errors
///
/// Fails when the socket cannot be reached, HTTP framing is invalid, the daemon refuses the
/// query (with its refusal message), or the body is not a JSON array.
pub fn query(socket: &Path, sql: &str) -> io::Result<Vec<Value>> {
    let body = execute_query(socket, sql)?;
    match serde_json::from_slice::<Value>(&body).map_err(|error| {
        io::Error::new(io::ErrorKind::InvalidData, format!("query rows: {error}"))
    })? {
        Value::Array(rows) => Ok(rows),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("the query responded {other}, not an array of rows"),
        )),
    }
}

/// Executes one SQL statement over the daemon's Unix admin socket (`POST /admin/query`) and
/// deserializes the returned JSON row array directly into `Vec<T>`.
///
/// # Errors
///
/// Fails when the socket cannot be reached, HTTP framing is invalid, the daemon refuses the
/// query, or the JSON array does not deserialize into `Vec<T>`.
pub fn query_typed<T: DeserializeOwned>(socket: &Path, sql: &str) -> io::Result<Vec<T>> {
    let body = execute_query(socket, sql)?;
    serde_json::from_slice(&body)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, format!("query rows: {error}")))
}

fn execute_query(socket: &Path, sql: &str) -> io::Result<Vec<u8>> {
    let form = form_encode_query(sql);
    let (status, mut reader) = send_request(
        socket,
        "POST",
        QUERY_PATH,
        &[("Content-Type", "application/x-www-form-urlencoded")],
        form.as_bytes(),
    )?;
    let mut body = Vec::new();
    reader.read_to_end(&mut body)?;
    if status != 200 {
        return Err(io::Error::other(format!(
            "the query was responded to HTTP {status}: {}",
            refusal_message(&body)
        )));
    }
    Ok(body)
}

/// Synchronous Server-Sent Events stream from `GET /admin/query?q=...` over a Unix domain socket.
pub struct Subscription {
    body: BodyReader,
    line_buf: Vec<u8>,
    pending_cr: bool,
    id: Option<u64>,
    data: Vec<String>,
    completed: VecDeque<Message>,
    finished: bool,
}

impl Subscription {
    /// Opens an SSE subscription after event `after` (via `Last-Event-ID`), or from the oldest
    /// event retained by the observation store when `after` is `None`.
    ///
    /// # Errors
    ///
    /// Fails when the socket cannot be reached, HTTP framing is invalid, or the daemon refuses
    /// the subscription.
    pub fn open(socket: &Path, sql: &str, after: Option<u64>) -> io::Result<Self> {
        let path = format!("{QUERY_PATH}?{}", form_encode_query(sql));
        let resume = after.map(|id| id.to_string());
        let mut headers = vec![("Accept", "text/event-stream")];
        if let Some(resume) = resume.as_deref() {
            headers.push(("Last-Event-ID", resume));
        }
        let (status, mut body) = send_request(socket, "GET", &path, &headers, &[])?;
        if status != 200 {
            let mut payload = Vec::new();
            let _ = body.read_to_end(&mut payload);
            return Err(io::Error::other(format!(
                "the subscription was responded to HTTP {status}: {}",
                refusal_message(&payload)
            )));
        }
        Ok(Self {
            body,
            line_buf: Vec::new(),
            pending_cr: false,
            id: None,
            data: Vec::new(),
            completed: VecDeque::new(),
            finished: false,
        })
    }

    /// Clones the underlying Unix socket handle so another thread or async wrapper can call
    /// `shutdown(Shutdown::Both)` to cancel a blocked [`Self::next_message`] read cleanly.
    ///
    /// # Errors
    ///
    /// Fails if duplicating the underlying socket descriptor fails.
    pub fn shutdown_handle(&self) -> io::Result<UnixStream> {
        self.body.stream_ref().try_clone()
    }

    /// Reads the next complete SSE message, returning `Ok(None)` once the stream ends cleanly.
    ///
    /// Any unterminated trailing line and buffered `data:` fields present at EOF are flushed as a
    /// final message before returning `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Fails on I/O, chunk framing, or malformed SSE `id:`/`data:` payloads.
    pub fn next_message(&mut self) -> io::Result<Option<Message>> {
        let mut chunk = [0_u8; 4096];
        loop {
            if let Some(message) = self.completed.pop_front() {
                return Ok(Some(message));
            }
            if self.finished {
                return Ok(None);
            }
            let read = match self.body.read(&mut chunk) {
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    self.finished = true;
                    return Err(error);
                }
            };
            if read == 0 {
                self.finished = true;
                self.flush_eof()?;
                return Ok(self.completed.pop_front());
            }
            self.push_bytes(&chunk[..read])?;
        }
    }

    /// Splits incoming bytes on `\r\n`, `\n`, or `\r` per the SSE specification and feeds each
    /// complete line to [`Self::feed_line`].
    fn push_bytes(&mut self, bytes: &[u8]) -> io::Result<()> {
        for &byte in bytes {
            if self.pending_cr {
                self.pending_cr = false;
                if byte == b'\n' {
                    continue;
                }
            }
            match byte {
                b'\r' => {
                    self.pending_cr = true;
                    let line = String::from_utf8_lossy(&self.line_buf).into_owned();
                    self.line_buf.clear();
                    if let Some(message) = self.feed_line(&line)? {
                        self.completed.push_back(message);
                    }
                }
                b'\n' => {
                    let line = String::from_utf8_lossy(&self.line_buf).into_owned();
                    self.line_buf.clear();
                    if let Some(message) = self.feed_line(&line)? {
                        self.completed.push_back(message);
                    }
                }
                other => self.line_buf.push(other),
            }
        }
        Ok(())
    }

    fn flush_eof(&mut self) -> io::Result<()> {
        if !self.line_buf.is_empty() {
            let line = String::from_utf8_lossy(&self.line_buf).into_owned();
            self.line_buf.clear();
            if let Some(message) = self.feed_line(&line)? {
                self.completed.push_back(message);
            }
        }
        if let Some(message) = self.feed_line("")? {
            self.completed.push_back(message);
        }
        Ok(())
    }

    fn feed_line(&mut self, line: &str) -> io::Result<Option<Message>> {
        if line.is_empty() {
            let id = self.id.take();
            let data = std::mem::take(&mut self.data);
            if data.is_empty() {
                return Ok(None);
            }
            let joined = data.join("\n");
            let rows = match serde_json::from_str::<Value>(&joined).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("a subscription message's rows: {error}"),
                )
            })? {
                Value::Array(rows) => rows,
                other => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("a subscription message carried {other}, not an array of rows"),
                    ));
                }
            };
            let id = id.ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "a subscription message without its id",
                )
            })?;
            return Ok(Some(Message { id, rows }));
        }
        if let Some(id) = line.strip_prefix("id:") {
            let parsed = id.trim().parse::<u64>().map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("a subscription message's id: {error}"),
                )
            })?;
            self.id = Some(parsed);
        } else if let Some(data) = line.strip_prefix("data:") {
            self.data
                .push(data.strip_prefix(' ').unwrap_or(data).to_owned());
        }
        Ok(None)
    }
}

/// HTTP/1.1 response body framing decoder supporting `Transfer-Encoding: chunked`,
/// `Content-Length`, and `Connection: close` EOF-delimited replies.
enum BodyReader {
    CloseDelimited(BufReader<UnixStream>),
    Fixed {
        reader: BufReader<UnixStream>,
        remaining: u64,
    },
    Chunked {
        reader: BufReader<UnixStream>,
        remaining: usize,
        need_crlf: bool,
        done: bool,
    },
}

impl BodyReader {
    fn stream_ref(&self) -> &UnixStream {
        match self {
            Self::CloseDelimited(reader)
            | Self::Fixed { reader, .. }
            | Self::Chunked { reader, .. } => reader.get_ref(),
        }
    }
}

impl io::Read for BodyReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match self {
            Self::CloseDelimited(reader) => reader.read(buf),
            Self::Fixed { reader, remaining } => {
                if *remaining == 0 {
                    return Ok(0);
                }
                let limit = usize::try_from(*remaining)
                    .unwrap_or(usize::MAX)
                    .min(buf.len());
                let n = reader.read(&mut buf[..limit])?;
                *remaining = remaining.saturating_sub(n as u64);
                Ok(n)
            }
            Self::Chunked {
                reader,
                remaining,
                need_crlf,
                done,
            } => {
                if *done {
                    return Ok(0);
                }
                loop {
                    if *remaining > 0 {
                        let limit = (*remaining).min(buf.len());
                        let n = reader.read(&mut buf[..limit])?;
                        if n == 0 {
                            return Err(io::Error::new(
                                io::ErrorKind::UnexpectedEof,
                                "truncated chunked HTTP response body",
                            ));
                        }
                        *remaining -= n;
                        if *remaining == 0 {
                            *need_crlf = true;
                        }
                        return Ok(n);
                    }
                    if *need_crlf {
                        let trailing = read_bounded_line(reader)?;
                        if !trailing.is_empty() {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                "missing CRLF after HTTP chunk payload",
                            ));
                        }
                        *need_crlf = false;
                    }
                    let size_line = read_bounded_line(reader)?;
                    let size_hex = size_line
                        .split_once(';')
                        .map_or(size_line.as_str(), |(size, _)| size)
                        .trim();
                    let size = usize::from_str_radix(size_hex, 16).map_err(|error| {
                        io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!("invalid HTTP chunk size {size_hex:?}: {error}"),
                        )
                    })?;
                    if size == 0 {
                        // Drain optional trailer headers terminated by an empty line.
                        for _ in 0..MAX_HEADERS {
                            match read_bounded_line(reader) {
                                Ok(line) if line.is_empty() => break,
                                Ok(_) => continue,
                                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                                Err(error) => return Err(error),
                            }
                        }
                        *done = true;
                        return Ok(0);
                    }
                    *remaining = size;
                }
            }
        }
    }
}

fn send_request(
    socket: &Path,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: &[u8],
) -> io::Result<(u16, BodyReader)> {
    let mut stream = UnixStream::connect(socket).map_err(|error| {
        io::Error::new(
            error.kind(),
            format!("connecting to {}: {error}", socket.display()),
        )
    })?;

    let mut head = format!("{method} {path} HTTP/1.1\r\nHost: admin\r\nConnection: close\r\n");
    for (name, value) in headers {
        head.push_str(name);
        head.push_str(": ");
        head.push_str(value);
        head.push_str("\r\n");
    }
    if !body.is_empty() {
        head.push_str(&format!("Content-Length: {}\r\n", body.len()));
    }
    head.push_str("\r\n");

    stream.write_all(head.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let status_line = read_bounded_line(&mut reader)?;
    let status = parse_status_line(&status_line)?;

    let mut chunked = false;
    let mut content_length: Option<u64> = None;
    for _ in 0..MAX_HEADERS {
        let line = read_bounded_line(&mut reader)?;
        if line.is_empty() {
            let body_reader = if chunked {
                BodyReader::Chunked {
                    reader,
                    remaining: 0,
                    need_crlf: false,
                    done: false,
                }
            } else if let Some(remaining) = content_length {
                BodyReader::Fixed { reader, remaining }
            } else {
                BodyReader::CloseDelimited(reader)
            };
            return Ok((status, body_reader));
        }
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim();
            let value = value.trim();
            if name.eq_ignore_ascii_case("transfer-encoding") {
                if value.to_ascii_lowercase().contains("chunked") {
                    chunked = true;
                }
            } else if name.eq_ignore_ascii_case("content-length") {
                content_length = Some(value.parse::<u64>().map_err(|error| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid Content-Length {value:?}: {error}"),
                    )
                })?);
            }
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "admin HTTP response exceeded header limit",
    ))
}

fn parse_status_line(line: &str) -> io::Result<u16> {
    let mut parts = line.split_whitespace();
    let version = parts.next().unwrap_or_default();
    let code = parts.next().unwrap_or_default();
    if !version.starts_with("HTTP/1.") {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unexpected HTTP status line {line:?}"),
        ));
    }
    code.parse::<u16>().map_err(|error| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid HTTP status code {code:?}: {error}"),
        )
    })
}

fn read_bounded_line(reader: &mut BufReader<UnixStream>) -> io::Result<String> {
    let mut bytes = Vec::new();
    loop {
        let available = match reader.fill_buf() {
            Ok(buf) => buf,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        };
        if available.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF while reading HTTP header line",
            ));
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            if bytes.len() + pos > MAX_LINE_BYTES {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HTTP line exceeded maximum length",
                ));
            }
            bytes.extend_from_slice(&available[..pos]);
            reader.consume(pos + 1);
            if bytes.last() == Some(&b'\r') {
                bytes.pop();
            }
            return String::from_utf8(bytes).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-UTF-8 HTTP header line: {error}"),
                )
            });
        }
        let len = available.len();
        if bytes.len() + len > MAX_LINE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP line exceeded maximum length",
            ));
        }
        bytes.extend_from_slice(available);
        reader.consume(len);
    }
}

#[cfg(test)]
mod tests {
    use std::net::Shutdown;
    use std::os::unix::net::UnixListener;
    use std::sync::mpsc;
    use std::thread;

    use serde::Deserialize;

    use super::*;

    #[test]
    fn form_encode_query_encodes_reserved_and_spaces() {
        assert_eq!(
            form_encode_query("SELECT * FROM events WHERE a = 'x&y'"),
            "q=SELECT+*+FROM+events+WHERE+a+%3D+%27x%26y%27"
        );
    }

    #[test]
    fn query_handles_content_length_chunked_and_refusals() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&path).expect("bind uds");

        let server = thread::spawn(move || {
            // 1. Content-Length JSON array
            let (mut s1, _) = listener.accept().expect("accept 1");
            let mut req = [0_u8; 512];
            let n = s1.read(&mut req).expect("read req 1");
            let req_text = String::from_utf8_lossy(&req[..n]);
            assert!(req_text.starts_with("POST /admin/query HTTP/1.1\r\n"));
            assert!(req_text.contains("q=SELECT+1"));
            let body = br#"[{"n":1},{"n":2}]"#;
            write!(
                s1,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
                body.len()
            )
            .expect("write head 1");
            s1.write_all(body).expect("write body 1");

            // 2. Chunked JSON array
            let (mut s2, _) = listener.accept().expect("accept 2");
            let _ = s2.read(&mut req).expect("read req 2");
            s2.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n[{\"n\":3}\r\n1\r\n]\r\n0\r\n\r\n",
            )
            .expect("write body 2");

            // 3. Structured error refusal
            let (mut s3, _) = listener.accept().expect("accept 3");
            let _ = s3.read(&mut req).expect("read req 3");
            let err_body = br#"{"error":{"message":"bad sql"}}"#;
            write!(
                s3,
                "HTTP/1.1 400 Bad Request\r\nContent-Length: {}\r\n\r\n",
                err_body.len()
            )
            .expect("write head 3");
            s3.write_all(err_body).expect("write body 3");
        });

        let rows = query(&path, "SELECT 1").expect("query 1");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["n"], 1);
        assert_eq!(rows[1]["n"], 2);

        #[derive(Deserialize)]
        struct Row {
            n: u64,
        }
        let typed: Vec<Row> = query_typed(&path, "SELECT 3").expect("query 2");
        assert_eq!(typed.len(), 1);
        assert_eq!(typed[0].n, 3);

        let err = query(&path, "BROKEN").expect_err("query 3 refused");
        assert!(err.to_string().contains("HTTP 400: bad sql"), "{err}");

        server.join().expect("server joined");
    }

    #[test]
    fn subscription_streams_chunked_events_and_flushes_eof_tail() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("admin-sse.sock");
        let listener = UnixListener::bind(&path).expect("bind uds");
        let (tx, rx) = mpsc::channel();

        let server = thread::spawn(move || {
            // 1. Chunked SSE with Last-Event-ID and incremental delivery
            let (mut s1, _) = listener.accept().expect("accept sse 1");
            let mut req = [0_u8; 512];
            let n = s1.read(&mut req).expect("read sse req 1");
            let req_text = String::from_utf8_lossy(&req[..n]);
            assert!(req_text.starts_with("GET /admin/query?q=SELECT+1 HTTP/1.1\r\n"));
            assert!(req_text.contains("Last-Event-ID: 4\r\n"));
            s1.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n",
            )
            .expect("write sse head");
            let ev1 = b"id: 5\ndata: [{\"k\":\"a\"}]\n\n";
            write!(s1, "{:x}\r\n", ev1.len()).expect("chunk len 1");
            s1.write_all(ev1).expect("chunk 1");
            s1.write_all(b"\r\n").expect("chunk end 1");
            s1.flush().expect("flush 1");

            // Wait until client confirms receipt of event 5 while stream stays open.
            rx.recv().expect("client got event 5");
            let ev2 = b"id: 6\ndata: [{\"k\":\ndata: \"b\"}]\n\n";
            write!(s1, "{:x}\r\n", ev2.len()).expect("chunk len 2");
            s1.write_all(ev2).expect("chunk 2");
            s1.write_all(b"\r\n0\r\n\r\n").expect("chunk finish");
            let _ = s1.shutdown(Shutdown::Both);

            // 2. Unterminated trailing event flushed cleanly on EOF
            let (mut s2, _) = listener.accept().expect("accept sse 2");
            let _ = s2.read(&mut req).expect("read sse req 2");
            s2.write_all(
                b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nid: 7\ndata: [{\"msg\":\"tail\"}]",
            )
            .expect("write tail sse");
            let _ = s2.shutdown(Shutdown::Both);
        });

        let mut sub = Subscription::open(&path, "SELECT 1", Some(4)).expect("open sse 1");
        let first = sub.next_message().expect("ev 5").expect("some ev 5");
        assert_eq!(first.id, 5);
        assert_eq!(first.rows[0]["k"], "a");
        tx.send(()).expect("signal server");

        let second = sub.next_message().expect("ev 6").expect("some ev 6");
        assert_eq!(second.id, 6);
        assert_eq!(second.rows[0]["k"], "b");
        assert!(sub.next_message().expect("eof 1").is_none());

        let mut sub2 = Subscription::open(&path, "SELECT 1", None).expect("open sse 2");
        let tail = sub2.next_message().expect("ev 7").expect("flushed tail");
        assert_eq!(tail.id, 7);
        assert_eq!(tail.rows[0]["msg"], "tail");
        assert!(sub2.next_message().expect("eof 2").is_none());

        server.join().expect("server joined");
    }
}
