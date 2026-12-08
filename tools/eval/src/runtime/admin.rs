//! A deployment's admin API, an HTTP/1.1 server on a Unix socket: the harness
//! reads the deployment's events and buckets through `/admin/query`
//! (`docs/admin.md`) and its counter totals from the store's exposition at
//! `/metrics` (`telemetry::totals`); it changes the deployment by running its
//! command again (`load`).
//!
//! The observation store has two tables, `stats` (one metric value per time
//! bucket) and `events` (one row per thing that happened); a statement is
//! DataFusion SQL over them. Its rows arrive as a JSON array of objects, a map
//! column rendered as an object. A subscription streams a statement over every
//! `events` row appended to the store as server-sent events, each message the
//! statement's rows over the events appended since the previous one.

use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::rt::TokioIo;
use serde_json::Value;

/// The route of the observation store's queries.
const QUERY: &str = "/admin/query";

/// What responded to a request: its status and its whole body.
struct Response {
    status: u16,
    body: Bytes,
}

impl Response {
    /// The body as text, invalid UTF-8 replaced.
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Opens an HTTP/1.1 connection on `socket` and sends one request with the
/// given headers and body; the response's body and connection driver are left
/// to the caller so connection errors are observed instead of detached.
async fn send(
    socket: &Path,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Vec<u8>,
) -> Result<(
    hyper::Response<hyper::body::Incoming>,
    tokio::task::JoinHandle<Result<(), hyper::Error>>,
)> {
    let stream = tokio::net::UnixStream::connect(socket)
        .await
        .with_context(|| format!("connecting to {}", socket.display()))?;
    let (mut sender, connection) =
        hyper::client::conn::http1::handshake(TokioIo::new(stream)).await?;
    // Driven in the background while the response body streams; awaited once
    // the body finishes so driver failures surface to the caller.
    let driver = tokio::spawn(connection);
    let mut builder = hyper::Request::builder()
        .method(method)
        .uri(path)
        .header(hyper::header::HOST, "admin");
    for (name, value) in headers {
        builder = builder.header(*name, *value);
    }
    let response = sender
        .send_request(builder.body(Full::new(Bytes::from(body)))?)
        .await;
    // Dropping `sender` signals hyper's HTTP/1.1 driver to finish once this
    // response body ends.
    drop(sender);
    match response {
        Ok(response) => Ok((response, driver)),
        Err(error) => {
            if let Ok(Err(driver_error)) = driver.await {
                return Err(anyhow::Error::new(driver_error)
                    .context(format!("sending {method} {path} ({error})")));
            }
            Err(error.into())
        }
    }
}

/// One request whose whole body is read.
async fn exchange(
    socket: &Path,
    method: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Vec<u8>,
) -> Result<Response> {
    let (response, driver) = send(socket, method, path, headers, body).await?;
    let status = response.status().as_u16();
    let collected = response.into_body().collect().await;
    match (collected, driver.await) {
        (Ok(body), Ok(Ok(()))) => Ok(Response {
            status,
            body: body.to_bytes(),
        }),
        (Ok(_), Ok(Err(driver_error))) => {
            Err(anyhow::Error::new(driver_error).context("admin connection driver failed"))
        }
        (Ok(_), Err(join_error)) => Err(anyhow::Error::new(join_error)),
        (Err(body_error), Ok(Err(driver_error))) => Err(anyhow::Error::new(driver_error)
            .context(format!("reading admin response body ({body_error})"))),
        (Err(body_error), _) => Err(body_error.into()),
    }
}

/// The message of an admin error body (`{"error": {"message": ...}}`), else
/// the body as it reads.
fn refusal(response: &Response) -> String {
    serde_json::from_slice::<Value>(&response.body)
        .ok()
        .and_then(|body| body["error"]["message"].as_str().map(str::to_owned))
        .unwrap_or_else(|| response.text())
}

/// The rows of one SQL statement over the deployment's observation store,
/// each a JSON object by column name (`POST /admin/query`, the statement
/// form-encoded as `q`).
///
/// # Errors
///
/// When the socket does not respond, the statement is refused (with the
/// store's reason) or the response is no JSON array.
pub async fn query(socket: &Path, sql: &str) -> Result<Vec<Value>> {
    let form = serde_urlencoded::to_string([("q", sql)])?;
    let response = exchange(
        socket,
        "POST",
        QUERY,
        &[(
            hyper::header::CONTENT_TYPE.as_str(),
            "application/x-www-form-urlencoded",
        )],
        form.into_bytes(),
    )
    .await?;
    ensure!(
        response.status == 200,
        "the query was responded to HTTP {}: {}",
        response.status,
        refusal(&response)
    );
    match serde_json::from_slice(&response.body).context("the query's rows")? {
        Value::Array(rows) => Ok(rows),
        other => bail!("the query responded {other}, not an array of rows"),
    }
}

/// One message of a subscription: the id of the last event it covers and the
/// statement's rows over the events it covers.
#[derive(Debug, Clone)]
pub struct Message {
    pub id: u64,
    pub rows: Vec<Value>,
}

/// A statement over every `events` row appended to the store, as a stream of
/// server-sent events (`GET /admin/query` with `Accept: text/event-stream`).
pub struct Subscription {
    body: hyper::body::Incoming,
    driver: Option<tokio::task::JoinHandle<Result<(), hyper::Error>>>,
    lines: crate::transport::sse::Lines,
    /// The fields of the message being read: its `id:` and its `data:` lines.
    id: Option<u64>,
    data: Vec<String>,
    /// Messages a chunk completed that the caller has not taken yet.
    completed: std::collections::VecDeque<Message>,
    /// Whether the underlying HTTP body has reached EOF and been flushed.
    finished: bool,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        if let Some(driver) = self.driver.take() {
            driver.abort();
        }
    }
}

impl Subscription {
    /// Opens the stream after event `after` (the id of the last message read
    /// before a reconnection), or from the oldest event the store keeps.
    ///
    /// # Errors
    ///
    /// When the socket does not respond or the statement is refused.
    pub async fn open(socket: &Path, sql: &str, after: Option<u64>) -> Result<Self> {
        let path = format!("{QUERY}?{}", serde_urlencoded::to_string([("q", sql)])?);
        let resume = after.map(|after| after.to_string());
        let mut headers = vec![(hyper::header::ACCEPT.as_str(), "text/event-stream")];
        if let Some(resume) = &resume {
            headers.push(("last-event-id", resume.as_str()));
        }
        let (response, driver) = send(socket, "GET", &path, &headers, Vec::new()).await?;
        let status = response.status().as_u16();
        if status != 200 {
            let body = response.into_body().collect().await?.to_bytes();
            let _ = driver.await;
            let response = Response { status, body };
            bail!(
                "the subscription was responded to HTTP {status}: {}",
                refusal(&response)
            );
        }
        Ok(Self {
            body: response.into_body(),
            driver: Some(driver),
            lines: crate::transport::sse::Lines::default(),
            id: None,
            data: Vec::new(),
            completed: std::collections::VecDeque::new(),
            finished: false,
        })
    }

    /// The next message; `None` once the stream ended.
    ///
    /// # Errors
    ///
    /// When the stream breaks, the connection driver fails, or a message's
    /// data is no array of rows.
    pub async fn next(&mut self) -> Result<Option<Message>> {
        loop {
            if let Some(message) = self.completed.pop_front() {
                return Ok(Some(message));
            }
            if self.finished {
                self.finish_driver().await?;
                return Ok(None);
            }
            let Some(frame) = self.body.frame().await else {
                self.finished = true;
                // Flush any unterminated trailing line and buffered event before EOF.
                if let Some(line) = self.lines.finish()
                    && let Some(message) = self.feed(&line)?
                {
                    self.completed.push_back(message);
                }
                if let Some(message) = self.feed("")? {
                    self.completed.push_back(message);
                }
                if let Some(message) = self.completed.pop_front() {
                    return Ok(Some(message));
                }
                self.finish_driver().await?;
                return Ok(None);
            };
            let frame = match frame {
                Ok(frame) => frame,
                Err(error) => {
                    self.finished = true;
                    if let Err(driver_error) = self.finish_driver().await {
                        return Err(
                            driver_error.context(format!("reading subscription frame ({error})"))
                        );
                    }
                    return Err(error.into());
                }
            };
            let Ok(chunk) = frame.into_data() else {
                continue;
            };
            for line in self.lines.push(&chunk) {
                if let Some(message) = self.feed(&line)? {
                    self.completed.push_back(message);
                }
            }
        }
    }

    /// Awaits the HTTP/1.1 connection driver once the body ends so transport
    /// errors are surfaced instead of dropped.
    async fn finish_driver(&mut self) -> Result<()> {
        let Some(driver) = self.driver.take() else {
            return Ok(());
        };
        match driver.await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => {
                Err(anyhow::Error::new(error).context("admin subscription connection failed"))
            }
            Err(error) => Err(anyhow::Error::new(error)),
        }
    }

    /// Consumes one line; a blank line completes the message whose fields
    /// preceded it.
    fn feed(&mut self, line: &str) -> Result<Option<Message>> {
        if line.is_empty() {
            let id = self.id.take();
            let data = std::mem::take(&mut self.data);
            if data.is_empty() {
                return Ok(None);
            }
            let rows = match serde_json::from_str(&data.join("\n"))
                .context("a subscription message's rows")?
            {
                Value::Array(rows) => rows,
                other => bail!("a subscription message carried {other}, not an array of rows"),
            };
            let id = id.context("a subscription message without its id")?;
            return Ok(Some(Message { id, rows }));
        }
        if let Some(id) = line.strip_prefix("id:") {
            self.id = Some(id.trim().parse().context("a subscription message's id")?);
        } else if let Some(data) = line.strip_prefix("data:") {
            self.data
                .push(data.strip_prefix(' ').unwrap_or(data).to_owned());
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};

    use super::*;

    #[tokio::test]
    async fn subscription_flushes_trailing_event_on_eof() {
        let dir = tempfile::tempdir().unwrap();
        let socket_path = dir.path().join("admin.sock");
        let listener = tokio::net::UnixListener::bind(&socket_path).unwrap();

        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut req = [0u8; 1024];
            let _ = stream.read(&mut req).await.unwrap();
            // Send an SSE event with NO trailing blank line and NO trailing newline,
            // then close the connection cleanly (EOF).
            let response = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream\r\n",
                "Connection: close\r\n",
                "\r\n",
                "id: 7\n",
                "data: [{\"kind\":\"log\",\"msg\":\"tail\"}]"
            );
            stream.write_all(response.as_bytes()).await.unwrap();
            stream.shutdown().await.unwrap();
        });

        let mut sub = Subscription::open(&socket_path, "SELECT 1", None)
            .await
            .unwrap();
        let msg = sub
            .next()
            .await
            .unwrap()
            .expect("trailing SSE event must be flushed on EOF");
        assert_eq!(msg.id, 7);
        assert_eq!(msg.rows.len(), 1);
        assert_eq!(msg.rows[0]["msg"], "tail");
        assert!(sub.next().await.unwrap().is_none());
        server.await.unwrap();
    }
}
