//! A deployment's admin API, an HTTP/1.1 server on a Unix socket: the harness
//! reads the deployment's events and buckets through `/admin/query`
//! (`docs/admin.md`) and its counter totals from the store's exposition at
//! `/metrics` (`telemetry::totals`); it changes the deployment by running its
//! command again (`load`).
//!
//! All Unix-socket HTTP/1.1 framing, form-encoding, chunked decoding, refusal
//! extraction, and SSE event parsing live in [`service::admin`]; this module
//! provides thin async wrappers for the Tokio runtime.

use std::net::Shutdown;
use std::os::unix::net::UnixStream;
use std::path::Path;

use anyhow::Result;
use serde_json::Value;

pub use service::admin::Message;

/// The rows of one SQL statement over the deployment's observation store,
/// each a JSON object by column name (`POST /admin/query`, the statement
/// form-encoded as `q`).
///
/// # Errors
///
/// When the socket does not respond, the statement is refused (with the
/// store's reason) or the response is no JSON array.
pub async fn query(socket: &Path, sql: &str) -> Result<Vec<Value>> {
    let socket = socket.to_path_buf();
    let sql = sql.to_owned();
    tokio::task::spawn_blocking(move || service::admin::query(&socket, &sql))
        .await?
        .map_err(Into::into)
}

/// A statement over every `events` row appended to the store, as a stream of
/// server-sent events (`GET /admin/query` with `Accept: text/event-stream`).
pub struct Subscription {
    messages: tokio::sync::mpsc::Receiver<std::io::Result<Message>>,
    shutdown: UnixStream,
}

impl Drop for Subscription {
    fn drop(&mut self) {
        // Shutting down the duplicated socket immediately unblocks the
        // background blocking reader thread so no stream lingers after drop.
        let _ = self.shutdown.shutdown(Shutdown::Both);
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
        let socket = socket.to_path_buf();
        let sql = sql.to_owned();
        let (mut inner, shutdown) = tokio::task::spawn_blocking(move || {
            let sub = service::admin::Subscription::open(&socket, &sql, after)?;
            let shutdown = sub.shutdown_handle()?;
            Ok::<_, std::io::Error>((sub, shutdown))
        })
        .await??;

        let (tx, messages) = tokio::sync::mpsc::channel(64);
        tokio::task::spawn_blocking(move || {
            loop {
                match inner.next_message() {
                    Ok(Some(message)) => {
                        if tx.blocking_send(Ok(message)).is_err() {
                            break;
                        }
                    }
                    Ok(None) => break,
                    Err(error) => {
                        let _ = tx.blocking_send(Err(error));
                        break;
                    }
                }
            }
        });

        Ok(Self { messages, shutdown })
    }

    /// The next message; `None` once the stream ended.
    ///
    /// # Errors
    ///
    /// When the stream breaks or a message's data is no array of rows.
    pub async fn next(&mut self) -> Result<Option<Message>> {
        match self.messages.recv().await {
            Some(Ok(message)) => Ok(Some(message)),
            Some(Err(error)) => Err(error.into()),
            None => Ok(None),
        }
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
