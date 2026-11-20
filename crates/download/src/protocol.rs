//! JSON-line subprocess IPC protocol for `uniserve-download`.

use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};
use crate::fetch::{FetchPolicy, fetch_url};
use crate::hub::{Hub, HubAsset, HubSettings};

/// One request sent over stdin to `uniserve-download`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Request {
    /// Health check verifying the child process is alive.
    Ping,
    /// Resolves a Hugging Face Hub asset and fetches selected files (or all files when `files` is
    /// `None`).
    ResolveHub {
        asset: String,
        #[serde(default)]
        files: Option<Vec<String>>,
        #[serde(default)]
        settings: Option<HubSettings>,
    },
    /// Fetches an HTTP/HTTPS URL with SSRF checking and size cap.
    FetchUrl {
        url: String,
        #[serde(default)]
        allow_private: bool,
        #[serde(default = "default_max_bytes")]
        max_bytes: usize,
        #[serde(default = "default_timeout_ms")]
        timeout_ms: u64,
    },
}

fn default_max_bytes() -> usize {
    64 * 1024 * 1024
}

fn default_timeout_ms() -> u64 {
    30_000
}

/// One response written over stdout by `uniserve-download`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum Response {
    Pong,
    Snapshot {
        directory: PathBuf,
        files: Vec<String>,
    },
    Bytes {
        content_type: Option<String>,
        data_base64: String,
    },
    Error {
        message: String,
    },
}

/// Dispatches one protocol request inside the `uniserve-download` child process.
pub async fn dispatch(request: Request) -> Response {
    match dispatch_inner(request).await {
        Ok(response) => response,
        Err(error) => Response::Error {
            message: error.to_string(),
        },
    }
}

async fn dispatch_inner(request: Request) -> Result<Response> {
    match request {
        Request::Ping => Ok(Response::Pong),
        Request::ResolveHub {
            asset,
            files,
            settings,
        } => {
            let asset = HubAsset::parse(&asset)?;
            let hub = match settings {
                Some(settings) => Hub::new(settings)?,
                None => Hub::from_env()?,
            };
            let snapshot = hub.snapshot(&asset).await?;
            match &files {
                Some(selected) => {
                    snapshot
                        .fetch(|file| selected.iter().any(|name| name == file))
                        .await?;
                }
                None => {
                    snapshot.fetch(|_| true).await?;
                }
            }
            Ok(Response::Snapshot {
                directory: snapshot.directory().to_path_buf(),
                files: snapshot.files().to_vec(),
            })
        }
        Request::FetchUrl {
            url,
            allow_private,
            max_bytes,
            timeout_ms,
        } => {
            let fetched = fetch_url(
                &url,
                FetchPolicy {
                    allow_private,
                    max_bytes,
                    timeout: Duration::from_millis(timeout_ms.max(1)),
                },
            )
            .await?;
            Ok(Response::Bytes {
                content_type: fetched.content_type,
                data_base64: STANDARD.encode(&fetched.bytes),
            })
        }
    }
}

/// Synchronous handle to a spawned `uniserve-download` child process.
pub struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Client {
    /// Spawns `executable` (`uniserve-download`) with stdin/stdout JSON-line pipes.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] if the child process cannot be spawned.
    pub fn spawn(executable: &Path) -> Result<Self> {
        let mut child = Command::new(executable)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .map_err(|error| Error::Protocol(format!("spawning {}: {error}", executable.display())))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| Error::Protocol("download child stdin unavailable".to_owned()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| Error::Protocol("download child stdout unavailable".to_owned()))?;
        Ok(Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
        })
    }

    /// Sends one [`Request`] and waits for its [`Response`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Protocol`] on serialization, I/O, or EOF failure.
    pub fn call(&mut self, request: &Request) -> Result<Response> {
        let mut line = serde_json::to_string(request)
            .map_err(|error| Error::Protocol(format!("encoding request: {error}")))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .and_then(|()| self.stdin.flush())
            .map_err(|error| Error::Protocol(format!("writing request: {error}")))?;

        let mut reply = String::new();
        let read = self
            .stdout
            .read_line(&mut reply)
            .map_err(|error| Error::Protocol(format!("reading response: {error}")))?;
        if read == 0 {
            return Err(Error::Protocol(
                "download child closed stdout before responding".to_owned(),
            ));
        }
        serde_json::from_str(&reply)
            .map_err(|error| Error::Protocol(format!("decoding response: {error}")))
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn dispatch_handles_ping_and_rejects_invalid_requests() {
        assert_eq!(dispatch(Request::Ping).await, Response::Pong);
        let resp = dispatch(Request::ResolveHub {
            asset: "bad/../asset".to_owned(),
            files: None,
            settings: None,
        })
        .await;
        assert!(matches!(resp, Response::Error { .. }));

        let resp = dispatch(Request::FetchUrl {
            url: "http://127.0.0.1:9/x".to_owned(),
            allow_private: false,
            max_bytes: 1024,
            timeout_ms: 1000,
        })
        .await;
        assert!(matches!(resp, Response::Error { .. }));
    }
}
