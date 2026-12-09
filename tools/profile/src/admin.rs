//! A deployment's admin API as `hlse-profile` reads it: SQL statements
//! over the observation store's tables through `/admin/query` (`docs/admin.md`).

use std::path::PathBuf;

use anyhow::{Context, Result, anyhow};
use serde::de::DeserializeOwned;

/// Transport used by [`Admin`] to reach `/admin/query`.
///
/// Unix domain sockets delegate directly to [`service::admin::query_typed`] without
/// building an HTTP client or Tokio runtime; TCP HTTP base URLs retain a reused
/// `reqwest` client and single-threaded runtime.
enum Transport {
    Unix(PathBuf),
    Http {
        /// The URL prefix of the routes (without a trailing slash).
        url: String,
        http: reqwest::Client,
        /// Reused single-threaded runtime so repeated queries do not pay runtime
        /// setup and teardown on every call.
        runtime: tokio::runtime::Runtime,
    },
}

/// One daemon's admin API, reached at the address its readiness record states.
pub struct Admin {
    /// The address as the operator stated it, which names the daemon in errors.
    address: String,
    transport: Transport,
}

impl Admin {
    /// The daemon at `address`: `unix:<path>` for its admin socket, else a base
    /// URL.
    ///
    /// # Errors
    ///
    /// When an HTTP client or its runtime cannot be built for a non-Unix URL.
    pub fn new(address: &str) -> Result<Self> {
        let transport = match address.strip_prefix("unix:") {
            Some(path) => Transport::Unix(PathBuf::from(path)),
            None => {
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .context("starting the HTTP client's runtime")?;
                let http = reqwest::Client::builder()
                    .build()
                    .context("building the HTTP client")?;
                Transport::Http {
                    url: address.trim_end_matches('/').to_owned(),
                    http,
                    runtime,
                }
            }
        };
        Ok(Self {
            address: address.to_owned(),
            transport,
        })
    }

    /// The rows `sql` selects, each read as `T` from the JSON object the
    /// daemon renders it as (a map column is an object of strings).
    ///
    /// The statement travels as the form body of `POST /admin/query`, so its
    /// length is bounded by the daemon's request body limit, not a URL's.
    /// The call blocks the calling thread until the whole response is read.
    ///
    /// # Errors
    ///
    /// When the daemon cannot be reached, refuses the statement (its error
    /// message is in the error), or responds with rows that are not `T`.
    pub fn query<T: DeserializeOwned>(&self, sql: &str) -> Result<Vec<T>> {
        match &self.transport {
            Transport::Unix(socket) => service::admin::query_typed(socket, sql)
                .with_context(|| format!("querying {}/admin/query", self.address)),
            Transport::Http { url, http, runtime } => {
                let (status, body) = runtime
                    .block_on(async {
                        let response = http
                            .post(format!("{url}/admin/query"))
                            .form(&[("q", sql)])
                            .send()
                            .await?;
                        let status = response.status();
                        Ok::<_, reqwest::Error>((status, response.bytes().await?))
                    })
                    .with_context(|| format!("reaching {}", self.address))?;

                if !status.is_success() {
                    // A refusal is `{"error": {"message": ...}}`; anything else is
                    // shown as the daemon sent it.
                    let message = serde_json::from_slice::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|refusal| refusal["error"]["message"].as_str().map(str::to_owned))
                        .unwrap_or_else(|| String::from_utf8_lossy(&body).into_owned());
                    return Err(anyhow!(
                        "{}/admin/query responded {status}: {message}",
                        self.address
                    ));
                }

                serde_json::from_slice(&body)
                    .with_context(|| format!("reading the rows of {}/admin/query", self.address))
            }
        }
    }
}
