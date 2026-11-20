//! Engine-hosted WebAssembly protocol [`Handler`](uniserve::handler::Handler) runtime (`specs/core.md` C6).
//!
//! The daemon never executes package code (`wasmtime` is absent from `daemon`). Instead, the
//! daemon accepts OS sockets, buffers raw bytes in shared memory (`Connections` + `ShmBuffer`),
//! and forwards unread bytes to the engine's [`HandlerHost`], which runs `uniserve-builtins`
//! (`packages/http-api`, `packages/openai`, `packages/sql-query`, `packages/telemetry`,
//! `packages/dynamo`) layered under any deployment-supplied protocol package through the single
//! wasm32 [`registry::Registry`].
//!
//! When a deployment's handler traps or faults after commit, [`HandlerHost`] calls
//! `Registry::unregister("Handler", key)` so `uniserve-builtins` takes over immediately without
//! dropping the open connection or losing buffered bytes (`specs/core.md` §4.3).

use std::sync::{Arc, Mutex};

use registry::{Access, Budget, Error as RegistryError, Module, Objects, Registry};
use service::lock;
use uniserve::handler::Output;
use uniserve::objects::{HandlerHostObject, ObservationObject};
use uniserve::request::{Action, Request};

/// Interface name of byte-stream protocol handlers.
const INTERFACE: &str = "Handler";

/// Method indices of `#[interface] pub trait Handler` (`uniserve::handler`).
const ACCEPT: u32 = 0;
const RESPOND: u32 = 1;

/// Shared metadata served to wasm `Handler` packages via `HandlerHostObject` and
/// `ObservationObject`.
#[derive(Clone, Debug, Default)]
pub struct HandlerContext {
    pub models: Vec<String>,
    pub capabilities: Vec<u8>,
    pub stats_json: Vec<u8>,
    pub events_json: Vec<u8>,
}

#[derive(Clone)]
struct SharedContext(Arc<Mutex<HandlerContext>>);

impl HandlerHostObject for SharedContext {
    fn models(&self) -> Vec<String> {
        lock(&self.0).models.clone()
    }

    fn capabilities(&self) -> Vec<u8> {
        lock(&self.0).capabilities.clone()
    }
}

impl ObservationObject for SharedContext {
    fn stats_snapshot(&self, _names: &[String]) -> uniserve::Result<Vec<u8>> {
        let data = lock(&self.0).stats_json.clone();
        if data.is_empty() {
            Ok(b"[]".to_vec())
        } else {
            Ok(data)
        }
    }

    fn events_snapshot(
        &self,
        _kinds: &[String],
        _after_id: u64,
        _limit: u32,
    ) -> uniserve::Result<Vec<u8>> {
        let data = lock(&self.0).events_json.clone();
        if data.is_empty() {
            Ok(b"[]".to_vec())
        } else {
            Ok(data)
        }
    }
}

/// Outcome of passing raw connection bytes through [`HandlerHost::accept`].
#[derive(Debug)]
pub enum AcceptedFrame {
    /// Incomplete wire frame; keep buffering inbound bytes.
    NeedMore,
    /// Immediate wire reply (e.g., `/health`, `/version`, `/v1/models`, `/metrics`, `/admin/query`,
    /// or a 4xx/401/404 response).
    Reply { consumed: usize, bytes: Vec<u8> },
    /// Complete compute request parsed from `bytes[..consumed]`; caller runs inference and passes
    /// emitted [`Output`]s to [`HandlerHost::respond`] using `key`.
    Compute {
        consumed: usize,
        key: String,
        request: Request,
    },
}

/// Extracts the normalized request path from an HTTP/1.x request line (`METHOD /path?q HTTP/1.1\r\n`)
/// when the first line is complete. Returns `None` if `\r\n` has not arrived yet or `bytes` does
/// not begin with an HTTP request line whose target starts with `/`.
fn extract_http_path(bytes: &[u8]) -> Option<&str> {
    let line_end = bytes.windows(2).position(|window| window == b"\r\n")?;
    let line = std::str::from_utf8(&bytes[..line_end]).ok()?;
    let mut parts = line.split_whitespace();
    let _method = parts.next()?;
    let target = parts.next()?;
    let version = parts.next()?;
    if !version.starts_with("HTTP/") || !target.starts_with('/') {
        return None;
    }
    let path = target.split_once('?').map_or(target, |(path, _)| path);
    (!path.is_empty()).then_some(path)
}

/// Engine-hosted wasm protocol handler registry.
pub struct HandlerHost {
    registry: Registry,
    context: Arc<Mutex<HandlerContext>>,
    key: String,
    unregistered: usize,
}

impl HandlerHost {
    /// Opens a handler host serving `key` (typically `"/"` for HTTP/1.1) over `uniserve-builtins`
    /// and an optional deployment `module`.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if `uniserve-builtins` or `module` fails to instantiate.
    pub fn new(
        module: Option<&Module>,
        key: impl Into<String>,
        context: HandlerContext,
    ) -> registry::Result<Self> {
        let shared = Arc::new(Mutex::new(context));
        let mut objects = Objects::new();
        objects.register_service::<dyn HandlerHostObject>(
            Box::new(SharedContext(Arc::clone(&shared))),
            Access::Read,
        );
        objects.register_service::<dyn ObservationObject>(
            Box::new(SharedContext(Arc::clone(&shared))),
            Access::Read,
        );
        let registry = Registry::with_builtins(module, objects, Budget::MODEL)?;
        Ok(Self {
            registry,
            context: shared,
            key: key.into(),
            unregistered: 0,
        })
    }

    /// Updates the served models, capabilities, or observation snapshots visible to handlers.
    pub fn set_context(&self, context: HandlerContext) {
        *lock(&self.context) = context;
    }

    /// Number of times a faulting deployment handler was unregistered back to `uniserve-builtins`.
    pub fn unregistered_count(&self) -> usize {
        self.unregistered
    }

    /// Resolves which registered `Handler` key handles `bytes`: if `bytes` begins with a complete
    /// HTTP request line whose path is covered by a registered handler (e.g. a deployment override
    /// at `/v1/echo` or `/v1/chat/completions`, or a built-in route such as `/v1/models`,
    /// `/v1/videos*`, `/metrics`, `/admin/query`), dispatches to that path; otherwise falls back
    /// to `self.key` (typically `"/"`, where `http-api` serves `/health`, `/version`, and 404s).
    fn resolve_key(&self, bytes: &[u8]) -> String {
        if let Some(path) = extract_http_path(bytes)
            && self.registry.resolves(INTERFACE, path)
        {
            return path.to_owned();
        }
        self.key.clone()
    }

    /// Feeds unread connection `bytes` into `Handler::accept` at the resolved handler key.
    ///
    /// If a deployment override traps or faults, it is unregistered so the underlying built-in
    /// handler processes the same buffered bytes without failing the connection.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the underlying handler itself refuses the frame or fails.
    pub fn accept(&mut self, bytes: &[u8]) -> registry::Result<AcceptedFrame> {
        let key = self.resolve_key(bytes);
        let result = self.call_accept(&key, bytes);
        let accepted = match result {
            Ok(ok) => ok,
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self.registry.resolves_in_deployment(INTERFACE, &key) =>
            {
                if self.registry.unregister(INTERFACE, &key) {
                    self.unregistered += 1;
                    self.call_accept(&key, bytes)?
                } else {
                    return Err(err);
                }
            }
            Err(err) => return Err(err),
        };

        let Some((consumed, request)) = accepted else {
            return Ok(AcceptedFrame::NeedMore);
        };
        if let Some(Action::Reply(reply)) = request.action() {
            return Ok(AcceptedFrame::Reply {
                consumed,
                bytes: reply.clone(),
            });
        }
        Ok(AcceptedFrame::Compute {
            consumed,
            key,
            request,
        })
    }

    /// Formats `outputs` for `request` into outbound wire bytes via `Handler::respond` at `key`.
    ///
    /// # Errors
    ///
    /// Returns [`RegistryError`] if the handler traps without a fallback registration.
    pub fn respond(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Vec<u8>> {
        let result = self.call_respond(key, request, outputs);
        match result {
            Ok(bytes) => Ok(bytes),
            Err(err @ (RegistryError::Fault(_) | RegistryError::Ended(_)))
                if self.registry.resolves_in_deployment(INTERFACE, key) =>
            {
                if self.registry.unregister(INTERFACE, key) {
                    self.unregistered += 1;
                    self.call_respond(key, request, outputs)
                } else {
                    Err(err)
                }
            }
            Err(err) => Err(err),
        }
    }

    fn call_accept(&mut self, key: &str, bytes: &[u8]) -> registry::Result<Option<(usize, Request)>> {
        self.registry
            .call(INTERFACE, key, ACCEPT, &(bytes.to_vec(),))
    }

    fn call_respond(
        &mut self,
        key: &str,
        request: &Request,
        outputs: &[Output],
    ) -> registry::Result<Vec<u8>> {
        self.registry
            .call(INTERFACE, key, RESPOND, &(request, outputs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_http_path_strips_query_and_handles_incomplete_lines() {
        assert_eq!(
            extract_http_path(b"POST /v1/echo?x=1&y=2 HTTP/1.1\r\nHost: local\r\n\r\n"),
            Some("/v1/echo")
        );
        assert_eq!(
            extract_http_path(b"GET /admin/query?q=SELECT%201 HTTP/1.1\r\n\r\n"),
            Some("/admin/query")
        );
        assert_eq!(
            extract_http_path(b"GET /health HTTP/1.1\r\n"),
            Some("/health")
        );
        // Incomplete request line (no CRLF yet) falls back cleanly.
        assert_eq!(extract_http_path(b"POST /v1/echo HTTP/1.1"), None);
        // Non-HTTP wire payloads fall back cleanly.
        assert_eq!(extract_http_path(b"\x00\x01\x02\r\n"), None);
        assert_eq!(extract_http_path(b"PING foo BAR\r\n"), None);
    }

    #[test]
    fn handler_host_dispatches_builtin_routes_by_path_with_root_fallback() {
        let mut host = HandlerHost::new(
            None,
            "/",
            HandlerContext {
                models: vec!["qwen3-test".to_owned()],
                capabilities: br#"{"video":{},"video_jobs":{}}"#.to_vec(),
                stats_json: br#"[]"#.to_vec(),
                events_json: br#"[]"#.to_vec(),
            },
        )
        .expect("instantiate HandlerHost");

        // Paths covered directly in `uniserve-builtins` resolve to their exact path key.
        assert_eq!(
            host.resolve_key(b"POST /v1/chat/completions HTTP/1.1\r\n\r\n"),
            "/v1/chat/completions"
        );
        assert_eq!(
            host.resolve_key(b"GET /v1/models HTTP/1.1\r\n\r\n"),
            "/v1/models"
        );
        assert_eq!(
            host.resolve_key(b"POST /v1/videos/sync HTTP/1.1\r\n\r\n"),
            "/v1/videos/sync"
        );
        assert_eq!(
            host.resolve_key(b"GET /v1/capabilities HTTP/1.1\r\n\r\n"),
            "/v1/capabilities"
        );
        assert_eq!(
            host.resolve_key(b"GET /metrics HTTP/1.1\r\n\r\n"),
            "/metrics"
        );
        assert_eq!(
            host.resolve_key(b"GET /admin/query?q=SHOW%20TABLES HTTP/1.1\r\n\r\n"),
            "/admin/query"
        );

        // Paths served by root `http-api` (`/health`, `/version`, unknown 404) fall back to `/`.
        assert_eq!(host.resolve_key(b"GET /health HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /version HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /v1/unknown HTTP/1.1\r\n\r\n"), "/");
        assert_eq!(host.resolve_key(b"GET /hea"), "/");

        // Verify live responses for root fallback and direct paths.
        match host
            .accept(b"GET /version HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
                assert!(text.contains("\"version\""), "{text}");
            }
            other => panic!("expected /version reply, got {other:?}"),
        }

        match host
            .accept(b"GET /v1/unknown HTTP/1.1\r\nHost: local\r\n\r\n")
            .unwrap()
        {
            AcceptedFrame::Reply { bytes, .. } => {
                let text = String::from_utf8_lossy(&bytes);
                assert!(text.starts_with("HTTP/1.1 404 Not Found\r\n"), "{text}");
            }
            other => panic!("expected 404 reply, got {other:?}"),
        }

        let body = br#"{"model":"qwen3-test","messages":[{"role":"user","content":"hi"}]}"#;
        let chat_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            std::str::from_utf8(body).unwrap()
        );
        match host.accept(chat_req.as_bytes()).unwrap() {
            AcceptedFrame::Compute { key, consumed, .. } => {
                assert_eq!(key, "/v1/chat/completions");
                assert_eq!(consumed, chat_req.len());
            }
            other => panic!("expected Compute frame, got {other:?}"),
        }
    }
}
