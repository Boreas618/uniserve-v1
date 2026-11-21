//! Byte-stream HTTP/1.1 API package.
//!
//! Replaces `crates/daemon/src/http/` (`axum`, `hyper`, `tower`, `httparse`) with a pure-Rust
//! wasm32 [`Handler`](uniserve::handler::Handler) over raw connection bytes:
//! - `GET /health`
//! - `GET /version`
//! - `GET /metrics` -> [`telemetry::Prometheus`]
//! - `GET|POST /admin/query` -> [`sql_query::SqlQuery`]
//! - `POST /v1/chat/completions` -> [`openai::ChatCompletions`]
//! - `GET /v1/models` -> [`openai::Models`]
//! - `/v1/videos*` -> [`openai::Videos`]
//! - `GET /v1/capabilities` -> [`openai::Capabilities`]

use openai::{Capabilities, ChatCompletions, Models, Videos};
use serde_json::json;
use sql_query::SqlQuery;
use telemetry::Prometheus;
use uniserve::handler::{Failure, Handler, Output, http};
use uniserve::request::{Action, Request};

/// Extra field tagging which sub-handler owns a computed request during `respond`.
const ROUTE_EXTRA: &str = "http_api.route";

/// Top-level byte-stream HTTP/1.1 router package.
#[derive(Clone, Debug, Default)]
pub struct HttpApi {
    api_key: Option<String>,
    allow_admin: bool,
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&lhs, &rhs) in a.iter().zip(b.iter()) {
        diff |= lhs ^ rhs;
    }
    diff == 0
}

fn is_http_token(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn validate_request_line(line: &[u8]) -> Result<(), String> {
    let text = std::str::from_utf8(line)
        .map_err(|error| format!("HTTP request line is not UTF-8: {error}"))?;
    let mut parts = text.split(' ');
    let method = parts
        .next()
        .filter(|part| !part.is_empty() && part.bytes().all(is_http_token))
        .ok_or_else(|| "invalid HTTP method".to_owned())?;
    let target = parts
        .next()
        .filter(|part| !part.is_empty() && !part.bytes().any(|b| b.is_ascii_control()))
        .ok_or_else(|| "invalid HTTP request target".to_owned())?;
    let version = parts
        .next()
        .ok_or_else(|| "missing HTTP version".to_owned())?;
    if parts.next().is_some() || !matches!(version, "HTTP/1.0" | "HTTP/1.1") {
        return Err(format!("unsupported HTTP version {version:?}"));
    }
    let _ = (method, target);
    Ok(())
}

fn bad_request(message: &str) -> http::Response {
    openai::failure(&Failure {
        status: 400,
        code: "bad_request".to_owned(),
        message: message.to_owned(),
        param: None,
    })
    .header("connection", "close")
}

impl HttpApi {
    /// Creates an unauthenticated HTTP/1.1 API handler (public listener defaults: `/admin/*` disabled).
    pub fn new() -> Self {
        Self {
            api_key: None,
            allow_admin: false,
        }
    }

    /// Requires `Authorization: Bearer <key>` on `/v1/*` endpoints.
    pub fn with_api_key(api_key: impl Into<String>) -> Self {
        Self {
            api_key: Some(api_key.into()),
            allow_admin: false,
        }
    }

    /// Enables or disables `/admin/*` routes on this router instance.
    #[must_use]
    pub fn with_admin(mut self, allow_admin: bool) -> Self {
        self.allow_admin = allow_admin;
        self
    }

    fn authorized(&self, req: &http::Request) -> bool {
        let Some(expected) = &self.api_key else {
            return true;
        };
        if !req.path_only().starts_with("/v1/") {
            return true;
        }
        req.header("authorization")
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .is_some_and(|token| constant_time_eq(token.as_bytes(), expected.as_bytes()))
    }

    /// Routes one parsed HTTP/1.1 request to either a compute [`Request`] or direct wire reply.
    pub fn route(&self, req: &http::Request, raw_bytes: &[u8]) -> uniserve::Result<Request> {
        if !self.authorized(req) {
            let resp = openai::failure(&Failure {
                status: 401,
                code: "invalid_api_key".to_owned(),
                message: "Incorrect or missing API key".to_owned(),
                param: None,
            });
            return Ok(Request::reply(resp.to_http1_bytes()));
        }

        let path = req.path_only();
        match path {
            "/health" => {
                if req.method() != "GET" {
                    return Ok(Request::reply(method_not_allowed(req).to_http1_bytes()));
                }
                let resp = http::Response::new(200)
                    .header("content-type", "application/json")
                    .body(json!({"status": "ok"}).to_string().into_bytes());
                Ok(Request::reply(resp.to_http1_bytes()))
            }
            "/version" => {
                if req.method() != "GET" {
                    return Ok(Request::reply(method_not_allowed(req).to_http1_bytes()));
                }
                let resp = http::Response::new(200)
                    .header("content-type", "application/json")
                    .body(
                        json!({"version": env!("CARGO_PKG_VERSION")})
                            .to_string()
                            .into_bytes(),
                    );
                Ok(Request::reply(resp.to_http1_bytes()))
            }
            "/metrics" => match Prometheus.accept(raw_bytes)? {
                Some((_, request)) => Ok(request),
                None => Ok(Request::reply(
                    bad_request("incomplete /metrics request").to_http1_bytes(),
                )),
            },
            "/admin/query" if self.allow_admin => match SqlQuery.accept(raw_bytes)? {
                Some((_, request)) => Ok(request),
                None => Ok(Request::reply(
                    bad_request("incomplete /admin/query request").to_http1_bytes(),
                )),
            },
            "/v1/chat/completions" => match ChatCompletions.accept_http(req) {
                Ok(request) => Ok(request.with_extra(ROUTE_EXTRA, "chat")),
                Err(resp) => Ok(Request::reply(resp.to_http1_bytes())),
            },
            "/v1/models" => Ok(Request::reply(Models.accept_http(req).to_http1_bytes())),
            "/v1/capabilities" => Ok(Request::reply(
                Capabilities.accept_http(req).to_http1_bytes(),
            )),
            p if p == "/v1/videos" || p.starts_with("/v1/videos/") => match Videos.accept_http(req)
            {
                Ok(request) => Ok(request.with_extra(ROUTE_EXTRA, "videos")),
                Err(resp) => Ok(Request::reply(resp.to_http1_bytes())),
            },
            _ => {
                let resp = openai::failure(&Failure {
                    status: 404,
                    code: "route_not_found".to_owned(),
                    message: format!("no route serves {} {path}", req.method()),
                    param: None,
                });
                Ok(Request::reply(resp.to_http1_bytes()))
            }
        }
    }
}

fn method_not_allowed(req: &http::Request) -> http::Response {
    openai::failure(&Failure {
        status: 405,
        code: "method_not_allowed".to_owned(),
        message: format!("{} {} is not served", req.method(), req.path_only()),
        param: None,
    })
}

impl Handler for HttpApi {
    fn accept(&self, bytes: &[u8]) -> uniserve::Result<Option<(usize, Request)>> {
        if let Some(nl) = bytes.iter().position(|&b| b == b'\n') {
            if nl == 0 || bytes[nl - 1] != b'\r' {
                return Ok(Some((
                    bytes.len(),
                    Request::reply(bad_request("malformed HTTP request line").to_http1_bytes()),
                )));
            }
            if let Err(msg) = validate_request_line(&bytes[..nl - 1]) {
                return Ok(Some((
                    bytes.len(),
                    Request::reply(bad_request(&msg).to_http1_bytes()),
                )));
            }
        }
        let parsed = match http::parse_request(bytes) {
            Ok(Some(pair)) => pair,
            Ok(None) => return Ok(None),
            Err(error) => {
                return Ok(Some((
                    bytes.len(),
                    Request::reply(bad_request(&error.to_string()).to_http1_bytes()),
                )));
            }
        };
        let (consumed, req) = parsed;
        let routed = self.route(&req, &bytes[..consumed])?;
        Ok(Some((consumed, routed)))
    }

    fn respond(&self, request: &Request, outputs: &[Output]) -> uniserve::handler::Response {
        if let Some(Action::Reply(bytes)) = request.action() {
            return uniserve::handler::Response::finished(bytes.clone());
        }
        match request.extra(ROUTE_EXTRA).as_deref() {
            Some("videos") => Videos.respond(request, outputs),
            _ => ChatCompletions.respond(request, outputs),
        }
    }
}

/// Registers the root byte-stream HTTP/1.1 API router.
pub fn register() {
    uniserve::register::handler("/", HttpApi::new());
}

#[cfg(test)]
mod tests {
    use uniserve::handler::Usage;
    use uniserve_core::connections::{Connections, Input, Output as ConnOutput};
    use uniserve_core::machine::{Machine as _, drain};

    use super::*;

    /// Lightweight end-to-end loopback test driving `HttpApi` over `uniserve_core::Connections`,
    /// verifying partial reads (`AcceptNeedMore`), pipelined HTTP/1.1 requests, daemon `exec`
    /// preservation, engine loss + stale generation rejection + restart, and HTTP/1.1 wire output.
    #[test]
    fn http_api_over_connections_survives_fragmentation_exec_and_engine_loss() {
        let handler = HttpApi::with_api_key("secret");
        let mut conns = Connections::new([1]);
        conns.take(Input::Take { listener: 1 });
        conns.take(Input::Accept {
            listener: 1,
            connection: 1,
        });
        let _ = drain(&mut conns);

        // Fragment 1: incomplete HTTP/1.1 request -> Handler returns Ok(None) -> AcceptNeedMore.
        conns.take(Input::Read {
            connection: 1,
            bytes: b"GET /hea".to_vec(),
        });
        let avail = conns.unread(1).len();
        conns.take(Input::AcceptStart {
            connection: 1,
            len: avail,
        });
        assert!(handler.accept(conns.unread(1)).unwrap().is_none());
        conns.take(Input::AcceptNeedMore {
            connection: 1,
            generation: conns.engine_gen(),
        });
        assert_eq!(conns.rx_off(1), 0);

        // Fragment 2 completes `/health` AND pipelines an unauthorized `/v1/models` request.
        conns.take(Input::Read {
            connection: 1,
            bytes: b"lth HTTP/1.1\r\nHost: localhost\r\n\r\nGET /v1/models HTTP/1.1\r\n\r\n"
                .to_vec(),
        });

        // Daemon `exec` happens before engine commits `/health`: unread bytes survive intact.
        conns.take(Input::DaemonExecStart);
        let _ = drain(&mut conns);
        let mut conns = Connections::restore(conns.snapshot());
        conns.take(Input::DaemonExecFinish);
        let _ = drain(&mut conns);

        // Engine dies mid-accept and restarts at generation 1.
        let avail = conns.unread(1).len();
        conns.take(Input::AcceptStart {
            connection: 1,
            len: avail,
        });
        conns.take(Input::LoseEngine);
        conns.take(Input::RestartEngine);
        let _ = drain(&mut conns);
        assert_eq!(conns.engine_gen(), 1);

        // Generation 1 parses and commits `/health`.
        let avail = conns.unread(1).len();
        conns.take(Input::AcceptStart {
            connection: 1,
            len: avail,
        });
        let (consumed1, req1) = handler.accept(conns.unread(1)).unwrap().unwrap();
        conns.take(Input::AcceptCommit {
            connection: 1,
            generation: 1,
            consumed: consumed1,
        });
        let resp1 = handler.respond(&req1, &[]);
        assert!(resp1.finished);
        conns.take(Input::Respond {
            connection: 1,
            generation: 1,
            bytes: resp1.bytes.clone(),
        });
        let outs = drain(&mut conns);
        assert!(outs.iter().any(|o| matches!(o, ConnOutput::Write { .. })));
        let resp1_text = std::str::from_utf8(&resp1.bytes).unwrap();
        assert!(resp1_text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp1_text.contains("\"status\":\"ok\""));

        // Second pipelined request (`/v1/models` without Bearer token) gets 401.
        let avail2 = conns.unread(1).len();
        conns.take(Input::AcceptStart {
            connection: 1,
            len: avail2,
        });
        let (consumed2, req2) = handler.accept(conns.unread(1)).unwrap().unwrap();
        conns.take(Input::AcceptCommit {
            connection: 1,
            generation: 1,
            consumed: consumed2,
        });
        let resp2 = handler.respond(&req2, &[]);
        assert!(resp2.finished);
        assert!(
            std::str::from_utf8(&resp2.bytes)
                .unwrap()
                .starts_with("HTTP/1.1 401 Unauthorized\r\n")
        );
        assert!(conns.unread(1).is_empty());
        assert!(conns.invariants_hold());
    }

    #[test]
    fn http_api_streams_chat_completion_as_chunked_sse() {
        let handler = HttpApi::new();
        let req = Request::chat(Vec::new())
            .streamed()
            .with_extra(ROUTE_EXTRA, "chat")
            .with_extra(
                "openai.chat",
                json!({
                    "id": "chatcmpl-1",
                    "model": "qwen3",
                    "created": 100,
                    "include_usage": false,
                    "logprobs": false,
                    "top_logprobs": 0,
                    "prompt_logprobs": false,
                    "include_reasoning": true,
                    "return_token_ids": false,
                    "return_tokens_as_token_ids": false
                })
                .to_string(),
            );
        let head = handler.respond(&req, &[]);
        assert!(!head.finished);
        let head_str = std::str::from_utf8(&head.bytes).unwrap();
        assert!(head_str.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(head_str.contains("text/event-stream"));
        assert!(head_str.contains("transfer-encoding: chunked"));

        let chunk = handler.respond(
            &req,
            &[
                Output::Text("hello".to_owned()),
                Output::Finished {
                    reason: "stop".to_owned(),
                    stop: None,
                    tool_calls: 0,
                    usage: Usage {
                        prompt_tokens: 2,
                        completion_tokens: 1,
                        cached_tokens: 0,
                    },
                },
                Output::Done(Usage {
                    prompt_tokens: 2,
                    completion_tokens: 1,
                    cached_tokens: 0,
                }),
            ],
        );
        assert!(chunk.finished);
        let chunk_str = std::str::from_utf8(&chunk.bytes).unwrap();
        assert!(chunk_str.contains("\"content\":\"hello\""));
        assert!(chunk_str.contains("data: [DONE]\n\n"));
        assert!(chunk_str.ends_with("0\r\n\r\n"));
    }

    #[test]
    fn malformed_http_returns_400_with_connection_close_and_admin_query_is_isolated() {
        let public = HttpApi::new();
        for bad in [
            b"GARBAGE\r\n".as_slice(),
            b"GARBAGE\r\n\r\n".as_slice(),
            b"GET /health HTTP/9.9\r\n\r\n".as_slice(),
            b"POST /health HTTP/1.1\r\nContent-Length: nope\r\n\r\n".as_slice(),
        ] {
            let (consumed, req) = public
                .accept(bad)
                .expect("malformed HTTP returns wire 400, not handler error")
                .expect("malformed HTTP does not hang waiting for more bytes");
            assert_eq!(consumed, bad.len());
            let wire = public.respond(&req, &[]);
            assert!(wire.finished);
            let text = String::from_utf8(wire.bytes).expect("UTF-8 HTTP response");
            assert!(
                text.starts_with("HTTP/1.1 400 Bad Request\r\n"),
                "expected 400 for {bad:?}, got:\n{text}"
            );
            assert!(
                text.to_ascii_lowercase().contains("connection: close"),
                "expected connection: close for {bad:?}, got:\n{text}"
            );
        }

        // Public `HttpApi::new()` refuses `/admin/query` with 404.
        let sql_req = b"POST /admin/query HTTP/1.1\r\nContent-Length: 8\r\n\r\nSELECT 1";
        let (_, req) = public.accept(sql_req).unwrap().unwrap();
        let resp = public.respond(&req, &[]);
        assert!(resp.finished);
        let text = String::from_utf8(resp.bytes).unwrap();
        assert!(
            text.starts_with("HTTP/1.1 404 Not Found\r\n"),
            "public HttpApi must not expose /admin/query:\n{text}"
        );
    }
}
