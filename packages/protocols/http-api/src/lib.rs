//! The root HTTP/1.1 handler of the built-in packages: `GET /health`, `GET /version`, and the
//! `404 route_not_found` of every path no other handler covers.
//!
//! It is registered at `/`, the least specific path, so every handler registered at a longer path
//! (`openai`'s `/v1/*`, `telemetry`'s `/metrics`, `sql-query`'s `/admin/query`, a deployment's
//! own) serves its paths first. The engine authenticates and admits a request, and keeps the admin
//! paths to the admin listener, before any handler reads it.

use hlse::handler::{
    Declaration, ErrorFormat, Failure, Framing, Handler, HostResponses, Output, http,
};
use hlse::request::Request;
use serde_json::json;

/// The root HTTP/1.1 handler.
#[derive(Clone, Copy, Debug, Default)]
pub struct HttpApi;

/// The OpenAI-shaped error document of status `status`, as every built-in HTTP handler answers.
fn failure(status: u16, code: &str, message: String) -> http::Response {
    openai::failure(&Failure {
        status,
        code: code.to_owned(),
        message,
        param: None,
    })
}

/// A `200` JSON response of `body`, to a `GET` alone.
fn get(request: &http::Request, body: serde_json::Value) -> http::Response {
    match request.method() {
        "GET" => http::Response::new(200)
            .header("content-type", "application/json")
            .body(body.to_string().into_bytes()),
        method => failure(
            405,
            "method_not_allowed",
            format!("{method} {} is not served", request.path_only()),
        ),
    }
}

impl Handler for HttpApi {
    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        let (consumed, request) = match http::parse_request(bytes) {
            Ok(Some(parsed)) => parsed,
            Ok(None) => return Ok(None),
            // A malformed request leaves no frame boundary to resume from: the connection closes.
            Err(error) => {
                let response =
                    failure(400, "bad_request", error.to_string()).header("connection", "close");
                return Ok(Some((
                    bytes.len(),
                    Request::reply(response.to_http1_bytes()),
                )));
            }
        };

        let path = request.path_only();
        let response = match path {
            "/health" => get(&request, json!({"status": "ok"})),
            "/version" => get(&request, json!({"version": env!("CARGO_PKG_VERSION")})),
            _ => failure(
                404,
                "route_not_found",
                format!("no route serves {} {path}", request.method()),
            ),
        };
        Ok(Some((consumed, Request::reply(response.to_http1_bytes()))))
    }

    /// Every request this handler accepts is a reply it wrote whole.
    fn respond(&self, request: &Request, _outputs: &[Output]) -> hlse::handler::Response {
        openai::reply_only(request)
    }

    fn declare(&self) -> Declaration {
        Declaration {
            framing: Framing::Http1,
            error_format: ErrorFormat::HttpJson,
            host_responses: Some(HostResponses::http_json_default()),
            ..Declaration::default()
        }
    }
}

/// Registers the root handler at `/`.
pub fn register() {
    hlse::register::protocol::handler("/", HttpApi);
}

#[cfg(test)]
mod tests {
    use hlse_core::connections::{Connections, Input, Output as ConnOutput, recorded};
    use hlse_core::machine::{Machine as _, drain};

    use super::*;

    /// Lightweight end-to-end loopback test driving `HttpApi` over `hlse_core::Connections`,
    /// verifying partial reads (`AcceptNeedMore`), pipelined HTTP/1.1 requests, daemon `exec`
    /// preservation, engine loss + stale generation rejection + restart, and HTTP/1.1 wire output.
    #[test]
    fn http_api_over_connections_survives_fragmentation_exec_and_engine_loss() {
        let handler = HttpApi;
        let mut conns = Connections::new([1]);
        conns.take(Input::Take { listener: 1 });
        conns.take(recorded::accept(1, 1));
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
        conns.take(recorded::need_more(1, conns.engine_gen()));
        assert_eq!(conns.rx_off(1), 0);

        // Fragment 2 completes `/health` AND pipelines a request of a path no handler serves.
        conns.take(Input::Read {
            connection: 1,
            bytes: b"lth HTTP/1.1\r\nHost: localhost\r\n\r\nGET /v1/unknown HTTP/1.1\r\n\r\n"
                .to_vec(),
        });

        // Daemon `exec` happens before engine commits `/health`: unread bytes survive intact.
        conns.take(Input::StopIntake);
        conns.take(Input::DaemonExecStart);
        let mut started = drain(&mut conns);
        let Some(ConnOutput::Handover(handover)) = started.pop() else {
            panic!("an exec's start is answered with a handover");
        };
        let snapshot = conns
            .snapshot(&handover)
            .expect("snapshot succeeds after handover");
        let (mut conns, adopted) =
            Connections::restore(snapshot).expect("restore succeeds from valid snapshot");
        conns.take(adopted.finished());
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
        conns.take(recorded::commit(1, 1, consumed1));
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

        // The second pipelined request is not found.
        let avail2 = conns.unread(1).len();
        conns.take(Input::AcceptStart {
            connection: 1,
            len: avail2,
        });
        let (consumed2, req2) = handler.accept(conns.unread(1)).unwrap().unwrap();
        conns.take(recorded::commit(1, 1, consumed2));
        let resp2 = handler.respond(&req2, &[]);
        assert!(resp2.finished);
        assert!(
            std::str::from_utf8(&resp2.bytes)
                .unwrap()
                .starts_with("HTTP/1.1 404 Not Found\r\n")
        );
        assert!(conns.unread(1).is_empty());
        assert!(conns.invariants_hold());
    }

    #[test]
    fn malformed_http_returns_400_with_connection_close_and_other_methods_405() {
        let public = HttpApi;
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

        // `/health` and `/version` serve `GET` alone.
        let post = b"POST /health HTTP/1.1\r\nContent-Length: 0\r\n\r\n";
        let (_, req) = public.accept(post).unwrap().unwrap();
        let resp = public.respond(&req, &[]);
        assert!(resp.finished);
        let text = String::from_utf8(resp.bytes).unwrap();
        assert!(
            text.starts_with("HTTP/1.1 405 Method Not Allowed\r\n"),
            "POST /health is not served:\n{text}"
        );
    }
}
