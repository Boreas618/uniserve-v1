//! End-to-end verification: raw connection bytes managed by `evoserve_core::connections::Connections`
//! flow through the engine-hosted wasm32 `Handler` (`evoserve-builtins`: `http-api`, `openai`,
//! `sql-query`, `telemetry`) with zero HTTP crate or wasm runtime in the daemon.

use engine::handlers::{AcceptedFrame, HandlerContext, HandlerHost};
use evoserve::handler::{Output, Usage};
use evoserve_core::Machine as _;
use evoserve_core::connections::{Connections, Input as ConnInput, recorded};

fn feed(conns: &mut Connections, input: ConnInput) {
    conns.take(input);
    while conns.next().is_some() {}
    assert!(conns.invariants_hold());
}

#[test]
fn http_api_wasm_handler_serves_health_models_chat_metrics_and_sql_over_connections() {
    let mut conns = Connections::new([0]);
    // An admin request's statement fetches `stats` rows through cursors: the cursor's first
    // fetch reads the one row, its next none.
    let fetched = std::sync::atomic::AtomicBool::new(false);
    let fetch = move |_table: &str, _cursor: u32, _names: &[String]| {
        let row = br#"[{"time":1795678971000000000,"end_ns":1795678972000000000,"name":"request_success_total","instrument":"counter","labels":{},"value":12.0,"histogram":null,"revision":1}]"#;
        let done = fetched.swap(true, std::sync::atomic::Ordering::Relaxed);
        Ok(if done { b"[]".to_vec() } else { row.to_vec() })
    };
    let mut host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            models: vec!["qwen3-mock".to_owned()],
            capabilities: b"{}".to_vec(),
            stats_json: br#"[{"time":1795678971000000000,"end_ns":1795678972000000000,"name":"request_success_total","instrument":"counter","labels":{},"value":12.0,"histogram":null,"revision":1},{"time":1795678974000000000,"end_ns":1795678975000000000,"name":"inter_token_latency_seconds","instrument":"histogram","labels":{},"value":0.0137,"histogram":{"count":212,"sum":2.904,"min":0.013,"max":0.029,"buckets":[{"lower":0.012,"upper":0.0131,"count":1},{"lower":0.0131,"upper":0.0143,"count":211}]},"revision":1}]"#.to_vec(),
            events_json: br#"[{"id":1,"kind":"step","message":"ok"}]"#.to_vec(),
            fetch: Some(std::sync::Arc::new(fetch)),
            ..HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost over evoserve-builtins");

    // 1. Accept connection & deliver partial HTTP request -> NeedMore (0 bytes consumed).
    feed(&mut conns, ConnInput::Take { listener: 0 });
    feed(&mut conns, recorded::accept(0, 1));
    feed(
        &mut conns,
        ConnInput::Read {
            connection: 1,
            bytes: b"GET /health HTTP/1.1\r\nHost: local".to_vec(),
        },
    );
    let partial = host.accept(conns.unread(1)).expect("accept partial");
    assert!(matches!(partial, AcceptedFrame::NeedMore), "{partial:?}");

    // 2. Finish `/health` request -> immediate 200 JSON reply, Connections commits exact bytes.
    feed(
        &mut conns,
        ConnInput::Read {
            connection: 1,
            bytes: b"\r\n\r\n".to_vec(),
        },
    );
    let unread = conns.unread(1).to_vec();
    let gen_id = conns.engine_gen();
    feed(
        &mut conns,
        ConnInput::AcceptStart {
            connection: 1,
            len: unread.len(),
        },
    );
    match host.accept(&unread).expect("accept /health") {
        AcceptedFrame::Reply { consumed, bytes } => {
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
            assert!(text.contains(r#""status":"ok""#), "{text}");
            feed(&mut conns, recorded::commit(1, gen_id, consumed));
            feed(
                &mut conns,
                ConnInput::Respond {
                    connection: 1,
                    generation: gen_id,
                    bytes: bytes.clone(),
                },
            );
            let written = recorded::written(1, conns.tx_off(1), bytes.len());
            feed(&mut conns, written);
        }
        other => panic!("expected direct /health reply, got {other:?}"),
    }
    assert!(conns.unread(1).is_empty());

    // 3. `GET /v1/models` reads served model list through `HandlerHostObject` handle!
    let models_req = b"GET /v1/models HTTP/1.1\r\nHost: local\r\n\r\n";
    match host.accept(models_req).expect("accept /v1/models") {
        AcceptedFrame::Reply { bytes, .. } => {
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
            assert!(text.contains("qwen3-mock"), "{text}");
        }
        other => panic!("expected /v1/models reply, got {other:?}"),
    }

    // 4. `POST /v1/chat/completions` -> Compute request -> `Handler::respond` produces OpenAI JSON.
    let body =
        br#"{"model":"qwen3-mock","messages":[{"role":"user","content":"hi"}],"max_tokens":4}"#;
    let chat_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: local\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        std::str::from_utf8(body).unwrap()
    );
    match host.accept(chat_req.as_bytes()).expect("accept chat") {
        AcceptedFrame::Compute {
            consumed,
            key,
            request,
            ..
        } => {
            assert_eq!(consumed, chat_req.len());
            assert_eq!(key, "/v1/chat/completions");
            let outputs = [
                Output::Text("hello".to_owned()),
                Output::Finished {
                    reason: "stop".to_owned(),
                    stop: None,
                    tool_calls: 0,
                    usage: Usage {
                        prompt_tokens: 3,
                        completion_tokens: 1,
                        cached_tokens: 0,
                    },
                },
                Output::Done(Usage {
                    prompt_tokens: 3,
                    completion_tokens: 1,
                    cached_tokens: 0,
                }),
            ];
            let wire = host
                .respond(&key, &request, &outputs)
                .expect("respond chat");
            assert!(wire.finished);
            let text = String::from_utf8_lossy(&wire.bytes);
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
            assert!(text.contains("hello"), "{text}");
            assert!(text.contains("chat.completion"), "{text}");
        }
        other => panic!("expected Compute frame for /v1/chat/completions, got {other:?}"),
    }

    // 5. `GET /metrics` and `POST /admin/query` execute through wasm telemetry & sql-query packages.
    let metrics_req = b"GET /metrics HTTP/1.1\r\nHost: local\r\n\r\n";
    match host.accept(metrics_req).expect("accept /metrics") {
        AcceptedFrame::Reply { bytes, .. } => {
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
            assert!(
                text.contains("request_success_total 12"),
                "expected counter in /metrics body, got:\n{text}"
            );
            assert!(
                text.contains("inter_token_latency_seconds_count 212"),
                "expected histogram in /metrics body, got:\n{text}"
            );
        }
        other => panic!("expected /metrics reply, got {other:?}"),
    }

    let sql_body = b"SELECT name, value FROM stats";
    let sql_req = format!(
        "POST /admin/query HTTP/1.1\r\nHost: local\r\nContent-Length: {}\r\n\r\n{}",
        sql_body.len(),
        std::str::from_utf8(sql_body).unwrap()
    );
    match host
        .accept(sql_req.as_bytes())
        .expect("accept /admin/query")
    {
        AcceptedFrame::Reply { bytes, .. } => {
            let text = String::from_utf8_lossy(&bytes);
            assert!(text.starts_with("HTTP/1.1 200 OK\r\n"), "{text}");
            assert!(
                text.ends_with(r#"[{"name":"request_success_total","value":12.0}]"#),
                "{text}"
            );
        }
        other => panic!("expected /admin/query reply, got {other:?}"),
    }
}
