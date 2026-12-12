//! End-to-end verification: raw connection bytes managed by `hlse_core::connections::Connections`
//! flow through the engine-hosted wasm32 `Handler` (`hlse-builtins`: `http-api`, `openai`,
//! `sql-query`, `telemetry`) with zero HTTP crate or wasm runtime in the daemon.

use engine::handlers::{AcceptedFrame, HandlerContext, HandlerHost};
use hlse::handler::{Output, Usage};
use hlse_core::Machine as _;
use hlse_core::connections::{Connections, Input as ConnInput, recorded};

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
    .expect("instantiate HandlerHost over hlse-builtins");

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

    // 3. `GET /v1/models` reads served model list through `Checkpoint` handle!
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

/// The window's first nanosecond (CLOCK_REALTIME) of the spans [`spans_host`] lends, and each
/// span's length.
const FROM: u64 = 1_796_418_934_000_000_000;
const SPAN_NS: u64 = 2_500_000;

/// The `events` row of span `index` of the spans [`spans_host`] lends, `before` of which precede
/// the window [`FROM`] starts, one every microsecond, each ending `SPAN_NS` after it starts, in the
/// batch schema the daemon's cursor reads (`proto::FETCH_MAX_BYTES`). Even spans are a daemon's
/// spans of a request, odd ones a worker rank's spans of a batch, as the server records them.
fn span(index: u64, before: u64) -> String {
    let start = FROM - before * 1_000 + index * 1_000;
    let end = start + SPAN_NS;
    if index.is_multiple_of(2) {
        format!(
            r#"{{"id":{index},"time":{end},"kind":"span","labels":{{"process":"daemon"}},"fields":{{"end":"{end}","request":"{}","stage":"send","start":"{start}"}},"revision":1}}"#,
            21_081_964_413_000 + index % 64
        )
    } else {
        format!(
            r#"{{"id":{index},"time":{end},"kind":"span","labels":{{"process":"worker","rank":"{}","scheduler":"0"}},"fields":{{"batch":"{}","end":"{end}","stage":"prepare","start":"{start}"}},"revision":1}}"#,
            index % 4,
            index / 8
        )
    }
}

/// A handler host over `hlse-builtins` whose observation store holds spans in its `events` table
/// ([`span`]), and where each of the cursors the statement being answered declared stands.
struct Spans {
    host: HandlerHost,
    /// The next span of each cursor, by the number the handler gave it.
    positions: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, u64>>>,
}

/// A host whose store holds `total` spans, `before` of them ahead of the window [`FROM`] starts.
/// Each cursor the `sql-query` handler declares reads them from the first, a message of rows at a
/// time, as the daemon's cursors do.
fn spans_host(total: u64, before: u64) -> Spans {
    let positions: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, u64>>> =
        std::sync::Arc::default();
    let cursors = std::sync::Arc::clone(&positions);
    let fetch = move |table: &str, cursor: u32, _kinds: &[String]| {
        assert_eq!(table, "events");
        let mut cursors = cursors.lock().unwrap();
        let next = cursors.entry(cursor).or_insert(0);
        let mut batch = String::from("[");
        let mut rows = 0;
        while *next < total
            && rows < proto::FETCH_MAX_ROWS
            && batch.len() + 512 < proto::FETCH_MAX_BYTES
        {
            if rows > 0 {
                batch.push(',');
            }
            batch.push_str(&span(*next, before));
            *next += 1;
            rows += 1;
        }
        batch.push(']');
        Ok(batch.into_bytes())
    };
    let host = HandlerHost::new(
        registry::tree_builtins().expect("the built-in packages build"),
        None,
        "/",
        HandlerContext {
            fetch: Some(std::sync::Arc::new(fetch)),
            ..HandlerContext::default()
        },
    )
    .expect("instantiate HandlerHost over hlse-builtins");
    Spans { host, positions }
}

/// The status and the body of the response of the host of `spans` to the `/admin/query`
/// statement `sql`, sent over the admin listener. The statement's cursors are its own: the
/// daemon's cursors end with the exchange that declared them.
fn query(spans: &mut Spans, sql: &str) -> (u16, Vec<u8>) {
    spans.positions.lock().unwrap().clear();
    let host = &mut spans.host;
    let request = format!(
        "POST /admin/query HTTP/1.1\r\nHost: admin\r\nContent-Length: {}\r\n\r\n{sql}",
        sql.len()
    );
    let bytes = match host
        .accept(request.as_bytes())
        .expect("accept /admin/query")
    {
        AcceptedFrame::Reply { bytes, .. } => bytes,
        other => panic!("expected /admin/query reply, got {other:?}"),
    };
    let split = bytes
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("a response head");
    let head = std::str::from_utf8(&bytes[..split]).unwrap();
    let status = head
        .strip_prefix("HTTP/1.1 ")
        .and_then(|rest| rest.get(..3))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("a status line: {head}"));
    (status, bytes[split + 4..].to_vec())
}

/// The rows of a `200` response's body, a JSON array of objects.
fn rows(status: u16, body: &[u8]) -> Vec<serde_json::Map<String, serde_json::Value>> {
    assert_eq!(status, 200, "{}", String::from_utf8_lossy(body));
    serde_json::from_slice(body).expect("a JSON array of rows")
}

/// The spans a decode point at 64 concurrent requests leaves in the observation store over the
/// minute a profile reads (`/admin/query` over `events`, the rows of `kind = 'span'` whose `end`
/// lies in the point's window), answered whole by the `sql-query` handler inside its instance's
/// memory (`registry::Budget::MODEL`): about a million rows, some 170 MB of JSON.
#[test]
fn a_statement_answers_the_spans_of_a_decode_point_at_64_concurrent_requests() {
    /// The spans in the statement's window, and the spans before it, which it filters out.
    const IN_WINDOW: u64 = 1_000_000;
    const BEFORE: u64 = 50_000;
    let mut host = spans_host(BEFORE + IN_WINDOW, BEFORE);

    // The statement a profile of the point sends (`tools/profile`'s span query).
    // The window ends at the last span's end.
    let to = FROM + (IN_WINDOW - 1) * 1_000 + SPAN_NS;
    let sql = format!(
        "SELECT labels['process'] AS process, labels['scheduler'] AS scheduler, labels['rank'] AS rank, \
         fields['stage'] AS stage, fields['request'] AS request, fields['batch'] AS batch, \
         fields['start'] AS start, fields['end'] AS end \
         FROM events WHERE kind = 'span' \
         AND CAST(fields['end'] AS BIGINT) >= {} AND CAST(fields['end'] AS BIGINT) <= {to}",
        FROM + SPAN_NS
    );
    let (status, body) = query(&mut host, &sql);
    let rows = rows(status, &body);
    assert_eq!(rows.len() as u64, IN_WINDOW);

    // The first row is the window's first span, a daemon's; the last its last, a worker's.
    let first = &rows[0];
    assert_eq!(first["process"], "daemon");
    assert_eq!(first["scheduler"], serde_json::Value::Null);
    assert_eq!(first["stage"], "send");
    assert_eq!(first["start"], FROM.to_string());
    let last = &rows[rows.len() - 1];
    assert_eq!(last["process"], "worker");
    assert_eq!(last["rank"], ((BEFORE + IN_WINDOW - 1) % 4).to_string());
    assert_eq!(last["end"], to.to_string());
}

/// The latest spans of a store holding more spans than the handler's instance could hold rendered
/// at once (`SELECT * ... ORDER BY time DESC LIMIT 3`, the first statement an operator sends after
/// a load) are answered in the memory of the rows the statement keeps, and the same host answers
/// the statements after it.
#[test]
fn the_latest_spans_are_answered_without_holding_every_span() {
    /// More spans than fit the instance's memory (`registry::Budget::MODEL`) as `SELECT *` rows:
    /// some 280 bytes of JSON each.
    const TOTAL: u64 = 4_000_000;
    let mut host = spans_host(TOTAL, 0);

    let (status, body) = query(
        &mut host,
        "SELECT * FROM events WHERE kind = 'span' ORDER BY time DESC LIMIT 3",
    );
    let latest = rows(status, &body);
    let ids: Vec<u64> = latest
        .iter()
        .map(|row| row["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![TOTAL - 1, TOTAL - 2, TOTAL - 3]);
    assert_eq!(latest[0]["fields"]["stage"], "prepare");

    // Ties keep the order the rows were read in, as a stable sort does: every daemon span of
    // the request `21081964413000` ranks by its `request` alone.
    let (status, body) = query(
        &mut host,
        "SELECT id FROM events WHERE kind = 'span' AND fields['request'] IS NOT NULL \
         ORDER BY fields['request'] LIMIT 2",
    );
    let ids: Vec<u64> = rows(status, &body)
        .iter()
        .map(|row| row["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![0, 64]);

    let (status, body) = query(
        &mut host,
        "SELECT kind, count(*) AS n FROM events GROUP BY 1",
    );
    assert_eq!(
        rows(status, &body),
        vec![
            serde_json::json!({"kind": "span", "n": TOTAL})
                .as_object()
                .unwrap()
                .clone()
        ]
    );
}

/// A statement whose result does not fit the memory of the handler's instance is answered with an
/// error that says so, never by ending the instance, and the same host answers the statements
/// after it, as it does after a statement that fails.
#[test]
fn a_result_beyond_the_instance_s_memory_is_refused_and_the_host_serves_on() {
    const TOTAL: u64 = 4_000_000;
    let mut host = spans_host(TOTAL, 0);

    let (status, body) = query(&mut host, "SELECT * FROM events WHERE kind = 'span'");
    assert_eq!(status, 507, "{}", String::from_utf8_lossy(&body));
    let error: serde_json::Value = serde_json::from_slice(&body).expect("an error document");
    assert_eq!(error["error"]["code"], "result_too_large");

    let (status, body) = query(&mut host, "SELECT no_such_function(kind) AS k FROM events");
    assert_eq!(status, 400, "{}", String::from_utf8_lossy(&body));

    let (status, body) = query(
        &mut host,
        "SELECT id FROM events WHERE kind = 'span' ORDER BY id DESC LIMIT 1",
    );
    let latest = rows(status, &body);
    assert_eq!(latest[0]["id"], TOTAL - 1);
}
