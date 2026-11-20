//! Read-only SQL query engine over the daemon's two observation tables (`stats` and `events`),
//! registered as a byte-stream [`Handler`](uniserve::handler::Handler) at `/admin/query`
//! (`specs/core.md` §3.6, §8 C6).
//!
//! Compiles to `wasm32-unknown-unknown` with zero DataFusion or Arrow dependency.

pub mod engine;
pub mod parser;

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use uniserve::handler::{Handler, Output, http};
use uniserve::request::{Action, Request};

pub use engine::{
    EventRow, HistogramBucket, HistogramValue, Snapshot, StatRow, execute, execute_at,
};

/// The `/admin/query` SQL handler.
pub struct SqlQuery;

/// Registers the `/admin/query` SQL handler.
pub fn register() {
    uniserve::register::handler("/admin/query", SqlQuery);
}

/// Wire JSON schema returned by `ObservationObject::stats_snapshot` and `events_snapshot`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct TablesPayload {
    #[serde(default)]
    stats: Vec<StatRow>,
    #[serde(default)]
    events: Vec<EventRow>,
}

fn error_response(status: u16, code: &str, message: impl Into<String>) -> http::Response {
    let body = json!({
        "error": {
            "code": code,
            "message": message.into(),
        }
    });
    http::Response::new(status)
        .header("content-type", "application/json")
        .body(body.to_string().into_bytes())
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hi = (bytes[i + 1] as char).to_digit(16);
                let lo = (bytes[i + 2] as char).to_digit(16);
                if let (Some(h), Some(l)) = (hi, lo) {
                    out.push(((h << 4) | l) as u8);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            byte => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn extract_query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && percent_decode(k) == key
        {
            return Some(percent_decode(v));
        }
    }
    None
}

/// Extracts the SQL string from an HTTP `GET` or `POST` `/admin/query` request.
pub fn extract_sql(req: &http::Request) -> Result<String, http::Response> {
    match req.method() {
        "GET" => req
            .query()
            .and_then(|q| extract_query_param(q, "q"))
            .filter(|q| !q.trim().is_empty())
            .ok_or_else(|| error_response(400, "invalid_query", "missing query parameter `q`")),
        "POST" => {
            if let Some(q) = req.query().and_then(|q| extract_query_param(q, "q"))
                && !q.trim().is_empty()
            {
                return Ok(q);
            }
            let ct = req
                .header("content-type")
                .unwrap_or_default()
                .to_ascii_lowercase();
            let raw = std::str::from_utf8(req.body())
                .map_err(|e| error_response(400, "invalid_utf8", format!("body is not UTF-8: {e}")))?;
            if ct.starts_with("application/x-www-form-urlencoded") {
                return extract_query_param(raw, "q")
                    .filter(|q| !q.trim().is_empty())
                    .ok_or_else(|| error_response(400, "invalid_query", "missing form field `q`"));
            }
            if ct.starts_with("application/json")
                && let Ok(Value::Object(map)) = serde_json::from_str::<Value>(raw)
                && let Some(q) = map.get("q").and_then(Value::as_str)
            {
                return Ok(q.to_owned());
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return Err(error_response(400, "invalid_query", "empty SQL query"));
            }
            Ok(trimmed.to_owned())
        }
        other => Err(error_response(
            405,
            "method_not_allowed",
            format!("{other} {} is not served", req.path_only()),
        )),
    }
}

impl SqlQuery {
    /// Executes `/admin/query` against `snapshot` and formats an HTTP response (JSON or SSE).
    pub fn handle_http(&self, req: &http::Request, snapshot: &Snapshot) -> http::Response {
        let sql = match extract_sql(req) {
            Ok(sql) => sql,
            Err(resp) => return resp,
        };
        let rows = match execute(&sql, snapshot) {
            Ok(rows) => rows,
            Err(error) => return error_response(400, "sql_error", error),
        };
        let wants_sse = req
            .header("accept")
            .is_some_and(|accept| accept.contains("text/event-stream"));
        if wants_sse {
            let mut body = Vec::new();
            let payload = Value::Array(rows).to_string();
            body.extend_from_slice(b"data: ");
            body.extend_from_slice(payload.as_bytes());
            body.extend_from_slice(b"\n\n");
            http::Response::new(200)
                .header("content-type", "text/event-stream")
                .header("cache-control", "no-cache")
                .body(body)
        } else {
            let body = Value::Array(rows).to_string().into_bytes();
            http::Response::new(200)
                .header("content-type", "application/json")
                .body(body)
        }
    }
}

fn load_snapshot() -> Snapshot {
    let stats = uniserve::base::observation_stats(&[])
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Vec<StatRow>>(&bytes).ok())
        .unwrap_or_default();
    let events = uniserve::base::observation_events(&[], 0, 65_536)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Vec<EventRow>>(&bytes).ok())
        .unwrap_or_default();
    let payload = TablesPayload { stats, events };
    Snapshot {
        stats: payload.stats,
        events: payload.events,
    }
}

impl Handler for SqlQuery {
    fn accept(&self, bytes: &[u8]) -> uniserve::Result<Option<(usize, Request)>> {
        let Some((consumed, req)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let snapshot = load_snapshot();
        let response = self.handle_http(&req, &snapshot);
        Ok(Some((consumed, Request::reply(response.to_http1_bytes()))))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> Vec<u8> {
        match request.action() {
            Some(Action::Reply(bytes)) => bytes.clone(),
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn sample_snapshot() -> Snapshot {
        Snapshot {
            stats: vec![
                StatRow {
                    time: 1_000_000_000,
                    name: "uniserve_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 3.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    name: "uniserve_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "1".to_owned())]),
                    value: 5.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    name: "uniserve_kv_cache_usage_ratio".to_owned(),
                    labels: BTreeMap::from([
                        ("replica".to_owned(), "0".to_owned()),
                        ("scheduler".to_owned(), "0".to_owned()),
                    ]),
                    value: 0.75,
                    histogram: None,
                    revision: 2,
                },
            ],
            events: vec![
                EventRow {
                    id: 1,
                    time: 1_500_000_000,
                    kind: "request".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    fields: BTreeMap::from([("finish_reason".to_owned(), "stop".to_owned())]),
                    revision: 1,
                },
                EventRow {
                    id: 2,
                    time: 2_500_000_000,
                    kind: "log".to_owned(),
                    labels: BTreeMap::new(),
                    fields: BTreeMap::from([("level".to_owned(), "warn".to_owned())]),
                    revision: 2,
                },
            ],
        }
    }

    #[test]
    fn sql_select_where_map_index_group_by_and_limit() {
        let snap = sample_snapshot();
        let rows = execute(
            "SELECT labels['replica'] AS replica, SUM(value) AS total \
             FROM stats \
             WHERE name = 'uniserve_requests_total' \
             GROUP BY labels['replica'] \
             ORDER BY total DESC \
             LIMIT 1",
            &snap,
        )
        .unwrap();
        assert_eq!(rows, vec![json!({"replica": "1", "total": 5.0})]);
    }

    #[test]
    fn sql_show_tables_and_columns_and_events_query() {
        let snap = sample_snapshot();
        let tables = execute("SHOW TABLES", &snap).unwrap();
        assert_eq!(tables.len(), 2);
        let cols = execute("SHOW COLUMNS FROM stats", &snap).unwrap();
        assert!(cols.iter().any(|c| c["column"] == "histogram"));

        let ev = execute(
            "SELECT kind, fields['finish_reason'] AS reason FROM events WHERE kind IN ('request')",
            &snap,
        )
        .unwrap();
        assert_eq!(ev, vec![json!({"kind": "request", "reason": "stop"})]);
    }

    #[test]
    fn sql_refuses_ddl_and_dml_mutations() {
        let snap = sample_snapshot();
        for forbidden in [
            "DROP TABLE stats",
            "DELETE FROM events",
            "INSERT INTO stats VALUES (1)",
            "UPDATE stats SET value = 0",
        ] {
            assert!(execute(forbidden, &snap).is_err(), "{forbidden}");
        }
    }

    #[test]
    fn http_handler_accepts_get_and_post_queries_and_formats_json_and_sse() {
        let snap = sample_snapshot();
        let req = http::Request::new(
            "GET",
            "/admin/query?q=SELECT%20COUNT(*)%20AS%20n%20FROM%20stats",
            vec![],
            vec![],
        );
        let resp = SqlQuery.handle_http(&req, &snap);
        assert_eq!(resp.status(), 200);
        assert_eq!(
            serde_json::from_slice::<Value>(resp.bytes()).unwrap(),
            json!([{"n": 3}])
        );

        let sse_req = http::Request::new(
            "POST",
            "/admin/query",
            vec![("accept".to_owned(), "text/event-stream".to_owned())],
            b"SELECT kind FROM events WHERE id = 1".to_vec(),
        );
        let sse_resp = SqlQuery.handle_http(&sse_req, &snap);
        assert_eq!(sse_resp.status(), 200);
        assert!(std::str::from_utf8(sse_resp.bytes())
            .unwrap()
            .starts_with("data: "));

        let form_req = http::Request::new(
            "POST",
            "/admin/query",
            vec![(
                "content-type".to_owned(),
                "application/x-www-form-urlencoded".to_owned(),
            )],
            b"q=SELECT+CAST%28now%28%29+AS+BIGINT%29+AS+now".to_vec(),
        );
        let form_resp = SqlQuery.handle_http(&form_req, &snap);
        assert_eq!(form_resp.status(), 200);
        let parsed: Value = serde_json::from_slice(form_resp.bytes()).unwrap();
        assert!(parsed[0]["now"].as_i64().unwrap() > 1_000_000_000_000_000_000);
    }

    #[test]
    fn admin_py_now_and_date_trunc_preserve_exact_i64_nanoseconds() {
        let snap = Snapshot::default();
        // 19-digit Unix epoch nanosecond timestamp that loses precision if rounded through f64.
        let exact_now: i64 = 1_795_588_123_456_789_017;

        let now_rows = execute_at("SELECT CAST(now() AS BIGINT) AS now", &snap, exact_now).unwrap();
        assert_eq!(now_rows, vec![json!({"now": exact_now})]);

        let live_now = execute("SELECT CAST(now() AS BIGINT) AS now", &snap).unwrap();
        assert_eq!(live_now.len(), 1);
        assert!(live_now[0]["now"].as_i64().unwrap() > 1_000_000_000_000_000_000);

        let trunc = execute_at(
            "SELECT \
                date_trunc('millisecond', now()) AS ms, \
                date_trunc('second', now()) AS s, \
                date_trunc('minute', now()) AS m, \
                date_trunc('hour', now()) AS h",
            &snap,
            exact_now,
        )
        .unwrap();
        assert_eq!(
            trunc,
            vec![json!({
                "ms": (exact_now / 1_000_000) * 1_000_000,
                "s": (exact_now / 1_000_000_000) * 1_000_000_000,
                "m": (exact_now / 60_000_000_000) * 60_000_000_000,
                "h": (exact_now / 3_600_000_000_000) * 3_600_000_000_000,
            })]
        );
    }

    #[test]
    fn admin_py_gauge_queries_filter_window_and_order_by_revision() {
        // Now is inside second 1_795_588_010; whole seconds are <= 1_795_588_009.
        let now_ns: i64 = 1_795_588_010_543_210_987;
        let sec = |s: i64| (1_795_588_000 + s) * 1_000_000_000;
        let snap = Snapshot {
            stats: vec![
                // Earlier whole second (sec 8)
                StatRow {
                    time: sec(8),
                    name: "uniserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 1.0,
                    histogram: None,
                    revision: 1,
                },
                // Latest whole second (sec 9), two revisions out of order to test ORDER BY revision
                StatRow {
                    time: sec(9),
                    name: "uniserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 4.0,
                    histogram: None,
                    revision: 3,
                },
                StatRow {
                    time: sec(9),
                    name: "uniserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 2.0,
                    histogram: None,
                    revision: 2,
                },
                // Current incomplete second (sec 10) must be excluded by `time < date_trunc('second', now())`
                StatRow {
                    time: sec(10),
                    name: "uniserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 99.0,
                    histogram: None,
                    revision: 4,
                },
            ],
            events: Vec::new(),
        };

        let window = "name = 'uniserve_requests_held' \
                      AND CAST(time AS BIGINT) > CAST(now() AS BIGINT) - 3000000000 \
                      AND time < date_trunc('second', now())";
        let stated = execute_at(
            &format!("SELECT 1 AS stated FROM stats WHERE {window} LIMIT 1"),
            &snap,
            now_ns,
        )
        .unwrap();
        assert_eq!(stated, vec![json!({"stated": 1})]);

        let rows = execute_at(
            &format!(
                "SELECT CAST(time AS BIGINT) AS time, labels, value FROM stats \
                 WHERE {window} AND labels['replica'] = '0' \
                 AND time = (SELECT max(time) FROM stats \
                 WHERE {window} AND labels['replica'] = '0') \
                 ORDER BY revision"
            ),
            &snap,
            now_ns,
        )
        .unwrap();
        assert_eq!(
            rows,
            vec![
                json!({"time": sec(9), "labels": {"replica": "0"}, "value": 2.0}),
                json!({"time": sec(9), "labels": {"replica": "0"}, "value": 4.0}),
            ]
        );
    }

    #[test]
    fn admin_py_counter_query_returns_single_null_row_when_empty() {
        let snap = sample_snapshot();
        let matched = execute(
            "SELECT sum(value) AS total FROM stats WHERE name = 'uniserve_requests_total' AND TRUE",
            &snap,
        )
        .unwrap();
        assert_eq!(matched, vec![json!({"total": 8.0})]);

        let empty = execute(
            "SELECT sum(value) AS total FROM stats \
             WHERE name = 'uniserve_requests_total' AND labels['mode'] = 'eager'",
            &snap,
        )
        .unwrap();
        assert_eq!(empty, vec![json!({"total": null})]);
    }

    #[test]
    fn admin_py_events_query_uses_exact_i64_filter_and_order_by_ordinal() {
        // Two timestamps differing by only 1 nanosecond (indistinguishable in f64!).
        let after: i64 = 1_795_588_000_000_000_100;
        let t_first: i64 = after + 1;
        let t_second: i64 = after + 2;
        let snap = Snapshot {
            stats: Vec::new(),
            events: vec![
                EventRow {
                    id: 1,
                    time: after,
                    kind: "request".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    fields: BTreeMap::from([("seq".to_owned(), "0".to_owned())]),
                    revision: 1,
                },
                EventRow {
                    id: 3,
                    time: t_second,
                    kind: "request".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    fields: BTreeMap::from([("seq".to_owned(), "2".to_owned())]),
                    revision: 1,
                },
                EventRow {
                    id: 2,
                    time: t_first,
                    kind: "request".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    fields: BTreeMap::from([("seq".to_owned(), "1".to_owned())]),
                    revision: 1,
                },
            ],
        };

        let sql = format!(
            "SELECT CAST(time AS BIGINT) AS time, labels, fields FROM events \
             WHERE kind = 'request' AND labels['replica'] = '0' \
             AND CAST(time AS BIGINT) > {after} ORDER BY 1"
        );
        let rows = execute(&sql, &snap).unwrap();
        assert_eq!(
            rows,
            vec![
                json!({"time": t_first, "labels": {"replica": "0"}, "fields": {"seq": "1"}}),
                json!({"time": t_second, "labels": {"replica": "0"}, "fields": {"seq": "2"}}),
            ]
        );
    }
}
