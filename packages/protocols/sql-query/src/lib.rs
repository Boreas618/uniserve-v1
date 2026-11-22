//! Read-only SQL query engine over the daemon's two observation tables (`stats` and `events`),
//! registered as a byte-stream [`Handler`](evoserve::handler::Handler) at `/admin/query`.
//!
//! Compiles to `wasm32-unknown-unknown` with zero DataFusion or Arrow dependency.

pub mod engine;
pub mod parser;

use std::collections::BTreeSet;

use serde_json::{Value, json};
use evoserve::handler::{Handler, Output, http};
use evoserve::request::{Action, Request};

pub use engine::{
    EventRow, HistogramBucket, HistogramValue, Snapshot, StatRow, execute, execute_at,
    execute_statement,
};
use parser::{BinaryOp, Expr, SelectItem, SelectStmt, Statement};

/// The `/admin/query` SQL handler.
pub struct SqlQuery;

/// Registers the `/admin/query` SQL handler.
pub fn register() {
    evoserve::register::handler("/admin/query", SqlQuery);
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

fn rows_response(rows: Vec<Value>) -> http::Response {
    http::Response::new(200)
        .header("content-type", "application/json")
        .body(Value::Array(rows).to_string().into_bytes())
}

/// Whether `req` asks for its rows as server-sent events (HTML Living Standard, "Server-sent
/// events"), the media type `text/event-stream`.
fn wants_event_stream(req: &http::Request) -> bool {
    req.header("accept")
        .is_some_and(|accept| accept.contains("text/event-stream"))
}

/// The head of a subscription's response: an event stream whose messages are the chunks of a
/// chunked body (RFC 9112, section 7.1), since the stream has no length.
fn event_stream_head() -> Vec<u8> {
    http::Response::new(200)
        .header("content-type", "text/event-stream")
        .header("cache-control", "no-cache")
        .to_http1_stream_head()
}

/// The extra field of a subscription's request that keeps its statement.
const STATEMENT: &str = "q";

/// The subscription an `/admin/query` request with `Accept: text/event-stream` asks for
/// ([`Request::subscribe`]): its statement, which must read `events` alone, is kept as the
/// request's extra field `q`; the subscription starts after the event its `Last-Event-ID` names
/// (from the oldest event the store keeps without one, or with one that is no event identity),
/// and reads the event kinds its statement's `kind` predicates admit.
///
/// # Errors
///
/// The response refusing the request: a request without a statement, a statement that does not
/// parse, or one that reads another table than `events`, or none, is responded to `400`.
pub fn subscribe(req: &http::Request) -> Result<Request, http::Response> {
    let sql = extract_sql(req)?;
    let stmt = parser::parse(&sql).map_err(|error| error_response(400, "sql_error", error))?;
    let demand = TableDemand::for_statement(&stmt);
    if !demand.events || demand.stats {
        return Err(error_response(
            400,
            "invalid_subscription",
            "a statement followed as server-sent events reads the table `events` alone",
        ));
    }

    // An identity that is no number is no event of the store's: the stream starts from the
    // oldest event, as it does for a client that names none.
    let after = req
        .header("last-event-id")
        .and_then(|id| id.trim().parse::<u64>().ok())
        .unwrap_or(0);
    let kinds = demand
        .event_kinds
        .map(|kinds| kinds.into_iter().collect())
        .unwrap_or_default();

    Ok(Request::subscribe(event_stream_head(), after, kinds).with_extra(STATEMENT, sql))
}

/// The response of a subscription (`request`, which [`subscribe`] made) to one batch of the
/// events it reads, `snapshot.events`: one server-sent event whose `data:` is the statement's
/// rows over the batch, as a JSON array, and whose `id:` is the identity of the batch's last
/// event, as one chunk of the response's body; nothing when the rows are none. A statement that
/// fails over the batch ends the response with its error ([`notify_failed`]).
pub fn notify(request: &Request, snapshot: &Snapshot) -> evoserve::handler::Response {
    let Some(last) = snapshot.events.iter().map(|event| event.id).max() else {
        return evoserve::handler::Response::more(Vec::new());
    };
    let rows = request
        .extra(STATEMENT)
        .ok_or_else(|| "the subscription states no statement".to_owned())
        .and_then(|sql| execute(&sql, snapshot));

    match rows {
        Ok(rows) if rows.is_empty() => evoserve::handler::Response::more(Vec::new()),
        Ok(rows) => {
            // A JSON text holds no raw line break, so the rows are one `data:` line.
            let message = format!("id: {last}\ndata: {}\n\n", Value::Array(rows));
            evoserve::handler::Response::more(http::encode_chunk(message.as_bytes()))
        }
        Err(error) => notify_failed(&error),
    }
}

/// The end of a subscription's response that failed with `error`: an `error` event whose
/// `data:` is the error document, then the body's last chunk.
fn notify_failed(error: &str) -> evoserve::handler::Response {
    let document = json!({ "error": { "code": "sql_error", "message": error } });
    let message = format!("event: error\ndata: {document}\n\n");
    let mut bytes = http::encode_chunk(message.as_bytes());
    bytes.extend_from_slice(http::FINAL_CHUNK);

    evoserve::handler::Response::finished(bytes)
}

impl SqlQuery {
    /// Executes `/admin/query` against `snapshot` and formats its JSON response.
    pub fn handle_http(&self, req: &http::Request, snapshot: &Snapshot) -> http::Response {
        let sql = match extract_sql(req) {
            Ok(sql) => sql,
            Err(resp) => return resp,
        };
        let rows = match execute(&sql, snapshot) {
            Ok(rows) => rows,
            Err(error) => return error_response(400, "sql_error", error),
        };
        rows_response(rows)
    }
}

/// Which observation tables and pushed-down filter literals a parsed SQL statement needs.
#[derive(Clone, Debug, PartialEq, Eq)]
struct TableDemand {
    stats: bool,
    stats_names: Option<BTreeSet<String>>,
    events: bool,
    event_kinds: Option<BTreeSet<String>>,
}

impl Default for TableDemand {
    fn default() -> Self {
        Self {
            stats: false,
            stats_names: Some(BTreeSet::new()),
            events: false,
            event_kinds: Some(BTreeSet::new()),
        }
    }
}

impl TableDemand {
    fn for_statement(stmt: &Statement) -> Self {
        let mut demand = Self::default();
        if let Statement::Select(select) = stmt {
            demand.visit_select(select);
        }
        demand
    }

    fn visit_select(&mut self, select: &SelectStmt) {
        match select.from.as_deref().map(str::to_ascii_lowercase).as_deref() {
            Some("stats") => {
                self.stats = true;
                match extract_column_literals(select.filter.as_ref(), "name") {
                    Some(names) => {
                        if let Some(acc) = &mut self.stats_names {
                            acc.extend(names);
                        }
                    }
                    None => self.stats_names = None,
                }
            }
            Some("events") => {
                self.events = true;
                match extract_column_literals(select.filter.as_ref(), "kind") {
                    Some(kinds) => {
                        if let Some(acc) = &mut self.event_kinds {
                            acc.extend(kinds);
                        }
                    }
                    None => self.event_kinds = None,
                }
            }
            _ => {}
        }
        for item in &select.projection {
            if let SelectItem::Expr { expr, .. } = item {
                self.visit_expr(expr);
            }
        }
        if let Some(filter) = &select.filter {
            self.visit_expr(filter);
        }
        for expr in &select.group_by {
            self.visit_expr(expr);
        }
        for item in &select.order_by {
            self.visit_expr(&item.expr);
        }
    }

    fn visit_expr(&mut self, expr: &Expr) {
        match expr {
            Expr::ScalarSubquery(sub) => self.visit_select(sub),
            Expr::MapIndex { map, key } => {
                self.visit_expr(map);
                self.visit_expr(key);
            }
            Expr::Unary { expr, .. }
            | Expr::IsNull { expr, .. }
            | Expr::Cast { expr, .. } => self.visit_expr(expr),
            Expr::Binary { left, right, .. } => {
                self.visit_expr(left);
                self.visit_expr(right);
            }
            Expr::InList { expr, list, .. } => {
                self.visit_expr(expr);
                for item in list {
                    self.visit_expr(item);
                }
            }
            Expr::Call { args, .. } => {
                for arg in args {
                    self.visit_expr(arg);
                }
            }
            Expr::Null | Expr::Bool(_) | Expr::Int(_) | Expr::Float(_) | Expr::String(_) | Expr::Ident(_) => {}
        }
    }
}

fn is_ident(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Ident(ident) if ident.eq_ignore_ascii_case(name))
}

/// Extracts a sound finite superset of string literal values that `column` must equal for `filter`
/// to hold, or `None` when the predicate does not constrain `column` to string literals.
fn extract_column_literals(filter: Option<&Expr>, column: &str) -> Option<BTreeSet<String>> {
    let expr = filter?;
    match expr {
        Expr::Binary {
            left,
            op: BinaryOp::And,
            right,
        } => extract_column_literals(Some(left), column)
            .or_else(|| extract_column_literals(Some(right), column)),
        Expr::Binary {
            left,
            op: BinaryOp::Or,
            right,
        } => {
            let mut lhs = extract_column_literals(Some(left), column)?;
            let rhs = extract_column_literals(Some(right), column)?;
            lhs.extend(rhs);
            Some(lhs)
        }
        Expr::Binary {
            left,
            op: BinaryOp::Eq,
            right,
        } => {
            if is_ident(left, column)
                && let Expr::String(lit) = right.as_ref()
            {
                return Some(BTreeSet::from([lit.clone()]));
            }
            if is_ident(right, column)
                && let Expr::String(lit) = left.as_ref()
            {
                return Some(BTreeSet::from([lit.clone()]));
            }
            None
        }
        Expr::InList {
            expr,
            list,
            negated: false,
        } if is_ident(expr, column) && !list.is_empty() => {
            let mut out = BTreeSet::new();
            for item in list {
                let Expr::String(lit) = item else {
                    return None;
                };
                out.insert(lit.clone());
            }
            Some(out)
        }
        _ => None,
    }
}

fn load_snapshot_for(stmt: &Statement) -> Result<Snapshot, String> {
    let demand = TableDemand::for_statement(stmt);
    let stats = if demand.stats {
        let names: Vec<String> = demand
            .stats_names
            .map(|set| set.into_iter().collect())
            .unwrap_or_default();
        let bytes = evoserve::base::observation_stats(&names)
            .map_err(|err| format!("failed to read stats snapshot: {err}"))?;
        serde_json::from_slice::<Vec<StatRow>>(&bytes)
            .map_err(|err| format!("failed to decode stats snapshot: {err}"))?
    } else {
        Vec::new()
    };
    let events = if demand.events {
        let kinds: Vec<String> = demand
            .event_kinds
            .map(|set| set.into_iter().collect())
            .unwrap_or_default();
        load_events(&kinds)?
    } else {
        Vec::new()
    };
    Ok(Snapshot { stats, events })
}

/// The `events` rows of the kinds `kinds` (every kind when empty) the base hands the handler:
/// the rows a request may read, or the batch a subscription responds to.
fn load_events(kinds: &[String]) -> Result<Vec<EventRow>, String> {
    let bytes = evoserve::base::observation_events(kinds, 0, 65_536)
        .map_err(|err| format!("failed to read events snapshot: {err}"))?;
    serde_json::from_slice::<Vec<EventRow>>(&bytes)
        .map_err(|err| format!("failed to decode events snapshot: {err}"))
}

impl Handler for SqlQuery {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, req)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        if wants_event_stream(&req) {
            let request =
                subscribe(&req).unwrap_or_else(|refusal| Request::reply(refusal.to_http1_bytes()));
            return Ok(Some((consumed, request)));
        }

        let response = match extract_sql(&req) {
            Err(resp) => resp,
            Ok(sql) => match parser::parse(&sql) {
                Err(error) => error_response(400, "sql_error", error),
                Ok(stmt) => match load_snapshot_for(&stmt) {
                    Err(error) => error_response(500, "snapshot_error", error),
                    Ok(snapshot) => match execute_statement(&stmt, &snapshot) {
                        Ok(rows) => rows_response(rows),
                        Err(error) => error_response(400, "sql_error", error),
                    },
                },
            },
        };
        Ok(Some((consumed, Request::reply(response.to_http1_bytes()))))
    }

    /// A reply's bytes, or a subscription's response to the batch of events the base hands the
    /// call ([`notify`]).
    fn respond(&self, request: &Request, _outputs: &[Output]) -> evoserve::handler::Response {
        match request.action() {
            Some(Action::Reply(bytes)) => evoserve::handler::Response::finished(bytes.clone()),
            Some(Action::Subscribe { kinds, .. }) => match load_events(kinds) {
                Ok(events) => notify(
                    request,
                    &Snapshot {
                        stats: Vec::new(),
                        events,
                    },
                ),
                // A batch that cannot be read ends the stream as a failing statement does.
                Err(error) => notify_failed(&error),
            },
            _ => evoserve::handler::Response::finished(Vec::new()),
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
                    name: "evoserve_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 3.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    name: "evoserve_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "1".to_owned())]),
                    value: 5.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    name: "evoserve_kv_cache_usage_ratio".to_owned(),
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
             WHERE name = 'evoserve_requests_total' \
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

    /// An event row of `kind` with the identity `id`, finished for `reason` when it is a request.
    fn event(id: u64, kind: &str, reason: &str) -> EventRow {
        EventRow {
            id,
            time: 1_000_000_000 + i64::try_from(id).unwrap(),
            kind: kind.to_owned(),
            labels: BTreeMap::new(),
            fields: BTreeMap::from([("finish_reason".to_owned(), reason.to_owned())]),
            revision: 1,
        }
    }

    /// A batch of `events` as the base hands a subscription's handler.
    fn batch(events: Vec<EventRow>) -> Snapshot {
        Snapshot {
            stats: Vec::new(),
            events,
        }
    }

    /// An `/admin/query` request for the rows of `sql` as server-sent events, resuming after the
    /// event `last_event_id` when it names one.
    fn subscription_request(sql: &str, last_event_id: Option<&str>) -> http::Request {
        let mut headers = vec![("accept".to_owned(), "text/event-stream".to_owned())];
        if let Some(id) = last_event_id {
            headers.push(("last-event-id".to_owned(), id.to_owned()));
        }
        http::Request::new("POST", "/admin/query", headers, sql.as_bytes().to_vec())
    }

    /// The server-sent events of a chunk of a chunked body (`<size hex>\r\n<data>\r\n`), and
    /// whether the body's last chunk follows it.
    fn chunk_text(bytes: &[u8]) -> (String, bool) {
        let text = std::str::from_utf8(bytes).unwrap();
        let (size, rest) = text.split_once("\r\n").unwrap();
        let size = usize::from_str_radix(size, 16).unwrap();
        let (data, after) = rest.split_at(size);
        let last = match after {
            "\r\n" => false,
            "\r\n0\r\n\r\n" => true,
            other => panic!("a chunk followed by {other:?}"),
        };
        (data.to_owned(), last)
    }

    /// A subscription's response starts with an event stream's head, and each batch of events
    /// is one message: the statement's rows over that batch alone, named by the batch's last
    /// event, which a reconnecting client resumes after.
    #[test]
    fn a_subscription_sends_one_message_per_batch_named_by_its_last_event() {
        let sql = "SELECT fields['finish_reason'] AS reason FROM events WHERE kind = 'request'";
        let request = subscribe(&subscription_request(sql, Some("7"))).unwrap();
        let Some(Action::Subscribe { head, after, kinds }) = request.action() else {
            panic!("{request:?}");
        };
        let head = std::str::from_utf8(head).unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(head.contains("content-type: text/event-stream\r\n"), "{head}");
        assert!(head.contains("transfer-encoding: chunked\r\n"), "{head}");
        assert!(!head.contains("content-length"), "{head}");
        assert_eq!(*after, 7);
        assert_eq!(kinds, &["request".to_owned()]);
        let request = request.accepted();

        let first = notify(
            &request,
            &batch(vec![event(8, "request", "stop"), event(9, "request", "length")]),
        );
        assert!(!first.finished);
        assert_eq!(
            chunk_text(&first.bytes),
            (
                "id: 9\ndata: [{\"reason\":\"stop\"},{\"reason\":\"length\"}]\n\n".to_owned(),
                false
            )
        );

        let second = notify(&request, &batch(vec![event(12, "request", "abort")]));
        assert!(!second.finished);
        assert_eq!(
            chunk_text(&second.bytes),
            ("id: 12\ndata: [{\"reason\":\"abort\"}]\n\n".to_owned(), false)
        );
    }

    /// A batch whose rows are none sends nothing and keeps the stream open; a client naming no
    /// event, or an identity that is no number, starts from the oldest event.
    #[test]
    fn a_batch_of_no_rows_sends_nothing() {
        let request = subscribe(&subscription_request(
            "SELECT kind FROM events WHERE labels['replica'] = '3'",
            Some("not-an-id"),
        ))
        .unwrap();
        assert!(matches!(
            request.action(),
            Some(Action::Subscribe { after: 0, kinds, .. }) if kinds.is_empty()
        ));

        for events in [Vec::new(), vec![event(1, "log", "")]] {
            let response = notify(&request, &batch(events));
            assert!(response.bytes.is_empty());
            assert!(!response.finished);
        }
    }

    /// A statement that fails over a batch ends the stream with its error: an `error` event
    /// carrying the error document, then the body's last chunk.
    #[test]
    fn a_statement_failing_over_a_batch_ends_the_stream_with_its_error() {
        let request = subscribe(&subscription_request(
            "SELECT no_such_function(kind) AS k FROM events",
            None,
        ))
        .unwrap();

        // No batch evaluated the statement yet: nothing has failed.
        assert!(notify(&request, &batch(Vec::new())).bytes.is_empty());

        let failed = notify(&request, &batch(vec![event(1, "request", "stop")]));
        assert!(failed.finished);
        let (text, last) = chunk_text(&failed.bytes);
        assert!(last);
        let data = text
            .strip_prefix("event: error\ndata: ")
            .and_then(|data| data.strip_suffix("\n\n"))
            .unwrap_or_else(|| panic!("{text:?}"));
        let document: Value = serde_json::from_str(data).unwrap();
        assert_eq!(document["error"]["code"], "sql_error");
        assert!(
            document["error"]["message"]
                .as_str()
                .unwrap()
                .to_ascii_lowercase()
                .contains("no_such_function"),
            "{document}"
        );
    }

    /// A subscription reads `events` alone: a statement of another table, of none, or that does
    /// not parse is refused before the stream starts.
    #[test]
    fn a_subscription_to_another_table_is_refused() {
        for sql in [
            "SELECT name FROM stats",
            "SELECT kind FROM events WHERE time > (SELECT max(time) FROM stats)",
            "SELECT 1 AS one",
            "SELECT FROM",
        ] {
            let refusal = subscribe(&subscription_request(sql, None)).unwrap_err();
            assert_eq!(refusal.status(), 400, "{sql}");
        }
    }

    #[test]
    fn http_handler_accepts_get_and_post_queries_and_formats_json() {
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
                    name: "evoserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 1.0,
                    histogram: None,
                    revision: 1,
                },
                // Latest whole second (sec 9), two revisions out of order to test ORDER BY revision
                StatRow {
                    time: sec(9),
                    name: "evoserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 4.0,
                    histogram: None,
                    revision: 3,
                },
                StatRow {
                    time: sec(9),
                    name: "evoserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 2.0,
                    histogram: None,
                    revision: 2,
                },
                // Current incomplete second (sec 10) must be excluded by `time < date_trunc('second', now())`
                StatRow {
                    time: sec(10),
                    name: "evoserve_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 99.0,
                    histogram: None,
                    revision: 4,
                },
            ],
            events: Vec::new(),
        };

        let window = "name = 'evoserve_requests_held' \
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
            "SELECT sum(value) AS total FROM stats WHERE name = 'evoserve_requests_total' AND TRUE",
            &snap,
        )
        .unwrap();
        assert_eq!(matched, vec![json!({"total": 8.0})]);

        let empty = execute(
            "SELECT sum(value) AS total FROM stats \
             WHERE name = 'evoserve_requests_total' AND labels['mode'] = 'eager'",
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

    #[test]
    fn table_demand_pushes_down_table_and_literal_filters_soundly() {
        let demand = |sql: &str| TableDemand::for_statement(&parser::parse(sql).unwrap());

        let show = demand("SHOW TABLES");
        assert!(!show.stats && !show.events);

        let clock = demand("SELECT CAST(now() AS BIGINT) AS now");
        assert!(!clock.stats && !clock.events);

        let gauge = demand(
            "SELECT labels, value FROM stats \
             WHERE name = 'evoserve_requests_admitted_total' \
             AND time = (SELECT MAX(time) FROM stats WHERE name = 'evoserve_requests_admitted_total')",
        );
        assert!(gauge.stats && !gauge.events);
        assert_eq!(
            gauge.stats_names,
            Some(BTreeSet::from(["evoserve_requests_admitted_total".to_owned()]))
        );

        let ev = demand(
            "SELECT kind FROM events WHERE kind IN ('request', 'process') AND revision > 0",
        );
        assert!(!ev.stats && ev.events);
        assert_eq!(
            ev.event_kinds,
            Some(BTreeSet::from(["process".to_owned(), "request".to_owned()]))
        );

        // Unconstrained OR must fall back to loading all stats rows.
        let wide = demand("SELECT value FROM stats WHERE name = 'a' OR value > 1");
        assert!(wide.stats && wide.stats_names.is_none());

        // Subquery appearing before the outer `name` equality still pushes down cleanly.
        let subquery_first = demand(
            "SELECT value FROM stats \
             WHERE time = (SELECT max(time) FROM stats WHERE name = 'evoserve_requests_held') \
             AND name = 'evoserve_requests_held'",
        );
        assert!(subquery_first.stats && !subquery_first.events);
        assert_eq!(
            subquery_first.stats_names,
            Some(BTreeSet::from(["evoserve_requests_held".to_owned()]))
        );
    }

    #[test]
    fn scalar_subquery_pre_evaluates_once_in_linear_time_over_2000_rows() {
        let base_ns: i64 = 1_795_600_000_000_000_000;
        let mut stats = Vec::with_capacity(2_000);
        for i in 0..2_000i64 {
            let name = if i % 2 == 0 {
                "evoserve_requests_held"
            } else {
                "evoserve_requests_in_flight"
            };
            stats.push(StatRow {
                time: base_ns + (i / 4) * 1_000_000_000,
                name: name.to_owned(),
                labels: BTreeMap::from([("replica".to_owned(), (i % 4).to_string())]),
                value: i as f64,
                histogram: None,
                revision: 1,
            });
        }
        let snap = Snapshot {
            stats,
            events: Vec::new(),
        };

        let start = std::time::Instant::now();
        let rows = execute(
            "SELECT CAST(time AS BIGINT) AS time, value, \
                    (SELECT max(time) FROM stats WHERE name = 'evoserve_requests_held') AS latest \
             FROM stats \
             WHERE name = 'evoserve_requests_held' \
               AND time = (SELECT max(time) FROM stats WHERE name = 'evoserve_requests_held') \
             ORDER BY value ASC",
            &snap,
        )
        .unwrap();
        let elapsed = start.elapsed();

        let expected_max = base_ns + 499 * 1_000_000_000;
        assert_eq!(
            rows,
            vec![
                json!({"time": expected_max, "value": 1996.0, "latest": expected_max}),
                json!({"time": expected_max, "value": 1998.0, "latest": expected_max}),
            ]
        );
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "scalar subquery took {elapsed:?}, expected linear pre-evaluation"
        );

        // Nested scalar subquery (second-latest timestamp) also resolves cleanly in linear time.
        let nested = execute(
            "SELECT value FROM stats \
             WHERE name = 'evoserve_requests_held' \
               AND time = (SELECT max(time) FROM stats \
                           WHERE name = 'evoserve_requests_held' \
                             AND time < (SELECT max(time) FROM stats \
                                         WHERE name = 'evoserve_requests_held')) \
             ORDER BY value ASC",
            &snap,
        )
        .unwrap();
        assert_eq!(nested, vec![json!({"value": 1992.0}), json!({"value": 1994.0})]);
    }
}
