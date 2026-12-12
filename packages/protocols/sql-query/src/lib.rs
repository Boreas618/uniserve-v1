//! Read-only SQL query engine over the daemon's two observation tables (`stats` and `events`),
//! registered as a byte-stream [`Handler`](hlse::handler::Handler) at `/admin/query`.
//!
//! Compiles to `wasm32-unknown-unknown` with zero DataFusion or Arrow dependency.

pub mod engine;
pub mod parser;

use std::cell::Cell;
use std::collections::BTreeSet;

use hlse::handler::{
    Declaration, ExecutionLane, Handler, ListenerScope, Output, UnavailableRoute, http,
};
use hlse::request::{Action, Request};
use serde_json::{Map, Value, json};

pub use engine::{
    EventRow, Histogram, QueryError, Rows, Snapshot, StatRow, TableProvider, event_columns,
    execute, execute_at, execute_statement,
};
use parser::{Expr, SelectItem, SelectStmt, Statement};

/// The `/admin/query` SQL handler.
pub struct SqlQuery;

/// Registers the `/admin/query` SQL handler.
pub fn register() {
    hlse::register::protocol::handler("/admin/query", SqlQuery);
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

/// The value of the field `key` of the form-encoded `query` (`application/x-www-form-urlencoded`,
/// as the WHATWG URL standard parses it).
fn extract_query_param(query: &str, key: &str) -> Option<String> {
    form_urlencoded::parse(query.as_bytes())
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.into_owned())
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
            let raw = std::str::from_utf8(req.body()).map_err(|e| {
                error_response(400, "invalid_utf8", format!("body is not UTF-8: {e}"))
            })?;
            if ct.starts_with("application/x-www-form-urlencoded") {
                return extract_query_param(raw, "q")
                    .filter(|q| !q.trim().is_empty())
                    .ok_or_else(|| error_response(400, "invalid_query", "missing form field `q`"));
            }
            if ct.starts_with("application/json") {
                return serde_json::from_str::<Value>(raw)
                    .ok()
                    .and_then(|document| document.get("q")?.as_str().map(str::to_owned))
                    .filter(|q| !q.trim().is_empty())
                    .ok_or_else(|| {
                        error_response(
                            400,
                            "invalid_query",
                            "a JSON body is an object whose string `q` is the statement",
                        )
                    });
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

/// The `200` response whose body is `rows` as a JSON array of objects.
fn rows_response(rows: Rows) -> http::Response {
    http::Response::new(200)
        .header("content-type", "application/json")
        .body(rows.into_json_array())
}

/// The response refusing a statement for `error`: `400` for a statement that is wrong, `500` for
/// rows the store could not read, `507` for a result beyond the instance's memory.
fn query_error_response(error: QueryError) -> http::Response {
    match error {
        QueryError::Query(error) => error_response(400, "sql_error", error),
        QueryError::Storage(failure) => error_response(500, "snapshot_error", failure),
        QueryError::Capacity(error) => error_response(507, "result_too_large", error),
    }
}

/// The HTTP/1.1 bytes of the `200` response whose body is `rows` as a JSON array of objects,
/// assembled in the array's own buffer: the head moves in front of the body instead of the body
/// being copied after the head, so the instance holds the result's bytes once while it replies,
/// not twice. A buffer that cannot take the head refuses the result as one beyond the instance's
/// memory ([`QueryError::Capacity`]).
fn rows_reply(rows: Rows) -> Vec<u8> {
    let count = rows.len();
    let mut bytes = rows.into_json_array();
    let body = bytes.len();
    let head = http::Response::new(200)
        .header("content-type", "application/json")
        .header("content-length", body.to_string())
        .to_http1_bytes();

    if bytes.try_reserve_exact(head.len()).is_err() {
        drop(bytes);
        let refusal = QueryError::Capacity(format!(
            "the response of {count} rows ({body} bytes of JSON) does not fit in the memory of \
             the query handler's instance; select fewer rows with WHERE or LIMIT, or fewer columns"
        ));
        return query_error_response(refusal).to_http1_bytes();
    }
    bytes.resize(body + head.len(), 0);
    bytes.copy_within(..body, head.len());
    bytes[..head.len()].copy_from_slice(&head);
    bytes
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
    http::sse::head().to_http1_stream_head()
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
/// fails over the batch ends the response with its error (`notify_failed`).
pub fn notify(request: &Request, snapshot: &Snapshot) -> hlse::handler::Response {
    let Some(last) = snapshot.events.iter().map(|event| event.id).max() else {
        return hlse::handler::Response::more(Vec::new());
    };
    let rows = request
        .extra(STATEMENT)
        .ok_or_else(|| "the subscription states no statement".to_owned())
        .and_then(|sql| execute(&sql, snapshot));

    match rows {
        Ok(rows) if rows.is_empty() => hlse::handler::Response::more(Vec::new()),
        Ok(rows) => {
            let mut message = Vec::new();
            let rows = rows.into_json_array();
            http::sse::event(&mut message, None, Some(&last.to_string()), &rows);
            hlse::handler::Response::more(http::encode_chunk(&message))
        }
        Err(error) => notify_failed(&error),
    }
}

/// The end of a subscription's response that failed with `error`: an `error` event whose
/// `data:` is the error document, then the body's last chunk.
fn notify_failed(error: &str) -> hlse::handler::Response {
    let document = json!({ "error": { "code": "sql_error", "message": error } });
    let mut message = Vec::new();
    http::sse::event(
        &mut message,
        Some("error"),
        None,
        document.to_string().as_bytes(),
    );
    let mut bytes = http::encode_chunk(&message);
    bytes.extend_from_slice(http::FINAL_CHUNK);

    hlse::handler::Response::finished(bytes)
}

impl SqlQuery {
    /// Executes `/admin/query` over `tables` and formats its JSON response.
    pub fn handle_http(&self, req: &http::Request, tables: &dyn TableProvider) -> http::Response {
        let sql = match extract_sql(req) {
            Ok(sql) => sql,
            Err(resp) => return resp,
        };
        let rows = match parser::parse(&sql)
            .map_err(QueryError::Query)
            .and_then(|stmt| execute_statement(&stmt, tables))
        {
            Ok(rows) => rows,
            Err(error) => return query_error_response(error),
        };
        rows_response(rows)
    }
}

/// The observation store as the base lends it to the request's handler: each scan of a table
/// reads it through a cursor of its own, a message of rows at a time
/// (`hlse::base::fetch_stats`, `hlse::base::fetch_events`).
#[derive(Default)]
struct Observation {
    /// The number the next scan gives its cursor.
    next_cursor: Cell<u32>,
}

impl TableProvider for Observation {
    fn scan(
        &self,
        table: &str,
        filter: &[String],
        visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), QueryError>,
    ) -> Result<(), QueryError> {
        let table = table.to_ascii_lowercase();
        if table != "stats" && table != "events" {
            return Err(QueryError::Query(format!(
                "unknown table `{table}` (expected `stats` or `events`)"
            )));
        }
        let cursor = self.next_cursor.get();
        self.next_cursor.set(cursor.wrapping_add(1));
        loop {
            let batch = if table == "stats" {
                hlse::base::fetch_stats(cursor, filter)
            } else {
                hlse::base::fetch_events(cursor, filter)
            }
            .map_err(|err| QueryError::Storage(format!("failed to read {table}: {err}")))?;

            // Each row is visited as it is decoded. An error of the statement's over a row is
            // returned directly; any decoder error indicates corrupt storage output.
            let mut statement_error = None;
            let read = engine::decode_rows(&table, &batch, &mut |row| match visit(row) {
                Ok(()) => Ok(()),
                Err(error) => {
                    let message = error.to_string();
                    statement_error = Some(error);
                    Err(message)
                }
            });
            let read = match (read, statement_error) {
                (_, Some(error)) => return Err(error),
                (Ok(read), None) => read,
                (Err(error), None) => {
                    return Err(QueryError::Storage(format!(
                        "failed to decode {table}: {error}"
                    )));
                }
            };

            // A cursor that read every row answers none.
            if read == 0 {
                return Ok(());
            }
        }
    }
}

/// Which observation tables a parsed SQL statement reads, and the event kinds its reads of
/// `events` admit (`None` when some read admits every kind): what a subscription checks of its
/// statement and pushes down to the events it is notified of ([`subscribe`]).
#[derive(Clone, Debug, PartialEq, Eq)]
struct TableDemand {
    stats: bool,
    events: bool,
    event_kinds: Option<BTreeSet<String>>,
}

impl Default for TableDemand {
    fn default() -> Self {
        Self {
            stats: false,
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
        match select
            .from
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("stats") => self.stats = true,
            Some("events") => {
                self.events = true;
                match engine::extract_column_literals(select.filter.as_ref(), "kind") {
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
            Expr::Unary { expr, .. } | Expr::IsNull { expr, .. } | Expr::Cast { expr, .. } => {
                self.visit_expr(expr)
            }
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
            Expr::Null
            | Expr::Bool(_)
            | Expr::Int(_)
            | Expr::Float(_)
            | Expr::String(_)
            | Expr::Ident(_) => {}
        }
    }
}

/// The `events` rows of the kinds `kinds` (every kind when empty) the base hands the handler:
/// the rows a request may read, or the batch a subscription responds to.
fn load_events(kinds: &[String]) -> Result<Vec<EventRow>, String> {
    let bytes = hlse::base::observation_events(kinds, 0, 65_536)
        .map_err(|err| format!("failed to read events snapshot: {err}"))?;
    serde_json::from_slice::<Vec<EventRow>>(&bytes)
        .map_err(|err| format!("failed to decode events snapshot: {err}"))
}

impl Handler for SqlQuery {
    fn declare(&self) -> Declaration {
        Declaration {
            listener: ListenerScope::AdminOnly,
            admin_prefixes: vec!["/admin".to_owned()],
            lane: ExecutionLane::QueryPool,
            unavailable_routes: vec![UnavailableRoute {
                path: "/admin/query".to_owned(),
                message: "the deployment's query package (sql-query) is not serving: \
                          no engine of the deployment serves now"
                    .to_owned(),
            }],
            ..Declaration::default()
        }
    }

    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        let Some((consumed, req)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        if wants_event_stream(&req) {
            let request =
                subscribe(&req).unwrap_or_else(|refusal| Request::reply(refusal.to_http1_bytes()));
            return Ok(Some((consumed, request)));
        }

        let reply = match extract_sql(&req) {
            Err(resp) => resp.to_http1_bytes(),
            Ok(sql) => match parser::parse(&sql) {
                Err(error) => error_response(400, "sql_error", error).to_http1_bytes(),
                Ok(stmt) => match execute_statement(&stmt, &Observation::default()) {
                    Ok(rows) => rows_reply(rows),
                    Err(error) => query_error_response(error).to_http1_bytes(),
                },
            },
        };
        Ok(Some((consumed, Request::reply(reply))))
    }

    /// A reply's bytes, or a subscription's response to the batch of events the base hands the
    /// call ([`notify`]).
    fn respond(&self, request: &Request, _outputs: &[Output]) -> hlse::handler::Response {
        match request.action() {
            Some(Action::Reply(bytes)) => hlse::handler::Response::finished(bytes.clone()),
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
            _ => hlse::handler::Response::finished(Vec::new()),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    /// The instant the tests' base clock reads, nanoseconds since the UNIX epoch.
    const NOW: u64 = 1_800_000_000_000_000_000;

    /// Runs `call` with a base whose clock reads [`NOW`], as the endpoint runs in its module.
    fn on_clock<R>(call: impl FnOnce() -> R) -> R {
        let mut base = hlse_testing::Base::default();
        base.at(NOW);
        base.run(call)
    }

    /// The rows of a result as the response's body states them, a JSON array of objects.
    fn values(rows: Rows) -> Vec<Value> {
        serde_json::from_slice(&rows.into_json_array()).expect("a JSON array")
    }

    /// The rows of `sql` over `snapshot` as the endpoint executes it, `now()` reading the
    /// base's clock.
    fn execute(sql: &str, snapshot: &Snapshot) -> Result<Vec<Value>, String> {
        on_clock(|| super::execute(sql, snapshot)).map(values)
    }

    /// The rows of `sql` over `tables` with `now()` pinned to `now_ns`.
    fn execute_at(
        sql: &str,
        tables: &dyn TableProvider,
        now_ns: i64,
    ) -> Result<Vec<Value>, String> {
        super::execute_at(sql, tables, now_ns).map(values)
    }

    /// A subscription's response to `snapshot`, its statement's `now()` reading the base's clock.
    fn notify(request: &Request, snapshot: &Snapshot) -> hlse::handler::Response {
        on_clock(|| super::notify(request, snapshot))
    }

    fn sample_snapshot() -> Snapshot {
        Snapshot {
            stats: vec![
                StatRow {
                    time: 1_000_000_000,
                    end_ns: 1_000_000_000 + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 3.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    end_ns: 2_000_000_000 + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_total".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "1".to_owned())]),
                    value: 5.0,
                    histogram: None,
                    revision: 1,
                },
                StatRow {
                    time: 2_000_000_000,
                    end_ns: 2_000_000_000 + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_kv_cache_usage_ratio".to_owned(),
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
             WHERE name = 'hlse_requests_total' \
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
    fn a_statement_is_read_from_the_query_a_form_or_a_json_object() {
        let post = |content_type: &str, body: &str| {
            http::Request::new(
                "POST",
                "/admin/query",
                vec![("content-type".to_owned(), content_type.to_owned())],
                body.as_bytes().to_vec(),
            )
        };

        let get = http::Request::new("GET", "/admin/query?q=SELECT%201+%2B+1", vec![], vec![]);
        assert_eq!(extract_sql(&get).unwrap(), "SELECT 1 + 1");
        let form = post(
            "application/x-www-form-urlencoded",
            "q=SELECT+name+FROM+stats",
        );
        assert_eq!(extract_sql(&form).unwrap(), "SELECT name FROM stats");
        let json = post("application/json", r#"{"q": "SELECT 1"}"#);
        assert_eq!(extract_sql(&json).unwrap(), "SELECT 1");

        // A JSON body that is no object with a string `q` is refused, never run as SQL.
        for body in [r#"{"query": "SELECT 1"}"#, "SELECT 1", r#"{"q": 1}"#] {
            let refused = extract_sql(&post("application/json", body)).unwrap_err();
            assert_eq!(refused.status(), 400, "{body}");
        }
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
        assert!(
            head.contains("content-type: text/event-stream\r\n"),
            "{head}"
        );
        assert!(head.contains("transfer-encoding: chunked\r\n"), "{head}");
        assert!(!head.contains("content-length"), "{head}");
        assert_eq!(*after, 7);
        assert_eq!(kinds, &["request".to_owned()]);
        let request = request.accepted();

        let first = notify(
            &request,
            &batch(vec![
                event(8, "request", "stop"),
                event(9, "request", "length"),
            ]),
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
            (
                "id: 12\ndata: [{\"reason\":\"abort\"}]\n\n".to_owned(),
                false
            )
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
        let resp = on_clock(|| SqlQuery.handle_http(&req, &snap));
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
        let form_resp = on_clock(|| SqlQuery.handle_http(&form_req, &snap));
        assert_eq!(form_resp.status(), 200);
        let parsed: Value = serde_json::from_slice(form_resp.bytes()).unwrap();
        assert_eq!(parsed[0]["now"], json!(NOW));
    }

    #[test]
    fn admin_py_now_and_date_trunc_preserve_exact_i64_nanoseconds() {
        let snap = Snapshot::default();
        // 19-digit Unix epoch nanosecond timestamp that loses precision if rounded through f64.
        let exact_now: i64 = 1_795_588_123_456_789_017;

        let now_rows = execute_at("SELECT CAST(now() AS BIGINT) AS now", &snap, exact_now).unwrap();
        assert_eq!(now_rows, vec![json!({"now": exact_now})]);

        // Unpinned, `now()` is the base's clock.
        let live_now = execute("SELECT CAST(now() AS BIGINT) AS now", &snap).unwrap();
        assert_eq!(live_now, vec![json!({"now": NOW})]);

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
                    end_ns: sec(8) + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 1.0,
                    histogram: None,
                    revision: 1,
                },
                // Latest whole second (sec 9), two revisions out of order to test ORDER BY revision
                StatRow {
                    time: sec(9),
                    end_ns: sec(9) + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 4.0,
                    histogram: None,
                    revision: 3,
                },
                StatRow {
                    time: sec(9),
                    end_ns: sec(9) + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 2.0,
                    histogram: None,
                    revision: 2,
                },
                // Current incomplete second (sec 10) must be excluded by `time < date_trunc('second', now())`
                StatRow {
                    time: sec(10),
                    end_ns: sec(10) + 1_000_000_000,
                    instrument: hlse::observation::Instrument::Gauge,
                    name: "hlse_requests_held".to_owned(),
                    labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
                    value: 99.0,
                    histogram: None,
                    revision: 4,
                },
            ],
            events: Vec::new(),
        };

        let window = "name = 'hlse_requests_held' \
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
            "SELECT sum(value) AS total FROM stats WHERE name = 'hlse_requests_total' AND TRUE",
            &snap,
        )
        .unwrap();
        assert_eq!(matched, vec![json!({"total": 8.0})]);

        let empty = execute(
            "SELECT sum(value) AS total FROM stats \
             WHERE name = 'hlse_requests_total' AND labels['mode'] = 'eager'",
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

    /// The snapshot's tables as a provider that leaves out every row outside a scan's filter,
    /// as the daemon's cursors over `stats` do.
    struct Narrowed(Snapshot);

    impl TableProvider for Narrowed {
        fn scan(
            &self,
            table: &str,
            filter: &[String],
            visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), QueryError>,
        ) -> Result<(), QueryError> {
            let column = if table == "events" { "kind" } else { "name" };
            self.0.scan(table, &[], &mut |row| {
                let kept = filter.is_empty()
                    || row[column]
                        .as_str()
                        .is_some_and(|value| filter.iter().any(|wanted| wanted == value));
                if kept { visit(row) } else { Ok(()) }
            })
        }
    }

    /// A statement's rows are the same whether its provider narrows each scan to the names or
    /// kinds the scan's filter lists or reads every row: the filter a scan is handed holds every
    /// value the statement's rows may take.
    #[test]
    fn a_scan_s_filter_never_narrows_a_statement_s_rows() {
        let mut snapshot = sample_snapshot();
        snapshot.events.push(EventRow {
            id: 3,
            time: 3_000_000_000,
            kind: "process".to_owned(),
            labels: BTreeMap::new(),
            fields: BTreeMap::new(),
            revision: 2,
        });
        let narrowed = Narrowed(snapshot.clone());
        for sql in [
            "SELECT CAST(now() AS BIGINT) AS now",
            "SELECT name, value FROM stats \
             WHERE name = 'hlse_requests_total' \
             AND time = (SELECT max(time) FROM stats WHERE name = 'hlse_requests_total')",
            "SELECT kind, id FROM events WHERE kind IN ('request', 'process') AND revision > 0",
            "SELECT name, value FROM stats WHERE name = 'hlse_requests_total' OR value < 1",
            "SELECT value FROM stats \
             WHERE time = (SELECT max(time) FROM stats WHERE name = 'hlse_kv_cache_usage_ratio') \
             AND name = 'hlse_kv_cache_usage_ratio'",
            "SELECT name, count(*) AS n FROM stats GROUP BY name ORDER BY name",
            "SELECT count(*) AS n FROM events WHERE kind = 'log' OR revision = 1",
        ] {
            let now = 1_795_588_000_000_000_000;
            assert_eq!(
                execute_at(sql, &narrowed, now).unwrap(),
                execute_at(sql, &snapshot, now).unwrap(),
                "{sql}"
            );
        }
    }

    /// `GROUP BY` an integer groups by the projection's column of that ordinal, as
    /// docs/admin.md's statements do (`GROUP BY 1`), not by the constant.
    #[test]
    fn group_by_an_ordinal_groups_by_that_column() {
        let snap = sample_snapshot();
        let rows = execute(
            "SELECT labels['replica'] AS replica, sum(value) AS total FROM stats \
             WHERE name = 'hlse_requests_total' GROUP BY 1 ORDER BY 1",
            &snap,
        )
        .unwrap();
        assert_eq!(
            rows,
            vec![
                json!({"replica": "0", "total": 3.0}),
                json!({"replica": "1", "total": 5.0}),
            ]
        );
        assert!(execute("SELECT name FROM stats GROUP BY 2", &snap).is_err());
    }

    /// A grouped statement over a table read in many scans' worth of rows answers what it answers
    /// over the rows at once: each group's aggregates fold its rows as they are read.
    #[test]
    fn aggregates_fold_every_row_of_a_scan() {
        let stats: Vec<StatRow> = (0..10_000i64)
            .map(|i| StatRow {
                time: i * 1_000_000_000,
                end_ns: i * 1_000_000_000 + 1_000_000_000,
                instrument: hlse::observation::Instrument::Gauge,
                name: if i % 3 == 0 { "a" } else { "b" }.to_owned(),
                labels: BTreeMap::from([("expert".to_owned(), (i % 7).to_string())]),
                value: i as f64,
                histogram: None,
                revision: 1,
            })
            .collect();
        let snapshot = Snapshot {
            stats,
            events: Vec::new(),
        };
        let rows = execute(
            "SELECT name, count(*) AS n, sum(value) AS total, min(value) AS low, \
             max(value) AS high, avg(value) AS mean, sum(value) / count(*) AS ratio \
             FROM stats GROUP BY name ORDER BY name",
            &snapshot,
        )
        .unwrap();
        let expect = |name: &str, values: Vec<f64>| {
            let total: f64 = values.iter().sum();
            let n = values.len() as f64;
            json!({
                "name": name,
                "n": values.len(),
                "total": total,
                "low": values[0],
                "high": values[values.len() - 1],
                "mean": total / n,
                "ratio": total / n,
            })
        };
        let a: Vec<f64> = (0..10_000).filter(|i| i % 3 == 0).map(f64::from).collect();
        let b: Vec<f64> = (0..10_000).filter(|i| i % 3 != 0).map(f64::from).collect();
        assert_eq!(rows, vec![expect("a", a), expect("b", b)]);

        let none = execute(
            "SELECT count(*) AS n, sum(value) AS total FROM stats WHERE name = 'c'",
            &snapshot,
        )
        .unwrap();
        assert_eq!(none, vec![json!({"n": 0, "total": null})]);
    }

    /// An ordered statement's `LIMIT k` answers the first `k` rows of its whole order, ties in
    /// the order the rows were read, whatever `k` is: none, one, fewer than the rows, more.
    #[test]
    fn a_limit_answers_the_first_rows_of_the_whole_order() {
        // Many ties: 5_000 events over 7 replicas and 3 kinds of stage.
        let events: Vec<EventRow> = (0..5_000u64)
            .map(|id| EventRow {
                id,
                time: i64::try_from((id * 7_919) % 1_000).unwrap(),
                kind: "span".to_owned(),
                labels: BTreeMap::from([("replica".to_owned(), (id % 7).to_string())]),
                fields: BTreeMap::from([(
                    "stage".to_owned(),
                    ["a", "b", "c"][(id % 3) as usize].to_owned(),
                )]),
                revision: 1,
            })
            .collect();
        let snapshot = batch(events);

        for order in [
            "time DESC",
            "labels['replica'], time",
            "fields['stage'] DESC",
            "2 DESC, 1",
        ] {
            let whole = execute(
                &format!("SELECT id, time FROM events WHERE kind = 'span' ORDER BY {order}"),
                &snapshot,
            )
            .unwrap();
            assert_eq!(whole.len(), 5_000);
            for limit in [0, 1, 3, 999, 5_000, 6_000] {
                let limited = execute(
                    &format!(
                        "SELECT id, time FROM events WHERE kind = 'span' ORDER BY {order} \
                         LIMIT {limit}"
                    ),
                    &snapshot,
                )
                .unwrap();
                assert_eq!(
                    limited,
                    whole[..limit.min(whole.len())],
                    "{order} LIMIT {limit}"
                );
            }
        }
    }

    #[test]
    fn scalar_subqueries_over_2000_rows_select_the_latest_rows() {
        let base_ns: i64 = 1_795_600_000_000_000_000;
        let mut stats = Vec::with_capacity(2_000);
        for i in 0..2_000i64 {
            let name = if i % 2 == 0 {
                "hlse_requests_held"
            } else {
                "hlse_requests_in_flight"
            };
            stats.push(StatRow {
                time: base_ns + (i / 4) * 1_000_000_000,
                end_ns: base_ns + (i / 4) * 1_000_000_000 + 1_000_000_000,
                instrument: hlse::observation::Instrument::Gauge,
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

        let rows = execute(
            "SELECT CAST(time AS BIGINT) AS time, value, \
                    (SELECT max(time) FROM stats WHERE name = 'hlse_requests_held') AS latest \
             FROM stats \
             WHERE name = 'hlse_requests_held' \
               AND time = (SELECT max(time) FROM stats WHERE name = 'hlse_requests_held') \
             ORDER BY value ASC",
            &snap,
        )
        .unwrap();

        let expected_max = base_ns + 499 * 1_000_000_000;
        assert_eq!(
            rows,
            vec![
                json!({"time": expected_max, "value": 1996.0, "latest": expected_max}),
                json!({"time": expected_max, "value": 1998.0, "latest": expected_max}),
            ]
        );

        // Nested scalar subquery (second-latest timestamp) also resolves cleanly.
        let nested = execute(
            "SELECT value FROM stats \
             WHERE name = 'hlse_requests_held' \
               AND time = (SELECT max(time) FROM stats \
                           WHERE name = 'hlse_requests_held' \
                             AND time < (SELECT max(time) FROM stats \
                                         WHERE name = 'hlse_requests_held')) \
             ORDER BY value ASC",
            &snap,
        )
        .unwrap();
        assert_eq!(
            nested,
            vec![json!({"value": 1992.0}), json!({"value": 1994.0})]
        );
    }
}
