//! Execution engine for parsed read-only SQL queries over `stats` and `events`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::parser::{BinaryOp, Expr, SelectItem, SelectStmt, Statement, UnaryOp, parse};

/// The observation store's rows a statement reads, as the base lends them.
pub use hlse::observation::{EventRow, Histogram, StatRow};

/// Snapshot of both observation tables.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub stats: Vec<StatRow>,
    pub events: Vec<EventRow>,
}

/// Hard limit on recursive expression/subquery evaluation depth, matching [`crate::parser::MAX_EXPR_DEPTH`].
const MAX_EVAL_DEPTH: usize = crate::parser::MAX_EXPR_DEPTH;

/// Error returned when scanning observation tables or executing a SQL statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QueryError {
    /// Host observation storage read or decode failure (maps to HTTP 500 `snapshot_error`).
    Storage(String),
    /// Invalid SQL statement or runtime evaluation error (maps to HTTP 400 `sql_error`).
    Query(String),
    /// The statement's result does not fit in the linear memory of the instance executing it
    /// (maps to HTTP 507 `result_too_large`): its rows are refused whole, and the instance goes
    /// on serving, instead of ending as an allocation it cannot make would end it.
    Capacity(String),
}

impl std::fmt::Display for QueryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Storage(msg) | Self::Query(msg) | Self::Capacity(msg) => f.write_str(msg),
        }
    }
}

impl From<String> for QueryError {
    fn from(msg: String) -> Self {
        Self::Query(msg)
    }
}

/// The rows of the observation tables a statement reads, handed to its execution through scans,
/// as a DataFusion `TableProvider` hands an executor a table's rows: a scan visits each row once,
/// and the statement keeps of them only what its result needs (the rows it projects, or each
/// group's running aggregates), so a table of any size executes in the memory its result takes.
pub trait TableProvider {
    /// Visits every row of `table` (`stats` or `events`) as its columns, stopping at the first
    /// error `visit` returns. `filter` lists the values of the table's `name` (`stats`) or `kind`
    /// (`events`) column the statement's rows must take, empty when it constrains none: a provider
    /// may leave out the rows outside it, and may visit them, since the statement filters them out
    /// itself.
    ///
    /// # Errors
    ///
    /// The error of `visit`, an unknown table, or why the rows could not be read.
    fn scan(
        &self,
        table: &str,
        filter: &[String],
        visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), QueryError>,
    ) -> Result<(), QueryError>;
}

impl TableProvider for Snapshot {
    fn scan(
        &self,
        table: &str,
        _filter: &[String],
        visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), QueryError>,
    ) -> Result<(), QueryError> {
        match table.to_ascii_lowercase().as_str() {
            "stats" => self
                .stats
                .iter()
                .try_for_each(|row| visit(stat_columns(row))),
            "events" => self
                .events
                .iter()
                .try_for_each(|row| visit(event_columns(row))),
            other => Err(QueryError::Query(format!(
                "unknown table `{other}` (expected `stats` or `events`)"
            ))),
        }
    }
}

/// The `histogram` column of a `stats` row: its distribution as the statements read it
/// (`count`, `sum`, `min`, `max` and `buckets`, each with its `lower`, `upper` and `count`), null
/// for a counter's and a gauge's row.
fn histogram_column(histogram: Option<&Histogram>) -> Value {
    histogram.map_or(Value::Null, |histogram| {
        json!({
            "count": histogram.count,
            "sum": histogram.sum,
            "min": histogram.min,
            "max": histogram.max,
            "buckets": histogram.buckets,
        })
    })
}

/// The columns of the `stats` row `row` as a statement reads them.
pub fn stat_columns(row: &StatRow) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("time".to_owned(), json!(row.time));
    m.insert("name".to_owned(), Value::String(row.name.clone()));
    m.insert("labels".to_owned(), json!(row.labels));
    m.insert("value".to_owned(), json!(row.value));
    m.insert(
        "histogram".to_owned(),
        histogram_column(row.histogram.as_ref()),
    );
    m.insert("revision".to_owned(), json!(row.revision));
    m
}

/// The columns of the `events` row `row` as a statement reads them.
pub fn event_columns(row: &EventRow) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("id".to_owned(), json!(row.id));
    m.insert("time".to_owned(), json!(row.time));
    m.insert("kind".to_owned(), Value::String(row.kind.clone()));
    m.insert("labels".to_owned(), json!(row.labels));
    m.insert("fields".to_owned(), json!(row.fields));
    m.insert("revision".to_owned(), json!(row.revision));
    m
}

/// Decodes the JSON array `bytes` of rows of `table` (`stats` or `events`, in the schema of
/// [`StatRow`] or [`EventRow`]) and visits each row's columns, as [`stat_columns`] or
/// [`event_columns`] give them, as soon as the row is decoded. A row is decoded straight
/// into its columns and is not kept once visited, so a batch costs its rows' decoding and what
/// the statement does with each, with no intermediate copy of the batch. Returns how many rows
/// it visited.
///
/// # Errors
///
/// Why the bytes are not rows of `table`, or the first error `visit` returned, which stops the
/// decoding at that row.
pub fn decode_rows(
    table: &str,
    bytes: &[u8],
    visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), String>,
) -> Result<usize, String> {
    let schema = match table {
        "stats" => RowSchema::Stats,
        "events" => RowSchema::Events,
        other => {
            return Err(format!(
                "unknown table `{other}` (expected `stats` or `events`)"
            ));
        }
    };

    // The error `visit` returned, kept apart from the decoder's error, which would wrap it.
    let mut stopped = None;
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let decoded = serde::Deserializer::deserialize_seq(
        &mut deserializer,
        RowsVisitor {
            schema,
            visit,
            stopped: &mut stopped,
        },
    )
    .and_then(|count| deserializer.end().map(|()| count));

    match (decoded, stopped) {
        (_, Some(error)) => Err(error),
        (Ok(count), None) => Ok(count),
        (Err(error), None) => Err(error.to_string()),
    }
}

/// The table whose rows a batch holds ([`decode_rows`]).
#[derive(Clone, Copy)]
enum RowSchema {
    Stats,
    Events,
}

/// Visits each element of a batch's array as soon as it is decoded ([`decode_rows`]).
struct RowsVisitor<'a> {
    schema: RowSchema,
    visit: &'a mut dyn FnMut(Map<String, Value>) -> Result<(), String>,
    stopped: &'a mut Option<String>,
}

impl<'de> serde::de::Visitor<'de> for RowsVisitor<'_> {
    type Value = usize;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("an array of rows")
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<usize, A::Error> {
        let mut count = 0;
        while let Some(row) = seq.next_element_seed(self.schema)? {
            if let Err(error) = (self.visit)(row) {
                *self.stopped = Some(error);
                return Err(serde::de::Error::custom("the statement stopped at a row"));
            }
            count += 1;
        }
        Ok(count)
    }
}

/// A field of a `stats` or `events` row, by its name in a batch's JSON.
#[derive(Deserialize)]
#[serde(field_identifier, rename_all = "snake_case")]
enum RowField {
    Id,
    #[serde(alias = "start_ns", alias = "time_ns")]
    Time,
    Name,
    Kind,
    Labels,
    Fields,
    Value,
    Histogram,
    Revision,
    #[serde(other)]
    Other,
}

impl<'de> serde::de::DeserializeSeed<'de> for RowSchema {
    type Value = Map<String, Value>;

    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        deserializer: D,
    ) -> Result<Self::Value, D::Error> {
        deserializer.deserialize_map(self)
    }
}

impl<'de> serde::de::Visitor<'de> for RowSchema {
    type Value = Map<String, Value>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a row of an observation table")
    }

    /// The row's columns, in the order and representation [`stat_columns`] and
    /// [`event_columns`] give them; a field of the other table's rows, or of neither, is
    /// skipped.
    fn visit_map<A: serde::de::MapAccess<'de>>(
        self,
        mut fields: A,
    ) -> Result<Self::Value, A::Error> {
        use serde::de::Error as _;

        let mut id = None;
        let mut time = None;
        // A `stats` row's `name`, an `events` row's `kind`.
        let mut text = None;
        let mut labels = None;
        let mut event_fields = None;
        let mut value = None;
        let mut histogram = None;
        let mut revision = None;
        while let Some(field) = fields.next_key::<RowField>()? {
            match (self, field) {
                (RowSchema::Events, RowField::Id) => id = Some(fields.next_value::<u64>()?),
                (_, RowField::Time) => time = Some(fields.next_value::<i64>()?),
                (RowSchema::Stats, RowField::Name) | (RowSchema::Events, RowField::Kind) => {
                    text = Some(fields.next_value::<String>()?);
                }
                (_, RowField::Labels) => {
                    labels = Some(fields.next_value::<Map<String, Value>>()?);
                }
                (RowSchema::Events, RowField::Fields) => {
                    event_fields = Some(fields.next_value::<Map<String, Value>>()?);
                }
                (RowSchema::Stats, RowField::Value) => value = Some(fields.next_value::<f64>()?),
                (RowSchema::Stats, RowField::Histogram) => {
                    histogram = fields.next_value::<Option<Histogram>>()?;
                }
                (_, RowField::Revision) => revision = Some(fields.next_value::<u64>()?),
                _ => {
                    fields.next_value::<serde::de::IgnoredAny>()?;
                }
            }
        }

        // A row's labels, and an event's fields, are maps of strings in key order, as the rows'
        // `BTreeMap`s hold them.
        let strings = |map: Option<Map<String, Value>>, field: &'static str| {
            let mut map = map.ok_or_else(|| A::Error::missing_field(field))?;
            if let Some((key, _)) = map.iter().find(|(_, value)| !value.is_string()) {
                return Err(A::Error::custom(format!(
                    "the {field} entry {key:?} is not a string"
                )));
            }
            map.sort_keys();
            Ok(Value::Object(map))
        };
        let time = time.ok_or_else(|| A::Error::missing_field("time"))?;
        let revision = revision.ok_or_else(|| A::Error::missing_field("revision"))?;

        let mut row = Map::new();
        match self {
            RowSchema::Stats => {
                let name = text.ok_or_else(|| A::Error::missing_field("name"))?;
                let value = value.ok_or_else(|| A::Error::missing_field("value"))?;
                row.insert("time".to_owned(), json!(time));
                row.insert("name".to_owned(), Value::String(name));
                row.insert("labels".to_owned(), strings(labels, "labels")?);
                row.insert("value".to_owned(), json!(value));
                row.insert("histogram".to_owned(), histogram_column(histogram.as_ref()));
                row.insert("revision".to_owned(), json!(revision));
            }
            RowSchema::Events => {
                let kind = text.ok_or_else(|| A::Error::missing_field("kind"))?;
                row.insert("id".to_owned(), json!(id.unwrap_or_default()));
                row.insert("time".to_owned(), json!(time));
                row.insert("kind".to_owned(), Value::String(kind));
                row.insert("labels".to_owned(), strings(labels, "labels")?);
                row.insert("fields".to_owned(), strings(event_fields, "fields")?);
                row.insert("revision".to_owned(), json!(revision));
            }
        }
        Ok(row)
    }
}

/// The base's clock now (`hlse::time::Instant::now`), nanoseconds since the UNIX epoch as an
/// exact `i64`: the instant a query's `now()` reads.
fn now_nanos() -> i64 {
    i64::try_from(hlse::time::Instant::now().as_nanos()).unwrap_or(i64::MAX)
}

/// Executes a read-only SQL query over `tables` and returns its rows ([`Rows`]).
pub fn execute(sql: &str, tables: &dyn TableProvider) -> Result<Rows, String> {
    execute_at(sql, tables, now_nanos())
}

/// Executes a pre-parsed read-only SQL [`Statement`] over `tables`.
pub fn execute_statement(stmt: &Statement, tables: &dyn TableProvider) -> Result<Rows, QueryError> {
    execute_statement_at(stmt, tables, now_nanos())
}

/// Executes a read-only SQL query over `tables` with `now()` pinned to `now_ns` (nanoseconds
/// since the Unix epoch).
pub fn execute_at(sql: &str, tables: &dyn TableProvider, now_ns: i64) -> Result<Rows, String> {
    let stmt = parse(sql)?;
    execute_statement_at(&stmt, tables, now_ns).map_err(|error| error.to_string())
}

/// Executes a pre-parsed read-only SQL [`Statement`] with `now()` pinned to `now_ns`.
pub fn execute_statement_at(
    stmt: &Statement,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Result<Rows, QueryError> {
    let listed = |listed: Vec<Value>| -> Result<Rows, QueryError> {
        let mut rows = Rows::default();
        for row in &listed {
            rows.push(row)?;
        }
        Ok(rows)
    };
    match stmt {
        Statement::ShowTables => {
            listed(vec![json!({"table": "stats"}), json!({"table": "events"})])
        }
        Statement::ShowColumns(table) => match table.to_ascii_lowercase().as_str() {
            "stats" => listed(vec![
                json!({"column": "time", "type": "Timestamp(Nanosecond, UTC)"}),
                json!({"column": "name", "type": "Utf8"}),
                json!({"column": "labels", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "value", "type": "Float64"}),
                json!({"column": "histogram", "type": "Struct"}),
                json!({"column": "revision", "type": "UInt64"}),
            ]),
            "events" => listed(vec![
                json!({"column": "time", "type": "Timestamp(Nanosecond, UTC)"}),
                json!({"column": "kind", "type": "Utf8"}),
                json!({"column": "labels", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "fields", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "revision", "type": "UInt64"}),
            ]),
            other => Err(QueryError::Query(format!(
                "unknown table `{other}` (expected `stats` or `events`)"
            ))),
        },
        Statement::Select(select) => exec_select(select, tables, now_ns, 0),
    }
}

fn has_aggregate(expr: &Expr) -> bool {
    match expr {
        Expr::Call { name, .. } => is_aggregate(name),
        Expr::Unary { expr, .. } | Expr::IsNull { expr, .. } | Expr::Cast { expr, .. } => {
            has_aggregate(expr)
        }
        Expr::Binary { left, right, .. } => has_aggregate(left) || has_aggregate(right),
        Expr::MapIndex { map, key } => has_aggregate(map) || has_aggregate(key),
        Expr::InList { expr, list, .. } => has_aggregate(expr) || list.iter().any(has_aggregate),
        _ => false,
    }
}

/// A statement's result: its rows, each rendered as its JSON object as soon as the statement
/// produces it, back to back as the elements of one JSON array. A result holds its rows' text
/// alone, never a tree of values per row (which takes several times the text's bytes), so a
/// statement answers any result whose text fits in its instance's memory; a result that does not
/// fit is refused with [`QueryError::Capacity`] when its text can grow no further.
#[derive(Debug)]
pub struct Rows {
    /// `[`, then the rows' objects separated by `,`: the array [`Rows::into_json_array`] closes.
    text: Vec<u8>,
    /// Where each row's object starts in `text`; the row ends before the next row's separator,
    /// or at the end of `text` for the last row.
    starts: Vec<usize>,
}

impl Default for Rows {
    fn default() -> Self {
        Self {
            text: vec![b'['],
            starts: Vec::new(),
        }
    }
}

impl Rows {
    /// The number of rows.
    pub fn len(&self) -> usize {
        self.starts.len()
    }

    /// Whether the result has no row.
    pub fn is_empty(&self) -> bool {
        self.starts.is_empty()
    }

    /// Appends `row` as the result's last row.
    ///
    /// # Errors
    ///
    /// [`QueryError::Query`] when `row` has no JSON rendering; [`QueryError::Capacity`] when the
    /// instance's memory cannot hold the result with `row`.
    pub fn push(&mut self, row: &impl Serialize) -> Result<(), QueryError> {
        self.push_text(&render(row)?)
    }

    /// Appends the rendered JSON object `text` as the result's last row. The result's buffers
    /// grow fallibly: the largest allocations a statement makes are theirs, so a result beyond the
    /// instance's memory is refused here rather than ending the instance.
    fn push_text(&mut self, text: &[u8]) -> Result<(), QueryError> {
        // Room for the array's closing bracket stays reserved, so closing the array
        // ([`Rows::into_json_array`]) never grows the buffer.
        let separator = usize::from(!self.starts.is_empty());
        if self.text.try_reserve(separator + text.len() + 1).is_err()
            || self.starts.try_reserve(1).is_err()
        {
            return Err(too_large(self.len(), self.text.len()));
        }
        if separator == 1 {
            self.text.push(b',');
        }
        self.starts.push(self.text.len());
        self.text.extend_from_slice(text);
        Ok(())
    }

    /// The JSON object of row `index`.
    fn row(&self, index: usize) -> &[u8] {
        let end = self
            .starts
            .get(index + 1)
            .map_or(self.text.len(), |next| next - 1);
        &self.text[self.starts[index]..end]
    }

    /// The value of the first column of the first row, null when there is no row or the row has
    /// no column: what a scalar subquery evaluates to.
    fn first_value(&self) -> Result<Value, String> {
        if self.is_empty() {
            return Ok(Value::Null);
        }
        let row: Map<String, Value> =
            serde_json::from_slice(self.row(0)).map_err(|error| error.to_string())?;
        Ok(row.into_values().next().unwrap_or(Value::Null))
    }

    /// The first `count` rows alone.
    fn truncate(&mut self, count: usize) {
        if let Some(&start) = self.starts.get(count) {
            // The separator before row `count` goes with it.
            self.text.truncate(start - 1);
            self.starts.truncate(count);
        }
    }

    /// The rows as one JSON array of objects, the response body of a statement, made from the
    /// result's own text without a copy.
    pub fn into_json_array(mut self) -> Vec<u8> {
        self.text.push(b']');
        self.text
    }
}

/// The JSON text of `row`, one row's worth of bytes.
fn render(row: &impl Serialize) -> Result<Vec<u8>, QueryError> {
    serde_json::to_vec(row).map_err(|error| QueryError::Query(error.to_string()))
}

/// The refusal of a result that does not fit in the instance's memory, after `rows` rows of
/// `bytes` bytes of text.
fn too_large(rows: usize, bytes: usize) -> QueryError {
    QueryError::Capacity(format!(
        "the statement's result does not fit in the memory of the query handler's instance \
         (it stopped growing after {rows} rows, {bytes} bytes of JSON); select fewer rows with \
         WHERE or LIMIT, or fewer columns"
    ))
}

/// One row of a statement, as its projection produced it, before it is rendered into the result.
struct ProjectedRow {
    /// The row's columns by name, in projection order: the object the result renders.
    output: Map<String, Value>,
    /// The row's values in projection order, which an `ORDER BY` ordinal reads (empty when no
    /// item of the order is an ordinal).
    cols: Vec<Value>,
    /// The source row with the projected columns over it, which an `ORDER BY` expression reads,
    /// so it can name an unprojected column (`ORDER BY revision`) or a projected alias (empty when
    /// no item of the order is an expression).
    order_ctx: Map<String, Value>,
}

/// The `ORDER BY` items of a statement: each item's 1-based column ordinal when it is one, its
/// expression with its scalar subqueries resolved, and whether it sorts descending.
type OrderItems = [(Option<i64>, Expr, bool)];

/// The values `row` sorts by under `order_by`, one per item, computed once as the row is
/// produced: an ordinal reads the row's column of that ordinal, an expression is evaluated over
/// the row's order context, and either is null where the row has no such value or the
/// expression fails.
fn order_keys(
    order_by: &OrderItems,
    row: &ProjectedRow,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Vec<Value> {
    order_by
        .iter()
        .map(|(ordinal, expr, _)| match *ordinal {
            Some(ordinal) => usize::try_from(ordinal - 1)
                .ok()
                .and_then(|index| row.cols.get(index))
                .cloned()
                .unwrap_or(Value::Null),
            None => eval_scalar(expr, &row.order_ctx, tables, now_ns, 0).unwrap_or(Value::Null),
        })
        .collect()
}

/// One row of an ordered statement, kept until the statement's order places it.
struct Ranked {
    /// The row's sort values ([`order_keys`]).
    keys: Vec<Value>,
    /// The row's position among the rows the statement produced, which orders rows whose sort
    /// values are equal as they were produced, as a stable sort does.
    arrival: usize,
    /// The row's rendered JSON object.
    text: Vec<u8>,
}

/// The rows of a statement as it produces them.
///
/// A statement without an order renders each row into its result at once. A statement with an
/// order keeps each row's sort values and text until its order places it; with a `LIMIT` of `k`,
/// it keeps only the `k` rows that rank first so far, so `ORDER BY time DESC LIMIT 3` over a
/// table of any size holds three rows' text, not the table's.
struct Produced<'a> {
    rows: Rows,
    /// The rows of an ordered statement that may still be in its result.
    ranked: Vec<Ranked>,
    /// The number of rows produced, each row's [`Ranked::arrival`].
    arrivals: usize,
    /// The number of columns of the first row, which an `ORDER BY` ordinal may name.
    first_width: Option<usize>,
    order_by: &'a OrderItems,
    /// The statement's `LIMIT`.
    limit: Option<usize>,
}

impl Produced<'_> {
    /// Renders `row` into the result, or ranks it among the rows of an ordered statement.
    fn push(
        &mut self,
        row: &ProjectedRow,
        tables: &dyn TableProvider,
        now_ns: i64,
    ) -> Result<(), QueryError> {
        self.first_width.get_or_insert(row.cols.len());
        if self.order_by.is_empty() {
            return self.rows.push(&row.output);
        }
        if self.limit == Some(0) {
            return Ok(());
        }

        let ranked = Ranked {
            keys: order_keys(self.order_by, row, tables, now_ns),
            arrival: self.arrivals,
            text: render(&row.output)?,
        };
        self.arrivals += 1;
        if self.ranked.try_reserve(1).is_err() {
            let bytes = self.ranked.iter().map(|kept| kept.text.len()).sum();
            return Err(too_large(self.ranked.len(), bytes));
        }
        self.ranked.push(ranked);

        // Once twice the limit's rows are kept, the limit's first by the order stay: each row is
        // compared a constant number of times on average, and at most `2 * limit` rows are held.
        if let Some(limit) = self.limit
            && self.ranked.len() >= limit.saturating_mul(2)
        {
            let order_by = self.order_by;
            self.ranked
                .select_nth_unstable_by(limit - 1, |a, b| rank(order_by, a, b));
            self.ranked.truncate(limit);
        }
        Ok(())
    }

    /// The statement's result: its rows, in its order and within its limit.
    fn into_rows(self) -> Result<Rows, QueryError> {
        let Produced {
            mut rows,
            mut ranked,
            order_by,
            limit,
            ..
        } = self;
        if order_by.is_empty() {
            if let Some(limit) = limit {
                rows.truncate(limit);
            }
            return Ok(rows);
        }

        // The arrival breaks every tie, so the unstable sort places the rows as a stable sort of
        // them in their order of production does.
        ranked.sort_unstable_by(|a, b| rank(order_by, a, b));
        if let Some(limit) = limit {
            ranked.truncate(limit);
        }
        for row in ranked {
            rows.push_text(&row.text)?;
        }
        Ok(rows)
    }
}

/// The order of two rows of a statement whose order is `order_by`: item by item, each ascending
/// or descending as it states, then in their order of production.
fn rank(order_by: &OrderItems, a: &Ranked, b: &Ranked) -> Ordering {
    for (index, (_, _, desc)) in order_by.iter().enumerate() {
        let ord = compare_values(&a.keys[index], &b.keys[index]);
        let ord = if *desc { ord.reverse() } else { ord };
        if ord != Ordering::Equal {
            return ord;
        }
    }
    a.arrival.cmp(&b.arrival)
}

fn wildcard_columns(from: Option<&str>) -> &'static [&'static str] {
    match from.map(str::to_ascii_lowercase).as_deref() {
        Some("stats") => &["time", "name", "labels", "value", "histogram", "revision"],
        Some("events") => &["id", "time", "kind", "labels", "fields", "revision"],
        _ => &[],
    }
}

fn append_wildcard(
    row: &Map<String, Value>,
    from: Option<&str>,
    obj: &mut Map<String, Value>,
    cols: &mut Vec<Value>,
) {
    let schema = wildcard_columns(from);
    if !schema.is_empty() {
        for &col in schema {
            if let Some(v) = row.get(col) {
                obj.insert(col.to_owned(), v.clone());
                cols.push(v.clone());
            }
        }
    } else {
        for (k, v) in row {
            obj.insert(k.clone(), v.clone());
            cols.push(v.clone());
        }
    }
}

fn check_eval_depth(depth: usize) -> Result<usize, QueryError> {
    if depth >= MAX_EVAL_DEPTH {
        return Err(QueryError::Query(format!(
            "SQL evaluation nesting exceeds maximum depth ({MAX_EVAL_DEPTH})"
        )));
    }
    Ok(depth + 1)
}

fn eval_scalar_subquery(
    sub: &SelectStmt,
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Value, QueryError> {
    let next = check_eval_depth(depth)?;
    exec_select(sub, tables, now_ns, next)?
        .first_value()
        .map_err(QueryError::Query)
}

fn value_to_expr(value: Value) -> Expr {
    match value {
        Value::Null => Expr::Null,
        Value::Bool(b) => Expr::Bool(b),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Expr::Int(i)
            } else if let Some(u) = n.as_u64() {
                if let Ok(i) = i64::try_from(u) {
                    Expr::Int(i)
                } else {
                    Expr::Float(u as f64)
                }
            } else {
                Expr::Float(n.as_f64().unwrap_or(0.0))
            }
        }
        Value::String(s) => Expr::String(s),
        other => Expr::String(other.to_string()),
    }
}

/// Pre-evaluates every uncorrelated [`Expr::ScalarSubquery`] once before row iteration so queries
/// such as `WHERE time = (SELECT max(time) FROM stats WHERE ...)` run in linear time instead of
/// re-scanning the table per row.
fn resolve_subqueries(
    expr: &Expr,
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Expr, QueryError> {
    let next = check_eval_depth(depth)?;
    match expr {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Int(_)
        | Expr::Float(_)
        | Expr::String(_)
        | Expr::Ident(_) => Ok(expr.clone()),
        Expr::ScalarSubquery(sub) => {
            let value = eval_scalar_subquery(sub, tables, now_ns, next)?;
            Ok(value_to_expr(value))
        }
        Expr::MapIndex { map, key } => Ok(Expr::MapIndex {
            map: Box::new(resolve_subqueries(map, tables, now_ns, next)?),
            key: Box::new(resolve_subqueries(key, tables, now_ns, next)?),
        }),
        Expr::Unary { op, expr } => Ok(Expr::Unary {
            op: *op,
            expr: Box::new(resolve_subqueries(expr, tables, now_ns, next)?),
        }),
        Expr::Binary { left, op, right } => Ok(Expr::Binary {
            left: Box::new(resolve_subqueries(left, tables, now_ns, next)?),
            op: *op,
            right: Box::new(resolve_subqueries(right, tables, now_ns, next)?),
        }),
        Expr::IsNull { expr, negated } => Ok(Expr::IsNull {
            expr: Box::new(resolve_subqueries(expr, tables, now_ns, next)?),
            negated: *negated,
        }),
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let resolved_expr = resolve_subqueries(expr, tables, now_ns, next)?;
            let mut resolved_list = Vec::with_capacity(list.len());
            for item in list {
                resolved_list.push(resolve_subqueries(item, tables, now_ns, next)?);
            }
            Ok(Expr::InList {
                expr: Box::new(resolved_expr),
                list: resolved_list,
                negated: *negated,
            })
        }
        Expr::Cast { expr, target } => Ok(Expr::Cast {
            expr: Box::new(resolve_subqueries(expr, tables, now_ns, next)?),
            target: target.clone(),
        }),
        Expr::Call {
            name,
            args,
            wildcard,
        } => {
            let mut resolved_args = Vec::with_capacity(args.len());
            for arg in args {
                resolved_args.push(resolve_subqueries(arg, tables, now_ns, next)?);
            }
            Ok(Expr::Call {
                name: name.clone(),
                args: resolved_args,
                wildcard: *wildcard,
            })
        }
    }
}

fn exec_select(
    select: &SelectStmt,
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Rows, QueryError> {
    let next = check_eval_depth(depth)?;
    // Evaluate all uncorrelated scalar subqueries once up front (including nested ones, since
    // each inner `exec_select` runs the same pass) before scanning `raw_rows`.
    let filter = select
        .filter
        .as_ref()
        .map(|expr| resolve_subqueries(expr, tables, now_ns, next))
        .transpose()?;
    let mut projection = Vec::with_capacity(select.projection.len());
    for item in &select.projection {
        match item {
            SelectItem::Wildcard => projection.push(SelectItem::Wildcard),
            SelectItem::Expr { expr, alias } => projection.push(SelectItem::Expr {
                expr: resolve_subqueries(expr, tables, now_ns, next)?,
                alias: alias.clone(),
            }),
        }
    }
    let mut group_by = Vec::with_capacity(select.group_by.len());
    for expr in &select.group_by {
        // An integer is a 1-based ordinal of the projection's columns, as in `ORDER BY`:
        // `GROUP BY 1` groups by the first column's expression, not by the constant.
        let expr = match expr {
            Expr::Int(ordinal) => {
                let column = usize::try_from(*ordinal - 1)
                    .ok()
                    .and_then(|index| select.projection.get(index));
                match column {
                    Some(SelectItem::Expr { expr, .. }) => expr,
                    _ => {
                        return Err(QueryError::Query(format!(
                            "GROUP BY ordinal {ordinal} names no column of the projection"
                        )));
                    }
                }
            }
            expr => expr,
        };
        group_by.push(resolve_subqueries(expr, tables, now_ns, next)?);
    }
    // Preserve whether each ORDER BY item was syntactically an integer column ordinal before
    // substituting scalar subqueries that might evaluate to an integer constant.
    let mut order_by = Vec::with_capacity(select.order_by.len());
    for item in &select.order_by {
        let ordinal = match item.expr {
            Expr::Int(n) => Some(n),
            _ => None,
        };
        let resolved = resolve_subqueries(&item.expr, tables, now_ns, next)?;
        order_by.push((ordinal, resolved, item.desc));
    }

    let is_grouped = !group_by.is_empty()
        || projection.iter().any(|item| match item {
            SelectItem::Wildcard => false,
            SelectItem::Expr { expr, .. } => has_aggregate(expr),
        });
    // The aggregate calls of a grouped projection, whose running state each group keeps.
    let mut aggregates = Vec::new();
    if is_grouped {
        for item in &projection {
            if let SelectItem::Expr { expr, .. } = item {
                find_aggregate_exprs(expr, &mut aggregates);
            }
        }
    }

    // One scan of the table: each row the filter keeps folds into its group's aggregates, or is
    // projected and rendered into the result, as it is read; no row is kept beyond its text and
    // the values its order sorts it by.
    // Groups by their key's bytes, which order as the key's text does.
    let mut groups: BTreeMap<Vec<u8>, Group> = BTreeMap::new();
    let mut key = Vec::new();
    let mut produced = Produced {
        rows: Rows::default(),
        ranked: Vec::new(),
        arrivals: 0,
        first_width: None,
        order_by: &order_by,
        limit: select.limit,
    };
    // What the result's order reads of each row it keeps.
    let ordinals = order_by.iter().any(|(ordinal, _, _)| ordinal.is_some());
    let expressions = order_by.iter().any(|(ordinal, _, _)| ordinal.is_none());
    // Without an order, the first `LIMIT` rows are the result: no later row is kept.
    let enough = (!is_grouped && order_by.is_empty())
        .then_some(select.limit)
        .flatten();
    {
        let mut accept = |row: Map<String, Value>| -> Result<(), QueryError> {
            if enough.is_some_and(|limit| produced.rows.len() >= limit) {
                return Ok(());
            }
            let keep = match &filter {
                Some(filter) => truthy(&eval_scalar(filter, &row, tables, now_ns, next)?),
                None => true,
            };
            if !keep {
                return Ok(());
            }
            if !is_grouped {
                let projected = project(
                    &row,
                    &projection,
                    select.from.as_deref(),
                    tables,
                    now_ns,
                    (ordinals, expressions),
                    next,
                )?;
                return produced.push(&projected, tables, now_ns);
            }
            // The group's key: the JSON text of each `GROUP BY` value, read in place from the
            // row, separated by U+001F, written into one buffer that every row reuses.
            key.clear();
            for (index, expr) in group_by.iter().enumerate() {
                if index > 0 {
                    key.push(0x1f);
                }
                let value = eval_borrowed(expr, &row, tables, now_ns, next)?;
                serde_json::to_writer(&mut key, &*value)
                    .map_err(|error| QueryError::Query(error.to_string()))?;
            }
            if let Some(group) = groups.get_mut(key.as_slice()) {
                for (accumulator, call) in group.accumulators.iter_mut().zip(&aggregates) {
                    accumulator.update(call, &row, tables, now_ns, next)?;
                }
                return Ok(());
            }
            // A new group keeps its first row, which its unaggregated columns read.
            let mut group = Group::new(&aggregates, None)?;
            for (accumulator, call) in group.accumulators.iter_mut().zip(&aggregates) {
                accumulator.update(call, &row, tables, now_ns, next)?;
            }
            group.first = Some(row);
            groups.insert(key.clone(), group);
            Ok(())
        };
        match &select.from {
            Some(table) => {
                let column = if table.eq_ignore_ascii_case("events") {
                    "kind"
                } else {
                    "name"
                };
                let pushed: Vec<String> = extract_column_literals(select.filter.as_ref(), column)
                    .map(|values| values.into_iter().collect())
                    .unwrap_or_default();
                tables.scan(table, &pushed, &mut accept)?;
            }
            None => accept(Map::new())?,
        }
    }

    if is_grouped {
        // Aggregates without `GROUP BY` answer one row, over no rows as well.
        if group_by.is_empty() && groups.is_empty() {
            groups.insert(Vec::new(), Group::new(&aggregates, None)?);
        }
        for (_, group) in groups {
            let mut obj = Map::new();
            let mut cols = Vec::new();
            for (idx, item) in projection.iter().enumerate() {
                match item {
                    SelectItem::Wildcard => {
                        if let Some(first) = &group.first {
                            append_wildcard(first, select.from.as_deref(), &mut obj, &mut cols);
                        }
                    }
                    SelectItem::Expr { expr, alias } => {
                        let name = alias.clone().unwrap_or_else(|| default_col_name(expr, idx));
                        let val = eval_group(expr, &group, &aggregates, tables, now_ns, next)?;
                        cols.push(val.clone());
                        obj.insert(name, val);
                    }
                }
            }
            let mut order_ctx = group.first.unwrap_or_default();
            for (k, v) in &obj {
                order_ctx.insert(k.clone(), v.clone());
            }
            produced.push(
                &ProjectedRow {
                    output: obj,
                    cols,
                    order_ctx,
                },
                tables,
                now_ns,
            )?;
        }
    }

    if !order_by.is_empty() {
        for (ordinal, _, _) in &order_by {
            if let Some(ordinal) = *ordinal {
                if ordinal < 1 {
                    return Err(QueryError::Query(format!(
                        "ORDER BY ordinal {ordinal} must be >= 1"
                    )));
                }
                let col_idx = usize::try_from(ordinal - 1)
                    .map_err(|_| format!("ORDER BY ordinal {ordinal} out of range"))?;
                if let Some(width) = produced.first_width
                    && col_idx >= width
                {
                    return Err(QueryError::Query(format!(
                        "ORDER BY ordinal {ordinal} out of range (query projects {width} columns)"
                    )));
                }
            }
        }
    }

    produced.into_rows()
}

fn default_col_name(expr: &Expr, idx: usize) -> String {
    match expr {
        Expr::Ident(name) => name.clone(),
        Expr::Call { name, .. } => name.to_ascii_lowercase(),
        _ => format!("col_{idx}"),
    }
}

fn is_ident(expr: &Expr, name: &str) -> bool {
    matches!(expr, Expr::Ident(ident) if ident.eq_ignore_ascii_case(name))
}

/// Extracts a sound finite superset of string literal values that `column` must equal for `filter`
/// to hold, or `None` when the predicate does not constrain `column` to string literals.
pub(crate) fn extract_column_literals(
    filter: Option<&Expr>,
    column: &str,
) -> Option<BTreeSet<String>> {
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

/// The projection of one row of an ungrouped statement.
///
/// Besides its output, the row carries what its `ORDER BY` reads, from which its sort values are
/// taken before it is rendered and dropped ([`order_keys`]): its columns in projection order when
/// an item is an ordinal (`ordinals`), and its source row with the projected aliases when an item
/// is an expression (`expressions`).
fn project(
    row: &Map<String, Value>,
    projection: &[SelectItem],
    from: Option<&str>,
    tables: &dyn TableProvider,
    now_ns: i64,
    (ordinals, expressions): (bool, bool),
    depth: usize,
) -> Result<ProjectedRow, QueryError> {
    let mut obj = Map::new();
    let mut cols = Vec::new();
    for (idx, item) in projection.iter().enumerate() {
        match item {
            SelectItem::Wildcard => append_wildcard(row, from, &mut obj, &mut cols),
            SelectItem::Expr { expr, alias } => {
                let name = alias.clone().unwrap_or_else(|| default_col_name(expr, idx));
                let val = eval_scalar(expr, row, tables, now_ns, depth)?;
                cols.push(val.clone());
                obj.insert(name, val);
            }
        }
    }
    if !ordinals {
        cols = Vec::new();
    }
    let mut order_ctx = Map::new();
    if expressions {
        order_ctx = row.clone();
        for (k, v) in &obj {
            order_ctx.insert(k.clone(), v.clone());
        }
    }
    Ok(ProjectedRow {
        output: obj,
        cols,
        order_ctx,
    })
}

/// Whether `name` (upper case) is an aggregate function.
fn is_aggregate(name: &str) -> bool {
    matches!(name, "COUNT" | "SUM" | "AVG" | "MIN" | "MAX")
}

/// Appends the aggregate calls of `expr` that [`eval_group`] reads from a group's accumulators,
/// outermost first; an aggregate's arguments are evaluated per row, not collected.
fn find_aggregate_exprs<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match expr {
        Expr::Call { name, .. } if is_aggregate(name) => out.push(expr),
        Expr::Call { name, args, .. } if name == "COALESCE" => {
            for arg in args {
                find_aggregate_exprs(arg, out);
            }
        }
        Expr::Cast { expr, .. } | Expr::IsNull { expr, .. } | Expr::Unary { expr, .. } => {
            find_aggregate_exprs(expr, out);
        }
        Expr::Binary { left, right, .. } => {
            find_aggregate_exprs(left, out);
            find_aggregate_exprs(right, out);
        }
        _ => {}
    }
}

/// One group of a grouped statement: its first row, which its unaggregated columns read, and the
/// running state of each aggregate call of the projection, in [`find_aggregate_exprs`] order.
struct Group {
    first: Option<Map<String, Value>>,
    accumulators: Vec<Accumulator>,
}

impl Group {
    /// A group whose first row is `first` (none for the one group of an aggregate over no rows),
    /// with an empty accumulator for each call of `aggregates`.
    fn new(aggregates: &[&Expr], first: Option<Map<String, Value>>) -> Result<Self, String> {
        Ok(Self {
            first,
            accumulators: aggregates
                .iter()
                .map(|call| Accumulator::new(call))
                .collect::<Result<_, _>>()?,
        })
    }
}

/// The running state of one aggregate call over the rows of a group, as DataFusion's
/// `Accumulator` folds the rows of a group one batch at a time.
enum Accumulator {
    Count(u64),
    Sum { total: f64, count: u64 },
    Avg { total: f64, count: u64 },
    Min(Option<Value>),
    Max(Option<Value>),
}

impl Accumulator {
    /// The empty state of the aggregate call `call`.
    fn new(call: &Expr) -> Result<Self, String> {
        let Expr::Call {
            name,
            args,
            wildcard,
        } = call
        else {
            return Err("an aggregate is a function call".to_owned());
        };
        if args.is_empty() && !(*wildcard && name == "COUNT") {
            return Err(match name.as_str() {
                "COUNT" => "COUNT requires an argument or `*`".to_owned(),
                other => format!("{other} requires one argument"),
            });
        }
        Ok(match name.as_str() {
            "COUNT" => Self::Count(0),
            "SUM" => Self::Sum {
                total: 0.0,
                count: 0,
            },
            "AVG" => Self::Avg {
                total: 0.0,
                count: 0,
            },
            "MIN" => Self::Min(None),
            "MAX" => Self::Max(None),
            other => return Err(format!("`{other}` is not an aggregate")),
        })
    }

    /// Folds `row` into the state of the call `call`.
    fn update(
        &mut self,
        call: &Expr,
        row: &Map<String, Value>,
        tables: &dyn TableProvider,
        now_ns: i64,
        depth: usize,
    ) -> Result<(), QueryError> {
        let Expr::Call { args, wildcard, .. } = call else {
            return Ok(());
        };
        // The argument as the row holds it: a value is copied only into a minimum or maximum.
        let argument = || match args.first() {
            Some(arg) => eval_borrowed(arg, row, tables, now_ns, depth),
            None => Ok(Cow::Owned(Value::Null)),
        };
        match self {
            Self::Count(count) => {
                if *wildcard || !argument()?.is_null() {
                    *count += 1;
                }
            }
            Self::Sum { total, count } | Self::Avg { total, count } => {
                if let Some(n) = as_f64(&*argument()?) {
                    *total += n;
                    *count += 1;
                }
            }
            // A minimum keeps a value that orders before it, a maximum one that orders after.
            Self::Min(best) => {
                let val = argument()?;
                if !val.is_null()
                    && best
                        .as_ref()
                        .is_none_or(|current| compare_values(&val, current) == Ordering::Less)
                {
                    *best = Some(val.into_owned());
                }
            }
            Self::Max(best) => {
                let val = argument()?;
                if !val.is_null()
                    && best
                        .as_ref()
                        .is_none_or(|current| compare_values(&val, current) == Ordering::Greater)
                {
                    *best = Some(val.into_owned());
                }
            }
        }
        Ok(())
    }

    /// The aggregate's value over the rows folded so far.
    fn value(&self) -> Value {
        match self {
            Self::Count(count) => json!(count),
            Self::Sum { count: 0, .. } | Self::Avg { count: 0, .. } => Value::Null,
            Self::Sum { total, .. } => json!(total),
            Self::Avg { total, count } => json!(total / *count as f64),
            Self::Min(best) | Self::Max(best) => best.clone().unwrap_or(Value::Null),
        }
    }
}

/// Evaluates `expr` of a grouped projection over `group`: its aggregate calls read the group's
/// accumulators, and what lies outside them reads the group's first row.
fn eval_group(
    expr: &Expr,
    group: &Group,
    aggregates: &[&Expr],
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Value, QueryError> {
    let next = check_eval_depth(depth)?;
    let first_row = |expr: &Expr| match &group.first {
        Some(first) => eval_scalar(expr, first, tables, now_ns, next),
        None => Ok(Value::Null),
    };
    match expr {
        Expr::Call { name, args, .. } => match name.as_str() {
            name if is_aggregate(name) => Ok(aggregates
                .iter()
                .position(|call| std::ptr::eq(*call, expr))
                .map_or(Value::Null, |index| group.accumulators[index].value())),
            "COALESCE" => {
                for arg in args {
                    let v = eval_group(arg, group, aggregates, tables, now_ns, next)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                Ok(Value::Null)
            }
            "NOW" => {
                if !args.is_empty() {
                    return Err(QueryError::Query("NOW() takes no arguments".to_owned()));
                }
                Ok(json!(now_ns))
            }
            _ => first_row(expr),
        },
        Expr::Cast { expr, target } => {
            let v = eval_group(expr, group, aggregates, tables, now_ns, next)?;
            apply_cast(v, target).map_err(QueryError::Query)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_group(expr, group, aggregates, tables, now_ns, next)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::Binary { left, op, right } => {
            let l = eval_group(left, group, aggregates, tables, now_ns, next)?;
            let r = eval_group(right, group, aggregates, tables, now_ns, next)?;
            apply_binary(*op, &l, &r).map_err(QueryError::Query)
        }
        Expr::Unary { op, expr } => {
            let v = eval_group(expr, group, aggregates, tables, now_ns, next)?;
            apply_unary(*op, &v).map_err(QueryError::Query)
        }
        _ => first_row(expr),
    }
}

/// The value of `expr` over `row`, borrowed from the row where `expr` names one of its columns
/// or an entry of one (`labels['layer']`), computed otherwise ([`eval_scalar`]). A row's columns
/// are read in place, so a comparison, a null test, a group's key or an aggregate's argument
/// copies no map of the row.
fn eval_borrowed<'r>(
    expr: &Expr,
    row: &'r Map<String, Value>,
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Cow<'r, Value>, QueryError> {
    let next = check_eval_depth(depth)?;
    match expr {
        Expr::Ident(name) => Ok(row.get(name).map_or(Cow::Owned(Value::Null), Cow::Borrowed)),
        Expr::MapIndex { map, key } => {
            let key = eval_scalar(key, row, tables, now_ns, next)?;
            let Some(key) = key.as_str() else {
                return Ok(Cow::Owned(Value::Null));
            };
            Ok(match eval_borrowed(map, row, tables, now_ns, next)? {
                Cow::Borrowed(Value::Object(map)) => {
                    map.get(key).map_or(Cow::Owned(Value::Null), Cow::Borrowed)
                }
                Cow::Owned(Value::Object(map)) => {
                    Cow::Owned(map.get(key).cloned().unwrap_or(Value::Null))
                }
                _ => Cow::Owned(Value::Null),
            })
        }
        other => eval_scalar(other, row, tables, now_ns, next).map(Cow::Owned),
    }
}

fn eval_scalar(
    expr: &Expr,
    row: &Map<String, Value>,
    tables: &dyn TableProvider,
    now_ns: i64,
    depth: usize,
) -> Result<Value, QueryError> {
    let next = check_eval_depth(depth)?;
    match expr {
        Expr::Null => Ok(Value::Null),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Int(n) => Ok(json!(n)),
        Expr::Float(n) => Ok(json!(n)),
        Expr::String(s) => Ok(Value::String(s.clone())),
        Expr::Ident(_) | Expr::MapIndex { .. } => {
            eval_borrowed(expr, row, tables, now_ns, next).map(Cow::into_owned)
        }
        Expr::Unary { op, expr } => {
            let v = eval_borrowed(expr, row, tables, now_ns, next)?;
            apply_unary(*op, &v).map_err(QueryError::Query)
        }
        Expr::Binary { left, op, right } => {
            let l = eval_borrowed(left, row, tables, now_ns, next)?;
            let r = eval_borrowed(right, row, tables, now_ns, next)?;
            apply_binary(*op, &l, &r).map_err(QueryError::Query)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_borrowed(expr, row, tables, now_ns, next)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let target = eval_borrowed(expr, row, tables, now_ns, next)?;
            let mut found = false;
            for item in list {
                let candidate = eval_scalar(item, row, tables, now_ns, next)?;
                if values_equal(&target, &candidate) {
                    found = true;
                    break;
                }
            }
            Ok(Value::Bool(if *negated { !found } else { found }))
        }
        Expr::Cast { expr, target } => {
            let v = eval_scalar(expr, row, tables, now_ns, next)?;
            apply_cast(v, target).map_err(QueryError::Query)
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "NOW" => {
                if !args.is_empty() {
                    return Err(QueryError::Query("NOW() takes no arguments".to_owned()));
                }
                Ok(json!(now_ns))
            }
            "DATE_TRUNC" => {
                if args.len() != 2 {
                    return Err(QueryError::Query(
                        "DATE_TRUNC requires two arguments: (unit, timestamp)".to_owned(),
                    ));
                }
                let unit_val = eval_scalar(&args[0], row, tables, now_ns, next)?;
                let ts_val = eval_scalar(&args[1], row, tables, now_ns, next)?;
                let Some(unit) = unit_val.as_str() else {
                    return Ok(Value::Null);
                };
                let Some(ts) = as_i64(&ts_val) else {
                    return Ok(Value::Null);
                };
                let quantum: i64 = match unit.to_ascii_lowercase().as_str() {
                    "nanosecond" | "nanoseconds" => 1,
                    "microsecond" | "microseconds" => 1_000,
                    "millisecond" | "milliseconds" => 1_000_000,
                    "second" | "seconds" => 1_000_000_000,
                    "minute" | "minutes" => 60 * 1_000_000_000,
                    "hour" | "hours" => 3_600 * 1_000_000_000,
                    "day" | "days" => 86_400 * 1_000_000_000,
                    other => {
                        return Err(QueryError::Query(format!(
                            "unsupported DATE_TRUNC unit `{other}`"
                        )));
                    }
                };
                Ok(json!(ts.div_euclid(quantum) * quantum))
            }
            "LOWER" => {
                let v = args
                    .first()
                    .map(|a| eval_scalar(a, row, tables, now_ns, next))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_lowercase())))
            }
            "UPPER" => {
                let v = args
                    .first()
                    .map(|a| eval_scalar(a, row, tables, now_ns, next))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_uppercase())))
            }
            "COALESCE" => {
                for arg in args {
                    let v = eval_scalar(arg, row, tables, now_ns, next)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                Ok(Value::Null)
            }
            other => Err(QueryError::Query(format!(
                "unsupported SQL function `{other}`"
            ))),
        },
        Expr::ScalarSubquery(sub) => eval_scalar_subquery(sub, tables, now_ns, next),
    }
}

fn apply_cast(v: Value, target: &str) -> Result<Value, String> {
    match target {
        "DOUBLE" | "FLOAT" | "FLOAT64" | "REAL" => match &v {
            Value::String(s) => Ok(s.parse::<f64>().map_or(Value::Null, |n| json!(n))),
            _ => Ok(as_f64(&v).map_or(Value::Null, |n| json!(n))),
        },
        "INT" | "INTEGER" | "BIGINT" | "INT64" => match &v {
            Value::String(s) => Ok(s.parse::<i64>().map_or(Value::Null, |n| json!(n))),
            _ => Ok(as_i64(&v)
                .or_else(|| as_f64(&v).map(|n| n as i64))
                .map_or(Value::Null, |n| json!(n))),
        },
        "VARCHAR" | "TEXT" | "STRING" => match v {
            Value::Null => Ok(Value::Null),
            Value::String(s) => Ok(Value::String(s)),
            other => Ok(Value::String(other.to_string())),
        },
        other => Err(format!("unsupported CAST target `{other}`")),
    }
}

fn apply_unary(op: UnaryOp, v: &Value) -> Result<Value, String> {
    match op {
        UnaryOp::Not => Ok(Value::Bool(!truthy(v))),
        UnaryOp::Neg => {
            if let Some(i) = as_i64(v)
                && let Some(neg) = i.checked_neg()
            {
                return Ok(json!(neg));
            }
            Ok(as_f64(v).map_or(Value::Null, |n| json!(-n)))
        }
    }
}

fn apply_binary(op: BinaryOp, l: &Value, r: &Value) -> Result<Value, String> {
    match op {
        BinaryOp::And => Ok(Value::Bool(truthy(l) && truthy(r))),
        BinaryOp::Or => Ok(Value::Bool(truthy(l) || truthy(r))),
        BinaryOp::Eq => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(values_equal(l, r)))
        }
        BinaryOp::Neq => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(!values_equal(l, r)))
        }
        BinaryOp::Lt => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(compare_values(l, r) == Ordering::Less))
        }
        BinaryOp::Le => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(compare_values(l, r) != Ordering::Greater))
        }
        BinaryOp::Gt => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(compare_values(l, r) == Ordering::Greater))
        }
        BinaryOp::Ge => {
            if l.is_null() || r.is_null() {
                return Ok(Value::Bool(false));
            }
            Ok(Value::Bool(compare_values(l, r) != Ordering::Less))
        }
        BinaryOp::Like => {
            let (Some(text), Some(pat)) = (l.as_str(), r.as_str()) else {
                return Ok(Value::Bool(false));
            };
            Ok(Value::Bool(sql_like(text, pat)))
        }
        BinaryOp::Add => {
            if let (Some(a), Some(b)) = (as_i64(l), as_i64(r))
                && let Some(res) = a.checked_add(b)
            {
                return Ok(json!(res));
            }
            Ok(match (as_f64(l), as_f64(r)) {
                (Some(a), Some(b)) => json!(a + b),
                _ => Value::Null,
            })
        }
        BinaryOp::Sub => {
            if let (Some(a), Some(b)) = (as_i64(l), as_i64(r))
                && let Some(res) = a.checked_sub(b)
            {
                return Ok(json!(res));
            }
            Ok(match (as_f64(l), as_f64(r)) {
                (Some(a), Some(b)) => json!(a - b),
                _ => Value::Null,
            })
        }
        BinaryOp::Mul => {
            if let (Some(a), Some(b)) = (as_i64(l), as_i64(r))
                && let Some(res) = a.checked_mul(b)
            {
                return Ok(json!(res));
            }
            Ok(match (as_f64(l), as_f64(r)) {
                (Some(a), Some(b)) => json!(a * b),
                _ => Value::Null,
            })
        }
        BinaryOp::Div => {
            if let (Some(a), Some(b)) = (as_i64(l), as_i64(r)) {
                if b == 0 {
                    return Ok(Value::Null);
                }
                if let Some(res) = a.checked_div(b) {
                    return Ok(json!(res));
                }
            }
            Ok(match (as_f64(l), as_f64(r)) {
                (Some(a), Some(b)) if b != 0.0 => json!(a / b),
                _ => Value::Null,
            })
        }
    }
}

fn truthy(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i != 0
            } else if let Some(u) = n.as_u64() {
                u != 0
            } else {
                n.as_f64().is_some_and(|x| x != 0.0)
            }
        }
        _ => false,
    }
}

fn as_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok())),
        _ => None,
    }
}

fn as_u64(v: &Value) -> Option<u64> {
    match v {
        Value::Number(n) => n.as_u64(),
        _ => None,
    }
}

fn as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn values_equal(a: &Value, b: &Value) -> bool {
    if let (Some(x), Some(y)) = (as_i64(a), as_i64(b)) {
        return x == y;
    }
    if let (Some(x), Some(y)) = (as_u64(a), as_u64(b)) {
        return x == y;
    }
    match (as_f64(a), as_f64(b)) {
        (Some(x), Some(y)) => x == y,
        _ => a == b,
    }
}

fn compare_values(a: &Value, b: &Value) -> Ordering {
    match (a, b) {
        (Value::Null, Value::Null) => Ordering::Equal,
        (Value::Null, _) => Ordering::Less,
        (_, Value::Null) => Ordering::Greater,
        (Value::String(x), Value::String(y)) => x.cmp(y),
        (Value::Bool(x), Value::Bool(y)) => x.cmp(y),
        _ => {
            if let (Some(x), Some(y)) = (as_i64(a), as_i64(b)) {
                return x.cmp(&y);
            }
            if let (Some(x), Some(y)) = (as_u64(a), as_u64(b)) {
                return x.cmp(&y);
            }
            match (as_f64(a), as_f64(b)) {
                (Some(x), Some(y)) => x.total_cmp(&y),
                _ => a.to_string().cmp(&b.to_string()),
            }
        }
    }
}

fn sql_like(text: &str, pattern: &str) -> bool {
    let t: Vec<char> = text.chars().collect();
    let p: Vec<char> = pattern.chars().collect();
    let mut dp = vec![vec![false; p.len() + 1]; t.len() + 1];
    dp[0][0] = true;
    for j in 1..=p.len() {
        if p[j - 1] == '%' {
            dp[0][j] = dp[0][j - 1];
        }
    }
    for i in 1..=t.len() {
        for j in 1..=p.len() {
            dp[i][j] = match p[j - 1] {
                '%' => dp[i][j - 1] || dp[i - 1][j],
                '_' => dp[i - 1][j - 1],
                ch => dp[i - 1][j - 1] && t[i - 1] == ch,
            };
        }
    }
    dp[t.len()][p.len()]
}
