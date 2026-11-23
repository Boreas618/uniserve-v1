//! Execution engine for parsed read-only SQL queries over `stats` and `events`.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::parser::{BinaryOp, Expr, SelectItem, SelectStmt, Statement, UnaryOp, parse};

/// One histogram bucket (`[lower, upper]` count).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistogramBucket {
    pub lower: f64,
    pub upper: f64,
    pub count: u64,
}

/// Histogram struct column on a `stats` row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistogramValue {
    pub count: u64,
    pub sum: f64,
    pub min: f64,
    pub max: f64,
    pub buckets: Vec<HistogramBucket>,
}

/// One row of the `stats` observation table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatRow {
    #[serde(alias = "start_ns")]
    pub time: i64,
    pub name: String,
    pub labels: BTreeMap<String, String>,
    pub value: f64,
    #[serde(default)]
    pub histogram: Option<HistogramValue>,
    pub revision: u64,
}

/// One row of the `events` observation table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventRow {
    #[serde(default)]
    pub id: u64,
    #[serde(alias = "time_ns")]
    pub time: i64,
    pub kind: String,
    pub labels: BTreeMap<String, String>,
    pub fields: BTreeMap<String, String>,
    pub revision: u64,
}

/// Snapshot of both observation tables.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub stats: Vec<StatRow>,
    pub events: Vec<EventRow>,
}

// NAME-PENDING: `TableProvider`, `TableProvider::scan`.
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
        visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), String>,
    ) -> Result<(), String>;
}

impl TableProvider for Snapshot {
    fn scan(
        &self,
        table: &str,
        _filter: &[String],
        visit: &mut dyn FnMut(Map<String, Value>) -> Result<(), String>,
    ) -> Result<(), String> {
        match table.to_ascii_lowercase().as_str() {
            "stats" => self
                .stats
                .iter()
                .try_for_each(|row| visit(row.clone().columns())),
            "events" => self
                .events
                .iter()
                .try_for_each(|row| visit(row.clone().columns())),
            other => Err(format!(
                "unknown table `{other}` (expected `stats` or `events`)"
            )),
        }
    }
}

impl StatRow {
    // NAME-PENDING: `StatRow::columns`.
    /// The row's columns as a statement reads them.
    pub fn columns(self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("time".to_owned(), json!(self.time));
        m.insert("name".to_owned(), Value::String(self.name));
        m.insert("labels".to_owned(), json!(self.labels));
        m.insert("value".to_owned(), json!(self.value));
        m.insert("histogram".to_owned(), json!(self.histogram));
        m.insert("revision".to_owned(), json!(self.revision));
        m
    }
}

impl EventRow {
    // NAME-PENDING: `EventRow::columns`.
    /// The row's columns as a statement reads them.
    pub fn columns(self) -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("id".to_owned(), json!(self.id));
        m.insert("time".to_owned(), json!(self.time));
        m.insert("kind".to_owned(), Value::String(self.kind));
        m.insert("labels".to_owned(), json!(self.labels));
        m.insert("fields".to_owned(), json!(self.fields));
        m.insert("revision".to_owned(), json!(self.revision));
        m
    }
}

// NAME-PENDING: `decode_rows`.
/// Decodes the JSON array `bytes` of rows of `table` (`stats` or `events`, in the schema of
/// [`StatRow`] or [`EventRow`]) and visits each row's columns, as [`StatRow::columns`] or
/// [`EventRow::columns`] give them, as soon as the row is decoded. A row is decoded straight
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

    /// The row's columns, in the order and representation [`StatRow::columns`] and
    /// [`EventRow::columns`] give them; a field of the other table's rows, or of neither, is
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
                    histogram = fields.next_value::<Option<HistogramValue>>()?;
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
                row.insert("histogram".to_owned(), json!(histogram));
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

/// The base's clock now (`evoserve::time::Instant::now`), nanoseconds since the UNIX epoch as an
/// exact `i64`: the instant a query's `now()` reads.
fn now_nanos() -> i64 {
    i64::try_from(evoserve::time::Instant::now().as_nanos()).unwrap_or(i64::MAX)
}

/// Executes a read-only SQL query over `snapshot` and returns JSON row objects.
pub fn execute(sql: &str, tables: &dyn TableProvider) -> Result<Vec<Value>, String> {
    execute_at(sql, tables, now_nanos())
}

/// Executes a pre-parsed read-only SQL [`Statement`] over `snapshot`.
pub fn execute_statement(
    stmt: &Statement,
    tables: &dyn TableProvider,
) -> Result<Vec<Value>, String> {
    execute_statement_at(stmt, tables, now_nanos())
}

/// Executes a read-only SQL query over `snapshot` with `now()` pinned to `now_ns` (nanoseconds
/// since the Unix epoch).
pub fn execute_at(
    sql: &str,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Result<Vec<Value>, String> {
    let stmt = parse(sql)?;
    execute_statement_at(&stmt, tables, now_ns)
}

/// Executes a pre-parsed read-only SQL [`Statement`] with `now()` pinned to `now_ns`.
pub fn execute_statement_at(
    stmt: &Statement,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Result<Vec<Value>, String> {
    match stmt {
        Statement::ShowTables => Ok(vec![json!({"table": "stats"}), json!({"table": "events"})]),
        Statement::ShowColumns(table) => match table.to_ascii_lowercase().as_str() {
            "stats" => Ok(vec![
                json!({"column": "time", "type": "Timestamp(Nanosecond, UTC)"}),
                json!({"column": "name", "type": "Utf8"}),
                json!({"column": "labels", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "value", "type": "Float64"}),
                json!({"column": "histogram", "type": "Struct"}),
                json!({"column": "revision", "type": "UInt64"}),
            ]),
            "events" => Ok(vec![
                json!({"column": "time", "type": "Timestamp(Nanosecond, UTC)"}),
                json!({"column": "kind", "type": "Utf8"}),
                json!({"column": "labels", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "fields", "type": "Map<Utf8, Utf8>"}),
                json!({"column": "revision", "type": "UInt64"}),
            ]),
            other => Err(format!(
                "unknown table `{other}` (expected `stats` or `events`)"
            )),
        },
        Statement::Select(select) => exec_select(select, tables, now_ns),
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

struct ProjectedRow {
    output: Map<String, Value>,
    /// Values in SELECT projection order so `ORDER BY <1-based ordinal>` is independent of
    /// `Map`'s alphabetical key order.
    cols: Vec<Value>,
    /// Underlying source row merged with projected columns/aliases so `ORDER BY` can reference
    /// both unprojected table columns (e.g. `ORDER BY revision`) and projected aliases.
    order_ctx: Map<String, Value>,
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

fn eval_scalar_subquery(
    sub: &SelectStmt,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Result<Value, String> {
    let rows = exec_select(sub, tables, now_ns)?;
    Ok(rows
        .into_iter()
        .next()
        .and_then(|v| match v {
            Value::Object(map) => map.into_values().next(),
            other => Some(other),
        })
        .unwrap_or(Value::Null))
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
) -> Result<Expr, String> {
    match expr {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Int(_)
        | Expr::Float(_)
        | Expr::String(_)
        | Expr::Ident(_) => Ok(expr.clone()),
        Expr::ScalarSubquery(sub) => {
            let value = eval_scalar_subquery(sub, tables, now_ns)?;
            Ok(value_to_expr(value))
        }
        Expr::MapIndex { map, key } => Ok(Expr::MapIndex {
            map: Box::new(resolve_subqueries(map, tables, now_ns)?),
            key: Box::new(resolve_subqueries(key, tables, now_ns)?),
        }),
        Expr::Unary { op, expr } => Ok(Expr::Unary {
            op: *op,
            expr: Box::new(resolve_subqueries(expr, tables, now_ns)?),
        }),
        Expr::Binary { left, op, right } => Ok(Expr::Binary {
            left: Box::new(resolve_subqueries(left, tables, now_ns)?),
            op: *op,
            right: Box::new(resolve_subqueries(right, tables, now_ns)?),
        }),
        Expr::IsNull { expr, negated } => Ok(Expr::IsNull {
            expr: Box::new(resolve_subqueries(expr, tables, now_ns)?),
            negated: *negated,
        }),
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let resolved_expr = resolve_subqueries(expr, tables, now_ns)?;
            let mut resolved_list = Vec::with_capacity(list.len());
            for item in list {
                resolved_list.push(resolve_subqueries(item, tables, now_ns)?);
            }
            Ok(Expr::InList {
                expr: Box::new(resolved_expr),
                list: resolved_list,
                negated: *negated,
            })
        }
        Expr::Cast { expr, target } => Ok(Expr::Cast {
            expr: Box::new(resolve_subqueries(expr, tables, now_ns)?),
            target: target.clone(),
        }),
        Expr::Call {
            name,
            args,
            wildcard,
        } => {
            let mut resolved_args = Vec::with_capacity(args.len());
            for arg in args {
                resolved_args.push(resolve_subqueries(arg, tables, now_ns)?);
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
) -> Result<Vec<Value>, String> {
    // Evaluate all uncorrelated scalar subqueries once up front (including nested ones, since
    // each inner `exec_select` runs the same pass) before scanning `raw_rows`.
    let filter = select
        .filter
        .as_ref()
        .map(|expr| resolve_subqueries(expr, tables, now_ns))
        .transpose()?;
    let mut projection = Vec::with_capacity(select.projection.len());
    for item in &select.projection {
        match item {
            SelectItem::Wildcard => projection.push(SelectItem::Wildcard),
            SelectItem::Expr { expr, alias } => projection.push(SelectItem::Expr {
                expr: resolve_subqueries(expr, tables, now_ns)?,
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
                        return Err(format!(
                            "GROUP BY ordinal {ordinal} names no column of the projection"
                        ));
                    }
                }
            }
            expr => expr,
        };
        group_by.push(resolve_subqueries(expr, tables, now_ns)?);
    }
    // Preserve whether each ORDER BY item was syntactically an integer column ordinal before
    // substituting scalar subqueries that might evaluate to an integer constant.
    let mut order_by = Vec::with_capacity(select.order_by.len());
    for item in &select.order_by {
        let ordinal = match item.expr {
            Expr::Int(n) => Some(n),
            _ => None,
        };
        let resolved = resolve_subqueries(&item.expr, tables, now_ns)?;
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
    // projected, as it is read; no row is kept beyond what the result needs.
    // Groups by their key's bytes, which order as the key's text does.
    let mut groups: BTreeMap<Vec<u8>, Group> = BTreeMap::new();
    let mut key = Vec::new();
    let mut projected: Vec<ProjectedRow> = Vec::new();
    // What the result's order reads of each row it keeps.
    let ordinals = order_by.iter().any(|(ordinal, _, _)| ordinal.is_some());
    let expressions = order_by.iter().any(|(ordinal, _, _)| ordinal.is_none());
    // Without an order, the first `LIMIT` rows are the result: no later row is kept.
    let enough = (!is_grouped && order_by.is_empty())
        .then_some(select.limit)
        .flatten();
    {
        let mut accept = |row: Map<String, Value>| -> Result<(), String> {
            if enough.is_some_and(|limit| projected.len() >= limit) {
                return Ok(());
            }
            let keep = match &filter {
                Some(filter) => truthy(&eval_scalar(filter, &row, tables, now_ns)?),
                None => true,
            };
            if !keep {
                return Ok(());
            }
            if !is_grouped {
                projected.push(project(
                    &row,
                    &projection,
                    select.from.as_deref(),
                    tables,
                    now_ns,
                    ordinals,
                    expressions,
                )?);
                return Ok(());
            }
            // The group's key: the JSON text of each `GROUP BY` value, read in place from the
            // row, separated by U+001F, written into one buffer that every row reuses.
            key.clear();
            for (index, expr) in group_by.iter().enumerate() {
                if index > 0 {
                    key.push(0x1f);
                }
                let value = eval_borrowed(expr, &row, tables, now_ns)?;
                serde_json::to_writer(&mut key, &*value).map_err(|error| error.to_string())?;
            }
            if let Some(group) = groups.get_mut(key.as_slice()) {
                for (accumulator, call) in group.accumulators.iter_mut().zip(&aggregates) {
                    accumulator.update(call, &row, tables, now_ns)?;
                }
                return Ok(());
            }
            // A new group keeps its first row, which its unaggregated columns read.
            let mut group = Group::new(&aggregates, None)?;
            for (accumulator, call) in group.accumulators.iter_mut().zip(&aggregates) {
                accumulator.update(call, &row, tables, now_ns)?;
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
                        let name = alias
                            .clone()
                            .unwrap_or_else(|| default_col_name(expr, idx));
                        let val = eval_group(expr, &group, &aggregates, tables, now_ns)?;
                        cols.push(val.clone());
                        obj.insert(name, val);
                    }
                }
            }
            let mut order_ctx = group.first.unwrap_or_default();
            for (k, v) in &obj {
                order_ctx.insert(k.clone(), v.clone());
            }
            projected.push(ProjectedRow {
                output: obj,
                cols,
                order_ctx,
            });
        }
    }

    if !order_by.is_empty() {
        for (ordinal, _, _) in &order_by {
            if let Some(ordinal) = *ordinal {
                if ordinal < 1 {
                    return Err(format!("ORDER BY ordinal {ordinal} must be >= 1"));
                }
                let col_idx = usize::try_from(ordinal - 1)
                    .map_err(|_| format!("ORDER BY ordinal {ordinal} out of range"))?;
                if let Some(first) = projected.first()
                    && col_idx >= first.cols.len()
                {
                    return Err(format!(
                        "ORDER BY ordinal {ordinal} out of range (query projects {} columns)",
                        first.cols.len()
                    ));
                }
            }
        }
        projected.sort_by(|a, b| {
            for (ordinal, expr, desc) in &order_by {
                let (va, vb) = if let Some(ordinal) = *ordinal {
                    let idx = usize::try_from(ordinal - 1).unwrap_or(usize::MAX);
                    (
                        a.cols.get(idx).cloned().unwrap_or(Value::Null),
                        b.cols.get(idx).cloned().unwrap_or(Value::Null),
                    )
                } else {
                    (
                        eval_scalar(expr, &a.order_ctx, tables, now_ns).unwrap_or(Value::Null),
                        eval_scalar(expr, &b.order_ctx, tables, now_ns).unwrap_or(Value::Null),
                    )
                };
                let ord = compare_values(&va, &vb);
                let ord = if *desc { ord.reverse() } else { ord };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        });
    }

    if let Some(limit) = select.limit {
        projected.truncate(limit);
    }

    Ok(projected.into_iter().map(|r| Value::Object(r.output)).collect())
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
pub(crate) fn extract_column_literals(filter: Option<&Expr>, column: &str) -> Option<BTreeSet<String>> {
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
/// A result holds every row it projects until it is sorted and written, so a row keeps what its
/// `ORDER BY` reads alone: its columns in projection order when an item is an ordinal
/// (`ordinals`), and its source row with the projected aliases when an item is an expression
/// (`expressions`).
fn project(
    row: &Map<String, Value>,
    projection: &[SelectItem],
    from: Option<&str>,
    tables: &dyn TableProvider,
    now_ns: i64,
    ordinals: bool,
    expressions: bool,
) -> Result<ProjectedRow, String> {
    let mut obj = Map::new();
    let mut cols = Vec::new();
    for (idx, item) in projection.iter().enumerate() {
        match item {
            SelectItem::Wildcard => append_wildcard(row, from, &mut obj, &mut cols),
            SelectItem::Expr { expr, alias } => {
                let name = alias.clone().unwrap_or_else(|| default_col_name(expr, idx));
                let val = eval_scalar(expr, row, tables, now_ns)?;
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
    ) -> Result<(), String> {
        let Expr::Call { args, wildcard, .. } = call else {
            return Ok(());
        };
        // The argument as the row holds it: a value is copied only into a minimum or maximum.
        let argument = || match args.first() {
            Some(arg) => eval_borrowed(arg, row, tables, now_ns),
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
) -> Result<Value, String> {
    let first_row = |expr: &Expr| match &group.first {
        Some(first) => eval_scalar(expr, first, tables, now_ns),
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
                    let v = eval_group(arg, group, aggregates, tables, now_ns)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                Ok(Value::Null)
            }
            "NOW" => {
                if !args.is_empty() {
                    return Err("NOW() takes no arguments".to_owned());
                }
                Ok(json!(now_ns))
            }
            _ => first_row(expr),
        },
        Expr::Cast { expr, target } => {
            let v = eval_group(expr, group, aggregates, tables, now_ns)?;
            apply_cast(v, target)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_group(expr, group, aggregates, tables, now_ns)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::Binary { left, op, right } => {
            let l = eval_group(left, group, aggregates, tables, now_ns)?;
            let r = eval_group(right, group, aggregates, tables, now_ns)?;
            apply_binary(*op, &l, &r)
        }
        Expr::Unary { op, expr } => {
            let v = eval_group(expr, group, aggregates, tables, now_ns)?;
            apply_unary(*op, &v)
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
) -> Result<Cow<'r, Value>, String> {
    match expr {
        Expr::Ident(name) => Ok(row.get(name).map_or(Cow::Owned(Value::Null), Cow::Borrowed)),
        Expr::MapIndex { map, key } => {
            let key = eval_scalar(key, row, tables, now_ns)?;
            let Some(key) = key.as_str() else {
                return Ok(Cow::Owned(Value::Null));
            };
            Ok(match eval_borrowed(map, row, tables, now_ns)? {
                Cow::Borrowed(Value::Object(map)) => {
                    map.get(key).map_or(Cow::Owned(Value::Null), Cow::Borrowed)
                }
                Cow::Owned(Value::Object(map)) => {
                    Cow::Owned(map.get(key).cloned().unwrap_or(Value::Null))
                }
                _ => Cow::Owned(Value::Null),
            })
        }
        other => eval_scalar(other, row, tables, now_ns).map(Cow::Owned),
    }
}

fn eval_scalar(
    expr: &Expr,
    row: &Map<String, Value>,
    tables: &dyn TableProvider,
    now_ns: i64,
) -> Result<Value, String> {
    match expr {
        Expr::Null => Ok(Value::Null),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Int(n) => Ok(json!(n)),
        Expr::Float(n) => Ok(json!(n)),
        Expr::String(s) => Ok(Value::String(s.clone())),
        Expr::Ident(_) | Expr::MapIndex { .. } => {
            eval_borrowed(expr, row, tables, now_ns).map(Cow::into_owned)
        }
        Expr::Unary { op, expr } => {
            let v = eval_borrowed(expr, row, tables, now_ns)?;
            apply_unary(*op, &v)
        }
        Expr::Binary { left, op, right } => {
            let l = eval_borrowed(left, row, tables, now_ns)?;
            let r = eval_borrowed(right, row, tables, now_ns)?;
            apply_binary(*op, &l, &r)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_borrowed(expr, row, tables, now_ns)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let target = eval_borrowed(expr, row, tables, now_ns)?;
            let mut found = false;
            for item in list {
                let candidate = eval_scalar(item, row, tables, now_ns)?;
                if values_equal(&target, &candidate) {
                    found = true;
                    break;
                }
            }
            Ok(Value::Bool(if *negated { !found } else { found }))
        }
        Expr::Cast { expr, target } => {
            let v = eval_scalar(expr, row, tables, now_ns)?;
            apply_cast(v, target)
        }
        Expr::Call { name, args, .. } => match name.as_str() {
            "NOW" => {
                if !args.is_empty() {
                    return Err("NOW() takes no arguments".to_owned());
                }
                Ok(json!(now_ns))
            }
            "DATE_TRUNC" => {
                if args.len() != 2 {
                    return Err("DATE_TRUNC requires two arguments: (unit, timestamp)".to_owned());
                }
                let unit_val = eval_scalar(&args[0], row, tables, now_ns)?;
                let ts_val = eval_scalar(&args[1], row, tables, now_ns)?;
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
                    other => return Err(format!("unsupported DATE_TRUNC unit `{other}`")),
                };
                Ok(json!(ts.div_euclid(quantum) * quantum))
            }
            "LOWER" => {
                let v = args
                    .first()
                    .map(|a| eval_scalar(a, row, tables, now_ns))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_lowercase())))
            }
            "UPPER" => {
                let v = args
                    .first()
                    .map(|a| eval_scalar(a, row, tables, now_ns))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_uppercase())))
            }
            "COALESCE" => {
                for arg in args {
                    let v = eval_scalar(arg, row, tables, now_ns)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                Ok(Value::Null)
            }
            other => Err(format!("unsupported SQL function `{other}`")),
        },
        Expr::ScalarSubquery(sub) => eval_scalar_subquery(sub, tables, now_ns),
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
