//! Execution engine for parsed read-only SQL queries over `stats` and `events`.

use std::cmp::Ordering;
use std::collections::BTreeMap;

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

/// Returns the current Unix epoch timestamp in nanoseconds as exact `i64`.
///
/// Inside `wasm32`, reads the base's `Clock` service (`uniserve::time::Instant::now`).
/// On native targets (such as unit tests outside wasm32), reads `SystemTime::now()`,
/// matching `registry::objects::SystemClock`.
fn now_nanos() -> i64 {
    #[cfg(target_arch = "wasm32")]
    {
        i64::try_from(uniserve::time::Instant::now().as_nanos()).unwrap_or(i64::MAX)
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| i64::try_from(since.as_nanos()).unwrap_or(i64::MAX))
    }
}

/// Executes a read-only SQL query over `snapshot` and returns JSON row objects.
pub fn execute(sql: &str, snapshot: &Snapshot) -> Result<Vec<Value>, String> {
    execute_at(sql, snapshot, now_nanos())
}

/// Executes a pre-parsed read-only SQL [`Statement`] over `snapshot`.
pub fn execute_statement(stmt: &Statement, snapshot: &Snapshot) -> Result<Vec<Value>, String> {
    execute_statement_at(stmt, snapshot, now_nanos())
}

/// Executes a read-only SQL query over `snapshot` with `now()` pinned to `now_ns` (nanoseconds
/// since the Unix epoch).
pub fn execute_at(sql: &str, snapshot: &Snapshot, now_ns: i64) -> Result<Vec<Value>, String> {
    let stmt = parse(sql)?;
    execute_statement_at(&stmt, snapshot, now_ns)
}

/// Executes a pre-parsed read-only SQL [`Statement`] with `now()` pinned to `now_ns`.
pub fn execute_statement_at(
    stmt: &Statement,
    snapshot: &Snapshot,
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
        Statement::Select(select) => exec_select(select, snapshot, now_ns),
    }
}

fn table_rows(name: &str, snapshot: &Snapshot) -> Result<Vec<Map<String, Value>>, String> {
    match name.to_ascii_lowercase().as_str() {
        "stats" => Ok(snapshot
            .stats
            .iter()
            .map(|row| {
                let mut m = Map::new();
                m.insert("time".to_owned(), json!(row.time));
                m.insert("name".to_owned(), json!(row.name));
                m.insert("labels".to_owned(), json!(row.labels));
                m.insert("value".to_owned(), json!(row.value));
                m.insert("histogram".to_owned(), json!(row.histogram));
                m.insert("revision".to_owned(), json!(row.revision));
                m
            })
            .collect()),
        "events" => Ok(snapshot
            .events
            .iter()
            .map(|row| {
                let mut m = Map::new();
                m.insert("id".to_owned(), json!(row.id));
                m.insert("time".to_owned(), json!(row.time));
                m.insert("kind".to_owned(), json!(row.kind));
                m.insert("labels".to_owned(), json!(row.labels));
                m.insert("fields".to_owned(), json!(row.fields));
                m.insert("revision".to_owned(), json!(row.revision));
                m
            })
            .collect()),
        other => Err(format!("unknown table `{other}` (expected `stats` or `events`)")),
    }
}

fn has_aggregate(expr: &Expr) -> bool {
    match expr {
        Expr::Call { name, .. } => matches!(name.as_str(), "COUNT" | "SUM" | "AVG" | "MIN" | "MAX"),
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
    snapshot: &Snapshot,
    now_ns: i64,
) -> Result<Value, String> {
    let rows = exec_select(sub, snapshot, now_ns)?;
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
fn resolve_subqueries(expr: &Expr, snapshot: &Snapshot, now_ns: i64) -> Result<Expr, String> {
    match expr {
        Expr::Null
        | Expr::Bool(_)
        | Expr::Int(_)
        | Expr::Float(_)
        | Expr::String(_)
        | Expr::Ident(_) => Ok(expr.clone()),
        Expr::ScalarSubquery(sub) => {
            let value = eval_scalar_subquery(sub, snapshot, now_ns)?;
            Ok(value_to_expr(value))
        }
        Expr::MapIndex { map, key } => Ok(Expr::MapIndex {
            map: Box::new(resolve_subqueries(map, snapshot, now_ns)?),
            key: Box::new(resolve_subqueries(key, snapshot, now_ns)?),
        }),
        Expr::Unary { op, expr } => Ok(Expr::Unary {
            op: *op,
            expr: Box::new(resolve_subqueries(expr, snapshot, now_ns)?),
        }),
        Expr::Binary { left, op, right } => Ok(Expr::Binary {
            left: Box::new(resolve_subqueries(left, snapshot, now_ns)?),
            op: *op,
            right: Box::new(resolve_subqueries(right, snapshot, now_ns)?),
        }),
        Expr::IsNull { expr, negated } => Ok(Expr::IsNull {
            expr: Box::new(resolve_subqueries(expr, snapshot, now_ns)?),
            negated: *negated,
        }),
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let resolved_expr = resolve_subqueries(expr, snapshot, now_ns)?;
            let mut resolved_list = Vec::with_capacity(list.len());
            for item in list {
                resolved_list.push(resolve_subqueries(item, snapshot, now_ns)?);
            }
            Ok(Expr::InList {
                expr: Box::new(resolved_expr),
                list: resolved_list,
                negated: *negated,
            })
        }
        Expr::Cast { expr, target } => Ok(Expr::Cast {
            expr: Box::new(resolve_subqueries(expr, snapshot, now_ns)?),
            target: target.clone(),
        }),
        Expr::Call {
            name,
            args,
            wildcard,
        } => {
            let mut resolved_args = Vec::with_capacity(args.len());
            for arg in args {
                resolved_args.push(resolve_subqueries(arg, snapshot, now_ns)?);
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
    snapshot: &Snapshot,
    now_ns: i64,
) -> Result<Vec<Value>, String> {
    // Evaluate all uncorrelated scalar subqueries once up front (including nested ones, since
    // each inner `exec_select` runs the same pass) before scanning `raw_rows`.
    let filter = select
        .filter
        .as_ref()
        .map(|expr| resolve_subqueries(expr, snapshot, now_ns))
        .transpose()?;
    let mut projection = Vec::with_capacity(select.projection.len());
    for item in &select.projection {
        match item {
            SelectItem::Wildcard => projection.push(SelectItem::Wildcard),
            SelectItem::Expr { expr, alias } => projection.push(SelectItem::Expr {
                expr: resolve_subqueries(expr, snapshot, now_ns)?,
                alias: alias.clone(),
            }),
        }
    }
    let mut group_by = Vec::with_capacity(select.group_by.len());
    for expr in &select.group_by {
        group_by.push(resolve_subqueries(expr, snapshot, now_ns)?);
    }
    // Preserve whether each ORDER BY item was syntactically an integer column ordinal before
    // substituting scalar subqueries that might evaluate to an integer constant.
    let mut order_by = Vec::with_capacity(select.order_by.len());
    for item in &select.order_by {
        let ordinal = match item.expr {
            Expr::Int(n) => Some(n),
            _ => None,
        };
        let resolved = resolve_subqueries(&item.expr, snapshot, now_ns)?;
        order_by.push((ordinal, resolved, item.desc));
    }

    let raw_rows = match &select.from {
        Some(table) => table_rows(table, snapshot)?,
        None => vec![Map::new()],
    };
    let mut filtered = Vec::new();
    for row in raw_rows {
        let keep = match &filter {
            Some(filter) => truthy(&eval_scalar(filter, &row, snapshot, now_ns)?),
            None => true,
        };
        if keep {
            filtered.push(row);
        }
    }

    let is_grouped = !group_by.is_empty()
        || projection.iter().any(|item| match item {
            SelectItem::Wildcard => false,
            SelectItem::Expr { expr, .. } => has_aggregate(expr),
        });

    let mut projected: Vec<ProjectedRow> = if is_grouped {
        let mut groups: BTreeMap<String, Vec<Map<String, Value>>> = BTreeMap::new();
        if group_by.is_empty() {
            groups.insert(String::new(), filtered);
        } else {
            for row in filtered {
                let mut key_parts = Vec::with_capacity(group_by.len());
                for expr in &group_by {
                    key_parts.push(eval_scalar(expr, &row, snapshot, now_ns)?.to_string());
                }
                groups.entry(key_parts.join("\x1f")).or_default().push(row);
            }
        }
        let mut out = Vec::with_capacity(groups.len());
        for (_, group_rows) in groups {
            let mut obj = Map::new();
            let mut cols = Vec::new();
            for (idx, item) in projection.iter().enumerate() {
                match item {
                    SelectItem::Wildcard => {
                        if let Some(first) = group_rows.first() {
                            append_wildcard(first, select.from.as_deref(), &mut obj, &mut cols);
                        }
                    }
                    SelectItem::Expr { expr, alias } => {
                        let name = alias
                            .clone()
                            .unwrap_or_else(|| default_col_name(expr, idx));
                        let val = eval_group(expr, &group_rows, snapshot, now_ns)?;
                        cols.push(val.clone());
                        obj.insert(name, val);
                    }
                }
            }
            let mut order_ctx = group_rows.first().cloned().unwrap_or_default();
            for (k, v) in &obj {
                order_ctx.insert(k.clone(), v.clone());
            }
            out.push(ProjectedRow {
                output: obj,
                cols,
                order_ctx,
            });
        }
        out
    } else {
        let mut out = Vec::with_capacity(filtered.len());
        for row in &filtered {
            let mut obj = Map::new();
            let mut cols = Vec::new();
            for (idx, item) in projection.iter().enumerate() {
                match item {
                    SelectItem::Wildcard => {
                        append_wildcard(row, select.from.as_deref(), &mut obj, &mut cols);
                    }
                    SelectItem::Expr { expr, alias } => {
                        let name = alias
                            .clone()
                            .unwrap_or_else(|| default_col_name(expr, idx));
                        let val = eval_scalar(expr, row, snapshot, now_ns)?;
                        cols.push(val.clone());
                        obj.insert(name, val);
                    }
                }
            }
            let mut order_ctx = row.clone();
            for (k, v) in &obj {
                order_ctx.insert(k.clone(), v.clone());
            }
            out.push(ProjectedRow {
                output: obj,
                cols,
                order_ctx,
            });
        }
        out
    };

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
                        eval_scalar(expr, &a.order_ctx, snapshot, now_ns).unwrap_or(Value::Null),
                        eval_scalar(expr, &b.order_ctx, snapshot, now_ns).unwrap_or(Value::Null),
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

fn eval_group(
    expr: &Expr,
    rows: &[Map<String, Value>],
    snapshot: &Snapshot,
    now_ns: i64,
) -> Result<Value, String> {
    match expr {
        Expr::Call {
            name,
            args,
            wildcard,
        } => match name.as_str() {
            "COUNT" => {
                if *wildcard {
                    Ok(json!(rows.len()))
                } else if let Some(arg) = args.first() {
                    let mut count = 0u64;
                    for row in rows {
                        if !eval_scalar(arg, row, snapshot, now_ns)?.is_null() {
                            count += 1;
                        }
                    }
                    Ok(json!(count))
                } else {
                    Err("COUNT requires an argument or `*`".to_owned())
                }
            }
            "SUM" | "AVG" => {
                let arg = args
                    .first()
                    .ok_or_else(|| format!("{name} requires one argument"))?;
                let mut total = 0.0f64;
                let mut count = 0u64;
                for row in rows {
                    if let Some(n) = as_f64(&eval_scalar(arg, row, snapshot, now_ns)?) {
                        total += n;
                        count += 1;
                    }
                }
                if count == 0 {
                    Ok(Value::Null)
                } else if name == "SUM" {
                    Ok(json!(total))
                } else {
                    Ok(json!(total / count as f64))
                }
            }
            "MIN" | "MAX" => {
                let arg = args
                    .first()
                    .ok_or_else(|| format!("{name} requires one argument"))?;
                let mut best: Option<Value> = None;
                for row in rows {
                    let val = eval_scalar(arg, row, snapshot, now_ns)?;
                    if val.is_null() {
                        continue;
                    }
                    let replace = match &best {
                        None => true,
                        Some(current) => {
                            let ord = compare_values(&val, current);
                            if name == "MIN" {
                                ord == Ordering::Less
                            } else {
                                ord == Ordering::Greater
                            }
                        }
                    };
                    if replace {
                        best = Some(val);
                    }
                }
                Ok(best.unwrap_or(Value::Null))
            }
            "COALESCE" => {
                for arg in args {
                    let v = eval_group(arg, rows, snapshot, now_ns)?;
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
            _ => match rows.first() {
                Some(first) => eval_scalar(expr, first, snapshot, now_ns),
                None => Ok(Value::Null),
            },
        },
        Expr::Cast { expr, target } => {
            let v = eval_group(expr, rows, snapshot, now_ns)?;
            apply_cast(v, target)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_group(expr, rows, snapshot, now_ns)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::Binary { left, op, right } => {
            let l = eval_group(left, rows, snapshot, now_ns)?;
            let r = eval_group(right, rows, snapshot, now_ns)?;
            apply_binary(*op, &l, &r)
        }
        Expr::Unary { op, expr } => {
            let v = eval_group(expr, rows, snapshot, now_ns)?;
            apply_unary(*op, &v)
        }
        _ => match rows.first() {
            Some(first) => eval_scalar(expr, first, snapshot, now_ns),
            None => Ok(Value::Null),
        },
    }
}

fn eval_scalar(
    expr: &Expr,
    row: &Map<String, Value>,
    snapshot: &Snapshot,
    now_ns: i64,
) -> Result<Value, String> {
    match expr {
        Expr::Null => Ok(Value::Null),
        Expr::Bool(b) => Ok(Value::Bool(*b)),
        Expr::Int(n) => Ok(json!(n)),
        Expr::Float(n) => Ok(json!(n)),
        Expr::String(s) => Ok(Value::String(s.clone())),
        Expr::Ident(name) => Ok(row.get(name).cloned().unwrap_or(Value::Null)),
        Expr::MapIndex { map, key } => {
            let m = eval_scalar(map, row, snapshot, now_ns)?;
            let k = eval_scalar(key, row, snapshot, now_ns)?;
            let Some(k_str) = k.as_str() else {
                return Ok(Value::Null);
            };
            match m {
                Value::Object(obj) => Ok(obj.get(k_str).cloned().unwrap_or(Value::Null)),
                _ => Ok(Value::Null),
            }
        }
        Expr::Unary { op, expr } => {
            let v = eval_scalar(expr, row, snapshot, now_ns)?;
            apply_unary(*op, &v)
        }
        Expr::Binary { left, op, right } => {
            let l = eval_scalar(left, row, snapshot, now_ns)?;
            let r = eval_scalar(right, row, snapshot, now_ns)?;
            apply_binary(*op, &l, &r)
        }
        Expr::IsNull { expr, negated } => {
            let is_null = eval_scalar(expr, row, snapshot, now_ns)?.is_null();
            Ok(Value::Bool(if *negated { !is_null } else { is_null }))
        }
        Expr::InList {
            expr,
            list,
            negated,
        } => {
            let target = eval_scalar(expr, row, snapshot, now_ns)?;
            let mut found = false;
            for item in list {
                let candidate = eval_scalar(item, row, snapshot, now_ns)?;
                if values_equal(&target, &candidate) {
                    found = true;
                    break;
                }
            }
            Ok(Value::Bool(if *negated { !found } else { found }))
        }
        Expr::Cast { expr, target } => {
            let v = eval_scalar(expr, row, snapshot, now_ns)?;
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
                let unit_val = eval_scalar(&args[0], row, snapshot, now_ns)?;
                let ts_val = eval_scalar(&args[1], row, snapshot, now_ns)?;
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
                    .map(|a| eval_scalar(a, row, snapshot, now_ns))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_lowercase())))
            }
            "UPPER" => {
                let v = args
                    .first()
                    .map(|a| eval_scalar(a, row, snapshot, now_ns))
                    .transpose()?
                    .unwrap_or(Value::Null);
                Ok(v.as_str()
                    .map_or(Value::Null, |s| Value::String(s.to_ascii_uppercase())))
            }
            "COALESCE" => {
                for arg in args {
                    let v = eval_scalar(arg, row, snapshot, now_ns)?;
                    if !v.is_null() {
                        return Ok(v);
                    }
                }
                Ok(Value::Null)
            }
            other => Err(format!("unsupported SQL function `{other}`")),
        },
        Expr::ScalarSubquery(sub) => eval_scalar_subquery(sub, snapshot, now_ns),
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
