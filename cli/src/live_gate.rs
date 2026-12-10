//! `hlse live-gate`: gate a serving deployment on the device-interface checkers it runs.
//!
//! Native Rust implementation replacing `tools/verification/device/scripts/live_gate.py`.
//!
//! Every engine process checks the region permission map (`permission_map`) before each map,
//! unmap, and remap of a directly addressed region. A deployment with
//! `worker_config.device_check = true` also runs the device ledger (`device_model`) from its first
//! device operation on. Each engine reports its checked and refused totals once per report period;
//! the leader records them as `hlse_conformance_inputs` and `hlse_conformance_refusals` (labels
//! `replica`, `epoch`, `checker`) and each kept refusal as a `log` event of source `conformance`.
//!
//! Exit status:
//! - `0`: every required checker reported operations for every serving replica and refused none.
//! - `1`: a checker refused an operation (the first refusals are printed).
//! - `2`: inconclusive or unreadable store (missing checker, revision behind `--revision`, no
//!   serving replica, or query failure).

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::process::ExitCode;
use std::time::Duration;

use daemon::connections::command::query_admin_async;
use serde_json::Value;

use crate::cli::LiveGateArgs;

/// Device-interface rules enforced by `hlse_core::device::Rule` and `permission_map`.
const RULES: &[(&str, &str, &[&str])] = &[
    (
        "completion",
        "a rank reports batches ended only once every use of them was observed",
        &["Completion"],
    ),
    (
        "order",
        "a use that conflicts with another stream's use is issued only once that use ended or a wait covers it",
        &["Order", "Wait"],
    ),
    (
        "lease",
        "a direct range is used under a live lease of its mapping, a lease returns once its uses ended, a range is unmapped once given up with no live lease",
        &["Lease", "Return", "Owner", "Leased"],
    ),
    (
        "truth",
        "only an observed point ends a use, and a point is observed only once the device passed it",
        &["Passed", "Lost"],
    ),
    (
        "address",
        "a range is mapped again only once it was unmapped",
        &["Address"],
    ),
    (
        "contents",
        "a use reads a range only after a write that fills it since it was mapped or placed",
        &["Unwritten", "Access", "Page"],
    ),
    (
        "tables",
        "a table entry names only a held unit; a unit is given back or grown once no entry names it and every step that read one ended",
        &["Unit", "Table", "Stamp"],
    ),
    (
        "read-only",
        "a read-only range is read only and never written through the device interface",
        &["ReadOnly"],
    ),
    (
        "guard",
        "a guard page range is never mapped, leased, read, or written",
        &["Guard"],
    ),
    (
        "region",
        "a region is mapped only over addresses no held region covers, unmapped only once retired with no lease held, and its backing replaced or given back only while its device is quiet",
        &["Empty", "Overlap", "State", "Device"],
    ),
];

/// Refusal rules for operations naming an entity outside the ledger or exceeding capacity.
const WELL_FORMED: &[&str] = &["Unknown", "Batch", "Capacity"];

/// Default checkers required on every serving replica when `--checker` is omitted.
const DEFAULT_CHECKERS: &[&str] = &["device_model", "permission_map"];

/// Maximum kept refusal events printed on failure.
const SHOWN_REFUSALS: usize = 16;

/// Runs `hlse live-gate` against the admin socket specified by `args`.
pub(crate) fn run(args: &LiveGateArgs) -> ExitCode {
    let mut stdout = std::io::stdout().lock();
    let mut stderr = std::io::stderr().lock();
    let wait = if args.wait.is_finite() && args.wait > 0.0 {
        Duration::from_secs_f64(args.wait)
    } else {
        Duration::ZERO
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(error) => {
            let _ = writeln!(stderr, "live_gate: starting runtime: {error}");
            return ExitCode::from(2);
        }
    };
    let cancel = runtime.block_on(async { crate::shutdown_signal() });
    run_with(
        args,
        |statement| runtime.block_on(query_admin_async(&args.admin, statement, wait, &cancel)),
        &mut stdout,
        &mut stderr,
    )
}

fn run_with<Q>(
    args: &LiveGateArgs,
    mut query: Q,
    out: &mut impl Write,
    err: &mut impl Write,
) -> ExitCode
where
    Q: FnMut(&str) -> Result<Vec<Value>, String>,
{
    let required: Vec<String> = if args.checker.is_empty() {
        DEFAULT_CHECKERS.iter().map(|&s| s.to_owned()).collect()
    } else {
        args.checker.clone()
    };

    let (epochs, revisions, inputs, refusals, events) = match fetch_snapshot(&mut query) {
        Ok(snapshot) => snapshot,
        Err(message) => {
            let _ = writeln!(err, "live_gate: the store could not be read: {message}");
            return ExitCode::from(2);
        }
    };

    if epochs.is_empty() {
        let _ = writeln!(err, "live_gate: no replica serves");
        return ExitCode::from(2);
    }

    let _ = writeln!(
        out,
        "Checked: every device operation of the serving engine processes,"
    );
    let _ = writeln!(out, "from each process's first one on, against the rules:");
    for &(name, statement, _) in RULES {
        let _ = writeln!(out, "  {name:<10} {statement}");
    }
    let _ = writeln!(out);

    let mut inconclusive = Vec::new();
    if let Some(required_revision) = args.revision {
        let behind: BTreeMap<&str, u64> = revisions
            .iter()
            .filter_map(|(replica, &revision)| {
                (revision < required_revision).then_some((replica.as_str(), revision))
            })
            .collect();
        if !behind.is_empty() || revisions.is_empty() {
            if behind.is_empty() {
                inconclusive.push(format!("replicas before revision {required_revision}: all"));
            } else {
                let entries: Vec<String> = behind
                    .iter()
                    .map(|(replica, rev)| format!("'{replica}': {rev}"))
                    .collect();
                inconclusive.push(format!(
                    "replicas before revision {required_revision}: {{{}}}",
                    entries.join(", ")
                ));
            }
        }
    }

    let serving: BTreeSet<(String, String)> = epochs
        .iter()
        .map(|(replica, epoch)| (replica.clone(), epoch.to_string()))
        .collect();
    let reported: BTreeSet<String> = inputs
        .keys()
        .filter(|(replica, epoch, _)| serving.contains(&(replica.clone(), epoch.clone())))
        .map(|(_, _, checker)| checker.clone())
        .collect();

    let mut checkers = required.clone();
    for checker in reported {
        if !checkers.contains(&checker) {
            checkers.push(checker);
        }
    }

    let mut sorted_serving: Vec<(String, String)> = serving.iter().cloned().collect();
    sorted_serving.sort_by(|a, b| {
        let a_num = a.0.parse::<i64>().ok();
        let b_num = b.0.parse::<i64>().ok();
        a_num
            .cmp(&b_num)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut refused: u64 = 0;
    for (replica, epoch) in &sorted_serving {
        for checker in &checkers {
            let key = (replica.clone(), epoch.clone(), checker.clone());
            let Some(&checked) = inputs.get(&key) else {
                if required.contains(checker) {
                    inconclusive.push(format!(
                        "replica {replica} epoch {epoch}: {checker} reported nothing"
                    ));
                }
                continue;
            };
            let count = refusals.get(&key).copied().unwrap_or(0);
            refused = refused.saturating_add(count);
            let _ = writeln!(
                out,
                "replica {replica} epoch {epoch} {checker}: {checked} operations checked, {count} refused"
            );
        }
    }

    let kept: Vec<&RefusalEvent> = events
        .iter()
        .filter(|event| serving.contains(&(event.replica.clone(), event.epoch.clone())))
        .collect();

    if refused > 0 || !kept.is_empty() {
        let _ = writeln!(out);
        let shown = kept.len().min(SHOWN_REFUSALS);
        let _ = writeln!(
            out,
            "FAIL: {refused} operations refused; the first {shown}:"
        );
        for event in kept.iter().take(SHOWN_REFUSALS) {
            let _ = writeln!(
                out,
                "  replica {} epoch {} {}: {} refused by {} ({})",
                event.replica,
                event.epoch,
                event.checker,
                event.operation,
                event.rule,
                explain(&event.rule),
            );
            let _ = writeln!(out, "    {}", event.input);
        }
        if refused > 0 && kept.is_empty() {
            let _ = writeln!(
                out,
                "  (refusal events are kept for an hour, the epoch's record while it serves)"
            );
        }
        return ExitCode::from(1);
    }

    if !inconclusive.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "INCONCLUSIVE: the checkers did not cover the deployment:"
        );
        for reason in &inconclusive {
            let _ = writeln!(out, "  {reason}");
        }
        return ExitCode::from(2);
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "ok: no device operation was refused");
    ExitCode::SUCCESS
}

struct RefusalEvent {
    replica: String,
    epoch: String,
    checker: String,
    operation: String,
    rule: String,
    input: String,
}

type ConformanceMap = BTreeMap<(String, String, String), u64>;
type Snapshot = (
    BTreeMap<String, u64>,
    BTreeMap<String, u64>,
    ConformanceMap,
    ConformanceMap,
    Vec<RefusalEvent>,
);

fn fetch_snapshot<Q>(query: &mut Q) -> Result<Snapshot, String>
where
    Q: FnMut(&str) -> Result<Vec<Value>, String>,
{
    let epochs = query_latest(query, "hlse_replica_epoch")?;
    let revisions = query_latest(query, "hlse_replica_revision")?;
    let inputs = query_records(query, "hlse_conformance_inputs")?;
    let refusals = query_records(query, "hlse_conformance_refusals")?;
    let event_rows = query(
        "SELECT time, labels['replica'] AS replica, \
         labels['epoch'] AS epoch, labels['checker'] AS checker, \
         fields['operation'] AS operation, fields['rule'] AS rule, \
         fields['input'] AS input FROM events WHERE kind = 'log' \
         AND labels['source'] = 'conformance' ORDER BY time",
    )?;
    let mut events = Vec::with_capacity(event_rows.len());
    for row in event_rows {
        events.push(RefusalEvent {
            replica: field_string(&row, "replica")?,
            epoch: field_string(&row, "epoch")?,
            checker: field_string(&row, "checker")?,
            operation: field_string(&row, "operation")?,
            rule: field_string(&row, "rule")?,
            input: field_string(&row, "input")?,
        });
    }
    Ok((epochs, revisions, inputs, refusals, events))
}

fn query_latest<Q>(query: &mut Q, gauge: &str) -> Result<BTreeMap<String, u64>, String>
where
    Q: FnMut(&str) -> Result<Vec<Value>, String>,
{
    let sql = format!(
        "SELECT labels['replica'] AS replica, value FROM stats \
         WHERE name = '{gauge}' \
         AND time = (SELECT max(time) FROM stats WHERE name = '{gauge}')"
    );
    let rows = query(&sql)?;
    let mut out = BTreeMap::new();
    for row in rows {
        let replica = field_string(&row, "replica")?;
        let value = field_u64(&row, "value")?;
        out.insert(replica, value);
    }
    Ok(out)
}

fn query_records<Q>(query: &mut Q, gauge: &str) -> Result<ConformanceMap, String>
where
    Q: FnMut(&str) -> Result<Vec<Value>, String>,
{
    let sql = format!(
        "SELECT labels['replica'] AS replica, labels['epoch'] AS epoch, \
         labels['checker'] AS checker, max(value) AS total FROM stats \
         WHERE name = '{gauge}' GROUP BY 1, 2, 3"
    );
    let rows = query(&sql)?;
    let mut out = BTreeMap::new();
    for row in rows {
        let replica = field_string(&row, "replica")?;
        let epoch = field_string(&row, "epoch")?;
        let checker = field_string(&row, "checker")?;
        let total = field_u64(&row, "total")?;
        out.insert((replica, epoch, checker), total);
    }
    Ok(out)
}

fn field_string(row: &Value, key: &str) -> Result<String, String> {
    match row.get(key) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Number(n)) => Ok(n.to_string()),
        Some(Value::Null) | None => Ok(String::new()),
        Some(other) => Err(format!("expected string field '{key}', got {other}")),
    }
}

fn field_u64(row: &Value, key: &str) -> Result<u64, String> {
    match row.get(key) {
        Some(Value::Number(n)) => {
            if let Some(u) = n.as_u64() {
                Ok(u)
            } else if let Some(f) = n.as_f64()
                && f.is_finite()
                && f >= 0.0
            {
                Ok(f as u64)
            } else {
                Err(format!("invalid numeric field '{key}': {n}"))
            }
        }
        Some(Value::String(s)) => s
            .parse::<f64>()
            .ok()
            .filter(|f| f.is_finite() && *f >= 0.0)
            .map(|f| f as u64)
            .ok_or_else(|| format!("invalid numeric string field '{key}': {s}")),
        other => Err(format!(
            "missing or invalid numeric field '{key}': {other:?}"
        )),
    }
}

fn explain(rule: &str) -> String {
    for &(name, statement, members) in RULES {
        if members.contains(&rule) {
            return format!("{name}: {statement}");
        }
    }
    if WELL_FORMED.contains(&rule) {
        return "well-formedness: it names what the ledger does not hold".to_owned();
    }
    "a rule this command does not know".to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn parse_rows(json: &str) -> Result<Vec<Value>, String> {
        let v: Value = serde_json::from_str(json).unwrap();
        Ok(v.as_array().unwrap().clone())
    }

    #[test]
    fn live_gate_exits_zero_when_all_checkers_pass() {
        let args = LiveGateArgs {
            admin: PathBuf::from("/unused/admin.sock"),
            revision: Some(5),
            checker: Vec::new(),
            wait: 5.0,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &args,
            |sql| {
                if sql.contains("hlse_replica_epoch") {
                    parse_rows(r#"[{"replica":"0","value":3}]"#)
                } else if sql.contains("hlse_replica_revision") {
                    parse_rows(r#"[{"replica":"0","value":5}]"#)
                } else if sql.contains("hlse_conformance_inputs") {
                    parse_rows(
                        r#"[{"replica":"0","epoch":"3","checker":"device_model","total":42},{"replica":"0","epoch":"3","checker":"permission_map","total":7}]"#,
                    )
                } else if sql.contains("hlse_conformance_refusals") {
                    parse_rows(
                        r#"[{"replica":"0","epoch":"3","checker":"device_model","total":0},{"replica":"0","epoch":"3","checker":"permission_map","total":0}]"#,
                    )
                } else {
                    parse_rows("[]")
                }
            },
            &mut out,
            &mut err,
        );
        assert_eq!(
            code,
            ExitCode::SUCCESS,
            "stderr={}",
            String::from_utf8_lossy(&err)
        );
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("replica 0 epoch 3 device_model: 42 operations checked, 0 refused"));
        assert!(text.contains("ok: no device operation was refused"));
    }

    #[test]
    fn live_gate_exits_one_on_refusals_and_explains_rule() {
        let args = LiveGateArgs {
            admin: PathBuf::from("/unused/admin.sock"),
            revision: None,
            checker: Vec::new(),
            wait: 1.0,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &args,
            |sql| {
                if sql.contains("hlse_replica_epoch") {
                    parse_rows(r#"[{"replica":"0","value":2}]"#)
                } else if sql.contains("hlse_replica_revision") {
                    parse_rows(r#"[{"replica":"0","value":1}]"#)
                } else if sql.contains("hlse_conformance_inputs") {
                    parse_rows(
                        r#"[{"replica":"0","epoch":"2","checker":"device_model","total":10},{"replica":"0","epoch":"2","checker":"permission_map","total":4}]"#,
                    )
                } else if sql.contains("hlse_conformance_refusals") {
                    parse_rows(
                        r#"[{"replica":"0","epoch":"2","checker":"device_model","total":1}]"#,
                    )
                } else {
                    parse_rows(
                        r#"[{"time":1,"replica":"0","epoch":"2","checker":"device_model","operation":"read","rule":"Order","input":"stream=1"}]"#,
                    )
                }
            },
            &mut out,
            &mut err,
        );
        assert_eq!(code, ExitCode::from(1));
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("FAIL: 1 operations refused; the first 1:"));
        assert!(text.contains("refused by Order (order:"));
        assert!(explain("ReadOnly").starts_with("read-only:"));
        assert!(explain("Guard").starts_with("guard:"));
    }

    #[test]
    fn live_gate_exits_two_when_checker_missing_or_revision_behind() {
        let args = LiveGateArgs {
            admin: PathBuf::from("/unused/admin.sock"),
            revision: Some(4),
            checker: Vec::new(),
            wait: 1.0,
        };
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_with(
            &args,
            |sql| {
                if sql.contains("hlse_replica_epoch") {
                    parse_rows(r#"[{"replica":"0","value":1}]"#)
                } else if sql.contains("hlse_replica_revision") {
                    parse_rows(r#"[{"replica":"0","value":2}]"#)
                } else if sql.contains("hlse_conformance_inputs") {
                    parse_rows(
                        r#"[{"replica":"0","epoch":"1","checker":"permission_map","total":3}]"#,
                    )
                } else {
                    parse_rows("[]")
                }
            },
            &mut out,
            &mut err,
        );
        assert_eq!(code, ExitCode::from(2));
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("INCONCLUSIVE"));
        assert!(text.contains("replicas before revision 4"));
        assert!(text.contains("device_model reported nothing"));
    }
}
