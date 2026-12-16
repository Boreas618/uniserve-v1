//! `hlse live-gate`: gate a serving deployment on the device-interface checkers it runs.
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
use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use serde_json::Value;
use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::net::UnixStream;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::cli::LiveGateArgs;

/// Upper bound on a single `/admin/query` JSON response body (wire message limit).
const MAX_ADMIN_QUERY_BYTES: usize = proto::MESSAGE_BYTES;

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
    for (name, statement) in rule_summaries() {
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

fn rule_summaries() -> [(&'static str, &'static str); 10] {
    use hlse_core::device::Rule;
    use hlse_core::regions::RegionError;
    [
        Rule::Completion.explanation(),
        Rule::Order.explanation(),
        Rule::Lease.explanation(),
        Rule::Passed.explanation(),
        Rule::Address.explanation(),
        Rule::Unwritten.explanation(),
        Rule::Unit.explanation(),
        Rule::ReadOnly.explanation(),
        Rule::Guard.explanation(),
        RegionError::State.explanation(),
    ]
}

fn explain(rule: &str) -> String {
    if let Some(parsed) = hlse_core::device::Rule::from_name(rule) {
        let (name, statement) = parsed.explanation();
        return format!("{name}: {statement}");
    }
    if let Some(parsed) = hlse_core::regions::RegionError::from_name(rule) {
        let (name, statement) = parsed.explanation();
        return format!("{name}: {statement}");
    }
    "a rule this command does not know".to_owned()
}

/// Queries `/admin/query` on the leader's Unix `admin.sock`, bounding every I/O attempt by
/// [`daemon::DEFAULT_NODE_LEASE`] (capped by any remaining `wait` budget) and honouring RFC 9110
/// `Retry-After` delays on HTTP `503`.
async fn query_admin_async(
    admin: &Path,
    statement: &str,
    wait: Duration,
    cancel: &CancellationToken,
) -> Result<Vec<Value>, String> {
    query_admin_with_attempt_timeout(admin, statement, wait, daemon::DEFAULT_NODE_LEASE, cancel)
        .await
}

async fn query_admin_with_attempt_timeout(
    admin: &Path,
    statement: &str,
    wait: Duration,
    attempt_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<Vec<Value>, String> {
    let deadline = (!wait.is_zero()).then(|| Instant::now() + wait);
    let target = format!("/admin/query?q={}", percent_encode(statement));

    loop {
        if cancel.is_cancelled() {
            return Err("/admin/query cancelled".to_owned());
        }
        let io_timeout = match deadline {
            Some(limit) => {
                let remaining = limit.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(format!(
                        "/admin/query timed out after {:.3} s",
                        wait.as_secs_f64()
                    ));
                }
                remaining.min(attempt_timeout)
            }
            // `--wait 0` disables retries (single attempt), never socket I/O timeouts.
            None => attempt_timeout,
        };
        let response = unix_http_get_async(admin, &target, io_timeout, cancel).await?;
        if response.status == 200 {
            let value: Value = serde_json::from_slice(&response.body)
                .map_err(|error| format!("decoding /admin/query JSON: {error}"))?;
            return value
                .as_array()
                .cloned()
                .ok_or_else(|| "expected JSON array from /admin/query".to_owned());
        }

        if response.status == 503
            && let Some(limit) = deadline
            && let Some(retry_secs) = response
                .retry_after
                .as_deref()
                .and_then(|value| value.trim().parse::<f64>().ok())
                .filter(|secs| secs.is_finite() && *secs >= 0.0)
        {
            let remaining = limit.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "/admin/query timed out after {:.3} s",
                    wait.as_secs_f64()
                ));
            }
            let delay = Duration::from_secs_f64(retry_secs).min(remaining);
            if !delay.is_zero() {
                tokio::select! {
                    () = cancel.cancelled() => {
                        return Err("/admin/query cancelled".to_owned());
                    }
                    () = tokio::time::sleep(delay) => {}
                }
            }
            if Instant::now() < limit {
                continue;
            }
        }

        let text = String::from_utf8_lossy(&response.body);
        return Err(format!("/admin/query answered {}: {text}", response.status));
    }
}

struct AdminHttpResponse {
    status: u16,
    retry_after: Option<String>,
    body: Vec<u8>,
}

async fn unix_http_get_async(
    admin: &Path,
    target: &str,
    io_timeout: Duration,
    cancel: &CancellationToken,
) -> Result<AdminHttpResponse, String> {
    let io_future = async {
        let mut stream = UnixStream::connect(admin)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;

        let request = format!("GET {target} HTTP/1.1\r\nHost: admin\r\nConnection: close\r\n\r\n");
        stream
            .write_all(request.as_bytes())
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        stream
            .flush()
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|code| code.parse::<u16>().ok())
            .ok_or_else(|| format!("malformed HTTP status line: {:?}", status_line.trim()))?;

        let mut content_length: Option<usize> = None;
        let mut chunked = false;
        let mut retry_after = None;
        loop {
            let mut header = String::new();
            let read = reader
                .read_line(&mut header)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            if read == 0 {
                break;
            }
            let trimmed = header.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, value)) = trimmed.split_once(':') {
                let value = value.trim();
                if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse::<usize>().ok();
                } else if name.eq_ignore_ascii_case("transfer-encoding")
                    && value.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                } else if name.eq_ignore_ascii_case("retry-after") {
                    retry_after = Some(value.to_owned());
                }
            }
        }

        let body = if chunked {
            read_chunked_body_async(&mut reader, admin).await?
        } else if let Some(len) = content_length {
            if len > MAX_ADMIN_QUERY_BYTES {
                return Err(format!(
                    "/admin/query response of {len} bytes exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
                ));
            }
            let mut body = vec![0_u8; len];
            reader
                .read_exact(&mut body)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            body
        } else {
            let mut body = Vec::new();
            reader
                .take((MAX_ADMIN_QUERY_BYTES + 1) as u64)
                .read_to_end(&mut body)
                .await
                .map_err(|error| format!("{}: {error}", admin.display()))?;
            if body.len() > MAX_ADMIN_QUERY_BYTES {
                return Err(format!(
                    "/admin/query response exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
                ));
            }
            body
        };

        Ok(AdminHttpResponse {
            status,
            retry_after,
            body,
        })
    };

    tokio::select! {
        () = cancel.cancelled() => Err("/admin/query cancelled".to_owned()),
        outcome = tokio::time::timeout(io_timeout, io_future) => {
            outcome.map_err(|_| {
                format!(
                    "{}: /admin/query I/O timed out after {:.3} s",
                    admin.display(),
                    io_timeout.as_secs_f64()
                )
            })?
        }
    }
}

async fn read_chunked_body_async(
    reader: &mut BufReader<UnixStream>,
    admin: &Path,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        let read = reader
            .read_line(&mut size_line)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        if read == 0 {
            return Err("unexpected EOF while reading chunked HTTP body".to_owned());
        }
        let size_hex = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or_default()
            .trim();
        let chunk_len = usize::from_str_radix(size_hex, 16)
            .map_err(|error| format!("invalid chunk size '{size_hex}': {error}"))?;
        if chunk_len == 0 {
            break;
        }
        if out.len().saturating_add(chunk_len) > MAX_ADMIN_QUERY_BYTES {
            return Err(format!(
                "/admin/query chunked response exceeds {MAX_ADMIN_QUERY_BYTES}-byte limit"
            ));
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..])
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
        let mut crlf = [0_u8; 2];
        reader
            .read_exact(&mut crlf)
            .await
            .map_err(|error| format!("{}: {error}", admin.display()))?;
    }
    Ok(out)
}

fn percent_encode(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(char::from(byte));
        } else {
            use std::fmt::Write as _;
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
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

    #[tokio::test]
    async fn query_admin_retries_503_and_decodes_chunked_json_over_unix_socket() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let server_calls = Arc::clone(&calls);
        let server = tokio::spawn(async move {
            for _ in 0..3 {
                let (stream, _) = listener.accept().await.unwrap();
                let mut reader = BufReader::new(stream);
                let mut line = String::new();
                let _ = reader.read_line(&mut line).await;
                loop {
                    let mut header = String::new();
                    if reader.read_line(&mut header).await.unwrap_or(0) == 0
                        || header == "\r\n"
                        || header == "\n"
                    {
                        break;
                    }
                }
                let idx = server_calls.fetch_add(1, Ordering::Relaxed);
                let mut stream = reader.into_inner();
                let response = if idx == 0 {
                    // RFC 9110 `Retry-After: 0` is valid and must retry immediately.
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy".to_owned()
                } else if idx == 1 {
                    "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 0.01\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy".to_owned()
                } else {
                    let body = r#"[{"replica":"0","value":3}]"#;
                    format!(
                        "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:X}\r\n{body}\r\n0\r\n\r\n",
                        body.len()
                    )
                };
                let _ = stream.write_all(response.as_bytes()).await;
                let _ = stream.flush().await;
            }
        });

        let cancel = CancellationToken::new();
        let rows = query_admin_async(&sock, "SELECT 1", Duration::from_secs(5), &cancel)
            .await
            .unwrap();
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["replica"], "0");
        assert_eq!(rows[0]["value"], 3);
        server.await.unwrap();
    }

    #[tokio::test]
    async fn query_admin_bounds_io_timeout_by_wait_and_rejects_503_without_retry_after() {
        use tokio::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 256];
            let _ = s1.read(&mut buf).await;
            let _ = s1
                .write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
                )
                .await;
            let _ = s1.flush().await;

            let (_s2, _) = listener.accept().await.unwrap();
            let (_s3, _) = listener.accept().await.unwrap();
            let _ = done_rx.await;
        });

        let cancel = CancellationToken::new();
        let err = query_admin_async(&sock, "SELECT 1", Duration::from_secs(5), &cancel)
            .await
            .unwrap_err();
        assert!(err.contains("503"), "{err}");

        let started = Instant::now();
        let err = query_admin_async(&sock, "SELECT 1", Duration::from_millis(80), &cancel)
            .await
            .unwrap_err();
        let elapsed = started.elapsed();
        assert!(
            elapsed < Duration::from_secs(2),
            "socket read must be bounded by `wait`, elapsed {elapsed:?}, err={err}"
        );

        let started = Instant::now();
        let err = query_admin_with_attempt_timeout(
            &sock,
            "SELECT 1",
            Duration::ZERO,
            Duration::from_millis(80),
            &cancel,
        )
        .await
        .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(2) && err.contains("timed out"),
            "wait == 0 must keep finite per-attempt I/O timeout, err={err}"
        );
        let _ = done_tx.send(());
        server.await.unwrap();
    }

    #[tokio::test]
    async fn query_admin_async_cancels_during_retry_after_wait() {
        use tokio::net::UnixListener;

        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("admin.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        let (replied_tx, replied_rx) = tokio::sync::oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = [0_u8; 256];
            let _ = stream.read(&mut buf).await;
            let _ = stream
                .write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 60\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy",
                )
                .await;
            let _ = stream.flush().await;
            let _ = replied_tx.send(());
        });

        let cancel = CancellationToken::new();
        let cancel_bg = cancel.clone();
        tokio::spawn(async move {
            let _ = replied_rx.await;
            cancel_bg.cancel();
        });

        let started = Instant::now();
        let err = query_admin_async(&sock, "SELECT 1", Duration::from_secs(60), &cancel)
            .await
            .unwrap_err();
        assert!(err.contains("cancelled"), "{err}");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "cancel must abort Retry-After immediately, elapsed {:?}",
            started.elapsed()
        );
        server.await.unwrap();
    }
}
