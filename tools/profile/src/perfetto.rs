//! The Trace Event Format, which the Perfetto UI opens: the slices, tracks and document a
//! timeline is written as (`crate::timeline`). Times start at the earliest event, in
//! microseconds.

use serde_json::{Value, json};

pub(crate) fn slice(pid: i64, tid: i64, name: &str, start: i64, end: i64, args: Value) -> Value {
    json!({"name": name, "ph": "X", "pid": pid, "tid": tid, "ts": start, "dur": (end - start).max(0), "args": args})
}

pub(crate) fn track(pid: i64, tid: i64, name: &str) -> Value {
    json!({"name": "thread_name", "ph": "M", "pid": pid, "tid": tid, "args": {"name": name}})
}

/// The trace of `events`, whose `ts` and `dur` are nanoseconds: times are
/// moved to start at the earliest event and stated in microseconds, the
/// format's unit.
pub(crate) fn document(mut events: Vec<Value>) -> Value {
    let origin = events
        .iter()
        .filter_map(|event| event.get("ts").and_then(Value::as_i64))
        .min()
        .unwrap_or(0);
    for event in &mut events {
        if let Some(ts) = event.get("ts").and_then(Value::as_i64) {
            event["ts"] = ((ts - origin) as f64 / 1000.0).into();
            if let Some(duration) = event.get("dur").and_then(Value::as_i64) {
                event["dur"] = (duration as f64 / 1000.0).into();
            }
        }
    }
    json!({"traceEvents": events, "displayTimeUnit": "ns"})
}
