//! Pure-Rust OTLP/HTTP Protobuf wire encoder for metrics (`ExportMetricsServiceRequest`) and
//! logs (`ExportLogsServiceRequest`).

use std::collections::BTreeMap;

use hlse::time::Duration;
use hlse::{Error, Result};

use crate::{EventRow, Histogram, Instrument, StatRow};

/// Where and how often the deployment pushes its series and events to an OTLP collector.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OtlpConfig {
    /// The collector's `host:port`, an entry of the deployment's `server_config.egress`.
    pub address: String,
    /// The deployment's name, the resource attribute `hlse.deployment`.
    pub deployment: String,
    /// The time between two pushes, in nanoseconds.
    pub period_ns: u64,
    /// How long one push waits for the collector's answer.
    pub timeout: Duration,
    /// Maximum binary shift applied to [`Self::period_ns`] after consecutive collector failures.
    pub max_backoff_shift: u32,
    /// Maximum number of observation events fetched per export tick.
    pub event_batch_limit: u32,
}

impl OtlpConfig {
    /// The OTLP/HTTP port of the specification, used where an endpoint states none.
    pub const DEFAULT_PORT: u16 = 4318;

    /// The configuration of a collector at `endpoint` (`http://host[:port][/...]` or
    /// `host[:port]`, the port 4318 where it states none), pushing every `period_ns` with explicit
    /// per-push `timeout`, exponential backoff shift cap `max_backoff_shift`, and per-tick
    /// `event_batch_limit`.
    ///
    /// # Errors
    ///
    /// An empty endpoint, one with no host, and an `https://` endpoint: the push is plain HTTP,
    /// so a collector that asks for TLS is refused rather than sent the series in the clear.
    pub fn parse_endpoint(
        endpoint: &str,
        deployment: impl Into<String>,
        period_ns: u64,
        timeout: Duration,
        max_backoff_shift: u32,
        event_batch_limit: u32,
    ) -> Result<Self> {
        let trimmed = endpoint.trim();
        if trimmed.starts_with("https://") {
            return Err(Error::new(format!(
                "the OTLP push is plain HTTP; {trimmed} asks for TLS"
            )));
        }
        let authority = trimmed
            .strip_prefix("http://")
            .unwrap_or(trimmed)
            .split('/')
            .next()
            .unwrap_or_default()
            .trim();
        if authority.is_empty() {
            return Err(Error::new(format!(
                "the OTLP endpoint `{endpoint}` names no collector"
            )));
        }
        let address = match authority.contains(':') {
            true => authority.to_owned(),
            false => format!("{authority}:{}", Self::DEFAULT_PORT),
        };
        Ok(Self {
            address,
            deployment: deployment.into(),
            period_ns: period_ns.max(1),
            timeout,
            max_backoff_shift,
            event_batch_limit: event_batch_limit.max(1),
        })
    }
}

/// Cursor tracking the last pushed bucket end time and event id so nothing is pushed twice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExportCursor {
    pub from_ns: i64,
    pub after_event_id: u64,
}

impl ExportCursor {
    /// Selects unpushed points (`time >= from_ns`) and events (`id > after_event_id`).
    pub fn select(&self, points: &[StatRow], events: &[EventRow]) -> (Vec<StatRow>, Vec<EventRow>) {
        let p = points
            .iter()
            .filter(|pt| pt.time >= self.from_ns)
            .cloned()
            .collect();
        let e = events
            .iter()
            .filter(|ev| ev.id > self.after_event_id)
            .cloned()
            .collect();
        (p, e)
    }

    /// Advances the metrics cursor past the pushed points.
    pub fn advance_metrics(&mut self, points: &[StatRow]) {
        if let Some(max_end) = points.iter().map(|pt| pt.end_ns).max() {
            self.from_ns = self.from_ns.max(max_end);
        }
    }

    /// Advances the events cursor past the pushed events.
    pub fn advance_events(&mut self, events: &[EventRow]) {
        if let Some(max_id) = events.iter().map(|ev| ev.id).max() {
            self.after_event_id = self.after_event_id.max(max_id);
        }
    }

    /// Advances both cursors past the pushed batch.
    pub fn advance(&mut self, points: &[StatRow], events: &[EventRow]) {
        self.advance_metrics(points);
        self.advance_events(events);
    }
}

/// Encodes `points` into an OTLP `ExportMetricsServiceRequest` protobuf message.
pub fn encode_metrics_request(deployment: &str, points: &[StatRow]) -> Vec<u8> {
    let mut by_name: BTreeMap<&str, Vec<&StatRow>> = BTreeMap::new();
    for pt in points {
        by_name.entry(pt.name.as_str()).or_default().push(pt);
    }

    let mut scope_metrics = Vec::new();
    // ScopeMetrics.scope = field 1
    write_msg(&mut scope_metrics, 1, &encode_scope());
    // ScopeMetrics.metrics = field 2 (repeated Metric)
    for (name, group) in by_name {
        let instrument = group[0].instrument;
        let metric = encode_metric(name, instrument, &group);
        write_msg(&mut scope_metrics, 2, &metric);
    }

    let mut resource_metrics = Vec::new();
    // ResourceMetrics.resource = field 1
    write_msg(&mut resource_metrics, 1, &encode_resource(deployment));
    // ResourceMetrics.scope_metrics = field 2
    write_msg(&mut resource_metrics, 2, &scope_metrics);

    let mut req = Vec::new();
    // ExportMetricsServiceRequest.resource_metrics = field 1
    write_msg(&mut req, 1, &resource_metrics);
    req
}

/// Encodes `events` into an OTLP `ExportLogsServiceRequest` protobuf message.
pub fn encode_logs_request(deployment: &str, events: &[EventRow]) -> Vec<u8> {
    let mut scope_logs = Vec::new();
    // ScopeLogs.scope = field 1
    write_msg(&mut scope_logs, 1, &encode_scope());
    // ScopeLogs.log_records = field 2
    for event in events {
        write_msg(&mut scope_logs, 2, &encode_log_record(event));
    }

    let mut resource_logs = Vec::new();
    // ResourceLogs.resource = field 1
    write_msg(&mut resource_logs, 1, &encode_resource(deployment));
    // ResourceLogs.scope_logs = field 2
    write_msg(&mut resource_logs, 2, &scope_logs);

    let mut req = Vec::new();
    // ExportLogsServiceRequest.resource_logs = field 1
    write_msg(&mut req, 1, &resource_logs);
    req
}

fn encode_resource(deployment: &str) -> Vec<u8> {
    let mut out = Vec::new();
    write_msg(&mut out, 1, &encode_kv_str("service.name", "hlse"));
    write_msg(
        &mut out,
        1,
        &encode_kv_str("service.version", env!("CARGO_PKG_VERSION")),
    );
    write_msg(&mut out, 1, &encode_kv_str("hlse.deployment", deployment));
    out
}

fn encode_scope() -> Vec<u8> {
    let mut out = Vec::new();
    write_str(&mut out, 1, "hlse");
    write_str(&mut out, 2, env!("CARGO_PKG_VERSION"));
    out
}

fn encode_kv_str(key: &str, value: &str) -> Vec<u8> {
    let mut any = Vec::new();
    write_str(&mut any, 1, value);
    let mut kv = Vec::new();
    write_str(&mut kv, 1, key);
    write_msg(&mut kv, 2, &any);
    kv
}

fn encode_kv_int(key: &str, value: i64) -> Vec<u8> {
    let mut any = Vec::new();
    // AnyValue.int_value = field 3 (varint int64)
    write_varint_field(&mut any, 3, value as u64);
    let mut kv = Vec::new();
    write_str(&mut kv, 1, key);
    write_msg(&mut kv, 2, &any);
    kv
}

fn encode_metric(name: &str, instrument: Instrument, points: &[&StatRow]) -> Vec<u8> {
    let mut out = Vec::new();
    // Metric.name = field 1
    write_str(&mut out, 1, name);
    match instrument {
        Instrument::Gauge => {
            let mut gauge = Vec::new();
            for pt in points {
                write_msg(&mut gauge, 1, &encode_number_point(pt));
            }
            // Metric.gauge = field 5
            write_msg(&mut out, 5, &gauge);
        }
        Instrument::Counter => {
            let mut sum = Vec::new();
            for pt in points {
                write_msg(&mut sum, 1, &encode_number_point(pt));
            }
            // Sum.aggregation_temporality = field 2 (DELTA = 1)
            write_varint_field(&mut sum, 2, 1);
            // Sum.is_monotonic = field 3
            write_varint_field(&mut sum, 3, 1);
            // Metric.sum = field 7
            write_msg(&mut out, 7, &sum);
        }
        Instrument::Histogram => {
            let mut exp = Vec::new();
            for pt in points {
                if let Some(hist) = &pt.histogram {
                    write_msg(&mut exp, 1, &encode_exp_histogram_point(pt, hist));
                }
            }
            // ExponentialHistogram.aggregation_temporality = field 2 (DELTA = 1)
            write_varint_field(&mut exp, 2, 1);
            // Metric.exponential_histogram = field 10
            write_msg(&mut out, 10, &exp);
        }
    }
    out
}

fn encode_number_point(pt: &StatRow) -> Vec<u8> {
    let mut out = Vec::new();
    // NumberDataPoint.start_time_unix_nano = field 2 (fixed64)
    write_fixed64(&mut out, 2, u64::try_from(pt.time).unwrap_or(0));
    // NumberDataPoint.time_unix_nano = field 3 (fixed64)
    write_fixed64(&mut out, 3, u64::try_from(pt.end_ns).unwrap_or(0));
    // NumberDataPoint.as_double = field 4 (fixed64)
    write_fixed64(&mut out, 4, pt.value.to_bits());
    // NumberDataPoint.attributes = field 7
    for (k, v) in &pt.labels {
        write_msg(&mut out, 7, &encode_kv_str(k, v));
    }
    write_msg(
        &mut out,
        7,
        &encode_kv_int("revision", i64::try_from(pt.revision).unwrap_or(i64::MAX)),
    );
    out
}

fn encode_exp_buckets(offset: i32, counts: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    // Buckets.offset = field 1 (sint32 zigzag)
    write_varint_field(&mut out, 1, zigzag_i32(offset));
    // Buckets.bucket_counts = field 2 (packed uint64)
    if !counts.is_empty() {
        let mut packed = Vec::new();
        for &c in counts {
            write_varint(&mut packed, c);
        }
        write_msg(&mut out, 2, &packed);
    }
    out
}

fn encode_exp_histogram_point(pt: &StatRow, hist: &Histogram) -> Vec<u8> {
    let mut out = Vec::new();
    for (k, v) in &pt.labels {
        write_msg(&mut out, 1, &encode_kv_str(k, v));
    }
    write_msg(
        &mut out,
        1,
        &encode_kv_int("revision", i64::try_from(pt.revision).unwrap_or(i64::MAX)),
    );
    write_fixed64(&mut out, 2, u64::try_from(pt.time).unwrap_or(0));
    write_fixed64(&mut out, 3, u64::try_from(pt.end_ns).unwrap_or(0));
    write_fixed64(&mut out, 4, hist.count);
    write_fixed64(&mut out, 5, hist.sum.to_bits());
    write_varint_field(&mut out, 6, zigzag_i32(hist.scale));
    write_fixed64(&mut out, 7, hist.zero_count);
    write_msg(
        &mut out,
        8,
        &encode_exp_buckets(hist.positive_offset, &hist.positive_counts),
    );
    write_msg(
        &mut out,
        9,
        &encode_exp_buckets(hist.negative_offset, &hist.negative_counts),
    );
    if let Some(min) = hist.min {
        write_fixed64(&mut out, 12, min.to_bits());
    }
    if let Some(max) = hist.max {
        write_fixed64(&mut out, 13, max.to_bits());
    }
    out
}

fn encode_log_record(event: &EventRow) -> Vec<u8> {
    let mut out = Vec::new();
    let ts = u64::try_from(event.time).unwrap_or(0);
    // LogRecord.time_unix_nano = field 1 (fixed64)
    write_fixed64(&mut out, 1, ts);
    // LogRecord.body = field 5 (AnyValue string)
    let mut body = Vec::new();
    write_str(&mut body, 1, &event.kind);
    write_msg(&mut out, 5, &body);
    // LogRecord.attributes = field 6
    for (k, v) in &event.labels {
        write_msg(&mut out, 6, &encode_kv_str(k, v));
    }
    write_msg(
        &mut out,
        6,
        &encode_kv_int(
            "revision",
            i64::try_from(event.revision).unwrap_or(i64::MAX),
        ),
    );
    for (k, v) in &event.fields {
        write_msg(&mut out, 6, &encode_kv_str(k, v));
    }
    // LogRecord.observed_time_unix_nano = field 11 (fixed64)
    write_fixed64(&mut out, 11, ts);
    // LogRecord.event_name = field 12 (string)
    write_str(&mut out, 12, &event.kind);
    out
}

fn zigzag_i32(n: i32) -> u64 {
    ((n << 1) ^ (n >> 31)) as u32 as u64
}

fn write_varint(out: &mut Vec<u8>, mut value: u64) {
    loop {
        if value < 0x80 {
            out.push(value as u8);
            return;
        }
        out.push(((value as u8) & 0x7f) | 0x80);
        value >>= 7;
    }
}

fn write_tag(out: &mut Vec<u8>, field: u32, wire_type: u32) {
    write_varint(out, u64::from((field << 3) | wire_type));
}

fn write_varint_field(out: &mut Vec<u8>, field: u32, value: u64) {
    write_tag(out, field, 0);
    write_varint(out, value);
}

fn write_fixed64(out: &mut Vec<u8>, field: u32, value: u64) {
    write_tag(out, field, 1);
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_msg(out: &mut Vec<u8>, field: u32, bytes: &[u8]) {
    write_tag(out, field, 2);
    write_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn write_str(out: &mut Vec<u8>, field: u32, text: &str) {
    write_msg(out, field, text.as_bytes());
}
