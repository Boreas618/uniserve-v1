//! Prometheus text exposition (`/metrics` [`Handler`](hlse::handler::Handler)) and
//! OTLP/HTTP Protobuf push ([`Controller`](hlse::controller::Controller)) packaged for
//! `wasm32-unknown-unknown`.
//!
//! Encodes Prometheus 0.0.4 text and OTLP Protobuf wire messages in pure Rust without linking
//! `reqwest`, `opentelemetry-proto`, or `axum` into the daemon.

pub mod otlp;
pub mod prometheus;

use hlse::Checkpointable;
use hlse::controller::Controller;
use hlse::handler::{Handler, Output, http};
use hlse::options::Options;
use hlse::request::{Action, Request};
use hlse::time::{Duration, Instant};

pub use otlp::{ExportCursor, OtlpConfig, encode_logs_request, encode_metrics_request};
pub use prometheus::exposition;

/// The observation store's rows this package reads, as the base lends them.
pub use hlse::observation::{Bucket, EventRow, Histogram, Instrument, StatRow};

/// The `/metrics` Prometheus exposition handler.
pub struct Prometheus;

impl Prometheus {
    /// Builds the Prometheus 0.0.4 HTTP response from `points`.
    pub fn handle_http(&self, req: &http::Request, points: &[StatRow]) -> http::Response {
        if req.method() != "GET" {
            return not_served(req);
        }
        let body = exposition(points).into_bytes();
        http::Response::new(200)
            .header("content-type", "text/plain; version=0.0.4; charset=utf-8")
            .body(body)
    }

    /// Decodes a JSON observation stats snapshot and builds the Prometheus HTTP response, returning
    /// `500 Internal Server Error` if deserialization fails rather than silently serving empty
    /// metrics.
    pub fn handle_http_raw(&self, req: &http::Request, raw: &[u8]) -> http::Response {
        if req.method() != "GET" {
            return not_served(req);
        }
        match serde_json::from_slice::<Vec<StatRow>>(raw) {
            Ok(points) => self.handle_http(req, &points),
            Err(error) => http::Response::new(500)
                .header("content-type", "text/plain; charset=utf-8")
                .body(format!("failed to decode observation stats: {error}\n").into_bytes()),
        }
    }
}

/// The `405` answer to a request of any method but `GET`.
fn not_served(req: &http::Request) -> http::Response {
    http::Response::new(405)
        .header("content-type", "text/plain")
        .body(format!("{} {} is not served\n", req.method(), req.path_only()).into_bytes())
}

impl Handler for Prometheus {
    fn accept(&self, bytes: &[u8]) -> hlse::Result<Option<(usize, Request)>> {
        let Some((consumed, req)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let resp = if req.method() != "GET" {
            not_served(&req)
        } else {
            match hlse::base::observation_stats(&[]) {
                Ok(raw) => self.handle_http_raw(&req, &raw),
                Err(error) => http::Response::new(500)
                    .header("content-type", "text/plain; charset=utf-8")
                    .body(format!("failed to read observation stats: {error}\n").into_bytes()),
            }
        };
        Ok(Some((consumed, Request::reply(resp.to_http1_bytes()))))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> hlse::handler::Response {
        match request.action() {
            Some(Action::Reply(bytes)) => hlse::handler::Response::finished(bytes.clone()),
            _ => hlse::handler::Response::finished(Vec::new()),
        }
    }
}

/// Magic header and version tag for [`OtlpExporter`] checkpoint snapshots.
const CHECKPOINT_MAGIC: [u8; 4] = *b"OTLP";
const CHECKPOINT_VERSION: u8 = 2;

/// Wire payload stored by [`OtlpExporter`] through [`hlse::encode_checkpoint`].
type OtlpCheckpoint = (i64, u64, u64);

/// The OTLP/HTTP exporter of the deployment's series and events: registered as a periodic
/// [`Controller`] (completely off the inference/probe hot path), pushing unexported observations
/// every `period_ns` with independent per-endpoint cursor advancement and failure backoff.
pub struct OtlpExporter {
    config: OtlpConfig,
    cursor: ExportCursor,
    last_push_ns: u64,
    consecutive_failures: u32,
}

impl OtlpExporter {
    /// The exporter to the collector `config` states.
    pub fn new(config: OtlpConfig) -> Self {
        Self {
            config,
            cursor: ExportCursor::default(),
            last_push_ns: 0,
            consecutive_failures: 0,
        }
    }

    /// Returns the effective interval before the next push, applying bounded exponential backoff
    /// after consecutive collector failures.
    fn effective_period_ns(&self) -> u64 {
        let shift = self
            .consecutive_failures
            .min(self.config.max_backoff_shift.min(63));
        self.config.period_ns.saturating_mul(1u64 << shift)
    }

    /// Pushes the `points` and `events` the collector has not taken once the effective period has
    /// passed since the last push. Each endpoint (`/v1/metrics` and `/v1/logs`) advances its own
    /// cursor immediately upon a 2xx response so a failure on `/v1/logs` never duplicates already
    /// accepted metrics.
    pub fn push_if_due(&mut self, now_ns: u64, points: &[StatRow], events: &[EventRow]) {
        if now_ns.saturating_sub(self.last_push_ns) < self.effective_period_ns() {
            return;
        }
        self.last_push_ns = now_ns;

        let (pending_points, pending_events) = self.cursor.select(points, events);
        let mut failed = false;

        if !pending_points.is_empty() {
            let body = encode_metrics_request(&self.config.deployment, &pending_points);
            match self.post("/v1/metrics", body) {
                Ok(()) => self.cursor.advance_metrics(&pending_points),
                Err(error) => {
                    failed = true;
                    hlse::base::log(
                        hlse::abi::Level::Warn,
                        &format!("telemetry.otlp: pushing /v1/metrics: {error}"),
                    );
                }
            }
        }

        if !failed && !pending_events.is_empty() {
            let body = encode_logs_request(&self.config.deployment, &pending_events);
            match self.post("/v1/logs", body) {
                Ok(()) => self.cursor.advance_events(&pending_events),
                Err(error) => {
                    failed = true;
                    hlse::base::log(
                        hlse::abi::Level::Warn,
                        &format!("telemetry.otlp: pushing /v1/logs: {error}"),
                    );
                }
            }
        }

        if failed {
            self.consecutive_failures = self.consecutive_failures.saturating_add(1);
        } else {
            self.consecutive_failures = 0;
        }
    }

    /// Posts the OTLP message `body` at `path` and checks the collector accepted it.
    fn post(&self, path: &str, body: Vec<u8>) -> hlse::Result<()> {
        let request = http::Request::new(
            "POST",
            path,
            vec![
                ("host".to_owned(), self.config.address.clone()),
                (
                    "content-type".to_owned(),
                    "application/x-protobuf".to_owned(),
                ),
                ("connection".to_owned(), "close".to_owned()),
            ],
            body,
        );
        let response = http::call(&self.config.address, &request, self.config.timeout)?;
        match response.status() {
            200..=299 => Ok(()),
            status => Err(hlse::Error::new(format!(
                "the collector answered {status}: {}",
                String::from_utf8_lossy(response.bytes())
            ))),
        }
    }
}

impl Checkpointable for OtlpExporter {
    fn save(&mut self) -> Vec<u8> {
        let payload: OtlpCheckpoint = (
            self.cursor.from_ns,
            self.cursor.after_event_id,
            self.last_push_ns,
        );
        hlse::encode_checkpoint(CHECKPOINT_MAGIC, CHECKPOINT_VERSION, &payload)
    }

    fn restore(&mut self, state: Vec<u8>) {
        let Some((from_ns, after_event_id, last_push_ns)) =
            hlse::decode_checkpoint::<OtlpCheckpoint>(CHECKPOINT_MAGIC, CHECKPOINT_VERSION, &state)
        else {
            return;
        };
        self.cursor.from_ns = from_ns;
        self.cursor.after_event_id = after_event_id;
        self.last_push_ns = last_push_ns;
        self.consecutive_failures = 0;
    }
}

impl Controller for OtlpExporter {
    fn period(&self) -> Duration {
        Duration::from_nanos(self.config.period_ns)
    }

    fn tune(&mut self, _options: &Options) -> Option<Options> {
        let points = rows::<StatRow>(hlse::base::observation_stats(&[]), "stats")?;
        let read = hlse::base::observation_events(
            &[],
            self.cursor.after_event_id,
            self.config.event_batch_limit,
        );
        let events = rows::<EventRow>(read, "events")?;
        self.push_if_due(Instant::now().as_nanos(), &points, &events);
        None
    }
}

/// The rows of an observation store `read` of `what` (`stats` or `events`), JSON as the base
/// lends them; a failed read or a decode error is logged and states no rows, so the push waits
/// for the next pass.
fn rows<T: serde::de::DeserializeOwned>(read: hlse::Result<Vec<u8>>, what: &str) -> Option<Vec<T>> {
    let failed = |verb: &str, error: &dyn std::fmt::Display| {
        hlse::base::log(
            hlse::abi::Level::Warn,
            &format!("telemetry.otlp failed to {verb} observation {what}: {error}"),
        );
    };
    match read {
        Ok(raw) => match serde_json::from_slice(&raw) {
            Ok(rows) => Some(rows),
            Err(error) => {
                failed("decode", &error);
                None
            }
        },
        Err(error) => {
            failed("read", &error);
            None
        }
    }
}

/// Registers the Prometheus `/metrics` handler.
pub fn register() {
    hlse::register::protocol::handler("/metrics", Prometheus);
}

/// Registers the Prometheus `/metrics` handler and the periodic OTLP exporter controller
/// (`telemetry.otlp`) to the collector `config` states, from a deployment's `main`.
pub fn register_with(config: OtlpConfig) {
    register();
    hlse::register::policy::controller("telemetry.otlp", OtlpExporter::new(config));
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[test]
    fn prometheus_exposition_formats_counter_gauge_and_cumulative_histogram() {
        let labels = BTreeMap::from([("kernel".to_owned(), "kernel::gemm".to_owned())]);
        let points = vec![
            StatRow {
                time: 1_000,
                end_ns: 2_000,
                name: "generation_tokens_total".to_owned(),
                instrument: Instrument::Counter,
                labels: BTreeMap::new(),
                value: 3.0,
                histogram: None,
                revision: 1,
            },
            StatRow {
                time: 2_000,
                end_ns: 3_000,
                name: "generation_tokens_total".to_owned(),
                instrument: Instrument::Counter,
                labels: BTreeMap::new(),
                value: 4.0,
                histogram: None,
                revision: 1,
            },
            StatRow {
                time: 1_000,
                end_ns: 2_000,
                name: "num_requests_running".to_owned(),
                instrument: Instrument::Gauge,
                labels: BTreeMap::new(),
                value: 2.0,
                histogram: None,
                revision: 1,
            },
            StatRow {
                time: 2_000,
                end_ns: 3_000,
                name: "num_requests_running".to_owned(),
                instrument: Instrument::Gauge,
                labels: BTreeMap::new(),
                value: 5.0,
                histogram: None,
                revision: 1,
            },
            StatRow {
                time: 1_000,
                end_ns: 2_000,
                name: "kernel_seconds".to_owned(),
                instrument: Instrument::Histogram,
                labels,
                value: 0.006,
                histogram: Some(Histogram {
                    count: 2,
                    sum: 0.006,
                    min: Some(0.002),
                    max: Some(0.004),
                    scale: 3,
                    zero_count: 0,
                    positive_offset: -9,
                    positive_counts: vec![1, 1],
                    negative_offset: 0,
                    negative_counts: vec![],
                    buckets: vec![
                        Bucket {
                            lower: 0.001,
                            upper: 0.002,
                            count: 1,
                        },
                        Bucket {
                            lower: 0.002,
                            upper: 0.004,
                            count: 1,
                        },
                    ],
                }),
                revision: 1,
            },
        ];

        let text = exposition(&points);
        assert!(
            text.contains("# TYPE generation_tokens_total counter\ngeneration_tokens_total 7\n")
        );
        assert!(text.contains("# TYPE num_requests_running gauge\nnum_requests_running 5\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"0.002\"} 1\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"0.004\"} 2\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"+Inf\"} 2\n"));
        assert!(text.contains("kernel_seconds_sum{kernel=\"kernel::gemm\"} 0.006\n"));
        assert!(text.contains("kernel_seconds_count{kernel=\"kernel::gemm\"} 2\n"));
    }

    #[test]
    fn otlp_protobuf_and_http_post_encoding_are_nonempty_and_cursor_advances() {
        let points = vec![StatRow {
            time: 1_000_000_000,
            end_ns: 2_000_000_000,
            name: "hlse_requests_total".to_owned(),
            instrument: Instrument::Counter,
            labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
            value: 3.0,
            histogram: None,
            revision: 4,
        }];
        let events = vec![EventRow {
            id: 7,
            time: 1_500_000_000,
            kind: "request".to_owned(),
            labels: BTreeMap::new(),
            fields: BTreeMap::from([("finish_reason".to_owned(), "stop".to_owned())]),
            revision: 4,
        }];

        let metrics_pb = encode_metrics_request("sim", &points);
        assert!(
            metrics_pb
                .windows(b"hlse_requests_total".len())
                .any(|w| w == b"hlse_requests_total")
        );
        assert!(metrics_pb.windows(b"sim".len()).any(|w| w == b"sim"));

        let logs_pb = encode_logs_request("sim", &events);
        assert!(
            logs_pb
                .windows(b"finish_reason".len())
                .any(|w| w == b"finish_reason")
        );

        let mut cursor = ExportCursor::default();
        let (p1, e1) = cursor.select(&points, &events);
        assert_eq!((p1.len(), e1.len()), (1, 1));
        cursor.advance(&p1, &e1);
        let (p2, e2) = cursor.select(&points, &events);
        assert!(p2.is_empty() && e2.is_empty());
    }

    #[test]
    fn the_daemons_stat_and_event_rows_decode() {
        let stats_json = br#"[{"time":1700000000000000000,"end_ns":1700000001000000000,"name":"request_success_total","instrument":"counter","labels":{},"value":12.0,"histogram":null,"revision":1}]"#;
        let req = http::Request::new("GET", "/metrics", vec![], vec![]);
        let resp = Prometheus.handle_http_raw(&req, stats_json);
        assert_eq!(resp.status(), 200);
        let body = std::str::from_utf8(resp.bytes()).unwrap();
        assert!(body.contains("request_success_total 12\n"), "{body}");

        let points: Vec<StatRow> =
            serde_json::from_slice(stats_json).expect("deserialize stats snapshot");
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].time, 1_700_000_000_000_000_000);
        assert_eq!(points[0].end_ns, 1_700_000_001_000_000_000);
        assert_eq!(points[0].name, "request_success_total");
        assert_eq!(points[0].value, 12.0);

        let mut cursor = ExportCursor::default();
        let (pending, _) = cursor.select(&points, &[]);
        assert_eq!(pending.len(), 1);
        cursor.advance(&pending, &[]);
        let (after, _) = cursor.select(&points, &[]);
        assert!(after.is_empty(), "ExportCursor must advance past end_ns");

        let events_json = br#"[{"id":1,"time":1700000000000000000,"kind":"revision","labels":{},"fields":{"status":"ok"},"revision":1}]"#;
        let events: Vec<EventRow> =
            serde_json::from_slice(events_json).expect("deserialize events snapshot");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].time, 1_700_000_000_000_000_000);
    }

    #[test]
    fn prometheus_returns_500_instead_of_silent_empty_on_decode_error() {
        let req = http::Request::new("GET", "/metrics", vec![], vec![]);
        let malformed = br#"[{"wrong_field": 1}]"#;
        let resp = Prometheus.handle_http_raw(&req, malformed);
        assert_eq!(resp.status(), 500);
        let body = std::str::from_utf8(resp.bytes()).unwrap();
        assert!(
            body.contains("failed to decode observation stats"),
            "expected explicit decode error, got: {body}"
        );
    }

    #[test]
    fn an_otlp_endpoint_names_a_plain_http_collector() {
        let cfg = OtlpConfig::parse_endpoint(
            "http://127.0.0.1:4318/v1/metrics",
            "prod",
            5_000_000_000,
            Duration::from_secs(5),
            4,
            65_536,
        )
        .expect("parse endpoint");
        assert_eq!(cfg.address, "127.0.0.1:4318");
        assert_eq!(cfg.deployment, "prod");
        assert_eq!(cfg.period_ns, 5_000_000_000);
        assert_eq!(cfg.max_backoff_shift, 4);
        assert_eq!(cfg.event_batch_limit, 65_536);

        let default_port = OtlpConfig::parse_endpoint(
            "otel-collector",
            "dev",
            1_000,
            Duration::from_secs(5),
            4,
            1_024,
        )
        .unwrap();
        assert_eq!(default_port.address, "otel-collector:4318");
        assert!(
            OtlpConfig::parse_endpoint("   ", "dev", 1_000, Duration::from_secs(5), 4, 1_024)
                .is_err()
        );
        assert!(
            OtlpConfig::parse_endpoint(
                "https://collector:4318",
                "dev",
                1_000,
                Duration::from_secs(5),
                4,
                1_024,
            )
            .is_err()
        );
    }

    /// The series of one counter at `time`, and one event `id`.
    fn observations(time: i64, id: u64) -> (Vec<StatRow>, Vec<EventRow>) {
        let point = StatRow {
            time,
            end_ns: time + 1,
            name: "request_success_total".to_owned(),
            instrument: Instrument::Counter,
            labels: BTreeMap::new(),
            value: 1.0,
            histogram: None,
            revision: 1,
        };
        let event = EventRow {
            id,
            time,
            kind: "revision".to_owned(),
            labels: BTreeMap::new(),
            fields: BTreeMap::new(),
            revision: 1,
        };
        (vec![point], vec![event])
    }

    #[test]
    fn the_push_resends_what_the_collector_refused_and_nothing_it_accepted() {
        use std::sync::{Arc, Mutex};

        let received: Arc<Mutex<Vec<(String, u16)>>> = Arc::default();
        let status = Arc::new(Mutex::new(503_u16));
        let mut base = hlse_testing::Base::default();
        let (log, answer) = (Arc::clone(&received), Arc::clone(&status));
        base.serve("collector:4318", move |written| {
            let (_, request) = http::parse_request(written).unwrap()?;
            assert_eq!(
                request.header("content-type"),
                Some("application/x-protobuf")
            );
            let status = *answer.lock().unwrap();
            log.lock()
                .unwrap()
                .push((request.path().to_owned(), status));
            Some(http::Response::new(status).to_http1_bytes())
        });

        let config =
            OtlpConfig::parse_endpoint("collector", "dev", 10, Duration::from_secs(5), 4, 1_024)
                .unwrap();
        let mut exporter = OtlpExporter::new(config);
        let (points, events) = observations(100, 1);

        // A refused push backs off to 2x period; retrying at 30 succeeds and resets backoff.
        base.run(|| exporter.push_if_due(10, &points, &events));
        *status.lock().unwrap() = 200;
        base.run(|| exporter.push_if_due(20, &points, &events));
        base.run(|| exporter.push_if_due(30, &points, &events));
        base.run(|| exporter.push_if_due(40, &points, &events));

        let pushes = received.lock().unwrap().clone();
        assert_eq!(
            pushes,
            vec![
                ("/v1/metrics".to_owned(), 503),
                ("/v1/metrics".to_owned(), 200),
                ("/v1/logs".to_owned(), 200),
            ]
        );
        assert!(base.logged().iter().any(|line| line.contains("503")));
    }

    #[test]
    fn partial_metrics_success_does_not_duplicate_when_logs_fail_and_checkpoints_roundtrip() {
        use std::sync::{Arc, Mutex};

        let received: Arc<Mutex<Vec<(String, u16)>>> = Arc::default();
        let fail_logs = Arc::new(Mutex::new(true));
        let mut base = hlse_testing::Base::default();
        let (log, should_fail) = (Arc::clone(&received), Arc::clone(&fail_logs));
        base.serve("collector:4318", move |written| {
            let (_, request) = http::parse_request(written).unwrap()?;
            let status = if request.path() == "/v1/logs" && *should_fail.lock().unwrap() {
                503
            } else {
                200
            };
            log.lock()
                .unwrap()
                .push((request.path().to_owned(), status));
            Some(http::Response::new(status).to_http1_bytes())
        });

        let config =
            OtlpConfig::parse_endpoint("collector", "dev", 10, Duration::from_secs(5), 4, 1_024)
                .unwrap();
        let mut exporter = OtlpExporter::new(config.clone());
        let (points, events) = observations(100, 7);

        // /v1/metrics succeeds (advances metrics cursor), /v1/logs fails (does not advance logs).
        base.run(|| exporter.push_if_due(10, &points, &events));

        // Checkpoint and restore into a fresh exporter; metrics cursor survives reload so only
        // /v1/logs is retried once the collector recovers.
        let snap = exporter.save();
        let mut restored = OtlpExporter::new(config);
        restored.restore(snap);
        *fail_logs.lock().unwrap() = false;
        base.run(|| restored.push_if_due(30, &points, &events));

        let pushes = received.lock().unwrap().clone();
        assert_eq!(
            pushes,
            vec![
                ("/v1/metrics".to_owned(), 200),
                ("/v1/logs".to_owned(), 503),
                ("/v1/logs".to_owned(), 200),
            ]
        );
    }

    #[test]
    fn otlp_checkpoint_rejects_legacy_v1_payload() {
        let config =
            OtlpConfig::parse_endpoint("collector", "dev", 10, Duration::from_secs(5), 4, 1_024)
                .unwrap();
        let mut exporter = OtlpExporter::new(config);
        exporter.cursor.from_ns = 900;
        exporter.cursor.after_event_id = 42;
        exporter.last_push_ns = 1_500;

        // Legacy v1 binary layout (version byte == 1) must be ignored cleanly on restore.
        let mut legacy_v1 = Vec::new();
        legacy_v1.extend_from_slice(&CHECKPOINT_MAGIC);
        legacy_v1.push(1);
        legacy_v1.extend_from_slice(&1_i64.to_le_bytes());
        legacy_v1.extend_from_slice(&2_u64.to_le_bytes());
        legacy_v1.extend_from_slice(&3_u64.to_le_bytes());

        exporter.restore(legacy_v1);
        assert_eq!(exporter.cursor.from_ns, 900);
        assert_eq!(exporter.cursor.after_event_id, 42);
        assert_eq!(exporter.last_push_ns, 1_500);
    }
}
