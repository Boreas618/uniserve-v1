//! Prometheus text exposition (`/metrics` [`Handler`](evoserve::handler::Handler)) and
//! OTLP/HTTP Protobuf push ([`Probe`](evoserve::probe::Probe)) packaged for `wasm32-unknown-unknown`.
//!
//! Encodes Prometheus 0.0.4 text and OTLP Protobuf wire messages in pure Rust without linking
//! `reqwest`, `opentelemetry-proto`, or `axum` into the daemon.

pub mod otlp;
pub mod prometheus;

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use evoserve::handler::{Handler, Output, http};
use evoserve::probe::{Function, Probe, Span};
use evoserve::request::{Action, Request};

pub use otlp::{ExportCursor, OtlpConfig, encode_logs_request, encode_metrics_request};
pub use prometheus::exposition;

/// Metric instrument kind stored in the observation table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Instrument {
    Counter,
    Gauge,
    Histogram,
}

/// One bucket of a histogram snapshot (`(lower, upper, count)`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bucket {
    pub lower: f64,
    pub upper: f64,
    pub count: u64,
}

/// Histogram snapshot attached to a metric point.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistogramPoint {
    pub count: u64,
    pub sum: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    #[serde(default)]
    pub scale: i32,
    #[serde(default)]
    pub zero_count: u64,
    #[serde(default)]
    pub positive_offset: i32,
    #[serde(default)]
    pub positive_counts: Vec<u64>,
    #[serde(default)]
    pub negative_offset: i32,
    #[serde(default)]
    pub negative_counts: Vec<u64>,
    #[serde(default)]
    pub buckets: Vec<Bucket>,
}

/// One row read from the daemon's `stats` observation table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MetricPoint {
    #[serde(alias = "time")]
    pub start_ns: i64,
    #[serde(default)]
    pub end_ns: i64,
    pub name: String,
    pub instrument: Instrument,
    pub labels: BTreeMap<String, String>,
    pub value: f64,
    #[serde(default)]
    pub histogram: Option<HistogramPoint>,
    pub revision: u64,
}

/// One row read from the daemon's `events` observation table.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventRecord {
    pub id: u64,
    #[serde(alias = "time")]
    pub time_ns: i64,
    pub kind: String,
    pub labels: BTreeMap<String, String>,
    pub fields: BTreeMap<String, String>,
    pub revision: u64,
}

/// The `/metrics` Prometheus exposition handler.
pub struct Prometheus;

impl Prometheus {
    /// Builds the Prometheus 0.0.4 HTTP response from `points`.
    pub fn handle_http(&self, req: &http::Request, points: &[MetricPoint]) -> http::Response {
        if req.method() != "GET" {
            return http::Response::new(405)
                .header("content-type", "text/plain")
                .body(format!("{} {} is not served\n", req.method(), req.path_only()).into_bytes());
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
            return http::Response::new(405)
                .header("content-type", "text/plain")
                .body(format!("{} {} is not served\n", req.method(), req.path_only()).into_bytes());
        }
        match serde_json::from_slice::<Vec<MetricPoint>>(raw) {
            Ok(points) => self.handle_http(req, &points),
            Err(error) => http::Response::new(500)
                .header("content-type", "text/plain; charset=utf-8")
                .body(format!("failed to decode observation stats: {error}\n").into_bytes()),
        }
    }
}

impl Handler for Prometheus {
    fn accept(&self, bytes: &[u8]) -> evoserve::Result<Option<(usize, Request)>> {
        let Some((consumed, req)) = http::parse_request(bytes)? else {
            return Ok(None);
        };
        let resp = if req.method() != "GET" {
            self.handle_http(&req, &[])
        } else {
            match evoserve::base::observation_stats(&[]) {
                Ok(raw) => self.handle_http_raw(&req, &raw),
                Err(error) => http::Response::new(500)
                    .header("content-type", "text/plain; charset=utf-8")
                    .body(format!("failed to read observation stats: {error}\n").into_bytes()),
            }
        };
        Ok(Some((consumed, Request::reply(resp.to_http1_bytes()))))
    }

    fn respond(&self, request: &Request, _outputs: &[Output]) -> evoserve::handler::Response {
        match request.action() {
            Some(Action::Reply(bytes)) => evoserve::handler::Response::finished(bytes.clone()),
            _ => evoserve::handler::Response::finished(Vec::new()),
        }
    }
}

/// The OTLP/HTTP push of the deployment's series and events: attached to the schedule's `pick`
/// for its clock, it pushes what the collector has not taken every `period_ns`.
pub struct OtlpProbe {
    config: OtlpConfig,
    cursor: ExportCursor,
    last_push_ns: u64,
}

impl OtlpProbe {
    /// The push to the collector `config` states.
    pub fn new(config: OtlpConfig) -> Self {
        Self {
            config,
            cursor: ExportCursor::default(),
            last_push_ns: 0,
        }
    }

    /// Pushes the `points` and `events` the collector has not taken once `period_ns` passed
    /// since the last push. The cursor advances past them only once the collector accepted
    /// both (a 2xx answer), so a refused or failed push is sent again at the next.
    pub fn push_if_due(&mut self, now_ns: u64, points: &[MetricPoint], events: &[EventRecord]) {
        if now_ns.saturating_sub(self.last_push_ns) < self.config.period_ns {
            return;
        }
        self.last_push_ns = now_ns;

        let (pending_points, pending_events) = self.cursor.select(points, events);
        let pushes = [
            (
                "/v1/metrics",
                !pending_points.is_empty(),
                encode_metrics_request(&self.config.deployment, &pending_points),
            ),
            (
                "/v1/logs",
                !pending_events.is_empty(),
                encode_logs_request(&self.config.deployment, &pending_events),
            ),
        ];
        for (path, due, body) in pushes {
            if !due {
                continue;
            }
            if let Err(error) = self.post(path, body) {
                evoserve::base::log(
                    evoserve::abi::Level::Warn,
                    &format!("telemetry.otlp: pushing {path}: {error}"),
                );
                return;
            }
        }
        self.cursor.advance(&pending_points, &pending_events);
    }

    /// Posts the OTLP message `body` at `path` and checks the collector accepted it.
    fn post(&self, path: &str, body: Vec<u8>) -> evoserve::Result<()> {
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
            status => Err(evoserve::Error::new(format!(
                "the collector answered {status}: {}",
                String::from_utf8_lossy(response.bytes())
            ))),
        }
    }
}

impl Probe for OtlpProbe {
    fn enabled(&self, function: &Function) -> bool {
        function.is("Schedule::pick")
    }

    fn on_close(&mut self, span: &Span) {
        let points: Vec<MetricPoint> = match evoserve::base::observation_stats(&[]) {
            Ok(raw) => match serde_json::from_slice(&raw) {
                Ok(points) => points,
                Err(error) => {
                    evoserve::base::log(
                        evoserve::abi::Level::Warn,
                        &format!("telemetry.otlp failed to decode observation stats: {error}"),
                    );
                    return;
                }
            },
            Err(error) => {
                evoserve::base::log(
                    evoserve::abi::Level::Warn,
                    &format!("telemetry.otlp failed to read observation stats: {error}"),
                );
                return;
            }
        };
        let events: Vec<EventRecord> =
            match evoserve::base::observation_events(&[], self.cursor.after_event_id, 65_536) {
                Ok(raw) => match serde_json::from_slice(&raw) {
                    Ok(events) => events,
                    Err(error) => {
                        evoserve::base::log(
                            evoserve::abi::Level::Warn,
                            &format!("telemetry.otlp failed to decode observation events: {error}"),
                        );
                        return;
                    }
                },
                Err(error) => {
                    evoserve::base::log(
                        evoserve::abi::Level::Warn,
                        &format!("telemetry.otlp failed to read observation events: {error}"),
                    );
                    return;
                }
            };
        self.push_if_due(span.end().as_nanos(), &points, &events);
    }
}

/// Registers the Prometheus `/metrics` handler.
pub fn register() {
    evoserve::register::handler("/metrics", Prometheus);
}

/// Registers the Prometheus `/metrics` handler and the push of the deployment's series and
/// events to the OTLP collector `config` states (`telemetry.otlp`), from a deployment's `main`.
pub fn register_with(config: OtlpConfig) {
    register();
    evoserve::register::probe("telemetry.otlp", OtlpProbe::new(config));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prometheus_exposition_formats_counter_gauge_and_cumulative_histogram() {
        let labels = BTreeMap::from([("kernel".to_owned(), "kernel::gemm".to_owned())]);
        let points = vec![
            MetricPoint {
                start_ns: 1_000,
                end_ns: 2_000,
                name: "generation_tokens_total".to_owned(),
                instrument: Instrument::Counter,
                labels: BTreeMap::new(),
                value: 3.0,
                histogram: None,
                revision: 1,
            },
            MetricPoint {
                start_ns: 2_000,
                end_ns: 3_000,
                name: "generation_tokens_total".to_owned(),
                instrument: Instrument::Counter,
                labels: BTreeMap::new(),
                value: 4.0,
                histogram: None,
                revision: 1,
            },
            MetricPoint {
                start_ns: 1_000,
                end_ns: 2_000,
                name: "num_requests_running".to_owned(),
                instrument: Instrument::Gauge,
                labels: BTreeMap::new(),
                value: 2.0,
                histogram: None,
                revision: 1,
            },
            MetricPoint {
                start_ns: 2_000,
                end_ns: 3_000,
                name: "num_requests_running".to_owned(),
                instrument: Instrument::Gauge,
                labels: BTreeMap::new(),
                value: 5.0,
                histogram: None,
                revision: 1,
            },
            MetricPoint {
                start_ns: 1_000,
                end_ns: 2_000,
                name: "kernel_seconds".to_owned(),
                instrument: Instrument::Histogram,
                labels,
                value: 0.006,
                histogram: Some(HistogramPoint {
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
        assert!(text.contains("# TYPE generation_tokens_total counter\ngeneration_tokens_total 7\n"));
        assert!(text.contains("# TYPE num_requests_running gauge\nnum_requests_running 5\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"0.002\"} 1\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"0.004\"} 2\n"));
        assert!(text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"+Inf\"} 2\n"));
        assert!(text.contains("kernel_seconds_sum{kernel=\"kernel::gemm\"} 0.006\n"));
        assert!(text.contains("kernel_seconds_count{kernel=\"kernel::gemm\"} 2\n"));
    }

    #[test]
    fn otlp_protobuf_and_http_post_encoding_are_nonempty_and_cursor_advances() {
        let points = vec![MetricPoint {
            start_ns: 1_000_000_000,
            end_ns: 2_000_000_000,
            name: "evoserve_requests_total".to_owned(),
            instrument: Instrument::Counter,
            labels: BTreeMap::from([("replica".to_owned(), "0".to_owned())]),
            value: 3.0,
            histogram: None,
            revision: 4,
        }];
        let events = vec![EventRecord {
            id: 7,
            time_ns: 1_500_000_000,
            kind: "request".to_owned(),
            labels: BTreeMap::new(),
            fields: BTreeMap::from([("finish_reason".to_owned(), "stop".to_owned())]),
            revision: 4,
        }];

        let metrics_pb = encode_metrics_request("sim", &points);
        assert!(
            metrics_pb
                .windows(b"evoserve_requests_total".len())
                .any(|w| w == b"evoserve_requests_total")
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
    fn metric_point_and_event_record_deserialize_daemon_snapshot_time_field() {
        let stats_json = br#"[{"time":1700000000000000000,"end_ns":1700000001000000000,"name":"request_success_total","instrument":"counter","labels":{},"value":12.0,"histogram":null,"revision":1}]"#;
        let req = http::Request::new("GET", "/metrics", vec![], vec![]);
        let resp = Prometheus.handle_http_raw(&req, stats_json);
        assert_eq!(resp.status(), 200);
        let body = std::str::from_utf8(resp.bytes()).unwrap();
        assert!(body.contains("request_success_total 12\n"), "{body}");

        let points: Vec<MetricPoint> =
            serde_json::from_slice(stats_json).expect("deserialize stats snapshot");
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].start_ns, 1_700_000_000_000_000_000);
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
        let events: Vec<EventRecord> =
            serde_json::from_slice(events_json).expect("deserialize events snapshot");
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].time_ns, 1_700_000_000_000_000_000);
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
        let cfg =
            OtlpConfig::parse_endpoint("http://127.0.0.1:4318/v1/metrics", "prod", 5_000_000_000)
                .expect("parse endpoint");
        assert_eq!(cfg.address, "127.0.0.1:4318");
        assert_eq!(cfg.deployment, "prod");
        assert_eq!(cfg.period_ns, 5_000_000_000);

        let default_port = OtlpConfig::parse_endpoint("otel-collector", "dev", 1_000).unwrap();
        assert_eq!(default_port.address, "otel-collector:4318");
        assert!(OtlpConfig::parse_endpoint("   ", "dev", 1_000).is_err());
        assert!(OtlpConfig::parse_endpoint("https://collector:4318", "dev", 1_000).is_err());
    }

    /// The series of one counter at `start_ns`, and one event `id`.
    fn observations(start_ns: i64, id: u64) -> (Vec<MetricPoint>, Vec<EventRecord>) {
        let point = MetricPoint {
            start_ns,
            end_ns: start_ns + 1,
            name: "request_success_total".to_owned(),
            instrument: Instrument::Counter,
            labels: BTreeMap::new(),
            value: 1.0,
            histogram: None,
            revision: 1,
        };
        let event = EventRecord {
            id,
            time_ns: start_ns,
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
        let mut base = evoserve_testing::Base::default();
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

        let config = OtlpConfig::parse_endpoint("collector", "dev", 10).unwrap();
        let mut probe = OtlpProbe::new(config);
        let (points, events) = observations(100, 1);

        // A refused push takes nothing: the next one sends the same series and its events.
        base.run(|| probe.push_if_due(10, &points, &events));
        *status.lock().unwrap() = 200;
        base.run(|| probe.push_if_due(20, &points, &events));
        base.run(|| probe.push_if_due(30, &points, &events));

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
}
