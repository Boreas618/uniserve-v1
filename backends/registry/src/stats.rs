//! The `Metrics` host service: metrics sink, time series handles, structured logging, clock,
//! closing probe spans, and daemon observation tables (`hlse::objects::Metrics`).
//!
//! Every host starts from [`crate::Objects::new`], which installs one [`MetricsBackend`] covering
//! the default clock, structured log, metrics [`Sink`], and time [`Series`]. Specialized hosts
//! attach a step clock (`Objects::set_clock`), probe span store (`Objects::set_spans`), or daemon
//! observation tables (`Objects::set_observation`) onto the same `Metrics` service without
//! overwriting the default capabilities.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use hlse::interface::Interface;
use hlse::objects::Metrics;
use hlse_core::{Access, Extent, Handle, Handles, Lifetime};

use crate::objects::{HostObject, ObjectEntry, decode_borrowed, ok_reply};

/// The kinds of metric a package writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Counter,
    Gauge,
    Histogram,
}

/// One value a package wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub kind: Kind,
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

/// Where the metrics a host's packages write go, in the order written: a metrics sink (Apache
/// Spark's `metrics.sink.Sink`, Envoy's stats sink).
pub trait Sink: Send + Sync + 'static {
    fn write(&self, sample: Sample);
}

/// The sink of a host whose packages' metrics go nowhere, as the discard service (RFC 863) and
/// `/dev/null` take what they are sent: an instance run only to read what a
/// module registers, and a test that reads no metric.
pub struct Discard;

impl Sink for Discard {
    fn write(&self, _sample: Sample) {}
}

/// The deployment's time series as a host's packages read them, by name, over the last
/// `window` before the base's clock now (`hlse::stats::Window`). A reading of a window that
/// holds no value is the empty reading: `NaN` for a quantile, a rate and a maximum, `0` for a sum
/// and a count.
pub trait Series: Send + Sync + 'static {
    fn quantile(&self, name: &str, window: Duration, quantile: f64) -> f64;
    fn rate(&self, name: &str, window: Duration) -> f64;
    fn sum(&self, name: &str, window: Duration) -> f64;
    fn max(&self, name: &str, window: Duration) -> f64;
    fn count(&self, name: &str, window: Duration) -> u64;
}

/// The series of a host that holds none: every window is empty.
pub struct Unread;

impl Series for Unread {
    fn quantile(&self, _name: &str, _window: Duration, _quantile: f64) -> f64 {
        f64::NAN
    }

    fn rate(&self, _name: &str, _window: Duration) -> f64 {
        f64::NAN
    }

    fn sum(&self, _name: &str, _window: Duration) -> f64 {
        0.0
    }

    fn max(&self, _name: &str, _window: Duration) -> f64 {
        f64::NAN
    }

    fn count(&self, _name: &str, _window: Duration) -> u64 {
        0
    }
}

/// Payload stored on a read-only series handle lent by `Metrics::series`.
struct SeriesName(String);

/// `Metrics` host backend serving the startup `Metrics` service (`Access::Write`) and
/// every read-only series handle it lends (`Access::Read`).
pub(crate) struct MetricsBackend {
    series: Arc<dyn Series>,
    sink: Arc<dyn Sink>,
    clock: Box<dyn Fn() -> u64 + Send>,
    spans: Option<Box<dyn Metrics>>,
    observation: Option<Box<dyn Metrics>>,
    /// Previously lent handles scoped by module instance id and series name, reclaimed when the
    /// instance exits so repeated `Metrics::series(name)` calls reuse their exact handle without
    /// exhausting the handle table or evicting sibling instances.
    series_handles: HashMap<usize, HashMap<String, Handle>>,
}

impl MetricsBackend {
    pub(crate) fn new(series: Arc<dyn Series>, sink: Arc<dyn Sink>) -> Self {
        Self {
            series,
            sink,
            clock: Box::new(crate::clock::now),
            spans: None,
            observation: None,
            series_handles: HashMap::new(),
        }
    }

    pub(crate) fn set_clock(&mut self, clock: Box<dyn Fn() -> u64 + Send>) {
        self.clock = clock;
    }

    pub(crate) fn set_spans(&mut self, spans: Box<dyn Metrics>) {
        self.spans = Some(spans);
    }

    pub(crate) fn set_observation(&mut self, observation: Box<dyn Metrics>) {
        self.observation = Some(observation);
    }

    /// Drops all cached series handles owned by `instance` when that instance exits.
    pub(crate) fn clear_instance(&mut self, instance: usize) {
        self.series_handles.remove(&instance);
    }

    pub(crate) fn call_for_instance(
        &mut self,
        instance: usize,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        if method == <dyn Metrics>::SERIES {
            let (name,): (&str,) = decode_borrowed(input)?;
            let iface = self.interface();
            if let Some(&existing) = self
                .series_handles
                .get(&instance)
                .and_then(|table| table.get(name))
            {
                let matches = handles
                    .check(existing, iface, Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<SeriesName>)
                    .is_some_and(|series| series.0 == name);
                if matches {
                    return ok_reply(&existing);
                }
            }
            // The series handle is read-only and lives until the instance ends.
            let lent = handles
                .lend(
                    iface,
                    ObjectEntry::payload(SeriesName(name.to_owned())),
                    Extent::whole(),
                    Access::Read,
                    Lifetime::Mount,
                )
                .map_err(|fault| hlse::Error::new(fault.to_string()))?;
            self.series_handles
                .entry(instance)
                .or_default()
                .insert(name.to_owned(), lent);
            return ok_reply(&lent);
        }
        self.call_non_series(handles, handle, method, input)
    }

    fn call_non_series(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        match method {
            <dyn Metrics>::METRIC => {
                let (kind, message, value): (u32, &[u8], f64) = decode_borrowed(input)?;
                let kind = match kind {
                    0 => Kind::Counter,
                    1 => Kind::Gauge,
                    _ => Kind::Histogram,
                };
                let (name, labels) = hlse::abi::decode::<(String, Vec<(String, String)>)>(message)?;
                self.sink.write(Sample {
                    kind,
                    name,
                    labels,
                    value,
                });
                ok_reply(&())
            }
            <dyn Metrics>::QUANTILE
            | <dyn Metrics>::RATE
            | <dyn Metrics>::SUM
            | <dyn Metrics>::MAX
            | <dyn Metrics>::COUNT => {
                let name = handles
                    .check(handle, self.interface(), Access::Read)
                    .ok()
                    .and_then(ObjectEntry::downcast_ref::<SeriesName>)
                    .map(|series| series.0.as_str())
                    .ok_or_else(|| hlse::Error::new(format!("handle {handle} names no series")))?;
                let series = &self.series;
                match method {
                    <dyn Metrics>::QUANTILE => {
                        let (window_ns, quantile): (u64, f64) = hlse::abi::decode(input)?;
                        ok_reply(&series.quantile(name, Duration::from_nanos(window_ns), quantile))
                    }
                    <dyn Metrics>::RATE => {
                        let (window_ns,): (u64,) = hlse::abi::decode(input)?;
                        ok_reply(&series.rate(name, Duration::from_nanos(window_ns)))
                    }
                    <dyn Metrics>::SUM => {
                        let (window_ns,): (u64,) = hlse::abi::decode(input)?;
                        ok_reply(&series.sum(name, Duration::from_nanos(window_ns)))
                    }
                    <dyn Metrics>::MAX => {
                        let (window_ns,): (u64,) = hlse::abi::decode(input)?;
                        ok_reply(&series.max(name, Duration::from_nanos(window_ns)))
                    }
                    <dyn Metrics>::COUNT => {
                        let (window_ns,): (u64,) = hlse::abi::decode(input)?;
                        ok_reply(&series.count(name, Duration::from_nanos(window_ns)))
                    }
                    _ => unreachable!(),
                }
            }
            <dyn Metrics>::LOG => {
                let (level, message): (u32, &str) = decode_borrowed(input)?;
                match hlse::abi::Level::from_wire(level) {
                    Some(hlse::abi::Level::Error) => {
                        tracing::error!(target: "hlse::package", "{message}")
                    }
                    Some(hlse::abi::Level::Warn) => {
                        tracing::warn!(target: "hlse::package", "{message}")
                    }
                    Some(hlse::abi::Level::Info) => {
                        tracing::info!(target: "hlse::package", "{message}")
                    }
                    Some(hlse::abi::Level::Debug) | None => {
                        tracing::debug!(target: "hlse::package", "{message}")
                    }
                    Some(hlse::abi::Level::Trace) => {
                        tracing::trace!(target: "hlse::package", "{message}")
                    }
                }
                ok_reply(&())
            }
            <dyn Metrics>::NOW => ok_reply(&(self.clock)()),
            <dyn Metrics>::SPAN_FIELD => match self.spans.as_deref_mut() {
                Some(spans) => <dyn Metrics as Interface>::dispatch(spans, method, input),
                None => ok_reply(&Vec::<u8>::new()),
            },
            <dyn Metrics>::STATS_SNAPSHOT
            | <dyn Metrics>::FETCH_STATS
            | <dyn Metrics>::FETCH_EVENTS
            | <dyn Metrics>::EVENTS_SNAPSHOT => match self.observation.as_deref_mut() {
                Some(observation) => {
                    <dyn Metrics as Interface>::dispatch(observation, method, input)
                }
                None => Err(hlse::Error::new("this host serves no observation tables")),
            },
            other => Err(hlse::interface::unknown(self.interface(), other)),
        }
    }
}

impl HostObject for MetricsBackend {
    fn interface(&self) -> &'static str {
        <dyn Metrics as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn Metrics as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> hlse::Result<Vec<u8>> {
        self.call_for_instance(0, handles, handle, method, input)
    }
}
