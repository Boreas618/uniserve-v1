//! The metrics a package writes and the time series it reads (`evoserve::stats`), as every host
//! lends them: the `Stats` service and the `Series` handles it lends.
//!
//! A host is given where the metrics its packages write go ([`Sink`]) and what its packages read
//! the deployment's series from ([`Series`]); the objects that serve them are the same for every
//! host ([`crate::Objects::new`]).

use std::sync::Arc;
use std::time::Duration;

use evoserve::interface::Interface;
use evoserve::objects::{SeriesObject, StatsObject};
use evoserve_core::{Access, Extent, Handle, Handles, Term};

use crate::objects::{InterfaceBackend, ObjectEntry, decode_borrowed, ok_reply};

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

// NAME-PENDING: `Sink` — a metrics sink (Apache Spark's `metrics.sink.Sink`, Envoy's stats sink).
/// Where the metrics a host's packages write go, in the order written.
pub trait Sink: Send + Sync + 'static {
    fn write(&self, sample: Sample);
}

// NAME-PENDING: `Discard` — the discard service (RFC 863), `/dev/null`.
/// The sink of a host whose packages' metrics go nowhere: an instance run only to read what a
/// module registers, and a test that reads no metric.
pub struct Discard;

impl Sink for Discard {
    fn write(&self, _sample: Sample) {}
}

/// The deployment's time series as a host's packages read them, by name, over the last
/// `window` before the base's clock now (`evoserve::stats::Window`). A reading of a window that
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

/// The `Stats` service: lends a `Series` handle naming a series, and writes metrics to the
/// host's [`Sink`].
pub(crate) struct StatsBackend(pub(crate) Arc<dyn Sink>);

impl InterfaceBackend for StatsBackend {
    fn interface(&self) -> &'static str {
        <dyn StatsObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn StatsObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            // series(&mut self, name: &str) -> u32
            0 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                // The series is the instance's until it ends; the package keeps the handle of
                // each name it asked for (`evoserve::base::series`).
                let handle = handles
                    .lend(
                        <dyn SeriesObject as Interface>::NAME,
                        ObjectEntry::Payload(Box::new(name.to_owned())),
                        Extent::whole(),
                        Access::Read,
                        Term::Mount,
                    )
                    .map_err(|fault| evoserve::Error::new(fault.to_string()))?;
                ok_reply(&handle)
            }
            // metric(&mut self, kind: u32, message: &[u8], value: f64)
            1 => {
                let (kind, message, value): (u32, &[u8], f64) = decode_borrowed(input)?;
                let kind = match kind {
                    0 => Kind::Counter,
                    1 => Kind::Gauge,
                    _ => Kind::Histogram,
                };
                let (name, labels) =
                    evoserve::abi::decode::<(String, Vec<(String, String)>)>(message)?;
                self.0.write(Sample {
                    kind,
                    name,
                    labels,
                    value,
                });
                ok_reply(&())
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// The `Series` handles the `Stats` service lends, read from the host's [`Series`].
pub(crate) struct SeriesBackend(pub(crate) Arc<dyn Series>);

impl InterfaceBackend for SeriesBackend {
    fn interface(&self) -> &'static str {
        <dyn SeriesObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn SeriesObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let name = handles
            .check(handle, self.interface(), Access::Read)
            .ok()
            .and_then(ObjectEntry::downcast_ref::<String>)
            .ok_or_else(|| evoserve::Error::new(format!("handle {handle} names no series")))?;
        let series = &self.0;

        match method {
            0 => {
                let (window_ns, quantile): (u64, f64) = evoserve::abi::decode(input)?;
                ok_reply(&series.quantile(name, Duration::from_nanos(window_ns), quantile))
            }
            1 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                ok_reply(&series.rate(name, Duration::from_nanos(window_ns)))
            }
            2 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                ok_reply(&series.sum(name, Duration::from_nanos(window_ns)))
            }
            3 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                ok_reply(&series.max(name, Duration::from_nanos(window_ns)))
            }
            4 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                ok_reply(&series.count(name, Duration::from_nanos(window_ns)))
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}
