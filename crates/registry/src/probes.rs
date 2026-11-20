//! The core's fifth thing to every call (`specs/design.md` §9): probes.
//!
//! A probe is an implementation of `uniserve::probe::Probe` a package registers under its name.
//! Probes do not cover one another: every key registered under `Probe`, built-in or the
//! module's, is a probe of its own. When a registry is loaded the base asks each probe, for
//! every function it knows, whether the probe attaches to it ([`Probes::attach`]); from then on
//! each call of an attached function closes a span, which the base hands to every probe attached
//! to it ([`Probes::close`]).
//!
//! The functions a base knows are of three kinds, and each kind is observed its own way:
//!
//! | Function | Named | Observed |
//! | --- | --- | --- |
//! | A function of an interface | `Schedule::pick` ([`interface_functions`]) | The base makes the call and reads its clock before and after |
//! | Another function of a package | Its demangled symbol, `qwen3::model::DecoderLayer::forward` ([`Module::functions`]) | A copy of the module calls the base at its entry and exit ([`Module::probed`]) |
//! | A kernel | `kernel::<operator>`, `kernel::add_rms_norm` ([`kernel_function`]) | The graphs that launch it are captured again with a `range_marker` call at either side |
//!
//! A span's fields beyond its times and step (its request, queue, batch, tokens, candidates,
//! record and reference) are read by the probe through the base while `on_close` runs: the embedder's host
//! returns `Host::span_field` for the span it closes.

use std::collections::BTreeMap;

use uniserve::interface::Interface;
use uniserve::probe::{Function, Span};

use crate::Result;
use crate::registry::Registry;
use uniserve::host::Host;

/// The interface probes are registered under.
const PROBE: &str = "Probe";

/// The methods of `Probe` in their declaration order.
const ENABLED: u32 = 0;
const ON_CLOSE: u32 = 1;

/// The functions of the interface `I`: `Schedule::pick`, `Schedule::preempt`.
pub fn interface_functions<I: Interface + ?Sized>() -> impl Iterator<Item = Function> {
    I::METHODS
        .iter()
        .map(|method| Function::new(format!("{}::{method}", I::NAME), false))
}

/// The function of a kernel of `operator`: `kernel::add_rms_norm`. Its spans carry device time.
pub fn kernel_function(operator: &str) -> Function {
    Function::new(format!("kernel::{operator}"), true)
}

/// The probes a registry holds and the functions each attached to.
#[derive(Clone, Debug, Default)]
pub struct Probes {
    /// Every attached function's name, with the probes attached to it in key order.
    attached: BTreeMap<String, Vec<String>>,
}

impl Probes {
    /// Asks every probe `registry` holds whether it attaches to each of `functions`.
    ///
    /// # Errors
    ///
    /// What a probe's `enabled` fails with: the probe's package trapped or refused.
    pub fn attach<H: Host>(registry: &mut Registry<H>, functions: &[Function]) -> Result<Self> {
        let mut attached: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for key in registry.keys(PROBE) {
            for function in functions {
                let enabled: bool = registry.call(PROBE, &key, ENABLED, &(function,))?;
                if enabled {
                    attached
                        .entry(function.name().to_owned())
                        .or_default()
                        .push(key.clone());
                }
            }
        }
        Ok(Self { attached })
    }

    /// Whether some probe attached to the function `function`.
    pub fn attached(&self, function: &str) -> bool {
        self.attached.contains_key(function)
    }

    /// The attached functions, by name.
    pub fn functions(&self) -> impl Iterator<Item = &str> {
        self.attached.keys().map(String::as_str)
    }

    /// The probes attached to some function, each once.
    pub fn probes(&self) -> Vec<&str> {
        let mut probes: Vec<&str> = self
            .attached
            .values()
            .flatten()
            .map(String::as_str)
            .collect();
        probes.sort_unstable();
        probes.dedup();
        probes
    }

    /// Hands `span`, a call of `function`, to every probe attached to it, in key order. The
    /// registry's host responds to the span's fields while each `on_close` runs.
    ///
    /// # Errors
    ///
    /// The first failure of a probe; the probes after it still receive the span.
    pub fn close<H: Host>(
        &self,
        registry: &mut Registry<H>,
        function: &str,
        span: &Span,
    ) -> Result<()> {
        let Some(probes) = self.attached.get(function) else {
            return Ok(());
        };
        let mut first = Ok(());

        for key in probes {
            let closed = registry.call::<_, ()>(PROBE, key, ON_CLOSE, &(span,));
            if first.is_ok() {
                first = closed;
            }
        }
        first
    }
}

/// What the base knows of a request when a span closes: every field a probe reads through
/// `uniserve::request::Request`. Instants are nanoseconds since the UNIX epoch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Record {
    pub id: u64,
    pub priority: i32,
    pub arrived_at: u64,
    pub admitted_at: u64,
    pub emitted_at: u64,
    pub prompt: u32,
    pub generated: u32,
    pub pending: u32,
}

impl Record {
    /// The value of the field `field` (`uniserve::base::RequestField`'s order).
    fn field(&self, field: u32) -> u64 {
        match field {
            0 => self.priority as i64 as u64,
            1 => self.arrived_at,
            2 => self.emitted_at,
            3 => u64::from(self.generated),
            4 => u64::from(self.pending),
            5 => u64::from(self.prompt),
            6 => self.admitted_at,
            _ => 0,
        }
    }
}

/// One call of an attached function with everything its probes may read: the span's times and
/// step, the arguments the function saw, and the request records they name.
#[derive(Debug)]
pub struct Closed {
    pub function: Function,
    /// When the call entered and returned, nanoseconds since the UNIX epoch.
    pub start: u64,
    pub end: u64,
    pub step: u64,
    /// The request the function was called with (`Handler::respond`'s).
    pub request: Option<u64>,
    /// The queue (`Schedule::pick`'s) and the batch (`Runner::run`'s, a kernel's).
    pub queue: Option<uniserve::schedule::Queue>,
    pub batch: Option<uniserve::schedule::Batch>,
    /// The record of every request the span names, by id.
    pub records: Vec<Record>,
    /// The tokens the call chose (`Model::forward`'s).
    pub tokens: Vec<u32>,
    /// The most likely tokens at each position of `tokens`, most likely first; empty when the
    /// call states none.
    pub candidates: Vec<Vec<u32>>,
    /// What the function's `range_marker` kernel wrote.
    pub record: Vec<u8>,
    /// The same call computed by the other side of an update.
    pub reference: Option<Box<Closed>>,
}

impl Closed {
    /// A call of `function` from `start` to `end` in step `step`, with no argument stated.
    pub fn new(function: Function, start: u64, end: u64, step: u64) -> Self {
        Self {
            function,
            start,
            end,
            step,
            request: None,
            queue: None,
            batch: None,
            records: Vec::new(),
            tokens: Vec::new(),
            candidates: Vec::new(),
            record: Vec::new(),
            reference: None,
        }
    }
}

/// The span message a probe receives for `closed`, numbered `id`.
fn span_of(closed: &Closed, id: u64) -> Span {
    use uniserve::time::Instant;

    Span::new(
        id,
        Instant::from_nanos(closed.start),
        Instant::from_nanos(closed.end),
        closed.step,
    )
}

/// The kinds of metric a probe writes, in `uniserve::base::MetricKind`'s order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Counter,
    Gauge,
    Histogram,
}

/// One value a probe wrote: a counter's increase, a gauge's reading or a histogram's
/// observation, under the metric's name and labels.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub kind: Kind,
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

/// The base's time series as a probe's instance reads them (`uniserve::stats::stats`): the
/// store of the process the probes run in.
pub trait Series: Send + 'static {
    /// The `quantile` of the series `name` over its last `window`.
    fn quantile(&self, name: &str, window: std::time::Duration, quantile: f64) -> f64;

    /// The increase per second of the counter `name` over its last `window`.
    fn rate(&self, name: &str, window: std::time::Duration) -> f64;
}

/// A process whose probes read no series: every reading is not a number.
pub struct Unread;

impl Series for Unread {
    fn quantile(&self, _name: &str, _window: std::time::Duration, _quantile: f64) -> f64 {
        f64::NAN
    }

    fn rate(&self, _name: &str, _window: std::time::Duration) -> f64 {
        f64::NAN
    }
}

/// The base's side of a probe's instance: the span it closes, the series it reads, and the
/// metrics the probes wrote since the embedder last took them.
pub struct Observer {
    closing: Option<std::sync::Arc<Closed>>,
    samples: Vec<Sample>,
    /// The series a probe named, by their handle less one.
    names: Vec<String>,
    series: Box<dyn Series>,
}

impl Observer {
    fn new(series: Box<dyn Series>) -> Self {
        Self {
            closing: None,
            samples: Vec::new(),
            names: Vec::new(),
            series,
        }
    }

    /// The span `span` numbers: `1` the one closing, `2` its reference.
    fn closed(&self, span: u64) -> Option<&Closed> {
        let closing = self.closing.as_deref()?;
        match span {
            1 => Some(closing),
            2 => closing.reference.as_deref(),
            _ => None,
        }
    }

    fn name(&self, series: u32) -> Option<&str> {
        self.names
            .get(series.checked_sub(1)? as usize)
            .map(String::as_str)
    }

    /// Begins observing `closed` for the duration of the attached probes' `on_close` calls.
    fn begin_close(&mut self, closed: std::sync::Arc<Closed>) {
        self.closing = Some(closed);
    }

    /// Ends the current span observation once every attached probe has run.
    fn end_close(&mut self) {
        self.closing = None;
    }

    /// Moves every metric sample written since the last drain into `out`.
    fn drain_samples(&mut self, out: &mut Vec<Sample>) {
        out.append(&mut self.samples);
    }
}

impl Host for Observer {
    fn span_field(&mut self, span: u64, field: u32) -> Vec<u8> {
        let Some(closed) = self.closed(span) else {
            return Vec::new();
        };
        let encode = |value: &dyn erased::Message| value.encode();

        match field {
            0 => encode(&closed.function),
            1 => closed
                .request
                .map(|id| id.to_le_bytes().to_vec())
                .unwrap_or_default(),
            2 => closed
                .tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect(),
            3 => closed.record.clone(),
            4 => match (span, &closed.reference) {
                (1, Some(reference)) => encode(&span_of(reference, 2)),
                _ => Vec::new(),
            },
            5 => closed.queue.as_ref().map(|q| encode(q)).unwrap_or_default(),
            6 => closed.batch.as_ref().map(|b| encode(b)).unwrap_or_default(),
            7 => encode(&closed.candidates),
            _ => Vec::new(),
        }
    }

    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let record = self.closing.as_deref().and_then(|closing| {
            closing
                .records
                .iter()
                .chain(
                    closing
                        .reference
                        .iter()
                        .flat_map(|reference| &reference.records),
                )
                .find(|record| record.id == request)
        });
        record.map_or(0, |record| record.field(field))
    }

    fn series(&mut self, name: &str) -> u32 {
        if let Some(index) = self.names.iter().position(|known| known == name) {
            return index as u32 + 1;
        }
        self.names.push(name.to_owned());
        self.names.len() as u32
    }

    fn series_quantile(&mut self, series: u32, window_ns: u64, quantile: f64) -> f64 {
        let window = std::time::Duration::from_nanos(window_ns);
        self.name(series).map_or(f64::NAN, |name| {
            self.series.quantile(name, window, quantile)
        })
    }

    fn series_rate(&mut self, series: u32, window_ns: u64) -> f64 {
        let window = std::time::Duration::from_nanos(window_ns);
        self.name(series)
            .map_or(f64::NAN, |name| self.series.rate(name, window))
    }

    fn metric(&mut self, kind: u32, message: &[u8], value: f64) {
        let kind = match kind {
            0 => Kind::Counter,
            1 => Kind::Gauge,
            _ => Kind::Histogram,
        };
        // A message that is no metric's name and labels is the package's fault; the value is
        // dropped, as a write the base cannot place.
        if let Ok((name, labels)) =
            uniserve::abi::decode::<(String, Vec<(String, String)>)>(message)
        {
            self.samples.push(Sample {
                kind,
                name,
                labels,
                value,
            });
        }
    }
}

/// The messages a span's fields are.
mod erased {
    pub(super) trait Message {
        fn encode(&self) -> Vec<u8>;
    }

    impl<T: serde::Serialize> Message for T {
        fn encode(&self) -> Vec<u8> {
            uniserve::abi::encode(self).unwrap_or_default()
        }
    }
}

/// The probes of one process: the built-in ones and the deployment module's, in an instance of
/// their own, attached to the functions the process calls.
///
/// A process closes its spans on the thread that holds its runtime, off the path of the calls
/// it observes: the embedder records a [`Closed`] where the call returns and hands it here.
pub struct Runtime {
    registry: Registry<Observer>,
    probes: Probes,
}

impl Runtime {
    /// The probes of `builtins` and of `module`, attached to `functions`, reading series from
    /// what `series` makes.
    ///
    /// # Errors
    ///
    /// What loading the module or a probe's `enabled` fails with.
    pub fn new(
        builtins: &[crate::Builtin],
        module: Option<&crate::Module>,
        functions: &[Function],
        mut series: impl FnMut() -> Box<dyn Series>,
        budget: crate::Budget,
    ) -> Result<Self> {
        let mut registry = Registry::new(builtins, module, || Observer::new(series()), budget)?;
        let probes = Probes::attach(&mut registry, functions)?;

        Ok(Self { registry, probes })
    }

    /// The functions the probes attached to.
    pub fn probes(&self) -> &Probes {
        &self.probes
    }

    /// Hands `closed` to every probe attached to its function.
    ///
    /// # Errors
    ///
    /// The first failure of a probe ([`Probes::close`]).
    pub fn close(&mut self, closed: Closed) -> Result<()> {
        if !self.probes.attached(closed.function.name()) {
            return Ok(());
        }
        let function = closed.function.name().to_owned();
        let span = span_of(&closed, 1);
        let closed = std::sync::Arc::new(closed);

        self.registry
            .each_host_mut(|observer| observer.begin_close(std::sync::Arc::clone(&closed)));
        let result = self.probes.close(&mut self.registry, &function, &span);
        self.registry.each_host_mut(Observer::end_close);
        result
    }

    /// The metrics the probes wrote since the last call, in the order written.
    pub fn take(&mut self) -> Vec<Sample> {
        let mut samples = Vec::new();
        self.registry
            .each_host_mut(|observer| observer.drain_samples(&mut samples));
        samples
    }
}
