//! The core's fifth thing to every call: probes.
//!
//! Probes live in `evoserve-builtins` (`step-probes`, `request-probes`) and optionally in the
//! deployment's module, current through the single wasm path in [`Registry`]. Their base objects
//! (`SpanStore`, `RequestStore`, `Stats`, `Series`) are registered natively in [`Objects`].

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use evoserve::interface::Interface;
use evoserve::objects::{RequestStoreObject, SeriesObject, SpanStoreObject, StatsObject};
use evoserve::probe::{Function, Span};
use evoserve_core::{Access, Extent, Handle, Handles, Term};

use crate::Result;
use crate::objects::{InterfaceBackend, ObjectEntry, Objects, decode_borrowed, ok_reply};
use crate::registry::Registry;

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
    /// A probe whose `enabled` fails (its package trapped or refused) attaches to nothing and is
    /// unregistered, as a probe that faults closing a span is: the implementation its key
    /// covered, the built-in one beneath a deployment's, is asked in its place, and every other
    /// probe attaches as it answers. Each failure is logged.
    pub fn attach(registry: &mut Registry, functions: &[Function]) -> Self {
        let mut attached: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for key in registry.keys(PROBE) {
            let Some(enabled) = Self::enabled(registry, &key, functions) else {
                continue;
            };
            for function in enabled {
                attached.entry(function).or_default().push(key.clone());
            }
        }
        Self { attached }
    }

    /// The names of the `functions` the probe at `key` attaches to, as the first implementation
    /// at `key` that answers for every one of them states; `None` once no implementation at
    /// `key` remains.
    fn enabled(registry: &mut Registry, key: &str, functions: &[Function]) -> Option<Vec<String>> {
        loop {
            let answered: Result<Vec<String>> = functions
                .iter()
                .filter_map(|function| {
                    match registry.call::<_, bool>(PROBE, key, ENABLED, &(function,)) {
                        Ok(true) => Some(Ok(function.name().to_owned())),
                        Ok(false) => None,
                        Err(error) => Some(Err(error)),
                    }
                })
                .collect();

            match answered {
                Ok(names) => return Some(names),
                Err(error) => {
                    tracing::warn!(
                        probe = key,
                        "a probe failed stating what it attaches to and is unregistered: {error}"
                    );
                    if !registry.unregister(PROBE, key) {
                        return None;
                    }
                }
            }
        }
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

    /// Hands `span`, a call of `function`, to every probe attached to it, in key order.
    ///
    /// A probe that faults is unregistered so remaining probes continue observing cleanly.
    ///
    /// # Errors
    ///
    /// The first failure of a probe; the probes after it still receive the span.
    pub fn close(&mut self, registry: &mut Registry, function: &str, span: &Span) -> Result<()> {
        let Some(probes) = self.attached.get(function).cloned() else {
            return Ok(());
        };
        let mut first = Ok(());
        let mut faulted = Vec::new();

        for key in &probes {
            let closed = registry.call::<_, ()>(PROBE, key, ON_CLOSE, &(span,));
            if let Err(error) = closed {
                if !registry.unregister(PROBE, key) {
                    faulted.push(key.clone());
                }
                if first.is_ok() {
                    first = Err(error);
                }
            }
        }
        if !faulted.is_empty()
            && let Some(list) = self.attached.get_mut(function)
        {
            list.retain(|key| !faulted.contains(key));
        }
        first
    }
}

/// What the base knows of a request when a span closes: every field a probe reads through
/// `evoserve::request::Request`. Instants are nanoseconds since the UNIX epoch.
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
    /// The value of the field `field` (`evoserve::base::RequestField`'s order).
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

/// One call of an attached function with everything its probes may read.
#[derive(Debug)]
pub struct Closed {
    pub function: Function,
    pub start: u64,
    pub end: u64,
    pub step: u64,
    pub request: Option<u64>,
    pub queue: Option<evoserve::schedule::Queue>,
    pub batch: Option<evoserve::probe::Batch>,
    pub records: Vec<Record>,
    pub tokens: Vec<u32>,
    pub candidates: Vec<Vec<u32>>,
    pub record: Vec<u8>,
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

fn span_of(closed: &Closed, id: u64) -> Span {
    use evoserve::time::Instant;

    Span::new(
        id,
        Instant::from_nanos(closed.start),
        Instant::from_nanos(closed.end),
        closed.step,
    )
}

/// Drives a single `Probe` implementation directly in a host-side unit test over `closed`,
/// serving `SpanStore`, `RequestStore`, `Stats`, and `Series` through `Objects` without native
/// package execution.
#[cfg(not(target_arch = "wasm32"))]
pub fn close_probe(probe: &mut dyn evoserve::probe::Probe, closed: Closed) -> Vec<Sample> {
    struct ObjectsDispatcher(Objects);

    impl evoserve::base::test_objects::Dispatcher for ObjectsDispatcher {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> evoserve::Result<Vec<u8>> {
            self.0
                .dispatch_object(handle, interface, method, input)
                .map_err(|fault| evoserve::Error::new(fault.to_string()))?
        }

        fn startup(&mut self, interface: &str) -> evoserve::Result<u32> {
            self.0.startup(interface).ok_or_else(|| {
                evoserve::Error::new(format!("the base lent this instance no `{interface}`"))
            })
        }
    }

    let observer = Observer::new(Box::new(Unread));
    let mut objects = Objects::new();
    observer.register_on(&mut objects);
    // The probe runs as an instance of its own, lent the observer's services.
    if let Ok(instance) = objects.instantiate() {
        objects.enter(instance);
    }
    let span = span_of(&closed, 1);
    observer.begin_close(Arc::new(closed));
    let _ = evoserve::base::test_objects::scope(Box::new(ObjectsDispatcher(objects)), || {
        probe.on_close(&span);
    });
    observer.end_close();
    let mut samples = Vec::new();
    observer.drain_samples(&mut samples);
    samples
}

/// The kinds of metric a probe writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    Counter,
    Gauge,
    Histogram,
}

/// One value a probe wrote.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub kind: Kind,
    pub name: String,
    pub labels: Vec<(String, String)>,
    pub value: f64,
}

/// The base's time series as a probe's instance reads them.
pub trait Series: Send + 'static {
    fn quantile(&self, name: &str, window: std::time::Duration, quantile: f64) -> f64;
    fn rate(&self, name: &str, window: std::time::Duration) -> f64;
    fn sum(&self, _name: &str, _window: std::time::Duration) -> f64 {
        0.0
    }
    fn max(&self, _name: &str, _window: std::time::Duration) -> f64 {
        f64::NAN
    }
    fn count(&self, _name: &str, _window: std::time::Duration) -> u64 {
        0
    }
}

/// A process whose probes read no series: every reading is NaN.
pub struct Unread;

impl Series for Unread {
    fn quantile(&self, _name: &str, _window: std::time::Duration, _quantile: f64) -> f64 {
        f64::NAN
    }

    fn rate(&self, _name: &str, _window: std::time::Duration) -> f64 {
        f64::NAN
    }
}

struct ObserverState {
    closing: Option<Arc<Closed>>,
    samples: Vec<Sample>,
    series: Box<dyn Series>,
}

impl ObserverState {
    fn closed(&self, span: u64) -> Option<&Closed> {
        let closing = self.closing.as_deref()?;
        match span {
            1 => Some(closing),
            2 => closing.reference.as_deref(),
            _ => None,
        }
    }
}

/// Shared observer state backing the `SpanStore`, `RequestStore`, `Stats`, and `Series` native
/// base objects of a [`Runtime`].
#[derive(Clone)]
pub struct Observer(Arc<Mutex<ObserverState>>);

impl Observer {
    fn new(series: Box<dyn Series>) -> Self {
        Self(Arc::new(Mutex::new(ObserverState {
            closing: None,
            samples: Vec::new(),
            series,
        })))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ObserverState> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn begin_close(&self, closed: Arc<Closed>) {
        self.lock().closing = Some(closed);
    }

    fn end_close(&self) {
        self.lock().closing = None;
    }

    fn drain_samples(&self, out: &mut Vec<Sample>) {
        out.append(&mut self.lock().samples);
    }

    /// Registers this observer's native base objects (`SpanStore`, `RequestStore`, `Stats`,
    /// `Series`) on `objects`.
    pub fn register_on(&self, objects: &mut Objects) {
        objects.register_service::<dyn SpanStoreObject>(Box::new(self.clone()), Access::Read);
        objects.register_service::<dyn RequestStoreObject>(Box::new(self.clone()), Access::Read);
        objects.register_backend_service(ObserverStats(self.clone()), Access::Write);
        objects.register_backend(ObserverSeries(self.clone()));
    }
}

impl SpanStoreObject for Observer {
    fn field(&self, span: u64, field: u32) -> Vec<u8> {
        let guard = self.lock();
        let Some(closed) = guard.closed(span) else {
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
}

impl RequestStoreObject for Observer {
    fn field(&self, request: u64, field: u32) -> u64 {
        let guard = self.lock();
        let record = guard.closing.as_deref().and_then(|closing| {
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

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, _request: u64, _name: &str) -> Option<String> {
        None
    }
}

struct ObserverStats(Observer);

impl InterfaceBackend for ObserverStats {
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
                // The series is the instance's until it ends.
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
                if let Ok((name, labels)) =
                    evoserve::abi::decode::<(String, Vec<(String, String)>)>(message)
                {
                    self.0.lock().samples.push(Sample {
                        kind,
                        name,
                        labels,
                        value,
                    });
                }
                ok_reply(&())
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ObserverSeries(Observer);

impl InterfaceBackend for ObserverSeries {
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
            .cloned();
        let guard = self.0.lock();
        match method {
            0 => {
                let (window_ns, quantile): (u64, f64) = evoserve::abi::decode(input)?;
                let window = std::time::Duration::from_nanos(window_ns);
                let value = name.map_or(f64::NAN, |name| {
                    guard.series.quantile(&name, window, quantile)
                });
                ok_reply(&value)
            }
            1 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let window = std::time::Duration::from_nanos(window_ns);
                let value = name.map_or(f64::NAN, |name| guard.series.rate(&name, window));
                ok_reply(&value)
            }
            2 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let window = std::time::Duration::from_nanos(window_ns);
                let value = name.map_or(0.0, |name| guard.series.sum(&name, window));
                ok_reply(&value)
            }
            3 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let window = std::time::Duration::from_nanos(window_ns);
                let value = name.map_or(f64::NAN, |name| guard.series.max(&name, window));
                ok_reply(&value)
            }
            4 => {
                let (window_ns,): (u64,) = evoserve::abi::decode(input)?;
                let window = std::time::Duration::from_nanos(window_ns);
                let value = name.map_or(0, |name| guard.series.count(&name, window));
                ok_reply(&value)
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

mod erased {
    pub(super) trait Message {
        fn encode(&self) -> Vec<u8>;
    }

    impl<T: serde::Serialize> Message for T {
        fn encode(&self) -> Vec<u8> {
            evoserve::abi::encode(self).unwrap_or_default()
        }
    }
}

/// The probes of one process: `evoserve-builtins` and the deployment module, attached to the
/// functions the process calls.
pub struct Runtime {
    registry: Registry,
    observer: Observer,
    probes: Probes,
}

impl Runtime {
    /// Attaches the probes of the built-in packages' module `builtins` and of the deployment's
    /// `module` to `functions`; a probe that fails stating what it attaches to attaches to
    /// nothing ([`Probes::attach`]).
    ///
    /// # Errors
    ///
    /// What loading the modules fails with.
    pub fn new(
        builtins: &crate::Module,
        module: Option<&crate::Module>,
        functions: &[Function],
        series: Box<dyn Series>,
        budget: crate::Budget,
    ) -> Result<Self> {
        let observer = Observer::new(series);
        let mut objects = Objects::new();
        observer.register_on(&mut objects);
        let mut registry = Registry::with_builtins(builtins, module, objects, budget)?;
        let probes = Probes::attach(&mut registry, functions);

        Ok(Self {
            registry,
            observer,
            probes,
        })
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
        let closed = Arc::new(closed);

        self.observer.begin_close(closed);
        let result = self.probes.close(&mut self.registry, &function, &span);
        self.observer.end_close();
        result
    }

    /// The metrics the probes wrote since the last call, in the order written.
    pub fn take(&mut self) -> Vec<Sample> {
        let mut samples = Vec::new();
        self.observer.drain_samples(&mut samples);
        samples
    }
}
