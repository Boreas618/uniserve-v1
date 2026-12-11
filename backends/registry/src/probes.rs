//! The core's fifth thing to every call: probes.
//!
//! Probes live in `hlse-builtins` (`step-probes`, `request-probes`) and optionally in the
//! deployment's module, current through the single wasm path in [`Registry`]. A probe's instance
//! is lent the services every host lends ([`Objects::new`]), the metrics it writes collected per
//! span, and the span closing and its requests (`SpanStore`, `RequestStore`).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use hlse::base::{RequestField, SpanField};
use hlse::interface::Interface;
use hlse::objects::{Metrics, Scheduler};
use hlse::probe::{Function, Probe, Span};
use hlse_core::Access;

use crate::Result;
use crate::objects::Objects;
use crate::registry::Registry;
use crate::stats::{Sample, Series, Sink, Unread};

/// The interface probes are registered under.
const PROBE: &str = <dyn Probe as Interface>::NAME;

/// The methods of `Probe` in their declaration order.
const ENABLED: u32 = <dyn Probe>::ENABLED;
const ON_CLOSE: u32 = <dyn Probe>::ON_CLOSE;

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
    /// The full function catalog passed to [`Self::attach`] as `(name, is_kernel)` pairs,
    /// retained so a fallback probe revealed after unregistering a faulted probe can re-declare
    /// its own subscriptions.
    functions: Vec<(String, bool)>,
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
        Self {
            attached,
            functions: functions
                .iter()
                .map(|function| (function.name().to_owned(), function.is_kernel()))
                .collect(),
        }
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
        let mut detached = Vec::new();
        let mut revealed = Vec::new();

        for key in &probes {
            let closed = registry.call::<_, ()>(PROBE, key, ON_CLOSE, &(span,));
            if let Err(error) = closed {
                if registry.unregister(PROBE, key) {
                    revealed.push(key.clone());
                }
                detached.push(key.clone());
                if first.is_ok() {
                    first = Err(error);
                }
            }
        }
        if !detached.is_empty() {
            // Remove every faulted/unregistered probe across ALL tracked functions so no stale
            // entry remains on any other function.
            self.attached.retain(|_, list| {
                list.retain(|key| !detached.contains(key));
                !list.is_empty()
            });
            // Re-query revealed fallback probes against the tracked function catalog so they
            // subscribe only to the functions they actually declare.
            if !revealed.is_empty() {
                let catalog: Vec<Function> = self
                    .functions
                    .iter()
                    .map(|(name, kernel)| Function::new(name.clone(), *kernel))
                    .collect();
                for key in revealed {
                    if let Some(enabled) = Self::enabled(registry, &key, &catalog) {
                        for name in enabled {
                            let list = self.attached.entry(name).or_default();
                            if !list.contains(&key) {
                                list.push(key.clone());
                                list.sort();
                            }
                        }
                    }
                }
            }
        }
        first
    }
}

/// What the base knows of a request when a span closes: every field a probe reads through
/// `hlse::request::Request`. Instants are nanoseconds since the UNIX epoch.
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
    /// The value of the field `field` (`hlse::base::RequestField`'s wire ordinals).
    fn field(&self, field: u32) -> u64 {
        match RequestField::from_wire(field) {
            Some(RequestField::Priority) => self.priority as i64 as u64,
            Some(RequestField::ArrivedAt) => self.arrived_at,
            Some(RequestField::EmittedAt) => self.emitted_at,
            Some(RequestField::Generated) => u64::from(self.generated),
            Some(RequestField::Pending) => u64::from(self.pending),
            Some(RequestField::Prompt) => u64::from(self.prompt),
            Some(RequestField::AdmittedAt) => self.admitted_at,
            Some(RequestField::Computed | RequestField::InFlight | RequestField::Admitting)
            | None => 0,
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
    pub queue: Option<hlse::schedule::Queue>,
    pub batch: Option<hlse::probe::Batch>,
    pub prefill_tokens: u32,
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
            prefill_tokens: 0,
            records: Vec::new(),
            tokens: Vec::new(),
            candidates: Vec::new(),
            record: Vec::new(),
            reference: None,
        }
    }
}

fn span_of(closed: &Closed, id: u64) -> Span {
    use hlse::time::Instant;

    Span::new(
        id,
        Instant::from_nanos(closed.start),
        Instant::from_nanos(closed.end),
        closed.step,
    )
}

/// Drives a single `Probe` implementation directly in a host-side unit test over `closed`,
/// serving `SpanStore`, `RequestStore`, `Stats`, and `Series` through `Objects`.
///
/// # Errors
///
/// [`crate::Error::Fault`] when the test object table cannot instantiate its probe instance.
pub fn close_probe(
    probe: &mut dyn hlse::probe::Probe,
    closed: Closed,
) -> crate::Result<Vec<Sample>> {
    struct ObjectsDispatcher(Objects);

    impl hlse::base::test_objects::Dispatcher for ObjectsDispatcher {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> hlse::Result<Vec<u8>> {
            self.0
                .dispatch_object(handle, interface, method, input)
                .map_err(|fault| hlse::Error::new(fault.to_string()))?
        }

        fn startup(&mut self, interface: &str) -> hlse::Result<u32> {
            self.0.startup(interface).ok_or_else(|| {
                hlse::Error::new(format!("the base lent this instance no `{interface}`"))
            })
        }
    }

    let observer = Observer::new();
    let mut objects = observer.objects(Arc::new(Unread), Arc::new(crate::Unreachable));
    // The probe runs as an instance of its own, lent the observer's services.
    let instance = objects.instantiate().map_err(crate::Error::Fault)?;
    objects.enter(instance);
    let span = span_of(&closed, 1);
    observer.begin_close(Arc::new(closed));
    let _ = hlse::base::test_objects::scope(Box::new(ObjectsDispatcher(objects)), || {
        probe.on_close(&span);
    });
    observer.end_close();
    let mut samples = Vec::new();
    observer.drain_samples(&mut samples);
    Ok(samples)
}

fn closed_span(closing: Option<&Closed>, span: u64) -> Option<&Closed> {
    let closing = closing?;
    match span {
        1 => Some(closing),
        2 => closing.reference.as_deref(),
        _ => None,
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Shared observer state backing the `SpanStore` and `RequestStore` services of a [`Runtime`],
/// and the sink of the metrics its probes write, which [`Runtime::take`] drains.
#[derive(Clone)]
pub struct Observer {
    closing: Arc<Mutex<Option<Arc<Closed>>>>,
    samples: Arc<Mutex<Vec<Sample>>>,
}

impl Sink for Observer {
    fn write(&self, sample: Sample) {
        lock(&self.samples).push(sample);
    }
}

impl Observer {
    fn new() -> Self {
        Self {
            closing: Arc::new(Mutex::new(None)),
            samples: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn begin_close(&self, closed: Arc<Closed>) {
        *lock(&self.closing) = Some(closed);
    }

    fn end_close(&self) {
        *lock(&self.closing) = None;
    }

    fn drain_samples(&self, out: &mut Vec<Sample>) {
        out.append(&mut lock(&self.samples));
    }

    /// The object table of a probe's instance: the services every host lends, reading the
    /// deployment's `series`, dialing through `egress`, writing its metrics to this observer, and
    /// attaching the closing span (`Metrics`) and its request records (`Scheduler`).
    fn objects(&self, series: Arc<dyn Series>, egress: Arc<dyn crate::Egress>) -> Objects {
        let mut objects = Objects::new(series, Arc::new(self.clone()), egress);
        objects.set_spans(Box::new(self.clone()));
        objects.register_service::<dyn Scheduler>(Box::new(self.clone()), Access::Read);
        objects
    }
}

impl Metrics for Observer {
    fn span_field(&self, span: u64, field: u32) -> Vec<u8> {
        let guard = lock(&self.closing);
        let Some(closed) = closed_span(guard.as_deref(), span) else {
            return Vec::new();
        };

        match SpanField::from_wire(field) {
            Some(SpanField::Function) => hlse::abi::encode(&closed.function).unwrap_or_default(),
            Some(SpanField::Request) => closed
                .request
                .map(|id| id.to_le_bytes().to_vec())
                .unwrap_or_default(),
            Some(SpanField::Tokens) => closed
                .tokens
                .iter()
                .flat_map(|token| token.to_le_bytes())
                .collect(),
            Some(SpanField::Record) => closed.record.clone(),
            Some(SpanField::Reference) => match (span, &closed.reference) {
                (1, Some(reference)) => {
                    hlse::abi::encode(&span_of(reference, 2)).unwrap_or_default()
                }
                _ => Vec::new(),
            },
            Some(SpanField::Queue) => closed
                .queue
                .as_ref()
                .and_then(|q| hlse::abi::encode(q).ok())
                .unwrap_or_default(),
            Some(SpanField::Batch) => closed
                .batch
                .as_ref()
                .and_then(|b| hlse::abi::encode(b).ok())
                .unwrap_or_default(),
            Some(SpanField::PrefillTokens) => closed.prefill_tokens.to_le_bytes().to_vec(),
            Some(SpanField::Candidates) => {
                hlse::abi::encode(&closed.candidates).unwrap_or_default()
            }
            None => Vec::new(),
        }
    }
}

impl Scheduler for Observer {
    fn request_field(&self, request: u64, field: u32) -> u64 {
        let guard = lock(&self.closing);
        let record = guard.as_deref().and_then(|closing| {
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
}

/// The probes of one process: `hlse-builtins` and the deployment module, attached to the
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
        series: Arc<dyn Series>,
        egress: Arc<dyn crate::Egress>,
        budget: crate::Budget,
    ) -> Result<Self> {
        let observer = Observer::new();
        let objects = observer.objects(series, egress);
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
