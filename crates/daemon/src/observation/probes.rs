//! The daemon's probes (`specs/design.md` §9): the probes of the functions the state-holding
//! process calls, which run in the daemon.
//!
//! The daemon holds one probe runtime ([`registry::Runtime`]) per deployment's recorder: the
//! built-in request probes (`request-probes`) and the probes of the deployment's module, attached
//! to the functions of the interfaces the daemon calls (`Handler::*`, `Processor::*`,
//! `Controller::*`). The request path records each call of an attached function as a [`Closed`]
//! where it returns and hands it to the process's probe thread ([`Probes::close`]), so no response
//! waits for a probe; the metrics the probes write become the deployment's time series in the
//! observation store, under the revision that serves ([`SampleSink::record`]).
//!
//! One thread serves every recorder of the process, started by the first message any of them
//! sends: it holds each recorder's runtime from that recorder's first message until the
//! recorder is dropped ([`Probes`]'s drop), and holds the sink weakly so neither keeps the other
//! alive. What the built-in probes attach to is the binary's, read once for the process.
//!
//! `Handler::respond` is the base's write of a request's output: one span for every update of
//! tokens, which holds them (`span.tokens()`), and one when the request ends, with nothing
//! pending. Its request's record states what the daemon holds of it: its arrival, its admission,
//! its last write before this one, its prompt's and its generated tokens.
//!
//! A change of the deployment's module loads the runtime again from the converged package
//! ([`Probes::load`]): a probe attached by the command is attached while it serves.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, OnceLock};

use arc_swap::ArcSwap;
use registry::{Budget, Closed, Runtime};
use tracing::{info, warn};
use uniserve::probe::Function;

use super::{Instrument, Stats, Window};

/// The built-in packages of the daemon's probe runtime.
const BUILTINS: &[registry::Builtin] = &[request_probes::register];

/// The most messages waiting for the probe thread: a probe slower than the requests it observes
/// drops the spans beyond, which the log counts, and never slows a response.
const QUEUE: usize = 1 << 16;

/// The probe thread's stack, in bytes: the thread compiles the deployment's module for its
/// probes (`registry::Module` through wasmtime's compiler), whose recursion outgrows a spawned
/// thread's default 2 MiB in an unoptimized build.
const STACK: usize = 32 << 20;

/// The function of the base's write of a request's output.
pub(crate) const RESPOND: &str = "Handler::respond";

/// Weak write target through which the probe thread records samples into a deployment's
/// observation store without retaining its recorder.
pub(crate) trait SampleSink: Send + Sync {
    /// Whether the owning recorder is still alive.
    fn alive(&self) -> bool;

    /// Records probe samples under the deployment's serving revision.
    fn record(&self, samples: &[proto::report::Sample]);
}

/// What the probe thread needs of one recorder's probes: where it writes, the series its probes
/// read and what they attach to, which it updates when it loads a module.
struct Target {
    /// Where the thread writes samples, held weakly: the recorder owns its probes.
    sink: Arc<dyn SampleSink>,
    stats: Stats,
    attached: ArcSwap<registry::Probes>,
}

enum Message {
    /// A closed span queued on the bounded telemetry channel.
    Close(u64, Arc<Target>, Box<Closed>),
    /// Best-effort wakeup signal notifying the probe thread to drain [`PendingControl`].
    Control,
}

/// Unbounded control queue for recorder lifecycle operations (`load` and `drop`).
///
/// Keeping `load` and `drop` outside the bounded span channel guarantees that backpressure from
/// high-rate `Close` telemetry can never silently discard a probe reload or leak a dropped
/// recorder's runtime registration.
#[derive(Default)]
struct PendingControl {
    loads: HashMap<u64, (Arc<Target>, Option<proto::config::Package>)>,
    drops: Vec<u64>,
}

impl PendingControl {
    fn queue_load(
        &mut self,
        id: u64,
        target: Arc<Target>,
        package: Option<proto::config::Package>,
    ) {
        self.loads.insert(id, (target, package));
    }

    fn queue_drop(&mut self, id: u64) {
        self.loads.remove(&id);
        self.drops.push(id);
    }

    fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

/// Shared communication channel to the background probe thread.
struct Channel {
    sender: Mutex<SyncSender<Message>>,
    control: Arc<Mutex<PendingControl>>,
}

impl Channel {
    /// Signals the probe thread to drain [`PendingControl`] if the bounded channel has room.
    ///
    /// When the bounded channel is full, the probe thread is already actively draining messages
    /// and drains [`PendingControl`] on every loop iteration, so no control operation is lost.
    fn wake(&self) {
        match service::lock(&self.sender).try_send(Message::Control) {
            Ok(()) | Err(TrySendError::Full(_)) => {}
            Err(TrySendError::Disconnected(_)) => {
                // Probe thread exited; clear pending items so Targets do not accumulate.
                let _ = service::lock(&self.control).take();
            }
        }
    }
}

/// Cumulative count of probe spans dropped because the bounded telemetry queue was full or closed.
static DROPPED_SPANS: AtomicU64 = AtomicU64::new(0);

/// The probes of one recorder: its runtime's number on the process's probe thread and what its
/// probes attached to.
pub(crate) struct Probes {
    id: u64,
    target: Arc<Target>,
}

impl Probes {
    /// The probes of `sink`, the built-in probes attached, which will write what they
    /// measure through it and read the series of `stats`. Their runtime is made by the first
    /// span or package passed to them.
    pub(crate) fn new(sink: Arc<dyn SampleSink>, stats: Stats) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);

        Self {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            target: Arc::new(Target {
                sink,
                attached: ArcSwap::from_pointee(built_in(&stats).clone()),
                stats,
            }),
        }
    }

    /// Loads the runtime again from `package`, the deployment's package that serves from now on.
    pub(crate) fn load(&self, package: Option<&proto::config::Package>) {
        let channel = channel();
        service::lock(&channel.control).queue_load(
            self.id,
            Arc::clone(&self.target),
            package.cloned(),
        );
        channel.wake();
    }

    /// Whether a probe attached to `function`: a caller records a span only then.
    pub(crate) fn attached(&self, function: &str) -> bool {
        self.target.attached.load().attached(function)
    }

    /// Hands `closed` to the probe thread, or drops it when the thread is behind by [`QUEUE`]
    /// messages.
    pub(crate) fn close(&self, closed: Closed) {
        let message = Message::Close(self.id, Arc::clone(&self.target), Box::new(closed));
        if let Err(error) = service::lock(&channel().sender).try_send(message) {
            let dropped = DROPPED_SPANS.fetch_add(1, Ordering::Relaxed) + 1;
            if dropped == 1 || dropped.is_power_of_two() && dropped >= 1024 {
                warn!(
                    dropped_spans = dropped,
                    reason = ?error,
                    "the daemon's probe thread is behind: spans are being dropped"
                );
            } else {
                tracing::debug!(
                    dropped_spans = dropped,
                    "the daemon's probe thread is behind: a span is dropped"
                );
            }
        }
    }
}

impl Drop for Probes {
    fn drop(&mut self) {
        // Only a recorder that sent something has a runtime on the thread; the others' drop
        // sends nothing and starts no thread. Recording the drop in the unbounded control queue
        // guarantees cleanup even when the bounded telemetry queue is saturated.
        if Arc::strong_count(&self.target) > 1
            && let Some(channel) = CHANNEL.get()
        {
            service::lock(&channel.control).queue_drop(self.id);
            channel.wake();
        }
    }
}

/// The probe thread's queue, once a recorder sent its first message.
static CHANNEL: OnceLock<Channel> = OnceLock::new();

/// The probe thread's channel, the thread started by the first call. A thread that could not
/// start is logged, and its queue fills and drops spans while control queues stay drained.
fn channel() -> &'static Channel {
    CHANNEL.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(QUEUE);
        let control = Arc::new(Mutex::new(PendingControl::default()));
        let thread_control = Arc::clone(&control);
        let started = std::thread::Builder::new()
            .name("probes".to_owned())
            .stack_size(STACK)
            .spawn(move || run(&receiver, &thread_control));
        if let Err(error) = started {
            warn!("the daemon's probes do not run: {error}");
        }
        Channel {
            sender: Mutex::new(sender),
            control,
        }
    })
}

/// What the built-in probes attach to among the daemon's functions: the binary's, the same for
/// every recorder, read once for the process.
fn built_in(stats: &Stats) -> &'static registry::Probes {
    static BUILT_IN: OnceLock<registry::Probes> = OnceLock::new();
    BUILT_IN.get_or_init(|| {
        loaded(None, stats)
            .map(|runtime| runtime.probes().clone())
            .unwrap_or_default()
    })
}

/// One recorder's runtime on the probe thread, beside what it writes to.
struct Held {
    target: Arc<Target>,
    runtime: Option<Runtime>,
}

/// Records all metric samples collected by `entry`'s runtime into its sink.
fn flush_samples(entry: &mut Held) {
    if let Some(runtime) = entry.runtime.as_mut() {
        let samples: Vec<proto::report::Sample> = runtime
            .take()
            .into_iter()
            .map(|sample| proto::report::Sample {
                kind: sample.kind as u32,
                name: sample.name,
                labels: sample.labels.into_iter().collect(),
                value: sample.value,
            })
            .collect();
        if !samples.is_empty() {
            entry.target.sink.record(&samples);
        }
    }
}

/// A recorder's runtime, made over the built-in probes by its first message.
fn held_of(held: &mut HashMap<u64, Held>, id: u64, target: Arc<Target>) -> &mut Held {
    held.entry(id).or_insert_with(|| Held {
        runtime: loaded(None, &target.stats),
        target,
    })
}

/// Drains pending `load` and `drop` lifecycle commands into `held`.
fn drain_control(held: &mut HashMap<u64, Held>, control: &Mutex<PendingControl>) {
    let PendingControl { loads, drops } = service::lock(control).take();
    for (id, (target, package)) in loads {
        if !target.sink.alive() {
            continue;
        }
        let entry = held_of(held, id, target);
        if let Some(loaded) = loaded(package.as_ref(), &entry.target.stats) {
            entry
                .target
                .attached
                .store(Arc::new(loaded.probes().clone()));
            info!(
                probes = ?loaded.probes().probes(),
                functions = ?loaded.probes().functions().collect::<Vec<_>>(),
                "the daemon's probes are attached"
            );
            entry.runtime = Some(loaded);
        }
        flush_samples(entry);
    }
    if !drops.is_empty() {
        for id in drops {
            held.remove(&id);
        }
        held.retain(|_, entry| entry.target.sink.alive());
    }
}

/// The probe thread: closes each recorder's spans, loads a recorder's runtime again when its
/// package changes, and writes what the probes wrote as that recorder's time series.
fn run(receiver: &Receiver<Message>, control: &Mutex<PendingControl>) {
    let mut held: HashMap<u64, Held> = HashMap::new();

    while let Ok(message) = receiver.recv() {
        drain_control(&mut held, control);
        match message {
            Message::Control => continue,
            Message::Close(id, target, closed) => {
                // Skip spans queued before the recorder dropped so a dead recorder is never
                // resurrected into `held`.
                if !target.sink.alive() {
                    continue;
                }
                let entry = held_of(&mut held, id, target);
                if let Some(runtime) = entry.runtime.as_mut()
                    && let Err(error) = runtime.close(*closed)
                {
                    warn!("a probe failed on a span: {error}");
                }
                flush_samples(entry);
            }
        }
        drain_control(&mut held, control);
    }
    drain_control(&mut held, control);
}

/// The runtime of the built-in probes and of `package`'s module, which the base builds, reading
/// the series of `stats`; `None`, logged, when the module does not build or a probe does not
/// attach.
fn loaded(package: Option<&proto::config::Package>, stats: &Stats) -> Option<Runtime> {
    let module = match package {
        None => None,
        Some(package) => {
            let built = crate::package::copy::module(package)
                .inspect_err(|error| warn!("the deployment's probes do not load: {error}"))
                .ok()?;
            Some(built)
        }
    };
    let functions = functions();
    let series = || Box::new(StoreSeries(stats.clone())) as Box<dyn registry::Series>;

    Runtime::new(
        BUILTINS,
        module.as_ref(),
        &functions,
        series,
        Budget::DAEMON,
    )
    .inspect_err(|error| warn!("the daemon's probes do not attach: {error}"))
    .ok()
}

/// Every function the daemon knows: the functions of the interfaces it calls.
fn functions() -> Vec<Function> {
    use uniserve::controller::Controller;
    use uniserve::handler::{Handler, Processor};

    registry::interface_functions::<dyn Handler>()
        .chain(registry::interface_functions::<dyn Processor>())
        .chain(registry::interface_functions::<dyn Controller>())
        .collect()
}

/// The observation store's time series, as a probe reads them.
struct StoreSeries(Stats);

impl registry::Series for StoreSeries {
    fn quantile(&self, name: &str, window: std::time::Duration, quantile: f64) -> f64 {
        self.0
            .series(name)
            .window(window)
            .quantile(quantile)
            .unwrap_or(f64::NAN)
    }

    fn rate(&self, name: &str, window: std::time::Duration) -> f64 {
        self.0
            .series(name)
            .window(window)
            .rate()
            .unwrap_or(f64::NAN)
    }
}

/// How one window of a probe's metric reads in a line: a histogram's median, 99th percentile
/// and count, a counter's increase, a gauge's reading; `None` for a window of no value.
fn reading(window: &Window) -> Option<String> {
    let short = |value: f64| match value.abs() {
        value if value != 0.0 && value < 1e-3 => format!("{:.1}us", value * 1e6),
        value if value != 0.0 && value < 1.0 => format!("{:.2}ms", value * 1e3),
        _ => format!("{value:.3}"),
    };
    match window.instrument()? {
        Instrument::Histogram => Some(format!(
            "p50 {} p99 {} n {}",
            short(window.p50()?),
            short(window.p99()?),
            window.count()?
        )),
        Instrument::Counter => Some(format!("+{}", window.sum()?)),
        Instrument::Gauge => Some(format!("{}", window.last()?)),
    }
}

/// The command's line of the probes' metrics `names` over the last `span`: each metric that
/// holds a value in it, `name reading`, joined by ` | `; `None` when none does.
pub(crate) fn line(stats: &Stats, names: &[String], span: std::time::Duration) -> Option<String> {
    let readings: Vec<String> = names
        .iter()
        .filter_map(|name| {
            let window = stats.series(name).window(span);
            Some(format!("{name} {}", reading(&window)?))
        })
        .collect();
    (!readings.is_empty()).then(|| readings.join(" | "))
}

/// An update's comparison of the probes' metrics `names` on either side of its switch at
/// `switched` (nanoseconds since the UNIX epoch), over the `span` before now: one line per
/// metric, its reading before and after side by side.
pub(crate) fn comparison(
    stats: &Stats,
    names: &[String],
    switched: i64,
    span: std::time::Duration,
) -> Vec<String> {
    names
        .iter()
        .filter_map(|name| {
            let (before, after) = stats.series(name).window(span).split(switched);
            let (before, after) = (reading(&before), reading(&after));
            if before.is_none() && after.is_none() {
                return None;
            }
            let none = || "-".to_owned();
            Some(format!(
                "{name}: before {} | after {}",
                before.unwrap_or_else(none),
                after.unwrap_or_else(none)
            ))
        })
        .collect()
}

/// The time series of the metrics `names` over the last `last`, as `uniserve stats` prints
/// them: for each metric and each of its label sets that holds a value in that span, a heading
/// line, `name{labels}: reading` over the whole span, and one line per interval of `every`
/// (aligned to the UNIX epoch, oldest first), `  HH:MM:SS reading`, the interval's start in UTC
/// and `-` for an interval of no value. A metric the store holds no value of in the span gives
/// one line, `name: -`.
pub(crate) fn series(
    stats: &Stats,
    names: &[String],
    last: std::time::Duration,
    every: std::time::Duration,
) -> Vec<String> {
    let mut lines = Vec::new();
    for name in names {
        let windows = stats.series(name).each(last);
        let mut any = false;
        for (labels, window) in &windows {
            let Some(whole) = reading(window) else {
                continue;
            };
            any = true;
            lines.push(format!("{name}{labels}: {whole}"));
            for (start, interval) in window.intervals(every) {
                let at = start.div_euclid(1_000_000_000).rem_euclid(86_400);
                let reading = reading(&interval).unwrap_or_else(|| "-".to_owned());
                lines.push(format!(
                    "  {:02}:{:02}:{:02} {reading}",
                    at / 3_600,
                    at % 3_600 / 60,
                    at % 60
                ));
            }
        }
        if !any {
            lines.push(format!("{name}: -"));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use crate::observation::{Retention, Store, System};

    struct TestSink {
        alive: Arc<AtomicBool>,
    }

    impl SampleSink for TestSink {
        fn alive(&self) -> bool {
            self.alive.load(Ordering::Acquire)
        }

        fn record(&self, _samples: &[proto::report::Sample]) {}
    }

    fn make_target(alive: Arc<AtomicBool>) -> Arc<Target> {
        let store = Store::new(Arc::new(System), Retention::default()).unwrap();
        Arc::new(Target {
            sink: Arc::new(TestSink { alive }),
            stats: store.stats(),
            attached: ArcSwap::from_pointee(registry::Probes::default()),
        })
    }

    fn dummy_closed() -> Closed {
        let function = functions().into_iter().next().unwrap();
        Closed::new(function, 0, 0, 0)
    }

    #[test]
    fn control_queue_coalesces_loads_and_cancels_load_on_drop() {
        let alive = Arc::new(AtomicBool::new(true));
        let target = make_target(Arc::clone(&alive));
        let mut control = PendingControl::default();

        control.queue_load(7, Arc::clone(&target), None);
        control.queue_load(7, Arc::clone(&target), None);
        assert_eq!(control.loads.len(), 1);

        control.queue_drop(7);
        assert!(control.loads.is_empty());
        assert_eq!(control.drops, vec![7]);
    }

    #[test]
    fn drop_under_saturated_telemetry_queue_reclaims_held_and_ignores_late_close() {
        let alive = Arc::new(AtomicBool::new(true));
        let target = make_target(Arc::clone(&alive));
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let control = Arc::new(Mutex::new(PendingControl::default()));

        let mut held = HashMap::new();
        held.insert(
            42,
            Held {
                target: Arc::clone(&target),
                runtime: None,
            },
        );

        // Fill the bounded telemetry channel so `try_send(Message::Control)` returns Full.
        sender
            .try_send(Message::Close(
                42,
                Arc::clone(&target),
                Box::new(dummy_closed()),
            ))
            .unwrap();
        assert!(matches!(
            sender.try_send(Message::Control),
            Err(TrySendError::Full(_))
        ));

        // Recorder drops while telemetry queue is saturated.
        alive.store(false, Ordering::Release);
        service::lock(&control).queue_drop(42);

        // First drain removes 42 even though Message::Control never fit into the channel.
        drain_control(&mut held, &control);
        assert!(!held.contains_key(&42));

        // Draining the already-queued Close for dead recorder 42 must not resurrect it.
        let queued = receiver.recv().unwrap();
        if let Message::Close(id, queued_target, _) = queued
            && queued_target.sink.alive()
        {
            held_of(&mut held, id, queued_target);
        }
        assert!(!held.contains_key(&42));
    }
}
