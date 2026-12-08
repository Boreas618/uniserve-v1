//! The engine's probes: the probes of the step loop and of the model's
//! execution, which run in the engine process.
//!
//! The process holds one probe runtime ([`registry::Runtime`]) on a thread of its own: the
//! built-in step probes (`step-probes`) of the serving generation's built-in packages
//! (`proto::config::EngineConfig::builtins`) and the probes of its deployment's module, attached
//! to the functions the engine calls and launches. A call of an attached function is recorded where
//! it returns as a [`Closed`] and passed to that thread, so no step and no response waits for a
//! probe: a request's span on a lane that takes every one ([`close_request`], [`close_sync`]), a
//! span of the step loop on a bounded lane that drops, counted, what a thread behind the loop
//! cannot hold ([`close`]). The metrics the probes wrote leave with the next statistics of a
//! scheduler (`crate::stats::take`), which the daemon keeps as the deployment's time series.
//!
//! The functions the engine knows, and how each is observed:
//!
//! - `Schedule::pick` and the rest of the interfaces' functions the loop calls: the scheduler
//!   reads the clock around the call (`Schedule::pick` around the step's decision, `Runner::run`
//!   from a batch's submission to its output);
//! - a kernel, `kernel::<operator>`: the graphs of a generation whose package's probes attach to
//!   it are captured with the `range_marker` operator's stamp at either side of every launch of
//!   the operator, which writes the device's timer into pinned host memory
//!   (`profiling::markers`); a span holds the device's times, converted to the host's clock;
//! - a function of the deployment's module, by its demangled symbol: the rank's instance runs a
//!   copy of the module in which the function calls the base at its entry and exit
//!   (`registry::Module::probed`), and the base launches a stamp there, which a capture of
//!   `forward` records with the graph.
//!
//! Which device functions a generation's graphs carry stamps for is a function of its built-in
//! packages and its package alone ([`device`]): a generation of other packages captures every
//! graph again, and one whose packages attach no probe to a device function captures the graphs
//! with no stamp.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender, TrySendError};
use hlse::probe::Function;
use proto::config::Package;
use registry::{Budget, Closed, Module, Probes, Runtime, Sample};
use service::lock;

use crate::stats::Dropped;

/// The most step spans waiting for the probe thread: a probe slower than the calls it observes
/// drops the step spans beyond, counted ([`crate::stats::SPANS_DROPPED`]), and never slows the
/// loop.
const QUEUE: usize = 1 << 16;

/// Bounded capacity of the request lane so a stalled probe thread cannot grow memory unboundedly.
const REQUEST_QUEUE: usize = 1 << 16;

/// Maximum time an HTTP response waits for `close_sync` before returning empty samples rather
/// than hanging the request indefinitely.
const CLOSE_SYNC_TIMEOUT: Duration = Duration::from_secs(5);

/// Maximum cached `(builtins, package) -> device probe points` entries.
const MAX_DEVICE_CACHE: usize = 64;

/// Coalesced background loader slot: `start()` and `serve()` enqueue the latest
/// `(builtins, package)` pair here without running WASM compilation on the probe thread, so
/// `close_sync` is never head-of-line blocked behind module builds.
struct LoadSlot {
    pending: Mutex<Option<(Package, Option<Package>)>>,
    ready: Condvar,
}

impl LoadSlot {
    fn new() -> Self {
        Self {
            pending: Mutex::new(None),
            ready: Condvar::new(),
        }
    }

    fn enqueue(&self, builtins: Package, package: Option<Package>) {
        *lock(&self.pending) = Some((builtins, package));
        self.ready.notify_one();
    }

    fn take(&self) -> (Package, Option<Package>) {
        let mut guard = lock(&self.pending);
        loop {
            if let Some(pair) = guard.take() {
                return pair;
            }
            guard = self
                .ready
                .wait(guard)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// The process's probe runtime: the thread's two lanes, background loader, and attached probes.
struct Probing {
    lanes: Lanes,
    attached: Arc<ArcSwap<Probes>>,
    loader: Arc<LoadSlot>,
}

/// The sending sides of the probe thread's lanes.
struct Lanes {
    requests: Sender<Message>,
    steps: Sender<Box<Closed>>,
    /// Where the spans the lanes drop are counted.
    dropped: &'static Dropped,
}

/// The receiving sides of the probe thread's lanes ([`run`]).
struct Received {
    requests: Receiver<Message>,
    steps: Receiver<Box<Closed>>,
    /// Where the spans no runtime observed are counted.
    dropped: &'static Dropped,
}

/// The lane a span came on, and what its samples are written as: a request's samples reach the
/// daemon whatever the step loop wrote ([`crate::stats::write_requests`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lane {
    Requests,
    Steps,
}

enum Message {
    /// Replaces the probe thread's runtime with one already built off-thread so WASM compilation
    /// never head-of-line blocks `CloseSync`.
    Install(Box<Runtime>),
    /// A request's span, which no response waits for.
    Close(Box<Closed>),
    /// A request's span whose samples the caller waits for: they leave with its response, so the
    /// daemon records them before the client reads the response's end.
    CloseSync(Box<Closed>, std::sync::mpsc::SyncSender<Vec<Sample>>),
}

static PROBING: OnceLock<Probing> = OnceLock::new();

/// Starts the process's probe runtime over the first generation's built-in packages `builtins`
/// and deployment's package `package`: the built-in probes at once (loaded a single time and
/// handed directly to the probe thread), and the deployment module's off-thread once it builds.
pub(crate) fn start(builtins: &Package, package: Option<&Package>) {
    let mut initialized_here = false;
    let probing = PROBING.get_or_init(|| {
        initialized_here = true;
        let (lanes, received) = Lanes::new(QUEUE, &crate::stats::SPANS_DROPPED);
        let initial = loaded(builtins, None);
        let initial_attached = initial
            .as_ref()
            .map(|runtime| runtime.probes().clone())
            .unwrap_or_default();
        let attached = Arc::new(ArcSwap::from_pointee(initial_attached));
        let published = Arc::clone(&attached);
        if let Err(error) = std::thread::Builder::new()
            .name("probes".to_owned())
            .spawn(move || {
                run(initial, &received, &published, |lane, samples| match lane {
                    Lane::Requests => crate::stats::write_requests(samples),
                    Lane::Steps => crate::stats::write(samples),
                });
            })
        {
            tracing::warn!(%error, "failed to spawn probes thread");
        }

        let loader = Arc::new(LoadSlot::new());
        let loader_slot = Arc::clone(&loader);
        let install_tx = lanes.requests.clone();
        if let Err(error) = std::thread::Builder::new()
            .name("probes-loader".to_owned())
            .spawn(move || {
                loop {
                    let (builtins, package) = loader_slot.take();
                    if let Some(runtime) = loaded(&builtins, package.as_ref())
                        && install_tx
                            .send(Message::Install(Box::new(runtime)))
                            .is_err()
                    {
                        return;
                    }
                }
            })
        {
            tracing::warn!(%error, "failed to spawn probes-loader thread");
        }

        Probing {
            lanes,
            attached,
            loader,
        }
    });
    // When `start` just initialized with `builtins` alone and `package` is `None`, the built-in
    // runtime is already installed on the probe thread; avoid compiling it a second time.
    if !initialized_here || package.is_some() {
        probing.loader.enqueue(builtins.clone(), package.cloned());
    }
}

/// Loads the runtime again from `builtins` and `package`, the built-in packages and the package
/// of the generation that serves from now on.
pub(crate) fn serve(builtins: &Package, package: Option<&Package>) {
    if let Some(probing) = PROBING.get() {
        probing.loader.enqueue(builtins.clone(), package.cloned());
    }
}

impl Lanes {
    /// The lanes, a step lane of `capacity` spans, and the receiving sides the probe thread
    /// reads ([`run`]); the spans dropped are counted in `dropped`.
    fn new(capacity: usize, dropped: &'static Dropped) -> (Self, Received) {
        let (requests, requests_received) = crossbeam_channel::bounded(REQUEST_QUEUE);
        let (steps, steps_received) = crossbeam_channel::bounded(capacity);
        let lanes = Self {
            requests,
            steps,
            dropped,
        };
        let received = Received {
            requests: requests_received,
            steps: steps_received,
            dropped,
        };
        (lanes, received)
    }

    #[cfg(test)]
    fn install(&self, runtime: Runtime) {
        let _ = self.requests.send(Message::Install(Box::new(runtime)));
    }

    /// Hands a step span to the thread, or counts it dropped when the thread is behind by the
    /// step lane's capacity.
    fn close(&self, closed: Closed) {
        if let Err(TrySendError::Full(_)) = self.steps.try_send(Box::new(closed)) {
            self.dropped.add(1);
        }
    }

    /// Hands a request's span to the thread; drops and counts if the bounded queue is full.
    fn close_request(&self, closed: Closed) {
        if let Err(TrySendError::Full(_)) = self.requests.try_send(Message::Close(Box::new(closed)))
        {
            self.dropped.add(1);
        }
    }

    /// Closes a request's span on the thread and waits up to [`CLOSE_SYNC_TIMEOUT`] for the
    /// samples it produced.
    fn close_sync(&self, closed: Closed) -> Vec<Sample> {
        let (reply, replied) = std::sync::mpsc::sync_channel(1);
        if self
            .requests
            .try_send(Message::CloseSync(Box::new(closed), reply))
            .is_err()
        {
            self.dropped.add(1);
            return Vec::new();
        }
        match replied.recv_timeout(CLOSE_SYNC_TIMEOUT) {
            Ok(samples) => samples,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                tracing::warn!(
                    timeout_ms = CLOSE_SYNC_TIMEOUT.as_millis() as u64,
                    "timed out waiting for probe close_sync"
                );
                Vec::new()
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Vec::new(),
        }
    }
}

/// Whether a probe of the serving runtime attached to `function`: a caller records a span only
/// then.
pub(crate) fn attached(function: &str) -> bool {
    PROBING
        .get()
        .is_some_and(|probing| probing.attached.load().attached(function))
}

/// Hands `closed`, a span of the step loop, to the probe thread, or drops it, counted, when the
/// thread is behind by [`QUEUE`] step spans.
pub(crate) fn close(closed: Closed) {
    if let Some(probing) = PROBING.get() {
        probing.lanes.close(closed);
    }
}

/// Hands `closed`, a request's span (`Handler::respond`), to the probe thread, which observes
/// every one; the caller does not wait for it. Its samples leave with the next report.
pub(crate) fn close_request(closed: Closed) {
    if let Some(probing) = PROBING.get() {
        probing.lanes.close_request(closed);
    }
}

/// Closes `closed`, a request's span, on the probe thread and returns the samples it produced,
/// after every request span handed before it.
///
/// A request's last span (its end, which `request_success_total` and the request latencies
/// observe) closes so: its samples leave with the response, so the daemon records them before
/// the client reads the response's end. Empty while the probe runtime has not started (a unit
/// test of a handler).
pub(crate) fn close_sync(closed: Closed) -> Vec<Sample> {
    PROBING
        .get()
        .map_or_else(Vec::new, |probing| probing.lanes.close_sync(closed))
}

/// The probe thread: closes the spans of the lanes `received`, loads the runtime again when the
/// serving generation's packages change (storing what its probes attach to in `attached`), and
/// hands what the probes wrote to `publish`, with the lane of the span that wrote it. It takes the
/// request lane before the step lane, and ends once both lanes' senders are gone.
///
/// It holds no runtime until the first [`Message::Load`], which [`start`] sends before any span:
/// a span closed before a runtime loaded is observed by none and counted dropped.
fn run(
    mut runtime: Option<Runtime>,
    received: &Received,
    attached: &ArcSwap<Probes>,
    mut publish: impl FnMut(Lane, Vec<Sample>),
) {
    // Hands `closed` to the runtime's probes and returns what they wrote; a span no runtime
    // observes yet is counted dropped.
    let close = |runtime: Option<&mut Runtime>, closed: Closed| {
        let Some(runtime) = runtime else {
            received.dropped.add(1);
            return Vec::new();
        };
        if let Err(error) = runtime.close(closed) {
            tracing::warn!("a probe failed on a span: {error}");
        }
        runtime.take()
    };

    loop {
        match next(&received.requests, &received.steps) {
            Next::Span(closed) => publish(Lane::Steps, close(runtime.as_mut(), *closed)),
            Next::Message(Message::Close(closed)) => {
                publish(Lane::Requests, close(runtime.as_mut(), *closed));
            }
            // The reply holds exactly what `closed` produced: every earlier span's samples were
            // published as it closed.
            Next::Message(Message::CloseSync(closed, reply)) => {
                let _ = reply.send(close(runtime.as_mut(), *closed));
            }
            Next::Message(Message::Install(loaded)) => {
                attached.store(Arc::new(loaded.probes().clone()));
                tracing::info!(
                    probes = ?loaded.probes().probes(),
                    functions = ?loaded.probes().functions().collect::<Vec<_>>(),
                    "the engine's probes are attached"
                );
                runtime = Some(*loaded);
            }
            Next::Ended => return,
        }
    }
}

/// What the probe thread takes next.
enum Next {
    Message(Message),
    Span(Box<Closed>),
    /// Both lanes' senders are gone and nothing is left on them.
    Ended,
}

/// The next message of the request lane, which goes first, else the next of either lane as it
/// arrives. A lane whose senders are gone yields what it still holds, then the other lane alone.
fn next(requests: &Receiver<Message>, steps: &Receiver<Box<Closed>>) -> Next {
    if let Ok(message) = requests.try_recv() {
        return Next::Message(message);
    }
    crossbeam_channel::select! {
        recv(requests) -> message => match message {
            Ok(message) => Next::Message(message),
            Err(_) => steps.recv().map_or(Next::Ended, Next::Span),
        },
        recv(steps) -> closed => match closed {
            Ok(closed) => Next::Span(closed),
            Err(_) => requests.recv().map_or(Next::Ended, Next::Message),
        },
    }
}

/// The runtime of the probes of the built-in packages `builtins` and of `package`'s module, the
/// built-in probes alone for no package. A failure stays with what failed: a deployment module
/// that does not build or load leaves the built-in probes attached alone, and a probe that fails
/// attaching attaches to nothing ([`registry::Probes::attach`]); `None`, logged, only when the
/// built-in packages' module does not load.
fn loaded(builtins: &Package, package: Option<&Package>) -> Option<Runtime> {
    let builtins = crate::modules::module(builtins)
        .inspect_err(|error| tracing::warn!("the built-in probes do not load: {error}"))
        .ok()?;
    let deployment = package.and_then(|package| {
        crate::modules::module(package)
            .inspect_err(|error| {
                tracing::warn!(
                    "the deployment's probes do not load; the built-in probes attach alone: \
                     {error}"
                );
            })
            .ok()
            .map(|module| (package, module))
    });

    let Some((package, module)) = deployment else {
        return runtime(&builtins, None);
    };
    runtime(&builtins, Some((package, &module))).or_else(|| {
        tracing::warn!("the built-in probes attach without the deployment's");
        runtime(&builtins, None)
    })
}

/// The runtime of the probes of the built-in packages' module `builtins` and of the deployment's
/// module `deployment` (its package and its module), attached to every function the engine
/// knows of them ([`functions`]); `None`, logged, when the modules do not load.
fn runtime(builtins: &Module, deployment: Option<(&Package, &Module)>) -> Option<Runtime> {
    let functions = functions(builtins, deployment);
    Runtime::new(
        builtins,
        deployment.map(|(_, module)| module),
        &functions,
        Arc::clone(crate::stats::store()) as Arc<dyn registry::Series>,
        crate::stats::egress(),
        Budget::MODEL,
    )
    .inspect_err(|error| tracing::warn!("the engine's probes do not load: {error}"))
    .ok()
}

/// The function of a cached block's event (`kv.block_event`): a scheduler closes one span of it
/// per change of a block it publishes (offered, stored on the device, removed, settled) and one
/// per pass that changed any (`flush`), each span's record the JSON the KV event probes read
/// (`packages/protocols/kv-events`).
pub(crate) const BLOCK_EVENT: &str = "kv.block_event";

/// The functions of the host/package interfaces that the engine observes directly by clock, and
/// the base's own events.
fn interface_functions() -> Vec<Function> {
    use hlse::handler::Handler;
    use hlse::register::Architecture;
    use hlse::runner::Runner;
    use hlse::schedule::Schedule;

    registry::interface_functions::<dyn Schedule>()
        .chain(registry::interface_functions::<dyn Runner>())
        .chain(registry::interface_functions::<dyn Architecture>())
        .chain(registry::interface_functions::<dyn Handler>())
        .chain(std::iter::once(Function::new(BLOCK_EVENT, false)))
        .collect()
}

/// Every function the engine knows: the functions of the interfaces the loop calls, every
/// operator's kernel, the functions of the built-in packages' module `builtins` (built-in
/// models), and the functions of the deployment's module `deployment` (its package and its
/// module).
fn functions(builtins: &Module, deployment: Option<(&Package, &Module)>) -> Vec<Function> {
    let mut functions = interface_functions();
    let mut seen: BTreeSet<String> = functions
        .iter()
        .map(|function| function.name().to_owned())
        .collect();

    for name in builtins.functions().unwrap_or_default() {
        if seen.insert(name.clone()) {
            functions.push(Function::new(name, false));
        }
    }

    let mut operators: BTreeSet<String> = builtins
        .registrations(Budget::MODEL)
        .map(|table| {
            table
                .all("Kernel")
                .map(|(path, _)| operator(path).to_owned())
                .collect()
        })
        .unwrap_or_default();
    if let Some((package, module)) = deployment {
        let kernels = crate::modules::kernels(Some(package)).unwrap_or_default();
        operators.extend(kernels.iter().map(|path| operator(path).to_owned()));
        for name in module.functions().unwrap_or_default() {
            if seen.insert(name.clone()) {
                functions.push(Function::new(name, false));
            }
        }
    }
    functions.extend(operators.iter().map(|name| registry::kernel_function(name)));
    functions
}

/// The operator a kernel's path belongs to: its first segment.
fn operator(path: &str) -> &str {
    path.split('/').next().unwrap_or(path)
}

/// Bounded cache of `(builtins, package) -> device probe points` that computes misses outside
/// the mutex so concurrent callers never block on WASM loading under a global lock.
#[derive(Default)]
struct DevicePointsCache {
    entries: HashMap<(Package, Option<Package>), Arc<BTreeSet<String>>>,
    order: VecDeque<(Package, Option<Package>)>,
}

impl DevicePointsCache {
    fn insert(&mut self, key: (Package, Option<Package>), value: Arc<BTreeSet<String>>) {
        if self.entries.contains_key(&key) {
            return;
        }
        while self.entries.len() >= MAX_DEVICE_CACHE {
            if let Some(oldest) = self.order.pop_front() {
                self.entries.remove(&oldest);
            } else {
                break;
            }
        }
        self.order.push_back(key.clone());
        self.entries.insert(key, value);
    }
}

/// The device functions the probes of the built-in packages `builtins` and of `package` attach
/// to: the kernels, the built-in module's functions, and the deployment module's functions whose
/// calls inside `forward` a generation of those packages captures with stamps. Empty when their
/// probes attach to none.
pub(crate) fn device(builtins: &Package, package: Option<&Package>) -> Arc<BTreeSet<String>> {
    static DEVICE: OnceLock<Mutex<DevicePointsCache>> = OnceLock::new();

    let key = (builtins.clone(), package.cloned());
    let cache = DEVICE.get_or_init(Mutex::default);
    if let Some(points) = lock(cache).entries.get(&key).cloned() {
        return points;
    }

    // Build outside the lock so concurrent callers do not stall behind WASM compilation.
    let computed = Arc::new(
        loaded(builtins, package)
            .map(|runtime| points(&runtime))
            .unwrap_or_default(),
    );
    let mut known = lock(cache);
    if let Some(existing) = known.entries.get(&key).cloned() {
        return existing;
    }
    known.insert(key, Arc::clone(&computed));
    computed
}

/// The functions `runtime`'s probes attach to that no interface the loop calls by clock holds:
/// the device functions a capture stamps.
fn points(runtime: &Runtime) -> BTreeSet<String> {
    let interfaces: BTreeSet<String> = interface_functions()
        .into_iter()
        .map(|function| function.name().to_owned())
        .collect();
    runtime
        .probes()
        .functions()
        .filter(|function| !interfaces.contains(*function))
        .map(str::to_owned)
        .collect()
}

/// The functions of the deployment's module or of the built-in packages' module that the probes
/// of `builtins` and `package` attach to, in the order a probed copy numbers them: what a rank's
/// instance runs bracketed.
pub(crate) fn module_functions(builtins: &Package, package: Option<&Package>) -> Vec<String> {
    let kernel_prefix = registry::kernel_function("");
    device(builtins, package)
        .iter()
        .filter(|function| !function.starts_with(kernel_prefix.name()))
        .cloned()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_probes_attach_to_handler_respond_without_device_stamps() {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let rt = runtime(builtins, None).expect("built-in probe runtime loads");
        assert!(
            rt.probes().attached("Handler::respond"),
            "request-probes must attach to Handler::respond"
        );
        assert!(
            rt.probes().attached("Runner::run"),
            "step-probes must attach to Runner::run"
        );
        assert!(
            points(&rt).is_empty(),
            "built-in probes must not stamp device graphs"
        );
    }

    #[test]
    fn builtin_model_functions_are_discoverable() {
        let builtins = registry::tree_builtins().expect("the built-in packages build");
        let names = builtins.functions().expect("builtins lists its functions");
        assert!(
            !names.is_empty(),
            "hlse-builtins should expose named model functions"
        );

        let known: BTreeSet<String> = functions(builtins, None)
            .into_iter()
            .map(|function| function.name().to_owned())
            .collect();
        let target = &names[0];
        assert!(
            known.contains(target),
            "the functions the engine knows must include built-in module function {target:?}"
        );
    }

    /// A `Handler::respond` span of a request: its tokens `tokens`, of which it generated
    /// `generated` so far, at `end` (nanoseconds since the UNIX epoch).
    fn respond(end: u64, tokens: Vec<u32>, generated: u32, pending: u32) -> Closed {
        let mut closed = Closed::new(Function::new("Handler::respond", false), end, end, 0);
        closed.request = Some(7);
        closed.records = vec![registry::Record {
            id: 7,
            arrived_at: 1_000_000,
            admitted_at: 2_000_000,
            emitted_at: end.saturating_sub(1_000_000),
            prompt: 16,
            generated,
            pending,
            ..registry::Record::default()
        }];
        closed.tokens = tokens;
        closed
    }

    /// While the step loop's spans overflow the probe thread's step lane, each of a request's
    /// spans is still observed exactly once: its first tokens give one time to first token, its
    /// next ones one inter-token latency, its end one success; and every step span beyond the
    /// lane is counted dropped.
    #[test]
    fn a_request_s_spans_are_observed_once_while_step_spans_overflow() {
        static DROPPED: Dropped = Dropped::new("dropped_total", "spans were dropped");
        let (lanes, received) = Lanes::new(2, &DROPPED);
        let built = loaded(&testkit::builtins::package(), None)
            .expect("built-in probe runtime loads for test");
        lanes.install(built);

        // The thread is behind: five step spans arrive at a lane of two.
        for step in 0..5 {
            let function = Function::new("Model::forward", false);
            lanes.close(Closed::new(function, step, step, step));
        }
        lanes.close_request(respond(10_000_000, vec![11], 1, 1));
        lanes.close_request(respond(12_000_000, vec![12], 2, 1));
        lanes.close_request(respond(13_000_000, Vec::new(), 2, 0));
        drop(lanes);

        let attached = ArcSwap::from_pointee(Probes::default());
        let mut published = Vec::new();
        run(None, &received, &attached, |lane, samples| {
            assert!(
                samples.is_empty() || lane == Lane::Requests,
                "only the request spans write here: {samples:?}"
            );
            published.extend(samples);
        });

        let count = |name: &str| {
            published
                .iter()
                .filter(|sample| sample.name == name)
                .count()
        };
        assert_eq!(count("time_to_first_token_seconds"), 1, "{published:?}");
        assert_eq!(count("inter_token_latency_seconds"), 1, "{published:?}");
        assert_eq!(count("request_success_total"), 1, "{published:?}");
        let dropped = DROPPED
            .sample()
            .expect("the dropped step spans are counted");
        assert_eq!(dropped.value, 3.0);
    }
}
