//! The engine's probes (`specs/design.md` §9): the probes of the step loop and of the model's
//! execution, which run in the engine process.
//!
//! The process holds one probe runtime ([`registry::Runtime`]) on a thread of its own: the
//! built-in step probes (`step-probes`) and the probes of the deployment's module, attached to
//! the functions the engine calls and launches. A call of an attached function is recorded where
//! it returns as a [`Closed`] and passed to that thread ([`close`]), so no step waits for a probe;
//! the metrics the probes wrote leave with the next statistics of a scheduler ([`take`]), which
//! the daemon keeps as the deployment's time series.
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
//! Which device functions a generation's graphs carry stamps for is a function of its package
//! alone ([`device`]): a generation of another package captures every graph again, and one
//! whose package attaches no probe to a device function captures the graphs with no stamp.

use std::collections::BTreeSet;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use arc_swap::ArcSwap;
use proto::config::Package;
use registry::{Budget, Closed, Probes, Runtime, Sample, Unread};
use service::lock;
use uniserve::probe::Function;

/// The built-in packages of the engine's probe runtime.
const BUILTINS: &[registry::Builtin] = &[step_probes::register];

/// The most spans waiting for the probe thread: a probe slower than the calls it observes drops
/// the spans beyond, counted in the log, and never slows the loop.
const QUEUE: usize = 1 << 16;

/// The process's probe runtime: the thread's queue, what its probes attached to, and the
/// metrics they wrote.
struct Probing {
    sender: Mutex<std::sync::mpsc::SyncSender<Message>>,
    attached: ArcSwap<Probes>,
    samples: Mutex<Vec<Sample>>,
}

enum Message {
    /// The deployment's package changed: the runtime is loaded again from it.
    Load(Option<Package>),
    Close(Box<Closed>),
}

static PROBING: OnceLock<Probing> = OnceLock::new();

/// Starts the process's probe runtime over the deployment's package `package`: the built-in
/// probes at once, and the module's once it is built, on the probe thread.
pub(crate) fn start(package: Option<&Package>) {
    let probing = PROBING.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(QUEUE);
        let attached = builtin().map(|runtime| runtime.probes().clone());
        std::thread::Builder::new()
            .name("probes".to_owned())
            .spawn(move || run(&receiver))
            .ok();
        Probing {
            sender: Mutex::new(sender),
            attached: ArcSwap::from_pointee(attached.unwrap_or_default()),
            samples: Mutex::new(Vec::new()),
        }
    });
    load(probing, package);
}

/// Loads the runtime again from `package`, the package of the generation that serves from now
/// on.
pub(crate) fn serve(package: Option<&Package>) {
    if let Some(probing) = PROBING.get() {
        load(probing, package);
    }
}

fn load(probing: &Probing, package: Option<&Package>) {
    let _ = lock(&probing.sender).try_send(Message::Load(package.cloned()));
}

/// Whether a probe of the serving runtime attached to `function`: a caller records a span only
/// then.
pub(crate) fn attached(function: &str) -> bool {
    PROBING
        .get()
        .is_some_and(|probing| probing.attached.load().attached(function))
}

/// Hands `closed` to the probe thread, or drops it when the thread is behind by [`QUEUE`] spans.
pub(crate) fn close(closed: Closed) {
    if let Some(probing) = PROBING.get()
        && lock(&probing.sender)
            .try_send(Message::Close(Box::new(closed)))
            .is_err()
    {
        tracing::debug!("the probe thread is behind: a span is dropped");
    }
}

/// Closes the span of `Model::forward` over `batch`, a shadow batch an update pairs, which the
/// step began computing at `start`: what the candidate chose, with a reference span of the same
/// call computed by the other side (`specs/design.md` §9) — the code that serves while the update
/// prepares, the kept code while it is on trial.
pub(crate) fn close_pair(
    batch: &crate::batch::Batch,
    start: u64,
    candidate: crate::runner::graphs::Chosen,
    reference: crate::runner::graphs::Chosen,
) {
    let end = now();
    let function = || Function::new("Model::forward", false);
    let mut served = Closed::new(function(), start, end, batch.id.0);
    served.tokens = reference.tokens;
    served.candidates = reference.candidates;
    let mut closed = Closed::new(function(), start, end, batch.id.0);
    closed.tokens = candidate.tokens;
    closed.candidates = candidate.candidates;
    closed.reference = Some(Box::new(served));
    close(closed);
}

/// The metrics the probes wrote since the last take.
pub(crate) fn take() -> Vec<Sample> {
    PROBING
        .get()
        .map(|probing| std::mem::take(&mut *lock(&probing.samples)))
        .unwrap_or_default()
}

/// Nanoseconds since the UNIX epoch now: the base's clock, which spans state.
pub(crate) fn now() -> u64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |since| since.as_nanos() as u64)
}

/// Nanoseconds since the UNIX epoch at the monotonic instant `instant`.
pub(crate) fn unix(instant: std::time::Instant) -> u64 {
    now().saturating_sub(instant.elapsed().as_nanos() as u64)
}

/// The probe thread: closes spans, loads the runtime again when the package changes, and
/// publishes what the probes wrote.
fn run(receiver: &Receiver<Message>) {
    let mut runtime = builtin();

    while let Ok(message) = receiver.recv() {
        match message {
            Message::Load(package) => {
                let loaded = match &package {
                    None => builtin(),
                    Some(package) => loaded(package),
                };
                if let Some(loaded) = loaded {
                    if let Some(probing) = PROBING.get() {
                        probing.attached.store(Arc::new(loaded.probes().clone()));
                    }
                    tracing::info!(
                        probes = ?loaded.probes().probes(),
                        functions = ?loaded.probes().functions().collect::<Vec<_>>(),
                        "the engine's probes are attached"
                    );
                    runtime = Some(loaded);
                }
            }
            Message::Close(closed) => {
                if let Some(runtime) = runtime.as_mut()
                    && let Err(error) = runtime.close(*closed)
                {
                    tracing::warn!("a probe failed on a span: {error}");
                }
            }
        }
        if let Some(runtime) = runtime.as_mut() {
            let mut samples = runtime.take();
            if !samples.is_empty()
                && let Some(probing) = PROBING.get()
            {
                lock(&probing.samples).append(&mut samples);
            }
        }
    }
}

/// The runtime of the built-in probes alone.
fn builtin() -> Option<Runtime> {
    let functions = functions(None);
    Runtime::new(
        BUILTINS,
        None,
        &functions,
        || Box::new(Unread),
        Budget::MODEL,
    )
    .inspect_err(|error| tracing::warn!("the built-in probes do not attach: {error}"))
    .ok()
}

/// The runtime of the built-in probes and of `package`'s module.
fn loaded(package: &Package) -> Option<Runtime> {
    let module = crate::package::module(package)
        .inspect_err(|error| tracing::warn!("the deployment's probes do not load: {error}"))
        .ok()?;
    let functions = functions(Some(package));
    Runtime::new(
        BUILTINS,
        Some(&module),
        &functions,
        || Box::new(Unread),
        Budget::MODEL,
    )
    .inspect_err(|error| tracing::warn!("the deployment's probes do not attach: {error}"))
    .ok()
}

/// Every function the engine knows: the functions of the interfaces the loop calls, every
/// operator's kernel, the base's and `package`'s module's, and the functions of that module.
fn functions(package: Option<&Package>) -> Vec<Function> {
    use uniserve::register::Architecture;
    use uniserve::runner::Runner;
    use uniserve::schedule::Schedule;

    let mut functions: Vec<Function> = registry::interface_functions::<dyn Schedule>()
        .chain(registry::interface_functions::<dyn Runner>())
        .chain(registry::interface_functions::<dyn Architecture>())
        .collect();

    let mut operators: BTreeSet<String> = crate::modules::kernels::generation(0)
        .registry()
        .paths()
        .into_iter()
        .map(|(path, _)| operator(path).to_owned())
        .collect();
    if let Some(package) = package
        && let Ok(module) = crate::package::module(package)
    {
        let kernels = crate::package::kernels(Some(package)).unwrap_or_default();
        operators.extend(kernels.iter().map(|path| operator(path).to_owned()));
        functions.extend(
            module
                .functions()
                .unwrap_or_default()
                .into_iter()
                .map(|name| Function::new(name, false)),
        );
    }
    functions.extend(operators.iter().map(|name| registry::kernel_function(name)));
    functions
}

/// The operator a kernel's path belongs to: its first segment.
fn operator(path: &str) -> &str {
    path.split('/').next().unwrap_or(path)
}

/// The device functions the probes of `package` attach to: the kernels and the module's
/// functions whose calls inside `forward` a generation of that package captures with stamps.
/// Empty for a deployment without a package or whose probes attach to none.
pub(crate) fn device(package: Option<&Package>) -> Arc<BTreeSet<String>> {
    /// The device functions of each package seen, by the package.
    type Points = std::collections::HashMap<Option<Package>, Arc<BTreeSet<String>>>;
    static DEVICE: OnceLock<Mutex<Points>> = OnceLock::new();

    let mut known = lock(DEVICE.get_or_init(Mutex::default));
    if let Some(points) = known.get(&package.cloned()) {
        return Arc::clone(points);
    }
    let runtime = match package {
        None => builtin(),
        Some(package) => loaded(package),
    };
    let interfaces: BTreeSet<String> = functions(None)
        .into_iter()
        .filter(|function| !function.is_kernel())
        .map(|function| function.name().to_owned())
        .collect();
    let points: Arc<BTreeSet<String>> = Arc::new(
        runtime
            .map(|runtime| {
                runtime
                    .probes()
                    .functions()
                    .filter(|function| !interfaces.contains(*function))
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default(),
    );
    known.insert(package.cloned(), Arc::clone(&points));
    points
}

/// The functions of the deployment's module that the probes of `package` attach to, in the
/// order a probed copy numbers them: what a rank's instance runs bracketed.
pub(crate) fn module_functions(package: Option<&Package>) -> Vec<String> {
    device(package)
        .iter()
        .filter(|function| !function.starts_with("kernel::"))
        .cloned()
        .collect()
}
