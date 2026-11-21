//! The engine's probes: the probes of the step loop and of the model's
//! execution, which run in the engine process.
//!
//! The process holds one probe runtime ([`registry::Runtime`]) on a thread of its own: the
//! built-in step probes (`step-probes`) of the serving generation's built-in packages
//! (`proto::config::EngineConfig::builtins`) and the probes of its deployment's module, attached
//! to the functions the engine calls and launches. A call of an attached function is recorded where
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
//! Which device functions a generation's graphs carry stamps for is a function of its built-in
//! packages and its package alone ([`device`]): a generation of other packages captures every
//! graph again, and one whose packages attach no probe to a device function captures the graphs
//! with no stamp.

use std::collections::BTreeSet;
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::SystemTime;

use arc_swap::ArcSwap;
use proto::config::Package;
use registry::{Budget, Closed, Module, Probes, Runtime, Sample, Unread};
use service::lock;
use uniserve::probe::Function;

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
    /// The serving generation's packages changed: the runtime is loaded again from its built-in
    /// packages (`.0`) and its deployment's package (`.1`).
    Load(Package, Option<Package>),
    Close(Box<Closed>),
    /// Closes one span synchronously (used for `Handler::respond` request spans) and returns the
    /// exact samples that span produced so the daemon records them before responding to the client.
    CloseSync(Box<Closed>, std::sync::mpsc::SyncSender<Vec<Sample>>),
}

static PROBING: OnceLock<Probing> = OnceLock::new();

/// Starts the process's probe runtime over the first generation's built-in packages `builtins`
/// and deployment's package `package`: the built-in probes at once, and the deployment module's
/// once it is built, on the probe thread.
pub(crate) fn start(builtins: &Package, package: Option<&Package>) {
    let probing = PROBING.get_or_init(|| {
        let (sender, receiver) = std::sync::mpsc::sync_channel(QUEUE);
        let attached = loaded(builtins, None).map(|runtime| runtime.probes().clone());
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
    load(probing, builtins, package);
}

/// Loads the runtime again from `builtins` and `package`, the built-in packages and the package
/// of the generation that serves from now on.
pub(crate) fn serve(builtins: &Package, package: Option<&Package>) {
    if let Some(probing) = PROBING.get() {
        load(probing, builtins, package);
    }
}

fn load(probing: &Probing, builtins: &Package, package: Option<&Package>) {
    let _ = lock(&probing.sender).try_send(Message::Load(builtins.clone(), package.cloned()));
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

/// Closes `closed` on the probe thread and returns the samples emitted by that span immediately.
///
/// Used for `Handler::respond` spans so request metrics (`time_to_first_token_seconds`,
/// `request_success_total`, etc.) reach the daemon's observation store before the HTTP response
/// completes. If the probe runtime has not been started yet (e.g. unit tests), returns empty.
pub(crate) fn close_sync(closed: Closed) -> Vec<Sample> {
    let Some(probing) = PROBING.get() else {
        return Vec::new();
    };
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    if lock(&probing.sender)
        .send(Message::CloseSync(Box::new(closed), tx))
        .is_err()
    {
        return Vec::new();
    }
    rx.recv().unwrap_or_default()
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

/// The probe thread: closes spans, loads the runtime again when the serving generation's
/// packages change, and publishes what the probes wrote. It holds no runtime until the first
/// [`Message::Load`], which [`start`] sends before any span.
fn run(receiver: &Receiver<Message>) {
    let mut runtime = None;

    while let Ok(message) = receiver.recv() {
        match message {
            Message::Load(builtins, package) => {
                if let Some(loaded) = loaded(&builtins, package.as_ref()) {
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
            Message::CloseSync(closed, reply) => {
                let mut produced = Vec::new();
                if let Some(runtime) = runtime.as_mut() {
                    // Flush any samples left by prior messages into the shared queue first so this
                    // reply contains strictly the samples produced by `closed`.
                    let mut prior = runtime.take();
                    if !prior.is_empty()
                        && let Some(probing) = PROBING.get()
                    {
                        lock(&probing.samples).append(&mut prior);
                    }
                    if let Err(error) = runtime.close(*closed) {
                        tracing::warn!("a probe failed on a span: {error}");
                    } else {
                        produced = runtime.take();
                    }
                }
                let _ = reply.send(produced);
                continue;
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
        Box::new(Unread),
        Budget::MODEL,
    )
    .inspect_err(|error| tracing::warn!("the engine's probes do not load: {error}"))
    .ok()
}

/// The functions of the host/package interfaces that the engine observes directly by clock.
fn interface_functions() -> Vec<Function> {
    use uniserve::handler::Handler;
    use uniserve::register::Architecture;
    use uniserve::runner::Runner;
    use uniserve::schedule::Schedule;

    registry::interface_functions::<dyn Schedule>()
        .chain(registry::interface_functions::<dyn Runner>())
        .chain(registry::interface_functions::<dyn Architecture>())
        .chain(registry::interface_functions::<dyn Handler>())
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

/// The device functions the probes of the built-in packages `builtins` and of `package` attach
/// to: the kernels, the built-in module's functions, and the deployment module's functions whose
/// calls inside `forward` a generation of those packages captures with stamps. Empty when their
/// probes attach to none.
pub(crate) fn device(builtins: &Package, package: Option<&Package>) -> Arc<BTreeSet<String>> {
    /// The device functions of each pair of packages seen, by the pair.
    type Points = std::collections::HashMap<(Package, Option<Package>), Arc<BTreeSet<String>>>;
    static DEVICE: OnceLock<Mutex<Points>> = OnceLock::new();

    let key = (builtins.clone(), package.cloned());
    let mut known = lock(DEVICE.get_or_init(Mutex::default));
    if let Some(points) = known.get(&key) {
        return Arc::clone(points);
    }
    let points = Arc::new(
        loaded(builtins, package)
            .map(|runtime| points(&runtime))
            .unwrap_or_default(),
    );
    known.insert(key, Arc::clone(&points));
    points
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
    device(builtins, package)
        .iter()
        .filter(|function| !function.starts_with("kernel::"))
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
            rt.probes().attached("Schedule::pick"),
            "step-probes must attach to Schedule::pick"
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
            "uniserve-builtins should expose named model functions"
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
}
