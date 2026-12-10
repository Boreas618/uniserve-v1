//! The wasmtime backend of the core's registry.
//!
//! Every package — the built-in packages (`hlse-builtins`, which the base builds from its
//! source as it builds a deployment's root crate) and a deployment's own module — runs through one
//! WebAssembly path over `hlse_core::Registry` and one `hlse_core::Handles` table per
//! module instance. Every base object a package calls is registered natively as a `#[interface]`
//! implementation in [`Objects`]; `trait Host` and native package execution do not exist.

mod build;
pub mod clock;
mod egress;
mod instance;
pub mod mount_table;
pub mod objects;
mod probes;
mod registry;
mod rewrite;
mod stats;

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError};
use std::time::Duration;

pub use build::{BUILD_TIMEOUT, clean_root, tree_builtins};
pub use egress::{Egress, Unreachable};
pub use hlse::abi::{Argument, Level};
pub use hlse_core::{Access, Binding, Extent, Fault, Handle, HandleInfo, Handles, Term};
pub use instance::{Budget, Entry, Module, Origin, Span, replenish_budget, take_crossings};
pub use mount_table::{Lease, MountTable};
pub use objects::{
    HostObject, Koid, ObjectEntry, Objects, Tracer, check_operator_arguments, decode_borrowed,
    koid, module_extra_borrows, ok_reply, reply, sanitizer, tensor_extra_borrows,
};
pub use probes::{
    Closed, Observer, Probes, Record, Runtime, close_probe, interface_functions, kernel_function,
};
pub use registry::Registry;
pub use stats::{Discard, Kind, Sample, Series, Sink, Unread};

impl Objects {
    /// The object table every host builds on: the services every module instance is lent
    /// whatever interface it implements — the `Metrics` service (clock, structured log,
    /// metrics written to `sink`, and time series read from `series`) and the `Io` service
    /// carried by `egress` ([`Egress`]). A host adds the services of its interface to it
    /// ([`Self::register_service`]).
    pub fn new(series: Arc<dyn Series>, sink: Arc<dyn Sink>, egress: Arc<dyn Egress>) -> Self {
        let mut objects = Self::with_metrics(stats::MetricsBackend::new(series, sink));
        objects.register_backend_service(egress::IoBackend(egress), Access::Write);
        objects
    }
}

/// Wall-clock period of one wasmtime epoch tick, in milliseconds.
pub(crate) const EPOCH_TICK_MS: u64 = 10;

/// Monotonic tick counter incremented right before `wasmtime::Engine::increment_epoch` so
/// per-crossing wasm-only time accounting reads one atomic instead of calling `Instant::now()`.
static EPOCH: AtomicU64 = AtomicU64::new(0);

/// Number of timed wasm calls currently in flight across the process. The `hlse-epoch` ticker
/// parks completely when zero timed calls run and wakes immediately when the first timed call
/// starts, avoiding idle periodic CPU wakeups.
static ACTIVE_TIMED_CALLS: AtomicUsize = AtomicUsize::new(0);

/// Wakeup primitive pairing with [`ACTIVE_TIMED_CALLS`] so the `hlse-epoch` thread sleeps
/// indefinitely while idle and advances the engine epoch only while timed calls are active.
static EPOCH_WAKE: OnceLock<(Mutex<()>, Condvar)> = OnceLock::new();

fn epoch_wake() -> &'static (Mutex<()>, Condvar) {
    EPOCH_WAKE.get_or_init(|| (Mutex::new(()), Condvar::new()))
}

/// Marks one timed wasm call active, waking the `hlse-epoch` ticker if it was parked idle.
#[inline]
pub(crate) fn enter_timed_call() {
    if ACTIVE_TIMED_CALLS.fetch_add(1, Ordering::AcqRel) == 0 {
        let (lock, condvar) = epoch_wake();
        let _guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
        condvar.notify_one();
    }
}

/// Marks one timed wasm call ended; once the last timed call finishes, `hlse-epoch` parks on its
/// next tick boundary until another timed call starts.
#[inline]
pub(crate) fn leave_timed_call() {
    ACTIVE_TIMED_CALLS.fetch_sub(1, Ordering::AcqRel);
}

/// Current engine epoch tick with Acquire ordering, pairing with the ticker's Release increment.
#[inline]
pub(crate) fn current_epoch_acquire() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

/// Why a call through the registry failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The module's bytes did not compile or link, imported outside `"hlse"`, or `main` failed.
    Load(String),
    /// No implementation of the interface is registered at the key or any path above it.
    Unresolved { interface: String, key: String },
    /// The implementation returned an application error; the instance continues.
    Call(String),
    /// A named boundary or safety fault (`NoHandle`, `WrongInterface`, `ReadOnly`, `Aliased`,
    /// `Sealed`, `OutOfFuel`, `EpochTimeout`, `Stalled`, ...).
    Fault(Fault),
    /// The instance trapped or broke the boundary's layout; it is ended until reloaded or
    /// unregistered.
    Ended(String),
}

impl Error {
    /// The named [`Fault`] when this error is a boundary fault.
    pub fn fault(&self) -> Option<&Fault> {
        match self {
            Self::Fault(fault) => Some(fault),
            _ => None,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Load(reason) => write!(formatter, "the deployment's module: {reason}"),
            Error::Unresolved { interface, key } => {
                write!(formatter, "no {interface} is registered at `{key}`")
            }
            Error::Call(reason) => formatter.write_str(reason),
            Error::Fault(fault) => write!(formatter, "package fault: {fault}"),
            Error::Ended(reason) => write!(formatter, "the package's instance ended: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

/// The result of a call through the registry.
pub type Result<T> = std::result::Result<T, Error>;

/// Maximum threads a module's functions compile on ([`compiling`]): bounded by host
/// parallelism and capped at 16 to leave cores free for serving.
const MAX_COMPILING_THREADS: usize = 16;

/// Runs `work`, a compilation of a module, on a pool of threads of the lowest CPU priority
/// (`nice` 19): wasmtime compiles a module's functions in parallel on the rayon pool it runs in,
/// so a module an update compiles beside serving takes no core a serving thread wants. The
/// scheduler and the workers of a process that serves run at the default priority and preempt
/// the compilation. Without a pool (its threads could not start) the work runs here.
pub fn compiling<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(4)
            .clamp(1, MAX_COMPILING_THREADS);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|index| format!("hlse-compile-{index}"))
            .start_handler(|_| {
                // `None` names the calling thread, whose nice value Linux keeps apart from its
                // process's other threads; lowering one's own priority needs no privilege, and a
                // failure leaves the default priority.
                let _ = rustix::process::setpriority_process(None, 19);
            })
            .build()
            .ok()
    });
    match pool {
        Some(pool) => pool.install(work),
        None => work(),
    }
}

/// The process's one wasmtime engine, with fuel metering and epoch interruption enabled.
///
/// Spawns one daemon ticker thread (`hlse-epoch`) incrementing the engine's epoch every
/// 10 ms so runaway calls trap within their wall-clock deadline.
///
/// # Errors
///
/// [`Error::Load`] when wasmtime has no engine for this host or the epoch ticker thread cannot
/// start.
pub fn engine() -> Result<&'static wasmtime::Engine> {
    static ENGINE: OnceLock<std::result::Result<wasmtime::Engine, String>> = OnceLock::new();

    let engine = ENGINE.get_or_init(|| {
        let mut config = wasmtime::Config::new();
        config.consume_fuel(true);
        config.epoch_interruption(true);
        config.cranelift_opt_level(wasmtime::OptLevel::Speed);
        config.wasm_backtrace_max_frames(None);

        let engine = wasmtime::Engine::new(&config)
            .map_err(|error| format!("this host has no engine for package modules: {error}"))?;
        let ticker = engine.clone();
        let wake = epoch_wake();
        std::thread::Builder::new()
            .name("hlse-epoch".to_owned())
            .spawn(move || {
                let (lock, condvar) = wake;
                let tick = Duration::from_millis(EPOCH_TICK_MS);
                let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    while ACTIVE_TIMED_CALLS.load(Ordering::Acquire) == 0 {
                        guard = condvar.wait(guard).unwrap_or_else(PoisonError::into_inner);
                    }
                    let (next_guard, _) = condvar
                        .wait_timeout(guard, tick)
                        .unwrap_or_else(PoisonError::into_inner);
                    guard = next_guard;
                    if ACTIVE_TIMED_CALLS.load(Ordering::Acquire) > 0 {
                        EPOCH.fetch_add(1, Ordering::Release);
                        ticker.increment_epoch();
                    }
                }
            })
            .map_err(|error| format!("starting the wasmtime epoch ticker thread: {error}"))?;
        Ok(engine)
    });
    engine.as_ref().map_err(|error| Error::Load(error.clone()))
}
