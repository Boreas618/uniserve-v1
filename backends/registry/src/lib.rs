//! The wasmtime backend of the core's registry.
//!
//! Every package — the built-in packages (`evoserve-builtins`, which the base builds from its
//! source as it builds a deployment's root crate) and a deployment's own module — runs through one
//! WebAssembly path over `evoserve_core::Registry` and one `evoserve_core::Handles` table per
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

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

pub use build::{BUILD_TIMEOUT, built_kernel_directories, tree_builtins};
pub use egress::{Egress, Unreachable};
pub use evoserve::abi::{Argument, Level};
pub use evoserve_core::{Access, Binding, Extent, Fault, Handle, HandleInfo, Handles, Term};
pub use instance::{
    Budget, Entry, Instance, Module, Origin, PROBE, Span, rearm_budget, take_crossings,
};
pub use mount_table::{Lease, MountTable};
pub use objects::{
    InterfaceBackend, Koid, NativeObject, ObjectEntry, Objects, OperatorBackend, RegisteredObject,
    check_operator_arguments, decode_borrowed, koid, module_extra_borrows, ok_reply, reply,
    tensor_extra_borrows,
};
#[cfg(not(target_arch = "wasm32"))]
pub use probes::close_probe;
pub use probes::{Closed, Observer, Probes, Record, Runtime, interface_functions, kernel_function};
pub use registry::Registry;
pub use stats::{Discard, Kind, Sample, Series, Sink, Unread};

impl Objects {
    /// The object table every host builds on: the services every module instance is lent
    /// whatever interface it implements — the base's clock (`Clock`, [`crate::clock`]), the log
    /// (`Log`), the metrics it writes, which go to `sink`, the time series it reads, read
    /// from `series` (`Stats`, and the `Series` handles `Stats` lends), and the outbound
    /// connections it dials, carried by `egress` (`Connection`, [`crate::egress`]). A host adds
    /// the services of its interface to it ([`Self::register_service`]).
    pub fn new(series: Arc<dyn Series>, sink: Arc<dyn Sink>, egress: Arc<dyn Egress>) -> Self {
        let mut objects = Self::with_base_services();
        objects.register_backend_service(stats::StatsBackend(sink), Access::Write);
        objects.register_backend(stats::SeriesBackend(series));
        objects.register_backend_service(egress::ConnectionBackend(egress), Access::Write);
        objects
    }
}

/// Wall-clock period of one wasmtime epoch tick, in milliseconds.
pub const EPOCH_TICK_MS: u64 = 10;

/// Monotonic tick counter incremented right before `wasmtime::Engine::increment_epoch` so
/// per-crossing wasm-only time accounting reads one atomic instead of calling `Instant::now()`.
static EPOCH: AtomicU64 = AtomicU64::new(0);

/// Current engine epoch tick (relaxed atomic load; used on every boundary hook).
#[inline]
pub(crate) fn current_epoch() -> u64 {
    EPOCH.load(Ordering::Relaxed)
}

/// Current engine epoch tick with Acquire ordering, pairing with the ticker's Release increment.
#[inline]
pub(crate) fn current_epoch_acquire() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

/// Why a call through the registry failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The module's bytes did not compile or link, imported outside `"evoserve"`, or `main` failed.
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

/// The threads a module's functions compile on ([`compiling`]): enough to compile a large module
/// in parallel, few enough to leave most of the host's cores alone.
const COMPILING_THREADS: usize = 16;

/// Runs `work`, a compilation of a module, on a pool of threads of the lowest CPU priority
/// (`nice` 19): wasmtime compiles a module's functions in parallel on the rayon pool it runs in,
/// so a module an update compiles beside serving takes no core a serving thread wants. The
/// scheduler and the workers of a process that serves run at the default priority and preempt
/// the compilation. Without a pool (its threads could not start) the work runs here.
pub fn compiling<T: Send>(work: impl FnOnce() -> T + Send) -> T {
    static POOL: OnceLock<Option<rayon::ThreadPool>> = OnceLock::new();
    let pool = POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(COMPILING_THREADS)
            .thread_name(|index| format!("evoserve-compile-{index}"))
            .start_handler(|_| {
                // SAFETY: `setpriority` on the calling thread (`who` 0 names the caller on
                // Linux, whose threads each have their own nice value); lowering one's own
                // priority needs no privilege, and a failure leaves the default priority.
                unsafe {
                    libc::setpriority(libc::PRIO_PROCESS, 0, 19);
                }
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
/// Spawns one daemon ticker thread (`evoserve-epoch`) incrementing the engine's epoch every
/// [`EPOCH_TICK_MS`] milliseconds so runaway calls trap within their wall-clock deadline.
///
/// # Errors
///
/// [`Error::Load`] when wasmtime has no engine for this host.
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
        let _ = std::thread::Builder::new()
            .name("evoserve-epoch".to_owned())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(EPOCH_TICK_MS));
                    EPOCH.fetch_add(1, Ordering::Release);
                    ticker.increment_epoch();
                }
            });
        Ok(engine)
    });
    engine.as_ref().map_err(|error| Error::Load(error.clone()))
}
