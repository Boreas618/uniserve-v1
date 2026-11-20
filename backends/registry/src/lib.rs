//! The wasmtime backend of the core's registry.
//!
//! Every package — both the built-in packages precompiled into `uniserve-builtins` and a
//! deployment's own module — runs through one WebAssembly path over `uniserve_core::Registry`
//! and `uniserve_core::Handles`. Every base object a package calls is registered natively as a
//! `#[interface]` implementation in [`Objects`]; `trait Host` and native package execution do not
//! exist.

mod build;
mod instance;
pub mod objects;
mod probes;
mod registry;
mod rewrite;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

pub use instance::{Budget, Entry, Instance, Module, Origin, PROBE, Span, take_crossings};
pub use objects::{
    InterfaceBackend, NativeObject, ObjectEntry, Objects, OperatorBackend, RegisteredObject,
    check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply, reply,
    tensor_extra_borrows,
};
#[cfg(not(target_arch = "wasm32"))]
pub use probes::close_probe;
pub use probes::{
    Closed, Kind, Observer, Probes, Record, Runtime, Sample, Series, Unread, interface_functions,
    kernel_function,
};
pub use registry::Registry;
pub use uniserve::abi::{Argument, Level};
pub use uniserve_core::{Access, Binding, Fault, Handle, Handles};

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
    /// The module's bytes did not compile or link, imported outside `"uniserve"`, or `main` failed.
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

/// The process's one wasmtime engine, with fuel metering and epoch interruption enabled.
///
/// Spawns one daemon ticker thread (`uniserve-epoch`) incrementing the engine's epoch every
/// [`EPOCH_TICK_MS`] milliseconds so runaway calls trap within their wall-clock deadline (`W1`).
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
            .name("uniserve-epoch".to_owned())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_millis(EPOCH_TICK_MS));
                EPOCH.fetch_add(1, Ordering::Release);
                ticker.increment_epoch();
            });
        Ok(engine)
    });
    engine.as_ref().map_err(|error| Error::Load(error.clone()))
}

/// The precompiled WebAssembly module of UniServe's built-in packages (`uniserve-builtins`).
///
/// Compiled into the binary at build time so a host without a Rust toolchain boots empty-`main`
/// deployments through the single wasm path.
///
/// # Errors
///
/// [`Error::Load`] if compiling the embedded bytes fails.
pub fn builtins() -> Result<&'static Module> {
    static BUILTINS: OnceLock<std::result::Result<Module, String>> = OnceLock::new();
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/uniserve-builtins.wasm"));

    BUILTINS
        .get_or_init(|| Module::new(BYTES).map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| Error::Load(error.clone()))
}
