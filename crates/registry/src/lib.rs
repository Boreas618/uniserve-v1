//! The core's one mechanism: a function of an interface (`specs/design.md` §4.1).
//!
//! A deployment builds into one WebAssembly module. The base instantiates it ([`Instance`]) once
//! per thread that calls packages (the control thread, and each rank), runs its `main`, and
//! from then on does five things to every call between itself and a package, whatever the
//! interface:
//!
//! | The core | Is | Here |
//! | --- | --- | --- |
//! | Resolves | The key is a path; the implementation registered at the most specific path wins, the latest registration at one path | [`Table::resolve`] |
//! | Isolates | The call runs in the instance of the package that implements it, under a fuel budget; a trap ends that instance alone | [`Instance`], [`Budget`] |
//! | Lends | The arguments are handles of state the base holds, valid until the call returns | [`Handles`] |
//! | Rebinds | At a step boundary the key points at the new implementation; the earlier one is kept until the commit | [`Binding`] |
//! | Observes | Each call's entry and exit are probe points; a probe receives a span | [`Span`], [`Instance::observe`] |
//!
//! A [`Registry`] joins the built-in packages the base compiles in, registered first, and the
//! deployment's module, registered after them: one table, the most specific path winning and,
//! at one path, the deployment's registration covering the built-in one.
//!
//! The registry knows no interface by name: an interface is a trait of the `uniserve` crate or
//! of any package, and the base calls one of its methods by the interface's name, the key and
//! the method's index ([`Instance::invoke`]). What the base itself responds (tensors, kernels,
//! checkpoints, request records) is its embedder's [`Host`].

mod binding;
mod build;
mod handles;
mod instance;
mod probes;
mod registry;
mod rewrite;
mod table;

use std::sync::OnceLock;

pub use binding::Binding;
pub use handles::Handles;
pub use instance::{Budget, Instance, Module, Span, take_crossings};
pub use probes::{
    Closed, Kind, Observer, Probes, Record, Runtime, Sample, Series, Unread, interface_functions,
    kernel_function,
};
pub use registry::{Builtin, Registry};
pub use rewrite::PROBE;
pub use table::{Entry, Native, Table};
pub use uniserve::host::{Argument, Host};

/// Why a call through the registry failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The module's bytes did not compile or link, or its `main` failed.
    Load(String),
    /// No implementation of the interface is registered at the key or any path above it.
    Unresolved { interface: String, key: String },
    /// The implementation returned an error; the instance continues.
    Call(String),
    /// The instance trapped, ran past its fuel or broke the boundary's layout; it is ended and
    /// every later call fails with the same reason.
    Ended(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Load(reason) => write!(formatter, "the deployment's module: {reason}"),
            Error::Unresolved { interface, key } => {
                write!(formatter, "no {interface} is registered at `{key}`")
            }
            Error::Call(reason) => formatter.write_str(reason),
            Error::Ended(reason) => write!(formatter, "the package's instance ended: {reason}"),
        }
    }
}

impl std::error::Error for Error {}

/// The result of a call through the registry.
pub type Result<T> = std::result::Result<T, Error>;

/// The process's one wasmtime engine, which compiles every deployment module.
///
/// Fuel metering is on (every call from the base has a budget), the compiler optimizes for
/// speed, and a trap's backtrace is kept short: a failure is reported by its reason.
///
/// # Errors
///
/// [`Error::Load`] when wasmtime has no engine for this host; the same for every later call.
pub fn engine() -> Result<&'static wasmtime::Engine> {
    static ENGINE: OnceLock<std::result::Result<wasmtime::Engine, String>> = OnceLock::new();

    let engine = ENGINE.get_or_init(|| {
        let mut config = wasmtime::Config::new();
        config.consume_fuel(true);
        config.cranelift_opt_level(wasmtime::OptLevel::Speed);
        config.wasm_backtrace_max_frames(None);

        wasmtime::Engine::new(&config)
            .map_err(|error| format!("this host has no engine for package modules: {error}"))
    });
    engine.as_ref().map_err(|error| Error::Load(error.clone()))
}
