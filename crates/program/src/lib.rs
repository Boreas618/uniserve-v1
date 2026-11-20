//! The program host: runs a policy package's programs, each a wasm32 module built from a crate
//! that implements `scheduling::program::Program`.
//!
//! Every Storage Server hosts the KV program through this library. The interface is the `scheduling` crate's: the exports a module offers, the host
//! functions it imports, and the messages, JSON of the SDK's types in buffers of the module's
//! linear memory (`scheduling::program`).
//!
//! # Use
//!
//! ```ignore
//! let module = Module::<Server>::new(&bytes)?;          // compiled once, instantiated often
//! let mut kv = match Instance::restore(&module, server, &budget, &saved) {
//!     Err(Error::State(_)) => Instance::new(&module, server, &budget, &args)?,
//!     instance => instance?,
//! };
//! let action: Action = kv.step(&hook)?;
//! let saved = kv.save()?;
//! ```
//!
//! - One wasmtime engine per process ([`engine`]) compiles every module; a [`Module`] is linked
//!   for its embedder's [`Host`] once and instantiated any number of times.
//! - Every program is an [`Instance`] of its own, with its own store and linear memory and no
//!   WASI: it reaches nothing but its host functions. Its calls run one at a time (`&mut self`).
//! - Every call is given a fuel budget ([`Budget`]), the instructions it may execute, and its
//!   memory is bounded.
//! - The host function `uniserve.log` is responded to by the embedder ([`Host`]).
//! - A program that panics, runs past its fuel, traps or breaks the protocol ends its instance
//!   ([`Error::Ended`] with its [`Reason`]); the embedder records it. The host never panics on
//!   a program's behaviour.
//! - A program's state is saved ([`Instance::save`]) and restored ([`Instance::restore`]); a
//!   state that does not decode as the program's current type is [`Error::State`], and the
//!   embedder creates the program anew.

mod host;
mod instance;

use std::sync::OnceLock;

pub use host::Host;
pub use instance::{Budget, Call, Error, Instance, Reason, Usage};
pub use scheduling::program::{Kind, Level};

/// The versions of the interface of programs of `kind` this host runs: the one version of this
/// build's SDK.
pub fn versions(kind: Kind) -> service::Versions {
    service::Versions::one(kind.interface_version())
}

/// The process's one wasmtime engine, which compiles and runs every program module.
///
/// Fuel metering is on (every call into a program has a budget), the compiler optimizes for
/// speed, and backtraces are off: a failure is reported by its reason, with a panic's own text.
///
/// # Errors
///
/// [`Error::Load`] when wasmtime has no engine for this host; the error is the same for every
/// later call.
pub fn engine() -> Result<&'static wasmtime::Engine, Error> {
    static ENGINE: OnceLock<Result<wasmtime::Engine, String>> = OnceLock::new();

    let engine = ENGINE.get_or_init(|| {
        let mut config = wasmtime::Config::new();
        config.consume_fuel(true);
        config.cranelift_opt_level(wasmtime::OptLevel::Speed);
        config.wasm_backtrace_max_frames(None);

        wasmtime::Engine::new(&config)
            .map_err(|error| format!("this host has no engine for program modules: {error}"))
    });
    engine.as_ref().map_err(|error| Error::Load(error.clone()))
}

/// The kind of program the module `bytes` is and the version of the interface it was compiled
/// against, as its section states them (`scheduling::program::SECTION`): what decides which host
/// runs it and with which host functions.
///
/// # Errors
///
/// [`Error::Load`] when the bytes are no module, or it states no kind or states it twice.
pub fn kind(bytes: &[u8]) -> Result<(Kind, u32), Error> {
    let mut stated = None;
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let payload =
            payload.map_err(|error| Error::Load(format!("the bytes are not a module: {error}")))?;
        let wasmparser::Payload::CustomSection(section) = payload else {
            continue;
        };
        if section.name() != scheduling::program::SECTION {
            continue;
        }
        if stated.is_some() {
            return Err(Error::Load(format!(
                "the module states its kind twice (`{}`)",
                scheduling::program::SECTION
            )));
        }
        stated = Some(scheduling::program::stated(section.data()).ok_or_else(|| {
            Error::Load(format!(
                "the module's `{}` section states no kind of program",
                scheduling::program::SECTION
            ))
        })?);
    }
    stated.ok_or_else(|| {
        Error::Load(format!(
            "the module states no kind (`{}`): it was not built with the program SDK's export \
             macros",
            scheduling::program::SECTION
        ))
    })
}

/// A program module, compiled by [`engine`] and linked with the host functions its embedder
/// `H` responds; instantiated by [`Instance::new`] and [`Instance::restore`].
///
/// Cloning shares the compiled code.
pub struct Module<H: 'static> {
    pre: wasmtime::InstancePre<instance::Context<H>>,
    kind: Kind,
    version: u32,
}

impl<H: 'static> Clone for Module<H> {
    fn clone(&self) -> Self {
        Self {
            pre: self.pre.clone(),
            kind: self.kind,
            version: self.version,
        }
    }
}

impl<H: 'static> Module<H> {
    /// The kind of program the module states it is.
    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The version of its kind's interface the module states it was compiled against, one of
    /// the window this host runs ([`versions`]): the version its calls are made in.
    pub fn version(&self) -> u32 {
        self.version
    }
}

impl<H: Host> Module<H> {
    /// Compiles `bytes`, a wasm32 module of a routing or KV program: linked with `uniserve.log`
    /// only.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when the bytes are not a module, it states another kind ([`kind`]) or a
    /// version of the program interface this host does not run ([`versions`]), it imports
    /// anything else, or it lacks the memory or an export of the program interface, or has one
    /// of another signature.
    pub fn new(bytes: &[u8]) -> Result<Self, Error> {
        let mut linker = wasmtime::Linker::new(engine()?);
        instance::link_log(&mut linker)?;
        Self::link(bytes, &linker, &[Kind::Kv])
    }

    /// Instantiates this pre-linked module in a fresh store bound to `context` and `fuel`.
    pub(crate) fn instantiate(
        &self,
        context: instance::Context<H>,
        fuel: u64,
    ) -> Result<(wasmtime::Store<instance::Context<H>>, wasmtime::Instance), Error> {
        let mut store = wasmtime::Store::new(self.pre.module().engine(), context);
        store.limiter(|context| context as &mut dyn wasmtime::ResourceLimiter);
        store
            .set_fuel(fuel)
            .map_err(|error| Error::Load(format!("the engine meters no fuel: {error}")))?;

        let instance = self
            .pre
            .instantiate(&mut store)
            .map_err(|error| Error::Load(format!("the module does not instantiate: {error}")))?;
        Ok((store, instance))
    }

    fn link(
        bytes: &[u8],
        linker: &wasmtime::Linker<instance::Context<H>>,
        kinds: &[Kind],
    ) -> Result<Self, Error> {
        let (kind, version) = kind(bytes)?;
        if !kinds.contains(&kind) {
            return Err(Error::Load(format!(
                "the module is a {} program, which this host does not run",
                kind.name()
            )));
        }
        let runs = versions(kind);
        if !runs.speaks(version) {
            return Err(Error::Load(format!(
                "the module speaks version {version} of the {} program interface and this host \
                 versions {runs}",
                kind.name(),
            )));
        }

        let module = wasmtime::Module::new(engine()?, bytes)
            .map_err(|error| Error::Load(format!("the bytes are not a program module: {error}")))?;
        instance::check(&module, &scheduling::program::EXPORTS)?;

        let pre = linker
            .instantiate_pre(&module)
            .map_err(|error| Error::Load(format!("the module does not link: {error}")))?;
        Ok(Self { pre, kind, version })
    }
}
