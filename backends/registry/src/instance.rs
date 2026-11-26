//! The wasmtime backend for package modules: compiles modules (rejecting every import but the
//! `evoserve` module's, so a module reaches the host through the base's imports alone), hosts `evoserve-builtins` and the deployment module in one `Store`, enforces fuel,
//! memory, and epoch deadlines, checks every handle call in the calling instance's own
//! `evoserve_core::Handles` table, and seals the registration table when `main` returns.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant as Clock;

use evoserve::abi::{self, ARG_ENTRY, ArgKind, Argument};
use evoserve_core::{Access, Fault, Handle, Registry as CoreRegistry};
use serde::Serialize;
use serde::de::DeserializeOwned;
use wasmtime::{
    AsContextMut, CallHook, Caller, Linker, Memory, Store, StoreLimits, StoreLimitsBuilder,
    TypedFunc,
};

use crate::mount_table::MountTable;
use crate::objects::Objects;
use crate::registry::KERNEL;
use crate::{EPOCH_TICK_MS, Error, Result};

/// The name of the base's function a rewritten function calls at its entry and exit.
pub const PROBE: &str = "probe";

/// The directory of a package cache that holds the compiled code of its modules
/// ([`Module::cached`]).
const COMPILED: &str = "compiled";

/// One registration of a wasm module: which module instance owns it, its implementation pointer
/// in that instance's linear memory, and its dispatch function table index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub origin: Origin,
    pub entry: u32,
    pub dispatch: u32,
}

/// Which module inside a [`crate::Registry`] registered an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// The precompiled `evoserve-builtins` module.
    Builtin,
    /// The deployment's own module.
    Deployment,
}

/// A deployment or built-in module, compiled once and instantiated any number of times.
#[derive(Clone)]
pub struct Module {
    module: wasmtime::Module,
    /// The bytes it compiled from, which a probed copy is rewritten from ([`Module::probed`]).
    pub(crate) bytes: Arc<[u8]>,
    /// The package cache whose compiled code the module's code was read from or written to
    /// ([`Module::cached`]), which a probed copy of it is compiled through too; `None` for a
    /// module compiled in memory alone ([`Module::new`]).
    pub(crate) compiled: Option<Arc<Path>>,
    /// Cached sealed registration table declared by `main`, shared across all clones so metadata
    /// probes (`serves`, `kernels`) instantiate a module at most once per process.
    registrations: Arc<OnceLock<Result<CoreRegistry<()>>>>,
    /// The `kernels` directories of the path packages a build made the module from, each by its
    /// package's name ([`Module::kernel_directories`]); none for a module compiled from bytes.
    pub(crate) kernels: Arc<[(String, PathBuf)]>,
    /// The digest of the module's device slice ([`Module::slice`]): known for a module built from
    /// its source and for one whose build recorded it ([`Module::with_slice`]).
    slice: Option<Arc<str>>,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// Compiles the module `bytes` once they are verified to import only from `"evoserve"` (no
    /// WASI) and to speak this base's SDK.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for invalid bytes, any import outside `"evoserve"`, or another SDK's ABI.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        checked(bytes)?;
        let module = crate::compiling(|| wasmtime::Module::new(crate::engine()?, bytes))
            .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;

        Ok(Self::from_compiled(module, bytes, None))
    }

    /// The module `bytes` as [`Module::new`] checks and compiles it, its machine code kept in the
    /// directory of compiled code of `cache`, the base's package cache: a process that loads the
    /// same bytes under the same engine configuration reads the code another compiled instead of
    /// compiling it again, which is what a new epoch's start otherwise spends compiling its
    /// built-in packages' and its deployment's modules.
    ///
    /// The code is native code the engine runs, so it is read only as the base sealed it
    /// ([`compile::seal`]): a base process that compiled the bytes writes the code with the
    /// digest of its content, bound to its name (the digest of the bytes and the engine's
    /// compatibility hash, which changes with wasmtime's version and its configuration) and
    /// tagged under the user's sealing key, which no toolchain child (a deployment's build
    /// script, a compile job) can read or forge. The reader verifies the content of the very file
    /// wasmtime then maps. Code that does not verify (another writer's, a damaged file, code
    /// renamed from another module's name) is never deserialized: the bytes are compiled again
    /// and the code replaced. A directory that cannot be written leaves the module compiled in
    /// memory, as `new` compiles it. The bytes are checked (their imports, the SDK's ABI) before any code is
    /// read or kept.
    ///
    /// # Errors
    ///
    /// As [`Module::new`].
    pub fn cached(bytes: &[u8], cache: &Path) -> Result<Self> {
        checked(bytes)?;
        let engine = crate::engine()?;
        let name = compiled_name(engine, bytes);
        let path = cache.join(COMPILED).join(&name);
        let context = format!("wasmtime code {name}");

        let read = match compile::seal::open_file(&path, &context) {
            // SAFETY: the open file's content is code a base process of this user compiled from
            // these bytes under this engine configuration and serialized (`Module::serialize`):
            // its seal, the digest of that content bound to the bytes' digest and the engine's
            // compatibility hash and tagged under the user's sealing key, verified over this
            // file, and no base process writes a sealed file in place, so the pages wasmtime maps
            // are the ones verified.
            Ok(file) => match unsafe { wasmtime::Module::deserialize_open_file(engine, file) } {
                Ok(module) => Some(module),
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "a module's sealed compiled code does not load; the module is compiled again"
                    );
                    None
                }
            },
            Err(compile::seal::Refused::Unsealed(_)) => None,
            Err(refused) => {
                tracing::warn!(
                    %refused,
                    "a module's compiled code is not the base's; the module is compiled again"
                );
                None
            }
        };
        let module = match read {
            Some(module) => module,
            None => {
                let module = crate::compiling(|| wasmtime::Module::new(engine, bytes))
                    .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;
                let kept = module
                    .serialize()
                    .map_err(|error| error.to_string())
                    .and_then(|code| {
                        compile::seal::write_file(&path, &code, &context)
                            .map_err(|error| error.to_string())
                    });
                if let Err(error) = kept {
                    tracing::warn!(
                        path = %path.display(),
                        %error,
                        "a module's compiled code was not kept; the next process compiles it again"
                    );
                }
                module
            }
        };

        Ok(Self::from_compiled(module, bytes, Some(Arc::from(cache))))
    }

    /// The module `module`, compiled from `bytes` that [`checked`] accepted.
    fn from_compiled(module: wasmtime::Module, bytes: &[u8], compiled: Option<Arc<Path>>) -> Self {
        Self {
            module,
            bytes: bytes.into(),
            compiled,
            registrations: Arc::new(OnceLock::new()),
            kernels: Arc::from(Vec::new()),
            slice: None,
        }
    }

    /// The digest of the module's device slice: the module built with only its device-side
    /// registrations (every interface but the host-side `Schedule`, `Handler`, `Processor`,
    /// `Controller`, `KvPolicy` and `Probe`), whose code is all the code that can run while a
    /// device computes or a graph is captured. Two modules of the same slice compute alike on the
    /// devices whatever their host code does; the empty digest is the slice of a module that
    /// registers nothing device-side, and of no module. `None` for a module compiled from bytes
    /// whose build recorded no slice.
    pub fn slice(&self) -> Option<&str> {
        self.slice.as_deref()
    }

    /// This module, its device slice of digest `slice` ([`Module::slice`]), as the build of its
    /// bytes recorded it.
    #[must_use]
    pub fn with_slice(mut self, slice: &str) -> Self {
        self.slice = Some(Arc::from(slice));
        self
    }

    /// The `kernels` directories of the path packages the module was built from, each by its
    /// package's name: where the kernel sources its kernels name lie, which a process that
    /// computes with the module outside a deployment (a test, a tool) reads. A deployment's
    /// engines read the kernel sources its revision records instead. None for a module compiled
    /// from bytes ([`Module::new`]).
    pub fn kernel_directories(&self) -> &[(String, PathBuf)] {
        &self.kernels
    }

    /// The kernel sources of the path packages the module was built from
    /// ([`Module::kernel_directories`]): each file of their `kernels` directories as
    /// `(package, path in its kernels directory, bytes)`, in the directories' order.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when a directory or a file cannot be read.
    pub fn kernel_files(&self) -> Result<Vec<(String, String, Vec<u8>)>> {
        fn walk(
            root: &Path,
            directory: &Path,
            files: &mut Vec<(String, Vec<u8>)>,
        ) -> std::io::Result<()> {
            for entry in std::fs::read_dir(directory)? {
                let path = entry?.path();
                if path.is_dir() {
                    let unsourced = path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| evoserve::compute::UNSOURCED.contains(&name));
                    if !unsourced {
                        walk(root, &path, files)?;
                    }
                } else if let Ok(relative) = path.strip_prefix(root) {
                    files.push((
                        relative.to_string_lossy().into_owned(),
                        std::fs::read(&path)?,
                    ));
                }
            }
            Ok(())
        }

        let mut read = Vec::new();
        for (package, directory) in self.kernels.iter() {
            let mut files = Vec::new();
            walk(directory, directory, &mut files).map_err(|error| {
                Error::Load(format!("reading {}: {error}", directory.display()))
            })?;
            files.sort();
            read.extend(
                files
                    .into_iter()
                    .map(|(file, bytes)| (package.clone(), file, bytes)),
            );
        }
        Ok(read)
    }

    /// The bytes the module was compiled from: two modules of the same bytes compute the same.
    pub fn same_bytes(&self, other: &Self) -> bool {
        self.bytes == other.bytes
    }

    /// A module of `bytes` compiled as this one is: through its package cache's compiled code
    /// when it has one ([`Module::cached`]), in memory otherwise.
    pub(crate) fn alike(&self, bytes: &[u8]) -> Result<Self> {
        match &self.compiled {
            Some(cache) => Self::cached(bytes, cache),
            None => Self::new(bytes),
        }
    }

    /// Returns the sealed `(interface, key)` registration table declared by this module's `main`,
    /// instantiating it at most once across all clones of this compiled [`Module`].
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if instantiation or `main` fails.
    pub fn registrations(&self, budget: Budget) -> Result<&CoreRegistry<()>> {
        let result = self.registrations.get_or_init(|| {
            // Reading the registrations runs `main` alone: it is lent the services of every
            // host, and what it writes or reads of the deployment's series is none.
            let objects = Objects::new(
                Arc::new(crate::Unread),
                Arc::new(crate::Discard),
                Arc::new(crate::Unreachable),
            );
            let instance = Instance::new(self, objects, budget)?;
            let mut keys = CoreRegistry::new();
            let table = instance.table();
            for interface in table.interfaces() {
                for (key, _) in table.all(interface) {
                    let _ = keys.register(interface, key, ());
                }
            }
            keys.seal();
            Ok(keys)
        });
        result.as_ref().map_err(Clone::clone)
    }

    /// Instantiates this compiled module against `linker` in `store`.
    pub(crate) fn instantiate(
        &self,
        linker: &Linker<StoreState>,
        store: &mut Store<StoreState>,
    ) -> Result<wasmtime::Instance> {
        linker
            .instantiate(store, &self.module)
            .map_err(|error| Error::Load(format!("the module does not instantiate: {error}")))
    }
}

/// What every call the base makes into an instance runs within.
///
/// A call is armed with the whole budget when it starts, and armed again with it each time a
/// host object it calls delivers it a batch of the input it processes ([`rearm_budget`]): the
/// budget bounds the instance's work between two batches the host delivers, not over the call,
/// so a call that consumes an input of any length a batch at a time (a statement reading a table
/// through cursors) runs to its end while each batch is processed within the budget. A call that
/// receives no batch is bounded by one budget whole.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// Roughly the wasm instructions one call from the base may execute.
    pub fuel: u64,
    /// The bytes each module's linear memory may grow to.
    pub memory: usize,
    /// Wall-clock deadline per call in milliseconds (enforced by wasmtime epoch interruption).
    /// `0` disables the epoch deadline.
    pub deadline_ms: u64,
}

impl Budget {
    /// The budget of a model's instance on a rank (allows first-step kernel compilation).
    pub const MODEL: Budget = Budget {
        fuel: 20_000_000_000,
        memory: 1 << 30,
        deadline_ms: 120_000,
    };

    /// The budget of a daemon/controller/processor/handler instance.
    pub const DAEMON: Budget = Budget {
        fuel: 2_000_000_000,
        memory: 1 << 30,
        deadline_ms: 30_000,
    };

    /// The budget of a schedule instance.
    pub const SCHEDULE: Budget = Budget {
        fuel: 10_000_000,
        memory: 256 << 20,
        deadline_ms: 5_000,
    };

    /// Converts `deadline_ms` into non-zero epoch ticks (each tick = [`EPOCH_TICK_MS`] ms).
    pub(crate) fn epoch_ticks(self) -> Option<u64> {
        if self.deadline_ms == 0 {
            return None;
        }
        Some(self.deadline_ms.div_ceil(EPOCH_TICK_MS).max(1))
    }
}

/// One call through the core, as a probe sees it: the function and when it entered and returned.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    pub interface: String,
    pub key: String,
    pub method: u32,
    pub module: bool,
    pub start: Clock,
    pub end: Clock,
}

/// An observer of every span an instance closes.
pub(crate) type Observer = Box<dyn FnMut(&Span) + Send>;

/// Exported entrypoints of one instantiated wasm module living inside a [`Store`].
type MainFunc = TypedFunc<(i32, i32), i32>;
type InvokeFunc = TypedFunc<(u32, u32, u32, u32, u32), u64>;

#[derive(Clone)]
pub(crate) struct ModuleExports {
    pub(crate) memory: Memory,
    pub(crate) alloc: TypedFunc<u32, u32>,
    pub(crate) free: TypedFunc<(u32, u32), ()>,
    pub(crate) invoke: InvokeFunc,
    /// Optional fast-path invoke that frees `Ok(())` replies inside wasm and returns `0`,
    /// eliminating the `evoserve_free` host→guest crossing on `()`-returning calls.
    pub(crate) invoke_fast: Option<InvokeFunc>,
    /// Optional fast-path intra-instance `Kernel::launch(typed)` export that runs in 1 crossing
    /// instead of 3 (`alloc` + `invoke` + `free`).
    pub(crate) launch: Option<TypedFunc<(u32, u32, u32), u64>>,
}

impl ModuleExports {
    pub(crate) fn bind(
        instance: &wasmtime::Instance,
        store: &mut Store<StoreState>,
    ) -> Result<(Self, MainFunc)> {
        let memory = instance
            .get_memory(&mut *store, "memory")
            .ok_or_else(|| Error::Load("the module exports no memory".to_owned()))?;
        let export = |store: &mut Store<StoreState>, name: &str| {
            instance
                .get_func(&mut *store, name)
                .ok_or_else(|| Error::Load(format!("the module exports no `{name}`")))
        };
        let typed = |error: wasmtime::Error| Error::Load(format!("an export's signature: {error}"));

        let alloc = export(&mut *store, abi::ALLOC)?
            .typed(&*store)
            .map_err(typed)?;
        let free = export(&mut *store, abi::FREE)?
            .typed(&*store)
            .map_err(typed)?;
        let invoke = export(&mut *store, abi::INVOKE)?
            .typed(&*store)
            .map_err(typed)?;
        let invoke_fast = instance
            .get_func(&mut *store, "evoserve_invoke_fast")
            .and_then(|func| func.typed(&*store).ok());
        let launch = instance
            .get_func(&mut *store, "evoserve_launch")
            .and_then(|func| func.typed(&*store).ok());
        let main: TypedFunc<(i32, i32), i32> = export(&mut *store, abi::MAIN)?
            .typed(&*store)
            .map_err(typed)?;

        Ok((
            Self {
                memory,
                alloc,
                free,
                invoke,
                invoke_fast,
                launch,
            },
            main,
        ))
    }
}

/// The `Store`'s data shared by both `builtins` and `deployment` instances inside a `Registry`.
pub(crate) struct StoreState {
    pub(crate) objects: Objects,
    pub(crate) table: CoreRegistry<Entry>,
    /// Which origin is currently current `main` or executing an active frame.
    pub(crate) active_origin: Origin,
    /// The number in `objects` of each origin's module instance, by origin (`Builtin`,
    /// `Deployment`): each instance has a handle table of its own, so an instance reaches only
    /// the handles lent to it or made by it.
    instances: [usize; 2],
    /// Exported handles of the instantiated modules, indexed by [`Origin`]. Each is shared by
    /// reference within the store: a [`ModuleExports`] holds wasmtime function types, whose
    /// clone and drop count references on the engine's shared type registry, which every thread
    /// that calls a module of the process updates; a call takes the store's own `Arc` instead.
    pub(crate) builtins_exports: Option<Arc<ModuleExports>>,
    pub(crate) deployment_exports: Option<Arc<ModuleExports>>,
    /// Text of the last boundary error read by `evoserve::error`.
    pub(crate) error: String,
    /// Panic text reported by `evoserve::panic` right before a wasm trap.
    pub(crate) panic: Option<String>,
    /// Named boundary fault that aborted the call in progress (`NoHandle`, `WrongInterface`,
    /// `ReadOnly`, `Aliased`, `Sealed`).
    pub(crate) fault: Option<Fault>,
    /// Remaining wasm-only execution time for the active call in epoch ticks (`None` when
    /// `deadline_ms == 0`). Host time spent inside base imports (reading checkpoint files, GPU
    /// copies, collectives) is excluded per the architecture documentation using the shared coarse-grained
    /// `EPOCH` counter so boundary hooks perform zero `Instant::now()` calls.
    pub(crate) wasm_remaining_ticks: Option<u64>,
    /// Engine epoch observed when control last entered wasm execution for the active call.
    pub(crate) wasm_entered_epoch: Option<u64>,
    /// The budget the active call was armed with, which a host object's delivery re-arms
    /// ([`rearm_budget`]); `None` before the first call.
    pub(crate) budget: Option<Budget>,
    pub(crate) limits: StoreLimits,
    pub(crate) observer: Option<Observer>,
    /// Every registration the modules' `main`s made, in order: what an instance of a module
    /// loaded again must register again (`crate::Registry::reinstantiate_deployment`).
    pub(crate) registered: Vec<(String, String, Entry)>,
    /// The key of the innermost kernel of the deployment's module whose call a trap unwound in
    /// the call in progress: the registration the trap is the fault of, whatever registration
    /// the base called.
    pub(crate) unwound: Option<String>,
    /// The mount point of every path a registration was made at, on the permission map: what a
    /// decision in progress holds a share of, and what a replacement needs the whole of
    /// ([`MountTable`]).
    pub(crate) mount_table: MountTable,
    /// The registration each implementation number of [`Self::mount_table`] names, in the order
    /// the modules' `main`s made them.
    pub(crate) implementations: Vec<Entry>,
    /// The registrations whose calls are in progress, the outermost first: a call into one of
    /// them is refused, since its implementation is borrowed by the call in progress.
    pub(crate) calls: Vec<Entry>,
}

impl StoreState {
    pub(crate) fn exports(&self, origin: Origin) -> Option<Arc<ModuleExports>> {
        match origin {
            Origin::Builtin => self.builtins_exports.clone(),
            Origin::Deployment => self.deployment_exports.clone(),
        }
    }

    /// The linear memory of `origin`'s module instance: a handle into the store, read without
    /// taking its exports.
    pub(crate) fn memory(&self, origin: Origin) -> Option<Memory> {
        let exports = match origin {
            Origin::Builtin => self.builtins_exports.as_deref(),
            Origin::Deployment => self.deployment_exports.as_deref(),
        };
        exports.map(|exports| exports.memory)
    }

    /// The number in `objects` of `origin`'s module instance.
    pub(crate) fn instance(&self, origin: Origin) -> usize {
        self.instances[origin as usize]
    }

    /// Makes `origin`'s module instance the one whose code runs: its exports serve the
    /// boundary's imports, and its handle table is the only one a call reaches.
    pub(crate) fn activate(&mut self, origin: Origin) {
        self.active_origin = origin;
        let instance = self.instance(origin);
        self.objects.enter(instance);
    }

    /// Gives `origin`'s module a handle table of its own for the instance about to run its
    /// `main`, lent the store's services until it ends: what an instance of the module that
    /// ended held ends with it.
    fn renew(&mut self, origin: Origin) -> Result<()> {
        self.objects.exit(self.instance(origin));
        let instance = self.objects.instantiate().map_err(|fault| {
            Error::Load(format!(
                "the store's services do not fit a new instance: {fault}"
            ))
        })?;
        self.instances[origin as usize] = instance;
        Ok(())
    }
}

thread_local! {
    /// Boundary crossings on this thread since [`take_crossings`] last read them.
    static CROSSINGS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Whether the host object being called on this thread delivered a batch of the input its
    /// caller processes ([`rearm_budget`]).
    static REARMED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

// NAME-PENDING: `rearm_budget`.
/// Called by a host object's implementation while it serves a call from an instance: the call
/// delivers the instance a batch of the input the instance's call processes (the next rows of a
/// table it reads through a cursor), and the instance's call is armed again with its whole
/// budget once the object returns. A budget then bounds the work an instance does between two
/// deliveries, so a call that consumes an input of any length, a batch at a time, runs while each
/// batch is processed within the budget; a call that receives nothing is bounded as before.
pub fn rearm_budget() {
    REARMED.set(true);
}

/// The crossings of the module boundary the calling thread made since it last asked.
pub fn take_crossings() -> u64 {
    CROSSINGS.replace(0)
}

/// Creates a fresh [`Store`] configured with fuel metering, epoch interruption, memory limits,
/// and boundary crossing instrumentation.
pub(crate) fn new_store(objects: Objects, budget: Budget) -> Result<Store<StoreState>> {
    let engine = crate::engine()?;
    let state = StoreState {
        objects,
        table: CoreRegistry::new(),
        active_origin: Origin::Builtin,
        // Table 0 is the base's own: no module instance reaches it.
        instances: [0; 2],
        builtins_exports: None,
        deployment_exports: None,
        error: String::new(),
        panic: None,
        fault: None,
        wasm_remaining_ticks: None,
        wasm_entered_epoch: None,
        budget: None,
        limits: StoreLimitsBuilder::new()
            .memory_size(budget.memory)
            .memories(16)
            .instances(16)
            .build(),
        observer: None,
        registered: Vec::new(),
        unwound: None,
        mount_table: MountTable::new(),
        implementations: Vec::new(),
        calls: Vec::new(),
    };
    let mut store = Store::new(engine, state);
    store.limiter(|state| &mut state.limits);
    store.epoch_deadline_callback(|mut store| {
        let state = store.data_mut();
        if let Some(remaining_ticks) = state.wasm_remaining_ticks.as_mut() {
            let now = crate::current_epoch_acquire();
            if let Some(entered) = state.wasm_entered_epoch.replace(now) {
                let elapsed = now.saturating_sub(entered);
                *remaining_ticks = remaining_ticks.saturating_sub(elapsed);
            }
            if *remaining_ticks == 0 {
                state.fault = Some(Fault::EpochTimeout);
                return Err(wasmtime::Error::msg(Fault::EpochTimeout.to_string()));
            }
            Ok(wasmtime::UpdateDeadline::Continue(*remaining_ticks))
        } else {
            Ok(wasmtime::UpdateDeadline::Continue(u64::MAX / 2))
        }
    });
    store.call_hook(|mut store, hook| {
        match hook {
            CallHook::CallingWasm | CallHook::ReturningFromHost => {
                if matches!(hook, CallHook::CallingWasm) {
                    CROSSINGS.set(CROSSINGS.get() + 1);
                }
                let state = store.data_mut();
                if let Some(remaining_ticks) = state.wasm_remaining_ticks {
                    if remaining_ticks == 0 {
                        state.fault = Some(Fault::EpochTimeout);
                        return Err(wasmtime::Error::msg(Fault::EpochTimeout.to_string()));
                    }
                    state.wasm_entered_epoch = Some(crate::current_epoch());
                }
            }
            CallHook::CallingHost | CallHook::ReturningFromWasm => {
                if matches!(hook, CallHook::CallingHost) {
                    CROSSINGS.set(CROSSINGS.get() + 1);
                }
                let state = store.data_mut();
                if let Some(entered) = state.wasm_entered_epoch.take()
                    && let Some(remaining_ticks) = state.wasm_remaining_ticks.as_mut()
                {
                    let elapsed = crate::current_epoch().saturating_sub(entered);
                    *remaining_ticks = remaining_ticks.saturating_sub(elapsed);
                }
            }
        }
        Ok(())
    });
    Ok(store)
}

/// Arms fuel and epoch deadline for one call into `store`.
pub(crate) fn arm_budget(store: &mut Store<StoreState>, budget: Budget) -> Result<()> {
    store
        .set_fuel(budget.fuel)
        .map_err(|error| Error::Ended(format!("setting the call's fuel: {error}")))?;
    store.data_mut().budget = Some(budget);
    match budget.epoch_ticks() {
        Some(ticks) => {
            let state = store.data_mut();
            state.wasm_remaining_ticks = Some(ticks);
            state.wasm_entered_epoch = None;
            store.set_epoch_deadline(ticks);
        }
        None => {
            let state = store.data_mut();
            state.wasm_remaining_ticks = None;
            state.wasm_entered_epoch = None;
            store.set_epoch_deadline(u64::MAX / 2);
        }
    }
    Ok(())
}

/// Process-wide pre-linked `evoserve` boundary import linker shared across instantiations.
pub(crate) fn shared_linker() -> Result<&'static Linker<StoreState>> {
    static LINKER: OnceLock<std::result::Result<Linker<StoreState>, String>> = OnceLock::new();
    let linker = LINKER.get_or_init(|| {
        let engine = crate::engine().map_err(|error| error.to_string())?;
        let mut linker = Linker::new(engine);
        link(&mut linker).map_err(|error| format!("linking: {error}"))?;
        Ok(linker)
    });
    linker.as_ref().map_err(|error| Error::Load(error.clone()))
}

/// Runs a module's `main` under `origin` and `budget`, recording its exports in `store`.
pub(crate) fn instantiate_and_run_main(
    store: &mut Store<StoreState>,
    linker: &Linker<StoreState>,
    module: &Module,
    origin: Origin,
    budget: Budget,
) -> Result<ModuleExports> {
    arm_budget(store, budget)?;
    let instance = module.instantiate(linker, store)?;
    let (exports, main) = ModuleExports::bind(&instance, store)?;

    let shared = Some(Arc::new(exports.clone()));
    match origin {
        Origin::Builtin => store.data_mut().builtins_exports = shared,
        Origin::Deployment => store.data_mut().deployment_exports = shared,
    }
    store.data_mut().renew(origin)?;
    store.data_mut().activate(origin);
    store.data_mut().fault = None;
    store.data_mut().panic = None;

    let code = main.call(&mut *store, (0, 0)).map_err(|error| {
        match classify_trap(store.data_mut(), &error) {
            Error::Fault(fault) => Error::Load(format!("the module's main faulted: {fault}")),
            Error::Ended(reason) => Error::Load(format!("the module's main: {reason}")),
            other => other,
        }
    })?;
    if code != 0 {
        return Err(Error::Load(format!("the module's main returned {code}")));
    }
    Ok(exports)
}

/// A standalone single-module instance (convenience wrapper used by tests and module inspection).
pub struct Instance {
    store: Store<StoreState>,
    exports: ModuleExports,
    budget: Budget,
    ended: Option<Error>,
}

impl Instance {
    /// Instantiates `module` with `objects`, runs its `main`, and seals its registration table.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if compilation, linking, or `main` fails.
    pub fn new(module: &Module, objects: Objects, budget: Budget) -> Result<Self> {
        let linker = shared_linker()?;
        let mut store = new_store(objects, budget)?;
        let exports =
            instantiate_and_run_main(&mut store, linker, module, Origin::Deployment, budget)?;
        store.data_mut().table.seal();

        Ok(Self {
            store,
            exports,
            budget,
            ended: None,
        })
    }

    /// The sealed registration table populated by `main`.
    pub fn table(&self) -> &CoreRegistry<Entry> {
        &self.store.data().table
    }

    /// Mutable access to the registration table (for `unregister`).
    pub fn table_mut(&mut self) -> &mut CoreRegistry<Entry> {
        &mut self.store.data_mut().table
    }

    /// The instance's base objects and handle table.
    pub fn objects(&self) -> &Objects {
        &self.store.data().objects
    }

    /// Mutable access to the instance's base objects and handle table.
    pub fn objects_mut(&mut self) -> &mut Objects {
        &mut self.store.data_mut().objects
    }

    /// Hands every span closed by calls into this instance to `observer`.
    pub fn observe(&mut self, observer: impl FnMut(&Span) + Send + 'static) {
        self.store.data_mut().observer = Some(Box::new(observer));
    }

    /// Why this instance ended, if it did.
    pub fn ended(&self) -> Option<String> {
        self.ended.as_ref().map(ToString::to_string)
    }

    /// Invokes method `method` of the implementation of `interface` covering `key` on `input`.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        if let Some(ended) = &self.ended {
            return Err(ended.clone());
        }
        let observed = self.store.data().observer.is_some();
        let (path, entry) = self
            .store
            .data()
            .table
            .resolve_with_path(interface, key)
            .map(|(path, entry)| (observed.then(|| path.to_owned()), *entry))
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;

        arm_budget(&mut self.store, self.budget)?;
        self.store.data_mut().activate(entry.origin);
        self.store.data_mut().fault = None;
        self.store.data_mut().panic = None;

        let start = observed.then(Clock::now);
        let result = exchange_respond(&mut self.store, &self.exports, entry, method, input);
        if let Some(start) = start {
            let span = Span {
                interface: interface.to_owned(),
                key: path.unwrap_or_default(),
                method,
                module: true,
                start,
                end: Clock::now(),
            };
            observe(self.store.data_mut(), &span);
        }

        match result {
            Ok(outcome) => outcome,
            Err(error) => {
                let classified = classify_trap(self.store.data_mut(), &error);
                self.ended = Some(classified.clone());
                Err(classified)
            }
        }
    }

    /// [`Self::invoke`] encoding `arguments` and decoding `R`.
    pub fn call<A: Serialize, R: DeserializeOwned>(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        arguments: &A,
    ) -> Result<R> {
        let input = abi::encode(arguments).map_err(|error| Error::Call(error.to_string()))?;
        let output = self.invoke(interface, key, method, &input)?;

        abi::decode(&output).map_err(|error| {
            let reason = format!("{interface}::{method} at `{key}` responded {error}");
            let ended = Error::Ended(reason);
            self.ended = Some(ended.clone());
            ended
        })
    }
}

/// Bounds-checked slice view directly into linear memory without copying.
fn memory_slice(data: &[u8], pointer: u32, len: u32) -> wasmtime::Result<&[u8]> {
    let start = pointer as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or_else(|| wasmtime::Error::msg("out of bounds memory access"))?;
    data.get(start..end)
        .ok_or_else(|| wasmtime::Error::msg("out of bounds memory access"))
}

/// Writes `input` into `exports`'s linear memory (skipping `alloc` for empty inputs), invokes
/// `entry::method`, and reads the raw reply bytes (skipping `free` when `evoserve_invoke_fast`
/// collapses an `Ok(())` reply inside wasm).
pub(crate) fn exchange(
    mut ctx: impl AsContextMut<Data = StoreState>,
    exports: &ModuleExports,
    entry: Entry,
    method: u32,
    input: &[u8],
) -> wasmtime::Result<Vec<u8>> {
    let (pointer, len) = if input.is_empty() {
        (0, 0)
    } else {
        let len = u32::try_from(input.len())?;
        let pointer = exports.alloc.call(&mut ctx, len)?;
        exports.memory.write(&mut ctx, pointer as usize, input)?;
        (pointer, len)
    };

    let packed = if let Some(invoke_fast) = &exports.invoke_fast {
        let packed = invoke_fast.call(
            &mut ctx,
            (entry.dispatch, entry.entry, method, pointer, len),
        )?;
        if packed == 0 {
            return Ok(vec![0]);
        }
        packed
    } else {
        exports.invoke.call(
            &mut ctx,
            (entry.dispatch, entry.entry, method, pointer, len),
        )?
    };

    let (reply_ptr, reply_len) = abi::unpack(packed);
    let reply = if reply_len == 0 {
        Vec::new()
    } else {
        memory_slice(exports.memory.data(&ctx), reply_ptr, reply_len)?.to_vec()
    };
    if reply_ptr != 0 || reply_len != 0 {
        exports.free.call(&mut ctx, (reply_ptr, reply_len))?;
    }

    Ok(reply)
}

/// Variant of [`exchange`] that decodes the `Result<T, String>` envelope directly from linear
/// memory before freeing, avoiding the second copy in [`respond`] and allocating/crossing nothing
/// for `()`-returning calls.
fn exchange_respond(
    mut ctx: impl AsContextMut<Data = StoreState>,
    exports: &ModuleExports,
    entry: Entry,
    method: u32,
    input: &[u8],
) -> wasmtime::Result<Result<Vec<u8>>> {
    let (pointer, len) = if input.is_empty() {
        (0, 0)
    } else {
        let len = u32::try_from(input.len())?;
        let pointer = exports.alloc.call(&mut ctx, len)?;
        exports.memory.write(&mut ctx, pointer as usize, input)?;
        (pointer, len)
    };

    let packed = if let Some(invoke_fast) = &exports.invoke_fast {
        let packed = invoke_fast.call(
            &mut ctx,
            (entry.dispatch, entry.entry, method, pointer, len),
        )?;
        if packed == 0 {
            return Ok(Ok(Vec::new()));
        }
        packed
    } else {
        exports.invoke.call(
            &mut ctx,
            (entry.dispatch, entry.entry, method, pointer, len),
        )?
    };

    let (reply_ptr, reply_len) = abi::unpack(packed);
    let outcome = respond(memory_slice(
        exports.memory.data(&ctx),
        reply_ptr,
        reply_len,
    )?);
    if reply_ptr != 0 || reply_len != 0 {
        exports.free.call(&mut ctx, (reply_ptr, reply_len))?;
    }

    Ok(outcome)
}

/// The value of a reply `Result<T, String>`: the bytes of `T`, or the implementation's error.
pub(crate) fn respond(message: &[u8]) -> Result<Vec<u8>> {
    match message.split_first() {
        Some((0, value)) => Ok(if value.is_empty() {
            Vec::new()
        } else {
            value.to_vec()
        }),
        Some((1, error)) => Err(Error::Call(
            abi::decode::<String>(error).unwrap_or_else(|error| error.to_string()),
        )),
        _ => Err(Error::Ended("a reply that is no result".to_owned())),
    }
}

/// Classifies a wasmtime trap into a typed [`Error::Fault`] or [`Error::Ended`].
pub(crate) fn classify_trap(state: &mut StoreState, error: &wasmtime::Error) -> Error {
    if let Some(fault) = state.fault.take() {
        return Error::Fault(fault);
    }
    if let Some(panic) = state.panic.take() {
        return Error::Ended(format!("the package panicked: {panic}"));
    }
    match error.downcast_ref::<wasmtime::Trap>() {
        Some(wasmtime::Trap::OutOfFuel) => Error::Fault(Fault::OutOfFuel),
        Some(wasmtime::Trap::Interrupt) => Error::Fault(Fault::EpochTimeout),
        Some(trap) => Error::Ended(format!("it trapped: {trap}")),
        None => Error::Ended(format!("{error:#}")),
    }
}

/// Hands `span` to the store's observer.
pub(crate) fn observe(state: &mut StoreState, span: &Span) {
    if let Some(observer) = state.observer.as_mut() {
        observer(span);
    }
}

/// Returns the cached [`ModuleExports`] for the currently active wasm instance.
fn active_exports(caller: &Caller<'_, StoreState>) -> Option<Arc<ModuleExports>> {
    caller.data().exports(caller.data().active_origin)
}

/// Returns the linear memory of the currently executing module, using cached exports first.
fn active_memory(caller: &mut Caller<'_, StoreState>) -> wasmtime::Result<Memory> {
    if let Some(memory) = caller.data().memory(caller.data().active_origin) {
        return Ok(memory);
    }
    caller
        .get_export("memory")
        .and_then(|export| export.into_memory())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no memory"))
}

/// Allocates and copies `bytes` into the calling module's linear memory, returning packed `(ptr, len)`.
///
/// Empty slices return `0` (`pack(0, 0)`) directly without calling `evoserve_alloc`: the guest's
/// `abi::guest::take(0)` returns an empty `Vec` without calling `evoserve_free`.
fn give(caller: &mut Caller<'_, StoreState>, bytes: &[u8]) -> wasmtime::Result<u64> {
    if bytes.is_empty() {
        return Ok(0);
    }
    let len = u32::try_from(bytes.len())?;
    let pointer = match active_exports(caller) {
        Some(exports) => exports.alloc.call(&mut *caller, len)?,
        None => {
            let alloc: TypedFunc<u32, u32> = caller
                .get_export(abi::ALLOC)
                .and_then(|export| export.into_func())
                .ok_or_else(|| wasmtime::Error::msg("the module exports no allocator"))?
                .typed(&*caller)?;
            alloc.call(&mut *caller, len)?
        }
    };
    let memory = active_memory(caller)?;
    if pointer >= 0x8000_0000 {
        return Err(wasmtime::Error::msg(
            "guest reply allocation pointer exceeds 2 GiB inline-reply boundary",
        ));
    }
    memory.write(&mut *caller, pointer as usize, bytes)?;

    Ok(abi::pack(pointer, len))
}

/// Encodes a unit (`[]` / `[0]`) or short (`1..=7`-byte) base-object reply directly inside the
/// `i64` return register of `evoserve::object`, bypassing `evoserve_alloc` + `memory.write` +
/// `evoserve_free`.
///
/// Encoding layout (matches `evoserve::base::decode_inline_object_reply`):
/// - `0`: `Ok(())` (`[0u8]` envelope)
/// - top byte `0x81..=0x87`: `len = tag & 0x07` raw reply bytes stored little-endian in bits `0..56`
/// - `-1` (`0xFF..FF`): reserved for `abi::FAILED`
/// - positive non-zero (`bit 63 == 0`): `abi::pack(ptr, len)` heap buffer in guest linear memory
#[inline]
fn encode_inline_object_reply(reply: &[u8]) -> Option<i64> {
    if reply.is_empty() || reply == [0] {
        return Some(0);
    }
    if reply.len() <= 7 {
        let mut raw = [0u8; 8];
        raw[..reply.len()].copy_from_slice(reply);
        raw[7] = 0x80 | (reply.len() as u8);
        return Some(u64::from_le_bytes(raw) as i64);
    }
    None
}

/// Records an application error for `evoserve::error` and returns [`abi::FAILED`].
fn failed(caller: &mut Caller<'_, StoreState>, error: String) -> i32 {
    caller.data_mut().error = error;
    abi::FAILED
}

/// Records a boundary [`Fault`] and returns a wasmtime trap immediately aborting the call.
fn fault_trap(caller: &mut Caller<'_, StoreState>, fault: Fault) -> wasmtime::Error {
    let message = fault.to_string();
    caller.data_mut().fault = Some(fault);
    wasmtime::Error::msg(message)
}

/// Checks the module `bytes` before anything compiles, reads or keeps code of them: they speak
/// the encodings of this base's SDK (a module speaks those of the SDK it was built against, and
/// only one of this base's SDK reads and writes what this base does), and they import only from
/// `"evoserve"`, as the bytes themselves state it.
///
/// # Errors
///
/// [`Error::Load`] for bytes that do not parse, another SDK's ABI identity, or an import
/// outside `"evoserve"`.
fn checked(bytes: &[u8]) -> Result<()> {
    let built = identity(bytes)?;
    if built.as_deref() != Some(abi::IDENTITY) {
        return Err(Error::Load(format!(
            "the module was built against the SDK of ABI identity {}, and this base speaks \
             {}: build it again from the base's SDK",
            built.as_deref().unwrap_or("none"),
            abi::IDENTITY
        )));
    }

    let malformed = |error: wasmparser::BinaryReaderError| {
        Error::Load(format!("the module does not parse: {error}"))
    };
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let wasmparser::Payload::ImportSection(section) = payload.map_err(malformed)? else {
            continue;
        };
        for import in section.into_imports() {
            let import = import.map_err(malformed)?;
            if import.module != abi::IMPORTS {
                return Err(Error::Load(format!(
                    "the module imports `{}::{}`, which is forbidden (only `{}` imports are \
                     allowed)",
                    import.module,
                    import.name,
                    abi::IMPORTS
                )));
            }
        }
    }
    Ok(())
}

/// The ABI identity of the SDK `bytes` was built against: its custom section
/// [`abi::IDENTITY_SECTION`] as text, `None` for a module that holds none.
///
/// # Errors
///
/// [`Error::Load`] for bytes that do not parse as a module.
fn identity(bytes: &[u8]) -> Result<Option<String>> {
    for payload in wasmparser::Parser::new(0).parse_all(bytes) {
        let payload =
            payload.map_err(|error| Error::Load(format!("the module does not parse: {error}")))?;
        if let wasmparser::Payload::CustomSection(section) = payload
            && section.name() == abi::IDENTITY_SECTION
        {
            return Ok(Some(String::from_utf8_lossy(section.data()).into_owned()));
        }
    }
    Ok(None)
}

/// The kind and the 128-bit value of one [`ARG_ENTRY`]-byte entry (`evoserve::abi::ArgEntry`).
fn entry_of(entry: &[u8; ARG_ENTRY]) -> (u32, u128) {
    let mut kind = [0; 4];
    kind.copy_from_slice(&entry[..4]);
    let mut value = [0; 16];
    value.copy_from_slice(&entry[8..]);
    (u32::from_le_bytes(kind), u128::from_le_bytes(value))
}

/// Validates raw [`ARG_ENTRY`] argument kinds and checks every referenced handle in the calling
/// instance's `evoserve_core::Handles` table directly from linear memory without allocating
/// `Vec<Argument>`: tensors read or written together, and objects lent to read.
fn check_raw_operator_arguments(
    data: &[u8],
    handles: &evoserve_core::Handles<crate::objects::ObjectEntry>,
    pointer: u32,
    count: u32,
) -> wasmtime::Result<std::result::Result<(), Fault>> {
    const INLINE_BORROWS: usize = 16;

    let total_bytes = count
        .checked_mul(ARG_ENTRY as u32)
        .ok_or_else(|| wasmtime::Error::msg("argument list byte length overflow"))?;
    let bytes = memory_slice(data, pointer, total_bytes)?;

    let mut inline = [(0 as Handle, Access::Read); INLINE_BORROWS];
    let mut len = 0usize;
    let mut overflow: Option<Vec<(Handle, Access)>> = None;

    for entry in bytes.as_chunks::<ARG_ENTRY>().0 {
        let (kind, value) = entry_of(entry);

        let borrow = match ArgKind::of(kind) {
            Some(ArgKind::Read) => (value as u32, Access::Read),
            Some(ArgKind::Write | ArgKind::Clobber) => (value as u32, Access::Write),
            Some(ArgKind::Borrow) => {
                let handle = value as u32;
                let checked = handles
                    .interface_of(handle)
                    .and_then(|interface| handles.check(handle, interface, Access::Read).map(drop));
                if let Err(fault) = checked {
                    return Ok(Err(fault));
                }
                continue;
            }
            Some(ArgKind::Float | ArgKind::Integer | ArgKind::Output | ArgKind::Text) => continue,
            None => return Err(wasmtime::Error::msg(format!("an argument of kind {kind}"))),
        };
        if let Some(vec) = overflow.as_mut() {
            vec.push(borrow);
        } else if len < INLINE_BORROWS {
            inline[len] = borrow;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(count as usize);
            vec.extend_from_slice(&inline);
            vec.push(borrow);
            overflow = Some(vec);
        }
    }

    if let Some(vec) = overflow {
        Ok(handles.borrow(Objects::TENSOR_INTERFACE, &vec))
    } else if len == 0 {
        Ok(Ok(()))
    } else {
        Ok(handles.borrow(Objects::TENSOR_INTERFACE, &inline[..len]))
    }
}

/// Decodes operator call arguments from `entries` directly out of the caller's linear memory.
fn decode_arguments(
    caller: &mut Caller<'_, StoreState>,
    memory: &Memory,
    pointer: u32,
    count: u32,
) -> wasmtime::Result<(Vec<Argument>, Vec<u32>)> {
    let total_bytes = count
        .checked_mul(ARG_ENTRY as u32)
        .ok_or_else(|| wasmtime::Error::msg("argument list byte length overflow"))?;
    let data = memory.data(&*caller);
    let bytes = memory_slice(data, pointer, total_bytes)?;
    let mut arguments = Vec::with_capacity(count as usize);
    let mut outputs = Vec::new();

    for entry in bytes.as_chunks::<ARG_ENTRY>().0 {
        let (kind, value) = entry_of(entry);

        arguments.push(match ArgKind::of(kind) {
            Some(ArgKind::Read) => Argument::Read(value as u32),
            Some(ArgKind::Write) => Argument::Write(value as u32),
            Some(ArgKind::Clobber) => Argument::Clobber(value as u32),
            Some(ArgKind::Borrow) => Argument::Borrow(value as u32),
            Some(ArgKind::Float) => Argument::Float(f64::from_bits(value as u64)),
            Some(ArgKind::Integer) => Argument::Integer(value as i128),
            Some(ArgKind::Output) => {
                outputs.push(value as u32);
                Argument::Output
            }
            Some(ArgKind::Text) => {
                let (text_ptr, text_len) = abi::unpack(value as u64);
                let slice = memory_slice(data, text_ptr, text_len)?;
                Argument::Text(std::str::from_utf8(slice)?.to_owned())
            }
            None => return Err(wasmtime::Error::msg(format!("an argument of kind {kind}"))),
        });
    }
    Ok((arguments, outputs))
}

/// Invokes a registered wasm kernel in the SAME instance via method 0 (`launch(typed)`).
///
/// Uses the guest's `evoserve_launch` fast-path export when present so intra-instance dispatch
/// completes in 1 boundary crossing (zero host `alloc`/`memory.write`/`free` crossings on
/// `Ok(())`), falling back to stack-encoded `alloc` + `invoke` + `free` for older modules.
fn launch_same_instance(
    caller: &mut Caller<'_, StoreState>,
    entry: Entry,
    typed: u32,
) -> wasmtime::Result<std::result::Result<(), String>> {
    let Some(exports) = caller.data().exports(entry.origin) else {
        return Ok(Err("target module exports are unavailable".to_owned()));
    };

    let previous = caller.data().active_origin;
    caller.data_mut().activate(entry.origin);

    let outcome = (|| -> wasmtime::Result<std::result::Result<(), String>> {
        let packed = if let Some(launch) = &exports.launch {
            let packed = launch.call(&mut *caller, (entry.dispatch, entry.entry, typed))?;
            if packed == 0 {
                return Ok(Ok(()));
            }
            packed
        } else {
            let mut encoded = [0u8; 10];
            let input = postcard::to_slice(&u64::from(typed), &mut encoded)
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
            let len = input.len() as u32;
            let pointer = exports.alloc.call(&mut *caller, len)?;
            exports
                .memory
                .write(&mut *caller, pointer as usize, input)?;
            exports
                .invoke
                .call(&mut *caller, (entry.dispatch, entry.entry, 0, pointer, len))?
        };
        let (reply_ptr, reply_len) = abi::unpack(packed);
        let result = match memory_slice(exports.memory.data(&*caller), reply_ptr, reply_len)?
            .split_first()
        {
            Some((0, _)) => Ok(()),
            Some((1, error)) => {
                Err(abi::decode::<String>(error).unwrap_or_else(|err| err.to_string()))
            }
            _ => Err("a reply that is no result".to_owned()),
        };
        if reply_ptr != 0 || reply_len != 0 {
            exports.free.call(&mut *caller, (reply_ptr, reply_len))?;
        }
        Ok(result)
    })();

    caller.data_mut().activate(previous);
    outcome
}

/// Invokes a registered wasm kernel in ANOTHER instance (e.g. `builtins` model calling
/// `deployment` kernel) via method 1 (`launch_arguments(Vec<Argument>) -> Vec<u32>`).
///
/// The callee is another module instance, with a handle table of its own: each handle argument
/// is lent on to it for the call (`Objects::reborrow`), under a handle of the callee's table, with
/// the access its kind states, so the callee reaches the arguments and nothing else the caller
/// holds, and the caller reaches none of them while the callee runs. When the call returns, or
/// traps, the tensors the callee made for its outputs become the caller's (`Objects::transfer`),
/// under handles of the caller's table, the arguments are the caller's again
/// (`Objects::inherit`), and what else was lent for the call ends (`Handles::unnest`).
fn launch_cross_instance(
    caller: &mut Caller<'_, StoreState>,
    caller_mem: &Memory,
    entry: Entry,
    arguments: &[Argument],
    outputs: &[u32],
    key: &str,
) -> wasmtime::Result<std::result::Result<(), String>> {
    let Some(exports) = caller.data().exports(entry.origin) else {
        return Ok(Err("target module exports are unavailable".to_owned()));
    };
    let previous = caller.data().active_origin;
    let here = caller.data().objects.current();
    let there = caller.data().instance(entry.origin);

    // The callee's call begins: what is lent to it from here on ends when it returns.
    caller.data_mut().objects.enter(there);
    caller.data_mut().objects.handles_mut().nest();

    // Each argument is lent on under the callee's handle, which its list names instead.
    let mut lent: Vec<(Handle, Handle)> = Vec::new();
    let mut listed = Vec::with_capacity(arguments.len());
    for argument in arguments {
        let (handle, access) = match argument {
            Argument::Read(handle) | Argument::Borrow(handle) => (*handle, Access::Read),
            Argument::Write(handle) | Argument::Clobber(handle) => (*handle, Access::Write),
            other => {
                listed.push(other.clone());
                continue;
            }
        };
        // The same instance calls itself through its argument list: its handles are the
        // callee's.
        if here == there {
            listed.push(argument.clone());
            continue;
        }
        // A handle named twice is read twice (the borrow check refused a written alias): it is
        // lent on once.
        let callee_handle = match lent.iter().find(|(named, _)| *named == handle) {
            Some((_, callee_handle)) => *callee_handle,
            None => {
                let state = caller.data_mut();
                match state.objects.reborrow(here, there, handle, access) {
                    Ok(callee_handle) => {
                        lent.push((handle, callee_handle));
                        callee_handle
                    }
                    Err(fault) => {
                        inherit(state, (here, there), &lent);
                        state.activate(previous);
                        return Err(fault_trap(caller, fault));
                    }
                }
            }
        };
        listed.push(match argument {
            Argument::Read(_) => Argument::Read(callee_handle),
            Argument::Write(_) => Argument::Write(callee_handle),
            Argument::Clobber(_) => Argument::Clobber(callee_handle),
            _ => Argument::Borrow(callee_handle),
        });
    }
    let input = abi::encode(&listed).map_err(|error| wasmtime::Error::msg(error.to_string()))?;

    caller.data_mut().activate(entry.origin);
    let reply = exchange_respond(&mut *caller, &exports, entry, 1, &input);

    let made = reply.map(|reply| {
        let bytes = reply.map_err(|error| error.to_string())?;
        let made: Vec<u32> = abi::decode(&bytes).map_err(|error| error.to_string())?;
        match made.len() == outputs.len() {
            true => Ok(made),
            false => Err(format!(
                "the kernel at `{key}` made {} tensors for {} outputs",
                made.len(),
                outputs.len()
            )),
        }
    });

    // The call ended: the tensors it made for the outputs become the caller's, the arguments
    // come back, and what else was lent for it ends with it.
    let state = caller.data_mut();
    let mut given = Vec::new();
    let mut refused = None;
    if let Ok(Ok(made)) = &made {
        for &handle in made {
            if here == there {
                given.push(handle);
                continue;
            }
            match state.objects.transfer(there, here, handle) {
                Ok(caller_handle) => given.push(caller_handle),
                Err(fault) => {
                    refused = Some(format!(
                        "the kernel at `{key}` returned tensor {handle} for an output, which is \
                         no tensor it made: {fault}"
                    ));
                    break;
                }
            }
        }
    }
    inherit(state, (here, there), &lent);
    state.activate(previous);

    let made = match made? {
        Ok(made) => made,
        Err(error) => return Ok(Err(error)),
    };
    if let Some(refusal) = refused {
        // The outputs the callee did make are no tensor of the caller's failed call.
        let handles = state.objects.handles_mut();
        for handle in given {
            let _ = handles.take(handle, Objects::TENSOR_INTERFACE);
        }
        return Ok(Err(refusal));
    }
    debug_assert_eq!(made.len(), given.len());
    for (address, handle) in outputs.iter().zip(given) {
        caller_mem.write(&mut *caller, *address as usize, &handle.to_le_bytes())?;
    }
    Ok(Ok(()))
}

/// Ends the callee's call of a [`launch_cross_instance`]: every argument `lent` on from the
/// caller's table (`here`) to the callee's (`there`) comes back to the caller, and what else was
/// lent to the callee for the call ends.
fn inherit(state: &mut StoreState, (here, there): (usize, usize), lent: &[(Handle, Handle)]) {
    for (handle, callee_handle) in lent {
        // The callee can neither release an argument (it is lent for its call) nor take one
        // (only the base takes back what it lent), so each is in its table to come back.
        let returned = state.objects.inherit(there, here, *callee_handle, *handle);
        debug_assert!(
            returned.is_ok(),
            "the argument {handle} lent on as {callee_handle} did not come back: {returned:?}"
        );
    }
    state.objects.enter(there);
    state.objects.handles_mut().unnest();
}

/// Paired shadow-comparison launch of a module kernel during an update.
#[expect(
    clippy::too_many_arguments,
    reason = "paired shadow comparison needs caller memory, entry, launch mode, and decoded args"
)]
fn compared_module(
    caller: &mut Caller<'_, StoreState>,
    caller_mem: &Memory,
    key: &str,
    entry: Entry,
    same_instance: bool,
    typed: u32,
    arguments: &[Argument],
    outputs: &[u32],
) -> wasmtime::Result<std::result::Result<(), String>> {
    if !outputs.is_empty() {
        return Ok(Err(format!(
            "the call at `{key}` makes tensors, which a comparison of its two sides cannot lend"
        )));
    }
    // Every tensor the call may write is lent as a shadow to the candidate and restored after
    // it; the clobbered ones are scratch, no part of the call's result, so they are not compared.
    let written: Vec<u32> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Write(handle) | Argument::Clobber(handle) => Some(*handle),
            _ => None,
        })
        .collect();
    let clobbered: Vec<u32> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Clobber(handle) => Some(*handle),
            _ => None,
        })
        .collect();

    let lent = {
        let (handles, operators) = caller.data_mut().objects.handles_and_operators();
        match operators {
            Some(operators) => operators.lend(handles, (&written, &clobbered)),
            None => return Ok(Err("this host does not compare updates".to_owned())),
        }
    };

    // The candidate runs only over the shadow outputs it was lent. A candidate that fails (its
    // lend, its launch) refuses the update without abandoning the forward: the reference still
    // runs over the real tensors, so every rank goes on to the same next launch, collectives
    // included, and the diagnostic forward is never left behind a collective that one rank
    // skipped.
    let candidate = match lent {
        Ok(()) => {
            let start = caller.data().observer.is_some().then(Clock::now);
            let launched = if same_instance {
                launch_same_instance(caller, entry, typed)?
            } else {
                launch_cross_instance(caller, caller_mem, entry, arguments, outputs, key)?
            };
            if let Some(start) = start {
                observe(
                    caller.data_mut(),
                    &Span {
                        interface: "Kernel".to_owned(),
                        key: key.to_owned(),
                        method: 0,
                        module: true,
                        start,
                        end: Clock::now(),
                    },
                );
            }
            launched
        }
        Err(error) => Err(error),
    };

    let (handles, operators) = caller.data_mut().objects.handles_and_operators();
    let Some(operators) = operators else {
        return Ok(Err("this host does not compare updates".to_owned()));
    };
    // The real tensors are bound again whatever the candidate did; a restore that fails leaves
    // the call's tensors unknown, which no reference can go on from.
    if let Err(error) = operators.restore(handles, &written) {
        return Ok(Err(error));
    }
    if !operators.reruns(key) {
        return Ok(match candidate {
            Ok(()) => operators.compare(handles, key, arguments, &written),
            Err(reason) => operators.refuse(handles, key, arguments, &reason),
        });
    }

    // A generation that keeps the model computes the call's reference by the call's own kernel
    // launched again over the real tensors, under the kept generation, whose modules the
    // compared generation replaces.
    if let Err(error) = operators.keep(true) {
        return Ok(Err(error));
    }
    // Method 0 (`launch_same_instance`) consumes `typed` once on the candidate launch; invoke
    // method 1 (`launch_cross_instance`) for the reference rerun so `arguments` are decoded cleanly.
    let reference = launch_cross_instance(caller, caller_mem, entry, arguments, outputs, key);
    let (handles, operators) = caller.data_mut().objects.handles_and_operators();
    let Some(operators) = operators else {
        return Ok(Err("this host does not compare updates".to_owned()));
    };
    let left = operators.keep(false);
    let reference = reference?;
    if let Err(error) = left {
        return Ok(Err(error));
    }
    Ok(operators.rerun(handles, key, &written, (candidate, reference)))
}

/// Inline stack buffer size for zero-allocation kernel key reads on the hot `evoserve::call` path.
const INLINE_KEY_BYTES: usize = 128;

/// Links the base's imports of the `evoserve` module (`register`, `object`, `startup`, `call`,
/// `invoke_mounted`, `error`, `panic`, `probe`), each a host function below, onto `linker`.
pub(crate) fn link(linker: &mut Linker<StoreState>) -> wasmtime::Result<()> {
    const M: &str = abi::IMPORTS;

    linker.func_wrap(M, "register", register)?;
    linker.func_wrap(M, abi::OBJECT, object)?;
    linker.func_wrap(M, abi::STARTUP, startup)?;
    linker.func_wrap(M, "call", call)?;
    linker.func_wrap(M, abi::INVOKE_MOUNTED, invoke_mounted)?;
    linker.func_wrap(M, "error", error)?;
    linker.func_wrap(M, "panic", panic)?;
    linker.func_wrap(M, PROBE, probe)?;

    Ok(())
}

/// `register`: records a registration of the calling module (its interface, key, entry and
/// dispatch index) in the instance's table, before `main` returns and seals it.
fn register(
    mut caller: Caller<'_, StoreState>,
    interface: u32,
    interface_len: u32,
    key: u32,
    key_len: u32,
    entry: u32,
    dispatch: u32,
) -> wasmtime::Result<i32> {
    let memory = active_memory(&mut caller)?;
    let fault = {
        let (data, state) = memory.data_and_store_mut(&mut caller);
        let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
        let key = std::str::from_utf8(memory_slice(data, key, key_len)?)?;
        let registered = Entry {
            origin: state.active_origin,
            entry,
            dispatch,
        };
        let fault = match reservation(state, interface, key) {
            Some(fault) => Some(fault),
            None => state.table.register(interface, key, registered).err(),
        };
        if fault.is_none() {
            state
                .registered
                .push((interface.to_owned(), key.to_owned(), registered));
        }
        fault
    };
    if let Some(fault) = fault {
        return Err(fault_trap(&mut caller, fault));
    }
    Ok(abi::OK)
}

/// The refusal of a registration of the kernel at `key` that would compute one of the base's own
/// accounts ([`evoserve::kernel::RESERVED`]), or `None` for a registration the table takes.
///
/// The base lends those kernels every request slot's progress and the whole arena writable and
/// checks nothing they compute, so their code is the base's own: the module at the bottom of the
/// table (the built-in packages', whose kernel library registers first in its `main`) registers
/// each once, and nothing registers at or below that path after it. A deployment's kernel there,
/// over the built-in module, or a second package's in the same module, would cover the base's
/// and decide every request's length and every token's cache slot. A module instantiated alone
/// (`Instance`, which reads a module's registrations) is the bottom of its own table.
fn reservation(state: &StoreState, interface: &str, key: &str) -> Option<Fault> {
    if interface != KERNEL {
        return None;
    }
    let operator = evoserve::kernel::reserved(key)?;
    let refusal = |by: &str| {
        Fault::Trapped(format!(
            "{by} registers a kernel at `{key}`, a path of `{operator}`, whose kernel computes \
             the base's own accounts and is the built-in packages' alone"
        ))
    };
    let over_builtins =
        state.active_origin == Origin::Deployment && state.builtins_exports.is_some();
    let again = state.registered.iter().any(|(held, path, _)| {
        held == KERNEL && evoserve::kernel::reserved(path) == Some(operator)
    });
    match (over_builtins, again) {
        (true, _) => Some(refusal("the deployment's module")),
        (false, true) => Some(refusal("a second package of the module")),
        (false, false) => None,
    }
}

/// `object`: calls `method` of the object behind `handle` (an `interface` the instance holds)
/// with `input`, its reply returned inline when it fits an `i64`, else lent in linear memory.
fn object(
    mut caller: Caller<'_, StoreState>,
    handle: u32,
    interface: u32,
    interface_len: u32,
    method: u32,
    input_ptr: u32,
    input_len: u32,
) -> wasmtime::Result<i64> {
    let memory = active_memory(&mut caller)?;
    REARMED.set(false);
    let outcome = {
        let (data, state) = memory.data_and_store_mut(&mut caller);
        let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
        let input = memory_slice(data, input_ptr, input_len)?;
        // A charged backend bounds its wait by what the call's deadline leaves.
        crate::egress::set_remaining(state.wasm_remaining_ticks.map(|ticks| {
            std::time::Duration::from_millis(ticks.saturating_mul(crate::EPOCH_TICK_MS))
        }));
        let outcome = state
            .objects
            .dispatch_object(handle, interface, method, input);

        // A charged service's time counts as the instance's own: once it spends the
        // call's remaining deadline, the return into the instance traps with
        // `EpochTimeout` (`new_store`'s `ReturningFromHost` hook).
        let charged = state.objects.take_charged();
        if let Some(remaining_ticks) = state.wasm_remaining_ticks.as_mut() {
            *remaining_ticks = remaining_ticks.saturating_sub(charged);
        }
        outcome
    };
    // The object delivered a batch of the call's input: the call's budget starts over.
    if REARMED.replace(false)
        && let Some(budget) = caller.data().budget
    {
        caller.set_fuel(budget.fuel)?;
        let state = caller.data_mut();
        state.wasm_remaining_ticks = budget.epoch_ticks();
        state.wasm_entered_epoch = None;
    }

    match outcome {
        Err(fault) => Err(fault_trap(&mut caller, fault)),
        Ok(Ok(reply)) => {
            if let Some(inline) = encode_inline_object_reply(&reply) {
                Ok(inline)
            } else {
                Ok(give(&mut caller, &reply)? as i64)
            }
        }
        Ok(Err(error)) => Ok(i64::from(failed(&mut caller, error.to_string()))),
    }
}

/// `startup`: the handle of the object of `interface` the base lent the instance at its start.
fn startup(
    mut caller: Caller<'_, StoreState>,
    interface: u32,
    interface_len: u32,
) -> wasmtime::Result<i64> {
    let memory = active_memory(&mut caller)?;
    let lent = {
        let data = memory.data(&caller);
        let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
        caller
            .data()
            .objects
            .startup(interface)
            .ok_or_else(|| format!("the base lent this instance no `{interface}`"))
    };
    Ok(match lent {
        Ok(handle) => i64::from(handle),
        Err(error) => i64::from(failed(&mut caller, error)),
    })
}

/// `call`: runs the kernel `key` on the tensor arguments the instance passes, each handle checked
/// in the instance's own table before any kernel or operator backend is reached.
fn call(
    mut caller: Caller<'_, StoreState>,
    key_ptr: u32,
    key_len: u32,
    typed: u32,
    entries: u32,
    count: u32,
) -> wasmtime::Result<i32> {
    let memory = active_memory(&mut caller)?;

    // Read the kernel key and validate all tensor handles directly from linear memory
    // before reaching any module kernel or operator backend (`NoHandle`, `WrongInterface`,
    // `ReadOnly`, `Aliased`).
    let mut key_buf = [0u8; INLINE_KEY_BYTES];
    let mut key_heap: Option<String> = None;
    let key_inline_len: usize;
    {
        let (data, state) = memory.data_and_store_mut(&mut caller);
        let key_slice = std::str::from_utf8(memory_slice(data, key_ptr, key_len)?)?;
        if key_slice.len() <= INLINE_KEY_BYTES {
            key_inline_len = key_slice.len();
            key_buf[..key_inline_len].copy_from_slice(key_slice.as_bytes());
        } else {
            key_inline_len = 0;
            key_heap = Some(key_slice.to_owned());
        }

        if let Err(fault) =
            check_raw_operator_arguments(data, state.objects.handles(), entries, count)?
        {
            return Err(fault_trap(&mut caller, fault));
        }
    }
    let key: &str = match key_heap.as_deref() {
        Some(owned) => owned,
        None => std::str::from_utf8(&key_buf[..key_inline_len])?,
    };

    let observed = caller.data().observer.is_some();
    let has_operators = caller.data().objects.has_operators();
    let needs_path = observed || has_operators;
    let start = observed.then(Clock::now);

    let caller_origin = caller.data().active_origin;
    let resolved = caller
        .data()
        .table
        .resolve_with_path("Kernel", key)
        .map(|(path, entry)| (needs_path.then(|| path.to_owned()), *entry));

    let (path, module, result) = match resolved {
        Some((path, entry)) => {
            let path_str = path.as_deref().unwrap_or("");
            if let Some(operators) = caller.data_mut().objects.operators_mut()
                && let Err(error) = operators.begin_call(key, path_str)
            {
                return Ok(failed(&mut caller, error));
            }
            let same_instance = entry.origin == caller_origin;
            let compares = has_operators
                && caller
                    .data_mut()
                    .objects
                    .operators_mut()
                    .is_some_and(|operators| operators.compares(key));

            // A trap out of the kernel's call is the fault of the innermost kernel of the
            // deployment's module it unwound, which the registry takes down.
            let launched = if compares {
                let (arguments, outputs) = decode_arguments(&mut caller, &memory, entries, count)?;
                compared_module(
                    &mut caller,
                    &memory,
                    key,
                    entry,
                    same_instance,
                    typed,
                    &arguments,
                    &outputs,
                )
            } else if same_instance {
                launch_same_instance(&mut caller, entry, typed)
            } else {
                let (arguments, outputs) = decode_arguments(&mut caller, &memory, entries, count)?;
                launch_cross_instance(&mut caller, &memory, entry, &arguments, &outputs, key)
            };
            let result = launched.inspect_err(|_| {
                let state = caller.data_mut();
                if entry.origin == Origin::Deployment && state.unwound.is_none() {
                    state.unwound = Some(key.to_owned());
                }
            })?;

            let ended = if has_operators {
                let path_str = path.as_deref().unwrap_or("");
                caller
                    .data_mut()
                    .objects
                    .operators_mut()
                    .map_or(Ok(()), |operators| operators.end_call(key, path_str))
            } else {
                Ok(())
            };
            (path, entry.origin == Origin::Deployment, result.and(ended))
        }
        None => (
            observed.then(|| key.to_owned()),
            false,
            Err(format!("no kernel covers `{key}`")),
        ),
    };

    if let Some(start) = start {
        let span = Span {
            interface: "Kernel".to_owned(),
            key: path.unwrap_or_default(),
            method: 0,
            module,
            start,
            end: Clock::now(),
        };
        observe(caller.data_mut(), &span);
    }
    Ok(match result {
        Ok(()) => abi::OK,
        Err(error) => failed(&mut caller, error),
    })
}

/// `invoke_mounted`: calls `method` of the implementation of `interface` mounted at the path that
/// covers `key` in the mount table, with `input`, refusing one whose call is in progress.
#[expect(
    clippy::too_many_arguments,
    reason = "the import's wasm signature: two strings, a method and an input in linear memory"
)]
fn invoke_mounted(
    mut caller: Caller<'_, StoreState>,
    interface: u32,
    interface_len: u32,
    key: u32,
    key_len: u32,
    method: u32,
    input: u32,
    input_len: u32,
) -> wasmtime::Result<i64> {
    let memory = active_memory(&mut caller)?;
    let (interface, key, input) = {
        let data = memory.data(&caller);
        let interface =
            std::str::from_utf8(memory_slice(data, interface, interface_len)?)?.to_owned();
        let key = std::str::from_utf8(memory_slice(data, key, key_len)?)?.to_owned();
        let input = memory_slice(data, input, input_len)?.to_vec();
        (interface, key, input)
    };
    let failure =
        |caller: &mut Caller<'_, StoreState>, error: String| Ok(i64::from(failed(caller, error)));

    // The implementation mounted at the path that covers `key`, as a kernel's call
    // resolves its kernel by the longest registered path.
    let resolved = caller
        .data()
        .table
        .resolve_with_path(&interface, &key)
        .map(|(path, entry)| (path.to_owned(), *entry));
    let Some((path, entry)) = resolved else {
        return failure(&mut caller, format!("no {interface} is mounted at `{key}`"));
    };
    // A registration whose call is in progress is borrowed by it: calling it again
    // would alias its implementation. A path that resolves to its caller (a child path
    // nothing is mounted at) is refused this way.
    if caller.data().calls.contains(&entry) {
        return failure(
            &mut caller,
            format!(
                "the {interface} covering `{key}` is mounted at `{path}`, whose call is in \
                 progress"
            ),
        );
    }
    let Some(exports) = caller.data().exports(entry.origin) else {
        return failure(
            &mut caller,
            "the module of the implementation is not loaded".into(),
        );
    };
    // The call is a decision lent on: it holds a share of its mount point until it
    // returns.
    let lease = match caller.data_mut().mount_table.lease(&interface, &path) {
        Ok(lease) => lease,
        Err(refusal) => {
            return failure(
                &mut caller,
                format!(
                    "the mount point of the {interface} at `{path}` lends no share: \
                     {refusal:?}"
                ),
            );
        }
    };

    let previous = caller.data().active_origin;
    caller.data_mut().calls.push(entry);
    caller.data_mut().activate(entry.origin);
    let reply = exchange_respond(&mut caller, &exports, entry, method, &input);
    let state = caller.data_mut();
    state.activate(previous);
    state.calls.pop();

    // A call that trapped ended without an answer: its mount point falls back, and the
    // trap goes on unwinding its caller.
    let revealed = match &reply {
        Ok(_) => state.mount_table.returned(lease),
        Err(_) => state.mount_table.expired(lease),
    };
    for (interface, path, _) in revealed {
        state.table.unregister(&interface, &path);
    }
    match reply? {
        Ok(value) => Ok(give(&mut caller, &value)? as i64),
        Err(error) => failure(&mut caller, error.to_string()),
    }
}

/// `error`: lends the instance the message of its last failed import call.
fn error(mut caller: Caller<'_, StoreState>) -> wasmtime::Result<u64> {
    let error = std::mem::take(&mut caller.data_mut().error);
    give(&mut caller, error.as_bytes())
}

/// `panic`: records the message of the instance's panic, which the trap that follows reports.
fn panic(mut caller: Caller<'_, StoreState>, pointer: u32, len: u32) -> wasmtime::Result<()> {
    let memory = active_memory(&mut caller)?;
    let message =
        std::str::from_utf8(memory_slice(memory.data(&caller), pointer, len)?)?.to_owned();
    caller.data_mut().panic = Some(message);
    Ok(())
}

/// [`PROBE`]: notes the entry (`exit == 0`) or exit of the rewritten function `function`.
fn probe(mut caller: Caller<'_, StoreState>, function: u32, exit: u32) {
    caller.data_mut().objects.notify_probe(function, exit != 0);
}

/// The file name of the compiled code of `bytes` under `engine`: the digest of the bytes and the
/// engine's compatibility hash, which changes with wasmtime's version and its configuration.
fn compiled_name(engine: &wasmtime::Engine, bytes: &[u8]) -> String {
    use std::hash::{Hash as _, Hasher as _};

    let mut digest = evoserve_core::sha256::Sha256::new();
    digest.update(bytes);
    let digest: String = digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let mut compatibility = std::hash::DefaultHasher::new();
    engine
        .precompile_compatibility_hash()
        .hash(&mut compatibility);
    format!("{digest}-{:016x}.cwasm", compatibility.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module whose code a package cache keeps is read back from it; a kept file that is not
    /// the code the base sealed for these bytes (damaged, or another module's code renamed to
    /// their name) is refused before it is deserialized, and the bytes compiled again and their
    /// code replaced, so a cache never fails a load nor runs another module's code.
    #[test]
    fn a_cached_module_runs_only_the_code_sealed_for_its_bytes() {
        let cache = tempfile::tempdir().unwrap();
        let module = |name: &str| {
            wat::parse_str(format!(
                r#"(module (@custom "evoserve_abi" "{}") (func (export "{name}")))"#,
                abi::IDENTITY
            ))
            .unwrap()
        };
        let (bytes, other) = (module("f"), module("g"));
        let exports = |module: &Module, name: &str| module.module.get_export(name).is_some();
        let compiled = |cache: &Path| -> Vec<PathBuf> {
            let mut files: Vec<_> = std::fs::read_dir(cache.join(COMPILED))
                .unwrap()
                .map(|entry| entry.unwrap().path())
                .filter(|path| {
                    path.extension()
                        .is_some_and(|extension| extension == "cwasm")
                })
                .collect();
            files.sort();
            files
        };

        let first = Module::cached(&bytes, cache.path()).unwrap();
        let files = compiled(cache.path());
        assert_eq!(files.len(), 1, "{files:?}");
        assert!(exports(&first, "f"));
        assert!(exports(&Module::cached(&bytes, cache.path()).unwrap(), "f"));

        // Another module's code, its record beside it, renamed to the first module's name.
        let elsewhere = tempfile::tempdir().unwrap();
        Module::cached(&other, elsewhere.path()).unwrap();
        let planted = compiled(elsewhere.path()).remove(0);
        let record = |path: &Path| {
            path.with_file_name(format!(
                "{}.seal",
                path.file_name().unwrap().to_string_lossy()
            ))
        };
        std::fs::rename(&planted, &files[0]).unwrap();
        std::fs::rename(record(&planted), record(&files[0])).unwrap();
        let loaded = Module::cached(&bytes, cache.path()).unwrap();
        assert!(exports(&loaded, "f") && !exports(&loaded, "g"));

        // A damaged file under the name.
        let damaged = cache.path().join("damaged");
        std::fs::write(&damaged, b"not compiled code").unwrap();
        std::fs::rename(&damaged, &files[0]).unwrap();
        assert!(exports(&Module::cached(&bytes, cache.path()).unwrap(), "f"));
        assert_ne!(std::fs::read(&files[0]).unwrap(), b"not compiled code");
    }

    #[test]
    fn module_with_missing_or_mismatched_abi_identity_is_rejected() {
        let missing = wat::parse_str(r#"(module (func (export "f")))"#).unwrap();
        let err = Module::new(&missing).expect_err("missing ABI section must fail");
        assert!(matches!(err, Error::Load(ref msg) if msg.contains("ABI identity none")));

        let wrong = wat::parse_str(
            r#"(module (@custom "evoserve_abi" "0000000000000000000000000000000000000000000000000000000000000000") (func (export "f")))"#,
        )
        .unwrap();
        let err = Module::new(&wrong).expect_err("mismatched ABI section must fail");
        assert!(matches!(err, Error::Load(ref msg) if msg.contains("ABI identity 0000")));
    }

    #[test]
    fn encode_inline_object_reply_handles_unit_short_and_heap_boundaries() {
        assert_eq!(encode_inline_object_reply(&[]), Some(0));
        assert_eq!(encode_inline_object_reply(&[0]), Some(0));

        // 1..=7 non-unit payloads pack into negative i64 tags `0x81..=0x87`, never colliding with -1.
        for payload in [
            vec![1u8],
            vec![0u8, 42],
            vec![0u8, 1, 2, 3, 4, 5, 6],
            vec![0xFFu8; 7],
        ] {
            let packed = encode_inline_object_reply(&payload).expect("fits inline");
            assert_ne!(packed, i64::from(abi::FAILED));
            assert_ne!(packed, 0);
            let bits = packed as u64;
            let tag = (bits >> 56) as u8;
            assert_eq!(tag, 0x80 | (payload.len() as u8));
            assert_eq!(&bits.to_le_bytes()[..payload.len()], payload.as_slice());
        }

        // 8+ bytes must fall back to guest linear-memory allocation (`give`).
        assert_eq!(encode_inline_object_reply(&[0u8; 8]), None);
        assert_eq!(encode_inline_object_reply(&[1u8; 32]), None);
    }

    #[test]
    fn builtins_exposes_fast_path_exports_and_caches_registrations() {
        let builtins = crate::tree_builtins().expect("builtins compile");
        let first = builtins
            .registrations(Budget::MODEL)
            .expect("first registration inspect");
        let cloned = builtins.clone();
        let second = cloned
            .registrations(Budget::MODEL)
            .expect("cloned module shares cached registrations");
        assert!(std::ptr::eq(first, second));
        assert!(first.resolve("Model", "Qwen3MoeForCausalLM").is_some());
        assert!(first.resolve("Kernel", "scaled_add").is_some());
        assert!(first.resolve("Kernel", "sample").is_some());
        assert!(first.resolve("Schedule", "schedule").is_some());
        assert!(first.resolve("Runner", "runner").is_some());

        let instance = Instance::new(
            builtins,
            crate::Objects::new(
                Arc::new(crate::Unread),
                Arc::new(crate::Discard),
                Arc::new(crate::Unreachable),
            ),
            Budget::MODEL,
        )
        .expect("builtins instantiate");
        assert!(
            instance.exports.invoke_fast.is_some(),
            "evoserve-builtins must export evoserve_invoke_fast"
        );
        assert!(
            instance.exports.launch.is_some(),
            "evoserve-builtins must export evoserve_launch"
        );
    }
}
