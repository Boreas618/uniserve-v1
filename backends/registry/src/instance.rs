//! The wasmtime backend for package modules: compiles modules (rejecting non-`uniserve` imports
//! per W1), hosts `uniserve-builtins` and the deployment module in one `Store`, enforces fuel,
//! memory, and epoch deadlines, checks every handle call in `uniserve_core::Handles`, and seals
//! the registration table when `main` returns.

use std::sync::{Arc, OnceLock};
use std::time::Instant as Clock;

use serde::Serialize;
use serde::de::DeserializeOwned;
use uniserve::abi::{self, ARG_ENTRY, ArgKind, Argument};
use uniserve_core::{Access, Fault, Handle, Registry as CoreRegistry};
use wasmtime::{
    AsContextMut, CallHook, Caller, Linker, Memory, Store, StoreLimits, StoreLimitsBuilder,
    TypedFunc,
};

use crate::objects::Objects;
use crate::{EPOCH_TICK_MS, Error, Result};

/// The name of the base's function a rewritten function calls at its entry and exit.
pub const PROBE: &str = "probe";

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
    /// The precompiled `uniserve-builtins` module.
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
    /// Cached sealed registration table declared by `main`, shared across all clones so metadata
    /// probes (`serves`, `kernels`) instantiate a module at most once per process.
    registrations: Arc<OnceLock<Result<CoreRegistry<()>>>>,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// Compiles the module `bytes` and verifies it imports only from `"uniserve"` (no WASI, W1).
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for invalid bytes or any import outside `"uniserve"`.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        let module = wasmtime::Module::new(crate::engine()?, bytes)
            .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;

        // W1: a package module may reach the host ONLY through `uniserve` imports (never WASI).
        for import in module.imports() {
            if import.module() != abi::IMPORTS {
                return Err(Error::Load(format!(
                    "the module imports `{}::{}`, which is forbidden (only `{}` imports are allowed)",
                    import.module(),
                    import.name(),
                    abi::IMPORTS
                )));
            }
        }

        Ok(Self {
            module,
            bytes: bytes.into(),
            registrations: Arc::new(OnceLock::new()),
        })
    }

    /// Returns the sealed `(interface, key)` registration table declared by this module's `main`,
    /// instantiating it at most once across all clones of this compiled [`Module`].
    ///
    /// # Errors
    ///
    /// [`Error::Load`] if instantiation or `main` fails.
    pub fn registrations(&self, budget: Budget) -> Result<&CoreRegistry<()>> {
        let result = self.registrations.get_or_init(|| {
            let instance = Instance::new(self, Objects::new(), budget)?;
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
    /// eliminating the `uniserve_free` host→guest crossing on `()`-returning calls.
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
            .get_func(&mut *store, "uniserve_invoke_fast")
            .and_then(|func| func.typed(&*store).ok());
        let launch = instance
            .get_func(&mut *store, "uniserve_launch")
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
    /// Which origin is currently running `main` or executing an active frame.
    pub(crate) active_origin: Origin,
    /// Exported handles of the instantiated modules, indexed by [`Origin`].
    pub(crate) builtins_exports: Option<ModuleExports>,
    pub(crate) deployment_exports: Option<ModuleExports>,
    /// Text of the last boundary error read by `uniserve::error`.
    pub(crate) error: String,
    /// Panic text reported by `uniserve::panic` right before a wasm trap.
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
    pub(crate) limits: StoreLimits,
    pub(crate) observer: Option<Observer>,
}

impl StoreState {
    pub(crate) fn exports(&self, origin: Origin) -> Option<ModuleExports> {
        match origin {
            Origin::Builtin => self.builtins_exports.clone(),
            Origin::Deployment => self.deployment_exports.clone(),
        }
    }
}

thread_local! {
    /// Boundary crossings on this thread since [`take_crossings`] last read them.
    static CROSSINGS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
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
        builtins_exports: None,
        deployment_exports: None,
        error: String::new(),
        panic: None,
        fault: None,
        wasm_remaining_ticks: None,
        wasm_entered_epoch: None,
        limits: StoreLimitsBuilder::new()
            .memory_size(budget.memory)
            .memories(16)
            .instances(16)
            .build(),
        observer: None,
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

/// Process-wide pre-linked `uniserve` boundary import linker shared across instantiations.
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

    match origin {
        Origin::Builtin => store.data_mut().builtins_exports = Some(exports.clone()),
        Origin::Deployment => store.data_mut().deployment_exports = Some(exports.clone()),
    }
    store.data_mut().active_origin = origin;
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
        let exports = instantiate_and_run_main(&mut store, linker, module, Origin::Deployment, budget)?;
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
        self.store.data_mut().active_origin = entry.origin;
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
/// `entry::method`, and reads the raw reply bytes (skipping `free` when `uniserve_invoke_fast`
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
        let packed =
            invoke_fast.call(&mut ctx, (entry.dispatch, entry.entry, method, pointer, len))?;
        if packed == 0 {
            return Ok(vec![0]);
        }
        packed
    } else {
        exports
            .invoke
            .call(&mut ctx, (entry.dispatch, entry.entry, method, pointer, len))?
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
        let packed =
            invoke_fast.call(&mut ctx, (entry.dispatch, entry.entry, method, pointer, len))?;
        if packed == 0 {
            return Ok(Ok(Vec::new()));
        }
        packed
    } else {
        exports
            .invoke
            .call(&mut ctx, (entry.dispatch, entry.entry, method, pointer, len))?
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
fn active_exports(caller: &Caller<'_, StoreState>) -> Option<ModuleExports> {
    caller.data().exports(caller.data().active_origin)
}

/// Returns the linear memory of the currently executing module, using cached exports first.
fn active_memory(caller: &mut Caller<'_, StoreState>) -> wasmtime::Result<Memory> {
    if let Some(exports) = active_exports(caller) {
        return Ok(exports.memory);
    }
    caller
        .get_export("memory")
        .and_then(|export| export.into_memory())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no memory"))
}

/// Allocates and copies `bytes` into the calling module's linear memory, returning packed `(ptr, len)`.
///
/// Empty slices return `0` (`pack(0, 0)`) directly without calling `uniserve_alloc`: the guest's
/// `abi::guest::take(0)` returns an empty `Vec` without calling `uniserve_free`.
fn give(caller: &mut Caller<'_, StoreState>, bytes: &[u8]) -> wasmtime::Result<u64> {
    if bytes.is_empty() {
        return Ok(0);
    }
    let len = u32::try_from(bytes.len())?;
    let (alloc, memory) = match active_exports(caller) {
        Some(exports) => (exports.alloc, exports.memory),
        None => {
            let alloc: TypedFunc<u32, u32> = caller
                .get_export(abi::ALLOC)
                .and_then(|export| export.into_func())
                .ok_or_else(|| wasmtime::Error::msg("the module exports no allocator"))?
                .typed(&*caller)?;
            let memory = active_memory(caller)?;
            (alloc, memory)
        }
    };
    let pointer = alloc.call(&mut *caller, len)?;
    if pointer >= 0x8000_0000 {
        return Err(wasmtime::Error::msg(
            "guest reply allocation pointer exceeds 2 GiB inline-reply boundary",
        ));
    }
    memory.write(&mut *caller, pointer as usize, bytes)?;

    Ok(abi::pack(pointer, len))
}

/// Encodes a unit (`[]` / `[0]`) or short (`1..=7`-byte) base-object reply directly inside the
/// `i64` return register of `uniserve::object`, bypassing `uniserve_alloc` + `memory.write` +
/// `uniserve_free`.
///
/// Encoding layout (matches `uniserve::base::decode_inline_object_reply`):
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

/// Records an application error for `uniserve::error` and returns [`abi::FAILED`].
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

/// Validates raw [`ARG_ENTRY`] argument kinds and checks every referenced tensor handle in
/// `uniserve_core::Handles` directly from linear memory without allocating `Vec<Argument>`.
fn check_raw_operator_arguments(
    data: &[u8],
    handles: &uniserve_core::Handles<crate::objects::ObjectEntry>,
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
        let kind = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let mut word = [0; 8];
        word.copy_from_slice(&entry[8..]);
        let value = u64::from_le_bytes(word);

        let borrow = match ArgKind::of(kind) {
            Some(ArgKind::Read) => (value as u32, Access::Read),
            Some(ArgKind::Write) => (value as u32, Access::Write),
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
        let kind = u32::from_le_bytes([entry[0], entry[1], entry[2], entry[3]]);
        let mut word = [0; 8];
        word.copy_from_slice(&entry[8..]);
        let value = u64::from_le_bytes(word);

        arguments.push(match ArgKind::of(kind) {
            Some(ArgKind::Read) => Argument::Read(value as u32),
            Some(ArgKind::Write) => Argument::Write(value as u32),
            Some(ArgKind::Float) => Argument::Float(f32::from_bits(value as u32)),
            Some(ArgKind::Integer) => Argument::Integer(value),
            Some(ArgKind::Output) => {
                outputs.push(value as u32);
                Argument::Output
            }
            Some(ArgKind::Text) => {
                let (text_ptr, text_len) = abi::unpack(value);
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
/// Uses the guest's `uniserve_launch` fast-path export when present so intra-instance dispatch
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
    caller.data_mut().active_origin = entry.origin;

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
            exports.memory.write(&mut *caller, pointer as usize, input)?;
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

    caller.data_mut().active_origin = previous;
    outcome
}

/// Invokes a registered wasm kernel in ANOTHER instance (e.g. `builtins` model calling
/// `deployment` kernel) via method 1 (`launch_arguments(Vec<Argument>) -> Vec<u32>`).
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
    let input =
        abi::encode(arguments).map_err(|error| wasmtime::Error::msg(error.to_string()))?;
    let previous = caller.data().active_origin;
    caller.data_mut().active_origin = entry.origin;
    let reply = exchange_respond(&mut *caller, &exports, entry, 1, &input);
    caller.data_mut().active_origin = previous;

    let bytes = match reply? {
        Ok(bytes) => bytes,
        Err(error) => return Ok(Err(error.to_string())),
    };
    let handles: Vec<u32> = match abi::decode(&bytes) {
        Ok(handles) => handles,
        Err(error) => return Ok(Err(error.to_string())),
    };
    if handles.len() != outputs.len() {
        return Ok(Err(format!(
            "the kernel at `{key}` made {} tensors for {} outputs",
            handles.len(),
            outputs.len()
        )));
    }
    for (address, handle) in outputs.iter().zip(handles) {
        caller_mem.write(&mut *caller, *address as usize, &handle.to_le_bytes())?;
    }
    Ok(Ok(()))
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
    let written: Vec<u32> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Write(handle) => Some(*handle),
            _ => None,
        })
        .collect();

    {
        let (handles, operators) = caller.data_mut().objects.handles_and_operators();
        if let Some(operators) = operators
            && let Err(error) = operators.lend(handles, &written)
        {
            return Ok(Err(error));
        }
    }

    let start = caller.data().observer.is_some().then(Clock::now);
    let candidate = if same_instance {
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

    let (handles, operators) = caller.data_mut().objects.handles_and_operators();
    let Some(operators) = operators else {
        return Ok(Err("this host does not compare updates".to_owned()));
    };
    let restored = operators.restore(handles, &written);
    if let Err(error) = candidate.and(restored) {
        return Ok(Err(error));
    }
    Ok(operators.compare(handles, key, arguments, &written))
}

/// Inline stack buffer size for zero-allocation kernel key reads on the hot `uniserve::call` path.
const INLINE_KEY_BYTES: usize = 128;

/// Links the 6 unified `uniserve` boundary imports (`register`, `object`, `call`, `error`,
/// `panic`, `probe`) onto `linker`.
pub(crate) fn link(linker: &mut Linker<StoreState>) -> wasmtime::Result<()> {
    const M: &str = abi::IMPORTS;

    linker.func_wrap(
        M,
        "register",
        |mut caller: Caller<'_, StoreState>,
         interface: u32,
         interface_len: u32,
         key: u32,
         key_len: u32,
         entry: u32,
         dispatch: u32|
         -> wasmtime::Result<i32> {
            let memory = active_memory(&mut caller)?;
            let fault = {
                let (data, state) = memory.data_and_store_mut(&mut caller);
                let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
                let key = std::str::from_utf8(memory_slice(data, key, key_len)?)?;
                let origin = state.active_origin;
                state
                    .table
                    .register(
                        interface,
                        key,
                        Entry {
                            origin,
                            entry,
                            dispatch,
                        },
                    )
                    .err()
            };
            if let Some(fault) = fault {
                return Err(fault_trap(&mut caller, fault));
            }
            Ok(abi::OK)
        },
    )?;

    linker.func_wrap(
        M,
        abi::OBJECT,
        |mut caller: Caller<'_, StoreState>,
         handle: u32,
         interface: u32,
         interface_len: u32,
         method: u32,
         input_ptr: u32,
         input_len: u32|
         -> wasmtime::Result<i64> {
            let memory = active_memory(&mut caller)?;
            let outcome = {
                let (data, state) = memory.data_and_store_mut(&mut caller);
                let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
                let input = memory_slice(data, input_ptr, input_len)?;
                state
                    .objects
                    .dispatch_object(handle, interface, method, input)
            };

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
        },
    )?;

    linker.func_wrap(
        M,
        "call",
        |mut caller: Caller<'_, StoreState>,
         key_ptr: u32,
         key_len: u32,
         typed: u32,
         entries: u32,
         count: u32|
         -> wasmtime::Result<i32> {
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

                    let result = if compares {
                        let (arguments, outputs) =
                            decode_arguments(&mut caller, &memory, entries, count)?;
                        compared_module(
                            &mut caller,
                            &memory,
                            key,
                            entry,
                            same_instance,
                            typed,
                            &arguments,
                            &outputs,
                        )?
                    } else if same_instance {
                        launch_same_instance(&mut caller, entry, typed)?
                    } else {
                        let (arguments, outputs) =
                            decode_arguments(&mut caller, &memory, entries, count)?;
                        launch_cross_instance(&mut caller, &memory, entry, &arguments, &outputs, key)?
                    };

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
        },
    )?;

    linker.func_wrap(M, "error", |mut caller: Caller<'_, StoreState>| {
        let error = std::mem::take(&mut caller.data_mut().error);
        give(&mut caller, error.as_bytes())
    })?;

    linker.func_wrap(
        M,
        "panic",
        |mut caller: Caller<'_, StoreState>, pointer: u32, len: u32| {
            let memory = active_memory(&mut caller)?;
            let message =
                std::str::from_utf8(memory_slice(memory.data(&caller), pointer, len)?)?.to_owned();
            caller.data_mut().panic = Some(message);
            Ok(())
        },
    )?;

    linker.func_wrap(
        M,
        PROBE,
        |mut caller: Caller<'_, StoreState>, function: u32, exit: u32| {
            caller.data_mut().objects.notify_probe(function, exit != 0);
        },
    )?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let builtins = crate::builtins().expect("builtins compile");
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

        let instance =
            Instance::new(builtins, Objects::new(), Budget::MODEL).expect("builtins instantiate");
        assert!(
            instance.exports.invoke_fast.is_some(),
            "uniserve-builtins must export uniserve_invoke_fast"
        );
        assert!(
            instance.exports.launch.is_some(),
            "uniserve-builtins must export uniserve_launch"
        );
    }
}
