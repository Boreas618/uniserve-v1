//! The wasmtime backend for package modules: compiles modules (rejecting non-`uniserve` imports
//! per W1), hosts `uniserve-builtins` and the deployment module in one `Store`, enforces fuel,
//! memory, and epoch deadlines, checks every handle call in `uniserve_core::Handles`, and seals
//! the registration table when `main` returns.

use std::sync::Arc;
use std::time::Instant as Clock;

use serde::Serialize;
use serde::de::DeserializeOwned;
use uniserve::abi::{self, ARG_ENTRY, ArgKind, Argument};
use uniserve_core::{Fault, Registry as CoreRegistry};
use wasmtime::{
    AsContextMut, CallHook, Caller, Linker, Memory, Store, StoreLimits, StoreLimitsBuilder,
    TypedFunc,
};

use crate::objects::{Objects, check_operator_arguments};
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
        })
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

#[derive(Clone)]
pub(crate) struct ModuleExports {
    pub(crate) memory: Memory,
    pub(crate) alloc: TypedFunc<u32, u32>,
    pub(crate) free: TypedFunc<(u32, u32), ()>,
    pub(crate) invoke: TypedFunc<(u32, u32, u32, u32, u32), u64>,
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
        let main: TypedFunc<(i32, i32), i32> = export(&mut *store, abi::MAIN)?
            .typed(&*store)
            .map_err(typed)?;

        Ok((
            Self {
                memory,
                alloc,
                free,
                invoke,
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
        limits: StoreLimitsBuilder::new()
            .memory_size(budget.memory)
            .memories(16)
            .instances(16)
            .build(),
        observer: None,
    };
    let mut store = Store::new(engine, state);
    store.limiter(|state| &mut state.limits);
    store.epoch_deadline_trap();
    store.call_hook(|_, hook| {
        if matches!(hook, CallHook::CallingWasm | CallHook::CallingHost) {
            CROSSINGS.set(CROSSINGS.get() + 1);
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
        Some(ticks) => store.set_epoch_deadline(ticks),
        None => store.set_epoch_deadline(u64::MAX / 2),
    }
    Ok(())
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
        let engine = crate::engine()?;
        let mut linker = Linker::new(engine);
        link(&mut linker).map_err(|error| Error::Load(format!("linking: {error}")))?;
        let mut store = new_store(objects, budget)?;
        let exports = instantiate_and_run_main(&mut store, &linker, module, Origin::Deployment, budget)?;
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
        let (path, entry) = self
            .store
            .data()
            .table
            .resolve_with_path(interface, key)
            .map(|(path, entry)| (path.to_owned(), *entry))
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;

        arm_budget(&mut self.store, self.budget)?;
        self.store.data_mut().active_origin = entry.origin;
        self.store.data_mut().fault = None;
        self.store.data_mut().panic = None;

        let start = Clock::now();
        let result = exchange(&mut self.store, &self.exports, entry, method, input);
        let span = Span {
            interface: interface.to_owned(),
            key: path,
            method,
            module: true,
            start,
            end: Clock::now(),
        };
        observe(self.store.data_mut(), &span);

        match result {
            Ok(message) => respond(&message),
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

/// Writes `input` into `exports`'s linear memory, invokes `entry::method`, and reads the reply.
pub(crate) fn exchange(
    mut ctx: impl AsContextMut<Data = StoreState>,
    exports: &ModuleExports,
    entry: Entry,
    method: u32,
    input: &[u8],
) -> wasmtime::Result<Vec<u8>> {
    let len = u32::try_from(input.len())?;
    let pointer = exports.alloc.call(&mut ctx, len)?;
    exports.memory.write(&mut ctx, pointer as usize, input)?;

    let packed = exports
        .invoke
        .call(&mut ctx, (entry.dispatch, entry.entry, method, pointer, len))?;
    let (pointer, len) = abi::unpack(packed);
    let mut reply = vec![0; len as usize];
    exports.memory.read(&ctx, pointer as usize, &mut reply)?;
    exports.free.call(&mut ctx, (pointer, len))?;

    Ok(reply)
}

/// The value of a reply `Result<T, String>`: the bytes of `T`, or the implementation's error.
pub(crate) fn respond(message: &[u8]) -> Result<Vec<u8>> {
    match message.split_first() {
        Some((0, value)) => Ok(value.to_vec()),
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

/// Reads `len` bytes from the calling module's linear memory at `pointer`.
fn read(caller: &mut Caller<'_, StoreState>, pointer: u32, len: u32) -> wasmtime::Result<Vec<u8>> {
    let memory = caller_memory(caller)?;
    let mut bytes = vec![0; len as usize];
    memory.read(&*caller, pointer as usize, &mut bytes)?;
    Ok(bytes)
}

/// Reads a UTF-8 string from the calling module's linear memory.
fn text(caller: &mut Caller<'_, StoreState>, pointer: u32, len: u32) -> wasmtime::Result<String> {
    Ok(String::from_utf8(read(caller, pointer, len)?)?)
}

fn caller_memory(caller: &mut Caller<'_, StoreState>) -> wasmtime::Result<Memory> {
    caller
        .get_export("memory")
        .and_then(|export| export.into_memory())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no memory"))
}

/// Allocates and copies `bytes` into the calling module's linear memory, returning packed `(ptr, len)`.
fn give(caller: &mut Caller<'_, StoreState>, bytes: &[u8]) -> wasmtime::Result<u64> {
    let alloc: TypedFunc<u32, u32> = caller
        .get_export(abi::ALLOC)
        .and_then(|export| export.into_func())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no allocator"))?
        .typed(&*caller)?;
    let len = u32::try_from(bytes.len())?;
    let pointer = alloc.call(&mut *caller, len)?;
    caller_memory(caller)?.write(&mut *caller, pointer as usize, bytes)?;

    Ok(abi::pack(pointer, len))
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

/// Decodes operator call arguments from `entries` in the caller's memory.
fn decode_arguments(
    caller: &mut Caller<'_, StoreState>,
    pointer: u32,
    count: u32,
) -> wasmtime::Result<(Vec<Argument>, Vec<u32>)> {
    let bytes = read(caller, pointer, count.saturating_mul(ARG_ENTRY as u32))?;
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
                let (pointer, len) = abi::unpack(value);
                Argument::Text(text(caller, pointer, len)?)
            }
            None => return Err(wasmtime::Error::msg(format!("an argument of kind {kind}"))),
        });
    }
    Ok((arguments, outputs))
}

/// Invokes a registered wasm kernel in the SAME instance via method 0 (`launch(typed)`).
fn launch_same_instance(
    caller: &mut Caller<'_, StoreState>,
    entry: Entry,
    typed: u32,
) -> wasmtime::Result<std::result::Result<(), String>> {
    let Some(exports) = caller.data().exports(entry.origin) else {
        return Ok(Err("target module exports are unavailable".to_owned()));
    };
    let input =
        abi::encode(&u64::from(typed)).map_err(|error| wasmtime::Error::msg(error.to_string()))?;
    let previous = caller.data().active_origin;
    caller.data_mut().active_origin = entry.origin;
    let reply = exchange(&mut *caller, &exports, entry, 0, &input);
    caller.data_mut().active_origin = previous;

    let reply = reply?;
    Ok(respond(&reply)
        .map(|_| ())
        .map_err(|error| error.to_string()))
}

/// Invokes a registered wasm kernel in ANOTHER instance (e.g. `builtins` model calling
/// `deployment` kernel) via method 1 (`launch_arguments(Vec<Argument>) -> Vec<u32>`).
fn launch_cross_instance(
    caller: &mut Caller<'_, StoreState>,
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
    let reply = exchange(&mut *caller, &exports, entry, 1, &input);
    caller.data_mut().active_origin = previous;

    let reply = reply?;
    let bytes = match respond(&reply) {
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
    let memory = caller_memory(caller)?;
    for (address, handle) in outputs.iter().zip(handles) {
        memory.write(&mut *caller, *address as usize, &handle.to_le_bytes())?;
    }
    Ok(Ok(()))
}

/// Paired shadow-comparison launch of a module kernel during an update (`specs/design.md` §5.4).
fn compared_module(
    caller: &mut Caller<'_, StoreState>,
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

    let start = Clock::now();
    let candidate = if same_instance {
        launch_same_instance(caller, entry, typed)?
    } else {
        launch_cross_instance(caller, entry, arguments, outputs, key)?
    };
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

/// Paired shadow-comparison launch of a base operator kernel.
fn compared_base(
    caller: &mut Caller<'_, StoreState>,
    key: &str,
    arguments: &[Argument],
) -> std::result::Result<(), String> {
    let written: Vec<u32> = arguments
        .iter()
        .filter_map(|arg| match arg {
            Argument::Write(handle) => Some(*handle),
            _ => None,
        })
        .collect();
    let (handles, operators) = caller.data_mut().objects.handles_and_operators();
    let Some(operators) = operators else {
        return Err(format!("no kernel covers `{key}`"));
    };
    operators.lend(handles, &written)?;
    let candidate = operators.call(handles, key, arguments).map(drop);
    let restored = operators.restore(handles, &written);
    candidate.and(restored)?;
    operators.compare(handles, key, arguments, &written)
}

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
            let interface = text(&mut caller, interface, interface_len)?;
            let key = text(&mut caller, key, key_len)?;
            let origin = caller.data().active_origin;
            if let Err(fault) = caller.data_mut().table.register(
                &interface,
                &key,
                Entry {
                    origin,
                    entry,
                    dispatch,
                },
            ) {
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
            let interface = text(&mut caller, interface, interface_len)?;
            let input = read(&mut caller, input_ptr, input_len)?;

            match caller
                .data_mut()
                .objects
                .dispatch_object(handle, &interface, method, &input)
            {
                Err(fault) => Err(fault_trap(&mut caller, fault)),
                Ok(Ok(reply)) => Ok(give(&mut caller, &reply)? as i64),
                Ok(Err(error)) => Ok(i64::from(failed(&mut caller, error.to_string()))),
            }
        },
    )?;

    linker.func_wrap(
        M,
        "call",
        |mut caller: Caller<'_, StoreState>,
         key: u32,
         key_len: u32,
         typed: u32,
         entries: u32,
         count: u32|
         -> wasmtime::Result<i32> {
            let key = text(&mut caller, key, key_len)?;
            let (arguments, outputs) = decode_arguments(&mut caller, entries, count)?;

            // Check every tensor handle in the operator call via `uniserve_core::Handles::borrow`
            // BEFORE reaching any module kernel or base operator backend (`NoHandle`,
            // `WrongInterface`, `ReadOnly`, `Aliased`).
            if let Err(fault) = check_operator_arguments(caller.data().objects.handles(), &arguments)
            {
                return Err(fault_trap(&mut caller, fault));
            }

            let start = Clock::now();
            let caller_origin = caller.data().active_origin;
            let resolved = caller
                .data()
                .table
                .resolve_with_path("Kernel", &key)
                .map(|(path, entry)| (path.to_owned(), *entry));

            let (path, module, result) = match resolved {
                Some((path, entry)) => {
                    if let Some(operators) = caller.data_mut().objects.operators_mut()
                        && let Err(error) = operators.begin_call(&key, &path)
                    {
                        return Ok(failed(&mut caller, error));
                    }
                    let same_instance = entry.origin == caller_origin;
                    let compares = caller
                        .data_mut()
                        .objects
                        .operators_mut()
                        .is_some_and(|operators| operators.compares(&key));

                    let result = if compares {
                        compared_module(
                            &mut caller,
                            &key,
                            entry,
                            same_instance,
                            typed,
                            &arguments,
                            &outputs,
                        )?
                    } else if same_instance {
                        launch_same_instance(&mut caller, entry, typed)?
                    } else {
                        launch_cross_instance(&mut caller, entry, &arguments, &outputs, &key)?
                    };

                    let ended = caller
                        .data_mut()
                        .objects
                        .operators_mut()
                        .map_or(Ok(()), |operators| operators.end_call(&key, &path));
                    (path, true, result.and(ended))
                }
                None => {
                    let compares = outputs.is_empty()
                        && caller
                            .data_mut()
                            .objects
                            .operators_mut()
                            .is_some_and(|operators| operators.compares(&key));
                    if compares {
                        let result = compared_base(&mut caller, &key, &arguments);
                        let span = Span {
                            interface: "Kernel".to_owned(),
                            key,
                            method: 0,
                            module: false,
                            start,
                            end: Clock::now(),
                        };
                        observe(caller.data_mut(), &span);
                        return Ok(match result {
                            Ok(()) => abi::OK,
                            Err(error) => failed(&mut caller, error),
                        });
                    }

                    let call_result = {
                        let (handles, operators) = caller.data_mut().objects.handles_and_operators();
                        match operators {
                            Some(operators) => operators.call(handles, &key, &arguments),
                            None => Err(format!("no kernel covers `{key}`")),
                        }
                    };
                    let result = match call_result {
                        Ok(handles) if handles.len() == outputs.len() => {
                            let memory = caller_memory(&mut caller)?;
                            for (address, handle) in outputs.iter().zip(handles) {
                                memory.write(
                                    &mut caller,
                                    *address as usize,
                                    &handle.to_le_bytes(),
                                )?;
                            }
                            Ok(())
                        }
                        Ok(handles) => Err(format!(
                            "the kernel at `{key}` made {} tensors for {} outputs",
                            handles.len(),
                            outputs.len()
                        )),
                        Err(error) => Err(error),
                    };
                    (key, false, result)
                }
            };

            let span = Span {
                interface: "Kernel".to_owned(),
                key: path,
                method: 0,
                module,
                start,
                end: Clock::now(),
            };
            observe(caller.data_mut(), &span);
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
            let message = text(&mut caller, pointer, len)?;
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
