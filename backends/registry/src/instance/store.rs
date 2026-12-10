//! Per-store execution state, budgets, ABI call framing, and trap classification for wasmtime
//! module instances.

use std::sync::Arc;
use std::time::Instant as Clock;

use hlse::abi;
use hlse_core::{Fault, Registry as CoreRegistry};
use wasmtime::{AsContextMut, CallHook, Memory, Store, StoreLimits, StoreLimitsBuilder, TypedFunc};

use crate::mount_table::MountTable;
use crate::objects::Objects;
use crate::{EPOCH_TICK_MS, Error, Result};

/// The interface of kernels, whose faults the registry takes down itself: a kernel runs inside
/// another registration's call or the base's, neither of which can attribute its fault.
pub(crate) const KERNEL: &str = "Kernel";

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
    /// The precompiled `hlse-builtins` module.
    Builtin,
    /// The deployment's own module.
    Deployment,
}

/// What every call the base makes into an instance runs within.
///
/// A call is armed with the whole budget when it starts, and armed again with it each time a
/// host object it calls delivers it a batch of the input it processes ([`replenish_budget`]): the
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
    /// eliminating the `hlse_free` host→guest crossing on `()`-returning calls.
    pub(crate) invoke_fast: Option<InvokeFunc>,
    /// Optional fast-path intra-instance `Kernel::launch(typed)` export that runs in 1 crossing
    /// instead of 3 (`alloc` + `invoke` + `free`).
    pub(crate) launch: Option<TypedFunc<(u32, u32, u32), u64>>,
}

impl ModuleExports {
    pub(crate) fn bind(
        instance: &wasmtime::Instance,
        store: &mut Store<Host>,
    ) -> Result<(Self, MainFunc)> {
        let memory = instance
            .get_memory(&mut *store, "memory")
            .ok_or_else(|| Error::Load("the module exports no memory".to_owned()))?;
        let export = |store: &mut Store<Host>, name: &str| {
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
            .get_func(&mut *store, abi::INVOKE_FAST)
            .and_then(|func| func.typed(&*store).ok());
        let launch = instance
            .get_func(&mut *store, abi::LAUNCH)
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

/// Host context carried inside a wasmtime `Store` and shared by `builtins` and `deployment`
/// instances of a [`crate::Registry`].
pub(crate) struct Host {
    pub(crate) objects: Objects,
    pub(crate) table: CoreRegistry<Entry>,
    /// Which origin is currently current `main` or executing an active frame.
    pub(crate) active_origin: Origin,
    /// The number in `objects` of each origin's module instance, by origin (`Builtin`,
    /// `Deployment`): each instance has a handle table of its own, so an instance reaches only
    /// the handles lent to it or made by it.
    instances: [usize; 2],
    /// Exported handles of the instantiated modules, indexed by [`Origin`]. Each is shared by
    /// reference within the store so calls avoid cloning wasmtime's function type handles.
    pub(crate) exports: [Option<Arc<ModuleExports>>; 2],
    /// Text of the last boundary error read by `hlse::error`.
    pub(crate) error: String,
    /// Panic text reported by `hlse::panic` right before a wasm trap.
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
    /// Nesting depth of active timed wasm invocations on this store (`> 0` holds one active slot
    /// on the process-wide `hlse-epoch` ticker so it ticks only while timed calls run).
    active_timed_depth: u32,
    /// The budget the active call was armed with, which a host object's delivery replenishes
    /// ([`replenish_budget`]); `None` before the first call.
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
    /// Why the deployment instance ended, if it trapped (single source of truth shared by
    /// `Registry` and host imports so `Builtin -> Deployment` calls cannot re-enter a dead
    /// deployment instance).
    pub(crate) deployment_ended: Option<Error>,
    /// The `(interface, path)` of every registration taken down after its fault, in order.
    pub(crate) taken_down: Vec<(String, String)>,
    /// Fuel consumed before in-call budget replenishments (`replenish_budget`) during the active
    /// invocation, added to the final remaining-fuel delta when the call returns.
    pub(crate) fuel_accumulated: u64,
}

impl Drop for Host {
    fn drop(&mut self) {
        if self.active_timed_depth > 0 {
            self.active_timed_depth = 0;
            crate::leave_timed_call();
        }
    }
}

impl Host {
    pub(crate) fn exports(&self, origin: Origin) -> Option<Arc<ModuleExports>> {
        self.exports[origin as usize].clone()
    }

    pub(crate) fn set_exports(&mut self, origin: Origin, exports: Option<Arc<ModuleExports>>) {
        self.exports[origin as usize] = exports;
    }

    pub(crate) fn has_builtins(&self) -> bool {
        self.exports[Origin::Builtin as usize].is_some()
    }

    /// The linear memory of `origin`'s module instance: a handle into the store, read without
    /// taking its exports.
    pub(crate) fn memory(&self, origin: Origin) -> Option<Memory> {
        self.exports[origin as usize]
            .as_deref()
            .map(|exports| exports.memory)
    }

    /// The number in `objects` of `origin`'s module instance.
    pub(crate) fn instance(&self, origin: Origin) -> usize {
        self.instances[origin as usize]
    }

    /// Sets `origin`'s module instance slot without exiting the previous slot (used during
    /// transactional store rebuilds where old slots are exited only on commit).
    pub(crate) fn set_instance(&mut self, origin: Origin, instance: usize) {
        self.instances[origin as usize] = instance;
    }

    /// Allocates a fresh handle table for `origin` without exiting its previous slot yet.
    pub(crate) fn allocate_instance(&mut self, origin: Origin) -> Result<usize> {
        let instance = self.objects.instantiate().map_err(|fault| {
            Error::Load(format!(
                "the store's services do not fit a new instance: {fault}"
            ))
        })?;
        self.instances[origin as usize] = instance;
        Ok(instance)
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
    pub(super) fn renew(&mut self, origin: Origin) -> Result<()> {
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
    /// caller processes ([`replenish_budget`]).
    static REPLENISHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clears the per-thread budget-replenishment flag before entering a host object call.
pub(super) fn clear_replenished() {
    REPLENISHED.set(false);
}

/// Consumes whether a host object call on this thread replenished the instance's budget.
pub(super) fn take_replenished() -> bool {
    REPLENISHED.replace(false)
}

/// Called by a host object's implementation while it serves a call from an instance: the call
/// delivers the instance a batch of the input the instance's call processes (the next rows of a
/// table it reads through a cursor), and the instance's call has its whole budget replenished
/// once the object returns, as a constant-bandwidth server replenishes a task's budget. A budget
/// then bounds the work an instance does between two deliveries, so a call that consumes an
/// input of any length, a batch at a time, runs while each batch is processed within the budget;
/// a call that receives nothing is bounded as before.
pub fn replenish_budget() {
    REPLENISHED.set(true);
}

/// The crossings of the module boundary the calling thread made since it last asked.
pub fn take_crossings() -> u64 {
    CROSSINGS.replace(0)
}

/// Creates a fresh [`Store`] configured with fuel metering, epoch interruption, memory limits,
/// and boundary crossing instrumentation.
pub(crate) fn new_store(objects: Objects, budget: Budget) -> Result<Store<Host>> {
    let engine = crate::engine()?;
    let host = Host {
        objects,
        table: CoreRegistry::new(),
        active_origin: Origin::Builtin,
        // Table 0 is the base's own: no module instance reaches it.
        instances: [0; 2],
        exports: [None, None],
        error: String::new(),
        panic: None,
        fault: None,
        wasm_remaining_ticks: None,
        wasm_entered_epoch: None,
        active_timed_depth: 0,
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
        deployment_ended: None,
        taken_down: Vec::new(),
        fuel_accumulated: 0,
    };
    let mut store = Store::new(engine, host);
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
                let calling_wasm = matches!(hook, CallHook::CallingWasm);
                if calling_wasm {
                    CROSSINGS.set(CROSSINGS.get() + 1);
                }
                let state = store.data_mut();
                if let Some(remaining_ticks) = state.wasm_remaining_ticks {
                    if remaining_ticks == 0 {
                        state.fault = Some(Fault::EpochTimeout);
                        return Err(wasmtime::Error::msg(Fault::EpochTimeout.to_string()));
                    }
                    if calling_wasm {
                        if state.active_timed_depth == 0 {
                            crate::enter_timed_call();
                        }
                        state.active_timed_depth = state.active_timed_depth.saturating_add(1);
                    }
                    state.wasm_entered_epoch = Some(crate::current_epoch_acquire());
                }
            }
            CallHook::CallingHost | CallHook::ReturningFromWasm => {
                let returning_wasm = matches!(hook, CallHook::ReturningFromWasm);
                if !returning_wasm {
                    CROSSINGS.set(CROSSINGS.get() + 1);
                }
                let state = store.data_mut();
                if let Some(entered) = state.wasm_entered_epoch.take()
                    && let Some(remaining_ticks) = state.wasm_remaining_ticks.as_mut()
                {
                    let elapsed = crate::current_epoch_acquire().saturating_sub(entered);
                    *remaining_ticks = remaining_ticks.saturating_sub(elapsed);
                }
                if returning_wasm && state.active_timed_depth > 0 {
                    state.active_timed_depth -= 1;
                    if state.active_timed_depth == 0 {
                        crate::leave_timed_call();
                    }
                }
            }
        }
        Ok(())
    });
    Ok(store)
}

/// Arms fuel and epoch deadline for one call into `store`.
pub(crate) fn arm_budget(store: &mut Store<Host>, budget: Budget) -> Result<()> {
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

/// Bounds-checked slice view directly into linear memory without copying.
pub(super) fn memory_slice(data: &[u8], pointer: u32, len: u32) -> wasmtime::Result<&[u8]> {
    let start = pointer as usize;
    let end = start
        .checked_add(len as usize)
        .ok_or_else(|| wasmtime::Error::msg("out of bounds memory access"))?;
    data.get(start..end)
        .ok_or_else(|| wasmtime::Error::msg("out of bounds memory access"))
}

/// Writes `input` into `exports`'s linear memory (skipping `alloc` for empty inputs), invokes
/// `entry::method`, and decodes the `Result<T, String>` envelope directly from linear memory
/// before freeing, avoiding an extra copy and allocating/crossing nothing for `()`-returning calls.
pub(crate) fn exchange_respond(
    mut ctx: impl AsContextMut<Data = Host>,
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

/// Non-consuming classification of a wasmtime trap (used inside host imports so the outer
/// `Registry::invoke` still observes the original `fault`/`panic` state while unwinding).
pub(crate) fn peek_trap(state: &Host, error: &wasmtime::Error) -> Error {
    if let Some(fault) = &state.fault {
        return Error::Fault(fault.clone());
    }
    if let Some(panic) = &state.panic {
        return Error::Ended(format!("the package panicked: {panic}"));
    }
    match error.downcast_ref::<wasmtime::Trap>() {
        Some(wasmtime::Trap::OutOfFuel) => Error::Fault(Fault::OutOfFuel),
        Some(wasmtime::Trap::Interrupt) => Error::Fault(Fault::EpochTimeout),
        Some(trap) => Error::Ended(format!("it trapped: {trap}")),
        None => Error::Ended(format!("{error:#}")),
    }
}

/// Classifies a wasmtime trap into a typed [`Error::Fault`] or [`Error::Ended`].
pub(crate) fn classify_trap(state: &mut Host, error: &wasmtime::Error) -> Error {
    let classified = peek_trap(state, error);
    state.fault = None;
    state.panic = None;
    classified
}

/// Hands `span` to the store's observer.
pub(crate) fn observe(state: &mut Host, span: &Span) {
    if let Some(observer) = state.observer.as_mut() {
        observer(span);
    }
}
