//! An instance of a deployment's module: its store, its table, the fuel of each call, and the
//! base's functions it imports.

use std::time::Instant as Clock;

use serde::Serialize;
use serde::de::DeserializeOwned;
use uniserve::abi::{self, ARG_ENTRY, ArgKind};
use uniserve::mesh::{Axis, Split};
use wasmtime::{
    CallHook, Caller, Linker, Memory, Store, StoreLimits, StoreLimitsBuilder, TypedFunc,
};

use crate::table::{Entry, Table};
use crate::{Error, Result};
use uniserve::host::{Argument, Host};

/// The name of the base's function a rewritten function calls at its entry and exit.
pub const PROBE: &str = "probe";

/// A deployment's module, compiled once and instantiated any number of times.
#[derive(Clone)]
pub struct Module {
    module: wasmtime::Module,
    /// The bytes it compiled from, which a probed copy is rewritten from
    /// ([`Module::probed`]).
    pub(crate) bytes: std::sync::Arc<[u8]>,
}

impl std::fmt::Debug for Module {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Module").finish_non_exhaustive()
    }
}

impl Module {
    /// Compiles the module `bytes`.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] for bytes that are not a module this engine compiles.
    pub fn new(bytes: &[u8]) -> Result<Self> {
        let module = wasmtime::Module::new(crate::engine()?, bytes)
            .map_err(|error| Error::Load(format!("the bytes do not compile: {error}")))?;

        Ok(Self {
            module,
            bytes: bytes.into(),
        })
    }

    /// Instantiates this compiled module against `linker` in `store`.
    fn instantiate<H>(
        &self,
        linker: &Linker<State<H>>,
        store: &mut Store<State<H>>,
    ) -> Result<wasmtime::Instance> {
        linker
            .instantiate(store, &self.module)
            .map_err(|error| Error::Load(format!("the module does not instantiate: {error}")))
    }
}

/// What every call the base makes into an instance runs within.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    /// The fuel of one call from the base, the calls it makes back into the instance included:
    /// roughly the wasm instructions it may execute.
    pub fuel: u64,
    /// The bytes the instance's linear memory may grow to.
    pub memory: usize,
}

impl Budget {
    /// The budget of a model's instance: a forward of a large model crosses the boundary a few
    /// thousand times and executes well under a billion instructions; its memory holds the
    /// model's module tree and a step's handles.
    pub const MODEL: Budget = Budget {
        fuel: 20_000_000_000,
        memory: 1 << 30,
    };

    /// The budget of the daemon's instance, which its controllers and its processors run in:
    /// a controller's `tune` reads a few time series and returns options, and a processor's
    /// `render` and `parse` read a conversation's text once each, a few hundred instructions a
    /// byte of a conversation of a few megabytes at most.
    pub const DAEMON: Budget = Budget {
        fuel: 2_000_000_000,
        memory: 1 << 30,
    };
}

/// One call through the core, as a probe sees it: the function and when it entered and
/// returned.
#[derive(Clone, Debug, PartialEq)]
pub struct Span {
    /// The interface: `Model`, `Kernel`, `Schedule`.
    pub interface: String,
    /// The key the call resolved, and the path its implementation is registered at.
    pub key: String,
    /// The method's index in the interface's declaration order.
    pub method: u32,
    /// Whether the implementation is the module's; a kernel of the base is not.
    pub module: bool,
    /// When the call entered.
    pub start: Clock,
    /// When it returned.
    pub end: Clock,
}

/// An observer of every span an instance closes.
type Observer = Box<dyn FnMut(&Span) + Send>;

/// The store's data: the embedder, the table the module's `main` filled, and the state of the
/// call in progress.
struct State<H> {
    host: H,
    table: Table,
    /// The text of the last base function that failed, which the import `error` returns.
    error: String,
    /// The text of a panic of the package, the reason of the trap that follows it.
    panic: Option<String>,
    limits: StoreLimits,
    observer: Option<Observer>,
}

thread_local! {
    /// The crossings of the module boundary on this thread since [`take_crossings`] last read
    /// them, in every instance the thread called.
    static CROSSINGS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The crossings of the module boundary the calling thread made since it last asked, which it
/// now reads as none: each call of the base into an instance of a deployment's module, and each
/// call of the base from the module's code, counted once with its return. A built-in package,
/// linked natively, crosses nothing.
pub fn take_crossings() -> u64 {
    CROSSINGS.replace(0)
}

/// An instance of a deployment's module.
///
/// Its calls run one at a time (`&mut self`). A trap, a call past its fuel and a breach of the
/// boundary's layout end the instance: every later call fails with the reason
/// ([`Error::Ended`]), and the base loads the module again.
pub struct Instance<H: Host> {
    store: Store<State<H>>,
    memory: Memory,
    alloc: TypedFunc<u32, u32>,
    free: TypedFunc<(u32, u32), ()>,
    invoke: TypedFunc<(u32, u32, u32, u32, u32), u64>,
    budget: Budget,
    ended: Option<String>,
}

impl<H: Host> Instance<H> {
    /// Instantiates `module` with `host` as the base's side and runs the deployment's `main`,
    /// which registers its implementations.
    ///
    /// # Errors
    ///
    /// [`Error::Load`] when the module imports a function this base does not provide, lacks
    /// an export of the boundary, or its `main` traps or fails.
    pub fn new(module: &Module, host: H, budget: Budget) -> Result<Self> {
        let engine = crate::engine()?;
        let mut linker = Linker::new(engine);
        link(&mut linker).map_err(|error| Error::Load(format!("linking: {error}")))?;

        let state = State {
            host,
            table: Table::new(),
            error: String::new(),
            panic: None,
            limits: StoreLimitsBuilder::new()
                .memory_size(budget.memory)
                .instances(1)
                .build(),
            observer: None,
        };
        let mut store = Store::new(engine, state);
        store.limiter(|state| &mut state.limits);
        store.call_hook(|_, hook| {
            // A call into the module and a call of the base from it each cross the boundary
            // once; their returns are the same crossings' ends.
            if matches!(hook, CallHook::CallingWasm | CallHook::CallingHost) {
                CROSSINGS.set(CROSSINGS.get() + 1);
            }
            Ok(())
        });
        store
            .set_fuel(budget.fuel)
            .map_err(|error| Error::Load(format!("the engine meters no fuel: {error}")))?;

        let instance = module.instantiate(&linker, &mut store)?;
        let memory = instance
            .get_memory(&mut store, "memory")
            .ok_or_else(|| Error::Load("the module exports no memory".to_owned()))?;
        let export = |store: &mut Store<State<H>>, name: &str| {
            instance
                .get_func(&mut *store, name)
                .ok_or_else(|| Error::Load(format!("the module exports no `{name}`")))
        };
        let typed = |error: wasmtime::Error| Error::Load(format!("an export's signature: {error}"));

        let alloc = export(&mut store, abi::ALLOC)?
            .typed(&store)
            .map_err(typed)?;
        let free = export(&mut store, abi::FREE)?
            .typed(&store)
            .map_err(typed)?;
        let invoke = export(&mut store, abi::INVOKE)?
            .typed(&store)
            .map_err(typed)?;
        let main: TypedFunc<(i32, i32), i32> = export(&mut store, abi::MAIN)?
            .typed(&store)
            .map_err(typed)?;

        // The deployment's `main` registers its packages' implementations, in its order.
        let code = main.call(&mut store, (0, 0)).map_err(|error| {
            let reason = reason(store.data_mut(), &error);
            Error::Load(format!("the deployment's main: {reason}"))
        })?;
        if code != 0 {
            return Err(Error::Load(format!(
                "the deployment's main returned {code}"
            )));
        }

        Ok(Self {
            store,
            memory,
            alloc,
            free,
            invoke,
            budget,
            ended: None,
        })
    }

    /// The table the deployment's `main` registered.
    pub fn table(&self) -> &Table {
        &self.store.data().table
    }

    /// The base's side of the instance.
    pub fn host(&self) -> &H {
        &self.store.data().host
    }

    /// The base's side of the instance, to lend a call's arguments in it.
    pub fn host_mut(&mut self) -> &mut H {
        &mut self.store.data_mut().host
    }

    /// Hands every span the instance closes from here on to `observer`.
    pub fn observe(&mut self, observer: impl FnMut(&Span) + Send + 'static) {
        self.store.data_mut().observer = Some(Box::new(observer));
    }

    /// Why the instance ended, if it did.
    pub fn ended(&self) -> Option<&str> {
        self.ended.as_deref()
    }

    /// Calls method `method` of the implementation of `interface` that covers `key`, with the
    /// arguments `input` (their message), and returns the message of its result's value.
    ///
    /// # Errors
    ///
    /// [`Error::Unresolved`] for a key no registration covers, [`Error::Call`] for an error the
    /// implementation returned, and [`Error::Ended`] when the call ended the instance or it had
    /// ended before.
    pub fn invoke(
        &mut self,
        interface: &str,
        key: &str,
        method: u32,
        input: &[u8],
    ) -> Result<Vec<u8>> {
        if let Some(reason) = &self.ended {
            return Err(Error::Ended(reason.clone()));
        }
        let (path, entry) = self
            .table()
            .resolve(interface, key)
            .map(|(path, entry)| (path.to_owned(), entry))
            .ok_or_else(|| Error::Unresolved {
                interface: interface.to_owned(),
                key: key.to_owned(),
            })?;

        self.store
            .set_fuel(self.budget.fuel)
            .map_err(|error| Error::Ended(format!("setting the call's fuel: {error}")))?;
        let start = Clock::now();
        let result = self.exchange(entry, method, input);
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
                let reason = reason(self.store.data_mut(), &error);
                self.ended = Some(reason.clone());
                Err(Error::Ended(reason))
            }
        }
    }

    /// [`Self::invoke`] with the arguments `arguments` and a result of type `R`.
    ///
    /// # Errors
    ///
    /// As [`Self::invoke`], and [`Error::Ended`] for a result that is not an `R`'s message.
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
            self.ended = Some(reason.clone());
            Error::Ended(reason)
        })
    }

    /// Writes `input` into the module, calls `entry` through `uniserve_invoke` and reads the
    /// packed reply.
    fn exchange(&mut self, entry: Entry, method: u32, input: &[u8]) -> wasmtime::Result<Vec<u8>> {
        let len = u32::try_from(input.len())?;
        let pointer = self.alloc.call(&mut self.store, len)?;
        self.memory
            .write(&mut self.store, pointer as usize, input)?;

        let packed = self.invoke.call(
            &mut self.store,
            (entry.dispatch, entry.entry, method, pointer, len),
        )?;
        let (pointer, len) = abi::unpack(packed);
        let mut reply = vec![0; len as usize];
        self.memory
            .read(&self.store, pointer as usize, &mut reply)?;
        self.free.call(&mut self.store, (pointer, len))?;

        Ok(reply)
    }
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

/// Why a call into the module failed: the package's panic when it reported one, otherwise the
/// trap.
fn reason<H>(state: &mut State<H>, error: &wasmtime::Error) -> String {
    match state.panic.take() {
        Some(panic) => format!("the package panicked: {panic}"),
        None => match error.downcast_ref::<wasmtime::Trap>() {
            Some(wasmtime::Trap::OutOfFuel) => "it ran past its fuel".to_owned(),
            Some(trap) => format!("it trapped: {trap}"),
            None => format!("{error:#}"),
        },
    }
}

/// Hands `span` to the instance's observer.
fn observe<H>(state: &mut State<H>, span: &Span) {
    if let Some(observer) = state.observer.as_mut() {
        observer(span);
    }
}

/// The bytes `len` at `pointer` of the caller's memory.
fn read<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    pointer: u32,
    len: u32,
) -> wasmtime::Result<Vec<u8>> {
    let memory = memory(caller)?;
    let mut bytes = vec![0; len as usize];
    memory.read(&*caller, pointer as usize, &mut bytes)?;
    Ok(bytes)
}

/// The string `len` at `pointer` of the caller's memory.
fn text<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    pointer: u32,
    len: u32,
) -> wasmtime::Result<String> {
    Ok(String::from_utf8(read(caller, pointer, len)?)?)
}

fn memory<H: Host>(caller: &mut Caller<'_, State<H>>) -> wasmtime::Result<Memory> {
    caller
        .get_export("memory")
        .and_then(|export| export.into_memory())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no memory"))
}

/// Hands `bytes` to the module in a buffer of its own allocator: their packed pointer and length.
fn give<H: Host>(caller: &mut Caller<'_, State<H>>, bytes: &[u8]) -> wasmtime::Result<u64> {
    let alloc: TypedFunc<u32, u32> = caller
        .get_export(abi::ALLOC)
        .and_then(|export| export.into_func())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no allocator"))?
        .typed(&*caller)?;
    let len = u32::try_from(bytes.len())?;
    let pointer = alloc.call(&mut *caller, len)?;
    memory(caller)?.write(&mut *caller, pointer as usize, bytes)?;

    Ok(abi::pack(pointer, len))
}

/// The extents `rank` at `pointer`, little-endian `u64`s.
fn extents<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    pointer: u32,
    rank: u32,
) -> wasmtime::Result<Vec<u64>> {
    let bytes = read(caller, pointer, rank.saturating_mul(8))?;
    Ok(bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|extent| u64::from_le_bytes(*extent))
        .collect())
}

/// Records a base function's failure for the import `error`, and returns the failed status.
fn failed<H>(caller: &mut Caller<'_, State<H>>, error: String) -> i32 {
    caller.data_mut().error = error;
    abi::FAILED
}

/// A handle as the boundary returns it: non-negative, or negative on failure.
fn handle<H>(caller: &mut Caller<'_, State<H>>, result: std::result::Result<u32, String>) -> i64 {
    match result {
        Ok(handle) => i64::from(handle),
        Err(error) => i64::from(failed(caller, error)),
    }
}

/// The mesh axis of the boundary code `code`.
fn mesh_axis(code: u32) -> std::result::Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no axis of the mesh has the code {code}"))
}

/// A status as the boundary returns it.
fn status<H>(caller: &mut Caller<'_, State<H>>, result: std::result::Result<(), String>) -> i32 {
    match result {
        Ok(()) => abi::OK,
        Err(error) => failed(caller, error),
    }
}

/// The operator call `key` whose implementation is the module's `entry`: the typed arguments at
/// `typed` are taken by the kernel's dispatch.
fn launch_module<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    entry: Entry,
    typed: u32,
) -> wasmtime::Result<std::result::Result<(), String>> {
    let input =
        abi::encode(&u64::from(typed)).map_err(|error| wasmtime::Error::msg(error.to_string()))?;
    let (pointer, len) = abi::unpack(give(caller, &input)?);
    let invoke: TypedFunc<(u32, u32, u32, u32, u32), u64> = caller
        .get_export(abi::INVOKE)
        .and_then(|export| export.into_func())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no invoke"))?
        .typed(&*caller)?;

    let packed = invoke.call(&mut *caller, (entry.dispatch, entry.entry, 0, pointer, len))?;
    let (pointer, len) = abi::unpack(packed);
    let reply = read(caller, pointer, len)?;
    let free: TypedFunc<(u32, u32), ()> = caller
        .get_export(abi::FREE)
        .and_then(|export| export.into_func())
        .ok_or_else(|| wasmtime::Error::msg("the module exports no free"))?
        .typed(&*caller)?;
    free.call(&mut *caller, (pointer, len))?;

    Ok(respond(&reply)
        .map(|_| ())
        .map_err(|error| error.to_string()))
}

/// A call at `key` of a function an update changed, computed by both sides on the same inputs
/// (`specs/design.md` §5.4): the module's kernel `entry`, the candidate, writes shadow outputs in
/// place of the tensors the call writes, each holding its tensor's bytes; the host then computes
/// the reference, the call as the side the update replaces computes it, into the tensors
/// themselves, and compares the pair ([`Host::compare`]).
fn compared<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    key: &str,
    entry: Entry,
    typed: u32,
    (entries, count): (u32, u32),
) -> wasmtime::Result<std::result::Result<(), String>> {
    let (arguments, outputs) = arguments(caller, entries, count)?;
    if !outputs.is_empty() {
        return Ok(Err(format!(
            "the call at `{key}` makes tensors, which a comparison of its two sides cannot lend"
        )));
    }
    let written: Vec<u32> = arguments
        .iter()
        .filter_map(|argument| match argument {
            Argument::Write(handle) => Some(*handle),
            _ => None,
        })
        .collect();

    if let Err(error) = caller.data_mut().host.lend(&written) {
        return Ok(Err(error));
    }
    let start = Clock::now();
    let candidate = launch_module(caller, entry, typed)?;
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
    let host = &mut caller.data_mut().host;
    let restored = host.restore(&written);
    if let Err(error) = candidate.and(restored) {
        return Ok(Err(error));
    }

    Ok(host.compare(key, &arguments, &written))
}

/// A call at `key` of a function an update changed that the base's kernel computes on the
/// candidate side, `arguments` making no tensor: the base's kernel writes shadow outputs in place
/// of the tensors the call writes, and the host computes the reference into the tensors
/// themselves and compares the pair, as [`compared`] does for a module's kernel.
fn compared_base<H: Host>(
    host: &mut H,
    key: &str,
    arguments: &[Argument],
) -> std::result::Result<(), String> {
    let written: Vec<u32> = arguments
        .iter()
        .filter_map(|argument| match argument {
            Argument::Write(handle) => Some(*handle),
            _ => None,
        })
        .collect();

    host.lend(&written)?;
    let candidate = host.call(key, arguments).map(drop);
    let restored = host.restore(&written);
    candidate.and(restored)?;

    host.compare(key, arguments, &written)
}

/// The arguments of an operator call to a kernel of the base, decoded from their entries, with
/// the addresses the handles of its outputs are written to.
fn arguments<H: Host>(
    caller: &mut Caller<'_, State<H>>,
    pointer: u32,
    count: u32,
) -> wasmtime::Result<(Vec<Argument>, Vec<u32>)> {
    let bytes = read(caller, pointer, count.saturating_mul(ARG_ENTRY as u32))?;
    let mut arguments = Vec::with_capacity(count as usize);
    let mut outputs = Vec::new();

    for entry in bytes.as_chunks::<ARG_ENTRY>().0 {
        // An entry: its kind, four bytes of zeros, and its value.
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

/// Links the base's functions a module imports ([`uniserve::abi`]) to the instance's [`Host`].
fn link<H: Host>(linker: &mut Linker<State<H>>) -> wasmtime::Result<()> {
    const M: &str = abi::IMPORTS;

    linker.func_wrap(
        M,
        "register",
        |mut caller: Caller<'_, State<H>>,
         interface: u32,
         interface_len: u32,
         key: u32,
         key_len: u32,
         entry: u32,
         dispatch: u32| {
            let interface = text(&mut caller, interface, interface_len)?;
            let key = text(&mut caller, key, key_len)?;
            caller
                .data_mut()
                .table
                .insert(&interface, &key, Entry { entry, dispatch });
            Ok(())
        },
    )?;

    linker.func_wrap(M, "error", |mut caller: Caller<'_, State<H>>| {
        let error = std::mem::take(&mut caller.data_mut().error);
        give(&mut caller, error.as_bytes())
    })?;

    linker.func_wrap(
        M,
        "panic",
        |mut caller: Caller<'_, State<H>>, pointer: u32, len: u32| {
            let message = text(&mut caller, pointer, len)?;
            caller.data_mut().panic = Some(message);
            Ok(())
        },
    )?;

    linker.func_wrap(
        M,
        "checkpoint_file",
        |mut caller: Caller<'_, State<H>>, checkpoint: u32, name: u32, len: u32| {
            let name = text(&mut caller, name, len)?;
            match caller.data_mut().host.checkpoint_file(checkpoint, &name) {
                Ok(bytes) => Ok(give(&mut caller, &bytes)? as i64),
                Err(error) => Ok(i64::from(failed(&mut caller, error))),
            }
        },
    )?;

    linker.func_wrap(
        M,
        "context_field",
        |mut caller: Caller<'_, State<H>>, present: u32, layer: u64, operator: u32, len: u32| {
            let operator = text(&mut caller, operator, len)?;
            match caller
                .data_mut()
                .host
                .context_field(present, layer, &operator)
            {
                Ok(handles) => {
                    let bytes = abi::encode(&handles)
                        .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
                    Ok(give(&mut caller, &bytes)? as i64)
                }
                Err(error) => Ok(i64::from(failed(&mut caller, error))),
            }
        },
    )?;

    linker.func_wrap(
        M,
        "checkpoint_holds",
        |mut caller: Caller<'_, State<H>>, checkpoint: u32, name: u32, len: u32| {
            let name = text(&mut caller, name, len)?;
            match caller.data_mut().host.checkpoint_holds(checkpoint, &name) {
                Ok(holds) => Ok(i32::from(holds)),
                Err(error) => Ok(failed(&mut caller, error)),
            }
        },
    )?;

    linker.func_wrap(
        M,
        "checkpoint_tensor",
        |mut caller: Caller<'_, State<H>>,
         checkpoint: u32,
         name: u32,
         len: u32,
         shard: u32,
         shard_len: u32| {
            let name = text(&mut caller, name, len)?;
            let (axis, split): (u32, Split) = abi::decode(&read(&mut caller, shard, shard_len)?)
                .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
            let result = caller
                .data_mut()
                .host
                .checkpoint_tensor(checkpoint, &name, axis, split);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "checkpoint_mesh",
        |mut caller: Caller<'_, State<H>>, checkpoint: u32, component: u32, len: u32| {
            let component = text(&mut caller, component, len)?;
            let mesh = caller
                .data_mut()
                .host
                .checkpoint_mesh(checkpoint, &component)
                .and_then(|mesh| abi::encode(&mesh).map_err(|error| error.to_string()));
            match mesh {
                Ok(bytes) => Ok(give(&mut caller, &bytes)? as i64),
                Err(error) => Ok(i64::from(failed(&mut caller, error))),
            }
        },
    )?;

    linker.func_wrap(
        M,
        "expert_order",
        |mut caller: Caller<'_, State<H>>, block: u32, len: u32| {
            let block = text(&mut caller, block, len)?;
            let order = caller.data_mut().host.expert_order(&block);
            let bytes: Vec<u8> = order.iter().flat_map(|slot| slot.to_le_bytes()).collect();
            give(&mut caller, &bytes)
        },
    )?;

    linker.func_wrap(
        M,
        "checkpoint_select",
        |mut caller: Caller<'_, State<H>>, checkpoint: u32, parts: u32, parts_len: u32| {
            let parts: Vec<uniserve::base::Part> =
                abi::decode(&read(&mut caller, parts, parts_len)?)
                    .map_err(|error| wasmtime::Error::msg(error.to_string()))?;
            let result = caller.data_mut().host.checkpoint_select(checkpoint, &parts);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_shape",
        |mut caller: Caller<'_, State<H>>, tensor: u32| {
            let shape = caller
                .data_mut()
                .host
                .tensor_shape(tensor)
                .map_err(wasmtime::Error::msg)?;
            let bytes: Vec<u8> = shape
                .iter()
                .flat_map(|extent| extent.to_le_bytes())
                .collect();
            give(&mut caller, &bytes)
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_dtype",
        |mut caller: Caller<'_, State<H>>, tensor: u32| {
            caller
                .data_mut()
                .host
                .tensor_dtype(tensor)
                .map_err(wasmtime::Error::msg)
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_temporary",
        |mut caller: Caller<'_, State<H>>, shape: u32, rank: u32, dtype: u32| {
            let shape = extents(&mut caller, shape, rank)?;
            caller
                .data_mut()
                .host
                .tensor_temporary(&shape, dtype)
                .map_err(wasmtime::Error::msg)
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_new",
        |mut caller: Caller<'_, State<H>>, shape: u32, rank: u32, dtype: u32| {
            let shape = extents(&mut caller, shape, rank)?;
            caller
                .data_mut()
                .host
                .tensor_new(&shape, dtype)
                .map_err(wasmtime::Error::msg)
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_host",
        |mut caller: Caller<'_, State<H>>,
         shape: u32,
         rank: u32,
         dtype: u32,
         bytes: u32,
         len: u32| {
            let shape = extents(&mut caller, shape, rank)?;
            let bytes = read(&mut caller, bytes, len)?;
            let result = caller.data_mut().host.tensor_host(&shape, dtype, &bytes);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_release",
        |mut caller: Caller<'_, State<H>>, tensor: u32| {
            caller.data_mut().host.tensor_release(tensor);
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_reshape",
        |mut caller: Caller<'_, State<H>>, tensor: u32, shape: u32, rank: u32| {
            let shape = extents(&mut caller, shape, rank)?;
            let result = caller.data_mut().host.tensor_reshape(tensor, &shape);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "tensor_narrow",
        |mut caller: Caller<'_, State<H>>, tensor: u32, axis: u32, start: u64, len: u64| {
            let result = caller
                .data_mut()
                .host
                .tensor_narrow(tensor, axis, start, len);
            handle(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "call",
        |mut caller: Caller<'_, State<H>>,
         key: u32,
         key_len: u32,
         typed: u32,
         entries: u32,
         count: u32| {
            let key = text(&mut caller, key, key_len)?;
            let start = Clock::now();

            // The kernel the registry resolves: the module's own at the longest path, else
            // the base's.
            let resolved = caller
                .data()
                .table
                .resolve("Kernel", &key)
                .map(|(path, entry)| (path.to_owned(), entry));
            let (path, module, result) = match resolved {
                Some((path, entry)) => {
                    if let Err(error) = caller.data_mut().host.begin_call(&key, &path) {
                        return Ok(status(&mut caller, Err(error)));
                    }
                    let result = if caller.data_mut().host.compares(&key) {
                        compared(&mut caller, &key, entry, typed, (entries, count))?
                    } else {
                        launch_module(&mut caller, entry, typed)?
                    };
                    let ended = caller.data_mut().host.end_call(&key, &path);
                    (path, true, result.and(ended))
                }
                None => {
                    let (arguments, outputs) = arguments(&mut caller, entries, count)?;
                    // A call of a changed function the base's kernel computes on this side (a
                    // path only the side the update replaces registers a kernel at) is compared
                    // as a module's kernel is; one that makes tensors has nothing to lend.
                    let host = &mut caller.data_mut().host;
                    if outputs.is_empty() && host.compares(&key) {
                        let result = compared_base(host, &key, &arguments);
                        let span = Span {
                            interface: "Kernel".to_owned(),
                            key: key.clone(),
                            method: 0,
                            module: false,
                            start,
                            end: Clock::now(),
                        };
                        observe(caller.data_mut(), &span);
                        return Ok(status(&mut caller, result));
                    }
                    let result = caller.data_mut().host.call(&key, &arguments);
                    let result = match result {
                        Ok(handles) if handles.len() == outputs.len() => {
                            let memory = memory(&mut caller)?;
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
            Ok(status(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "module",
        |mut caller: Caller<'_, State<H>>, message: u32, len: u32| {
            let message = read(&mut caller, message, len)?;
            let result = caller.data_mut().host.module(&message);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "launch",
        |mut caller: Caller<'_, State<H>>, module: u32, grid: u32, entries: u32, count: u32| {
            let grid = extents(&mut caller, grid, 3)?;
            let grid = [grid[0], grid[1], grid[2]];
            let (arguments, _) = arguments(&mut caller, entries, count)?;
            let result = caller.data_mut().host.launch(module, grid, &arguments);
            Ok(status(&mut caller, result))
        },
    )?;

    // A runner's calls: the base captures and replays its graphs and executes its steps.
    linker.func_wrap(
        M,
        "capture",
        |mut caller: Caller<'_, State<H>>, bucket: u32, len: u32| {
            let bucket = read(&mut caller, bucket, len)?;
            let result = caller.data_mut().host.capture(&bucket);
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "replay",
        |mut caller: Caller<'_, State<H>>, graph: u32, batch: u32| {
            let result = caller.data_mut().host.replay(graph, batch);
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "execute",
        |mut caller: Caller<'_, State<H>>, call: u32, len: u32, batch: u32| {
            let call = read(&mut caller, call, len)?;
            let result = caller.data_mut().host.execute(&call, batch);
            Ok(status(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "copy",
        |mut caller: Caller<'_, State<H>>, to: u32, from: u32| {
            let result = caller.data_mut().host.copy(to, from);
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "all_reduce",
        |mut caller: Caller<'_, State<H>>, axis: u32, tensor: u32| {
            let result =
                mesh_axis(axis).and_then(|axis| caller.data_mut().host.all_reduce(axis, tensor));
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "all_gather",
        |mut caller: Caller<'_, State<H>>, axis: u32, send: u32, receive: u32| {
            let result = mesh_axis(axis)
                .and_then(|axis| caller.data_mut().host.all_gather(axis, send, receive));
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "all_to_all",
        |mut caller: Caller<'_, State<H>>, axis: u32, send: u32, receive: u32| {
            let result = mesh_axis(axis)
                .and_then(|axis| caller.data_mut().host.all_to_all(axis, send, receive));
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "start_all_to_all",
        |mut caller: Caller<'_, State<H>>, axis: u32, send: u32, receive: u32| {
            let result = mesh_axis(axis)
                .and_then(|axis| caller.data_mut().host.start_all_to_all(axis, send, receive));
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "start_gather_rows",
        |mut caller: Caller<'_, State<H>>,
         axis: u32,
         gathered: u32,
         own: u64,
         first: u64,
         count: u64| {
            let result = mesh_axis(axis).and_then(|axis| {
                caller
                    .data_mut()
                    .host
                    .start_gather_rows(axis, gathered, own, (first, count))
            });
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "wait",
        |mut caller: Caller<'_, State<H>>, axis: u32, work: u32| {
            let result = mesh_axis(axis).and_then(|axis| caller.data_mut().host.wait(axis, work));
            status(&mut caller, result)
        },
    )?;

    linker.func_wrap(
        M,
        "broadcast",
        |mut caller: Caller<'_, State<H>>, axis: u32, tensor: u32, root: u32| {
            let result = mesh_axis(axis)
                .and_then(|axis| caller.data_mut().host.broadcast(axis, tensor, root));
            Ok(handle(&mut caller, result))
        },
    )?;

    linker.func_wrap(
        M,
        "request_field",
        |mut caller: Caller<'_, State<H>>, request: u64, field: u32| {
            caller.data_mut().host.request_field(request, field)
        },
    )?;

    linker.func_wrap(
        M,
        "request_output",
        |mut caller: Caller<'_, State<H>>, request: u64, name: u32, len: u32| {
            let name = text(&mut caller, name, len)?;
            let values = caller.data_mut().host.request_output(request, &name);
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            give(&mut caller, &bytes)
        },
    )?;

    linker.func_wrap(
        M,
        "request_extra",
        |mut caller: Caller<'_, State<H>>, request: u64, name: u32, len: u32| {
            let name = text(&mut caller, name, len)?;
            match caller.data_mut().host.request_extra(request, &name) {
                Some(value) => Ok(give(&mut caller, value.as_bytes())? as i64),
                None => Ok(-1),
            }
        },
    )?;

    linker.func_wrap(M, "capabilities", |mut caller: Caller<'_, State<H>>| {
        let document = caller.data_mut().host.capabilities();
        give(&mut caller, &document)
    })?;

    linker.func_wrap(M, "now", |mut caller: Caller<'_, State<H>>| {
        caller.data_mut().host.now()
    })?;

    linker.func_wrap(M, "models", |mut caller: Caller<'_, State<H>>| {
        let names = caller.data_mut().host.models();
        let message =
            abi::encode(&names).map_err(|error| wasmtime::Error::msg(error.to_string()))?;
        give(&mut caller, &message)
    })?;

    linker.func_wrap(M, "queue_options", |mut caller: Caller<'_, State<H>>| {
        let options = caller.data_mut().host.queue_options();
        give(&mut caller, &options)
    })?;

    linker.func_wrap(
        M,
        "group_hit",
        |mut caller: Caller<'_, State<H>>, group: u32, request: u64| {
            caller.data_mut().host.group_hit(group, request)
        },
    )?;

    linker.func_wrap(
        M,
        "series",
        |mut caller: Caller<'_, State<H>>, name: u32, len: u32| {
            let name = text(&mut caller, name, len)?;
            Ok(caller.data_mut().host.series(&name))
        },
    )?;

    linker.func_wrap(
        M,
        "series_quantile",
        |mut caller: Caller<'_, State<H>>, series: u32, window: u64, quantile: f64| {
            caller
                .data_mut()
                .host
                .series_quantile(series, window, quantile)
        },
    )?;

    linker.func_wrap(
        M,
        "series_rate",
        |mut caller: Caller<'_, State<H>>, series: u32, window: u64| {
            caller.data_mut().host.series_rate(series, window)
        },
    )?;

    linker.func_wrap(
        M,
        "metric",
        |mut caller: Caller<'_, State<H>>, kind: u32, message: u32, len: u32, value: f64| {
            let message = read(&mut caller, message, len)?;
            caller.data_mut().host.metric(kind, &message, value);
            Ok(())
        },
    )?;

    linker.func_wrap(
        M,
        "log",
        |mut caller: Caller<'_, State<H>>, level: u32, message: u32, len: u32| {
            let message = text(&mut caller, message, len)?;
            if let Some(level) = uniserve::host::Level::from_wire(level) {
                caller.data_mut().host.log(level, &message);
            }
            Ok(())
        },
    )?;

    linker.func_wrap(
        M,
        PROBE,
        |mut caller: Caller<'_, State<H>>, function: u32, exit: u32| {
            caller.data_mut().host.probe(function, exit != 0);
        },
    )?;

    linker.func_wrap(
        M,
        "span_field",
        |mut caller: Caller<'_, State<H>>, span: u64, field: u32| {
            let bytes = caller.data_mut().host.span_field(span, field);
            give(&mut caller, &bytes)
        },
    )?;

    Ok(())
}
