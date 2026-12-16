//! Host-side `"hlse"` Wasm import callbacks and shared linker setup.

use std::sync::{Arc, OnceLock};
use std::time::Instant as Clock;

use hlse::abi::{self, ARG_ENTRY, ArgKind, Argument};
use hlse_core::{Access, Fault, Handle};
use wasmtime::{Caller, Linker, Memory, TypedFunc};

use super::store::{
    Entry, Host, KERNEL, ModuleExports, Origin, Span, clear_replenished, exchange_respond,
    memory_slice, observe, peek_trap, take_replenished,
};
use crate::objects::Objects;
use crate::{Error, Result};

/// The name of the base's function a rewritten function calls at its entry and exit.
pub(crate) const PROBE: &str = "probe";

/// Process-wide pre-linked `hlse` boundary import linker shared across instantiations.
pub(crate) fn shared_linker() -> Result<&'static Linker<Host>> {
    static LINKER: OnceLock<std::result::Result<Linker<Host>, String>> = OnceLock::new();
    let linker = LINKER.get_or_init(|| {
        let engine = crate::engine().map_err(|error| error.to_string())?;
        let mut linker = Linker::new(engine);
        link(&mut linker).map_err(|error| format!("linking: {error}"))?;
        Ok(linker)
    });
    linker.as_ref().map_err(|error| Error::Load(error.clone()))
}

/// Returns the cached [`ModuleExports`] for the currently active wasm instance.
fn active_exports(caller: &Caller<'_, Host>) -> Option<Arc<ModuleExports>> {
    caller.data().exports(caller.data().active_origin)
}

/// Returns the linear memory of the currently executing module, using cached exports first.
fn active_memory(caller: &mut Caller<'_, Host>) -> wasmtime::Result<Memory> {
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
/// Empty slices return `0` (`pack(0, 0)`) directly without calling `hlse_alloc`: the guest's
/// `abi::guest::take(0)` returns an empty `Vec` without calling `hlse_free`.
fn give(caller: &mut Caller<'_, Host>, bytes: &[u8]) -> wasmtime::Result<u64> {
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
/// `i64` return register of `hlse::object`, bypassing `hlse_alloc` + `memory.write` +
/// `hlse_free`.
///
/// Encoding layout (matches `hlse::base::decode_inline_object_reply`):
/// - `0`: `Ok(())` (`[0u8]` envelope)
/// - top byte `0x81..=0x87`: `len = tag & 0x07` raw reply bytes stored little-endian in bits `0..56`
/// - `-1` (`0xFF..FF`): reserved for `abi::FAILED`
/// - positive non-zero (`bit 63 == 0`): `abi::pack(ptr, len)` heap buffer in guest linear memory
#[inline]
pub(super) fn encode_inline_object_reply(reply: &[u8]) -> Option<i64> {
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

/// Records an application error for `hlse::error` and returns [`abi::FAILED`].
fn failed(caller: &mut Caller<'_, Host>, error: String) -> i32 {
    caller.data_mut().error = error;
    abi::FAILED
}

/// Records a boundary [`Fault`] and returns a wasmtime trap immediately aborting the call.
fn fault_trap(caller: &mut Caller<'_, Host>, fault: Fault) -> wasmtime::Error {
    let message = fault.to_string();
    caller.data_mut().fault = Some(fault);
    wasmtime::Error::msg(message)
}

/// The kind and the 128-bit value of one [`ARG_ENTRY`]-byte entry (`hlse::abi::ArgEntry`).
fn entry_of(entry: &[u8; ARG_ENTRY]) -> (u32, u128) {
    let mut kind = [0; 4];
    kind.copy_from_slice(&entry[..4]);
    let mut value = [0; 16];
    value.copy_from_slice(&entry[8..]);
    (u32::from_le_bytes(kind), u128::from_le_bytes(value))
}

/// Validates raw [`ARG_ENTRY`] argument kinds and checks every referenced handle in the calling
/// instance's `hlse_core::Handles` table directly from linear memory without allocating
/// `Vec<Argument>`: tensors read or written together, and objects lent to read.
fn check_raw_operator_arguments(
    data: &[u8],
    handles: &hlse_core::Handles<crate::objects::ObjectEntry>,
    pointer: u32,
    count: u32,
) -> wasmtime::Result<std::result::Result<(), Fault>> {
    use crate::objects::INLINE_BORROWS;

    let total_bytes = count
        .checked_mul(ARG_ENTRY as u32)
        .ok_or_else(|| wasmtime::Error::msg("argument list byte length overflow"))?;
    let bytes = memory_slice(data, pointer, total_bytes)?;

    let mut inline = [(0 as Handle, Access::Read); INLINE_BORROWS];
    let mut len = 0usize;
    let mut overflow: Option<Vec<(Handle, Access)>> = None;
    let mut non_tensor: Vec<(&'static str, Vec<(Handle, Access)>)> = Vec::new();

    for entry in bytes.as_chunks::<ARG_ENTRY>().0 {
        let (kind, value) = entry_of(entry);

        let borrow = match ArgKind::of(kind) {
            Some(ArgKind::Read) => (value as u32, Access::Read),
            Some(ArgKind::Write | ArgKind::Clobber) => (value as u32, Access::Write),
            Some(ArgKind::Borrow) => {
                let handle = value as u32;
                let interface = match handles.interface_of(handle) {
                    Ok(interface) => interface,
                    Err(fault) => return Ok(Err(fault)),
                };
                if interface == Objects::TENSOR_INTERFACE {
                    (handle, Access::Read)
                } else {
                    if let Some((_, list)) = non_tensor
                        .iter_mut()
                        .find(|(existing, _)| *existing == interface)
                    {
                        list.push((handle, Access::Read));
                    } else {
                        non_tensor.push((interface, vec![(handle, Access::Read)]));
                    }
                    continue;
                }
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
        if let Err(fault) = handles.borrow(Objects::TENSOR_INTERFACE, &vec) {
            return Ok(Err(fault));
        }
    } else if len > 0
        && let Err(fault) = handles.borrow(Objects::TENSOR_INTERFACE, &inline[..len])
    {
        return Ok(Err(fault));
    }
    for (interface, borrows) in non_tensor {
        if let Err(fault) = handles.borrow(interface, &borrows) {
            return Ok(Err(fault));
        }
    }
    Ok(Ok(()))
}

/// Decodes operator call arguments from `entries` directly out of the caller's linear memory.
fn decode_arguments(
    caller: &mut Caller<'_, Host>,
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
/// Uses the guest's `hlse_launch` fast-path export when present so intra-instance dispatch
/// completes in 1 boundary crossing (zero host `alloc`/`memory.write`/`free` crossings on
/// `Ok(())`), falling back to stack-encoded `alloc` + `invoke` + `free` for older modules.
fn launch_same_instance(
    caller: &mut Caller<'_, Host>,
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
            exports.invoke.call(
                &mut *caller,
                (
                    entry.dispatch,
                    entry.entry,
                    hlse::kernel::methods::LAUNCH,
                    pointer,
                    len,
                ),
            )?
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
    caller: &mut Caller<'_, Host>,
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
    let input = match abi::encode(&listed) {
        Ok(input) => input,
        Err(error) => {
            let state = caller.data_mut();
            inherit(state, (here, there), &lent);
            state.activate(previous);
            return Err(wasmtime::Error::msg(error.to_string()));
        }
    };

    caller.data_mut().activate(entry.origin);
    let reply = exchange_respond(
        &mut *caller,
        &exports,
        entry,
        hlse::kernel::methods::LAUNCH_ARGUMENTS,
        &input,
    );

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
fn inherit(state: &mut Host, (here, there): (usize, usize), lent: &[(Handle, Handle)]) {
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
    caller: &mut Caller<'_, Host>,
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
        let (handles, compare) = caller.data_mut().objects.handles_and_sanitizer_compare();
        match compare {
            Some(compare) => compare.lend(handles, (key, arguments), (&written, &clobbered)),
            None => return Ok(Err("this host does not compare updates".to_owned())),
        }
    };

    // The candidate runs only over the shadow outputs it was lent. A candidate that fails (its
    // lend, its launch) refuses the update without abandoning the forward: the reference still
    // runs over the real tensors, so every rank goes on to the same next launch, collectives
    // included, and the diagnostic forward is never left behind a collective that one rank
    // skipped.
    let launched = match lent {
        Ok(()) => {
            let start = caller.data().observer.is_some().then(Clock::now);
            let res = if same_instance {
                launch_same_instance(caller, entry, typed)
            } else {
                launch_cross_instance(caller, caller_mem, entry, arguments, outputs, key)
            };
            if let Some(start) = start {
                observe(
                    caller.data_mut(),
                    &Span {
                        interface: hlse::kernel::methods::NAME.to_owned(),
                        key: key.to_owned(),
                        method: hlse::kernel::methods::LAUNCH,
                        module: true,
                        start,
                        end: Clock::now(),
                    },
                );
            }
            res
        }
        Err(error) => Ok(Err(error)),
    };

    // Always restore real tensor handles before propagating any candidate trap so the caller's
    // handle table is never left pointing at temporary shadow outputs.
    let restored = {
        let (handles, compare) = caller.data_mut().objects.handles_and_sanitizer_compare();
        match compare {
            Some(compare) => compare.restore(handles, &written),
            None => Err("this host does not compare updates".to_owned()),
        }
    };
    let candidate = launched?;
    if let Err(error) = restored {
        return Ok(Err(error));
    }
    let (handles, compare) = caller.data_mut().objects.handles_and_sanitizer_compare();
    let Some(compare) = compare else {
        return Ok(Err("this host does not compare updates".to_owned()));
    };
    if !compare.reruns(key) {
        return Ok(match candidate {
            Ok(()) => compare.compare(handles, key, arguments, &written),
            Err(reason) => compare.refuse(handles, key, arguments, &reason),
        });
    }

    // A generation that keeps the model computes the call's reference by the call's own kernel
    // launched again over the real tensors, under the kept generation, whose modules the
    // compared generation replaces.
    if let Err(error) = compare.keep(true) {
        return Ok(Err(error));
    }
    // Method 0 (`launch_same_instance`) consumes `typed` once on the candidate launch; invoke
    // method 1 (`launch_cross_instance`) for the reference rerun so `arguments` are decoded cleanly.
    let reference = launch_cross_instance(caller, caller_mem, entry, arguments, outputs, key);
    let (handles, compare) = caller.data_mut().objects.handles_and_sanitizer_compare();
    let Some(compare) = compare else {
        return Ok(Err("this host does not compare updates".to_owned()));
    };
    let left = compare.keep(false);
    let reference = reference?;
    if let Err(error) = left {
        return Ok(Err(error));
    }
    Ok(compare.rerun(handles, key, &written, (candidate, reference)))
}

/// Inline stack buffer size for zero-allocation kernel key reads on the hot `hlse::call` path.
const INLINE_KEY_BYTES: usize = 128;

/// Links the base's imports of the `hlse` module (`register`, `object`, `startup`, `call`,
/// `invoke_mounted`, `error`, `panic`, `probe`), each a host function below, onto `linker`.
pub(crate) fn link(linker: &mut Linker<Host>) -> wasmtime::Result<()> {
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
    mut caller: Caller<'_, Host>,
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
/// accounts ([`hlse::kernel::RESERVED`]), or `None` for a registration the table takes.
///
/// The base lends those kernels every request slot's progress and the whole arena writable and
/// checks nothing they compute, so their code is the base's own: the module at the bottom of the
/// table (the built-in packages', whose kernel library registers first in its `main`) registers
/// each once, and nothing registers at or below that path after it. A deployment's kernel there,
/// over the built-in module, or a second package's in the same module, would cover the base's
/// and decide every request's length and every token's cache slot. A module instantiated alone
/// (`Instance`, which reads a module's registrations) is the bottom of its own table.
fn reservation(state: &Host, interface: &str, key: &str) -> Option<Fault> {
    if interface != KERNEL {
        return None;
    }
    let operator = hlse::kernel::reserved(key)?;
    let refusal = |by: &str| {
        Fault::Trapped(format!(
            "{by} registers a kernel at `{key}`, a path of `{operator}`, whose kernel computes \
             the base's own accounts and is the built-in packages' alone"
        ))
    };
    let over_builtins = state.active_origin == Origin::Deployment && state.has_builtins();
    let again = state
        .registered
        .iter()
        .any(|(held, path, _)| held == KERNEL && hlse::kernel::reserved(path) == Some(operator));
    match (over_builtins, again) {
        (true, _) => Some(refusal("the deployment's module")),
        (false, true) => Some(refusal("a second package of the module")),
        (false, false) => None,
    }
}

/// `object`: calls `method` of the object behind `handle` (an `interface` the instance holds)
/// with `input`, its reply returned inline when it fits an `i64`, else lent in linear memory.
fn object(
    mut caller: Caller<'_, Host>,
    handle: u32,
    interface: u32,
    interface_len: u32,
    method: u32,
    input_ptr: u32,
    input_len: u32,
) -> wasmtime::Result<i64> {
    let memory = active_memory(&mut caller)?;
    clear_replenished();
    let outcome = {
        let (data, state) = memory.data_and_store_mut(&mut caller);
        let interface = std::str::from_utf8(memory_slice(data, interface, interface_len)?)?;
        let input = memory_slice(data, input_ptr, input_len)?;
        // A charged backend bounds its wait by what the call's deadline leaves, restored even on
        // unwind.
        let remaining = state.wasm_remaining_ticks.map(|ticks| {
            std::time::Duration::from_millis(ticks.saturating_mul(crate::EPOCH_TICK_MS))
        });
        let outcome = crate::egress::with_remaining(remaining, || {
            state
                .objects
                .dispatch_object(handle, interface, method, input)
        });

        // A charged service's time counts as the instance's own: once it spends the
        // call's remaining deadline, the return into the instance traps with
        // `EpochTimeout` (`new_store`'s `ReturningFromHost` hook).
        let charged = state.objects.take_charged();
        if let Some(remaining_ticks) = state.wasm_remaining_ticks.as_mut() {
            *remaining_ticks = remaining_ticks.saturating_sub(charged);
        }
        outcome
    };
    // The object delivered a batch of the call's input: record fuel spent so far and reset the
    // call's budget.
    if take_replenished()
        && let Some(budget) = caller.data().budget
    {
        let left = caller.get_fuel().unwrap_or(0);
        caller.data_mut().fuel_accumulated = caller
            .data()
            .fuel_accumulated
            .saturating_add(budget.fuel.saturating_sub(left));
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
    mut caller: Caller<'_, Host>,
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
    mut caller: Caller<'_, Host>,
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
    let has_tracer = caller.data().objects.has_tracer();
    let has_compare = caller.data().objects.has_sanitizer_compare();
    let start = observed.then(Clock::now);

    let caller_origin = caller.data().active_origin;

    // Enter the kernel call through `hlse_core::Registry` so active call accounting and
    // post-fault fallback run through the single verified table. Copy the matched mount path into
    // a stack buffer for the common case (zero heap allocation on the hot path).
    let mut path_buf = [0u8; INLINE_KEY_BYTES];
    let mut path_heap: Option<String> = None;
    let path_inline_len: usize;
    let entered = match caller.data_mut().table.enter_call(KERNEL, key) {
        Some((matched, entry)) => {
            let entry = *entry;
            if matched.len() <= INLINE_KEY_BYTES {
                path_inline_len = matched.len();
                path_buf[..path_inline_len].copy_from_slice(matched.as_bytes());
            } else {
                path_inline_len = 0;
                path_heap = Some(matched.to_owned());
            }
            Some(entry)
        }
        None => {
            path_inline_len = 0;
            None
        }
    };

    let (span_path, module, result) = match entered {
        Some(entry) => {
            let path_str: &str = match path_heap.as_deref() {
                Some(owned) => owned,
                None => std::str::from_utf8(&path_buf[..path_inline_len])?,
            };

            if entry.origin == Origin::Deployment
                && let Some(ended) = caller.data().deployment_ended.clone()
            {
                caller.data_mut().table.end_call(KERNEL, path_str, false);
                return Ok(failed(&mut caller, ended.to_string()));
            }
            if let Some(tracer) = caller.data_mut().objects.tracer_mut()
                && let Err(error) = tracer.begin_call(key, path_str)
            {
                caller.data_mut().table.end_call(KERNEL, path_str, false);
                return Ok(failed(&mut caller, error));
            }
            let same_instance = entry.origin == caller_origin;

            // Offline profile sizing and sanitizer operator comparisons stay strictly off the
            // hot path unless a sanitizer CompareHook is installed and active.
            let recorded = has_compare
                && caller
                    .data_mut()
                    .objects
                    .sanitizer_compare_mut()
                    .is_some_and(|compare| compare.records());
            if recorded {
                let (arguments, _) = match decode_arguments(&mut caller, &memory, entries, count) {
                    Ok(decoded) => decoded,
                    Err(error) => {
                        caller.data_mut().table.end_call(KERNEL, path_str, false);
                        return Err(error);
                    }
                };
                let written: Vec<u32> = arguments
                    .iter()
                    .filter_map(|argument| match argument {
                        Argument::Write(handle) | Argument::Clobber(handle) => Some(*handle),
                        _ => None,
                    })
                    .collect();
                let (handles, compare) = caller.data_mut().objects.handles_and_sanitizer_compare();
                if let Some(compare) = compare {
                    compare.begin_recorded(handles, key, &arguments, &written);
                }
            }

            let compares = has_compare
                && caller
                    .data_mut()
                    .objects
                    .sanitizer_compare_mut()
                    .is_some_and(|compare| compare.compares(key));

            // Track the active kernel entry on `Host::calls` so same-entry re-entrancy is refused
            // before entering Wasm; settle `hlse_core::Registry::end_call` on every return or trap
            // so the innermost faulted deployment kernel falls back directly through the verified
            // registry state machine.
            let launched = if caller.data().calls.contains(&entry) {
                Ok(Err(format!(
                    "the kernel covering `{key}` is already active on the call stack"
                )))
            } else if compares {
                match decode_arguments(&mut caller, &memory, entries, count) {
                    Ok((arguments, outputs)) => {
                        caller.data_mut().calls.push(entry);
                        let launched = compared_module(
                            &mut caller,
                            &memory,
                            key,
                            entry,
                            same_instance,
                            typed,
                            &arguments,
                            &outputs,
                        );
                        caller.data_mut().calls.pop();
                        launched
                    }
                    Err(error) => {
                        caller.data_mut().table.end_call(KERNEL, path_str, false);
                        return Err(error);
                    }
                }
            } else if same_instance {
                caller.data_mut().calls.push(entry);
                let launched = launch_same_instance(&mut caller, entry, typed);
                caller.data_mut().calls.pop();
                launched
            } else {
                match decode_arguments(&mut caller, &memory, entries, count) {
                    Ok((arguments, outputs)) => {
                        caller.data_mut().calls.push(entry);
                        let launched = launch_cross_instance(
                            &mut caller,
                            &memory,
                            entry,
                            &arguments,
                            &outputs,
                            key,
                        );
                        caller.data_mut().calls.pop();
                        launched
                    }
                    Err(error) => {
                        caller.data_mut().table.end_call(KERNEL, path_str, false);
                        return Err(error);
                    }
                }
            };

            let result = match launched {
                Ok(outcome) => {
                    caller.data_mut().table.end_call(KERNEL, path_str, false);
                    outcome
                }
                Err(error) => {
                    let state = caller.data_mut();
                    let mut expired = false;
                    if entry.origin == Origin::Deployment {
                        if state.deployment_ended.is_none() {
                            state.deployment_ended = Some(peek_trap(state, &error));
                        }
                        if !state.unwound {
                            state.unwound = true;
                            expired = state.table.has_covered(KERNEL, path_str);
                        }
                    }
                    if state.table.end_call(KERNEL, path_str, expired).is_some() {
                        state
                            .taken_down
                            .push((KERNEL.to_owned(), path_str.to_owned()));
                    }
                    return Err(error);
                }
            };

            let ended = if recorded {
                caller
                    .data_mut()
                    .objects
                    .sanitizer_compare_mut()
                    .map_or(Ok(()), |compare| compare.end_recorded(key, path_str))
            } else if has_tracer {
                caller
                    .data_mut()
                    .objects
                    .tracer_mut()
                    .map_or(Ok(()), |tracer| tracer.end_call(key, path_str))
            } else {
                Ok(())
            };
            (
                observed.then(|| path_str.to_owned()),
                entry.origin == Origin::Deployment,
                result.and(ended),
            )
        }
        None => {
            let message =
                if let Some((path, _)) = caller.data().table.resolve_with_path(KERNEL, key) {
                    format!("the mount point of the {KERNEL} at `{path}` lends no share")
                } else {
                    format!("no kernel covers `{key}`")
                };
            (observed.then(|| key.to_owned()), false, Err(message))
        }
    };

    if let Some(start) = start {
        let span = Span {
            interface: KERNEL.to_owned(),
            key: span_path.unwrap_or_default(),
            method: hlse::kernel::methods::LAUNCH,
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
    mut caller: Caller<'_, Host>,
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
        |caller: &mut Caller<'_, Host>, error: String| Ok(i64::from(failed(caller, error)));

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
    if entry.origin == Origin::Deployment
        && let Some(ended) = caller.data().deployment_ended.clone()
    {
        return failure(&mut caller, ended.to_string());
    }
    let Some(exports) = caller.data().exports(entry.origin) else {
        return failure(
            &mut caller,
            "the module of the implementation is not loaded".into(),
        );
    };
    // The call is a decision lent on: it holds an active call on its mount point in the core
    // registry until it returns.
    if caller
        .data_mut()
        .table
        .enter_call(&interface, &path)
        .is_none()
    {
        return failure(
            &mut caller,
            format!("the mount point of the {interface} at `{path}` lends no share"),
        );
    }

    let previous = caller.data().active_origin;
    caller.data_mut().calls.push(entry);
    caller.data_mut().activate(entry.origin);
    let reply = exchange_respond(&mut caller, &exports, entry, method, &input);
    let state = caller.data_mut();
    state.activate(previous);
    state.calls.pop();

    // A call that ended without an answer (a trap, boundary fault, or malformed reply) expires
    // its mount point so it falls back once no active call remains, and a deployment trap marks
    // the deployment instance ended before unwinding.
    let expired = matches!(&reply, Ok(Err(Error::Fault(_) | Error::Ended(_))) | Err(_));
    if let Err(err) = &reply
        && entry.origin == Origin::Deployment
    {
        if state.deployment_ended.is_none() {
            state.deployment_ended = Some(peek_trap(state, err));
        }
        if interface == KERNEL && !state.unwound {
            state.unwound = true;
        }
    }
    if state.table.end_call(&interface, &path, expired).is_some() {
        state.taken_down.push((interface, path));
    }
    match reply? {
        Ok(value) => Ok(give(&mut caller, &value)? as i64),
        Err(error) => failure(&mut caller, error.to_string()),
    }
}

/// `error`: lends the instance the message of its last failed import call.
fn error(mut caller: Caller<'_, Host>) -> wasmtime::Result<u64> {
    let error = std::mem::take(&mut caller.data_mut().error);
    give(&mut caller, error.as_bytes())
}

/// `panic`: records the message of the instance's panic, which the trap that follows reports.
fn panic(mut caller: Caller<'_, Host>, pointer: u32, len: u32) -> wasmtime::Result<()> {
    let memory = active_memory(&mut caller)?;
    let message =
        std::str::from_utf8(memory_slice(memory.data(&caller), pointer, len)?)?.to_owned();
    caller.data_mut().panic = Some(message);
    Ok(())
}

/// [`PROBE`]: notes the entry (`exit == 0`) or exit of the rewritten function `function`.
fn probe(mut caller: Caller<'_, Host>, function: u32, exit: u32) {
    caller.data_mut().objects.notify_probe(function, exit != 0);
}
