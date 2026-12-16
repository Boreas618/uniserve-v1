//! What the base provides to a package: the unified boundary imports ([`crate::abi`]) and
//! thin wrappers delegating to the base-object `#[interface]` traits ([`crate::objects`]).
//!
//! Inside a wasm32 module every base-object call crosses one import (`hlse::object`) carrying
//! `(handle, interface, method, input)`, where `registry` verifies the handle in the instance's
//! own `hlse_core::Handles` table before forwarding to the native backend. A service of the
//! base (the device, the clock, the scheduler's queue) is named, like every other object, by a
//! handle the base lent the instance: the one it lent when the instance started ([`startup`]).

pub use crate::abi::Part;
use crate::abi::{Argument, DType, Level};
use crate::boundary::{
    Acceptance, Arena, Event, Fill, Layout, Media as MediaRecord, Page, Properties, Trial,
};
use crate::interface::{Interface, Proxy};
use crate::mesh::{Axis, DeviceMesh, Split};
use crate::objects::{Checkpoint, Device, Io, Media, Metrics, Module, Runner, Scheduler, Tensor};
use crate::{Error, Result};

#[cfg(target_arch = "wasm32")]
mod imports {
    #[link(wasm_import_module = "hlse")]
    unsafe extern "C" {
        pub(super) fn register(
            interface: *const u8,
            interface_len: usize,
            key: *const u8,
            key_len: usize,
            entry: usize,
            dispatch: usize,
        ) -> i32;
        pub(super) fn object(
            handle: u32,
            interface: *const u8,
            interface_len: usize,
            method: u32,
            input: *const u8,
            input_len: usize,
        ) -> i64;
        pub(super) fn startup(interface: *const u8, interface_len: usize) -> i64;
        pub(super) fn call(
            key: *const u8,
            key_len: usize,
            typed: usize,
            arguments: *const u8,
            count: usize,
        ) -> i32;
        pub(super) fn invoke_mounted(
            interface: *const u8,
            interface_len: usize,
            key: *const u8,
            key_len: usize,
            method: u32,
            input: *const u8,
            input_len: usize,
        ) -> i64;
        pub(super) fn error() -> u64;
        pub(super) fn panic(message: *const u8, len: usize);
    }
}

/// The text of the failure of the last boundary call that failed on this instance.
#[cfg(target_arch = "wasm32")]
fn failure() -> Error {
    // SAFETY: an import with no arguments; it hands over a buffer it allocated.
    let bytes = crate::abi::guest::take(unsafe { imports::error() });

    Error::new(String::from_utf8_lossy(&bytes).into_owned())
}

/// A status the base returned.
#[cfg(target_arch = "wasm32")]
fn status(value: i32) -> Result<()> {
    match value {
        crate::abi::OK => Ok(()),
        _ => Err(failure()),
    }
}

/// Reports a panic's message to the base before the trap that follows it, so the instance's
/// end names it. Installed by the first registration.
#[cfg(target_arch = "wasm32")]
fn report_panics() {
    static REPORT: std::sync::Once = std::sync::Once::new();

    REPORT.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            let message = info.to_string();

            // SAFETY: the message outlives the call, which copies it.
            unsafe { imports::panic(message.as_ptr(), message.len()) }
        }));
    });
}

/// Host-side test router for unit tests of packages (e.g. `hlse-testing`).
///
/// Uses safe `RefCell` scoping with zero `unsafe`, zero `Host` trait, and zero native package
/// execution: only dispatches base-object `#[interface]` calls in unit tests. Hidden from public
/// documentation so production host crates do not treat it as a supported runtime entry point.
#[cfg(not(target_arch = "wasm32"))]
#[doc(hidden)]
pub mod test_objects {
    use std::cell::RefCell;

    use crate::{Error, Result};

    /// Safe callback serving base-object `#[interface]` calls during a package unit test.
    pub trait Dispatcher {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>>;

        /// The handle under which the test base lent the package the service of `interface`
        /// when it started ([`super::startup`]).
        ///
        /// # Errors
        ///
        /// The test base serves no `interface`.
        fn startup(&mut self, interface: &str) -> Result<u32>;
    }

    thread_local! {
        static DISPATCHER: RefCell<Option<Box<dyn Dispatcher>>> = const { RefCell::new(None) };
    }

    /// Runs `body` with a boxed dispatcher serving base-object interface calls on this thread.
    ///
    /// Restores any previously installed thread-local dispatcher even if `body` unwinds, so a
    /// panicking unit test never leaks its dispatcher onto subsequent tests sharing the thread.
    pub fn scope<R>(
        dispatcher: Box<dyn Dispatcher>,
        body: impl FnOnce() -> R,
    ) -> (Box<dyn Dispatcher>, R) {
        struct ScopeGuard {
            previous: Option<Box<dyn Dispatcher>>,
            restored: bool,
        }

        impl ScopeGuard {
            fn restore(&mut self) -> Option<Box<dyn Dispatcher>> {
                self.restored = true;
                let previous = self.previous.take();
                DISPATCHER.with(|cell| {
                    let mut slot = cell.borrow_mut();
                    let current = slot.take();
                    *slot = previous;
                    current
                })
            }
        }

        impl Drop for ScopeGuard {
            fn drop(&mut self) {
                if !self.restored {
                    let _ = self.restore();
                }
            }
        }

        let previous = DISPATCHER.with(|cell| cell.borrow_mut().replace(dispatcher));
        let mut guard = ScopeGuard {
            previous,
            restored: false,
        };
        let result = body();
        let current = guard.restore();
        match current {
            Some(dispatcher) => (dispatcher, result),
            None => panic!("test object dispatcher was removed while in scope"),
        }
    }

    pub(super) fn call(handle: u32, interface: &str, method: u32, input: &[u8]) -> Result<Vec<u8>> {
        DISPATCHER.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(dispatcher) = slot.as_deref_mut() else {
                return Err(Error::new(format!(
                    "base object {interface}::{method} is served inside a package's wasm module"
                )));
            };
            dispatcher.call(handle, interface, method, input)
        })
    }

    pub(super) fn startup(interface: &str) -> Result<u32> {
        DISPATCHER.with(|cell| {
            let mut slot = cell.borrow_mut();
            let Some(dispatcher) = slot.as_deref_mut() else {
                return Err(Error::new(format!(
                    "the service {interface} is lent inside a package's wasm module"
                )));
            };
            dispatcher.startup(interface)
        })
    }
}

/// The handle under which the base lent this module instance the service of `interface` when the
/// instance started (`hlse::startup`), which the instance holds until it ends. An instance
/// asks the base once per interface and keeps the handle.
///
/// # Errors
///
/// The base lent this instance no service of `interface`.
pub fn startup(interface: &'static str) -> Result<u32> {
    #[cfg(target_arch = "wasm32")]
    {
        use std::cell::RefCell;

        thread_local! {
            /// The services the instance asked for, each with its handle.
            static LENT: RefCell<Vec<(&'static str, u32)>> = const { RefCell::new(Vec::new()) };
        }

        if let Some(handle) = LENT.with(|lent| {
            lent.borrow()
                .iter()
                .find(|(name, _)| *name == interface)
                .map(|(_, handle)| *handle)
        }) {
            return Ok(handle);
        }
        // SAFETY: `interface` outlives the call, which copies it.
        let lent = unsafe { imports::startup(interface.as_ptr(), interface.len()) };
        if lent == i64::from(crate::abi::FAILED) {
            return Err(failure());
        }
        let handle = u32::try_from(lent)
            .map_err(|_| Error::new(format!("the base lent `{interface}` as {lent}")))?;
        LENT.with(|lent| lent.borrow_mut().push((interface, handle)));
        Ok(handle)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        test_objects::startup(interface)
    }
}

/// A proxy of the service of `I` the base lent this instance when it started, for a call that
/// cannot report a failure: an instance the base lent no `I` panics, which ends it as a fault of
/// the boundary would.
fn service<I: Interface + ?Sized>() -> Proxy<I> {
    match Proxy::<I>::startup() {
        Ok(proxy) => proxy,
        Err(error) => panic!("{error}"),
    }
}

/// Tag range in the top byte of an inline `imports::object` reply (`0x81..=0x87` carries 1..=7
/// reply bytes directly in the low 56 bits of the `i64` return register without calling
/// `hlse_alloc` / `hlse_free`).
const INLINE_REPLY_MIN_TAG: u8 = 0x81;
const INLINE_REPLY_MAX_TAG: u8 = 0x87;

/// Decodes a unit (`0`) or inline-tagged (`0x81..=0x87`) reply returned by `imports::object`.
/// Returns `None` when `packed` names a linear-memory allocation (`pack(ptr, len)`).
#[cfg(any(target_arch = "wasm32", test))]
fn decode_inline_object_reply(packed: i64) -> Option<Vec<u8>> {
    if packed == 0 {
        return Some(vec![0]);
    }
    let bits = packed as u64;
    let tag = (bits >> 56) as u8;
    if (INLINE_REPLY_MIN_TAG..=INLINE_REPLY_MAX_TAG).contains(&tag) {
        let len = usize::from(tag & 0x07);
        let bytes = bits.to_le_bytes();
        return Some(bytes[..len].to_vec());
    }
    None
}

/// Fast-path wasm exports that eliminate redundant host↔guest `alloc`/`free` roundtrips for
/// `Ok(())` replies and same-instance `Kernel::launch(typed)` dispatches.
#[cfg(target_arch = "wasm32")]
mod fast_exports {
    /// Frees a 1-byte `Ok(())` (`[0u8]`) reply buffer inside wasm and returns `0` so the host
    /// skips the re-entrant `hlse_free` crossing; any other reply is returned untouched.
    #[inline]
    fn collapse_unit_reply(reply_packed: u64) -> u64 {
        let (reply_ptr, reply_len) = crate::abi::unpack(reply_packed);
        if reply_len == 1 && reply_ptr != 0 {
            // SAFETY: `reply_ptr` points to the 1-byte reply buffer just returned by `dispatch`.
            let tag = unsafe { *(reply_ptr as *const u8) };
            if tag == 0 {
                let _ = crate::abi::guest::take(reply_packed);
                return 0;
            }
        }
        reply_packed
    }

    /// Calls `dispatch(entry, method, input, len)` and collapses `Ok(())` replies to `0` so the
    /// host does not cross back into `hlse_free` on `()`-returning calls.
    #[unsafe(no_mangle)]
    extern "C" fn hlse_invoke_fast(
        dispatch: usize,
        entry: usize,
        method: u32,
        input: usize,
        len: usize,
    ) -> u64 {
        // SAFETY: `dispatch` is a registered `crate::abi::Dispatch` table entry of this module.
        let dispatch: crate::abi::Dispatch =
            unsafe { std::mem::transmute::<usize, crate::abi::Dispatch>(dispatch) };
        collapse_unit_reply(dispatch(entry, method, input, len))
    }

    /// Intra-instance `Kernel::launch(typed)` fast path: encodes `typed` inside guest memory,
    /// invokes `dispatch(entry, 0, ...)`, and collapses `Ok(())` to `0` so `launch_same_instance`
    /// completes in 1 boundary crossing instead of 3 (`alloc` + `invoke` + `free`).
    #[unsafe(no_mangle)]
    extern "C" fn hlse_launch(dispatch: usize, entry: usize, typed: u32) -> u64 {
        let mut stack = [0u8; 10];
        let Ok(encoded) = postcard::to_slice(&u64::from(typed), &mut stack) else {
            return crate::abi::guest::give(&[]);
        };
        let (ptr, len) = crate::abi::unpack(crate::abi::guest::give(encoded));
        // SAFETY: `dispatch` and `entry` name a registered `Kernel<O>` trampoline in this module.
        let dispatch: crate::abi::Dispatch =
            unsafe { std::mem::transmute::<usize, crate::abi::Dispatch>(dispatch) };
        collapse_unit_reply(dispatch(
            entry,
            crate::kernel::methods::LAUNCH,
            ptr as usize,
            len as usize,
        ))
    }
}

/// Calls method `method` of the base-object interface `interface` on handle `handle`.
pub(crate) fn object_call(
    handle: u32,
    interface: &str,
    method: u32,
    input: &[u8],
) -> Result<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `interface` and `input` outlive the call; `FAILED` (`-1`) signals an error,
        // `0` encodes `Ok(())`, top byte `0x81..=0x87` carries 1..=7 inline reply bytes, and any
        // other positive value is a packed `(ptr, len)` buffer allocated by `hlse_alloc`.
        let packed = unsafe {
            imports::object(
                handle,
                interface.as_ptr(),
                interface.len(),
                method,
                input.as_ptr(),
                input.len(),
            )
        };
        if packed == i64::from(crate::abi::FAILED) {
            return Err(failure());
        }
        if let Some(inline) = decode_inline_object_reply(packed) {
            return Ok(inline);
        }
        Ok(crate::abi::guest::take(packed as u64))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        test_objects::call(handle, interface, method, input)
    }
}

/// Calls method `method` of the implementation of the interface named `interface` mounted at
/// the path that covers `key`, on the encoded arguments `input`: the encoded value it returned.
///
/// The base resolves `key` as it resolves a kernel's (the longest registered path that covers
/// it) and lends the call a share of the mount point, which it holds until the call returns.
///
/// # Errors
///
/// Nothing is mounted at a path that covers `key`, the implementation mounted there is the one
/// whose call is in progress (a child path nothing is mounted at resolves to its parent), its
/// mount point lends no share, or the implementation's error.
pub fn invoke_mounted(interface: &str, key: &str, method: u32, input: &[u8]) -> Result<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the strings and the input outlive the call, which copies them; `FAILED` signals
        // an error, any other value is a packed `(ptr, len)` buffer `hlse_alloc` allocated
        // (`0` for an empty value).
        let packed = unsafe {
            imports::invoke_mounted(
                interface.as_ptr(),
                interface.len(),
                key.as_ptr(),
                key.len(),
                method,
                input.as_ptr(),
                input.len(),
            )
        };
        if packed == i64::from(crate::abi::FAILED) {
            return Err(failure());
        }
        Ok(crate::abi::guest::take(packed as u64))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (method, input);
        Err(Error::new(format!(
            "the {interface} mounted at `{key}` is called inside a package's wasm module"
        )))
    }
}

/// Registers `entry` as an implementation of the interface named `interface` at `key`, its
/// calls dispatched through `dispatch`.
#[cfg(target_arch = "wasm32")]
pub fn register(interface: &str, key: &str, entry: usize, dispatch: crate::abi::Dispatch) {
    report_panics();

    // SAFETY: the strings outlive the call, which copies them; `dispatch` is a function of the
    // module, whose table index the base calls it by.
    let code = unsafe {
        imports::register(
            interface.as_ptr(),
            interface.len(),
            key.as_ptr(),
            key.len(),
            entry,
            dispatch as usize,
        )
    };
    if code != crate::abi::OK {
        panic!("register({interface}, {key}): {}", failure());
    }
}

/// A file of the checkpoint, such as `config.json`.
pub fn checkpoint_file(checkpoint: u32, name: &str) -> Result<Vec<u8>> {
    Proxy::<dyn Checkpoint>::new(checkpoint).file(name)
}

/// The token identifier whose text is exactly `token` in the checkpoint tokenizer's vocabulary,
/// if any: a call of the `Checkpoint` service the base lends a request processor.
pub fn vocabulary_token_id(token: &str) -> Option<u32> {
    service::<dyn Checkpoint>().token_id(token)
}

/// Encodes `text` through the checkpoint's tokenizer without adding special tokens.
pub fn vocabulary_encode(text: &str) -> Result<Vec<u32>> {
    service::<dyn Checkpoint>().encode(text)
}

/// The parts of the checkpoint's tensors that `parts` names, concatenated along their first axis
/// and viewed with the extents `shape`, in element type `dtype` and laid out as `layout` states.
pub fn checkpoint_select(
    checkpoint: u32,
    parts: &[Part],
    (shape, dtype): (&[usize], DType),
    layout: Layout,
) -> Result<u32> {
    let shape = extents(shape);
    Proxy::<dyn Checkpoint>::new(checkpoint).select(
        parts,
        &shape,
        crate::abi::dtype_code(dtype),
        layout,
    )
}

/// As [`checkpoint_select`], marking the read-only weight eligible for zero-copy device-mapped
/// host residency when the deployment enables `load_config.host_mapped_weights`.
pub fn checkpoint_select_host_mapped(
    checkpoint: u32,
    parts: &[Part],
    (shape, dtype): (&[usize], DType),
    layout: Layout,
) -> Result<u32> {
    let shape = extents(shape);
    Proxy::<dyn Checkpoint>::new(checkpoint).select_host_mapped(
        parts,
        &shape,
        crate::abi::dtype_code(dtype),
        layout,
    )
}

/// Whether the checkpoint stores a tensor named `name`.
pub fn checkpoint_holds(checkpoint: u32, name: &str) -> Result<bool> {
    Proxy::<dyn Checkpoint>::new(checkpoint).holds(name)
}

/// This rank's place in the model's block `block`.
pub fn checkpoint_mesh(checkpoint: u32, block: &str) -> Result<DeviceMesh> {
    Proxy::<dyn Checkpoint>::new(checkpoint).mesh(block)
}

/// The tensor `name` of the checkpoint, whole or sharded along `axis` by `split`, in element type
/// `dtype` and laid out as `layout` states.
pub fn checkpoint_tensor(
    checkpoint: u32,
    name: &str,
    (axis, split): (u32, Split),
    dtype: DType,
    layout: Layout,
) -> Result<u32> {
    Proxy::<dyn Checkpoint>::new(checkpoint).tensor(
        name,
        axis,
        split,
        crate::abi::dtype_code(dtype),
        layout,
    )
}

/// As [`checkpoint_tensor`], marking the read-only weight eligible for zero-copy device-mapped
/// host residency when the deployment enables `load_config.host_mapped_weights`.
pub fn checkpoint_tensor_host_mapped(
    checkpoint: u32,
    name: &str,
    (axis, split): (u32, Split),
    dtype: DType,
    layout: Layout,
) -> Result<u32> {
    Proxy::<dyn Checkpoint>::new(checkpoint).tensor_host_mapped(
        name,
        axis,
        split,
        crate::abi::dtype_code(dtype),
        layout,
    )
}

/// The deployment's weight load format (`load_format`, such as `"safetensors"` or `"dummy"`).
pub fn checkpoint_format(checkpoint: u32) -> String {
    Proxy::<dyn Checkpoint>::new(checkpoint).format()
}

/// The deployment's configured speculative draft token count (`0` when disabled).
pub fn checkpoint_drafts(checkpoint: u32) -> u32 {
    Proxy::<dyn Checkpoint>::new(checkpoint).drafts()
}

/// How the deployment's verifications accept drafts (`speculative_config`).
pub fn checkpoint_acceptance(checkpoint: u32) -> Acceptance {
    Proxy::<dyn Checkpoint>::new(checkpoint).acceptance()
}

/// How the deployment renders and parses chat requests (`chat_config`), as a processor's
/// checkpoint states it.
pub fn checkpoint_chat(checkpoint: u32) -> Result<crate::processor::ChatOptions> {
    Proxy::<dyn Checkpoint>::new(checkpoint).chat()
}

/// The properties of the rank's GPU (`compute::properties`).
pub fn properties() -> Result<Properties> {
    Proxy::<dyn Device>::startup()?.properties()
}

/// Whether the forward loads modules on a device (`compute::loads_modules`).
pub fn loads_modules() -> Result<bool> {
    Proxy::<dyn Device>::startup()?.loads_modules()
}

/// Rank-uniform step token capacity class of the active expert-parallel union
/// (`compute::expert_capacity`), or `None` outside an expert-union forward.
pub fn expert_capacity() -> Result<Option<u64>> {
    Proxy::<dyn Device>::startup()?.expert_capacity()
}

/// The handles of field `name` of layer `layer` of the overwritten context whose present half
/// is `present` (`context::Field`), and its page and span.
pub fn context_field(present: u32, layer: usize, name: &str) -> Result<(Vec<u32>, Vec<u64>)> {
    Proxy::<dyn Tensor>::new(present).context_field(layer as u64, name)
}

/// The handles of field `name` of layer `layer` of the appended context whose present half is
/// `present` (`context::Pages`), and its page and span.
pub fn context_pages(present: u32, layer: usize, name: &str) -> Result<(Vec<u32>, Vec<u64>)> {
    Proxy::<dyn Tensor>::new(present).context_pages(layer as u64, name)
}

/// Declares routed block `block` and returns the experts its slots hold, in slot order
/// ([`Device::routed`]): `experts` experts, `top` taken by each token, each `intermediate`
/// columns wide on this rank, routing token rows `hidden` elements wide (the width an expert
/// exchange moves, which need not be the width of the model's forward output).
pub fn routed(
    block: &str,
    experts: usize,
    top: usize,
    intermediate: usize,
    hidden: usize,
) -> Result<Vec<u32>> {
    let count = |value: usize| {
        u32::try_from(value).map_err(|_| Error::new(format!("{block}: {value} is no 32-bit count")))
    };
    Proxy::<dyn Device>::startup()?.routed(
        block,
        count(experts)?,
        count(top)?,
        count(intermediate)?,
        count(hidden)?,
    )
}

/// The handle of the step's `[1]` u32 live row count, 0 where every row holds a token.
pub fn live_rows() -> Result<u32> {
    Proxy::<dyn Device>::startup()?.live_rows()
}

/// The handle of routed block `block`'s expert load counters the step lends, 0 for none.
pub fn expert_load(block: &str) -> Result<u32> {
    Proxy::<dyn Device>::startup()?.expert_load(block)
}

/// The handles of `axis`'s symmetric buffer `name` (unicast, multicast, peers, local), reserved
/// as `bytes`, `local_bytes` and `fill` state, and this rank's place; `None` when the axis has no
/// symmetric buffers.
pub fn symmetric(
    axis: Axis,
    name: &str,
    bytes: usize,
    local_bytes: usize,
    fill: Fill,
) -> Result<Option<(Vec<u32>, u64, u64)>> {
    let count = |value: usize| {
        u64::try_from(value)
            .map_err(|_| Error::new(format!("symmetric buffer `{name}`: {value} bytes overflow")))
    };
    let (width, bits) = fill.code();
    Proxy::<dyn Device>::startup()?.symmetric(
        axis.code(),
        name,
        count(bytes)?,
        count(local_bytes)?,
        width,
        bits,
    )
}

/// The ranks `axis`'s symmetric buffers span, without reserving any; `None` when the axis has no
/// symmetric buffers.
pub fn symmetric_ranks(axis: Axis) -> Result<Option<u64>> {
    Proxy::<dyn Device>::startup()?.symmetric_ranks(axis.code())
}

/// The handles of the step's sampling record, in its field order, `None` where the step lends
/// none (`sampling::lent`).
pub fn sampling() -> Result<Option<Vec<u32>>> {
    Proxy::<dyn Device>::startup()?.sampling()
}

/// Declares the history of `width` token ids before each row, `fill` before a sequence's start,
/// and returns the handle of the step's ([`Device::token_history`]).
pub fn token_history(width: usize, fill: usize) -> Result<u32> {
    let count = |value: usize| {
        u32::try_from(value)
            .map_err(|_| Error::new(format!("token history: {value} is no 32-bit count")))
    };
    Proxy::<dyn Device>::startup()?.token_history(count(width)?, count(fill)?)
}

/// Starts [`all_to_all`] beside the forward, returning a work handle for [`wait`].
pub fn start_all_to_all(axis: Axis, send: u32, receive: u32) -> Result<u32> {
    Proxy::<dyn Tensor>::new(receive).start_all_to_all_into(axis.code(), send)
}

/// Starts delivering rows `first..first + count` of this rank's `own` rows along `axis`.
pub fn start_gather_rows(
    axis: Axis,
    gathered: u32,
    own: usize,
    (first, count): (usize, usize),
) -> Result<u32> {
    Proxy::<dyn Tensor>::new(gathered).start_gather_rows(
        axis.code(),
        own as u64,
        first as u64,
        count as u64,
    )
}

/// Dispatches `hidden`'s rows and their routes along `axis`, returning the handles of the rows
/// received: rows, ids, weights, live count and sums ([`Tensor::dispatch`]).
pub fn dispatch(axis: Axis, hidden: u32, ids: u32, weights: u32) -> Result<Vec<u32>> {
    Proxy::<dyn Tensor>::new(hidden).dispatch(axis.code(), ids, weights)
}

/// Dispatches MXFP8 `(codes, scales)` rows and their routes along `axis`, returning six handles:
/// received codes, scales, ids, weights, live count, and writable partial sums in `sum_dtype`.
pub fn dispatch_quantized(
    axis: Axis,
    codes: u32,
    scales: u32,
    ids: u32,
    weights: u32,
    sum_dtype: DType,
) -> Result<Vec<u32>> {
    Proxy::<dyn Tensor>::new(codes).dispatch_quantized(
        axis.code(),
        scales,
        ids,
        weights,
        crate::abi::dtype_code(sum_dtype),
    )
}

/// Combines into `out` the sums the ranks of `axis` wrote into `sums`.
pub fn combine(axis: Axis, sums: u32, out: u32) -> Result<()> {
    Proxy::<dyn Tensor>::new(out).combine_into(axis.code(), sums)
}

/// Orders the forward after the work `work` started along `axis`.
pub fn wait(axis: Axis, work: u32) -> Result<()> {
    Proxy::<dyn Device>::startup()?.wait(axis.code(), work)
}

/// The extents of `tensor`'s axes.
pub fn tensor_shape(tensor: u32) -> Vec<usize> {
    match Proxy::<dyn Tensor>::new(tensor).shape() {
        Ok(shape) => shape.into_iter().map(|extent| extent as usize).collect(),
        Err(error) => panic!("tensor_shape({tensor}): {error}"),
    }
}

/// The element type of `tensor`.
pub fn tensor_dtype(tensor: u32) -> DType {
    match Proxy::<dyn Tensor>::new(tensor).dtype() {
        Ok(code) => crate::abi::dtype_of(code).unwrap_or(DType::U8),
        Err(error) => panic!("tensor_dtype({tensor}): {error}"),
    }
}

/// The extents as the boundary passes them.
fn extents(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|&extent| extent as u64).collect()
}

/// A tensor of the step's workspace.
pub fn tensor_temporary(shape: &[usize], dtype: DType) -> u32 {
    let shape = extents(shape);
    match service::<dyn Device>().tensor_temporary(&shape, crate::abi::dtype_code(dtype)) {
        Ok(handle) => handle,
        Err(error) => panic!("tensor_temporary: {error}"),
    }
}

/// A tensor that lives as long as the model.
pub fn tensor_new(shape: &[usize], dtype: DType) -> u32 {
    let shape = extents(shape);
    match service::<dyn Device>().tensor_new(&shape, crate::abi::dtype_code(dtype)) {
        Ok(handle) => handle,
        Err(error) => panic!("tensor_new: {error}"),
    }
}

/// A tensor on the host of `shape` and `dtype` holding `bytes`.
pub fn tensor_host(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<u32> {
    let shape = extents(shape);
    Proxy::<dyn Device>::startup()?.tensor_host(&shape, crate::abi::dtype_code(dtype), bytes)
}

/// A tensor on the host F32 of each of `shapes`, holding in turn the normal draws of one
/// generator seeded with `seed`, which the base draws natively (`noise`).
pub fn tensor_normal(shapes: &[&[usize]], seed: u64) -> Result<Vec<u32>> {
    let shapes: Vec<Vec<u64>> = shapes.iter().map(|shape| extents(shape)).collect();
    Proxy::<dyn Device>::startup()?.tensor_normal(&shapes, seed)
}

/// Ends the package's hold of the tensor `id`.
pub fn tensor_release(id: u32) {
    Proxy::<dyn Tensor>::new(id).release();
}

/// `tensor` viewed with the extents `shape`.
pub fn tensor_reshape(tensor: u32, shape: &[usize]) -> Result<u32> {
    let shape = extents(shape);
    Proxy::<dyn Tensor>::new(tensor).reshape(&shape)
}

/// `len` entries of `tensor` along `axis` from `start`, viewed in place.
pub fn tensor_narrow(tensor: u32, axis: usize, start: usize, len: usize) -> Result<u32> {
    Proxy::<dyn Tensor>::new(tensor).narrow(axis as u32, start as u64, len as u64)
}

/// The element strides along each axis of `tensor`.
pub fn tensor_strides(tensor: u32) -> Vec<usize> {
    match Proxy::<dyn Tensor>::new(tensor).strides() {
        Ok(strides) => strides.into_iter().map(|stride| stride as usize).collect(),
        Err(error) => panic!("tensor_strides({tensor}): {error}"),
    }
}

/// The element offset into underlying storage where `tensor` begins.
pub fn tensor_offset(tensor: u32) -> usize {
    match Proxy::<dyn Tensor>::new(tensor).offset() {
        Ok(offset) => offset as usize,
        Err(error) => panic!("tensor_offset({tensor}): {error}"),
    }
}

/// `tensor` with axes `first` and `second` swapped, as a derived view.
pub fn tensor_transpose(tensor: u32, first: usize, second: usize) -> Result<u32> {
    Proxy::<dyn Tensor>::new(tensor).transpose(first as u32, second as u32)
}

/// `tensor` with its axes reordered to `dims`, as a derived view.
pub fn tensor_permute(tensor: u32, dims: &[usize]) -> Result<u32> {
    let dims: Vec<u32> = dims.iter().map(|&axis| axis as u32).collect();
    Proxy::<dyn Tensor>::new(tensor).permute(&dims)
}

/// `tensor` broadcast to `shape` (stride 0 on expanded axes), as a derived view.
pub fn tensor_broadcast_as(tensor: u32, shape: &[usize]) -> Result<u32> {
    let shape = extents(shape);
    Proxy::<dyn Tensor>::new(tensor).broadcast_as(&shape)
}

/// `tensor`'s bytes reinterpreted as `dtype`, as a derived view.
pub fn tensor_view_as(tensor: u32, dtype: DType) -> Result<u32> {
    Proxy::<dyn Tensor>::new(tensor).view_as(crate::abi::dtype_code(dtype))
}

/// Raw little-endian bytes of a host-resident tensor.
pub fn tensor_read_bytes(tensor: u32) -> Result<Vec<u8>> {
    Proxy::<dyn Tensor>::new(tensor).read_bytes()
}

/// Calls the operator at `key`.
pub fn call(key: &str, typed: usize, entries: &[u8], count: usize) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the key and the entries outlive the call, and `typed` stays valid through it.
        status(unsafe { imports::call(key.as_ptr(), key.len(), typed, entries.as_ptr(), count) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (key, typed, entries, count);
        Err(Error::new(
            "hlse::base::call is served inside a package's wasm module",
        ))
    }
}

/// Compiles the encoded `(Source, constants)` message for the rank's device.
pub fn module(message: &[u8]) -> Result<u32> {
    Proxy::<dyn Device>::startup()?.compile_module(message)
}

/// Launches `module` over `grid` with `arguments`.
pub fn launch(module: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<()> {
    Proxy::<dyn Module>::new(module).launch(grid, arguments)
}

/// Starts `module` over `grid` with `arguments` beside the forward; the value names it to
/// [`finish`].
pub fn start(module: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<u32> {
    Proxy::<dyn Module>::new(module).start(grid, arguments)
}

/// The bytes of device workspace a launch of `module` over `arguments` takes, which its plan
/// entry states.
pub fn plan(module: u32, arguments: &[Argument]) -> Result<u64> {
    Proxy::<dyn Module>::new(module).plan(arguments)
}

/// The handle of the device state `module`'s native calls keep from one launch to the next, 0
/// where the forward has none.
pub fn state(module: u32) -> Result<u32> {
    Proxy::<dyn Module>::new(module).state()
}

/// Orders the forward after the launch [`start`] returned `started` for.
pub fn finish(started: u32) -> Result<()> {
    Proxy::<dyn Device>::startup()?.finish(started)
}

/// Launches `module` over `grid` with `arguments` as a collective of the ranks of `axis`.
pub fn launch_along(axis: Axis, module: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<()> {
    Proxy::<dyn Module>::new(module).launch_along(axis.code(), grid, arguments)
}

/// Starts `module` over `grid` with `arguments` beside the forward as a collective of the ranks
/// of `axis`; the value names it to [`finish`].
pub fn start_along(axis: Axis, module: u32, grid: [u64; 3], arguments: &[Argument]) -> Result<u32> {
    Proxy::<dyn Module>::new(module).start_along(axis.code(), grid, arguments)
}

/// Copies `from` into `to`.
pub fn copy(to: u32, from: u32) -> Result<()> {
    Proxy::<dyn Tensor>::new(to).copy_from(from)
}

/// Sums `tensor` over the ranks of `axis`, in place.
pub fn all_reduce(axis: Axis, tensor: u32) -> Result<()> {
    Proxy::<dyn Tensor>::new(tensor).all_reduce(axis.code())
}

/// Gathers the `send` of every rank of `axis` into `receive`, in rank order.
pub fn all_gather(axis: Axis, send: u32, receive: u32) -> Result<()> {
    Proxy::<dyn Tensor>::new(receive).all_gather_into(axis.code(), send)
}

/// Exchanges the equal blocks of `send` with every rank of `axis` into `receive`.
pub fn all_to_all(axis: Axis, send: u32, receive: u32) -> Result<()> {
    Proxy::<dyn Tensor>::new(receive).all_to_all_into(axis.code(), send)
}

/// Rank `root`'s `tensor` on every rank of `axis`.
pub fn broadcast(axis: Axis, tensor: u32, root: usize) -> Result<u32> {
    let root = u32::try_from(root).map_err(|_| Error::new(format!("no rank {root}")))?;
    Proxy::<dyn Tensor>::new(tensor).broadcast(axis.code(), root)
}

/// Runs the encoded call `message` on the batch `batch`, now.
pub fn execute(message: &[u8], batch: u32) -> Result<()> {
    Proxy::<dyn Runner>::startup()?.execute(message, batch)
}

/// Runs the function at the encoded bucket `message` once on every rank and records it as a graph.
pub fn capture(message: &[u8]) -> Result<u32> {
    Proxy::<dyn Runner>::startup()?.capture(message)
}

/// The encoded runner sizing options of this deployment (`crate::runner::RunnerOptions`).
pub fn runner_options() -> Vec<u8> {
    service::<dyn Runner>().options()
}

/// Replays `graph` on the batch `batch`.
pub fn replay(graph: u32, batch: u32) -> Result<()> {
    Proxy::<dyn Runner>::new(graph).replay(batch)
}

/// The fields of a request record a package reads, by their wire index at the boundary
/// (`Scheduler::request_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RequestField {
    Priority = 0,
    ArrivedAt = 1,
    EmittedAt = 2,
    Generated = 3,
    Pending = 4,
    Prompt = 5,
    AdmittedAt = 6,
    Computed = 7,
    InFlight = 8,
    /// `1` for a waiting request whose admission the base has started, `0` otherwise.
    Admitting = 9,
}

impl RequestField {
    /// Wire index passed across [`Scheduler::request_field`].
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Decodes a wire index from [`Scheduler::request_field`].
    pub const fn from_wire(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Priority,
            1 => Self::ArrivedAt,
            2 => Self::EmittedAt,
            3 => Self::Generated,
            4 => Self::Pending,
            5 => Self::Prompt,
            6 => Self::AdmittedAt,
            7 => Self::Computed,
            8 => Self::InFlight,
            9 => Self::Admitting,
            _ => return None,
        })
    }
}

/// The field `field` of the request record of `request`.
pub(crate) fn request_field(request: u64, field: RequestField) -> u64 {
    service::<dyn Scheduler>().request_field(request, field as u32)
}

/// The output `name` of the request's last step.
pub fn request_output(request: u64, name: &str) -> Vec<f32> {
    service::<dyn Scheduler>().request_output(request, name)
}

/// The extra field `name` the handler stored with the request.
pub fn request_extra(request: u64, name: &str) -> Option<String> {
    service::<dyn Scheduler>().request_extra(request, name)
}

/// The record of the media request `request`; `None` for a token request.
pub fn request_media(request: u64) -> Option<MediaRecord> {
    service::<dyn Scheduler>().request_media(request)
}

/// Every arena of the host, by its number ([`crate::allocator::arenas`]).
pub fn allocator_arenas() -> Vec<Arena> {
    service::<dyn Scheduler>().arenas()
}

/// The next batch of the pages the base holds in arena `arena`, from byte `from` on
/// ([`crate::allocator::held`]).
pub fn allocator_held(arena: u32, from: u64) -> Vec<Page> {
    service::<dyn Scheduler>().held(arena, from)
}

/// What the base serves a video model with, as JSON; empty for any other model.
pub fn capabilities() -> Vec<u8> {
    service::<dyn Checkpoint>().capabilities()
}

/// The checkpoint's `generation_config.json` bytes, or empty when absent.
pub fn generation_config() -> Vec<u8> {
    service::<dyn Checkpoint>().generation_config()
}

/// The base's clock now: nanoseconds since the UNIX epoch.
pub fn now() -> u64 {
    service::<dyn Metrics>().now()
}

/// The names a request may name the served model by, the served model name first.
pub fn models() -> Vec<String> {
    service::<dyn Checkpoint>().models()
}

/// The encoded options that serve.
pub fn queue_options() -> Vec<u8> {
    service::<dyn Scheduler>().options()
}

/// How many of the positions `request` reads next `group` already holds.
pub fn group_hit(group: u32, request: u64) -> u32 {
    service::<dyn Scheduler>().group_hit(group, request)
}

/// The handle of the time series named `name`.
pub fn series(name: &str) -> u32 {
    service::<dyn Metrics>().series(name)
}

/// The `quantile` of the values `series` recorded in its last `window_ns` nanoseconds.
pub fn series_quantile(series: u32, window_ns: u64, quantile: f64) -> f64 {
    Proxy::<dyn Metrics>::new(series).quantile(window_ns, quantile)
}

/// The increase per second of the counter `series` over its last `window_ns` nanoseconds.
pub fn series_rate(series: u32, window_ns: u64) -> f64 {
    Proxy::<dyn Metrics>::new(series).rate(window_ns)
}

/// The sum of values recorded by `series` over its last `window_ns` nanoseconds.
pub fn series_sum(series: u32, window_ns: u64) -> f64 {
    Proxy::<dyn Metrics>::new(series).sum(window_ns)
}

/// The largest value recorded by `series` over its last `window_ns` nanoseconds (`NaN` if empty).
pub fn series_max(series: u32, window_ns: u64) -> f64 {
    Proxy::<dyn Metrics>::new(series).max(window_ns)
}

/// The number of observations recorded by `series` over its last `window_ns` nanoseconds.
pub fn series_count(series: u32, window_ns: u64) -> u64 {
    Proxy::<dyn Metrics>::new(series).count(window_ns)
}

/// The active update trial, as exposed by the base to controllers (`controller::trial()`).
pub fn controller_trial() -> Option<Trial> {
    service::<dyn Scheduler>().trial()
}

/// The lifecycle events the base lends to the controller's call (`controller::events()`).
pub fn controller_events() -> Vec<Event> {
    service::<dyn Scheduler>().events()
}

/// The three kinds of metric a package writes.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum MetricKind {
    Counter = 0,
    Gauge = 1,
    Histogram = 2,
}

/// Records `value` for the metric `name` with `labels`.
pub(crate) fn metric(kind: MetricKind, name: &str, labels: &[(&str, &str)], value: f64) {
    let mut stack = [0u8; 256];
    if let Ok(message) = postcard::to_slice(&(name, labels), &mut stack) {
        service::<dyn Metrics>().metric(kind as u32, message, value);
        return;
    }
    let Ok(message) = crate::abi::encode(&(name, labels)) else {
        return;
    };
    service::<dyn Metrics>().metric(kind as u32, &message, value);
}

/// The fields of a span a probe reads, by their wire index at the boundary
/// (`Metrics::span_field`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SpanField {
    /// The function's message.
    Function = 0,
    /// The request's identifier.
    Request = 1,
    /// The chosen tokens, little-endian `u32`s.
    Tokens = 2,
    /// The range marker's record.
    Record = 3,
    /// The reference span's message, or nothing.
    Reference = 4,
    /// The queue's message (`crate::schedule::Queue`).
    Queue = 5,
    /// The batch's message (`crate::probe::Batch`).
    Batch = 6,
    /// The most likely tokens at each position, `Vec<Vec<u32>>`'s message.
    Candidates = 7,
    /// The tokens of the batch belonging to requests still in prefill, little-endian `u32`.
    PrefillTokens = 8,
}

impl SpanField {
    /// Wire index passed across [`Metrics::span_field`].
    pub const fn code(self) -> u32 {
        self as u32
    }

    /// Decodes a wire index from [`Metrics::span_field`].
    pub const fn from_wire(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Function,
            1 => Self::Request,
            2 => Self::Tokens,
            3 => Self::Record,
            4 => Self::Reference,
            5 => Self::Queue,
            6 => Self::Batch,
            7 => Self::Candidates,
            8 => Self::PrefillTokens,
            _ => return None,
        })
    }
}

/// The bytes of the field `field` of the span `span`.
pub(crate) fn span_field(span: u64, field: SpanField) -> Vec<u8> {
    service::<dyn Metrics>().span_field(span, field as u32)
}

/// Emits a log record to the host at `level`.
pub fn log(level: Level, message: &str) {
    service::<dyn Metrics>().log(level as u32, message);
}

/// Opens an outbound connection via the daemon's `Connections` OS backend.
pub fn connect(address: &str) -> Result<u32> {
    Proxy::<dyn Io>::startup()?.connect(address)
}

/// Writes outbound wire bytes to the connection handle `connection`.
pub fn connection_write(connection: u32, bytes: &[u8]) -> Result<()> {
    Proxy::<dyn Io>::new(connection).write(bytes)
}

/// Reads up to `max_bytes` inbound wire bytes from the connection handle `connection`.
pub fn connection_read(connection: u32, max_bytes: u32) -> Result<Vec<u8>> {
    Proxy::<dyn Io>::new(connection).read(max_bytes)
}

/// Closes the connection handle `connection`.
pub fn connection_close(connection: u32) -> Result<()> {
    Proxy::<dyn Io>::new(connection).close()
}

/// Listens on `address` (`<host>:<port>`) for inbound connections, on the leader daemon's node
/// (its `Connections` OS backend), and returns the listener's handle. An engine of the
/// deployment that listens on an address another of its engines holds shares that listener, as
/// an epoch's engines do while one succeeds the other; the listener closes once no engine holds
/// it.
pub fn listen(address: &str) -> Result<u32> {
    Proxy::<dyn Io>::startup()?.listen(address)
}

/// Takes one connection waiting on the listener handle `listener`, without waiting: a
/// connection handle, read, written and closed as a dialed one, or `None` when none waits. An
/// error states the listener no longer serves (released, or lost to the daemon's exec), which a
/// package answers by listening again.
pub fn listener_accept(listener: u32) -> Result<Option<u32>> {
    Proxy::<dyn Io>::new(listener).accept()
}

/// Releases the listener handle `listener`.
pub fn listener_close(listener: u32) -> Result<()> {
    Proxy::<dyn Io>::new(listener).close()
}

/// Reads a JSON snapshot of the series the deployment exports at `/metrics`, in the schema of
/// the daemon's `stats` observation table.
pub fn observation_stats(names: &[String]) -> Result<Vec<u8>> {
    Proxy::<dyn Metrics>::startup()?.stats_snapshot(names)
}

/// Fetches the next rows of the cursor `cursor` over the daemon's `stats` observation table, as
/// a JSON array, empty once it read every row; its first fetch declares it over the metrics
/// `names` (every metric when empty).
pub fn fetch_stats(cursor: u32, names: &[String]) -> Result<Vec<u8>> {
    Proxy::<dyn Metrics>::startup()?.fetch_stats(cursor, names)
}

/// Fetches the next rows of the cursor `cursor` over the daemon's `events` observation table, as
/// a JSON array, empty once it read every row; its first fetch declares it over the event `kinds`
/// (every kind when empty).
pub fn fetch_events(cursor: u32, kinds: &[String]) -> Result<Vec<u8>> {
    Proxy::<dyn Metrics>::startup()?.fetch_events(cursor, kinds)
}

/// Reads a JSON snapshot of the daemon's `events` observation table: the rows the request being
/// handled may read, and while a subscription's handler responds
/// ([`Action::Subscribe`](crate::request::Action::Subscribe)) the batch of events it responds to.
pub fn observation_events(kinds: &[String], after_id: u64, limit: u32) -> Result<Vec<u8>> {
    Proxy::<dyn Metrics>::startup()?.events_snapshot(kinds, after_id, limit)
}

/// Decodes an image container into `(width, height, rgb24)`.
pub fn media_decode_image(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    Proxy::<dyn Media>::startup()?.decode_image(bytes)
}

/// Probes an `"image"`, `"video"`, or `"audio"` container into JSON metadata bytes.
pub fn media_probe(kind: &str, bytes: &[u8]) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.probe(kind, bytes)
}

/// Resizes an RGB24 image with LANCZOS and crops `(left, top, width, height)`.
pub fn media_resize_image(
    rgb: &[u8],
    src: (u32, u32),
    resized: (u32, u32),
    crop: (u32, u32, u32, u32),
) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.resize_image(rgb, src, resized, crop)
}

/// Decodes a video container to RGB24 frames.
pub fn media_decode_video(
    bytes: &[u8],
    fps: u32,
    width: u32,
    height: u32,
    start_frame: u32,
    frames: u32,
) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.decode_video(bytes, fps, width, height, start_frame, frames)
}

/// Decodes an audio container to planar F32 stereo at `target_rate` Hz.
pub fn media_decode_audio(
    bytes: &[u8],
    native_rate: u32,
    target_rate: u32,
    start_sample: u64,
    source_samples: u64,
    samples: u64,
) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.decode_audio(
        bytes,
        native_rate,
        target_rate,
        start_sample,
        source_samples,
        samples,
    )
}

/// Encodes RGB24 frames into an H.264 MP4 unit.
pub fn media_encode_video(
    rgb: &[u8],
    width: u32,
    height: u32,
    frames: u32,
    fps: u32,
) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.encode_video(rgb, width, height, frames, fps)
}

/// Encodes interleaved stereo S16LE PCM into an AAC MP4 track.
pub fn media_encode_audio(pcm: &[u8], sample_rate: u32) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.encode_audio(pcm, sample_rate)
}

/// Muxes encoded H.264 video units and an AAC audio track into one MP4 container.
pub fn media_mux_mp4(
    units: &[Vec<u8>],
    audio: &[u8],
    frame_rate: u32,
    audio_rate: u32,
) -> Result<Vec<u8>> {
    Proxy::<dyn Media>::startup()?.mux_mp4(units, audio, frame_rate, audio_rate)
}

/// The declared fields of the content-keyed context whose present half is `present`.
pub fn context_content(present: u32) -> Result<Vec<(String, u32)>> {
    Proxy::<dyn Tensor>::new(present).context_content()
}

#[cfg(test)]
mod tests {
    use super::decode_inline_object_reply;

    fn pack_inline(bytes: &[u8]) -> i64 {
        assert!((1..=7).contains(&bytes.len()));
        let mut raw = [0u8; 8];
        raw[..bytes.len()].copy_from_slice(bytes);
        raw[7] = 0x80 | (bytes.len() as u8);
        u64::from_le_bytes(raw) as i64
    }

    #[test]
    fn inline_object_reply_decodes_unit_and_short_payloads_without_colliding_with_failed_or_ptrs() {
        assert_eq!(decode_inline_object_reply(0), Some(vec![0]));
        assert_eq!(
            decode_inline_object_reply(i64::from(crate::abi::FAILED)),
            None
        );
        // Any heap pointer below 2 GiB has top bit 0 and must not match the inline range.
        let heap = crate::abi::pack(0x1000, 16) as i64;
        assert_eq!(decode_inline_object_reply(heap), None);

        for len in 1..=7usize {
            let payload: Vec<u8> = (0..len).map(|i| (i as u8) * 37 + 1).collect();
            let packed = pack_inline(&payload);
            assert_ne!(packed, i64::from(crate::abi::FAILED));
            assert_eq!(decode_inline_object_reply(packed), Some(payload));
        }
    }

    #[test]
    fn request_and_span_field_wire_codes_round_trip() {
        for (code, expected) in [
            (0, super::RequestField::Priority),
            (1, super::RequestField::ArrivedAt),
            (2, super::RequestField::EmittedAt),
            (3, super::RequestField::Generated),
            (4, super::RequestField::Pending),
            (5, super::RequestField::Prompt),
            (6, super::RequestField::AdmittedAt),
            (7, super::RequestField::Computed),
            (8, super::RequestField::InFlight),
            (9, super::RequestField::Admitting),
        ] {
            assert_eq!(expected.code(), code);
            assert_eq!(super::RequestField::from_wire(code), Some(expected));
        }
        assert_eq!(super::RequestField::from_wire(10), None);

        for (code, expected) in [
            (0, super::SpanField::Function),
            (1, super::SpanField::Request),
            (2, super::SpanField::Tokens),
            (3, super::SpanField::Record),
            (4, super::SpanField::Reference),
            (5, super::SpanField::Queue),
            (6, super::SpanField::Batch),
            (7, super::SpanField::Candidates),
            (8, super::SpanField::PrefillTokens),
        ] {
            assert_eq!(expected.code(), code);
            assert_eq!(super::SpanField::from_wire(code), Some(expected));
        }
        assert_eq!(super::SpanField::from_wire(9), None);
    }

    #[test]
    fn generated_interface_method_constants_match_declaration_order() {
        use crate::allocator::Allocator;
        use crate::controller::Controller;
        use crate::handler::Handler;
        use crate::interface::Interface;
        use crate::objects::{
            Checkpoint, Device, Io, Media, Metrics, Module, Runner, Scheduler, Tensor,
        };
        use crate::probe::Probe;

        assert_eq!(crate::abi::INVOKE_FAST, "hlse_invoke_fast");
        assert_eq!(crate::abi::LAUNCH, "hlse_launch");

        assert_eq!(<dyn Probe>::ENABLED, 0);
        assert_eq!(<dyn Probe>::ON_CLOSE, 1);
        assert_eq!(<dyn Probe>::METHODS[0], "enabled");
        assert_eq!(<dyn Probe>::METHODS[1], "on_close");

        assert_eq!(<dyn Handler>::ACCEPT, 0);
        assert_eq!(<dyn Handler>::RESPOND, 1);
        assert_eq!(<dyn Controller>::PERIOD, 0);
        assert_eq!(<dyn Controller>::TUNE, 1);
        assert_eq!(<dyn Controller>::TARGET_LOST, 2);
        assert_eq!(<dyn Controller>::SAVE, 3);
        assert_eq!(<dyn Controller>::RESTORE, 4);

        assert_eq!(<dyn Allocator>::ALLOCATE, crate::abi::allocator::ALLOCATE);
        assert_eq!(<dyn Allocator>::RESTORE, crate::abi::allocator::RESTORE);

        assert_eq!(<dyn Checkpoint>::FILE, 0);
        assert_eq!(<dyn Checkpoint>::GENERATION_CONFIG, 13);
        assert_eq!(<dyn Device>::TENSOR_TEMPORARY, 0);
        assert_eq!(<dyn Device>::LOADS_MODULES, 15);
        assert_eq!(<dyn Device>::EXPERT_CAPACITY, 16);
        assert_eq!(<dyn Tensor>::SHAPE, 0);
        assert_eq!(<dyn Tensor>::COPY_FROM, 5);
        assert_eq!(<dyn Tensor>::CONTEXT_CONTENT, 23);
        assert_eq!(<dyn Tensor>::DISPATCH_QUANTIZED, 24);
        assert_eq!(<dyn Module>::LAUNCH, 0);
        assert_eq!(<dyn Module>::PLAN, 4);
        assert_eq!(<dyn Module>::STATE, 5);
        assert_eq!(<dyn Runner>::CAPTURE, 0);
        assert_eq!(<dyn Runner>::REPLAY, 3);
        assert_eq!(<dyn Scheduler>::OPTIONS, 0);
        assert_eq!(<dyn Scheduler>::EVENTS, 9);
        assert_eq!(<dyn Metrics>::SERIES, 0);
        assert_eq!(<dyn Metrics>::QUANTILE, 2);
        assert_eq!(<dyn Metrics>::SPAN_FIELD, 9);
        assert_eq!(<dyn Metrics>::EVENTS_SNAPSHOT, 13);
        assert_eq!(<dyn Io>::CONNECT, 0);
        assert_eq!(<dyn Io>::WRITE, 1);
        assert_eq!(<dyn Io>::ACCEPT, 5);
        assert_eq!(<dyn Media>::DECODE_IMAGE, 0);
        assert_eq!(<dyn Media>::MUX_MP4, 7);

        // Manually dispatched interfaces derive their wire names, method tables, and ordinals from
        // the same `define_interface_methods!` source of truth.
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::NAME,
            crate::model::methods::NAME
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::OPEN as usize],
            "open"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::CONTEXTS as usize],
            "contexts"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::NEXT as usize],
            "next"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::FORWARD as usize],
            "forward"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::COMPUTE_LOGITS as usize],
            "compute_logits"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::BLOCKS as usize],
            "blocks"
        );
        assert_eq!(
            <dyn crate::register::Architecture as Interface>::METHODS
                [crate::model::methods::WORKSPACE as usize],
            "workspace"
        );

        assert_eq!(
            <dyn crate::processor::Processing as Interface>::NAME,
            crate::processor::methods::NAME
        );
        assert_eq!(
            <dyn crate::processor::Processing as Interface>::METHODS
                [crate::processor::methods::OPEN as usize],
            "open"
        );
        assert_eq!(
            <dyn crate::processor::Processing as Interface>::METHODS
                [crate::processor::methods::DELIMITERS as usize],
            "delimiters"
        );

        assert_eq!(
            <dyn crate::kernel::Kernel<crate::primitives::Gemm> as Interface>::NAME,
            crate::kernel::methods::NAME
        );
        assert_eq!(
            <dyn crate::kernel::Kernel<crate::primitives::Gemm> as Interface>::METHODS
                [crate::kernel::methods::LAUNCH as usize],
            "launch"
        );
        assert_eq!(
            <dyn crate::kernel::Kernel<crate::primitives::Gemm> as Interface>::METHODS
                [crate::kernel::methods::LAUNCH_ARGUMENTS as usize],
            "launch_arguments"
        );
        assert_eq!(
            <dyn crate::kernel::Kernel<crate::primitives::Gemm> as Interface>::METHODS
                [crate::kernel::methods::QUERY as usize],
            "query"
        );

        assert_eq!(
            <dyn crate::runner::Runner as Interface>::NAME,
            crate::runner::methods::NAME
        );
        assert_eq!(
            <dyn crate::runner::Runner as Interface>::METHODS
                [crate::runner::methods::BUCKETS as usize],
            "buckets"
        );
        assert_eq!(
            <dyn crate::runner::Runner as Interface>::METHODS
                [crate::runner::methods::WARM_UP as usize],
            "warm_up"
        );
        assert_eq!(
            <dyn crate::runner::Runner as Interface>::METHODS[crate::runner::methods::RUN as usize],
            "run"
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn test_objects_scope_restores_previous_dispatcher_after_panic() {
        use super::test_objects::{self, Dispatcher};

        struct Tagged(u32);
        impl Dispatcher for Tagged {
            fn call(&mut self, _: u32, _: &str, _: u32, _: &[u8]) -> crate::Result<Vec<u8>> {
                Ok(vec![])
            }
            fn startup(&mut self, _: &str) -> crate::Result<u32> {
                Ok(self.0)
            }
        }

        let (_, outer_after) = test_objects::scope(Box::new(Tagged(11)), || {
            assert_eq!(super::startup("Metrics").ok(), Some(11));
            let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = test_objects::scope(Box::new(Tagged(22)), || {
                    assert_eq!(super::startup("Metrics").ok(), Some(22));
                    panic!("simulated package test failure");
                });
            }));
            assert!(panicked.is_err());
            super::startup("Metrics").ok()
        });
        assert_eq!(outer_after, Some(11));
        assert!(super::startup("Metrics").is_err());
    }
}
