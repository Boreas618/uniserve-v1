//! What the base provides to a package: the imports of the package's module ([`crate::abi`]
//! states their layout), behind functions of Rust types.
//!
//! Inside a module each function calls its import. Natively this crate is the types the base
//! and its packages share, and no package code runs: a function that returns a `Result` fails
//! with [`Error`], and one that cannot fail panics, naming the function.

use crate::checkpoint::Checkpoint;
use crate::compute::{Arg, Constant, Graph, Grid, Module, Source};
use crate::mesh::{Axis, DeviceMesh, Split};
use crate::model::Call;
use crate::options::Options;
use crate::probe::{Function, Span};
use crate::request::Request;
use crate::schedule::{Bucket, Group, Queue};
use crate::stats::Series;
use crate::tensor::{DType, Tensor};
use crate::time::{Duration, Instant};
use crate::{Error, Result};

#[cfg(target_arch = "wasm32")]
mod imports {
    #[link(wasm_import_module = "uniserve")]
    unsafe extern "C" {
        pub(super) fn register(
            interface: *const u8,
            interface_len: usize,
            key: *const u8,
            key_len: usize,
            entry: usize,
            dispatch: usize,
        );
        pub(super) fn error() -> u64;
        pub(super) fn panic(message: *const u8, len: usize);

        pub(super) fn checkpoint_file(checkpoint: u32, name: *const u8, len: usize) -> i64;
        pub(super) fn checkpoint_tensor(
            checkpoint: u32,
            name: *const u8,
            len: usize,
            shard: *const u8,
            shard_len: usize,
        ) -> i64;
        pub(super) fn checkpoint_select(checkpoint: u32, parts: *const u8, parts_len: usize)
        -> i64;
        pub(super) fn checkpoint_holds(checkpoint: u32, name: *const u8, len: usize) -> i32;
        pub(super) fn context_field(
            present: u32,
            layer: u64,
            operator: *const u8,
            len: usize,
        ) -> i64;
        pub(super) fn expert_order(block: *const u8, len: usize) -> u64;
        pub(super) fn checkpoint_mesh(checkpoint: u32, component: *const u8, len: usize) -> i64;

        pub(super) fn tensor_shape(tensor: u32) -> u64;
        pub(super) fn tensor_dtype(tensor: u32) -> u32;
        pub(super) fn tensor_temporary(shape: *const u64, rank: usize, dtype: u32) -> u32;
        pub(super) fn tensor_new(shape: *const u64, rank: usize, dtype: u32) -> u32;
        pub(super) fn tensor_host(
            shape: *const u64,
            rank: usize,
            dtype: u32,
            bytes: *const u8,
            len: usize,
        ) -> i64;
        pub(super) fn tensor_release(tensor: u32);
        pub(super) fn tensor_reshape(tensor: u32, shape: *const u64, rank: usize) -> i64;
        pub(super) fn tensor_narrow(tensor: u32, axis: u32, start: u64, len: u64) -> i64;

        pub(super) fn call(
            key: *const u8,
            key_len: usize,
            typed: usize,
            arguments: *const u8,
            count: usize,
        ) -> i32;
        pub(super) fn module(source: *const u8, len: usize) -> i64;
        pub(super) fn launch(
            module: u32,
            grid: *const u64,
            arguments: *const u8,
            count: usize,
        ) -> i32;
        pub(super) fn copy(to: u32, from: u32) -> i32;
        pub(super) fn all_reduce(axis: u32, tensor: u32) -> i32;
        pub(super) fn all_gather(axis: u32, send: u32, receive: u32) -> i32;
        pub(super) fn all_to_all(axis: u32, send: u32, receive: u32) -> i32;
        pub(super) fn broadcast(axis: u32, tensor: u32, root: u32) -> i64;
        pub(super) fn start_all_to_all(axis: u32, send: u32, receive: u32) -> i64;
        pub(super) fn start_gather_rows(
            axis: u32,
            gathered: u32,
            own: u64,
            first: u64,
            count: u64,
        ) -> i64;
        pub(super) fn wait(axis: u32, work: u32) -> i32;

        pub(super) fn execute(call: *const u8, len: usize, batch: u32) -> i32;
        pub(super) fn capture(bucket: *const u8, len: usize) -> i64;
        pub(super) fn replay(graph: u32, batch: u32) -> i32;

        pub(super) fn request_field(request: u64, field: u32) -> u64;
        pub(super) fn request_output(request: u64, name: *const u8, len: usize) -> u64;
        pub(super) fn request_extra(request: u64, name: *const u8, len: usize) -> i64;

        pub(super) fn queue_options() -> u64;
        pub(super) fn models() -> u64;
        pub(super) fn now() -> u64;
        pub(super) fn capabilities() -> u64;
        pub(super) fn group_hit(group: u32, request: u64) -> u32;
        pub(super) fn series(name: *const u8, len: usize) -> u32;
        pub(super) fn series_quantile(series: u32, window_ns: u64, quantile: f64) -> f64;
        pub(super) fn series_rate(series: u32, window_ns: u64) -> f64;

        pub(super) fn metric(kind: u32, message: *const u8, len: usize, value: f64);

        pub(super) fn span_field(span: u64, field: u32) -> u64;
    }
}

/// The text of the failure of the last base function that failed on this instance.
#[cfg(target_arch = "wasm32")]
fn failure() -> Error {
    // SAFETY: an import with no arguments; it hands over a buffer it allocated.
    let bytes = crate::abi::guest::take(unsafe { imports::error() });

    Error::new(String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(not(target_arch = "wasm32"))]
use crate::host::native;

/// The error of a base function no host of this transport serves yet.
#[cfg(not(target_arch = "wasm32"))]
fn outside(function: &str) -> Error {
    Error::new(format!(
        "uniserve::base::{function} is served inside a package's module only"
    ))
}

/// An operator call of a built-in package: a kernel registered natively takes the typed
/// arguments at `typed`, and a kernel of the base reads the entries.
#[cfg(not(target_arch = "wasm32"))]
fn native_call(key: &str, typed: usize, entries: &[u8], count: usize) -> Result<()> {
    use crate::abi::ArgKind;
    use crate::host::Argument;

    let mut arguments = Vec::with_capacity(count);
    let mut outputs = Vec::new();
    for entry in entries.as_chunks::<{ crate::abi::ARG_ENTRY }>().0 {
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
                outputs.push(value as usize);
                Argument::Output
            }
            Some(ArgKind::Text) => {
                let len = u32::from_le_bytes([entry[4], entry[5], entry[6], entry[7]]);
                // SAFETY: a native text argument is the pointer and the length of a `&str` the
                // call's arguments borrow for its duration (`entries`).
                let bytes = unsafe {
                    std::slice::from_raw_parts(value as usize as *const u8, len as usize)
                };
                Argument::Text(String::from_utf8_lossy(bytes).into_owned())
            }
            None => return Err(Error::new(format!("an argument of kind {kind}"))),
        });
    }

    let handles = native::with("call", |host| host.call_operator(key, typed, &arguments))?
        .map_err(Error::new)?;
    if handles.len() != outputs.len() {
        return Err(Error::new(format!(
            "the kernel at `{key}` made {} tensors for {} outputs",
            handles.len(),
            outputs.len()
        )));
    }
    for (address, handle) in outputs.into_iter().zip(handles) {
        // SAFETY: an output entry is the address of the `id` of a `Tensor::unbound` the call
        // holds mutably for its duration (`entries`).
        unsafe { *(address as *mut u32) = handle };
    }
    Ok(())
}

/// A handle the base returned as an `i64`, negative on failure.
#[cfg(target_arch = "wasm32")]
fn handle(value: i64) -> Result<u32> {
    u32::try_from(value).map_err(|_| failure())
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

/// Registers `entry` as an implementation of the interface named `interface` at `key`, its
/// calls dispatched through `dispatch`.
pub fn register(interface: &str, key: &str, entry: usize, dispatch: crate::abi::Dispatch) {
    #[cfg(target_arch = "wasm32")]
    report_panics();

    #[cfg(target_arch = "wasm32")]
    // SAFETY: the strings outlive the call, which copies them; `dispatch` is a function of the
    // module, whose table index the base calls it by.
    unsafe {
        imports::register(
            interface.as_ptr(),
            interface.len(),
            key.as_ptr(),
            key.len(),
            entry,
            dispatch as usize,
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        crate::host::native::register(interface, key, entry, dispatch)
    }
}

/// A file of the checkpoint, such as `config.json`.
pub fn checkpoint_file(checkpoint: &Checkpoint, name: &str) -> Result<Vec<u8>> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `name` outlives the call; a non-negative result is a buffer passed on.
        let packed = unsafe { imports::checkpoint_file(checkpoint.id, name.as_ptr(), name.len()) };
        match u64::try_from(packed) {
            Ok(packed) => Ok(crate::abi::guest::take(packed)),
            Err(_) => Err(failure()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("checkpoint_file", |host| {
            host.checkpoint_file(checkpoint.id, name)
        })?
        .map_err(Error::new)
    }
}

/// The parts of the checkpoint's tensors that `parts` names, concatenated along their first
/// axis: each part a tensor by name and the entries of it a selection names (along each axis
/// it lists, the runs of that axis in their order, every other axis whole).
pub fn checkpoint_select(checkpoint: &Checkpoint, parts: &[Part]) -> Result<Tensor> {
    #[cfg(target_arch = "wasm32")]
    {
        let parts = crate::abi::encode(&parts)?;

        // SAFETY: the buffer outlives the call.
        let id = handle(unsafe {
            imports::checkpoint_select(checkpoint.id, parts.as_ptr(), parts.len())
        })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = native::with("checkpoint_select", |host| {
            host.checkpoint_select(checkpoint.id, parts)
        })?
        .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// Whether the checkpoint stores a tensor named `name`.
pub fn checkpoint_holds(checkpoint: &Checkpoint, name: &str) -> Result<bool> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `name` outlives the call.
        match unsafe { imports::checkpoint_holds(checkpoint.id, name.as_ptr(), name.len()) } {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(failure()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("checkpoint_holds", |host| {
            host.checkpoint_holds(checkpoint.id, name)
        })?
        .map_err(Error::new)
    }
}

/// The handles of what a kernel of `operator` reads and writes of layer `layer` of the
/// overwritten context whose present half is `present`, in [`crate::context::Field`]'s order.
pub fn context_field(present: &Tensor, layer: usize, operator: &str) -> Result<Vec<u32>> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `operator` outlives the call; a non-negative result is a buffer passed on.
        let packed = unsafe {
            imports::context_field(
                present.handle(),
                layer as u64,
                operator.as_ptr(),
                operator.len(),
            )
        };
        match u64::try_from(packed) {
            Ok(packed) => crate::abi::decode(&crate::abi::guest::take(packed)),
            Err(_) => Err(failure()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("context_field", |host| {
            host.context_field(present.handle(), layer as u64, operator)
        })?
        .map_err(Error::new)
    }
}

/// One part of a read of a checkpoint's tensors ([`checkpoint_select`]): the tensor's name, and
/// along each axis the selection lists, its runs `(start, length)` in their order.
pub type Part = (String, Vec<(u32, Vec<(u64, u64)>)>);

/// The tensor `name` of the checkpoint as the checkpoint stores it, or this rank's part of it:
/// along axis `axis`, the share `split` names ([`crate::mesh::Split::range`]), every other axis
/// whole. A whole split reads the whole tensor.
pub fn checkpoint_tensor(
    checkpoint: &Checkpoint,
    name: &str,
    (axis, split): (u32, Split),
) -> Result<Tensor> {
    #[cfg(target_arch = "wasm32")]
    {
        let shard = crate::abi::encode(&(axis, split))?;

        // SAFETY: both buffers outlive the call.
        let id = handle(unsafe {
            imports::checkpoint_tensor(
                checkpoint.id,
                name.as_ptr(),
                name.len(),
                shard.as_ptr(),
                shard.len(),
            )
        })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = native::with("checkpoint_tensor", |host| {
            host.checkpoint_tensor(checkpoint.id, name, axis, split)
        })?
        .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// The experts the slots of the routed block `block` hold, in slot order, as the deployment
/// orders them (`moe_config.expert_order`); empty for a block the deployment keeps in the
/// checkpoint's order.
pub fn expert_order(block: &str) -> Result<Vec<u32>> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `block` outlives the call; the base hands over a buffer of `u32`s.
        let bytes =
            crate::abi::guest::take(unsafe { imports::expert_order(block.as_ptr(), block.len()) });

        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| u32::from_le_bytes(*value))
            .collect())
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        Ok(native::expect("expert_order", |host| {
            Ok(host.expert_order(block))
        }))
    }
}

/// Starts [`all_to_all`] beside the forward, which goes on computing: the handle of the work in
/// flight, which [`wait`] takes.
pub fn start_all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<u32> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        handle(unsafe { imports::start_all_to_all(axis.code(), send.id, receive.id) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("start_all_to_all", |host| {
            host.start_all_to_all(axis, send.id, receive.id)
        })?
        .map_err(Error::new)
    }
}

/// Starts delivering rows `first..first + count` of this rank's `own` rows to every rank of
/// `axis`, and theirs here, in place in `gathered`: the handle of the work in flight.
pub fn start_gather_rows(
    axis: Axis,
    gathered: &mut Tensor,
    own: usize,
    (first, count): (usize, usize),
) -> Result<u32> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        handle(unsafe {
            imports::start_gather_rows(
                axis.code(),
                gathered.id,
                own as u64,
                first as u64,
                count as u64,
            )
        })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("start_gather_rows", |host| {
            host.start_gather_rows(axis, gathered.id, own as u64, (first as u64, count as u64))
        })?
        .map_err(Error::new)
    }
}

/// Orders the forward after the work `work` started along `axis`: what it received is readable
/// from here on.
pub fn wait(axis: Axis, work: u32) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::wait(axis.code(), work) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("wait", |host| host.wait(axis, work))?.map_err(Error::new)
    }
}

/// This rank's place in the group of the block that computes the pipeline component
/// `component` of `checkpoint` (its directory, such as `text_encoder`): a pipeline's components
/// are computed by blocks of their own, each split over its own ranks.
pub fn checkpoint_mesh(checkpoint: &Checkpoint, component: &str) -> Result<DeviceMesh> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `component` outlives the call; a non-negative result is the encoded mesh
        // handed over.
        let packed =
            unsafe { imports::checkpoint_mesh(checkpoint.id, component.as_ptr(), component.len()) };
        match u64::try_from(packed) {
            Ok(packed) => crate::abi::decode(&crate::abi::guest::take(packed)),
            Err(_) => Err(failure()),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("checkpoint_mesh", |host| {
            host.checkpoint_mesh(checkpoint.id, component)
        })?
        .map_err(Error::new)
    }
}

/// The extents of `tensor`'s axes.
pub fn tensor_shape(tensor: &Tensor) -> Vec<usize> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the base hands over a buffer of little-endian `u64` extents.
        let bytes = crate::abi::guest::take(unsafe { imports::tensor_shape(tensor.id) });

        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|extent| u64::from_le_bytes(*extent) as usize)
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("tensor_shape", |host| host.tensor_shape(tensor.id))
            .into_iter()
            .map(|extent| extent as usize)
            .collect()
    }
}

/// The element type of `tensor`.
pub fn tensor_dtype(tensor: &Tensor) -> DType {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        let code = unsafe { imports::tensor_dtype(tensor.id) };

        crate::abi::dtype_of(code).unwrap_or(DType::U8)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let code = native::expect("tensor_dtype", |host| host.tensor_dtype(tensor.id));
        crate::abi::dtype_of(code).unwrap_or(DType::U8)
    }
}

/// The extents as the boundary passes them.
#[cfg(target_arch = "wasm32")]
fn extents(shape: &[usize]) -> Vec<u64> {
    shape.iter().map(|&extent| extent as u64).collect()
}

/// A tensor of the step's workspace: its storage is the one the first kernel that writes it
/// makes.
pub fn tensor_temporary(shape: &[usize], dtype: DType) -> Tensor {
    #[cfg(target_arch = "wasm32")]
    {
        let shape = extents(shape);

        // SAFETY: the extents outlive the call.
        let id = unsafe {
            imports::tensor_temporary(shape.as_ptr(), shape.len(), crate::abi::dtype_code(dtype))
        };
        Tensor::from_handle(id)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let code = crate::abi::dtype_code(dtype);
        Tensor::from_handle(native::expect("tensor_temporary", |host| {
            host.tensor_temporary(&shape, code)
        }))
    }
}

/// A tensor that lives as long as the model.
pub fn tensor_new(shape: &[usize], dtype: DType) -> Tensor {
    #[cfg(target_arch = "wasm32")]
    {
        let shape = extents(shape);

        // SAFETY: the extents outlive the call.
        let id = unsafe {
            imports::tensor_new(shape.as_ptr(), shape.len(), crate::abi::dtype_code(dtype))
        };
        Tensor::from_handle(id)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let code = crate::abi::dtype_code(dtype);
        Tensor::from_handle(native::expect("tensor_new", |host| {
            host.tensor_new(&shape, code)
        }))
    }
}

/// A tensor on the host of `shape` and `dtype` holding `bytes`, its elements in order.
pub fn tensor_host(bytes: &[u8], shape: &[usize], dtype: DType) -> Result<Tensor> {
    #[cfg(target_arch = "wasm32")]
    {
        let shape = extents(shape);

        // SAFETY: the extents and the bytes outlive the call.
        let id = handle(unsafe {
            imports::tensor_host(
                shape.as_ptr(),
                shape.len(),
                crate::abi::dtype_code(dtype),
                bytes.as_ptr(),
                bytes.len(),
            )
        })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let code = crate::abi::dtype_code(dtype);
        let id = native::with("tensor_host", |host| host.tensor_host(&shape, code, bytes))?
            .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// Ends the package's hold of the tensor `id`.
pub fn tensor_release(id: u32) {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import of plain values; the base ignores a handle it lent.
    unsafe {
        imports::tensor_release(id)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        // A release outside a call of the base (a tensor the base itself built for a message)
        // has nothing to end.
        let _ = native::with("tensor_release", |host| host.tensor_release(id));
    }
}

/// `tensor` viewed with the extents `shape`, of as many elements.
pub fn tensor_reshape(tensor: &Tensor, shape: &[usize]) -> Result<Tensor> {
    #[cfg(target_arch = "wasm32")]
    {
        let shape = extents(shape);

        // SAFETY: the extents outlive the call.
        let id =
            handle(unsafe { imports::tensor_reshape(tensor.id, shape.as_ptr(), shape.len()) })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let shape: Vec<u64> = shape.iter().map(|&extent| extent as u64).collect();
        let id = native::with("tensor_reshape", |host| {
            host.tensor_reshape(tensor.id, &shape)
        })?
        .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// `len` entries of `tensor` along `axis` from `start`, viewed in place.
pub fn tensor_narrow(tensor: &Tensor, axis: usize, start: usize, len: usize) -> Result<Tensor> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        let id = handle(unsafe {
            imports::tensor_narrow(tensor.id, axis as u32, start as u64, len as u64)
        })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = native::with("tensor_narrow", |host| {
            host.tensor_narrow(tensor.id, axis as u32, start as u64, len as u64)
        })?
        .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// The entries of an argument list, as the imports `call` and `launch` read them
/// ([`crate::abi::ArgEntry`]), and their count.
pub(crate) fn entries(arguments: &mut [Arg<'_>]) -> (Vec<u8>, usize) {
    use crate::abi::ArgKind;
    #[cfg(target_arch = "wasm32")]
    use crate::abi::pack;

    let mut bytes = Vec::with_capacity(arguments.len() * crate::abi::ARG_ENTRY);
    for argument in arguments.iter_mut() {
        let (kind, value) = match argument {
            Arg::Read(tensor) => (ArgKind::Read, u64::from(tensor.id)),
            Arg::Write(tensor) => (ArgKind::Write, u64::from(tensor.id)),
            Arg::Float(value) => (ArgKind::Float, u64::from(value.to_bits())),
            Arg::Integer(value) => (ArgKind::Integer, *value as u64),
            // The base writes the new tensor's handle into the tensor's one field.
            Arg::Output(tensor) => (ArgKind::Output, (&raw mut tensor.id) as usize as u64),
            // A module's text is its pointer and length in its 32-bit memory, packed into the
            // entry's word; a built-in package's pointer takes the whole word, and its length
            // the entry's second field.
            #[cfg(target_arch = "wasm32")]
            Arg::Text(text) => (
                ArgKind::Text,
                pack(text.as_ptr() as usize as u32, text.len() as u32),
            ),
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => (ArgKind::Text, text.as_ptr() as usize as u64),
        };
        let second: u32 = match argument {
            #[cfg(not(target_arch = "wasm32"))]
            Arg::Text(text) => text.len() as u32,
            _ => 0,
        };
        bytes.extend_from_slice(&(kind as u32).to_le_bytes());
        bytes.extend_from_slice(&second.to_le_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    (bytes, arguments.len())
}

/// Calls the operator at `key`: a kernel registered in the module reads `typed`, the address of
/// the call's typed arguments; a kernel of the base reads `entries`, `count` of them
/// ([`entries`]).
pub fn call(key: &str, typed: usize, entries: &[u8], count: usize) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the key and the entries outlive the call, and `typed` stays valid through it.
        status(unsafe { imports::call(key.as_ptr(), key.len(), typed, entries.as_ptr(), count) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native_call(key, typed, entries, count)
    }
}

/// Compiles `source` with `constants` for the rank's device.
pub fn module(source: &Source, constants: &[Constant]) -> Result<Module> {
    #[cfg(target_arch = "wasm32")]
    {
        let message = crate::abi::encode(&(source, constants))?;

        // SAFETY: the message outlives the call.
        let id = handle(unsafe { imports::module(message.as_ptr(), message.len()) })?;
        Ok(Module { id })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (source, constants);
        Err(outside("module"))
    }
}

/// Launches `module` over `grid` with `arguments`.
pub fn launch(module: &Module, grid: Grid, arguments: &mut [Arg<'_>]) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        let (list, count) = entries(arguments);
        let grid = grid.blocks.map(|blocks| blocks as u64);

        // SAFETY: the grid and the list outlive the call.
        status(unsafe { imports::launch(module.id, grid.as_ptr(), list.as_ptr(), count) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (module, grid, arguments);
        Err(outside("launch"))
    }
}

/// Copies `from` into `to`.
pub fn copy(to: &mut Tensor, from: &Tensor) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::copy(to.id, from.id) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("copy", |host| host.copy(to.id, from.id))?.map_err(Error::new)
    }
}

/// Sums `tensor` over the ranks of `axis`, in place.
pub fn all_reduce(axis: Axis, tensor: &mut Tensor) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::all_reduce(axis.code(), tensor.id) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("all_reduce", |host| host.all_reduce(axis, tensor.id))?.map_err(Error::new)
    }
}

/// Gathers the `send` of every rank of `axis` into `receive`, in rank order.
pub fn all_gather(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::all_gather(axis.code(), send.id, receive.id) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("all_gather", |host| {
            host.all_gather(axis, send.id, receive.id)
        })?
        .map_err(Error::new)
    }
}

/// Exchanges the equal blocks of `send` with every rank of `axis` into `receive`.
pub fn all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::all_to_all(axis.code(), send.id, receive.id) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("all_to_all", |host| {
            host.all_to_all(axis, send.id, receive.id)
        })?
        .map_err(Error::new)
    }
}

/// Rank `root`'s `tensor` on every rank of `axis`: `tensor` itself on `root`, a tensor of its own
/// on every other rank.
pub fn broadcast(axis: Axis, tensor: &Tensor, root: usize) -> Result<Tensor> {
    let root = u32::try_from(root).map_err(|_| Error::new(format!("no rank {root}")))?;

    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        let id = handle(unsafe { imports::broadcast(axis.code(), tensor.id, root) })?;
        Ok(Tensor::from_handle(id))
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = native::with("broadcast", |host| host.broadcast(axis, tensor.id, root))?
            .map_err(Error::new)?;
        Ok(Tensor::from_handle(id))
    }
}

/// Runs the function `call` names on the batch `batch`, now.
pub fn execute(call: &Call, batch: u32) -> Result<()> {
    let message = crate::abi::encode(call)?;

    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the message outlives the call.
        status(unsafe { imports::execute(message.as_ptr(), message.len(), batch) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("execute", |host| host.execute(&message, batch))?.map_err(Error::new)
    }
}

/// Runs the function at the shape of `bucket` once on every rank and records it as a graph.
pub fn capture(bucket: &Bucket) -> Result<Graph> {
    let message = crate::abi::encode(bucket)?;

    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: the message outlives the call.
        let id = handle(unsafe { imports::capture(message.as_ptr(), message.len()) })?;
        Ok(Graph { id })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let id = native::with("capture", |host| host.capture(&message))?.map_err(Error::new)?;
        Ok(Graph { id })
    }
}

/// Replays `graph` on the batch `batch`.
pub fn replay(graph: &Graph, batch: u32) -> Result<()> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values.
        status(unsafe { imports::replay(graph.id, batch) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::with("replay", |host| host.replay(graph.id, batch))?.map_err(Error::new)
    }
}

/// The fields of a request record a package reads, by their index at the boundary.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum RequestField {
    Priority = 0,
    ArrivedAt = 1,
    EmittedAt = 2,
    Generated = 3,
    Pending = 4,
    Prompt = 5,
    AdmittedAt = 6,
}

/// The field `field` of the request record of `request`.
pub(crate) fn request_field(request: &Request, field: RequestField) -> u64 {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import of plain values.
    unsafe {
        imports::request_field(request.id().0, field as u32)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("request_field", |host| {
            Ok(host.request_field(request.id().0, field as u32))
        })
    }
}

/// The output `name` of the request's last step.
pub fn request_output(request: &Request, name: &str) -> Vec<f32> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `name` outlives the call; the base hands over a buffer of `f32`s.
        let bytes = crate::abi::guest::take(unsafe {
            imports::request_output(request.id().0, name.as_ptr(), name.len())
        });

        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("request_output", |host| {
            Ok(host.request_output(request.id().0, name))
        })
    }
}

/// The extra field `name` the handler stored with the request.
pub fn request_extra(request: &Request, name: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `name` outlives the call; a non-negative result is a buffer passed on.
        let packed = unsafe { imports::request_extra(request.id().0, name.as_ptr(), name.len()) };
        let packed = u64::try_from(packed).ok()?;

        String::from_utf8(crate::abi::guest::take(packed)).ok()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("request_extra", |host| {
            Ok(host.request_extra(request.id().0, name))
        })
    }
}

/// What the base serves a video model with, as JSON; empty for any other model.
pub fn capabilities() -> Vec<u8> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import with no arguments; it hands over the document's bytes.
        crate::abi::guest::take(unsafe { imports::capabilities() })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("capabilities", |host| Ok(host.capabilities()))
    }
}

/// The base's clock now: nanoseconds since the UNIX epoch.
pub fn now() -> u64 {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import with no arguments.
    unsafe {
        imports::now()
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("now", |host| Ok(host.now()))
    }
}

/// The names a request may name the served model by, the served model name first.
pub fn models() -> Vec<String> {
    #[cfg(target_arch = "wasm32")]
    let bytes = {
        // SAFETY: an import with no arguments; it hands over the names' message.
        crate::abi::guest::take(unsafe { imports::models() })
    };

    #[cfg(not(target_arch = "wasm32"))]
    let bytes = {
        let names = native::expect("models", |host| Ok(host.models()));
        match crate::abi::encode(&names) {
            Ok(bytes) => bytes,
            Err(error) => panic!("the base's model names: {error}"),
        }
    };

    match crate::abi::decode(&bytes) {
        Ok(names) => names,
        Err(error) => panic!("the base's model names: {error}"),
    }
}

/// The options that serve.
pub fn queue_options(queue: &Queue) -> Options {
    let _ = queue;

    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import with no arguments; it hands over the options' message.
        let bytes = crate::abi::guest::take(unsafe { imports::queue_options() });

        match crate::abi::decode(&bytes) {
            Ok(options) => options,
            Err(error) => panic!("the base's options: {error}"),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        let bytes = native::expect("queue_options", |host| Ok(host.queue_options()));
        match crate::abi::decode(&bytes) {
            Ok(options) => options,
            Err(error) => panic!("the base's options: {error}"),
        }
    }
}

/// How many of the positions `request` reads next `group` already holds.
pub fn group_hit(group: &Group, request: &Request) -> u32 {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import of plain values.
    unsafe {
        imports::group_hit(group.id() as u32, request.id().0)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("group_hit", |host| {
            Ok(host.group_hit(group.id() as u32, request.id().0))
        })
    }
}

/// The time series named `name`.
pub fn series(name: &str) -> Series {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: `name` outlives the call.
        let id = unsafe { imports::series(name.as_ptr(), name.len()) };
        Series { id }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        Series {
            id: native::expect("series", |host| Ok(host.series(name))),
        }
    }
}

/// The `quantile` of the values `series` recorded in its last `window`.
pub fn series_quantile(series: &Series, window: Duration, quantile: f64) -> f64 {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import of plain values.
    unsafe {
        imports::series_quantile(series.id, window.as_nanos() as u64, quantile)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("series_quantile", |host| {
            Ok(host.series_quantile(series.id, window.as_nanos() as u64, quantile))
        })
    }
}

/// The increase per second of the counter `series` over its last `window`.
pub fn series_rate(series: &Series, window: Duration) -> f64 {
    #[cfg(target_arch = "wasm32")]
    // SAFETY: an import of plain values.
    unsafe {
        imports::series_rate(series.id, window.as_nanos() as u64)
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("series_rate", |host| {
            Ok(host.series_rate(series.id, window.as_nanos() as u64))
        })
    }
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
    #[cfg(target_arch = "wasm32")]
    {
        let Ok(message) = crate::abi::encode(&(name, labels)) else {
            return;
        };

        // SAFETY: the message outlives the call.
        unsafe { imports::metric(kind as u32, message.as_ptr(), message.len(), value) }
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Ok(message) = crate::abi::encode(&(name, labels)) {
            native::expect("metric", |host| {
                host.metric(kind as u32, &message, value);
                Ok(())
            });
        }
    }
}

/// The fields of a span a probe reads, by their index at the boundary.
#[derive(Clone, Copy, Debug)]
#[repr(u32)]
pub(crate) enum SpanField {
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
    /// The batch's message (`crate::schedule::Batch`).
    Batch = 6,
    /// The most likely tokens at each position, `Vec<Vec<u32>>`'s message.
    Candidates = 7,
}

/// The bytes of the field `field` of the span `span`.
pub(crate) fn span_field(span: &Span, field: SpanField) -> Vec<u8> {
    #[cfg(target_arch = "wasm32")]
    {
        // SAFETY: an import of plain values; it hands over a buffer.
        crate::abi::guest::take(unsafe { imports::span_field(span.id, field as u32) })
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        native::expect("span_field", |host| {
            Ok(host.span_field(span.id, field as u32))
        })
    }
}

/// The function a span closed, from its message.
pub(crate) fn span_function(span: &Span) -> Function {
    match crate::abi::decode(&span_field(span, SpanField::Function)) {
        Ok(function) => function,
        Err(error) => panic!("the base's span: {error}"),
    }
}

/// An instant of the base's clock as the boundary passes it.
pub(crate) fn instant(nanos: u64) -> Instant {
    Instant(nanos)
}
