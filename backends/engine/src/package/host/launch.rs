//! CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
//! `RequestStore`), update-comparison hooks, and runtime-backed step operations for [`TensorHost`].
//!
//! Contract between Wasm `Kernel` operators and native core step operations:
//! - Operator resolution (`uniserve::call`) always resolves through registered WebAssembly `Kernel`
//!   implementations (`uniserve-builtins` or the deployment module). Pure compute kernels compile
//!   and launch device modules directly via `Device::compile_module` and `Module::launch`.
//! - The step's tensors that live outside Wasm linear memory (contexts' fields and pages, live
//!   rows, expert load, the sampling record, token history) are lent by the `Device` and `Tensor`
//!   methods that name them; `Device::step_tensors` computes the products of encoded projection
//!   weights.
//! - Every tensor handle read or written through `Device`, `Tensor`, or `Module` is
//!   verified through `uniserve_core::Handles::borrow` (enforcing handle existence, interface
//!   identity, read/write access rights, and non-aliasing) before native execution runs.

use std::sync::{Arc, Mutex};

use nn::TokenBatch;
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, ObjectEntry, Objects,
    OperatorBackend, check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply,
    reply, tensor_extra_borrows,
};
use service::lock;
use tensor::{DType, Device, Shape, Tensor};
use uniserve::checkpoint::Layout;
use uniserve::interface::Interface;
use uniserve::mesh::{Axis, DeviceMesh, Split};
use uniserve::objects::{
    CheckpointObject, DeviceObject, GraphObject, ModuleObject, RequestStoreObject, TensorObject,
};

use super::files::{holds, host_tensor, read_bytes_of};
use super::{
    FIELD, Overwritten, PAGES, PlaneSnapshot, Share, Slot, StepArgs, StoredRead, TensorHost,
    adopt_slot, check_step_tensors_borrows, code, contiguous_strides, derive_slot, dtype,
    is_cuda_device, lend_slot, rebind_slot, record_field, slot_ref, step_tensors_extra_borrows,
};
use crate::memory::context;

fn axis_of(code: u32) -> Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no mesh axis has the code {code}"))
}

fn live_tokens<'a>(batch: &'a TokenBatch, mesh: &DeviceMesh) -> Option<&'a Tensor> {
    match mesh.sequence.parts {
        1 => batch.live_tokens.as_ref(),
        _ => None,
    }
}

fn state_elements(
    overwritten: &[Overwritten],
    present: u32,
    _layer: u64,
    field: &str,
) -> Result<usize, String> {
    overwritten
        .iter()
        .find(|context| context.present == present)
        .and_then(|context| {
            let index = context.fields.iter().position(|name| *name == field)?;
            context.elements.get(index).copied()
        })
        .ok_or_else(|| format!("tensor {present} is the half of no context keeping `{field}`"))
}

/// The blocks a lent u32 block column names, read on the host: each block once, `u32::MAX` (no
/// block) and any block past the view's frames left out.
fn named_blocks(column: &Tensor, frames: u64) -> Result<Vec<u32>, String> {
    let mut blocks = column
        .to_device(&Device::Cpu)
        .and_then(|column| column.to_vec1::<u32>())
        .map_err(|error| format!("reading the blocks: {error}"))?;
    blocks.retain(|&block| u64::from(block) < frames);
    blocks.sort_unstable();
    blocks.dedup();
    Ok(blocks)
}

/// The device copies between the state of each of `blocks` in `view`, a field's `[frames,
/// frame_elements]` view, `elements` wide, and row `i` of `snapshot`, `[blocks.len(), elements]`
/// contiguous: from the view into the snapshot when `keep`, back otherwise. Plain device copies,
/// so keeping and restoring states needs no compiled module and no host upload.
fn block_copies(
    view: &Tensor,
    blocks: &[u32],
    snapshot: &Tensor,
    keep: bool,
) -> Result<platform::CopyBatch, String> {
    let field = ops::operand(view).map_err(|error| error.to_string())?;
    let rows = ops::operand(snapshot).map_err(|error| error.to_string())?;
    let element = view
        .dtype()
        .size_in_bytes()
        .ok_or_else(|| "a state of no whole-byte elements".to_owned())? as u64;
    let elements = snapshot.dims().get(1).copied().unwrap_or(0) as u64;
    let stride = field.stride(0);
    let mut copies = platform::CopyBatch::new(platform::SourceOrder::Stream);
    for (row, &block) in blocks.iter().enumerate() {
        let state = field.ptr.address() + u64::from(block) * stride * element;
        let kept = rows.ptr.address() + row as u64 * elements * element;
        let (destination, source) = if keep { (kept, state) } else { (state, kept) };
        copies.push(destination, source, (elements * element) as usize);
    }
    Ok(copies)
}

/// Keeps the states of `blocks` of `view`, each `elements` wide, on `stream`.
fn block_snapshot(
    view: &Tensor,
    blocks: &[u32],
    elements: usize,
    stream: &platform::Stream,
) -> Result<Tensor, String> {
    let snapshot =
        ops::empty((blocks.len(), elements), view.dtype()).map_err(|error| error.to_string())?;
    let copies = block_copies(view, blocks, &snapshot, true)?;
    if !copies.is_empty() {
        // SAFETY: every source is one state of the field's view and every destination a row of
        // the snapshot allocated above, disjoint from one another, read and written in stream
        // order behind the forward's work on `stream`.
        unsafe { copies.submit(stream) }.map_err(|error| error.to_string())?;
    }
    Ok(snapshot)
}

/// Writes `snapshot`, which [`block_snapshot`] kept of `blocks`, back into `view` on `stream`.
fn block_scatter(
    view: &Tensor,
    blocks: &[u32],
    snapshot: &Tensor,
    stream: &platform::Stream,
) -> Result<(), String> {
    let copies = block_copies(view, blocks, snapshot, false)?;
    if !copies.is_empty() {
        // SAFETY: `blocks` holds each block once, so the destinations are disjoint states of the
        // field's view; the sources are the snapshot's rows, written before in stream order.
        unsafe { copies.submit(stream) }.map_err(|error| error.to_string())?;
    }
    Ok(())
}

fn active_plane_slots(
    slots: &Tensor,
    ratio: usize,
    total_rows: usize,
    stream: &platform::Stream,
) -> Result<Vec<usize>, String> {
    let count = slots.elem_count();
    if count == 0 {
        return Ok(Vec::new());
    }
    let raw: Vec<u32> = if !matches!(slots.device(), Device::Cpu) {
        let operand = ops::operand(slots).map_err(|error| error.to_string())?;
        let mut host = vec![0_u32; count];
        // SAFETY: `host` holds `count` u32 values and the event synchronize below completes before read.
        unsafe {
            platform::memcpy_async(
                host.as_mut_ptr() as u64,
                operand.ptr.address(),
                count * std::mem::size_of::<u32>(),
                stream,
            )
            .map_err(|error| error.to_string())?;
        }
        let copied = platform::Event::new(platform::EventFlags::default());
        copied.record(stream).map_err(|error| error.to_string())?;
        copied.synchronize().map_err(|error| error.to_string())?;
        host
    } else {
        slots
            .to_vec1::<u32>()
            .map_err(|error| format!("reading index_keys slots: {error}"))?
    };

    let step = ratio.max(1);
    let mut unique: Vec<usize> = raw
        .into_iter()
        .filter(|&slot| slot != nn::NO_SLOT && (slot as i32) >= 0)
        .map(|slot| (slot as usize) / step)
        .filter(|&row| row < total_rows)
        .collect();
    unique.sort_unstable();
    unique.dedup();
    Ok(unique)
}

fn gather_plane_rows(
    plane: &Tensor,
    slots: &[usize],
    row_elems: usize,
    stream: &platform::Stream,
) -> Result<Tensor, String> {
    let snapshot = ops::empty(Shape::from(vec![slots.len(), row_elems]), plane.dtype())
        .map_err(|error| error.to_string())?;
    if slots.is_empty() || row_elems == 0 {
        return Ok(snapshot);
    }
    let width = ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?
        as usize;
    let row_bytes = row_elems * width;
    let src = ops::operand(plane)
        .map_err(|error| error.to_string())?
        .ptr
        .address();
    let dst = ops::operand(&snapshot)
        .map_err(|error| error.to_string())?
        .ptr
        .address();
    for (i, &slot) in slots.iter().enumerate() {
        // SAFETY: `slot < total_rows` was verified by `active_plane_slots`.
        unsafe {
            platform::memcpy_async(
                dst + (i * row_bytes) as u64,
                src + (slot * row_bytes) as u64,
                row_bytes,
                stream,
            )
            .map_err(|error| error.to_string())?;
        }
    }
    Ok(snapshot)
}

fn scatter_plane_rows(
    plane: &Tensor,
    slots: &[usize],
    snapshot: &Tensor,
    row_elems: usize,
    stream: &platform::Stream,
) -> Result<(), String> {
    if slots.is_empty() || row_elems == 0 {
        return Ok(());
    }
    let width = ops::abi::bytes(plane.dtype())
        .ok_or_else(|| format!("plane dtype {:?} has no whole-byte width", plane.dtype()))?
        as usize;
    let row_bytes = row_elems * width;
    let dst = ops::operand(plane)
        .map_err(|error| error.to_string())?
        .ptr
        .address();
    let src = ops::operand(snapshot)
        .map_err(|error| error.to_string())?
        .ptr
        .address();
    for (i, &slot) in slots.iter().enumerate() {
        // SAFETY: `slot < total_rows` and `snapshot` holds `slots.len()` contiguous rows.
        unsafe {
            platform::memcpy_async(
                dst + (slot * row_bytes) as u64,
                src + (i * row_bytes) as u64,
                row_bytes,
                stream,
            )
            .map_err(|error| error.to_string())?;
        }
    }
    Ok(())
}

/// Byte-reinterpreting view of `tensor` as element type `target`.
fn view_as_dtype(tensor: &Tensor, target: DType) -> Result<Tensor, String> {
    if tensor.dtype() == target {
        return Ok(tensor.clone());
    }
    let from_bytes = tensor
        .dtype()
        .size_in_bytes()
        .ok_or_else(|| format!("{:?} has no whole-byte size", tensor.dtype()))?;
    let to_bytes = target
        .size_in_bytes()
        .ok_or_else(|| format!("{target:?} has no whole-byte size"))?;
    let mut dims = tensor.dims().to_vec();
    let last = dims
        .last_mut()
        .ok_or_else(|| "view_as requires at least one axis".to_owned())?;
    if !(*last * from_bytes).is_multiple_of(to_bytes) {
        return Err(format!(
            "last axis {} of {:?} ({from_bytes}B) does not divide {target:?} ({to_bytes}B)",
            *last,
            tensor.dtype()
        ));
    }
    *last = (*last * from_bytes) / to_bytes;
    if matches!(tensor.device(), Device::Cpu) {
        let bytes = read_bytes_of(tensor)?;
        return host_tensor(&dims, target, &bytes);
    }
    let operand = ops::operand(tensor).map_err(|error| error.to_string())?;
    ops::retained(
        operand.ptr.address(),
        dims.as_slice(),
        target,
        tensor.device(),
    )
    .map_err(|error| error.to_string())
}

impl TensorHost {
    /// Registers CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`,
    /// `Graph`, `RequestStore`), profiler/comparison hooks, and probe brackets into [`Objects`].
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>, Handle) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = Objects::new();
        objects.register_backend(CheckpointBackend(Arc::clone(&host)));
        let checkpoint =
            objects.adopt_payload(<dyn CheckpointObject as Interface>::NAME, (), Access::Read);
        objects.register_backend(TensorBackend(Arc::clone(&host)));
        objects.register_backend_service(DeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ModuleBackend(Arc::clone(&host)));
        objects.register_backend(GraphBackend);
        objects.register_service::<dyn RequestStoreObject>(
            Box::new(RequestStoreService(Arc::clone(&host))),
            Access::Read,
        );
        objects.set_operators(TensorOperators(Arc::clone(&host)));
        let probe_host = Arc::clone(&host);
        objects.set_probe(move |function, exit| {
            lock(&probe_host).bracket(function, exit);
        });
        (objects, host, checkpoint)
    }

    fn bracket(&mut self, function: u32, exit: bool) {
        if !exit {
            let Some(name) = self.bracketed.get(function as usize) else {
                return;
            };
            match ops::profiler::enter(name) {
                Ok(Some(entered)) => self.entered.push((function, entered)),
                Ok(None) => {}
                Err(error) => tracing::warn!(function = %name, %error, "a probe point failed"),
            }
            return;
        }
        let Some(position) = self
            .entered
            .iter()
            .rposition(|(entered, _)| *entered == function)
        else {
            return;
        };
        let (_, entered) = self.entered.remove(position);
        if let Err(error) = entered.exit() {
            tracing::warn!(%error, "a probe point failed");
        }
    }

    fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    fn checkpoint_format(&self) -> String {
        self.files.load_format().to_owned()
    }

    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        if self.files.load_format() == "dummy" {
            return Ok(false);
        }
        if let Some(holds) = self.holds.get(name) {
            return Ok(*holds);
        }
        let held = holds(self.loader()?.checkpoint(), name);
        self.holds.insert(name.to_owned(), held);
        Ok(held)
    }

    /// The tensor `name`, whole or the part `split` of axis `axis`, read in element type `dtype`
    /// (a floating tensor stored in another floating type converted as it is read) and laid out
    /// as `layout` states: the weight's one copy in the weight store, which every rank, start and
    /// model generation reading the same entries maps.
    pub(super) fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        (axis, split): (u32, Split),
        dtype: DType,
        layout: uniserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err(format!(
                "load_format = \"dummy\" does not read checkpoint weight `{name}`"
            ));
        }
        let share = match split.parts {
            1 => Share::Whole,
            _ => Share::Split { axis, split },
        };
        if let Some(projection) = self.projection(name, share, None)? {
            let projection = match projection.dtype == dtype {
                true => projection,
                false => projection.with_dtype(dtype),
            };
            return Ok(adopt_slot(
                handles,
                Slot::Projection(projection),
                Access::Read,
            ));
        }
        let read = match split.parts {
            1 => StoredRead::Whole(name.to_owned()),
            _ => StoredRead::Shard(name.to_owned(), axis, split),
        };
        self.adopt_read(handles, read, (None, dtype), layout)
    }

    /// Adopts the weight `read` names, read converted to `dtype` when both it and its stored type
    /// are floating, viewed with the extents `shape` when given, in `layout`.
    fn adopt_read(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        read: StoredRead,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: uniserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        let tensor = self.load_read(&read, (shape, dtype), layout)?;
        Ok(adopt_slot(handles, Slot::Bound(tensor), Access::Read))
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[uniserve::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: uniserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        if let [(name, selection)] = parts
            && let [(0, runs)] = selection.as_slice()
            && let [(first, count)] = runs.as_slice()
            && let Some(projection) = self.projection(
                name,
                Share::Rows {
                    first: *first as usize,
                    count: *count as usize,
                },
                None,
            )?
        {
            let projection = match projection.dtype == dtype {
                true => projection,
                false => projection.with_dtype(dtype),
            };
            return Ok(adopt_slot(
                handles,
                Slot::Projection(projection),
                Access::Read,
            ));
        }
        self.adopt_read(
            handles,
            StoredRead::Select(parts.to_vec()),
            (Some(shape), dtype),
            layout,
        )
    }

    fn checkpoint_mesh(&self, component: &str) -> Result<DeviceMesh, String> {
        if let Some(components) = &self.components {
            return components.get(component).copied().ok_or_else(|| {
                format!("this rank computes with no `{component}` of the checkpoint")
            });
        }
        match self.files.holds(component) {
            true => Ok(DeviceMesh::WHOLE),
            false => Err(format!("the checkpoint has no component `{component}`")),
        }
    }

    /// The experts routed block `block`'s slots hold, in slot order: the deployment's expert
    /// order of the block, none for the checkpoint's own.
    fn routed(&self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    /// The step's live row count, lent read-only: unbound outside a forward's step and for a
    /// rank whose rows are a sequence split's.
    fn live_rows(&mut self, handles: &mut Handles<ObjectEntry>) -> u32 {
        let live = self
            .batch
            .and_then(|batch| {
                // SAFETY: set by `lend_step` for the step in progress.
                live_tokens(unsafe { &*batch }, &self.mesh)
            })
            .cloned();
        match live {
            Some(live) => lend_slot(handles, Slot::Bound(live), Access::Read),
            None => 0,
        }
    }

    /// The step's token history, lent read-only: the history the model's trace declared, which
    /// every step of a model that declares one lends.
    fn token_history(&mut self, handles: &mut Handles<ObjectEntry>) -> Result<u32, String> {
        let history = self
            .step()?
            .token_history
            .clone()
            .ok_or_else(|| "the step lends no token history".to_owned())?;
        Ok(lend_slot(handles, Slot::Bound(history), Access::Read))
    }

    /// The expert load counters of routed block `block` the forward's context lends, writable;
    /// 0 where it counts none.
    fn expert_load(&mut self, handles: &mut Handles<ObjectEntry>, block: &str) -> u32 {
        match ops::moe::layer_load(block) {
            Some(load) => lend_slot(handles, Slot::Bound(load), Access::Write),
            None => 0,
        }
    }

    fn tensor_shape(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u64>, String> {
        let shape = match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => tensor.dims().to_vec(),
            Some(Slot::Declared { shape, .. }) => shape.clone(),
            Some(Slot::Projection(projection)) => projection.shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u32, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => code(tensor.dtype()),
            Some(Slot::Declared { dtype, .. }) => code(*dtype),
            Some(Slot::Projection(projection)) => code(projection.dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    fn tensor_strides(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u64>, String> {
        let strides = match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => tensor.stride().to_vec(),
            Some(Slot::Declared { shape, .. }) => contiguous_strides(shape),
            Some(Slot::Projection(projection)) => contiguous_strides(&projection.shape),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(strides.into_iter().map(|s| s as u64).collect())
    }

    fn tensor_offset(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u64, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => Ok(tensor.layout().start_offset() as u64),
            Some(Slot::Declared { .. } | Slot::Projection(_)) => Ok(0),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    pub(super) fn tensor_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element: u32,
    ) -> Result<u32, String> {
        if self.opening {
            let seq = self.open_tensors;
            self.open_tensors += 1;
            let key = format!("open_tensor_{seq}");
            if let Some(cached) = self.opened.get(&key).cloned() {
                return Ok(adopt_slot(handles, Slot::Bound(cached), Access::Write));
            }
            let handle = adopt_slot(
                handles,
                Slot::Declared {
                    shape: shape.iter().map(|extent| *extent as usize).collect(),
                    dtype: dtype(element)?,
                },
                Access::Write,
            );
            self.open_tensor_handles.insert(handle, key);
            return Ok(handle);
        }
        Ok(adopt_slot(
            handles,
            Slot::Declared {
                shape: shape.iter().map(|extent| *extent as usize).collect(),
                dtype: dtype(element)?,
            },
            Access::Write,
        ))
    }

    fn tensor_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element: u32,
        bytes: &[u8],
    ) -> Result<u32, String> {
        if self.opening {
            let seq = self.open_tensors;
            self.open_tensors += 1;
            let key = format!("open_tensor_{seq}");
            if let Some(cached) = self.opened.get(&key).cloned() {
                return Ok(adopt_slot(handles, Slot::Bound(cached), Access::Write));
            }
            let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
            let made = host_tensor(&shape, dtype(element)?, bytes)?;
            self.opened.insert(key, made.clone());
            return Ok(adopt_slot(handles, Slot::Bound(made), Access::Write));
        }
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let made = host_tensor(&shape, dtype(element)?, bytes)?;
        Ok(adopt_slot(handles, Slot::Bound(made), Access::Write))
    }

    pub(super) fn tensor_reshape(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let viewed = self
            .storage_or_read(handles, tensor)?
            .reshape(Shape::from(shape))
            .map_err(|error| format!("reshaping tensor {tensor}: {error}"))?;
        let handle = derive_slot(handles, tensor, Slot::Bound(viewed))?;
        if let Some(plane) = self.index_planes.get(&tensor).cloned() {
            self.index_planes.insert(handle, plane);
        }
        Ok(handle)
    }

    fn tensor_narrow(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let viewed = self
            .storage_or_read(handles, tensor)?
            .narrow(axis as usize, start as usize, len as usize)
            .map_err(|error| format!("narrowing tensor {tensor}: {error}"))?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    fn tensor_transpose(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        first: u32,
        second: u32,
    ) -> Result<u32, String> {
        let viewed = self
            .storage_or_read(handles, tensor)?
            .transpose(first as usize, second as usize)
            .map_err(|error| format!("transposing tensor {tensor}: {error}"))?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    fn tensor_permute(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        dims: &[u32],
    ) -> Result<u32, String> {
        let dims: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
        let viewed = self
            .storage_or_read(handles, tensor)?
            .permute(dims)
            .map_err(|error| format!("permuting tensor {tensor}: {error}"))?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    fn tensor_broadcast_as(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        let viewed = self
            .storage_or_read(handles, tensor)?
            .broadcast_as(Shape::from(shape))
            .map_err(|error| format!("broadcasting tensor {tensor}: {error}"))?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    fn tensor_view_as(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        element: u32,
    ) -> Result<u32, String> {
        let base = self.storage_or_read(handles, tensor)?;
        let viewed = view_as_dtype(&base, dtype(element)?)?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    fn tensor_read_bytes(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u8>, String> {
        let bound = self.resolve_tensor(handles, tensor)?;
        read_bytes_of(&bound)
    }

    /// Returns a bound `Tensor` for `handle`, materializing a `Declared` writable slot on
    /// demand.
    fn storage_or_read(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if matches!(slot_ref(handles, handle), Some(Slot::Declared { .. })) {
            return self.storage(handles, handle);
        }
        self.resolve_tensor(handles, handle)
    }

    fn copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        let src = self.resolve_tensor(handles, from)?;
        if let Some((present, kept)) = &mut self.rows
            && *present == to
        {
            *kept = Some(from);
            return Ok(());
        }
        // During trap-recovery reload (`self.opening && self.loader.is_none()`), a cached
        // device tensor returned by `tensor_temporary` already holds the initialized bytes from
        // the original `open`; avoid overwriting it (especially when recovery runs inside a meta
        // examine context).
        if self.opening
            && self.loader.is_none()
            && let Some(Slot::Bound(dst)) = slot_ref(handles, to)
            && is_cuda_device(dst.device())
        {
            return Ok(());
        }
        // Materializing or copying into a freshly declared tensor binds directly onto device.
        if let Some(Slot::Declared {
            dtype: target_dt, ..
        }) = slot_ref(handles, to)
        {
            let target_dt = *target_dt;
            let moved = if matches!(src.device(), Device::Cpu) {
                if let Ok(loader) = self.loader() {
                    let typed = if src.dtype() == target_dt {
                        src.clone()
                    } else {
                        src.to_dtype(target_dt)
                            .map_err(|error| format!("copy to dtype: {error}"))?
                    };
                    let bytes = read_bytes_of(&typed)?;
                    loader
                        .constant(
                            &format!("open.const.{to}"),
                            target_dt,
                            typed.shape(),
                            &bytes,
                            "package::open",
                        )
                        .map_err(|error| format!("publish constant: {error}"))?
                } else {
                    let device = match ops::compute::device() {
                        Ok(Some(id)) => ops::cuda(id.0 as usize),
                        Ok(None) => ops::meta(),
                        Err(_) => Device::Cpu,
                    };
                    src.to_device(&device)
                        .and_then(|t| {
                            if t.dtype() == target_dt {
                                Ok(t)
                            } else {
                                t.to_dtype(target_dt)
                            }
                        })
                        .map_err(|error| format!("copy to device: {error}"))?
                }
            } else {
                src.contiguous().map_err(|error| format!("copy: {error}"))?
            };
            return self.bind(handles, to, moved);
        }
        let dst = self.storage(handles, to)?;
        if matches!(dst.device(), Device::Cpu) || matches!(src.device(), Device::Cpu) {
            let moved = src
                .to_device(dst.device())
                .map_err(|error| format!("copy to device: {error}"))?;
            return self.bind(handles, to, moved);
        }
        let dst_op = ops::operand(&dst).map_err(|error| error.to_string())?;
        let src_op = ops::operand(&src).map_err(|error| error.to_string())?;
        ops::call::<ops::copy_strided::CopyStrided>(ops::copy_strided::Args {
            source: src_op,
            destination: dst_op,
        })
        .map_err(|error| format!("copy_strided: {error}"))
    }

    /// Lends field `name` of layer `layer` of the overwritten context whose present half is
    /// `present` for the step in progress: the requests' span offsets, lengths, blocks,
    /// checkpoints and checkpoint blocks, the field's view of the pool (written in place), in a
    /// step that keeps a state after each token the block after each token (handle zero
    /// otherwise), and the tokens each request advances by; with the positions one page of the
    /// context holds and the step's span ([`TokenBatch::span`]).
    ///
    /// While a paired forward compares a generation's kernels, the states of every block the
    /// kernel may write are kept first, so the comparison can put them back.
    fn context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (batch, view) = self.recurrent(present, layer, name)?;
        let (Some(offsets), Some(lengths), Some(blocks), Some(checkpoints), Some(kept)) = (
            &batch.state_offsets,
            &batch.state_lens,
            &batch.state_blocks,
            &batch.checkpoints,
            &batch.checkpoint_blocks,
        ) else {
            return Err(format!(
                "field `{name}`: the step states no state of its requests"
            ));
        };
        let page = u64::from(batch.page_size);
        let span = batch.span() as u64;
        let queries = batch.queries.clone();
        let token_blocks = batch.token_blocks.clone();
        let lent = [offsets, lengths, blocks, checkpoints, kept, view].map(Tensor::clone);

        // While a paired forward compares a generation's kernels, the states of every block
        // the kernel may write (each request's block, its checkpoint's, and in a verification
        // the block after each token) are kept first, on the device from the lent columns, so
        // the comparison puts them back before the other side runs.
        if !self.lent.is_empty() {
            let elements = state_elements(&self.overwritten, present, layer, name)?;
            let frames = lent[5].dims().first().copied().unwrap_or(0) as u64;
            let mut held = Vec::new();
            for column in [Some(&lent[2]), Some(&lent[4]), token_blocks.as_ref()]
                .into_iter()
                .flatten()
            {
                held.extend(
                    named_blocks(column, frames)
                        .map_err(|error| format!("field `{name}`: {error}"))?,
                );
            }
            held.sort_unstable();
            held.dedup();
            let stream = ops::comparison::current()
                .map(|(_, stream)| stream)
                .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
            let snapshot = block_snapshot(&lent[5], &held, elements, &stream)
                .map_err(|error| format!("field `{name}`: keeping the states: {error}"))?;
            self.saved.push((lent[5].clone(), held, snapshot));
        }

        let [offsets, lengths, blocks, checkpoints, kept, view] = lent;
        let tensors = [
            Some(offsets),
            Some(lengths),
            Some(blocks),
            Some(checkpoints),
            Some(kept),
            Some(view),
            token_blocks,
            Some(queries),
        ];
        let lent = FIELD.lend(tensors, |tensor, access| {
            lend_slot(handles, Slot::Bound(tensor), access)
        });
        Ok((lent, vec![page, span]))
    }

    /// Lends field `name` of layer `layer` of the appended context whose present half is
    /// `present` for the step in progress (`uniserve::context::Pages`): the layer's entries of the
    /// field over the pool's blocks (written in place), each block's scale when the pool keeps
    /// the field in E4M3 and its written flag when the pool publishes it by block (handle zero
    /// otherwise), the rows' block tables, lengths, span offsets and query counts, the slot each
    /// token writes and the kernel workspace; with the positions one block holds and the step's
    /// span.
    ///
    /// The field is the one the model declared under `name`: the pool keeps a context's first two
    /// fields as its two planes and a third as its index keys (`memory::context::PageField`).
    /// While a paired forward compares a generation's kernels, the rows of the index keys the
    /// step's tokens may write are kept first, so the comparison can put them back.
    fn context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (batch, pages) = self.pages(present)?;
        let field = self
            .page_fields
            .iter()
            .position(|field| field == name)
            .and_then(context::PageField::of)
            .ok_or_else(|| format!("the appended context keeps no field `{name}`"))?;
        let layer = layer as usize;
        let lent = match field {
            context::PageField::Plane(plane) => {
                let planes = pages.planes(layer).map_err(|error| error.to_string())?;
                let flags = pages.flags(layer).map_err(|error| error.to_string())?;
                let scales = pages.scales(layer).map_err(|error| error.to_string())?;
                let pick = |pair: (Tensor, Tensor)| match plane {
                    0 => pair.0,
                    _ => pair.1,
                };
                let scale = match plane {
                    0 => scales.0,
                    _ => scales.1,
                };
                (pick(planes), scale, Some(pick(flags)))
            }
            context::PageField::Index => {
                let keys = pages
                    .index_keys(layer)
                    .map_err(|error| error.to_string())?
                    .ok_or_else(|| format!("the pool keeps no index keys for `{name}`"))?;
                (keys, None, None)
            }
        };
        let blocks_of = |column: Tensor| -> Result<Tensor, String> {
            let blocks = column.dims().first().copied().unwrap_or(0);
            column.reshape(blocks).map_err(|error| error.to_string())
        };
        let scales = lent.1.map(blocks_of).transpose()?;
        let written = lent.2.map(blocks_of).transpose()?;
        let numbers = vec![u64::from(batch.page_size), batch.span() as u64];
        let columns = [
            pages.tables.clone(),
            batch.seq_lens.clone(),
            batch.query_offsets.clone(),
            batch.queries.clone(),
            batch.slot_mapping.clone(),
        ];
        let (workspace, slots) = (pages.workspace.clone(), batch.slot_mapping.clone());
        let ratio = pages.block_size as usize / lent.0.dims().get(1).copied().unwrap_or(1).max(1);

        let [tables, lengths, offsets, queries, slot_mapping] = columns;
        let tensors = [
            Some(lent.0),
            scales,
            written,
            Some(tables),
            Some(lengths),
            Some(offsets),
            Some(queries),
            Some(slot_mapping),
            Some(workspace),
        ];
        let lent = PAGES.lend(tensors, |tensor, access| {
            lend_slot(handles, Slot::Bound(tensor), access)
        });
        // The index keys are written by the model's own kernels at rows it computes from the
        // tables; a paired forward keeps the rows its tokens' slots address first.
        if matches!(field, context::PageField::Index) {
            self.index_planes.insert(lent[0], (slots, ratio));
        }
        Ok((lent, numbers))
    }

    /// Computes the products of an encoded projection weight for built-in wasm kernels: `gemm`,
    /// `linear` and `cast` over a projection handle; any other weight is the kernel's own.
    pub(super) fn step_tensors(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        kind: &str,
        args: &[u64],
    ) -> Result<Vec<u32>, String> {
        match kind {
            "gemm" => {
                let [x, weight, out] = args else {
                    return Ok(Vec::new());
                };
                let Some(Slot::Projection(projection)) = slot_ref(handles, *weight as u32).cloned()
                else {
                    return Ok(Vec::new());
                };
                let x_tensor = self.resolve_tensor(handles, *x as u32)?;
                let product = projection
                    .forward(&x_tensor, None)
                    .map_err(|error| format!("gemm: {error}"))?;
                self.bind(handles, *out as u32, product)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "linear" => {
                let [x, weight, bias, out] = args else {
                    return Ok(Vec::new());
                };
                let Some(Slot::Projection(projection)) = slot_ref(handles, *weight as u32).cloned()
                else {
                    return Ok(Vec::new());
                };
                let x_tensor = self.resolve_tensor(handles, *x as u32)?;
                let bias_tensor = match *bias {
                    0 => None,
                    handle => Some(self.resolve_tensor(handles, handle as u32)?),
                };
                let product = projection
                    .forward(&x_tensor, bias_tensor.as_ref())
                    .map_err(|error| format!("linear: {error}"))?;
                self.bind(handles, *out as u32, product)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "cast" => {
                let [x, target_code, out] = args else {
                    return Ok(Vec::new());
                };
                match slot_ref(handles, *x as u32).cloned() {
                    Some(Slot::Projection(projection)) => {
                        let target = dtype(*target_code as u32)?;
                        let cast = projection.with_dtype(target);
                        rebind_slot(handles, *out as u32, Slot::Projection(cast))?;
                        Ok(vec![1])
                    }
                    _ => Ok(Vec::new()),
                }
            }
            other => Err(format!("unknown step_tensors tag `{other}`")),
        }
    }

    fn all_reduce(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        tensor: u32,
    ) -> Result<(), String> {
        let x = self.storage(handles, tensor)?;
        self.along(axis, || nn::collective::all_reduce(&x))
            .map_err(|error| format!("all_reduce: {error}"))
    }

    fn all_gather(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String> {
        let (send, receive) = (
            self.resolve_tensor(handles, send)?,
            self.storage(handles, receive)?,
        );
        self.along(axis, || nn::collective::all_gather(&send, &receive))
            .map_err(|error| format!("all_gather: {error}"))
    }

    fn all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<(), String> {
        let (send, receive) = (
            self.resolve_tensor(handles, send)?,
            self.storage(handles, receive)?,
        );
        self.along(axis, || nn::collective::all_to_all(&send, &receive))
            .map_err(|error| format!("all_to_all: {error}"))
    }

    /// The exchange transport the forward is lent, for a collective along `axis`, which only the
    /// expert axis's routes travel over.
    fn transport_along(&self, axis: Axis) -> Result<nn::ExpertExchange, String> {
        if axis != Axis::Experts {
            return Err(format!(
                "routes are dispatched and combined along the expert axis, not {axis:?}"
            ));
        }
        self.exchange().cloned()
    }

    /// The rows one launch of the transport sends or takes back, `[tokens, hidden]`: at most one
    /// rank's block of it.
    fn exchanged_rows(tokens: usize, exchange: &nn::ExpertExchange) -> Result<u32, String> {
        u32::try_from(tokens)
            .ok()
            .filter(|tokens| *tokens <= exchange.rank_rows)
            .ok_or_else(|| {
                format!(
                    "{tokens} rows exchanged over a transport of {} rows a rank",
                    exchange.rank_rows
                )
            })
    }

    /// The step's live token rows, which a dispatch sends and a combine takes back: none past
    /// them, all of them outside a step.
    fn live_tokens(&self) -> Option<Tensor> {
        // SAFETY: set by `lend_step` for the step in progress.
        let batch = self.batch.map(|batch| unsafe { &*batch })?;
        live_tokens(batch, &self.mesh).cloned()
    }

    /// The expert axis's dispatch (`collective::dispatch`): the step's live rows of `hidden`,
    /// with their routes `ids` and `weights`, sent over the forward's transport to the ranks
    /// that hold their experts, and what this rank received lent to the forward: the rows, their
    /// ids, weights and live count read-only, the sums its experts leave writable, each the
    /// step's capacity of every rank's block.
    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        (hidden, ids, weights): (u32, u32, u32),
    ) -> Result<Vec<u32>, String> {
        let exchange = self.transport_along(axis)?;
        let (hidden, ids, weights) = (
            self.resolve_tensor(handles, hidden)?,
            self.resolve_tensor(handles, ids)?,
            self.resolve_tensor(handles, weights)?,
        );
        let live = self.live_tokens();

        let operand =
            |tensor: &Tensor| ops::operand(tensor).map_err(|error| format!("dispatch: {error}"));
        ops::collective::expert_exchange(ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(hidden.dims()[0], &exchange)?,
            state: operand(&hidden)?,
            ids: operand(&ids)?,
            weights: operand(&weights)?,
            live: live.as_ref().map(operand).transpose()?,
            ..exchange.launch(ops::moe::exchange::Mode::Dispatch)
        })
        .map_err(|error| format!("dispatch: {error}"))?;
        self.launched += 1;

        let received = exchange.received();
        let view = |tensor: &Tensor| {
            tensor
                .narrow(0, 0, received)
                .map_err(|error| format!("dispatch: {error}"))
        };
        let lent = [
            (view(&exchange.states)?, Access::Read),
            (view(&exchange.ids)?, Access::Read),
            (view(&exchange.weights)?, Access::Read),
            (exchange.live.clone(), Access::Read),
            (view(&exchange.combined)?, Access::Write),
        ];
        Ok(lent
            .into_iter()
            .map(|(tensor, access)| lend_slot(handles, Slot::Bound(tensor), access))
            .collect())
    }

    /// The expert axis's combine (`collective::combine`): the sums every rank's experts left in
    /// the `sums` of their dispatch returned to the ranks whose rows they are, and this rank's
    /// written whole into `out`.
    fn combine(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        (sums, out): (u32, u32),
    ) -> Result<(), String> {
        let exchange = self.transport_along(axis)?;
        let operand =
            |tensor: &Tensor| ops::operand(tensor).map_err(|error| format!("combine: {error}"));

        // The transport returns what its own region holds: sums computed anywhere else would
        // leave the peers reading another step's.
        let sums = self.resolve_tensor(handles, sums)?;
        if operand(&sums)?.ptr != operand(&exchange.combined)?.ptr {
            return Err(
                "combine: the sums are not the region the dispatch lent the experts".to_owned(),
            );
        }

        let out = self.storage(handles, out)?;
        let live = self.live_tokens();
        ops::collective::expert_exchange(ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(out.dims()[0], &exchange)?,
            live: live.as_ref().map(operand).transpose()?,
            out: operand(&out)?,
            ..exchange.launch(ops::moe::exchange::Mode::Combine)
        })
        .map_err(|error| format!("combine: {error}"))?;
        self.launched += 1;
        Ok(())
    }

    fn broadcast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        tensor: u32,
        root: u32,
    ) -> Result<u32, String> {
        let x = self
            .resolve_tensor(handles, tensor)?
            .contiguous()
            .map_err(|error| format!("broadcast: {error}"))?;
        let mut received = None;
        self.along(axis, || {
            received = Some(nn::collective::broadcast(&x, root)?);
            Ok(())
        })
        .map_err(|error| format!("broadcast: {error}"))?;
        let received = received.ok_or("broadcast: the collective returned nothing")?;
        Ok(adopt_slot(handles, Slot::Bound(received), Access::Write))
    }

    fn start_all_to_all(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        send: u32,
        receive: u32,
    ) -> Result<u32, String> {
        let (send, receive) = (
            self.resolve_tensor(handles, send)?,
            self.storage(handles, receive)?,
        );
        let mut started = 0;
        self.along(axis, || {
            started = nn::collective::start_all_to_all(&send, &receive)?;
            Ok(())
        })
        .map_err(|error| format!("start_all_to_all: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    fn start_gather_rows(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        gathered: u32,
        own: u64,
        (first, count): (u64, u64),
    ) -> Result<u32, String> {
        let gathered = self.storage(handles, gathered)?;
        let mut started = 0;
        self.along(axis, || {
            started = nn::collective::start_gather_rows(&gathered, own, first, count)?;
            Ok(())
        })
        .map_err(|error| format!("start_gather_rows: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    fn wait(&self, axis: Axis, work: u32) -> Result<(), String> {
        self.along(axis, || nn::collective::finish(work as usize))
            .map_err(|error| format!("wait: {error}"))
    }

    fn compile_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        message: &[u8],
    ) -> Result<u32, String> {
        let module = super::super::compute::module(message)?;
        let key = module.key().to_string();
        if let Some(&handle) = self.module_handles.get(&key) {
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(module)))
                .map_err(|fault| fault.to_string())?;
            return Ok(handle);
        }
        let handle = handles.adopt(
            Objects::MODULE_INTERFACE,
            ObjectEntry::Payload(Box::new(module)),
            Access::Read,
        );
        self.module_handles.insert(key, handle);
        Ok(handle)
    }

    fn launch_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.launched += 1;
        let held = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?
            .downcast_ref::<ops::compute::Module>()
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;

        let active_device = match ops::compute::device() {
            Ok(Some(id)) => Some(ops::cuda(id.0 as usize)),
            Ok(None) => Some(ops::meta()),
            Err(_) => None,
        };
        super::super::compute::launch(&held, grid, arguments, |handle, written| {
            let tensor = if written {
                self.storage(handles, handle)?
            } else {
                self.resolve_tensor(handles, handle)?
            };
            if matches!(tensor.device(), Device::Cpu)
                && let Some(device) = &active_device
            {
                return tensor
                    .to_device(device)
                    .map_err(|error| format!("moving host operand {handle} to device: {error}"));
            }
            Ok(tensor)
        })
    }

    /// Launches `module` as a collective of the ranks of axis `axis` (`collective::launch`):
    /// along the axis, issued as the axis's collectives are ([`ops::collective::issue`]).
    fn launch_along(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (module, axis): (u32, u32),
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        let axis = axis_of(axis)?;
        let position = self.position(axis)?;
        // Materialize declared outputs before `ops::collective::issue` so a rehearsal (which
        // skips collective launches) still binds every written tensor before subsequent kernels
        // read it.
        for argument in arguments {
            if let Argument::Write(handle) = argument {
                self.storage(handles, *handle)?;
            }
        }
        let mut failed = None;
        let mut issue = || {
            ops::collective::issue(|| {
                if let Err(error) = self.launch_module(handles, module, grid, arguments) {
                    failed = Some(error);
                }
                Ok(())
            })
        };
        let issued = match position {
            Some(position) => ops::collective::along(position, issue).and_then(|issued| issued),
            None => issue(),
        };
        if let Some(error) = failed {
            return Err(error);
        }
        issued.map_err(|error| format!("a collective launch along {axis:?}: {error}"))
    }

    /// The multicast memory of axis `axis` (`collective::multicast`): its unicast and multicast
    /// ranges and the rank's own memory, lent writable as `[bytes]` U8 tensors over the
    /// communicator's addresses (meta tensors under a meta context), with the rank's place.
    fn multicast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: u32,
    ) -> Result<Option<(Vec<u32>, u64, u64)>, String> {
        let axis = axis_of(axis)?;
        let mut found = None;
        self.along(axis, || {
            found = ops::collective::multicast().zip(ops::collective::split());
            Ok(())
        })?;
        let Some((window, (rank, ranks))) = found else {
            return Ok(None);
        };

        let device = match ops::compute::device() {
            Ok(Some(id)) => ops::cuda(id.0 as usize),
            _ => ops::meta(),
        };
        let lend = |address: u64, bytes: usize| {
            ops::retained(address, bytes, DType::U8, &device)
                .map_err(|error| format!("lending axis {axis:?}'s multicast memory: {error}"))
        };
        let tensors = [
            lend(window.unicast, window.bytes)?,
            lend(window.multicast, window.bytes)?,
            lend(window.local, window.local_bytes)?,
        ];
        let lent = tensors
            .into_iter()
            .map(|tensor| lend_slot(handles, Slot::Bound(tensor), Access::Write))
            .collect();
        Ok(Some((lent, rank, ranks)))
    }

    fn has_replaced(&self, key: &str) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    /// Runs the replaced model's kernel at `key` as the reference of a compared call, under the
    /// kept generation ([`ops::comparison::keep`]), so it launches the modules the serving side
    /// computes the call with.
    fn launch_replaced(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Option<&'static str>, String> {
        let Some(replaced) = self.replaced.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(None);
        };
        let step = self.lent_step();
        ops::comparison::keep(true).map_err(|error| error.to_string())?;
        let launched =
            replaced.launch_reference(key, arguments, handles, &mut self.launched, &step);
        ops::comparison::keep(false).map_err(|error| error.to_string())?;
        launched
    }

    /// Whether the reference of a compared call is the call's own kernel launched again under the
    /// kept generation: the generation compared keeps the model, which replaces no model, and
    /// changes the modules its kernels compile.
    pub(crate) fn reruns(&self) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_none()
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key));
        active && (self.reruns() || self.has_replaced(key))
    }

    pub(crate) fn lend_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        self.saved_planes.clear();
        let written = &self.outputs(written);
        let mut operands = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = self.storage(handles, handle)?;
            if let Some((slots_tensor, ratio)) = self.index_planes.get(&handle).cloned()
                && tensor.is_contiguous()
                && let Some(&row_elems) = tensor.dims().last()
                && row_elems > 0
            {
                let total_rows = tensor.elem_count() / row_elems;
                let slots = active_plane_slots(&slots_tensor, ratio, total_rows, &stream)?;
                let pre = gather_plane_rows(&tensor, &slots, row_elems, &stream)?;
                operands.push(ops::operand(&pre).map_err(|error| error.to_string())?);
                self.saved_planes.push(PlaneSnapshot {
                    handle,
                    plane: tensor,
                    slots,
                    row_elems,
                    pre,
                    candidate: None,
                });
                continue;
            }
            operands.push(ops::operand(&tensor).map_err(|error| error.to_string())?);
            to_bind.push((index, handle, tensor));
        }

        let outputs = ops::comparison::lock(&comparison)
            .lend(&operands, &stream)
            .map_err(|error| error.to_string())?;

        for (index, handle, tensor) in to_bind {
            let output = &outputs[index];
            let lent = ops::retained(
                output.ptr.address(),
                tensor.dims(),
                tensor.dtype(),
                tensor.device(),
            )
            .map_err(|error| error.to_string())?;
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(lent))))
                .map_err(|fault| fault.to_string())?;
            self.lent.push((handle, tensor));
        }
        Ok(())
    }

    pub(crate) fn restore_compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        let written = &self.outputs(written);
        if !self.saved.is_empty() {
            let stream = ops::comparison::current()
                .map(|(_, stream)| stream)
                .ok_or_else(|| "a comparison lends no stream".to_owned())?;
            for (view, blocks, snapshot) in std::mem::take(&mut self.saved) {
                block_scatter(&view, &blocks, &snapshot, &stream)?;
            }
        }
        if let Some((comparison, stream)) = ops::comparison::current() {
            for snap in &mut self.saved_planes {
                let cand = gather_plane_rows(&snap.plane, &snap.slots, snap.row_elems, &stream)?;
                scatter_plane_rows(&snap.plane, &snap.slots, &snap.pre, snap.row_elems, &stream)?;
                snap.candidate = Some(cand);
            }
            let left = written
                .iter()
                .map(|&handle| {
                    if let Some(cand) = self
                        .saved_planes
                        .iter()
                        .find(|entry| entry.handle == handle)
                        .and_then(|entry| entry.candidate.as_ref())
                    {
                        return ops::operand(cand).map_err(|error| error.to_string());
                    }
                    self.tensor(handles, handle)
                        .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            ops::comparison::lock(&comparison)
                .candidate(&left, &stream)
                .map_err(|error| error.to_string())?;
        }
        for (handle, tensor) in std::mem::take(&mut self.lent) {
            debug_assert!(written.contains(&handle));
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(tensor))))
                .map_err(|fault| fault.to_string())?;
        }
        Ok(())
    }

    /// The call at `key` whose candidate failed with `reason` (its lend, launch or restore): its
    /// reference runs over the real tensors `written`, which the forward goes on with, and the
    /// failure is recorded as the paired forward's refusal (`ops::comparison::Comparison::refuse`),
    /// so the forward ends on every rank with the same launches and the update is refused at its
    /// end rather than by a forward one rank abandoned before a collective the others entered.
    ///
    /// # Errors
    ///
    /// Outside a paired forward, or when no replaced reference covers `key` or it fails: the
    /// reference is what the forward goes on with.
    pub(crate) fn refuse_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let (comparison, _) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        self.saved_planes.clear();

        if self.launch_replaced(handles, key, arguments)?.is_none() {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        }
        ops::comparison::lock(&comparison).refuse(key, reason);
        Ok(())
    }

    pub(crate) fn compare_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        let written = &self.outputs(written);

        let Some(reference) = self.launch_replaced(handles, key, arguments)? else {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        };
        self.compare_written(handles, key, reference, written, &(comparison, stream))
    }

    /// Ends the compared call at `key` whose reference the instance ran again under the kept
    /// generation ([`TensorHost::reruns`]): a candidate that failed is recorded as the paired
    /// forward's refusal, and a candidate that ran is compared with what the reference wrote.
    /// A reference that failed fails the call, as a serving step's kernel that fails does.
    pub(crate) fn rerun_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        (candidate, reference): (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        reference?;
        if let Err(reason) = candidate {
            self.saved_planes.clear();
            ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(());
        }
        let written = &self.outputs(written);
        self.compare_written(handles, key, "kept", written, &(comparison, stream))
    }

    /// Compares the shadow outputs the candidate of the call at `key` wrote with what its
    /// reference, run by `reference`, left at the `written` handles.
    fn compare_written(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        reference: &str,
        written: &[u32],
        (comparison, stream): &(Arc<Mutex<ops::Comparison>>, platform::Stream),
    ) -> Result<(), String> {
        let saved_planes = std::mem::take(&mut self.saved_planes);
        let mut ref_snapshots: Vec<Tensor> = Vec::new();
        let mut references = Vec::with_capacity(written.len());
        for &handle in written {
            if let Some(saved) = saved_planes.iter().find(|entry| entry.handle == handle) {
                let snap = gather_plane_rows(&saved.plane, &saved.slots, saved.row_elems, stream)?;
                references.push(ops::operand(&snap).map_err(|error| error.to_string())?);
                ref_snapshots.push(snap);
            } else {
                let tensor = self.tensor(handles, handle)?;
                references.push(ops::operand(tensor).map_err(|error| error.to_string())?);
            }
        }
        let result = ops::comparison::compare(comparison, key, reference, &references, stream)
            .map_err(|error| error.to_string());
        drop(ref_snapshots);
        drop(saved_planes);
        result
    }
}

struct CheckpointBackend(Arc<Mutex<TensorHost>>);

impl InterfaceBackend for CheckpointBackend {
    fn interface(&self) -> &'static str {
        <dyn CheckpointObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn CheckpointObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_file(name))
            }
            1 => {
                let (name,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_holds(name))
            }
            2 => {
                let (name, axis, split, element, layout): (&str, u32, Split, u32, Layout) =
                    decode_borrowed(input)?;
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_tensor(handles, name, (axis, split), dtype, layout)
                }))
            }
            3 => {
                let (parts, shape, element, layout): (
                    Vec<uniserve::base::Part>,
                    Vec<u64>,
                    u32,
                    Layout,
                ) = uniserve::abi::decode(input)?;
                let shape: Vec<usize> = shape.into_iter().map(|extent| extent as usize).collect();
                reply(dtype(element).and_then(|dtype| {
                    host.checkpoint_select(handles, &parts, (&shape, dtype), layout)
                }))
            }
            4 => {
                let (component,): (&str,) = decode_borrowed(input)?;
                reply(host.checkpoint_mesh(component))
            }
            5 => ok_reply(&host.checkpoint_format()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct TensorBackend(Arc<Mutex<TensorHost>>);

impl InterfaceBackend for TensorBackend {
    fn interface(&self) -> &'static str {
        <dyn TensorObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn TensorObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        tensor_extra_borrows(handle, method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
        match method {
            5 => {
                let (from,): (u32,) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (from, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(host.copy(handles, handle, from)))
            }
            7..=9 => {
                let (axis, send): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (send, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                let outcome = match method {
                    7 => reply(
                        axis_of(axis).and_then(|axis| host.all_gather(handles, axis, send, handle)),
                    ),
                    8 => reply(
                        axis_of(axis).and_then(|axis| host.all_to_all(handles, axis, send, handle)),
                    ),
                    _ => reply(
                        axis_of(axis)
                            .and_then(|axis| host.start_all_to_all(handles, axis, send, handle)),
                    ),
                };
                Ok(outcome)
            }
            21 => {
                let (axis, ids, weights): (u32, u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[
                        (handle, Access::Read),
                        (ids, Access::Read),
                        (weights, Access::Read),
                    ],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(axis_of(axis).and_then(|axis| {
                    host.dispatch(handles, axis, (handle, ids, weights))
                })))
            }
            22 => {
                let (axis, sums): (u32, u32) =
                    decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                handles.borrow(
                    Objects::TENSOR_INTERFACE,
                    &[(handle, Access::Write), (sums, Access::Read)],
                )?;
                let mut host = lock(&self.0);
                Ok(reply(axis_of(axis).and_then(|axis| {
                    host.combine(handles, axis, (sums, handle))
                })))
            }
            _ => Ok(self.call(handles, handle, method, input)),
        }
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => reply(host.tensor_shape(handles, handle)),
            1 => reply(host.tensor_dtype(handles, handle)),
            2 => {
                let (shape,): (Vec<u64>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            3 => {
                let (axis, start, len): (u32, u64, u64) = uniserve::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            5 => {
                let (from,): (u32,) = uniserve::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            6 => {
                let (axis,): (u32,) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_reduce(handles, axis, handle)))
            }
            7 => {
                let (axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_gather(handles, axis, send, handle)))
            }
            8 => {
                let (axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_to_all(handles, axis, send, handle)))
            }
            9 => {
                let (axis, send): (u32, u32) = uniserve::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.start_all_to_all(handles, axis, send, handle)),
                )
            }
            10 => {
                let (axis, own, first, count): (u32, u64, u64, u64) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    host.start_gather_rows(handles, axis, handle, own, (first, count))
                }))
            }
            11 => {
                let (axis, root): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.broadcast(handles, axis, handle, root)))
            }
            12 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, layer, name))
            }
            13 => reply(host.tensor_strides(handles, handle)),
            14 => reply(host.tensor_offset(handles, handle)),
            15 => {
                let (first, second): (u32, u32) = uniserve::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            16 => {
                let (dims,): (Vec<u32>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            17 => {
                let (shape,): (Vec<u64>,) = uniserve::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            18 => {
                let (element,): (u32,) = uniserve::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            19 => reply(host.tensor_read_bytes(handles, handle)),
            20 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_pages(handles, handle, layer, name))
            }
            21 => {
                let (axis, ids, weights): (u32, u32, u32) = uniserve::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.dispatch(handles, axis, (handle, ids, weights))),
                )
            }
            22 => {
                let (axis, sums): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.combine(handles, axis, (sums, handle))))
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct DeviceBackend(Arc<Mutex<TensorHost>>);

impl InterfaceBackend for DeviceBackend {
    fn interface(&self) -> &'static str {
        <dyn DeviceObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn DeviceObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Write)
    }

    fn extra_borrows(
        &self,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        step_tensors_extra_borrows(method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
        if method == 6 {
            let (kind, args): (&str, StepArgs) =
                decode_borrowed(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            check_step_tensors_borrows(handles, kind, &args)?;
            let mut host = lock(&self.0);
            return Ok(reply(host.step_tensors(handles, kind, &args)));
        }
        Ok(self.call(handles, handle, method, input))
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = uniserve::abi::decode(input)?;
                reply(host.tensor_temporary(handles, &shape, element))
            }
            2 => {
                let (shape, element, bytes): (Vec<u64>, u32, &[u8]) = decode_borrowed(input)?;
                reply(host.tensor_host(handles, &shape, element, bytes))
            }
            3 => {
                let (source,): (&[u8],) = decode_borrowed(input)?;
                reply(host.compile_module(handles, source))
            }
            4 => {
                let (block, _experts, _top, _intermediate): (&str, u32, u32, u32) =
                    decode_borrowed(input)?;
                ok_reply(&host.routed(block))
            }
            5 => {
                let (axis, work): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.wait(axis, work)))
            }
            6 => {
                let (kind, args): (&str, StepArgs) = decode_borrowed(input)?;
                reply(host.step_tensors(handles, kind, &args))
            }
            7 => reply(crate::modules::kernels::properties()),
            8 => ok_reply(&host.live_rows(handles)),
            9 => {
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.expert_load(handles, block))
            }
            10 => {
                let (axis,): (u32,) = uniserve::abi::decode(input)?;
                reply(host.multicast(handles, axis))
            }
            11 => ok_reply(&host.sampling(handles)),
            12 => reply(host.token_history(handles)),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct ModuleBackend(Arc<Mutex<TensorHost>>);

impl InterfaceBackend for ModuleBackend {
    fn interface(&self) -> &'static str {
        <dyn ModuleObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn ModuleObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn extra_borrows(
        &self,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<Vec<(&'static str, Vec<(Handle, Access)>)>, Fault> {
        module_extra_borrows(handle, method, input)
    }

    fn dispatch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> std::result::Result<uniserve::Result<Vec<u8>>, Fault> {
        match method {
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_module(handles, handle, grid, &arguments)))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_along(
                    handles,
                    (handle, axis),
                    grid,
                    &arguments,
                )))
            }
            _ => Ok(self.call(handles, handle, method, input)),
        }
    }

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: Handle,
        method: u32,
        input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) = uniserve::abi::decode(input)?;
                reply(host.launch_module(handles, handle, grid, &arguments))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    uniserve::abi::decode(input)?;
                reply(host.launch_along(handles, (handle, axis), grid, &arguments))
            }
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct GraphBackend;

impl InterfaceBackend for GraphBackend {
    fn interface(&self) -> &'static str {
        <dyn GraphObject as Interface>::NAME
    }

    fn access(&self, method: u32) -> Access {
        <dyn GraphObject as Interface>::ACCESS
            .get(method as usize)
            .copied()
            .unwrap_or(Access::Read)
    }

    fn call(
        &mut self,
        _handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        _input: &[u8],
    ) -> uniserve::Result<Vec<u8>> {
        match method {
            0 => ok_reply(&()),
            other => Err(uniserve::interface::unknown(self.interface(), other)),
        }
    }
}

struct RequestStoreService(Arc<Mutex<TensorHost>>);

impl RequestStoreObject for RequestStoreService {
    fn field(&self, request: u64, field: u32) -> u64 {
        let host = lock(&self.0);
        record_field(host.requests.get(request as usize), field)
    }

    fn output(&self, _request: u64, _name: &str) -> Vec<f32> {
        Vec::new()
    }

    fn extra(&self, request: u64, name: &str) -> Option<String> {
        let host = lock(&self.0);
        host.requests
            .get(request as usize)?
            .extra
            .get(name)
            .cloned()
    }
}

struct TensorOperators(Arc<Mutex<TensorHost>>);

impl OperatorBackend for TensorOperators {
    fn begin_call(&mut self, key: &str, _path: &str) -> Result<(), String> {
        ops::begin_call(key).map_err(|error| error.to_string())
    }

    fn end_call(&mut self, _key: &str, path: &str) -> Result<(), String> {
        ops::end_call(path, ops::PACKAGE).map_err(|error| error.to_string())
    }

    fn compares(&mut self, key: &str) -> bool {
        lock(&self.0).compares(key)
    }

    fn lend(&mut self, handles: &mut Handles<ObjectEntry>, written: &[u32]) -> Result<(), String> {
        lock(&self.0).lend_compare(handles, written)
    }

    fn restore(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        written: &[u32],
    ) -> Result<(), String> {
        lock(&self.0).restore_compare(handles, written)
    }

    fn compare(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        lock(&self.0).compare_call(handles, key, arguments, written)
    }

    fn reruns(&mut self, _key: &str) -> bool {
        lock(&self.0).reruns()
    }

    fn keep(&mut self, kept: bool) -> Result<(), String> {
        ops::comparison::keep(kept).map_err(|error| error.to_string())
    }

    fn rerun(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        lock(&self.0).rerun_call(handles, key, written, sides)
    }

    fn refuse(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        lock(&self.0).refuse_call(handles, key, arguments, reason)
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use crate::package::host::Files;

    fn step_input(kind: &str, args: &[u64]) -> Vec<u8> {
        uniserve::abi::encode(&(kind, args)).expect("encode step_tensors args")
    }

    #[test]
    fn device_step_tensors_enforces_handles_borrow_for_readonly_aliasing_and_wrong_interface() {
        let (mut objects, _, checkpoint) =
            TensorHost::new(Files::at(PathBuf::from("/nonexistent"))).into_objects();
        let ro = objects.adopt_payload(
            Objects::TENSOR_INTERFACE,
            Slot::Declared {
                shape: vec![2, 4],
                dtype: DType::BF16,
            },
            Access::Read,
        );
        let rw_a = objects.adopt_payload(
            Objects::TENSOR_INTERFACE,
            Slot::Declared {
                shape: vec![2, 4],
                dtype: DType::BF16,
            },
            Access::Write,
        );
        let rw_b = objects.adopt_payload(
            Objects::TENSOR_INTERFACE,
            Slot::Declared {
                shape: vec![2, 4],
                dtype: DType::BF16,
            },
            Access::Write,
        );
        let dev = <dyn DeviceObject as Interface>::NAME;

        // 1. Writing into a read-only handle via `step_tensors` must fault with `ReadOnly`.
        let ro_out = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("gemm", &[rw_a as u64, rw_b as u64, ro as u64]),
            )
            .expect_err("writing a read-only product handle must fault");
        assert!(
            matches!(ro_out, Fault::ReadOnly(h) if h == ro),
            "{ro_out:?}"
        );

        // 2. Read-write aliasing must fault with `Aliased`.
        let rw_alias = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("gemm", &[rw_a as u64, ro as u64, rw_a as u64]),
            )
            .expect_err("aliasing the input and the product must fault");
        assert!(
            matches!(rw_alias, Fault::Aliased(h) if h == rw_a),
            "{rw_alias:?}"
        );

        // 3. Wrong-interface and nonexistent handles must fault cleanly.
        let wrong_iface = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("gemm", &[checkpoint as u64, ro as u64, rw_a as u64]),
            )
            .expect_err("checkpoint handle passed as tensor must fault");
        assert!(
            matches!(wrong_iface, Fault::WrongInterface { .. }),
            "{wrong_iface:?}"
        );

        let missing = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("gemm", &[999_999, ro as u64, rw_a as u64]),
            )
            .expect_err("missing handle must fault");
        assert!(matches!(missing, Fault::NoHandle(999_999)), "{missing:?}");

        // 4. Optional `bias == 0` in `linear` is allowed while valid tensor handles pass.
        let linear_ok = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("linear", &[ro as u64, ro as u64, 0, rw_a as u64]),
            )
            .expect("linear with no bias passes borrow check")
            .expect("linear returns empty handled vec");
        assert_eq!(linear_ok.first().copied(), Some(0));
        let handled: Vec<u32> = uniserve::abi::decode(&linear_ok[1..]).unwrap();
        assert!(handled.is_empty());

        // 5. `step_tensors_extra_borrows` matches the same contract for direct trait callers.
        let extra = step_tensors_extra_borrows(
            6,
            &step_input("linear", &[ro as u64, ro as u64, ro as u64, rw_b as u64]),
        )
        .expect("extra borrows");
        assert_eq!(
            extra,
            vec![(
                Objects::TENSOR_INTERFACE,
                vec![
                    (ro, Access::Read),
                    (ro, Access::Read),
                    (ro, Access::Read),
                    (rw_b, Access::Write),
                ]
            )]
        );
    }
}
