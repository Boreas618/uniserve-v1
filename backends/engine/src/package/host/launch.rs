//! CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
//! `RequestStore`), update-comparison hooks, and runtime-backed step operations for [`TensorHost`].
//!
//! Contract between Wasm `Kernel` operators and native core step operations:
//! - Operator resolution (`uniserve::call`) always resolves through registered WebAssembly `Kernel`
//!   implementations (`uniserve-builtins` or the deployment module). Pure compute kernels compile
//!   and launch device modules directly via `Device::compile_module` and `Module::launch`.
//! - `Device::step_tensors` is the explicit host boundary for step-scoped native runtime resources
//!   that live outside Wasm linear memory (paged KV cache pools, recurrent state pools, runner
//!   sampling hooks, expert exchange transports and quantized expert stacks, indexed-attention
//!   planes, ring buffers, and token history). Built-in Wasm `Kernel`s invoke it to run the
//!   corresponding native `nn::functional` core step ops against those host pools.
//! - Every tensor handle read or written through `Device::step_tensors`, `Tensor`, or `Module` is
//!   verified through `uniserve_core::Handles::borrow` (enforcing handle existence, interface
//!   identity, read/write access rights, and non-aliasing) before native execution runs.

use std::sync::{Arc, Mutex};

use nn::TokenBatch;
use nn::functional as f;
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, ObjectEntry, Objects,
    OperatorBackend, check_operator_arguments, decode_borrowed, module_extra_borrows, ok_reply,
    reply, tensor_extra_borrows,
};
use service::lock;
use tensor::{DType, Device, Shape, Tensor};
use uniserve::interface::Interface;
use uniserve::mesh::{Axis, DeviceMesh, Split};
use uniserve::objects::{
    CheckpointObject, DeviceObject, GraphObject, ModuleObject, RequestStoreObject, TensorObject,
};

use super::files::{concatenated, extents, holds, host_tensor, read_bytes_of, shard, staged};
use super::{
    MATRICES, Overwritten, PlaneSnapshot, RING_KEYS, RING_POSITIONS, Share, Slot, StepArgs,
    StoredRead, TensorHost, WINDOW, activation, adopt_slot, check_step_tensors_borrows, code,
    contiguous_strides, derive_slot, dtype, expert_slots, held_experts, is_cuda_device, lend_slot,
    ordered_slots, rebind_slot, record_field, ring_lanes, slot_ref, state_axes,
    step_tensors_extra_borrows,
};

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

fn block_snapshot(view: &Tensor, blocks: &[i64], elements: usize) -> ops::Result<Tensor> {
    let snapshot = ops::empty((blocks.len(), elements), view.dtype())?;
    if blocks.is_empty() {
        return Ok(snapshot);
    }
    let (field, indices) = block_operands(view, blocks, elements)?;
    ops::call::<ops::block_copy::CacheBlockSnapshot>(ops::block_copy::SnapshotArgs {
        field,
        blocks: ops::operand(&indices)?,
        snapshot: ops::operand(&snapshot)?,
    })?;
    Ok(snapshot)
}

fn block_scatter(view: &Tensor, blocks: &[i64], snapshot: &Tensor) -> ops::Result<()> {
    if blocks.is_empty() {
        return Ok(());
    }
    let elements = snapshot.dims()[1];
    let (field, indices) = block_operands(view, blocks, elements)?;
    ops::call::<ops::block_copy::CacheBlockScatter>(ops::block_copy::ScatterArgs {
        field,
        blocks: ops::operand(&indices)?,
        snapshot: ops::operand(snapshot)?,
    })
}

fn block_operands(
    view: &Tensor,
    blocks: &[i64],
    elements: usize,
) -> ops::Result<(ops::Operand, Tensor)> {
    let whole = ops::operand(view)?;
    let (frames, stride) = (whole.dim(0), whole.dim(1));
    let field = ops::Operand::with_strides(
        whole.ptr,
        whole.dtype,
        &[frames, elements as u64],
        &[stride, 1],
    );
    let indices = Tensor::new(blocks, &Device::Cpu)
        .and_then(|indices| indices.to_device(view.device()))
        .map_err(|error| ops::Error::Shape(format!("the blocks' indices: {error}")))?;
    Ok((field, indices))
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

    pub(super) fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        axis: u32,
        split: Split,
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
        self.adopt_stored(handles, read, |loader| {
            let (mut dims, dt) = extents(loader.checkpoint(), name)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
            if split.parts > 1 {
                let (_, selection) = shard(name, &dims, (axis, split))?;
                for (axis, runs) in selection {
                    dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
                }
            }
            Ok((dims, dt))
        })
    }

    fn adopt_stored(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        read: StoredRead,
        inspect: impl FnOnce(&nn::WeightLoader<'static>) -> Result<(Vec<usize>, DType), String>,
    ) -> Result<u32, String> {
        let key = read.key(None);
        let (shape, dtype) = if let Some(found) = self.extents.get(&key) {
            found.clone()
        } else if self.loader.is_none()
            && let Some(cached) = self.opened.get(&key).cloned()
        {
            return Ok(adopt_slot(handles, Slot::Bound(cached), Access::Read));
        } else {
            let loader = self.loader()?;
            let found = inspect(loader)?;
            self.extents.insert(key, found.clone());
            found
        };
        let handle = adopt_slot(handles, Slot::Stored { shape, dtype, read }, Access::Read);
        self.track_stored(handle);
        Ok(handle)
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[uniserve::base::Part],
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
            return Ok(adopt_slot(
                handles,
                Slot::Projection(projection),
                Access::Read,
            ));
        }
        let read = StoredRead::Select(parts.to_vec());
        self.adopt_stored(handles, read, |loader| {
            let (stage, staged_parts) = staged(loader.checkpoint(), parts)?;
            let (dims, _) = concatenated(&staged_parts, |name| {
                extents(stage, name).map(|(dims, _)| dims)
            })?;
            let (first, _) = staged_parts.first().ok_or("a read of no parts")?;
            let (_, dt) = extents(stage, first)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
            Ok((dims, dt))
        })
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

    fn expert_order(&self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn tensor_shape(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u64>, String> {
        let shape = match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => tensor.dims().to_vec(),
            Some(Slot::Declared { shape, .. } | Slot::Stored { shape, .. }) => shape.clone(),
            Some(Slot::Packed { stack, .. }) => stack.values.dims().to_vec(),
            Some(Slot::WeightOnly(stack)) => stack.values.dims().to_vec(),
            Some(Slot::Projection(projection)) => projection.shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u32, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => code(tensor.dtype()),
            Some(Slot::Declared { dtype, .. } | Slot::Stored { dtype, .. }) => code(*dtype),
            Some(Slot::Packed { stack, .. }) => code(stack.values.dtype()),
            Some(Slot::WeightOnly(stack)) => code(stack.values.dtype()),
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
            Some(Slot::Declared { shape, .. } | Slot::Stored { shape, .. }) => {
                contiguous_strides(shape)
            }
            Some(Slot::Packed { stack, .. }) => stack.values.stride().to_vec(),
            Some(Slot::WeightOnly(stack)) => stack.values.stride().to_vec(),
            Some(Slot::Projection(projection)) => contiguous_strides(&projection.shape),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(strides.into_iter().map(|s| s as u64).collect())
    }

    fn tensor_offset(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u64, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => Ok(tensor.layout().start_offset() as u64),
            Some(
                Slot::Declared { .. }
                | Slot::Stored { .. }
                | Slot::Packed { .. }
                | Slot::WeightOnly(_)
                | Slot::Projection(_),
            ) => Ok(0),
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
        // Preserve deferred checkpoint reads across shape-only views (e.g. `weight.reshape(...).to_dtype(...)`)
        // so a subsequent cast still loads the converted dtype directly into retained storage.
        if let Some(Slot::Stored {
            shape: old_shape,
            dtype,
            read,
        }) = slot_ref(handles, tensor).cloned()
        {
            let old_count: usize = old_shape.iter().product();
            let new_count: usize = shape.iter().product();
            if old_count != new_count {
                return Err(format!(
                    "reshaping tensor {tensor}: {old_shape:?} viewed as {shape:?}"
                ));
            }
            let handle = derive_slot(handles, tensor, Slot::Stored { shape, dtype, read })?;
            self.track_stored(handle);
            return Ok(handle);
        }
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

    /// Returns a bound `Tensor` for `handle`, materializing a `Declared` writable slot or a
    /// deferred `Stored` checkpoint read on demand.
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

    fn context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        operator: &str,
    ) -> Result<Vec<u32>, String> {
        let field = match operator {
            "gated_delta_rule" => MATRICES,
            "causal_conv1d" => WINDOW,
            other => {
                return Err(format!(
                    "`{other}` keeps no field of an overwritten context"
                ));
            }
        };
        let (batch, view) = self.recurrent(present, layer, field)?;
        if batch.token_blocks.is_some() {
            return Err(format!(
                "{operator}: the step keeps a state after each token (a verification), which \
                 a kernel reading its field once per request does not serve"
            ));
        }
        let (Some(offsets), Some(lengths), Some(blocks), Some(checkpoints), Some(kept)) = (
            &batch.state_offsets,
            &batch.state_lens,
            &batch.state_blocks,
            &batch.checkpoints,
            &batch.checkpoint_blocks,
        ) else {
            return Err(format!(
                "{operator}: the step states no state of its requests"
            ));
        };
        let lent = [offsets, lengths, blocks, checkpoints, kept, view].map(Tensor::clone);

        if !self.lent.is_empty() {
            let mut held: Vec<i64> = Vec::new();
            for column in [&lent[2], &lent[4]] {
                let values = column
                    .to_device(&Device::Cpu)
                    .and_then(|column| column.to_vec1::<u32>())
                    .map_err(|error| format!("{operator}: reading the blocks: {error}"))?;
                held.extend(
                    values
                        .into_iter()
                        .filter(|block| *block != u32::MAX)
                        .map(i64::from),
                );
            }
            held.sort_unstable();
            held.dedup();
            let elements = state_elements(&self.overwritten, present, layer, field)?;
            let snapshot = block_snapshot(&lent[5], &held, elements)
                .map_err(|error| format!("{operator}: keeping the states: {error}"))?;
            self.saved.push((lent[5].clone(), held, snapshot));
        }

        let [offsets, lengths, blocks, checkpoints, kept, view] = lent;
        Ok(vec![
            lend_slot(handles, Slot::Bound(offsets), Access::Read),
            lend_slot(handles, Slot::Bound(lengths), Access::Read),
            lend_slot(handles, Slot::Bound(blocks), Access::Read),
            lend_slot(handles, Slot::Bound(checkpoints), Access::Read),
            lend_slot(handles, Slot::Bound(kept), Access::Read),
            lend_slot(handles, Slot::Bound(view), Access::Write),
        ])
    }

    /// Bridges step-scoped runtime resources (KV cache blocks, recurrent state pools, runner
    /// sampling hook, expert exchange transport, and token history) for built-in wasm kernels.
    pub(super) fn step_tensors(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        kind: &str,
        args: &[u64],
    ) -> Result<Vec<u32>, String> {
        let (tag, payload) = kind.split_once(':').unwrap_or((kind, ""));
        match tag {
            "embedding" | "vocab_unpad" => Ok(Vec::new()),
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
                    Some(Slot::Stored {
                        shape,
                        dtype: stored_dtype,
                        read,
                    }) => {
                        // Load the checkpoint weight directly converted to `target` through the
                        // Storage Server so it is shared read-only across epochs and small weights
                        // are packed instead of allocating process-private writable tables.
                        let target = dtype(*target_code as u32)?;
                        let pinned = (target != stored_dtype).then_some(target);
                        let loaded = self.load_stored(&read, &shape, pinned)?;
                        self.bind(handles, *out as u32, loaded)?;
                        Ok(vec![1])
                    }
                    _ => Ok(Vec::new()),
                }
            }
            "sample" => {
                let [logits, _sampling, tokens] = args else {
                    return Ok(Vec::new());
                };
                if self.select.is_none() {
                    return Ok(Vec::new());
                }
                let logits = self.tensor(handles, *logits as u32)?.clone();
                let chosen = (self.select()?)(&logits).map_err(|e| e.to_string())?;
                self.bind(handles, *tokens as u32, chosen)?;
                Ok(vec![1])
            }
            "paged_attention" => {
                let [
                    query,
                    key,
                    value,
                    _past,
                    present,
                    layer,
                    scale_bits,
                    max_kv_len,
                    out,
                ] = args
                else {
                    return Err("paged_attention step_tensors expects 9 args".to_owned());
                };
                if self.pages.is_none() {
                    return Ok(Vec::new());
                }
                let (query, key, value) = (
                    self.tensor(handles, *query as u32)?.clone(),
                    self.tensor(handles, *key as u32)?.clone(),
                    self.tensor(handles, *value as u32)?.clone(),
                );
                let (batch, pages) = self.pages(*present as u32)?;
                let planes = pages.planes(*layer as usize).map_err(|e| e.to_string())?;
                let flags = pages.flags(*layer as usize).map_err(|e| e.to_string())?;
                let scales = pages.scales(*layer as usize).map_err(|e| e.to_string())?;
                f::kv_write_(
                    batch,
                    (&planes.0, &planes.1),
                    (&flags.0, &flags.1),
                    (scales.0.as_ref(), scales.1.as_ref()),
                    &key,
                    &value,
                )
                .map_err(|e| e.to_string())?;
                let scale = f32::from_bits(*scale_bits as u32);
                let attended = f::paged_attention(
                    &query,
                    batch,
                    (&planes.0, &planes.1),
                    (scales.0.as_ref(), scales.1.as_ref()),
                    (&pages.tables, &pages.workspace),
                    scale,
                    None,
                    *max_kv_len as u32,
                )
                .map_err(|e| e.to_string())?;
                self.bind(handles, *out as u32, attended)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "kv_write" => {
                let [key, value, _past, present, layer] = args else {
                    return Err("kv_write step_tensors expects 5 args".to_owned());
                };
                if self.pages.is_none() {
                    return Ok(Vec::new());
                }
                let (key, value) = (
                    self.tensor(handles, *key as u32)?.clone(),
                    self.tensor(handles, *value as u32)?.clone(),
                );
                let (batch, pages) = self.pages(*present as u32)?;
                let planes = pages.planes(*layer as usize).map_err(|e| e.to_string())?;
                let flags = pages.flags(*layer as usize).map_err(|e| e.to_string())?;
                let scales = pages.scales(*layer as usize).map_err(|e| e.to_string())?;
                f::kv_write_(
                    batch,
                    (&planes.0, &planes.1),
                    (&flags.0, &flags.1),
                    (scales.0.as_ref(), scales.1.as_ref()),
                    &key,
                    &value,
                )
                .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![1])
            }
            "causal_conv1d" => {
                let [x, weight, silu, dilation, _past, present, layer, out] = args else {
                    return Err("causal_conv1d step_tensors expects 8 args".to_owned());
                };
                if self.state.is_none() {
                    return Ok(Vec::new());
                }
                let (x, weight) = (
                    self.tensor(handles, *x as u32)?.clone(),
                    self.tensor(handles, *weight as u32)?.clone(),
                );
                let (batch, window) = self.recurrent(*present as u32, *layer, WINDOW)?;
                let conv =
                    f::causal_conv1d(&x, &weight, (*dilation as u32, *silu != 0), batch, window)
                        .map_err(|e| e.to_string())?;
                self.bind(handles, *out as u32, conv)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "gated_delta_rule" => {
                let [
                    query,
                    key,
                    value,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    axes,
                    _past,
                    present,
                    layer,
                    out,
                ] = args
                else {
                    return Err("gated_delta_rule step_tensors expects 12 args".to_owned());
                };
                if self.state.is_none() {
                    return Ok(Vec::new());
                }
                let (query, key, value, a, b, a_log, dt_bias) = (
                    self.tensor(handles, *query as u32)?.clone(),
                    self.tensor(handles, *key as u32)?.clone(),
                    self.tensor(handles, *value as u32)?.clone(),
                    self.tensor(handles, *a as u32)?.clone(),
                    self.tensor(handles, *b as u32)?.clone(),
                    self.tensor(handles, *a_log as u32)?.clone(),
                    self.tensor(handles, *dt_bias as u32)?.clone(),
                );
                let axes = state_axes(*axes)?;
                let (batch, matrices) = self.recurrent(*present as u32, *layer, MATRICES)?;
                let mixed = f::gated_delta_rule(
                    &query, &key, &value, &a, &b, &a_log, &dt_bias, axes, batch, matrices,
                )
                .map_err(|e| e.to_string())?;
                self.bind(handles, *out as u32, mixed)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "topk_softmax" => {
                let [scores, top, renormalize, ids, weights] = args else {
                    return Ok(Vec::new());
                };
                let scores = self.tensor(handles, *scores as u32)?.clone();
                let experts = scores.dims().get(1).copied().unwrap_or(0);
                let slot_key =
                    if !payload.is_empty() && self.opened.contains_key(&ordered_slots(payload)) {
                        ordered_slots(payload)
                    } else {
                        expert_slots(experts)
                    };
                let slots = self.opened.get(&slot_key).cloned();
                let live = self
                    .batch
                    .and_then(|b| {
                        // SAFETY: set by `lend_step` for the step in progress.
                        live_tokens(unsafe { &*b }, &self.mesh)
                    })
                    .cloned();
                let (routed_ids, routed_weights) = f::topk_softmax(
                    &scores,
                    *top as u32,
                    *renormalize != 0,
                    None,
                    slots.as_ref(),
                    live.as_ref(),
                    None,
                )
                .map_err(|e| e.to_string())?;
                self.bind(handles, *ids as u32, routed_ids)?;
                self.bind(handles, *weights as u32, routed_weights)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "moe_sort" => {
                let [ids, weights, experts, first, held] = args else {
                    return Ok(Vec::new());
                };
                let (ids, weights) = (
                    self.tensor(handles, *ids as u32)?.clone(),
                    self.tensor(handles, *weights as u32)?.clone(),
                );
                let live = self
                    .batch
                    .and_then(|b| {
                        // SAFETY: set by `lend_step` for the step in progress.
                        live_tokens(unsafe { &*b }, &self.mesh)
                    })
                    .cloned();
                let maps = f::moe_sort(
                    &ids,
                    &weights,
                    *experts as u32,
                    (*first as u32)..(*first as u32 + *held as u32),
                    live.as_ref(),
                )
                .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![adopt_slot(handles, Slot::Bound(maps), Access::Write)])
            }
            "gather_gemm" => {
                let [hidden, up_gate, ids, maps, act] = args else {
                    return Ok(Vec::new());
                };
                let (hidden, ids, maps) = (
                    self.tensor(handles, *hidden as u32)?.clone(),
                    self.tensor(handles, *ids as u32)?.clone(),
                    self.tensor(handles, *maps as u32)?.clone(),
                );
                let act = activation(*act)?;
                let gated = match slot_ref(handles, *up_gate as u32) {
                    Some(Slot::Bound(up_gate)) => {
                        f::gather_gemm(&hidden, up_gate, &ids, &maps, act)
                    }
                    Some(Slot::Packed { stack, .. }) => {
                        let top = ids.dims().get(1).copied().unwrap_or(0) as u32;
                        f::gather_gemm_nvfp4(&hidden, stack, &maps, act, top)
                    }
                    Some(Slot::WeightOnly(stack)) => {
                        let top = ids.dims().get(1).copied().unwrap_or(0);
                        f::gather_dequant_gemm(&hidden, stack, &maps, act, top)
                    }
                    _ => {
                        return Err(format!(
                            "no expert up_gate stack is named {}",
                            *up_gate as u32
                        ));
                    }
                }
                .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![adopt_slot(handles, Slot::Bound(gated), Access::Write)])
            }
            "route_gemm" => {
                let [gated, down, ids, maps] = args else {
                    return Ok(Vec::new());
                };
                let (gated, ids, maps) = (
                    self.tensor(handles, *gated as u32)?.clone(),
                    self.tensor(handles, *ids as u32)?.clone(),
                    self.tensor(handles, *maps as u32)?.clone(),
                );
                let products = match slot_ref(handles, *down as u32) {
                    Some(Slot::Bound(down)) => f::route_gemm(&gated, down, &ids, &maps),
                    Some(Slot::Packed { stack, .. }) => {
                        let tokens = ids.dims().first().copied().unwrap_or(0);
                        let top = ids.dims().get(1).copied().unwrap_or(0) as u32;
                        f::route_gemm_nvfp4(&gated, stack, &maps, tokens, top)
                    }
                    Some(Slot::WeightOnly(stack)) => {
                        let tokens = ids.dims().first().copied().unwrap_or(0);
                        let top = ids.dims().get(1).copied().unwrap_or(0);
                        f::route_dequant_gemm(&gated, stack, &maps, (tokens, top))
                    }
                    _ => return Err(format!("no expert down stack is named {}", *down as u32)),
                }
                .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![adopt_slot(
                    handles,
                    Slot::Bound(products),
                    Access::Write,
                )])
            }
            "moe_unpermute" => {
                let [products, maps, weights, out] = args else {
                    return Ok(Vec::new());
                };
                let (products, maps, weights) = (
                    self.tensor(handles, *products as u32)?.clone(),
                    self.tensor(handles, *maps as u32)?.clone(),
                    self.tensor(handles, *weights as u32)?.clone(),
                );
                let combined = f::moe_unpermute(&products, &maps, &weights, None)
                    .map_err(|e| e.to_string())?;
                self.bind(handles, *out as u32, combined)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "expert_exchange" => {
                let [hidden, ids, weights, up_gate, down, experts, act, out] = args else {
                    return Err("expert_exchange expects 8 args".to_owned());
                };
                let (hidden, ids, weights) = (
                    self.tensor(handles, *hidden as u32)?.clone(),
                    self.tensor(handles, *ids as u32)?.clone(),
                    self.tensor(handles, *weights as u32)?.clone(),
                );
                let up_slot = slot_ref(handles, *up_gate as u32).cloned();
                let down_slot = slot_ref(handles, *down as u32).cloned();
                let act = activation(*act)?;
                let exchange = self.exchange()?;
                let live = self.batch.and_then(|b| {
                    // SAFETY: set by `lend_step` for the step in progress.
                    live_tokens(unsafe { &*b }, &self.mesh)
                });
                let routed = match (up_slot, down_slot) {
                    (
                        Some(Slot::Packed {
                            stack: gated,
                            fused: Some(tables),
                        }),
                        Some(Slot::Packed {
                            stack: projected, ..
                        }),
                    ) => super::exchange_fused(
                        (&hidden, &ids, &weights),
                        (&gated, &projected, &tables),
                        *experts as u32,
                        live,
                        exchange,
                    ),
                    (Some(Slot::WeightOnly(gated)), Some(Slot::WeightOnly(projected))) => self
                        .exchange_routes(
                            (&hidden, &ids, &weights),
                            super::Stacks::WeightOnly(&gated, &projected),
                            *experts as usize,
                            act,
                            live,
                            exchange,
                        ),
                    (Some(Slot::Bound(gated)), Some(Slot::Bound(projected))) => self
                        .exchange_routes(
                            (&hidden, &ids, &weights),
                            super::Stacks::Dense(&gated, &projected),
                            *experts as usize,
                            act,
                            live,
                            exchange,
                        ),
                    _ => {
                        return Err(
                            "expert_exchange received mismatched or uninitialized expert stacks"
                                .to_owned(),
                        );
                    }
                }
                .map_err(|e| e.to_string())?;
                self.bind(handles, *out as u32, routed)?;
                self.launched += 1;
                Ok(vec![1])
            }
            "experts" => {
                let parts: Vec<&str> = payload.split('|').collect();
                let [list, projections, block] = parts.as_slice() else {
                    return Err(format!("invalid experts tag `{payload}`"));
                };
                let [experts, first, held, first_column, columns, _hidden, _dt] = args else {
                    return Err("experts expects 7 args".to_owned());
                };
                let proj: Vec<&str> = projections.split(',').collect();
                let [up_name, gate_name, down_name] = proj.as_slice() else {
                    return Err(format!(
                        "experts expects 3 projections, got `{projections}`"
                    ));
                };
                let window = held_experts(&self.order, block, *first as usize, *held as usize);
                let col_range = (*first_column as u32)..(*first_column as u32 + *columns as u32);
                let (up_slot, down_slot) = match self.opened_experts(
                    list,
                    [up_name, gate_name, down_name],
                    &window,
                    (*experts as u32, col_range),
                )? {
                    super::ExpertStacks::Dense(up_gate, down) => {
                        (Slot::Bound(up_gate), Slot::Bound(down))
                    }
                    super::ExpertStacks::Packed(up_gate, down, fused) => (
                        Slot::Packed {
                            stack: up_gate,
                            fused,
                        },
                        Slot::Packed {
                            stack: down,
                            fused: None,
                        },
                    ),
                    super::ExpertStacks::WeightOnly(up_gate, down) => {
                        (Slot::WeightOnly(up_gate), Slot::WeightOnly(down))
                    }
                };
                Ok(vec![
                    adopt_slot(handles, up_slot, Access::Read),
                    adopt_slot(handles, down_slot, Access::Read),
                ])
            }
            "index_keys" => {
                let [_past, present, layer, _width, ratio] = args else {
                    return Err("index_keys expects 5 args".to_owned());
                };
                let (batch, pages) = self.pages(*present as u32)?;
                let plane = pages
                    .index_keys(*layer as usize)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "index_keys: cache holds no index keys plane".to_owned())?;
                let tables = pages.tables.clone();
                let slots = batch.slot_mapping.clone();
                let plane_h = lend_slot(handles, Slot::Bound(plane), Access::Write);
                self.index_planes
                    .insert(plane_h, (slots.clone(), *ratio as usize));
                let tables_h = lend_slot(handles, Slot::Bound(tables), Access::Read);
                let slots_h = lend_slot(handles, Slot::Bound(slots), Access::Read);
                Ok(vec![plane_h, tables_h, slots_h])
            }
            "index_scores" => {
                let [query, _past, present, layer, entry, visible] = args else {
                    return Err("index_scores expects 6 args".to_owned());
                };
                let (query, entry, visible) = (
                    self.tensor(handles, *query as u32)?.clone(),
                    self.tensor(handles, *entry as u32)?.clone(),
                    self.tensor(handles, *visible as u32)?.clone(),
                );
                let (_batch, pages) = self.pages(*present as u32)?;
                let plane = pages
                    .index_keys(*layer as usize)
                    .map_err(|e| e.to_string())?
                    .ok_or_else(|| "index_scores: cache holds no index keys plane".to_owned())?;
                let scores = f::index_scores(&query, &plane, &pages.tables, &entry, &visible)
                    .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![adopt_slot(
                    handles,
                    Slot::Bound(scores),
                    Access::Write,
                )])
            }
            "indexed_attention" => {
                let [query, _past, present, layer, entry, selection, scale_bits] = args else {
                    return Err("indexed_attention expects 7 args".to_owned());
                };
                let (query, entry, selection) = (
                    self.tensor(handles, *query as u32)?.clone(),
                    self.tensor(handles, *entry as u32)?.clone(),
                    self.tensor(handles, *selection as u32)?.clone(),
                );
                let (_batch, pages) = self.pages(*present as u32)?;
                let planes = pages.planes(*layer as usize).map_err(|e| e.to_string())?;
                let scale = f32::from_bits(*scale_bits as u32);
                let attended = f::indexed_attention(
                    &query,
                    (&planes.0, &planes.1),
                    &pages.tables,
                    &entry,
                    &selection,
                    scale,
                )
                .map_err(|e| e.to_string())?;
                self.launched += 1;
                Ok(vec![adopt_slot(
                    handles,
                    Slot::Bound(attended),
                    Access::Write,
                )])
            }
            "ring" => {
                let [_past, present, layer, _capacity, _group, width, _dt, axes] = args else {
                    return Err("ring expects 8 args".to_owned());
                };
                // Each recurrent view has shape `[frames, frame_elements]`, where a frame holds
                // `frame_elements / row_width` contiguous rows so a request's ring starts at
                // row `block * rows_per_frame` of the flattened rows.
                let rows = |view: &Tensor, row_width: usize| -> Result<Tensor, String> {
                    let row_width = row_width.max(1);
                    let (frames, elements) = (view.dims()[0], view.dims()[1]);
                    if !elements.is_multiple_of(row_width) {
                        return Err(format!(
                            "ring: a frame of {elements} elements holds no whole rows of \
                             {row_width}"
                        ));
                    }
                    view.reshape((frames, elements / row_width, row_width))
                        .map_err(|error| format!("ring: {error}"))
                };
                let (_, keys_view) = self.recurrent(*present as u32, *layer, RING_KEYS)?;
                let keys = rows(&keys_view.clone(), *width as usize)?;
                let (_, pos_view) = self.recurrent(*present as u32, *layer, RING_POSITIONS)?;
                let positions = rows(&pos_view.clone(), ring_lanes(*axes as usize))?;
                Ok(vec![
                    lend_slot(handles, Slot::Bound(keys), Access::Write),
                    lend_slot(handles, Slot::Bound(positions), Access::Write),
                ])
            }
            "token_history" => {
                let batch = self.step()?;
                let history = batch
                    .token_history
                    .clone()
                    .ok_or_else(|| "step lent no token_history".to_owned())?;
                Ok(vec![lend_slot(handles, Slot::Bound(history), Access::Read)])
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

    fn has_replaced(&self, key: &str) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    fn launch_replaced(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Option<&'static str>, String> {
        let Some(replaced) = self.replaced.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(None);
        };
        replaced.launch_reference(key, arguments, handles, &mut self.launched)
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key));
        active && self.has_replaced(key)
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
        for (view, blocks, snapshot) in std::mem::take(&mut self.saved) {
            block_scatter(&view, &blocks, &snapshot).map_err(|error| error.to_string())?;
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

        let saved_planes = std::mem::take(&mut self.saved_planes);
        let mut ref_snapshots: Vec<Tensor> = Vec::new();
        let mut references = Vec::with_capacity(written.len());
        for &handle in written {
            if let Some(saved) = saved_planes.iter().find(|entry| entry.handle == handle) {
                let snap = gather_plane_rows(&saved.plane, &saved.slots, saved.row_elems, &stream)?;
                references.push(ops::operand(&snap).map_err(|error| error.to_string())?);
                ref_snapshots.push(snap);
            } else {
                let tensor = self.tensor(handles, handle)?;
                references.push(ops::operand(tensor).map_err(|error| error.to_string())?);
            }
        }
        let result = ops::comparison::lock(&comparison)
            .compare(key, reference, &references, &stream)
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
                let (name, axis, split): (&str, u32, Split) = decode_borrowed(input)?;
                reply(host.checkpoint_tensor(handles, name, axis, split))
            }
            3 => {
                let (parts,): (Vec<uniserve::base::Part>,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_select(handles, &parts))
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
                host.release_stored(handle);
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
                let (layer, operator): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, layer, operator))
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
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.expert_order(block))
            }
            5 => {
                let (axis, work): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.wait(axis, work)))
            }
            6 => {
                let (kind, args): (&str, StepArgs) = decode_borrowed(input)?;
                reply(host.step_tensors(handles, kind, &args))
            }
            7 => ok_reply(&"cuda"),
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
        if method == 0 {
            let (grid, arguments): ([u64; 3], Vec<Argument>) =
                uniserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
            check_operator_arguments(handles, &arguments)?;
            let mut host = lock(&self.0);
            return Ok(reply(host.launch_module(handles, handle, grid, &arguments)));
        }
        Ok(self.call(handles, handle, method, input))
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
        let ro_sample = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("sample", &[rw_a as u64, rw_b as u64, ro as u64]),
            )
            .expect_err("writing read-only tokens handle must fault");
        assert!(
            matches!(ro_sample, Fault::ReadOnly(h) if h == ro),
            "{ro_sample:?}"
        );

        let ro_present = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input(
                    "paged_attention",
                    &[
                        ro as u64,
                        ro as u64,
                        ro as u64,
                        ro as u64,
                        ro as u64, // present must be Write
                        0,
                        0,
                        16,
                        rw_a as u64,
                    ],
                ),
            )
            .expect_err("read-only present handle must fault");
        assert!(
            matches!(ro_present, Fault::ReadOnly(h) if h == ro),
            "{ro_present:?}"
        );

        // 2. Read-write or write-write aliasing must fault with `Aliased`.
        let rw_alias = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input("sample", &[rw_a as u64, ro as u64, rw_a as u64]),
            )
            .expect_err("aliasing logits and tokens must fault");
        assert!(
            matches!(rw_alias, Fault::Aliased(h) if h == rw_a),
            "{rw_alias:?}"
        );

        let ww_alias = objects
            .dispatch_object(
                0,
                dev,
                6,
                &step_input(
                    "topk_softmax:layers.0",
                    &[ro as u64, 2, 1, rw_a as u64, rw_a as u64],
                ),
            )
            .expect_err("write-write aliasing ids and weights must fault");
        assert!(
            matches!(ww_alias, Fault::Aliased(h) if h == rw_a),
            "{ww_alias:?}"
        );

        // 3. Wrong-interface and nonexistent handles must fault cleanly.
        let wrong_iface = objects
            .dispatch_object(0, dev, 6, &step_input("embedding", &[checkpoint as u64]))
            .expect_err("checkpoint handle passed as tensor must fault");
        assert!(
            matches!(wrong_iface, Fault::WrongInterface { .. }),
            "{wrong_iface:?}"
        );

        let missing = objects
            .dispatch_object(0, dev, 6, &step_input("embedding", &[999_999]))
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
            &step_input(
                "moe_unpermute",
                &[ro as u64, ro as u64, ro as u64, rw_b as u64],
            ),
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
