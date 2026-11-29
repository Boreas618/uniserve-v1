//! CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
//! `RequestStore`), update-comparison hooks, and runtime-backed step operations for [`TensorHost`].
//!
//! Contract between Wasm `Kernel` operators and native core step operations:
//! - Operator resolution (`evoserve::call`) always resolves through registered WebAssembly `Kernel`
//!   implementations (`evoserve-builtins` or the deployment module). Pure compute kernels compile
//!   and launch device modules directly via `Device::compile_module` and `Module::launch`.
//! - The step's tensors that live outside Wasm linear memory (contexts' fields and pages, live
//!   rows, expert load, the sampling record, token history) are lent by the `Device` and `Tensor`
//!   methods that name them.
//! - Every tensor handle read or written through `Device`, `Tensor`, or `Module` is
//!   verified through `evoserve_core::Handles::borrow` (enforcing handle existence, interface
//!   identity, read/write access rights, and non-aliasing) before native execution runs.

use std::sync::{Arc, Mutex};

use evoserve::checkpoint::Layout;
use evoserve::interface::Interface;
use evoserve::mesh::{Axis, DeviceMesh, Split};
use evoserve::objects::{
    CheckpointObject, DeviceObject, GraphObject, ModuleObject, RequestStoreObject, TensorObject,
};
use nn::TokenBatch;
use platform::nccl::{Fill, Reservation};
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, Koid, ObjectEntry, Objects,
    OperatorBackend, check_operator_arguments, decode_borrowed, koid, module_extra_borrows,
    ok_reply, reply, tensor_extra_borrows,
};
use service::lock;
use tensor::{DType, Device, Shape, Tensor};

use super::super::compute::Issue;
use super::derived::{RecordedArg, RecordedSource, ViewOp, bytes_origin};
use super::files::{holds, host_tensor, read_bytes_of};
use super::{
    FIELD, Overwritten, PAGES, PlaneSnapshot, Slot, StoredRead, TensorHost, adopt_slot, code,
    contiguous_strides, derive_slot, dtype, is_cuda_device, lend_slot, rebind_slot, record_field,
    slot_ref,
};

fn axis_of(code: u32) -> Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no mesh axis has the code {code}"))
}

/// The fill of a symmetric buffer whose code (`collective::Fill::code`) is `code`.
fn fill_of(code: (u32, u32)) -> Result<Fill, String> {
    match evoserve::compute::collective::Fill::of(code) {
        Some(evoserve::compute::collective::Fill::Zero) => Ok(Fill::Zero),
        Some(evoserve::compute::collective::Fill::Bits16(bits)) => Ok(Fill::Bits16(bits)),
        Some(evoserve::compute::collective::Fill::Bits32(bits)) => Ok(Fill::Bits32(bits)),
        None => Err(format!("no symmetric buffer fill has the code {code:?}")),
    }
}

fn live_tokens<'a>(batch: &'a TokenBatch, mesh: &DeviceMesh) -> Option<&'a Tensor> {
    match mesh.sequence.parts {
        1 => batch.live_tokens.as_ref(),
        _ => None,
    }
}

fn state_elements(
    overwritten: &[Overwritten],
    (present, identity): (u32, Option<Koid>),
    _layer: u64,
    field: &str,
) -> Result<usize, String> {
    overwritten
        .iter()
        .find(|context| Some(context.present) == identity)
        .and_then(|context| {
            let index = context.fields.iter().position(|name| *name == field)?;
            context.elements.get(index).copied()
        })
        .ok_or_else(|| format!("tensor {present} is the half of no context keeping `{field}`"))
}

/// The pages a lent I64 page column names, read on the host as their `u64` byte offsets: each
/// page once, [`nn::NO_PAGE`] (no page) and any page whose state of `bytes` does not end inside
/// the arena's `arena_bytes` left out.
fn named_pages(column: &Tensor, bytes: u64, arena_bytes: u64) -> Result<Vec<u64>, String> {
    let mut pages: Vec<u64> = column
        .to_device(&Device::Cpu)
        .and_then(|column| column.to_vec1::<i64>())
        .map_err(|error| format!("reading the pages: {error}"))?
        .into_iter()
        .filter_map(|page| u64::try_from(page).ok())
        .filter(|&page| {
            page.checked_add(bytes)
                .is_some_and(|end| end <= arena_bytes)
        })
        .collect();
    pages.sort_unstable();
    pages.dedup();
    Ok(pages)
}

/// The device copies between the state of each of `pages` in `arena`, the field's 1-D view of
/// the device arena, `elements` wide from the page's byte offset, and row `i` of `snapshot`,
/// `[pages.len(), elements]` contiguous: from the arena into the snapshot when `keep`, back
/// otherwise. Plain device copies, so keeping and restoring states needs no compiled module and
/// no host upload.
fn page_copies(
    arena: &Tensor,
    pages: &[u64],
    snapshot: &Tensor,
    keep: bool,
) -> Result<platform::CopyBatch, String> {
    let lease = |tensor: &Tensor| -> Result<platform::Lease, String> {
        let operand = ops::operand(tensor).map_err(|error| error.to_string())?;
        operand
            .lease()
            .cloned()
            .ok_or_else(|| "a state over memory no owner lent".to_owned())
    };
    let (base, rows) = (lease(arena)?, lease(snapshot)?);
    let arena_at = ops::operand(arena)
        .map_err(|error| error.to_string())?
        .ptr()
        .address();
    let rows_at = ops::operand(snapshot)
        .map_err(|error| error.to_string())?
        .ptr()
        .address();
    let element = arena
        .dtype()
        .size_in_bytes()
        .ok_or_else(|| "a state of no whole-byte elements".to_owned())? as u64;
    let bytes = snapshot.dims().get(1).copied().unwrap_or(0) as u64 * element;
    let mut copies = platform::CopyBatch::new();
    for (row, &page) in pages.iter().enumerate() {
        let failed = |error: platform::Error| error.to_string();
        let state = base.narrow(arena_at + page, bytes).map_err(failed)?;
        let kept = rows
            .narrow(rows_at + row as u64 * bytes, bytes)
            .map_err(failed)?;
        let (destination, source) = if keep { (kept, state) } else { (state, kept) };
        copies.push(destination, source).map_err(failed)?;
    }
    Ok(copies)
}

/// The lease of the `bytes` from byte `offset` of `tensor`'s memory.
fn tensor_span(tensor: &Tensor, offset: u64, bytes: u64) -> Result<platform::Lease, String> {
    let operand = ops::operand(tensor).map_err(|error| error.to_string())?;
    let lease = operand
        .lease()
        .ok_or_else(|| "a tensor over memory no owner lent".to_owned())?;
    lease
        .narrow(operand.ptr().address() + offset, bytes)
        .map_err(|error| error.to_string())
}

/// Keeps the states of `pages` of `arena`, each `elements` wide, on `stream`.
fn page_snapshot(
    arena: &Tensor,
    pages: &[u64],
    elements: usize,
    stream: &platform::Stream,
) -> Result<Tensor, String> {
    let snapshot =
        ops::empty((pages.len(), elements), arena.dtype()).map_err(|error| error.to_string())?;
    // Every source is one page's state inside the arena and every destination a row of the
    // snapshot allocated above, disjoint from one another, read and written in stream order
    // behind the forward's work on `stream`.
    let copies = page_copies(arena, pages, &snapshot, true)?;
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
    Ok(snapshot)
}

/// Writes `snapshot`, which [`page_snapshot`] kept of `pages`, back into `arena` on `stream`.
fn page_scatter(
    arena: &Tensor,
    pages: &[u64],
    snapshot: &Tensor,
    stream: &platform::Stream,
) -> Result<(), String> {
    // `pages` holds each page once and the base places pages disjoint, so the destinations are
    // disjoint states of the arena; the sources are the snapshot's rows, written before in
    // stream order.
    let copies = page_copies(arena, pages, snapshot, false)?;
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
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
        let mut host = vec![0_u32; count];
        let from = tensor_span(slots, 0, (count * std::mem::size_of::<u32>()) as u64)?;
        platform::copy_to_host(bytemuck::cast_slice_mut(&mut host), &from, stream)
            .map_err(|error| error.to_string())?;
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
    let row_bytes = (row_elems * width) as u64;
    // `slot < total_rows` was verified by `active_plane_slots`.
    let mut copies = platform::CopyBatch::new();
    for (i, &slot) in slots.iter().enumerate() {
        let to = tensor_span(&snapshot, i as u64 * row_bytes, row_bytes)?;
        let from = tensor_span(plane, slot as u64 * row_bytes, row_bytes)?;
        copies.push(to, from).map_err(|error| error.to_string())?;
    }
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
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
    let row_bytes = (row_elems * width) as u64;
    // `slot < total_rows` and `snapshot` holds `slots.len()` contiguous rows.
    let mut copies = platform::CopyBatch::new();
    for (i, &slot) in slots.iter().enumerate() {
        let to = tensor_span(plane, slot as u64 * row_bytes, row_bytes)?;
        let from = tensor_span(snapshot, i as u64 * row_bytes, row_bytes)?;
        copies.push(to, from).map_err(|error| error.to_string())?;
    }
    drop(copies.submit(stream).map_err(|error| error.to_string())?);
    Ok(())
}

impl TensorHost {
    /// Registers CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`,
    /// `Graph`, `RequestStore`), profiler/comparison hooks, and probe brackets into [`Objects`].
    ///
    /// The device is a service every module instance of the store is lent when it starts. The
    /// checkpoint is lent to a model for the call that opens it, and lent on to a kernel of the
    /// other module that a load in that call resolves to.
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = crate::stats::objects();
        objects.register_backend(CheckpointBackend(Arc::clone(&host)));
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
        (objects, host)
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
        layout: evoserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err(format!(
                "load_format = \"dummy\" does not read checkpoint weight `{name}`"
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
        layout: evoserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        let (tensor, origin) = self.load_read(&read, (shape, dtype), layout)?;
        let slot = match origin {
            Some(origin) => Slot::Opened(tensor, origin),
            None => Slot::Bound(tensor),
        };
        Ok(adopt_slot(handles, slot, Access::Read))
    }

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[evoserve::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: evoserve::checkpoint::Layout,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        // A read that states no extents is viewed in its parts' own (`Weights::concat`).
        let stated = Some(shape).filter(|shape| !shape.is_empty());
        self.adopt_read(
            handles,
            StoredRead::Select(parts.to_vec()),
            (stated, dtype),
            layout,
        )
    }

    fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        super::block_mesh(self.blocks.as_ref(), block)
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
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => tensor.dims().to_vec(),
            Some(Slot::Pending(pending)) => pending.meta.dims().to_vec(),
            Some(Slot::Declared { shape, .. }) => shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u32, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => code(tensor.dtype()),
            Some(Slot::Pending(pending)) => code(pending.meta.dtype()),
            Some(Slot::Declared { dtype, .. }) => code(*dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    fn tensor_strides(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u64>, String> {
        let strides = match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => tensor.stride().to_vec(),
            Some(Slot::Pending(pending)) => pending.meta.stride().to_vec(),
            Some(Slot::Declared { shape, .. }) => contiguous_strides(shape),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(strides.into_iter().map(|s| s as u64).collect())
    }

    fn tensor_offset(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u64, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => {
                Ok(tensor.layout().start_offset() as u64)
            }
            Some(Slot::Pending(pending)) => Ok(pending.meta.layout().start_offset() as u64),
            Some(Slot::Declared { .. }) => Ok(0),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    pub(super) fn tensor_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element: u32,
    ) -> Result<u32, String> {
        let dims: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let element_dtype = dtype(element)?;
        if self.opening {
            let seq = self.open_tensors;
            self.open_tensors += 1;
            let key = format!("open_tensor_{seq}");
            if let Some(cached) = self.opened.get(&key).cloned() {
                return Ok(adopt_slot(handles, Slot::Bound(cached), Access::Write));
            }
            if self.loader.is_some() {
                let pending = self.derived.new_buffer(&dims, element_dtype, Some(key))?;
                return Ok(adopt_slot(
                    handles,
                    Slot::Pending(Box::new(pending)),
                    Access::Write,
                ));
            }
            let handle = adopt_slot(
                handles,
                Slot::Declared {
                    shape: dims,
                    dtype: element_dtype,
                },
                Access::Write,
            );
            self.open_tensor_handles.insert(handle, key);
            return Ok(handle);
        }
        Ok(adopt_slot(
            handles,
            Slot::Declared {
                shape: dims,
                dtype: element_dtype,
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
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let element_dtype = dtype(element)?;
        if self.opening {
            let seq = self.open_tensors;
            self.open_tensors += 1;
            let key = format!("open_tensor_{seq}");
            let origin = bytes_origin(b"host", element_dtype, &shape, bytes);
            if let Some(cached) = self.opened.get(&key).cloned() {
                return Ok(adopt_slot(
                    handles,
                    Slot::Opened(cached, origin),
                    Access::Write,
                ));
            }
            let made = host_tensor(&shape, element_dtype, bytes)?;
            self.opened.insert(key, made.clone());
            return Ok(adopt_slot(
                handles,
                Slot::Opened(made, origin),
                Access::Write,
            ));
        }
        let made = host_tensor(&shape, element_dtype, bytes)?;
        Ok(adopt_slot(handles, Slot::Bound(made), Access::Write))
    }

    /// A host F32 tensor of each of `shapes`, holding in turn the normal draws of one generator
    /// seeded with `seed` (`evoserve::noise`): for each shape, its uniforms drawn in order where
    /// the previous draw left the generator, then each group of sixteen transformed on the
    /// host's threads; the values the module's own generator draws.
    fn tensor_normal(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
        seed: u64,
    ) -> Result<Vec<u32>, String> {
        let mut generator = evoserve::noise::Mt19937::new(seed);
        let mut drawn = Vec::with_capacity(shapes.len());
        for shape in shapes {
            let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
            let count: usize = shape.iter().product();
            if count < 16 {
                return Err(format!(
                    "normal draws of {count} elements: the grouped transform draws at least 16"
                ));
            }
            let mut values = generator.uniforms(count);
            let tail = generator.tail(count);
            evoserve::noise::transform(&mut values, tail.as_ref(), |groups| {
                let threads = std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(NOISE_THREADS);
                let share = groups.len().div_ceil(threads).max(1);
                std::thread::scope(|scope| {
                    for part in groups.chunks_mut(share) {
                        scope.spawn(|| part.iter_mut().for_each(evoserve::noise::box_muller));
                    }
                });
            });
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let made = host_tensor(&shape, DType::F32, &bytes)?;
            let slot = if self.opening && self.loader.is_some() {
                Slot::Opened(made, bytes_origin(b"normal", DType::F32, &shape, &bytes))
            } else {
                Slot::Bound(made)
            };
            drawn.push(adopt_slot(handles, slot, Access::Write));
        }
        Ok(drawn)
    }

    /// Applies a pure view transformation to `tensor`, preserving pending open-time buffers and
    /// cryptographic origin digests whenever the view shares storage with its source.
    fn derive_view(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        op: ViewOp,
        apply: impl Fn(&Tensor) -> Result<Tensor, String>,
    ) -> Result<u32, String> {
        if let Some(Slot::Pending(pending)) = slot_ref(handles, tensor)
            && pending.as_bound().is_none()
        {
            let pending = pending.clone();
            let viewed = apply(&pending.meta)?;
            if pending.meta.same_storage(&viewed) {
                return derive_slot(
                    handles,
                    tensor,
                    Slot::Pending(Box::new(pending.derive(op, viewed))),
                );
            }
        }
        if let Some(Slot::Opened(base, origin)) = slot_ref(handles, tensor) {
            let (base, origin) = (base.clone(), *origin);
            let viewed = apply(&base)?;
            let slot = if base.same_storage(&viewed) {
                Slot::Opened(viewed, origin)
            } else {
                Slot::Bound(viewed)
            };
            return derive_slot(handles, tensor, slot);
        }
        let base = self.storage_or_read(handles, tensor)?;
        let viewed = apply(&base)?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    pub(super) fn tensor_reshape(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let handle = self.derive_view(handles, tensor, ViewOp::Reshape(shape.clone()), |t| {
            t.reshape(Shape::from(shape.clone()))
                .map_err(|error| format!("reshaping tensor {tensor}: {error}"))
        })?;
        if let Some(plane) =
            koid(handles, tensor).and_then(|of| self.index_planes.get(&of).cloned())
            && let Some(view) = koid(handles, handle)
        {
            self.index_planes.insert(view, plane);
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
        let (axis, start, len) = (axis as usize, start as usize, len as usize);
        self.derive_view(handles, tensor, ViewOp::Narrow { axis, start, len }, |t| {
            t.narrow(axis, start, len)
                .map_err(|error| format!("narrowing tensor {tensor}: {error}"))
        })
    }

    fn tensor_transpose(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        first: u32,
        second: u32,
    ) -> Result<u32, String> {
        let (first, second) = (first as usize, second as usize);
        self.derive_view(handles, tensor, ViewOp::Transpose(first, second), |t| {
            t.transpose(first, second)
                .map_err(|error| format!("transposing tensor {tensor}: {error}"))
        })
    }

    fn tensor_permute(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        dims: &[u32],
    ) -> Result<u32, String> {
        let dims: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
        self.derive_view(handles, tensor, ViewOp::Permute(dims.clone()), |t| {
            t.permute(dims.clone())
                .map_err(|error| format!("permuting tensor {tensor}: {error}"))
        })
    }

    fn tensor_broadcast_as(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
        self.derive_view(handles, tensor, ViewOp::BroadcastAs(shape.clone()), |t| {
            t.broadcast_as(Shape::from(shape.clone()))
                .map_err(|error| format!("broadcasting tensor {tensor}: {error}"))
        })
    }

    fn tensor_view_as(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        element: u32,
    ) -> Result<u32, String> {
        // The view is the source's storage read as `element`: the source's strides and start
        // restated in the new element size, over the source's allocation, which it keeps alive,
        // and reaching no byte the source does not (`Tensor::view`). Derived from the source's
        // handle, it has no more access than the source, and a view of a lent tensor ends with
        // the call that lent it.
        let target_dtype = dtype(element)?;
        self.derive_view(handles, tensor, ViewOp::ViewAs(target_dtype), |t| {
            t.view(target_dtype).map_err(|error| {
                format!("viewing tensor {tensor} as another element type: {error}")
            })
        })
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

    /// `Tensor::copy_from`: the elements of `from` copied into `to`, converted to `to`'s
    /// element type. `to` keeps its shape, which `from` must have, and its own storage: a
    /// declared tensor gets storage of its declared shape and element type first, so the
    /// source's storage never becomes the target's (a read-only source never becomes a
    /// writable tensor), and a lent target is written where it is.
    ///
    /// A host source copied into a declared tensor while the model opens is published as a
    /// constant of the weight store instead: new retained storage holding the source's bytes.
    fn copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        if let Some((present, _)) = self.rows
            && Some(present) == koid(handles, to)
        {
            let _ = self.resolve_tensor(handles, from)?;
            if let Some((_, kept)) = &mut self.rows {
                *kept = Some(from);
            }
            return Ok(());
        }
        // During trap-recovery reload (`self.opening && self.loader.is_none()`), a cached
        // device tensor returned by `tensor_temporary` already holds the initialized bytes from
        // the original `open`; avoid overwriting it (especially when recovery runs inside a meta
        // examine context).
        if self.opening
            && self.loader.is_none()
            && let Some(dst) = slot_ref(handles, to).and_then(Slot::as_bound)
            && is_cuda_device(dst.device())
        {
            return Ok(());
        }

        // Open-time pending destination: publish pristine host->device copies as retained
        // constants immediately, and record provenance-tracked copies lazily for `finalize_open`.
        if self.opening
            && self.loader.is_some()
            && let Some(Slot::Pending(to_pending)) = slot_ref(handles, to)
            && to_pending.as_bound().is_none()
        {
            let to_pending = to_pending.clone();
            let to_shape = to_pending.meta.dims().to_vec();
            let to_dtype = to_pending.meta.dtype();

            let from_slot = slot_ref(handles, from).cloned();
            match from_slot {
                Some(Slot::Bound(src) | Slot::Opened(src, _))
                    if matches!(src.device(), Device::Cpu)
                        && to_pending.views.is_empty()
                        && self.derived.is_pristine(to_pending.buffer) =>
                {
                    if src.dims() != to_shape.as_slice() {
                        return Err(format!(
                            "copy_from: tensor {from} of {:?} into tensor {to} of {to_shape:?}",
                            src.dims()
                        ));
                    }
                    let typed = src
                        .to_dtype(to_dtype)
                        .map_err(|error| format!("copy to dtype: {error}"))?;
                    let bytes = read_bytes_of(&typed)?;
                    let origin = bytes_origin(b"const", to_dtype, typed.dims(), &bytes);
                    let published = self
                        .loader()?
                        .constant(
                            &format!("open.const.{to}"),
                            to_dtype,
                            typed.shape(),
                            &bytes,
                            "package::open",
                        )
                        .map_err(|error| format!("publish constant: {error}"))?;
                    self.derived.bind_direct(
                        to_pending.buffer,
                        published.clone(),
                        origin,
                        &mut self.opened,
                    );
                    return rebind_slot(handles, to, Slot::Opened(published, origin));
                }
                Some(Slot::Opened(src, origin)) => {
                    if src.dims() != to_shape.as_slice() {
                        return Err(format!(
                            "copy_from: tensor {from} of {:?} into tensor {to} of {to_shape:?}",
                            src.dims()
                        ));
                    }
                    if ops::compute::device().ok().flatten().is_none() {
                        let meta_src = if matches!(src.device(), Device::Cpu) {
                            ops::meta_tensor(src.shape().clone(), to_dtype)
                                .map_err(|error| error.to_string())?
                        } else {
                            src.to_dtype(to_dtype)
                                .map_err(|error| format!("copy to dtype: {error}"))?
                        };
                        let dst_op =
                            ops::operand(&to_pending.meta).map_err(|error| error.to_string())?;
                        let src_op = ops::operand(&meta_src).map_err(|error| error.to_string())?;
                        ops::call::<ops::copy_strided::CopyStrided>(ops::copy_strided::Args {
                            source: src_op,
                            destination: dst_op,
                        })
                        .map_err(|error| format!("copy_strided: {error}"))?;
                    }
                    self.derived.record_copy(
                        RecordedSource::Bound {
                            tensor: src,
                            origin,
                        },
                        to_pending.buffer,
                        to_pending.meta,
                        to_pending.views,
                        to_dtype,
                    )?;
                    return Ok(());
                }
                Some(Slot::Pending(from_pending)) => {
                    if from_pending.meta.dims() != to_shape.as_slice() {
                        return Err(format!(
                            "copy_from: tensor {from} of {:?} into tensor {to} of {to_shape:?}",
                            from_pending.meta.dims()
                        ));
                    }
                    if ops::compute::device().ok().flatten().is_none() {
                        let meta_src = from_pending
                            .meta
                            .to_dtype(to_dtype)
                            .map_err(|error| format!("copy to dtype: {error}"))?;
                        let dst_op =
                            ops::operand(&to_pending.meta).map_err(|error| error.to_string())?;
                        let src_op = ops::operand(&meta_src).map_err(|error| error.to_string())?;
                        ops::call::<ops::copy_strided::CopyStrided>(ops::copy_strided::Args {
                            source: src_op,
                            destination: dst_op,
                        })
                        .map_err(|error| format!("copy_strided: {error}"))?;
                    }
                    self.derived.record_copy(
                        RecordedSource::Pending {
                            buffer: from_pending.buffer,
                            meta: from_pending.meta,
                            views: from_pending.views,
                        },
                        to_pending.buffer,
                        to_pending.meta,
                        to_pending.views,
                        to_dtype,
                    )?;
                    return Ok(());
                }
                _ => {}
            }
        }

        let src = self.resolve_tensor(handles, from)?;
        let (shape, element, declared) = match slot_ref(handles, to) {
            Some(Slot::Declared { shape, dtype }) => (shape.clone(), *dtype, true),
            Some(slot) => match slot.as_bound() {
                Some(dst) => (dst.dims().to_vec(), dst.dtype(), false),
                None => {
                    let dst = self.storage(handles, to)?;
                    (dst.dims().to_vec(), dst.dtype(), false)
                }
            },
            None => return Err(format!("no tensor is named {to}")),
        };
        if src.dims() != shape.as_slice() {
            return Err(format!(
                "copy_from: tensor {from} of {:?} into tensor {to} of {shape:?}",
                src.dims()
            ));
        }

        if declared
            && matches!(src.device(), Device::Cpu)
            && let Ok(loader) = self.loader()
        {
            let typed = src
                .to_dtype(element)
                .map_err(|error| format!("copy to dtype: {error}"))?;
            let bytes = read_bytes_of(&typed)?;
            let published = loader
                .constant(
                    &format!("open.const.{to}"),
                    element,
                    typed.shape(),
                    &bytes,
                    "package::open",
                )
                .map_err(|error| format!("publish constant: {error}"))?;
            return self.bind(handles, to, published);
        }

        let dst = self.storage(handles, to)?;
        if matches!(dst.device(), Device::Cpu) {
            // A host tensor's elements are a typed vector that no kernel writes in place: the
            // target takes a copy of its own, never the source's vector.
            let copied = match src.device() {
                Device::Cpu => src.copy(),
                _ => src.to_device(&Device::Cpu),
            }
            .and_then(|copied| copied.to_dtype(element))
            .map_err(|error| format!("copy to the host: {error}"))?;
            return self.bind(handles, to, copied);
        }

        // A host source is moved to the target's device and converted to its element type
        // first; the copy then writes the target's own storage.
        let src = match src.device() {
            Device::Cpu => src
                .to_device(dst.device())
                .map_err(|error| format!("copy to device: {error}"))?,
            _ => src,
        };
        let src = src
            .to_dtype(element)
            .map_err(|error| format!("copy to dtype: {error}"))?;
        let dst_op = ops::operand(&dst).map_err(|error| error.to_string())?;
        let src_op = ops::operand(&src).map_err(|error| error.to_string())?;
        ops::call::<ops::copy_strided::CopyStrided>(ops::copy_strided::Args {
            source: src_op,
            destination: dst_op,
        })
        .map_err(|error| format!("copy_strided: {error}"))
    }

    /// Lends field `name` of layer `layer` of the overwritten context whose present half is
    /// `present` for the step in progress (`evoserve::context::Field`): the requests' span
    /// offsets, lengths, pages of this layer field, checkpoints and checkpoint pages, the field's
    /// view of the device arena (written in place), in a step that keeps a state after each token
    /// the page after each token (handle zero otherwise), and the tokens each request advances
    /// by; with the positions one page of the context holds and the step's span
    /// ([`TokenBatch::span`]).
    ///
    /// While a diagnostic forward compares a generation's kernels, the states of every page the
    /// kernel may write are kept first, so the comparison can put them back.
    fn context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (batch, row, dtype) = self.recurrent(handles, present, layer, name)?;
        let (Some(offsets), Some(lengths), Some(pages), Some(checkpoints), Some(kept)) = (
            &batch.state_offsets,
            &batch.state_lens,
            &batch.state_pages,
            &batch.checkpoints,
            &batch.checkpoint_pages,
        ) else {
            return Err(format!(
                "field `{name}`: the step states no state of its requests"
            ));
        };
        let page = u64::from(batch.page_size);
        let span = batch.span() as u64;
        let queries = batch.queries.clone();

        // A page column holds a row a layer field (`nn::TokenBatch::state_pages`): this field's
        // row is the `[requests]` (or `[tokens]`) column its kernel reads.
        let field_row = |column: &Tensor| {
            column
                .get(row)
                .map_err(|error| format!("field `{name}`: page row {row}: {error}"))
        };
        let pages = field_row(pages)?;
        let kept = field_row(kept)?;
        let token_pages = batch.token_pages.as_ref().map(field_row).transpose()?;
        let arena = self.arena(dtype)?;
        let lent = [
            offsets.clone(),
            lengths.clone(),
            pages,
            checkpoints.clone(),
            kept,
            arena,
        ];

        // While a diagnostic forward compares a generation's kernels, the states of every page the
        // kernel may write (each request's page, its checkpoint's, and in a verification the
        // page after each token) are kept first, on the device from the lent columns, so the
        // comparison puts them back before the other side runs.
        if !self.lent.is_empty() {
            let identity = koid(handles, present);
            let elements = state_elements(&self.overwritten, (present, identity), layer, name)?;
            let element = dtype
                .size_in_bytes()
                .ok_or_else(|| format!("field `{name}`: a state of no whole-byte elements"))?;
            let arena_bytes = (lent[5].elem_count() * element) as u64;
            let state_bytes = (elements * element) as u64;
            let mut held = Vec::new();
            for column in [Some(&lent[2]), Some(&lent[4]), token_pages.as_ref()]
                .into_iter()
                .flatten()
            {
                held.extend(
                    named_pages(column, state_bytes, arena_bytes)
                        .map_err(|error| format!("field `{name}`: {error}"))?,
                );
            }
            held.sort_unstable();
            held.dedup();
            let stream = ops::comparison::current()
                .map(|(_, stream)| stream)
                .ok_or_else(|| format!("field `{name}`: a comparison lends no stream"))?;
            let snapshot = page_snapshot(&lent[5], &held, elements, &stream)
                .map_err(|error| format!("field `{name}`: keeping the states: {error}"))?;
            self.saved.push((lent[5].clone(), held, snapshot));
        }

        let [offsets, lengths, pages, checkpoints, kept, arena] = lent;
        let tensors = [
            Some(offsets),
            Some(lengths),
            Some(pages),
            Some(checkpoints),
            Some(kept),
            Some(arena),
            token_pages,
            Some(queries),
        ];
        let lent = FIELD.lend(tensors, |tensor, access| {
            lend_slot(handles, Slot::Bound(tensor), access)
        });
        Ok((lent, vec![page, span]))
    }

    /// Lends field `name` of layer `layer` of the appended context whose present half is
    /// `present` for the step in progress (`evoserve::context::Pages`): the field of every page of
    /// the arena's view the layer addresses (written in place), its pages at the stride of the
    /// context's alignment, each page's scale when the arena keeps the field in E4M3 (handle zero
    /// otherwise), the pages' written flags, the layer's page table of the rows, their lengths,
    /// span offsets and query counts, the layer's slot of each token, the kernel workspace and
    /// the writable bits of the rows' blocks; with the positions one block holds and the step's
    /// span.
    ///
    /// The field is the one the model declared under `name`, whichever its place among the
    /// context's fields. While a diagnostic forward compares a generation's kernels, the rows of a
    /// contiguous field the step's tokens may write are kept first, so the comparison can put
    /// them back.
    fn context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let (batch, pages, _) = self.pages(handles, present)?;
        let layer = layer as usize;
        let (view, written, scales) = pages
            .field(layer, name)
            .map_err(|error| error.to_string())?;
        let table = pages.table(layer).map_err(|error| error.to_string())?;
        let slots = pages
            .slots
            .as_ref()
            .ok_or_else(|| format!("the appended context's field `{name}` is lent no cache slots"))?
            .get(layer)
            .map_err(|error| format!("the cache slots of layer {layer}: {error}"))?;
        let numbers = vec![u64::from(pages.positions), batch.span() as u64];
        let part = pages
            .layout
            .part(name)
            .ok_or_else(|| format!("the appended context keeps no field `{name}`"))?;
        let ratio = part.every as usize;

        let tensors = [
            Some(view),
            scales,
            Some(written),
            Some(table),
            Some(batch.seq_lens.clone()),
            Some(batch.query_offsets.clone()),
            Some(batch.queries.clone()),
            Some(slots.clone()),
            Some(pages.workspace.clone()),
            Some(pages.writable.clone()),
        ];
        let lent = PAGES.lend(tensors, |tensor, access| {
            lend_slot(handles, Slot::Bound(tensor), access)
        });
        // A field kept once every several positions is written by the model's own kernels at
        // rows it computes from the tables; a diagnostic forward keeps the rows its tokens' slots
        // address first.
        if ratio > 1
            && let Some(keys) = koid(handles, lent[0])
        {
            self.index_planes.insert(keys, (slots, ratio));
        }
        Ok((lent, numbers))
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
        if operand(&sums)?.ptr() != operand(&exchange.combined)?.ptr() {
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
        // Each module instance holds its own handle of a compiled module, in its own table: of
        // the handles kept for the key, the one this instance holds is the one that names the
        // module in its table.
        let held = self
            .module_handles
            .entry(module.key().to_string())
            .or_default();
        let own = held.iter().copied().find(|&handle| {
            handles
                .check(handle, Objects::MODULE_INTERFACE, Access::Read)
                .ok()
                .and_then(ObjectEntry::downcast_ref::<ops::compute::Module>)
                .is_some_and(|named| named.key() == module.key())
        });
        if let Some(handle) = own {
            handles
                .replace_object(handle, ObjectEntry::Payload(Box::new(module)))
                .map_err(|fault| fault.to_string())?;
            return Ok(handle);
        }
        let handle = handles
            .lend(
                Objects::MODULE_INTERFACE,
                ObjectEntry::Payload(Box::new(module)),
                registry::Extent::whole(),
                Access::Read,
                registry::Term::Mount,
            )
            .map_err(|fault| fault.to_string())?;
        held.push(handle);
        Ok(handle)
    }

    fn launch_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.issue_module(handles, module, grid, arguments, Issue::Launch)
            .map(|_| ())
    }

    /// Starts `module` beside the forward (`compute::start`): the value names it to
    /// [`TensorHost::finish`].
    fn start_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<u32, String> {
        let started = self.issue_module(handles, module, grid, arguments, Issue::Start)?;
        u32::try_from(started).map_err(|_| format!("started launch {started} has no handle"))
    }

    /// Orders the forward after the launch [`TensorHost::start_module`] named `started`.
    fn finish(&self, started: u32) -> Result<(), String> {
        ops::compute::finish(started as usize)
            .map_err(|error| format!("finishing a started launch: {error}"))
    }

    /// Attempts to lazily record an open-time `Module::launch` writing only unfinalized pending
    /// buffers from provenance-tracked inputs. Returns `Ok(true)` when recorded (deferring GPU
    /// execution to `finalize_open` on a Storage Server miss), or `Ok(false)` to fall through to
    /// immediate execution.
    fn try_record_launch(
        &mut self,
        handles: &Handles<ObjectEntry>,
        module: &ops::compute::Module,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<bool, String> {
        let mut recorded = Vec::with_capacity(arguments.len());
        let mut writes_pending = false;

        for argument in arguments {
            match argument {
                Argument::Read(handle) => match slot_ref(handles, *handle) {
                    Some(Slot::Opened(tensor, origin)) => {
                        recorded.push(RecordedArg::Read(RecordedSource::Bound {
                            tensor: tensor.clone(),
                            origin: *origin,
                        }));
                    }
                    Some(Slot::Pending(pending)) => {
                        recorded.push(RecordedArg::Read(RecordedSource::Pending {
                            buffer: pending.buffer,
                            meta: pending.meta.clone(),
                            views: pending.views.clone(),
                        }));
                    }
                    _ => return Ok(false),
                },
                Argument::Write(handle) => match slot_ref(handles, *handle) {
                    Some(Slot::Pending(pending)) if pending.as_bound().is_none() => {
                        writes_pending = true;
                        recorded.push(RecordedArg::Write {
                            buffer: pending.buffer,
                            meta: pending.meta.clone(),
                            views: pending.views.clone(),
                        });
                    }
                    _ => return Ok(false),
                },
                Argument::Clobber(handle) => match slot_ref(handles, *handle) {
                    Some(Slot::Pending(pending)) if pending.as_bound().is_none() => {
                        writes_pending = true;
                        recorded.push(RecordedArg::Clobber {
                            buffer: pending.buffer,
                            meta: pending.meta.clone(),
                            views: pending.views.clone(),
                        });
                    }
                    _ => return Ok(false),
                },
                Argument::Integer(value) => recorded.push(RecordedArg::Integer(*value)),
                Argument::Float(value) => recorded.push(RecordedArg::Float(*value)),
                _ => return Ok(false),
            }
        }
        if !writes_pending {
            return Ok(false);
        }

        // Under a meta context (profile / `open_keys` pass), issue the no-op meta launch so the
        // context still records every packing kernel key ahead of device compilation.
        if ops::compute::device().ok().flatten().is_none() {
            let meta_device = ops::meta();
            super::super::compute::launch(
                module,
                grid,
                arguments,
                Issue::Launch,
                |handle, _written| match slot_ref(handles, handle) {
                    Some(Slot::Pending(pending)) => Ok(pending.meta.clone()),
                    Some(Slot::Opened(tensor, _)) => {
                        if matches!(tensor.device(), Device::Cpu) {
                            tensor
                                .to_device(&meta_device)
                                .map_err(|error| format!("moving host operand {handle}: {error}"))
                        } else {
                            Ok(tensor.clone())
                        }
                    }
                    _ => Err(format!("missing recorded operand {handle}")),
                },
            )?;
        }

        self.derived.record_launch(module.clone(), grid, recorded)?;
        Ok(true)
    }

    /// Issues `module` over `grid` with `arguments` as `issue` states, each tensor handle
    /// resolved to the tensor it names; a started launch's value, zero for a launch.
    fn issue_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
        issue: Issue,
    ) -> Result<usize, String> {
        self.launched += 1;
        let held = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?
            .downcast_ref::<ops::compute::Module>()
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;

        if self.opening
            && self.loader.is_some()
            && issue == Issue::Launch
            && self.try_record_launch(handles, &held, grid, arguments)?
        {
            return Ok(0);
        }

        let active_device = match ops::compute::device() {
            Ok(Some(id)) => Some(ops::cuda(id.0 as usize)),
            Ok(None) => Some(ops::meta()),
            Err(_) => None,
        };
        super::super::compute::launch(&held, grid, arguments, issue, |handle, written| {
            let tensor = if written {
                self.storage(handles, handle)?
            } else {
                self.resolve_tensor(handles, handle)?
            };
            if matches!(tensor.device(), Device::Cpu) {
                // A kernel reads a host tensor from a device copy of it; what it wrote into
                // such a copy would be lost, so a host tensor is no written argument.
                if written {
                    return Err(format!(
                        "tensor {handle} is on the host, which a kernel cannot write in place"
                    ));
                }
                if let Some(device) = &active_device {
                    return tensor.to_device(device).map_err(|error| {
                        format!("moving host operand {handle} to device: {error}")
                    });
                }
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
            if let Argument::Write(handle) | Argument::Clobber(handle) = argument {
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

    /// The ranks the symmetric buffers of axis `axis` span (`collective::symmetric_ranks`),
    /// reserving none; `None` when the axis's communicator has no heap of symmetric buffers.
    fn symmetric_ranks(&self, axis: u32) -> Result<Option<u64>, String> {
        let axis = axis_of(axis)?;
        let mut ranks = None;
        self.along(axis, || {
            ranks = ops::collective::symmetric_ranks();
            Ok(())
        })?;
        Ok(ranks)
    }

    /// The symmetric buffer `name` of axis `axis` (`collective::symmetric`), reserved with
    /// `bytes` of every rank's memory filled as `fill` states and `local_bytes` of the rank's own
    /// ([`ops::collective::symmetric`]): its unicast and multicast ranges, every rank's memory
    /// side by side (`[ranks · bytes]`) and the rank's own memory, lent writable as U8 tensors
    /// over the communicator's addresses (meta tensors under a meta context), with the rank's
    /// place; `None` when the axis's communicator has no heap of symmetric buffers.
    fn symmetric(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: u32,
        name: &str,
        (bytes, local_bytes, fill): (u64, u64, (u32, u32)),
    ) -> Result<Option<(Vec<u32>, u64, u64)>, String> {
        let axis = axis_of(axis)?;
        let reservation = Reservation {
            bytes: usize::try_from(bytes).map_err(|_| format!("{bytes} bytes overflow"))?,
            local_bytes: usize::try_from(local_bytes)
                .map_err(|_| format!("{local_bytes} local bytes overflow"))?,
            fill: fill_of(fill)?,
        };
        let mut found = Ok(None);
        self.along(axis, || {
            found = ops::collective::symmetric(name, reservation)
                .map(|window| window.zip(ops::collective::split()));
            Ok(())
        })?;
        let found = found.map_err(|error| {
            format!("reserving symmetric buffer `{name}` along {axis:?}: {error}")
        })?;
        let Some((window, (rank, ranks))) = found else {
            return Ok(None);
        };

        let device = match ops::compute::device() {
            Ok(Some(id)) => Some(ops::cuda(id.0 as usize)),
            _ => None,
        };
        // Each tensor holds the lease of its range, which the communicator's destruction waits
        // for; a meta context lends meta tensors at the same addresses.
        let lend = |lease: &platform::Lease, address: u64, bytes: usize| {
            let lent = match &device {
                Some(device) => lease
                    .narrow(address, bytes as u64)
                    .map_err(ops::Error::from)
                    .and_then(|lease| ops::retained(&lease, bytes, DType::U8, device)),
                None => ops::meta_at(address, bytes, DType::U8),
            };
            lent.map_err(|error| format!("lending symmetric buffer `{name}`: {error}"))
        };
        let tensors = [
            lend(&window.peers_lease, window.unicast, window.bytes)?,
            lend(&window.multicast_lease, window.multicast, window.bytes)?,
            lend(
                &window.peers_lease,
                window.peers,
                window.ranks * window.bytes,
            )?,
            lend(&window.local_lease, window.local, window.local_bytes)?,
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
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        self.saved_planes.clear();
        let written = &self.outputs(handles, written);
        // A clobbered tensor is lent and restored as every written one, and compared as none.
        let results: Vec<bool> = written
            .iter()
            .map(|handle| !clobbered.contains(handle))
            .collect();
        let mut operands = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = self.storage(handles, handle)?;
            if let Some((slots_tensor, ratio)) =
                koid(handles, handle).and_then(|of| self.index_planes.get(&of).cloned())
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
            .lend(&operands, &results, &stream)
            .map_err(|error| error.to_string())?;

        for (index, handle, tensor) in to_bind {
            let output = &outputs[index];
            // The shadow output is leased from the comparison's region, which the tensor holds.
            let lease = output.lease().ok_or_else(|| {
                "a shadow output of a comparison carries no lease of its region".to_owned()
            })?;
            let lent = ops::retained(lease, tensor.dims(), tensor.dtype(), tensor.device())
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
        let written = &self.outputs(handles, written);
        if !self.saved.is_empty() {
            let stream = ops::comparison::current()
                .map(|(_, stream)| stream)
                .ok_or_else(|| "a comparison lends no stream".to_owned())?;
            for (arena, pages, snapshot) in std::mem::take(&mut self.saved) {
                page_scatter(&arena, &pages, &snapshot, &stream)?;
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
    /// failure is recorded as the diagnostic forward's refusal
    /// (`ops::comparison::Comparison::refuse`), so the forward ends on every rank with the same
    /// launches and the update is refused at its end rather than by a forward one rank abandoned
    /// before a collective the others entered.
    ///
    /// # Errors
    ///
    /// Outside a diagnostic forward, or when no replaced reference covers `key` or it fails: the
    /// reference is what the forward goes on with.
    pub(crate) fn refuse_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        reason: &str,
    ) -> Result<(), String> {
        let (comparison, _) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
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
        self.prepare_compare_call(handles, key, arguments, written)?
            .run()
    }

    /// Runs the replaced reference kernel and captures all comparison operands so the caller can
    /// invoke `ops::comparison::compare` after releasing its own locks and re-entrancy guards.
    pub(crate) fn prepare_compare_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<DeferredCompare, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        let written = &self.outputs(handles, written);

        let Some(reference) = self.launch_replaced(handles, key, arguments)? else {
            return Err(format!("no replaced reference kernel covers `{key}`"));
        };
        self.prepare_compare_written(handles, key, reference, written, &(comparison, stream))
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
        sides: (Result<(), String>, Result<(), String>),
    ) -> Result<(), String> {
        if let Some(deferred) = self.prepare_rerun_call(handles, key, written, sides)? {
            deferred.run()?;
        }
        Ok(())
    }

    /// Prepares the comparison operands for a rerun call so `ops::comparison::compare` can run
    /// after releasing the caller's instance lock and re-entrancy guard.
    pub(crate) fn prepare_rerun_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        written: &[u32],
        (candidate, reference): (Result<(), String>, Result<(), String>),
    ) -> Result<Option<DeferredCompare>, String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a diagnostic forward".to_owned())?;
        reference?;
        if let Err(reason) = candidate {
            self.saved_planes.clear();
            ops::comparison::lock(&comparison).refuse(key, &reason);
            return Ok(None);
        }
        let written = &self.outputs(handles, written);
        self.prepare_compare_written(handles, key, "kept", written, &(comparison, stream))
            .map(Some)
    }

    /// Collects the reference operands and keeps temporary snapshots alive for [`DeferredCompare`].
    fn prepare_compare_written(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        reference: &str,
        written: &[u32],
        (comparison, stream): &(Arc<Mutex<ops::Comparison>>, platform::Stream),
    ) -> Result<DeferredCompare, String> {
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
        Ok(DeferredCompare {
            comparison: Arc::clone(comparison),
            key: key.to_owned(),
            reference: reference.to_owned(),
            references,
            stream: stream.clone(),
            _ref_snapshots: ref_snapshots,
            _saved_planes: saved_planes,
        })
    }
}

/// Prepared operands and snapshots for a post-call `ops::comparison::compare` invocation,
/// executed after releasing `Kernels` locks and re-entrancy tracking.
pub(crate) struct DeferredCompare {
    comparison: Arc<Mutex<ops::Comparison>>,
    key: String,
    reference: String,
    references: Vec<ops::Operand>,
    stream: platform::Stream,
    _ref_snapshots: Vec<Tensor>,
    _saved_planes: Vec<PlaneSnapshot>,
}

impl DeferredCompare {
    pub(crate) fn run(self) -> Result<(), String> {
        let result = ops::comparison::compare(
            &self.comparison,
            &self.key,
            &self.reference,
            &self.references,
            &self.stream,
        )
        .map_err(|error| error.to_string());
        drop(self._ref_snapshots);
        drop(self._saved_planes);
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
    ) -> evoserve::Result<Vec<u8>> {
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
                    Vec<evoserve::base::Part>,
                    Vec<u64>,
                    u32,
                    Layout,
                ) = evoserve::abi::decode(input)?;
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
            6 => ok_reply(&host.drafts),
            7 => ok_reply(&host.acceptance),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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
    ) -> std::result::Result<evoserve::Result<Vec<u8>>, Fault> {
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
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => reply(host.tensor_shape(handles, handle)),
            1 => reply(host.tensor_dtype(handles, handle)),
            2 => {
                let (shape,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_reshape(handles, handle, &shape))
            }
            3 => {
                let (axis, start, len): (u32, u64, u64) = evoserve::abi::decode(input)?;
                reply(host.tensor_narrow(handles, handle, axis, start, len))
            }
            4 => {
                handles.release(handle);
                ok_reply(&())
            }
            5 => {
                let (from,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.copy(handles, handle, from))
            }
            6 => {
                let (axis,): (u32,) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_reduce(handles, axis, handle)))
            }
            7 => {
                let (axis, send): (u32, u32) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_gather(handles, axis, send, handle)))
            }
            8 => {
                let (axis, send): (u32, u32) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.all_to_all(handles, axis, send, handle)))
            }
            9 => {
                let (axis, send): (u32, u32) = evoserve::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.start_all_to_all(handles, axis, send, handle)),
                )
            }
            10 => {
                let (axis, own, first, count): (u32, u64, u64, u64) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    host.start_gather_rows(handles, axis, handle, own, (first, count))
                }))
            }
            11 => {
                let (axis, root): (u32, u32) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.broadcast(handles, axis, handle, root)))
            }
            12 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_field(handles, handle, layer, name))
            }
            13 => reply(host.tensor_strides(handles, handle)),
            14 => reply(host.tensor_offset(handles, handle)),
            15 => {
                let (first, second): (u32, u32) = evoserve::abi::decode(input)?;
                reply(host.tensor_transpose(handles, handle, first, second))
            }
            16 => {
                let (dims,): (Vec<u32>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_permute(handles, handle, &dims))
            }
            17 => {
                let (shape,): (Vec<u64>,) = evoserve::abi::decode(input)?;
                reply(host.tensor_broadcast_as(handles, handle, &shape))
            }
            18 => {
                let (element,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.tensor_view_as(handles, handle, element))
            }
            19 => reply(host.tensor_read_bytes(handles, handle)),
            20 => {
                let (layer, name): (u64, &str) = decode_borrowed(input)?;
                reply(host.context_pages(handles, handle, layer, name))
            }
            21 => {
                let (axis, ids, weights): (u32, u32, u32) = evoserve::abi::decode(input)?;
                reply(
                    axis_of(axis)
                        .and_then(|axis| host.dispatch(handles, axis, (handle, ids, weights))),
                )
            }
            22 => {
                let (axis, sums): (u32, u32) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.combine(handles, axis, (sums, handle))))
            }
            23 => reply(host.content_fields(handles, handle)),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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

    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        _handle: Handle,
        method: u32,
        input: &[u8],
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 | 1 => {
                let (shape, element): (Vec<u64>, u32) = evoserve::abi::decode(input)?;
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
                let (block, _experts, _top, _intermediate, _hidden): (&str, u32, u32, u32, u32) =
                    decode_borrowed(input)?;
                ok_reply(&host.routed(block))
            }
            5 => {
                let (axis, work): (u32, u32) = evoserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.wait(axis, work)))
            }
            6 => reply(crate::modules::kernels::properties()),
            7 => ok_reply(&host.live_rows(handles)),
            8 => {
                let (block,): (&str,) = decode_borrowed(input)?;
                ok_reply(&host.expert_load(handles, block))
            }
            9 => {
                let (axis, name, bytes, local_bytes, fill, pattern): (
                    u32,
                    &str,
                    u64,
                    u64,
                    u32,
                    u32,
                ) = decode_borrowed(input)?;
                reply(host.symmetric(handles, axis, name, (bytes, local_bytes, (fill, pattern))))
            }
            10 => ok_reply(&host.sampling(handles)),
            11 => reply(host.token_history(handles)),
            12 => {
                let (shapes, seed): (Vec<Vec<u64>>, u64) = evoserve::abi::decode(input)?;
                reply(host.tensor_normal(handles, &shapes, seed))
            }
            13 => {
                let (started,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.finish(started))
            }
            14 => {
                let (axis,): (u32,) = evoserve::abi::decode(input)?;
                reply(host.symmetric_ranks(axis))
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
        }
    }
}

/// The most host threads one draw of normal values transforms its groups on
/// (`TensorHost::tensor_normal`).
const NOISE_THREADS: usize = 16;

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
    ) -> std::result::Result<evoserve::Result<Vec<u8>>, Fault> {
        match method {
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_module(handles, handle, grid, &arguments)))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.launch_along(
                    handles,
                    (handle, axis),
                    grid,
                    &arguments,
                )))
            }
            2 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input).map_err(|e| Fault::Trapped(e.to_string()))?;
                check_operator_arguments(handles, &arguments)?;
                let mut host = lock(&self.0);
                Ok(reply(host.start_module(handles, handle, grid, &arguments)))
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
    ) -> evoserve::Result<Vec<u8>> {
        let mut host = lock(&self.0);
        match method {
            0 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) = evoserve::abi::decode(input)?;
                reply(host.launch_module(handles, handle, grid, &arguments))
            }
            1 => {
                let (axis, grid, arguments): (u32, [u64; 3], Vec<Argument>) =
                    evoserve::abi::decode(input)?;
                reply(host.launch_along(handles, (handle, axis), grid, &arguments))
            }
            2 => {
                let (grid, arguments): ([u64; 3], Vec<Argument>) = evoserve::abi::decode(input)?;
                reply(host.start_module(handles, handle, grid, &arguments))
            }
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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
    ) -> evoserve::Result<Vec<u8>> {
        match method {
            0 => ok_reply(&()),
            other => Err(evoserve::interface::unknown(self.interface(), other)),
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

    fn media(&self, request: u64) -> Option<evoserve::request::Media> {
        let host = lock(&self.0);
        host.requests
            .get(request as usize)?
            .media
            .as_deref()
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

    fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (written, clobbered): (&[u32], &[u32]),
    ) -> Result<(), String> {
        lock(&self.0).lend_compare(handles, (written, clobbered))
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
