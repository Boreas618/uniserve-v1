//! Direct CUDA checkpoint, tensor, collective, context, and module operations on [`Runtime`].

use hlse::checkpoint::Layout;
use hlse::mesh::{Axis, Split};
use platform::nccl::{Fill, Reservation};
use registry::{Access, Argument, Handles, ObjectEntry, Objects, koid};
use tensor::{DType, Device, Shape, Tensor};
use weights::{CheckpointLoader, Residency, WeightKey, WeightLoader as _};

use super::super::compute::{Issue, Reach};
use super::derived::{self, RecordedArg, RecordedSource, ViewOp, bytes_origin};
use super::files::{self, host_tensor, read_bytes_of};
use super::{
    FIELD, PAGES, Runtime, Slot, adopt_slot, contiguous_strides, derive_slot, is_cuda_device,
    lend_slot, read_type, rebind_slot, slot_ref,
};

const OPEN_CONSTANT: &str = "open.const";
pub(crate) const OPEN_PRODUCER: &str = "package::open";

pub(super) fn axis_of(code: u32) -> Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no mesh axis has the code {code}"))
}

fn fill_of(code: (u32, u32)) -> Result<Fill, String> {
    match hlse::compute::collective::Fill::of(code) {
        Some(hlse::compute::collective::Fill::Zero) => Ok(Fill::Zero),
        Some(hlse::compute::collective::Fill::Bits16(bits)) => Ok(Fill::Bits16(bits)),
        Some(hlse::compute::collective::Fill::Bits32(bits)) => Ok(Fill::Bits32(bits)),
        None => Err(format!("no symmetric buffer fill has the code {code:?}")),
    }
}

fn cache_key(name: String, pinned: Option<DType>, layout: Layout, residency: Residency) -> String {
    let mut key = name;
    if let Some(dtype) = pinned {
        key = format!("{key} as {dtype:?}");
    }
    if layout != Layout::ROW_MAJOR {
        key = format!("{key} in {layout:?}");
    }
    if residency == Residency::HostMapped {
        key = format!("{key} [host_mapped]");
    }
    key
}

/// Placeholder payload lent under `Objects::MODULE_INTERFACE` (`Lifetime::Call`) when a cached
/// `Model::open` reopen (`clone_instance` / `reload`) invokes `compute::module`: all derived
/// weights already hit `Runtime::weights.tensors`, so open-time kernel compilation and launches
/// are no-ops and must never consult potentially stale gen-0 `SourceScope::sources()`.
#[derive(Clone, Debug)]
struct CachedReopenModule;

impl Runtime {
    /// Deterministic per-open constant name so distinct modules whose open-time host constants
    /// start with identical bytes (e.g. per-layer identity expert `slots` tables) own distinct
    /// fixed-VA weight allocations and can diverge independently on live `CommitExperts` reloads.
    fn next_open_constant_name(&mut self) -> String {
        match self.opening.as_mut() {
            Some(opening) => {
                let seq = opening.next_constant;
                opening.next_constant += 1;
                format!("{OPEN_CONSTANT}.{seq}")
            }
            None => OPEN_CONSTANT.to_owned(),
        }
    }

    pub(super) fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        if self.files.load_format() == "dummy" {
            return Ok(false);
        }
        if let Some(held) = self.weights.holds.get(name) {
            return Ok(*held);
        }
        let held = files::holds(self.loader()?.checkpoint(), name);
        self.weights.holds.insert(name.to_owned(), held);
        Ok(held)
    }

    pub(super) fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        (axis, split): (u32, Split),
        dtype: DType,
        layout: Layout,
        host_mapped: bool,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err(format!(
                "load_format = \"dummy\" does not read checkpoint weight `{name}`"
            ));
        }
        let residency = self.resolved_residency(host_mapped);
        let read_name = match split.parts {
            1 => name.to_owned(),
            parts => format!("{name} axis {axis} part {} of {parts}", split.index),
        };
        let (tensor, origin) = self.load_cached(
            read_name,
            (None, dtype),
            layout,
            residency,
            |checkpoint| match split.parts {
                1 => files::extents(checkpoint, name)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`")),
                _ => {
                    let (mut dims, stored) = files::extents(checkpoint, name)
                        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
                    let (_, selection) = files::shard(name, &dims, (axis, split))?;
                    for (axis, runs) in selection {
                        dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
                    }
                    Ok((dims, stored))
                }
            },
            |loader, pinned, _shape, layout, residency| match split.parts {
                1 => files::read_tensor(loader, name, pinned, layout, residency),
                _ => files::read_shard(loader, name, (axis, split), pinned, layout, residency),
            },
        )?;
        let slot = match origin {
            Some(origin) => Slot::Opened(tensor, origin),
            None => Slot::Bound(tensor),
        };
        Ok(adopt_slot(handles, slot, Access::Read))
    }

    pub(super) fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[hlse::base::Part],
        (shape, dtype): (&[usize], DType),
        layout: Layout,
        host_mapped: bool,
    ) -> Result<u32, String> {
        if self.files.load_format() == "dummy" {
            return Err("load_format = \"dummy\" does not read checkpoint shards".to_owned());
        }
        let residency = self.resolved_residency(host_mapped);
        let stated = Some(shape).filter(|shape| !shape.is_empty());
        let (tensor, origin) = self.load_cached(
            format!("{parts:?}"),
            (stated, dtype),
            layout,
            residency,
            |checkpoint| {
                let (stage, staged_parts) = files::staged(checkpoint, parts)?;
                let (dims, _) = files::concatenated(&staged_parts, |name| {
                    files::extents(stage, name).map(|(dims, _)| dims)
                })?;
                let (first, _) = staged_parts.first().ok_or("a read of no parts")?;
                let (_, stored) = files::extents(stage, first)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
                Ok((dims, stored))
            },
            |loader, pinned, shape, layout, residency| {
                files::read_select(loader, parts, pinned, (shape, layout), residency)
            },
        )?;
        let slot = match origin {
            Some(origin) => Slot::Opened(tensor, origin),
            None => Slot::Bound(tensor),
        };
        Ok(adopt_slot(handles, slot, Access::Read))
    }

    fn resolved_residency(&self, host_mapped: bool) -> Residency {
        if host_mapped && self.files.host_mapped_weights() {
            Residency::HostMapped
        } else {
            Residency::Device
        }
    }

    fn load_cached(
        &mut self,
        read_name: String,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: Layout,
        residency: Residency,
        extents_fn: impl FnOnce(&weights::Checkpoint) -> Result<(Vec<usize>, DType), String>,
        read_fn: impl FnOnce(
            &CheckpointLoader<'_>,
            Option<DType>,
            &[usize],
            Layout,
            Residency,
        ) -> Result<(Tensor, WeightKey), String>,
    ) -> Result<(Tensor, Option<[u8; 32]>), String> {
        let (dims, stored) = if let Some(found) = self.weights.extents.get(&read_name) {
            found.clone()
        } else {
            let found = extents_fn(self.loader()?.checkpoint())?;
            self.weights
                .extents
                .insert(read_name.clone(), found.clone());
            found
        };
        let target = read_type(stored, dtype);
        let pinned = (target != stored).then_some(target);
        let shape = shape.map_or(dims, <[usize]>::to_vec);
        let held = layout.extents(&shape);

        let key = cache_key(read_name, pinned, layout, residency);
        let (tensor, origin) = if let Some(tensor) = self.weights.tensors.get(&key) {
            let origin = self
                .opening
                .as_ref()
                .and_then(|opening| opening.origins.get(&key).copied());
            (tensor.clone(), origin)
        } else {
            let (tensor, weight_key) = read_fn(self.loader()?, pinned, &shape, layout, residency)?;
            let origin = derived::weight_origin(&weight_key);
            self.weights.tensors.insert(key.clone(), tensor.clone());
            if let Some(opening) = self.opening.as_mut() {
                opening.origins.insert(key, origin);
            }
            (tensor, Some(origin))
        };
        if tensor.dims() != held {
            let reshaped = tensor
                .reshape(Shape::from(held.clone()))
                .map_err(|error| format!("viewing a read as {held:?}: {error}"))?;
            return Ok((reshaped, origin));
        }
        Ok((tensor, origin))
    }

    pub(super) fn tensor_meta(
        &self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<(Vec<usize>, Vec<usize>, usize, DType), String> {
        match slot_ref(handles, handle) {
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => Ok((
                tensor.dims().to_vec(),
                tensor.stride().to_vec(),
                tensor.layout().start_offset(),
                tensor.dtype(),
            )),
            Some(Slot::Pending(pending)) => Ok((
                pending.meta.dims().to_vec(),
                pending.meta.stride().to_vec(),
                pending.meta.layout().start_offset(),
                pending.meta.dtype(),
            )),
            Some(Slot::Declared { shape, dtype }) => {
                Ok((shape.clone(), contiguous_strides(shape), 0, *dtype))
            }
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    pub(super) fn tensor_view(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        op: ViewOp,
    ) -> Result<u32, String> {
        let is_reshape = matches!(op, ViewOp::Reshape(_));
        let applied = op.clone();
        let view = self.derive_view(handles, handle, op, |t| match &applied {
            ViewOp::Reshape(shape) => t
                .reshape(Shape::from(shape.clone()))
                .map_err(|error| format!("reshaping tensor {handle}: {error}")),
            ViewOp::Narrow { axis, start, len } => t
                .narrow(*axis, *start, *len)
                .map_err(|error| format!("narrowing tensor {handle}: {error}")),
            ViewOp::Transpose(first, second) => t
                .transpose(*first, *second)
                .map_err(|error| format!("transposing tensor {handle}: {error}")),
            ViewOp::Permute(dims) => t
                .permute(dims.clone())
                .map_err(|error| format!("permuting tensor {handle}: {error}")),
            ViewOp::BroadcastAs(shape) => t
                .broadcast_as(Shape::from(shape.clone()))
                .map_err(|error| format!("broadcasting tensor {handle}: {error}")),
            ViewOp::ViewAs(target) => t.view(*target).map_err(|error| {
                format!("viewing tensor {handle} as another element type: {error}")
            }),
        })?;
        if is_reshape
            && let Some(plane) =
                koid(handles, handle).and_then(|of| self.index_planes.get(&of).cloned())
            && let Some(view_id) = koid(handles, view)
        {
            self.index_planes.insert(view_id, plane);
        }
        Ok(view)
    }

    pub(super) fn tensor_read_bytes(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Vec<u8>, String> {
        let bound = self.resolve_tensor(handles, handle)?;
        read_bytes_of(&bound)
    }

    pub(super) fn tensor_all_reduce(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
    ) -> Result<(), String> {
        let x = self.storage(handles, handle)?;
        self.along(axis, || ::ops::collective::all_reduce(&x))
            .map_err(|error| format!("all_reduce: {error}"))
    }

    pub(super) fn tensor_all_gather(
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
        self.along(axis, || ::ops::collective::all_gather(&send, &receive))
            .map_err(|error| format!("all_gather: {error}"))
    }

    pub(super) fn tensor_all_to_all(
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
        self.along(axis, || ::ops::collective::all_to_all(&send, &receive))
            .map_err(|error| format!("all_to_all: {error}"))
    }

    pub(super) fn tensor_start_all_to_all(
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
            started = ::ops::collective::start_all_to_all(&send, &receive)?;
            Ok(())
        })
        .map_err(|error| format!("start_all_to_all: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    pub(super) fn tensor_start_gather_rows(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
        own: u64,
        (first, count): (u64, u64),
    ) -> Result<u32, String> {
        let gathered = self.storage(handles, handle)?;
        let mut started = 0;
        self.along(axis, || {
            started = ::ops::collective::start_gather_rows(&gathered, own, first, count)?;
            Ok(())
        })
        .map_err(|error| format!("start_gather_rows: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    pub(super) fn tensor_broadcast(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        handle: u32,
        root: u32,
    ) -> Result<u32, String> {
        let x = self
            .resolve_tensor(handles, handle)?
            .contiguous()
            .map_err(|error| super::record_tensor_error_ctx("broadcast", error))?;
        let mut received = None;
        self.along(axis, || {
            received = Some(::ops::collective::broadcast(&x, u64::from(root))?);
            Ok(())
        })
        .map_err(|error| format!("broadcast: {error}"))?;
        let received = received.ok_or("broadcast: the collective returned nothing")?;
        Ok(adopt_slot(handles, Slot::Bound(received), Access::Write))
    }

    pub(super) fn tensor_context_content(
        &self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
    ) -> Result<Vec<(String, u32)>, String> {
        let identity = koid(handles, present);
        let Some((_, fields)) = self
            .content
            .iter()
            .find(|(lent, _)| Some(*lent) == identity)
        else {
            return Ok(Vec::new());
        };
        let fields = fields.clone();
        Ok(fields
            .into_iter()
            .map(|(name, tensor, access)| (name, lend_slot(handles, Slot::Bound(tensor), access)))
            .collect())
    }

    pub(super) fn device_temporary(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element_dtype: DType,
    ) -> Result<u32, String> {
        let dims: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if let Some(opening) = self.opening.as_mut() {
            let seq = opening.next_tensor;
            opening.next_tensor += 1;
            let key = format!("open_tensor_{seq}");
            if let Some(cached) = self.weights.tensors.get(&key).cloned() {
                return Ok(adopt_slot(handles, Slot::Bound(cached), Access::Write));
            }
            if opening.loader.is_some() {
                let pending = opening
                    .derived
                    .new_buffer(&dims, element_dtype, Some(key))?;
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
            opening.tensor_handles.insert(handle, key);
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

    pub(super) fn device_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element_dtype: DType,
        bytes: &[u8],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if let Some(opening) = self.opening.as_mut() {
            let seq = opening.next_tensor;
            opening.next_tensor += 1;
            let key = format!("open_tensor_{seq}");
            let origin = bytes_origin(b"host", element_dtype, &shape, bytes);
            if let Some(cached) = self.weights.tensors.get(&key).cloned() {
                return Ok(adopt_slot(
                    handles,
                    Slot::Opened(cached, origin),
                    Access::Write,
                ));
            }
            let made = host_tensor(&shape, element_dtype, bytes)?;
            self.weights.tensors.insert(key, made.clone());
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
    /// seeded with `seed` (`hlse::noise`). Parallelism derives directly from hardware CPU count.
    pub(super) fn tensor_normal(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
        seed: u64,
    ) -> Result<Vec<u32>, String> {
        let mut generator = hlse::noise::Mt19937::new(seed);
        let mut drawn = Vec::with_capacity(shapes.len());
        let track_origin = self
            .opening
            .as_ref()
            .is_some_and(|opening| opening.loader.is_some());
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
        for shape in shapes {
            let shape: Vec<usize> = shape
                .iter()
                .map(|&extent| {
                    usize::try_from(extent)
                        .map_err(|_| format!("normal shape dimension {extent} overflows usize"))
                })
                .collect::<Result<_, _>>()?;
            let count = shape
                .iter()
                .try_fold(1_usize, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| format!("normal draws shape {shape:?} overflows element count"))?;
            if count < 16 {
                return Err(format!(
                    "normal draws of {count} elements: the grouped transform draws at least 16"
                ));
            }
            let mut values = generator.uniforms(count);
            let tail = generator.tail(count);
            hlse::noise::transform(&mut values, tail.as_ref(), |groups| {
                let share = groups.len().div_ceil(threads).max(1);
                std::thread::scope(|scope| {
                    for part in groups.chunks_mut(share) {
                        scope.spawn(|| part.iter_mut().for_each(hlse::noise::box_muller));
                    }
                });
            });
            let origin = track_origin.then(|| {
                let bytes: Vec<u8> = values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect();
                bytes_origin(b"normal", DType::F32, &shape, &bytes)
            });
            let made = Tensor::from_vec(values, Shape::from(shape), &Device::Cpu)
                .map_err(|error| format!("tensor_normal: {error}"))?;
            let slot = match origin {
                Some(origin) => Slot::Opened(made, origin),
                None => Slot::Bound(made),
            };
            drawn.push(adopt_slot(handles, slot, Access::Write));
        }
        Ok(drawn)
    }

    pub(super) fn device_live_rows(&mut self, handles: &mut Handles<ObjectEntry>) -> u32 {
        match self
            .step
            .as_ref()
            .and_then(|step| step.live_tokens(&self.mesh))
        {
            Some(live) => lend_slot(handles, Slot::Bound(live), Access::Read),
            None => 0,
        }
    }

    pub(super) fn device_expert_capacity(&self) -> Option<u64> {
        self.step
            .as_ref()
            .and_then(|step| step.exchange().ok())
            .map(|exchange| u64::from(exchange.step_rows))
    }

    pub(super) fn device_sampling(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
    ) -> Option<Vec<u32>> {
        self.step.as_ref()?.sampling(handles)
    }

    pub(super) fn device_token_history(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
    ) -> Result<u32, String> {
        let step = self
            .step
            .as_ref()
            .ok_or_else(|| "no batch is lent outside a forward".to_owned())?;
        let history = step
            .batch()?
            .token_history
            .clone()
            .ok_or_else(|| "the step lends no token history".to_owned())?;
        Ok(lend_slot(handles, Slot::Bound(history), Access::Read))
    }

    pub(super) fn device_symmetric_ranks(&self, axis: Axis) -> Result<Option<u64>, String> {
        let mut ranks = None;
        self.along(axis, || {
            ranks = ::ops::collective::symmetric_ranks();
            Ok(())
        })?;
        Ok(ranks)
    }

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
        let base = if matches!(slot_ref(handles, tensor), Some(Slot::Declared { .. })) {
            self.storage(handles, tensor)?
        } else {
            self.resolve_tensor(handles, tensor)?
        };
        let viewed = apply(&base)?;
        derive_slot(handles, tensor, Slot::Bound(viewed))
    }

    pub(super) fn copy(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        if matches!(self.rows, Some((present, _)) if Some(present) == koid(handles, to)) {
            let _ = self.resolve_tensor(handles, from)?;
            if let Some((_, kept)) = &mut self.rows {
                *kept = Some(from);
            }
            return Ok(());
        }
        let has_loader = self
            .opening
            .as_ref()
            .is_some_and(|opening| opening.loader.is_some());
        if self.opening.is_some()
            && !has_loader
            && let Some(dst) = slot_ref(handles, to).and_then(Slot::as_bound)
            && is_cuda_device(dst.device())
        {
            return Ok(());
        }

        if has_loader
            && let Some(Slot::Pending(to_pending)) = slot_ref(handles, to)
            && to_pending.as_bound().is_none()
        {
            let to_pending = to_pending.clone();
            let to_shape = to_pending.meta.dims().to_vec();
            let to_dtype = to_pending.meta.dtype();
            let pristine = self
                .opening
                .as_mut()
                .is_some_and(|opening| opening.derived.is_pristine(to_pending.buffer));

            let from_slot = slot_ref(handles, from).cloned();
            match from_slot {
                Some(Slot::Bound(src) | Slot::Opened(src, _))
                    if matches!(src.device(), Device::Cpu)
                        && to_pending.views.is_empty()
                        && pristine =>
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
                    let const_name = self.next_open_constant_name();
                    let published = self
                        .loader()?
                        .constant(&const_name, to_dtype, typed.shape(), &bytes, OPEN_PRODUCER)
                        .map_err(|error| format!("publish constant: {error}"))?;
                    if let Some(opening) = self.opening.as_mut() {
                        opening.derived.bind_direct(
                            to_pending.buffer,
                            published.clone(),
                            origin,
                            &mut self.weights.tensors,
                        );
                    }
                    return rebind_slot(handles, to, Slot::Opened(published, origin));
                }
                Some(Slot::Opened(src, origin)) => {
                    if src.dims() != to_shape.as_slice() {
                        return Err(format!(
                            "copy_from: tensor {from} of {:?} into tensor {to} of {to_shape:?}",
                            src.dims()
                        ));
                    }
                    if ::ops::compute::device().ok().flatten().is_none() {
                        let meta_src = if matches!(src.device(), Device::Cpu) {
                            ::ops::meta_tensor(src.shape().clone(), to_dtype)
                                .map_err(|error| error.to_string())?
                        } else {
                            src.to_dtype(to_dtype)
                                .map_err(|error| format!("copy to dtype: {error}"))?
                        };
                        run_copy_strided(&meta_src, &to_pending.meta)?;
                    }
                    if let Some(opening) = self.opening.as_mut() {
                        opening.derived.record_copy(
                            RecordedSource::Bound {
                                tensor: src,
                                origin,
                            },
                            to_pending.buffer,
                            to_pending.meta,
                            to_pending.views,
                            to_dtype,
                        )?;
                    }
                    return Ok(());
                }
                Some(Slot::Pending(from_pending)) => {
                    if from_pending.meta.dims() != to_shape.as_slice() {
                        return Err(format!(
                            "copy_from: tensor {from} of {:?} into tensor {to} of {to_shape:?}",
                            from_pending.meta.dims()
                        ));
                    }
                    if ::ops::compute::device().ok().flatten().is_none() {
                        let meta_src = from_pending
                            .meta
                            .to_dtype(to_dtype)
                            .map_err(|error| format!("copy to dtype: {error}"))?;
                        run_copy_strided(&meta_src, &to_pending.meta)?;
                    }
                    if let Some(opening) = self.opening.as_mut() {
                        opening.derived.record_copy(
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
                    }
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

        if declared && matches!(src.device(), Device::Cpu) && self.loader().is_ok() {
            let typed = src
                .to_dtype(element)
                .map_err(|error| format!("copy to dtype: {error}"))?;
            let bytes = read_bytes_of(&typed)?;
            let const_name = self.next_open_constant_name();
            let published = self
                .loader()?
                .constant(&const_name, element, typed.shape(), &bytes, OPEN_PRODUCER)
                .map_err(|error| format!("publish constant: {error}"))?;
            return self.bind(handles, to, published);
        }

        let dst = self.storage(handles, to)?;
        if matches!(dst.device(), Device::Cpu) {
            let copied = match src.device() {
                Device::Cpu => src.copy(),
                _ => src.to_device(&Device::Cpu),
            }
            .and_then(|copied| copied.to_dtype(element))
            .map_err(|error| super::record_tensor_error_ctx("copy to the host", error))?;
            return self.bind(handles, to, copied);
        }

        let src = match src.device() {
            Device::Cpu => src
                .to_device(dst.device())
                .map_err(|error| super::record_tensor_error_ctx("copy to device", error))?,
            _ => src,
        };
        let src = src
            .to_dtype(element)
            .map_err(|error| super::record_tensor_error_ctx("copy to dtype", error))?;
        run_copy_strided(&src, &dst)
    }

    pub(super) fn context_field(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let step = self
            .step
            .as_ref()
            .ok_or_else(|| "no batch is lent outside a forward".to_owned())?;
        let (batch, row, dtype) = step.recurrent(handles, present, layer, name)?;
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

        let field_row = |column: &Tensor| {
            column
                .get(row)
                .map_err(|error| format!("field `{name}`: page row {row}: {error}"))
        };
        let pages = field_row(pages)?;
        let kept = field_row(kept)?;
        let token_pages = batch.token_pages.as_ref().map(field_row).transpose()?;
        let arena = step.arena(dtype)?;
        let lent = [
            offsets.clone(),
            lengths.clone(),
            pages,
            checkpoints.clone(),
            kept,
            arena,
        ];

        if self.compare.is_active() {
            self.compare.save_overwritten_field(
                &step.overwritten,
                handles,
                present,
                name,
                dtype,
                (&lent[2], &lent[4], token_pages.as_ref(), &lent[5]),
            )?;
        } else if self.compare.is_recording() {
            // A profile run measures the read-backs the comparison of the call asking for the
            // field makes of its page columns, which only this call states.
            self.compare
                .record_overwritten_field((&lent[2], &lent[4], token_pages.as_ref()));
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

    pub(super) fn context_pages(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        name: &str,
    ) -> Result<(Vec<u32>, Vec<u64>), String> {
        let step = self
            .step
            .as_ref()
            .ok_or_else(|| "no batch is lent outside a forward".to_owned())?;
        let (batch, pages, _) = step.pages(handles, present)?;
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
            Some(pages.writable.clone()),
            pages
                .step_entries(layer, name)
                .map_err(|error| error.to_string())?,
        ];
        let lent = PAGES.lend(tensors, |tensor, access| {
            lend_slot(handles, Slot::Bound(tensor), access)
        });
        if ratio > 1
            && let Some(keys) = koid(handles, lent[0])
        {
            self.index_planes.insert(keys, (slots, ratio));
        }
        Ok((lent, numbers))
    }

    fn transport_along(&self, axis: Axis) -> Result<::ops::ExpertExchange, String> {
        if axis != Axis::Experts {
            return Err(format!(
                "routes are dispatched and combined along the expert axis, not {axis:?}"
            ));
        }
        let step = self.step.as_ref().ok_or_else(|| {
            "a forward that exchanges its routes is lent no expert exchange".to_owned()
        })?;
        step.exchange().cloned()
    }

    fn exchanged_rows(tokens: usize, exchange: &::ops::ExpertExchange) -> Result<u32, String> {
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

    pub(super) fn dispatch(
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
        let live = self
            .step
            .as_ref()
            .and_then(|step| step.live_tokens(&self.mesh));

        let operand = |tensor: &Tensor| {
            ::ops::operand(tensor).map_err(|error| super::record_ops_error_ctx("dispatch", error))
        };
        let hidden_rows = hidden
            .dims()
            .first()
            .copied()
            .ok_or_else(|| "dispatch: scalar hidden tensor has no row dimension".to_owned())?;
        ::ops::collective::expert_exchange(::ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(hidden_rows, &exchange)?,
            state: operand(&hidden)?,
            ids: operand(&ids)?,
            weights: operand(&weights)?,
            live: live.as_ref().map(operand).transpose()?,
            ..exchange.launch(::ops::moe::exchange::Mode::Dispatch)
        })
        .map_err(|error| super::record_ops_error_ctx("dispatch", error))?;
        self.launched += 1;

        let received = exchange.received();
        let view = |tensor: &Tensor| {
            tensor
                .narrow(0, 0, received)
                .map_err(|error| super::record_tensor_error_ctx("dispatch", error))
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

    pub(super) fn dispatch_quantized(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        (codes, scales, ids, weights): (u32, u32, u32, u32),
        sum_dtype: DType,
    ) -> Result<Vec<u32>, String> {
        let exchange = self.transport_along(axis)?;
        if exchange.combined.dtype() != sum_dtype {
            return Err(format!(
                "dispatch_quantized: requested sum dtype {:?} does not match transport {:?}",
                sum_dtype,
                exchange.combined.dtype()
            ));
        }
        let (Some(received_codes), Some(received_scales)) = (&exchange.codes, &exchange.scales)
        else {
            return Err(
                "dispatch_quantized: this expert transport does not support quantized MXFP8 dispatch"
                    .to_owned(),
            );
        };
        let (codes, scales, ids, weights) = (
            self.resolve_tensor(handles, codes)?,
            self.resolve_tensor(handles, scales)?,
            self.resolve_tensor(handles, ids)?,
            self.resolve_tensor(handles, weights)?,
        );
        let live = self
            .step
            .as_ref()
            .and_then(|step| step.live_tokens(&self.mesh));

        let operand = |tensor: &Tensor| {
            ::ops::operand(tensor)
                .map_err(|error| super::record_ops_error_ctx("dispatch_quantized", error))
        };
        let code_rows = codes.dims().first().copied().ok_or_else(|| {
            "dispatch_quantized: scalar codes tensor has no row dimension".to_owned()
        })?;
        ::ops::collective::expert_exchange(::ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(code_rows, &exchange)?,
            state: operand(&codes)?,
            scales: Some(operand(&scales)?),
            ids: operand(&ids)?,
            weights: operand(&weights)?,
            live: live.as_ref().map(operand).transpose()?,
            ..exchange.launch(::ops::moe::exchange::Mode::Dispatch)
        })
        .map_err(|error| super::record_ops_error_ctx("dispatch_quantized", error))?;
        self.launched += 1;

        let received = exchange.received();
        let view = |tensor: &Tensor| {
            tensor
                .narrow(0, 0, received)
                .map_err(|error| super::record_tensor_error_ctx("dispatch_quantized", error))
        };
        let lent = [
            (view(received_codes)?, Access::Read),
            (view(received_scales)?, Access::Read),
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

    pub(super) fn combine(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        (sums, out): (u32, u32),
    ) -> Result<(), String> {
        let exchange = self.transport_along(axis)?;
        let operand = |tensor: &Tensor| {
            ::ops::operand(tensor).map_err(|error| super::record_ops_error_ctx("combine", error))
        };

        let sums = self.resolve_tensor(handles, sums)?;
        if operand(&sums)?.address() != operand(&exchange.combined)?.address() {
            return Err(
                "combine: the sums are not the region the dispatch lent the experts".to_owned(),
            );
        }

        let out = self.storage(handles, out)?;
        let live = self
            .step
            .as_ref()
            .and_then(|step| step.live_tokens(&self.mesh));
        let out_rows = out
            .dims()
            .first()
            .copied()
            .ok_or_else(|| "combine: scalar output tensor has no row dimension".to_owned())?;
        ::ops::collective::expert_exchange(::ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(out_rows, &exchange)?,
            live: live.as_ref().map(operand).transpose()?,
            out: operand(&out)?,
            ..exchange.launch(::ops::moe::exchange::Mode::Combine)
        })
        .map_err(|error| super::record_ops_error_ctx("combine", error))?;
        self.launched += 1;
        Ok(())
    }

    pub(super) fn compile_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        message: &[u8],
    ) -> Result<u32, String> {
        if self.is_cached_reopen() {
            return handles
                .lend(
                    Objects::MODULE_INTERFACE,
                    ObjectEntry::payload(CachedReopenModule),
                    registry::Extent::whole(),
                    Access::Read,
                    registry::Lifetime::Call,
                )
                .map_err(|fault| fault.to_string());
        }
        let module = super::super::compute::module(message)?;
        let held = self
            .module_handles
            .entry(module.key().to_string())
            .or_default();
        let own = held.iter().copied().find(|&handle| {
            handles
                .check(handle, Objects::MODULE_INTERFACE, Access::Read)
                .ok()
                .and_then(ObjectEntry::downcast_ref::<::ops::compute::Module>)
                .is_some_and(|named| named.key() == module.key())
        });
        if let Some(handle) = own {
            handles
                .replace_object(handle, ObjectEntry::payload(module))
                .map_err(|fault| fault.to_string())?;
            return Ok(handle);
        }
        let handle = handles
            .lend(
                Objects::MODULE_INTERFACE,
                ObjectEntry::payload(module),
                registry::Extent::whole(),
                Access::Read,
                registry::Lifetime::Mount,
            )
            .map_err(|fault| fault.to_string())?;
        held.push(handle);
        Ok(handle)
    }

    pub(super) fn plan_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        arguments: &[Argument],
    ) -> Result<u64, String> {
        let entry = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?;
        if entry.downcast_ref::<CachedReopenModule>().is_some() {
            return if self.is_cached_reopen() {
                Ok(0)
            } else {
                Err(
                    "cached-reopen placeholder module cannot be planned outside cached Model::open"
                        .to_owned(),
                )
            };
        }
        let held = entry
            .downcast_ref::<::ops::compute::Module>()
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;
        let active_device = active_device();
        super::super::compute::plan(&held, arguments, |handle, written| {
            self.operand(handles, (handle, written), active_device.as_ref())
        })
    }

    /// The device state `module`'s native calls keep from one launch to the next
    /// (`hlse::compute::state`): the call state of the runner computing the forward under the
    /// installed context ([`::ops::compute::state`]), lent writable, or the unbound handle 0
    /// where the forward launches nothing or its runner holds no state. A cached reopen's
    /// placeholder module launches nothing and keeps none.
    ///
    /// # Errors
    ///
    /// A handle that names no module, or the context's refusal.
    pub(super) fn module_state(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
    ) -> Result<u32, String> {
        let entry = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?;
        if entry.downcast_ref::<CachedReopenModule>().is_some() {
            return Ok(0);
        }
        if entry.downcast_ref::<::ops::compute::Module>().is_none() {
            return Err(format!("no module is named {module}"));
        }
        let state = ::ops::compute::state().map_err(super::record_ops_error)?;
        // The package owns the handle as it owns a temporary's, and releases it when its tensor
        // drops; the block itself stays the runner's.
        Ok(state.map_or(0, |tensor| {
            adopt_slot(handles, Slot::Bound(tensor), Access::Write)
        }))
    }

    fn try_record_launch(
        &mut self,
        handles: &Handles<ObjectEntry>,
        module: &::ops::compute::Module,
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

        if ::ops::compute::device().ok().flatten().is_none() {
            let meta_device = ::ops::meta();
            super::super::compute::launch(
                module,
                grid,
                arguments,
                (Issue::Launch, Reach::Rank),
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

        if let Some(opening) = self.opening.as_mut() {
            opening
                .derived
                .record_launch(module.clone(), grid, recorded)?;
        }
        Ok(true)
    }

    pub(super) fn issue_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
        (issue, reach): (Issue, Reach),
    ) -> Result<usize, String> {
        let entry = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?;
        if entry.downcast_ref::<CachedReopenModule>().is_some() {
            return if self.is_cached_reopen() {
                Ok(0)
            } else {
                Err(
                    "cached-reopen placeholder module cannot be launched outside cached Model::open"
                        .to_owned(),
                )
            };
        }
        let held = entry
            .downcast_ref::<::ops::compute::Module>()
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;
        self.launched += 1;

        if self
            .opening
            .as_ref()
            .is_some_and(|opening| opening.loader.is_some())
            && issue == Issue::Launch
            && self.try_record_launch(handles, &held, grid, arguments)?
        {
            return Ok(0);
        }

        let active_device = active_device();
        super::super::compute::launch(&held, grid, arguments, (issue, reach), |handle, written| {
            self.operand(handles, (handle, written), active_device.as_ref())
        })
    }

    fn operand(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (handle, written): (u32, bool),
        device: Option<&Device>,
    ) -> Result<Tensor, String> {
        let tensor = if written {
            self.storage(handles, handle)?
        } else {
            self.resolve_tensor(handles, handle)?
        };
        if matches!(tensor.device(), Device::Cpu) {
            if written {
                return Err(format!(
                    "tensor {handle} is on the host, which a kernel cannot write in place"
                ));
            }
            if let Some(device) = device {
                return tensor.to_device(device).map_err(|error| {
                    super::record_tensor_error_ctx(
                        &format!("moving host operand {handle} to device"),
                        error,
                    )
                });
            }
        }
        Ok(tensor)
    }

    pub(super) fn issue_along(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (module, axis): (u32, Axis),
        grid: [u64; 3],
        arguments: &[Argument],
        issue: Issue,
    ) -> Result<usize, String> {
        let position = self.position(axis)?;
        let mut issued_value = 0;
        let mut failed = None;
        let mut collective = || {
            ::ops::collective::issue(|| {
                match self.issue_module(handles, module, grid, arguments, (issue, Reach::Axis)) {
                    Ok(value) => issued_value = value,
                    Err(error) => failed = Some(error),
                }
                Ok(())
            })
        };
        let issued = match position {
            Some(position) => {
                ::ops::collective::along(position, collective).and_then(|issued| issued)
            }
            None => collective(),
        };
        if let Some(error) = failed {
            return Err(error);
        }
        issued.map_err(|error| {
            super::record_ops_error_ctx(&format!("a collective launch along {axis:?}"), error)
        })?;
        Ok(issued_value)
    }

    pub(super) fn symmetric(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        name: &str,
        (bytes, local_bytes, fill): (u64, u64, (u32, u32)),
    ) -> Result<Option<(Vec<u32>, u64, u64)>, String> {
        let reservation = Reservation {
            bytes: usize::try_from(bytes).map_err(|_| format!("{bytes} bytes overflow"))?,
            local_bytes: usize::try_from(local_bytes)
                .map_err(|_| format!("{local_bytes} local bytes overflow"))?,
            fill: fill_of(fill)?,
        };
        let mut found = Ok(None);
        self.along(axis, || {
            found = ::ops::collective::symmetric(name, reservation)
                .map(|window| window.zip(::ops::collective::split()));
            Ok(())
        })?;
        let found = found.map_err(|error| {
            super::record_ops_error_ctx(
                &format!("reserving symmetric buffer `{name}` along {axis:?}"),
                error,
            )
        })?;
        let Some((window, (rank, ranks))) = found else {
            return Ok(None);
        };

        let device = match ::ops::compute::device() {
            Ok(Some(id)) => Some(::ops::cuda(id.0 as usize)),
            _ => None,
        };
        let lend = |lease: &platform::Lease, address: u64, bytes: usize| {
            let lent = match &device {
                Some(device) => lease
                    .narrow(address, bytes as u64)
                    .map_err(::ops::Error::from)
                    .and_then(|lease| ::ops::retained(&lease, bytes, DType::U8, device)),
                None => ::ops::meta_at(address, bytes, DType::U8),
            };
            lent.map_err(|error| {
                super::record_ops_error_ctx(&format!("lending symmetric buffer `{name}`"), error)
            })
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
}

pub(super) fn active_device() -> Option<Device> {
    match ::ops::compute::device() {
        Ok(Some(id)) => Some(::ops::cuda(id.0 as usize)),
        Ok(None) => Some(::ops::meta()),
        Err(_) => None,
    }
}

pub(super) fn run_copy_strided(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    let dst_op = ::ops::operand(dst).map_err(super::record_ops_error)?;
    let src_op = ::ops::operand(src).map_err(super::record_ops_error)?;
    ::ops::call::<::ops::copy_strided::CopyStrided>(::ops::copy_strided::Args {
        source: src_op,
        destination: dst_op,
    })
    .map_err(|error| super::record_ops_error_ctx("copy_strided", error))
}
