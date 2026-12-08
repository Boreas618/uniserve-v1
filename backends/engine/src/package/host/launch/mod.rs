//! CUDA device object backends (`Checkpoint`, `Tensor`, `Device`, `Module`, `Graph`,
//! `RequestStore`), update-comparison hooks, and runtime-backed step operations for [`TensorHost`].
//!
//! Contract between Wasm `Kernel` operators and native core step operations:
//! - Operator resolution (`hlse::call`) always resolves through registered WebAssembly `Kernel`
//!   implementations (`hlse-builtins` or the deployment module). Pure compute kernels compile
//!   and launch device modules directly via `Device::compile_module` and `Module::launch`.
//! - The step's tensors that live outside Wasm linear memory (contexts' fields and pages, live
//!   rows, expert load, the sampling record, token history) are lent by the `Device` and `Tensor`
//!   methods that name them.
//! - Every tensor handle read or written through `Device`, `Tensor`, or `Module` is
//!   verified through `hlse_core::Handles::borrow` (enforcing handle existence, interface
//!   identity, read/write access rights, and non-aliasing) before native execution runs.

mod compare;

use hlse::mesh::{Axis, DeviceMesh, Split};
use ops::ForwardBatch;
use platform::nccl::{Fill, Reservation};
use registry::{Access, Argument, Handles, ObjectEntry, Objects, koid};
use tensor::{DType, Device, Shape, Tensor};
use weights::WeightLoader as _;

pub(crate) use self::compare::DeferredCompare;
use super::super::compute::{Issue, Reach};
use super::derived::{RecordedArg, RecordedSource, ViewOp, bytes_origin};
use super::files::{holds, host_tensor, read_bytes_of};
use super::{
    FIELD, PAGES, Slot, StoredRead, TensorHost, adopt_slot, code, contiguous_strides, derive_slot,
    dtype, is_cuda_device, lend_slot, rebind_slot, slot_ref,
};

/// The most host threads one draw of normal values transforms its groups on
/// (`TensorHost::tensor_normal`).
const NOISE_THREADS: usize = 16;

/// The name of every constant a package copies from the host into device storage while it opens
/// (`TensorHost::copy`). A constant's key states its element type, its extents and the digest of
/// its bytes ([`weights::Provenance`]), which identify its values; the handle the package copied into
/// is the process's allocation order, which another parallel layout or model build shifts, so a
/// name by it would make one constant a different weight in each of them and keep an epoch of
/// another layout from mapping or copying it.
const OPEN_CONSTANT: &str = "open.const";

/// The producer every constant a package copies from the host while it opens names in its
/// key's provenance: the storage a generation of another package publishes again, which the
/// rank's standing update room holds (`WeightStore::package_bytes`).
pub(crate) const OPEN_PRODUCER: &str = "package::open";

pub(super) fn axis_of(code: u32) -> Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no mesh axis has the code {code}"))
}

/// The fill of a symmetric buffer whose code (`collective::Fill::code`) is `code`.
fn fill_of(code: (u32, u32)) -> Result<Fill, String> {
    match hlse::compute::collective::Fill::of(code) {
        Some(hlse::compute::collective::Fill::Zero) => Ok(Fill::Zero),
        Some(hlse::compute::collective::Fill::Bits16(bits)) => Ok(Fill::Bits16(bits)),
        Some(hlse::compute::collective::Fill::Bits32(bits)) => Ok(Fill::Bits32(bits)),
        None => Err(format!("no symmetric buffer fill has the code {code:?}")),
    }
}

fn live_tokens<'a>(batch: &'a ForwardBatch, mesh: &DeviceMesh) -> Option<&'a Tensor> {
    match mesh.sequence.parts {
        1 => batch.live_tokens.as_ref(),
        _ => None,
    }
}

impl TensorHost {
    pub(super) fn bracket(&mut self, function: u32, exit: bool) {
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

    pub(super) fn checkpoint_file(&self, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    pub(super) fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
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
        layout: hlse::checkpoint::Layout,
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
    pub(super) fn adopt_read(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        read: StoredRead,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: hlse::checkpoint::Layout,
    ) -> Result<u32, String> {
        let (tensor, origin) = self.load_read(&read, (shape, dtype), layout)?;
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
        layout: hlse::checkpoint::Layout,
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

    pub(super) fn checkpoint_mesh(&self, block: &str) -> Result<DeviceMesh, String> {
        super::block_mesh(self.blocks.as_ref(), block)
    }

    /// The experts routed block `block`'s slots hold, in slot order: the deployment's expert
    /// order of the block, none for the checkpoint's own.
    pub(super) fn routed(&self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    /// The step's live row count, lent read-only: unbound outside a forward's step and for a
    /// rank whose rows are a sequence split's.
    pub(super) fn live_rows(&mut self, handles: &mut Handles<ObjectEntry>) -> u32 {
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
    pub(super) fn token_history(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
    ) -> Result<u32, String> {
        let history = self
            .step()?
            .token_history
            .clone()
            .ok_or_else(|| "the step lends no token history".to_owned())?;
        Ok(lend_slot(handles, Slot::Bound(history), Access::Read))
    }

    /// The expert load counters of routed block `block` the forward's context lends, writable;
    /// 0 where it counts none.
    pub(super) fn expert_load(&mut self, handles: &mut Handles<ObjectEntry>, block: &str) -> u32 {
        match ops::moe::layer_load(block) {
            Some(load) => lend_slot(handles, Slot::Bound(load), Access::Write),
            None => 0,
        }
    }

    pub(super) fn tensor_shape(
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

    pub(super) fn tensor_dtype(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<u32, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor) | Slot::Opened(tensor, _)) => code(tensor.dtype()),
            Some(Slot::Pending(pending)) => code(pending.meta.dtype()),
            Some(Slot::Declared { dtype, .. }) => code(*dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    pub(super) fn tensor_strides(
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

    pub(super) fn tensor_offset(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<u64, String> {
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

    pub(super) fn tensor_host(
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
    /// seeded with `seed` (`hlse::noise`): for each shape, its uniforms drawn in order where
    /// the previous draw left the generator, then each group of sixteen transformed on the
    /// host's threads; the values the module's own generator draws.
    pub(super) fn tensor_normal(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shapes: &[Vec<u64>],
        seed: u64,
    ) -> Result<Vec<u32>, String> {
        let mut generator = hlse::noise::Mt19937::new(seed);
        let mut drawn = Vec::with_capacity(shapes.len());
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
                let threads = std::thread::available_parallelism()
                    .map_or(1, std::num::NonZeroUsize::get)
                    .min(NOISE_THREADS);
                let share = groups.len().div_ceil(threads).max(1);
                std::thread::scope(|scope| {
                    for part in groups.chunks_mut(share) {
                        scope.spawn(|| part.iter_mut().for_each(hlse::noise::box_muller));
                    }
                });
            });
            let origin = (self.opening && self.loader.is_some()).then(|| {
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

    /// Applies a pure view transformation to `tensor`, preserving pending open-time buffers and
    /// cryptographic origin digests whenever the view shares storage with its source.
    pub(super) fn derive_view(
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

    pub(super) fn tensor_narrow(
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

    pub(super) fn tensor_transpose(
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

    pub(super) fn tensor_permute(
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

    pub(super) fn tensor_broadcast_as(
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

    pub(super) fn tensor_view_as(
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

    pub(super) fn tensor_read_bytes(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u8>, String> {
        let bound = self.resolve_tensor(handles, tensor)?;
        read_bytes_of(&bound)
    }

    /// Returns a bound `Tensor` for `handle`, materializing a `Declared` writable slot on
    /// demand.
    pub(super) fn storage_or_read(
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
    pub(super) fn copy(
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
                            OPEN_CONSTANT,
                            to_dtype,
                            typed.shape(),
                            &bytes,
                            OPEN_PRODUCER,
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
                        run_copy_strided(&meta_src, &to_pending.meta)?;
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
                        run_copy_strided(&meta_src, &to_pending.meta)?;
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
                .constant(OPEN_CONSTANT, element, typed.shape(), &bytes, OPEN_PRODUCER)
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
    /// `present` for the step in progress (`hlse::context::Field`): the requests' span
    /// offsets, lengths, pages of this layer field, checkpoints and checkpoint pages, the field's
    /// view of the device arena (written in place), in a step that keeps a state after each token
    /// the page after each token (handle zero otherwise), and the tokens each request advances
    /// by; with the positions one page of the context holds and the step's span
    /// ([`ForwardBatch::span`]).
    ///
    /// While a diagnostic forward compares a generation's kernels, the states of every page the
    /// kernel may write are kept first, so the comparison can put them back.
    pub(super) fn context_field(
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

        // A page column holds a row a layer field (`ops::ForwardBatch::state_pages`): this field's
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
        if self.comparing {
            self.save_overwritten_field(
                handles,
                present,
                name,
                dtype,
                (&lent[2], &lent[4], token_pages.as_ref(), &lent[5]),
            )?;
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
    /// `present` for the step in progress (`hlse::context::Pages`): the field of every page of
    /// the arena's view the layer addresses (written in place), its pages at the stride of the
    /// context's alignment, each page's scale when the arena keeps the field in E4M3 (handle zero
    /// otherwise), the pages' written flags, the layer's page table of the rows, their lengths,
    /// span offsets and query counts, the layer's slot of each token, the kernel workspace, the
    /// writable bits of the rows' blocks and, for a field stored in E4M3 in a verification, the
    /// layer's step entries of the field (handle zero otherwise); with the positions one block
    /// holds and the step's span.
    ///
    /// The field is the one the model declared under `name`, whichever its place among the
    /// context's fields. While a diagnostic forward compares a generation's kernels, the rows of a
    /// contiguous field the step's tokens may write are kept first, so the comparison can put
    /// them back.
    pub(super) fn context_pages(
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
            pages
                .step_entries(layer, name)
                .map_err(|error| error.to_string())?,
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

    pub(super) fn all_reduce(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axis: Axis,
        tensor: u32,
    ) -> Result<(), String> {
        let x = self.storage(handles, tensor)?;
        self.along(axis, || ops::collective::all_reduce(&x))
            .map_err(|error| format!("all_reduce: {error}"))
    }

    pub(super) fn all_gather(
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
        self.along(axis, || ops::collective::all_gather(&send, &receive))
            .map_err(|error| format!("all_gather: {error}"))
    }

    pub(super) fn all_to_all(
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
        self.along(axis, || ops::collective::all_to_all(&send, &receive))
            .map_err(|error| format!("all_to_all: {error}"))
    }

    /// The exchange transport the forward is lent, for a collective along `axis`, which only the
    /// expert axis's routes travel over.
    pub(super) fn transport_along(&self, axis: Axis) -> Result<ops::ExpertExchange, String> {
        if axis != Axis::Experts {
            return Err(format!(
                "routes are dispatched and combined along the expert axis, not {axis:?}"
            ));
        }
        self.exchange().cloned()
    }

    /// The rows one launch of the transport sends or takes back, `[tokens, hidden]`: at most one
    /// rank's block of it.
    pub(super) fn exchanged_rows(
        tokens: usize,
        exchange: &ops::ExpertExchange,
    ) -> Result<u32, String> {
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
    pub(super) fn live_tokens(&self) -> Option<Tensor> {
        // SAFETY: set by `lend_step` for the step in progress.
        let batch = self.batch.map(|batch| unsafe { &*batch })?;
        live_tokens(batch, &self.mesh).cloned()
    }

    /// The expert axis's dispatch (`collective::dispatch`): the step's live rows of `hidden`,
    /// with their routes `ids` and `weights`, sent over the forward's transport to the ranks
    /// that hold their experts, and what this rank received lent to the forward: the rows, their
    /// ids, weights and live count read-only, the sums its experts leave writable, each the
    /// step's capacity of every rank's block.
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
        let live = self.live_tokens();

        let operand =
            |tensor: &Tensor| ops::operand(tensor).map_err(|error| format!("dispatch: {error}"));
        let hidden_rows = hidden
            .dims()
            .first()
            .copied()
            .ok_or_else(|| "dispatch: scalar hidden tensor has no row dimension".to_owned())?;
        ops::collective::expert_exchange(ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(hidden_rows, &exchange)?,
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
    pub(super) fn combine(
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
        if operand(&sums)?.address() != operand(&exchange.combined)?.address() {
            return Err(
                "combine: the sums are not the region the dispatch lent the experts".to_owned(),
            );
        }

        let out = self.storage(handles, out)?;
        let live = self.live_tokens();
        let out_rows = out
            .dims()
            .first()
            .copied()
            .ok_or_else(|| "combine: scalar output tensor has no row dimension".to_owned())?;
        ops::collective::expert_exchange(ops::moe::ExchangeArgs {
            tokens: Self::exchanged_rows(out_rows, &exchange)?,
            live: live.as_ref().map(operand).transpose()?,
            out: operand(&out)?,
            ..exchange.launch(ops::moe::exchange::Mode::Combine)
        })
        .map_err(|error| format!("combine: {error}"))?;
        self.launched += 1;
        Ok(())
    }

    pub(super) fn broadcast(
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
            received = Some(ops::collective::broadcast(&x, u64::from(root))?);
            Ok(())
        })
        .map_err(|error| format!("broadcast: {error}"))?;
        let received = received.ok_or("broadcast: the collective returned nothing")?;
        Ok(adopt_slot(handles, Slot::Bound(received), Access::Write))
    }

    pub(super) fn start_all_to_all(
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
            started = ops::collective::start_all_to_all(&send, &receive)?;
            Ok(())
        })
        .map_err(|error| format!("start_all_to_all: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    pub(super) fn start_gather_rows(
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
            started = ops::collective::start_gather_rows(&gathered, own, first, count)?;
            Ok(())
        })
        .map_err(|error| format!("start_gather_rows: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    pub(super) fn wait(&self, axis: Axis, work: u32) -> Result<(), String> {
        self.along(axis, || ops::collective::finish(work as usize))
            .map_err(|error| format!("wait: {error}"))
    }

    pub(super) fn compile_module(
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

    pub(super) fn launch_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.issue_module(
            handles,
            module,
            grid,
            arguments,
            (Issue::Launch, Reach::Rank),
        )
        .map(|_| ())
    }

    /// Starts `module` beside the forward (`compute::start`): the value names it to
    /// [`TensorHost::finish`].
    pub(super) fn start_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<u32, String> {
        let started = self.issue_module(
            handles,
            module,
            grid,
            arguments,
            (Issue::Start, Reach::Rank),
        )?;
        u32::try_from(started).map_err(|_| format!("started launch {started} has no handle"))
    }

    /// Orders the forward after the launch [`TensorHost::start_module`] named `started`.
    pub(super) fn finish(&self, started: u32) -> Result<(), String> {
        ops::compute::finish(started as usize)
            .map_err(|error| format!("finishing a started launch: {error}"))
    }

    /// Attempts to lazily record an open-time `Module::launch` writing only unfinalized pending
    /// buffers from provenance-tracked inputs. Returns `Ok(true)` when recorded (deferring GPU
    /// execution to `finalize_open` on a Storage Server miss), or `Ok(false)` to fall through to
    /// immediate execution.
    pub(super) fn try_record_launch(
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

        self.derived.record_launch(module.clone(), grid, recorded)?;
        Ok(true)
    }

    /// Issues `module` over `grid` with `arguments` as `issue` states, meeting the ranks `reach`
    /// states (a rank's own kernel takes no symmetric buffer), each tensor handle resolved to the
    /// tensor it names; a started launch's value, zero for a launch.
    pub(super) fn issue_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
        (issue, reach): (Issue, Reach),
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

        let active_device = active_device();
        super::super::compute::launch(&held, grid, arguments, (issue, reach), |handle, written| {
            self.operand(handles, (handle, written), active_device.as_ref())
        })
    }

    /// The bytes of device workspace a launch of `module` over `arguments` takes, which the
    /// module's plan entry states (`compute::plan`): each tensor handle resolved as a launch
    /// resolves it, and nothing run on the device.
    pub(super) fn plan_module(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        module: u32,
        arguments: &[Argument],
    ) -> Result<u64, String> {
        let held = handles
            .check(module, Objects::MODULE_INTERFACE, Access::Read)
            .map_err(|fault| fault.to_string())?
            .downcast_ref::<ops::compute::Module>()
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;
        let active_device = active_device();
        super::super::compute::plan(&held, arguments, |handle, written| {
            self.operand(handles, (handle, written), active_device.as_ref())
        })
    }

    /// The tensor a kernel takes for `handle`, which it writes when `written`: a host tensor is
    /// read from a copy on `device`, the device the installed context launches on.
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
            // A kernel reads a host tensor from a device copy of it; what it wrote into such a
            // copy would be lost, so a host tensor is no written argument.
            if written {
                return Err(format!(
                    "tensor {handle} is on the host, which a kernel cannot write in place"
                ));
            }
            if let Some(device) = device {
                return tensor
                    .to_device(device)
                    .map_err(|error| format!("moving host operand {handle} to device: {error}"));
            }
        }
        Ok(tensor)
    }

    /// Launches `module` as a collective of the ranks of axis `axis` (`collective::launch`):
    /// along the axis, issued as the axis's collectives are ([`ops::collective::issue`]).
    pub(super) fn launch_along(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (module, axis): (u32, u32),
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.issue_along(handles, (module, axis), grid, arguments, Issue::Launch)
            .map(|_| ())
    }

    /// Starts `module` beside the forward as a collective of the ranks of axis `axis`
    /// (`collective::start`): issued as the axis's collectives are ([`ops::collective::issue`]),
    /// so a meta or planning forward issues nothing and the value it returns then names no
    /// launch, which [`TensorHost::finish`] passes at once.
    pub(super) fn start_along(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (module, axis): (u32, u32),
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<u32, String> {
        let started = self.issue_along(handles, (module, axis), grid, arguments, Issue::Start)?;
        u32::try_from(started).map_err(|_| format!("started launch {started} has no handle"))
    }

    /// Issues `module` as `issue` states along axis `axis`, as the axis's collectives are issued:
    /// the launch's value, or 0 (no started launch) where the context issues no collective.
    fn issue_along(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        (module, axis): (u32, u32),
        grid: [u64; 3],
        arguments: &[Argument],
        issue: Issue,
    ) -> Result<usize, String> {
        let axis = axis_of(axis)?;
        let position = self.position(axis)?;
        let mut issued_value = 0;
        let mut failed = None;
        let mut collective = || {
            ops::collective::issue(|| {
                match self.issue_module(handles, module, grid, arguments, (issue, Reach::Axis)) {
                    Ok(value) => issued_value = value,
                    Err(error) => failed = Some(error),
                }
                Ok(())
            })
        };
        let issued = match position {
            Some(position) => {
                ops::collective::along(position, collective).and_then(|issued| issued)
            }
            None => collective(),
        };
        if let Some(error) = failed {
            return Err(error);
        }
        issued.map_err(|error| format!("a collective launch along {axis:?}: {error}"))?;
        Ok(issued_value)
    }

    /// The ranks the symmetric buffers of axis `axis` span (`collective::symmetric_ranks`),
    /// reserving none; `None` when the axis's communicator has no heap of symmetric buffers.
    pub(super) fn symmetric_ranks(&self, axis: u32) -> Result<Option<u64>, String> {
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
    pub(super) fn symmetric(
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
}

/// The device the installed context launches on, a meta device under a meta context; `None`
/// when no context is installed.
pub(super) fn active_device() -> Option<Device> {
    match ops::compute::device() {
        Ok(Some(id)) => Some(ops::cuda(id.0 as usize)),
        Ok(None) => Some(ops::meta()),
        Err(_) => None,
    }
}

/// Invokes the registered `CopyStrided` operator from `src` into `dst`.
pub(super) fn run_copy_strided(src: &Tensor, dst: &Tensor) -> Result<(), String> {
    let dst_op = ops::operand(dst).map_err(|error| error.to_string())?;
    let src_op = ops::operand(src).map_err(|error| error.to_string())?;
    ops::call::<ops::copy_strided::CopyStrided>(ops::copy_strided::Args {
        source: src_op,
        destination: dst_op,
    })
    .map_err(|error| format!("copy_strided: {error}"))
}
