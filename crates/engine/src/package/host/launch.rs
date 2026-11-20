//! Base kernel dispatch, update-comparison reference execution, probe bracketing, and
//! native base-object interface backends for [`TensorHost`].

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

use nn::TokenBatch;
use nn::functional::{self as f, Activation, WeightOrder};
use nn::modules::{Precision, RotaryConfig, Spectrum};
use registry::{
    Access, Argument, Fault, Handle, Handles, InterfaceBackend, ObjectEntry, Objects,
    OperatorBackend, module_extra_borrows, ok_reply, reply, tensor_extra_borrows,
};
use service::lock;
use tensor::{DType, Device, Shape, Tensor};
use uniserve::interface::Interface;
use uniserve::mesh::{Axis, DeviceMesh, Split};
use uniserve::objects::{
    CheckpointObject, DeviceObject, ModuleObject, RequestStoreObject, TensorObject,
};

use crate::memory::cache::Blocks;

use super::files::{concatenated, extents, holds, shard, staged};
use super::weights::{Stacks, exchange_fused, held_experts};
use super::{
    ExpertStacks, MATRICES, Overwritten, PlaneSnapshot, RING_KEYS, RING_POSITIONS, Share, Slot,
    StoredRead, TensorHost, WINDOW, activation, adopt_slot, code, derive_slot, dtype, expert_slots,
    lend_slot, ordered_slots, record_field, ring_lanes, slot_ref, state_axes,
};

/// Decodes a boundary mesh-axis code into [`Axis`].
fn axis_of(code: u32) -> Result<Axis, String> {
    Axis::of(code).ok_or_else(|| format!("no mesh axis has the code {code}"))
}

/// The batch's count of live tokens as a routed block of a rank at `mesh` reads it: a member of
/// a sequence split routes every row of its share, which the whole batch's count does not bound.
fn live_tokens<'a>(batch: &'a TokenBatch, mesh: &DeviceMesh) -> Option<&'a Tensor> {
    match mesh.sequence.parts {
        1 => batch.live_tokens.as_ref(),
        _ => None,
    }
}

/// Writes `key` and `value`, the batch's `[tokens, kv_heads, head_dim]` keys and values, into
/// layer `layer` of the appended context `pages` at the batch's positions (its slot mapping).
fn write_keys(
    batch: &TokenBatch,
    pages: &Blocks,
    layer: usize,
    (key, value): (&Tensor, &Tensor),
) -> nn::Result<()> {
    let planes = pages.planes(layer)?;
    let flags = pages.flags(layer)?;
    let scales = pages.scales(layer)?;

    f::kv_write_(
        batch,
        (&planes.0, &planes.1),
        (&flags.0, &flags.1),
        (scales.0.as_ref(), scales.1.as_ref()),
        key,
        value,
    )
}

/// The elements one request's state of field `field` of the overwritten context whose present
/// half is `present` holds.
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

/// The states of `blocks` of the field's view `view`, `[frames, frame_elements]` F32 whose block
/// `b` holds `elements` from element `b · frame_elements`, copied into a `[blocks, elements]`
/// snapshot (`cache_block_snapshot`).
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

/// Writes `snapshot`, a [`block_snapshot`] of `blocks`, back into the field's view `view`
/// (`cache_block_scatter`).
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

/// The view `view` as `[frames, elements]` blocks one frame apart, and `blocks` as the `[count]`
/// I64 device indices the block copies read.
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

/// Unique in-bounds row indices written by a step's `slot_mapping` into an `index_keys` plane
/// with `ratio` positions per key and `total_rows` rows.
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
        // SAFETY: `host` holds `count` u32 elements and the event synchronize below finishes the
        // copy before `host` is read.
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

/// Copies `slots` rows (each `row_elems` contiguous elements) out of `plane` on `stream`.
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
        // SAFETY: `slot < total_rows` was checked by `active_plane_slots`, `plane` is contiguous,
        // and `snapshot` holds `slots.len()` contiguous rows of `row_bytes`.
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

/// Writes `snapshot` (from [`gather_plane_rows`]) back into `plane` at `slots` on `stream`.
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
        // SAFETY: `slot < total_rows` and `snapshot` holds `slots.len()` rows of `row_bytes`.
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

impl TensorHost {
    /// Computes the call at `key` on `arguments` with the kernel the module of the replaced
    /// model's instance registers at the longest path covering the key (`Kernel`'s
    /// `launch_arguments`): each tensor is lent into that instance's handles for the call, and a
    /// tensor it wrote is taken back at its own handle, a declared tensor the kernel made the
    /// storage of included. Returns whether such a kernel computed the call: `false` while no
    /// model is replaced, or its module registers no kernel covering the key.
    ///
    /// # Errors
    ///
    /// The replaced instance's refusal or its kernel's failure, a handle that names no tensor, or
    /// a kernel that made tensors.
    fn has_replaced(&self, key: &str) -> bool {
        self.replaced
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
            .is_some_and(|replaced| replaced.has_reference(key))
    }

    /// Whether the base covers `key` via [`Self::launch`] or [`Self::launch_layer`].
    pub(super) fn covers_base(key: &str) -> bool {
        let operator = key.split('/').next().unwrap_or(key);
        matches!(
            operator,
            "load"
                | "inv_freq"
                | "embedding"
                | "accept"
                | "gemm"
                | "mxfp8_gemm"
                | "rms_norm"
                | "add_rms_norm"
                | "silu_and_mul"
                | "rotary"
                | "qk_norm_rope"
                | "paged_attention"
                | "index_select"
                | "vocab_unpad"
                | "sample"
                | "cat"
                | "contiguous"
                | "act_and_mul"
                | "gated_rms_norm"
                | "topk_softmax"
                | "expert_exchange"
                | "moe_sort"
                | "gather_gemm"
                | "route_gemm"
                | "moe_unpermute"
                | "sigmoid_gated_add"
                | "causal_conv1d"
                | "gated_delta_rule"
                | "experts"
                | "kv_write"
                | "index_keys"
                | "index_scores"
                | "indexed_attention"
                | "ring"
                | "token_history"
                | "top_k"
                | "index_put"
        ) || Self::covers_layer(operator)
    }

    fn launch_replaced(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<bool, String> {
        let Some(replaced) = self.replaced.as_ref().and_then(std::sync::Weak::upgrade) else {
            return Ok(false);
        };
        replaced.launch_reference(key, arguments, handles, &mut self.launched)
    }

    /// The base's kernel at `key` on `arguments`.
    pub(crate) fn launch(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        LaunchOps {
            host: self,
            handles,
        }
        .run(key, arguments)
    }
}

/// Scopes [`TensorHost`] alongside the active [`Handles`] table for base operator dispatch.
struct LaunchOps<'a> {
    host: &'a mut TensorHost,
    handles: &'a mut Handles<ObjectEntry>,
}

impl Deref for LaunchOps<'_> {
    type Target = TensorHost;

    fn deref(&self) -> &Self::Target {
        self.host
    }
}

impl DerefMut for LaunchOps<'_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.host
    }
}

impl LaunchOps<'_> {
    fn tensor(&self, handle: u32) -> Result<&Tensor, String> {
        self.host.tensor(self.handles, handle)
    }

    fn bind(&mut self, handle: u32, tensor: Tensor) -> Result<(), String> {
        self.host.bind(self.handles, handle, tensor)
    }

    fn slot_dtype(&self, handle: u32) -> Option<DType> {
        self.host.slot_dtype(self.handles, handle)
    }

    fn projection_of(&self, weight: u32) -> Option<&Arc<nn::modules::Linear>> {
        self.host.projection_of(self.handles, weight)
    }

    fn brought(&mut self, handle: u32, pinned: Option<DType>) -> Result<Tensor, String> {
        self.host.brought(self.handles, handle, pinned)
    }

    fn adopt_read(&mut self, slot: Slot) -> u32 {
        adopt_slot(self.handles, slot, Access::Read)
    }

    fn adopt_write(&mut self, slot: Slot) -> u32 {
        adopt_slot(self.handles, slot, Access::Write)
    }

    fn launch_layer(&mut self, key: &str, arguments: &[Argument]) -> Option<Result<Vec<u32>, String>> {
        self.host.launch_layer(self.handles, key, arguments)
    }

    fn run(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        self.launched += 1;
        let operator = key.split('/').next().unwrap_or(key);
        let fail = |error: nn::Error| format!("{key}: {error}");

        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                // A projection is on the device as the base loaded it.
                if let Some(Slot::Projection(projection)) = slot_ref(self.handles, *stored) {
                    let projection = projection.clone();
                    return Ok(vec![self.adopt_read(Slot::Projection(projection))]);
                }
                // The checkpoint's tensor, as its loader reads it onto the device.
                let tensor = self.brought(*stored, None)?;
                let handle = self.adopt_read(Slot::Bound(tensor));
                if let Some(name) = self.read.get(stored).cloned() {
                    self.read.insert(handle, name);
                }
                Ok(vec![handle])
            }

            (
                "inv_freq",
                [
                    Argument::Float(theta),
                    Argument::Integer(dim),
                    Argument::Output,
                ],
            ) => {
                let config = RotaryConfig {
                    theta: *theta,
                    dim: *dim as u32,
                    spectrum: Spectrum::Default,
                    precision: Precision::F32,
                };
                let frequencies = config.inverse_frequencies().map_err(fail)?;
                let tensor = self.opened(format!("inv_freq/{theta}/{dim}"), |loader| {
                    loader
                        .root()
                        .pp("rotary_emb")
                        .constant("inv_freq", DType::F32, frequencies.len(), &frequencies)
                        .map_err(fail)
                })?;
                Ok(vec![self.adopt_read(Slot::Bound(tensor))])
            }

            (
                "embedding",
                [
                    Argument::Read(ids),
                    Argument::Read(table),
                    Argument::Integer(first),
                    Argument::Write(out),
                ],
            ) => {
                let embedded =
                    f::embedding(self.tensor(*ids)?, self.tensor(*table)?, *first as u32)
                        .map_err(fail)?;
                self.bind(*out, embedded)?;
                Ok(Vec::new())
            }

            // A verification's acceptance (`uniserve::speculative::Accept`): the base's kernel,
            // which a call from the runner reaches when no kernel of the module covers it.
            (
                "accept",
                [
                    Argument::Read(chosen),
                    Argument::Read(drafts),
                    Argument::Read(windows),
                    Argument::Read(firsts),
                    Argument::Write(agreed),
                    Argument::Write(last),
                ],
            ) => {
                let (accepted, ends) = crate::runner::causal_lm::speculation::accept(
                    self.tensor(*chosen)?,
                    self.tensor(*drafts)?,
                    self.tensor(*windows)?,
                    self.tensor(*firsts)?,
                )
                .map_err(fail)?;
                self.bind(*agreed, accepted)?;
                self.bind(*last, ends)?;
                Ok(Vec::new())
            }

            (
                "gemm",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Write(out),
                ],
            ) => {
                let x_tensor = self.tensor(*x)?;
                let out_dtype = self.slot_dtype(*out).unwrap_or_else(|| x_tensor.dtype());
                let product = match self.projection_of(*weight) {
                    Some(projection) if out_dtype == x_tensor.dtype() => {
                        projection.forward(x_tensor)
                    }
                    _ => f::linear_as(
                        x_tensor,
                        self.tensor(*weight)?,
                        None,
                        WeightOrder::NxK,
                        out_dtype,
                    ),
                }
                .map_err(fail)?;
                self.bind(*out, product)?;
                Ok(Vec::new())
            }

            (
                "mxfp8_gemm",
                [
                    Argument::Read(codes),
                    Argument::Read(a_scale),
                    Argument::Read(weight),
                    Argument::Read(w_scale),
                    Argument::Integer(groups),
                    Argument::Write(out),
                ],
            ) => {
                let out_dtype = self.slot_dtype(*out).unwrap_or(DType::BF16);
                let product = f::mxfp8_gemm(
                    self.tensor(*codes)?,
                    self.tensor(*a_scale)?,
                    self.tensor(*weight)?,
                    self.tensor(*w_scale)?,
                    *groups,
                    out_dtype,
                )
                .map_err(fail)?;
                self.bind(*out, product)?;
                Ok(Vec::new())
            }

            (
                "rms_norm",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Integer(centred),
                    Argument::Write(out),
                ],
            ) => {
                let x = self.tensor(*x)?;
                let normalized =
                    f::rms_norm(x, self.tensor(*weight)?, *eps, *centred != 0, x.dtype())
                        .map_err(fail)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "add_rms_norm",
                [
                    Argument::Read(x),
                    Argument::Write(residual),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Integer(centred),
                    Argument::Write(out),
                ],
            ) => {
                let (normalized, sum) = f::add_rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*residual)?,
                    self.tensor(*weight)?,
                    *eps,
                    *centred != 0,
                )
                .map_err(fail)?;
                self.bind(*residual, sum)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "silu_and_mul",
                [
                    Argument::Read(gate),
                    Argument::Read(up),
                    Argument::Write(out),
                ],
            ) => {
                let gated = f::act_and_mul(
                    self.tensor(*gate)?,
                    self.tensor(*up)?,
                    Activation::Silu,
                    false,
                )
                .map_err(fail)?;
                self.bind(*out, gated)?;
                Ok(Vec::new())
            }

            (
                "rotary",
                [
                    Argument::Read(positions),
                    Argument::Read(inv_freq),
                    Argument::Write(cos),
                    Argument::Write(sin),
                ],
            ) => {
                let (cosines, sines) = f::rotary_factors(
                    self.tensor(*positions)?,
                    self.tensor(*inv_freq)?,
                    &[],
                    false,
                )
                .map_err(fail)?;
                self.bind(*cos, cosines)?;
                self.bind(*sin, sines)?;
                Ok(Vec::new())
            }

            (
                "qk_norm_rope",
                [
                    Argument::Write(query),
                    Argument::Write(key),
                    Argument::Read(query_weight),
                    Argument::Read(key_weight),
                    Argument::Read(cos),
                    Argument::Read(sin),
                    Argument::Float(eps),
                    Argument::Integer(centred),
                ],
            ) => {
                let (turned_query, turned_key) = f::qk_norm_rope(
                    self.tensor(*query)?,
                    self.tensor(*key)?,
                    Some((self.tensor(*query_weight)?, self.tensor(*key_weight)?)),
                    self.tensor(*cos)?,
                    self.tensor(*sin)?,
                    *eps,
                    *centred != 0,
                )
                .map_err(fail)?;
                self.bind(*query, turned_query)?;
                self.bind(*key, turned_key)?;
                Ok(Vec::new())
            }

            (
                "paged_attention",
                [
                    Argument::Read(query),
                    Argument::Read(key),
                    Argument::Read(value),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Float(scale),
                    Argument::Integer(max_kv_len),
                    Argument::Write(out),
                ],
            ) => {
                let (query, key, value) = (
                    self.tensor(*query)?.clone(),
                    self.tensor(*key)?.clone(),
                    self.tensor(*value)?.clone(),
                );
                let layer = *layer as usize;
                let (batch, pages) = self.pages(*present)?;

                // The decode kernel's arrival counters live in the context's workspace, which
                // every forward reuses: they are cleared once, before the context's first layer,
                // for the batch's rows of the query heads.
                if layer == 0 {
                    let heads = query.dims().get(1).copied().unwrap_or(0) as u32;
                    f::zero_arrival_counters_(&pages.workspace, batch.rows(), heads)
                        .map_err(fail)?;
                }
                let planes = pages.planes(layer).map_err(fail)?;
                let scales = pages.scales(layer).map_err(fail)?;
                write_keys(batch, pages, layer, (&key, &value)).map_err(fail)?;
                let attended = f::paged_attention(
                    &query,
                    batch,
                    (&planes.0, &planes.1),
                    (scales.0.as_ref(), scales.1.as_ref()),
                    (&pages.tables, &pages.workspace),
                    *scale,
                    None,
                    *max_kv_len as u32,
                )
                .map_err(fail)?;
                self.bind(*out, attended)?;
                Ok(Vec::new())
            }

            (
                "index_select",
                [
                    Argument::Read(x),
                    Argument::Read(indices),
                    Argument::Write(out),
                ],
            ) => {
                let selected = self
                    .tensor(*x)?
                    .index_select(self.tensor(*indices)?, 0)
                    .map_err(|error| format!("{key}: {error}"))?;
                self.bind(*out, selected)?;
                Ok(Vec::new())
            }

            (
                "vocab_unpad",
                [
                    Argument::Read(projected),
                    Argument::Integer(vocabulary),
                    Argument::Integer(ranks),
                    Argument::Write(out),
                ],
            ) => {
                let logits =
                    f::vocab_unpad(self.tensor(*projected)?, *vocabulary as u32, *ranks as u32)
                        .map_err(fail)?;
                self.bind(*out, logits)?;
                Ok(Vec::new())
            }

            (
                "sample",
                [
                    Argument::Read(logits),
                    Argument::Read(_sampling),
                    Argument::Write(tokens),
                ],
            ) => {
                // The runner's selection of each row's token: its sampler over the batch's
                // parameters and draws.
                let logits = self.tensor(*logits)?.clone();
                let chosen = (self.select()?)(&logits).map_err(fail)?;
                self.bind(*tokens, chosen)?;
                Ok(Vec::new())
            }

            (
                "cat",
                [
                    Argument::Read(left),
                    Argument::Read(right),
                    Argument::Write(out),
                ],
            ) => {
                let left = self.tensor(*left)?;
                let axis = left.rank().saturating_sub(1);
                let joined = Tensor::cat(&[left, self.tensor(*right)?], axis)
                    .map_err(|error| format!("{key}: {error}"))?;
                self.bind(*out, joined)?;
                Ok(Vec::new())
            }

            ("contiguous", [Argument::Read(x), Argument::Output]) => {
                let laid = self
                    .tensor(*x)?
                    .contiguous()
                    .map_err(|error| format!("{key}: {error}"))?;
                Ok(vec![self.adopt_write(Slot::Bound(laid))])
            }

            (
                "act_and_mul",
                [
                    Argument::Read(gate),
                    Argument::Read(value),
                    Argument::Integer(code),
                    Argument::Integer(stepwise),
                    Argument::Output,
                ],
            ) => {
                let gated = f::act_and_mul(
                    self.tensor(*gate)?,
                    self.tensor(*value)?,
                    activation(*code)?,
                    *stepwise != 0,
                )
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(gated))])
            }

            (
                "gated_rms_norm",
                [
                    Argument::Read(x),
                    Argument::Read(gate),
                    Argument::Read(weight),
                    Argument::Float(eps),
                    Argument::Integer(sigmoid),
                    Argument::Write(out),
                ],
            ) => {
                let normalized = f::gated_rms_norm(
                    self.tensor(*x)?,
                    self.tensor(*gate)?,
                    self.tensor(*weight)?,
                    *eps,
                    *sigmoid != 0,
                )
                .map_err(fail)?;
                self.bind(*out, normalized)?;
                Ok(Vec::new())
            }

            (
                "topk_softmax",
                [
                    Argument::Read(scores),
                    Argument::Integer(top),
                    Argument::Integer(renormalize),
                    Argument::Text(block),
                    Argument::Write(ids),
                    Argument::Write(weights),
                ],
            ) => {
                let scores = self.tensor(*scores)?;
                let experts = scores.dims().get(1).copied().unwrap_or(0);
                let slots = self
                    .opened
                    .get(&ordered_slots(block))
                    .or_else(|| self.opened.get(&expert_slots(experts)))
                    .ok_or_else(|| format!("{key}: no expert slots of {experts} experts"))?;
                let batch = self.step()?;

                // The routes of the batch's live tokens count into the block's expert load, when
                // the serving context lends one under its name.
                let load = match block.as_str() {
                    "" => None,
                    block => ops::moe::layer_load(block),
                };
                let (routes, route_weights) = f::topk_softmax(
                    scores,
                    *top as u32,
                    *renormalize != 0,
                    None,
                    Some(slots),
                    live_tokens(batch, &self.mesh),
                    load.as_ref(),
                )
                .map_err(fail)?;
                self.bind(*ids, routes)?;
                self.bind(*weights, route_weights)?;
                Ok(Vec::new())
            }

            (
                "expert_exchange",
                [
                    Argument::Read(hidden),
                    Argument::Read(ids),
                    Argument::Read(weights),
                    Argument::Read(up_gate),
                    Argument::Read(down),
                    Argument::Integer(experts),
                    Argument::Integer(code),
                    Argument::Write(out),
                ],
            ) => {
                let batch = self.step()?;
                let routes = (
                    self.tensor(*hidden)?,
                    self.tensor(*ids)?,
                    self.tensor(*weights)?,
                );
                let live = live_tokens(batch, &self.mesh);
                // Packed experts laid out for the exchange run in its one launch.
                let routed = match (self.packed.get(up_gate), self.packed.get(down)) {
                    (Some(gated), Some(projected)) => {
                        let tables = self.fused.get(up_gate).ok_or_else(|| {
                            format!("{key}: packed experts not laid out for an exchange")
                        })?;
                        exchange_fused(
                            routes,
                            (gated, projected, tables),
                            *experts as u32,
                            live,
                            self.exchange()?,
                        )
                    }
                    _ => self.exchange_routes(
                        routes,
                        match (self.weight_only.get(up_gate), self.weight_only.get(down)) {
                            (Some(gated), Some(projected)) => Stacks::WeightOnly(gated, projected),
                            _ => Stacks::Dense(self.tensor(*up_gate)?, self.tensor(*down)?),
                        },
                        *experts as usize,
                        activation(*code)?,
                        live,
                        self.exchange()?,
                    ),
                }
                .map_err(fail)?;
                self.bind(*out, routed)?;
                Ok(Vec::new())
            }

            (
                "moe_sort",
                [
                    Argument::Read(ids),
                    Argument::Read(weights),
                    Argument::Integer(experts),
                    Argument::Integer(first),
                    Argument::Integer(held),
                    Argument::Output,
                ],
            ) => {
                let batch = self.step()?;
                let maps = f::moe_sort(
                    self.tensor(*ids)?,
                    self.tensor(*weights)?,
                    *experts as u32,
                    *first as u32..(*first + *held) as u32,
                    live_tokens(batch, &self.mesh),
                )
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(maps))])
            }

            (
                "gather_gemm",
                [
                    Argument::Read(hidden),
                    Argument::Read(up_gate),
                    Argument::Read(ids),
                    Argument::Read(maps),
                    Argument::Integer(code),
                    Argument::Output,
                ],
            ) => {
                // A packed stack's products encode the rows they read, a weight-only stack's decode
                // the weights: the stack's own kernels.
                if let Some(stack) = self.weight_only.get(up_gate) {
                    let top = self.tensor(*ids)?.dims().get(1).copied().unwrap_or(0);
                    let gated = f::gather_dequant_gemm(
                        self.tensor(*hidden)?,
                        stack,
                        self.tensor(*maps)?,
                        activation(*code)?,
                        top,
                    )
                    .map_err(fail)?;
                    return Ok(vec![self.adopt_write(Slot::Bound(gated))]);
                }
                let gated = match self.packed.get(up_gate) {
                    Some(stack) => {
                        let top = self.tensor(*ids)?.dims().get(1).copied().unwrap_or(0);
                        f::gather_gemm_nvfp4(
                            self.tensor(*hidden)?,
                            stack,
                            self.tensor(*maps)?,
                            activation(*code)?,
                            top as u32,
                        )
                    }
                    None => f::gather_gemm(
                        self.tensor(*hidden)?,
                        self.tensor(*up_gate)?,
                        self.tensor(*ids)?,
                        self.tensor(*maps)?,
                        activation(*code)?,
                    ),
                }
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(gated))])
            }

            (
                "route_gemm",
                [
                    Argument::Read(gated),
                    Argument::Read(down),
                    Argument::Read(ids),
                    Argument::Read(maps),
                    Argument::Output,
                ],
            ) => {
                if let Some(stack) = self.weight_only.get(down) {
                    let routes = self.tensor(*ids)?.dims().to_vec();
                    let products = f::route_dequant_gemm(
                        self.tensor(*gated)?,
                        stack,
                        self.tensor(*maps)?,
                        (routes[0], routes[1]),
                    )
                    .map_err(fail)?;
                    return Ok(vec![self.adopt_write(Slot::Bound(products))]);
                }
                let products = match self.packed.get(down) {
                    Some(stack) => {
                        let routes = self.tensor(*ids)?.dims().to_vec();
                        let (tokens, top) = (routes.first(), routes.get(1));
                        f::route_gemm_nvfp4(
                            self.tensor(*gated)?,
                            stack,
                            self.tensor(*maps)?,
                            tokens.copied().unwrap_or(0),
                            top.copied().unwrap_or(0) as u32,
                        )
                    }
                    None => f::route_gemm(
                        self.tensor(*gated)?,
                        self.tensor(*down)?,
                        self.tensor(*ids)?,
                        self.tensor(*maps)?,
                    ),
                }
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(products))])
            }

            (
                "moe_unpermute",
                [
                    Argument::Read(products),
                    Argument::Read(maps),
                    Argument::Read(weights),
                    Argument::Write(out),
                ],
            ) => {
                let summed = f::moe_unpermute(
                    self.tensor(*products)?,
                    self.tensor(*maps)?,
                    self.tensor(*weights)?,
                    None,
                )
                .map_err(fail)?;
                self.bind(*out, summed)?;
                Ok(Vec::new())
            }

            (
                "sigmoid_gated_add",
                [
                    Argument::Read(update),
                    Argument::Read(gate),
                    Argument::Write(target),
                ],
            ) => {
                let added = f::sigmoid_gated_add_(
                    self.tensor(*target)?.clone(),
                    self.tensor(*update)?,
                    self.tensor(*gate)?,
                )
                .map_err(fail)?;
                self.bind(*target, added)?;
                Ok(Vec::new())
            }

            (
                "causal_conv1d",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    Argument::Integer(silu),
                    Argument::Integer(dilation),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Write(out),
                ],
            ) => {
                let (batch, buffers) = self.recurrent(*present, *layer, WINDOW)?;
                let mixed = f::causal_conv1d(
                    self.tensor(*x)?,
                    self.tensor(*weight)?,
                    (*dilation as u32, *silu != 0),
                    batch,
                    buffers,
                )
                .map_err(fail)?;
                self.bind(*out, mixed)?;
                Ok(Vec::new())
            }

            (
                "gated_delta_rule",
                [
                    Argument::Read(query),
                    Argument::Read(key_heads),
                    Argument::Read(value),
                    Argument::Read(a),
                    Argument::Read(b),
                    Argument::Read(a_log),
                    Argument::Read(dt_bias),
                    Argument::Integer(order),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Write(out),
                ],
            ) => {
                let axes = state_axes(*order)?;
                let (batch, buffers) = self.recurrent(*present, *layer, MATRICES)?;
                let core = f::gated_delta_rule(
                    self.tensor(*query)?,
                    self.tensor(*key_heads)?,
                    self.tensor(*value)?,
                    self.tensor(*a)?,
                    self.tensor(*b)?,
                    self.tensor(*a_log)?,
                    self.tensor(*dt_bias)?,
                    axes,
                    batch,
                    buffers,
                )
                .map_err(fail)?;
                self.bind(*out, core)?;
                Ok(Vec::new())
            }

            (
                "experts",
                [
                    Argument::Text(list),
                    Argument::Text(projections),
                    Argument::Integer(experts),
                    Argument::Text(block),
                    Argument::Integer(first),
                    Argument::Integer(held),
                    Argument::Integer(first_column),
                    Argument::Integer(columns),
                    Argument::Output,
                    Argument::Output,
                ],
            ) => {
                let projections: Vec<&str> = projections.split(',').collect();
                let &[up, gate, down] = projections.as_slice() else {
                    return Err(format!("{key}: projections `{projections:?}`"));
                };
                let window = held_experts(&self.order, block, *first as usize, *held as usize);
                let columns = *first_column as u32..(*first_column + *columns) as u32;
                let stacks = self.opened_experts(
                    list,
                    [up, gate, down],
                    &window,
                    (*experts as u32, columns),
                )?;

                match stacks {
                    ExpertStacks::Dense(up_gate, down) => Ok(vec![
                        self.adopt_read(Slot::Bound(up_gate)),
                        self.adopt_read(Slot::Bound(down)),
                    ]),
                    ExpertStacks::WeightOnly(up_gate, down) => {
                        let gated = self.adopt_read(Slot::Bound(up_gate.values.clone()));
                        let projected = self.adopt_read(Slot::Bound(down.values.clone()));
                        self.weight_only.insert(gated, *up_gate);
                        self.weight_only.insert(projected, *down);
                        Ok(vec![gated, projected])
                    }
                    ExpertStacks::Packed(up_gate, down, fused) => {
                        let gated = self.adopt_read(Slot::Bound(up_gate.values.clone()));
                        let projected = self.adopt_read(Slot::Bound(down.values.clone()));
                        self.packed.insert(gated, *up_gate);
                        self.packed.insert(projected, *down);
                        if let Some(tables) = fused {
                            self.fused.insert(gated, tables);
                        }
                        Ok(vec![gated, projected])
                    }
                }
            }

            (
                "kv_write",
                [
                    Argument::Read(key_heads),
                    Argument::Read(value),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                ],
            ) => {
                let (batch, pages) = self.pages(*present)?;
                write_keys(
                    batch,
                    pages,
                    *layer as usize,
                    (self.tensor(*key_heads)?, self.tensor(*value)?),
                )
                .map_err(fail)?;
                Ok(Vec::new())
            }

            (
                "index_keys",
                [
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Integer(_width),
                    Argument::Integer(ratio),
                    Argument::Output,
                    Argument::Output,
                    Argument::Output,
                ],
            ) => {
                let (batch, pages) = self.pages(*present)?;
                let keys = pages
                    .index_keys(*layer as usize)
                    .map_err(fail)?
                    .ok_or_else(|| format!("{key}: context layer {layer} holds no index keys"))?;
                let (tables, slots) = (pages.tables.clone(), batch.slot_mapping.clone());

                let keys_handle = self.adopt_write(Slot::Bound(keys));
                self.index_planes
                    .insert(keys_handle, (slots.clone(), (*ratio).max(1) as usize));
                Ok(vec![
                    keys_handle,
                    self.adopt_read(Slot::Bound(tables)),
                    self.adopt_read(Slot::Bound(slots)),
                ])
            }

            (
                "index_scores",
                [
                    Argument::Read(query),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Read(entry),
                    Argument::Read(visible),
                    Argument::Output,
                ],
            ) => {
                let (_, pages) = self.pages(*present)?;
                let keys = pages
                    .index_keys(*layer as usize)
                    .map_err(fail)?
                    .ok_or_else(|| format!("{key}: context layer {layer} holds no index keys"))?;
                let scores = f::index_scores(
                    self.tensor(*query)?,
                    &keys,
                    &pages.tables,
                    self.tensor(*entry)?,
                    self.tensor(*visible)?,
                )
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(scores))])
            }

            (
                "indexed_attention",
                [
                    Argument::Read(query),
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Read(entry),
                    Argument::Read(selection),
                    Argument::Float(scale),
                    Argument::Output,
                ],
            ) => {
                let (_, pages) = self.pages(*present)?;
                let planes = pages.planes(*layer as usize).map_err(fail)?;
                let attended = f::indexed_attention(
                    self.tensor(*query)?,
                    (&planes.0, &planes.1),
                    &pages.tables,
                    self.tensor(*entry)?,
                    self.tensor(*selection)?,
                    *scale,
                )
                .map_err(fail)?;
                Ok(vec![self.adopt_write(Slot::Bound(attended))])
            }

            (
                "ring",
                [
                    Argument::Read(_past),
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Integer(_),
                    Argument::Integer(_),
                    Argument::Integer(width),
                    Argument::Integer(_),
                    Argument::Integer(axes),
                    Argument::Output,
                    Argument::Output,
                ],
            ) => {
                // The ring's keys and their coordinates over the cache's pool, which the forward
                // reads and writes at its rows' blocks: each view `[frames, frame_elements]` as
                // `[frames, rows a frame holds, row]`, so a request's ring starts at row
                // `block · rows a frame holds` of the flattened rows. A coordinate row holds the
                // axes padded to a power of two, which a frame holds whole.
                let rows = |view: &Tensor, width: usize| -> Result<Tensor, String> {
                    let width = width.max(1);
                    let (frames, elements) = (view.dims()[0], view.dims()[1]);
                    if !elements.is_multiple_of(width) {
                        return Err(format!(
                            "{key}: a frame of {elements} elements holds no whole rows of {width}"
                        ));
                    }
                    view.reshape((frames, elements / width, width))
                        .map_err(|error| format!("{key}: {error}"))
                };
                let (_, keys) = self.recurrent(*present, *layer, RING_KEYS)?;
                let keys = rows(&keys.clone(), *width as usize)?;
                let (_, positions) = self.recurrent(*present, *layer, RING_POSITIONS)?;
                let positions = rows(&positions.clone(), ring_lanes(*axes as usize))?;

                Ok(vec![
                    self.adopt_write(Slot::Bound(keys)),
                    self.adopt_write(Slot::Bound(positions)),
                ])
            }

            ("token_history", [Argument::Integer(_), Argument::Integer(_), Argument::Output]) => {
                let batch = self.step()?;
                let history = batch
                    .token_history
                    .clone()
                    .ok_or_else(|| format!("{key}: the step lends no ids before its entries"))?;
                Ok(vec![self.adopt_read(Slot::Bound(history))])
            }

            (
                "top_k",
                [
                    Argument::Read(scores),
                    Argument::Integer(k),
                    Argument::Output,
                    Argument::Output,
                ],
            ) => {
                let (values, ids) = f::top_k(self.tensor(*scores)?, *k as u32).map_err(fail)?;
                Ok(vec![
                    self.adopt_write(Slot::Bound(values)),
                    self.adopt_write(Slot::Bound(ids)),
                ])
            }

            (
                "index_put",
                [
                    Argument::Write(into),
                    Argument::Read(at),
                    Argument::Read(source),
                ],
            ) => {
                f::place_rows_(
                    self.tensor(*into)?,
                    self.tensor(*at)?,
                    self.tensor(*source)?,
                )
                .map_err(fail)?;
                Ok(Vec::new())
            }

            _ => self.launch_layer(key, arguments).unwrap_or_else(|| {
                Err(format!(
                    "no kernel of the base covers `{key}` with {} arguments of these kinds",
                    arguments.len()
                ))
            }),
        }
    }
}

impl TensorHost {
    /// Wraps this host into a [`registry::Objects`] table registering `Checkpoint`, `Tensor`,
    /// `Device`, `Module`, `RequestStore`, base operators, and probe brackets. Returns the
    /// object table, the shared host handle, and the adopted read-only `"Checkpoint"` handle
    /// passed to `Model::open`.
    pub(crate) fn into_objects(self) -> (Objects, Arc<Mutex<Self>>, Handle) {
        let host = Arc::new(Mutex::new(self));
        let mut objects = Objects::new();
        objects.register_backend(CheckpointBackend(Arc::clone(&host)));
        let checkpoint = objects.adopt_payload(
            <dyn CheckpointObject as Interface>::NAME,
            (),
            Access::Read,
        );
        objects.register_backend(TensorBackend(Arc::clone(&host)));
        objects.register_backend_service(DeviceBackend(Arc::clone(&host)), Access::Write);
        objects.register_backend(ModuleBackend(Arc::clone(&host)));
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

    /// A bracketed function of the package entered (`exit` false) or returned, inside a forward:
    /// the context's profiler places its probe point while the forward is captured, which every
    /// replay of the graph then runs (`crate::profiling::markers`). A point the profiler cannot
    /// launch is logged; the forward goes on, as a probe never changes what it computes.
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

        // A compared call's candidate advances the states the reference advances after it: the
        // blocks it may write are kept as they are and written back when it ends.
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

        // Metadata tables [offsets, lengths, blocks, checkpoints, kept] are read-only; the state
        // pool view is writable.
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

    fn checkpoint_holds(&mut self, name: &str) -> Result<bool, String> {
        if let Some(holds) = self.holds.get(name) {
            return Ok(*holds);
        }
        let holds = holds(self.loader()?.checkpoint(), name);
        self.holds.insert(name.to_owned(), holds);
        Ok(holds)
    }

    pub(super) fn checkpoint_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        name: &str,
        axis: u32,
        split: Split,
    ) -> Result<u32, String> {
        let share = match split.parts {
            1 => Share::Whole,
            _ => Share::Split { axis, split },
        };
        if let Some(projection) = self.projection(name, share)? {
            return Ok(adopt_slot(handles, Slot::Projection(projection), Access::Read));
        }
        let read = match split.parts {
            1 => StoredRead::Whole(name.to_owned()),
            _ => StoredRead::Shard(name.to_owned(), axis, split),
        };
        let handle = self.stored(handles, read, |loader| {
            let (mut dims, dtype) = extents(loader.checkpoint(), name)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
            if split.parts > 1 {
                let (_, selection) = shard(name, &dims, (axis, split))?;
                for (axis, runs) in selection {
                    dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
                }
            }
            Ok((dims, dtype))
        })?;
        self.read.insert(handle, name.to_owned());
        Ok(handle)
    }

    fn tensor_host(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element: u32,
        bytes: &[u8],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let made = super::operators::host_tensor(&shape, dtype(element)?, bytes)?;

        Ok(adopt_slot(handles, Slot::Bound(made), Access::Write))
    }

    fn copy(
        &mut self,
        handles: &Handles<ObjectEntry>,
        to: u32,
        from: u32,
    ) -> Result<(), String> {
        self.tensor(handles, from)?;
        match &mut self.rows {
            Some((present, kept)) if *present == to => {
                *kept = Some(from);
                Ok(())
            }
            _ => Err(format!(
                "tensor {to} is no context of rows a copy keeps rows in"
            )),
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
            self.tensor(handles, send)?.clone(),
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
            self.tensor(handles, send)?.clone(),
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
            .tensor(handles, tensor)?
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
            self.tensor(handles, send)?.clone(),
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

    fn checkpoint_select(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        if let [(name, selection)] = parts
            && let [(0, runs)] = selection.as_slice()
            && let [(first, count)] = runs.as_slice()
            && let Some(projection) = self.projection(
                name,
                Share::Rows {
                    first: *first as usize,
                    count: *count as usize,
                },
            )?
        {
            return Ok(adopt_slot(handles, Slot::Projection(projection), Access::Read));
        }
        self.stored(handles, StoredRead::Select(parts.to_vec()), |loader| {
            let (stage, parts) = staged(loader.checkpoint(), parts)?;
            let (shape, _) = concatenated(&parts, |name| {
                stage
                    .tensor(name)
                    .map(|stored| stored.shape.dims().to_vec())
            })?;
            let (first, _) = parts.first().ok_or("a read of no parts")?;
            let dtype = stage
                .tensor(first)
                .map(|stored| stored.dtype)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
            Ok((shape, dtype))
        })
    }

    fn tensor_shape(
        &self,
        handles: &Handles<ObjectEntry>,
        tensor: u32,
    ) -> Result<Vec<u64>, String> {
        let shape = match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => tensor.dims().to_vec(),
            Some(Slot::Declared { shape, .. } | Slot::Stored { shape, .. }) => shape.clone(),
            Some(Slot::Projection(projection)) => projection.shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> Result<u32, String> {
        match slot_ref(handles, tensor) {
            Some(Slot::Bound(tensor)) => code(tensor.dtype()),
            Some(Slot::Declared { dtype, .. } | Slot::Stored { dtype, .. }) => code(*dtype),
            Some(Slot::Projection(projection)) => code(projection.dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    fn tensor_temporary(
        &self,
        handles: &mut Handles<ObjectEntry>,
        shape: &[u64],
        element: u32,
    ) -> Result<u32, String> {
        Ok(adopt_slot(
            handles,
            Slot::Declared {
                shape: shape.iter().map(|extent| *extent as usize).collect(),
                dtype: dtype(element)?,
            },
            Access::Write,
        ))
    }

    fn tensor_reshape(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        shape: &[u64],
    ) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let viewed = self
            .tensor(handles, tensor)?
            .reshape(Shape::from(shape))
            .map_err(|error| format!("reshaping tensor {tensor}: {error}"))?;

        let handle = derive_slot(handles, tensor, Slot::Bound(viewed))?;
        if let Some(name) = self.read.get(&tensor).cloned() {
            self.read.insert(handle, name);
        }
        if let Some(plane) = self.index_planes.get(&tensor).cloned() {
            self.index_planes.insert(handle, plane);
        }
        Ok(handle)
    }

    fn tensor_narrow(
        &self,
        handles: &mut Handles<ObjectEntry>,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let viewed = self
            .tensor(handles, tensor)?
            .narrow(axis as usize, start as usize, len as usize)
            .map_err(|error| format!("narrowing tensor {tensor}: {error}"))?;

        derive_slot(handles, tensor, Slot::Bound(viewed))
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

        super::super::compute::launch(&held, grid, arguments, |handle, written| {
            if written {
                self.storage(handles, handle)
            } else {
                self.tensor(handles, handle).cloned()
            }
        })
    }

    pub(crate) fn compares(&self, key: &str) -> bool {
        let active = ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key));
        active && (self.has_replaced(key) || Self::covers_base(key))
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

        let reference = if self.launch_replaced(handles, key, arguments)? {
            "module"
        } else {
            self.launch(handles, key, arguments)?;
            "base"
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
                let (name,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_file(&name))
            }
            1 => {
                let (name,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_holds(&name))
            }
            2 => {
                let (name, axis, split): (String, u32, Split) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_tensor(handles, &name, axis, split))
            }
            3 => {
                let (parts,): (Vec<uniserve::base::Part>,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_select(handles, &parts))
            }
            4 => {
                let (component,): (String,) = uniserve::abi::decode(input)?;
                reply(host.checkpoint_mesh(&component))
            }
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
                let (axis, own, first, count): (u32, u64, u64, u64) =
                    uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| {
                    host.start_gather_rows(handles, axis, handle, own, (first, count))
                }))
            }
            11 => {
                let (axis, root): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.broadcast(handles, axis, handle, root)))
            }
            12 => {
                let (layer, operator): (u64, String) = uniserve::abi::decode(input)?;
                reply(host.context_field(handles, handle, layer, &operator))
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
                let (shape, element, bytes): (Vec<u64>, u32, Vec<u8>) =
                    uniserve::abi::decode(input)?;
                reply(host.tensor_host(handles, &shape, element, &bytes))
            }
            3 => {
                let (source,): (Vec<u8>,) = uniserve::abi::decode(input)?;
                reply(host.compile_module(handles, &source))
            }
            4 => {
                let (block,): (String,) = uniserve::abi::decode(input)?;
                ok_reply(&host.expert_order(&block))
            }
            5 => {
                let (axis, work): (u32, u32) = uniserve::abi::decode(input)?;
                reply(axis_of(axis).and_then(|axis| host.wait(axis, work)))
            }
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
    fn call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        key: &str,
        arguments: &[Argument],
    ) -> Result<Vec<u32>, String> {
        lock(&self.0).launch(handles, key, arguments)
    }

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
        written: &[u32],
    ) -> Result<(), String> {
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
