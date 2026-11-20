//! The device backends for model and kernel packages:
//!
//! - [`TensorHost`] (`device = "cuda"`): wraps `tensor::Tensor` + `ops::compute` + `Handles`,
//!   providing strided/offset views via `Handles::derive`, unified `.cubin`/`.so` `Module::launch`,
//!   `Graph` replay, `Checkpoint` access (`load_format` + safetensors shard reads), and runtime
//!   step buffer lending (`DeviceObject::step_tensors`).
//! - [`ShapeHost`] (`device = "meta"`): wraps strided [`MetaTensor`] views, makes `Module::launch`
//!   and `Graph::replay` no-ops, and discovers model context/vocab/expert structure by running
//!   `uniserve-builtins` wasm kernels directly with zero hardcoded operator switches in `crates/`.

mod files;
mod launch;
mod projection;
mod shape;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::sync::{Arc, Weak};

use nn::family::ExpertOrder;
use nn::functional::{self as f, Activation, StateAxes};
use nn::quantization::{Declaration, Nvfp4Share, Nvfp4Stack, Scheme, StackShare, WeightOnlyStack};
use nn::weights::{PartBlock, WeightLayout, WeightSource};
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use ops::moe::ExpertExchange as ExchangeOp;
use ops::moe::grouped::{GatherGemmNvfp4, RouteGemmNvfp4, WEIGHT_SCALE_LAYOUT, packed_width};
use registry::{Access, Argument, Fault, Handle, Handles, ObjectEntry, Objects, decode_borrowed};
use tensor::{DType, Shape, Tensor};
use uniserve::abi;
use uniserve::mesh::{Axis, DeviceMesh, Split};

use crate::memory::pool::Blocks;
use crate::package::video_api::Lend;
use crate::runner::model::StateViews;

pub(crate) use files::Files;
pub(super) use projection::{Projection, Share};
pub(crate) use shape::ShapeHost;

/// The inputs, lent context handles, and request records prepared for one video pipeline call.
pub(crate) type VideoCallInputs = (
    [u32; 5],
    Vec<(String, u32, u32)>,
    Vec<uniserve::request::Request>,
);

/// Looks up a [`Slot`] payload stored in `handles` under `"Tensor"`.
pub(super) fn slot_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<&Slot> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<Slot>)
}

/// Adopts a [`Slot`] payload into `handles` under `"Tensor"` with `access`.
pub(super) fn adopt_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    handles.adopt(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(slot)),
        access,
    )
}

/// Lends a [`Slot`] payload into `handles` under `"Tensor"` with `access`.
pub(super) fn lend_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    handles.lend(
        Objects::TENSOR_INTERFACE,
        ObjectEntry::Payload(Box::new(slot)),
        access,
    )
}

/// Derives a new [`Slot`] view handle from `source`, inheriting its interface, access, and hold.
pub(super) fn derive_slot(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    slot: Slot,
) -> Result<Handle, String> {
    handles
        .derive(source, ObjectEntry::Payload(Box::new(slot)))
        .map_err(|fault| fault.to_string())
}

/// Replaces the [`Slot`] payload at a writable handle `handle`.
pub(super) fn rebind_slot(
    handles: &mut Handles<ObjectEntry>,
    handle: Handle,
    slot: Slot,
) -> Result<(), String> {
    handles
        .rebind(
            handle,
            Objects::TENSOR_INTERFACE,
            ObjectEntry::Payload(Box::new(slot)),
        )
        .map(drop)
        .map_err(|fault| fault.to_string())
}

/// Takes a [`Slot`] payload out of `handles`.
pub(super) fn take_slot(
    handles: &mut Handles<ObjectEntry>,
    handle: Handle,
) -> Result<Slot, String> {
    handles
        .take(handle, Objects::TENSOR_INTERFACE)
        .map_err(|fault| fault.to_string())?
        .into_payload::<Slot>()
        .ok_or_else(|| format!("no tensor is named {handle}"))
}

/// Inline stack capacity for `Device::step_tensors` `args` slices (the largest call,
/// `gated_delta_rule`, passes 12 arguments).
const INLINE_STEP_ARGS: usize = 16;

/// Stack-backed `u64` argument list decoded from `Device::step_tensors` without heap allocation
/// in the common case (`<= 16` arguments).
pub(super) enum StepArgs {
    Inline {
        values: [u64; INLINE_STEP_ARGS],
        len: usize,
    },
    Heap(Vec<u64>),
}

impl std::ops::Deref for StepArgs {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        match self {
            Self::Inline { values, len } => &values[..*len],
            Self::Heap(vec) => vec,
        }
    }
}

impl<'de> serde::Deserialize<'de> for StepArgs {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = StepArgs;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a sequence of u64 step_tensors arguments")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut values = [0u64; INLINE_STEP_ARGS];
                let mut len = 0usize;
                let mut overflow: Option<Vec<u64>> = None;
                while let Some(item) = seq.next_element::<u64>()? {
                    if let Some(vec) = overflow.as_mut() {
                        vec.push(item);
                    } else if len < INLINE_STEP_ARGS {
                        values[len] = item;
                        len += 1;
                    } else {
                        let mut vec = Vec::with_capacity(
                            seq.size_hint()
                                .unwrap_or(0)
                                .saturating_add(INLINE_STEP_ARGS + 1),
                        );
                        vec.extend_from_slice(&values);
                        vec.push(item);
                        overflow = Some(vec);
                    }
                }
                Ok(match overflow {
                    Some(vec) => StepArgs::Heap(vec),
                    None => StepArgs::Inline { values, len },
                })
            }
        }

        deserializer.deserialize_seq(Visitor)
    }
}

/// Visits every tensor handle read or written by `Device::step_tensors(kind, args)` with its
/// required [`Access`] right. Truncating a 64-bit value past `u32::MAX` faults with
/// `Fault::NoHandle` so upper bits can never alias another handle.
fn visit_step_tensors_borrows(
    kind: &str,
    args: &[u64],
    mut emit: impl FnMut(Handle, Access),
) -> Result<(), Fault> {
    let mut record = |raw: u64, access: Access| -> Result<(), Fault> {
        let handle = u32::try_from(raw).map_err(|_| Fault::NoHandle(u32::MAX))?;
        emit(handle, access);
        Ok(())
    };

    let tag = kind.split_once(':').map_or(kind, |(tag, _)| tag);
    match tag {
        "embedding" => {
            if let [table] = args {
                record(*table, Access::Read)?;
            }
        }
        "vocab_unpad" | "experts" | "token_history" => {}
        "gemm" => {
            if let [x, weight, out] = args {
                record(*x, Access::Read)?;
                record(*weight, Access::Read)?;
                record(*out, Access::Write)?;
            }
        }
        "linear" => {
            if let [x, weight, bias, out] = args {
                record(*x, Access::Read)?;
                record(*weight, Access::Read)?;
                if *bias != 0 {
                    record(*bias, Access::Read)?;
                }
                record(*out, Access::Write)?;
            }
        }
        "cast" => {
            if let [x, _, out] = args {
                record(*x, Access::Read)?;
                record(*out, Access::Write)?;
            }
        }
        "sample" => {
            if let [logits, sampling, tokens] = args {
                record(*logits, Access::Read)?;
                if *sampling != 0 {
                    record(*sampling, Access::Read)?;
                }
                record(*tokens, Access::Write)?;
            }
        }
        "paged_attention" => {
            if let [query, key, value, past, present, _, _, _, out] = args {
                for &arg in [query, key, value, past] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
                record(*out, Access::Write)?;
            }
        }
        "kv_write" => {
            if let [key, value, past, present, _] = args {
                for &arg in [key, value, past] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
            }
        }
        "causal_conv1d" => {
            if let [x, weight, _, _, past, present, _, out] = args {
                for &arg in [x, weight, past] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
                record(*out, Access::Write)?;
            }
        }
        "gated_delta_rule" => {
            if let [
                query,
                key,
                value,
                a,
                b,
                a_log,
                dt_bias,
                _,
                past,
                present,
                _,
                out,
            ] = args
            {
                for &arg in [query, key, value, a, b, a_log, dt_bias, past] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
                record(*out, Access::Write)?;
            }
        }
        "topk_softmax" => {
            if let [scores, _, _, ids, weights] = args {
                record(*scores, Access::Read)?;
                record(*ids, Access::Write)?;
                record(*weights, Access::Write)?;
            }
        }
        "moe_sort" => {
            if let [ids, weights, _, _, _] = args {
                record(*ids, Access::Read)?;
                record(*weights, Access::Read)?;
            }
        }
        "gather_gemm" => {
            if let [hidden, up_gate, ids, maps, _] = args {
                for &arg in [hidden, up_gate, ids, maps] {
                    record(arg, Access::Read)?;
                }
            }
        }
        "route_gemm" => {
            if let [gated, down, ids, maps] = args {
                for &arg in [gated, down, ids, maps] {
                    record(arg, Access::Read)?;
                }
            }
        }
        "moe_unpermute" => {
            if let [products, maps, weights, out] = args {
                for &arg in [products, maps, weights] {
                    record(arg, Access::Read)?;
                }
                record(*out, Access::Write)?;
            }
        }
        "expert_exchange" => {
            if let [hidden, ids, weights, up_gate, down, _, _, out] = args {
                for &arg in [hidden, ids, weights, up_gate, down] {
                    record(arg, Access::Read)?;
                }
                record(*out, Access::Write)?;
            }
        }
        "index_keys" => {
            if let [past, present, _, _, _] = args {
                record(*past, Access::Read)?;
                record(*present, Access::Write)?;
            }
        }
        "index_scores" => {
            if let [query, past, present, _, entry, visible] = args {
                for &arg in [query, past, entry, visible] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
            }
        }
        "indexed_attention" => {
            if let [query, past, present, _, entry, selection, _] = args {
                for &arg in [query, past, entry, selection] {
                    record(arg, Access::Read)?;
                }
                record(*present, Access::Write)?;
            }
        }
        "ring" => {
            if let [past, present, _, _, _, _, _, _] = args {
                record(*past, Access::Read)?;
                record(*present, Access::Write)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Verifies every tensor handle read or written by `Device::step_tensors(kind, args)` through
/// `uniserve_core::Handles::borrow` using a stack-allocated borrow list (zero heap allocation).
pub(super) fn check_step_tensors_borrows(
    handles: &Handles<ObjectEntry>,
    kind: &str,
    args: &[u64],
) -> Result<(), Fault> {
    const MAX_STEP_BORROWS: usize = 12;
    let mut inline = [(0 as Handle, Access::Read); MAX_STEP_BORROWS];
    let mut count = 0usize;
    visit_step_tensors_borrows(kind, args, |handle, access| {
        debug_assert!(count < MAX_STEP_BORROWS);
        inline[count] = (handle, access);
        count += 1;
    })?;
    if count == 0 {
        return Ok(());
    }
    handles.borrow(Objects::TENSOR_INTERFACE, &inline[..count])
}

/// Computes `InterfaceBackend::extra_borrows` for `DeviceObject` method 6 (`step_tensors`).
pub(super) fn step_tensors_extra_borrows(
    method: u32,
    input: &[u8],
) -> Result<registry::objects::HandleBorrows, Fault> {
    if method != 6 {
        return Ok(Vec::new());
    }
    let (kind, args): (&str, StepArgs) =
        decode_borrowed(input).map_err(|error| Fault::Trapped(error.to_string()))?;
    let mut borrows = Vec::new();
    visit_step_tensors_borrows(kind, &args, |handle, access| {
        borrows.push((handle, access));
    })?;
    if borrows.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![(Objects::TENSOR_INTERFACE, borrows)])
}

/// A serving model instance that an update's prepared model runs its compared reference kernels
/// in.
pub(crate) trait Replaced: Send + Sync {
    /// Whether the replaced model's registry (its deployment module or `uniserve-builtins`)
    /// registers a kernel covering `key`.
    fn has_reference(&self, key: &str) -> bool;

    /// Runs the kernel `key` resolved by the replaced model's registry over `arguments`, lending
    /// tensor slots from `tensors` and advancing `launched`; returns `Ok(Some("module"))` when
    /// served by the replaced deployment module, `Ok(Some("base"))` when served by
    /// `uniserve-builtins`, or `Ok(None)` when no covering kernel is registered.
    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
    ) -> Result<Option<&'static str>, String>;
}

/// The element type of a boundary code.
pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    match abi::dtype_of(code) {
        Some(uniserve::tensor::DType::Bf16) => Ok(DType::BF16),
        Some(uniserve::tensor::DType::F16) => Ok(DType::F16),
        Some(uniserve::tensor::DType::F32) => Ok(DType::F32),
        Some(uniserve::tensor::DType::Fp8) => Ok(DType::F8E4M3),
        Some(uniserve::tensor::DType::I32) => Ok(DType::I32),
        Some(uniserve::tensor::DType::I64) => Ok(DType::I64),
        Some(uniserve::tensor::DType::U32) => Ok(DType::U32),
        Some(uniserve::tensor::DType::U8) => Ok(DType::U8),
        None => Err(format!("no element type has the code {code}")),
    }
}

/// The boundary code of an element type.
pub(crate) fn code(dtype: DType) -> Result<u32, String> {
    let named = match dtype {
        DType::BF16 => uniserve::tensor::DType::Bf16,
        DType::F16 => uniserve::tensor::DType::F16,
        DType::F32 => uniserve::tensor::DType::F32,
        DType::F8E4M3 => uniserve::tensor::DType::Fp8,
        DType::I32 => uniserve::tensor::DType::I32,
        DType::I64 => uniserve::tensor::DType::I64,
        DType::U32 => uniserve::tensor::DType::U32,
        DType::U8 => uniserve::tensor::DType::U8,
        other => {
            return Err(format!(
                "{other:?} has no element type at the module boundary"
            ));
        }
    };
    Ok(abi::dtype_code(named))
}

/// Row-major contiguous element strides for `shape`.
pub(super) fn contiguous_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// The three `[held]` FP32 tables the expert exchange's fused NVFP4 launch reads.
pub(super) type FusedTables = [Tensor; 3];

/// The tables of [`FusedTables`], in their order.
pub(super) const FUSED_TABLES: [&str; 3] = ["up_gate_alpha", "down_alpha", "gated_scale"];

/// Cache key for a fused exchange scale table paired with `up_gate`.
pub(super) fn fused_key(up_gate: &str, table: &str) -> String {
    format!("{up_gate}.{table}")
}

/// The two stacks of a routed block's experts opened on a rank: dense, packed NVFP4, or
/// weight-only quantized.
pub(super) enum ExpertStacks {
    Dense(Tensor, Tensor),
    Packed(Box<Nvfp4Stack>, Box<Nvfp4Stack>, Option<Box<FusedTables>>),
    WeightOnly(Box<WeightOnlyStack>, Box<WeightOnlyStack>),
}

/// Borrowed dense or weight-only expert stacks for two-launch expert exchange.
#[derive(Clone, Copy)]
pub(super) enum Stacks<'a> {
    Dense(&'a Tensor, &'a Tensor),
    WeightOnly(&'a WeightOnlyStack, &'a WeightOnlyStack),
}

impl Stacks<'_> {
    fn extents(&self) -> (usize, usize) {
        let up_gate = match self {
            Self::Dense(up_gate, _) => *up_gate,
            Self::WeightOnly(up_gate, _) => &up_gate.values,
        };
        (up_gate.dims()[0], up_gate.dims()[1] / 2)
    }

    fn gather(
        &self,
        x: &Tensor,
        ids: &Tensor,
        maps: &Tensor,
        act: Activation,
    ) -> nn::Result<Tensor> {
        match self {
            Self::Dense(up_gate, _) => f::gather_gemm(x, up_gate, ids, maps, act),
            Self::WeightOnly(up_gate, _) => {
                f::gather_dequant_gemm(x, up_gate, maps, act, ids.dims()[1])
            }
        }
    }

    fn route(&self, gated: &Tensor, ids: &Tensor, maps: &Tensor) -> nn::Result<Tensor> {
        match self {
            Self::Dense(_, down) => f::route_gemm(gated, down, ids, maps),
            Self::WeightOnly(_, down) => {
                f::route_dequant_gemm(gated, down, maps, (ids.dims()[0], ids.dims()[1]))
            }
        }
    }
}

/// Runs packed NVFP4 experts over an expert group's fused one-launch `exchange`.
pub(super) fn exchange_fused(
    (x, ids, weights): (&Tensor, &Tensor, &Tensor),
    (gated, projected, tables): (&Nvfp4Stack, &Nvfp4Stack, &FusedTables),
    experts: u32,
    live_tokens: Option<&Tensor>,
    exchange: &ExpertExchange,
) -> nn::Result<Tensor> {
    if !exchange.fused {
        return Err(nn::Error::Unsupported(
            "packed experts run in the exchange's one launch, and the exchange lent is of \
             two launches"
                .to_owned(),
        ));
    }
    let [up_gate_alpha, down_alpha, gated_scale] = tables;
    f::expert_exchange_fused(
        x,
        ids,
        weights,
        live_tokens,
        exchange,
        gated,
        projected,
        [up_gate_alpha, down_alpha, gated_scale],
        experts,
    )
}

/// What a package's deferred checkpoint read names ([`Slot::Stored`]).
#[derive(Clone, Debug)]
pub(super) enum StoredRead {
    /// A whole tensor, by name.
    Whole(String),
    /// The part `split` of axis `axis` of a tensor.
    Shard(String, u32, Split),
    /// The selected entries of tensors, concatenated along their first axis.
    Select(Vec<uniserve::base::Part>),
}

impl StoredRead {
    /// Cache key for this read in [`TensorHost::opened`] and [`TensorHost::extents`], with
    /// optional converted target dtype `pinned`.
    pub(super) fn key(&self, pinned: Option<DType>) -> String {
        let base = match self {
            Self::Whole(name) => name.clone(),
            Self::Shard(name, axis, split) => opened_key(name, *axis, *split),
            Self::Select(parts) => selected_key(parts),
        };
        match pinned {
            Some(dtype) => format!("{base} as {dtype:?}"),
            None => base,
        }
    }
}

/// What a handle of a [`TensorHost`] names: a bound tensor, a declared temporary whose storage
/// is allocated on first write, a deferred checkpoint read materialized on cast or at the end
/// of `Model::open`, or an encoded expert/projection weight.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared {
        shape: Vec<usize>,
        dtype: DType,
    },
    Bound(Tensor),
    /// A checkpoint tensor read during `Model::open` that has not yet been loaded onto the
    /// device: a cast of it loads the target dtype directly into retained storage without
    /// loading the unconverted dtype or allocating a process-private writable table; surviving
    /// uncast handles materialize before `Model::open` ends.
    Stored {
        shape: Vec<usize>,
        dtype: DType,
        read: StoredRead,
    },
    Packed {
        stack: Box<Nvfp4Stack>,
        fused: Option<Box<FusedTables>>,
    },
    WeightOnly(Box<WeightOnlyStack>),
    Projection(Projection),
}

/// The view of field `name` (at `index`) in `layer` of the overwritten contexts.
pub(super) fn field_view<'b>(
    views: &'b StateViews,
    layer: usize,
    (index, name): (usize, &str),
) -> Result<&'b Tensor, String> {
    views
        .get(layer)
        .and_then(|fields| fields.get(index))
        .ok_or_else(|| {
            format!(
                "field {name} of layer {layer} was asked for, and the views hold {} layers",
                views.len()
            )
        })
}

/// A bridged argument list and its `(caller_handle, callee_handle, written)` lending records.
pub(super) type BridgedArguments = (Vec<Argument>, Vec<(u32, u32, bool)>);

/// The runner's selection of each row's token from its logits.
pub(crate) type Select<'a> = dyn FnMut(&Tensor) -> nn::Result<Tensor> + 'a;

/// The method of the `Kernel` interface that launches a kernel of a module on an argument list.
pub(crate) const LAUNCH_ARGUMENTS: u32 = 1;

/// Active-row snapshot of an `index_keys` plane kept for one compared call.
pub(super) struct PlaneSnapshot {
    pub(super) handle: u32,
    pub(super) plane: Tensor,
    pub(super) slots: Vec<usize>,
    pub(super) row_elems: usize,
    pub(super) pre: Tensor,
    pub(super) candidate: Option<Tensor>,
}

/// The experts held by slots `first..first + held` of `block` in slot order.
pub(super) fn held_experts(
    order: &ExpertOrder,
    block: &str,
    first: usize,
    held: usize,
) -> Vec<u32> {
    match order.get(block) {
        Some(order) if !order.is_empty() => order.iter().skip(first).take(held).copied().collect(),
        _ => (first as u32..(first + held) as u32).collect(),
    }
}

/// One routed layer whose experts an expert group exchanges.
pub(crate) type ExchangedLayer = ((String, Vec<usize>), (String, Vec<usize>), usize, u64);

/// The name `open` keeps a checkpoint tensor's read under.
pub(super) fn opened_key(name: &str, axis: u32, split: Split) -> String {
    match split.parts {
        1 => name.to_owned(),
        parts => format!("{name} axis {axis} part {} of {parts}", split.index),
    }
}

/// The name `open` keeps a read of parts of the checkpoint's tensors under.
pub(super) fn selected_key(parts: &[uniserve::base::Part]) -> String {
    format!("{parts:?}")
}

/// What every `open` of a host read, preserved across trap recovery without rereading checkpoint files.
#[derive(Default)]
pub(super) struct Read {
    pub(super) tensors: HashMap<String, Tensor>,
    pub(super) stacks: HashMap<String, Nvfp4Stack>,
    pub(super) weight_only: HashMap<String, WeightOnlyStack>,
    pub(super) projections: HashMap<String, Projection>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
}

/// Joined step key for a per-expert stack.
pub(super) fn stack_key(list: &str, stack: &str, window: &[u32], columns: &Range<u32>) -> String {
    format!("{list}.{stack}/{window:?}/{columns:?}")
}

pub(crate) type Keys = BTreeMap<String, BTreeMap<usize, (Vec<usize>, DType)>>;

/// Where one overwritten context lies in the buffers lent to a forward.
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    pub(crate) present: u32,
    pub(crate) first: usize,
    pub(crate) fields: Vec<&'static str>,
    pub(crate) elements: Vec<usize>,
}

/// Standard recurrent state field names.
pub(crate) const WINDOW: &str = "conv";
pub(crate) const MATRICES: &str = "recurrent";
pub(super) const RING_KEYS: &str = "index_ring";
pub(super) const RING_POSITIONS: &str = "index_ring_positions";

/// I32 lanes a ring's coordinate row of `axes` rotary axes takes.
pub(super) fn ring_lanes(axes: usize) -> usize {
    axes.max(1).next_power_of_two()
}

/// Decodes a delta-rule matrix axis layout code.
pub(super) fn state_axes(code: u64) -> Result<StateAxes, String> {
    match code as usize {
        0 => Ok(StateAxes::KeyValue),
        1 => Ok(StateAxes::ValueKey),
        other => Err(format!("no order of a matrix's axes has the code {other}")),
    }
}

/// Decodes a gated activation code.
pub(super) fn activation(code: u64) -> Result<Activation, String> {
    match code as usize {
        0 => Ok(Activation::Silu),
        1 => Ok(Activation::Gelu),
        2 => Ok(Activation::GeluTanh),
        3 => Ok(Activation::Sigmoid),
        other => Err(format!("no activation has the code {other}")),
    }
}

/// Expert slot-map constant names.
pub(super) fn expert_slots(experts: usize) -> String {
    format!("expert_slots/{experts}")
}

pub(super) fn ordered_slots(block: &str) -> String {
    format!("expert_slots/{block}")
}

/// Request record fields read by model packages.
#[derive(Clone, Debug, Default)]
pub(super) struct Record {
    pub(crate) extra: HashMap<String, String>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
    pub(crate) prompt: u64,
}

const GENERATED: u32 = 3;
const PENDING: u32 = 4;
const PROMPT: u32 = 5;

pub(super) fn record_field(record: Option<&Record>, field: u32) -> u64 {
    match field {
        GENERATED => record.map_or(0, |record| record.generated),
        PENDING => record.map_or(0, |record| record.pending),
        PROMPT => record.map_or(0, |record| record.prompt),
        _ => 0,
    }
}

/// Whether `device` is the ops meta device (`kind == "meta"`).
///
/// Note: `OpsDevice::same_device` treats `meta` as compatible with any CUDA device so meta
/// profiling can mix with retained weights; callers distinguishing real device storage from meta
/// tensors must inspect [`tensor::Device::location`].
pub(super) fn is_meta_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "meta", .. }
    )
}

/// Whether `device` is a real CUDA device (`kind == "cuda"`).
pub(super) fn is_cuda_device(device: &tensor::Device) -> bool {
    matches!(
        device.location(),
        tensor::DeviceLocation::Backend { kind: "cuda", .. }
    )
}

/// The CUDA device backend of a model's instance on a rank (`device = "cuda"`).
pub(crate) struct TensorHost {
    files: Files,
    loader: Option<*const WeightLoader<'static>>,
    opened: HashMap<String, Tensor>,
    opened_stacks: HashMap<String, Nvfp4Stack>,
    opened_weight_only: HashMap<String, WeightOnlyStack>,
    opened_projections: HashMap<String, Projection>,
    declarations: BTreeMap<String, Declaration>,
    holds: HashMap<String, bool>,
    extents: HashMap<String, (Vec<usize>, DType)>,
    opening: bool,
    open_tensors: u32,
    open_tensor_handles: HashMap<u32, String>,
    stored_handles: HashMap<Handle, u64>,
    next_stored_seq: u64,
    launched: u64,
    batch: Option<*const TokenBatch>,
    pages: Option<(u32, *const Blocks)>,
    select: Option<*mut Select<'static>>,
    requests: Vec<Record>,
    state: Option<*const StateViews>,
    overwritten: Vec<Overwritten>,
    module_handles: HashMap<String, Handle>,
    lent: Vec<(u32, Tensor)>,
    saved: Vec<(Tensor, Vec<i64>, Tensor)>,
    index_planes: HashMap<u32, (Tensor, usize)>,
    saved_planes: Vec<PlaneSnapshot>,
    replaced: Option<Weak<dyn Replaced>>,
    rows: Option<(u32, Option<u32>)>,
    bracketed: Vec<String>,
    entered: Vec<(u32, ops::profiler::Range)>,
    mesh: DeviceMesh,
    order: ExpertOrder,
    exchange: Option<*const ExpertExchange>,
    axes: Option<Vec<Axis>>,
    components: Option<BTreeMap<String, DeviceMesh>>,
}

// SAFETY: raw pointers are lent only for the duration of one synchronous call on the owning thread
// (`lend_loader`, `lend_step`) and cleared before returning (`end_lending`).
unsafe impl Send for TensorHost {}

impl TensorHost {
    /// Creates a CUDA device host serving checkpoint `files`.
    pub(crate) fn new(files: Files) -> Self {
        Self {
            files,
            loader: None,
            opened: HashMap::new(),
            opened_stacks: HashMap::new(),
            opened_weight_only: HashMap::new(),
            opened_projections: HashMap::new(),
            declarations: BTreeMap::new(),
            holds: HashMap::new(),
            extents: HashMap::new(),
            opening: false,
            open_tensors: 0,
            open_tensor_handles: HashMap::new(),
            stored_handles: HashMap::new(),
            next_stored_seq: 0,
            launched: 0,
            batch: None,
            pages: None,
            select: None,
            requests: Vec::new(),
            state: None,
            overwritten: Vec::new(),
            module_handles: HashMap::new(),
            lent: Vec::new(),
            saved: Vec::new(),
            index_planes: HashMap::new(),
            saved_planes: Vec::new(),
            replaced: None,
            rows: None,
            bracketed: Vec::new(),
            entered: Vec::new(),
            mesh: DeviceMesh::WHOLE,
            order: ExpertOrder::new(),
            exchange: None,
            axes: None,
            components: None,
        }
    }

    pub(crate) fn placed(mut self, mesh: DeviceMesh, order: ExpertOrder) -> Self {
        self.mesh = mesh;
        self.order = order;
        self
    }

    pub(crate) fn bracketing(mut self, functions: Vec<String>) -> Self {
        self.bracketed = functions;
        self
    }

    /// Binds the rank's place in each pipeline component's group.
    pub(crate) fn components(mut self, components: BTreeMap<String, DeviceMesh>) -> Self {
        self.components = Some(components);
        self
    }

    /// Binds per-component quantization declarations used to load encoded projections.
    pub(crate) fn declaring(mut self, declarations: BTreeMap<String, Declaration>) -> Self {
        self.declarations = declarations;
        self
    }

    /// Lends `loader` for `Model::open`.
    ///
    /// # Safety
    ///
    /// `loader` must outlive the call before [`Self::end_lending`].
    pub(crate) unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
        self.opening = true;
        // SAFETY: lifetime erased for the duration of `Model::open` guaranteed by caller.
        self.loader = Some(unsafe {
            std::mem::transmute::<*const WeightLoader<'_>, *const WeightLoader<'static>>(
                std::ptr::from_ref(loader),
            )
        });
    }

    pub(super) fn reopened(files: Files, read: Read) -> Self {
        Self {
            opened: read.tensors,
            opened_stacks: read.stacks,
            opened_weight_only: read.weight_only,
            opened_projections: read.projections,
            holds: read.holds,
            extents: read.extents,
            opening: true,
            ..Self::new(files)
        }
    }

    pub(super) fn take_opened(&mut self) -> Read {
        Read {
            tensors: std::mem::take(&mut self.opened),
            stacks: std::mem::take(&mut self.opened_stacks),
            weight_only: std::mem::take(&mut self.opened_weight_only),
            projections: std::mem::take(&mut self.opened_projections),
            holds: std::mem::take(&mut self.holds),
            extents: std::mem::take(&mut self.extents),
        }
    }

    /// Loads `name` as an encoded [`Projection`] when its component's (or checkpoint's)
    /// quantization declaration specifies a non-dense scheme; returns `Ok(None)` for dense weights.
    pub(super) fn projection(
        &mut self,
        name: &str,
        share: Share,
        pinned: Option<DType>,
    ) -> Result<Option<Projection>, String> {
        let key = format!("projection {name} {share:?} {pinned:?}");
        if let Some(projection) = self.opened_projections.get(&key) {
            return Ok(Some(projection.clone()));
        }
        if self.loader.is_none() && self.opening {
            return Ok(None);
        }
        let Some(module) = name.strip_suffix(".weight") else {
            return Ok(None);
        };

        let loader = self.loader()?;
        let checkpoint = loader.checkpoint();
        let component = name
            .split_once('.')
            .filter(|(component, _)| self.declarations.contains_key(*component));
        let (stage, reader, module) = match component {
            Some((component, weight)) => {
                let stage = checkpoint
                    .stage(component)
                    .map_err(|_| format!("the checkpoint holds no component `{component}`"))?;
                let mut reader = loader
                    .reborrow(stage)
                    .map_err(|error| format!("reading `{name}`: {error}"))?;
                reader
                    .declare(&self.declarations[component])
                    .map_err(|error| format!("declaring `{component}`: {error}"))?;
                let module = weight.strip_suffix(".weight").unwrap_or(weight);
                (stage, reader, module)
            }
            None => {
                let reader = loader
                    .reborrow(checkpoint)
                    .map_err(|error| format!("reading `{name}`: {error}"))?;
                (checkpoint, reader, module)
            }
        };
        let weight = format!("{module}.weight");
        let scheme = reader.scheme(&weight);
        if scheme == Scheme::Dense {
            return Ok(None);
        }

        let stored = stage
            .tensor(&weight)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let &[outputs, columns] = stored.shape.dims() else {
            return Err(format!(
                "`{name}` is a projection's weight, not {:?}",
                stored.shape
            ));
        };
        let inputs = match scheme {
            Scheme::Nvfp4 | Scheme::Nvfp4WeightOnly => 2 * columns,
            _ => columns,
        };
        let dense_fallback = stage
            .stored_types()
            .into_iter()
            .map(|(dtype, _)| dtype)
            .find(|dtype| matches!(dtype, DType::BF16 | DType::F16))
            .unwrap_or(DType::BF16);
        let projection = Projection::load(
            name,
            share,
            (inputs as u64, outputs as u64),
            scheme,
            files::pin(reader.root(), pinned).pp(module),
            pinned,
            dense_fallback,
        )?;
        self.opened_projections.insert(key, projection.clone());
        Ok(Some(projection))
    }

    pub(super) fn opened(
        &mut self,
        key: String,
        read: impl FnOnce(&WeightLoader<'static>) -> Result<Tensor, String>,
    ) -> Result<Tensor, String> {
        if let Some(tensor) = self.opened.get(&key) {
            return Ok(tensor.clone());
        }
        let tensor = read(self.loader()?)?;
        self.opened.insert(key, tensor.clone());
        Ok(tensor)
    }

    /// Materializes expert slot-map constants for routed models during `open`.
    ///
    /// Every routed block declared in `routed_blocks` always materializes its own block-scoped
    /// constant (`expert_slots/<block>`, identity when unpermuted) so a live `moe_config.expert_order`
    /// hot-update produces the exact same weight count and 1-to-1 pairing as the served model and
    /// rebinds the permuted slot map in place at the graph-captured address.
    pub(crate) fn hold_experts(
        &mut self,
        counts: &BTreeSet<usize>,
        routed_blocks: &BTreeMap<String, u32>,
    ) -> Result<(), String> {
        if self.files.load_format() == "dummy" || self.loader.is_none() {
            return Ok(());
        }
        let identity = counts
            .iter()
            .map(|&experts| (expert_slots(experts), (0..experts as u32).collect()));
        let per_block = routed_blocks.iter().map(|(block, &count)| {
            let slots = if let Some(order) = self.order.get(block) {
                let mut slots = vec![0u32; order.len()];
                for (slot, expert) in order.iter().enumerate() {
                    if let Some(held) = slots.get_mut(*expert as usize) {
                        *held = slot as u32;
                    }
                }
                slots
            } else {
                (0..count).collect()
            };
            (ordered_slots(block), slots)
        });
        let maps: Vec<(String, Vec<u32>)> = identity.chain(per_block).collect();
        for (name, slots) in maps {
            self.opened(name.clone(), |loader| {
                let order = Tensor::new(slots.as_slice(), &tensor::Device::Cpu)
                    .map_err(|error| format!("the expert slots: {error}"))?;
                loader
                    .root()
                    .constant_from(&name, &order)
                    .map_err(|error| format!("the expert slots: {error}"))
            })?;
        }
        Ok(())
    }

    /// Runs `collective` along `axis` of the forward in progress.
    pub(super) fn along(
        &self,
        axis: Axis,
        collective: impl FnOnce() -> nn::Result<()>,
    ) -> Result<(), String> {
        let Some(axes) = &self.axes else {
            return collective().map_err(|error| error.to_string());
        };
        let position = axes
            .iter()
            .position(|stated| *stated == axis)
            .ok_or_else(|| {
                format!(
                    "a collective along the {axis:?} axis of a forward partitioned along {axes:?}"
                )
            })?;
        nn::collective::along(position, collective).map_err(|error| error.to_string())
    }

    /// Lends step runtime buffers for one `Model::forward` or `Model::draft` call.
    ///
    /// # Safety
    ///
    /// All borrowed references must outlive the call until [`Self::end_lending`].
    pub(crate) unsafe fn lend_step(
        &mut self,
        batch: &TokenBatch,
        ((present, pages), exchange): ((u32, &Blocks), Option<&ExpertExchange>),
        (state, overwritten): (Option<&StateViews>, Vec<Overwritten>),
        select: &mut Select<'_>,
    ) {
        self.launched = 0;
        self.batch = Some(std::ptr::from_ref(batch));
        self.pages = Some((present, std::ptr::from_ref(pages)));
        self.exchange = exchange.map(std::ptr::from_ref);
        self.state = state.map(std::ptr::from_ref);
        self.overwritten = overwritten;
        // SAFETY: lifetime erased for the duration of the step guaranteed by caller.
        self.select = Some(unsafe {
            std::mem::transmute::<*mut Select<'_>, *mut Select<'static>>(std::ptr::from_mut(select))
        });
    }

    /// Ends all lent runtime references and lent handles for the completed call.
    pub(crate) fn end_lending(&mut self, handles: &mut Handles<ObjectEntry>) {
        if self.opening {
            for (handle, key) in std::mem::take(&mut self.open_tensor_handles) {
                if let Some(Slot::Bound(tensor)) = slot_ref(handles, handle)
                    && !is_meta_device(tensor.device())
                {
                    self.opened.entry(key).or_insert_with(|| tensor.clone());
                }
            }
        }
        self.stored_handles.clear();
        self.loader = None;
        self.opening = false;
        self.batch = None;
        self.pages = None;
        self.exchange = None;
        self.select = None;
        self.requests.clear();
        self.state = None;
        self.overwritten.clear();
        self.index_planes.clear();
        self.saved_planes.clear();
        self.rows = None;
        handles.end_call();
    }

    pub(super) fn loader(&self) -> Result<&WeightLoader<'static>, String> {
        // SAFETY: set by `lend_loader` for the duration of `Model::open`.
        self.loader
            .map(|loader| unsafe { &*loader })
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    pub(super) fn step(&self) -> Result<&TokenBatch, String> {
        match self.batch {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            Some(batch) => Ok(unsafe { &*batch }),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    pub(super) fn pages(&self, present: u32) -> Result<(&TokenBatch, &Blocks), String> {
        let batch = self.step()?;
        match self.pages {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            Some((lent, pages)) if lent == present => Ok((batch, unsafe { &*pages })),
            Some(_) => Err(format!(
                "tensor {present} is the present half of no appended context the forward is lent"
            )),
            None => Err("a forward lent no appended context of keys and values".to_owned()),
        }
    }

    pub(super) fn exchange(&self) -> Result<&ExpertExchange, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        self.exchange
            .map(|exchange| unsafe { &*exchange })
            .ok_or_else(|| {
                "a forward that exchanges its routes is lent no expert exchange".to_owned()
            })
    }

    pub(crate) fn lend_rows(&mut self, present: Option<u32>) {
        self.rows = present.map(|present| (present, None));
    }

    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    pub(super) fn recurrent(
        &self,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&TokenBatch, &Tensor), String> {
        let batch = self.step()?;
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        let views = self
            .state
            .map(|views| unsafe { &*views })
            .ok_or_else(|| "a forward lent no overwritten context".to_owned())?;
        let context = self
            .overwritten
            .iter()
            .find(|context| context.present == present)
            .ok_or_else(|| format!("tensor {present} is the half of no overwritten context"))?;
        let index = context
            .fields
            .iter()
            .position(|name| *name == field)
            .ok_or_else(|| format!("the overwritten context keeps no field `{field}`"))?;
        let layer = context.first + layer as usize;
        Ok((batch, field_view(views, layer, (index, field))?))
    }

    pub(super) fn select(&mut self) -> Result<&mut Select<'static>, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        self.select
            .map(|select| unsafe { &mut *select })
            .ok_or_else(|| "no selection is lent outside a forward".to_owned())
    }

    pub(crate) fn tensor<'a>(
        &self,
        handles: &'a Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<&'a Tensor, String> {
        match slot_ref(handles, handle) {
            Some(Slot::Bound(tensor)) => Ok(tensor),
            Some(Slot::Declared { .. }) => Err(format!(
                "tensor {handle} is read before any kernel wrote it"
            )),
            Some(Slot::Stored { .. }) => Err(format!(
                "tensor {handle} is a deferred checkpoint read that has not been materialized"
            )),
            Some(Slot::Packed { .. } | Slot::WeightOnly(_)) => Err(format!(
                "tensor {handle} is an encoded expert stack and cannot be read as a dense tensor"
            )),
            Some(Slot::Projection(_)) => Err(format!(
                "tensor {handle} is an encoded projection weight and cannot be read as a dense tensor"
            )),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// Loads `read` through the weight loader (or cached `opened` map), converted to `pinned`
    /// when stated, and reshapes to `shape` when the handle recorded a deferred reshape.
    pub(super) fn load_stored(
        &mut self,
        read: &StoredRead,
        shape: &[usize],
        pinned: Option<DType>,
    ) -> Result<Tensor, String> {
        let key = read.key(pinned);
        let tensor = self.opened(key, |loader| match read {
            StoredRead::Whole(name) => files::read_tensor(loader, name, pinned),
            StoredRead::Shard(name, axis, split) => {
                files::read_shard(loader, name, (*axis, *split), pinned)
            }
            StoredRead::Select(parts) => files::read_select(loader, parts, pinned),
        })?;
        if tensor.dims() != shape {
            tensor
                .reshape(Shape::from(shape.to_vec()))
                .map_err(|error| format!("reshaping loaded tensor to {shape:?}: {error}"))
        } else {
            Ok(tensor)
        }
    }

    /// Returns the bound `Tensor` for `handle`, materializing a deferred [`Slot::Stored`] read
    /// in place on demand.
    pub(super) fn resolve_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Stored { shape, read, .. }) = slot_ref(handles, handle).cloned() {
            let tensor = self.load_stored(&read, &shape, None)?;
            self.stored_handles.remove(&handle);
            handles
                .replace_object(
                    handle,
                    ObjectEntry::Payload(Box::new(Slot::Bound(tensor.clone()))),
                )
                .map_err(|fault| fault.to_string())?;
            return Ok(tensor);
        }
        self.tensor(handles, handle).cloned()
    }

    /// Records a newly adopted or derived [`Slot::Stored`] handle in deterministic creation order.
    pub(super) fn track_stored(&mut self, handle: Handle) {
        let seq = self.next_stored_seq;
        self.next_stored_seq += 1;
        self.stored_handles.insert(handle, seq);
    }

    /// Removes `handle` from deferred stored tracking when released.
    pub(super) fn release_stored(&mut self, handle: Handle) {
        self.stored_handles.remove(&handle);
    }

    /// Materializes every surviving uncast [`Slot::Stored`] handle in exact creation order
    /// before `Model::open`'s weight loader lending ends. Handles already dropped after a cast
    /// are no longer tracked and are never loaded.
    pub(crate) fn materialize_stored(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
    ) -> Result<(), String> {
        let mut pending: Vec<(u64, Handle)> = self
            .stored_handles
            .drain()
            .map(|(handle, seq)| (seq, handle))
            .collect();
        pending.sort_unstable_by_key(|(seq, _)| *seq);
        for (_, handle) in pending {
            if let Some(Slot::Stored { shape, read, .. }) = slot_ref(handles, handle).cloned() {
                let tensor = self.load_stored(&read, &shape, None)?;
                handles
                    .replace_object(handle, ObjectEntry::Payload(Box::new(Slot::Bound(tensor))))
                    .map_err(|fault| fault.to_string())?;
            }
        }
        Ok(())
    }

    pub(super) fn storage(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = slot_ref(handles, handle) {
            let (shape, dtype) = (shape.clone(), *dtype);
            let made = if let Ok(loader) = self.loader() {
                // During `Model::open`, allocate through the active weight store so `load/dummy`
                // tensors live in real retained device storage (or meta storage on profile opens).
                loader
                    .writable_zeros(&format!("open.tensor.{handle}"), dtype, &Shape::from(shape))
                    .map_err(|error| error.to_string())?
            } else {
                ops::empty(Shape::from(shape), dtype).map_err(|error| error.to_string())?
            };
            self.bind(handles, handle, made)?;
        }
        self.tensor(handles, handle).cloned()
    }

    pub(super) fn bind(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        tensor: Tensor,
    ) -> Result<(), String> {
        // Cache real device tensors materialized for `Model::open` temporaries immediately on
        // bind because nested kernel calls (such as `BuiltinInvFreq`) may move or release their
        // local tensor handle before `Model::open` finishes and `end_lending` runs.
        if self.opening
            && !is_meta_device(tensor.device())
            && let Some(key) = self.open_tensor_handles.remove(&handle)
        {
            self.opened.insert(key, tensor.clone());
        }
        rebind_slot(handles, handle, Slot::Bound(tensor))
    }

    pub(super) fn outputs(&self, written: &[u32]) -> Vec<u32> {
        written
            .iter()
            .copied()
            .filter(|handle| {
                !self
                    .overwritten
                    .iter()
                    .any(|context| context.present == *handle)
            })
            .collect()
    }

    pub(crate) fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: Tensor,
        access: Access,
    ) -> u32 {
        lend_slot(handles, Slot::Bound(tensor), access)
    }

    pub(crate) fn take(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        self.stored_handles.remove(&handle);
        match take_slot(handles, handle)? {
            Slot::Bound(tensor) => Ok(tensor),
            Slot::Stored { shape, read, .. } => self.load_stored(&read, &shape, None),
            Slot::Declared { .. } => Err(format!("output {handle} was never written")),
            Slot::Packed { .. } | Slot::WeightOnly(_) => {
                Err(format!("output {handle} is an encoded expert stack"))
            }
            Slot::Projection(_) => Err(format!("output {handle} is an encoded projection")),
        }
    }

    /// Configures collective axes and lends inputs (read-only), named contexts (`past` read-only,
    /// `present` writable), and optional request fields for one video pipeline function call.
    pub(crate) fn prepare_video_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axes: &[Axis],
        context_names: &[&str; 4],
        lend: Lend<'_>,
    ) -> VideoCallInputs {
        self.launched = 0;
        self.axes = Some(axes.to_vec());
        let inputs = lend.inputs.map(|tensor| {
            tensor.map_or(0, |tensor| self.lend(handles, tensor.clone(), Access::Read))
        });
        let contexts = [lend.text, lend.conditioning, lend.video, lend.audio];
        let lent = context_names
            .iter()
            .zip(contexts)
            .map(|(name, (past, present))| {
                let past =
                    past.map_or(0, |tensor| self.lend(handles, tensor.clone(), Access::Read));
                let present = present.map_or(0, |tensor| {
                    self.lend(handles, tensor.clone(), Access::Write)
                });
                ((*name).to_owned(), past, present)
            })
            .collect();
        let requests = match lend.record {
            Some(fields) => {
                self.requests = vec![Record {
                    extra: fields.extra.clone().into_iter().collect(),
                    generated: u64::from(fields.generated),
                    pending: u64::from(fields.pending),
                    ..Record::default()
                }];
                vec![uniserve::request::Request::new(
                    uniserve::request::RequestId(0),
                    None,
                )]
            }
            None => Vec::new(),
        };
        (inputs, lent, requests)
    }

    pub(crate) fn replace(&mut self, serving: Option<&Arc<dyn Replaced>>) {
        self.replaced = serving.map(Arc::downgrade);
    }

    pub(crate) fn reopened_from(
        &mut self,
        files: Files,
        bracketed: Vec<String>,
        mesh: DeviceMesh,
        order: ExpertOrder,
    ) -> Self {
        let replaced = self.replaced.clone();
        let opened = self.take_opened();
        let mut host = Self::reopened(files, opened)
            .bracketing(bracketed)
            .placed(mesh, order);
        host.replaced = replaced;
        host
    }

    pub(crate) fn launched_count(&self) -> u64 {
        self.launched
    }

    pub(crate) fn prepare_logits(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        hidden: &Tensor,
    ) -> u32 {
        self.launched = 0;
        self.lend(handles, hidden.clone(), Access::Read)
    }

    pub(crate) fn prepare_encode(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        backings: &[crate::memory::context::ContextLayout],
        grid: [u32; 3],
        pixels: &Tensor,
        out: &Tensor,
    ) -> (Vec<(String, u32, u32)>, [uniserve::request::Request; 1]) {
        self.launched = 0;
        let contexts = backings
            .iter()
            .map(|ctx| {
                if ctx.is_content() {
                    (
                        ctx.name.clone(),
                        self.lend(handles, pixels.clone(), Access::Read),
                        self.lend(handles, out.clone(), Access::Write),
                    )
                } else {
                    (ctx.name.clone(), 0, 0)
                }
            })
            .collect();
        let [time, rows, columns] = grid;
        self.requests = vec![Record {
            extra: HashMap::from([("grid".to_owned(), format!("{time},{rows},{columns}"))]),
            ..Record::default()
        }];
        (
            contexts,
            [uniserve::request::Request::new(
                uniserve::request::RequestId(0),
                None,
            )],
        )
    }

    pub(super) fn bridge_arguments(
        &mut self,
        arguments: &[Argument],
        caller: &Handles<ObjectEntry>,
        callee: &mut Handles<ObjectEntry>,
    ) -> Result<BridgedArguments, String> {
        let mut lent = Vec::new();
        let mut listed = Vec::with_capacity(arguments.len());
        for argument in arguments {
            listed.push(match argument {
                Argument::Read(handle) | Argument::Write(handle) => {
                    let slot = slot_ref(caller, *handle)
                        .cloned()
                        .ok_or_else(|| format!("no tensor is named {handle}"))?;
                    let written = matches!(argument, Argument::Write(_));
                    let access = if written { Access::Write } else { Access::Read };
                    let there = lend_slot(callee, slot, access);
                    lent.push((*handle, there, written));
                    if written {
                        Argument::Write(there)
                    } else {
                        Argument::Read(there)
                    }
                }
                other => other.clone(),
            });
        }
        Ok((listed, lent))
    }

    pub(super) fn return_bridged(
        &mut self,
        lent: Vec<(u32, u32, bool)>,
        made: Result<Vec<u32>, String>,
        key: &str,
        caller: &mut Handles<ObjectEntry>,
        callee: &mut Handles<ObjectEntry>,
    ) -> Result<(), String> {
        for (handle, there, written) in lent {
            let slot = take_slot(callee, there).ok();
            if written && let Some(slot) = slot {
                rebind_slot(caller, handle, slot)?;
            }
        }
        let made =
            made.map_err(|error| format!("{key}, as the replaced module computes it: {error}"))?;
        if !made.is_empty() {
            for handle in made {
                let _ = take_slot(callee, handle);
            }
            return Err(format!(
                "{key}, as the replaced module computes it, made tensors, which a comparison of \
                 its two sides cannot lend"
            ));
        }
        Ok(())
    }

    /// Loads or replays cached expert stacks for `window` under checkpoint module `list`
    /// (`[up, gate, down]`) over intermediate columns `columns`: packed NVFP4 (with fused exchange
    /// scale tables when `self.mesh.exchanges_experts()`), weight-only quantized, or dense.
    pub(super) fn opened_experts(
        &mut self,
        list: &str,
        [up, gate, down]: [&str; 3],
        window: &[u32],
        (experts, columns): (u32, Range<u32>),
    ) -> Result<ExpertStacks, String> {
        let exchanged = self.mesh.exchanges_experts();
        let key = |stack: &str| stack_key(list, stack, window, &columns);
        let tables = FUSED_TABLES.map(|table| fused_key(&key("up_gate"), table));
        if let (Some(up_gate), Some(down)) = (
            self.opened_stacks.get(&key("up_gate")),
            self.opened_stacks.get(&key("down")),
        ) {
            let fused = match exchanged {
                true => Some(Box::new(
                    tables
                        .iter()
                        .map(|name| {
                            self.opened
                                .get(name)
                                .cloned()
                                .ok_or_else(|| format!("the model's open read no table `{name}`"))
                        })
                        .collect::<Result<Vec<_>, _>>()?
                        .try_into()
                        .map_err(|_| "three tables of the exchange".to_owned())?,
                )),
                false => None,
            };
            return Ok(ExpertStacks::Packed(
                Box::new(up_gate.clone()),
                Box::new(down.clone()),
                fused,
            ));
        }
        if let (Some(up_gate), Some(down)) = (
            self.opened_weight_only.get(&key("up_gate")),
            self.opened_weight_only.get(&key("down")),
        ) {
            return Ok(ExpertStacks::WeightOnly(
                Box::new(up_gate.clone()),
                Box::new(down.clone()),
            ));
        }
        if let (Some(up_gate), Some(down)) = (
            self.opened.get(&key("up_gate")),
            self.opened.get(&key("down")),
        ) {
            return Ok(ExpertStacks::Dense(up_gate.clone(), down.clone()));
        }

        let loader = self.loader()?;
        let fail = |error: nn::Error| format!("the experts of `{list}`: {error}");
        let first = window.first().copied().unwrap_or(0);
        let weight = |expert: u32, module: &str| format!("{list}.{expert}.{module}.weight");
        let checkpoint = loader.checkpoint();
        let dims = |name: String| {
            checkpoint
                .tensor(&name)
                .map(|stored| stored.shape.dims().to_vec())
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))
        };

        let up_dims = dims(weight(first, up))?;
        let &[intermediate, _] = up_dims.as_slice() else {
            return Err(format!(
                "the experts of `{list}`: an up projection of {up_dims:?}"
            ));
        };
        if columns.is_empty() || columns.end as usize > intermediate {
            return Err(format!(
                "the experts of `{list}`: columns {columns:?} of an intermediate width of \
                 {intermediate}"
            ));
        }
        let shared = columns.len() < intermediate;
        let scheme = loader.scheme(&weight(first, up));
        let packed = scheme == Scheme::Nvfp4;

        if matches!(scheme, Scheme::Nvfp4WeightOnly | Scheme::Fp8BlockWeightOnly) {
            let (first_column, count) = (
                u64::from(columns.start),
                u64::from(columns.end - columns.start),
            );
            let (rows, cols) = match shared {
                true => (
                    Some(StackShare::Rows {
                        first: first_column,
                        count,
                    }),
                    Some(StackShare::Columns {
                        first: first_column,
                        count,
                    }),
                ),
                false => (None, None),
            };
            let names = loader.names();
            let stack = |name: &str, projections: &[&str], share| {
                loader
                    .weight_only_stack(name, list, projections, window, scheme, names, share)
                    .map_err(fail)
            };
            let up_gate = stack(&key("up_gate"), &[up, gate], rows)?;
            let down = stack(&key("down"), &[down], cols)?;

            self.opened_weight_only
                .insert(key("up_gate"), up_gate.clone());
            self.opened_weight_only.insert(key("down"), down.clone());
            return Ok(ExpertStacks::WeightOnly(Box::new(up_gate), Box::new(down)));
        }

        if packed {
            let representation = loader.names();
            let count = u64::from(columns.end - columns.start);
            let padded = u64::from(packed_width(columns.end - columns.start));
            if shared && (exchanged || !count.is_multiple_of(16)) {
                return Err(format!(
                    "the experts of `{list}`: packed experts split into blocks of {count} \
                     columns hold whole block scales of sixteen, and no expert group beside the \
                     split exchanges them"
                ));
            }
            let (rows, cols) = match shared {
                true => (
                    Some(Nvfp4Share::Rows {
                        first: u64::from(columns.start),
                        count,
                        padded,
                    }),
                    Some(Nvfp4Share::Columns {
                        first: u64::from(columns.start),
                        count,
                        padded,
                    }),
                ),
                false => (None, None),
            };
            let (gated_layout, down_layout) = match exchanged {
                true => (
                    (ExchangeOp::FUSED_UP_GATE_VALUES, ExchangeOp::FUSED_SCALES),
                    (ExchangeOp::FUSED_DOWN_VALUES, ExchangeOp::FUSED_SCALES),
                ),
                false => (
                    (GatherGemmNvfp4::WEIGHT_VALUES, WEIGHT_SCALE_LAYOUT),
                    (RouteGemmNvfp4::WEIGHT_VALUES, WEIGHT_SCALE_LAYOUT),
                ),
            };
            let stack = |name: &str, projections: &[&str], layout, share| {
                loader
                    .nvfp4_stack_share(
                        name,
                        list,
                        projections,
                        window,
                        experts,
                        representation,
                        layout,
                        true,
                        share,
                    )
                    .map_err(fail)
            };
            let (up_gate, up_scales) = stack(&key("up_gate"), &[up, gate], gated_layout, rows)?;
            let (down_stack, down_scales) = stack(&key("down"), &[down], down_layout, cols)?;

            let fused = match exchanged {
                true => {
                    let values = [
                        up_scales
                            .chunks(2)
                            .map(|scales| scales[0] * up_gate.activation_scale)
                            .collect::<Vec<f32>>(),
                        down_scales
                            .iter()
                            .map(|scale| scale * down_stack.activation_scale)
                            .collect(),
                        vec![down_stack.activation_scale.recip(); window.len()],
                    ];
                    let mut made = Vec::with_capacity(3);
                    for (name, values) in tables.iter().zip(values) {
                        let table = loader
                            .root()
                            .constant(name, DType::F32, window.len(), &values)
                            .map_err(fail)?;
                        made.push(table);
                    }
                    for (name, table) in tables.iter().zip(&made) {
                        self.opened.insert(name.clone(), table.clone());
                    }
                    Some(Box::new(
                        made.try_into()
                            .map_err(|_| "three tables of the exchange".to_owned())?,
                    ))
                }
                false => None,
            };
            self.opened_stacks.insert(key("up_gate"), up_gate.clone());
            self.opened_stacks.insert(key("down"), down_stack.clone());
            return Ok(ExpertStacks::Packed(
                Box::new(up_gate),
                Box::new(down_stack),
                fused,
            ));
        }

        let down_dims = dims(weight(first, down))?;
        let (&[hidden, _], count) = (down_dims.as_slice(), window.len()) else {
            return Err(format!(
                "the experts of `{list}`: a down projection of {down_dims:?}"
            ));
        };
        let (start, width) = (
            u64::from(columns.start),
            u64::from(columns.end - columns.start),
        );
        let (hidden_u, intermediate_u) = (hidden as u64, intermediate as u64);
        let up_gate_shape = Shape::from(vec![count, 2 * width as usize, hidden]);
        let down_shape = Shape::from(vec![count, hidden, width as usize]);
        let rows_of = PartBlock {
            start: start * hidden_u,
            rows: width,
            columns: hidden_u,
            row_stride: hidden_u,
        };
        let columns_of = PartBlock {
            start,
            rows: hidden_u,
            columns: width,
            row_stride: intermediate_u,
        };

        let up_gate_source = WeightSource::Parts {
            parts: window
                .iter()
                .flat_map(|&expert| [weight(expert, up), weight(expert, gate)])
                .collect(),
            shape: up_gate_shape.clone(),
            block: shared.then_some(rows_of),
        };
        let down_source = WeightSource::Parts {
            parts: window.iter().map(|&expert| weight(expert, down)).collect(),
            shape: down_shape.clone(),
            block: shared.then_some(columns_of),
        };
        let root = loader.root();
        let up_gate = root
            .load(
                &key("up_gate"),
                &up_gate_source,
                WeightLayout::UP_GATE,
                &up_gate_shape,
                false,
            )
            .map_err(fail)?;
        let down = root
            .load(
                &key("down"),
                &down_source,
                WeightLayout::DOWN,
                &down_shape,
                false,
            )
            .map_err(fail)?;

        self.opened.insert(key("up_gate"), up_gate.clone());
        self.opened.insert(key("down"), down.clone());
        Ok(ExpertStacks::Dense(up_gate, down))
    }

    /// Runs every exchanged layer for an expert-group step with zero local tokens.
    pub(crate) fn join(
        &self,
        layers: &[ExchangedLayer],
        exchange: &ExpertExchange,
    ) -> nn::Result<()> {
        let stack = |(name, dims): &(String, Vec<usize>)| -> nn::Result<Tensor> {
            let read = self.opened.get(name).ok_or_else(|| {
                nn::Error::Unsupported(format!("the model's open read no stack `{name}`"))
            })?;
            Ok(read.reshape(Shape::from(dims.clone()))?)
        };
        let none = |rows: &Tensor| rows.narrow(0, 0, 0);
        for (up_gate, down, experts, act_code) in layers {
            if let (Some(gated), Some(projected)) = (
                self.opened_stacks.get(&up_gate.0),
                self.opened_stacks.get(&down.0),
            ) {
                let table = |table: &str| -> nn::Result<Tensor> {
                    let name = fused_key(&up_gate.0, table);
                    self.opened.get(&name).cloned().ok_or_else(|| {
                        nn::Error::Unsupported(format!("the model's open read no table `{name}`"))
                    })
                };
                let [first, second, third] = FUSED_TABLES;
                let tables = [table(first)?, table(second)?, table(third)?];
                exchange_fused(
                    (
                        &none(&exchange.states)?,
                        &none(&exchange.ids)?,
                        &none(&exchange.weights)?,
                    ),
                    (gated, projected, &tables),
                    *experts as u32,
                    None,
                    exchange,
                )?;
                continue;
            }
            let act = activation(*act_code).map_err(nn::Error::Unsupported)?;
            let (dense_up_gate, dense_down);
            let stacks = match (
                self.opened_weight_only.get(&up_gate.0),
                self.opened_weight_only.get(&down.0),
            ) {
                (Some(gated), Some(projected)) => Stacks::WeightOnly(gated, projected),
                _ => {
                    (dense_up_gate, dense_down) = (stack(up_gate)?, stack(down)?);
                    Stacks::Dense(&dense_up_gate, &dense_down)
                }
            };
            self.exchange_routes(
                (
                    &none(&exchange.states)?,
                    &none(&exchange.ids)?,
                    &none(&exchange.weights)?,
                ),
                stacks,
                *experts,
                act,
                None,
                exchange,
            )?;
        }
        Ok(())
    }

    /// Dense or weight-only expert-group dispatch, grouped products, and combine over `exchange`.
    pub(super) fn exchange_routes(
        &self,
        (x, ids, weights): (&Tensor, &Tensor, &Tensor),
        stacks: Stacks<'_>,
        experts: usize,
        act: Activation,
        live_tokens: Option<&Tensor>,
        exchange: &ExpertExchange,
    ) -> nn::Result<Tensor> {
        let (held, intermediate) = stacks.extents();
        let local = self.mesh.experts.range(experts);
        if local.len() != held {
            return Err(nn::Error::shape(
                "expert_exchange",
                format!(
                    "a window of {held} experts on rank {} of {} expert ranks over {experts}",
                    self.mesh.experts.index, self.mesh.experts.parts
                ),
            ));
        }
        let local = local.start as u32..local.end as u32;
        let (experts, intermediate) = (experts as u32, intermediate as u32);
        f::expert_dispatch(
            x,
            ids,
            weights,
            live_tokens,
            exchange,
            experts,
            intermediate,
        )?;
        if !exchange.source_only {
            let received = exchange.ranks as usize * exchange.step_rows as usize;
            let states = exchange.states.narrow(0, 0, received)?;
            let received_ids = exchange.ids.narrow(0, 0, received)?;
            let received_weights = exchange.weights.narrow(0, 0, received)?;
            let maps = f::moe_sort(
                &received_ids,
                &received_weights,
                experts,
                local,
                Some(&exchange.live),
            )?;
            let gated = stacks.gather(&states, &received_ids, &maps, act)?;
            let products = stacks.route(&gated, &received_ids, &maps)?;
            f::moe_unpermute(
                &products,
                &maps,
                &received_weights,
                Some(&exchange.combined.narrow(0, 0, received)?),
            )?;
        }
        f::expert_combine(x.dims()[0], live_tokens, exchange, experts, intermediate)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use registry::Handles;
    use tensor::{DType, Device, Tensor};
    use uniserve::mesh::Split;

    use super::{Files, Read, TensorHost};

    /// A model opened again after a trap reads its weights from what its first `open` read: the
    /// new instance's host has no loader, and a weight stored as it is read binds the tensor the
    /// first `open` read.
    #[test]
    fn a_model_opened_again_reads_its_weights_without_a_loader() {
        let weight = Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap();
        let opened = HashMap::from([("layers.0.mlp.down_proj.weight".to_owned(), weight)]);
        let mut host = TensorHost::reopened(
            Files::at(PathBuf::from("/nonexistent")),
            Read {
                tensors: opened,
                ..Read::default()
            },
        );
        let mut handles = Handles::new();

        let handle = host
            .checkpoint_tensor(
                &mut handles,
                "layers.0.mlp.down_proj.weight",
                0,
                Split::WHOLE,
            )
            .expect("a weight the first open read");
        assert_eq!(host.tensor(&handles, handle).unwrap().dims(), [2, 3]);

        // A weight the first open did not read needs the loader a reopened host has none of.
        let refused = host.checkpoint_tensor(
            &mut handles,
            "layers.1.mlp.down_proj.weight",
            0,
            Split::WHOLE,
        );
        assert!(refused.is_err());
    }

    /// Casting a deferred checkpoint weight during `open` loads the converted dtype directly
    /// through the weight store (without loading the unconverted dtype or allocating a writable
    /// table), including across a `reshape`, while surviving uncast reads materialize on open end.
    #[test]
    fn deferred_checkpoint_cast_loads_converted_dtype_without_writable_tables() {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use nn::{Checkpoint, RetainedWeights, Shape, WeightKey, WeightLoader};
        use safetensors::tensor::{Dtype as SafeDtype, TensorView};
        use uniserve::abi;

        #[derive(Default)]
        struct RecordingStore {
            published: Mutex<Vec<(String, DType, Vec<usize>)>>,
            writable: Mutex<Vec<String>>,
        }

        impl RetainedWeights for RecordingStore {
            fn retained(&self, _key: &WeightKey, _shape: &Shape) -> nn::Result<Option<Tensor>> {
                Ok(None)
            }

            fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> nn::Result<Tensor> {
                self.published.lock().unwrap().push((
                    key.tensors.join(","),
                    key.dtype,
                    shape.dims().to_vec(),
                ));
                let tensor = match key.dtype {
                    DType::F32 => {
                        let vals: Vec<f32> = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .copied()
                            .map(f32::from_le_bytes)
                            .collect();
                        Tensor::from_vec(vals, shape.clone(), &Device::Cpu)?
                    }
                    DType::F16 => {
                        let vals: Vec<half::f16> = bytes
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .copied()
                            .map(half::f16::from_le_bytes)
                            .collect();
                        Tensor::from_vec(vals, shape.clone(), &Device::Cpu)?
                    }
                    other => panic!("unexpected dtype {other:?}"),
                };
                Ok(tensor)
            }

            fn writable(&self, key: &WeightKey, shape: &Shape) -> nn::Result<Tensor> {
                self.writable.lock().unwrap().push(key.tensors.join(","));
                Ok(Tensor::zeros(shape.clone(), key.dtype, &Device::Cpu)?)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let keep_bytes: Vec<u8> = [5.0f32, 6.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensors = BTreeMap::from([
            (
                "cast.weight".to_owned(),
                TensorView::new(SafeDtype::F32, vec![2, 2], &f32_bytes).unwrap(),
            ),
            (
                "reshaped.weight".to_owned(),
                TensorView::new(SafeDtype::F32, vec![2, 2, 1], &f32_bytes).unwrap(),
            ),
            (
                "keep.weight".to_owned(),
                TensorView::new(SafeDtype::F32, vec![2], &keep_bytes).unwrap(),
            ),
        ]);
        let shard = dir.path().join("model.safetensors");
        safetensors::serialize_to_file(&tensors, None, &shard).unwrap();

        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let store = Arc::new(RecordingStore::default());
        let loader = WeightLoader::new(&checkpoint, store.as_ref(), None);
        let mut host = TensorHost::new(Files::at(dir.path().to_path_buf()));
        let mut handles = Handles::new();

        // SAFETY: `loader` outlives all calls before `end_lending`.
        unsafe { host.lend_loader(&loader) };

        let cast_src = host
            .checkpoint_tensor(&mut handles, "cast.weight", 0, Split::WHOLE)
            .unwrap();
        let cast_out = host
            .tensor_temporary(
                &mut handles,
                &[2, 2],
                abi::dtype_code(uniserve::tensor::DType::F16),
            )
            .unwrap();
        let handled = host
            .step_tensors(
                &mut handles,
                "cast",
                &[
                    u64::from(cast_src),
                    u64::from(abi::dtype_code(uniserve::tensor::DType::F16)),
                    u64::from(cast_out),
                ],
            )
            .unwrap();
        assert_eq!(handled, vec![1]);
        host.release_stored(cast_src);
        handles.release(cast_src);

        let reshaped_raw = host
            .checkpoint_tensor(&mut handles, "reshaped.weight", 0, Split::WHOLE)
            .unwrap();
        let reshaped = host
            .tensor_reshape(&mut handles, reshaped_raw, &[2, 2])
            .unwrap();
        host.release_stored(reshaped_raw);
        handles.release(reshaped_raw);
        let reshaped_out = host
            .tensor_temporary(
                &mut handles,
                &[2, 2],
                abi::dtype_code(uniserve::tensor::DType::F16),
            )
            .unwrap();
        let handled = host
            .step_tensors(
                &mut handles,
                "cast",
                &[
                    u64::from(reshaped),
                    u64::from(abi::dtype_code(uniserve::tensor::DType::F16)),
                    u64::from(reshaped_out),
                ],
            )
            .unwrap();
        assert_eq!(handled, vec![1]);
        host.release_stored(reshaped);
        handles.release(reshaped);

        let keep = host
            .checkpoint_tensor(&mut handles, "keep.weight", 0, Split::WHOLE)
            .unwrap();

        host.materialize_stored(&mut handles).unwrap();
        host.end_lending(&mut handles);

        assert_eq!(host.tensor(&handles, cast_out).unwrap().dtype(), DType::F16);
        assert_eq!(host.tensor(&handles, reshaped_out).unwrap().dims(), [2, 2]);
        assert_eq!(
            host.tensor(&handles, reshaped_out).unwrap().dtype(),
            DType::F16
        );
        assert_eq!(host.tensor(&handles, keep).unwrap().dtype(), DType::F32);

        // Zero process-private writable tables allocated, and only converted F16 weights
        // (never unused F32 source copies) were published for the cast tensors.
        assert!(store.writable.lock().unwrap().is_empty());
        let published = store.published.lock().unwrap().clone();
        assert_eq!(
            published,
            vec![
                ("cast.weight".to_owned(), DType::F16, vec![2, 2]),
                ("reshaped.weight".to_owned(), DType::F16, vec![2, 2, 1]),
                ("keep.weight".to_owned(), DType::F32, vec![2]),
            ]
        );

        // Reopen without a loader replays cast and uncast reads from cached extents + opened map.
        let mut reopened =
            TensorHost::reopened(Files::at(PathBuf::from("/nonexistent")), host.take_opened());
        let mut reopen_handles = Handles::new();
        let r_src = reopened
            .checkpoint_tensor(&mut reopen_handles, "cast.weight", 0, Split::WHOLE)
            .unwrap();
        let r_out = reopened
            .tensor_temporary(
                &mut reopen_handles,
                &[2, 2],
                abi::dtype_code(uniserve::tensor::DType::F16),
            )
            .unwrap();
        assert_eq!(
            reopened
                .step_tensors(
                    &mut reopen_handles,
                    "cast",
                    &[
                        u64::from(r_src),
                        u64::from(abi::dtype_code(uniserve::tensor::DType::F16)),
                        u64::from(r_out),
                    ],
                )
                .unwrap(),
            vec![1]
        );
        reopened.release_stored(r_src);
        reopen_handles.release(r_src);
        let r_keep = reopened
            .checkpoint_tensor(&mut reopen_handles, "keep.weight", 0, Split::WHOLE)
            .unwrap();
        reopened.materialize_stored(&mut reopen_handles).unwrap();
        reopened.end_lending(&mut reopen_handles);
        assert_eq!(
            reopened.tensor(&reopen_handles, r_out).unwrap().dtype(),
            DType::F16
        );
        assert_eq!(
            reopened.tensor(&reopen_handles, r_keep).unwrap().dtype(),
            DType::F32
        );
    }
}
