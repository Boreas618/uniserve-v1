//! The device backends for model and kernel packages:
//!
//! - [`TensorHost`] (`device = "cuda"`): wraps `tensor::Tensor` + `ops::compute` + `Handles`,
//!   providing strided/offset views via `Handles::derive`, unified `.cubin`/`.so` `Module::launch`,
//!   `Graph` replay, `Checkpoint` access (`load_format` + safetensors shard reads), and the
//!   lending of the step's tensors (live rows, expert load, sampling record, token history).
//! - [`ShapeHost`] (`device = "meta"`): wraps strided [`MetaTensor`] views, makes `Module::launch`
//!   and `Graph::replay` no-ops, and discovers model context/vocab/expert structure by running
//!   `uniserve-builtins` wasm kernels directly with zero hardcoded operator switches in `crates/`.

mod files;
mod launch;
mod projection;
mod shape;

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};

use nn::family::ExpertOrder;
use nn::quantization::{Declaration, Scheme};
use nn::weights::WeightLayout;
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use registry::{Access, Argument, Fault, Handle, Handles, ObjectEntry, Objects, decode_borrowed};
use tensor::{DType, Shape, Tensor};
use uniserve::abi;
use uniserve::mesh::{Axis, DeviceMesh, Split};

use crate::memory::context::StateField;
use crate::memory::pool::Blocks;
use crate::package::video_api::Lend;
use crate::runner::model::{Sampling, StateViews};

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

    match kind {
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
    ///
    /// The kernel reads what the caller's forward lent for its step (`step`: the batch, the
    /// pages, the expert exchange and the overwritten contexts) through the replaced model's own
    /// host for the duration of the call, the contexts' present halves renamed to the handles the
    /// bridged arguments take in that instance.
    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
        step: &LentStep,
    ) -> Result<Option<&'static str>, String>;
}

/// What a forward lent its host for the step in progress ([`TensorHost::lend_step`]), as a
/// compared call's reference kernel reads it through the serving model's host: the batch, the
/// pages of the appended context, the expert exchange, and the overwritten contexts' views and
/// layout, each present half named by the caller's handle. The pointers stay valid for the
/// forward that lent them, inside which every reference call runs.
#[derive(Clone, Default)]
pub(crate) struct LentStep {
    batch: Option<*const TokenBatch>,
    pages: Option<(u32, *const Blocks)>,
    page_fields: Vec<String>,
    exchange: Option<*const ExpertExchange>,
    state: Option<*const StateViews>,
    overwritten: Vec<Overwritten>,
    sampling: Option<*const Sampling>,
}

/// The tensor library's element type of a package's element type.
pub(crate) fn element(dtype: uniserve::tensor::DType) -> DType {
    match dtype {
        uniserve::tensor::DType::Bf16 => DType::BF16,
        uniserve::tensor::DType::F16 => DType::F16,
        uniserve::tensor::DType::F32 => DType::F32,
        uniserve::tensor::DType::Fp8 => DType::F8E4M3,
        uniserve::tensor::DType::I32 => DType::I32,
        uniserve::tensor::DType::I64 => DType::I64,
        uniserve::tensor::DType::U32 => DType::U32,
        uniserve::tensor::DType::U8 => DType::U8,
        uniserve::tensor::DType::I16 => DType::I16,
        uniserve::tensor::DType::F64 => DType::F64,
    }
}

/// The element type of a boundary code.
pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    abi::dtype_of(code)
        .map(element)
        .ok_or_else(|| format!("no element type has the code {code}"))
}

/// The fields each layer of `context` keeps, as the model declared them.
pub(crate) fn declared_fields(context: &uniserve::context::Context) -> Vec<StateField> {
    context
        .fields()
        .iter()
        .map(|(name, dtype, dims)| StateField {
            name: name.clone(),
            dtype: element(*dtype),
            dims: dims.clone(),
        })
        .collect()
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
        DType::I16 => uniserve::tensor::DType::I16,
        DType::F64 => uniserve::tensor::DType::F64,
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

/// What a package's checkpoint read names.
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
    /// The name of the read itself, which [`TensorHost::extents`] keeps its stored extents
    /// under.
    pub(super) fn name(&self) -> String {
        match self {
            Self::Whole(name) => name.clone(),
            Self::Shard(name, axis, split) => opened_key(name, *axis, *split),
            Self::Select(parts) => selected_key(parts),
        }
    }

    /// Cache key for this read in [`TensorHost::opened`], converted to `pinned` when it states a
    /// type and arranged in `layout`.
    pub(super) fn key(
        &self,
        pinned: Option<DType>,
        layout: uniserve::checkpoint::Layout,
    ) -> String {
        let mut key = self.name();
        if let Some(dtype) = pinned {
            key = format!("{key} as {dtype:?}");
        }
        if layout != uniserve::checkpoint::Layout::ROW_MAJOR {
            key = format!("{key} in {layout:?}");
        }
        key
    }
}

/// What a handle of a [`TensorHost`] names: a bound tensor, a declared temporary whose storage
/// is allocated on first write, or an encoded projection weight.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared { shape: Vec<usize>, dtype: DType },
    Bound(Tensor),
    Projection(Projection),
}

/// The loader's arrangement of a read in the package's layout `layout`, named by the layout's
/// stable spelling (`checkpoint::Layout`'s `Display`), which retained storage keys it by.
pub(super) fn weight_layout(layout: uniserve::checkpoint::Layout) -> WeightLayout {
    use uniserve::checkpoint::{Rows, Tiles};

    match (layout.rows, layout.tiles) {
        (Rows::Stored, Tiles::RowMajor) => WeightLayout::ROW_MAJOR,
        (Rows::Shuffled { gated: true }, Tiles::BlockMajorK) => WeightLayout::UP_GATE_BLOCK_K,
        (Rows::Shuffled { gated: false }, Tiles::BlockMajorK) => WeightLayout::DOWN_BLOCK_K,
        (Rows::Shuffled { gated: true }, Tiles::RowMajor) => {
            WeightLayout::NVFP4_VALUES_INTERLEAVED_SHUFFLED
        }
        (Rows::Shuffled { gated: false }, Tiles::RowMajor) => WeightLayout::NVFP4_VALUES_SHUFFLED,
        (Rows::Stored, Tiles::Swizzled) => WeightLayout::NVFP4_SCALES_SWIZZLED,
        (Rows::Shuffled { gated: true }, Tiles::Swizzled) => {
            WeightLayout::named("up_gate_swizzled_128x4")
        }
        (Rows::Shuffled { gated: false }, Tiles::Swizzled) => {
            WeightLayout::named("down_swizzled_128x4")
        }
        (Rows::Stored, Tiles::BlockMajorK) => WeightLayout::named("block_k"),
    }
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
    pub(super) projections: HashMap<String, Projection>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
}

/// A context lending's tensors in the order `uniserve::context` reads them, each read-only or
/// writable: what both hosts lend a kernel, the rank its bound tensors and the meta host tensors
/// of their shapes, so the two cannot disagree on what a kernel may write.
pub(crate) struct Lending<const N: usize> {
    access: [Access; N],
}

impl<const N: usize> Lending<N> {
    /// Lends `tensors` in the lending's order through `lend`, each with its access; a tensor
    /// the step does not bind (`None`) is handle zero, the unbound tensor.
    pub(crate) fn lend<T>(
        &self,
        tensors: [Option<T>; N],
        mut lend: impl FnMut(T, Access) -> u32,
    ) -> Vec<u32> {
        tensors
            .into_iter()
            .zip(self.access)
            .map(|(tensor, access)| tensor.map_or(0, |tensor| lend(tensor, access)))
            .collect()
    }
}

/// `uniserve::context::Pages`: the field's entries, its block scales and written flags
/// (writable), the rows' tables, lengths, span offsets and query counts and the tokens' slots
/// (read-only), and the kernel workspace (writable).
pub(crate) const PAGES: Lending<9> = Lending {
    access: [
        Access::Write,
        Access::Write,
        Access::Write,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Write,
    ],
};

/// `uniserve::context::Field`: the requests' span offsets, lengths, blocks, checkpoints and
/// checkpoint blocks (read-only), the field's frames (writable), the block after each token and
/// the requests' query counts (read-only).
pub(crate) const FIELD: Lending<8> = Lending {
    access: [
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Read,
        Access::Write,
        Access::Read,
        Access::Read,
    ],
};

/// Which of a model's functions borrowed fields of an appended context in the profile run
/// (`uniserve::context::pages`): the forward, whose cache the context then is, or the draft
/// alone, whose drafter's cache it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Lenders {
    pub(crate) forward: bool,
    pub(crate) draft: bool,
}

/// Each appended context whose fields a kernel borrowed in the profile run, by name.
pub(crate) type Paged = BTreeMap<String, Lenders>;

/// Where one overwritten context lies in the buffers lent to a forward.
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    pub(crate) present: u32,
    pub(crate) first: usize,
    pub(crate) fields: Vec<String>,
    pub(crate) elements: Vec<usize>,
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
    opened_projections: HashMap<String, Projection>,
    declarations: BTreeMap<String, Declaration>,
    holds: HashMap<String, bool>,
    extents: HashMap<String, (Vec<usize>, DType)>,
    opening: bool,
    open_tensors: u32,
    open_tensor_handles: HashMap<u32, String>,
    launched: u64,
    batch: Option<*const TokenBatch>,
    pages: Option<(u32, *const Blocks)>,
    /// The names of the fields of the appended context `pages` lends, in the order the model
    /// declared them, which places each in the pool (`memory::context::PageField`).
    page_fields: Vec<String>,
    /// The sampling record the step in progress lends the `sample` operator's kernel.
    sampling: Option<*const Sampling>,
    requests: Vec<Record>,
    state: Option<*const StateViews>,
    overwritten: Vec<Overwritten>,
    module_handles: HashMap<String, Handle>,
    lent: Vec<(u32, Tensor)>,
    saved: Vec<(Tensor, Vec<u32>, Tensor)>,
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
            opened_projections: HashMap::new(),
            declarations: BTreeMap::new(),
            holds: HashMap::new(),
            extents: HashMap::new(),
            opening: false,
            open_tensors: 0,
            open_tensor_handles: HashMap::new(),
            launched: 0,
            batch: None,
            pages: None,
            page_fields: Vec::new(),
            sampling: None,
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

    /// Runs `collective` along `axis` of the forward in progress.
    pub(super) fn along(
        &self,
        axis: Axis,
        collective: impl FnOnce() -> nn::Result<()>,
    ) -> Result<(), String> {
        match self.position(axis)? {
            None => collective().map_err(|error| error.to_string()),
            Some(position) => {
                nn::collective::along(position, collective).map_err(|error| error.to_string())
            }
        }
    }

    /// The place of `axis` among the axes the forward in progress is partitioned along, `None`
    /// for a forward of one axis, whose collectives go along it.
    pub(super) fn position(&self, axis: Axis) -> Result<Option<usize>, String> {
        let Some(axes) = &self.axes else {
            return Ok(None);
        };
        axes.iter()
            .position(|stated| *stated == axis)
            .map(Some)
            .ok_or_else(|| {
                format!(
                    "a collective along the {axis:?} axis of a forward partitioned along {axes:?}"
                )
            })
    }

    /// Lends step runtime buffers for one `Model::forward` or `Model::draft` call.
    ///
    /// # Safety
    ///
    /// All borrowed references must outlive the call until [`Self::end_lending`].
    pub(crate) unsafe fn lend_step(
        &mut self,
        batch: &TokenBatch,
        ((present, pages, fields), exchange): (
            (u32, &Blocks, Vec<String>),
            Option<&ExpertExchange>,
        ),
        (state, overwritten): (Option<&StateViews>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
    ) {
        self.launched = 0;
        self.batch = Some(std::ptr::from_ref(batch));
        self.pages = Some((present, std::ptr::from_ref(pages)));
        self.page_fields = fields;
        self.exchange = exchange.map(std::ptr::from_ref);
        self.state = state.map(std::ptr::from_ref);
        self.overwritten = overwritten;
        self.sampling = sampling.map(std::ptr::from_ref);
    }

    /// What this host was lent for the step in progress, which a compared call's reference
    /// kernel reads ([`Replaced::launch_reference`]).
    pub(crate) fn lent_step(&self) -> LentStep {
        LentStep {
            batch: self.batch,
            pages: self.pages,
            page_fields: self.page_fields.clone(),
            exchange: self.exchange,
            state: self.state,
            overwritten: self.overwritten.clone(),
            sampling: self.sampling,
        }
    }

    /// Lends `step`, which another instance's forward was lent, for one reference call: each
    /// present half the caller named is renamed through `renamed` (`(caller, callee, written)`
    /// for every bridged handle) to this instance's handle.
    pub(crate) fn lend_reference(&mut self, step: &LentStep, renamed: &[(u32, u32, bool)]) {
        let rename = |handle: u32| {
            renamed
                .iter()
                .find(|(caller, _, _)| *caller == handle)
                .map_or(handle, |(_, callee, _)| *callee)
        };
        self.batch = step.batch;
        self.pages = step.pages.map(|(present, pages)| (rename(present), pages));
        self.page_fields.clone_from(&step.page_fields);
        self.exchange = step.exchange;
        self.state = step.state;
        self.sampling = step.sampling;
        self.overwritten = step
            .overwritten
            .iter()
            .cloned()
            .map(|mut context| {
                context.present = rename(context.present);
                context
            })
            .collect();
    }

    /// Ends what [`Self::lend_reference`] lent.
    pub(crate) fn end_reference(&mut self) {
        self.batch = None;
        self.pages = None;
        self.page_fields.clear();
        self.exchange = None;
        self.state = None;
        self.overwritten.clear();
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
        self.loader = None;
        self.opening = false;
        self.batch = None;
        self.pages = None;
        self.page_fields.clear();
        self.exchange = None;
        self.sampling = None;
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

    /// Lends the step's sampling record (`uniserve::sampling::Sampling`), each field read-only but
    /// the validity a sampled step writes, handle 0 for a field the step lends none of; `None`
    /// outside a step that lends one.
    pub(super) fn sampling(&mut self, handles: &mut Handles<ObjectEntry>) -> Option<Vec<u32>> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        let record = unsafe { &*self.sampling? };
        let mut lend = |tensor: Option<&Tensor>, access: Access| {
            tensor.map_or(0, |tensor| {
                lend_slot(handles, Slot::Bound(tensor.clone()), access)
            })
        };
        Some(vec![
            lend(Some(&record.parameters), Access::Read),
            lend(Some(&record.slots), Access::Read),
            lend(Some(&record.counts), Access::Read),
            lend(Some(&record.bias), Access::Read),
            lend(Some(&record.adjustments), Access::Read),
            lend(Some(&record.bans), Access::Read),
            lend(record.draws.as_ref(), Access::Read),
            lend(record.extras.as_ref(), Access::Read),
            lend(record.valid.as_ref(), Access::Write),
            lend(
                record.scores.as_ref().map(|scores| &scores.logprobs),
                Access::Write,
            ),
            lend(
                record.scores.as_ref().map(|scores| &scores.ranks),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.0)),
                Access::Write,
            ),
            lend(
                record
                    .scores
                    .as_ref()
                    .and_then(|scores| scores.candidates.as_ref().map(|c| &c.1)),
                Access::Write,
            ),
            lend(
                record.drafts.as_ref().map(|drafts| &drafts[0]),
                Access::Read,
            ),
            lend(
                record.drafts.as_ref().map(|drafts| &drafts[1]),
                Access::Write,
            ),
            lend(
                record.drafts.as_ref().map(|drafts| &drafts[2]),
                Access::Write,
            ),
        ])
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
            Some(Slot::Projection(_)) => Err(format!(
                "tensor {handle} is an encoded projection weight and cannot be read as a dense tensor"
            )),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// The weight `read` names, through the weight loader or the `opened` map of the host's
    /// earlier `open`: read converted to `dtype` when both it and its stored type are floating,
    /// viewed with the extents `shape` when given, and arranged in `layout` (the loader's
    /// arrangement of the bytes it publishes, which every reader of the same read in the same
    /// layout maps).
    pub(super) fn load_read(
        &mut self,
        read: &StoredRead,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: uniserve::checkpoint::Layout,
    ) -> Result<Tensor, String> {
        let (dims, stored) = self.read_extents(read)?;
        let floating = |dtype: DType| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        let pinned = (stored != dtype && floating(stored) && floating(dtype)).then_some(dtype);
        let shape = shape.map_or(dims, <[usize]>::to_vec);

        let arranged = weight_layout(layout);
        let tensor = self.opened(read.key(pinned, layout), |loader| match read {
            StoredRead::Whole(name) | StoredRead::Shard(name, ..)
                if layout != uniserve::checkpoint::Layout::ROW_MAJOR =>
            {
                Err(format!(
                    "`{name}` is read as a tensor, and the layout {layout:?} arranges a \
                     selection's entries"
                ))
            }
            StoredRead::Whole(name) => files::read_tensor(loader, name, pinned),
            StoredRead::Shard(name, axis, split) => {
                files::read_shard(loader, name, (*axis, *split), pinned)
            }
            StoredRead::Select(parts) => {
                files::read_select(loader, parts, pinned, (&shape, arranged))
            }
        })?;
        if tensor.dims() != shape {
            return tensor
                .reshape(Shape::from(shape.clone()))
                .map_err(|error| format!("viewing a read as {shape:?}: {error}"));
        }
        Ok(tensor)
    }

    /// The extents and stored element type of what `read` names, as the checkpoint states them:
    /// kept by name, so a host opened again finds them without its loader.
    fn read_extents(&mut self, read: &StoredRead) -> Result<(Vec<usize>, DType), String> {
        let name = read.name();
        if let Some(found) = self.extents.get(&name) {
            return Ok(found.clone());
        }
        let loader = self.loader()?;
        let checkpoint = loader.checkpoint();
        let found = match read {
            StoredRead::Whole(name) => files::extents(checkpoint, name)
                .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?,
            StoredRead::Shard(name, axis, split) => {
                let (mut dims, dtype) = files::extents(checkpoint, name)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
                let (_, selection) = files::shard(name, &dims, (*axis, *split))?;
                for (axis, runs) in selection {
                    dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
                }
                (dims, dtype)
            }
            StoredRead::Select(parts) => {
                let (stage, staged_parts) = files::staged(checkpoint, parts)?;
                let (dims, _) = files::concatenated(&staged_parts, |name| {
                    files::extents(stage, name).map(|(dims, _)| dims)
                })?;
                let (first, _) = staged_parts.first().ok_or("a read of no parts")?;
                let (_, dtype) = files::extents(stage, first)
                    .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
                (dims, dtype)
            }
        };
        self.extents.insert(name, found.clone());
        Ok(found)
    }

    /// Returns the bound `Tensor` for `handle`.
    pub(super) fn resolve_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        self.tensor(handles, handle).cloned()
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
        match take_slot(handles, handle)? {
            Slot::Bound(tensor) => Ok(tensor),
            Slot::Declared { .. } => Err(format!("output {handle} was never written")),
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
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use registry::Handles;
    use tensor::{DType, Device, Tensor};
    use uniserve::mesh::Split;

    use super::{Files, Read, TensorHost};

    const ROW_MAJOR: uniserve::checkpoint::Layout = uniserve::checkpoint::Layout::ROW_MAJOR;

    /// A model opened again after a trap reads its weights from what its first `open` read: the
    /// new instance's host has no loader, and a weight stored as it is read binds the tensor the
    /// first `open` read.
    #[test]
    fn a_model_opened_again_reads_its_weights_without_a_loader() {
        let weight = Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap();
        let name = "layers.0.mlp.down_proj.weight";
        let mut host = TensorHost::reopened(
            Files::at(PathBuf::from("/nonexistent")),
            Read {
                tensors: HashMap::from([(name.to_owned(), weight)]),
                extents: HashMap::from([(name.to_owned(), (vec![2, 3], DType::BF16))]),
                ..Read::default()
            },
        );
        let mut handles = Handles::new();

        let handle = host
            .checkpoint_tensor(
                &mut handles,
                name,
                (0, Split::WHOLE),
                DType::BF16,
                ROW_MAJOR,
            )
            .expect("a weight the first open read");
        assert_eq!(host.tensor(&handles, handle).unwrap().dims(), [2, 3]);

        // A weight the first open did not read needs the loader a reopened host has none of.
        let refused = host.checkpoint_tensor(
            &mut handles,
            "layers.1.mlp.down_proj.weight",
            (0, Split::WHOLE),
            DType::BF16,
            ROW_MAJOR,
        );
        assert!(refused.is_err());
    }

    /// A weight read in another floating type than the checkpoint stores loads converted through
    /// the weight store, without the stored type and without a writable table; a read in the
    /// stored type loads as stored; and a host opened again without a loader serves both from
    /// the first open's reads.
    #[test]
    fn a_read_in_another_floating_type_publishes_the_converted_weight_alone() {
        use std::collections::BTreeMap;
        use std::sync::{Arc, Mutex};

        use nn::{Checkpoint, RetainedWeights, Shape, WeightKey, WeightLoader};
        use safetensors::tensor::{Dtype as SafeDtype, TensorView};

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
        let read = |host: &mut TensorHost, handles: &mut Handles<_>, name: &str, dtype| {
            host.checkpoint_tensor(handles, name, (0, Split::WHOLE), dtype, ROW_MAJOR)
                .unwrap()
        };
        let cast = read(&mut host, &mut handles, "cast.weight", DType::F16);
        let keep = read(&mut host, &mut handles, "keep.weight", DType::F32);
        host.end_lending(&mut handles);

        assert_eq!(host.tensor(&handles, cast).unwrap().dtype(), DType::F16);
        assert_eq!(host.tensor(&handles, keep).unwrap().dtype(), DType::F32);
        assert!(store.writable.lock().unwrap().is_empty());
        assert_eq!(
            store.published.lock().unwrap().clone(),
            vec![
                ("cast.weight".to_owned(), DType::F16, vec![2, 2]),
                ("keep.weight".to_owned(), DType::F32, vec![2]),
            ]
        );

        let mut reopened =
            TensorHost::reopened(Files::at(PathBuf::from("/nonexistent")), host.take_opened());
        let mut reopen_handles = Handles::new();
        let cast = read(
            &mut reopened,
            &mut reopen_handles,
            "cast.weight",
            DType::F16,
        );
        let keep = read(
            &mut reopened,
            &mut reopen_handles,
            "keep.weight",
            DType::F32,
        );
        reopened.end_lending(&mut reopen_handles);
        assert_eq!(
            reopened.tensor(&reopen_handles, cast).unwrap().dtype(),
            DType::F16
        );
        assert_eq!(
            reopened.tensor(&reopen_handles, keep).unwrap().dtype(),
            DType::F32
        );
    }
}
