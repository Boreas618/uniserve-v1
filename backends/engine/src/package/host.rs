//! The device backends for model and kernel packages:
//!
//! - [`TensorHost`] (`device = "cuda"`): wraps `tensor::Tensor` + `ops::compute` + `Handles`,
//!   providing strided/offset views via `Handles::derive`, unified `.cubin`/`.so` `Module::launch`,
//!   `Graph` replay, `Checkpoint` access (`load_format` + safetensors shard reads), and the
//!   lending of the step's tensors (live rows, expert load, sampling record, token history).
//! - [`ShapeHost`] (`device = "meta"`): wraps strided [`MetaTensor`] views, makes `Module::launch`
//!   and `Graph::replay` no-ops, and discovers model context/vocab/expert structure by running
//!   `evoserve-builtins` wasm kernels directly with zero hardcoded operator switches in
//!   `backends/`.

mod backends;
mod derived;
mod files;
mod launch;
mod shape;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Weak};

use evoserve::abi;
use evoserve::mesh::{Axis, DeviceMesh, Split};
use evoserve::progress::Acceptance;
use nn::family::ExpertOrder;
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use registry::{Access, Argument, Extent, Handle, Handles, Koid, ObjectEntry, Objects, Term, koid};
use tensor::{DType, Shape, Tensor};

use crate::memory::context::StateField;
use crate::memory::pool::Blocks;
use crate::memory::pool::View;
use crate::runner::model::Sampling;

pub(crate) use files::Files;
pub(crate) use backends::tensor_objects;
pub(crate) use launch::DeferredCompare;
pub(crate) use shape::ShapeHost;

/// Looks up a [`Slot`] payload stored in `handles` under `"Tensor"`.
pub(super) fn slot_ref(handles: &Handles<ObjectEntry>, handle: Handle) -> Option<&Slot> {
    handles
        .check(handle, Objects::TENSOR_INTERFACE, Access::Read)
        .ok()
        .and_then(ObjectEntry::downcast_ref::<Slot>)
}

/// The bytes of its storage a tensor of `dtype` laid out from element `start` with `dims` and
/// `strides` reaches: from its first element to past its last, none for a tensor of no element.
/// A view of a tensor reaches no byte its source does not.
pub(super) fn extent(start: usize, dims: &[usize], strides: &[usize], dtype: DType) -> Extent {
    // The farthest element from the first, in elements.
    let last = dims
        .iter()
        .zip(strides)
        .map(|(&extent, &stride)| extent.saturating_sub(1).saturating_mul(stride))
        .fold(start, usize::saturating_add);
    // A byte holds two `F4` elements: the first element's byte is the one it starts in.
    let first = match dtype.size_in_bytes() {
        Some(size) => start.saturating_mul(size),
        None => start / 2,
    };
    let end = if dims.contains(&0) {
        first
    } else {
        dtype
            .storage_bytes(last.saturating_add(1))
            .unwrap_or(usize::MAX)
    };
    Extent {
        offset: first as u64,
        length: end.saturating_sub(first) as u64,
    }
}

/// The bytes of its storage a slot's tensor reaches ([`extent`]); a declared tensor reaches the
/// bytes of its shape, which its storage will hold.
pub(super) fn slot_extent(slot: &Slot) -> Extent {
    match slot {
        Slot::Declared { shape, dtype } => extent(0, shape, &contiguous_strides(shape), *dtype),
        Slot::Bound(tensor) | Slot::Opened(tensor, _) => extent(
            tensor.layout().start_offset(),
            tensor.dims(),
            tensor.stride(),
            tensor.dtype(),
        ),
        Slot::Pending(pending) => extent(
            pending.meta.layout().start_offset(),
            pending.meta.dims(),
            pending.meta.stride(),
            pending.meta.dtype(),
        ),
    }
}

/// Lends the instance whose table `handles` is a [`Slot`] payload under `"Tensor"`, its bytes
/// ([`slot_extent`]) with `access`, until `term` ends. A full table lends nothing: the handle `0`,
/// which names nothing, and every use of which is refused.
fn lend_tensor(
    handles: &mut Handles<ObjectEntry>,
    slot: Slot,
    access: Access,
    term: Term,
) -> Handle {
    let extent = slot_extent(&slot);
    handles
        .lend(
            Objects::TENSOR_INTERFACE,
            ObjectEntry::Payload(Box::new(slot)),
            extent,
            access,
            term,
        )
        .unwrap_or(0)
}

/// Lends the instance a [`Slot`] payload under `"Tensor"` with `access` until it ends: a tensor
/// it made, or one the base keeps for it.
pub(super) fn adopt_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Term::Mount)
}

/// Lends the instance a [`Slot`] payload under `"Tensor"` with `access` for the call in progress.
pub(super) fn lend_slot(handles: &mut Handles<ObjectEntry>, slot: Slot, access: Access) -> Handle {
    lend_tensor(handles, slot, access, Term::Call)
}

/// Names a view of `source`'s tensor for the instance: of its storage, within the bytes `source`
/// names, with its access and term (`Handles::derive`). A tensor of storage of its own (a reshape
/// of a strided source, which copies) is no view: it is lent as a tensor of its own, with the
/// source's access and term.
pub(super) fn derive_slot(
    handles: &mut Handles<ObjectEntry>,
    source: Handle,
    slot: Slot,
) -> Result<Handle, String> {
    let info = handles.info(source).map_err(|fault| fault.to_string())?;
    let shared = match (slot_ref(handles, source), &slot) {
        (Some(Slot::Pending(of)), Slot::Pending(view)) => of.buffer == view.buffer,
        (Some(of), view) => match (of.as_bound(), view.as_bound()) {
            (Some(of), Some(view)) => of.same_storage(view),
            _ => false,
        },
        _ => false,
    };
    let extent = slot_extent(&slot);
    let payload = ObjectEntry::Payload(Box::new(slot));
    let named = if shared {
        handles.derive(source, payload, extent, info.access)
    } else {
        handles.lend(info.interface, payload, extent, info.access, info.term)
    };
    named.map_err(|fault| fault.to_string())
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

/// Whether `one` and `other` are the same view: of the same storage, with the same layout and
/// element type.
fn same_view(one: &Tensor, other: &Tensor) -> bool {
    one.same_storage(other) && one.layout() == other.layout() && one.dtype() == other.dtype()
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

/// A serving model instance that an update's prepared model runs its compared reference kernels
/// in.
pub(crate) trait Replaced: Send + Sync {
    /// Whether the replaced model's registry (its deployment module or `evoserve-builtins`)
    /// registers a kernel covering `key`.
    fn has_reference(&self, key: &str) -> bool;

    /// Runs the kernel `key` resolved by the replaced model's registry over `arguments`, lending
    /// tensor slots from `tensors` and advancing `launched`; returns `Ok(Some("module"))` when
    /// served by the replaced deployment module, `Ok(Some("base"))` when served by
    /// `evoserve-builtins`, or `Ok(None)` when no covering kernel is registered.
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
/// pages of the appended context, the expert exchange, and the arena's view and the overwritten
/// contexts' layout, each present half named by the caller's handle. The pointers stay valid for the
/// forward that lent them, inside which every reference call runs.
#[derive(Clone, Default)]
pub(crate) struct LentStep {
    batch: Option<*const TokenBatch>,
    pages: Vec<(Koid, *const Blocks, Vec<String>)>,
    exchange: Option<*const ExpertExchange>,
    state: Option<*const View>,
    overwritten: Vec<Overwritten>,
    sampling: Option<*const Sampling>,
}

/// The tensor library's element type of a package's element type.
pub(crate) fn element(dtype: evoserve::tensor::DType) -> DType {
    match dtype {
        evoserve::tensor::DType::Bf16 => DType::BF16,
        evoserve::tensor::DType::F16 => DType::F16,
        evoserve::tensor::DType::F32 => DType::F32,
        evoserve::tensor::DType::Fp8 => DType::F8E4M3,
        evoserve::tensor::DType::I32 => DType::I32,
        evoserve::tensor::DType::I64 => DType::I64,
        evoserve::tensor::DType::U32 => DType::U32,
        evoserve::tensor::DType::U8 => DType::U8,
        evoserve::tensor::DType::I16 => DType::I16,
        evoserve::tensor::DType::F64 => DType::F64,
    }
}

/// The element type of a boundary code.
pub(crate) fn dtype(code: u32) -> Result<DType, String> {
    abi::dtype_of(code)
        .map(element)
        .ok_or_else(|| format!("no element type has the code {code}"))
}

/// The fields each layer of `context` keeps, as the model declared them.
pub(crate) fn declared_fields(context: &evoserve::context::Context) -> Vec<StateField> {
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
        DType::BF16 => evoserve::tensor::DType::Bf16,
        DType::F16 => evoserve::tensor::DType::F16,
        DType::F32 => evoserve::tensor::DType::F32,
        DType::F8E4M3 => evoserve::tensor::DType::Fp8,
        DType::I32 => evoserve::tensor::DType::I32,
        DType::I64 => evoserve::tensor::DType::I64,
        DType::U32 => evoserve::tensor::DType::U32,
        DType::U8 => evoserve::tensor::DType::U8,
        DType::I16 => evoserve::tensor::DType::I16,
        DType::F64 => evoserve::tensor::DType::F64,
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
    Select(Vec<evoserve::base::Part>),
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
        layout: evoserve::checkpoint::Layout,
    ) -> String {
        let mut key = self.name();
        if let Some(dtype) = pinned {
            key = format!("{key} as {dtype:?}");
        }
        if layout != evoserve::checkpoint::Layout::ROW_MAJOR {
            key = format!("{key} in {layout:?}");
        }
        key
    }
}

/// What a handle of a [`TensorHost`] names: a bound tensor, a declared temporary whose storage
/// is allocated on first write, a bound open-time tensor with cryptographic provenance, or a
/// pending open-time derived tensor whose storage is finalized when `Model::open` completes.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared { shape: Vec<usize>, dtype: DType },
    Bound(Tensor),
    Opened(Tensor, [u8; 32]),
    Pending(Box<derived::PendingView>),
}

impl Slot {
    /// Borrows the underlying bound `Tensor` when materialized.
    pub(super) fn as_bound(&self) -> Option<&Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound(),
            Self::Declared { .. } => None,
        }
    }

    /// Consumes this slot into its bound `Tensor` when materialized.
    pub(super) fn into_bound(self) -> Option<Tensor> {
        match self {
            Self::Bound(tensor) | Self::Opened(tensor, _) => Some(tensor),
            Self::Pending(pending) => pending.as_bound().cloned(),
            Self::Declared { .. } => None,
        }
    }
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
pub(super) fn selected_key(parts: &[evoserve::base::Part]) -> String {
    format!("{parts:?}")
}

/// What every `open` of a host read, preserved across trap recovery without rereading checkpoint files.
#[derive(Default)]
pub(super) struct Read {
    pub(super) tensors: HashMap<String, Tensor>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
    pub(super) drafts: u32,
    pub(super) acceptance: Acceptance,
}

/// A context lending's tensors in the order `evoserve::context` reads them, each read-only or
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

/// `evoserve::context::Pages`: the field's entries, its block scales and written flags
/// (writable), the rows' tables, lengths, span offsets and query counts and the tokens' slots
/// (read-only), the kernel workspace (writable), and the writable bits of the rows' tables
/// (read-only), by which a kernel that places a token itself writes only a block the step
/// may write.
///
/// The entries, scales and flags are each one tensor over every block of the pool, shared
/// blocks included, lent writable whole: a kernel writes a token's entry at the slot
/// `slots[t]` it reads on the device, so the launch ABI gives it one address for the field and
/// no per-block access. Which blocks a write reaches is bounded by the slots the base computes
/// (read-only here) and by the kernel; the only device-level protection of shared blocks is
/// the pool's read-only mapping of the value plane (`memory::pool::planes`).
pub(crate) const PAGES: Lending<10> = Lending {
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
        Access::Read,
    ],
};

/// `evoserve::context::Field`: the requests' span offsets, lengths, pages, checkpoints and
/// checkpoint pages (read-only), the field's view of the device arena (writable), the page after
/// each token and the requests' query counts (read-only).
///
/// The arena view spans every page of the rank's arena, shared checkpoints included, lent
/// writable whole for the same reason as [`PAGES`]' entries: a kernel writes the pages the
/// read-only page columns name, at byte offsets it reads on the device.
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

/// Each appended context whose fields a kernel borrowed in the profile run, by name.
pub(crate) type Paged = BTreeSet<String>;

/// Where one overwritten context lies in the page columns lent to a forward
/// (`nn::TokenBatch::state_pages`).
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    /// The identity of the context's present half, which every instance's handle of it shares.
    pub(crate) present: Koid,
    /// The page row of its first layer's first field: layer `l`'s field `f` is row
    /// `row + l · fields + f`.
    pub(crate) row: usize,
    /// Each layer's fields' names, elements of one state and element types, in order.
    pub(crate) fields: Vec<String>,
    pub(crate) elements: Vec<usize>,
    pub(crate) dtypes: Vec<DType>,
}

/// Request record fields read by model packages.
#[derive(Clone, Debug, Default)]
pub(super) struct Record {
    pub(crate) extra: HashMap<String, String>,
    /// The record of a media request (`Request::media`); `None` for a token request.
    pub(crate) media: Option<Arc<evoserve::request::Media>>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
    pub(crate) prompt: u64,
    /// The positions whose results reached the host (`Request::computed`).
    pub(crate) computed: u64,
    /// The positions the request's steps still on the device may commit at most
    /// (`Request::in_flight`).
    pub(crate) in_flight: u64,
}

const GENERATED: u32 = 3;
const PENDING: u32 = 4;
const PROMPT: u32 = 5;
const COMPUTED: u32 = 7;
const IN_FLIGHT: u32 = 8;

pub(super) fn record_field(record: Option<&Record>, field: u32) -> u64 {
    match field {
        GENERATED => record.map_or(0, |record| record.generated),
        PENDING => record.map_or(0, |record| record.pending),
        PROMPT => record.map_or(0, |record| record.prompt),
        COMPUTED => record.map_or(0, |record| record.computed),
        IN_FLIGHT => record.map_or(0, |record| record.in_flight),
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

/// A content-keyed context's lent fields: each `(field_name, tensor, access)` entry
/// `TensorObject::context_content` returns.
type ContentFields = Vec<(String, Tensor, Access)>;

/// An appended context lent to a step: the identity of its present half, its cache blocks and
/// the field names the model declared, in declaration order.
type LentPages<'a> = (Koid, &'a Blocks, Vec<String>);

/// The CUDA device backend of a model's instance on a rank (`device = "cuda"`).
pub(crate) struct TensorHost {
    files: Files,
    loader: Option<*const WeightLoader<'static>>,
    opened: HashMap<String, Tensor>,
    opened_origins: HashMap<String, [u8; 32]>,
    derived: derived::DerivedGraph,
    drafts: u32,
    /// How the deployment's verifications accept drafts (`Checkpoint::acceptance`).
    acceptance: Acceptance,
    holds: HashMap<String, bool>,
    extents: HashMap<String, (Vec<usize>, DType)>,
    opening: bool,
    open_tensors: u32,
    open_tensor_handles: HashMap<u32, String>,
    launched: u64,
    batch: Option<*const TokenBatch>,
    /// Each appended context lent to the step in progress: the identity of its present half
    /// (the same in every instance whose handle names it), its lent cache blocks, and the field
    /// names declared by the model in declaration order.
    pages: Vec<(Koid, *const Blocks, Vec<String>)>,
    /// Each content-keyed context lent for the step in progress: the identity of its present
    /// half and the `(field_name, tensor, access)` entries returned by
    /// `TensorObject::context_content`.
    content: Vec<(Koid, ContentFields)>,
    /// The sampling record the step in progress lends the `sample` operator's kernel.
    sampling: Option<*const Sampling>,
    requests: Vec<Record>,
    state: Option<*const View>,
    overwritten: Vec<Overwritten>,
    /// The handles of each compiled module, by key: one in the table of each module instance
    /// that compiled it.
    module_handles: HashMap<String, Vec<Handle>>,
    lent: Vec<(u32, Tensor)>,
    saved: Vec<(Tensor, Vec<u64>, Tensor)>,
    /// The slots of each index-key field lent to the step in progress, by the field's identity.
    index_planes: HashMap<Koid, (Tensor, usize)>,
    saved_planes: Vec<PlaneSnapshot>,
    replaced: Option<Weak<dyn Replaced>>,
    /// The identity of the present half of the context whose rows the step keeps, and the
    /// handle of the tensor the model copied into it.
    rows: Option<(Koid, Option<u32>)>,
    bracketed: Vec<String>,
    entered: Vec<(u32, ops::profiler::Range)>,
    mesh: DeviceMesh,
    order: ExpertOrder,
    exchange: Option<*const ExpertExchange>,
    axes: Option<Vec<Axis>>,
    /// The rank's place in each block of the model that holds it (`Checkpoint::mesh`), for a
    /// model placed by its blocks; `None` for a whole model, which reads no block's place.
    blocks: Option<BTreeMap<String, DeviceMesh>>,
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
            opened_origins: HashMap::new(),
            derived: derived::DerivedGraph::default(),
            drafts: 0,
            acceptance: Acceptance::default(),
            holds: HashMap::new(),
            extents: HashMap::new(),
            opening: false,
            open_tensors: 0,
            open_tensor_handles: HashMap::new(),
            launched: 0,
            batch: None,
            pages: Vec::new(),
            content: Vec::new(),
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
            blocks: None,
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

    /// Binds the rank's place in each block of the model that holds it.
    pub(crate) fn placed_in(mut self, blocks: BTreeMap<String, DeviceMesh>) -> Self {
        self.blocks = Some(blocks);
        self
    }

    /// Binds the speculative draft count exposed through `Checkpoint::drafts`.
    pub(crate) fn with_drafts(mut self, drafts: u32) -> Self {
        self.drafts = drafts;
        self
    }

    /// Binds how the deployment's verifications accept drafts, exposed through
    /// `Checkpoint::acceptance`.
    pub(crate) fn with_acceptance(mut self, acceptance: Acceptance) -> Self {
        self.acceptance = acceptance;
        self
    }

    /// Lends `loader` for `Model::open`.
    ///
    /// # Safety
    ///
    /// `loader` must outlive the call before [`Self::end_lending`].
    unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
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
            drafts: read.drafts,
            acceptance: read.acceptance,
            holds: read.holds,
            extents: read.extents,
            opening: true,
            ..Self::new(files)
        }
    }

    pub(super) fn take_opened(&mut self) -> Read {
        Read {
            tensors: std::mem::take(&mut self.opened),
            holds: std::mem::take(&mut self.holds),
            extents: std::mem::take(&mut self.extents),
            drafts: self.drafts,
            acceptance: std::mem::take(&mut self.acceptance),
        }
    }

    pub(super) fn clone_opened(&self) -> Read {
        Read {
            tensors: self.opened.clone(),
            holds: self.holds.clone(),
            extents: self.extents.clone(),
            drafts: self.drafts,
            acceptance: self.acceptance.clone(),
        }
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

    /// Partitions the forwards that follow along `axes` ([`Self::position`]).
    pub(crate) fn partition(&mut self, axes: Option<Vec<Axis>>) {
        self.axes = axes;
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

    /// Lends step runtime buffers for one `Model::forward` call.
    ///
    /// # Safety
    ///
    /// All borrowed references must outlive the call until [`Self::end_lending`].
    pub(crate) unsafe fn lend_step(
        &mut self,
        batch: &TokenBatch,
        (pages, exchange): (Vec<LentPages<'_>>, Option<&ExpertExchange>),
        (state, overwritten): (Option<&View>, Vec<Overwritten>),
        sampling: Option<&Sampling>,
    ) {
        self.launched = 0;
        self.batch = Some(std::ptr::from_ref(batch));
        self.pages = pages
            .into_iter()
            .map(|(present, blocks, fields)| (present, std::ptr::from_ref(blocks), fields))
            .collect();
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
            pages: self.pages.clone(),
            exchange: self.exchange,
            state: self.state,
            overwritten: self.overwritten.clone(),
            sampling: self.sampling,
        }
    }

    /// Runs `body` with RAII cleanup guaranteeing [`Self::end_lending`] executes on normal return,
    /// early `?` error, or unwind.
    pub(crate) fn with_lending<R>(
        host: &Arc<std::sync::Mutex<Self>>,
        registry: &mut registry::Registry,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        struct Cleanup<'a> {
            host: &'a Arc<std::sync::Mutex<TensorHost>>,
            registry: &'a mut registry::Registry,
        }
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                service::lock(self.host).end_lending(self.registry.objects_mut().handles_mut());
            }
        }
        let cleanup = Cleanup { host, registry };
        body(cleanup.registry)
    }

    /// Runs `body` while lending `loader` for `Model::open`, clearing `self.loader` and all lent
    /// handles via [`Self::end_lending`] before returning or unwinding.
    ///
    /// Because the cleanup guard lives on this frame and `body` cannot `mem::forget` it, `loader`
    /// is structurally guaranteed to outlive every dereference through `self.loader`.
    pub(crate) fn with_loader<R>(
        host: &Arc<std::sync::Mutex<Self>>,
        registry: &mut registry::Registry,
        loader: &WeightLoader<'_>,
        body: impl FnOnce(&mut registry::Registry) -> R,
    ) -> R {
        // SAFETY: `loader` outlives `Self::with_lending`, whose stack `Drop` guard clears
        // `self.loader` in `end_lending` before this function returns or unwinds.
        unsafe { service::lock(host).lend_loader(loader) };
        Self::with_lending(host, registry, body)
    }

    /// Runs `body` while borrowing `step` (renamed through `renamed`) for a reference-kernel
    /// comparison call, clearing every lent reference pointer before returning or unwinding.
    pub(crate) fn with_reference<R>(
        host: &Arc<std::sync::Mutex<Self>>,
        step: &LentStep,
        renamed: &[(Koid, Koid)],
        body: impl FnOnce() -> R,
    ) -> R {
        struct Cleanup<'a>(&'a Arc<std::sync::Mutex<TensorHost>>);
        impl Drop for Cleanup<'_> {
            fn drop(&mut self) {
                service::lock(self.0).end_reference();
            }
        }
        service::lock(host).lend_reference(step, renamed);
        let _cleanup = Cleanup(host);
        body()
    }

    /// Lends `step`, which another instance's forward was lent, for one reference call: each
    /// present half the caller named is renamed through `renamed` (the identities of the
    /// caller's and the callee's tensor of every bridged handle) to the callee's.
    fn lend_reference(&mut self, step: &LentStep, renamed: &[(Koid, Koid)]) {
        let rename = |present: Koid| {
            renamed
                .iter()
                .find(|(caller, _)| *caller == present)
                .map_or(present, |(_, callee)| *callee)
        };
        self.batch = step.batch;
        self.pages = step
            .pages
            .iter()
            .map(|(present, pages, fields)| (rename(*present), *pages, fields.clone()))
            .collect();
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
    fn end_reference(&mut self) {
        self.batch = None;
        self.pages.clear();
        self.content.clear();
        self.exchange = None;
        self.state = None;
        self.sampling = None;
        self.overwritten.clear();
    }

    /// Finalizes all live open-time derived weights through the lent [`WeightLoader`],
    /// retaining them in the Storage Server (or mapping retained entries read-only on a hit).
    ///
    /// Must be called after `Model::open` succeeds, while both the loader and the active
    /// execution context are still installed, and before [`Self::end_lending`].
    pub(crate) fn finalize_open(&mut self) -> Result<(), String> {
        if !self.opening {
            return Ok(());
        }
        let Some(loader_ptr) = self.loader else {
            return Ok(());
        };
        // SAFETY: `loader` is lent for the duration of `Model::open` until `end_lending`.
        let loader = unsafe { &*loader_ptr };
        self.derived.finalize_all(loader, &mut self.opened)
    }

    /// Ends all lent runtime references and lent handles for the completed call.
    pub(crate) fn end_lending(&mut self, handles: &mut Handles<ObjectEntry>) {
        if self.opening {
            for (handle, key) in std::mem::take(&mut self.open_tensor_handles) {
                if let Some(tensor) = slot_ref(handles, handle).and_then(Slot::as_bound)
                    && !is_meta_device(tensor.device())
                {
                    self.opened.entry(key).or_insert_with(|| tensor.clone());
                }
            }
        }
        self.derived = derived::DerivedGraph::default();
        self.opened_origins.clear();
        self.loader = None;
        self.opening = false;
        self.batch = None;
        self.pages.clear();
        self.content.clear();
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

    pub(super) fn pages(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
    ) -> Result<(&TokenBatch, &Blocks, &[String]), String> {
        let batch = self.step()?;
        let identity = koid(handles, present);
        match self.pages.iter().find(|(lent, ..)| Some(*lent) == identity) {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            Some((_, pages, fields)) => Ok((batch, unsafe { &**pages }, fields.as_slice())),
            None if self.pages.is_empty() => {
                Err("a forward lent no appended context of keys and values".to_owned())
            }
            None => Err(format!(
                "tensor {present} is the present half of no appended context the forward is lent"
            )),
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

    pub(crate) fn lend_content(&mut self, present: Koid, fields: Vec<(String, Tensor, Access)>) {
        self.content.push((present, fields));
    }

    pub(super) fn content_fields(
        &mut self,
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

    pub(crate) fn lend_rows(&mut self, present: Option<Koid>) {
        self.rows = present.map(|present| (present, None));
    }

    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    /// The step in progress, the row of its page columns (`TokenBatch::state_pages`) that
    /// addresses field `field` of layer `layer` of the overwritten context whose present half is
    /// `present`, and the field's element type.
    pub(super) fn recurrent(
        &self,
        handles: &Handles<ObjectEntry>,
        present: u32,
        layer: u64,
        field: &str,
    ) -> Result<(&TokenBatch, usize, DType), String> {
        let batch = self.step()?;
        if self.state.is_none() {
            return Err("a forward lent no overwritten context".to_owned());
        }
        let identity = koid(handles, present);
        let context = self
            .overwritten
            .iter()
            .find(|context| Some(context.present) == identity)
            .ok_or_else(|| format!("tensor {present} is the half of no overwritten context"))?;
        let index = context
            .fields
            .iter()
            .position(|name| *name == field)
            .ok_or_else(|| format!("the overwritten context keeps no field `{field}`"))?;
        let row = context.row + layer as usize * context.fields.len() + index;
        Ok((batch, row, context.dtypes[index]))
    }

    /// The arena viewed as one axis of `dtype` elements, `[bytes / element_size]`: what a
    /// recurrent kernel addresses by the page columns' byte offsets
    /// (`evoserve::context::Field::arena`), the view the forward in progress was lent.
    ///
    /// # Errors
    ///
    /// A forward lent no arena, or an element type of no whole-byte width.
    pub(super) fn arena(&self, dtype: DType) -> Result<Tensor, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        let view = self
            .state
            .map(|view| unsafe { &*view })
            .ok_or_else(|| "a forward lent no arena".to_owned())?;
        view.typed(dtype).map_err(|error| error.to_string())
    }

    /// Lends the step's sampling record (`evoserve::sampling::Sampling`), each field read-only but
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
                record.successors.as_ref().map(|successors| &successors[0]),
                Access::Read,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[1]),
                Access::Write,
            ),
            lend(
                record.successors.as_ref().map(|successors| &successors[2]),
                Access::Write,
            ),
            lend(record.inputs.as_ref(), Access::Read),
            lend(record.parents.as_ref(), Access::Read),
        ])
    }

    pub(crate) fn tensor<'a>(
        &self,
        handles: &'a Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<&'a Tensor, String> {
        match slot_ref(handles, handle) {
            Some(slot) => slot
                .as_bound()
                .ok_or_else(|| format!("tensor {handle} is read before any kernel wrote it")),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// The weight `read` names, through the weight loader or the `opened` map of the host's
    /// earlier `open`: read converted to `dtype` when both it and its stored type are floating,
    /// viewed with the extents `shape` when given, and arranged in `layout` (the loader's
    /// arrangement of the bytes it publishes, which every reader of the same read in the same
    /// layout maps), along with its cryptographic origin digest when loaded from a checkpoint.
    pub(super) fn load_read(
        &mut self,
        read: &StoredRead,
        (shape, dtype): (Option<&[usize]>, DType),
        layout: evoserve::checkpoint::Layout,
    ) -> Result<(Tensor, Option<[u8; 32]>), String> {
        let (dims, stored) = self.read_extents(read)?;
        let floating = |dtype: DType| matches!(dtype, DType::BF16 | DType::F16 | DType::F32);
        let pinned = (stored != dtype && floating(stored) && floating(dtype)).then_some(dtype);
        let shape = shape.map_or(dims, <[usize]>::to_vec);
        let held = layout.extents(&shape);

        let cache_key = read.key(pinned, layout);
        let (tensor, origin) = if let Some(tensor) = self.opened.get(&cache_key) {
            (tensor.clone(), self.opened_origins.get(&cache_key).copied())
        } else {
            let (tensor, weight_key) = {
                let loader = self.loader()?;
                match read {
                    StoredRead::Whole(name) => files::read_tensor(loader, name, pinned, layout)?,
                    StoredRead::Shard(name, axis, split) => {
                        files::read_shard(loader, name, (*axis, *split), pinned, layout)?
                    }
                    StoredRead::Select(parts) => {
                        files::read_select(loader, parts, pinned, (&shape, layout))?
                    }
                }
            };
            let origin = derived::weight_origin(&weight_key);
            self.opened.insert(cache_key.clone(), tensor.clone());
            self.opened_origins.insert(cache_key, origin);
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

    /// Eagerly materializes an unfinalized `Slot::Pending` handle into a writable device table
    /// when a mid-`open` caller performs an untracked or host-visible operation on it.
    pub(super) fn materialize_if_pending(
        &mut self,
        handles: &Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<(), String> {
        let Some(Slot::Pending(pending)) = slot_ref(handles, handle) else {
            return Ok(());
        };
        if pending.as_bound().is_some() {
            return Ok(());
        }
        let buffer = pending.buffer;
        let loader_ptr = self
            .loader
            .ok_or_else(|| format!("tensor {handle} is pending outside a model open"))?;
        // SAFETY: `loader` is lent for the duration of `Model::open` until `end_lending`.
        let loader = unsafe { &*loader_ptr };
        self.derived
            .materialize_writable(buffer, loader, &mut self.opened)?;
        Ok(())
    }

    /// Returns the bound `Tensor` for `handle`, eagerly materializing an unfinalized pending
    /// open-time buffer if needed.
    pub(super) fn resolve_tensor(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        self.materialize_if_pending(handles, handle)?;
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
        } else {
            self.materialize_if_pending(handles, handle)?;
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

    /// The tensors among `written` a compared call writes as outputs: every one but the
    /// present halves of the step's contexts, which hold no bytes and name the fields the
    /// call's kernels write in place ([`TensorHost::present`]).
    pub(super) fn outputs(&self, handles: &Handles<ObjectEntry>, written: &[u32]) -> Vec<u32> {
        written
            .iter()
            .copied()
            .filter(|handle| {
                let identity = koid(handles, *handle);
                let overwritten = self
                    .overwritten
                    .iter()
                    .any(|context| Some(context.present) == identity);
                let appended = self
                    .pages
                    .iter()
                    .any(|(present, ..)| Some(*present) == identity);
                !overwritten && !appended
            })
            .collect()
    }

    /// The present half of a context of the step, on `device`: a tensor of no elements at no
    /// address, which reads and writes nothing. Lent writable, it names the context's writes
    /// for the step, which the kernels reach only through the fields the base lends for it
    /// (`TensorObject::context_pages`, `TensorObject::context_field`) with each tensor's own
    /// access, so no control data of the base (the slots, the block tables, the lengths) is
    /// lent writable through it.
    ///
    /// # Errors
    ///
    /// A device of no backend.
    pub(crate) fn present(device: &tensor::Device) -> Result<Tensor, String> {
        ops::unread(DType::U8, device).map_err(|error| error.to_string())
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
        self.materialize_if_pending(handles, handle)?;
        take_slot(handles, handle)?
            .into_bound()
            .ok_or_else(|| format!("output {handle} was never written"))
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

    /// Creates an independent host view sharing this host's cached device tensors without
    /// consuming them, for concurrent graph capture instances on the same device.
    pub(crate) fn cloned_from(
        &self,
        files: Files,
        bracketed: Vec<String>,
        mesh: DeviceMesh,
        order: ExpertOrder,
    ) -> Self {
        let replaced = self.replaced.clone();
        let opened = self.clone_opened();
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

    /// Begins a call of one media request, whose record is `record`: what the call's request
    /// view reads (`Request::media`, `Request::computed`). Returns the view the call lends.
    pub(crate) fn begin_media_call(&mut self, record: Record) -> [evoserve::request::Request; 1] {
        self.launched = 0;
        self.requests = vec![record];
        [evoserve::request::Request::new(
            evoserve::request::RequestId(0),
            None,
        )]
    }

    /// Ends a call [`Self::begin_media_call`] began: no request is lent past it.
    pub(crate) fn end_media_call(&mut self) {
        self.requests.clear();
    }

    pub(crate) fn prepare_encode_content(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        backings: &[crate::memory::context::ContextLayout],
        payload: &Tensor,
        fields: &[(String, Tensor)],
    ) -> (Vec<(String, u32, u32)>, [evoserve::request::Request; 1]) {
        self.launched = 0;
        let contexts = backings
            .iter()
            .map(|ctx| {
                if ctx.is_content() {
                    let past = self.lend(handles, payload.clone(), Access::Read);
                    let present = fields
                        .first()
                        .map(|(_, t)| self.lend(handles, t.clone(), Access::Write))
                        .unwrap_or(0);
                    if let Some(identity) = koid(handles, present) {
                        self.lend_content(
                            identity,
                            fields
                                .iter()
                                .map(|(name, t)| (name.clone(), t.clone(), Access::Write))
                                .collect(),
                        );
                    }
                    (ctx.name.clone(), past, present)
                } else {
                    (ctx.name.clone(), 0, 0)
                }
            })
            .collect();
        self.requests = vec![Record::default()];
        (
            contexts,
            [evoserve::request::Request::new(
                evoserve::request::RequestId(0),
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
                Argument::Read(handle) | Argument::Write(handle) | Argument::Clobber(handle) => {
                    let slot = slot_ref(caller, *handle)
                        .cloned()
                        .ok_or_else(|| format!("no tensor is named {handle}"))?;
                    let written = !matches!(argument, Argument::Read(_));
                    let access = if written { Access::Write } else { Access::Read };
                    let there = lend_slot(callee, slot, access);
                    lent.push((*handle, there, written));
                    match argument {
                        Argument::Write(_) => Argument::Write(there),
                        Argument::Clobber(_) => Argument::Clobber(there),
                        _ => Argument::Read(there),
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
            // A tensor the reference wrote in place is still the one the caller lent: the
            // caller's handle keeps naming its own object, whose identity the step's contexts are
            // lent under (a present half, `TensorHost::pages`), so the forward's later calls
            // find their contexts. Only a tensor the reference bound anew is bound back.
            let rebound = match (
                slot.as_ref().and_then(Slot::as_bound),
                slot_ref(caller, handle).and_then(Slot::as_bound),
            ) {
                (Some(returned), Some(held)) => !same_view(returned, held),
                (Some(_), _) => true,
                (None, _) => slot.is_some(),
            };
            if written
                && rebound
                && let Some(slot) = slot
            {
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

/// The rank's place in the model's block `block`, which `blocks` binds for a model placed by its
/// blocks (`Checkpoint::mesh`).
///
/// # Errors
///
/// A block that does not hold the rank, or a whole model, which is placed by no block.
pub(super) fn block_mesh(
    blocks: Option<&BTreeMap<String, DeviceMesh>>,
    block: &str,
) -> Result<DeviceMesh, String> {
    let blocks = blocks.ok_or_else(|| {
        format!("the model is one whole block, and no block `{block}` places this rank")
    })?;
    blocks
        .get(block)
        .copied()
        .ok_or_else(|| format!("the deployment places this rank in no block `{block}`"))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use evoserve::mesh::Split;
    use registry::Handles;
    use tensor::{DType, Device, Tensor};

    use super::{Files, Read, Slot, TensorHost, code, lend_slot, rebind_slot};

    const ROW_MAJOR: evoserve::checkpoint::Layout = evoserve::checkpoint::Layout::ROW_MAJOR;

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

    /// A tensor lent to another instance for a reference call and written there in place is
    /// still the caller's object once the call returns, so the identity the step's contexts are
    /// lent under (a present half) names it for the forward's later calls; one the reference
    /// bound anew is bound back to the caller's handle.
    #[test]
    fn a_reference_call_keeps_the_identity_of_a_tensor_it_wrote_in_place() {
        use evoserve::abi::Argument;
        use evoserve_core::Access;

        let mut host =
            TensorHost::reopened(Files::at(PathBuf::from("/nonexistent")), Read::default());
        let (mut caller, mut callee) = (Handles::new(), Handles::new());
        // A tensor the reference writes in place, as a step's present half is.
        let in_place = Tensor::zeros((0,), DType::U8, &Device::Cpu).unwrap();
        let written = lend_slot(&mut caller, Slot::Bound(in_place), Access::Write);
        let output = lend_slot(
            &mut caller,
            Slot::Bound(Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap()),
            Access::Write,
        );
        let identity = |handles: &Handles<_>, handle| registry::koid(handles, handle).unwrap();
        let (kept, replaced) = (identity(&caller, written), identity(&caller, output));

        let arguments = [Argument::Write(written), Argument::Write(output)];
        let (listed, lent) = host
            .bridge_arguments(&arguments, &caller, &mut callee)
            .unwrap();
        // The reference binds a tensor of its own at the second handle.
        let Argument::Write(there) = listed[1] else {
            panic!("a written tensor is bridged written");
        };
        let fresh = Tensor::zeros((2, 3), DType::BF16, &Device::Cpu).unwrap();
        rebind_slot(&mut callee, there, Slot::Bound(fresh.clone())).unwrap();
        host.return_bridged(
            lent,
            Ok(Vec::new()),
            "paged_attention",
            &mut caller,
            &mut callee,
        )
        .unwrap();

        assert_eq!(identity(&caller, written), kept);
        assert_ne!(identity(&caller, output), replaced);
        assert!(host.tensor(&caller, output).unwrap().same_storage(&fresh));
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

    /// A model whose deployment states its drafter as a checkpoint of its own reads the
    /// drafter's tensors under the `drafter` component through the same reads as its own, and
    /// the drafter's `config.json` below it; each weight is kept under the files it was read
    /// from, so the drafter's under the drafter's own. A model of a deployment that states no
    /// drafter is told which options state one.
    #[test]
    fn a_drafter_released_apart_is_read_as_a_component_of_the_models_checkpoint() {
        use std::collections::BTreeMap;
        use std::sync::Mutex;

        use evoserve::checkpoint::DRAFTER;
        use nn::{FileIdentity, RetainedWeights, Shape, WeightKey, WeightLoader};
        use safetensors::tensor::{Dtype as SafeDtype, TensorView};

        /// The files each published weight was keyed by, by its tensors.
        #[derive(Default)]
        struct KeyedStore(Mutex<BTreeMap<String, Vec<FileIdentity>>>);

        impl RetainedWeights for KeyedStore {
            fn retained(&self, _key: &WeightKey, _shape: &Shape) -> nn::Result<Option<Tensor>> {
                Ok(None)
            }

            fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> nn::Result<Tensor> {
                self.0
                    .lock()
                    .unwrap()
                    .insert(key.tensors.join(","), key.files.clone());
                let values: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .copied()
                    .map(f32::from_le_bytes)
                    .collect();
                Ok(Tensor::from_vec(values, shape.clone(), &Device::Cpu)?)
            }

            fn writable(&self, key: &WeightKey, shape: &Shape) -> nn::Result<Tensor> {
                Ok(Tensor::zeros(shape.clone(), key.dtype, &Device::Cpu)?)
            }
        }

        /// A transformers checkpoint in `directory` of one F32 tensor `name` and `config`.
        fn write(directory: &std::path::Path, name: &str, values: [f32; 2], config: &str) {
            let bytes: Vec<u8> = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect();
            let tensors = BTreeMap::from([(
                name.to_owned(),
                TensorView::new(SafeDtype::F32, vec![2], &bytes).unwrap(),
            )]);
            safetensors::serialize_to_file(&tensors, None, &directory.join("model.safetensors"))
                .unwrap();
            std::fs::write(directory.join("config.json"), config).unwrap();
        }

        let (target, drafter) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        write(
            target.path(),
            "model.norm.weight",
            [1.0, 2.0],
            r#"{"architectures": ["ErgoForCausalLM"]}"#,
        );
        write(
            drafter.path(),
            "layers.0.input_layernorm.weight",
            [3.0, 4.0],
            r#"{"architectures": ["DSparkDraftModel"], "block_size": 8}"#,
        );
        let checkpoint =
            crate::package::open_checkpoint(target.path(), None, Some(drafter.path())).unwrap();

        let store = KeyedStore::default();
        let loader = WeightLoader::new(&checkpoint, &store, None);
        let mut host = TensorHost::new(Files::of(&checkpoint));
        let mut handles = Handles::new();
        // SAFETY: `loader` outlives all calls before `end_lending`.
        unsafe { host.lend_loader(&loader) };
        let mut read = |name: &str| {
            host.checkpoint_tensor(&mut handles, name, (0, Split::WHOLE), DType::F32, ROW_MAJOR)
                .unwrap()
        };
        let drafted = read(&format!("{DRAFTER}.layers.0.input_layernorm.weight"));
        let own = read("model.norm.weight");
        host.end_lending(&mut handles);

        let values = |handle| -> Vec<f32> {
            host.tensor(&handles, handle)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        assert_eq!(values(drafted), [3.0, 4.0]);
        assert_eq!(values(own), [1.0, 2.0]);
        let keys = store.0.lock().unwrap();
        assert_eq!(
            keys["layers.0.input_layernorm.weight"],
            [checkpoint
                .stage(DRAFTER)
                .unwrap()
                .identity("layers.0.input_layernorm.weight")
                .unwrap()
                .clone()]
        );
        assert_ne!(
            keys["layers.0.input_layernorm.weight"],
            keys["model.norm.weight"]
        );

        let config: serde_json::Value = serde_json::from_slice(
            &Files::of(&checkpoint)
                .read(&format!("{DRAFTER}/config.json"))
                .unwrap(),
        )
        .unwrap();
        assert_eq!(config["block_size"], 8);

        let alone = crate::package::open_checkpoint(target.path(), None, None).unwrap();
        let refused = Files::of(&alone)
            .read(&format!("{DRAFTER}/config.json"))
            .unwrap_err();
        assert!(refused.contains("speculative_config.model"), "{refused}");
    }

    /// The base objects of a rank's host over no checkpoint, which a package reaches through
    /// `Objects::dispatch_object` as its calls do.
    fn rank_objects() -> (
        registry::Objects,
        std::sync::Arc<std::sync::Mutex<TensorHost>>,
    ) {
        let (mut objects, host) =
            super::tensor_objects(TensorHost::new(Files::at(PathBuf::from("/nonexistent"))));
        // The calls run in an instance of their own, lent the rank's services when it started.
        let instance = objects.instantiate().unwrap();
        objects.enter(instance);
        (objects, host)
    }

    /// Calls `method` of `interface` on `handle` as a package does: a boundary fault, or the
    /// method's reply (its value, or its refusal's text).
    fn call<T: serde::de::DeserializeOwned>(
        objects: &mut registry::Objects,
        (handle, interface): (registry::Handle, &str),
        method: u32,
        input: &impl serde::Serialize,
    ) -> Result<Result<T, String>, registry::Fault> {
        let input = evoserve::abi::encode(input).unwrap();
        let reply = objects.dispatch_object(handle, interface, method, &input)?;
        Ok(reply
            .map(|bytes| evoserve::abi::decode::<T>(&bytes[1..]).unwrap())
            .map_err(|error| error.to_string()))
    }

    const TENSOR: &str = registry::Objects::TENSOR_INTERFACE;

    /// A view of a tensor as another element type is a view of its source's storage: from a
    /// four-byte buffer broadcast to three rows, a view as `u32` keeps the broadcast stride, so
    /// it reaches the source's four bytes and no byte past them, and it is no more writable and
    /// lives no longer than its source. A layout that groups into no whole wider element is
    /// refused.
    #[test]
    fn a_view_as_another_element_type_reaches_only_the_bytes_of_its_source() {
        let (mut objects, _host) = rank_objects();
        let buffer = ops::meta_at(0x4000, 4usize, DType::U8).unwrap();
        let lent = super::lend_slot(
            objects.handles_mut(),
            super::Slot::Bound(buffer),
            registry::Access::Write,
        );

        let rows: u32 = call(&mut objects, (lent, TENSOR), 17, &(vec![3u64, 4],))
            .unwrap()
            .unwrap();
        let words: u32 = call(
            &mut objects,
            (rows, TENSOR),
            18,
            &(code(DType::U32).unwrap(),),
        )
        .unwrap()
        .unwrap();
        let shape: Vec<u64> = call(&mut objects, (words, TENSOR), 0, &())
            .unwrap()
            .unwrap();
        let strides: Vec<u64> = call(&mut objects, (words, TENSOR), 13, &())
            .unwrap()
            .unwrap();
        assert_eq!((shape, strides), (vec![3, 1], vec![0, 1]));

        let wide: Result<u32, String> = call(
            &mut objects,
            (rows, TENSOR),
            18,
            &(code(DType::I64).unwrap(),),
        )
        .unwrap();
        assert!(wide.is_err(), "{wide:?}");

        objects.end_call();
        let ended: Result<Result<Vec<u64>, String>, _> =
            call(&mut objects, (words, TENSOR), 0, &());
        assert_eq!(ended.unwrap_err(), registry::Fault::Stale(words));
    }

    /// A view names the bytes of its source's storage it reaches, within the bytes its source
    /// names and with no more access: a view of a lent head of a buffer that reaches the rest of
    /// the buffer is refused, and a view of a tensor lent to read only reads.
    #[test]
    fn a_view_outside_its_source_or_writing_what_it_reads_is_refused() {
        let (mut objects, _host) = rank_objects();
        let buffer = ops::meta_at(0x6000, 16usize, DType::U8).unwrap();
        let head = buffer.narrow(0, 0, 4).unwrap();
        let lent = super::lend_slot(
            objects.handles_mut(),
            super::Slot::Bound(head),
            registry::Access::Write,
        );

        let whole = super::derive_slot(
            objects.handles_mut(),
            lent,
            super::Slot::Bound(buffer.clone()),
        );
        assert_eq!(whole, Err(registry::Fault::OutOfRange(lent).to_string()));
        let rows: u32 = call(&mut objects, (lent, TENSOR), 3, &(0u32, 1u64, 2u64))
            .unwrap()
            .unwrap();
        assert!(
            call::<u64>(&mut objects, (rows, TENSOR), 14, &())
                .unwrap()
                .is_ok()
        );

        let read = super::lend_slot(
            objects.handles_mut(),
            super::Slot::Bound(buffer.narrow(0, 8, 8).unwrap()),
            registry::Access::Read,
        );
        let narrowed: u32 = call(&mut objects, (read, TENSOR), 3, &(0u32, 0u64, 4u64))
            .unwrap()
            .unwrap();
        let written: Result<Result<(), String>, _> =
            call(&mut objects, (narrowed, TENSOR), 5, &(rows,));
        assert_eq!(written.unwrap_err(), registry::Fault::ReadOnly(narrowed));
    }

    /// Copying into a declared tensor copies into storage of its own, of its declared shape:
    /// a read-only source stays the only handle of its storage, and a source of another shape is
    /// refused.
    #[test]
    fn a_copy_into_a_declared_tensor_writes_storage_of_its_own_of_the_declared_shape() {
        let context = ops::Context::meta(None);
        context.set_kernels(std::sync::Arc::new(crate::modules::kernels::generation(0)));
        let _context = context.enter();
        let _packages = ops::packages::enter(crate::runner::graphs::tests::packages());

        let (mut objects, host) = rank_objects();
        let source = ops::meta_at(0x5000, 4usize, DType::U8).unwrap();
        let source = super::lend_slot(
            objects.handles_mut(),
            super::Slot::Bound(source),
            registry::Access::Read,
        );
        let u8 = code(DType::U8).unwrap();
        let device = objects.startup("Device").unwrap();
        let declared: u32 = call(&mut objects, (device, "Device"), 0, &(vec![4u64], u8))
            .unwrap()
            .unwrap();

        let copied: Result<(), String> =
            call(&mut objects, (declared, TENSOR), 5, &(source,)).unwrap();
        copied.unwrap();
        let address = |handle| {
            let host = service::lock(&host);
            let tensor = host.tensor(objects.handles(), handle).unwrap().clone();
            ops::operand(&tensor).unwrap().ptr().address()
        };
        assert_ne!(address(declared), address(source));
        let shape: Vec<u64> = call(&mut objects, (declared, TENSOR), 0, &())
            .unwrap()
            .unwrap();
        assert_eq!(shape, [4]);

        // The source is still read-only, through its handle and through none other.
        let refused: Result<Result<(), String>, _> =
            call(&mut objects, (source, TENSOR), 5, &(declared,));
        assert_eq!(refused.unwrap_err(), registry::Fault::ReadOnly(source));

        let short: u32 = call(&mut objects, (device, "Device"), 0, &(vec![2u64], u8))
            .unwrap()
            .unwrap();
        let mismatched: Result<(), String> =
            call(&mut objects, (short, TENSOR), 5, &(source,)).unwrap();
        assert!(mismatched.unwrap_err().contains("copy_from"));
    }

    /// The present half of an appended context names no bytes of the base: written, it writes
    /// nothing, and through it a kernel is lent the context's field with the base's control data
    /// (the rows' tables, lengths and the tokens' slots) read-only.
    #[test]
    fn the_present_half_of_a_context_lends_the_bases_control_data_read_only() {
        let meta = |dims: &[usize], dtype| ops::meta_tensor(dims, dtype).unwrap();
        let rows = 2;
        let batch = nn::TokenBatch {
            token_ids: None,
            token_history: None,
            positions: meta(&[rows], DType::I32),
            seq_lens: meta(&[rows], DType::U32),
            query_offsets: meta(&[rows + 1], DType::U32),
            queries: meta(&[rows], DType::U32),
            logits_rows: meta(&[rows], DType::U32),
            decode: true,
            page_size: 4,
            num_tokens: rows as u32,
            max_kv_len: 4,
            content: None,
            live_tokens: None,
            state_offsets: None,
            state_lens: None,
            state_pages: None,
            checkpoints: None,
            checkpoint_pages: None,
            token_pages: None,
            parents: None,
            draws: None,
            following: None,
            draft: None,
            draft_rows: None,
        };
        // One layer of one head of 8 BF16 elements in blocks of 4 positions, the rows on their
        // slots, each token's slot stated.
        let field = |name: &str| crate::memory::context::StateField {
            name: name.to_owned(),
            dtype: DType::BF16,
            dims: vec![1, 8],
        };
        let keys = crate::memory::context::ContextLayout::appended_planes(
            "kv",
            (0, 0),
            1,
            vec![field("keys"), field("values")],
        );
        let arena = crate::memory::pool::meta_arena(
            &[keys],
            (4, DType::BF16),
            (rows as u32, 1),
            Default::default(),
        )
        .unwrap();
        // The step's rows are the tables' first `rows`: a view, which a meta tensor takes without
        // an execution context.
        let mut blocks = arena.blocks(0).unwrap().part(0..rows, 0..0).unwrap();
        blocks.slots = Some(meta(&[1, rows], DType::U32));

        let (mut objects, host) = rank_objects();
        let present = {
            let mut host = service::lock(&host);
            let marker = TensorHost::present(&ops::meta()).unwrap();
            let present = host.lend(objects.handles_mut(), marker, registry::Access::Write);
            let identity = registry::koid(objects.handles(), present).unwrap();
            let fields = vec!["keys".to_owned(), "values".to_owned()];
            // SAFETY: the batch and the blocks outlive every call below, and the lending ends
            // with the test's objects.
            unsafe {
                host.lend_step(
                    &batch,
                    (vec![(identity, &blocks, fields)], None),
                    (None, Vec::new()),
                    None,
                )
            };
            present
        };
        let shape: Vec<u64> = call(&mut objects, (present, TENSOR), 0, &())
            .unwrap()
            .unwrap();
        assert_eq!(shape, [0]);

        let (lent, _): (Vec<u32>, Vec<u64>) =
            call(&mut objects, (present, TENSOR), 20, &(0u64, "keys"))
                .unwrap()
                .unwrap();
        let [entries, _, _, tables, lengths, _, _, slots, _, writable] = lent[..] else {
            panic!("a field of an appended context is ten tensors, not {lent:?}");
        };
        for control in [tables, lengths, slots, writable] {
            let written: Result<Result<(), String>, _> =
                call(&mut objects, (control, TENSOR), 5, &(entries,));
            assert_eq!(written.unwrap_err(), registry::Fault::ReadOnly(control));
        }
        service::lock(&host).end_lending(objects.handles_mut());
    }

    /// Open-time derived weights computed via `Tensor::new` and kernel launches are retained by
    /// canonical provenance (input weights, dead intermediate temporaries, and kernel sources):
    /// a second open (even with a different toolchain string, as across a sysroot move) maps the
    /// retained tensors with zero recomputation and zero writable tables; changing a packing
    /// kernel's source invalidates the key and recomputes; and multi-output groups (shared scratch)
    /// plus narrowed multi-step writes match `MetaWeights` key-for-key.
    #[test]
    fn derived_open_weights_are_retained_by_provenance_and_reused_across_opens() {
        use std::collections::{BTreeMap, HashMap};
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Mutex};

        use compile::Build;
        use evoserve::abi::Argument;
        use nn::{Checkpoint, RetainedWeights, Shape, WeightKey, WeightLoader};
        use ops::compute::Sources;
        use safetensors::tensor::{Dtype as SafeDtype, TensorView};

        #[derive(Default)]
        struct CacheStore {
            retained: Mutex<HashMap<String, Tensor>>,
            derived_keys: Mutex<Vec<WeightKey>>,
            derive_misses: AtomicUsize,
            writable_calls: AtomicUsize,
        }

        impl RetainedWeights for CacheStore {
            fn retained(&self, key: &WeightKey, _shape: &Shape) -> nn::Result<Option<Tensor>> {
                Ok(self.retained.lock().unwrap().get(&key.to_string()).cloned())
            }

            fn publish(&self, key: &WeightKey, shape: &Shape, _bytes: &[u8]) -> nn::Result<Tensor> {
                let tensor = ops::meta_tensor(shape.clone(), key.dtype)?;
                self.retained
                    .lock()
                    .unwrap()
                    .insert(key.to_string(), tensor.clone());
                Ok(tensor)
            }

            fn writable(&self, key: &WeightKey, shape: &Shape) -> nn::Result<Tensor> {
                self.writable_calls.fetch_add(1, Ordering::Relaxed);
                Ok(ops::meta_tensor(shape.clone(), key.dtype)?)
            }

            fn derive(
                &self,
                outputs: &[(&WeightKey, &Shape)],
                write: &mut dyn FnMut(&[Tensor]) -> nn::Result<()>,
            ) -> nn::Result<Vec<Tensor>> {
                let cache = self.retained.lock().unwrap();
                let mut hits = Vec::with_capacity(outputs.len());
                let mut all_hit = true;
                for (key, _) in outputs {
                    if let Some(tensor) = cache.get(&key.to_string()).cloned() {
                        hits.push(tensor);
                    } else {
                        all_hit = false;
                        break;
                    }
                }
                if all_hit {
                    return Ok(hits);
                }
                drop(cache);

                self.derive_misses.fetch_add(1, Ordering::Relaxed);
                let mut fresh = Vec::with_capacity(outputs.len());
                for (key, shape) in outputs {
                    fresh.push(ops::meta_tensor((*shape).clone(), key.dtype)?);
                }
                write(&fresh)?;

                let mut cache = self.retained.lock().unwrap();
                let mut recorded = self.derived_keys.lock().unwrap();
                for ((key, _), tensor) in outputs.iter().zip(&fresh) {
                    cache.insert(key.to_string(), tensor.clone());
                    recorded.push((*key).clone());
                }
                Ok(fresh)
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let w_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tensors = BTreeMap::from([(
            "layer.weight".to_owned(),
            TensorView::new(SafeDtype::F32, vec![2, 2], &w_bytes).unwrap(),
        )]);
        safetensors::serialize_to_file(&tensors, None, &dir.path().join("model.safetensors"))
            .unwrap();
        let checkpoint = Checkpoint::open(dir.path()).unwrap();

        let run_open = |store: &dyn RetainedWeights, toolchain: &str, pack_src: &str| {
            let build = Build::new(toolchain, "sm_100a", "NVIDIA GB200");
            let sources = Sources::of([
                ("test-pkg", "pack.cu", pack_src),
                ("test-pkg", "tmp.cu", "extern \"C\" void tmp() {}"),
            ]);
            let ctx = ops::Context::meta(None);
            ctx.set_kernels(Arc::new(
                ops::Generation::new(1)
                    .with_build(Arc::new(build))
                    .with_sources(Arc::new(sources)),
            ));
            ctx.record_launches();
            let _guard = ctx.enter();

            let loader = WeightLoader::new(&checkpoint, store, None);
            let (mut objects, host) =
                super::tensor_objects(TensorHost::new(Files::at(dir.path().to_path_buf())));
            let instance = objects.instantiate().unwrap();
            objects.enter(instance);
            let device = objects.startup("Device").unwrap();

            // SAFETY: `loader` outlives all calls before `end_lending`.
            unsafe { service::lock(&host).lend_loader(&loader) };
            let weight = service::lock(&host)
                .checkpoint_tensor(
                    objects.handles_mut(),
                    "layer.weight",
                    (0, Split::WHOLE),
                    DType::F32,
                    ROW_MAJOR,
                )
                .unwrap();

            const TMP_FILES: &[evoserve::compute::File] = &[evoserve::compute::File {
                path: "tmp.cu",
                package: "test-pkg",
                file: "tmp.cu",
            }];
            const PACK_FILES: &[evoserve::compute::File] = &[evoserve::compute::File {
                path: "pack.cu",
                package: "test-pkg",
                file: "pack.cu",
            }];
            let compile_src = |objects: &mut registry::Objects,
                               files: &'static [evoserve::compute::File]|
             -> u32 {
                let payload = evoserve::abi::encode(&(
                    evoserve::compute::Source::Cuda {
                        files,
                        module: "build",
                    },
                    Vec::<(&str, evoserve::compute::Value)>::new(),
                ))
                .unwrap();
                call::<u32>(objects, (device, "Device"), 3, &(payload,))
                    .unwrap()
                    .unwrap()
            };
            ops::begin_call("test_pack").unwrap();
            let m_tmp = compile_src(&mut objects, TMP_FILES);
            let m_pack = compile_src(&mut objects, PACK_FILES);
            let f32_code = code(DType::F32).unwrap();

            // Dead temporary (`DynamicScale` pattern) consumed by `single_out`.
            let tmp: u32 = call(&mut objects, (device, "Device"), 0, &(vec![1u64], f32_code))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_tmp, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![Argument::Read(weight), Argument::Write(tmp)],
                ),
            )
            .unwrap()
            .unwrap();
            let single_out: u32 =
                call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                    .unwrap()
                    .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Read(tmp),
                        Argument::Write(single_out),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            // Drop the dead temporary before `Model::open` finishes.
            let _: () = call(&mut objects, (tmp, TENSOR), 4, &()).unwrap().unwrap();

            // Multi-output group (`PackExperts` pattern: `b` written by both launches).
            let a: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let b: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let c: u32 = call(&mut objects, (device, "Device"), 1, &(vec![4u64], f32_code))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(c),
                        Argument::Write(b),
                        Argument::Integer(1),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(a),
                        Argument::Write(b),
                        Argument::Integer(2),
                    ],
                ),
            )
            .unwrap()
            .unwrap();

            // Narrowed multi-step write (`padded` pattern).
            let padded: u32 = call(
                &mut objects,
                (device, "Device"),
                1,
                &(vec![4u64, 2], f32_code),
            )
            .unwrap()
            .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![Argument::Write(padded), Argument::Integer(3)],
                ),
            )
            .unwrap()
            .unwrap();
            let top: u32 = call(&mut objects, (padded, TENSOR), 3, &(0u32, 0u64, 2u64))
                .unwrap()
                .unwrap();
            let _: () = call(
                &mut objects,
                (m_pack, "Module"),
                0,
                &(
                    [1u64, 1, 1],
                    vec![
                        Argument::Read(weight),
                        Argument::Write(top),
                        Argument::Integer(4),
                    ],
                ),
            )
            .unwrap()
            .unwrap();
            let _: () = call(&mut objects, (top, TENSOR), 4, &()).unwrap().unwrap();
            ops::end_call("test_pack", ops::PACKAGE).unwrap();

            service::lock(&host).finalize_open().unwrap();
            let open_launches = ctx.take_launches();
            service::lock(&host).end_lending(objects.handles_mut());

            let host_guard = service::lock(&host);
            let out_tensors = [single_out, a, b, c, padded]
                .map(|h| host_guard.tensor(objects.handles(), h).unwrap().clone());
            (out_tensors, open_launches)
        };

        let store = CacheStore::default();
        // 1. Cold open: 3 derived groups (`single_out`, `{a,b,c}`, `padded`), 0 writable tables.
        let (first, launches_1) = run_open(&store, "tc-sysroot-1", "void pack_v1() {}");
        assert_eq!(launches_1.len(), 1, "meta open must record open_keys call");
        let keys_1: crate::modules::kernels::Keys = launches_1
            .into_iter()
            .map(|(op, key, ..)| (op, key))
            .collect();
        let modules_1 = crate::modules::kernels::module_keys(&keys_1).unwrap();
        assert_eq!(
            modules_1.len(),
            2,
            "meta open must record both tmp.cu and pack.cu module keys"
        );
        assert_eq!(store.writable_calls.load(Ordering::Relaxed), 0);
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 3);

        // 2. Warm open under a different toolchain string (moved sysroot): 100% cache hit.
        let (second, _) = run_open(&store, "tc-sysroot-2", "void pack_v1() {}");
        assert_eq!(store.writable_calls.load(Ordering::Relaxed), 0);
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 3);
        for (one, two) in first.iter().zip(&second) {
            assert!(
                one.same_storage(two),
                "warm open must reuse retained storage"
            );
        }

        // 3. `MetaWeights` produces identical keys with `writable = false` for every derived output.
        let meta = crate::memory::reload::MetaWeights::new();
        let _ = run_open(&meta, "tc-sysroot-2", "void pack_v1() {}");
        let meta_loads = meta.into_loads();
        let meta_derived: Vec<WeightKey> = meta_loads
            .iter()
            .filter(|(k, writable, _)| {
                assert!(!writable, "derived outputs must not be marked writable");
                k.provenance.is_some()
            })
            .map(|(k, _, _)| k.clone())
            .collect();
        assert_eq!(meta_derived, *store.derived_keys.lock().unwrap());

        // 4. Editing the packing kernel source invalidates all 3 derived groups cleanly.
        let (third, _) = run_open(&store, "tc-sysroot-2", "void pack_v2() {}");
        assert_eq!(store.derive_misses.load(Ordering::Relaxed), 6);
        for (one, three) in first.iter().zip(&third) {
            assert!(
                !one.same_storage(three),
                "changed kernel source must invalidate retained derived weights"
            );
        }
    }

    #[test]
    fn with_reference_clears_every_lent_pointer_including_sampling() {
        let host = std::sync::Arc::new(std::sync::Mutex::new(TensorHost::new(Files::at(
            std::path::PathBuf::new(),
        ))));
        let step = super::LentStep {
            batch: Some(std::ptr::dangling()),
            pages: Vec::new(),
            exchange: Some(std::ptr::dangling()),
            state: Some(std::ptr::dangling()),
            overwritten: Vec::new(),
            sampling: Some(std::ptr::dangling()),
        };

        let result: Result<(), &str> = TensorHost::with_reference(&host, &step, &[], || {
            let guard = service::lock(&host);
            assert!(guard.batch.is_some());
            assert!(guard.exchange.is_some());
            assert!(guard.state.is_some());
            assert!(guard.sampling.is_some());
            Err("simulated early error")
        });
        assert_eq!(result, Err("simulated early error"));

        let guard = service::lock(&host);
        assert!(guard.batch.is_none());
        assert!(guard.exchange.is_none());
        assert!(guard.state.is_none());
        assert!(
            guard.sampling.is_none(),
            "end_reference must clear sampling pointer"
        );
    }
}
