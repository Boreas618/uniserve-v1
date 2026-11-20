//! The base's side of a model package's instance on a rank: tensors, the base's kernels over
//! the tensor library, and what a call lends.
//!
//! Two embedders respond to a model's instance:
//!
//! - [`TensorHost`] serves it on a rank: a handle names a tensor of the tensor library, and each
//!   of the base's kernels is the `nn::functional` operation today's models launch, so a
//!   forward in the module launches what the same forward written natively launches.
//! - [`ShapeHost`] runs it once over extents alone, before anything is allocated: what the
//!   model's forward states of the keys and values it writes, its hidden width, its element
//!   type and its vocabulary.

mod files;
mod launch;
mod operators;
mod shape;
mod weights;

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::{Arc, Weak};

use nn::family::ExpertOrder;
use nn::functional::{Activation, StateAxes};
use nn::quantization::{Declaration, Nvfp4Stack, WeightOnlyStack};
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use registry::{Access, Argument, Handle, Handles, ObjectEntry, Objects};
use tensor::{DType, Shape, Tensor};
use uniserve::abi;
use uniserve::mesh::{Axis, DeviceMesh, Split};

use crate::memory::cache::Blocks;
use crate::runner::model::StateViews;

pub(crate) use files::Files;
pub(crate) use shape::ShapeHost;
use weights::FusedTables;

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
pub(super) fn take_slot(handles: &mut Handles<ObjectEntry>, handle: Handle) -> Result<Slot, String> {
    handles
        .take(handle, Objects::TENSOR_INTERFACE)
        .map_err(|fault| fault.to_string())?
        .into_payload::<Slot>()
        .ok_or_else(|| format!("no tensor is named {handle}"))
}

/// A serving model instance that an update's prepared model runs its compared reference kernels
/// in (`specs/design.md` §5.4).
pub(crate) trait Replaced: Send + Sync {
    /// Whether the replaced model's module registers a kernel covering `key`.
    fn has_reference(&self, key: &str) -> bool;

    /// Runs the kernel `key` registered by the replaced model's module over `arguments`, lending
    /// tensor slots from `tensors` and advancing `launched`; returns `false` when no covering
    /// kernel is registered so the caller falls back to the base kernel.
    fn launch_reference(
        &self,
        key: &str,
        arguments: &[Argument],
        tensors: &mut Handles<ObjectEntry>,
        launched: &mut u64,
    ) -> Result<bool, String>;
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

/// What a handle of a [`TensorHost`] names: a tensor, or a temporary the package declared whose
/// storage its first writer makes.
#[derive(Clone, Debug)]
pub(super) enum Slot {
    Declared {
        shape: Vec<usize>,
        dtype: DType,
    },
    Bound(Tensor),
    /// A checkpoint tensor a package read and the `load` operator has not yet brought onto the
    /// device, its extents and element type as the checkpoint stores them: the base's `load`
    /// kernel brings it as stored, and a cast of it reads it converted, so a representation a
    /// package's `load` kernel chooses is the only one on the device.
    Stored {
        shape: Vec<usize>,
        dtype: DType,
        read: StoredRead,
    },
    /// A projection's weight its component's representation encodes (a calibrated export's
    /// packed weight, or one the deployment's precision converts at load), read by the base as
    /// the projection it is: its product, bias included, is the base's ([`Projection`]).
    Projection(Projection),
}

/// What a package's read of a checkpoint tensor names ([`Slot::Stored`]).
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
    /// The name `open` keeps the read under ([`opened_key`], [`selected_key`]), read in
    /// `pinned` when that states a type.
    pub(super) fn key(&self, pinned: Option<DType>) -> String {
        let key = match self {
            Self::Whole(name) => name.clone(),
            Self::Shard(name, axis, split) => opened_key(name, *axis, *split),
            Self::Select(parts) => selected_key(parts),
        };
        match pinned {
            Some(dtype) => format!("{key} as {dtype:?}"),
            None => key,
        }
    }
}

/// A projection the base loaded for a package's read of its weight, in the representation its
/// component declares (`nn::modules::Linear`), with the extents `[outputs, inputs]` of this
/// rank's share and the element type of the rows it reads and writes, which a package sees as
/// the weight's.
#[derive(Clone)]
pub(super) struct Projection {
    pub(super) linear: Arc<nn::modules::Linear>,
    pub(super) shape: Vec<usize>,
    pub(super) dtype: DType,
    /// The weight's name and the share of it the read took, which a load in another element
    /// type reads again.
    pub(super) name: String,
    pub(super) share: Share,
}

/// The share of a projection's weight a rank's read takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Share {
    /// The whole matrix.
    Whole,
    /// The output channels `first..first + count`, one block of a split of them: a read that
    /// selects one run of the rows.
    Rows { first: usize, count: usize },
    /// A tensor split's share of the matrix's axis `axis`: of its output channels (axis 0), a
    /// column-parallel projection's, or of its contraction (axis 1), a row-parallel one's,
    /// whose product is the share's partial sum the package reduces.
    Split { axis: u32, split: Split },
}

impl std::fmt::Debug for Projection {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Projection")
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .finish_non_exhaustive()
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

/// Prepared handle tuple `(inputs, contexts, requests)` for one video pipeline function call.
pub(crate) type VideoCallInputs = (
    [u32; 5],
    Vec<(String, u32, u32)>,
    Vec<uniserve::request::Request>,
);

/// The runner's selection of each row's token from its logits, which the base's `sample`
/// kernel is.
pub(crate) type Select<'a> = dyn FnMut(&Tensor) -> nn::Result<Tensor> + 'a;

/// The method of the `Kernel` interface that launches a kernel of a module on an argument list
/// (`uniserve::ops::Op::from_arguments`).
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

/// The base's side of a model's instance on a rank.
pub(crate) struct TensorHost {
    /// The checkpoint's files a model reads.
    files: Files,
    /// The weights a model's `open` reads, lent for that call alone
    /// ([`TensorHost::lend_loader`]).
    loader: Option<*const WeightLoader<'static>>,
    /// What every `open` read through the loader, by name: the checkpoint's tensors and the
    /// constants it made. They are the base's (`specs/design.md` §5.1): a model opened again in
    /// a new instance of its module, after a trap ended the one before, maps the same device
    /// memory and reads nothing again ([`TensorHost::reopened`]).
    opened: HashMap<String, Tensor>,
    /// The packed expert stacks `open` read, by name, which a model opened again binds as well.
    opened_stacks: HashMap<String, Nvfp4Stack>,
    /// The weight-only expert stacks `open` read, by name, which a model opened again binds as
    /// well.
    opened_weight_only: HashMap<String, WeightOnlyStack>,
    /// Whether the checkpoint holds each name an `open` asked of ([`Host::checkpoint_holds`]),
    /// which a model opened again is answered the same from.
    holds: HashMap<String, bool>,
    /// The extents and element type of each read an `open` made, by the name it keeps the read
    /// under ([`StoredRead::key`]): what a model opened again reads of them before it brings
    /// them onto the device.
    extents: HashMap<String, (Vec<usize>, DType)>,
    /// The projections whose weights their representation encodes, read as the shared library's
    /// projections of their scheme ([`TensorHost::projection`]), by the key the read named them
    /// by: a model opened again binds them as well.
    opened_projections: HashMap<String, Projection>,
    /// The packed expert stacks the package holds, by the handle of the stack's values: the
    /// grouped products over such a handle run the stack's packed kernels.
    packed: HashMap<u32, Nvfp4Stack>,
    /// The weight-only expert stacks the package holds, by the handle of the stack's values:
    /// the grouped products over such a handle decode the stack.
    weight_only: HashMap<u32, WeightOnlyStack>,
    /// The tables the expert exchange's one launch reads beside packed stacks laid out for it,
    /// by the handle of the stacked first projection's values.
    fused: HashMap<u32, FusedTables>,
    /// How each component of a pipeline reads its weights, by its name
    /// ([`TensorHost::declaring`]); a component it names not reads them as the loader does.
    declarations: BTreeMap<String, Declaration>,
    /// Whether the call in progress is the model's `open`, in which the model's tensors are
    /// made: a computation there is one the load does once, never a launch.
    opening: bool,
    /// The checkpoint tensor each handle of the `open` in progress names, by handle: the
    /// tensor read, and a view or a load of it. A cast of one is a conversion at load.
    read: HashMap<u32, String>,
    /// The tensors the `open` in progress made: host values it moved to the device, each
    /// published as a constant, and tables it reserved, each writable. Each is named by its
    /// place in that order, which an `open` again repeats.
    made: usize,
    /// The base's kernels the call in progress launched: whether a forward that trapped left
    /// work on the stream.
    launched: u64,
    /// The batch's index columns, the appended context of keys and values its layers write and
    /// the runner's selection, lent for one forward alone ([`TensorHost::lend_step`]). The
    /// context is the one whose present half the package passes as the handle beside it.
    batch: Option<*const TokenBatch>,
    pages: Option<(u32, *const Blocks)>,
    select: Option<*mut Select<'static>>,
    /// The records of the requests of the call in progress, by their place in its batch
    /// ([`TensorHost::lend_requests`]).
    requests: Vec<Record>,
    /// The buffers of the overwritten contexts, lent for one forward alone, and how each
    /// context lies in them ([`TensorHost::lend_step`]).
    state: Option<*const StateViews>,
    overwritten: Vec<Overwritten>,
    /// The handles of compiled kernel modules stored in `Handles` under `"Module"`, keyed by the
    /// module's identity key so repeated requests reuse one handle.
    module_handles: HashMap<String, Handle>,
    /// The tensors a compared call writes, held while the candidate writes their shadow outputs
    /// through the same handles (`Host::lend`).
    lent: Vec<(u32, Tensor)>,
    /// The state blocks a compared call's candidate reads through a context's field, as they
    /// were before it ran ([`Host::context_field`]): each field's view, its blocks and their
    /// snapshot, written back before the reference runs, so both sides advance the same states.
    saved: Vec<(Tensor, Vec<i64>, Tensor)>,
    /// The index-key planes lent through `index_keys` for the forward in progress: each handle
    /// maps to `(slot_mapping, ratio)` so a compared call that writes one of these planes in
    /// place snapshots and compares only the batch's written slots rather than copying the full
    /// KV pool plane into the shadow region.
    index_planes: HashMap<u32, (Tensor, usize)>,
    /// Active index-key plane snapshots kept for the compared call in progress.
    saved_planes: Vec<PlaneSnapshot>,
    /// The instance of the model this host's model is prepared to replace, while an update
    /// prepares it ([`super::replaces`]): a compared call's reference is that instance's kernel
    /// where its module registers one covering the call (`Host::compare`).
    replaced: Option<Weak<dyn Replaced>>,
    /// The present half of the context of rows lent to the call in progress, and the tensor a
    /// copy kept in it ([`TensorHost::lend_rows`]).
    rows: Option<(u32, Option<u32>)>,
    /// The functions a probed copy of the module brackets, by the number its calls report
    /// (`registry::Module::probed`), and the ranges entered and not yet exited, innermost last.
    bracketed: Vec<String>,
    entered: Vec<(u32, ops::profiler::Range)>,
    /// The rank's place in the mesh its model was opened at: its window of a routed block's
    /// experts is the expert axis's share of them.
    mesh: DeviceMesh,
    /// The experts each routed block's slots hold, in slot order, by the block's name: the
    /// deployment's order (`moe_config.expert_order`); a block it does not name keeps the
    /// checkpoint's order.
    order: ExpertOrder,
    /// The expert group's exchange, lent for one forward alone to a model whose routed experts
    /// are split over ranks that each hold a batch of their own ([`TensorHost::lend_step`]).
    exchange: Option<*const ExpertExchange>,
    /// The mesh axes of the forward in progress, in the order its execution context states
    /// their groups (`ops::Context::set_axes`): a collective along an axis runs over the
    /// context's group at that axis's position ([`TensorHost::set_axes`]). None states a
    /// forward of one group, a text runner's, which carries a collective along any axis its
    /// mesh splits.
    axes: Option<Vec<Axis>>,
    /// The rank's place in the group of each pipeline component's block, by the component's
    /// directory ([`TensorHost::components`]).
    components: Option<BTreeMap<String, DeviceMesh>>,
}

/// One routed layer whose experts an expert group exchanges, as the model's forward computes it:
/// its two stacks, each the name `open` read it under ([`opened_key`]) and the extents the
/// forward views it at, the router's experts and the gated product's activation. What a rank
/// with no tokens of its own computes of the layer in a step of the group
/// ([`TensorHost::join`]).
pub(crate) type ExchangedLayer = ((String, Vec<usize>), (String, Vec<usize>), usize, u64);

/// The name `open` keeps a checkpoint tensor's read under: the tensor's name for a whole read,
/// with the axis and the share for a part of it.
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

/// The keys each attention layer writes into a context, by the context's name and the layer's
/// index in it: `[tokens, kv_heads, head_dim]` and their element type.
/// What every `open` of a host read, for a host a model is opened again in: the tensors, the
/// packed and weight-only expert stacks and the projections the base loaded for encoded
/// weights, by name, and what it asked of the checkpoint's names.
#[derive(Default)]
pub(super) struct Read {
    pub(super) tensors: HashMap<String, Tensor>,
    pub(super) stacks: HashMap<String, Nvfp4Stack>,
    pub(super) weight_only: HashMap<String, WeightOnlyStack>,
    pub(super) projections: HashMap<String, Projection>,
    pub(super) holds: HashMap<String, bool>,
    pub(super) extents: HashMap<String, (Vec<usize>, DType)>,
}

/// A routed block's expert stacks as the base holds them.
pub(super) enum ExpertStacks {
    /// `[held, 2 · intermediate, hidden]` and `[held, hidden, intermediate]`.
    Dense(Tensor, Tensor),
    /// The calibrated NVFP4 stacks in the routed products' arrangement, and in the expert
    /// exchange's one launch's arrangement with its three `[held]` FP32 tables
    /// ([`FusedTables`]) when the rank's mesh exchanges the block's routes.
    Packed(Box<Nvfp4Stack>, Box<Nvfp4Stack>, Option<FusedTables>),
    /// Weight-only stacks in the checkpoint's own encoding, which the grouped products decode.
    WeightOnly(Box<WeightOnlyStack>, Box<WeightOnlyStack>),
}

/// joined step finds the stack by.
pub(super) fn stack_key(list: &str, stack: &str, window: &[u32], columns: &Range<u32>) -> String {
    format!("{list}.{stack}/{window:?}/{columns:?}")
}

/// A tensor over extents alone: its extents and element type.
pub(super) type Shaped = (Vec<usize>, DType);

pub(crate) type Keys = BTreeMap<String, BTreeMap<usize, (Vec<usize>, DType)>>;

/// Where one overwritten context lies in the buffers a forward is lent: the handle of the half
/// the package writes it through, the first of the buffers' layers that are its own, and the
/// names of each layer's fields in their order.
#[derive(Clone, Debug)]
pub(crate) struct Overwritten {
    pub(crate) present: u32,
    pub(crate) first: usize,
    pub(crate) fields: Vec<&'static str>,
    /// The elements one request's state of each field holds, in the fields' order.
    pub(crate) elements: Vec<usize>,
}

/// The field a convolution's window is kept in, and the field a delta rule's matrices are.
pub(crate) const WINDOW: &str = "conv";
pub(crate) const MATRICES: &str = "recurrent";
/// The fields a ring of raw index keys is kept in: the keys and their rotary coordinates.
pub(super) const RING_KEYS: &str = "index_ring";
pub(super) const RING_POSITIONS: &str = "index_ring_positions";

/// The I32 lanes a ring's coordinate row of `axes` rotary axes takes: the axes padded to a power
/// of two, so a frame of the pool holds whole rows.
pub(super) fn ring_lanes(axes: usize) -> usize {
    axes.max(1).next_power_of_two()
}

/// The order of a delta rule's matrix axes a call states ([`uniserve::ops::axes`]).
pub(super) fn state_axes(code: u64) -> Result<StateAxes, String> {
    match code as usize {
        uniserve::ops::axes::KEY_VALUE => Ok(StateAxes::KeyValue),
        uniserve::ops::axes::VALUE_KEY => Ok(StateAxes::ValueKey),
        other => Err(format!("no order of a matrix's axes has the code {other}")),
    }
}

/// The activation an `act_and_mul` or a `gather_gemm` names ([`uniserve::ops::activation`]).
pub(super) fn activation(code: u64) -> Result<Activation, String> {
    use uniserve::ops::activation::{GELU, GELU_TANH, SIGMOID, SILU};

    match code as usize {
        SILU => Ok(Activation::Silu),
        GELU => Ok(Activation::Gelu),
        GELU_TANH => Ok(Activation::GeluTanh),
        SIGMOID => Ok(Activation::Sigmoid),
        other => Err(format!("no activation has the code {other}")),
    }
}

/// The name of the constant that maps each of `experts` experts to the slot it is held in, in
/// the checkpoint's order.
pub(super) fn expert_slots(experts: usize) -> String {
    format!("expert_slots/{experts}")
}

/// The name of the constant that maps each expert of the routed block `block` to the slot the
/// deployment's order holds it in.
pub(super) fn ordered_slots(block: &str) -> String {
    format!("expert_slots/{block}")
}

/// What a package reads of a request's record: the fields the base resolved from what its
/// client sent ([`uniserve::request::Request::extra`]), and the tokens its function computed and
/// the ones that wait.
#[derive(Clone, Debug, Default)]
pub(super) struct Record {
    pub(crate) extra: HashMap<String, String>,
    pub(crate) generated: u64,
    pub(crate) pending: u64,
    pub(crate) prompt: u64,
}

/// The fields of a request record a package reads by number (`uniserve::base::RequestField`).
const GENERATED: u32 = 3;
const PENDING: u32 = 4;
const PROMPT: u32 = 5;

/// The field `field` of `record`, as a package reads it; zero for a field the record does not
/// hold, or for no record.
pub(super) fn record_field(record: Option<&Record>, field: u32) -> u64 {
    match field {
        GENERATED => record.map_or(0, |record| record.generated),
        PENDING => record.map_or(0, |record| record.pending),
        PROMPT => record.map_or(0, |record| record.prompt),
        _ => 0,
    }
}

// SAFETY: the raw pointers are set only for the duration of one call made on the thread that
// lent them (`lend_loader`, `lend_step`) and cleared when it returns (`end_lending`); between
// calls the host holds tensors alone, which are `Send`.
unsafe impl Send for TensorHost {}

impl TensorHost {
    /// The host of a model opened from the checkpoint whose files are `files`.
    pub(crate) fn new(files: Files) -> Self {
        Self {
            files,
            loader: None,
            opened: HashMap::new(),
            opened_stacks: HashMap::new(),
            opened_weight_only: HashMap::new(),
            holds: HashMap::new(),
            extents: HashMap::new(),
            opened_projections: HashMap::new(),
            packed: HashMap::new(),
            weight_only: HashMap::new(),
            fused: HashMap::new(),
            declarations: BTreeMap::new(),
            opening: false,
            read: HashMap::new(),
            made: 0,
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

    /// Binds the rank's place in each pipeline component's group.
    pub(crate) fn components(mut self, components: BTreeMap<String, DeviceMesh>) -> Self {
        self.components = Some(components);
        self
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

    /// This host for a model opened at `mesh`, its routed blocks' experts held in `order`.
    pub(crate) fn placed(mut self, mesh: DeviceMesh, order: ExpertOrder) -> Self {
        self.mesh = mesh;
        self.order = order;
        self
    }

    /// This host for an instance of a probed copy of the module that brackets `functions`, in
    /// the order the copy numbers them.
    pub(crate) fn bracketing(mut self, functions: Vec<String>) -> Self {
        self.bracketed = functions;
        self
    }

    /// The host of a model opened again from the checkpoint of `files`, in a new instance of its
    /// module: it holds what the earlier host's `open` read (`opened`), so the new `open` needs
    /// no loader and binds the same device memory.
    pub(super) fn reopened(files: Files, read: Read) -> Self {
        Self {
            opened: read.tensors,
            opened_stacks: read.stacks,
            opened_weight_only: read.weight_only,
            holds: read.holds,
            extents: read.extents,
            opened_projections: read.projections,
            opening: true,
            ..Self::new(files)
        }
    }

    /// What every `open` of this host read through the loader, by name, for the host a model is
    /// opened again in.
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

    /// projection ([`Slot::Projection`]).
    pub(crate) fn declaring(mut self, declarations: BTreeMap<String, Declaration>) -> Self {
        self.declarations = declarations;
        self
    }

    /// Whether `tensor` is a read of the checkpoint `load` has not brought onto the device.
    pub(super) fn is_stored(&self, handles: &Handles<ObjectEntry>, tensor: u32) -> bool {
        matches!(slot_ref(handles, tensor), Some(Slot::Stored { .. }))
    }

    pub(super) fn read_name(&self, tensor: u32) -> Option<&String> {
        self.read.get(&tensor)
    }

    /// Whether the call in progress is the model's `open`.
    pub(super) fn opening(&self) -> bool {
        self.opening
    }

    /// Lends `batch`, the appended context `pages` of keys and values, whose present half the
    /// package passes as the handle `present`, the expert group's `exchange` of a model whose
    /// experts it exchanges, the buffers `state` of the overwritten contexts that lie in them as
    /// `overwritten` states, and `select` to the forward the caller makes next, until
    /// [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// The four outlive every call into the instance before `end_lending`, and nothing else
    /// borrows `select` meanwhile.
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
        // SAFETY: the lifetime is erased for the duration the caller guarantees.
        self.select = Some(unsafe {
            std::mem::transmute::<*mut Select<'_>, *mut Select<'static>>(std::ptr::from_mut(select))
        });
    }

    /// Ends what [`TensorHost::lend_loader`], [`TensorHost::lend_step`] and
    /// [`TensorHost::lend_requests`] lent, and every handle lent for the call that returned.
    pub(crate) fn end_lending(&mut self, handles: &mut Handles<ObjectEntry>) {
        self.loader = None;
        self.opening = false;
        self.read.clear();
        self.made = 0;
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
        // SAFETY: set by `lend_loader` for the duration of the call in progress.
        self.loader
            .map(|loader| unsafe { &*loader })
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    /// The batch lent to the forward in progress.
    pub(super) fn step(&self) -> Result<&TokenBatch, String> {
        match self.batch {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            Some(batch) => Ok(unsafe { &*batch }),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    /// The batch and the appended context whose present half the package passed as `present`,
    /// lent to the forward in progress.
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

    /// The expert group's exchange lent to the forward in progress.
    pub(super) fn exchange(&self) -> Result<&ExpertExchange, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        self.exchange
            .map(|exchange| unsafe { &*exchange })
            .ok_or_else(|| {
                "a forward that exchanges its routes is lent no expert exchange".to_owned()
            })
    }

    /// Lends the present half `present` of a context of rows to the call in progress, until
    /// [`TensorHost::end_lending`]: a copy into it keeps the rows the next draft reads.
    pub(crate) fn lend_rows(&mut self, present: Option<u32>) {
        self.rows = present.map(|present| (present, None));
    }

    /// What a copy kept in the context of rows during the call in progress.
    pub(crate) fn kept_rows(&self) -> Option<u32> {
        self.rows.and_then(|(_, kept)| kept)
    }

    /// The batch lent to the forward in progress and the view of field `field` of layer `layer`
    /// of the overwritten context the package writes through `present`: the field's frames of
    /// the cache's pool, in which the batch's state columns name each row's blocks.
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

    /// The runner's selection lent to the forward in progress.
    pub(super) fn select(&mut self) -> Result<&mut Select<'static>, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress, and borrowed
        // by nothing else meanwhile.
        self.select
            .map(|select| unsafe { &mut *select })
            .ok_or_else(|| "no selection is lent outside a forward".to_owned())
    }

    /// The tensor `handle` names, bound.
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
                "tensor {handle} is a projection's encoded weight, which only its product reads"
            )),
            Some(Slot::Stored { .. }) => Err(format!(
                "tensor {handle} is a read of the checkpoint, which `load` brings onto the device"
            )),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

    /// The tensor a kernel writes at `handle`: a tensor the package declared takes its storage
    /// when a kernel writes it first.
    pub(super) fn storage(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = slot_ref(handles, handle) {
            let (shape, dtype) = (shape.clone(), *dtype);
            let made = ops::empty(Shape::from(shape), dtype)
                .map_err(|error| error.to_string())?;
            self.bind(handles, handle, made)?;
        }
        self.tensor(handles, handle).cloned()
    }

    /// The declared or bound element type of `handle`, when known.
    pub(super) fn slot_dtype(&self, handles: &Handles<ObjectEntry>, handle: u32) -> Option<DType> {
        match slot_ref(handles, handle) {
            Some(Slot::Declared { dtype, .. }) => Some(*dtype),
            Some(Slot::Bound(tensor)) => Some(tensor.dtype()),
            _ => None,
        }
    }

    /// Binds what a kernel computed to the writable tensor `handle` the package passed for it.
    pub(super) fn bind(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
        tensor: Tensor,
    ) -> Result<(), String> {
        rebind_slot(handles, handle, Slot::Bound(tensor))
    }

    /// The tensors of `written` a compared call's sides write as its outputs: every one but the
    /// present half of an overwritten context, whose states a kernel advances in place through
    /// the context's field and which the comparison keeps and restores by block instead.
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

    /// Lends `tensor` for the call in progress with `access`.
    pub(crate) fn lend(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        tensor: Tensor,
        access: Access,
    ) -> u32 {
        lend_slot(handles, Slot::Bound(tensor), access)
    }

    /// Takes the tensor `handle` names out of the package's hold.
    pub(crate) fn take(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        handle: u32,
    ) -> Result<Tensor, String> {
        match take_slot(handles, handle)? {
            Slot::Bound(tensor) => Ok(tensor),
            Slot::Declared { .. } => Err(format!("output {handle} was never written")),
            Slot::Projection(_) => Err(format!("output {handle} is a projection")),
            Slot::Stored { .. } => Err(format!("output {handle} was never brought")),
        }
    }

    /// Binds the serving model instance that this host compares replaced kernels against, or
    /// clears it when `serving` is `None`.
    pub(crate) fn replace(&mut self, serving: Option<&Arc<dyn Replaced>>) {
        self.replaced = serving.map(Arc::downgrade);
    }

    /// Creates a reopened host from this trapped host's cached weights and replacement target.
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

    /// Whether the call in progress launched any kernel on the device stream.
    pub(crate) fn launched_count(&self) -> u64 {
        self.launched
    }

    /// Resets launch accounting and lends hidden states (read-only) for one `compute_logits` call.
    pub(crate) fn prepare_logits(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        hidden: &Tensor,
    ) -> u32 {
        self.launched = 0;
        self.lend(handles, hidden.clone(), Access::Read)
    }

    /// Resets launch accounting and lends image pixels (read-only), output buffer (writable),
    /// and grid metadata for one image `encode` call.
    pub(crate) fn prepare_encode(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        backings: &[(String, crate::memory::context::Backing)],
        grid: [u32; 3],
        pixels: &Tensor,
        out: &Tensor,
    ) -> (Vec<(String, u32, u32)>, [uniserve::request::Request; 1]) {
        self.launched = 0;
        let contexts = backings
            .iter()
            .map(|(name, backing)| match backing {
                crate::memory::context::Backing::Content => (
                    name.clone(),
                    self.lend(handles, pixels.clone(), Access::Read),
                    self.lend(handles, out.clone(), Access::Write),
                ),
                _ => (name.clone(), 0, 0),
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

    /// Lends tensor arguments from `caller` into `callee` for a replaced-module reference call.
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

    /// Returns written tensor slots from a replaced-module reference call back to `caller`, and
    /// releases any tensors the reference kernel unexpectedly allocated.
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

    /// Configures collective axes and lends inputs (read-only), named contexts (`past` read-only,
    /// `present` writable), and optional request fields for one video pipeline function call.
    pub(crate) fn prepare_video_call(
        &mut self,
        handles: &mut Handles<ObjectEntry>,
        axes: &[Axis],
        context_names: &[&str; 4],
        lend: nn::family::Lend<'_>,
    ) -> VideoCallInputs {
        self.axes = Some(axes.to_vec());
        let inputs = lend.inputs.map(|tensor| {
            tensor.map_or(0, |tensor| self.lend(handles, tensor.clone(), Access::Read))
        });
        let contexts = [lend.text, lend.conditioning, lend.video, lend.audio];
        let lent = context_names
            .iter()
            .zip(contexts)
            .map(|(name, (past, present))| {
                let past = past.map_or(0, |tensor| {
                    self.lend(handles, tensor.clone(), Access::Read)
                });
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
        assert_eq!(host.brought(&handles, handle, None).unwrap().dims(), [2, 3]);

        // A weight the first open did not read needs the loader a reopened host has none of.
        let refused = host.checkpoint_tensor(
            &mut handles,
            "layers.1.mlp.down_proj.weight",
            0,
            Split::WHOLE,
        );
        assert!(refused.is_err());
    }

    /// Base and layer-library operators (including path-qualified keys) are recognized as having
    /// a base reference during shadow comparison, whereas brand-new package-defined fused ops
    /// are not.
    #[test]
    fn covers_base_distinguishes_base_operators_from_new_package_ops() {
        assert!(TensorHost::covers_base("rms_norm"));
        assert!(TensorHost::covers_base("rms_norm/layers.0.norm"));
        assert!(TensorHost::covers_base("gemm"));
        assert!(TensorHost::covers_base("cast"));
        assert!(TensorHost::covers_base("gelu_tanh"));
        assert!(TensorHost::covers_base("accept"));

        assert!(!TensorHost::covers_base("hc_reduce_norm_quant"));
        assert!(!TensorHost::covers_base("hc_post_f32/layers.0"));
        assert!(!TensorHost::covers_base("rope_heads_inv_quant"));
    }
}
