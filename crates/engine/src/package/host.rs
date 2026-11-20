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

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, Weak};

use nn::family::{ExpertOrder, ExpertShape};
use nn::functional::{self as f, Activation, StateAxes, WeightOrder};
use nn::modules::{Precision, RotaryConfig, Spectrum};
use nn::quantization::{
    Declaration, Nvfp4Share, Nvfp4Stack, Representation, Scheme, StackShare, WeightOnlyStack,
};
use nn::weights::{PartBlock, WeightLayout, WeightSource};
use nn::{ExpertExchange, TokenBatch, WeightLoader};
use ops::moe::ExpertExchange as ExchangeOp;
use ops::moe::grouped::{GatherGemmNvfp4, RouteGemmNvfp4, WEIGHT_SCALE_LAYOUT, packed_width};
use registry::{Argument, Handles, Host};
use tensor::{DType, Device, Shape, Tensor};
use uniserve::abi;

use crate::memory::cache::Blocks;
use crate::memory::context::StateField;
use crate::runner::model::StateViews;
use uniserve::mesh::{Axis, DeviceMesh, Split};

/// The batch's count of live tokens as a routed block of a rank at `mesh` reads it: a member of
/// a sequence split routes every row of its share, which the whole batch's count does not bound.
fn live_tokens<'a>(batch: &'a TokenBatch, mesh: &DeviceMesh) -> Option<&'a Tensor> {
    match mesh.sequence.parts {
        1 => batch.live_tokens.as_ref(),
        _ => None,
    }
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
pub(crate) enum Slot {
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
pub(crate) enum StoredRead {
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
    fn key(&self, pinned: Option<DType>) -> String {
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
pub(crate) struct Projection {
    pub(crate) linear: Arc<nn::modules::Linear>,
    shape: Vec<usize>,
    dtype: DType,
    /// The weight's name and the share of it the read took, which a load in another element
    /// type reads again.
    name: String,
    share: Share,
}

/// The share of a projection's weight a rank's read takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Share {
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

/// The runner's selection of each row's token from its logits, which the base's `sample`
/// kernel is.
pub(crate) type Select<'a> = dyn FnMut(&Tensor) -> nn::Result<Tensor> + 'a;

/// The method of the `Kernel` interface that launches a kernel of a module on an argument list
/// (`uniserve::ops::Op::from_arguments`).
pub(crate) const LAUNCH_ARGUMENTS: u32 = 1;

/// Active-row snapshot of an `index_keys` plane kept for one compared call.
struct PlaneSnapshot {
    handle: u32,
    plane: Tensor,
    slots: Vec<usize>,
    row_elems: usize,
    pre: Tensor,
    candidate: Option<Tensor>,
}

/// The base's side of a model's instance on a rank.
pub(crate) struct TensorHost {
    pub(crate) tensors: Handles<Slot>,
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
    pub(crate) launched: u64,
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
    /// The modules the package's kernels asked for (`Host::module`), by the handle each was
    /// responded with: a launch names one of them.
    modules: Vec<ops::compute::Module>,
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
    pub(crate) replaced: Weak<super::Loaded>,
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
pub(crate) fn opened_key(name: &str, axis: u32, split: Split) -> String {
    match split.parts {
        1 => name.to_owned(),
        parts => format!("{name} axis {axis} part {} of {parts}", split.index),
    }
}

/// The name `open` keeps a read of parts of the checkpoint's tensors under.
pub(crate) fn selected_key(parts: &[uniserve::base::Part]) -> String {
    format!("{parts:?}")
}

/// The keys each attention layer writes into a context, by the context's name and the layer's
/// index in it: `[tokens, kv_heads, head_dim]` and their element type.
/// What every `open` of a host read, for a host a model is opened again in: the tensors, the
/// packed and weight-only expert stacks and the projections the base loaded for encoded
/// weights, by name, and what it asked of the checkpoint's names.
#[derive(Default)]
pub(crate) struct Read {
    tensors: HashMap<String, Tensor>,
    stacks: HashMap<String, Nvfp4Stack>,
    weight_only: HashMap<String, WeightOnlyStack>,
    projections: HashMap<String, Projection>,
    holds: HashMap<String, bool>,
    extents: HashMap<String, (Vec<usize>, DType)>,
}

/// A routed block's expert stacks as the base holds them.
pub(crate) enum ExpertStacks {
    /// `[held, 2 · intermediate, hidden]` and `[held, hidden, intermediate]`.
    Dense(Tensor, Tensor),
    /// The calibrated NVFP4 stacks in the routed products' arrangement, and in the expert
    /// exchange's one launch's arrangement with its three `[held]` FP32 tables
    /// ([`FusedTables`]) when the rank's mesh exchanges the block's routes.
    Packed(Box<Nvfp4Stack>, Box<Nvfp4Stack>, Option<FusedTables>),
    /// Weight-only stacks in the checkpoint's own encoding, which the grouped products decode.
    WeightOnly(Box<WeightOnlyStack>, Box<WeightOnlyStack>),
}

/// The two stacks of a routed block's experts a product reads: dense, or weight-only.
#[derive(Clone, Copy)]
enum Stacks<'a> {
    Dense(&'a Tensor, &'a Tensor),
    WeightOnly(&'a WeightOnlyStack, &'a WeightOnlyStack),
}

impl Stacks<'_> {
    /// The experts the stacks hold and each one's intermediate width.
    fn extents(&self) -> (usize, usize) {
        let up_gate = match self {
            Self::Dense(up_gate, _) => *up_gate,
            Self::WeightOnly(up_gate, _) => &up_gate.values,
        };
        (up_gate.dims()[0], up_gate.dims()[1] / 2)
    }

    /// The gated first product over `x`'s rows routed by `ids` and sorted into `maps`.
    fn gather(
        &self,
        x: &Tensor,
        ids: &Tensor,
        maps: &Tensor,
        activation: Activation,
    ) -> nn::Result<Tensor> {
        match self {
            Self::Dense(up_gate, _) => f::gather_gemm(x, up_gate, ids, maps, activation),
            Self::WeightOnly(up_gate, _) => {
                f::gather_dequant_gemm(x, up_gate, maps, activation, ids.dims()[1])
            }
        }
    }

    /// The second product over the gated rows `gated` of the routes `ids` sorted into `maps`.
    fn route(&self, gated: &Tensor, ids: &Tensor, maps: &Tensor) -> nn::Result<Tensor> {
        match self {
            Self::Dense(_, down) => f::route_gemm(gated, down, ids, maps),
            Self::WeightOnly(_, down) => {
                f::route_dequant_gemm(gated, down, maps, (ids.dims()[0], ids.dims()[1]))
            }
        }
    }
}

/// The three `[held]` FP32 tables the expert exchange's one launch multiplies NVFP4 experts by
/// (`nn::functional::expert_exchange_fused`): the first product's dequantization (each expert's
/// up/gate tensor scale times its rows' activation scale), the second product's, and the global
/// scale the gated rows are encoded with.
pub(crate) type FusedTables = [Tensor; 3];

/// The experts the slots `first .. first + held` of the routed block `block` hold, in slot
/// order: the deployment's `order` of the block, or the checkpoint's own order for a block it
/// does not name.
fn held_experts(order: &ExpertOrder, block: &str, first: usize, held: usize) -> Vec<u32> {
    match order.get(block) {
        Some(order) if !order.is_empty() => order.iter().skip(first).take(held).copied().collect(),
        _ => (first as u32..(first + held) as u32).collect(),
    }
}

/// The packed experts `gated`, `projected` of a routed layer over an expert group's `exchange`
/// in its one launch (`nn::modules::MoE`'s fused exchange): the routes of `x`'s tokens (`ids`,
/// `weights`) travel to the ranks that hold their experts, which multiply them in with the
/// stacks' `tables`, and each token's sum comes back: `[tokens, hidden]`. `live_tokens` is the
/// batch's count of live rows; a rank with no tokens of its own sends none.
fn exchange_fused(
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

/// The name `open` keeps the stack `stack` (`up_gate` or `down`) of the experts `window` under
/// the checkpoint module `list` under, read at the `columns` of each expert's width: the key a
/// joined step finds the stack by.
pub(crate) fn stack_key(list: &str, stack: &str, window: &[u32], columns: &Range<u32>) -> String {
    format!("{list}.{stack}/{window:?}/{columns:?}")
}

/// The tables of [`FusedTables`], in their order.
const FUSED_TABLES: [&str; 3] = ["up_gate_alpha", "down_alpha", "gated_scale"];

/// The name `open` keeps the table `table` of the exchange's launch under, beside the stacked
/// first projection kept as `up_gate` ([`stack_key`]).
fn fused_key(up_gate: &str, table: &str) -> String {
    format!("{up_gate}.{table}")
}

/// The view of the field `index`, named `name`, of layer `layer` of `views`, the views of every
/// layer of the overwritten contexts.
fn field_view<'b>(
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

/// A tensor over extents alone: its extents and element type.
pub(crate) type Shaped = (Vec<usize>, DType);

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

/// The field a convolution's window is kept in, and the field a delta rule's matrices are.
pub(crate) const WINDOW: &str = "conv";
pub(crate) const MATRICES: &str = "recurrent";
/// The fields a ring of raw index keys is kept in: the keys and their rotary coordinates.
pub(crate) const RING_KEYS: &str = "index_ring";
pub(crate) const RING_POSITIONS: &str = "index_ring_positions";

/// The I32 lanes a ring's coordinate row of `axes` rotary axes takes: the axes padded to a power
/// of two, so a frame of the pool holds whole rows.
pub(crate) fn ring_lanes(axes: usize) -> usize {
    axes.max(1).next_power_of_two()
}

/// The order of a delta rule's matrix axes a call states ([`uniserve::ops::axes`]).
fn state_axes(code: u64) -> Result<StateAxes, String> {
    match code as usize {
        uniserve::ops::axes::KEY_VALUE => Ok(StateAxes::KeyValue),
        uniserve::ops::axes::VALUE_KEY => Ok(StateAxes::ValueKey),
        other => Err(format!("no order of a matrix's axes has the code {other}")),
    }
}

/// The activation an `act_and_mul` or a `gather_gemm` names ([`uniserve::ops::activation`]).
fn activation(code: u64) -> Result<Activation, String> {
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
fn expert_slots(experts: usize) -> String {
    format!("expert_slots/{experts}")
}

/// The name of the constant that maps each expert of the routed block `block` to the slot the
/// deployment's order holds it in.
fn ordered_slots(block: &str) -> String {
    format!("expert_slots/{block}")
}

/// What a package reads of a request's record: the fields the base resolved from what its
/// client sent ([`uniserve::request::Request::extra`]), and the tokens its function computed and
/// the ones that wait.
#[derive(Clone, Debug, Default)]
pub(crate) struct Record {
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
fn record_field(record: Option<&Record>, field: u32) -> u64 {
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
            tensors: Handles::new(),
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
            modules: Vec::new(),
            lent: Vec::new(),
            saved: Vec::new(),
            index_planes: HashMap::new(),
            saved_planes: Vec::new(),
            replaced: Weak::new(),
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

    /// States the mesh axes of the forwards that follow, in the order their execution context
    /// states the axes' groups: a video denoiser's are the axes of its partition.
    pub(crate) fn set_axes(&mut self, axes: Vec<Axis>) {
        self.axes = Some(axes);
    }

    /// This host for a pipeline whose components' blocks place the rank at `components`, by
    /// the component's directory (`Checkpoint::mesh`): every component the rank computes with,
    /// and no other.
    pub(crate) fn components(mut self, components: BTreeMap<String, DeviceMesh>) -> Self {
        self.components = Some(components);
        self
    }

    /// Runs `collective` along `axis` of the forward in progress.
    fn along(&self, axis: Axis, collective: impl FnOnce() -> nn::Result<()>) -> Result<(), String> {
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
    pub(crate) fn reopened(files: Files, read: Read) -> Self {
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
    pub(crate) fn take_opened(&mut self) -> Read {
        Read {
            tensors: std::mem::take(&mut self.opened),
            stacks: std::mem::take(&mut self.opened_stacks),
            weight_only: std::mem::take(&mut self.opened_weight_only),
            projections: std::mem::take(&mut self.opened_projections),
            holds: std::mem::take(&mut self.holds),
            extents: std::mem::take(&mut self.extents),
        }
    }

    /// A read of the checkpoint, held until `load` brings it onto the device: its extents and
    /// element type from the checkpoint's headers, or from what the first `open` recorded for a
    /// model opened again.
    fn stored(
        &mut self,
        read: StoredRead,
        extents: impl FnOnce(&WeightLoader<'static>) -> Result<(Vec<usize>, DType), String>,
    ) -> Result<u32, String> {
        let key = read.key(None);
        let opened = self
            .opened
            .get(&key)
            .map(|tensor| (tensor.dims().to_vec(), tensor.dtype()));
        let (shape, dtype) = match self.extents.get(&key).cloned().or(opened) {
            Some(known) => known,
            None => {
                let known = extents(self.loader()?)?;
                self.extents.insert(key, known.clone());
                known
            }
        };
        Ok(self.tensors.adopt(Slot::Stored { shape, dtype, read }))
    }

    /// The tensor the read `handle` names brought onto the device as the checkpoint stores it,
    /// or converted to `pinned` as it is read; any other tensor as it is.
    pub(crate) fn brought(&mut self, handle: u32, pinned: Option<DType>) -> Result<Tensor, String> {
        let Some(Slot::Stored { read, shape, .. }) = self.tensors.get(handle).cloned() else {
            return self.tensor(handle).cloned();
        };
        let tensor = self.opened(read.key(pinned), |loader| match &read {
            StoredRead::Whole(name) => read_tensor(loader, name, pinned),
            StoredRead::Shard(name, axis, split) => {
                read_shard(loader, name, (*axis, *split), pinned)
            }
            StoredRead::Select(parts) => read_select(loader, parts, pinned),
        })?;
        tensor
            .reshape(Shape::from(shape))
            .map_err(|error| format!("bringing tensor {handle} onto the device: {error}"))
    }

    /// The stacks of the experts `window` of `experts` under the checkpoint module `list`, whose
    /// up, gate and down projections are `projections`, at the `columns` of each expert's
    /// intermediate width, as the base's grouped products read them, read through the loader
    /// the first time: dense stacks, or packed NVFP4 stacks with their scales, a block of the
    /// width padded with zeros to whole tiles of the packed products
    /// (`ops::moe::grouped::packed_width`), in the expert exchange's arrangement with its
    /// tables when the rank's mesh exchanges the block's routes. An `open` again binds what the
    /// first read.
    fn opened_experts(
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
                true => Some(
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
                ),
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

        // Every expert's whole intermediate width is the rows of its up projection; a rank's
        // block of it is a share of those rows and of the down projection's columns.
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
            // The checkpoint's own encoding: a rank's block of the width is rows of the up and
            // gate projections and columns of the down projection, whole blocks of their scales.
            let (first_column, count) = (
                u64::from(columns.start),
                u64::from(columns.end - columns.start),
            );
            let (rows, columns) = match shared {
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
            let down = stack(&key("down"), &[down], columns)?;

            self.opened_weight_only
                .insert(key("up_gate"), up_gate.clone());
            self.opened_weight_only.insert(key("down"), down.clone());
            return Ok(ExpertStacks::WeightOnly(Box::new(up_gate), Box::new(down)));
        }

        if packed {
            let representation = loader.names();
            let count = u64::from(columns.end - columns.start);
            let padded = u64::from(packed_width(columns.end - columns.start));
            // A packed block holds whole block scales of sixteen, and the exchange's launch
            // reads whole experts: a block of the width is the routed products' alone.
            if shared && (exchanged || !count.is_multiple_of(16)) {
                return Err(format!(
                    "the experts of `{list}`: packed experts split into blocks of {count} \
                     columns hold whole block scales of sixteen, and no expert group beside the \
                     split exchanges them"
                ));
            }
            let (rows, columns) = match shared {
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
            // Each stack in the arrangement its reading operator declares: the exchange's one
            // launch, or the routed products'.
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
            let (down_stack, down_scales) = stack(&key("down"), &[down], down_layout, columns)?;

            // The exchange's launch dequantizes each product with the weight's tensor scale
            // times its rows' activation scale, and encodes the gated rows with the second
            // activation scale's reciprocal; a stacked first projection carries one tensor
            // scale an expert, which up and gate share.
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
                    Some(made)
                }
                false => None,
            };
            let fused: Option<FusedTables> = match fused {
                Some(made) => {
                    for (name, table) in tables.iter().zip(&made) {
                        self.opened.insert(name.clone(), table.clone());
                    }
                    Some(
                        made.try_into()
                            .map_err(|_| "three tables of the exchange".to_owned())?,
                    )
                }
                None => None,
            };
            self.opened_stacks.insert(key("up_gate"), up_gate.clone());
            self.opened_stacks.insert(key("down"), down_stack.clone());
            return Ok(ExpertStacks::Packed(
                Box::new(up_gate),
                Box::new(down_stack),
                fused,
            ));
        }

        // Dense experts, one module an expert: each expert's up rows before its gate rows, and
        // its down projection, as `nn::modules::MoE` reads a block of the module layout; a
        // rank's block is the rows of the up and gate projections and the columns of the down
        // projection.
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

    /// This host with how each component of the checkpoint reads its weights, by its name: a
    /// projection whose component's representation encodes its weight is loaded as that
    /// projection ([`Slot::Projection`]).
    pub(crate) fn declaring(mut self, declarations: BTreeMap<String, Declaration>) -> Self {
        self.declarations = declarations;
        self
    }

    /// The tensor `open` read under `name`, read through the loader by `read` the first time.
    fn opened(
        &mut self,
        name: String,
        read: impl FnOnce(&WeightLoader<'static>) -> Result<Tensor, String>,
    ) -> Result<Tensor, String> {
        if let Some(tensor) = self.opened.get(&name) {
            return Ok(tensor.clone());
        }
        let tensor = read(self.loader()?)?;
        self.opened.insert(name, tensor.clone());
        Ok(tensor)
    }

    /// The projection whose weight a package reads as `name` (`<module>.weight`, or
    /// `<component>.<module>.weight` of a pipeline's component), when its representation encodes
    /// that weight: the export's declaration of the checkpoint's own tensors as the loader reads
    /// them, or the component's declaration ([`TensorHost::declaring`]). The base loads it as the
    /// projection the module is (`nn::modules::Linear`, with the module's bias when the
    /// checkpoint stores one), this rank's `share` of it, its product unreduced: the package's
    /// layer reduces a row-parallel product itself. `None` for a weight read dense.
    ///
    /// # Errors
    ///
    /// A share of rows that is not one block of a split of the output channels, a split of
    /// another axis than a matrix has, or a projection the loader refuses.
    fn projection(&mut self, name: &str, share: Share) -> Result<Option<Projection>, String> {
        self.projection_as(name, share, None)
    }

    /// [`TensorHost::projection`] with its share and its weight's dense values read in `pinned`,
    /// when that states a type: the projection a model's `open` casts, read converted as a
    /// module's pinned type reads it.
    pub(crate) fn projection_as(
        &mut self,
        name: &str,
        share: Share,
        pinned: Option<DType>,
    ) -> Result<Option<Projection>, String> {
        let key = format!("projection {name} {share:?} {pinned:?}");
        if let Some(projection) = self.opened_projections.get(&key) {
            return Ok(Some(projection.clone()));
        }
        // A model opened again in a new instance reads what its first `open` read, with no
        // loader: a projection it read is among the opened projections, and any other weight
        // read as stored is among the opened tensors.
        if self.loader.is_none() && self.opening {
            return Ok(None);
        }
        let Some(module) = name.strip_suffix(".weight") else {
            return Ok(None);
        };

        // The checkpoint whose shards hold the weight, the reader of its representation and
        // the names of the module and its weight there.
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

        // The stored matrix's rows are the output channels; a packed NVFP4 matrix holds two
        // codes a byte along the contraction.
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
        let split = |parts: usize, index: usize| {
            nn::collective::Split::new(parts as u32, index as u32)
                .map_err(|error| format!("reading `{name}`: {error}"))
        };
        let parallel = match share {
            Share::Whole => nn::modules::Parallel::None,
            Share::Rows { first, count }
                if count > 0 && outputs.is_multiple_of(count) && first.is_multiple_of(count) =>
            {
                nn::modules::Parallel::Column(split(outputs / count, first / count)?)
            }
            Share::Rows { first, count } => {
                return Err(format!(
                    "rows {first}..{} of `{name}` are no block of its {outputs} output channels, \
                     which its encoded representation is read in",
                    first + count
                ));
            }
            Share::Split { axis: 0, split: of } => {
                nn::modules::Parallel::Column(split(of.parts as usize, of.index as usize)?)
            }
            Share::Split { axis: 1, split: of } => {
                nn::modules::Parallel::Row(split(of.parts as usize, of.index as usize)?)
            }
            Share::Split { axis, .. } => {
                return Err(format!("`{name}` is a matrix, split along axis {axis}"));
            }
        };
        let bias = holds(stage, &format!("{module}.bias"));
        let linear = nn::modules::Linear::load(
            &nn::modules::LinearConfig {
                inputs: inputs as u32,
                outputs: outputs as u32,
                bias,
                parallel,
            },
            pin(reader.root(), pinned).pp(module),
        )
        .map_err(|error| format!("loading the projection `{name}`: {error}"))?
        .local();

        // The rows it reads and writes are the checkpoint's dense type when its weight states
        // none: a calibrated export's activations are its floating-point rows.
        let dense = stage
            .stored_types()
            .into_iter()
            .map(|(dtype, _)| dtype)
            .find(|dtype| matches!(dtype, DType::BF16 | DType::F16))
            .unwrap_or(DType::BF16);
        let projection = Projection {
            shape: vec![linear.n() as usize, linear.k() as usize],
            dtype: linear.dtype().or(pinned).unwrap_or(dense),
            linear: Arc::new(linear),
            name: name.to_owned(),
            share,
        };
        self.opened_projections.insert(key, projection.clone());
        Ok(Some(projection))
    }

    /// The projection the handle `weight` names, when the base loaded it as one.
    pub(crate) fn projection_of(&self, weight: u32) -> Option<&Arc<nn::modules::Linear>> {
        self.projection_slot(weight)
            .map(|projection| &projection.linear)
    }

    /// The projection slot the handle `weight` names, when the base loaded it as one.
    pub(crate) fn projection_slot(&self, weight: u32) -> Option<&Projection> {
        match self.tensors.get(weight) {
            Some(Slot::Projection(projection)) => Some(projection),
            _ => None,
        }
    }

    /// `projection` read again with its weight's dense values in `dtype`, adopted as a new
    /// handle.
    pub(crate) fn projection_cast(
        &mut self,
        projection: &Projection,
        dtype: DType,
    ) -> Result<u32, String> {
        let cast = self
            .projection_as(&projection.name, projection.share, Some(dtype))?
            .ok_or_else(|| format!("`{}` is no longer read as a projection", projection.name))?;
        Ok(self.tensors.adopt(Slot::Projection(cast)))
    }

    /// Lends `loader` to the `open` the caller makes next, until [`TensorHost::end_lending`].
    ///
    /// # Safety
    ///
    /// `loader` outlives every call into the instance before `end_lending`.
    pub(crate) unsafe fn lend_loader(&mut self, loader: &WeightLoader<'_>) {
        self.loader = Some(std::ptr::from_ref(loader).cast());
        self.opening = true;
    }

    /// The checkpoint tensor `name` of the `open` in progress read as `dtype`: the loader
    /// converts its elements as it reads them, as a module that pins its representation does,
    /// and the result is read again by an `open` in a new instance.
    pub(crate) fn opened_as(&mut self, name: &str, dtype: DType) -> Result<Tensor, String> {
        self.opened(format!("{name} as {dtype:?}"), |loader| {
            read_tensor(loader, name, Some(dtype))
        })
    }

    /// The host tensor `values` the `open` in progress moves to the device, published through
    /// the loader as a constant of the model: the next in the order this `open` makes them.
    pub(crate) fn opened_values(&mut self, values: &Tensor) -> Result<Tensor, String> {
        let name = format!("constant/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant_from(&name, values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// A table of zeros the `open` in progress reserves, which the model's launches write after
    /// the load (`initialize`): writable on the device for as long as the model, the next in the
    /// order this `open` makes them.
    pub(crate) fn opened_table(&mut self, shape: &[usize], dtype: DType) -> Result<Tensor, String> {
        let name = format!("table/{}", self.made);
        self.made += 1;

        self.opened(name.clone(), |loader| {
            loader
                .root()
                .writable_zeros(&name, dtype, Shape::from(shape.to_vec()))
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    /// The checkpoint tensor handle `tensor` of the `open` in progress names, if it names one.
    /// Whether `tensor` is a read of the checkpoint `load` has not brought onto the device.
    pub(crate) fn is_stored(&self, tensor: u32) -> bool {
        matches!(self.tensors.get(tensor), Some(Slot::Stored { .. }))
    }

    pub(crate) fn read_name(&self, tensor: u32) -> Option<&String> {
        self.read.get(&tensor)
    }

    /// Whether the call in progress is the model's `open`.
    pub(crate) fn opening(&self) -> bool {
        self.opening
    }

    /// Makes the constants that map each expert of a routed block to the slot it is held in,
    /// while `open` is lent the loader: the map a router's top-k writes its routes through. A
    /// block of `experts` experts, for every count in `counts`, holds them in the checkpoint's
    /// order, and a block the deployment's order names in that order's slots (its inverse).
    pub(crate) fn hold_experts(&mut self, counts: &BTreeSet<usize>) -> Result<(), String> {
        let identity = counts
            .iter()
            .map(|&experts| (expert_slots(experts), (0..experts as u32).collect()));
        let ordered = self.order.iter().map(|(block, order)| {
            let mut slots = vec![0u32; order.len()];
            for (slot, expert) in order.iter().enumerate() {
                if let Some(held) = slots.get_mut(*expert as usize) {
                    *held = slot as u32;
                }
            }
            (ordered_slots(block), slots)
        });
        let maps: Vec<(String, Vec<u32>)> = identity.chain(ordered).collect();

        for (name, slots) in maps {
            self.opened(name.clone(), |loader| {
                let order = Tensor::new(slots.as_slice(), &Device::Cpu)
                    .map_err(|error| format!("the expert slots: {error}"))?;
                loader
                    .root()
                    .constant_from(&name, &order)
                    .map_err(|error| format!("the expert slots: {error}"))
            })?;
        }
        Ok(())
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

    /// Lends the records of the requests of the call the caller makes next, in its batch's
    /// order, until [`TensorHost::end_lending`].
    pub(crate) fn lend_requests(&mut self, requests: Vec<Record>) {
        self.requests = requests;
    }

    /// Ends what [`TensorHost::lend_loader`], [`TensorHost::lend_step`] and
    /// [`TensorHost::lend_requests`] lent, and every handle lent for the call that returned.
    pub(crate) fn end_lending(&mut self) {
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
        self.tensors.end_call();
    }

    /// A constant `open` computes on the host and keeps as long as the model, `values` in FP32,
    /// read through the loader under `name` the first time.
    pub(crate) fn opened_constant(
        &mut self,
        name: String,
        values: &[f32],
    ) -> Result<Tensor, String> {
        self.opened(name.clone(), |loader| {
            loader
                .root()
                .constant(&name, DType::F32, values.len(), values)
                .map_err(|error| format!("{name}: {error}"))
        })
    }

    fn loader(&self) -> Result<&WeightLoader<'static>, String> {
        // SAFETY: set by `lend_loader` for the duration of the call in progress.
        self.loader
            .map(|loader| unsafe { &*loader })
            .ok_or_else(|| "a checkpoint's tensors are read while the model opens".to_owned())
    }

    /// The batch lent to the forward in progress.
    fn step(&self) -> Result<&TokenBatch, String> {
        match self.batch {
            // SAFETY: set by `lend_step` for the duration of the forward in progress.
            Some(batch) => Ok(unsafe { &*batch }),
            None => Err("no batch is lent outside a forward".to_owned()),
        }
    }

    /// The batch and the appended context whose present half the package passed as `present`,
    /// lent to the forward in progress.
    fn pages(&self, present: u32) -> Result<(&TokenBatch, &Blocks), String> {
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
    fn exchange(&self) -> Result<&ExpertExchange, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress.
        self.exchange
            .map(|exchange| unsafe { &*exchange })
            .ok_or_else(|| {
                "a forward that exchanges its routes is lent no expert exchange".to_owned()
            })
    }

    /// The rank's experts of a routed layer over an expert group's `exchange`, as the native
    /// block computes it (`nn::modules::MoE`): each route of `x`'s tokens (`ids`, `weights`) is
    /// dispatched to the rank that holds its expert, this rank's window of the experts (`up_gate`,
    /// `down`, of `experts` in all) runs over the rows it received, and the combine takes back
    /// each of its tokens' sums: `[tokens, hidden]`. `live_tokens` is the batch's count of live
    /// rows; a rank with no tokens of its own sends none.
    fn exchange_routes(
        &self,
        (x, ids, weights): (&Tensor, &Tensor, &Tensor),
        stacks: Stacks<'_>,
        experts: usize,
        activation: Activation,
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

        // 1. Dispatch: each route goes to the rank that holds its expert.
        f::expert_dispatch(
            x,
            ids,
            weights,
            live_tokens,
            exchange,
            experts,
            intermediate,
        )?;

        // A rank that holds no experts receives nothing: only its tokens' sums come back.
        if !exchange.source_only {
            // 2. The rows this rank received, to the rows the step holds per rank, grouped by
            //    its own experts. The ranks agree on the device how many of them are live.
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

            // 3. Both products over this rank's stacks, and each received row's sum left where
            //    the combine returns it from.
            let gated = stacks.gather(&states, &received_ids, &maps, activation)?;
            let products = stacks.route(&gated, &received_ids, &maps)?;
            f::moe_unpermute(
                &products,
                &maps,
                &received_weights,
                Some(&exchange.combined.narrow(0, 0, received)?),
            )?;
        }

        // 4. Combine: the ranks' sums for this rank's tokens.
        f::expert_combine(x.dims()[0], live_tokens, exchange, experts, intermediate)
    }

    /// Runs every exchanged layer of `layers` for one step of the expert group with no tokens
    /// of this rank's own, in their order: the rank's experts serve the routes its peers send
    /// it. The layers' stacks are the ones the model's `open` read.
    ///
    /// # Errors
    ///
    /// A stack `open` did not read, or an operator's refusal.
    pub(crate) fn join(
        &self,
        layers: &[ExchangedLayer],
        exchange: &ExpertExchange,
    ) -> nn::Result<()> {
        let stack = |(name, dims): &(String, Vec<usize>)| -> nn::Result<Tensor> {
            let read = match self.opened.get(name) {
                Some(read) => read,
                None => {
                    return Err(nn::Error::Unsupported(format!(
                        "the model's open read no stack `{name}`"
                    )));
                }
            };
            Ok(read.reshape(Shape::from(dims.clone()))?)
        };

        // No rows of the exchange's own tensors: the element types and widths a launch reads.
        let none = |rows: &Tensor| rows.narrow(0, 0, 0);
        for (up_gate, down, experts, code) in layers {
            // Packed experts run in the exchange's one launch, with the tables `open` made.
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

            let activation = activation(*code).map_err(nn::Error::Unsupported)?;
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
                activation,
                None,
                exchange,
            )?;
        }
        Ok(())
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
    fn recurrent(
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
    fn select(&mut self) -> Result<&mut Select<'static>, String> {
        // SAFETY: set by `lend_step` for the duration of the forward in progress, and borrowed
        // by nothing else meanwhile.
        self.select
            .map(|select| unsafe { &mut *select })
            .ok_or_else(|| "no selection is lent outside a forward".to_owned())
    }

    /// The tensor `handle` names, bound.
    pub(crate) fn tensor(&self, handle: u32) -> Result<&Tensor, String> {
        match self.tensors.get(handle) {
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
    pub(super) fn storage(&mut self, handle: u32) -> Result<Tensor, String> {
        if let Some(Slot::Declared { shape, dtype }) = self.tensors.get(handle) {
            let made = ops::empty(Shape::from(shape.clone()), *dtype)
                .map_err(|error| error.to_string())?;
            self.bind(handle, made)?;
        }
        self.tensor(handle).cloned()
    }

    /// Binds what a kernel computed to the tensor `handle` the package passed for it.
    pub(crate) fn bind(&mut self, handle: u32, tensor: Tensor) -> Result<(), String> {
        self.tensors
            .rebind(handle, Slot::Bound(tensor))
            .map(drop)
            .ok_or_else(|| format!("no tensor is named {handle}"))
    }

    /// The tensors of `written` a compared call's sides write as its outputs: every one but the
    /// present half of an overwritten context, whose states a kernel advances in place through
    /// the context's field and which the comparison keeps and restores by block instead.
    fn outputs(&self, written: &[u32]) -> Vec<u32> {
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

    /// Lends `tensor` for the call in progress.
    pub(crate) fn lend(&mut self, tensor: Tensor) -> u32 {
        self.tensors.lend(Slot::Bound(tensor))
    }

    /// Takes the tensor `handle` names out of the package's hold.
    pub(crate) fn take(&mut self, handle: u32) -> Result<Tensor, String> {
        match self.tensors.take(handle) {
            Some(Slot::Bound(tensor)) => Ok(tensor),
            Some(Slot::Declared { .. }) => Err(format!("output {handle} was never written")),
            Some(Slot::Projection(_)) => Err(format!("output {handle} is a projection")),
            Some(Slot::Stored { .. }) => Err(format!("output {handle} was never brought")),
            None => Err(format!("no tensor is named {handle}")),
        }
    }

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
    fn launch_replaced(&mut self, key: &str, arguments: &[Argument]) -> Result<bool, String> {
        let Some(replaced) = self.replaced.upgrade() else {
            return Ok(false);
        };
        let mut loaded = service::lock(&replaced);
        // A built-in package's model registers no kernel of a deployment's module.
        let super::Implementation::Module(instance) = &mut loaded.0 else {
            return Ok(false);
        };
        if instance.table().resolve("Kernel", key).is_none() {
            return Ok(false);
        }

        // Each tensor of the call, lent there: its handle here, its handle there, and whether
        // the call writes it.
        let host = instance.host_mut();
        let mut lent = Vec::new();
        let mut listed = Vec::with_capacity(arguments.len());
        for argument in arguments {
            listed.push(match argument {
                Argument::Read(handle) | Argument::Write(handle) => {
                    let slot = self
                        .tensors
                        .get(*handle)
                        .cloned()
                        .ok_or_else(|| format!("no tensor is named {handle}"))?;
                    let there = host.tensors.lend(slot);
                    let written = matches!(argument, Argument::Write(_));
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

        self.launched += 1;
        let made = instance.call::<_, Vec<u32>>("Kernel", key, LAUNCH_ARGUMENTS, &listed);

        let host = instance.host_mut();
        for (handle, there, written) in lent {
            let slot = host.tensors.take(there);
            if written && let Some(slot) = slot {
                self.tensors
                    .rebind(handle, slot)
                    .ok_or_else(|| format!("no tensor is named {handle}"))?;
            }
        }
        let made =
            made.map_err(|error| format!("{key}, as the replaced module computes it: {error}"))?;
        if !made.is_empty() {
            for handle in made {
                host.tensors.take(handle);
            }
            return Err(format!(
                "{key}, as the replaced module computes it, made tensors, which a comparison of \
                 its two sides cannot lend"
            ));
        }
        Ok(true)
    }

    /// The base's kernel at `key` on `arguments`.
    fn launch(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        self.launched += 1;
        let operator = key.split('/').next().unwrap_or(key);
        let fail = |error: nn::Error| format!("{key}: {error}");

        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                // A projection is on the device as the base loaded it.
                if let Some(Slot::Projection(projection)) = self.tensors.get(*stored) {
                    let projection = projection.clone();
                    return Ok(vec![self.tensors.adopt(Slot::Projection(projection))]);
                }
                // The checkpoint's tensor, as its loader reads it onto the device.
                let tensor = self.brought(*stored, None)?;
                let handle = self.tensors.adopt(Slot::Bound(tensor));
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
                Ok(vec![self.tensors.adopt(Slot::Bound(tensor))])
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
                let product = match self.projection_of(*weight) {
                    Some(projection) => projection.forward(self.tensor(*x)?),
                    None => f::linear(
                        self.tensor(*x)?,
                        self.tensor(*weight)?,
                        None,
                        WeightOrder::NxK,
                    ),
                }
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
                Ok(vec![self.tensors.adopt(Slot::Bound(laid))])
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
                Ok(vec![self.tensors.adopt(Slot::Bound(gated))])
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
                Ok(vec![self.tensors.adopt(Slot::Bound(maps))])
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
                    return Ok(vec![self.tensors.adopt(Slot::Bound(gated))]);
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
                Ok(vec![self.tensors.adopt(Slot::Bound(gated))])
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
                    return Ok(vec![self.tensors.adopt(Slot::Bound(products))]);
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
                Ok(vec![self.tensors.adopt(Slot::Bound(products))])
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
                        self.tensors.adopt(Slot::Bound(up_gate)),
                        self.tensors.adopt(Slot::Bound(down)),
                    ]),
                    ExpertStacks::WeightOnly(up_gate, down) => {
                        let gated = self.tensors.adopt(Slot::Bound(up_gate.values.clone()));
                        let projected = self.tensors.adopt(Slot::Bound(down.values.clone()));
                        self.weight_only.insert(gated, *up_gate);
                        self.weight_only.insert(projected, *down);
                        Ok(vec![gated, projected])
                    }
                    ExpertStacks::Packed(up_gate, down, fused) => {
                        let gated = self.tensors.adopt(Slot::Bound(up_gate.values.clone()));
                        let projected = self.tensors.adopt(Slot::Bound(down.values.clone()));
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

                let keys_handle = self.tensors.adopt(Slot::Bound(keys));
                self.index_planes
                    .insert(keys_handle, (slots.clone(), (*ratio).max(1) as usize));
                Ok(vec![
                    keys_handle,
                    self.tensors.adopt(Slot::Bound(tables)),
                    self.tensors.adopt(Slot::Bound(slots)),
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
                Ok(vec![self.tensors.adopt(Slot::Bound(scores))])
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
                Ok(vec![self.tensors.adopt(Slot::Bound(attended))])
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
                    self.tensors.adopt(Slot::Bound(keys)),
                    self.tensors.adopt(Slot::Bound(positions)),
                ])
            }

            ("token_history", [Argument::Integer(_), Argument::Integer(_), Argument::Output]) => {
                let batch = self.step()?;
                let history = batch
                    .token_history
                    .clone()
                    .ok_or_else(|| format!("{key}: the step lends no ids before its entries"))?;
                Ok(vec![self.tensors.adopt(Slot::Bound(history))])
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
                    self.tensors.adopt(Slot::Bound(values)),
                    self.tensors.adopt(Slot::Bound(ids)),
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
}

impl Host for TensorHost {
    fn probe(&mut self, function: u32, exit: bool) {
        self.bracket(function, exit);
    }

    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        self.files.read(name)
    }

    fn context_field(
        &mut self,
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
        // blocks it may write are kept as they are and written back when it ends
        // ([`Host::restore`]).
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

        Ok(lent.into_iter().map(|tensor| self.lend(tensor)).collect())
    }

    fn checkpoint_holds(&mut self, _checkpoint: u32, name: &str) -> Result<bool, String> {
        if let Some(holds) = self.holds.get(name) {
            return Ok(*holds);
        }
        let holds = holds(self.loader()?.checkpoint(), name);
        self.holds.insert(name.to_owned(), holds);
        Ok(holds)
    }

    fn checkpoint_tensor(
        &mut self,
        _checkpoint: u32,
        name: &str,
        axis: u32,
        split: Split,
    ) -> Result<u32, String> {
        let share = match split.parts {
            1 => Share::Whole,
            _ => Share::Split { axis, split },
        };
        if let Some(projection) = self.projection(name, share)? {
            return Ok(self.tensors.adopt(Slot::Projection(projection)));
        }
        let read = match split.parts {
            1 => StoredRead::Whole(name.to_owned()),
            _ => StoredRead::Shard(name.to_owned(), axis, split),
        };
        let handle = self.stored(read, |loader| {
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

    fn tensor_host(&mut self, shape: &[u64], element: u32, bytes: &[u8]) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let made = super::operators::host_tensor(&shape, dtype(element)?, bytes)?;

        Ok(self.tensors.adopt(Slot::Bound(made)))
    }

    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        record_field(self.requests.get(request as usize), field)
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        self.requests
            .get(request as usize)?
            .extra
            .get(name)
            .cloned()
    }

    /// A copy into the context of rows lent to the call keeps the copied rows there for the
    /// next draft: the runner keeps the step's hidden states, which the forward returns, so the
    /// copy records which rows it named and moves nothing ([`PackageModel`] checks that they
    /// are the returned ones).
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        self.tensor(from)?;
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

    /// A sum over the ranks of `axis`, in place: the collective of the rank's context, whose
    /// groups execution set (`nn::collective`).
    fn all_reduce(&mut self, axis: Axis, tensor: u32) -> Result<(), String> {
        let x = self.storage(tensor)?;
        self.along(axis, || nn::collective::all_reduce(&x))
            .map_err(|error| format!("all_reduce: {error}"))
    }

    /// Every rank's `send` into `receive` in rank order, over the ranks of `axis`.
    fn all_gather(&mut self, axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        let (send, receive) = (self.tensor(send)?.clone(), self.storage(receive)?);
        self.along(axis, || nn::collective::all_gather(&send, &receive))
            .map_err(|error| format!("all_gather: {error}"))
    }

    /// Equal blocks of `send` exchanged with every rank of `axis` into `receive`.
    fn all_to_all(&mut self, axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        let (send, receive) = (self.tensor(send)?.clone(), self.storage(receive)?);
        self.along(axis, || nn::collective::all_to_all(&send, &receive))
            .map_err(|error| format!("all_to_all: {error}"))
    }

    /// Rank `root`'s tensor on every rank of `axis`: the collective of the rank's context over
    /// a contiguous copy of `tensor`, `root`'s elements in a tensor of its own on every rank.
    fn broadcast(&mut self, axis: Axis, tensor: u32, root: u32) -> Result<u32, String> {
        let x = self
            .tensor(tensor)?
            .contiguous()
            .map_err(|error| format!("broadcast: {error}"))?;
        let mut received = None;
        self.along(axis, || {
            received = Some(nn::collective::broadcast(&x, root)?);
            Ok(())
        })
        .map_err(|error| format!("broadcast: {error}"))?;

        let received = received.ok_or("broadcast: the collective returned nothing")?;
        Ok(self.tensors.adopt(Slot::Bound(received)))
    }

    /// Starts the exchange of `send` into `receive` along `axis`: the handle is the context's
    /// number of the collective in flight, which [`Host::wait`] takes back.
    fn start_all_to_all(&mut self, axis: Axis, send: u32, receive: u32) -> Result<u32, String> {
        let (send, receive) = (self.tensor(send)?.clone(), self.storage(receive)?);
        let mut started = 0;
        self.along(axis, || {
            started = nn::collective::start_all_to_all(&send, &receive)?;
            Ok(())
        })
        .map_err(|error| format!("start_all_to_all: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    /// Starts the delivery of rows of `gathered` along `axis`, as
    /// [`Host::start_all_to_all`] starts its exchange.
    fn start_gather_rows(
        &mut self,
        axis: Axis,
        gathered: u32,
        own: u64,
        (first, count): (u64, u64),
    ) -> Result<u32, String> {
        let gathered = self.storage(gathered)?;
        let mut started = 0;
        self.along(axis, || {
            started = nn::collective::start_gather_rows(&gathered, own, first, count)?;
            Ok(())
        })
        .map_err(|error| format!("start_gather_rows: {error}"))?;
        u32::try_from(started).map_err(|_| format!("collective {started} has no handle"))
    }

    /// Orders the forward after the collective `work` started along `axis`.
    fn wait(&mut self, axis: Axis, work: u32) -> Result<(), String> {
        self.along(axis, || nn::collective::finish(work as usize))
            .map_err(|error| format!("wait: {error}"))
    }

    /// The rank's place in the block of `component`, as the deployment placed it: a component
    /// of the checkpoint that no block splits is whole on the rank.
    fn checkpoint_mesh(&mut self, _checkpoint: u32, component: &str) -> Result<DeviceMesh, String> {
        // A pipeline's rank states every component it computes with; one it states not is
        // computed by other ranks' blocks.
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

    fn expert_order(&mut self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    fn checkpoint_select(
        &mut self,
        _checkpoint: u32,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        // One run of a projection's rows is its share of the output channels.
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
            return Ok(self.tensors.adopt(Slot::Projection(projection)));
        }
        self.stored(StoredRead::Select(parts.to_vec()), |loader| {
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

    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let shape = match self.tensors.get(tensor) {
            Some(Slot::Bound(tensor)) => tensor.dims().to_vec(),
            Some(Slot::Declared { shape, .. } | Slot::Stored { shape, .. }) => shape.clone(),
            Some(Slot::Projection(projection)) => projection.shape.clone(),
            None => return Err(format!("no tensor is named {tensor}")),
        };
        Ok(shape.into_iter().map(|extent| extent as u64).collect())
    }

    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        match self.tensors.get(tensor) {
            Some(Slot::Bound(tensor)) => code(tensor.dtype()),
            Some(Slot::Declared { dtype, .. } | Slot::Stored { dtype, .. }) => code(*dtype),
            Some(Slot::Projection(projection)) => code(projection.dtype),
            None => Err(format!("no tensor is named {tensor}")),
        }
    }

    fn tensor_temporary(&mut self, shape: &[u64], element: u32) -> Result<u32, String> {
        Ok(self.tensors.adopt(Slot::Declared {
            shape: shape.iter().map(|extent| *extent as usize).collect(),
            dtype: dtype(element)?,
        }))
    }

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        let viewed = self
            .tensor(tensor)?
            .reshape(Shape::from(shape))
            .map_err(|error| format!("reshaping tensor {tensor}: {error}"))?;

        let handle = self.tensors.adopt(Slot::Bound(viewed));
        if let Some(name) = self.read.get(&tensor).cloned() {
            self.read.insert(handle, name);
        }
        if let Some(plane) = self.index_planes.get(&tensor).cloned() {
            self.index_planes.insert(handle, plane);
        }
        Ok(handle)
    }

    fn tensor_narrow(
        &mut self,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let viewed = self
            .tensor(tensor)?
            .narrow(axis as usize, start as usize, len as usize)
            .map_err(|error| format!("narrowing tensor {tensor}: {error}"))?;

        Ok(self.tensors.adopt(Slot::Bound(viewed)))
    }

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        self.launch(key, arguments)
    }

    /// A module's kernel is observed as the base's are: a capture of an attached kernel places
    /// a probe before its launches ([`ops::begin_call`]).
    fn begin_call(&mut self, key: &str, _path: &str) -> Result<(), String> {
        ops::begin_call(key).map_err(|error| error.to_string())
    }

    /// A launch table names a module's kernel by the path it is registered at and the identity
    /// [`ops::PACKAGE`]: the modules its launch reached are the ones a generation loads for it.
    /// The probe its beginning placed gets its stamp behind its launches.
    fn end_call(&mut self, _key: &str, path: &str) -> Result<(), String> {
        ops::end_call(path, ops::PACKAGE).map_err(|error| error.to_string())
    }

    fn compares(&mut self, key: &str) -> bool {
        ops::comparison::current()
            .is_some_and(|(comparison, _)| ops::comparison::lock(&comparison).compares(key))
    }

    fn lend(&mut self, written: &[u32]) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        self.saved_planes.clear();
        let written = &self.outputs(written);
        let mut operands = Vec::with_capacity(written.len());
        let mut to_bind: Vec<(usize, u32, Tensor)> = Vec::new();

        for (index, &handle) in written.iter().enumerate() {
            let tensor = self.storage(handle)?;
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
            self.bind(handle, lent)?;
            self.lent.push((handle, tensor));
        }
        Ok(())
    }

    /// The candidate's outputs are what its kernel left at the written handles: a kernel of the
    /// base binds tensors of its own there, whose bytes the comparison takes into the shadow
    /// outputs before the handles name the call's own tensors again.
    fn restore(&mut self, written: &[u32]) -> Result<(), String> {
        let written = &self.outputs(written);
        // The states the candidate advanced go back to what they were, which the reference
        // advances.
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
                    self.tensor(handle)
                        .and_then(|tensor| ops::operand(tensor).map_err(|error| error.to_string()))
                })
                .collect::<Result<Vec<_>, String>>()?;
            ops::comparison::lock(&comparison)
                .candidate(&left, &stream)
                .map_err(|error| error.to_string())?;
        }
        for (handle, tensor) in std::mem::take(&mut self.lent) {
            debug_assert!(written.contains(&handle));
            self.bind(handle, tensor)?;
        }
        Ok(())
    }

    fn compare(
        &mut self,
        key: &str,
        arguments: &[Argument],
        written: &[u32],
    ) -> Result<(), String> {
        let (comparison, stream) = ops::comparison::current()
            .ok_or_else(|| "a call is compared outside a paired forward".to_owned())?;
        let written = &self.outputs(written);

        // The reference: the replaced model's module's kernel where it registers one covering
        // the key, the base's otherwise.
        let reference = if self.launch_replaced(key, arguments)? {
            "module"
        } else {
            self.launch(key, arguments)?;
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
                let tensor = self.tensor(handle)?;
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

    fn module(&mut self, message: &[u8]) -> Result<u32, String> {
        let module = super::compute::module(message)?;
        // A kernel asks for its module at every launch; one handle per key keeps the list to the
        // modules the package compiles. The module responded now replaces the one held: an
        // instance that ran a meta forward (a profile run) holds a module of no image, which a
        // launching context then responds with the one its generation loaded.
        if let Some(held) = self
            .modules
            .iter()
            .position(|held| held.key() == module.key())
        {
            self.modules[held] = module;
            return Ok(held as u32);
        }
        self.modules.push(module);
        Ok((self.modules.len() - 1) as u32)
    }

    fn launch(
        &mut self,
        module: u32,
        grid: [u64; 3],
        arguments: &[Argument],
    ) -> Result<(), String> {
        self.launched += 1;
        let held = self
            .modules
            .get(module as usize)
            .cloned()
            .ok_or_else(|| format!("no module is named {module}"))?;

        super::compute::launch(&held, grid, arguments, |handle, written| {
            if written {
                self.storage(handle)
            } else {
                self.tensor(handle).cloned()
            }
        })
    }
}

/// Where a model reads its checkpoint's files from: the checkpoint's own directory, each
/// pipeline component's directory wherever its source put it (an export reads the components it
/// omits from the base release it continues), and the directory of an adapter fused into it,
/// whose statements of the student it is (its contract) are read before the checkpoint's own.
/// A component the rank does not compute with, a network of a release it does not denoise with,
/// holds no file the model reads.
#[derive(Clone, Debug, Default)]
pub(crate) struct Files {
    root: PathBuf,
    components: BTreeMap<String, PathBuf>,
    adapter: Option<PathBuf>,
    hidden: BTreeSet<String>,
}

impl Files {
    /// The files of the one directory `root`, components below it.
    pub(crate) fn at(root: PathBuf) -> Self {
        Self {
            root,
            ..Self::default()
        }
    }

    /// The files of `checkpoint`: its own directory's, each of its components', and those of
    /// the adapter fused into it or into one of its stages (`nn::adapter::Fusion::directory`).
    pub(crate) fn of(checkpoint: &nn::Checkpoint) -> Self {
        let adapter = checkpoint
            .adapter()
            .into_iter()
            .chain(
                checkpoint
                    .stages()
                    .filter_map(|stage| checkpoint.stage(stage).ok()?.adapter()),
            )
            .next()
            .map(|fusion| fusion.directory().to_path_buf());
        Self {
            components: checkpoint
                .components()
                .filter_map(|name| {
                    let directory = checkpoint.component(name)?;
                    Some((name.to_owned(), directory.to_path_buf()))
                })
                .collect(),
            adapter,
            ..Self::at(checkpoint.root().to_path_buf())
        }
    }

    /// These files without those of the components `hidden`.
    pub(crate) fn without<'a>(mut self, hidden: impl IntoIterator<Item = &'a str>) -> Self {
        self.hidden.extend(hidden.into_iter().map(str::to_owned));
        self
    }

    /// Whether the checkpoint holds the component `name` and the rank computes with it.
    fn holds(&self, name: &str) -> bool {
        !self.hidden.contains(name)
            && (self.components.contains_key(name) || self.root.join(name).is_dir())
    }

    /// The file `name`: a file of a component's directory (`transformer/config.json`), or of
    /// the adapter's directory and then the checkpoint's own.
    fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        let path = std::path::Path::new(name);
        let inside = path
            .components()
            .all(|part| matches!(part, std::path::Component::Normal(_)));
        if !inside || name.starts_with('.') {
            return Err(format!("`{name}` is no file of the checkpoint's directory"));
        }
        let read =
            |path: PathBuf| std::fs::read(path).map_err(|error| format!("reading {name}: {error}"));

        if let Some((component, file)) = name.split_once('/') {
            if self.hidden.contains(component) {
                return Err(format!(
                    "reading {name}: this rank computes with no `{component}` of the checkpoint"
                ));
            }
            if let Some(directory) = self.components.get(component) {
                return read(directory.join(file));
            }
        }
        if let Some(adapter) = &self.adapter
            && adapter.join(path).is_file()
        {
            return read(adapter.join(path));
        }
        read(self.root.join(path))
    }
}

/// The checkpoint's tensor `name` as `loader` reads it, its elements converted to `pinned` when
/// that states a type. A pipeline's tensor is named by its component, `transformer.proj_in.weight`:
/// the component's directory, then the tensor's name in its shards.
fn read_tensor(
    loader: &WeightLoader<'_>,
    name: &str,
    pinned: Option<DType>,
) -> Result<Tensor, String> {
    let checkpoint = loader.checkpoint();
    if holds(checkpoint, name) {
        return read_stored(loader, name, pinned)
            .map_err(|error| format!("loading `{name}`: {error}"));
    }

    let (component, tensor) = name
        .split_once('.')
        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
    let stage = checkpoint
        .stage(component)
        .map_err(|_| format!("the checkpoint holds no tensor `{name}`"))?;
    if !holds(stage, tensor) {
        return Err(format!(
            "the checkpoint's {component} holds no tensor `{tensor}`"
        ));
    }
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("loading `{name}`: {error}"))?;

    read_stored(&loader, tensor, pinned).map_err(|error| format!("loading `{name}`: {error}"))
}

/// The extents and element type of `checkpoint`'s tensor `name` as a read of it states them
/// ([`read_tensor`]): of its own shards, or of a pipeline component's, the tensor named by its
/// component (`transformer.proj_in.weight`); a weight-normalized one at its direction's extents,
/// computed in FP32.
fn extents(checkpoint: &nn::Checkpoint, name: &str) -> Option<(Vec<usize>, DType)> {
    let of = |checkpoint: &nn::Checkpoint, name: &str| {
        if let Some(stored) = checkpoint.tensor(name) {
            return Some((stored.shape.dims().to_vec(), stored.dtype));
        }
        let (direction, gain) = weight_normalized(name);
        checkpoint.tensor(&gain)?;
        let direction = checkpoint.tensor(&direction)?;
        Some((direction.shape.dims().to_vec(), DType::F32))
    };

    of(checkpoint, name).or_else(|| {
        let (component, tensor) = name.split_once('.')?;
        of(checkpoint.stage(component).ok()?, tensor)
    })
}

/// The checkpoint whose own shards hold the tensors `parts` read, and the parts named as it
/// names them: `checkpoint` itself, or the stage of a pipeline's component that the first name
/// starts with, every part's name then naming a tensor of that component.
fn staged<'a>(
    checkpoint: &'a nn::Checkpoint,
    parts: &[uniserve::base::Part],
) -> Result<(&'a nn::Checkpoint, Vec<uniserve::base::Part>), String> {
    let (first, _) = parts.first().ok_or("a read of no parts")?;
    if holds(checkpoint, first) {
        return Ok((checkpoint, parts.to_vec()));
    }

    let (component, _) = first
        .split_once('.')
        .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;
    let stage = checkpoint
        .stage(component)
        .map_err(|_| format!("the checkpoint holds no tensor `{first}`"))?;
    let prefix = format!("{component}.");
    let named = parts
        .iter()
        .map(|(name, selection)| {
            let tensor = name.strip_prefix(&prefix).ok_or_else(|| {
                format!("`{name}` is read with tensors of the checkpoint's {component}")
            })?;
            Ok((tensor.to_owned(), selection.clone()))
        })
        .collect::<Result<Vec<_>, String>>()?;
    Ok((stage, named))
}

/// Whether `checkpoint`'s own shards hold the tensor `name`, stored or weight-normalized.
fn holds(checkpoint: &nn::Checkpoint, name: &str) -> bool {
    let (direction, gain) = weight_normalized(name);
    checkpoint.tensor(name).is_some()
        || (checkpoint.tensor(&direction).is_some() && checkpoint.tensor(&gain).is_some())
}

/// The tensors PyTorch's weight normalization stores a weight `name` as: its direction and its
/// gain.
fn weight_normalized(name: &str) -> (String, String) {
    (format!("{name}_v"), format!("{name}_g"))
}

/// The tensor `name` of the shards `loader` reads ([`holds`]): as stored, or, for a weight that
/// PyTorch's weight normalization parametrizes, the product of its direction and its gain,
/// computed in FP32.
fn read_stored(
    loader: &WeightLoader<'_>,
    name: &str,
    pinned: Option<DType>,
) -> Result<Tensor, nn::Error> {
    if let Some(stored) = loader.checkpoint().tensor(name) {
        return pin(loader.root(), pinned).get(stored.shape.clone(), name);
    }

    let (direction, gain) = weight_normalized(name);
    loader.weight_norm(name, &direction, &gain, Some(pinned.unwrap_or(DType::F32)))
}

/// `root` with every tensor read as `pinned`, when that states a type.
fn pin<'l, 'a>(root: nn::VarBuilder<'l, 'a>, pinned: Option<DType>) -> nn::VarBuilder<'l, 'a> {
    match pinned {
        Some(dtype) => root.to_dtype(dtype),
        None => root,
    }
}

/// The read of the part `split` of axis `axis` of the tensor `name` of extents `dims`: that
/// axis's [`Split::range`], every other axis whole.
///
/// # Errors
///
/// An axis the tensor does not have.
fn shard(
    name: &str,
    dims: &[usize],
    (axis, split): (u32, Split),
) -> Result<uniserve::base::Part, String> {
    let extent = dims
        .get(axis as usize)
        .ok_or_else(|| format!("a part of axis {axis} of `{name}`, of extents {dims:?}"))?;
    let range = split.range(*extent);

    Ok((
        name.to_owned(),
        vec![(axis, vec![(range.start as u64, range.len() as u64)])],
    ))
}

/// The part `split` of axis `axis` of the checkpoint's tensor `name`, as `loader` reads it: a
/// tensor of the checkpoint's own shards, or of the pipeline component its name starts with
/// ([`staged`]).
fn read_shard(
    loader: &WeightLoader<'_>,
    name: &str,
    part: (u32, Split),
    pinned: Option<DType>,
) -> Result<Tensor, String> {
    let (stage, named) = staged(loader.checkpoint(), &[(name.to_owned(), Vec::new())])?;
    let (tensor, _) = named.first().ok_or("a read of no parts")?;
    let dims = stage
        .tensor(tensor)
        .map(|stored| stored.shape.dims().to_vec())
        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
    let parts = [shard(tensor, &dims, part)?];
    let (shape, blocks) = concatenated(&parts, |_| Some(dims.clone()))?;
    let shape = Shape::from(shape);
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("reading a component's tensor: {error}"))?;

    pin(loader.root(), pinned)
        .load(
            tensor,
            &WeightSource::Blocks {
                parts: blocks,
                shape: shape.clone(),
            },
            WeightLayout::ROW_MAJOR,
            &shape,
            false,
        )
        .map_err(|error| format!("loading `{name}`: {error}"))
}

/// The entries `parts` names of the checkpoint's tensors, concatenated along their first axis,
/// read onto the device as stored or converted to `pinned`.
fn read_select(
    loader: &WeightLoader<'_>,
    parts: &[uniserve::base::Part],
    pinned: Option<DType>,
) -> Result<Tensor, String> {
    // A pipeline's tensor names its component first, whose stage holds it.
    let (stage, parts) = staged(loader.checkpoint(), parts)?;
    let loader = loader
        .reborrow(stage)
        .map_err(|error| format!("reading a component's tensor: {error}"))?;
    let (shape, blocks) = concatenated(&parts, |name| {
        stage
            .tensor(name)
            .map(|stored| stored.shape.dims().to_vec())
    })?;
    let shape = Shape::from(shape);
    let name = parts.first().map_or("", |(name, _)| name.as_str());

    pin(loader.root(), pinned)
        .load(
            name,
            &WeightSource::Blocks {
                parts: blocks,
                shape: shape.clone(),
            },
            WeightLayout::ROW_MAJOR,
            &shape,
            false,
        )
        .map_err(|error| format!("loading `{name}`: {error}"))
}

/// The extents of the entries `selection` names of a tensor of extents `dims`, and the blocks
/// of the tensor that hold them in row-major order ([`WeightSource::Blocks`]): along each axis
/// the selection lists, its runs `(start, length)` in their order, every other axis whole.
///
/// A block is rows of the second-to-last axis, each a run of the last: the last axis is read
/// whole or in one run, and the axes before the second-to-last one entry at a time.
///
/// # Errors
///
/// An axis the tensor does not have or names twice, a run outside its extent, or several runs
/// of the last axis.
fn selected(
    dims: &[usize],
    selection: &[(u32, Vec<(u64, u64)>)],
) -> Result<(Vec<usize>, Vec<PartBlock>), String> {
    let rank = dims.len();
    let mut runs: Vec<Vec<(u64, u64)>> = dims
        .iter()
        .map(|extent| vec![(0, *extent as u64)])
        .collect();
    let mut named = BTreeSet::new();
    for (axis, listed) in selection {
        let axis = *axis as usize;
        if axis >= rank || !named.insert(axis) {
            return Err(format!(
                "axis {axis} of a tensor of {rank} axes, or named twice"
            ));
        }
        if let Some((start, len)) = listed
            .iter()
            .find(|(start, len)| start + len > dims[axis] as u64)
        {
            return Err(format!(
                "entries {start}..{} of {}",
                start + len,
                dims[axis]
            ));
        }
        runs[axis] = listed.clone();
    }

    let extents: Vec<usize> = runs
        .iter()
        .map(|axis| axis.iter().map(|(_, len)| *len as usize).sum())
        .collect();
    let &[(column, columns)] = runs.last().map_or(&[][..], Vec::as_slice) else {
        return Err("the last axis is read whole or in one run".to_owned());
    };

    // Each axis's stride in elements of the stored tensor, row-major.
    let mut strides = vec![1u64; rank];
    for axis in (0..rank.saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * dims[axis + 1] as u64;
    }
    let row_stride = dims[rank - 1] as u64;

    // The entries of every axis before the second-to-last one, enumerated in row-major order;
    // a vector's one axis is its last, read as one row.
    let outer = rank.saturating_sub(2);
    let mut offsets = vec![0u64];
    for axis in 0..outer {
        let stride = strides[axis];
        offsets = offsets
            .iter()
            .flat_map(|offset| {
                runs[axis].iter().flat_map(move |(start, len)| {
                    (*start..start + len).map(move |entry| offset + entry * stride)
                })
            })
            .collect();
    }
    let rows: Vec<(u64, u64)> = match rank {
        1 => vec![(0, 1)],
        _ => runs[rank - 2].clone(),
    };

    let blocks = offsets
        .iter()
        .flat_map(|offset| {
            rows.iter().map(move |(start, len)| PartBlock {
                start: offset + start * row_stride + column,
                rows: *len,
                columns,
                row_stride,
            })
        })
        .collect();
    Ok((extents, blocks))
}

/// The blocks of stored tensors one read gathers, each by its tensor's name, in row-major order.
type StoredBlocks = Vec<(String, PartBlock)>;

/// The extents of the parts `parts` names of the checkpoint's tensors, concatenated along their
/// first axis, and the blocks of the stored tensors that hold them in row-major order
/// ([`WeightSource::Blocks`]); `dims` states a stored tensor's extents by name.
///
/// # Errors
///
/// No parts, a tensor `dims` knows nothing of, a part [`selected`] refuses, or parts whose
/// axes after the first differ.
fn concatenated(
    parts: &[uniserve::base::Part],
    dims: impl Fn(&str) -> Option<Vec<usize>>,
) -> Result<(Vec<usize>, StoredBlocks), String> {
    let mut extents: Option<Vec<usize>> = None;
    let mut blocks = Vec::new();
    for (name, selection) in parts {
        let stored =
            dims(name).ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        let (shape, held) = selected(&stored, selection)
            .map_err(|problem| format!("selecting `{name}`: {problem}"))?;
        extents = match extents {
            None => Some(shape),
            Some(mut sum) if sum.get(1..) == shape.get(1..) && !shape.is_empty() => {
                sum[0] += shape[0];
                Some(sum)
            }
            Some(sum) => {
                return Err(format!(
                    "`{name}` reads {shape:?} after parts of {sum:?}: their axes after the first \
                     differ"
                ));
            }
        };
        blocks.extend(held.into_iter().map(|block| (name.clone(), block)));
    }
    let extents = extents.ok_or("a read of no parts")?;
    Ok((extents, blocks))
}

/// A model's instance over extents alone: a tensor is its extents and element type, a
/// checkpoint's tensor is what its header states, and the base's kernels compute nothing but
/// what the forward shows of the keys and values it writes, its embeddings and its logits.
pub(crate) struct ShapeHost {
    tensors: Handles<(Vec<usize>, DType)>,
    checkpoint: std::sync::Arc<nn::Checkpoint>,
    /// Each attention layer's keys the model's forward writes, `[tokens, kv_heads, head_dim]`
    /// and their element type, by the context's name and the layer's index in it.
    pub(crate) keys: Keys,
    /// The same of the draft function's attention layers ([`ShapeHost::draft`]).
    pub(crate) draft_keys: Keys,
    /// Whether the call in progress is the draft function's.
    drafting: bool,
    /// The rows the forward copies into a context, `[tokens, width]` and their element type,
    /// by the context's name: the hidden rows a drafter reads.
    pub(crate) rows: BTreeMap<String, (Vec<usize>, DType)>,
    /// The embedding table's `[vocabulary, hidden]` and element type.
    pub(crate) embedding: Option<(Vec<usize>, DType)>,
    /// The vocabulary the logits span.
    pub(crate) vocabulary: Option<usize>,
    /// What the forward wrote of each overwritten context, by the context's name: each of its
    /// layers' fields, by the layer's index in the context, in the order the forward's calls
    /// wrote them.
    pub(crate) states: BTreeMap<String, BTreeMap<usize, Vec<StateField>>>,
    /// The experts of each routed block the forward's top-k selected over.
    pub(crate) experts: BTreeSet<usize>,
    /// The index keys each appended context's attention layers keep beside their keys and
    /// values, `(width, ratio)`, by the context's name.
    pub(crate) index_keys: BTreeMap<String, (usize, usize)>,
    /// The routed blocks of the decoder stack by module path, each with its experts.
    pub(crate) routed_blocks: BTreeMap<String, u32>,
    /// The ids before each entry the forward reads, `(width, fill)`.
    pub(crate) history: Option<(usize, usize)>,
    /// What the forward's routed blocks state of their experts: the router's experts, each
    /// token's routes and an expert's intermediate width on the rank; `None` for a model that
    /// routes none.
    pub(crate) routed: Option<ExpertShape>,
    /// The routed layers whose experts an expert group exchanges, in the forward's order.
    pub(crate) exchanged: Vec<ExchangedLayer>,
    /// The name `open` keeps each checkpoint read under ([`opened_key`], [`selected_key`]), by
    /// the handles that read and its views name.
    sources: HashMap<u32, String>,
    /// The handles of the stacks the `experts` operator read, which state the rank's width of
    /// each expert themselves.
    stacked: HashSet<u32>,
    /// The experts each routed block's slots hold, as [`TensorHost`] responds to them.
    order: ExpertOrder,
    /// The contexts lent to the forward in progress: the handle of the half a package writes
    /// each through, and its name.
    contexts: Vec<(u32, String)>,
    /// The record of the request whose `next` is asked ([`crate::package::Next`]), which the
    /// call's view names as request 0.
    pub(crate) record: Option<Record>,
    /// How the checkpoint stores its weights, read when a forward first asks
    /// ([`ShapeHost::scheme`]).
    representation: Option<Representation>,
}

impl ShapeHost {
    /// The host of a model opened from `checkpoint`.
    pub(crate) fn new(checkpoint: std::sync::Arc<nn::Checkpoint>) -> Self {
        Self {
            tensors: Handles::new(),
            checkpoint,
            keys: Keys::new(),
            draft_keys: Keys::new(),
            drafting: false,
            rows: BTreeMap::new(),
            embedding: None,
            vocabulary: None,
            states: BTreeMap::new(),
            experts: BTreeSet::new(),
            index_keys: BTreeMap::new(),
            routed_blocks: BTreeMap::new(),
            history: None,
            routed: None,
            exchanged: Vec::new(),
            sources: HashMap::new(),
            stacked: HashSet::new(),
            order: ExpertOrder::new(),
            contexts: Vec::new(),
            record: None,
            representation: None,
        }
    }

    /// How the checkpoint stores `weight`, as its declaration resolved against its shards states
    /// it ([`Declaration::resolve`]), read once.
    fn scheme(&mut self, weight: &str) -> Result<Scheme, String> {
        if self.representation.is_none() {
            let representation = Declaration::read(&self.checkpoint)
                .and_then(|declaration| declaration.resolve(&self.checkpoint))
                .map_err(|error| format!("the checkpoint's representation: {error}"))?;
            self.representation = Some(representation);
        }
        Ok(self
            .representation
            .as_ref()
            .map_or(Scheme::Dense, |representation| {
                representation.scheme(weight)
            }))
    }

    /// This host for a model whose routed blocks' experts are held in `order`.
    pub(crate) fn ordered(mut self, order: ExpertOrder) -> Self {
        self.order = order;
        self
    }

    /// Adopts `shaped`, a read `open` keeps under `key`, or a view of one.
    fn adopt_read(&mut self, shaped: (Vec<usize>, DType), key: Option<String>) -> u32 {
        let handle = self.tensors.adopt(shaped);
        if let Some(key) = key {
            self.sources.insert(handle, key);
        }
        handle
    }

    /// The name `open` keeps the read `handle` views under, and its extents.
    fn source(&self, handle: u32) -> Result<(String, Vec<usize>), String> {
        let key = self
            .sources
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("tensor {handle} is no read of the model's open"))?;
        Ok((key, self.shaped(handle)?.0.clone()))
    }

    /// Records what a routed block's call states of its experts: `experts` and `top` from its
    /// top-k, `intermediate` from its stacks.
    fn route(&mut self, experts: Option<u32>, top: Option<u32>, intermediate: Option<u32>) {
        let routed = self.routed.get_or_insert(ExpertShape {
            experts: 0,
            intermediate: 0,
            top: 0,
            encoded: false,
        });
        routed.experts = experts.unwrap_or(routed.experts);
        routed.top = top.unwrap_or(routed.top);
        routed.intermediate = intermediate.unwrap_or(routed.intermediate);
    }

    /// Lends the halves of a context named `name` for the call in progress: `(past, present)`,
    /// the handles of what earlier steps wrote and of what this one writes. The past of a
    /// context of rows is the rows the forward kept in it.
    pub(crate) fn lend_context(&mut self, name: &str) -> (u32, u32) {
        // The past of another context is one entry's length or slot.
        let (shape, dtype) = self
            .rows
            .get(name)
            .cloned()
            .unwrap_or((vec![1], DType::U32));
        let past = self.lend(&shape, dtype);
        let present = self.lend(&[0], DType::U8);
        self.contexts.push((present, name.to_owned()));
        (past, present)
    }

    /// States whether the calls that follow are the draft function's, whose attention layers'
    /// keys are recorded apart ([`ShapeHost::draft_keys`]).
    pub(crate) fn draft(&mut self, drafting: bool) {
        self.drafting = drafting;
    }

    /// The name of the context the package writes through `present`.
    fn context(&self, present: u32) -> Result<String, String> {
        self.contexts
            .iter()
            .find(|(handle, _)| *handle == present)
            .map(|(_, name)| name.clone())
            .ok_or_else(|| format!("tensor {present} is the half of no context"))
    }

    /// Records `field` of layer `layer` of the overwritten context the package writes through
    /// `present`.
    fn write_state(&mut self, present: u32, layer: u64, field: StateField) -> Result<(), String> {
        let name = self.context(present)?;
        let fields = self
            .states
            .entry(name)
            .or_default()
            .entry(layer as usize)
            .or_default();
        match fields.iter().position(|kept| kept.name == field.name) {
            Some(index) => fields[index] = field,
            None => fields.push(field),
        }
        Ok(())
    }

    /// Lends a tensor of `shape` and `dtype` for the call in progress.
    pub(crate) fn lend(&mut self, shape: &[usize], dtype: DType) -> u32 {
        self.tensors.lend((shape.to_vec(), dtype))
    }

    /// Ends the handles lent for the call that returned.
    pub(crate) fn end_call(&mut self) {
        self.contexts.clear();
        self.tensors.end_call();
    }

    fn shaped(&self, handle: u32) -> Result<&(Vec<usize>, DType), String> {
        self.tensors
            .get(handle)
            .ok_or_else(|| format!("no tensor is named {handle}"))
    }

    /// The extents and element types of what a kernel of the tensor library makes of
    /// `arguments`, as its operation states them; `None` for another operator.
    fn made(&self, operator: &str, arguments: &[Argument]) -> Result<Option<Vec<Shaped>>, String> {
        use Argument::{Float, Integer, Output, Read, Text};
        use uniserve::ops::binary::{EQ, GE, LT};

        let compares = |function: &u64| matches!(*function as usize, GE | LT | EQ);
        let one = |shaped: Shaped| Ok(Some(vec![shaped]));

        match (operator, arguments) {
            ("cast", [Read(x), Integer(code), Output]) => {
                let (shape, _) = self.shaped(*x)?;
                one((shape.clone(), dtype(*code as u32)?))
            }
            // Each time's embedding of `dim` FP32 features (`uniserve::ops::Sinusoidal`).
            ("sinusoidal", [Read(times), Integer(dim), Output]) => {
                let (shape, _) = self.shaped(*times)?;
                let count = shape.iter().product();
                one((vec![count, *dim as usize], DType::F32))
            }
            (
                "contiguous" | "to_device" | "affine" | "exp" | "silu" | "unary" | "clamp",
                [Read(x), ..],
            ) => one(self.shaped(*x)?.clone()),
            ("scalar", [Read(x), Integer(function), Float(_), Output]) => {
                let (shape, element) = self.shaped(*x)?.clone();
                let element = if compares(function) {
                    DType::U8
                } else {
                    element
                };
                one((shape, element))
            }
            ("binary", [Read(lhs), Read(rhs), Integer(function), Output]) => {
                let ((left, element), (right, _)) = (self.shaped(*lhs)?, self.shaped(*rhs)?);
                let shape = broadcast(left, right)?;
                let element = if compares(function) {
                    DType::U8
                } else {
                    *element
                };
                one((shape, element))
            }
            (
                "broadcast_add" | "broadcast_sub" | "broadcast_mul" | "broadcast_div",
                [Read(lhs), Read(rhs), Output],
            ) => {
                let ((left, element), (right, _)) = (self.shaped(*lhs)?, self.shaped(*rhs)?);
                one((broadcast(left, right)?, *element))
            }
            ("where_cond", [Read(mask), Read(on_true), Read(on_false), Output]) => {
                let (shape, element) = self.shaped(*on_false)?;
                let shape = broadcast(
                    &broadcast(&self.shaped(*mask)?.0, shape)?,
                    &self.shaped(*on_true)?.0,
                )?;
                one((shape, *element))
            }
            ("sum" | "mean", [Read(x), Integer(axis), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                if (*axis as usize) < shape.len() {
                    shape.remove(*axis as usize);
                }
                one((shape, element))
            }
            ("take", [Read(x), Read(indices), Integer(axis), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                let count = self.shaped(*indices)?.0.iter().product();
                if let Some(extent) = shape.get_mut(*axis as usize) {
                    *extent = count;
                }
                one((shape, element))
            }
            ("concat", [Integer(axis), inputs @ .., Output]) => {
                let mut joined: Option<Shaped> = None;
                for input in inputs {
                    let Read(handle) = input else {
                        return Err("a concatenation of something other than tensors".to_owned());
                    };
                    let (shape, element) = self.shaped(*handle)?;
                    match joined.as_mut() {
                        None => joined = Some((shape.clone(), *element)),
                        Some((total, _)) => {
                            if let (Some(sum), Some(extent)) =
                                (total.get_mut(*axis as usize), shape.get(*axis as usize))
                            {
                                *sum += extent;
                            }
                        }
                    }
                }
                Ok(joined.map(|shaped| vec![shaped]))
            }
            ("view_as", [Read(x), Integer(code), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                let target = dtype(*code as u32)?;
                let (from, to) = (
                    element.size_in_bytes().unwrap_or(1),
                    target.size_in_bytes().unwrap_or(1),
                );
                if let Some(last) = shape.last_mut() {
                    *last = *last * from / to;
                }
                one((shape, target))
            }
            ("broadcast_as" | "zeros", [_, Text(extents), ..]) => {
                let shape = extents
                    .split(',')
                    .filter(|extent| !extent.is_empty())
                    .map(|extent| {
                        extent
                            .parse::<usize>()
                            .map_err(|_| format!("{operator}: extents {extents}"))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let element = match arguments {
                    [_, _, Integer(code), Output] => dtype(*code as u32)?,
                    [Read(x), ..] => self.shaped(*x)?.1,
                    _ => DType::F32,
                };
                one((shape, element))
            }
            ("transpose", [Read(x), Integer(first), Integer(second), Output]) => {
                let (mut shape, element) = self.shaped(*x)?.clone();
                shape.swap(*first as usize, *second as usize);
                one((shape, element))
            }
            ("top_k", [Read(scores), Integer(k), Output, Output]) => {
                let (shape, element) = self.shaped(*scores)?;
                let rows = shape.first().copied().unwrap_or(1);
                Ok(Some(vec![
                    (vec![rows, *k as usize], *element),
                    (vec![rows, *k as usize], DType::U32),
                ]))
            }
            ("index_scores", [Read(query), ..]) => {
                let tokens = self.shaped(*query)?.0.first().copied().unwrap_or(1);
                one((vec![tokens, 1], DType::F32))
            }
            ("indexed_attention", [Read(query), ..]) => one(self.shaped(*query)?.clone()),
            ("apply_rotary_emb", [Read(x), Read(_), Read(_), Output]) => {
                let (shape, element) = self.shaped(*x)?.clone();
                one((shape, element))
            }
            // The factors of each token's coordinates, `[tokens, pairs]` FP32 each.
            ("rotary_factors", [Read(positions), Read(inv_freq), _, _, Output, Output]) => {
                let tokens = self.shaped(*positions)?.0.last().copied().unwrap_or(1);
                let pairs = self.shaped(*inv_freq)?.0.first().copied().unwrap_or(1);
                let factors = (vec![tokens, pairs], DType::F32);
                Ok(Some(vec![factors.clone(), factors]))
            }
            _ => Ok(None),
        }
    }
}

/// The extents two operands of extents `left` and `right` broadcast to, NumPy's rule.
fn broadcast(left: &[usize], right: &[usize]) -> Result<Vec<usize>, String> {
    let rank = left.len().max(right.len());
    let extent = |shape: &[usize], axis: usize| {
        (axis + shape.len())
            .checked_sub(rank)
            .map_or(1, |index| shape[index])
    };

    (0..rank)
        .map(|axis| match (extent(left, axis), extent(right, axis)) {
            (a, b) if a == b || b == 1 => Ok(a),
            (1, b) => Ok(b),
            (a, b) => Err(format!(
                "extents {left:?} and {right:?} do not broadcast ({a}, {b})"
            )),
        })
        .collect()
}

impl Host for ShapeHost {
    fn checkpoint_file(&mut self, _checkpoint: u32, name: &str) -> Result<Vec<u8>, String> {
        Files::of(&self.checkpoint).read(name)
    }

    fn checkpoint_holds(&mut self, _checkpoint: u32, name: &str) -> Result<bool, String> {
        Ok(holds(&self.checkpoint, name))
    }

    /// A pipeline's component over extents alone, as the scheduler's model and a profile run
    /// open it: whole, since no rank's block places it here.
    fn checkpoint_mesh(&mut self, _checkpoint: u32, component: &str) -> Result<DeviceMesh, String> {
        match Files::of(&self.checkpoint).holds(component) {
            true => Ok(DeviceMesh::WHOLE),
            false => Err(format!("the checkpoint has no component `{component}`")),
        }
    }

    fn request_field(&mut self, request: u64, field: u32) -> u64 {
        let record = self.record.as_ref().filter(|_| request == 0);
        record_field(record, field)
    }

    fn request_extra(&mut self, request: u64, name: &str) -> Option<String> {
        self.record
            .as_ref()
            .filter(|_| request == 0)?
            .extra
            .get(name)
            .cloned()
    }

    fn checkpoint_tensor(
        &mut self,
        _checkpoint: u32,
        name: &str,
        axis: u32,
        split: Split,
    ) -> Result<u32, String> {
        let (mut dims, dtype) = extents(&self.checkpoint, name)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))?;
        if split.parts > 1 {
            let (_, selection) = shard(name, &dims, (axis, split))?;
            for (axis, runs) in selection {
                dims[axis as usize] = runs.iter().map(|(_, len)| *len as usize).sum();
            }
        }

        let key = opened_key(name, axis, split);
        Ok(self.adopt_read((dims, dtype), Some(key)))
    }

    fn expert_order(&mut self, block: &str) -> Vec<u32> {
        self.order.get(block).cloned().unwrap_or_default()
    }

    /// A collective over extents alone: its tensors keep their extents.
    fn all_reduce(&mut self, _axis: Axis, tensor: u32) -> Result<(), String> {
        self.shaped(tensor).map(drop)
    }

    fn all_gather(&mut self, _axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        self.shaped(send)?;
        self.shaped(receive).map(drop)
    }

    fn all_to_all(&mut self, _axis: Axis, send: u32, receive: u32) -> Result<(), String> {
        self.shaped(send)?;
        self.shaped(receive).map(drop)
    }

    fn broadcast(&mut self, _axis: Axis, tensor: u32, _root: u32) -> Result<u32, String> {
        let shaped = self.shaped(tensor)?.clone();
        Ok(self.tensors.adopt(shaped))
    }

    /// A copy into a context's present half keeps the rows copied there: the hidden rows a
    /// drafter reads.
    fn copy(&mut self, to: u32, from: u32) -> Result<(), String> {
        let context = self.context(to)?;
        let rows = self.shaped(from)?.clone();
        self.rows.insert(context, rows);
        Ok(())
    }

    fn checkpoint_select(
        &mut self,
        _checkpoint: u32,
        parts: &[uniserve::base::Part],
    ) -> Result<u32, String> {
        let (shape, _) = concatenated(parts, |name| {
            extents(&self.checkpoint, name).map(|(dims, _)| dims)
        })?;
        let (first, _) = parts.first().ok_or("a read of no parts")?;
        let (_, dtype) = extents(&self.checkpoint, first)
            .ok_or_else(|| format!("the checkpoint holds no tensor `{first}`"))?;

        Ok(self.adopt_read((shape, dtype), Some(selected_key(parts))))
    }

    fn tensor_shape(&mut self, tensor: u32) -> Result<Vec<u64>, String> {
        let (shape, _) = self.shaped(tensor)?;
        Ok(shape.iter().map(|extent| *extent as u64).collect())
    }

    fn tensor_dtype(&mut self, tensor: u32) -> Result<u32, String> {
        let (_, element) = self.shaped(tensor)?;
        code(*element)
    }

    fn tensor_temporary(&mut self, shape: &[u64], element: u32) -> Result<u32, String> {
        let shape = shape.iter().map(|extent| *extent as usize).collect();
        Ok(self.tensors.adopt((shape, dtype(element)?)))
    }

    fn tensor_host(&mut self, shape: &[u64], element: u32, _bytes: &[u8]) -> Result<u32, String> {
        let shape = shape.iter().map(|extent| *extent as usize).collect();
        Ok(self.tensors.adopt((shape, dtype(element)?)))
    }

    fn tensor_release(&mut self, tensor: u32) {
        self.tensors.release(tensor);
    }

    fn tensor_reshape(&mut self, tensor: u32, shape: &[u64]) -> Result<u32, String> {
        let (old, element) = self.shaped(tensor)?.clone();
        let shape: Vec<usize> = shape.iter().map(|extent| *extent as usize).collect();
        if old.iter().product::<usize>() != shape.iter().product::<usize>() {
            return Err(format!("{old:?} viewed as {shape:?}"));
        }
        let key = self.sources.get(&tensor).cloned();
        Ok(self.adopt_read((shape, element), key))
    }

    fn tensor_narrow(
        &mut self,
        tensor: u32,
        axis: u32,
        start: u64,
        len: u64,
    ) -> Result<u32, String> {
        let (mut shape, element) = self.shaped(tensor)?.clone();
        let rank = shape.len();
        let extent = shape
            .get_mut(axis as usize)
            .ok_or_else(|| format!("a tensor of {rank} axes has no axis {axis}"))?;
        if start + len > *extent as u64 {
            return Err(format!("entries {start}..{} of {extent}", start + len));
        }
        *extent = len as usize;
        Ok(self.tensors.adopt((shape, element)))
    }

    /// A kernel's module over extents alone: nothing is compiled or launched.
    fn module(&mut self, _message: &[u8]) -> Result<u32, String> {
        Ok(0)
    }

    fn launch(
        &mut self,
        _module: u32,
        _grid: [u64; 3],
        _arguments: &[Argument],
    ) -> Result<(), String> {
        Ok(())
    }

    fn call(&mut self, key: &str, arguments: &[Argument]) -> Result<Vec<u32>, String> {
        let operator = key.split('/').next().unwrap_or(key);
        match (operator, arguments) {
            ("load", [Argument::Read(stored), Argument::Output]) => {
                let key = self.sources.get(stored).cloned();
                let stored = self.shaped(*stored)?.clone();
                Ok(vec![self.adopt_read(stored, key)])
            }
            ("inv_freq", [_, Argument::Integer(dim), Argument::Output]) => Ok(vec![
                self.tensors.adopt((vec![*dim as usize / 2], DType::F32)),
            ]),
            ("embedding", [_, Argument::Read(table), _, _]) => {
                self.embedding = Some(self.shaped(*table)?.clone());
                Ok(Vec::new())
            }
            (
                "paged_attention",
                [
                    _,
                    Argument::Read(key),
                    _,
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    ..,
                ],
            ) => {
                let shaped = self.shaped(*key)?.clone();
                let context = self.context(*present)?;
                let keys = match self.drafting {
                    true => &mut self.draft_keys,
                    false => &mut self.keys,
                };
                keys.entry(context)
                    .or_default()
                    .insert(*layer as usize, shaped);
                Ok(Vec::new())
            }
            // Keys and values written apart from the attention that reads them.
            (
                "kv_write",
                [
                    Argument::Read(key),
                    _,
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                ],
            ) => {
                let shaped = self.shaped(*key)?.clone();
                let context = self.context(*present)?;
                let keys = match self.drafting {
                    true => &mut self.draft_keys,
                    false => &mut self.keys,
                };
                keys.entry(context)
                    .or_default()
                    .insert(*layer as usize, shaped);
                Ok(Vec::new())
            }

            // The index keys a context's attention layers keep: one key of `width` for every
            // `ratio` positions. Over extents, a plane of one page of one group, one entry's
            // table of one page, and one token's slot.
            (
                "index_keys",
                [
                    _,
                    Argument::Write(present),
                    _,
                    Argument::Integer(width),
                    Argument::Integer(ratio),
                    ..,
                ],
            ) => {
                let context = self.context(*present)?;
                let (width, ratio) = (*width as usize, *ratio as usize);
                self.index_keys.insert(context, (width, ratio));
                let element = self
                    .embedding
                    .as_ref()
                    .map_or(DType::BF16, |(_, element)| *element);

                Ok(vec![
                    self.tensors.adopt((vec![1, 1, width], element)),
                    self.tensors.adopt((vec![1, 1], DType::U32)),
                    self.tensors.adopt((vec![1], DType::I32)),
                ])
            }

            // A ring of raw index keys and their rotary coordinates, `capacity` rows a slot,
            // kept whole by groups of `group` rows.
            (
                "ring",
                [
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    Argument::Integer(capacity),
                    Argument::Integer(group),
                    Argument::Integer(width),
                    Argument::Integer(code),
                    Argument::Integer(axes),
                    ..,
                ],
            ) => {
                let (capacity, _) = (*capacity as usize, *group);
                let element = dtype(*code as u32)?;
                let lanes = ring_lanes(*axes as usize);
                for (name, dims, element) in [
                    (RING_KEYS, vec![capacity, *width as usize], element),
                    (RING_POSITIONS, vec![capacity, lanes], DType::I32),
                ] {
                    let field = StateField {
                        name,
                        dtype: element,
                        dims,
                    };
                    self.write_state(*present, *layer, field)?;
                }

                Ok(vec![
                    self.tensors
                        .adopt((vec![1, capacity, *width as usize], element)),
                    self.tensors.adopt((vec![1, capacity, lanes], DType::I32)),
                ])
            }

            ("token_history", [Argument::Integer(width), Argument::Integer(fill), _]) => {
                self.history = Some((*width as usize, *fill as usize));
                Ok(vec![
                    self.tensors.adopt((vec![1, *width as usize], DType::U32)),
                ])
            }

            (
                "experts",
                [
                    Argument::Text(list),
                    Argument::Text(projections),
                    _,
                    Argument::Text(block),
                    Argument::Integer(first),
                    Argument::Integer(held),
                    Argument::Integer(first_column),
                    Argument::Integer(columns),
                    ..,
                ],
            ) => {
                // Each projection's stacks are its stored matrices, one an expert: dense
                // `[rows, columns]`, or packed bytes of two codes `[rows, columns / 2]`, at the
                // rank's block of every expert's width, a packed block padded to whole tiles of
                // the packed products.
                let names: Vec<&str> = projections.split(',').collect();
                let window = held_experts(&self.order, block, *first as usize, *held as usize);
                let first_expert = window.first().copied().unwrap_or(0);
                let stored = |module: &str| {
                    let name = format!("{list}.{first_expert}.{module}.weight");
                    self.checkpoint
                        .tensor(&name)
                        .map(|stored| (stored.shape.dims().to_vec(), stored.dtype))
                        .ok_or_else(|| format!("the checkpoint holds no tensor `{name}`"))
                };
                let (&[up, _, down], held) = (names.as_slice(), *held as usize) else {
                    return Err(format!("{key}: projections `{projections}`"));
                };
                let ((up_dims, element), (down_dims, _)) = (stored(up)?, stored(down)?);
                let (&[rows, inputs], &[hidden, _]) = (up_dims.as_slice(), down_dims.as_slice())
                else {
                    return Err(format!(
                        "{key}: projections of {up_dims:?} and {down_dims:?}"
                    ));
                };
                // Packed codes are a calibrated export's encoded products, whose stacks are padded
                // to whole tiles and whose exchange encodes its rows, or a weight-only export's,
                // which its products decode as they are stored.
                let weight_only = self.scheme(&format!("{list}.{first_expert}.{up}.weight"))?
                    == Scheme::Nvfp4WeightOnly;
                let packed = element == DType::U8 && !weight_only;
                let share = *columns as usize;
                let width = match (share < rows, packed) {
                    (true, true) => packed_width(share as u32) as usize,
                    _ => share,
                };
                // A packed row holds two codes a byte.
                let down_width = match element == DType::U8 {
                    true => width / 2,
                    false => width,
                };

                let span = *first_column as u32..(*first_column + *columns) as u32;
                let up_gate = self.adopt_read(
                    (vec![held, 2 * width, inputs], element),
                    Some(stack_key(list, "up_gate", &window, &span)),
                );
                let down = self.adopt_read(
                    (vec![held, hidden, down_width], element),
                    Some(stack_key(list, "down", &window, &span)),
                );
                // The width the rank holds of each expert, unpadded, and whether its products
                // read packed codes.
                self.stacked.extend([up_gate, down]);
                self.route(None, None, Some(share as u32));
                if let Some(routed) = self.routed.as_mut() {
                    routed.encoded = packed;
                }
                Ok(vec![up_gate, down])
            }

            ("vocab_unpad", [_, Argument::Integer(vocabulary), _, _]) => {
                self.vocabulary = Some(*vocabulary as usize);
                Ok(Vec::new())
            }

            // A view laid out again, and a gated product, are of the extents of what they read.
            ("contiguous", [Argument::Read(x), Argument::Output])
            | ("act_and_mul", [_, Argument::Read(x), _, _, Argument::Output]) => {
                let shaped = self.shaped(*x)?.clone();
                Ok(vec![self.tensors.adopt(shaped)])
            }

            (
                "topk_softmax",
                [
                    Argument::Read(scores),
                    Argument::Integer(top),
                    _,
                    Argument::Text(block),
                    ..,
                ],
            ) => {
                let experts = self.shaped(*scores)?.0.get(1).copied().unwrap_or(0);
                self.experts.insert(experts);
                // A block of the decoder stack is named by its module path; one outside it
                // (a drafter's) by none.
                if !block.is_empty() {
                    self.routed_blocks.insert(block.clone(), experts as u32);
                }
                self.route(Some(experts as u32), Some(*top as u32), None);
                Ok(Vec::new())
            }

            // An expert's intermediate width on the rank: half the rows of its stacked first
            // projection.
            ("gather_gemm", [_, Argument::Read(up_gate), .., Argument::Output]) => {
                // Stacks the `experts` operator read stated their width, which their packed
                // products may pad.
                if !self.stacked.contains(up_gate) {
                    let width = self.shaped(*up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                    self.route(None, None, Some(width as u32));
                }
                Ok(vec![0])
            }

            // A layer an expert group exchanges: what a step with no tokens of the rank's own
            // computes of it.
            (
                "expert_exchange",
                [
                    _,
                    _,
                    _,
                    Argument::Read(up_gate),
                    Argument::Read(down),
                    Argument::Integer(experts),
                    Argument::Integer(code),
                    _,
                ],
            ) => {
                if !self.stacked.contains(up_gate) {
                    let width = self.shaped(*up_gate)?.0.get(1).copied().unwrap_or(0) / 2;
                    self.route(None, None, Some(width as u32));
                }
                let (up_gate, down) = (self.source(*up_gate)?, self.source(*down)?);
                // A draft's layers run in no step of an expert group: a group does not speculate.
                if !self.drafting {
                    self.exchanged
                        .push((up_gate, down, *experts as usize, *code));
                }
                Ok(Vec::new())
            }

            // The window of a convolution's last inputs: the inputs before a token, `[(width −
            // 1) · dilation, channels]` in the inputs' type.
            (
                "causal_conv1d",
                [
                    Argument::Read(x),
                    Argument::Read(weight),
                    _,
                    Argument::Integer(dilation),
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    _,
                ],
            ) => {
                let (inputs, element) = self.shaped(*x)?.clone();
                let (taps, _) = self.shaped(*weight)?.clone();
                let (&[_, channels], &[_, width]) = (inputs.as_slice(), taps.as_slice()) else {
                    return Err(format!(
                        "{key}: inputs of {inputs:?} and taps of {taps:?}, [tokens, channels] \
                         and [channels, width] expected"
                    ));
                };
                let history = width.saturating_sub(1) * *dilation as usize;
                let field = StateField {
                    name: WINDOW,
                    dtype: element,
                    dims: vec![history, channels],
                };
                self.write_state(*present, *layer, field)?;
                Ok(Vec::new())
            }

            // A delta rule's matrices: one FP32 `key_dim × value_dim` matrix a value head.
            (
                "gated_delta_rule",
                [
                    Argument::Read(query),
                    _,
                    Argument::Read(value),
                    _,
                    _,
                    _,
                    _,
                    Argument::Integer(order),
                    _,
                    Argument::Write(present),
                    Argument::Integer(layer),
                    _,
                ],
            ) => {
                let (queries, _) = self.shaped(*query)?.clone();
                let (values, _) = self.shaped(*value)?.clone();
                let (&[_, _, key_dim], &[_, heads, value_dim]) =
                    (queries.as_slice(), values.as_slice())
                else {
                    return Err(format!(
                        "{key}: queries of {queries:?} and values of {values:?}, [tokens, heads, \
                         dim] expected"
                    ));
                };
                let dims = match state_axes(*order)? {
                    StateAxes::KeyValue => vec![heads, key_dim, value_dim],
                    StateAxes::ValueKey => vec![heads, value_dim, key_dim],
                };
                let field = StateField {
                    name: MATRICES,
                    dtype: DType::F32,
                    dims,
                };
                self.write_state(*present, *layer, field)?;
                Ok(Vec::new())
            }
            // A kernel of the tensor library makes tensors of the extents its operation states;
            // every other kernel writes tensors whose extents the package declared.
            _ => match self.made(operator, arguments)? {
                Some(made) => Ok(made
                    .into_iter()
                    .map(|shaped| self.tensors.adopt(shaped))
                    .collect()),
                None => Ok(arguments
                    .iter()
                    .filter(|argument| matches!(argument, Argument::Output))
                    .map(|_| 0)
                    .collect()),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::path::PathBuf;

    use registry::Host;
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

        let handle = host
            .checkpoint_tensor(0, "layers.0.mlp.down_proj.weight", 0, Split::WHOLE)
            .expect("a weight the first open read");
        assert_eq!(host.brought(handle, None).unwrap().dims(), [2, 3]);

        // A weight the first open did not read needs the loader a reopened host has none of.
        let refused = host.checkpoint_tensor(0, "layers.1.mlp.down_proj.weight", 0, Split::WHOLE);
        assert!(refused.is_err());
    }
}
