//! The sparse layer ([`SparseLayer`]): one step of a decoder layer of indexed sparse attention and
//! a sparse MoE over four hyper-connected streams, split over the ranks of a tensor-parallel axis,
//! and the open-time packs of its weights ([`PackDenseTiles`], [`PackStreamGates`],
//! [`PackExperts`]).
//!
//! The kernels are one native module (`kernels/qsa/sparse_layer.cu`) whose entry runs one stage
//! of a step a launch, built once for each rank shape the layer runs at ([`SparseShape`]: the
//! axis's ranks, a rank's query heads and its intermediate columns of each expert). A step of four rows (four tokens, or fewer padded to four) runs every
//! product in the module's four-row kernels; any other step runs its dense products through the
//! runtime's [`Gemm`] between the stages, and the cache write through the runtime's [`KvWrite`]:
//!
//! ```text
//! HYPER_NORM [HYPER_LOW HYPER_MIX]                     the attention block's hyper-connection
//! PROJECT | gemm   PREPARE   kv_write   ATTEND          the attention block
//! OUTPUT                                                its output projection, all-reduced
//! HYPER_NORM [HYPER_LOW HYPER_MIX]                     the MoE block's hyper-connection
//! [gemm] EXPERTS COMBINE                                the MoE block, all-reduced
//! ```
//!
//! Both all-reduces run inside the module's kernels, as FlashInfer's one-shot Lamport exchange,
//! through the operator's own symmetric buffer (`BUFFER`): three rotating buffers of a step's
//! largest exchange filled with the sentinel `0x8000_0000`, and the protocol's state words in the
//! buffer's local memory, whose zeros are the protocol's initial state.

use hlse::compute::{self, Arg, Grid, Module, Source, Value, collective};
use hlse::context;
use hlse::kernel::{Kernel, call};
use hlse::mesh::Axis;
use hlse::primitives::{Gemm, GemmArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};
use layers::ops::{
    INDEX_KEYS, KEYS, KvWrite, KvWriteArgs, PackDenseTiles, PackDenseTilesArgs, PackExperts,
    PackExpertsArgs, PackStreamGates, PackStreamGatesArgs, RING_KEYS, RING_POSITIONS,
    SPARSE_GATE_RANK, SPARSE_HIDDEN, SPARSE_STREAMS, SparseLayer, SparseLayerArgs,
    SparseLayerAttention, SparseLayerAttentionArgs, SparseShape, VALUES,
};

use crate::{expect_contiguous, require_sm10x};

/// The module: its build module, its translation units and every file they include.
const SOURCE: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "qsa/sparse_layer_build.py"),
        kernel_file!("sparse_layer.cu", "qsa/sparse_layer.cu"),
        kernel_file!("sparse_layer.h", "qsa/sparse_layer.h"),
        kernel_file!("fp4.h", "qsa/fp4.h"),
        kernel_file!("shape.h", "qsa/shape.h"),
        kernel_file!("fp4_smalln.cu", "qsa/fp4_smalln.cu"),
        kernel_file!("fp4_fused.cu", "qsa/fp4_fused.cu"),
        kernel_file!("common.cuh", "qsa/common.cuh"),
        kernel_file!("lamport.cuh", "qsa/lamport.cuh"),
        kernel_file!("dense.cuh", "qsa/dense.cuh"),
        kernel_file!("hyper.cuh", "qsa/hyper.cuh"),
        kernel_file!("moe.cuh", "qsa/moe.cuh"),
        kernel_file!("indexer.cuh", "qsa/indexer.cuh"),
        kernel_file!("select.cuh", "qsa/select.cuh"),
        kernel_file!("attention.cuh", "qsa/attention.cuh"),
        kernel_file!("pack.cuh", "qsa/pack.cuh"),
        kernel_file!(
            "vendor/vllm/topk_histogram_4096.cuh",
            "qsa/vendor/vllm/topk_histogram_4096.cuh"
        ),
        kernel_file!(
            "vendor/vllm/topk_histogram_4096_overflow.cuh",
            "qsa/vendor/vllm/topk_histogram_4096_overflow.cuh"
        ),
    ],
    module: "build",
};

/// The operator's symmetric buffer: its name, three Lamport buffers of the largest exchange (256
/// rows of every rank's 2560 BF16 features: 5 MiB each at four ranks, 10 MiB at eight), and the
/// 16 state words of the protocol.
const BUFFER: &str = "fused-layers/qsa";
const STATE_BYTES: usize = 64;

/// The bytes of the three Lamport buffers of an axis of `ranks` ranks.
const fn lamport_bytes(ranks: usize) -> usize {
    3 * MAX_ROWS * ranks * SPARSE_HIDDEN * 2
}

/// The most tokens a step holds, the fewest rows a step runs (fewer tokens are padded).
const MAX_ROWS: usize = 256;
const FOUR: usize = 4;

/// Widths of the layer: a head, an index head, the experts and a route's.
const HEAD: usize = 256;
const INDEX_HEAD: usize = 128;
const EXPERTS: usize = 512;
const TOP: usize = 10;

/// The layer's shape at an axis of `ranks` ranks, or the refusal of `operator` naming the shapes
/// the module is built for.
fn shape_of(operator: &str, ranks: usize) -> Result<SparseShape> {
    SparseShape::of_ranks(ranks).ok_or_else(|| {
        Error::new(format!(
            "{operator}: the layer's module is built for {:?} ranks, and the axis has {ranks}",
            SparseShape::SUPPORTED.map(|shape| shape.ranks)
        ))
    })
}

/// The module of `shape` (its constants, `sparse_layer_build.py`).
fn module_of(shape: SparseShape) -> Result<Module> {
    compute::module(
        SOURCE,
        &[
            ("ranks", Value::from(shape.ranks)),
            ("heads", Value::from(shape.heads)),
            ("columns", Value::from(shape.columns)),
        ],
    )
}

/// The 128-row segments of an expert's first product at `shape`: its gate and up rows, 64 of each
/// a segment, its columns padded with zeros to a multiple of 64 (`kernels/qsa/shape.h`).
const fn expert_segments(shape: SparseShape) -> usize {
    shape.columns.div_ceil(64)
}

/// The positions a compressed index key stands for, and the width of a token's selection.
const COMPRESS: usize = 4;
const SELECTION: usize = 2052;

/// The selection widths the module's histogram and radix selectors serve (`sparse_layer.cu`).
const HISTOGRAM_COLUMNS: usize = 20480;
const RADIX_WIDE_COLUMNS: usize = 65_536;
const RADIX_COLUMNS: usize = 262_144;

/// Top-k selection algorithms (`hlse_sparse_layer_select_mode`, `sparse_layer.h`).
const SELECT_HISTOGRAM: usize = 1;
const SELECT_RADIX: usize = 2;
const SELECT_PARTITION: usize = 3;

/// Split-K factor for multi-row hyper-connection down projection (`Stage::HyperLow`).
const fn hc_k_splits(rows: usize) -> usize {
    if rows <= 16 {
        10
    } else if rows > 64 && rows <= 128 {
        20
    } else {
        16
    }
}

/// Cluster block count for the radix selector (sole planner; CUDA validates and dispatches on it).
const fn radix_parts(columns: usize, chunk: usize) -> usize {
    if columns <= 16_384 {
        4
    } else if columns <= 32_768 {
        if chunk <= 8 {
            8
        } else if chunk <= 32 {
            4
        } else {
            2
        }
    } else if columns <= 65_536 {
        if chunk <= 8 {
            16
        } else if chunk <= 16 {
            8
        } else {
            4
        }
    } else {
        16
    }
}

/// The module's stages (`hlse_sparse_layer_stage`, `sparse_layer.h`), contiguous `1..=14`.
#[derive(Clone, Copy)]
enum Stage {
    PackFirst = 1,
    PackSecond = 2,
    PackDense = 3,
    PackStreamGates = 4,
    PackScales = 5,
    HyperNorm = 6,
    HyperLow = 7,
    HyperMix = 8,
    Project = 9,
    Prepare = 10,
    Attend = 11,
    Output = 12,
    Experts = 13,
    Combine = 14,
}

/// The fields of `hlse_sparse_layer_call` in declaration order (`sparse_layer.h`); a launch
/// states every one, zero where its stage reads none.
#[derive(Clone, Copy)]
enum Field {
    Stage,
    Rows,
    Tokens,
    Multiprocessors,
    HcHidden,
    HcBlock,
    HcLogits,
    HcLogitsStride,
    HcNorm,
    HcDown,
    HcUpTiles,
    HcNext,
    HcNormed,
    HcProduct,
    HcLow,
    HcInjection,
    HcMixed,
    HcKSplits,
    BlockInput,
    Projected,
    QkvTiles,
    QNorm,
    KNorm,
    IndexQNorm,
    IndexKNorm,
    InvFreq,
    Position,
    Entry,
    StateEntry,
    Live,
    Leading,
    Trailing,
    Query,
    IndexQuery,
    Key,
    Value,
    KeyWritten,
    ValueWritten,
    IndexKeys,
    IndexStride,
    GroupsPerBlock,
    IndexTables,
    IndexWidth,
    IndexWritten,
    Slots,
    RingKeys,
    RingPositions,
    RingKeyPages,
    RingPositionPages,
    TokenKeyPages,
    TokenPositionPages,
    Capacity,
    Lanes,
    Axes,
    Scores,
    Columns,
    TopScores,
    TopIndices,
    TopWidth,
    Chosen,
    SelectScratch,
    SelectMode,
    ShardAttend,
    RadixParts,
    AttentionSplits,
    KvKeys,
    KvValues,
    KeyScales,
    ValueScales,
    KvStride,
    Page,
    KvTables,
    KvWidth,
    KvDtype,
    KvBlocks,
    Partial,
    Lse,
    Attended,
    OTiles,
    ReduceInput,
    ReduceOutput,
    Unicast,
    Multicast,
    Local,
    RegionBytes,
    Rank,
    Ranks,
    GateTiles,
    FuseRouter,
    Logits,
    Counts,
    Active,
    RouteRows,
    RouteSlots,
    SlotExperts,
    SlotIndices,
    RouteWeights,
    RouteScales,
    SharedMid,
    Quantized,
    QuantizedScales,
    FirstTiles,
    FirstStream,
    SecondTiles,
    FirstScales,
    SecondScales,
    ExpertPartials,
    Routed,
    SharedDown,
    Combined,
    PackSource,
    PackScales,
    PackOutput,
    PackOutputScales,
    PackTiles,
    PackStream,
    PackScratch,
    PackInputScale,
    PackIntermediateScale,
    PackRows,
    PackColumns,
    RingOverride,
}

/// The number of fields.
const FIELDS: usize = Field::RingOverride as usize + 1;

/// One launch of the module: every field zero until a stage states it.
struct Launch<'a> {
    arguments: Vec<Arg<'a>>,
}

impl<'a> Launch<'a> {
    fn new(stage: Stage) -> Self {
        let mut arguments: Vec<Arg<'a>> = (0..FIELDS).map(|_| Arg::from(0usize)).collect();
        arguments[Field::Stage as usize] = Arg::from(stage as usize);
        Self { arguments }
    }

    fn read(mut self, field: Field, tensor: &'a Tensor) -> Self {
        self.arguments[field as usize] = Arg::Read(tensor);
        self
    }

    fn write(mut self, field: Field, tensor: &'a mut Tensor) -> Self {
        self.arguments[field as usize] = Arg::Write(tensor);
        self
    }

    /// A tensor the stage may read where it is bound, zero where it is not.
    fn bound(self, field: Field, tensor: &'a Tensor) -> Self {
        match tensor.is_bound() {
            true => self.read(field, tensor),
            false => self,
        }
    }

    /// A tensor the stage may write where it is bound, zero where it is not.
    fn bound_mut(self, field: Field, tensor: &'a mut Tensor) -> Self {
        match tensor.is_bound() {
            true => self.write(field, tensor),
            false => self,
        }
    }

    fn integer(mut self, field: Field, value: usize) -> Self {
        self.arguments[field as usize] = Arg::from(value);
        self
    }

    /// The step's extents: its rows, its tokens and the device's multiprocessors.
    fn step(self, rows: usize, tokens: usize, multiprocessors: usize) -> Self {
        self.integer(Field::Rows, rows)
            .integer(Field::Tokens, tokens)
            .integer(Field::Multiprocessors, multiprocessors)
    }

    fn run(mut self, module: &Module) -> Result<()> {
        compute::launch(module, Grid::linear(1), &mut self.arguments)
    }

    /// Launches a stage that meets the axis's other ranks through the symmetric buffer.
    fn run_along(mut self, axis: Axis, module: &Module) -> Result<()> {
        collective::launch(axis, module, Grid::linear(1), &mut self.arguments)
    }
}

/// `out = input · weightᵀ` through the runtime's GEMM, into a `[rows, n]` temporary of `dtype`.
fn product(input: &Tensor, weight: &Tensor, dtype: DType) -> Result<Tensor> {
    let mut out = Tensor::temporary(&[input.len(), weight.len()], dtype);
    call::<Gemm>(GemmArgs::nxk(input, weight, &mut out))?;
    Ok(out)
}

/// The elements between two blocks of a field of an appended context, each block's entries
/// contiguous.
fn block_stride(name: &str, blocks: &Tensor, entry: usize) -> Result<usize> {
    let shape = blocks.shape();
    let strides = blocks.strides();
    let inner: usize = shape.iter().skip(1).product();
    if shape.len() < 2
        || strides.last() != Some(&1)
        || inner != shape[1] * entry
        || strides[1] != entry
    {
        return Err(Error::new(format!(
            "sparse_layer: the {name} are {shape:?} at strides {strides:?}: blocks of contiguous \
             entries of {entry} elements expected"
        )));
    }
    Ok(strides[0])
}

/// A hyper-connection's tensors of one step.
struct Hyper {
    next: Tensor,
    normed: Tensor,
    low: Tensor,
    injection: Tensor,
    mixed: Tensor,
}

impl Hyper {
    fn new(rows: usize) -> Self {
        let width = SPARSE_STREAMS * SPARSE_HIDDEN;
        Self {
            next: Tensor::temporary(&[rows, width], DType::Bf16),
            normed: Tensor::temporary(&[rows, width], DType::Bf16),
            low: Tensor::temporary(&[rows, SPARSE_GATE_RANK], DType::Bf16),
            injection: Tensor::temporary(&[rows, SPARSE_STREAMS], DType::Bf16),
            mixed: Tensor::temporary(&[rows, SPARSE_HIDDEN], DType::Bf16),
        }
    }
}

/// What a hyper-connection reads: the streams, the optional pending block output and combine
/// logits (`None` when nothing is pending), and its weights (norm gains, down projection, up
/// projection and its four-row tiles).
struct HyperInputs<'t> {
    hidden: &'t Tensor,
    pending: Option<(&'t Tensor, &'t Tensor)>,
    norm: &'t Tensor,
    down: &'t Tensor,
    up_tiles: &'t Tensor,
}

/// The step's extents as every stage reads them.
#[derive(Clone, Copy)]
struct Extents {
    rows: usize,
    tokens: usize,
    multiprocessors: usize,
}

/// A hyper-connection: the combine and norm, then the stream gate's products, in the module's
/// four-row kernel or through the runtime's GEMM.
fn hyper(module: &Module, at: Extents, inputs: &HyperInputs<'_>, out: &mut Hyper) -> Result<()> {
    let mut launch = Launch::new(Stage::HyperNorm)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcHidden, inputs.hidden)
        .read(Field::HcNorm, inputs.norm)
        .read(Field::HcDown, inputs.down)
        .read(Field::HcUpTiles, inputs.up_tiles)
        .write(Field::HcNext, &mut out.next)
        .write(Field::HcNormed, &mut out.normed)
        .write(Field::HcLow, &mut out.low)
        .write(Field::HcInjection, &mut out.injection)
        .write(Field::HcMixed, &mut out.mixed);
    if let Some((block, logits)) = inputs.pending {
        launch = launch
            .read(Field::HcBlock, block)
            .read(Field::HcLogits, logits)
            .integer(Field::HcLogitsStride, logits.strides()[0]);
    }
    launch.run(module)?;
    if at.rows == FOUR {
        return Ok(());
    }

    // Run split-K `tcgen05` PDL `hc_down` + `hc_low_reduce` directly in the module for all
    // multi-row steps (`5..=256`), overlapping weight preload with `combine_norm_vector_kernel`
    // and eliminating all non-PDL cuBLASLt GEMM barriers.
    let k_splits = hc_k_splits(at.rows);
    let mut partial = Tensor::temporary(&[at.rows, k_splits * 336], DType::F32);
    Launch::new(Stage::HyperLow)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcNormed, &out.normed)
        .read(Field::HcDown, inputs.down)
        .write(Field::HcProduct, &mut partial)
        .write(Field::HcLow, &mut out.low)
        .write(Field::HcInjection, &mut out.injection)
        .integer(Field::HcKSplits, k_splits)
        .run(module)?;
    drop(partial);
    Launch::new(Stage::HyperMix)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcLow, &out.low)
        .read(Field::HcUpTiles, inputs.up_tiles)
        .read(Field::HcNormed, &out.normed)
        .write(Field::HcMixed, &mut out.mixed)
        .run(module)
}

/// The rows a step runs: its tokens, at least four.
fn rows_of(tokens: usize) -> usize {
    tokens.max(FOUR)
}

/// The splits of a token's selection the attention runs in parallel (sole planner; CUDA validates
/// and dispatches on `Field::AttentionSplits`): 33 for four rows, 8 up to 64 rows, and 4 beyond.
const fn splits_of(rows: usize) -> usize {
    match rows {
        0..=4 => 33,
        5..=64 => 8,
        _ => 4,
    }
}

/// The shared inputs of the attention and hyper-connection stages of [`SparseLayer`] and
/// [`SparseLayerAttention`].
struct AttentionInputs<'a> {
    operator: &'static str,
    hidden: &'a Tensor,
    block_output: &'a Tensor,
    logits: &'a Tensor,
    attention_norm: &'a Tensor,
    attention_down: &'a Tensor,
    attention_up_tiles: &'a Tensor,
    projection: &'a Tensor,
    projection_tiles: &'a Tensor,
    q_norm: &'a Tensor,
    k_norm: &'a Tensor,
    index_q_norm: &'a Tensor,
    index_k_norm: &'a Tensor,
    o_proj: &'a Tensor,
    o_proj_tiles: &'a Tensor,
    moe_norm: &'a Tensor,
    moe_down: &'a Tensor,
    moe_up_tiles: &'a Tensor,
    entry: &'a Tensor,
    position: &'a Tensor,
    state_entry: &'a Tensor,
    live: &'a Tensor,
    leading: &'a Tensor,
    trailing: &'a Tensor,
    lengths: &'a Tensor,
    offsets: &'a Tensor,
    queries: &'a Tensor,
    slots: &'a Tensor,
    ring_override: &'a Tensor,
    inv_freq: &'a Tensor,
    axes: usize,
    kv_past: &'a Tensor,
    kv_present: &'a mut Tensor,
    ring: &'a mut Tensor,
    capacity: usize,
    layer: usize,
    axis: usize,
}

/// The state left by the attention and hyper-connection stages, consumed either directly by
/// `NativeSparseLayerAttention` or by `NativeSparseLayer`'s routed experts.
struct AttentionDone {
    moe: Hyper,
    at: Extents,
    axis: Axis,
    shape: SparseShape,
    module: Module,
    buffer: collective::Symmetric,
}

/// Runs the attention hyper-connection, indexed sparse attention, output projection + all-reduce,
/// and MoE hyper-connection shared by `NativeSparseLayer` and `NativeSparseLayerAttention`.
#[expect(
    clippy::too_many_lines,
    reason = "the attention and hyper-connection stages of one step in their order"
)]
fn run_attention(a: AttentionInputs<'_>) -> Result<AttentionDone> {
    let name = a.operator;

    let properties = require_sm10x(name)?;
    let axis = Axis::of(a.axis as u32)
        .ok_or_else(|| Error::new(format!("{name}: unknown axis {}", a.axis)))?;
    let no_buffers = || {
        Error::new(format!(
            "{name}: the axis has no symmetric buffers (multicast memory of one host's ranks)"
        ))
    };
    // The axis's ranks name the layer's shape, and with it the buffer's size and the module.
    let ranks = collective::symmetric_ranks(axis)?.ok_or_else(no_buffers)?;
    let shape = shape_of(name, ranks as usize)?;
    // Reserved on every call, whatever the step's shape, so the profile run makes it before any
    // capture.
    let mut buffer = collective::symmetric(
        axis,
        BUFFER,
        lamport_bytes(shape.ranks),
        STATE_BYTES,
        collective::Fill::Bits32(0x8000_0000),
    )?
    .ok_or_else(no_buffers)?;
    if buffer.ranks != ranks {
        return Err(Error::new(format!(
            "{name}: the axis's symmetric buffers span {} ranks, not the {ranks} it states",
            buffer.ranks
        )));
    }
    if a.projection.len() != shape.projection_rows() || a.o_proj.width() != shape.heads * HEAD {
        return Err(Error::new(format!(
            "{name}: a projection of {} rows and an output projection of {} columns, {} and {} \
             expected at {} ranks",
            a.projection.len(),
            a.o_proj.width(),
            shape.projection_rows(),
            shape.heads * HEAD,
            shape.ranks
        )));
    }

    // The step.
    let tokens = a.hidden.len();
    if tokens == 0 || tokens > MAX_ROWS {
        return Err(Error::new(format!(
            "{name}: a step of {tokens} tokens; 1 to {MAX_ROWS} expected"
        )));
    }
    let rows = rows_of(tokens);
    let width = SPARSE_STREAMS * SPARSE_HIDDEN;
    expect_contiguous(name, "streams", a.hidden, &[tokens, width], DType::Bf16)?;
    let has_pending = a.block_output.is_bound();
    if has_pending != a.logits.is_bound() {
        return Err(Error::new(format!(
            "{name}: block output bound ({has_pending}) and combine logits bound ({}) must match",
            a.logits.is_bound()
        )));
    }
    if has_pending {
        expect_contiguous(
            name,
            "block output",
            a.block_output,
            &[tokens, SPARSE_HIDDEN],
            DType::Bf16,
        )?;
        if a.logits.len() != tokens
            || a.logits.width() < SPARSE_STREAMS
            || a.logits.dtype() != DType::Bf16
            || a.logits.strides().last() != Some(&1)
        {
            return Err(Error::new(format!(
                "{name}: the combine logits are {:?} {:?} at strides {:?}, [{tokens}, ≥ 4] BF16 \
                 rows expected",
                a.logits.shape(),
                a.logits.dtype(),
                a.logits.strides()
            )));
        }
    }
    for (col_name, column, dtype) in [
        ("entries", a.entry, DType::U32),
        ("positions", a.position, DType::I32),
        ("state entries", a.state_entry, DType::U32),
        ("live tokens", a.live, DType::U8),
        ("leading tokens", a.leading, DType::I32),
        ("trailing tokens", a.trailing, DType::I32),
    ] {
        expect_contiguous(name, col_name, column, &[tokens], dtype)?;
    }
    if a.slots.is_bound() {
        expect_contiguous(name, "slots", a.slots, &[tokens], DType::I64)?;
    }
    if a.ring_override.is_bound() {
        expect_contiguous(
            name,
            "ring override",
            a.ring_override,
            &[tokens],
            DType::U32,
        )?;
    }
    expect_contiguous(name, "inverse frequencies", a.inv_freq, &[32], DType::F32)?;
    let lanes = a.axes.max(1).next_power_of_two();
    if a.capacity == 0 || a.capacity > 8 || a.capacity * lanes > 32 || a.axes == 0 {
        return Err(Error::new(format!(
            "{name}: a ring of {} rows of {} coordinate axes",
            a.capacity, a.axes
        )));
    }
    let at = Extents {
        rows,
        tokens,
        multiprocessors: properties.multiprocessors as usize,
    };
    let module = module_of(shape)?;

    // The contexts: the cache's keys, values and index keys, and the ring's two fields.
    let mut keys = context::pages(a.kv_present, a.layer, KEYS)?;
    let mut values = context::pages(a.kv_present, a.layer, VALUES)?;
    let mut index = context::pages(a.kv_present, a.layer, INDEX_KEYS)?;
    let mut ring_keys = context::field(a.ring, a.layer, RING_KEYS)?;
    let mut ring_positions = context::field(a.ring, a.layer, RING_POSITIONS)?;
    let page = keys.page;
    let kv_dtype = keys.blocks.dtype();
    if !matches!(kv_dtype, DType::Bf16 | DType::Fp8)
        || values.blocks.dtype() != kv_dtype
        || keys.blocks.shape().get(1..) != Some(&[page, 1, HEAD][..])
        || values.blocks.shape().get(1..) != keys.blocks.shape().get(1..)
        || !page.is_multiple_of(COMPRESS)
    {
        return Err(Error::new(format!(
            "{name}: keys {:?} {:?} and values {:?} {:?}: one BF16 or E4M3 head of {HEAD} a \
             position, in blocks of a multiple of {COMPRESS} positions",
            keys.blocks.shape(),
            kv_dtype,
            values.blocks.shape(),
            values.blocks.dtype()
        )));
    }
    let kv_stride = block_stride("keys", &keys.blocks, HEAD)?;
    if block_stride("values", &values.blocks, HEAD)? != kv_stride {
        return Err(Error::new(format!(
            "{name}: keys and values at block strides {:?} and {:?}",
            keys.blocks.strides(),
            values.blocks.strides()
        )));
    }
    let encoded = kv_dtype == DType::Fp8;
    if encoded != keys.scales.is_bound() || encoded != values.scales.is_bound() {
        return Err(Error::new(format!(
            "{name}: {kv_dtype:?} keys and values lent scales {} and {}: an E4M3 cache \
             reads one scale a block",
            keys.scales.is_bound(),
            values.scales.is_bound()
        )));
    }
    let groups_per_block = page / COMPRESS;
    if index.blocks.dtype() != DType::Bf16
        || index.blocks.shape().get(1..) != Some(&[groups_per_block, INDEX_HEAD][..])
    {
        return Err(Error::new(format!(
            "{name}: index keys {:?} {:?}, BF16 [blocks, {groups_per_block}, {INDEX_HEAD}] \
             expected",
            index.blocks.shape(),
            index.blocks.dtype()
        )));
    }
    let index_stride = block_stride("index keys", &index.blocks, INDEX_HEAD)?;
    let [_, index_width] = index.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{name}: the index key tables are {:?}",
            index.tables.shape()
        )));
    };
    let [_, kv_width] = keys.tables.shape()[..] else {
        return Err(Error::new(format!(
            "{name}: the key tables are {:?}",
            keys.tables.shape()
        )));
    };
    if ring_keys.arena.dtype() != DType::Bf16 || ring_positions.arena.dtype() != DType::I32 {
        return Err(Error::new(format!(
            "{name}: a ring of {:?} keys and {:?} coordinates, BF16 and I32 expected",
            ring_keys.arena.dtype(),
            ring_positions.arena.dtype()
        )));
    }
    let columns = index_width * groups_per_block;
    // The cache's element type as the module reads it (`HLSE_DTYPE_*`).
    let kv_code = match encoded {
        true => 6,
        false => 4,
    };

    // The attention block's hyper-connection: `combine_norm_vector_kernel` handles `row >= tokens`
    // by zeroing the padded output rows without reading past `tokens`, so `hidden`, `block_output`,
    // and `logits` need no upfront zero-padding copies.
    let mut attention = Hyper::new(rows);
    hyper(
        &module,
        at,
        &HyperInputs {
            hidden: a.hidden,
            pending: has_pending.then_some((a.block_output, a.logits)),
            norm: a.attention_norm,
            down: a.attention_down,
            up_tiles: a.attention_up_tiles,
        },
        &mut attention,
    )?;

    // The dense projection, then the queries, the staged keys and values, the index keys and
    // the ring.
    let projected = match rows {
        FOUR => {
            let mut projected = Tensor::temporary(&[rows, shape.projection_rows()], DType::Bf16);
            Launch::new(Stage::Project)
                .step(rows, tokens, at.multiprocessors)
                .read(Field::BlockInput, &attention.mixed)
                .read(Field::QkvTiles, a.projection_tiles)
                .write(Field::Projected, &mut projected)
                .run(&module)?;
            projected
        }
        _ => product(&attention.mixed, a.projection, DType::Bf16)?,
    };
    let mut query = Tensor::temporary(&[rows, shape.heads, HEAD], DType::Bf16);
    let mut index_query = Tensor::temporary(&[rows, 4, INDEX_HEAD], DType::Bf16);
    let mut key = Tensor::temporary(&[rows, 1, HEAD], DType::Bf16);
    let mut value = Tensor::temporary(&[rows, 1, HEAD], DType::Bf16);
    // In a verification's chained drafter pass (`token_pages` bound and `ring_override` stated),
    // each row reads and advances the snapshot page named by `ring_override[t]` in place. Outside
    // verification (`token_pages` unbound), chained passes update the request's live ring page.
    let chained_ring = ring_keys.token_pages.is_bound() && a.ring_override.is_bound();
    let slots = match a.slots.is_bound() {
        true => a.slots,
        false => &keys.slots,
    };
    let mut prepare = Launch::new(Stage::Prepare)
        .step(rows, tokens, at.multiprocessors)
        .read(Field::Projected, &projected)
        .read(Field::QNorm, a.q_norm)
        .read(Field::KNorm, a.k_norm)
        .read(Field::IndexQNorm, a.index_q_norm)
        .read(Field::IndexKNorm, a.index_k_norm)
        .read(Field::InvFreq, a.inv_freq)
        .read(Field::Position, a.position)
        .read(Field::Entry, a.entry)
        .read(Field::StateEntry, a.state_entry)
        .read(Field::Live, a.live)
        .read(Field::Leading, a.leading)
        .read(Field::Trailing, a.trailing)
        .write(Field::Query, &mut query)
        .write(Field::IndexQuery, &mut index_query)
        .write(Field::Key, &mut key)
        .write(Field::Value, &mut value)
        .write(Field::IndexKeys, &mut index.blocks)
        .integer(Field::IndexStride, index_stride)
        .integer(Field::GroupsPerBlock, groups_per_block)
        .read(Field::IndexTables, &index.tables)
        .integer(Field::IndexWidth, index_width)
        .bound_mut(Field::IndexWritten, &mut index.written)
        .read(Field::Slots, slots)
        .write(Field::RingKeys, &mut ring_keys.arena)
        .write(Field::RingPositions, &mut ring_positions.arena)
        .read(Field::RingKeyPages, &ring_keys.pages)
        .read(Field::RingPositionPages, &ring_positions.pages)
        .bound(Field::TokenKeyPages, &ring_keys.token_pages)
        .bound(Field::TokenPositionPages, &ring_positions.token_pages)
        .integer(Field::Capacity, a.capacity)
        .integer(Field::Lanes, lanes)
        .integer(Field::Axes, a.axes)
        // A BF16 cache takes the step's rows from this stage, at the lent slots; an E4M3 cache
        // from the runtime's write below, which keeps its block scales.
        .integer(Field::KvDtype, kv_code)
        .write(Field::KvKeys, &mut keys.blocks)
        .write(Field::KvValues, &mut values.blocks)
        .integer(Field::KvStride, kv_stride)
        .integer(Field::Page, page)
        .bound_mut(Field::KeyWritten, &mut keys.written)
        .bound_mut(Field::ValueWritten, &mut values.written);
    if chained_ring {
        prepare = prepare.read(Field::RingOverride, a.ring_override);
    }
    prepare.run(&module)?;
    drop((keys, values));

    if encoded {
        call::<KvWrite>(KvWriteArgs {
            key: &key.narrow(0, 0, tokens)?,
            value: &value.narrow(0, 0, tokens)?,
            past: a.kv_past,
            present: a.kv_present,
            layer: a.layer,
            lengths: a.lengths,
            offsets: a.offsets,
            queries: a.queries,
            slots: a.slots,
        })?;
    }
    drop((key, value));

    // The index scores, the selection, the attention and its gate.
    let keys = context::pages(a.kv_present, a.layer, KEYS)?;
    let values = context::pages(a.kv_present, a.layer, VALUES)?;
    let mut scores = Tensor::temporary(&[rows, columns], DType::F32);
    // Plan sharding, selection mode, radix parts, and attention splits once here and pass them
    // explicitly to CUDA (`sparse_layer.cu` validates and dispatches without recomputing rules).
    let ranks = shape.ranks;
    let shard_attend = ((rows >= 8 * ranks && rows.is_multiple_of(4 * ranks))
        || (rows >= 2 * ranks && rows.is_multiple_of(ranks) && columns > HISTOGRAM_COLUMNS))
        && columns <= RADIX_WIDE_COLUMNS
        && at.multiprocessors >= rows / ranks;
    let select_chunk = if shard_attend { rows / ranks } else { rows };
    let select_mode = if columns <= HISTOGRAM_COLUMNS {
        SELECT_HISTOGRAM
    } else if (columns <= RADIX_WIDE_COLUMNS && (shard_attend || rows <= 64))
        || (rows <= FOUR && columns <= RADIX_COLUMNS)
    {
        SELECT_RADIX
    } else {
        SELECT_PARTITION
    };
    let top_width = columns.div_ceil(4096) * 512;
    let (mut top_scores, mut top_indices) = match select_mode == SELECT_PARTITION {
        true => (
            Tensor::temporary(&[2, rows, top_width], DType::F32),
            Tensor::temporary(&[2, rows, top_width], DType::I32),
        ),
        false => (Tensor::unbound(), Tensor::unbound()),
    };
    // The radix selector's exchange (`radix::row_words` in `select.cuh`): for each of a token's
    // `parts` blocks, two 4096-bin histograms (its passes alternate between them) and two counts.
    let parts = match select_mode == SELECT_RADIX {
        true => radix_parts(columns, select_chunk),
        false => 0,
    };
    let mut select_scratch = match select_mode == SELECT_RADIX {
        true => Tensor::temporary(&[select_chunk * parts * (2 * 4096 + 2)], DType::U32),
        false => Tensor::unbound(),
    };
    let mut chosen = Tensor::temporary(&[rows, SELECTION], DType::I32);
    let splits = splits_of(rows);
    let mut partial = Tensor::temporary(&[rows, shape.heads, splits, HEAD], DType::F32);
    let mut lse = Tensor::temporary(&[rows, shape.heads, splits], DType::F32);
    let mut attended = Tensor::temporary(&[rows, shape.heads * HEAD], DType::Bf16);
    let region = buffer.unicast.len();
    let attend_launch = Launch::new(Stage::Attend)
        .step(rows, tokens, at.multiprocessors)
        .read(Field::Projected, &projected)
        .read(Field::Position, a.position)
        .read(Field::Entry, a.entry)
        .read(Field::Live, a.live)
        .read(Field::Leading, a.leading)
        .read(Field::Trailing, a.trailing)
        .read(Field::IndexQuery, &index_query)
        .read(Field::IndexKeys, &index.blocks)
        .integer(Field::IndexStride, index_stride)
        .integer(Field::GroupsPerBlock, groups_per_block)
        .read(Field::IndexTables, &index.tables)
        .integer(Field::IndexWidth, index_width)
        .read(Field::Query, &query)
        .write(Field::Scores, &mut scores)
        .integer(Field::Columns, columns)
        .bound_mut(Field::TopScores, &mut top_scores)
        .bound_mut(Field::TopIndices, &mut top_indices)
        .integer(Field::TopWidth, top_width)
        .write(Field::Chosen, &mut chosen)
        .bound_mut(Field::SelectScratch, &mut select_scratch)
        .integer(Field::SelectMode, select_mode)
        .integer(Field::ShardAttend, usize::from(shard_attend))
        .integer(Field::RadixParts, parts)
        .integer(Field::AttentionSplits, splits)
        .read(Field::KvKeys, &keys.blocks)
        .read(Field::KvValues, &values.blocks)
        .bound(Field::KeyScales, &keys.scales)
        .bound(Field::ValueScales, &values.scales)
        .integer(Field::KvStride, kv_stride)
        .integer(Field::Page, page)
        .read(Field::KvTables, &keys.tables)
        .integer(Field::KvWidth, kv_width)
        .integer(Field::KvDtype, kv_code)
        // The blocks both tensor maps cover: each field's view runs from its own offset to the
        // arena's end, so the values' view holds fewer whole blocks than the keys'.
        .integer(
            Field::KvBlocks,
            keys.blocks.shape()[0].min(values.blocks.shape()[0]),
        )
        .write(Field::Partial, &mut partial)
        .write(Field::Lse, &mut lse)
        .write(Field::Attended, &mut attended);
    if shard_attend {
        attend_launch
            .write(Field::Unicast, &mut buffer.unicast)
            .write(Field::Multicast, &mut buffer.multicast)
            .write(Field::Local, &mut buffer.local)
            .integer(Field::RegionBytes, region)
            .integer(Field::Rank, buffer.rank as usize)
            .integer(Field::Ranks, buffer.ranks as usize)
            .run_along(axis, &module)?;
    } else {
        attend_launch.run(&module)?;
    }
    drop((
        scores,
        top_scores,
        top_indices,
        select_scratch,
        chosen,
        partial,
        lse,
    ));
    drop((
        query,
        index_query,
        keys,
        values,
        index,
        ring_keys,
        ring_positions,
    ));

    // The output projection, all-reduced.
    let mut output = Tensor::temporary(&[rows, SPARSE_HIDDEN], DType::Bf16);
    match rows {
        FOUR => Launch::new(Stage::Output)
            .step(rows, tokens, at.multiprocessors)
            .read(Field::Attended, &attended)
            .read(Field::OTiles, a.o_proj_tiles)
            .write(Field::ReduceOutput, &mut output)
            .write(Field::Unicast, &mut buffer.unicast)
            .write(Field::Multicast, &mut buffer.multicast)
            .write(Field::Local, &mut buffer.local)
            .integer(Field::RegionBytes, region)
            .integer(Field::Rank, buffer.rank as usize)
            .integer(Field::Ranks, buffer.ranks as usize)
            .run_along(axis, &module)?,
        5..=MAX_ROWS => Launch::new(Stage::Output)
            .step(rows, tokens, at.multiprocessors)
            .read(Field::Attended, &attended)
            .read(Field::ReduceInput, a.o_proj)
            .write(Field::ReduceOutput, &mut output)
            .write(Field::Unicast, &mut buffer.unicast)
            .write(Field::Multicast, &mut buffer.multicast)
            .write(Field::Local, &mut buffer.local)
            .integer(Field::RegionBytes, region)
            .integer(Field::Rank, buffer.rank as usize)
            .integer(Field::Ranks, buffer.ranks as usize)
            .run_along(axis, &module)?,
        _ => {
            return Err(Error::new(format!(
                "{name}: unexpected row count {rows} (expected 4..={MAX_ROWS})"
            )));
        }
    }
    drop((attended, projected));

    // The MoE block's hyper-connection.
    let mut moe = Hyper::new(rows);
    hyper(
        &module,
        at,
        &HyperInputs {
            hidden: &attention.next,
            pending: Some((&output, &attention.injection)),
            norm: a.moe_norm,
            down: a.moe_down,
            up_tiles: a.moe_up_tiles,
        },
        &mut moe,
    )?;
    drop((attention, output));

    Ok(AttentionDone {
        moe,
        at,
        axis,
        shape,
        module,
        buffer,
    })
}

/// The sparse layer's kernel.
struct NativeSparseLayer;

impl Kernel<SparseLayer> for NativeSparseLayer {
    #[expect(
        clippy::too_many_lines,
        reason = "the stages of one step in their order"
    )]
    fn launch(&self, a: SparseLayerArgs<'_>) -> Result<()> {
        let unbound = Tensor::unbound();
        let AttentionDone {
            moe,
            at,
            axis,
            shape,
            module,
            mut buffer,
        } = run_attention(AttentionInputs {
            operator: "sparse_layer",
            hidden: a.hidden,
            block_output: a.block_output,
            logits: a.logits,
            attention_norm: a.attention_norm,
            attention_down: a.attention_down,
            attention_up_tiles: a.attention_up_tiles,
            projection: a.projection,
            projection_tiles: a.projection_tiles,
            q_norm: a.q_norm,
            k_norm: a.k_norm,
            index_q_norm: a.index_q_norm,
            index_k_norm: a.index_k_norm,
            o_proj: a.o_proj,
            o_proj_tiles: a.o_proj_tiles,
            moe_norm: a.moe_norm,
            moe_down: a.moe_down,
            moe_up_tiles: a.moe_up_tiles,
            entry: a.entry,
            position: a.position,
            state_entry: a.state_entry,
            live: a.live,
            leading: a.leading,
            trailing: a.trailing,
            lengths: &unbound,
            offsets: &unbound,
            queries: &unbound,
            slots: &unbound,
            ring_override: &unbound,
            inv_freq: a.inv_freq,
            axes: a.axes,
            kv_past: a.kv_past,
            kv_present: a.kv_present,
            ring: a.ring,
            capacity: a.capacity,
            layer: a.layer,
            axis: a.axis,
        })?;
        let (rows, tokens) = (at.rows, at.tokens);
        let region = buffer.unicast.len();
        if a.shared_down.shape() != [SPARSE_HIDDEN, shape.columns] {
            return Err(Error::new(format!(
                "sparse_layer: the shared expert's down projection is {:?}, [{SPARSE_HIDDEN}, {}] \
                 expected at {} ranks",
                a.shared_down.shape(),
                shape.columns,
                shape.ranks
            )));
        }

        // Routing, the routed experts and the combine with the shared expert, all-reduced.
        let routes = rows * TOP;
        let groups = routes.min(EXPERTS);
        let fuse_router = matches!(rows, FOUR | 32);
        let mut router = match fuse_router {
            true => Tensor::temporary(&[rows, shape.gate_rows()], DType::F32),
            false => product(&moe.mixed, a.gate, DType::F32)?,
        };
        let mut counts = Tensor::temporary(&[EXPERTS + 1], DType::I32);
        let mut active = Tensor::temporary(&[EXPERTS], DType::I32);
        let mut route_rows = Tensor::temporary(&[EXPERTS * rows], DType::I32);
        let mut route_slots = Tensor::temporary(&[EXPERTS * rows], DType::I32);
        let mut slot_experts = Tensor::temporary(&[routes], DType::I32);
        let mut slot_indices = Tensor::temporary(&[routes], DType::I32);
        let mut route_weights = Tensor::temporary(&[routes], DType::F32);
        let mut route_scales = Tensor::temporary(&[routes], DType::F32);
        let mut shared_mid = Tensor::temporary(&[rows, shape.columns], DType::Bf16);
        let mut quantized = Tensor::temporary(&[rows, SPARSE_HIDDEN / 2], DType::U8);
        let mut quantized_scales = Tensor::temporary(&[rows, SPARSE_HIDDEN / 16], DType::U8);
        // The four-row first product's two K halves of an expert's segment rows (`fp4.h`).
        let expert_rows = 128 * expert_segments(shape);
        let mut expert_partials = match rows {
            FOUR => Tensor::temporary(&[groups * 2 * rows * expert_rows], DType::F32),
            _ => Tensor::unbound(),
        };
        let mut routed = Tensor::temporary(&[routes, SPARSE_HIDDEN], DType::F32);
        Launch::new(Stage::Experts)
            .step(rows, tokens, at.multiprocessors)
            .read(Field::BlockInput, &moe.mixed)
            .read(Field::GateTiles, a.gate_tiles)
            .integer(Field::FuseRouter, usize::from(fuse_router))
            .write(Field::Logits, &mut router)
            .write(Field::Counts, &mut counts)
            .write(Field::Active, &mut active)
            .write(Field::RouteRows, &mut route_rows)
            .write(Field::RouteSlots, &mut route_slots)
            .write(Field::SlotExperts, &mut slot_experts)
            .write(Field::SlotIndices, &mut slot_indices)
            .write(Field::RouteWeights, &mut route_weights)
            .write(Field::RouteScales, &mut route_scales)
            .write(Field::SharedMid, &mut shared_mid)
            .write(Field::Quantized, &mut quantized)
            .write(Field::QuantizedScales, &mut quantized_scales)
            .read(Field::FirstTiles, a.first_tiles)
            .read(Field::FirstStream, a.first_stream)
            .read(Field::SecondTiles, a.second_tiles)
            .read(Field::FirstScales, a.first_scales)
            .read(Field::SecondScales, a.second_scales)
            .bound_mut(Field::ExpertPartials, &mut expert_partials)
            .write(Field::Routed, &mut routed)
            .run(&module)?;
        drop((quantized, quantized_scales, expert_partials));
        drop((counts, active, route_rows, route_slots, slot_indices));

        // Fuse `shared_down` directly into `Stage::Combine` for all step sizes (`rows <= 256`),
        // avoiding the separate non-PDL `shared_down` GEMM and `[rows, 2560]` F32 buffer.
        let mut combined = Tensor::temporary(&[rows, SPARSE_HIDDEN], DType::Bf16);
        Launch::new(Stage::Combine)
            .step(rows, tokens, at.multiprocessors)
            .read(Field::SharedMid, &shared_mid)
            .read(Field::SharedDown, a.shared_down)
            .read(Field::Routed, &routed)
            .read(Field::RouteWeights, &route_weights)
            .read(Field::RouteScales, &route_scales)
            .read(Field::Logits, &router)
            .read(Field::SlotExperts, &slot_experts)
            .read(Field::SecondScales, a.second_scales)
            .write(Field::Combined, &mut combined)
            .write(Field::Unicast, &mut buffer.unicast)
            .write(Field::Multicast, &mut buffer.multicast)
            .write(Field::Local, &mut buffer.local)
            .integer(Field::RegionBytes, region)
            .integer(Field::Rank, buffer.rank as usize)
            .integer(Field::Ranks, buffer.ranks as usize)
            .run_along(axis, &module)?;

        *a.hidden_out = moe.next.narrow(0, 0, tokens)?;
        *a.block_out = combined.narrow(0, 0, tokens)?;
        *a.logits_out = moe.injection.narrow(0, 0, tokens)?;
        Ok(())
    }
}

/// The attention and hyper-connection stages of [`SparseLayer`] without its NVFP4 routed experts.
struct NativeSparseLayerAttention;

impl Kernel<SparseLayerAttention> for NativeSparseLayerAttention {
    fn launch(&self, a: SparseLayerAttentionArgs<'_>) -> Result<()> {
        let AttentionDone { moe, at, .. } = run_attention(AttentionInputs {
            operator: "sparse_layer_attention",
            hidden: a.hidden,
            block_output: a.block_output,
            logits: a.logits,
            attention_norm: a.attention_norm,
            attention_down: a.attention_down,
            attention_up_tiles: a.attention_up_tiles,
            projection: a.projection,
            projection_tiles: a.projection_tiles,
            q_norm: a.q_norm,
            k_norm: a.k_norm,
            index_q_norm: a.index_q_norm,
            index_k_norm: a.index_k_norm,
            o_proj: a.o_proj,
            o_proj_tiles: a.o_proj_tiles,
            moe_norm: a.moe_norm,
            moe_down: a.moe_down,
            moe_up_tiles: a.moe_up_tiles,
            entry: a.entry,
            position: a.position,
            state_entry: a.state_entry,
            live: a.live,
            leading: a.leading,
            trailing: a.trailing,
            lengths: a.lengths,
            offsets: a.offsets,
            queries: a.queries,
            slots: a.slots,
            ring_override: a.ring_override,
            inv_freq: a.inv_freq,
            axes: a.axes,
            kv_past: a.kv_past,
            kv_present: a.kv_present,
            ring: a.ring,
            capacity: a.capacity,
            layer: a.layer,
            axis: a.axis,
        })?;
        *a.hidden_out = moe.next.narrow(0, 0, at.tokens)?;
        *a.moe_input = moe.mixed.narrow(0, 0, at.tokens)?;
        *a.logits_out = moe.injection.narrow(0, 0, at.tokens)?;
        Ok(())
    }
}

/// The four-row tiles of a dense weight.
struct NativePackDenseTiles;

impl Kernel<PackDenseTiles> for NativePackDenseTiles {
    fn launch(&self, a: PackDenseTilesArgs<'_>) -> Result<()> {
        let [columns, inner] = a.weight.shape()[..] else {
            return Err(Error::new(format!(
                "pack_dense_tiles: a weight of {:?}, [columns, inner] expected",
                a.weight.shape()
            )));
        };
        expect_contiguous(
            "pack_dense_tiles",
            "weight",
            a.weight,
            &[columns, inner],
            DType::Bf16,
        )?;
        if !inner.is_multiple_of(8) {
            return Err(Error::new(format!(
                "pack_dense_tiles: an inner dimension of {inner}, a multiple of 8 expected"
            )));
        }
        let module = module_of(shape_of("pack_dense_tiles", a.ranks)?)?;
        let bytes = columns.div_ceil(16) * 8 * inner.div_ceil(128) * 512;
        let mut out = Tensor::new(&[bytes], DType::U8);
        Launch::new(Stage::PackDense)
            .read(Field::PackSource, a.weight)
            .write(Field::PackTiles, &mut out)
            .integer(Field::PackRows, columns)
            .integer(Field::PackColumns, inner)
            .run(&module)?;
        *a.out = out;
        Ok(())
    }
}

/// The four-row tiles of a hyper-connection's up projection.
struct NativePackStreamGates;

impl Kernel<PackStreamGates> for NativePackStreamGates {
    fn launch(&self, a: PackStreamGatesArgs<'_>) -> Result<()> {
        let shape = [SPARSE_STREAMS * SPARSE_HIDDEN, SPARSE_GATE_RANK];
        expect_contiguous(
            "pack_stream_gates",
            "up projection",
            a.up,
            &shape,
            DType::Bf16,
        )?;
        let module = module_of(shape_of("pack_stream_gates", a.ranks)?)?;
        let mut out = Tensor::new(&[shape[0] * shape[1] * 2], DType::U8);
        Launch::new(Stage::PackStreamGates)
            .read(Field::PackSource, a.up)
            .write(Field::PackTiles, &mut out)
            .run(&module)?;
        *a.out = out;
        Ok(())
    }
}

/// The routed experts' tiles and scales.
struct NativePackExperts;

impl Kernel<PackExperts> for NativePackExperts {
    fn launch(&self, a: PackExpertsArgs<'_>) -> Result<()> {
        const NAME: &str = "pack_experts";
        let shape = shape_of(NAME, a.ranks)?;
        let segments = expert_segments(shape);
        // The stacks pad the rank's columns to a multiple of 64 (`Nvfp4FusedMoe`'s layouts): an
        // expert's gate and up rows to whole 128-row segments, its down rows to whole 64-value
        // steps. The repacks keep that padding zero.
        let padded = 64 * segments;
        let first_rows = 2 * padded;
        expect_contiguous(
            NAME,
            "first products",
            a.first,
            &[EXPERTS, first_rows, SPARSE_HIDDEN / 2],
            DType::U8,
        )?;
        expect_contiguous(
            NAME,
            "first scales",
            a.first_scales,
            &[
                EXPERTS,
                first_rows,
                (SPARSE_HIDDEN / 16).next_multiple_of(4),
            ],
            DType::Fp8,
        )?;
        expect_contiguous(
            NAME,
            "second products",
            a.second,
            &[EXPERTS, SPARSE_HIDDEN, padded / 2],
            DType::U8,
        )?;
        expect_contiguous(
            NAME,
            "second scales",
            a.second_scales,
            &[EXPERTS, SPARSE_HIDDEN, padded / 16],
            DType::Fp8,
        )?;
        expect_contiguous(
            NAME,
            "first weight scales",
            a.first_global,
            &[2, EXPERTS],
            DType::F32,
        )?;
        expect_contiguous(
            NAME,
            "second weight scales",
            a.second_global,
            &[EXPERTS],
            DType::F32,
        )?;
        expect_contiguous(NAME, "input scale", a.input_scale, &[1], DType::F32)?;
        expect_contiguous(
            NAME,
            "intermediate scale",
            a.intermediate_scale,
            &[1],
            DType::F32,
        )?;
        let module = module_of(shape)?;

        // Dedicated temporary scratch for repacked FP4 values + swizzled scales in both
        // `PackSecond` and `PackFirst` so neither stage aliases the output `first_stream`.
        let first_scratch =
            EXPERTS * (2 * shape.columns * SPARSE_HIDDEN / 2 + first_rows * SPARSE_HIDDEN / 16);
        let second_scratch = EXPERTS * (SPARSE_HIDDEN * padded / 2 + SPARSE_HIDDEN * padded / 16);
        let mut pack_scratch = Tensor::temporary(&[first_scratch.max(second_scratch)], DType::U8);

        // The first products' tiles (`[512, segments, 10, 18432]`) and their streaming layout
        // (`[512, segments, 184320]`); the second products' tiles, `[512, 20, 128 · padded · 9 / 16]`
        // (128 rows of `padded` FP4 values and their E4M3 scales).
        let mut first_tiles = Tensor::new(&[EXPERTS * segments * 10 * 18432], DType::U8);
        let mut first_stream = Tensor::new(&[EXPERTS * segments * 184_320], DType::U8);
        let mut second_tiles = Tensor::new(&[EXPERTS * 20 * (128 * padded * 9 / 16)], DType::U8);
        Launch::new(Stage::PackSecond)
            .read(Field::PackSource, a.second)
            .read(Field::PackScales, a.second_scales)
            .write(Field::PackTiles, &mut second_tiles)
            .write(Field::PackScratch, &mut pack_scratch)
            .run(&module)?;
        Launch::new(Stage::PackFirst)
            .read(Field::PackSource, a.first)
            .read(Field::PackScales, a.first_scales)
            .write(Field::PackTiles, &mut first_tiles)
            .write(Field::PackStream, &mut first_stream)
            .write(Field::PackScratch, &mut pack_scratch)
            .run(&module)?;
        drop(pack_scratch);

        let mut first_out = Tensor::new(&[EXPERTS + 2], DType::F32);
        let mut second_out = Tensor::new(&[EXPERTS], DType::F32);
        Launch::new(Stage::PackScales)
            .read(Field::PackSource, a.first_global)
            .read(Field::PackScales, a.second_global)
            .read(Field::PackInputScale, a.input_scale)
            .read(Field::PackIntermediateScale, a.intermediate_scale)
            .write(Field::PackOutput, &mut first_out)
            .write(Field::PackOutputScales, &mut second_out)
            .run(&module)?;

        *a.first_tiles = first_tiles;
        *a.first_stream = first_stream;
        *a.second_tiles = second_tiles;
        *a.first_out_scales = first_out;
        *a.second_out_scales = second_out;
        Ok(())
    }
}

pub(crate) fn register() {
    register::kernel::<SparseLayer>("", NativeSparseLayer);
    register::kernel::<SparseLayerAttention>("", NativeSparseLayerAttention);
    register::kernel::<PackDenseTiles>("", NativePackDenseTiles);
    register::kernel::<PackStreamGates>("", NativePackStreamGates);
    register::kernel::<PackExperts>("", NativePackExperts);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};

    use hlse::abi::{self, Argument};
    use hlse::base::test_objects::{self, Dispatcher};
    use hlse::interface::{Interface, output};
    use hlse::objects::{Device, Module, Tensor as TensorApi};

    use super::*;

    type RecordedLaunches = Arc<Mutex<Vec<([u64; 3], Vec<Argument>)>>>;

    struct MockPackCompute {
        next_handle: u32,
        tensors: BTreeMap<u32, (Vec<u64>, DType)>,
        launches: RecordedLaunches,
    }

    impl MockPackCompute {
        fn new() -> (Self, RecordedLaunches) {
            let launches = Arc::new(Mutex::new(Vec::new()));
            let dispatcher = Self {
                next_handle: 1,
                tensors: BTreeMap::new(),
                launches: Arc::clone(&launches),
            };
            (dispatcher, launches)
        }

        fn insert(&mut self, shape: Vec<u64>, dtype: DType) -> u32 {
            let id = self.next_handle;
            self.next_handle += 1;
            self.tensors.insert(id, (shape, dtype));
            id
        }

        fn strides_of(shape: &[u64]) -> Vec<u64> {
            let mut strides = vec![0; shape.len()];
            let mut stride = 1_u64;
            for (axis, &extent) in shape.iter().enumerate().rev() {
                strides[axis] = stride;
                stride *= extent;
            }
            strides
        }
    }

    impl Dispatcher for MockPackCompute {
        fn call(
            &mut self,
            handle: u32,
            interface: &str,
            method: u32,
            input: &[u8],
        ) -> Result<Vec<u8>> {
            let idx = method as usize;
            match interface {
                "Tensor" => match <dyn TensorApi as Interface>::METHODS.get(idx).copied() {
                    Some("shape") => output(&self.tensors[&handle].0),
                    Some("strides") => output(&Self::strides_of(&self.tensors[&handle].0)),
                    Some("dtype") => output(&abi::dtype_code(self.tensors[&handle].1)),
                    Some("release") => output(&()),
                    other => Err(Error::new(format!("unexpected Tensor method {other:?}"))),
                },
                "Device" => match <dyn Device as Interface>::METHODS.get(idx).copied() {
                    Some("tensor_new" | "tensor_temporary") => {
                        let (shape, dtype_code): (Vec<u64>, u32) = abi::decode(input)?;
                        let dtype = abi::dtype_of(dtype_code)
                            .ok_or_else(|| Error::new("invalid dtype code"))?;
                        let id = self.insert(shape, dtype);
                        output(&id)
                    }
                    Some("compile_module") => output(&100_u32),
                    other => Err(Error::new(format!("unexpected Device method {other:?}"))),
                },
                "Module" => match <dyn Module as Interface>::METHODS.get(idx).copied() {
                    Some("launch") => {
                        let (grid, args): ([u64; 3], Vec<Argument>) = abi::decode(input)?;
                        self.launches
                            .lock()
                            .map_err(|_| Error::new("mock launch log poisoned"))?
                            .push((grid, args));
                        output(&())
                    }
                    other => Err(Error::new(format!("unexpected Module method {other:?}"))),
                },
                other => Err(Error::new(format!("unexpected interface {other}"))),
            }
        }

        fn startup(&mut self, interface: &str) -> Result<u32> {
            match interface {
                "Device" => Ok(u32::MAX),
                other => Err(Error::new(format!("unexpected startup service {other}"))),
            }
        }
    }

    #[test]
    fn stage_enum_is_contiguous_and_field_count_matches_header() {
        let stages = [
            Stage::PackFirst,
            Stage::PackSecond,
            Stage::PackDense,
            Stage::PackStreamGates,
            Stage::PackScales,
            Stage::HyperNorm,
            Stage::HyperLow,
            Stage::HyperMix,
            Stage::Project,
            Stage::Prepare,
            Stage::Attend,
            Stage::Output,
            Stage::Experts,
            Stage::Combine,
        ];
        for (index, stage) in stages.iter().enumerate() {
            assert_eq!(*stage as usize, index + 1);
        }
        assert_eq!(FIELDS, 122);
    }

    #[test]
    fn planners_return_supported_bounds() {
        assert_eq!(hc_k_splits(8), 10);
        assert_eq!(hc_k_splits(16), 10);
        assert_eq!(hc_k_splits(32), 16);
        assert_eq!(hc_k_splits(64), 16);
        assert_eq!(hc_k_splits(96), 20);
        assert_eq!(hc_k_splits(128), 20);
        assert_eq!(hc_k_splits(256), 16);

        assert_eq!(splits_of(4), 33);
        assert_eq!(splits_of(64), 8);
        assert_eq!(splits_of(128), 4);

        for &(columns, chunk) in &[
            (24_576, 4),
            (32_768, 32),
            (32_768, 64),
            (65_536, 8),
            (65_536, 16),
            (65_536, 32),
            (262_144, 4),
        ] {
            let parts = radix_parts(columns, chunk);
            assert!(matches!(parts, 2 | 4 | 8 | 16));
            assert!(columns <= 4 * 4096 * parts);
        }
    }

    #[test]
    fn pack_experts_uses_dedicated_scratch_and_never_aliases_first_stream() -> Result<()> {
        let (dispatcher, launches) = MockPackCompute::new();
        let (_, handles) = test_objects::scope(Box::new(dispatcher), || -> Result<_> {
            let shape = SparseShape::of_ranks(4)
                .ok_or_else(|| Error::new("TP4 sparse shape unavailable"))?;
            let segments = expert_segments(shape);
            let padded = 64 * segments;
            let first_rows = 2 * padded;
            let first = Tensor::new(&[EXPERTS, first_rows, SPARSE_HIDDEN / 2], DType::U8);
            let first_scales = Tensor::new(
                &[
                    EXPERTS,
                    first_rows,
                    (SPARSE_HIDDEN / 16).next_multiple_of(4),
                ],
                DType::Fp8,
            );
            let second = Tensor::new(&[EXPERTS, SPARSE_HIDDEN, padded / 2], DType::U8);
            let second_scales = Tensor::new(&[EXPERTS, SPARSE_HIDDEN, padded / 16], DType::Fp8);
            let first_global = Tensor::new(&[2, EXPERTS], DType::F32);
            let second_global = Tensor::new(&[EXPERTS], DType::F32);
            let input_scale = Tensor::new(&[1], DType::F32);
            let intermediate_scale = Tensor::new(&[1], DType::F32);
            let mut first_tiles = Tensor::unbound();
            let mut first_stream = Tensor::unbound();
            let mut second_tiles = Tensor::unbound();
            let mut first_out_scales = Tensor::unbound();
            let mut second_out_scales = Tensor::unbound();

            NativePackExperts.launch(PackExpertsArgs {
                first: &first,
                first_scales: &first_scales,
                second: &second,
                second_scales: &second_scales,
                first_global: &first_global,
                second_global: &second_global,
                input_scale: &input_scale,
                intermediate_scale: &intermediate_scale,
                ranks: 4,
                first_tiles: &mut first_tiles,
                first_stream: &mut first_stream,
                second_tiles: &mut second_tiles,
                first_out_scales: &mut first_out_scales,
                second_out_scales: &mut second_out_scales,
            })?;
            Ok((
                first_tiles.handle(),
                first_stream.handle(),
                second_tiles.handle(),
            ))
        });

        let (first_tiles, first_stream, second_tiles) = handles?;
        let recorded = launches
            .lock()
            .map_err(|_| Error::new("mock launch log poisoned"))?;
        assert_eq!(recorded.len(), 3);

        // Launch 0 (PackSecond): writes second_tiles and dedicated pack_scratch; never touches
        // first_stream (`Field::PackStream` is null 0).
        let pack_second = &recorded[0].1;
        assert_eq!(
            pack_second[Field::Stage as usize],
            Argument::Integer(Stage::PackSecond as i128)
        );
        assert_eq!(
            pack_second[Field::PackTiles as usize],
            Argument::Write(second_tiles)
        );
        assert_eq!(
            pack_second[Field::PackStream as usize],
            Argument::Integer(0)
        );
        let Argument::Write(scratch_handle) = pack_second[Field::PackScratch as usize] else {
            return Err(Error::new("expected Write(pack_scratch) in PackSecond"));
        };
        assert_ne!(scratch_handle, first_stream);
        assert_ne!(scratch_handle, first_tiles);
        assert_ne!(scratch_handle, second_tiles);

        // Launch 1 (PackFirst): uses the same dedicated pack_scratch and writes final output to
        // first_stream without aliasing.
        let pack_first = &recorded[1].1;
        assert_eq!(
            pack_first[Field::Stage as usize],
            Argument::Integer(Stage::PackFirst as i128)
        );
        assert_eq!(
            pack_first[Field::PackTiles as usize],
            Argument::Write(first_tiles)
        );
        assert_eq!(
            pack_first[Field::PackStream as usize],
            Argument::Write(first_stream)
        );
        assert_eq!(
            pack_first[Field::PackScratch as usize],
            Argument::Write(scratch_handle)
        );
        Ok(())
    }
}
