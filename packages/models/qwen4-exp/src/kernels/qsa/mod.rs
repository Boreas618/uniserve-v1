//! The sparse layer ([`SparseLayer`]): one step of a decoder layer of indexed sparse attention and
//! a sparse MoE over four hyper-connected streams, split over the ranks of a tensor-parallel axis,
//! and the open-time packs of its weights ([`PackDenseTiles`], [`PackStreamGates`],
//! [`ExpertScales`]).
//!
//! The kernels are one native module (`kernels/qsa/sparse_layer.cu`) whose entry runs one stage
//! of a step a launch, built once for each rank shape the layer runs at ([`SparseShape`]: the
//! axis's ranks, a rank's query heads and its intermediate columns of each expert). A step of four
//! rows (four tokens, or fewer padded to four) runs every product in the module's four-row kernels;
//! any other step runs its dense products through the runtime's [`Gemm`] between the stages, and
//! the cache write through the runtime's [`KvWrite`]:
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

mod layer;
mod pack;

use crate::fused::ops::{
    DeltaShape, ExpertScales, PackDenseTiles, PackStreamGates, SPARSE_DOWN_ROWS, SPARSE_GATE_RANK,
    SPARSE_HIDDEN, SPARSE_ROTARY_DIM, SPARSE_STREAMS, SparseLayer, SparseLayerAttention,
    SparseShape,
};
use hlse::compute::{self, Arg, Grid, Module, Source, Value, collective};
use hlse::kernel::call;
use hlse::mesh::Axis;
use hlse::primitives::{Gemm, GemmArgs};
use hlse::tensor::{DType, Tensor};
use hlse::{Error, Result, kernel_file, register};

/// The module: its build module, its translation units and every file they include.
const SOURCE: Source = Source::Cuda {
    files: &[
        kernel_file!("build.py", "qsa/sparse_layer_build.py"),
        kernel_file!("sparse_layer.cu", "qsa/sparse_layer.cu"),
        kernel_file!("sparse_layer.h", "qsa/sparse_layer.h"),
        kernel_file!("shape.h", "qsa/shape.h"),
        kernel_file!("experts.cu", "qsa/experts.cu"),
        kernel_file!("experts.h", "qsa/experts.h"),
        kernel_file!("gdn/experts.cuh", "gdn/experts.cuh"),
        kernel_file!("gdn/common.cuh", "gdn/common.cuh"),
        kernel_file!("gdn/tc.cuh", "gdn/tc.cuh"),
        kernel_file!("gdn/weights.cuh", "gdn/weights.cuh"),
        kernel_file!("swiglu.cuh", "swiglu.cuh"),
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
const BUFFER: &str = "qwen4-exp/qsa";
const STATE_BYTES: usize = 64;

/// The bytes of the three Lamport buffers of an axis of `ranks` ranks.
const fn lamport_bytes(ranks: usize) -> usize {
    3 * MAX_ROWS * ranks * SPARSE_HIDDEN * 2
}

/// The most tokens a step holds, the fewest rows a step runs (fewer tokens are padded).
const MAX_ROWS: usize = 256;
const FOUR: usize = 4;

/// Widths of the layer: a head, index heads, rotary pairs, the experts and a route's.
const HEAD: usize = 256;
const INDEX_HEADS: usize = 4;
const INDEX_HEAD: usize = 128;
const ROPE_PAIRS: usize = SPARSE_ROTARY_DIM / 2;
const EXPERTS: usize = 512;
const TOP: usize = 10;
/// A row of the routed experts' quantized input: 1280 bytes of E2M1 codes, then 160 E4M3 block
/// scales (`XQ_ROW`, `kernels/gdn/common.cuh`).
const QUANTIZED_ROW: usize = SPARSE_HIDDEN / 2 + SPARSE_HIDDEN / 16;

/// The positions a compressed index key stands for, selected groups per token, and the 16-byte
/// aligned width of a token's selection (`ceil((512 * 4 + 3) / 4) * 4 = 2052`).
const COMPRESS: usize = 4;
const BLOCK_TOPK: usize = 512;
const SELECTION: usize = (BLOCK_TOPK * COMPRESS + (COMPRESS - 1)).next_multiple_of(4);

/// The selection widths the module's histogram and radix selectors serve (`sparse_layer.cu`).
const HISTOGRAM_COLUMNS: usize = 20480;
const RADIX_WIDE_COLUMNS: usize = 65_536;
const RADIX_COLUMNS: usize = 262_144;

/// Top-k selection algorithms (`hlse_sparse_layer_select_mode`, `sparse_layer.h`).
const SELECT_HISTOGRAM: usize = 1;
const SELECT_RADIX: usize = 2;
const SELECT_PARTITION: usize = 3;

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

/// The module of `shape` (its constants, `sparse_layer_build.py`): the sparse layer's, and the
/// gated delta layer's at the same ranks, whose routed expert kernel the module runs.
fn module_of(shape: SparseShape) -> Result<Module> {
    // Both layers hold the same experts' columns a rank, so the kernel's parts are the same.
    let delta = DeltaShape::of_ranks(shape.ranks).filter(|delta| delta.columns == shape.columns);
    let Some(delta) = delta else {
        return Err(Error::new(format!(
            "sparse_layer: the routed expert kernel has no shape of {} columns at {} ranks",
            shape.columns, shape.ranks
        )));
    };
    compute::module(
        SOURCE,
        &[
            ("ranks", Value::from(shape.ranks)),
            ("heads", Value::from(shape.heads)),
            ("columns", Value::from(shape.columns)),
            ("key_heads", Value::from(delta.key_heads)),
            ("value_heads", Value::from(delta.value_heads)),
        ],
    )
}

/// The slots each choice of a step of `rows` rows takes in the routed outputs at `shape`
/// (`routed_parts`, `kernels/qsa/experts.cu`): up to 16 rows one a part of the routed experts'
/// kernel (64 of an expert's columns a part, the last part of the rest: `NPART`,
/// `kernels/gdn/weights.cuh`), past that one.
const fn routed_parts(shape: SparseShape, rows: usize) -> usize {
    if rows <= 16 {
        shape.columns.div_ceil(64)
    } else {
        1
    }
}

/// `hc_down` output-row tile count (`ceil((SPARSE_GATE_RANK + SPARSE_STREAMS) / 64) = 6`).
const HC_DOWN_N_TILES: usize = (SPARSE_GATE_RANK + SPARSE_STREAMS).div_ceil(64);

/// Resident blocks per multiprocessor of `sparse_attention_tcgen05_kernel`
/// (`kernels/qsa/attention.cuh`: `__launch_bounds__(128, 4)`).
const ATTENTION_BLOCKS_PER_SM: usize = 4;

/// Radix histogram bin count (`select.cuh::kBins`) and valid cluster block count range
/// (`select.cuh::launch_select_range`: `NV in {1, 2, 4}`, `parts in {2, 4, 8, 16}`).
const RADIX_BINS: usize = 4096;
const RADIX_MAX_VECTORS: usize = 4;
const RADIX_MIN_PARTS: usize = 2;
const RADIX_MAX_PARTS: usize = 16;

/// Split-K factor for multi-row hyper-connection down projection (`Stage::HyperLow`), chosen from
/// the compiled CUDA instantiations (`10` for `rows <= 16`, `16` for `17..=32`, and `20` vs `16`
/// for `rows > 32`) by fitting the `20`-split grid (`6 * 20 * ceil(rows / 64)` CTAs) within the
/// 2-CTAs/SM co-resident budget of `multiprocessors`.
const fn hc_k_splits(rows: usize, multiprocessors: usize) -> usize {
    if rows <= 16 {
        10
    } else if rows <= 32 {
        16
    } else {
        let m_tiles = rows.div_ceil(64);
        if HC_DOWN_N_TILES * 20 * m_tiles <= 2 * multiprocessors {
            20
        } else {
            16
        }
    }
}

/// Cluster block count for the radix selector (sole planner; CUDA validates and dispatches on it),
/// derived from the selector's per-block column capacity (`1..=4` vectors of `4096` bins) and
/// single-wave occupancy (`parts * chunk <= multiprocessors`) across `{2, 4, 8, 16}`.
const fn clamp_usize(value: usize, low: usize, high: usize) -> usize {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

const fn radix_parts(columns: usize, chunk: usize, multiprocessors: usize) -> usize {
    let min_parts = clamp_usize(
        columns
            .div_ceil(RADIX_MAX_VECTORS * RADIX_BINS)
            .next_power_of_two(),
        RADIX_MIN_PARTS,
        RADIX_MAX_PARTS,
    );
    let single_vec_parts = clamp_usize(
        columns.div_ceil(RADIX_BINS).next_power_of_two(),
        min_parts,
        RADIX_MAX_PARTS,
    );
    let rows = if chunk == 0 { 1 } else { chunk };
    let per_row_budget = clamp_usize(multiprocessors / rows, RADIX_MIN_PARTS, RADIX_MAX_PARTS);
    let wave_parts = 1usize << per_row_budget.ilog2();
    let capped = if wave_parts < single_vec_parts {
        wave_parts
    } else {
        single_vec_parts
    };
    if capped < min_parts {
        min_parts
    } else {
        capped
    }
}

/// The rows a step runs: its tokens, at least four.
fn rows_of(tokens: usize) -> usize {
    tokens.max(FOUR)
}

/// The splits of a token's selection the attention runs in parallel (sole planner; CUDA validates
/// and dispatches on `Field::AttentionSplits`): one 64-position tile per split (`ceil(2052 / 64)
/// = 33`) for four rows, `8` splits while `rows * 8` fits within one full co-resident wave of
/// `sparse_attention_tcgen05_kernel` (`ATTENTION_BLOCKS_PER_SM * multiprocessors`), and `4` splits
/// beyond.
const fn splits_of(rows: usize, multiprocessors: usize) -> usize {
    if rows <= FOUR {
        SELECTION.div_ceil(64)
    } else if rows * 8 <= ATTENTION_BLOCKS_PER_SM * multiprocessors {
        8
    } else {
        4
    }
}

/// The module's stages (`hlse_sparse_layer_stage`, `sparse_layer.h`), contiguous `1..=12`.
#[derive(Clone, Copy)]
enum Stage {
    PackDense = 1,
    PackStreamGates = 2,
    PackScales = 3,
    HyperNorm = 4,
    HyperLow = 5,
    HyperMix = 6,
    Project = 7,
    Prepare = 8,
    Attend = 9,
    Output = 10,
    Experts = 11,
    Combine = 12,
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
    ExpertCounts,
    ExpertLists,
    ChoiceExperts,
    ChoiceWeights,
    ChoiceScales,
    SharedMid,
    Quantized,
    UpGate,
    UpGateScales,
    Down,
    DownScales,
    FirstScales,
    SecondScales,
    Routed,
    SharedDown,
    Combined,
    PackSource,
    PackScales,
    PackOutput,
    PackOutputScales,
    PackTiles,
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

    /// Binds the symmetric Lamport exchange buffer and axis rank metadata for a collective stage.
    fn symmetric(self, buffer: &'a mut collective::Symmetric) -> Self {
        let region = buffer.unicast.len();
        self.write(Field::Unicast, &mut buffer.unicast)
            .write(Field::Multicast, &mut buffer.multicast)
            .write(Field::Local, &mut buffer.local)
            .integer(Field::RegionBytes, region)
            .integer(Field::Rank, buffer.rank as usize)
            .integer(Field::Ranks, buffer.ranks as usize)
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

/// Immutable weights of a hyper-connection block: norm gains, down projection, and four-row packed
/// up-projection tiles.
#[derive(Clone, Copy)]
struct HyperWeights<'t> {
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

/// Runs one hyper-connection stage sequence: combine + RMSNorm (`Stage::HyperNorm`), followed on
/// multi-row steps (`rows > 4`) by split-K `tcgen05` PDL down-projection (`Stage::HyperLow`) and
/// stream mixing (`Stage::HyperMix`).
fn run_hyper(
    module: &Module,
    at: Extents,
    hidden: &Tensor,
    pending: Option<(&Tensor, &Tensor)>,
    weights: HyperWeights<'_>,
) -> Result<Hyper> {
    let mut out = Hyper::new(at.rows);
    let mut launch = Launch::new(Stage::HyperNorm)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcHidden, hidden)
        .read(Field::HcNorm, weights.norm)
        .read(Field::HcDown, weights.down)
        .read(Field::HcUpTiles, weights.up_tiles)
        .write(Field::HcNext, &mut out.next)
        .write(Field::HcNormed, &mut out.normed)
        .write(Field::HcLow, &mut out.low)
        .write(Field::HcInjection, &mut out.injection)
        .write(Field::HcMixed, &mut out.mixed);
    if let Some((block, logits)) = pending {
        launch = launch
            .read(Field::HcBlock, block)
            .read(Field::HcLogits, logits)
            .integer(Field::HcLogitsStride, logits.strides()[0]);
    }
    launch.run(module)?;
    if at.rows == FOUR {
        return Ok(out);
    }

    // Run split-K `tcgen05` PDL `hc_down` + `hc_low_reduce` directly in the module for all
    // multi-row steps (`5..=256`), overlapping weight preload with `combine_norm_vector_kernel`
    // and eliminating all non-PDL cuBLASLt GEMM barriers.
    let k_splits = hc_k_splits(at.rows, at.multiprocessors);
    let mut partial = Tensor::temporary(&[at.rows, k_splits * SPARSE_DOWN_ROWS], DType::F32);
    Launch::new(Stage::HyperLow)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcNormed, &out.normed)
        .read(Field::HcDown, weights.down)
        .write(Field::HcProduct, &mut partial)
        .write(Field::HcLow, &mut out.low)
        .write(Field::HcInjection, &mut out.injection)
        .integer(Field::HcKSplits, k_splits)
        .run(module)?;
    drop(partial);
    Launch::new(Stage::HyperMix)
        .step(at.rows, at.tokens, at.multiprocessors)
        .read(Field::HcLow, &out.low)
        .read(Field::HcUpTiles, weights.up_tiles)
        .read(Field::HcNormed, &out.normed)
        .write(Field::HcMixed, &mut out.mixed)
        .run(module)?;
    Ok(out)
}

pub(crate) fn register() {
    register::kernel::<SparseLayer>("", layer::NativeSparseLayer);
    register::kernel::<SparseLayerAttention>("", layer::NativeSparseLayerAttention);
    register::kernel::<PackDenseTiles>("", pack::NativePackDenseTiles);
    register::kernel::<PackStreamGates>("", pack::NativePackStreamGates);
    register::kernel::<ExpertScales>("", pack::NativeExpertScales);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn planners_return_supported_bounds() {
        // Verify `ATTENTION_BLOCKS_PER_SM` matches `attention.cuh`'s `__launch_bounds__`.
        let attention = include_str!("../../../kernels/qsa/attention.cuh");
        assert!(
            attention.contains(&format!(
                "__launch_bounds__(128, {ATTENTION_BLOCKS_PER_SM}) void sparse_attention_tcgen05_kernel"
            )),
            "ATTENTION_BLOCKS_PER_SM must match sparse_attention_tcgen05_kernel launch bounds"
        );

        // Pure occupancy scaling for `hc_k_splits` (no m_tiles special case).
        assert_eq!(hc_k_splits(8, 148), 10);
        assert_eq!(hc_k_splits(16, 148), 10);
        assert_eq!(hc_k_splits(32, 148), 16);
        assert_eq!(hc_k_splits(64, 148), 20);
        assert_eq!(hc_k_splits(64, 56), 16);
        assert_eq!(hc_k_splits(96, 148), 20);
        assert_eq!(hc_k_splits(128, 148), 20);
        assert_eq!(hc_k_splits(256, 148), 16);
        // Wider SM count (200 SMs -> 400 co-resident slots) keeps 20 splits at 3 M-tiles (360 CTAs).
        assert_eq!(hc_k_splits(192, 148), 16);
        assert_eq!(hc_k_splits(192, 200), 20);

        assert_eq!(splits_of(4, 148), 33);
        assert_eq!(splits_of(64, 148), 8);
        assert_eq!(splits_of(128, 148), 4);
        assert_eq!(splits_of(80, 148), 4);
        assert_eq!(splits_of(80, 160), 8);
        assert_eq!(splits_of(48, 64), 4);

        for sms in [64, 148, 160, 256] {
            for &(columns, chunk) in &[
                (16_384, 4),
                (24_576, 4),
                (32_768, 32),
                (32_768, 64),
                (65_536, 8),
                (65_536, 16),
                (65_536, 32),
                (262_144, 4),
            ] {
                let parts = radix_parts(columns, chunk, sms);
                assert!(matches!(parts, 2 | 4 | 8 | 16));
                assert!(columns <= 4 * 4096 * parts);
            }
        }
        assert_eq!(radix_parts(32_768, 32, 148), 4);
        assert_eq!(radix_parts(32_768, 64, 148), 2);
        assert_eq!(radix_parts(65_536, 8, 148), 16);
        assert_eq!(radix_parts(65_536, 16, 148), 8);
        assert_eq!(radix_parts(65_536, 32, 148), 4);
    }
}
